"""Wczytanie bundla i predykcja logKHSA z samych SMILES.

Konsensus z wyuczonymi wagami: piec czlonkow deskryptorowych (bloki B-F,
kazdy to Pipeline z preprocesorem) plus siec grafowa GIN. Kolumny wyjscia sa
takie same jak w aplikacji CHI IAM, zeby widoki mozna bylo przeniesc bez zmian.

Rozne bloki liczy sie na roznej formie czasteczki: `strip_counterions` w
features.json rozstrzyga blok po bloku (B, D, E, F na formie podanej przez
uzytkownika, C i GIN na najwiekszym fragmencie).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import joblib

from . import ad as ad_mod
from . import featurize as fz
from . import graph as graph_mod
from . import naming


def load_bundle(bundle_dir):
    bundle_dir = os.path.abspath(bundle_dir)

    def read_json(name):
        with open(os.path.join(bundle_dir, name), encoding="utf-8") as handle:
            return json.load(handle)

    features = read_json("features.json")
    weights = read_json("weights.json")
    meta = read_json("meta.json")
    meta.setdefault("unit", "log units")

    #  Pipeline'y zapiklowano z preprocesorem jako modulem najwyzszego poziomu
    #  `hsa_preprocess`, wiec katalog bundla musi byc na sciezce importu.
    if bundle_dir not in sys.path:
        sys.path.insert(0, bundle_dir)
    import hsa_preprocess                                   # noqa: F401

    members = [dict(entry) for entry in weights["members"]]
    graph_key = features["graph"]["member"]
    for entry in members:
        if entry["label"] == graph_key:
            entry["model"] = None                           # GIN idzie osobno
            continue
        path = os.path.join(bundle_dir, *entry["file"].split("/"))
        entry["model"] = joblib.load(path)
    total = sum(entry["weight"] for entry in members)
    if not np.isclose(total, 1.0, atol=1e-6):
        raise RuntimeError(f"Consensus weights sum to {total:.6f}, expected 1.0")

    gin_models = graph_mod.load_models(bundle_dir, features["graph"])

    reference = pd.read_csv(os.path.join(bundle_dir, "reference.csv"))
    ad_model = None
    ad_npz = os.path.join(bundle_dir, "ad.npz")
    ad_json = os.path.join(bundle_dir, "ad.json")
    if os.path.isfile(ad_npz) and os.path.isfile(ad_json):
        arrays = np.load(ad_npz)
        ad_model = read_json("ad.json")
        ad_model.update({key: arrays[key] for key in arrays.files})
    packed = np.load(os.path.join(bundle_dir, "reference_fp.npz"))["fp"]
    reference_fp = np.unpackbits(packed, axis=1)[:, :features["ecfp"]["n_bits"]]
    if len(reference) != len(reference_fp):
        raise RuntimeError("reference.csv and reference_fp.npz have different lengths.")

    #  Ktore zwiazki treningowe wolno nazwac - te same reguly, co na mapie i w
    #  bazie, zeby kolumna sasiadow nie wypuscila nazwy serii wewnetrznej.
    nameable = naming.public_mask(reference, bundle_dir)

    return dict(dir=bundle_dir, features=features, weights=weights, meta=meta,
                members=members, gin_models=gin_models, reference=reference,
                reference_fp=reference_fp, ad=ad_model, nameable=nameable)


def predict(smiles, bundle, k_neighbours=5):
    """Jeden wiersz na zwiazek, w kolejnosci wejscia.

    Nieodczytane SMILES zostaja w tabeli z valid_SMILES = False, zeby nic nie
    znikalo po cichu z pliku uzytkownika.
    """
    features, meta, members = bundle["features"], bundle["meta"], bundle["members"]
    blocks = features["blocks"]
    graph_key = features["graph"]["member"]

    #  Forma podana przez uzytkownika i forma odsolona - bloki wybieraja swoja.
    std = fz.standardize(smiles, strip_counterions=False)
    stripped = fz.standardize(smiles, strip_counterions=True)
    ok = std["ok"].to_numpy()
    n = len(std)

    pred = np.full(n, np.nan)
    member_pred = {entry["label"]: np.full(n, np.nan) for entry in members}
    member_sd = np.full(n, np.nan)
    tc1 = np.full(n, np.nan)
    tc5 = np.full(n, np.nan)
    neighbour_values = np.full((n, k_neighbours), np.nan)
    neighbour_names = np.array([""] * n, dtype=object)
    #  Deskryptory RDKit trzymane z boku na mahalanobisowa polowe testu domeny.
    n_desc = len(features["rdkit_descriptors"])
    desc = np.full((n, n_desc), np.nan)

    if ok.any():
        rows = np.where(ok)[0]
        mols_raw = std.loc[ok, "mol"].tolist()
        mols_stripped = stripped.loc[ok, "mol"].tolist()

        columns = []
        for entry in members:
            label = entry["label"]
            if label == graph_key:
                values = graph_mod.predict(mols_stripped, bundle["gin_models"],
                                           features["graph"]["batch_size"])
            else:
                block = blocks[entry["key"]]
                mols = mols_stripped if block["strip_counterions"] else mols_raw
                X = fz.block_matrix(entry["key"], mols, block)
                if block["kind"] == "rdkit2d":
                    desc[ok] = X
                values = entry["model"].predict(X)
            member_pred[label][ok] = values
            columns.append(np.asarray(values, dtype=float))

        matrix = np.column_stack(columns)
        weight_vector = np.array([entry["weight"] for entry in members], dtype=float)
        pred[ok] = matrix @ weight_vector
        member_sd[ok] = matrix.std(axis=1, ddof=1) if matrix.shape[1] > 1 else 0.0

        fp = fz.ecfp(mols_raw, features)
        t1, t5, idx = fz.tanimoto_neighbours(fp, bundle["reference_fp"], k=k_neighbours)
        tc1[ok], tc5[ok] = t1, t5
        ref = bundle["reference"]
        ref_obs = ref["observed"].to_numpy(float)
        ref_name = naming.display_names(ref, bundle.get(
            "nameable", np.ones(len(ref), dtype=bool)))
        values = ref_obs[idx]
        neighbour_values[rows, :values.shape[1]] = values
        neighbour_names[ok] = [
            "; ".join(f"{ref_name[j]} ({ref_obs[j]:.2f})" for j in row) for row in idx]

    domain = ad_mod.assess(pred, tc1, tc5, neighbour_values, member_sd, meta,
                           descriptors=desc, ad_model=bundle.get("ad"))

    out = pd.DataFrame({
        "SMILES": std["SMILES"],
        "SMILES_std": std["SMILES_std"],
        "InChIKey": std["InChIKey"],
        "valid_SMILES": ok,
        "counterions_removed": std["stripped_counterions"],
        meta["prediction_column"]: pred,
    })
    for key, value in domain.items():
        out[key] = value
    out["nearest_training_compounds"] = neighbour_names
    for label, values in member_pred.items():
        out[f"pred_{label}"] = values

    #  Dokladne dopasowanie strukturalne do zbioru treningowego, bez stereochemii,
    #  zeby zwiazek zmierzony pokazal swoja wartosc, a nie predykcje.
    ref_flat = bundle["reference"].set_index("flat_SMILES")["observed"]
    ref_flat = ref_flat[~ref_flat.index.duplicated()]
    measured = std["flat_SMILES"].map(ref_flat)
    out.insert(out.columns.get_loc(meta["prediction_column"]),
               "measured_in_training", measured.to_numpy())
    out["AD_flag"] = np.where(measured.notna().to_numpy(), "measured", out["AD_flag"])

    #  Czasteczka moze sie sparsowac i mimo to nie dostac predykcji: GIN potrzebuje
    #  co najmniej jednego wiazania. Domyslna notatka mowilaby wtedy nieprawde.
    unparsed_note = ok & ~np.isfinite(pred)
    if unparsed_note.any():
        note = out["AD_note"].to_numpy(dtype=object)
        flag = out["AD_flag"].to_numpy(dtype=object)
        note[unparsed_note] = ("too small for the graph model - no consensus "
                               "prediction for this structure")
        flag[unparsed_note] = "invalid"
        out["AD_note"] = note
        out["AD_flag"] = np.where(measured.notna().to_numpy(), "measured", flag)
    return out
