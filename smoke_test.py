"""Sprawdza bundle wzgledem kontraktu, ktorego oczekuje iam_core.

Uruchomic po skopiowaniu swiezo wyeksportowanego bundla do models/, zanim
odpali sie aplikacje albo wypchnie repo na GitHuba:

    python smoke_test.py
    python smoke_test.py models/HSA_logKHSA_consensus_v2

Kazdy test wypisuje PASS, WARN albo FAIL. Kod wyjscia jest niezerowy, jesli
cokolwiek jest FAIL, wiec plik moze tez pilnowac kroku wdrozeniowego.
"""
import importlib.metadata as md
import json
import os
import sys

#  Izolowany interpreter (python -I) wyrzuca katalog skryptu z sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BUNDLE = os.path.join(APP_DIR, "models", "HSA_logKHSA_consensus_v2")

#  Zwiazki, ktore musza sie policzyc: lek, ksantyna, jon obojnaczy, sol kwasu.
PROBES = ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
          "C[C@@H](N)C(=O)O", "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]"]

REQUIRED_META = ["endpoint", "unit", "prediction_column", "consensus", "n_train",
                 "y_min", "y_max", "reference_rmse", "applicability_domain",
                 "metrics", "versions"]
REQUIRED_REFERENCE_COLUMNS = ["Name", "flat_SMILES", "observed"]

_state = {"fail": 0, "warn": 0, "pass": 0}


def report(verdict, label, detail=""):
    _state[verdict.lower()] += 1
    print(f"  [{verdict:<4}] {label}" + (f" - {detail}" if detail else ""))


def check(label, condition, detail_ok="", detail_bad="", warn_only=False):
    if condition:
        report("PASS", label, detail_ok)
    else:
        report("WARN" if warn_only else "FAIL", label, detail_bad or detail_ok)
    return bool(condition)


def main(bundle_dir):
    print(f"Bundle: {os.path.relpath(bundle_dir, APP_DIR)}\n")

    print("Pliki")
    expected = ["features.json", "weights.json", "meta.json", "reference.csv",
                "reference_fp.npz", "ad.json", "ad.npz", "hsa_preprocess.py"]
    for name in expected:
        if not check(f"{name} na miejscu", os.path.isfile(os.path.join(bundle_dir, name))):
            print("\nBundle jest niekompletny - przerywam.")
            return 1
    check("tsne.npz na miejscu", os.path.isfile(os.path.join(bundle_dir, "tsne.npz")),
          detail_bad="bez mapy zakladka przestrzeni chemicznej sie nie pokaze",
          warn_only=True)
    check("drugs.json na miejscu", os.path.isfile(os.path.join(bundle_dir, "drugs.json")),
          detail_bad="bez niego aplikacja nie nazwie zadnego zwiazku", warn_only=True)
    check("requirements.txt w bundlu",
          os.path.isfile(os.path.join(bundle_dir, "requirements.txt")),
          detail_bad="nie da sie sprawdzic wersji bibliotek", warn_only=True)

    def load(name):
        with open(os.path.join(bundle_dir, name), encoding="utf-8") as handle:
            return json.load(handle)

    features, weights, meta = load("features.json"), load("weights.json"), load("meta.json")

    print("\nSchemat")
    check("features.json ma rdkit_descriptors", bool(features.get("rdkit_descriptors")))
    check("features.json ma ecfp radius i n_bits",
          isinstance(features.get("ecfp"), dict)
          and {"radius", "n_bits"} <= set(features["ecfp"]))
    check("features.json opisuje bloki i graf",
          bool(features.get("blocks")) and bool(features.get("graph")),
          detail_ok=f"{len(features.get('blocks', {}))} blokow + GIN")
    missing_meta = [k for k in REQUIRED_META if k not in meta]
    check("meta.json ma wszystkie klucze, ktore czyta aplikacja", not missing_meta,
          detail_bad=f"brakuje {missing_meta}")
    check("weights.json wymienia members", bool(weights.get("members")))

    print("\nDeskryptory")
    from rdkit.Chem import Descriptors
    available = {name for name, _ in Descriptors.descList}
    names = features["rdkit_descriptors"]
    unknown = [n for n in names if n not in available]
    check("kazdy deskryptor z bundla istnieje w tym RDKicie", not unknown,
          detail_ok=f"{len(names)} deskryptorow",
          detail_bad=f"{len(unknown)} niedostepnych, np. {unknown[:4]}")
    check("liczba deskryptorow zgadza sie z n_descriptors",
          features.get("n_descriptors") in (None, len(names)),
          detail_bad=f"n_descriptors={features.get('n_descriptors')}, lista ma {len(names)}")

    print("\nWersje bibliotek")
    pinned = os.path.join(bundle_dir, "requirements.txt")
    if os.path.isfile(pinned):
        drift = []
        for line in open(pinned, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("-") or "==" not in line:
                continue
            pkg, want = line.split("==", 1)
            want = want.split("+")[0]
            try:
                have = md.version(pkg)
            except md.PackageNotFoundError:
                drift.append(f"{pkg} nieobecny (bundle: {want})")
                continue
            if have.split("+")[0] != want:
                drift.append(f"{pkg} {have} vs {want}")
        check("zainstalowane wersje zgadzaja sie z bundlem", not drift,
              detail_bad="; ".join(drift), warn_only=True)

    print("\nZbior odniesienia")
    reference = pd.read_csv(os.path.join(bundle_dir, "reference.csv"))
    missing_cols = [c for c in REQUIRED_REFERENCE_COLUMNS if c not in reference.columns]
    if not check("reference.csv ma Name, flat_SMILES, observed", not missing_cols,
                 detail_ok=f"{len(reference)} zwiazkow",
                 detail_bad=f"brakuje {missing_cols}"):
        return 1
    packed = np.load(os.path.join(bundle_dir, "reference_fp.npz"))["fp"]
    n_bits = features["ecfp"]["n_bits"]
    fp = np.unpackbits(packed, axis=1)[:, :n_bits]
    check("macierz fingerprintow ma oczekiwana szerokosc", fp.shape[1] == n_bits,
          detail_ok=f"{n_bits} bitow")
    check("fingerprinty sa binarne", not (set(np.unique(fp)) - {0, 1}))
    check("reference.csv i reference_fp.npz sa wyrownane", len(reference) == len(fp),
          detail_bad=f"{len(reference)} wierszy vs {len(fp)} fingerprintow")
    check("wartosci zmierzone sa skonczone",
          bool(np.isfinite(reference["observed"].to_numpy(float)).all()))
    check("meta n_train zgadza sie ze zbiorem odniesienia",
          meta.get("n_train") == len(reference),
          detail_bad=f"meta mowi {meta.get('n_train')}, reference ma {len(reference)}",
          warn_only=True)

    print("\nMapa przestrzeni chemicznej")
    from iam_core import space as sp
    chart_map = sp.load_map(bundle_dir)
    if chart_map is None:
        report("WARN", "bundle nie niesie mapy")
    else:
        check("mapa ma tyle punktow, co zbior odniesienia",
              len(chart_map["coords"]) == len(reference),
              detail_ok=f"{len(chart_map['coords'])} punktow treningowych")
        extra = chart_map["extra"]
        check("walidacja zewnetrzna jest na mapie", extra is not None,
              detail_ok=f"+{0 if extra is None else len(extra['coords'])} punktow",
              detail_bad="mapa pokazuje sam trening", warn_only=True)
        if extra is not None:
            check("nazwy zwiazkow spoza treningu sa zamaskowane",
                  len(set(extra["name"])) == 1,
                  detail_ok=f"etykieta: {sorted(set(extra['name']))[0]}",
                  detail_bad=f"{len(set(extra['name']))} roznych nazw w dymkach")

    print("\nNazewnictwo")
    from iam_core import naming
    mask = naming.public_mask(reference, bundle_dir)
    check("klasyfikacja zwiazkow sie wczytala", mask.any(),
          detail_ok=f"{int(mask.sum())} nazywalnych, {int((~mask).sum())} anonimowych",
          detail_bad="aplikacja nie nazwie zadnego zwiazku")

    print("\nModel")
    from iam_core import predict as ip
    bundle = ip.load_bundle(bundle_dir)
    total = sum(m["weight"] for m in bundle["members"])
    check("wagi sumuja sie do jedynki", abs(total - 1.0) < 1e-6, detail_ok=f"{total:.6f}")
    graph_key = features["graph"]["member"]
    check("kazdy plik membera sie wczytal",
          all(m.get("model") is not None for m in bundle["members"]
              if m["label"] != graph_key),
          detail_ok=f"{len(bundle['members'])} member(ow) z GIN-em")
    check("checkpointy GIN sie wczytaly",
          len(bundle["gin_models"]) == int(features["graph"]["n_models"]),
          detail_ok=f"{len(bundle['gin_models'])} modeli")

    print("\nPredykcja")
    out = ip.predict(PROBES, bundle)
    pred_col = bundle["meta"]["prediction_column"]
    check("jeden wiersz na wejscie, w kolejnosci", len(out) == len(PROBES))
    check("wszystkie predykcje kontrolne sa skonczone",
          bool(np.isfinite(out[pred_col].to_numpy(float)).all()))
    inside = out[pred_col].between(meta["y_min"] - 1.0, meta["y_max"] + 1.0).all()
    check("predykcje kontrolne sa na wiarygodnej skali", bool(inside),
          detail_ok=f"{out[pred_col].min():.2f} do {out[pred_col].max():.2f} {meta['unit']}")
    check("sol zostala rozpoznana jako sol", bool(out["counterions_removed"].iloc[3]),
          detail_bad="sol sodowa nie zostala sprowadzona do formy macierzystej")
    check("flaga domeny jest w kazdym wierszu", out["AD_flag"].notna().all(),
          detail_ok=", ".join(f"{k}={v}" for k, v in out["AD_flag"].value_counts().items()))

    members = [c for c in out.columns if c.startswith("pred_")]
    weighted = sum(out[f"pred_{m['label']}"].to_numpy(float) * m["weight"]
                   for m in bundle["members"])
    check("konsensus jest wazona suma swoich members",
          bool(np.allclose(weighted, out[pred_col].to_numpy(float), atol=1e-8)),
          detail_ok=f"{len(members)} kolumn members")

    print("\nPrzeliczenie na procent")
    from iam_core.units import percent_hsa
    percent = percent_hsa(out[pred_col].to_numpy(float))
    check("procent zwiazania miesci sie w 0-100",
          bool(np.all((percent >= 0) & (percent <= 100))),
          detail_ok=", ".join(f"{p:.1f}%" for p in percent))

    print("\nZachowanie na zlym wejsciu")
    bad = ip.predict(["this-is-not-a-smiles", ""], bundle)
    check("zle SMILES zostaja w tabeli i sa oflagowane, nie znikaja",
          len(bad) == 2 and not bad["valid_SMILES"].any()
          and (bad["AD_flag"] == "invalid").all())
    check("wiersze niepoprawne nie niosa predykcji", bool(bad[pred_col].isna().all()))

    print("\nRozpoznanie zwiazku treningowego")
    known = reference["flat_SMILES"].dropna().iloc[0]
    hit = ip.predict([known], bundle)
    check("zwiazek treningowy jest raportowany jako zmierzony",
          hit["AD_flag"].iloc[0] == "measured"
          and pd.notna(hit["measured_in_training"].iloc[0]),
          detail_ok=f"{hit['measured_in_training'].iloc[0]:.2f} {meta['unit']}")

    print("\nRysunek struktury")
    from iam_core import draw
    png = draw.mol_png(PROBES[0])
    check("RDKit Cairo rysuje strukture", png is not None and len(png) > 500,
          detail_ok=f"{0 if png is None else len(png)} bajtow",
          detail_bad="doinstaluj libxrender1 i libxext6 (patrz packages.txt)")
    check("nieodczytany SMILES nie daje obrazka", draw.mol_png("nope") is None)

    print(f"\n{_state['pass']} zdanych, {_state['warn']} ostrzezen, {_state['fail']} bledow")
    if _state["fail"]:
        print("Bundle NIE jest gotowy do wdrozenia.")
        return 1
    print("Bundle jest zgodny z iam_core." if not _state["warn"]
          else "Dziala, ale przeczytaj ostrzezenia powyzej przed publikacja wynikow.")
    return 0


if __name__ == "__main__":
    sys.exit(main(os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BUNDLE))
