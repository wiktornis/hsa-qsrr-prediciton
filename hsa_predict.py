"""Predykcja logKHSA z SMILES - learned consensus, best-1-per-block B-F + GIN.

Modul wspolny dla notebooka i aplikacji. Nie liczy nic z plikow cech: wszystkie
deskryptory i fingerprinty powstaja tu z SMILES, dokladnie tym samym kodem,
ktorym policzono cechy do treningu.

Uzycie:
    import hsa_predict as hp
    bundle = hp.load_bundle(r"...\\app_bundle\\HSA_logKHSA_consensus")
    out = hp.predict(["CC(=O)Oc1ccccc1C(=O)O", "c1ccccc1"], bundle)
"""

import json
import os
import numpy as np
import pandas as pd

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import rdFingerprintGenerator as rfg
from rdkit.ML.Descriptors import MoleculeDescriptors

RDLogger.DisableLog("rdApp.*")

FP_BITS = 2048
FP_RADIUS = 2
GIN_BATCH = 200

_chooser = rdMolStandardize.LargestFragmentChooser()


# --- przygotowanie czasteczki -------------------------------------------------
def parse_mol(smiles, desalt=False):
    """SMILES -> mol. desalt=True zostawia najwiekszy fragment (forma macierzysta)."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    if desalt and "." in Chem.MolToSmiles(mol):
        mol = _chooser.choose(mol)
    return mol


# --- cechy poszczegolnych blokow ---------------------------------------------
def feat_B_rdkit2d(mols, columns):
    """Blok B: deskryptory 2D RDKit, bez odsalania, kolejnosc z bundla."""
    available = {n for n, _ in Descriptors.descList}
    missing = [c for c in columns if c not in available]
    if missing:
        raise RuntimeError(
            f"Ta wersja RDKita nie ma {len(missing)} deskryptorow z bundla "
            f"(np. {missing[:5]}). Przypnij wersje RDKita z meta.json.")
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(list(columns))
    rows = [np.array(calc.CalcDescriptors(m), dtype=float) if m is not None
            else np.full(len(columns), np.nan) for m in mols]
    return np.vstack(rows)


def feat_C_mordred(mols, columns):
    """Blok C: deskryptory 2D Mordreda, z odsalaniem (mols musza byc odsolone)."""
    from mordred import Calculator, descriptors as mord_desc
    #  Mordred rzuca wyjatkiem na None, wiec liczymy tylko to, co sie sparsowalo,
    #  a nieodczytane struktury dostaja wiersz NaN.
    out = np.full((len(mols), len(columns)), np.nan)
    ok = [i for i, m in enumerate(mols) if m is not None]
    if not ok:
        return out
    calc = Calculator(mord_desc, ignore_3D=True)
    raw = calc.pandas([mols[i] for i in ok], nproc=1, quiet=True)
    raw = raw.apply(pd.to_numeric, errors="coerce")
    missing = [c for c in columns if c not in raw.columns]
    if missing:
        raise RuntimeError(
            f"Mordred nie zwrocil {len(missing)} deskryptorow z bundla "
            f"(np. {missing[:5]}). Sprawdz wersje mordredcommunity w meta.json.")
    out[ok, :] = raw.reindex(columns=list(columns)).to_numpy(float)
    return out


def feat_D_ecfp4c(mols, columns=None):
    gen = rfg.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    return np.vstack([gen.GetCountFingerprintAsNumPy(m).astype(float) if m is not None
                      else np.full(FP_BITS, np.nan) for m in mols])


def feat_E_fcfp4c(mols, columns=None):
    inv = rfg.GetMorganFeatureAtomInvGen()
    gen = rfg.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS,
                                 atomInvariantsGenerator=inv)
    return np.vstack([gen.GetCountFingerprintAsNumPy(m).astype(float) if m is not None
                      else np.full(FP_BITS, np.nan) for m in mols])


def feat_F_ap_tt(mols, columns=None):
    gen_ap = rfg.GetAtomPairGenerator(fpSize=FP_BITS)
    gen_tt = rfg.GetTopologicalTorsionGenerator(fpSize=FP_BITS)
    ap = np.vstack([gen_ap.GetCountFingerprintAsNumPy(m).astype(float) if m is not None
                    else np.full(FP_BITS, np.nan) for m in mols])
    tt = np.vstack([gen_tt.GetCountFingerprintAsNumPy(m).astype(float) if m is not None
                    else np.full(FP_BITS, np.nan) for m in mols])
    return np.hstack([ap, tt])


# Czy blok liczy sie na formie odsolonej. Musi zgadzac sie z chunkami liczacymi cechy.
BLOCK_SPEC = {
    "B_rdkit2d": dict(fn=feat_B_rdkit2d, desalt=False),
    "C_mordred": dict(fn=feat_C_mordred, desalt=True),
    "D_ecfp4c":  dict(fn=feat_D_ecfp4c,  desalt=False),
    "E_fcfp4c":  dict(fn=feat_E_fcfp4c,  desalt=False),
    "F_ap_tt":   dict(fn=feat_F_ap_tt,   desalt=False),
}


# --- GIN ----------------------------------------------------------------------
def _gin_classes(settings):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GINEConv, global_add_pool

    atom_emb = settings["atom_emb"]
    bond_emb = settings["bond_emb"]
    dropout = settings["dropout"]

    def MyConv(node_dim, edge_dim):
        h = nn.Sequential(nn.Linear(node_dim, node_dim, bias=True), nn.ReLU(),
                          nn.Linear(node_dim, node_dim, bias=True))
        return GINEConv(h, edge_dim=edge_dim)

    class MyGNN(nn.Module):
        def __init__(self, node_dim, edge_dim, num_layers):
            super().__init__()
            self.convs = nn.ModuleList([MyConv(node_dim, edge_dim) for _ in range(num_layers)])

        def forward(self, x, edge_index, edge_attr):
            for conv in self.convs:
                x = F.leaky_relu(conv(x, edge_index, edge_attr))
            return x

    class MyFinalNetwork(nn.Module):
        def __init__(self, node_dim, edge_dim, num_layers):
            super().__init__()
            self.atom_encoder = nn.Embedding(118 + 1, atom_emb)
            self.bond_encoder = nn.Embedding(21 + 1, bond_emb)
            node_dim = (node_dim - 1) + atom_emb
            edge_dim = (edge_dim - 1) + bond_emb
            self.gnn = MyGNN(node_dim, edge_dim, num_layers)
            embed_dim = int(node_dim / 2)
            self.head = nn.Sequential(
                nn.BatchNorm1d(node_dim), nn.Dropout(p=dropout),
                nn.Linear(node_dim, embed_dim, bias=True), nn.ReLU(),
                nn.BatchNorm1d(embed_dim), nn.Dropout(p=dropout),
                nn.Linear(embed_dim, 1))

        def forward(self, x, edge_index, edge_attr, batch):
            x0 = self.atom_encoder(x[:, 0].int())
            e0 = self.bond_encoder(edge_attr[:, 0].int())
            x = torch.cat([x0, x[:, 1:]], dim=1)
            edge_attr = torch.cat([e0, edge_attr[:, 1:]], dim=1)
            return self.head(global_add_pool(self.gnn(x, edge_index, edge_attr), batch))

    return MyFinalNetwork


def mol_to_graph(mol):
    """Graf PyG. Zwraca None dla czasteczki bez wiazan - GIN jej nie policzy."""
    import torch
    from torch_geometric.data import Data
    if mol is None:
        return None
    id_pairs = ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
    atom_pairs = [z for (i, j) in id_pairs for z in ((i, j), (j, i))]
    if not atom_pairs:
        return None
    bonds = (mol.GetBondBetweenAtoms(i, j) for (i, j) in atom_pairs)
    af = [[a.GetAtomicNum(), a.GetDegree(), a.GetNumImplicitHs(), a.GetIsAromatic()]
          for a in mol.GetAtoms()]
    bf = [[b.GetBondType(), b.GetStereo()] for b in bonds]
    return Data(edge_index=torch.LongTensor(list(zip(*atom_pairs))),
                x=torch.FloatTensor(af), edge_attr=torch.FloatTensor(bf),
                y=torch.FloatTensor([0.0]))


def gin_predict(mols, bundle):
    """Srednia z 5 modeli GIN. NaN dla czasteczek, ktorych nie da sie zgrafowac."""
    import torch
    from torch_geometric.loader import DataLoader
    graphs, keep = [], []
    for i, m in enumerate(mols):
        g = mol_to_graph(m)
        if g is not None:
            graphs.append(g)
            keep.append(i)
    out = np.full(len(mols), np.nan)
    if not graphs:
        return out
    loader = DataLoader(graphs, batch_size=GIN_BATCH, shuffle=False)
    preds = []
    with torch.no_grad():
        for model in bundle["gin_models"]:
            chunks = [model(b.x, b.edge_index, b.edge_attr, b.batch).view(-1).numpy()
                      for b in loader]
            preds.append(np.concatenate(chunks))
    out[keep] = np.column_stack(preds).mean(axis=1)
    return out


# --- bundle -------------------------------------------------------------------
def load_bundle(bundle_dir):
    """Wczytuje bundle: 5 pipeline'ow, 5 modeli GIN, cechy, wagi, referencje AD."""
    import sys
    import joblib
    bundle_dir = os.path.abspath(bundle_dir)
    if bundle_dir not in sys.path:
        sys.path.insert(0, bundle_dir)      # hsa_preprocess dla pickle'a
    import hsa_preprocess  # noqa: F401

    with open(os.path.join(bundle_dir, "meta.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    with open(os.path.join(bundle_dir, "ad.json"), encoding="utf-8") as fh:
        ad = json.load(fh)
    with open(os.path.join(bundle_dir, "gin", "settings.json"), encoding="utf-8") as fh:
        gin_settings = json.load(fh)

    members, features = [], {}
    for m in meta["members"]:
        if m["key"] == "G_gin":
            continue
        members.append(m)
        with open(os.path.join(bundle_dir, "features", f"{m['key']}.json"),
                  encoding="utf-8") as fh:
            features[m["key"]] = json.load(fh)

    pipelines = {m["key"]: joblib.load(os.path.join(bundle_dir, m["file"])) for m in members}

    import torch
    Net = _gin_classes(gin_settings)
    gin_models = []
    for i in range(1, gin_settings["n_models"] + 1):
        net = Net(gin_settings["node_dim"], gin_settings["edge_dim"],
                  gin_settings["num_layers"])
        net.load_state_dict(torch.load(os.path.join(bundle_dir, "gin",
                                                    f"final_inner{i}.model"),
                                       map_location="cpu"))
        net.eval()
        gin_models.append(net)

    npz = np.load(os.path.join(bundle_dir, "reference_fp.npz"))
    ref_fp = np.unpackbits(npz["bits"], axis=1)[:, :int(npz["n_bits"])].astype(bool)

    labels = [m["label"] for m in members] + ["G_gin|ensemble5"]
    w_learned = np.array([meta["weights_learned"][l] for l in labels], dtype=float)
    w_learned = w_learned / w_learned.sum()

    reference = pd.read_csv(os.path.join(bundle_dir, "reference.csv"))
    ref_train = reference[reference["set"].isin(["train", "validation"])]
    if len(ref_train) != ref_fp.shape[0]:
        raise RuntimeError(f"reference.csv ma {len(ref_train)} wierszy treningowych, "
                           f"reference_fp.npz {ref_fp.shape[0]}")

    return dict(dir=bundle_dir, meta=meta, ad=ad, members=members, pipelines=pipelines,
                features=features, gin_models=gin_models, gin_settings=gin_settings,
                labels=labels, w_learned=w_learned,
                w_equal=np.full(len(labels), 1.0 / len(labels)),
                reference=reference, reference_fp=ref_fp,
                reference_names=ref_train["Name"].astype(str).to_numpy(),
                reference_observed=ref_train["logKHSA_observed"].to_numpy(float))


# --- domena stosowalnosci -----------------------------------------------------
def max_tanimoto(mols, bundle):
    """Max Tanimoto (ECFP4 binarny) do zbioru modelowania, dla kazdej czasteczki."""
    gen = rfg.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    ref = bundle["reference_fp"]
    ref_pop = ref.sum(1).astype(float)
    out = np.full(len(mols), np.nan)
    nearest = [None] * len(mols)
    nearest_obs = np.full(len(mols), np.nan)
    #  reference_fp zawiera TYLKO zbior modelowania, wiec nazwy tez trzeba
    #  zawezic do niego - inaczej indeksy sie rozjezdzaja.
    names = bundle["reference_names"]
    observed = bundle["reference_observed"]
    for i, m in enumerate(mols):
        if m is None:
            continue
        q = gen.GetFingerprintAsNumPy(m).astype(bool)
        inter = ref @ q.astype(float)
        union = ref_pop + q.sum() - inter
        tc = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        j = int(np.argmax(tc))
        out[i], nearest[i], nearest_obs[i] = float(tc[j]), names[j], observed[j]
    return out, nearest, nearest_obs


# --- predykcja ----------------------------------------------------------------
def predict(smiles, bundle, variant="learned"):
    """SMILES -> ramka z predykcja consensusu, predykcjami members, member_SD i AD.

    variant: "learned" (model glowny) albo "equal".
    """
    if isinstance(smiles, str):
        smiles = [smiles]
    smiles = [str(s).strip() for s in smiles]

    mols_raw = [parse_mol(s, desalt=False) for s in smiles]
    mols_desalted = [parse_mol(s, desalt=True) for s in smiles]

    preds, feature_gaps = {}, {}
    for m in bundle["members"]:
        key = m["key"]
        spec = BLOCK_SPEC[key]
        mols = mols_desalted if spec["desalt"] else mols_raw
        cols = bundle["features"][key]["columns"]
        X = spec["fn"](mols, cols)
        if X.shape[1] != bundle["features"][key]["n_features"]:
            raise RuntimeError(f"{key}: policzono {X.shape[1]} cech, bundle oczekuje "
                               f"{bundle['features'][key]['n_features']}")
        feature_gaps[key] = (~np.isfinite(X)).sum(axis=1)
        p = np.full(len(smiles), np.nan)
        ok = np.array([mm is not None for mm in mols])
        if ok.any():
            p[ok] = bundle["pipelines"][key].predict(X[ok])
        preds[m["label"]] = p

    preds["G_gin|ensemble5"] = gin_predict(mols_desalted, bundle)

    M = np.column_stack([preds[l] for l in bundle["labels"]])
    w = bundle["w_learned"] if variant == "learned" else bundle["w_equal"]
    consensus = M @ w
    tc, nearest, nearest_obs = max_tanimoto(mols_raw, bundle)
    threshold = float(bundle["ad"]["threshold"])

    out = pd.DataFrame({
        "SMILES": smiles,
        "logKHSA_predicted": consensus,
        "member_SD": np.nanstd(M, axis=1, ddof=0),
        "max_Tanimoto_do_treningu": np.round(tc, 4),
        "w_domenie": tc >= threshold,
        "najblizszy_zwiazek_treningowy": nearest,
        "logKHSA_najblizszego": np.round(nearest_obs, 3),
        "parsowanie_OK": [m is not None for m in mols_raw],
    })
    for l in bundle["labels"]:
        out["pred_" + l] = preds[l]
    out["brakujace_cechy"] = np.column_stack(
        [feature_gaps[m["key"]] for m in bundle["members"]]).sum(axis=1)
    return out
