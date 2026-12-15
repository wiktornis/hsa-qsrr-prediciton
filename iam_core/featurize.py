"""Cechy czasteczki, blok po bloku.

Model HSA to szesc members zbudowanych na ROZNYCH reprezentacjach, wiec nie ma
jednej macierzy cech: kazdy blok dostaje swoja. Lista deskryptorow i parametry
fingerprintow sa zamrozone w features.json w bundlu, zeby kolejnosc kolumn byla
dokladnie ta, na ktorej modele byly uczone.

Czesc bloków liczy sie na formie macierzystej (odsolonej), czesc na strukturze
podanej przez uzytkownika - tak, jak liczono cechy do treningu. Mowi o tym pole
strip_counterions w kazdym bloku.
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem import rdFingerprintGenerator as rfg
from rdkit.ML.Descriptors import MoleculeDescriptors

RDLogger.DisableLog("rdApp.*")
_chooser = rdMolStandardize.LargestFragmentChooser()


def standardize(smiles_list, strip_counterions=False):
    """SMILES -> tabela z mol, kanonicznym SMILES, flat SMILES, InChIKey i ok.

    flat_SMILES jest nieczuly na stereochemie i to on sluzy do porownania
    Tanimoto oraz do rozpoznania zwiazku juz zmierzonego, bo ECFP4 liczy sie
    z useChirality=False.

    Pusty napis daje w RDKicie poprawna czasteczke bez atomow - traktujemy ja
    jako brak struktury, inaczej aplikacja pokazalaby wiersz z samymi NaN-ami.
    """
    rows = []
    for s in smiles_list:
        text = str(s).strip() if pd.notna(s) else ""
        mol = Chem.MolFromSmiles(text) if text else None
        had_fragments = False
        if mol is not None:
            try:
                had_fragments = len(Chem.GetMolFrags(mol)) > 1
                if strip_counterions and had_fragments:
                    mol = _chooser.choose(mol)
            except Exception:                                   # noqa: BLE001
                mol = None
        if mol is None or mol.GetNumAtoms() == 0:
            rows.append(dict(SMILES=s, mol=None, SMILES_std=None, flat_SMILES=None,
                             InChIKey=None, stripped_counterions=False, ok=False))
            continue
        rows.append(dict(
            SMILES=s, mol=mol,
            SMILES_std=Chem.MolToSmiles(mol, isomericSmiles=True),
            flat_SMILES=Chem.MolToSmiles(mol, isomericSmiles=False),
            InChIKey=Chem.MolToInchiKey(mol),
            stripped_counterions=bool(had_fragments), ok=True))
    return pd.DataFrame(rows)


def ecfp(mols, features):
    """Binarny ECFP4 do podobienstwa i do mapy - dokladnie jak przy eksporcie."""
    e = features["ecfp"]
    if not len(mols):
        return np.zeros((0, e["n_bits"]), dtype=np.uint8)
    gen = rfg.GetMorganGenerator(radius=e["radius"], fpSize=e["n_bits"])
    return np.vstack([gen.GetFingerprintAsNumPy(m) for m in mols]).astype(np.uint8)


def descriptors(mols, features):
    """Deskryptory 2D RDKit w zamrozonej kolejnosci treningowej."""
    names = list(features["rdkit_descriptors"])
    available = {n for n, _ in _available_descriptors()}
    missing = [n for n in names if n not in available]
    if missing:
        raise RuntimeError(
            f"{len(missing)} deskryptorow z bundla nie ma w tej wersji RDKita "
            f"({missing[:5]}...). Zainstaluj wersje zapisana w meta.json.")
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(names)
    return np.array([calc.CalcDescriptors(m) for m in mols], dtype=float)


def _available_descriptors():
    from rdkit.Chem import Descriptors
    return Descriptors.descList


def mordred_descriptors(mols, columns):
    """Deskryptory 2D Mordreda w kolejnosci z bundla."""
    from mordred import Calculator, descriptors as mord_desc
    calc = Calculator(mord_desc, ignore_3D=True)
    raw = calc.pandas(list(mols), nproc=1, quiet=True)
    raw = raw.apply(pd.to_numeric, errors="coerce")
    missing = [c for c in columns if c not in raw.columns]
    if missing:
        raise RuntimeError(
            f"Mordred nie zwrocil {len(missing)} deskryptorow z bundla "
            f"({missing[:5]}...). Sprawdz wersje mordredcommunity w meta.json.")
    return raw.reindex(columns=list(columns)).to_numpy(float)


def _counts(mols, generator, n_bits):
    return np.vstack([generator.GetCountFingerprintAsNumPy(m).astype(float)
                      for m in mols]) if mols else np.zeros((0, n_bits))


def block_matrix(key, mols, block):
    """Macierz cech jednego bloku dla juz odczytanych czasteczek."""
    kind = block["kind"]
    if kind == "rdkit2d":
        X = descriptors(mols, dict(rdkit_descriptors=block["rdkit_descriptors"]))
    elif kind == "mordred2d":
        X = mordred_descriptors(mols, block["mordred_descriptors"])
    elif kind == "ecfp4_counts":
        fp = block["fingerprint"]
        X = _counts(mols, rfg.GetMorganGenerator(radius=fp["radius"],
                                                 fpSize=fp["n_bits"]), fp["n_bits"])
    elif kind == "fcfp4_counts":
        fp = block["fingerprint"]
        X = _counts(mols, rfg.GetMorganGenerator(
            radius=fp["radius"], fpSize=fp["n_bits"],
            atomInvariantsGenerator=rfg.GetMorganFeatureAtomInvGen()), fp["n_bits"])
    elif kind == "ap_tt_counts":
        fp = block["fingerprint"]
        half = fp["n_bits_each"]
        ap = _counts(mols, rfg.GetAtomPairGenerator(fpSize=half), half)
        tt = _counts(mols, rfg.GetTopologicalTorsionGenerator(fpSize=half), half)
        X = np.hstack([ap, tt]) if len(mols) else np.zeros((0, 2 * half))
    else:
        raise RuntimeError(f"Nieznany rodzaj bloku: {kind!r}")
    expected = int(block["n_descriptors"])
    if X.shape[1] != expected:
        raise RuntimeError(f"{key}: policzono {X.shape[1]} cech, bundle oczekuje {expected}")
    return X


def tanimoto_neighbours(fp_query, fp_ref, k=5):
    """Podobienstwo Tanimoto kazdego zapytania do zbioru odniesienia.

    Zwraca podobienstwo najblizszego, srednia z k najblizszych i ich indeksy.
    """
    a = fp_query.astype(np.float32)
    b = fp_ref.astype(np.float32)
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    k = min(k, sim.shape[1])
    order = np.argsort(-sim, axis=1)[:, :k]
    top = np.take_along_axis(sim, order, axis=1)
    return top[:, 0], top.mean(axis=1), order
