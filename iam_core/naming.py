"""Ktore zwiazki treningowe wolno nazwac na ekranie.

Zbior treningowy to w czesci substancje opisane w literaturze, a w czesci
wewnetrzne serie kandydatow mierzone na tej samej kolumnie. Te drugie zostaja
w modelu i widac ich podobienstwo oraz zmierzona wartosc, ale nie pojawiaja sie
ani z nazwy, ani ze struktury.

Podzial nie jest zgadywany z nazwy. Bierze sie z klasyfikacji w pliku
zrodlowym, wyeksportowanej raz do `drugs.json` obok modelu i dopasowanej do
zbioru odniesienia po SMILES bez stereochemii, z nazwa jako zapasem.
"""
import json
import os

import numpy as np

DRUG_FILE = "drugs.json"

#  Jawna kolumna w reference.csv wygrywa z drugs.json.
FLAG_COLUMN = "is_drug"

#  Furtki, dopasowywane do calej nazwy, bez wzgledu na wielkosc liter.
ALWAYS_HIDE = set()
ALWAYS_SHOW = set()

#  Etykieta w miejsce nazwy zwiazku, ktorego nie wolno nazwac.
ANONYMOUS_LABEL = "in-house candidate"


def normalise(text):
    return " ".join(str(text).split()).lower()


def load_drug_list(bundle_dir):
    """{"smiles": [...], "names": [...]} wyeksportowane z pliku zrodlowego."""
    path = os.path.join(str(bundle_dir), DRUG_FILE)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return (set(payload.get("smiles", [])),
            {normalise(n) for n in payload.get("names", [])})


def drug_rows(reference, drug_list):
    """Pozycje wierszy substancji nazywalnych, w kolejnosci tabeli."""
    names = [normalise(n) for n in reference["Name"]]
    if FLAG_COLUMN in reference.columns:
        flags = reference[FLAG_COLUMN].to_numpy()
        keep = [bool(f) and str(f).strip().lower()
                not in ("0", "false", "no", "nan", "") for f in flags]
    elif drug_list is not None:
        smiles_set, name_set = drug_list
        flats = (reference["flat_SMILES"].astype(str).to_numpy()
                 if "flat_SMILES" in reference.columns else [""] * len(names))
        keep = [flat in smiles_set or name in name_set
                for flat, name in zip(flats, names)]
    else:
        return None
    return [i for i, (k, name) in enumerate(zip(keep, names))
            if name in ALWAYS_SHOW or (k and name not in ALWAYS_HIDE)]


def public_mask(reference, bundle_dir):
    """True tam, gdzie zwiazek treningowy wolno nazwac na ekranie.

    Ta sama klasyfikacja steruje lista wyszukiwania, mapa i tabela sasiadow,
    zeby kandydat nie pojawil sie nigdzie z nazwy ani ze struktury.
    """
    rows = drug_rows(reference, load_drug_list(bundle_dir))
    mask = np.zeros(len(reference), dtype=bool)
    if rows is None:                      # brak klasyfikacji: nie nazywamy nic
        return mask
    mask[rows] = True
    return mask


def display_names(reference, mask):
    """Nazwy do pokazania: wlasna albo etykieta zastepcza."""
    names = reference["Name"].astype(str).to_numpy()
    return np.where(np.asarray(mask, dtype=bool), names, ANONYMOUS_LABEL)
