"""Chemical-space map: reads the t-SNE embedding shipped with the bundle and
places query compounds on it.

t-SNE has no out-of-sample transform, so the training embedding is computed once
at export time and never recomputed. A query compound is placed at the
similarity-weighted mean of its k nearest training neighbours. That position is
an interpolation, not a t-SNE coordinate of its own: it says "this molecule
resembles these neighbours", and nothing more.
"""
import json
import os

import numpy as np
import pandas as pd

from . import featurize as fz

#  Weight exponent when averaging neighbour coordinates. 1 would let five
#  mediocre neighbours drag a point as far as one close analogue; squaring
#  pulls the point towards its closest neighbour without ignoring the rest.
SHARPNESS = 2.0


def load_map(bundle_dir):
    """Returns the map, or None when the bundle carries no embedding.

    `coords` holds the training compounds in the row order of reference.csv, so
    place() can keep indexing it with neighbour positions taken from
    reference_fp. `extra` holds the rest of the measured dataset - the hold-out
    test set and the external groups. They are on the map so that the picture
    is the whole measured space, and they take no part in placing anything.
    """
    coords_path = os.path.join(bundle_dir, "tsne.npz")
    if not os.path.isfile(coords_path):
        return None
    arrays = np.load(coords_path)
    extra = None
    if "extra_coords" in arrays.files and len(arrays["extra_coords"]):
        extra = dict(coords=arrays["extra_coords"].astype(float),
                     name=arrays["extra_name"].astype(str),
                     observed=arrays["extra_observed"].astype(float))
    info_path = os.path.join(bundle_dir, "tsne.json")
    info = {}
    if os.path.isfile(info_path):
        with open(info_path, encoding="utf-8") as handle:
            info = json.load(handle)
    return dict(coords=arrays["coords"].astype(float), extra=extra, info=info)


def query_fingerprints(smiles_list, features):
    """ECFP4 of the query compounds, generated exactly as during training."""
    std = fz.standardize(smiles_list,
                         strip_counterions=features.get("strip_counterions", True))
    ok = std["ok"].to_numpy()
    n_bits = features["ecfp"]["n_bits"]
    fp = np.zeros((len(std), n_bits), dtype=np.uint8)
    if ok.any():
        fp[ok] = fz.ecfp(std.loc[ok, "mol"].tolist(), features)
    return fp, ok, std


def place(fp_query, bundle, chart_map, k=5):
    """Positions query compounds on the training map.

    Returns xy (n, 2), neighbour indices (n, k), neighbour similarities (n, k)
    and a mask marking the compounds that could be placed at all. A compound
    sharing no bits with any training molecule is not placed: averaging
    zero-similarity neighbours would drop it in the middle of the map and make
    it look typical, which is the opposite of the truth.
    """
    coords = chart_map["coords"]
    reference_fp = bundle["reference_fp"]
    n = len(fp_query)
    k = int(min(k, len(reference_fp)))

    _, _, idx = fz.tanimoto_neighbours(fp_query, reference_fp, k=k)
    sims = np.take_along_axis(_similarity_matrix(fp_query, reference_fp), idx, axis=1)

    weights = np.power(np.clip(sims, 0.0, 1.0), SHARPNESS)
    total = weights.sum(axis=1)
    placed = total > 0
    xy = np.full((n, 2), np.nan)
    if placed.any():
        w = weights[placed] / total[placed][:, None]
        xy[placed] = np.einsum("ij,ijk->ik", w, coords[idx[placed]])
    return xy, idx, sims, placed


def _similarity_matrix(fp_query, fp_ref):
    a = np.asarray(fp_query, dtype=np.float32)
    b = np.asarray(fp_ref, dtype=np.float32)
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def neighbours_within(fp_query, bundle, allowed, k=5):
    rows = np.flatnonzero(np.asarray(allowed, dtype=bool))
    n = len(fp_query)
    k = int(min(k, len(rows)))
    if k == 0:
        return (np.zeros((n, 0), dtype=int), np.zeros((n, 0), dtype=float))
    sims = _similarity_matrix(fp_query, np.asarray(bundle["reference_fp"])[rows])
    order = np.argsort(-sims, axis=1)[:, :k]
    return rows[order], np.take_along_axis(sims, order, axis=1)

def neighbour_frame(names, idx, sims, reference, unit="units"):
    """Long table: one row per (query, neighbour) pair, most similar first."""
    ref_name = reference["Name"].astype(str).to_numpy()
    ref_obs = reference["observed"].to_numpy(float)
    ref_smiles = (reference["flat_SMILES"].astype(str).to_numpy()
                  if "flat_SMILES" in reference.columns
                  else np.array([""] * len(reference)))
    #  Percent bound where the bundle carries the measured column; it reads
    #  more easily than a log constant and it costs one column.
    ref_percent = (reference["observed_percent"].to_numpy(float)
                   if "observed_percent" in reference.columns else None)
    rows = []
    for i, name in enumerate(names):
        order = np.argsort(-sims[i])
        for rank, j in enumerate(order, start=1):
            ref_row = int(idx[i, j])
            row = {
                "query": str(name),
                "rank": rank,
                "ref_row": ref_row,
                "training compound": ref_name[ref_row],
                "similarity (Tanimoto)": float(sims[i, j]),
                f"measured ({unit})": ref_obs[ref_row],
            }
            if ref_percent is not None:
                row["measured (% bound)"] = ref_percent[ref_row]
            row["SMILES"] = ref_smiles[ref_row]
            rows.append(row)
    return pd.DataFrame(rows)


def hover_text(names, sims, idx, reference, predicted, flags, unit,
               neighbours=False):

    ref_name = reference["Name"].astype(str).to_numpy()
    ref_obs = reference["observed"].to_numpy(float)
    out = []
    for i, name in enumerate(names):
        lines = [f"<b>{name}</b>"]
        if np.isfinite(predicted[i]):
            lines.append(f"predicted {predicted[i]:.2f} {unit}")
        lines.append(f"status: {flags[i]}")
        if neighbours:
            order = np.argsort(-sims[i])
            lines.append("<br>5 nearest training compounds "
                         "(1.00 = identical, 0.00 = nothing in common):")
            for j in order:
                ref_row = int(idx[i, j])
                lines.append(f"&nbsp;&nbsp;{sims[i, j]:.3f} &nbsp; "
                             f"{ref_name[ref_row]} ({ref_obs[ref_row]:.2f})")
        out.append("<br>".join(lines))
    return out
