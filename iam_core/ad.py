"""Applicability domain, reported as position in the training distribution.

Two measures, both calibrated on the training set as in Chung et al.,
J Cheminform 18:85 (2026): the mean Tanimoto similarity to the k nearest
training compounds, and the Mahalanobis distance in standardised descriptor
space. Instead of collapsing them into an in/out verdict, each is reported as
the percentile the compound occupies in the training distribution.

    Tc_percentile  2   ->  only 2% of training compounds have fewer close
                           neighbours than this one
    maha_percentile 97 ->  97% of the training set sits closer to the centre
                           of descriptor space than this one

The reader draws the line, not the code. Two further signals are reported
alongside: the spread of measured values among the nearest neighbours, and a
prediction landing outside the measured training range.
"""
import numpy as np

STATUS_ORDER = ["measured", "predicted", "invalid"]


def ordinal(value):
    """23 -> '23rd'. Percentyle trafiaja do zdania, wiec musza brzmiec po ludzku."""
    number = int(round(value))
    if 10 <= number % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def mahalanobis(descriptors, ad_model):
    """Distance of each row to the training centre, in standardised space.

    Descriptor values RDKit could not compute are set to the training mean,
    which contributes nothing to the distance; the alternative, dropping the
    compound, would hide it rather than describe it.
    """
    columns = ad_model["desc_columns"]
    kept = np.asarray(descriptors, dtype=float)[:, columns]
    z = (kept - ad_model["mean"]) / ad_model["scale"]
    z[~np.isfinite(z)] = 0.0
    squared = np.einsum("ij,jk,ik->i", z, ad_model["precision"], z)
    return np.sqrt(np.maximum(squared, 0.0))


def _percentile_of(values, reference):
    """Share of the reference distribution at or below each value, in percent."""
    reference = np.sort(np.asarray(reference, dtype=float))
    out = np.full(len(values), np.nan)
    finite = np.isfinite(values)
    if finite.any() and len(reference):
        out[finite] = 100.0 * np.searchsorted(
            reference, np.asarray(values)[finite], side="right") / len(reference)
    return out


def assess(predictions, tc_1nn, tc_5nn, neighbour_values, member_sd, meta,
           descriptors=None, ad_model=None):
    """Builds the applicability-domain columns for one batch of predictions.

    neighbour_values : (n_compounds, k) measured endpoint values of the k nearest
                       training compounds, in similarity order.
    ad_model         : contents of ad.npz plus ad.json. Without it the two
                       percentiles cannot be placed and come back empty.
    """
    predictions = np.asarray(predictions, dtype=float)
    tc_1nn = np.asarray(tc_1nn, dtype=float)
    tc_5nn = np.asarray(tc_5nn, dtype=float)
    neighbour_values = np.asarray(neighbour_values, dtype=float)
    n = len(predictions)
    valid = np.isfinite(predictions)
    rmse = float(meta["reference_rmse"])

    local_spread = np.full(n, np.nan)
    enough = np.isfinite(neighbour_values).sum(axis=1) > 1
    if enough.any():
        with np.errstate(invalid="ignore"):
            local_spread[enough] = np.nanstd(neighbour_values[enough], axis=1, ddof=1)
    nearest_value = neighbour_values[:, 0]

    distance = np.full(n, np.nan)
    tc_percentile = np.full(n, np.nan)
    maha_percentile = np.full(n, np.nan)
    if ad_model is not None:
        if descriptors is not None:
            rows = np.isfinite(np.asarray(descriptors, dtype=float)).any(axis=1)
            if rows.any():
                distance[rows] = mahalanobis(np.asarray(descriptors)[rows], ad_model)
        tc_percentile = _percentile_of(tc_5nn, ad_model["train_tc"])
        maha_percentile = _percentile_of(distance, ad_model["train_maha"])

    steep = np.greater(local_spread, 1.5 * rmse, out=np.zeros(n, bool),
                       where=np.isfinite(local_spread))
    out_of_range = np.zeros(n, dtype=bool)
    out_of_range[valid] = ((predictions[valid] < meta["y_min"])
                           | (predictions[valid] > meta["y_max"]))

    status = np.where(valid, "predicted", "invalid").astype(object)

    notes = []
    for i in range(n):
        if not valid[i]:
            notes.append("structure could not be parsed")
            continue
        advisory = []
        if np.isfinite(tc_percentile[i]):
            advisory.append(f"similarity at the {ordinal(tc_percentile[i])} "
                            f"percentile of the training set")
        if np.isfinite(maha_percentile[i]):
            advisory.append(f"descriptor distance at the "
                            f"{ordinal(maha_percentile[i])} percentile")
        if steep[i]:
            advisory.append(f"nearest training compounds differ by {local_spread[i]:.2f} "
                            f"{meta['unit']} - steep local relationship, a small "
                            f"structural change can move the value sharply")
        if out_of_range[i]:
            advisory.append(f"prediction outside the measured training range "
                            f"({meta['y_min']:.2f} to {meta['y_max']:.2f} {meta['unit']})")
        notes.append("; ".join(advisory))

    return dict(
        AD_flag=status,
        Tanimoto_1NN=tc_1nn,
        Tanimoto_5NN=tc_5nn,
        Tc_percentile=tc_percentile,
        mahalanobis=distance,
        mahalanobis_percentile=maha_percentile,
        nearest_observed=nearest_value,
        local_spread_5NN=local_spread,
        member_SD=np.asarray(member_sd, dtype=float),
        steep_local_relationship=steep,
        outside_training_range=out_of_range,
        AD_note=np.array(notes, dtype=object),
    )


def default_thresholds():
    """Kept for bundles exported before ad.npz existed; no longer used to judge."""
    return dict(tc_inside=0.50, tc_borderline=0.35, local_spread_factor=1.5)