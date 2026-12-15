# logKHSA predictor

Streamlit app for predicting binding to human serum albumin (logKHSA) from
structure, built on the consensus QSRR model described in the accompanying
manuscript. Same applicability-domain reporting as the CHI IAM predictor, with
the HSA model behind it.

## What the model is

A weighted consensus of six members, one per descriptor block plus a graph
neural network, with weights learned on out-of-fold predictions only:

| member | weight |
| --- | --- |
| GIN (ensemble of 5) | 0.433 |
| RDKit 2D descriptors, CatBoost | 0.330 |
| Mordred 2D descriptors, LightGBM | 0.143 |
| FCFP4 counts, CatBoost | 0.095 |
| ECFP4 counts, LightGBM | 0.000 |
| atom pairs + torsions, CatBoost | 0.000 |

Performance: nested 5x5 cross-validation R2 0.792 / RMSE 0.392; scaffold-split
hold-out test (167 compounds) R2 0.806 / RMSE 0.283; external validation by
time splitting (163 compounds) R2 0.751 / RMSE 0.276.

Every number the app shows comes from the bundle in `models/`, so a second
endpoint means a second bundle, not a second app.

## Layout

```
app.py              input tabs and the results table
space_view.py       chemical-space map (t-SNE) and the neighbour table
iam_core/
  predict.py        bundle loading and prediction
  featurize.py      descriptors and fingerprints, block by block
  graph.py          the GIN architecture and its five checkpoints
  ad.py             applicability domain, as percentiles of the training set
  space.py          placing a query on the t-SNE map
  naming.py         which training compounds may be named on screen
  units.py          logKHSA -> percent bound
  draw.py           2D depiction
smoke_test.py       checks a bundle against the contract iam_core expects
models/             the exported model bundle (not in this repository)
```

## Running it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

On Linux the depiction needs `libxrender1` and `libxext6` (`packages.txt`
installs them on Streamlit Community Cloud).

## The bundle

`models/HSA_logKHSA_consensus_v2` is exported from the modelling notebook and
is not kept in this repository. Copy it in, then check it:

```bash
python smoke_test.py
```

The bundle records the library versions it was built with in its own
`requirements.txt`; the pins at the top level of the repository must match
them, or `joblib.load` will warn and the predictions are no longer the
published ones.

## What the app does not show

The training set holds in-house candidate series alongside published
reference substances. Those compounds stay in the model and appear on the map
and in the neighbour table, with their similarity and their measured value,
but without a name and without a structure. Which compounds may be named comes
from `drugs.json` in the bundle, not from a guess about the name. The measured
compounds themselves are not browsable here: they belong to the manuscript and
its supplement.
