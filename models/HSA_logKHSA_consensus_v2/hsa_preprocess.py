"""Preprocesor cech QSAR - definicja wspolna dla treningu i aplikacji.

Pipeline'y w bundlu sa piklowane przez referencje do tej klasy, wiec plik musi
byc identyczny po stronie notebooka i po stronie aplikacji. Nie zmieniac.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

F32_SAFE = 1e30


def _to_nan(X):
    return np.where(~np.isfinite(X) | (np.abs(X) > F32_SAFE), np.nan, X)


class QSARPreprocessor(BaseEstimator, TransformerMixin):
    """Deskryptory: inf -> NaN, odrzucenie kolumn z brakami, imputacja mediana
    z treningu, odrzucenie stalych, odrzucenie |r| >= corr_threshold.
    Fingerprinty: tylko stale bity."""

    def __init__(self, n_desc, feature_set="both", corr_threshold=0.85, max_nan_frac=0.0):
        self.n_desc = n_desc
        self.feature_set = feature_set
        self.corr_threshold = corr_threshold
        self.max_nan_frac = max_nan_frac

    def fit(self, X, y=None):
        if self.feature_set not in {"descriptors_only", "both"}:
            raise ValueError(f"Unknown feature_set: {self.feature_set!r}")
        X = np.asarray(X, dtype=float)
        Xd = _to_nan(X[:, :self.n_desc])
        keep = np.isnan(Xd).mean(axis=0) <= self.max_nan_frac
        Xd_k = Xd[:, keep]
        medians = np.nanmedian(Xd_k, axis=0) if Xd_k.shape[1] else np.array([])
        medians = np.where(np.isnan(medians), 0.0, medians)
        Xd_i = np.where(np.isnan(Xd_k), medians, Xd_k)
        non_const = Xd_i.std(axis=0) > 0
        Xd_i = Xd_i[:, non_const]
        corr_keep = np.ones(Xd_i.shape[1], dtype=bool)
        if self.corr_threshold is not None and Xd_i.shape[1] > 1:
            c = np.abs(np.nan_to_num(np.corrcoef(Xd_i, rowvar=False)))
            corr_keep = ~(np.triu(c, k=1) >= self.corr_threshold).any(axis=0)
        idx_all = np.where(keep)[0][non_const][corr_keep]
        self.desc_columns_ = idx_all
        self.desc_medians_ = medians[non_const][corr_keep]
        if self.feature_set == "both":
            self.fp_columns_ = np.where(X[:, self.n_desc:].std(axis=0) > 0)[0]
        else:
            self.fp_columns_ = np.array([], dtype=int)
        self.n_features_out_ = len(self.desc_columns_) + len(self.fp_columns_)
        if self.n_features_out_ == 0:
            raise ValueError("No features remain after preprocessing this training fold.")
        self.n_desc_out_ = len(self.desc_columns_)
        self.n_fp_out_ = len(self.fp_columns_)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        Xd = _to_nan(X[:, :self.n_desc])[:, self.desc_columns_]
        Xd = np.where(np.isnan(Xd), self.desc_medians_, Xd)
        if len(self.fp_columns_):
            return np.hstack([Xd, X[:, self.n_desc:][:, self.fp_columns_]])
        return Xd
