# -*- coding: utf-8 -*-
"""Leakage-free preprocessing and feature engineering.

Raw inputs are the 30 Kaggle transaction columns.  The transformer adds three
domain-motivated features:

* ``hour_sin`` / ``hour_cos`` - cyclical position inside the 24h cycle derived
  from ``Time`` (avoids the artificial discontinuity between 23:59 and 00:00),
* ``amount_log`` - ``log1p(Amount)`` to reduce the extreme skew of transaction
  amounts.

``Time``, ``Amount`` and ``amount_log`` are standardised using statistics
learned on the training data only.  The V1..V28 PCA components are already on
comparable scales, so they are passed through unchanged.  The transformer lives
inside the model pipeline and is therefore re-fitted on every cross-validation
training fold - never on validation or test data.

V1..V28 are anonymised PCA components; no commercial meaning is attached to
them anywhere in this project.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .config import FEATURES

SCALE_COLUMNS: Sequence[str] = ("Time", "Amount", "amount_log")
ENGINEERED_FEATURES: Sequence[str] = ("hour_sin", "hour_cos", "amount_log")


class ColumnStandardScaler(BaseEstimator, TransformerMixin):
    """Engineer time/amount features, scale selected columns, keep all columns.

    The output preserves a deterministic column order (raw columns first, then
    engineered columns), which makes feature importance and SHAP attribution
    straightforward.
    """

    def __init__(
        self,
        columns: Iterable[str] = SCALE_COLUMNS,
        engineer: bool = True,
    ):
        self.columns = columns
        self.engineer = engineer

    # ------------------------------------------------------------------
    @staticmethod
    def _add_features(X: pd.DataFrame) -> pd.DataFrame:
        out = X[FEATURES].copy()
        seconds_in_day = 86_400.0
        phase = 2.0 * np.pi * (out["Time"].to_numpy(dtype=float) % seconds_in_day) / seconds_in_day
        out["hour_sin"] = np.sin(phase)
        out["hour_cos"] = np.cos(phase)
        out["amount_log"] = np.log1p(out["Amount"].to_numpy(dtype=float))
        return out

    def fit(self, X: pd.DataFrame, y=None) -> "ColumnStandardScaler":
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=list(FEATURES))
        missing = [c for c in FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing raw transaction columns: {missing}")
        engineered = self._add_features(X) if self.engineer else X[list(FEATURES)].copy()
        self.engineered_feature_names_ = list(engineered.columns)
        self.scale_columns_ = [c for c in self.columns if c in engineered.columns]
        self.scaler_ = StandardScaler()
        self.scaler_.fit(engineered[self.scale_columns_].to_numpy(dtype=float))
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "scaler_")
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=list(FEATURES))
        missing = [c for c in FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing raw transaction columns at transform time: {missing}")
        engineered = self._add_features(X) if self.engineer else X[list(FEATURES)].copy()
        out = engineered[self.engineered_feature_names_].to_numpy(dtype=float, copy=True)
        idx = [self.engineered_feature_names_.index(c) for c in self.scale_columns_]
        out[:, idx] = self.scaler_.transform(out[:, idx])
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(self.engineered_feature_names_, dtype=object)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "scaler_")
        out = np.asarray(X, dtype=float).copy()
        idx = [self.engineered_feature_names_.index(c) for c in self.scale_columns_]
        out[:, idx] = self.scaler_.inverse_transform(out[:, idx])
        return out


def build_preprocessor(engineer: bool = True) -> ColumnStandardScaler:
    """Return a fresh, unfitted preprocessing transformer."""
    return ColumnStandardScaler(columns=SCALE_COLUMNS, engineer=engineer)


def extract_classifier(pipeline) -> object:
    """Return the final estimator from an imblearn/sklearn pipeline."""
    if hasattr(pipeline, "named_steps"):
        steps = pipeline.named_steps
        for name in ("classifier", "model", "clf", "estimator"):
            if name in steps:
                return steps[name]
        return list(steps.values())[-1]
    return pipeline


def transform_features(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Apply the preprocessing step of a fitted pipeline to raw features."""
    if hasattr(pipeline, "named_steps") and "preprocessor" in pipeline.named_steps:
        return pipeline.named_steps["preprocessor"].transform(X)
    return np.asarray(X, dtype=float)


def feature_names_of(pipeline) -> list[str]:
    """Return transformed feature names in output order."""
    if hasattr(pipeline, "named_steps") and "preprocessor" in pipeline.named_steps:
        return list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    if hasattr(pipeline, "get_feature_names_out"):
        return list(pipeline.get_feature_names_out())
    return []
