# -*- coding: utf-8 -*-
"""Inference helpers used by the Streamlit app, tests and CLI demos.

The persisted bundle contains everything needed to reproduce a prediction:
the fitted preprocessing + model pipeline, the cost-optimised threshold, the
feature list and training metadata.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from .config import FEATURES, Config, DEFAULT_CONFIG
from .data import DataValidationError, validate_transactions
from .explainability import explain_transaction

LOGGER = logging.getLogger(__name__)

RISK_LEVELS = ("Low", "Suspicious", "Fraud")


class ModelBundleError(RuntimeError):
    """Raised when a model bundle is missing or malformed."""


def risk_level(probability: float, threshold: float) -> str:
    """Human-readable risk band derived from the calibrated decision threshold."""
    if probability >= threshold:
        return "Fraud"
    if probability >= threshold * 0.5:
        return "Suspicious"
    return "Low"


class FraudPredictor:
    """Load a serialized model bundle and score new transactions."""

    def __init__(self, bundle: Dict[str, Any]):
        required = {"model", "threshold", "features"}
        missing = required - set(bundle)
        if missing:
            raise ModelBundleError(f"Model bundle is missing keys: {sorted(missing)}")
        self.bundle = bundle
        self.model = bundle["model"]
        self.threshold = float(bundle["threshold"])
        self.features = list(bundle["features"])
        if self.features != FEATURES:
            LOGGER.warning("Bundle feature order differs from the canonical order.")
        if not hasattr(self.model, "predict_proba"):
            raise ModelBundleError("The serialized model does not expose predict_proba.")

    # ------------------------------------------------------------------
    @classmethod
    def from_file(cls, path: Optional[str | Path] = None) -> "FraudPredictor":
        path = Path(path) if path is not None else DEFAULT_CONFIG.model_path
        if not path.exists():
            raise ModelBundleError(
                f"Model file not found: {path}. Run `python run_pipeline.py` first."
            )
        try:
            bundle = joblib.load(path)
        except Exception as exc:  # corrupted / incompatible pickle
            raise ModelBundleError(f"Could not load model bundle: {exc}") from exc
        return cls(bundle)

    # ------------------------------------------------------------------
    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self.bundle.get("metadata", {}))

    @property
    def metrics(self) -> Dict[str, Any]:
        return dict(self.bundle.get("test_metrics", {}))

    def _prepare(self, transactions: pd.DataFrame) -> pd.DataFrame:
        validated = validate_transactions(transactions, require_target=False)
        return validated[self.features]

    def predict_proba(self, transactions: pd.DataFrame) -> np.ndarray:
        """Return the fraud probability for every row."""
        X = self._prepare(transactions)
        proba = np.asarray(self.model.predict_proba(X), dtype=float)
        if proba.ndim != 2 or proba.shape[1] != 2:
            raise ModelBundleError("Unexpected predict_proba output shape.")
        return proba[:, 1]

    def predict(
        self,
        transactions: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Score transactions and append probability, decision and risk band.

        The original columns are preserved so callers can compare predictions
        with a ground-truth ``Class`` column when available.
        """
        thr = float(self.threshold if threshold is None else threshold)
        if not 0.0 <= thr <= 1.0:
            raise ValueError("Threshold must be in [0, 1].")
        proba = self.predict_proba(transactions)
        out = transactions.copy().reset_index(drop=True)
        out["fraud_probability"] = np.round(proba, 6)
        out["decision"] = np.where(proba >= thr, "FRAUD", "LEGITIMATE")
        out["risk_level"] = [risk_level(p, thr) for p in proba]
        out["threshold_used"] = thr
        return out

    def predict_one(
        self, transaction: Dict[str, float], threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """Score a single transaction dictionary (used by the app and tests)."""
        missing = [c for c in self.features if c not in transaction]
        if missing:
            raise DataValidationError(f"Missing feature fields: {missing}")
        row = pd.DataFrame([{c: transaction[c] for c in self.features}])
        result = self.predict(row, threshold=threshold).iloc[0].to_dict()
        return result

    # ------------------------------------------------------------------
    def explain(
        self, transaction: Dict[str, float], top_n: int = 8
    ) -> Optional[pd.DataFrame]:
        """Local SHAP contributions for one transaction (tree models only)."""
        row = pd.DataFrame([{c: transaction[c] for c in self.features}])
        return explain_transaction(self.model, self.features, row, top_n=top_n)

    def model_summary(self) -> pd.DataFrame:
        meta = self.metadata
        rows = [
            ("Model", meta.get("model_label", "unknown")),
            ("Imbalance strategy", meta.get("strategy", "unknown")),
            ("Decision threshold", f"{self.threshold:.3f}"),
            ("Training rows", meta.get("train_rows", "unknown")),
            ("Fraud prevalence (train)", meta.get("train_fraud_rate", "unknown")),
            ("Test PR-AUC", round(float(self.metrics.get("pr_auc", np.nan)), 4)),
            ("Test Recall", round(float(self.metrics.get("recall", np.nan)), 4)),
            ("Test Precision", round(float(self.metrics.get("precision", np.nan)), 4)),
        ]
        return pd.DataFrame(rows, columns=["Property", "Value"])


def load_predictor(path: Optional[str | Path] = None) -> FraudPredictor:
    """Convenience loader."""
    return FraudPredictor.from_file(path)


def sample_transaction(predictor: FraudPredictor, kind: str = "legitimate") -> Dict[str, float]:
    """Build a demo transaction from the saved sample file when available.

    Falls back to a neutral all-zero transaction (Time=0, Amount=0, V=0) if the
    sample artifact does not exist yet.
    """
    sample_path = DEFAULT_CONFIG.samples_dir / "sample_transactions.csv"
    if sample_path.exists():
        samples = pd.read_csv(sample_path)
        if kind == "fraud" and "Class" in samples.columns:
            subset = samples[samples["Class"] == 1]
        elif kind == "fraud":
            subset = samples.tail(1)
        else:
            subset = samples[samples["Class"] == 0] if "Class" in samples.columns else samples.head(1)
        if len(subset):
            row = subset.iloc[0]
            return {c: float(row[c]) for c in predictor.features}
    return {c: 0.0 for c in predictor.features}
