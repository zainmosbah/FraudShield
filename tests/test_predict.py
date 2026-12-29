# -*- coding: utf-8 -*-
"""Inference API tests: loading, validation, probabilities and decisions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DEFAULT_CONFIG, FEATURES, TARGET
from src.data import DataValidationError
from src.predict import FraudPredictor, ModelBundleError, risk_level


def test_predictor_loads_bundle_and_metadata(trained_predictor):
    assert trained_predictor.threshold > 0
    assert trained_predictor.features == FEATURES
    assert "model_label" in trained_predictor.metadata
    assert 0 <= trained_predictor.metrics["pr_auc"] <= 1


def test_predict_single_transaction_returns_valid_probability(trained_predictor, toy_transactions):
    row = toy_transactions.iloc[0].to_dict()
    result = trained_predictor.predict_one(row)
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["decision"] in {"FRAUD", "LEGITIMATE"}
    assert result["risk_level"] in {"Low", "Suspicious", "Fraud"}
    assert result["threshold_used"] == trained_predictor.threshold


def test_threshold_override_is_respected(trained_predictor, toy_transactions):
    scores = trained_predictor.predict(toy_transactions)["fraud_probability"].to_numpy()
    mask = (scores > 0.02) & (scores < 0.98)
    if mask.any():
        row = toy_transactions.iloc[int(np.argmax(mask))].to_dict()
        prob = float(scores[int(np.argmax(mask))])
    else:
        # Fall back to a real held-out transaction with an interior score.
        path = DEFAULT_CONFIG.reports_dir / "final_test_predictions.csv"
        if not path.exists():
            pytest.skip("No interior-probability transaction available.")
        held_out = pd.read_csv(path)
        interior = (held_out["fraud_probability"] > 0.02) & (
            held_out["fraud_probability"] < 0.98
        )
        if not interior.any():
            pytest.skip("No interior-probability transaction available.")
        chosen = held_out[interior].iloc[0]
        row = chosen[FEATURES].to_dict()
        prob = float(chosen["fraud_probability"])

    low = trained_predictor.predict_one(row, threshold=max(prob - 0.02, 0.0))
    high = trained_predictor.predict_one(row, threshold=min(prob + 0.02, 1.0))
    assert low["decision"] == "FRAUD"
    assert high["decision"] == "LEGITIMATE"
    assert low["fraud_probability"] == high["fraud_probability"]
    with pytest.raises(ValueError):
        trained_predictor.predict_one(row, threshold=1.5)


def test_predict_batch_preserves_rows_and_columns(trained_predictor, toy_transactions):
    batch = toy_transactions.copy()
    batch[TARGET] = [0, 1, 0, 1, 0, 1, 0, 0][: len(batch)]
    scored = trained_predictor.predict(batch)
    assert len(scored) == len(batch)
    assert TARGET in scored.columns
    assert {"fraud_probability", "decision", "risk_level"}.issubset(scored.columns)
    assert scored["fraud_probability"].between(0, 1).all()
    # Original row order is preserved.
    assert np.allclose(scored["Amount"].to_numpy(), batch["Amount"].to_numpy())


def test_predict_does_not_mutate_input(trained_predictor, toy_transactions):
    batch = toy_transactions.copy(deep=True)
    trained_predictor.predict(batch)
    pd.testing.assert_frame_equal(batch, toy_transactions)


def test_missing_columns_raise(trained_predictor, toy_transactions):
    broken = toy_transactions.drop(columns=["V4"])
    with pytest.raises(DataValidationError, match="Missing required columns"):
        trained_predictor.predict(broken)
    with pytest.raises(DataValidationError):
        trained_predictor.predict_one({"Time": 0.0, "Amount": 10.0})


def test_negative_amount_raise(trained_predictor, toy_transactions):
    broken = toy_transactions.copy()
    broken.loc[0, "Amount"] = -1.0
    with pytest.raises(DataValidationError):
        trained_predictor.predict(broken)


def test_missing_bundle_raises(tmp_path):
    with pytest.raises(ModelBundleError):
        FraudPredictor.from_file(tmp_path / "does_not_exist.joblib")


def test_risk_level_bands():
    assert risk_level(0.9, 0.5) == "Fraud"
    assert risk_level(0.3, 0.5) == "Suspicious"
    assert risk_level(0.01, 0.5) == "Low"


def test_explain_returns_feature_contributions_or_none(trained_predictor, toy_transactions):
    explanation = trained_predictor.explain(toy_transactions.iloc[0].to_dict())
    if explanation is not None:
        assert {"feature", "value", "shap_contribution", "direction"}.issubset(explanation)
        assert len(explanation) <= 8
