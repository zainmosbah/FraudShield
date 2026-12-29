# -*- coding: utf-8 -*-
"""Consistency checks between the offline evaluation and the deployed predictor.

These tests are the automated version of the guide's "live demo must match the
offline test" requirement: the saved test predictions are recomputed through the
same inference API used by the Streamlit app and must match within rounding.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, TARGET, DEFAULT_CONFIG
from src.evaluation import classification_metrics

REPORTS = DEFAULT_CONFIG.reports_dir


@pytest.fixture(scope="session")
def offline_predictions() -> pd.DataFrame:
    path = REPORTS / "final_test_predictions.csv"
    if not path.exists():
        pytest.skip("Run the pipeline first to generate final_test_predictions.csv")
    return pd.read_csv(path)


def test_saved_predictions_have_expected_columns(offline_predictions):
    assert {*FEATURES, TARGET, "fraud_probability", "decision"}.issubset(
        offline_predictions.columns
    )
    assert offline_predictions["fraud_probability"].between(0, 1).all()
    assert set(offline_predictions["decision"].unique()).issubset({"FRAUD", "LEGITIMATE"})


def test_live_predictor_matches_offline_predictions(trained_predictor, offline_predictions):
    sample = offline_predictions.sample(200, random_state=11)
    live = trained_predictor.predict(sample[FEATURES])
    max_diff = np.max(
        np.abs(live["fraud_probability"].to_numpy() -
               sample["fraud_probability"].to_numpy())
    )
    assert max_diff < 2e-6
    assert (live["decision"].to_numpy() == sample["decision"].to_numpy()).all()


def test_recomputed_metrics_match_saved_final_metrics(offline_predictions, trained_predictor):
    path = REPORTS / "final_model_metrics.csv"
    if not path.exists():
        pytest.skip("final_model_metrics.csv not found")
    saved = pd.read_csv(path).iloc[0].to_dict()
    recomputed = classification_metrics(
        offline_predictions[TARGET].astype(int),
        offline_predictions["fraud_probability"].to_numpy(),
        threshold=float(trained_predictor.threshold),
        cost_fn=float(saved["cost_fn"]),
        cost_fp=float(saved["cost_fp"]),
    )
    for key in ("precision", "recall", "f1", "pr_auc", "roc_auc", "TP", "FP", "FN", "TN"):
        # Saved probabilities are rounded to 6 decimals, so AUCs may differ slightly.
        assert float(saved[key]) == pytest.approx(float(recomputed[key]), abs=5e-4)


def test_results_json_is_internally_consistent(trained_predictor):
    path = REPORTS / "results.json"
    if not path.exists():
        pytest.skip("results.json not found")
    results = json.loads(path.read_text())
    final = results["final_test_metrics"]
    metrics = trained_predictor.metrics
    for key in ("precision", "recall", "f1", "pr_auc"):
        assert final[key] == pytest.approx(metrics[key], abs=1e-9)
    assert results["best_model"]["model_key"] == trained_predictor.metadata["model_key"]


def test_model_bundle_has_no_test_data_embedded(trained_predictor):
    """The bundle must be small enough to contain only model + metadata."""
    path = DEFAULT_CONFIG.model_path
    assert path.stat().st_size < 200 * 1024 * 1024
    payload = trained_predictor.bundle
    assert "test_rows" in payload["metadata"]
    assert "X_test" not in payload
    assert "sample_transactions" not in payload
