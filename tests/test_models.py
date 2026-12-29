# -*- coding: utf-8 -*-
"""Model registry and imbalance-pipeline tests."""
from __future__ import annotations

import numpy as np

from src.imbalance import STRATEGIES, get_strategy
from src.models import (
    CANDIDATES,
    available_candidates,
    build_pipeline,
    cross_validate_candidate,
)
from src.preprocessing import extract_classifier


def test_required_algorithms_and_strategies_are_registered():
    algorithms = {c.algorithm for c in CANDIDATES.values()}
    assert {"logistic", "random_forest", "xgboost", "lightgbm", "mlp"}.issubset(algorithms)
    assert {"none", "class_weight", "undersample", "smote"}.issubset(STRATEGIES)
    # At least 3 imbalance strategies and 4 model families are required by the guide.
    assert len({c.strategy for c in CANDIDATES.values()}) >= 4
    assert len(available_candidates()) >= 8


def test_class_weight_pipeline_sets_classifier_weights():
    candidate = available_candidates()["lr_class_weight"]
    pipeline = build_pipeline(candidate, 42, None)
    classifier = extract_classifier(pipeline)
    assert classifier.class_weight == "balanced"
    assert get_strategy(candidate.strategy).uses_class_weight


def test_sampler_is_part_of_imblearn_pipeline():
    candidate = available_candidates()["lr_undersample"]
    pipeline = build_pipeline(candidate, 42, None)
    assert "sampler" in pipeline.named_steps
    assert pipeline.named_steps["sampler"].__class__.__name__ == "RandomUnderSampler"


def test_pipeline_fit_predict_and_cv_on_small_data(synthetic_df):
    candidate = available_candidates()["lr_undersample"]
    X = synthetic_df.drop(columns="Class").head(2_000)
    y = synthetic_df["Class"].head(2_000)
    pipeline = build_pipeline(candidate, 42, y)
    pipeline.fit(X, y)
    proba = pipeline.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    from src.config import Config

    config = Config(cv_folds=2)
    result = cross_validate_candidate(candidate, {}, X, y, config)
    assert result["pipeline"] is not None
    assert len(result["cv_scores"]["test_average_precision"]) == 2


def test_smote_pipeline_keeps_prediction_rows_unchanged(synthetic_df):
    candidate = available_candidates()["lr_smote"]
    X = synthetic_df.drop(columns="Class").head(1_500)
    y = synthetic_df["Class"].head(1_500)
    if y.sum() < 10:
        return  # not enough minority rows for a meaningful smoke test
    pipeline = build_pipeline(candidate, 42, y)
    pipeline.fit(X, y)
    proba = pipeline.predict_proba(X)
    assert len(proba) == len(X)


def test_tree_pipeline_exposes_feature_importance(synthetic_df):
    candidate = available_candidates()["rf_undersample"]
    X = synthetic_df.drop(columns="Class").head(1_000)
    y = synthetic_df["Class"].head(1_000)
    pipeline = build_pipeline(candidate, 42, y)
    pipeline.set_params(classifier__n_estimators=20)
    pipeline.fit(X, y)
    classifier = extract_classifier(pipeline)
    assert hasattr(classifier, "feature_importances_")
    assert len(classifier.feature_importances_) == 33  # 30 raw + 3 engineered
