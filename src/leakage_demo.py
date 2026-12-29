# -*- coding: utf-8 -*-
"""Educational data-leakage demonstration.

The guide explicitly asks students to reproduce the classic mistake of applying
SMOTE *before* the train/test split, observe inflated metrics, and then explain
why the correct pipeline only resamples training folds.  This module runs that
experiment on a copy of the data and never touches the main split or model.
"""
from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .config import FEATURES, TARGET, Config
from .evaluation import classification_metrics

LOGGER = logging.getLogger(__name__)


def run_leakage_demo(df: pd.DataFrame, config: Config) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Resample before splitting and return the (inflated) leakage metrics."""
    X = df[FEATURES].reset_index(drop=True)
    y = df[TARGET].reset_index(drop=True)
    LOGGER.info("Running SMOTE-before-split leakage demonstration ...")

    sampler = SMOTE(sampling_strategy=0.2, k_neighbors=5, random_state=config.seed)
    X_resampled, y_resampled = sampler.fit_resample(X, y)
    X_train, X_test, y_train, y_test = train_test_split(
        X_resampled, y_resampled, test_size=config.test_size,
        stratify=y_resampled, random_state=config.seed,
    )
    model = RandomForestClassifier(
        n_estimators=150, min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=config.seed,
    )
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(y_test, proba, threshold=0.5,
                                     cost_fn=config.cost_fn, cost_fp=config.cost_fp)
    metrics["test_fraud_rate"] = float(np.mean(y_test))
    metrics["test_rows"] = int(len(y_test))
    LOGGER.info(
        "Leakage demo (wrong): accuracy=%.4f precision=%.3f recall=%.3f f1=%.3f "
        "test fraud rate=%.1f%%",
        metrics["accuracy"], metrics["precision"], metrics["recall"],
        metrics["f1"], metrics["test_fraud_rate"] * 100,
    )
    table = pd.DataFrame([{
        "approach": "WRONG: SMOTE before split (leakage)",
        "test_fraud_rate_%": metrics["test_fraud_rate"] * 100,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "pr_auc": metrics["pr_auc"],
        "roc_auc": metrics["roc_auc"],
    }])
    return table, metrics
