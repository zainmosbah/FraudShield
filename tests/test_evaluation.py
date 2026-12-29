# -*- coding: utf-8 -*-
"""Metric, threshold and cost-selection tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.evaluation import (
    classification_metrics,
    cost_scenario_table,
    find_best_f1_threshold,
    select_threshold_by_cost,
    threshold_table,
)


def test_classification_metrics_toy_confusion_matrix():
    y_true = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.4, 0.6, 0.9])
    metrics = classification_metrics(y_true, proba, threshold=0.7, cost_fn=10, cost_fp=1)
    assert metrics["TP"] == 1
    assert metrics["FN"] == 1
    assert metrics["FP"] == 0
    assert metrics["TN"] == 2
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 2 / 3
    assert metrics["total_cost"] == 10
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_accuracy_trap_dummy_has_high_accuracy_zero_recall():
    y_true = np.zeros(1000, dtype=int)
    y_true[:2] = 1
    proba = np.zeros(1000)  # always legitimate
    metrics = classification_metrics(y_true, proba, threshold=0.5)
    assert metrics["accuracy"] == 0.998
    assert metrics["recall"] == 0.0
    assert metrics["TP"] == 0
    assert metrics["FN"] == 2


def test_threshold_selection_minimises_cost():
    rng = np.random.RandomState(0)
    y_true = np.concatenate([np.zeros(95, dtype=int), np.ones(5, dtype=int)])
    proba = np.concatenate([rng.uniform(0, 0.4, 95), rng.uniform(0.6, 1.0, 5)])
    config = Config()
    table = threshold_table(y_true, proba, config)
    threshold, _ = select_threshold_by_cost(table)
    best = table[table["threshold"] == threshold].iloc[0]
    assert best["cost"] == table["cost"].min()
    # With perfectly separable scores, the cheapest threshold catches every fraud.
    assert best["FN"] == 0


def test_threshold_table_columns_and_monotonic_tradeoff():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    proba = np.array([0.05, 0.2, 0.35, 0.7, 0.9, 0.95])
    config = Config()
    table = threshold_table(y_true, proba, config)
    assert {"threshold", "precision", "recall", "f1", "FP", "FN", "cost"}.issubset(table)
    assert table["threshold"].is_monotonic_increasing
    # Very low threshold => catches all fraud (recall 1) but may add false positives.
    assert table.iloc[0]["recall"] == 1.0
    # Very high threshold => no fraud caught.
    assert table.iloc[-1]["recall"] == 0.0


def test_cost_scenarios_move_threshold_up_when_false_alarms_get_expensive():
    y_true = np.concatenate([np.zeros(100, dtype=int), np.ones(10, dtype=int)])
    rng = np.random.RandomState(1)
    proba = np.concatenate([rng.uniform(0, 0.7, 100), rng.uniform(0.3, 1.0, 10)])
    config = Config()
    table = cost_scenario_table(y_true, proba, config, scenarios=((10, 1), (1, 10)))
    assert len(table) == 2
    assert table.loc[0, "optimal_threshold"] <= table.loc[1, "optimal_threshold"]


def test_best_f1_threshold_is_in_unit_interval():
    y_true = np.array([0, 0, 1, 1])
    proba = np.array([0.05, 0.4, 0.6, 0.95])
    threshold = find_best_f1_threshold(y_true, proba)
    assert 0.0 <= threshold <= 1.0
