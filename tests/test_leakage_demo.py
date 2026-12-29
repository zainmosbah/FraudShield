# -*- coding: utf-8 -*-
"""The leakage demonstration must actually produce an inflated fraud rate."""
from __future__ import annotations

from src.config import Config
from src.leakage_demo import run_leakage_demo


def test_smote_before_split_inflates_test_prevalence(synthetic_df):
    config = Config(test_size=0.25, val_size=0.20)
    table, metrics = run_leakage_demo(synthetic_df, config)
    # The correct test prevalence is ~0.5-1%; the leaked test set is ~20%.
    assert metrics["test_fraud_rate"] > 0.10
    assert metrics["precision"] > 0.5
    assert len(table) == 1
