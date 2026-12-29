# -*- coding: utf-8 -*-
"""Data loading, validation, cleaning and leakage-free splitting tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES, TARGET, Config
from src.data import (
    DataValidationError,
    clean_dataset,
    dataset_overview,
    load_dataset,
    split_dataset,
    time_based_split,
    validate_transactions,
)


def test_validate_accepts_expected_schema(synthetic_df):
    validated = validate_transactions(synthetic_df, require_target=True)
    assert list(validated.columns) == [*FEATURES, TARGET]
    assert validated[TARGET].isin([0, 1]).all()


def test_validate_rejects_missing_columns(synthetic_df):
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_transactions(synthetic_df.drop(columns=["V3"]), require_target=True)


def test_validate_rejects_non_numeric_amount(synthetic_df):
    broken = synthetic_df.copy()
    broken["Amount"] = broken["Amount"].astype(object)
    broken.loc[broken.index[0], "Amount"] = "not-a-number"
    with pytest.raises(DataValidationError, match="non-numeric"):
        validate_transactions(broken, require_target=True)


def test_validate_rejects_negative_amount(synthetic_df):
    broken = synthetic_df.copy()
    broken.loc[broken.index[0], "Amount"] = -5.0
    with pytest.raises(DataValidationError, match="non-negative"):
        validate_transactions(broken, require_target=True)


def test_validate_rejects_bad_labels(synthetic_df):
    broken = synthetic_df.copy()
    broken.loc[broken.index[0], TARGET] = 2
    with pytest.raises(DataValidationError, match="only 0/1"):
        validate_transactions(broken, require_target=True)


def test_validate_rejects_nan(synthetic_df):
    broken = synthetic_df.copy()
    broken.loc[broken.index[0], "V1"] = np.nan
    with pytest.raises(DataValidationError, match="Non-finite"):
        validate_transactions(broken, require_target=True)


def test_clean_removes_duplicates_without_mutating_input(synthetic_df):
    duplicated = pd.concat([synthetic_df, synthetic_df.head(20)], ignore_index=True)
    original_len = len(duplicated)
    cleaned, removed = clean_dataset(duplicated)
    assert removed == 20
    assert len(cleaned) == original_len - 20
    assert len(duplicated) == original_len  # input untouched
    assert not cleaned.duplicated().any()


def test_split_is_stratified_disjoint_and_deterministic():
    config = Config(data_file="unused.csv")
    rng = np.random.RandomState(0)
    n = 20_000
    df = pd.DataFrame(rng.normal(size=(n, 30)), columns=FEATURES)
    df["Amount"] = np.abs(df["Amount"])
    df["Time"] = np.arange(n, dtype=float)
    df[TARGET] = 0
    df.loc[rng.choice(n, 80, replace=False), TARGET] = 1

    split = split_dataset(df, config)
    split2 = split_dataset(df, config)
    assert len(split.X_train) + len(split.X_val) + len(split.X_test) == len(df)
    # Split sizes follow the configured fractions.
    assert abs(len(split.X_test) / len(df) - config.test_size) < 0.01
    assert abs(len(split.X_val) / len(df) - config.val_size) < 0.01
    # Different split objects have independent range indices; compare row content.
    pd.testing.assert_frame_equal(split.X_test, split2.X_test)
    pd.testing.assert_series_equal(split.y_test, split2.y_test)
    # Every split has a comparable fraud rate (stratification).
    rates = [
        split.y_train.mean(), split.y_val.mean(), split.y_test.mean()
    ]
    assert max(rates) - min(rates) < 0.01
    assert split.y_test.sum() > 0
    # No transaction row appears in two splits.
    hashes = [
        set(pd.util.hash_pandas_object(X, index=False)) for X in
        (split.X_train, split.X_val, split.X_test)
    ]
    assert hashes[0].isdisjoint(hashes[1])
    assert hashes[0].isdisjoint(hashes[2])
    assert hashes[1].isdisjoint(hashes[2])


def test_time_split_is_chronological(synthetic_df):
    train, val, test = time_based_split(synthetic_df, test_size=0.25, val_size=0.10)
    assert train["Time"].max() <= val["Time"].min()
    assert val["Time"].max() <= test["Time"].min()
    assert len(train) + len(val) + len(test) == len(synthetic_df)


def test_overview_contains_core_statistics(synthetic_df):
    overview = dataset_overview(synthetic_df)
    assert overview["rows"] == len(synthetic_df)
    assert overview["fraud"] == int(synthetic_df[TARGET].sum())
    assert 0 < overview["fraud_rate_%"] < 100
    assert "amount_mean_fraud" in overview


def test_load_dataset_real_file_if_available():
    config = Config()
    if not config.data_file.exists():
        pytest.skip("creditcard.csv not present")
    df, is_real = load_dataset(config)
    assert is_real is True
    assert df.shape[1] == 31
    assert set([*FEATURES, TARGET]).issubset(df.columns)
    # Original data must not be modified by loading.
    assert config.data_file.exists()
