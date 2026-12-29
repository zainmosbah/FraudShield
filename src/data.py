# -*- coding: utf-8 -*-
"""Data loading, validation, cleaning and splitting utilities.

The functions in this module deliberately keep the original dataset untouched.
Every transformation returns a new DataFrame (or an index) so the raw
``creditcard.csv`` file can always be rebuilt from Kaggle.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import EXPECTED_COLUMNS, FEATURES, TARGET, Config, V_FEATURES

LOGGER = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when the transaction data does not match the expected schema."""


@dataclass
class DatasetSplit:
    """Container for a leakage-free train/validation/test split."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    def summary(self) -> pd.DataFrame:
        """Return row counts and fraud rates for each split."""
        rows = []
        for name, X, y in (
            ("train", self.X_train, self.y_train),
            ("validation", self.X_val, self.y_val),
            ("test", self.X_test, self.y_test),
        ):
            rows.append(
                {
                    "split": name,
                    "rows": len(X),
                    "fraud": int(y.sum()),
                    "legitimate": int((y == 0).sum()),
                    "fraud_rate_%": round(float(y.mean()) * 100, 4),
                }
            )
        return pd.DataFrame(rows)


def validate_transactions(
    df: pd.DataFrame,
    *,
    require_target: bool = False,
    allow_extra_columns: bool = True,
) -> pd.DataFrame:
    """Validate a transactions DataFrame and return a clean numeric copy.

    Parameters
    ----------
    df:
        Input transactions.  Must contain ``Time``, ``V1..V28`` and ``Amount``.
        When ``require_target`` is True, ``Class`` must also be present.
    require_target:
        Whether the label column is mandatory (training data).
    allow_extra_columns:
        If True, extra columns (e.g. an uploaded ``Class`` column) are allowed.

    Raises
    ------
    DataValidationError
        If columns are missing, values are non-numeric / non-finite, labels are
        invalid, or Time/Amount are negative.
    """
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError("Input must be a pandas DataFrame.")
    if df.empty:
        raise DataValidationError("The transaction table is empty.")

    required = [*FEATURES, *([TARGET] if require_target else [])]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    extra = [c for c in df.columns if c not in required]
    if extra and not allow_extra_columns:
        raise DataValidationError(f"Unexpected columns: {extra}")

    out = df.copy()
    numeric_cols = required
    for col in numeric_cols:
        try:
            out[col] = pd.to_numeric(out[col], errors="raise")
        except (TypeError, ValueError) as exc:
            raise DataValidationError(f"Column {col!r} contains non-numeric values.") from exc

    values = out[numeric_cols].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad = [c for c in numeric_cols if not np.isfinite(out[c].to_numpy(dtype=float)).all()]
        raise DataValidationError(f"Non-finite values found in columns: {bad}")

    if (out["Amount"] < 0).any():
        raise DataValidationError("Amount must be non-negative.")
    if (out["Time"] < 0).any():
        raise DataValidationError("Time must be non-negative (seconds since first transaction).")

    if TARGET in out.columns:
        unique = set(pd.unique(out[TARGET]).tolist())
        if not unique.issubset({0, 1}):
            raise DataValidationError(f"{TARGET} must contain only 0/1, found {sorted(unique)}")
        out[TARGET] = out[TARGET].astype(int)

    return out


def generate_synthetic_dataset(n_samples: int = 60_000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic fallback dataset with the same shape as Kaggle.

    This is only used when ``creditcard.csv`` is missing so that the pipeline
    can be demoed.  The real project results must always come from the Kaggle
    file.
    """
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n_samples,
        n_features=28,
        n_informative=10,
        n_redundant=4,
        n_clusters_per_class=2,
        weights=[0.995, 0.005],
        flip_y=0.002,
        class_sep=1.2,
        random_state=seed,
    )
    df = pd.DataFrame(X, columns=V_FEATURES)
    rng = np.random.RandomState(seed)
    df.insert(0, "Time", np.sort(rng.randint(0, 172_800, len(df))))
    df["Amount"] = np.round(rng.lognormal(3.0, 1.4, len(df)), 2)
    df[TARGET] = y
    return df


def load_dataset(config: Config) -> Tuple[pd.DataFrame, bool]:
    """Load and validate the dataset.

    Returns
    -------
    (df, is_real)
        ``is_real`` is False when the synthetic fallback was used.
    """
    if config.data_file.exists():
        LOGGER.info("Loading real dataset from %s", config.data_file)
        df = pd.read_csv(config.data_file)
        is_real = True
    else:
        LOGGER.warning(
            "Dataset %s not found. Falling back to a synthetic dataset. "
            "Download the Kaggle file for real results.",
            config.data_file,
        )
        df = generate_synthetic_dataset(seed=config.seed)
        is_real = False

    df = validate_transactions(df, require_target=True)
    LOGGER.info("Dataset shape: %s | fraud: %d (%.4f%%)", df.shape, int(df[TARGET].sum()),
                df[TARGET].mean() * 100)
    return df, is_real


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Remove duplicated rows (guide requirement) and reset the index.

    Returns
    -------
    (clean_df, n_removed)
    """
    before = len(df)
    clean = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(clean)
    LOGGER.info("Removed %d duplicate rows; %d rows remain.", removed, len(clean))
    return clean, removed


def split_dataset(df: pd.DataFrame, config: Config) -> DatasetSplit:
    """Create a stratified train/validation/test split.

    The split happens **before** any scaling or resampling.  Validation is used
    for model/threshold selection and the test set is only used for the final
    unbiased evaluation.
    """
    if TARGET not in df.columns:
        raise DataValidationError("The target column is required for splitting.")

    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()

    # First isolate the final hold-out test set.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=config.test_size, stratify=y, random_state=config.seed
    )
    # Then carve validation out of the remaining data.  val_size is expressed as
    # a fraction of the full dataset, hence the adjustment.
    val_fraction_of_trainval = config.val_size / (1.0 - config.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_fraction_of_trainval,
        stratify=y_trainval,
        random_state=config.seed,
    )

    split = DatasetSplit(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )
    LOGGER.info("Split summary:\n%s", split.summary().to_string(index=False))
    return split


def time_based_split(
    df: pd.DataFrame, test_size: float = 0.25, val_size: float = 0.10
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split used for the time-based generalisation experiment.

    Rows are sorted by ``Time``.  The newest ``test_size`` fraction is the
    future test set; the last ``val_size`` fraction of the older part is used
    for threshold selection.  Returns ``(train, val, test)`` DataFrames.
    """
    ordered = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    test_cut = int(len(ordered) * (1.0 - test_size))
    trainval = ordered.iloc[:test_cut]
    test = ordered.iloc[test_cut:]
    val_cut = int(len(trainval) * (1.0 - val_size))
    train = trainval.iloc[:val_cut]
    val = trainval.iloc[val_cut:]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def dataset_overview(df: pd.DataFrame) -> Dict[str, object]:
    """Compute the EDA / statistical summary used in reports and the app."""
    counts = df[TARGET].value_counts().sort_index()
    n_fraud = int(counts.get(1, 0))
    n_legit = int(counts.get(0, 0))
    amount_by_class = df.groupby(TARGET)["Amount"].agg(
        ["count", "mean", "median", "std", "min", "max", "sum"]
    )
    time_hours = df["Time"] / 3600.0

    overview: Dict[str, object] = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "legitimate": n_legit,
        "fraud": n_fraud,
        "fraud_rate_%": round(n_fraud / len(df) * 100, 4),
        "imbalance_ratio": round(n_legit / max(n_fraud, 1), 2),
        "amount_mean": round(float(df["Amount"].mean()), 2),
        "amount_median": round(float(df["Amount"].median()), 2),
        "amount_max": round(float(df["Amount"].max()), 2),
        "amount_skew": round(float(df["Amount"].skew()), 3),
        "amount_kurtosis": round(float(df["Amount"].kurtosis()), 3),
        "time_span_hours": round(float(time_hours.max()), 2),
        "time_span_days": round(float(time_hours.max()) / 24.0, 2),
    }
    for cls, label in ((0, "legitimate"), (1, "fraud")):
        if cls in amount_by_class.index:
            row = amount_by_class.loc[cls]
            overview[f"amount_mean_{label}"] = round(float(row["mean"]), 2)
            overview[f"amount_median_{label}"] = round(float(row["median"]), 2)
            overview[f"amount_sum_{label}"] = round(float(row["sum"]), 2)
    return overview


def save_split_indices(split: DatasetSplit, config: Config) -> None:
    """Persist row counts (not raw data) for reproducibility/audit."""
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    split.summary().to_csv(config.reports_dir / "split_summary.csv", index=False)


def load_feature_frame(path: str | Path) -> pd.DataFrame:
    """Load a CSV of new transactions and validate its columns."""
    df = pd.read_csv(path)
    return validate_transactions(df, require_target=False)
