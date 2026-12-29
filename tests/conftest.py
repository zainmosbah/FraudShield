# -*- coding: utf-8 -*-
"""Shared pytest fixtures (small, fast, synthetic-data based)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FEATURES, TARGET  # noqa: E402
from src.data import generate_synthetic_dataset  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    df = generate_synthetic_dataset(n_samples=4_000, seed=7)
    # Guarantee both classes are present.
    df.loc[df.index[:30], TARGET] = 1
    return df


@pytest.fixture(scope="session")
def toy_transactions(synthetic_df) -> pd.DataFrame:
    return synthetic_df[[*FEATURES]].head(8).copy()


@pytest.fixture(scope="session")
def model_bundle_path() -> Path:
    return ROOT / "artifacts" / "models" / "fraud_model.joblib"


@pytest.fixture(scope="session")
def trained_predictor(model_bundle_path):
    if not model_bundle_path.exists():
        pytest.skip("Trained model bundle not found; run `python run_pipeline.py` first.")
    from src.predict import FraudPredictor

    return FraudPredictor.from_file(model_bundle_path)
