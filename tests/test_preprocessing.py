# -*- coding: utf-8 -*-
"""Feature-engineering / preprocessing tests (no data leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURES
from src.preprocessing import (
    ENGINEERED_FEATURES,
    build_preprocessor,
    feature_names_of,
    transform_features,
)


def test_engineered_features_and_output_shape(synthetic_df):
    transformer = build_preprocessor().fit(synthetic_df[FEATURES])
    transformed = transformer.transform(synthetic_df[FEATURES])
    names = list(transformer.get_feature_names_out())
    assert transformed.shape == (len(synthetic_df), len(FEATURES) + len(ENGINEERED_FEATURES))
    assert all(name in names for name in ENGINEERED_FEATURES)
    assert np.isfinite(transformed).all()


def test_scaler_statistics_come_from_fit_data_only(synthetic_df):
    train = synthetic_df[FEATURES].iloc[:2_000]
    test = synthetic_df[FEATURES].iloc[2_000:]
    transformer = build_preprocessor().fit(train)
    transformed_train = transformer.transform(train)
    transformed_test = transformer.transform(test)

    time_idx = list(transformer.get_feature_names_out()).index("Time")
    amount_idx = list(transformer.get_feature_names_out()).index("Amount")
    assert np.allclose(transformed_train[:, time_idx].mean(), 0.0, atol=1e-9)
    assert np.allclose(transformed_train[:, amount_idx].mean(), 0.0, atol=1e-9)
    # Test is standardised with train statistics, so its mean is generally not 0.
    assert not np.allclose(transformed_test[:, time_idx].mean(), 0.0, atol=1e-9)


def test_transform_does_not_mutate_input(synthetic_df):
    original = synthetic_df[FEATURES].copy(deep=True)
    transformer = build_preprocessor().fit(original)
    transformer.transform(original)
    pd.testing.assert_frame_equal(original, synthetic_df[FEATURES])


def test_cyclical_time_features_are_bounded(synthetic_df):
    transformer = build_preprocessor().fit(synthetic_df[FEATURES])
    transformed = transformer.transform(synthetic_df[FEATURES])
    names = list(transformer.get_feature_names_out())
    sin_values = transformed[:, names.index("hour_sin")]
    cos_values = transformed[:, names.index("hour_cos")]
    assert np.max(np.abs(sin_values)) <= 1.0 + 1e-9
    assert np.max(np.abs(cos_values)) <= 1.0 + 1e-9
    assert np.allclose(sin_values ** 2 + cos_values ** 2, 1.0)


def test_amplitude_of_log_amount(synthetic_df):
    transformer = build_preprocessor().fit(synthetic_df[FEATURES])
    names = list(transformer.get_feature_names_out())
    transformed = transformer.transform(synthetic_df[FEATURES])
    log_idx = names.index("amount_log")
    expected_raw = np.log1p(synthetic_df["Amount"].to_numpy())
    # Undo standardisation for the engineered log feature.
    recovered = transformed[:, log_idx] * transformer.scaler_.scale_[
        transformer.scale_columns_.index("amount_log")
    ] + transformer.scaler_.mean_[transformer.scale_columns_.index("amount_log")]
    assert np.allclose(recovered, expected_raw)


def test_feature_names_helper(synthetic_df):
    transformer = build_preprocessor().fit(synthetic_df[FEATURES])
    assert feature_names_of(transformer) == list(transformer.get_feature_names_out())


def test_transform_features_accepts_raw_dataframe(synthetic_df):
    import pandas as pd

    from src.models import build_pipeline, available_candidates

    candidate = available_candidates()["lr_baseline"]
    pipeline = build_pipeline(candidate, 42, synthetic_df["Class"])
    pipeline.fit(synthetic_df[FEATURES].head(500), synthetic_df["Class"].head(500))
    values = transform_features(pipeline, synthetic_df[FEATURES].head(10))
    assert values.shape[0] == 10
    assert values.shape[1] == len(feature_names_of(pipeline))
