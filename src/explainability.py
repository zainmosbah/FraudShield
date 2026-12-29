# -*- coding: utf-8 -*-
"""Model explainability: feature importance, permutation importance and SHAP.

V1..V28 are anonymised PCA components from the original dataset; plots and
reports must never attach a commercial meaning to them.  Explanations describe
*model behaviour*, not the underlying business semantics.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.inspection import permutation_importance

from .preprocessing import extract_classifier, feature_names_of, transform_features

LOGGER = logging.getLogger(__name__)

try:
    import shap

    HAS_SHAP = True
except ImportError:  # pragma: no cover
    shap = None  # type: ignore
    HAS_SHAP = False

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, path: Path, dpi: int = 150) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def is_tree_model(pipeline) -> bool:
    clf = extract_classifier(pipeline)
    return (
        isinstance(clf, (RandomForestClassifier, ExtraTreesClassifier))
        or hasattr(clf, "get_booster")  # XGBoost
        or hasattr(clf, "booster_")  # LightGBM
        or clf.__class__.__name__ in {
            "DecisionTreeClassifier",
            "HistGradientBoostingClassifier",
            "GradientBoostingClassifier",
        }
    )


def feature_importance(pipeline, features: list[str]) -> pd.Series:
    """Native feature importance (trees) or standardised coefficients (linear)."""
    clf = extract_classifier(pipeline)
    if hasattr(clf, "feature_importances_"):
        values = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        values = np.abs(np.asarray(clf.coef_, dtype=float)).ravel()
        if values.size != len(features):
            values = np.resize(values, len(features))
    else:
        return pd.Series(dtype=float)
    return pd.Series(values, index=features, name="importance").sort_values(ascending=False)


def plot_feature_importance(
    pipeline, features: list[str], path: Path, top_n: int = 20
) -> Optional[Path]:
    importance = feature_importance(pipeline, features)
    if importance.empty:
        return None
    fig, ax = plt.subplots(figsize=(9, 7))
    top = importance.head(top_n).sort_values()
    ax.barh(top.index, top.values, color="#1f4e79")
    ax.set_xlabel("Native importance")
    ax.set_title(f"Top {len(top)} features driving the model")
    ax.text(
        0.99, 0.01,
        "V1-V28 are anonymised PCA components; no commercial interpretation.",
        transform=ax.transAxes, ha="right", fontsize=7, style="italic", color="#555",
    )
    return _save(fig, path)


def permutation_feature_importance(
    pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    features: list[str],
    seed: int = 42,
    max_rows: int = 20_000,
    n_repeats: int = 3,
    scoring: str = "roc_auc",
) -> pd.Series:
    """Model-agnostic importance measured by metric drop on validation."""
    if len(X_val) > max_rows:
        X_sample = X_val.sample(max_rows, random_state=seed)
        y_sample = y_val.loc[X_sample.index]
    else:
        X_sample, y_sample = X_val, y_val
    result = permutation_importance(
        pipeline,
        X_sample,
        y_sample,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    return pd.Series(result.importances_mean, index=features,
                     name=f"{scoring}_drop").sort_values(ascending=False)


def plot_permutation_importance(
    importance: pd.Series, path: Path, top_n: int = 20
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 7))
    top = importance.head(top_n).sort_values()
    ax.barh(top.index, top.values, color="#55a868")
    ax.set_xlabel("Mean ROC-AUC decrease when shuffled")
    ax.set_title("Permutation importance on validation data")
    return _save(fig, path)


def _normalise_shap_values(raw) -> np.ndarray:
    """Convert SHAP output to a 2-D (n_samples, n_features) array."""
    values = raw[1] if isinstance(raw, list) else raw
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[..., 1]
    if values.ndim != 2:
        raise ValueError(f"Unsupported SHAP shape: {values.shape}")
    return values


def compute_shap_values(
    pipeline, X: pd.DataFrame, background: Optional[pd.DataFrame] = None
) -> Tuple[np.ndarray, np.ndarray, object]:
    """Compute SHAP values for tree models.

    Returns ``(shap_values, transformed_X, explainer)``.  Raises
    ``RuntimeError`` when SHAP is unavailable or the model is not supported.
    """
    if not HAS_SHAP:
        raise RuntimeError("shap is not installed.")
    if not is_tree_model(pipeline):
        raise RuntimeError("SHAP TreeExplainer is only used for tree-based models.")
    Xt = transform_features(pipeline, X)
    clf = extract_classifier(pipeline)
    try:
        if background is not None and getattr(clf, "get_booster", None) is not None:
            bg = transform_features(pipeline, background)
            explainer = shap.TreeExplainer(clf, data=bg, feature_perturbation="interventional")
        else:
            explainer = shap.TreeExplainer(clf)
        raw = explainer.shap_values(Xt)
        values = _normalise_shap_values(raw)
    except Exception as exc:  # SHAP has differing APIs per model version
        raise RuntimeError(f"SHAP explanation failed: {exc}") from exc
    return values, Xt, explainer


def _expected_value(explainer) -> float:
    ev = getattr(explainer, "expected_value", 0.0)
    arr = np.asarray(ev).ravel()
    return float(arr[-1] if arr.size else 0.0)


def plot_shap_summary(
    values: np.ndarray,
    Xt: np.ndarray,
    features: list[str],
    path: Path,
    max_display: int = 20,
) -> Path:
    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(values, Xt, feature_names=features, max_display=max_display,
                      show=False, plot_size=None)
    fig = plt.gcf()
    fig.suptitle("SHAP summary - impact on fraud probability (tree model)",
                 fontsize=12, y=1.01)
    return _save(fig, path)


def plot_shap_bar(
    values: np.ndarray, features: list[str], path: Path, max_display: int = 20
) -> Path:
    fig = plt.figure(figsize=(10, 7))
    shap.summary_plot(values, np.zeros_like(values), feature_names=features,
                      plot_type="bar", max_display=max_display, show=False,
                      plot_size=None)
    fig = plt.gcf()
    fig.suptitle("Mean absolute SHAP value per feature", fontsize=12, y=1.01)
    return _save(fig, path)


def plot_shap_waterfall(
    values: np.ndarray,
    base_value: float,
    sample_row: np.ndarray,
    features: list[str],
    path: Path,
    title: str,
    max_display: int = 15,
) -> Path:
    explanation = shap.Explanation(
        values=values,
        base_values=base_value,
        data=sample_row,
        feature_names=features,
    )
    fig = plt.figure(figsize=(11, 7))
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    plt.title(title, fontsize=11)
    return _save(plt.gcf(), path)


def explain_transaction(
    pipeline,
    features: list[str],
    row: pd.DataFrame,
    top_n: int = 8,
) -> Optional[pd.DataFrame]:
    """Return per-feature SHAP contributions for one transaction.

    Returns ``None`` when the model is not tree-based or SHAP fails; callers
    should then show global importance instead of a local explanation.
    """
    try:
        values, Xt, _ = compute_shap_values(pipeline, row)
    except Exception as exc:
        LOGGER.info("Local SHAP explanation unavailable: %s", exc)
        return None
    names = feature_names_of(pipeline) or features
    contributions = pd.DataFrame(
        {
            "feature": names,
            "value": Xt[0],
            "shap_contribution": values[0],
        }
    )
    contributions["abs_contribution"] = contributions["shap_contribution"].abs()
    contributions = contributions.sort_values("abs_contribution", ascending=False)
    contributions["direction"] = np.where(
        contributions["shap_contribution"] >= 0, "increases fraud risk", "decreases fraud risk"
    )
    return contributions.head(top_n).reset_index(drop=True)
