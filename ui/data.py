"""Cached, read-only access to model artifacts and derived analytics.

No machine-learning logic is re-implemented here: every number comes from the
saved artifacts produced by ``run_pipeline.py`` or from calling the existing
:class:`src.predict.FraudPredictor` inference API.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import streamlit as st

from src.config import DEFAULT_CONFIG, FEATURES, TARGET

PREDICTION_COLUMNS = ["Time", "Amount", TARGET, "fraud_probability", "decision"]
IMPORTANCE_FILES = {
    "native": ("feature_importance.csv", "importance", "Native gain importance"),
    "shap": ("shap_importance.csv", "0", "Mean |SHAP| value"),
    "permutation": ("permutation_importance.csv", "roc_auc_drop", "ROC-AUC drop when permuted"),
}


# ---------------------------------------------------------------------------
# Low-level cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model bundle...")
def load_predictor(path: str):
    """Load the serialized :class:`FraudPredictor` bundle once per process."""
    from src.predict import FraudPredictor

    return FraudPredictor.from_file(path)


@st.cache_data(show_spinner=False)
def _load_csv(path: str, usecols: Optional[tuple[str, ...]] = None) -> pd.DataFrame:
    return pd.read_csv(path, usecols=list(usecols) if usecols else None)


@st.cache_data(show_spinner=False)
def _load_json(path: str) -> dict[str, Any]:
    import json

    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def read_artifact(name: str) -> Optional[pd.DataFrame]:
    """Read a CSV report from ``artifacts/reports`` (``None`` when absent)."""
    path = DEFAULT_CONFIG.reports_dir / name
    if not path.exists():
        return None
    return _load_csv(str(path))


def read_json_artifact(name: str) -> Optional[dict[str, Any]]:
    """Read a JSON report from ``artifacts/reports`` (``None`` when absent)."""
    path = DEFAULT_CONFIG.reports_dir / name
    if not path.exists():
        return None
    return _load_json(str(path))


@st.cache_data(show_spinner=False)
def results() -> dict[str, Any]:
    """Authoritative pipeline summary (``results.json``)."""
    path = DEFAULT_CONFIG.reports_dir / "results.json"
    if not path.exists():
        return {}
    return _load_json(str(path))


@st.cache_data(show_spinner=False)
def test_predictions() -> Optional[pd.DataFrame]:
    """Held-out test predictions with the columns needed by the dashboards."""
    path = DEFAULT_CONFIG.reports_dir / "final_test_predictions.csv"
    if not path.exists():
        return None
    return _load_csv(str(path), tuple(PREDICTION_COLUMNS))


@st.cache_data(show_spinner=False)
def sample_catalog() -> pd.DataFrame:
    path = DEFAULT_CONFIG.samples_dir / "sample_transactions.csv"
    if path.exists():
        return _load_csv(str(path))
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def demo_batch() -> Optional[pd.DataFrame]:
    """Enriched 250-row demo batch built at runtime from the saved test predictions.

    The saved ``test_sample.csv`` is the first 250 rows of the test set and
    happens to contain no fraud, which makes live evaluation meaningless.  This
    helper keeps every artifact untouched and instead selects a deterministic,
    outcome-balanced mix from ``final_test_predictions.csv``: 40 caught fraud,
    10 missed fraud, 13 false alarms and 187 clear legitimate transactions at
    the 0.20 operating point.  The rows are shuffled with seed 42.
    """
    path = DEFAULT_CONFIG.reports_dir / "final_test_predictions.csv"
    if not path.exists():
        return None
    frame = _load_csv(str(path), tuple([*FEATURES, TARGET, "fraud_probability"]))
    if frame.empty or TARGET not in frame.columns:
        return None
    fraud = frame[frame[TARGET] == 1].sort_values("fraud_probability", ascending=False)
    legit = frame[frame[TARGET] == 0].sort_values("fraud_probability", ascending=False)
    parts = [
        fraud.head(40),  # high-confidence fraud, flagged at 0.20
        fraud.tail(10),  # lowest-scoring fraud, missed at 0.20
        legit.head(13),  # highest-scoring legitimate, false alarms at 0.20
        legit.tail(187),  # lowest-scoring legitimate, clear negatives
    ]
    out = pd.concat(parts, ignore_index=True)
    out = out.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return out[[*FEATURES, TARGET]]


# ---------------------------------------------------------------------------
# Derived analytics (computed from saved artifacts only)
# ---------------------------------------------------------------------------
def _format_window_time(seconds: float) -> str:
    hours = max(0.0, float(seconds)) / 3600.0
    day = int(hours // 24) + 1
    hour = int(hours % 24)
    minute = int((hours % 1) * 60)
    return f"D{day} {hour:02d}:{minute:02d}"


@st.cache_data(show_spinner=False)
def hourly_activity() -> Optional[pd.DataFrame]:
    """Hourly held-out transaction volume and fraud counts (48-hour window)."""
    preds = test_predictions()
    if preds is None or preds.empty:
        return None
    frame = preds.copy()
    frame["hour"] = (frame["Time"] // 3600).astype(int).clip(lower=0, upper=47)
    grouped = (
        frame.groupby("hour")
        .agg(
            transactions=("fraud_probability", "size"),
            fraud=(TARGET, "sum"),
            flagged=("decision", lambda s: int((s == "FRAUD").sum())),
        )
        .reindex(range(48), fill_value=0)
        .reset_index()
    )
    grouped["hour_label"] = grouped["hour"].map(lambda h: f"{h:02d}:00")
    grouped["fraud"] = grouped["fraud"].astype(int)
    return grouped


@st.cache_data(show_spinner=False)
def score_distribution() -> Optional[pd.DataFrame]:
    """Probability histogram for legitimate and fraudulent test transactions."""
    preds = test_predictions()
    if preds is None or preds.empty:
        return None
    edges = np.linspace(0.0, 1.0, 11)
    labels = [f"{int(edges[i] * 100)}–{int(edges[i + 1] * 100)}%" for i in range(len(edges) - 1)]
    probs = preds["fraud_probability"].to_numpy(dtype=float)
    classes = preds[TARGET].to_numpy(dtype=int)
    leg_counts, _ = np.histogram(probs[classes == 0], bins=edges)
    fraud_counts, _ = np.histogram(probs[classes == 1], bins=edges)
    return pd.DataFrame(
        {
            "bucket": labels,
            "legitimate": leg_counts.astype(int),
            "fraud": fraud_counts.astype(int),
        }
    )


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 240) -> pd.DataFrame:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) > max_points:
        idx = np.unique(np.linspace(0, len(x) - 1, max_points).astype(int))
        x, y = x[idx], y[idx]
    return pd.DataFrame({"x": np.round(x, 6), "y": np.round(y, 6)})


@st.cache_data(show_spinner=False)
def curves() -> Optional[dict[str, Any]]:
    """ROC and Precision-Recall curves for the selected model on the test set."""
    preds = test_predictions()
    if preds is None or preds.empty:
        return None
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    y_true = preds[TARGET].to_numpy(dtype=int)
    y_score = preds["fraud_probability"].to_numpy(dtype=float)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    # Sort PR points by recall for a clean left-to-right curve.
    order = np.argsort(recall)
    roc_df = _downsample_curve(fpr, tpr)
    pr_df = _downsample_curve(recall[order], precision[order])
    return {
        "roc": roc_df,
        "pr": pr_df,
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "prevalence": float(y_true.mean()),
    }


@st.cache_data(show_spinner=False)
def recent_flagged(limit: int = 7) -> Optional[pd.DataFrame]:
    """Most recent transactions flagged as fraud in the held-out test window."""
    preds = test_predictions()
    if preds is None or preds.empty:
        return None
    flagged = preds[preds["decision"] == "FRAUD"].sort_values("Time", ascending=False).head(limit)
    if flagged.empty:
        return None
    out = flagged.copy()
    out["window_time"] = out["Time"].map(_format_window_time)
    out["probability_pct"] = (out["fraud_probability"] * 100).round(2)
    out["amount_fmt"] = out["Amount"].map(lambda v: f"{v:,.2f}")
    return out[
        ["window_time", "amount_fmt", "Amount", "fraud_probability", "probability_pct", "decision", TARGET]
    ]


@st.cache_data(show_spinner=False)
def importance_table(method: str, top_n: int = 12) -> Optional[pd.DataFrame]:
    """Feature-importance ranking from native gain, SHAP or permutation."""
    filename, value_col, _ = IMPORTANCE_FILES[method]
    frame = read_artifact(filename)
    if frame is None or frame.empty:
        return None
    feature_col = "Unnamed: 0" if "Unnamed: 0" in frame.columns else frame.columns[0]
    out = frame[[feature_col, value_col]].copy()
    out.columns = ["feature", "importance"]
    out["importance"] = pd.to_numeric(out["importance"], errors="coerce").fillna(0.0)
    out = out.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    return out


@st.cache_data(show_spinner=False)
def model_label_lookup() -> dict[str, str]:
    mapping = {
        "xgb_class_weight": "XGBoost + class weights",
        "lgb_class_weight": "LightGBM + class weights",
    }
    metrics = read_artifact("test_metrics.csv")
    if metrics is not None and {"model_key", "model"}.issubset(metrics.columns):
        mapping.update(dict(zip(metrics["model_key"], metrics["model"])))
    return mapping


def figures_dir() -> Path:
    return DEFAULT_CONFIG.figures_dir


FIGURE_CAPTIONS: dict[str, str] = {
    "01_class_distribution.png": "Class distribution — fraud is 0.17% of raw transactions (492 of 284,807).",
    "02_amount_distribution.png": "Transaction amount distribution by class (legitimate vs fraud).",
    "03_time_analysis.png": "Transaction volume across the 48-hour observation window.",
    "04_hourly_fraud_rate.png": "Hourly fraud rate — fraud is not spread uniformly over the day.",
    "05_correlation_heatmap.png": "Correlation structure of the anonymised PCA features and Amount.",
    "06_model_comparison.png": "Candidate model comparison across algorithms and imbalance strategies.",
    "07_roc_curves.png": "ROC curves for every candidate on the hold-out test set.",
    "08_pr_curves.png": "Precision-Recall curves — PR-AUC is the primary selection metric.",
    "09_confusion_matrices.png": "Confusion matrices at each candidate's validation-optimal threshold.",
    "10_score_distribution.png": "Distribution of predicted fraud probabilities by actual class.",
    "11_calibration_curve.png": "Calibration curve — how well predicted probabilities match observed fraud rates.",
    "12_threshold_cost.png": "Cost-based threshold selection using the 10:1 cost assumption on validation data.",
    "13_cost_scenarios.png": "How the optimal threshold and test cost change across cost assumptions.",
    "14_accuracy_trap.png": "The accuracy trap — a dummy model scores 99.83% accuracy with zero recall.",
    "15_time_vs_random.png": "Random stratified split vs time-based future test performance.",
    "16_error_analysis.png": "Error analysis — false negatives and false positives on the test set.",
    "17_permutation_importance.png": "Permutation importance — ROC-AUC drop when each feature is shuffled.",
    "18_feature_importance.png": "Native XGBoost gain feature importance.",
    "19_shap_summary.png": "SHAP summary (beeswarm) across test transactions.",
    "20_shap_bar.png": "Mean absolute SHAP value per feature (global importance).",
    "21_shap_waterfall_caught_fraud.png": "SHAP waterfall for a correctly caught fraud case.",
    "21_shap_waterfall_missed_fraud.png": "SHAP waterfall for a missed fraud case.",
    "22_leakage_demo.png": "Leakage demonstration — SMOTE applied before splitting inflates scores.",
}


def list_figures() -> list[Path]:
    directory = figures_dir()
    if not directory.exists():
        return []
    return sorted(directory.glob("*.png"))


def figure_caption(filename: str) -> str:
    return FIGURE_CAPTIONS.get(filename, filename.replace("_", " ").removesuffix(".png").title())
