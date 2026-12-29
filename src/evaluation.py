# -*- coding: utf-8 -*-
"""Evaluation metrics, cost-based threshold selection and visualisations.

Accuracy is reported for completeness only.  Model selection and discussion
focus on fraud-specific metrics: Precision, Recall, F1, PR-AUC, MCC and the
business cost of errors.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.metrics import auc as sklearn_auc

from .config import Config

LOGGER = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", context="notebook")
FRAUD_COLOR = "#c0392b"
LEGIT_COLOR = "#2c7fb8"


def classification_metrics(
    y_true: Iterable[int],
    y_proba: Iterable[float],
    threshold: float = 0.5,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
) -> Dict[str, float]:
    """Compute fraud-focused metrics at a fixed decision threshold."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    specificity = tn / max(tn + fp, 1)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_proba),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "false_positive_rate": fp / max(fp + tn, 1),
        "false_negative_rate": fn / max(fn + tp, 1),
        "total_cost": float(cost_fn * fn + cost_fp * fp),
        "cost_fn": float(cost_fn),
        "cost_fp": float(cost_fp),
    }


def threshold_table(
    y_true: Iterable[int],
    y_proba: Iterable[float],
    config: Config,
    thresholds: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """Evaluate a dense grid of decision thresholds.

    The returned table is later filtered down to economically sensible
    operating points.  It is computed on validation data only when used for
    model deployment.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    if thresholds is None:
        thresholds = np.round(
            np.arange(config.threshold_min, config.threshold_max + 1e-9, config.threshold_step),
            4,
        )
    rows = []
    for t in thresholds:
        m = classification_metrics(y_true, y_proba, t, config.cost_fn, config.cost_fp)
        rows.append(
            {
                "threshold": round(float(t), 4),
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "FP": m["FP"],
                "FN": m["FN"],
                "TP": m["TP"],
                "TN": m["TN"],
                "cost": m["total_cost"],
            }
        )
    return pd.DataFrame(rows)


def select_threshold_by_cost(table: pd.DataFrame) -> Tuple[float, pd.DataFrame]:
    """Pick the threshold with the minimum total business cost.

    Ties are broken in favour of the higher threshold (fewer false alarms,
    keeping the same minimum cost).
    """
    if table.empty:
        raise ValueError("Threshold table is empty.")
    best_cost = table["cost"].min()
    candidates = table[np.isclose(table["cost"], best_cost)]
    best_row = candidates.sort_values("threshold", ascending=False).iloc[0]
    return float(best_row["threshold"]), table


def cost_scenario_table(
    y_true: Iterable[int],
    y_proba: Iterable[float],
    config: Config,
    scenarios: Sequence[Tuple[float, float]] = (
        (5, 1), (10, 1), (20, 1), (50, 1), (1, 1), (1, 5), (1, 10), (1, 20)
    ),
) -> pd.DataFrame:
    """Show how the optimal threshold moves under different cost assumptions."""
    rows = []
    for cost_fn, cost_fp in scenarios:
        table = threshold_table(y_true, y_proba, config)
        table["scenario_cost"] = cost_fn * table["FN"] + cost_fp * table["FP"]
        best_cost = table["scenario_cost"].min()
        best = table[np.isclose(table["scenario_cost"], best_cost)].sort_values(
            "threshold", ascending=False
        ).iloc[0]
        rows.append(
            {
                "cost_FN": cost_fn,
                "cost_FP": cost_fp,
                "optimal_threshold": float(best["threshold"]),
                "precision": float(best["precision"]),
                "recall": float(best["recall"]),
                "FP": int(best["FP"]),
                "FN": int(best["FN"]),
                "total_cost": float(best["scenario_cost"]),
            }
        )
    return pd.DataFrame(rows)


def find_best_f1_threshold(y_true: Iterable[int], y_proba: Iterable[float]) -> float:
    """Best F1 threshold (used as a descriptive baseline for threshold plots)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    if len(thresholds) == 0:
        return 0.5
    idx = int(np.nanargmax(f1[:-1])) if len(f1) > 1 else 0
    return float(thresholds[min(idx, len(thresholds) - 1)])


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved figure: %s", path)
    return path


def plot_class_distribution(df: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    counts = df["Class"].value_counts().sort_index()
    labels = ["Legitimate", "Fraud"]
    axes[0].bar(labels, counts.values, color=[LEGIT_COLOR, FRAUD_COLOR])
    axes[0].set_yscale("log")
    axes[0].set_title("Class distribution (log scale)")
    axes[0].set_ylabel("Transactions")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v * 1.12, f"{v:,}", ha="center", fontsize=10)
    axes[0].set_ylim(top=max(counts.values) * 3)

    rate = [counts.get(0, 0) / len(df) * 100, counts.get(1, 0) / len(df) * 100]
    axes[1].bar(labels, rate, color=[LEGIT_COLOR, FRAUD_COLOR])
    axes[1].set_yscale("log")
    axes[1].set_title("Share of transactions (%) - log scale")
    axes[1].set_ylabel("Percent")
    for i, v in enumerate(rate):
        axes[1].text(i, v * 1.15, f"{v:.3f}%", ha="center", fontsize=10)
    fig.suptitle("Severe class imbalance: fraud is ~0.17% of transactions", fontsize=13)
    return _save(fig, path)


def plot_amount_distribution(df: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    bins = np.logspace(np.log10(max(df["Amount"].min(), 0.01)),
                       np.log10(df["Amount"].max()), 60)
    for cls, label, color in ((0, "Legitimate", LEGIT_COLOR), (1, "Fraud", FRAUD_COLOR)):
        subset = df.loc[df["Class"] == cls, "Amount"]
        axes[0].hist(subset, bins=bins, alpha=0.6, label=label, color=color, density=True)
    axes[0].set_xscale("log")
    axes[0].set_title("Amount distribution by class (log x, density)")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    sns.boxplot(data=df, x="Class", y="Amount", hue="Class",
                palette={0: LEGIT_COLOR, 1: FRAUD_COLOR}, ax=axes[1], legend=False)
    axes[1].set_yscale("log")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Legitimate", "Fraud"])
    axes[1].set_title("Amount by class (log y)")
    fig.suptitle("Transaction amount analysis", fontsize=13)
    return _save(fig, path)


def plot_time_analysis(df: pd.DataFrame, path: Path) -> Path:
    hours = df["Time"] / 3600.0
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].hist(hours, bins=96, color=LEGIT_COLOR, alpha=0.8)
    axes[0].set_title("Transactions over time (96 two-hour bins)")
    axes[0].set_ylabel("Count")
    fraud = df[df["Class"] == 1]
    axes[1].scatter(fraud["Time"] / 3600.0, fraud["Amount"], s=12, alpha=0.6,
                    color=FRAUD_COLOR, label="Fraud")
    axes[1].set_yscale("log")
    axes[1].set_title("Fraud transactions over time (log amount)")
    axes[1].set_ylabel("Amount")
    axes[1].set_xlabel("Hours since first transaction")
    fig.suptitle("Temporal patterns (2 days of transactions)", fontsize=13)
    return _save(fig, path)


def plot_hourly_fraud_rate(df: pd.DataFrame, path: Path) -> Path:
    tmp = df.copy()
    tmp["hour"] = (tmp["Time"] // 3600) % 24
    grouped = tmp.groupby("hour")["Class"].agg(["mean", "sum", "count"])
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(grouped.index, grouped["mean"] * 100, color=FRAUD_COLOR, alpha=0.85)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_title("Fraud rate by hour of day (dataset spans 2 days)")
    return _save(fig, path)


def plot_correlation_heatmap(df: pd.DataFrame, path: Path) -> Path:
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(corr, cmap="RdBu_r", center=0, ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("Correlation matrix (V1-V28 are anonymised PCA components)")
    return _save(fig, path)


def plot_curves(
    scores: Mapping[str, np.ndarray],
    y_true: np.ndarray,
    kind: str,
    path: Path,
    top_k: Optional[int] = 6,
) -> Path:
    """Plot ROC or Precision-Recall curves for several model scores."""
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    items = list(scores.items())
    if top_k is not None and len(items) > top_k:
        # Keep the curves with the best PR-AUC / ROC-AUC for readability.
        key = (lambda kv: average_precision_score(y_true, kv[1])) if kind == "pr" \
            else (lambda kv: roc_auc_score(y_true, kv[1]))
        items = sorted(items, key=key, reverse=True)[:top_k]
    for name, proba in items:
        if kind == "roc":
            fpr, tpr, _ = roc_curve(y_true, proba)
            ax.plot(fpr, tpr, lw=1.8,
                    label=f"{name} (AUC={roc_auc_score(y_true, proba):.3f})")
        else:
            precision, recall, _ = precision_recall_curve(y_true, proba)
            ap = average_precision_score(y_true, proba)
            ax.plot(recall, precision, lw=1.8, label=f"{name} (AP={ap:.3f})")
    if kind == "roc":
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC curves - hold-out test set")
    else:
        prevalence = float(np.mean(y_true))
        ax.axhline(prevalence, color="k", ls="--", lw=1,
                   label=f"Random (fraud rate={prevalence:.4f})")
        ax.set_xlabel("Recall (fraud caught)")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall curves - hold-out test set")
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.01)
    ax.legend(loc="best", fontsize=8)
    return _save(fig, path)


def plot_confusion_matrices(
    results: Mapping[str, Tuple[np.ndarray, np.ndarray, float]],
    path: Path,
    ncols: int = 3,
) -> Path:
    """Draw confusion matrices for all candidates at their chosen thresholds."""
    n = len(results)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.0 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (name, (y_true, proba, threshold)) in zip(axes, results.items()):
        pred = (proba >= threshold).astype(int)
        cm = confusion_matrix(y_true, pred, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
        tn, fp, fn, tp = cm.ravel()
        ax.set_title(f"{name}\nthr={threshold:.2f} | TP={tp} FN={fn}", fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Confusion matrices on the hold-out test set", fontsize=13)
    return _save(fig, path)


def plot_threshold_cost(table: pd.DataFrame, best_threshold: float, path: Path) -> Path:
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(table["threshold"], table["cost"], color="#1f4e79", lw=2, label="Total cost")
    ax1.axvline(best_threshold, color=FRAUD_COLOR, ls="--",
                label=f"Optimal threshold={best_threshold:.2f}")
    ax1.set_xlabel("Decision threshold")
    ax1.set_ylabel("Cost (10 x FN + 1 x FP)")
    ax1.set_title("Threshold selection on the validation set")
    ax2 = ax1.twinx()
    ax2.plot(table["threshold"], table["precision"], color="#2ca02c", lw=1.2,
             alpha=0.75, label="Precision")
    ax2.plot(table["threshold"], table["recall"], color="#ff7f0e", lw=1.2,
             alpha=0.75, label="Recall")
    ax2.set_ylabel("Precision / Recall")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def plot_cost_scenarios(table: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{int(r.cost_FN)}:{int(r.cost_FP)}" for r in table.itertuples()]
    ax.bar(labels, table["optimal_threshold"], color="#1f4e79")
    for i, r in enumerate(table.itertuples()):
        ax.text(i, r.optimal_threshold + 0.01,
                f"P={r.precision:.2f}\nR={r.recall:.2f}", ha="center", fontsize=7)
    ax.set_xlabel("Cost ratio (missed fraud : false alarm)")
    ax.set_ylabel("Optimal threshold")
    ax.set_title("How the optimal threshold changes with business costs")
    ax.set_ylim(0, max(1.0, table["optimal_threshold"].max() + 0.15))
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    return _save(fig, path)


def plot_model_comparison(table: pd.DataFrame, path: Path) -> Path:
    metrics = ["precision", "recall", "f1", "pr_auc"]
    plot_df = table.set_index("model")[metrics].sort_values("pr_auc", ascending=True)
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.5 * len(plot_df) + 2)))
    plot_df.plot(kind="barh", ax=ax, width=0.78,
                 color=["#4c72b0", "#dd8452", "#55a868", "#c44e52"])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Score")
    ax.set_title("Model comparison on the hold-out test set (fraud class)")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path)


def plot_score_distribution(
    y_true: np.ndarray, proba: np.ndarray, threshold: float, path: Path
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.histplot(proba[y_true == 0], bins=60, color=LEGIT_COLOR, label="Legitimate",
                 stat="density", alpha=0.55, ax=ax)
    sns.histplot(proba[y_true == 1], bins=60, color=FRAUD_COLOR, label="Fraud",
                 stat="density", alpha=0.65, ax=ax)
    ax.axvline(threshold, color="black", ls="--", label=f"Threshold={threshold:.2f}")
    ax.set_yscale("log")
    ax.set_xlabel("Predicted fraud probability")
    ax.set_title("Separation of fraud vs legitimate scores (test set, log density)")
    ax.legend()
    return _save(fig, path)


def plot_calibration(
    y_true: np.ndarray, proba: np.ndarray, path: Path, n_bins: int = 10
) -> Path:
    fraction_pos, mean_pred = calibration_curve(y_true, proba, n_bins=n_bins,
                                                strategy="quantile")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot(mean_pred, fraction_pos, "o-", color="#1f4e79", label="Model")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraud rate")
    ax.set_title("Calibration curve (quantile bins)")
    ax.legend()
    return _save(fig, path)


def plot_cv_scores(cv_table: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    order = cv_table.sort_values("pr_auc_mean", ascending=True)
    ax.barh(order["model"], order["pr_auc_mean"], xerr=order["pr_auc_std"],
            color="#1f4e79", alpha=0.85, capsize=3)
    ax.set_xlabel("PR-AUC (mean ± std across folds)")
    ax.set_title("Stratified 5-fold cross-validation on the training set")
    ax.set_xlim(0, 1.0)
    return _save(fig, path)


def plot_error_analysis(
    y_true: np.ndarray,
    proba: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    path: Path,
) -> Path:
    pred = (proba >= threshold).astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    groups = {
        "TP (caught fraud)": (y_true == 1) & (pred == 1),
        "FN (missed fraud)": (y_true == 1) & (pred == 0),
        "FP (false alarm)": (y_true == 0) & (pred == 1),
    }
    data = [amounts[mask][amounts[mask] > 0] for mask in groups.values()]
    axes[0].boxplot(data, tick_labels=list(groups.keys()), showfliers=False)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Amount (log)")
    axes[0].set_title("Transaction amount by error type")
    axes[0].tick_params(axis="x", rotation=12)

    for label, mask, color in (
        ("TP", (y_true == 1) & (pred == 1), "#2ca02c"),
        ("FN", (y_true == 1) & (pred == 0), FRAUD_COLOR),
        ("FP", (y_true == 0) & (pred == 1), "#ff7f0e"),
    ):
        vals = proba[mask]
        if len(vals):
            axes[1].hist(vals, bins=25, alpha=0.6, color=color,
                         label=f"{label} (n={int(mask.sum())})")
    axes[1].axvline(threshold, color="black", ls="--")
    axes[1].set_xlabel("Fraud probability")
    axes[1].set_title("Score distribution of errors")
    axes[1].legend()
    fig.suptitle("Error analysis on the hold-out test set", fontsize=13)
    return _save(fig, path)


def save_metrics_table(rows: Sequence[Dict], path: Path) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    if "model" in table.columns:
        table = table.sort_values(["pr_auc", "f1"], ascending=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table
