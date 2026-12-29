# -*- coding: utf-8 -*-
"""End-to-end training, evaluation, explainability and serialization pipeline.

Run with::

    python run_pipeline.py

The test set is created once, before any preprocessing, and is only touched for
the final evaluation.  Model/threshold selection uses the validation split.
"""
from __future__ import annotations

import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix

from . import __version__
from .config import FEATURES, TARGET, Config, DEFAULT_CONFIG
from .data import (
    clean_dataset,
    dataset_overview,
    load_dataset,
    save_split_indices,
    split_dataset,
    time_based_split,
    validate_transactions,
)
from .evaluation import (
    classification_metrics,
    cost_scenario_table,
    find_best_f1_threshold,
    plot_amount_distribution,
    plot_calibration,
    plot_class_distribution,
    plot_confusion_matrices,
    plot_correlation_heatmap,
    plot_cost_scenarios,
    plot_curves,
    plot_error_analysis,
    plot_hourly_fraud_rate,
    plot_model_comparison,
    plot_score_distribution,
    plot_threshold_cost,
    plot_time_analysis,
    select_threshold_by_cost,
    threshold_table,
)
from .explainability import (
    HAS_SHAP,
    _expected_value,
    compute_shap_values,
    feature_importance,
    permutation_feature_importance,
    plot_feature_importance,
    plot_permutation_importance,
    plot_shap_bar,
    plot_shap_summary,
    plot_shap_waterfall,
)
from .leakage_demo import run_leakage_demo
from .models import (
    ModelCandidate,
    available_candidates,
    build_pipeline,
    cross_validate_candidate,
    search_hyperparameters,
)
from .predict import FraudPredictor
from .preprocessing import build_preprocessor, feature_names_of

LOGGER = logging.getLogger("fraud_pipeline")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def setup_logging(config: Config, verbose: bool = True) -> None:
    """Configure console + file logging exactly once."""
    config.make_dirs()
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False
    if LOGGER.handlers:
        return
    formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                                  datefmt="%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(config.logs_dir / "pipeline.log", mode="w",
                                       encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(stream)
    LOGGER.addHandler(file_handler)
    LOGGER.setLevel(logging.INFO if verbose else logging.WARNING)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_json_default, ensure_ascii=False)
    LOGGER.info("Saved JSON: %s", path)


def _library_versions() -> Dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }
    for name in ("imblearn", "xgboost", "lightgbm", "shap", "streamlit", "joblib"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[name] = "not installed"
    return versions


def _fmt(value: float, digits: int = 3) -> str:
    return "nan" if value is None or (isinstance(value, float) and np.isnan(value)) \
        else f"{value:.{digits}f}"


def _metrics_table_frame(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["pr_auc", "f1"], ascending=False).reset_index(drop=True)


def _accuracy_trap_plot(dummy: Dict[str, float], best: Dict[str, float], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(2)
    width = 0.35
    ax.bar(x - width / 2, [dummy["accuracy"], dummy["recall"]], width,
           label="Always-legitimate dummy", color="#9e9e9e")
    ax.bar(x + width / 2, [best["accuracy"], best["recall"]], width,
           label="Best fraud model", color="#1f4e79")
    ax.set_xticks(x, ["Accuracy", "Fraud recall"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Why accuracy is misleading on 0.17% fraud data")
    ax.legend()
    for i, (a, b) in enumerate(zip([dummy["accuracy"], dummy["recall"]],
                                   [best["accuracy"], best["recall"]])):
        ax.text(i - width / 2, a + 0.02, f"{a:.3f}", ha="center", fontsize=9)
        ax.text(i + width / 2, b + 0.02, f"{b:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _paired_strategy_tests(cv_fold_scores: Dict[str, np.ndarray], key_pairs, path: Path) -> pd.DataFrame:
    rows = []
    for a, b in key_pairs:
        if a not in cv_fold_scores or b not in cv_fold_scores:
            continue
        sa, sb = cv_fold_scores[a], cv_fold_scores[b]
        if len(sa) != len(sb) or len(sa) < 2:
            continue
        diff = sa - sb
        if np.allclose(diff, 0):
            stat, p_value = 0.0, 1.0
        else:
            stat, p_value = stats.ttest_rel(sa, sb)
        rows.append({
            "comparison": f"{a} vs {b}",
            "mean_pr_auc_a": float(sa.mean()),
            "mean_pr_auc_b": float(sb.mean()),
            "mean_difference": float(diff.mean()),
            "std_difference": float(diff.std(ddof=1)),
            "paired_t_statistic": float(stat),
            "p_value": float(p_value),
            "significant_at_0.05": bool(p_value < 0.05),
        })
    table = pd.DataFrame(rows)
    table.to_csv(path, index=False)
    return table


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def run_pipeline(
    config: Optional[Config] = None,
    candidate_keys: Optional[List[str]] = None,
    run_time_experiment: bool = True,
    run_explainability: bool = True,
) -> Dict[str, Any]:
    """Execute the full project pipeline and persist every artifact."""
    config = config or DEFAULT_CONFIG
    config.make_dirs()
    setup_logging(config)
    started = time.time()
    np.random.seed(config.seed)

    LOGGER.info("=" * 78)
    LOGGER.info("Credit Card Fraud Detection - full pipeline")
    LOGGER.info("seed=%d | test=%.0f%% | val=%.0f%% | CV=%df | costs FN=%.0f FP=%.0f",
                config.seed, config.test_size * 100, config.val_size * 100,
                config.cv_folds, config.cost_fn, config.cost_fp)
    LOGGER.info("=" * 78)

    # ------------------------------------------------------------------
    # Stage 1: load + EDA
    # ------------------------------------------------------------------
    df_raw, is_real = load_dataset(config)
    overview_raw = dataset_overview(df_raw)
    save_json({"dataset": overview_raw, "is_real_dataset": is_real,
               "source": "Kaggle mlg-ulb/creditcardfraud" if is_real else "synthetic fallback"},
              config.reports_dir / "dataset_overview.json")
    LOGGER.info("Dataset overview: %s", overview_raw)

    plot_class_distribution(df_raw, config.figures_dir / "01_class_distribution.png")
    plot_amount_distribution(df_raw, config.figures_dir / "02_amount_distribution.png")
    plot_time_analysis(df_raw, config.figures_dir / "03_time_analysis.png")
    plot_hourly_fraud_rate(df_raw, config.figures_dir / "04_hourly_fraud_rate.png")
    plot_correlation_heatmap(df_raw, config.figures_dir / "05_correlation_heatmap.png")

    # Statistical analysis of Amount by class (Mann-Whitney U, robust to skew).
    amount_legit = df_raw.loc[df_raw[TARGET] == 0, "Amount"]
    amount_fraud = df_raw.loc[df_raw[TARGET] == 1, "Amount"]
    statistic, p_value = stats.mannwhitneyu(amount_fraud, amount_legit,
                                            alternative="two-sided")
    stats_summary = {
        "amount_mannwhitney_u": float(statistic),
        "amount_mannwhitney_p_value": float(p_value),
        "amount_significant_difference_at_0.05": bool(p_value < 0.05),
        "fraud_amount_mean": float(amount_fraud.mean()),
        "legit_amount_mean": float(amount_legit.mean()),
    }
    save_json(stats_summary, config.reports_dir / "statistical_tests.json")

    # ------------------------------------------------------------------
    # Stage 2: clean + leakage-free split
    # ------------------------------------------------------------------
    df_clean, removed_duplicates = clean_dataset(df_raw)
    split = split_dataset(df_clean, config)
    save_split_indices(split, config)
    split.summary().to_csv(config.reports_dir / "split_summary.csv", index=False)

    # Preprocessing statistics (training only) - saved as an audit artifact.
    scaler = build_preprocessor().fit(split.X_train)
    pd.DataFrame({
        "feature": scaler.scale_columns_,
        "train_mean": scaler.scaler_.mean_,
        "train_std": scaler.scaler_.scale_,
    }).to_csv(config.reports_dir / "scaler_statistics.csv", index=False)

    # ------------------------------------------------------------------
    # Stage 3: proof that accuracy is misleading
    # ------------------------------------------------------------------
    dummy = DummyClassifier(strategy="most_frequent").fit(split.X_train, split.y_train)
    dummy_proba = dummy.predict_proba(split.X_test)[:, 1]
    dummy_metrics = classification_metrics(split.y_test, dummy_proba, 0.5,
                                           config.cost_fn, config.cost_fp)
    dummy_metrics["model"] = "Dummy (always legitimate)"
    LOGGER.info(
        "Dummy baseline: accuracy=%.4f, fraud recall=%.3f, TP=%d, FN=%d",
        dummy_metrics["accuracy"], dummy_metrics["recall"],
        dummy_metrics["TP"], dummy_metrics["FN"],
    )

    # ------------------------------------------------------------------
    # Stage 4: hyper-parameter search + CV + validation predictions
    # ------------------------------------------------------------------
    candidates = available_candidates()
    if candidate_keys is not None:
        missing = [k for k in candidate_keys if k not in candidates]
        if missing:
            raise KeyError(f"Unknown candidate keys: {missing}")
        candidates = {k: candidates[k] for k in candidate_keys}
    LOGGER.info("Candidates: %s", ", ".join(candidates))

    fitted: Dict[str, Any] = {}
    val_probas: Dict[str, np.ndarray] = {}
    test_probas: Dict[str, np.ndarray] = {}
    thresholds: Dict[str, float] = {}
    threshold_tables: Dict[str, pd.DataFrame] = {}
    best_params: Dict[str, Dict[str, Any]] = {}
    cv_fold_scores: Dict[str, np.ndarray] = {}
    cv_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    test_rows_at_05: List[Dict[str, Any]] = []

    for key, candidate in candidates.items():
        t0 = time.time()
        search, params = search_hyperparameters(candidate, split.X_train, split.y_train, config)
        best_params[key] = params
        cv_result = cross_validate_candidate(
            candidate, params, split.X_train, split.y_train, config
        )
        pipeline = cv_result["pipeline"]
        fitted[key] = pipeline

        # Cross-validation summary.
        scores = cv_result["cv_scores"]
        row = {"model_key": key, "model": candidate.label,
               "strategy": candidate.strategy}
        for metric in ("precision", "recall", "f1", "average_precision", "roc_auc"):
            values = np.asarray(scores[f"test_{metric}"], dtype=float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std())
        cv_rows.append(row)
        cv_fold_scores[key] = np.asarray(scores["test_average_precision"], dtype=float)

        # Validation probabilities + cost-optimal threshold.
        val_proba = pipeline.predict_proba(split.X_val)[:, 1]
        val_probas[key] = val_proba
        table = threshold_table(split.y_val, val_proba, config)
        threshold, _ = select_threshold_by_cost(table)
        thresholds[key] = threshold
        threshold_tables[key] = table
        val_metrics = classification_metrics(split.y_val, val_proba, threshold,
                                             config.cost_fn, config.cost_fp)
        val_metrics.update({"model_key": key, "model": candidate.label,
                            "strategy": candidate.strategy, "f1_threshold":
                            find_best_f1_threshold(split.y_val, val_proba)})
        val_rows.append(val_metrics)

        # Test probabilities are stored now but used only for the final report;
        # no model/threshold selection uses them.
        test_proba = pipeline.predict_proba(split.X_test)[:, 1]
        test_probas[key] = test_proba
        test_metrics = classification_metrics(split.y_test, test_proba, threshold,
                                              config.cost_fn, config.cost_fp)
        test_metrics.update({"model_key": key, "model": candidate.label,
                             "strategy": candidate.strategy})
        test_rows.append(test_metrics)
        m05 = classification_metrics(split.y_test, test_proba, 0.5,
                                     config.cost_fn, config.cost_fp)
        m05.update({"model_key": key, "model": candidate.label,
                    "strategy": candidate.strategy})
        test_rows_at_05.append(m05)

        LOGGER.info(
            "%-35s val PR-AUC=%.4f | thr=%.2f val P=%.3f R=%.3f F1=%.3f | "
            "test P=%.3f R=%.3f F1=%.3f AP=%.4f | %.1fs",
            candidate.label, row["average_precision_mean"], threshold,
            val_metrics["precision"], val_metrics["recall"], val_metrics["f1"],
            test_metrics["precision"], test_metrics["recall"], test_metrics["f1"],
            test_metrics["pr_auc"], time.time() - t0,
        )

    val_table = _metrics_table_frame(val_rows)
    test_table = _metrics_table_frame(test_rows)
    test_table_05 = _metrics_table_frame(test_rows_at_05)
    cv_table = pd.DataFrame(cv_rows).sort_values("average_precision_mean",
                                                 ascending=False).reset_index(drop=True)
    val_table.to_csv(config.reports_dir / "validation_metrics.csv", index=False)
    test_table.to_csv(config.reports_dir / "test_metrics.csv", index=False)
    test_table_05.to_csv(config.reports_dir / "test_metrics_threshold_0.5.csv", index=False)
    cv_table.to_csv(config.reports_dir / "cross_validation_results.csv", index=False)

    # Hyper-parameter log.
    pd.DataFrame([
        {"model_key": k, "params": json.dumps(v, default=_json_default)}
        for k, v in best_params.items()
    ]).to_csv(config.reports_dir / "best_hyperparameters.csv", index=False)

    # ------------------------------------------------------------------
    # Stage 5: select the best model using validation only
    # ------------------------------------------------------------------
    selection = val_table.sort_values(
        ["pr_auc", "f1", "total_cost"], ascending=[False, False, True]
    ).reset_index(drop=True)
    best_key = str(selection.iloc[0]["model_key"])
    best_candidate = candidates[best_key]
    best_threshold = thresholds[best_key]
    best_train_pipeline = fitted[best_key]
    best_val_metrics = val_table[val_table["model_key"] == best_key].iloc[0].to_dict()
    LOGGER.info("Selected model: %s (validation PR-AUC=%.4f, threshold=%.2f)",
                best_candidate.label, best_val_metrics["pr_auc"], best_threshold)

    selection[["model_key", "model", "strategy", "pr_auc", "f1", "total_cost"]].to_csv(
        config.reports_dir / "model_selection.csv", index=False
    )

    # ------------------------------------------------------------------
    # Stage 6: refit selected pipeline on train+validation (deployment)
    # ------------------------------------------------------------------
    if config.retrain_on_train_val:
        X_deploy = pd.concat([split.X_train, split.X_val], ignore_index=True)
        y_deploy = pd.concat([split.y_train, split.y_val], ignore_index=True)
        deploy_pipeline = build_pipeline(best_candidate, config.seed, y_deploy)
        deploy_pipeline.set_params(**best_params[best_key])
        LOGGER.info("Refitting selected pipeline on train+validation (%d rows) ...",
                    len(X_deploy))
        deploy_pipeline.fit(X_deploy, y_deploy)
        trained_on = "train+validation"
    else:
        deploy_pipeline = best_train_pipeline
        trained_on = "train"

    deploy_test_proba = deploy_pipeline.predict_proba(split.X_test)[:, 1]
    final_metrics = classification_metrics(split.y_test, deploy_test_proba,
                                           best_threshold, config.cost_fn,
                                           config.cost_fp)
    final_metrics_05 = classification_metrics(split.y_test, deploy_test_proba, 0.5,
                                              config.cost_fn, config.cost_fp)
    final_metrics.update({"model_key": best_key, "model": best_candidate.label,
                          "strategy": best_candidate.strategy, "trained_on": trained_on})
    pd.DataFrame([final_metrics]).to_csv(config.reports_dir / "final_model_metrics.csv",
                                         index=False)
    LOGGER.info("FINAL deployed model (%s): P=%.3f R=%.3f F1=%.3f PR-AUC=%.4f "
                "FN=%d FP=%d cost=%.0f", trained_on, final_metrics["precision"],
                final_metrics["recall"], final_metrics["f1"], final_metrics["pr_auc"],
                final_metrics["FN"], final_metrics["FP"], final_metrics["total_cost"])

    # ------------------------------------------------------------------
    # Stage 6b: educational SMOTE-before-split leakage demonstration
    # ------------------------------------------------------------------
    leakage_results: Dict[str, Any] = {}
    try:
        leak_table, leak_metrics = run_leakage_demo(df_clean, config)
        correct_row = {
            "approach": "CORRECT: split first, SMOTE inside training folds",
            "test_fraud_rate_%": float(split.y_test.mean() * 100),
            "accuracy": final_metrics["accuracy"],
            "precision": final_metrics["precision"],
            "recall": final_metrics["recall"],
            "f1": final_metrics["f1"],
            "pr_auc": final_metrics["pr_auc"],
            "roc_auc": final_metrics["roc_auc"],
        }
        leak_comparison = pd.concat([pd.DataFrame([correct_row]), leak_table],
                                    ignore_index=True)
        leak_comparison.to_csv(config.reports_dir / "leakage_demo.csv", index=False)
        _plot_leakage_demo(leak_comparison, config.figures_dir / "22_leakage_demo.png")
        leakage_results = {
            "wrong_smote_before_split": leak_metrics,
            "correct_pipeline": correct_row,
        }
        save_json(leakage_results, config.reports_dir / "leakage_demo.json")
    except Exception as exc:  # pragma: no cover - demonstration must not break training
        LOGGER.warning("Leakage demonstration failed: %s", exc)
        leakage_results = {"error": str(exc)}

    # ------------------------------------------------------------------
    # Stage 7: comparison figures and threshold/cost analysis
    # ------------------------------------------------------------------
    plot_model_comparison(test_table, config.figures_dir / "06_model_comparison.png")
    plot_curves(test_probas, split.y_test.to_numpy(), "roc",
                config.figures_dir / "07_roc_curves.png")
    plot_curves(test_probas, split.y_test.to_numpy(), "pr",
                config.figures_dir / "08_pr_curves.png")
    plot_confusion_matrices(
        {row["model"]: (split.y_test.to_numpy(), test_probas[row["model_key"]],
                        thresholds[row["model_key"]])
         for _, row in test_table.iterrows()},
        config.figures_dir / "09_confusion_matrices.png",
    )
    plot_score_distribution(split.y_test.to_numpy(), deploy_test_proba, best_threshold,
                            config.figures_dir / "10_score_distribution.png")
    plot_calibration(split.y_test.to_numpy(), deploy_test_proba,
                     config.figures_dir / "11_calibration_curve.png")

    best_threshold_table = threshold_tables[best_key]
    best_threshold_table.to_csv(config.reports_dir / "threshold_analysis.csv", index=False)
    plot_threshold_cost(best_threshold_table, best_threshold,
                        config.figures_dir / "12_threshold_cost.png")

    scenarios = cost_scenario_table(split.y_val, val_probas[best_key], config)
    scenario_test_rows = []
    for row in scenarios.itertuples():
        m = classification_metrics(split.y_test, deploy_test_proba,
                                   row.optimal_threshold, row.cost_FN, row.cost_FP)
        scenario_test_rows.append({
            "cost_FN": row.cost_FN, "cost_FP": row.cost_FP,
            "validation_optimal_threshold": row.optimal_threshold,
            "test_precision": m["precision"], "test_recall": m["recall"],
            "test_f1": m["f1"], "test_FP": m["FP"], "test_FN": m["FN"],
            "test_total_cost": m["total_cost"],
        })
    scenario_test = pd.DataFrame(scenario_test_rows)
    scenarios.to_csv(config.reports_dir / "cost_scenarios_validation.csv", index=False)
    scenario_test.to_csv(config.reports_dir / "cost_scenarios_test.csv", index=False)
    plot_cost_scenarios(scenarios, config.figures_dir / "13_cost_scenarios.png")

    _accuracy_trap_plot(dummy_metrics, final_metrics,
                        config.figures_dir / "14_accuracy_trap.png")

    # ------------------------------------------------------------------
    # Stage 8: time-based generalisation experiment
    # ------------------------------------------------------------------
    time_results: Dict[str, Any] = {}
    if run_time_experiment:
        time_train, time_val, time_test = time_based_split(df_clean, 0.25, 0.10)
        LOGGER.info("Time split: train=%d val=%d test=%d | test fraud=%d",
                    len(time_train), len(time_val), len(time_test),
                    int(time_test[TARGET].sum()))
        time_pipeline = build_pipeline(best_candidate, config.seed, time_train[TARGET])
        time_pipeline.set_params(**best_params[best_key])
        t0 = time.time()
        time_pipeline.fit(time_train[FEATURES], time_train[TARGET])
        time_val_proba = time_pipeline.predict_proba(time_val[FEATURES])[:, 1]
        time_table = threshold_table(time_val[TARGET], time_val_proba, config)
        time_threshold, _ = select_threshold_by_cost(time_table)
        time_test_proba = time_pipeline.predict_proba(time_test[FEATURES])[:, 1]
        time_metrics = classification_metrics(time_test[TARGET], time_test_proba,
                                              time_threshold, config.cost_fn,
                                              config.cost_fp)
        time_metrics["threshold"] = time_threshold
        time_metrics["test_fraud"] = int(time_test[TARGET].sum())
        time_metrics["rows_train"] = len(time_train)
        time_metrics["rows_test"] = len(time_test)
        # Random split reference: same architecture/strategy (train-only model).
        random_ref = test_table[test_table["model_key"] == best_key].iloc[0].to_dict()
        comparison = pd.DataFrame([
            {"split": "random stratified", "threshold": random_ref["threshold"],
             "precision": random_ref["precision"], "recall": random_ref["recall"],
             "f1": random_ref["f1"], "pr_auc": random_ref["pr_auc"],
             "roc_auc": random_ref["roc_auc"], "FP": random_ref["FP"],
             "FN": random_ref["FN"], "total_cost": random_ref["total_cost"]},
            {"split": "time-based (future test)", "threshold": time_threshold,
             "precision": time_metrics["precision"], "recall": time_metrics["recall"],
             "f1": time_metrics["f1"], "pr_auc": time_metrics["pr_auc"],
             "roc_auc": time_metrics["roc_auc"], "FP": time_metrics["FP"],
             "FN": time_metrics["FN"], "total_cost": time_metrics["total_cost"]},
        ])
        comparison.to_csv(config.reports_dir / "time_based_comparison.csv", index=False)
        time_table.to_csv(config.reports_dir / "time_threshold_analysis.csv", index=False)
        _plot_metric_comparison(comparison, config.figures_dir / "15_time_vs_random.png")
        time_results = {
            "threshold": time_threshold,
            "metrics": time_metrics,
            "fit_seconds": time.time() - t0,
            "comparison": comparison.to_dict(orient="records"),
        }
        LOGGER.info("Time-based test: P=%.3f R=%.3f F1=%.3f PR-AUC=%.4f",
                    time_metrics["precision"], time_metrics["recall"],
                    time_metrics["f1"], time_metrics["pr_auc"])

    # ------------------------------------------------------------------
    # Stage 9: error analysis
    # ------------------------------------------------------------------
    test_pred = (deploy_test_proba >= best_threshold).astype(int)
    y_test_np = split.y_test.to_numpy()
    errors = pd.DataFrame({
        "row": np.arange(len(split.X_test)),
        "Time": split.X_test["Time"].to_numpy(),
        "Amount": split.X_test["Amount"].to_numpy(),
        "actual": y_test_np,
        "fraud_probability": deploy_test_proba,
        "predicted": test_pred,
    })
    errors["error_type"] = np.select(
        [(errors.actual == 1) & (errors.predicted == 0),
         (errors.actual == 0) & (errors.predicted == 1)],
        ["FN", "FP"], default="correct",
    )
    errors.to_csv(config.reports_dir / "test_predictions_with_errors.csv", index=False)
    error_details = errors[errors.error_type.isin(["FN", "FP"])]
    error_summary = {
        "false_negatives": int(((y_test_np == 1) & (test_pred == 0)).sum()),
        "false_positives": int(((y_test_np == 0) & (test_pred == 1)).sum()),
        "missed_fraud_amount_sum": float(errors.loc[(errors.actual == 1) &
                                                    (errors.predicted == 0), "Amount"].sum()),
        "false_alarm_amount_sum": float(errors.loc[(errors.actual == 0) &
                                                   (errors.predicted == 1), "Amount"].sum()),
        "avg_amount_missed_fraud": float(errors.loc[(errors.actual == 1) &
                                                    (errors.predicted == 0), "Amount"].mean()),
        "avg_amount_caught_fraud": float(errors.loc[(errors.actual == 1) &
                                                    (errors.predicted == 1), "Amount"].mean()),
    }
    save_json(error_summary, config.reports_dir / "error_analysis.json")
    plot_error_analysis(y_test_np, deploy_test_proba,
                        split.X_test["Amount"].to_numpy(), best_threshold,
                        config.figures_dir / "16_error_analysis.png")
    LOGGER.info("Error analysis: %d FN, %d FP", error_summary["false_negatives"],
                error_summary["false_positives"])

    # ------------------------------------------------------------------
    # Stage 10: explainability
    # ------------------------------------------------------------------
    explain_info: Dict[str, Any] = {"shap_available": HAS_SHAP}
    tree_key = _best_tree_key(candidates, val_table)
    if run_explainability:
        # Permutation importance is model-agnostic (works for LR/MLP too).
        try:
            perm = permutation_feature_importance(
                deploy_pipeline, split.X_val, split.y_val, FEATURES,
                seed=config.seed, max_rows=10_000, n_repeats=2,
            )
            perm.to_csv(config.reports_dir / "permutation_importance.csv")
            plot_permutation_importance(perm, config.figures_dir / "17_permutation_importance.png")
            explain_info["top_permutation_features"] = perm.head(10).to_dict()
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.warning("Permutation importance failed: %s", exc)

        if tree_key is not None:
            tree_pipeline = fitted[tree_key]
            model_features = feature_names_of(tree_pipeline)
            imp = feature_importance(tree_pipeline, model_features)
            imp.to_csv(config.reports_dir / "feature_importance.csv")
            plot_feature_importance(tree_pipeline, model_features,
                                    config.figures_dir / "18_feature_importance.png")
            explain_info["feature_importance_model"] = candidates[tree_key].label
            explain_info["top_features"] = imp.head(10).to_dict()

            if HAS_SHAP:
                try:
                    sample = split.X_test.sample(min(300, len(split.X_test)),
                                                 random_state=config.seed)
                    values, Xt, explainer = compute_shap_values(tree_pipeline, sample)
                    base_value = _expected_value(explainer)
                    plot_shap_summary(values, Xt, model_features,
                                      config.figures_dir / "19_shap_summary.png")
                    plot_shap_bar(values, model_features,
                                  config.figures_dir / "20_shap_bar.png")
                    mean_abs = pd.Series(np.abs(values).mean(axis=0), index=model_features)
                    mean_abs.sort_values(ascending=False).to_csv(
                        config.reports_dir / "shap_importance.csv"
                    )
                    explain_info["shap_model"] = candidates[tree_key].label
                    explain_info["top_shap_features"] = mean_abs.sort_values(
                        ascending=False).head(10).to_dict()

                    # Waterfall examples: a caught fraud and a missed fraud.
                    tree_proba = test_probas[tree_key]
                    tree_thr = thresholds[tree_key]
                    fraud_positions = np.where(y_test_np == 1)[0]
                    caught = [i for i in fraud_positions if tree_proba[i] >= tree_thr][:1]
                    missed = [i for i in fraud_positions if tree_proba[i] < tree_thr][:1]
                    sample_indices = [i for i in caught + missed if i < len(split.X_test)]
                    if sample_indices:
                        example = split.X_test.iloc[sample_indices]
                        ex_values, ex_Xt, _ = compute_shap_values(tree_pipeline, example)
                        for pos, label in zip(range(len(sample_indices)),
                                              ["caught_fraud" if i in caught else "missed_fraud"
                                               for i in sample_indices]):
                            plot_shap_waterfall(
                                ex_values[pos], base_value, ex_Xt[pos], model_features,
                                config.figures_dir / f"21_shap_waterfall_{label}.png",
                                f"SHAP waterfall - {label.replace('_', ' ')} "
                                f"(log-odds contribution)",
                            )
                except Exception as exc:  # pragma: no cover - version differences
                    explain_info["shap_error"] = str(exc)
                    LOGGER.warning("SHAP analysis failed: %s", exc)
        else:
            explain_info["shap_error"] = "No tree-based candidate was evaluated."

    # ------------------------------------------------------------------
    # Stage 11: statistical comparison between imbalance strategies
    # ------------------------------------------------------------------
    lr_pairs = [
        ("lr_class_weight", "lr_baseline"),
        ("lr_undersample", "lr_baseline"),
        ("lr_smote", "lr_baseline"),
        ("lr_smote", "lr_class_weight"),
    ]
    rf_pairs = [
        ("rf_class_weight", "rf_undersample"),
        ("rf_class_weight", "rf_smote"),
        ("rf_undersample", "rf_smote"),
    ]
    strategy_tests = _paired_strategy_tests(
        cv_fold_scores, lr_pairs + rf_pairs,
        config.reports_dir / "strategy_paired_tests.csv",
    )
    if not strategy_tests.empty:
        strategy_tests.to_csv(config.reports_dir / "strategy_paired_tests.csv", index=False)

    # ------------------------------------------------------------------
    # Stage 12: persist test predictions, samples and model bundle
    # ------------------------------------------------------------------
    prediction_columns = [*FEATURES, TARGET]
    test_predictions = split.X_test.copy()
    test_predictions[TARGET] = split.y_test.to_numpy()
    test_predictions["fraud_probability"] = np.round(deploy_test_proba, 6)
    test_predictions["decision"] = np.where(deploy_test_proba >= best_threshold,
                                            "FRAUD", "LEGITIMATE")
    test_predictions["threshold_used"] = best_threshold
    test_predictions.to_csv(config.reports_dir / "final_test_predictions.csv", index=False)

    # Small, labelled samples for the app and for a reproducible live demo.
    sample_fraud = test_predictions[test_predictions[TARGET] == 1].head(8)
    sample_legit = test_predictions[test_predictions[TARGET] == 0].head(12)
    samples = pd.concat([sample_legit, sample_fraud]).reset_index(drop=True)
    samples.to_csv(config.samples_dir / "sample_transactions.csv", index=False)
    test_predictions.head(250).to_csv(config.samples_dir / "test_sample.csv", index=False)

    metadata = {
        "model_key": best_key,
        "model_label": best_candidate.label,
        "algorithm": best_candidate.algorithm,
        "strategy": best_candidate.strategy,
        "trained_on": trained_on,
        "seed": config.seed,
        "dataset_is_real": is_real,
        "dataset_rows_raw": int(len(df_raw)),
        "dataset_rows_clean": int(len(df_clean)),
        "removed_duplicates": int(removed_duplicates),
        "train_rows": int(len(split.X_train)),
        "validation_rows": int(len(split.X_val)),
        "test_rows": int(len(split.X_test)),
        "train_fraud_rows": int(split.y_train.sum()),
        "validation_fraud_rows": int(split.y_val.sum()),
        "test_fraud_rows": int(split.y_test.sum()),
        "train_fraud_rate": f"{split.y_train.mean() * 100:.4f}%",
        "test_fraud_rate": f"{split.y_test.mean() * 100:.4f}%",
        "threshold_selected_on": "validation",
        "cost_fn": config.cost_fn,
        "cost_fp": config.cost_fp,
        "best_params": best_params[best_key],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "library_versions": _library_versions(),
        "project_version": __version__,
        "scaled_columns": ["Time", "Amount"],
        "notes": (
            "V1-V28 are anonymised PCA components and have no commercial meaning. "
            "The model is a demonstration and is not a production fraud engine."
        ),
    }
    bundle = {
        "model": deploy_pipeline,
        "threshold": float(best_threshold),
        "features": FEATURES,
        "metadata": metadata,
        "test_metrics": final_metrics,
        "validation_metrics": best_val_metrics,
        "candidate_label": best_candidate.label,
        "strategy_label": best_candidate.strategy,
        "all_model_test_metrics": test_table.to_dict(orient="records"),
        "cost_settings": {"cost_fn": config.cost_fn, "cost_fp": config.cost_fp},
    }
    joblib.dump(bundle, config.model_path, compress=3)
    LOGGER.info("Model bundle saved: %s (%.1f MB)", config.model_path,
                config.model_path.stat().st_size / 1e6)

    # Verify the serialized bundle can be loaded and reproduces predictions.
    reloaded = FraudPredictor.from_file(config.model_path)
    check_proba = reloaded.predict_proba(split.X_test.head(50))
    max_diff = float(np.max(np.abs(check_proba - deploy_test_proba[:50])))
    if max_diff > 1e-8:
        raise RuntimeError(f"Serialized model does not reproduce predictions (diff={max_diff})")
    LOGGER.info("Serialization check passed (max probability diff=%.2e).", max_diff)

    # ------------------------------------------------------------------
    # Stage 13: consolidated results + markdown report
    # ------------------------------------------------------------------
    elapsed = time.time() - started
    results = {
        "project_version": __version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": round(elapsed, 1),
        "config": {
            "seed": config.seed,
            "test_size": config.test_size,
            "val_size": config.val_size,
            "cv_folds": config.cv_folds,
            "search_folds": config.search_folds,
            "cost_fn": config.cost_fn,
            "cost_fp": config.cost_fp,
            "retrain_on_train_val": config.retrain_on_train_val,
        },
        "dataset": {"overview_raw": overview_raw, "is_real": is_real,
                    "duplicates_removed": removed_duplicates},
        "dummy_baseline": dummy_metrics,
        "split_summary": split.summary().to_dict(orient="records"),
        "best_model": metadata,
        "final_test_metrics": final_metrics,
        "final_test_metrics_threshold_0.5": final_metrics_05,
        "cv_results": cv_table.to_dict(orient="records"),
        "validation_comparison": val_table.to_dict(orient="records"),
        "test_comparison": test_table.to_dict(orient="records"),
        "statistical_tests": stats_summary,
        "strategy_paired_tests": strategy_tests.to_dict(orient="records"),
        "cost_scenarios_validation": scenarios.to_dict(orient="records"),
        "cost_scenarios_test": scenario_test.to_dict(orient="records"),
        "leakage_demo": leakage_results,
        "time_based": time_results,
        "error_analysis": error_summary,
        "explainability": explain_info,
        "runtime": {"pipeline_seconds": round(elapsed, 1)},
        "artifacts": {
            "model": str(config.model_path.relative_to(config.artifacts_dir.parent)),
            "figures": sorted(p.name for p in config.figures_dir.glob("*.png")),
            "reports": sorted(p.name for p in config.reports_dir.glob("*")),
        },
    }
    save_json(results, config.reports_dir / "results.json")
    _write_markdown_report(results, config)

    LOGGER.info("=" * 78)
    LOGGER.info("Pipeline finished in %.1f minutes. Artifacts: %s",
                elapsed / 60, config.artifacts_dir)
    LOGGER.info("=" * 78)
    return results


def _best_tree_key(candidates, val_table) -> Optional[str]:
    tree_keys = [
        key for key, c in candidates.items() if c.algorithm in {"random_forest", "xgboost", "lightgbm"}
    ]
    if not tree_keys:
        return None
    subset = val_table[val_table["model_key"].isin(tree_keys)]
    if subset.empty:
        return None
    return str(subset.sort_values("pr_auc", ascending=False).iloc[0]["model_key"])


def _plot_metric_comparison(comparison: pd.DataFrame, path: Path) -> None:
    metrics = ["precision", "recall", "f1", "pr_auc"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(metrics))
    width = 0.35
    for i, row in comparison.iterrows():
        ax.bar(x + (i - 0.5) * width, [row[m] for m in metrics], width,
               label=row["split"])
    ax.set_xticks(x, ["Precision", "Recall", "F1", "PR-AUC"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Random stratified split vs time-based (future) test")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_leakage_demo(comparison: pd.DataFrame, path: Path) -> None:
    metrics = ["precision", "recall", "f1", "pr_auc"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(metrics))
    width = 0.36
    for i, row in comparison.iterrows():
        ax.bar(x + (i - 0.5) * width, [row[m] for m in metrics], width,
               label=row["approach"])
    ax.set_xticks(x, ["Precision", "Recall", "F1", "PR-AUC"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Data leakage demo: SMOTE before splitting inflates results")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 20) -> str:
    """Small markdown table renderer (avoids an extra tabulate dependency)."""
    if df.empty:
        return "_No data_"
    view = df.head(max_rows)
    cols = [str(c) for c in view.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in view.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_markdown_report(results: Dict[str, Any], config: Config) -> Path:
    """Write a human-readable summary of the actual pipeline run."""
    final = results["final_test_metrics"]
    ds = results["dataset"]["overview_raw"]
    dummy = results["dummy_baseline"]
    test_table = pd.DataFrame(results["test_comparison"])
    cv_table = pd.DataFrame(results["cv_results"])
    time_df = pd.DataFrame(results["time_based"].get("comparison", []))
    scenarios = pd.DataFrame(results["cost_scenarios_test"])
    leakage_payload = results.get("leakage_demo", {})
    if leakage_payload.get("correct_pipeline") and leakage_payload.get("wrong_smote_before_split"):
        leakage_df = pd.DataFrame([
            {**leakage_payload["correct_pipeline"], "approach": "CORRECT (split then SMOTE)"},
            {**leakage_payload["wrong_smote_before_split"],
             "approach": "WRONG (SMOTE before split)"},
        ])
    else:
        leakage_df = pd.DataFrame()
    if not leakage_df.empty:
        leakage_columns = ["approach", "test_fraud_rate_%", "accuracy", "precision",
                           "recall", "f1", "pr_auc", "roc_auc"]
        leakage_df = leakage_df[[c for c in leakage_columns if c in leakage_df.columns]]
    errors = results["error_analysis"]
    explain = results["explainability"]
    metadata = results["best_model"]

    keep = ["model", "strategy", "precision", "recall", "f1", "pr_auc", "roc_auc",
            "FP", "FN", "total_cost"]
    test_view = test_table[keep] if not test_table.empty else test_table
    cv_view = cv_table[[
        "model", "average_precision_mean", "average_precision_std",
        "f1_mean", "f1_std", "recall_mean", "recall_std",
    ]] if not cv_table.empty else cv_table

    text = f"""# Credit Card Fraud Detection - Pipeline Results

_Generated automatically by `run_pipeline.py` on {results['generated_at_utc']}._

## 1. Dataset

| Property | Value |
| --- | --- |
| Source | {'Kaggle mlg-ulb/creditcardfraud (real data)' if results['dataset']['is_real'] else 'Synthetic fallback'} |
| Rows (raw) | {ds['rows']:,} |
| Fraud rows (raw) | {ds['fraud']:,} ({ds['fraud_rate_%']}%) |
| Legitimate rows (raw) | {ds['legitimate']:,} |
| Imbalance ratio | 1 : {ds['imbalance_ratio']} |
| Duplicate rows removed | {results['dataset']['duplicates_removed']:,} |
| Missing values | {ds['missing_values']} |
| Time span | {ds['time_span_days']} days |
| Mean / median amount | {ds['amount_mean']} / {ds['amount_median']} |
| Fraud mean amount | {ds.get('amount_mean_fraud', 'n/a')} |
| Legitimate mean amount | {ds.get('amount_mean_legitimate', 'n/a')} |

## 2. Why accuracy is misleading

The always-legitimate dummy classifier reaches **{dummy['accuracy']:.4f} accuracy**
but catches **0 frauds** (recall={dummy['recall']:.3f}, TP={dummy['TP']},
FN={dummy['FN']}). This is why every model is evaluated with
Precision / Recall / F1 / PR-AUC / MCC and business cost.

## 3. Selected model

**{metadata['model_label']}** ({metadata['strategy']} strategy), refit on
`{metadata['trained_on']}` after model/threshold selection.

| Metric (held-out test, threshold={final['threshold']:.2f}) | Value |
| --- | --- |
| Precision (fraud) | {final['precision']:.4f} |
| Recall (fraud) | {final['recall']:.4f} |
| F1 (fraud) | {final['f1']:.4f} |
| PR-AUC | {final['pr_auc']:.4f} |
| ROC-AUC | {final['roc_auc']:.4f} |
| MCC | {final['mcc']:.4f} |
| Balanced accuracy | {final['balanced_accuracy']:.4f} |
| Confusion matrix | TN={final['TN']}, FP={final['FP']}, FN={final['FN']}, TP={final['TP']} |
| Total cost (10×FN + 1×FP) | {final['total_cost']:.0f} |

At the default 0.5 threshold the same model gives
P={results['final_test_metrics_threshold_0.5']['precision']:.3f},
R={results['final_test_metrics_threshold_0.5']['recall']:.3f},
F1={results['final_test_metrics_threshold_0.5']['f1']:.3f}; the cost-based
threshold is used for deployment.

## 4. Model comparison on the hold-out test set

{_df_to_markdown(test_view)}

Selection used validation PR-AUC (then F1 and cost) **before** the test set was
touched, so these test numbers are an unbiased final estimate.

## 5. Stratified {config.cv_folds}-fold cross-validation (training set)

{_df_to_markdown(cv_view)}

Full per-fold results are in `cross_validation_results.csv` and
`strategy_paired_tests.csv`.

## 6. Cost-based threshold selection

Validation-optimal threshold: **{final['threshold']:.2f}** for
FN:FP = {int(config.cost_fn)}:1. Cost scenario sensitivity (test set):

{_df_to_markdown(scenarios)}

## 7. Time-based generalisation

{_df_to_markdown(time_df) if not time_df.empty else '_Not run._'}

## 7b. Data-leakage demonstration (SMOTE before split)

{_df_to_markdown(leakage_df) if not leakage_df.empty else '_Not run._'}

The wrong pipeline applies SMOTE to the full dataset before splitting, so
synthetic copies of fraud appear in both train and test and the test set becomes
~20% fraud instead of ~0.17%. Its metrics look excellent but are meaningless.
The correct pipeline resamples only training folds.

## 8. Error analysis (deployed model, test set)

- False negatives (missed fraud): **{errors['false_negatives']}**
- False positives (false alarms): **{errors['false_positives']}**
- Missed fraud amount: **{errors['missed_fraud_amount_sum']:,.2f}**
- Average missed-fraud amount: **{errors['avg_amount_missed_fraud']:.2f}**
- Average caught-fraud amount: **{errors['avg_amount_caught_fraud']:.2f}**
- False-alarm amount: **{errors['false_alarm_amount_sum']:,.2f}**

Per-row errors are in `test_predictions_with_errors.csv`.

## 9. Explainability

- Permutation importance model: {metadata['model_label']}
- Feature-importance model: {explain.get('feature_importance_model', 'n/a')}
- SHAP model: {explain.get('shap_model', 'n/a')}
- SHAP available: {explain.get('shap_available')}

Figures: `18_feature_importance.png`, `19_shap_summary.png`,
`20_shap_bar.png`, `21_shap_waterfall_*.png`, `17_permutation_importance.png`.

V1-V28 are anonymised PCA components; no commercial interpretation is implied.

## 10. Reproducibility

- Seed: {config.seed}
- Split: stratified, test={config.test_size:.0%}, validation={config.val_size:.0%}
- Scaling: StandardScaler on Time/Amount fitted inside each training fold only
- Resampling: sampler inside the imbalanced-learn pipeline (training folds only)
- Hyper-parameter search: RandomizedSearchCV, scoring=PR-AUC,
  {config.search_folds}-fold stratified CV
- Library versions: `{metadata['library_versions']}`

## 11. Limitations

- Only two days of 2013 European cardholder transactions; fraud patterns drift.
- Only 492 frauds in the original data; test estimates have wide uncertainty.
- V1-V28 are anonymised, so explanations describe model behaviour, not business causes.
- Cost values (10:1) are an explicit assumption, not a bank's true ledger.
- Demonstrator only; production use requires monitoring, drift detection and
  regulatory controls.

## 12. Commands

```bash
source .venv/bin/activate
python run_pipeline.py          # retrain and regenerate every artifact
streamlit run app.py            # launch the interactive demo
pytest -q                       # run automated tests
```
"""
    path = config.reports_dir / "pipeline_report.md"
    path.write_text(text, encoding="utf-8")
    LOGGER.info("Markdown report saved: %s", path)
    return path
