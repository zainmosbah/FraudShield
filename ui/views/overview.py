"""Overview landing dashboard."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui import charts, components as c, data


def _leaderboard_table() -> pd.DataFrame | None:
    table = data.read_artifact("test_metrics.csv")
    if table is None or table.empty:
        return None
    return table


def render(predictor, threshold: float, meta: dict[str, Any], metrics: dict[str, Any]) -> None:
    payload = data.results()
    best = payload.get("best_model", {})
    raw = payload.get("dataset", {}).get("overview_raw", {})
    cv = data.read_artifact("cross_validation_results.csv")

    stored_threshold = float(metrics.get("threshold", predictor.threshold))
    clean_rows = int(best.get("dataset_rows_clean", 0))
    raw_rows = int(best.get("dataset_rows_raw", raw.get("rows", 0)))
    removed_dupes = int(best.get("removed_duplicates", payload.get("dataset", {}).get("duplicates_removed", 0)))
    fraud_total = int(best.get("train_fraud_rows", 0) + best.get("validation_fraud_rows", 0) + best.get("test_fraud_rows", 0))
    prevalence = (fraud_total / clean_rows * 100.0) if clean_rows else 0.0
    test_fraud = int(best.get("test_fraud_rows", 0)) or (int(metrics.get("TP", 0)) + int(metrics.get("FN", 0)))
    tp = int(metrics.get("TP", 0))
    recall = float(metrics.get("recall", 0.0))
    pr_auc = float(metrics.get("pr_auc", 0.0))

    cv_row = None
    if cv is not None and "model_key" in cv.columns:
        match = cv[cv["model_key"] == best.get("model_key", "xgb_class_weight")]
        if not match.empty:
            cv_row = match.iloc[0]
    cv_recall = float(cv_row["recall_mean"]) if cv_row is not None else recall
    cv_recall_std = float(cv_row["recall_std"]) if cv_row is not None else 0.0

    # ------------------------------------------------------------------ hero
    c.render(c.hero(meta, metrics, threshold))

    # ------------------------------------------------------------- KPI cards
    c.render(
        c.kpi_grid(
            [
                {
                    "label": "Total Transactions",
                    "value": f"{clean_rows:,}",
                    "icon": "receipt_long",
                    "tone": "blue",
                    "trend": "Clean dataset",
                    "trend_tone": "info",
                    "trend_icon": "database",
                    "note": f"from {raw_rows:,} raw · {removed_dupes:,} duplicates removed",
                },
                {
                    "label": "Fraudulent Transactions",
                    "value": f"{fraud_total:,}",
                    "icon": "gpp_maybe",
                    "tone": "rose",
                    "trend": f"{prevalence:.2f}% prevalence",
                    "trend_tone": "warn",
                    "trend_icon": "pie_chart",
                    "note": f"{clean_rows - fraud_total:,} legitimate · 1 fraud per {int(round(clean_rows / max(fraud_total, 1))):,}",
                },
                {
                    "label": "Fraud Detection Rate",
                    "value": f"{recall * 100:.1f}%",
                    "icon": "radar",
                    "tone": "cyan",
                    "trend": f"{tp} of {test_fraud} caught",
                    "trend_tone": "good",
                    "trend_icon": "task_alt",
                    "note": f"held-out test set @ {stored_threshold:.2f} threshold",
                },
                {
                    "label": "Model Recall",
                    "value": f"{cv_recall:.3f}",
                    "icon": "track_changes",
                    "tone": "violet",
                    "trend": "5-fold CV mean",
                    "trend_tone": "info",
                    "trend_icon": "query_stats",
                    "note": f"± {cv_recall_std:.3f} std · stratified cross-validation",
                },
            ]
        )
    )

    # ------------------------------------------------------- distribution row
    c.render(
        c.section_head(
            "Portfolio intelligence",
            "A live view of class balance, transaction rhythm and risk-score behaviour across the held-out test window.",
            "monitoring",
        )
    )
    left, right = st.columns([1, 1.85], gap="small")
    with left:
        with st.container(key="panel_overview_distribution"):
            c.render(
                c.panel_head(
                    "Fraud vs legitimate",
                    f"Clean dataset · {fraud_total:,} fraud / {clean_rows - fraud_total:,} legitimate",
                    "donut_large",
                )
            )
            if clean_rows:
                st.echarts_chart(
                    charts.fraud_distribution_donut(clean_rows - fraud_total, fraud_total, prevalence),
                    height=300,
                    alt=(
                        f"Fraud accounts for {prevalence:.2f} percent of clean transactions: "
                        f"{fraud_total:,} fraudulent versus {clean_rows - fraud_total:,} legitimate."
                    ),
                )
            else:
                st.info("Run the pipeline to generate the dataset overview.")
    with right:
        hourly = data.hourly_activity()
        with st.container(key="panel_overview_activity"):
            c.render(
                c.panel_head(
                    "Transaction activity",
                    "Hourly volume and confirmed fraud cases across the 48-hour test window",
                    "monitoring",
                )
            )
            if hourly is not None:
                peak_hour = hourly.loc[hourly["transactions"].idxmax()]
                peak_fraud = hourly.loc[hourly["fraud"].idxmax()]
                st.echarts_chart(
                    charts.activity_chart(hourly),
                    height=300,
                    alt=(
                        f"Transaction volume peaks at hour {int(peak_hour['hour']):02d} with "
                        f"{int(peak_hour['transactions']):,} transactions; fraud cases peak at hour "
                        f"{int(peak_fraud['hour']):02d} with {int(peak_fraud['fraud'])} confirmed frauds."
                    ),
                )
            else:
                st.info("Run the pipeline to generate test predictions.")

    # -------------------------------------------------- performance overview
    c.render(
        c.section_head(
            "Model performance overview",
            "How the deployed XGBoost risk engine compares with the other tuned candidates, and what its final test scorecard looks like.",
            "leaderboard",
        )
    )
    left, right = st.columns([1.28, 1], gap="small")
    with left:
        with st.container(key="panel_overview_leaderboard"):
            c.render(
                c.panel_head(
                    "Candidate leaderboard",
                    "Held-out test PR-AUC across all 10 tuned algorithm × imbalance candidates · highlighted bar is the selected model",
                    "leaderboard",
                )
            )
            table = _leaderboard_table()
            if table is not None and {"model", "pr_auc", "model_key"}.issubset(table.columns):
                selected_key = str(best.get("model_key", "xgb_class_weight"))
                ordered = table.sort_values("pr_auc", ascending=False)
                top_row = ordered.iloc[0]
                st.echarts_chart(
                    charts.model_leaderboard_chart(table, selected_key),
                    height=60 + 28 * len(table),
                    alt=(
                        f"Test PR-AUC for ten candidates; {top_row['model']} leads with "
                        f"{float(top_row['pr_auc']):.3f}, and the selected XGBoost model is highlighted."
                    ),
                )
                st.caption(
                    f"Final refit on train + validation: PR-AUC {pr_auc:.3f}, recall {recall:.3f}, "
                    f"MCC {float(metrics.get('mcc', 0.0)):.3f} at threshold {stored_threshold:.2f}."
                )
            else:
                st.info("Run the pipeline to generate `test_metrics.csv`.")
    with right:
        with st.container(key="panel_overview_scorecard"):
            c.render(
                c.panel_head(
                    "Selected model scorecard",
                    f"{meta.get('model_label', 'XGBoost + class weights')} · held-out test set @ {stored_threshold:.2f}",
                    "workspace_premium",
                    c.badge("Deployed", "green", dot=True),
                )
            )
            c.render(
                c.metric_bars(
                    [
                        ("Accuracy", float(metrics.get("accuracy", 0.0)), "green"),
                        ("Precision", float(metrics.get("precision", 0.0)), "blue"),
                        ("Recall", recall, "violet"),
                        ("F1-score", float(metrics.get("f1", 0.0)), "green"),
                        ("PR-AUC", pr_auc, "violet"),
                        ("ROC-AUC", float(metrics.get("roc_auc", 0.0)), "blue"),
                        ("MCC", float(metrics.get("mcc", 0.0)), "amber"),
                    ]
                )
            )
            c.render(
                c.callout(
                    f"<b>{tp}</b> of <b>{test_fraud}</b> fraudulent transactions caught, "
                    f"with <b>{int(metrics.get('FP', 0))}</b> false alarms and "
                    f"<b>{int(metrics.get('FN', 0))}</b> missed frauds. Total cost at 10:1 "
                    f"is <b>{float(metrics.get('total_cost', 0)):.0f}</b> units.",
                    "bolt",
                )
            )

    # --------------------------------------------------- distribution + recent
    c.render(
        c.section_head(
            "Transaction activity",
            "Score behaviour and the most recent transactions flagged by the deployed model in the test window.",
            "history",
        )
    )
    left, right = st.columns([1, 1.72], gap="small")
    with left:
        dist = data.score_distribution()
        with st.container(key="panel_overview_scores"):
            c.render(
                c.panel_head(
                    "Risk-score distribution",
                    "Predicted fraud probability by actual class · aligned 10-point bins, independent count scales",
                    "bar_chart",
                )
            )
            if dist is not None:
                st.echarts_chart(
                    charts.score_distribution_chart(dist),
                    height=300,
                    alt=(
                        "Two aligned histograms of predicted fraud probability. Legitimate transactions are almost "
                        "all in the 0–10% bin, while fraudulent transactions spread across the full probability "
                        "range with a peak in the 90–100% bin."
                    ),
                )
                st.caption(
                    "Each panel has its own count axis so the 56k legitimate transactions do not flatten the "
                    "95 fraud cases. Separability between the two panels is what drives PR-AUC."
                )
            else:
                st.info("Run the pipeline to generate test predictions.")
    with right:
        recent = data.recent_flagged(7)
        with st.container(key="panel_overview_recent"):
            c.render(
                c.panel_head(
                    "Recent flagged activity",
                    "Latest transactions flagged as fraud in the held-out test window — actual outcomes shown for transparency",
                    "history",
                    c.badge("Test window", "cyan"),
                )
            )
            if recent is not None and not recent.empty:
                c.render(c.activity_table(recent))
                st.caption(
                    "Scores come from the saved final test predictions. 'Actual outcome' is the ground-truth "
                    "label, exposed here to make false positives visible rather than hidden."
                )
            else:
                st.info("Run the pipeline to generate test predictions.")

    st.caption(
        "All metrics on this page are computed from saved artifacts produced by the offline pipeline. "
        "Use the sidebar to score a single transaction or a batch CSV with the live model."
    )
