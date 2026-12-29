"""Model evaluation dashboard."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ui import charts, components as c, data


def _figure_label(name: str) -> str:
    stem = name.removesuffix(".png").replace("_", " ")
    return stem[:1].upper() + stem[1:]


def _model_comparison_tab(payload: dict[str, Any], selected_key: str) -> None:
    cv = data.read_artifact("cross_validation_results.csv")
    test_table = data.read_artifact("test_metrics.csv")

    if test_table is not None and {"model", "pr_auc", "model_key"}.issubset(test_table.columns):
        selected_row = test_table[test_table["model_key"] == selected_key]
        left, right = st.columns([1, 1.45], gap="small")
        with left:
            with st.container(key="panel_perf_cv_chart"):
                c.render(
                    c.panel_head(
                        "Cross-validation PR-AUC",
                        "Mean average precision across 5 stratified folds on the training split",
                        "query_stats",
                    )
                )
                if cv is not None and not cv.empty:
                    cv_sorted = cv.sort_values("average_precision_mean", ascending=False)
                    top_cv = cv_sorted.iloc[0]
                    st.echarts_chart(
                        charts.horizontal_ranking_chart(
                            cv_sorted["model"].tolist(),
                            cv_sorted["average_precision_mean"].tolist(),
                            highlight=[key == selected_key for key in cv_sorted["model_key"]],
                            decimals=4,
                            value_label="CV PR-AUC",
                        ),
                        height=60 + 28 * len(cv_sorted),
                        alt=(
                            f"Cross-validation PR-AUC for ten candidates; {top_cv['model']} has the highest "
                            f"mean average precision at {float(top_cv['average_precision_mean']):.4f}."
                        ),
                    )
                    st.caption("Bars show the mean across folds; ± standard deviations are listed in the table below.")
                else:
                    st.info("Run the pipeline to generate `cross_validation_results.csv`.")
        with right:
            with st.container(key="panel_perf_test_table"):
                c.render(
                    c.panel_head(
                        "Candidate test metrics",
                        "All 10 tuned algorithm × imbalance candidates on the held-out test set at their validation-optimal thresholds",
                        "table_rows",
                        c.badge("Sorted by PR-AUC", "cyan"),
                    )
                )
                ordered = test_table.sort_values("pr_auc", ascending=False)
                c.render(c.candidate_table(ordered, selected_key))
                st.caption(
                    "PR-AUC is the selection metric. The deployed candidate is highlighted and the best value "
                    "in each column is tinted cyan. Accuracy, cost, FP/FN counts and the full table are in the "
                    "expander below."
                )
        if cv is not None and not cv.empty:
            with st.expander("Cross-validation results table (mean ± std across 5 folds)"):
                cv_cols = [
                    "model",
                    "strategy",
                    "average_precision_mean",
                    "average_precision_std",
                    "recall_mean",
                    "recall_std",
                    "f1_mean",
                    "precision_mean",
                    "roc_auc_mean",
                ]
                cv_cols = [col for col in cv_cols if col in cv.columns]
                st.dataframe(
                    cv.sort_values("average_precision_mean", ascending=False)[cv_cols],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "model": st.column_config.TextColumn("Model", width="medium"),
                        "strategy": st.column_config.TextColumn("Strategy"),
                        "average_precision_mean": st.column_config.NumberColumn("PR-AUC mean", format="%.4f"),
                        "average_precision_std": st.column_config.NumberColumn("PR-AUC std", format="%.4f"),
                        "recall_mean": st.column_config.NumberColumn("Recall mean", format="%.4f"),
                        "recall_std": st.column_config.NumberColumn("Recall std", format="%.4f"),
                        "f1_mean": st.column_config.NumberColumn("F1 mean", format="%.4f"),
                        "precision_mean": st.column_config.NumberColumn("Precision mean", format="%.4f"),
                        "roc_auc_mean": st.column_config.NumberColumn("ROC-AUC mean", format="%.4f"),
                    },
                    alt="Table of five-fold cross-validation mean and standard deviation metrics for every candidate.",
                )
        with st.expander("Candidate test metrics — full table (accuracy, cost, FP / FN counts)"):
            full_cols = [
                "model",
                "strategy",
                "threshold",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "pr_auc",
                "roc_auc",
                "mcc",
                "FP",
                "FN",
                "total_cost",
            ]
            full_cols = [col for col in full_cols if col in ordered.columns]
            st.dataframe(
                ordered[full_cols],
                hide_index=True,
                width="stretch",
                height=33 * (len(ordered) + 1) + 1,
                column_config={
                    "model": st.column_config.TextColumn("Model", width="medium"),
                    "strategy": st.column_config.TextColumn("Imbalance strategy"),
                    "threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
                    "accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                    "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                    "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                    "f1": st.column_config.NumberColumn("F1", format="%.4f"),
                    "pr_auc": st.column_config.ProgressColumn(
                        "PR-AUC", format="%.4f", min_value=0.0, max_value=1.0
                    ),
                    "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                    "mcc": st.column_config.NumberColumn("MCC", format="%.4f"),
                    "FP": st.column_config.NumberColumn("FP", format="%d"),
                    "FN": st.column_config.NumberColumn("FN", format="%d"),
                    "total_cost": st.column_config.NumberColumn("Cost", format="%.0f"),
                },
                alt=(
                    "Table of test metrics for all ten candidates sorted by PR-AUC. "
                    f"The selected model row has PR-AUC {float(selected_row.iloc[0]['pr_auc']):.4f}."
                    if not selected_row.empty
                    else "Table of test metrics for all ten candidates sorted by PR-AUC."
                ),
            )
        st.caption(
            "Model selection used validation PR-AUC only: XGBoost + class weights (0.8796) narrowly beat "
            "LightGBM + class weights (0.8774). The deployed bundle was then refit on train + validation and "
            "evaluated once on the untouched test set."
        )
    else:
        st.info("Run the pipeline to generate `test_metrics.csv`.")


def _cost_scenarios_tab() -> None:
    scenarios = data.read_artifact("cost_scenarios_test.csv")
    if scenarios is None or scenarios.empty:
        st.info("Run the pipeline to generate `cost_scenarios_test.csv`.")
        return
    left, right = st.columns([1.1, 1], gap="small")
    with left:
        with st.container(key="panel_perf_cost_scenarios"):
            c.render(
                c.panel_head(
                    "Test cost across cost assumptions",
                    "Each scenario re-selects the threshold on validation data, then reports held-out test cost",
                    "balance",
                    c.badge("10:1 default highlighted", "cyan"),
                )
            )
            st.echarts_chart(
                charts.cost_scenarios_chart(scenarios),
                height=310,
                alt=(
                    "Bar chart of test total cost for each missed-fraud to false-alarm cost ratio; "
                    "the 10:1 scenario is highlighted."
                ),
            )
            st.caption(
                "When a false alarm is as expensive as a missed fraud (1:1), the validation-optimal threshold "
                "moves to 0.99, precision rises and recall falls. The 10:1 assumption is a stated business "
                "choice, not a universal truth."
            )
    with right:
        with st.container(key="panel_perf_cost_table"):
            c.render(c.panel_head(
                "Cost scenario table",
                "Validation-optimal threshold and resulting test outcomes",
                "table_rows",
            ))
            c.render(c.cost_scenario_table(scenarios))
            st.caption(
                "Each row re-selects the threshold on validation data under a different missed-fraud : false-alarm "
                "cost ratio, then reports held-out test outcomes. The 10:1 default is highlighted; the lowest test "
                "cost is tinted cyan."
            )


def _robustness_tab(payload: dict[str, Any]) -> None:
    time_df = data.read_artifact("time_based_comparison.csv")
    if time_df is None or time_df.empty:
        st.info("Run the pipeline to generate `time_based_comparison.csv`.")
        return
    random_row = time_df[time_df["split"].str.contains("random", case=False, na=False)]
    future_row = time_df[time_df["split"].str.contains("time", case=False, na=False)]
    top_left, top_right = st.columns([1.15, 1], gap="small")
    with top_left:
        with st.container(key="panel_perf_robustness_chart"):
            c.render(
                c.panel_head(
                    "Random split vs future window",
                    "Same model family trained and evaluated on a temporal hold-out instead of a random stratified split",
                    "timeline",
                )
            )
            if not random_row.empty and not future_row.empty:
                r = random_row.iloc[0]
                f = future_row.iloc[0]
                chart_df = pd.DataFrame(
                    {
                        "metric": ["PR-AUC", "Recall", "F1", "Precision"],
                        "Random stratified": [
                            float(r["pr_auc"]),
                            float(r["recall"]),
                            float(r["f1"]),
                            float(r["precision"]),
                        ],
                        "Future (time-based)": [
                            float(f["pr_auc"]),
                            float(f["recall"]),
                            float(f["f1"]),
                            float(f["precision"]),
                        ],
                    }
                )
                st.echarts_chart(
                    charts.grouped_bars(
                        chart_df,
                        "metric",
                        ["Random stratified", "Future (time-based)"],
                        [charts.CYAN, charts.VIOLET],
                    ),
                    height=310,
                    alt=(
                        f"Grouped bars comparing random stratified and time-based future test splits: PR-AUC "
                        f"{float(r['pr_auc']):.3f} vs {float(f['pr_auc']):.3f}, recall {float(r['recall']):.3f} vs "
                        f"{float(f['recall']):.3f}."
                    ),
                )
                st.caption(
                    f"The future window uses a threshold of {float(f['threshold']):.2f} selected on its own "
                    "validation period. Recall falls from "
                    f"{float(r['recall']):.3f} to {float(f['recall']):.3f} while cost rises from "
                    f"{float(r['total_cost']):.0f} to {float(f['total_cost']):.0f} — evidence that fraud patterns drift over time."
                )
        with st.expander("Time-based comparison table"):
            st.dataframe(
                time_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "split": st.column_config.TextColumn("Split"),
                    "threshold": st.column_config.NumberColumn("Threshold", format="%.2f"),
                    "precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                    "recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                    "f1": st.column_config.NumberColumn("F1", format="%.4f"),
                    "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                    "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                    "FP": st.column_config.NumberColumn("FP", format="%d"),
                    "FN": st.column_config.NumberColumn("FN", format="%d"),
                    "total_cost": st.column_config.NumberColumn("Cost", format="%.0f"),
                },
                alt="Table comparing random stratified and time-based future test performance.",
            )
    with top_right:
        with st.container(key="panel_perf_robustness_notes"):
            c.render(
                c.panel_head(
                    "Why robustness matters",
                    "A random split flatters fraud models because fraud patterns repeat across the two days.",
                    "science",
                )
            )
            c.render(
                c.card_grid(
                    [
                        {
                            "title": "Future-window test",
                            "icon": "timeline",
                            "tone_name": "cyan",
                            "body": (
                                "Train on the first part of the 48-hour window and test on transactions that arrive "
                                "later. This mimics real deployment more closely than shuffling transactions."
                            ),
                        },
                        {
                            "title": "What changed",
                            "icon": "trending_down",
                            "tone_name": "violet",
                            "body": (
                                f"PR-AUC {float(random_row.iloc[0]['pr_auc']) if not random_row.empty else 0:.3f} → "
                                f"{float(future_row.iloc[0]['pr_auc']) if not future_row.empty else 0:.3f}, recall "
                                f"{float(random_row.iloc[0]['recall']) if not random_row.empty else 0:.3f} → "
                                f"{float(future_row.iloc[0]['recall']) if not future_row.empty else 0:.3f}. The model "
                                "stays strong but misses more fraud when the future is genuinely unseen."
                            ),
                        },
                        {
                            "title": "Operational takeaway",
                            "icon": "update",
                            "tone_name": "amber",
                            "body": (
                                "Monitor recall and score distributions continuously, re-tune thresholds on recent "
                                "labelled data, and keep a human review queue for borderline alerts."
                            ),
                        },
                    ]
                )
            )
    st.caption(
        "Both experiments stay leakage-free: preprocessing and any imbalance handling are fitted inside the "
        "training folds only. See the Model Information page for the full leakage demonstration."
    )


def _gallery_tab() -> None:
    figures = data.list_figures()
    if not figures:
        st.info("Run the pipeline to generate figures in `artifacts/figures`.")
        return
    names = [path.name for path in figures]
    default_index = names.index("18_feature_importance.png") if "18_feature_importance.png" in names else 0
    choice = st.selectbox(
        "Choose a report figure",
        names,
        index=default_index,
        format_func=_figure_label,
        key="perf_figure_select",
        help="Original Matplotlib figures generated by the offline pipeline, preserved alongside the interactive dashboards.",
    )
    path = data.figures_dir() / choice
    caption = data.figure_caption(choice)
    st.image(str(path), caption=caption, width="stretch", alt=caption)


def render(predictor, threshold: float, meta: dict[str, Any], metrics: dict[str, Any]) -> None:
    payload = data.results()
    stored_threshold = float(metrics.get("threshold", predictor.threshold))
    accuracy = float(metrics.get("accuracy", 0.0))
    precision = float(metrics.get("precision", 0.0))
    recall = float(metrics.get("recall", 0.0))
    f1 = float(metrics.get("f1", 0.0))
    pr_auc = float(metrics.get("pr_auc", 0.0))
    roc_auc = float(metrics.get("roc_auc", 0.0))
    mcc = float(metrics.get("mcc", 0.0))
    specificity = float(metrics.get("specificity", 0.0))
    tn, fp, fn, tp = (int(metrics.get(k, 0)) for k in ("TN", "FP", "FN", "TP"))
    cost = float(metrics.get("total_cost", 0.0))
    cost_fn = float(meta.get("cost_fn", 10.0))
    cost_fp = float(meta.get("cost_fp", 1.0))

    c.render(
        c.page_head(
            "Model evaluation",
            "Model performance",
            "Held-out test performance of the deployed XGBoost risk engine at its validation-selected "
            "operating point, with discrimination, calibration, cost and explainability evidence.",
            "leaderboard",
        )
    )

    c.render(
        c.stat_grid(
            [
                {
                    "label": "Accuracy",
                    "value": f"{accuracy:.4f}",
                    "icon": "verified",
                    "bar": accuracy,
                    "bar_tone": "fs-stat-bar--green",
                    "foot": f"{(tn + tp):,} of {tn + fp + fn + tp:,} correct",
                },
                {
                    "label": "Precision",
                    "value": f"{precision:.4f}",
                    "icon": "target",
                    "bar": precision,
                    "foot": "TP / (TP + FP)",
                },
                {
                    "label": "Recall",
                    "value": f"{recall:.4f}",
                    "icon": "radar",
                    "bar": recall,
                    "bar_tone": "fs-stat-bar--violet",
                    "foot": f"{tp} of {tp + fn} frauds caught",
                },
                {
                    "label": "F1-score",
                    "value": f"{f1:.4f}",
                    "icon": "balance",
                    "bar": f1,
                    "bar_tone": "fs-stat-bar--green",
                    "foot": "Harmonic mean of P & R",
                },
                {
                    "label": "PR-AUC",
                    "value": f"{pr_auc:.4f}",
                    "icon": "show_chart",
                    "bar": pr_auc,
                    "bar_tone": "fs-stat-bar--violet",
                    "foot": "Primary metric · random 0.0017",
                },
                {
                    "label": "ROC-AUC",
                    "value": f"{roc_auc:.4f}",
                    "icon": "timeline",
                    "bar": roc_auc,
                    "foot": "Ranking quality across cut-offs",
                },
                {
                    "label": "MCC",
                    "value": f"{mcc:.4f}",
                    "icon": "query_stats",
                    "bar": max(0.0, mcc),
                    "bar_tone": "fs-stat-bar--amber",
                    "foot": "Balanced quality · −1 to +1",
                },
            ]
        )
    )

    dummy = payload.get("dummy_baseline", {})
    dummy_accuracy = float(dummy.get("accuracy", 0.9983))
    dummy_recall = float(dummy.get("recall", 0.0))
    c.render(
        c.callout(
            f"<b>Accuracy is not enough.</b> An always-legitimate dummy classifier scores "
            f"<b>{dummy_accuracy * 100:.2f}%</b> accuracy but catches <b>{dummy_recall * 100:.0f}%</b> of fraud. "
            f"At threshold <b>{stored_threshold:.2f}</b> the deployed model catches <b>{recall * 100:.1f}%</b> of "
            f"held-out fraud with <b>{fp}</b> false alarms, reaching <b>{pr_auc:.3f}</b> PR-AUC and "
            f"<b>{mcc:.3f}</b> MCC.",
            "warning",
        )
    )

    # ------------------------------------------------ confusion + error economics
    err = payload.get("error_analysis", {})
    missed_amount = float(err.get("missed_fraud_amount_sum", 0.0))
    false_alarm_amount = float(err.get("false_alarm_amount_sum", 0.0))
    avg_missed = float(err.get("avg_amount_missed_fraud", 0.0))
    avg_caught = float(err.get("avg_amount_caught_fraud", 0.0))
    half = payload.get("final_test_metrics_threshold_0.5", {})

    left, right = st.columns([1, 1.15], gap="small")
    with left:
        with st.container(key="panel_perf_confusion"):
            c.render(
                c.panel_head(
                    "Confusion matrix",
                    f"Held-out test set · {tn + fp + fn + tp:,} transactions at threshold {stored_threshold:.2f}",
                    "grid_view",
                )
            )
            st.echarts_chart(
                charts.confusion_heatmap(tn, fp, fn, tp),
                height=300,
                alt=(
                    f"Confusion matrix on the test set: {tn:,} true negatives, {fp} false positives, "
                    f"{fn} false negatives and {tp} true positives."
                ),
            )
            st.caption(
                f"Specificity {specificity:.4f} · false positive rate {fp / (tn + fp) * 100:.3f}% · "
                f"false negative rate {fn / (fn + tp) * 100:.1f}%."
            )
    with right:
        with st.container(key="panel_perf_economics"):
            c.render(
                c.panel_head(
                    "Operating point & error economics",
                    "Cost = 10 × missed fraud + 1 × false alarm (validation-selected threshold)",
                    "paid",
                    c.badge(f"Threshold {stored_threshold:.2f}", "cyan"),
                )
            )
            c.render(
                c.kv_grid(
                    [
                        ("Total test cost", f"{cost:.0f} units"),
                        ("Missed fraud", f"{fn} cases · {fn * cost_fn:.0f} units"),
                        ("False alarms", f"{fp} cases · {fp * cost_fp:.0f} units"),
                        ("Cost per 1,000 txns", f"{cost / (tn + fp + fn + tp) * 1000:.2f} units"),
                    ],
                    columns=4,
                )
            )
            c.render(
                c.metric_bars(
                    [
                        ("Sensitivity", recall, "violet"),
                        ("Specificity", specificity, "green"),
                        ("Precision", precision, "blue"),
                    ]
                )
            )
            c.render(
                c.callout(
                    f"<b>{fn} missed frauds</b> represented <b>${missed_amount:,.2f}</b> in transaction value "
                    f"(average ${avg_missed:,.2f} vs ${avg_caught:,.2f} for caught fraud). "
                    f"<b>{fp} false alarms</b> totalled <b>${false_alarm_amount:,.2f}</b> in flagged legitimate value.",
                    "info",
                )
            )
            if half:
                st.caption(
                    f"What if the cut-off were 0.50? On the test set: precision {float(half.get('precision', 0)):.3f}, "
                    f"recall {float(half.get('recall', 0)):.3f}, F1 {float(half.get('f1', 0)):.3f}, total cost "
                    f"{float(half.get('total_cost', 0)):.0f}. The 0.20 threshold was fixed on validation data before "
                    "seeing test labels; a 5-unit test-cost gap on 95 fraud cases is selection noise, not a reason to "
                    "re-tune on the test set."
                )

    # --------------------------------------------------------------- curves
    curve_payload = data.curves()
    left, right = st.columns(2, gap="small")
    with left:
        with st.container(key="panel_perf_roc"):
            c.render(
                c.panel_head(
                    "ROC curve",
                    f"True positive rate vs false positive rate · ROC-AUC {roc_auc:.3f}",
                    "show_chart",
                )
            )
            if curve_payload is not None and not curve_payload["roc"].empty:
                st.echarts_chart(
                    charts.roc_chart(curve_payload["roc"], curve_payload["roc_auc"]),
                    height=320,
                    alt=(
                        f"ROC curve of the deployed model on the held-out test set, ROC-AUC "
                        f"{curve_payload['roc_auc']:.3f}; the curve rises steeply toward the top-left corner."
                    ),
                )
            else:
                st.info("Run the pipeline to generate test predictions for the ROC curve.")
    with right:
        with st.container(key="panel_perf_pr"):
            c.render(
                c.panel_head(
                    "Precision-Recall curve",
                    f"Precision vs recall · PR-AUC {pr_auc:.3f} vs no-skill prevalence 0.17%",
                    "timeline",
                )
            )
            if curve_payload is not None and not curve_payload["pr"].empty:
                st.echarts_chart(
                    charts.pr_chart(curve_payload["pr"], curve_payload["pr_auc"], curve_payload["prevalence"]),
                    height=320,
                    alt=(
                        f"Precision-Recall curve on the held-out test set, PR-AUC {pr_auc:.3f} against a "
                        "no-skill baseline equal to the 0.17 percent fraud prevalence."
                    ),
                )
            else:
                st.info("Run the pipeline to generate test predictions for the PR curve.")
    st.caption(
        "Curves are computed from the saved final test predictions (56,746 transactions). PR-AUC is the primary "
        "discrimination metric on this imbalanced dataset because it focuses on the minority fraud class."
    )

    # ------------------------------------------------------- threshold & cost
    threshold_df = data.read_artifact("threshold_analysis.csv")
    if threshold_df is not None and not threshold_df.empty:
        left, right = st.columns(2, gap="small")
        with left:
            with st.container(key="panel_perf_threshold"):
                c.render(
                    c.panel_head(
                        "Threshold trade-offs",
                        "Validation set · precision, recall and F1 as the decision cut-off moves from 0.01 to 0.99",
                        "tune",
                    )
                )
                st.echarts_chart(
                    charts.threshold_metrics_chart(threshold_df, stored_threshold),
                    height=310,
                    alt=(
                        "Line chart of validation precision, recall and F1 across thresholds 0.01 to 0.99, with a "
                        f"marker at the selected threshold {stored_threshold:.2f}."
                    ),
                )
        with right:
            with st.container(key="panel_perf_cost_curve"):
                c.render(
                    c.panel_head(
                        "Cost-optimised threshold",
                        "Validation cost = 10 × false negatives + 1 × false positive; the selected cut-off minimises this curve",
                        "balance",
                    )
                )
                st.echarts_chart(
                    charts.threshold_cost_chart(threshold_df, stored_threshold),
                    height=310,
                    alt=(
                        "Validation cost curve across thresholds with a marker at the selected 0.20 cut-off, "
                        "which achieves the minimum validation cost of 130 units."
                    ),
                )
                st.caption(
                    f"Validation cost reaches its minimum at threshold {stored_threshold:.2f} (130 units). "
                    f"The same threshold yields test cost {cost:.0f} units: {fn * cost_fn:.0f} from missed fraud "
                    f"plus {fp * cost_fp:.0f} from false alarms."
                )

    # ---------------------------------------------------- feature importance
    c.render(
        c.section_head(
            "Explainability",
            "Global feature importance from three complementary methods. V1–V28 are anonymised PCA components, so these describe model behaviour, not commercial causes.",
            "psychology",
        )
    )
    native = data.importance_table("native", top_n=10)
    shap_table = data.importance_table("shap", top_n=10)
    left, right = st.columns(2, gap="small")
    with left:
        with st.container(key="panel_perf_native"):
            c.render(
                c.panel_head(
                    "Native feature importance",
                    "XGBoost gain importance — contribution of each feature to split improvements",
                    "bar_chart",
                    c.badge("Tree model", "cyan"),
                )
            )
            if native is not None and not native.empty:
                top_feature = native.iloc[0]
                st.echarts_chart(
                    charts.importance_horizontal_bar(native, decimals=3),
                    height=60 + 26 * len(native),
                    alt=(
                        f"Horizontal bar chart of top 10 native XGBoost gain-importance features; "
                        f"{top_feature['feature']} dominates with {float(top_feature['importance']):.3f}."
                    ),
                )
            else:
                st.info("Run the pipeline to generate `feature_importance.csv`.")
    with right:
        with st.container(key="panel_perf_shap"):
            c.render(
                c.panel_head(
                    "SHAP explainability",
                    "Mean absolute SHAP value — average magnitude each feature pushes predictions",
                    "psychology",
                    c.badge("Mean |SHAP|", "violet"),
                )
            )
            if shap_table is not None and not shap_table.empty:
                top_shap = shap_table.iloc[0]
                st.echarts_chart(
                    charts.importance_horizontal_bar(shap_table, decimals=3),
                    height=60 + 26 * len(shap_table),
                    alt=(
                        f"Horizontal bar chart of top 10 features by mean absolute SHAP value; "
                        f"{top_shap['feature']} leads with {float(top_shap['importance']):.3f}."
                    ),
                )
            else:
                st.info("Run the pipeline to generate `shap_importance.csv`.")
    st.caption(
        "Native gain, mean |SHAP| and permutation rankings broadly agree on V14, V4, V10 and V8 as the strongest "
        "drivers. SHAP values describe how the model uses anonymised components; they must not be presented as "
        "real customer attributes."
    )
    permutation = data.importance_table("permutation", top_n=12)
    if permutation is not None and not permutation.empty:
        with st.expander("Permutation importance (model-agnostic)", expanded=False):
            c.render(
                c.panel_head(
                    "Permutation importance",
                    "Drop in ROC-AUC when a feature's values are randomly shuffled — measures reliance without using tree structure",
                    "shuffle",
                )
            )
            st.echarts_chart(
                charts.importance_horizontal_bar(permutation, decimals=4),
                height=60 + 26 * len(permutation),
                alt=(
                    "Horizontal bar chart of permutation importance — ROC-AUC drop when each feature is shuffled; "
                    f"{permutation.iloc[0]['feature']} has the largest drop at {float(permutation.iloc[0]['importance']):.4f}."
                ),
            )

    # --------------------------------------------------------- sub-tabs
    c.render(
        c.section_head(
            "Evaluation deep-dive",
            "Candidate comparison, cost sensitivity, temporal robustness and the original report figures.",
            "folder_open",
        )
    )
    perf_tabs = st.tabs(["Model comparison", "Cost scenarios", "Robustness & future data", "Original figures"])
    selected_key = str(payload.get("best_model", {}).get("model_key", "xgb_class_weight"))
    with perf_tabs[0]:
        _model_comparison_tab(payload, selected_key)
    with perf_tabs[1]:
        _cost_scenarios_tab()
    with perf_tabs[2]:
        _robustness_tab(payload)
    with perf_tabs[3]:
        _gallery_tab()
