"""Batch CSV scoring page."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.data import DataValidationError
from src.evaluation import classification_metrics
from ui import charts, components as c, data

CHUNK_SIZE = 2500


def _score_batch(predictor, frame: pd.DataFrame, threshold: float, progress) -> pd.DataFrame:
    """Score a batch in chunks with a real progress indicator (no fake delays)."""
    total = len(frame)
    if total == 0:
        raise ValueError("The uploaded CSV contains no transaction rows.")
    if total <= CHUNK_SIZE:
        progress.progress(0.35, text=f"Scoring {total:,} transactions with the deployed pipeline...")
        scored = predictor.predict(frame, threshold=threshold)
        return scored
    parts: list[pd.DataFrame] = []
    for start in range(0, total, CHUNK_SIZE):
        chunk = frame.iloc[start : start + CHUNK_SIZE]
        parts.append(predictor.predict(chunk, threshold=threshold))
        done = min(start + len(chunk), total)
        progress.progress(
            done / total,
            text=f"Scoring transactions... {done:,} of {total:,}",
        )
    return pd.concat(parts, ignore_index=True)


def _batch_distribution(scored: pd.DataFrame) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, 21)
    labels = [f"{int(edges[i] * 100)}–{int(edges[i + 1] * 100)}%" for i in range(len(edges) - 1)]
    counts, _ = np.histogram(scored["fraud_probability"].to_numpy(dtype=float), bins=edges)
    return pd.DataFrame({"bucket": labels, "count": counts.astype(int)})


def _decision_style(value: Any) -> str:
    if value == "FRAUD":
        return "color:#FDA4AF;font-weight:650;"
    if value == "LEGITIMATE":
        return "color:#6EE7B7;font-weight:600;"
    return ""


def _risk_style(value: Any) -> str:
    return {
        "Fraud": "color:#FDA4AF;font-weight:650;",
        "Suspicious": "color:#FCD34D;font-weight:600;",
        "Low": "color:#93C5FD;",
    }.get(str(value), "")


def _actual_style(value: Any) -> str:
    if value == "Fraud":
        return "color:#FDA4AF;font-weight:650;"
    if value == "Legitimate":
        return "color:#93A4C0;"
    return ""


def _schema_html() -> str:
    chips = [
        f'<span class="fs-chip fs-chip--blue">{c.icon("view_column")}Time</span>',
        f'<span class="fs-chip fs-chip--blue">{c.icon("view_column")}V1–V28</span>',
        f'<span class="fs-chip fs-chip--blue">{c.icon("view_column")}Amount</span>',
        f'<span class="fs-chip fs-chip--green">{c.icon("verified")}Class · optional</span>',
    ]
    return '<div class="fs-hero-chips" style="margin-top:.15rem;">' + "".join(chips) + "</div>"


def render(predictor, threshold: float, meta: dict[str, Any]) -> None:
    c.render(
        c.page_head(
            "Batch operations",
            "Batch analysis",
            "Score an entire CSV of transactions with the deployed model. The bundled sample lets you "
            "try the workflow instantly; a Class column enables live evaluation against ground truth.",
            "upload_file",
        )
    )

    with st.container(key="panel_batch_upload"):
        c.render(
            c.panel_head(
                "Upload transaction file",
                "Drag and drop a CSV with Time, V1–V28 and Amount columns. Class is optional and unlocks live metrics.",
                "upload_file",
                c.badge("CSV · one row per transaction", "cyan"),
            )
        )
        c.render(_schema_html())
        use_sample = st.toggle(
            "Use the bundled 250-row demo batch (includes fraud examples)",
            value=False,
            key="batch_use_sample",
            help=(
                "Loads a deterministic, outcome-balanced 250-row demo batch built from the saved test predictions: "
                "40 caught fraud, 10 missed fraud, 13 false alarms and 187 clear legitimate transactions."
            ),
        )
        uploaded = st.file_uploader(
            "Upload transactions CSV",
            type=["csv"],
            disabled=use_sample,
            label_visibility="collapsed",
            help="Required columns: Time, V1…V28, Amount. Optional: Class (0 = legitimate, 1 = fraud).",
        )

    frame: pd.DataFrame | None = None
    source_name = ""
    if use_sample:
        frame = data.demo_batch()
        source_name = "bundled demo batch · enriched from saved test predictions"
        if frame is None:
            st.error(
                "The saved test predictions needed for the demo batch are missing. "
                "Run `python run_pipeline.py` to regenerate artifacts."
            )
    elif uploaded is not None:
        source_name = uploaded.name
        try:
            frame = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            frame = None

    if frame is None and not use_sample:
        c.render(
            c.empty_state(
                "upload_file",
                "No file loaded yet",
                "Drop a CSV into the upload area above, or switch on the bundled 250-row demo batch "
                "to see scoring, live evaluation and downloads in action.",
                ["Time", "V1–V28", "Amount", "Class (optional)"],
            )
        )
        return

    if frame is None:
        return

    t0 = time.perf_counter()
    progress = st.progress(0.0, text="Validating CSV...")
    scored: pd.DataFrame | None = None
    try:
        if frame.empty:
            raise ValueError("The file contains a header but no transaction rows.")
        scored = _score_batch(predictor, frame, threshold, progress)
        elapsed = time.perf_counter() - t0
        progress.progress(
            1.0,
            text=f"Completed · scored {len(scored):,} transactions in {elapsed:.2f}s",
        )
    except (DataValidationError, ValueError) as exc:
        progress.empty()
        st.error(f"Input validation failed: {exc}")
    except pd.errors.ParserError as exc:
        progress.empty()
        st.error(f"Could not parse CSV: {exc}")
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        progress.empty()
        st.error(f"Batch scoring failed: {exc}")

    if scored is None or scored.empty:
        return

    n_total = len(scored)
    n_fraud = int((scored["decision"] == "FRAUD").sum())
    n_clear = n_total - n_fraud
    highest = float(scored["fraud_probability"].max())
    flag_rate = n_fraud / n_total

    c.render(
        c.kpi_grid(
            [
                {
                    "label": "Transactions scored",
                    "value": f"{n_total:,}",
                    "icon": "receipt_long",
                    "tone": "blue",
                    "trend": "Loaded",
                    "trend_tone": "info",
                    "trend_icon": "task_alt",
                    "note": f"{source_name} · {frame.shape[1]:,} columns",
                },
                {
                    "label": "Flagged as fraud",
                    "value": f"{n_fraud:,}",
                    "icon": "gpp_maybe",
                    "tone": "rose",
                    "trend": f"{flag_rate * 100:.2f}% flag rate",
                    "trend_tone": "warn" if n_fraud else "good",
                    "trend_icon": "pie_chart",
                    "note": f"decision threshold {threshold:.2f}",
                },
                {
                    "label": "Cleared as legitimate",
                    "value": f"{n_clear:,}",
                    "icon": "verified_user",
                    "tone": "green",
                    "trend": f"{(1 - flag_rate) * 100:.2f}% of batch",
                    "trend_tone": "good",
                    "trend_icon": "check_circle",
                    "note": "below threshold",
                },
                {
                    "label": "Highest fraud probability",
                    "value": f"{highest * 100:.2f}%",
                    "icon": "priority_high",
                    "tone": "amber",
                    "trend": "Peak risk score",
                    "trend_tone": "bad" if highest >= threshold else "good",
                    "trend_icon": "speed",
                    "note": f"{'above' if highest >= threshold else 'below'} threshold {threshold:.2f}",
                },
            ]
        )
    )

    c.render(
        c.callout(
            f"Scored <b>{n_total:,}</b> transactions from <b>{source_name}</b> in "
            f"<b>{elapsed:.2f}s</b> at threshold <b>{threshold:.2f}</b>. "
            "Adjust the slider in the sidebar to re-score the batch at a different operating point.",
            "bolt",
        )
    )

    live: dict[str, Any] | None = None
    single_class_note = False
    if "Class" in scored.columns:
        try:
            y_true = scored["Class"].astype(int)
            if y_true.nunique() < 2:
                single_class_note = True
            else:
                live = classification_metrics(
                    y_true,
                    scored["fraud_probability"].to_numpy(),
                    threshold=threshold,
                    cost_fn=meta.get("cost_fn", 10),
                    cost_fp=meta.get("cost_fp", 1),
                )
        except Exception as exc:
            st.warning(f"Could not compute live metrics: {exc}")

    if single_class_note:
        present = "fraud" if int(scored["Class"].astype(int).max()) == 1 else "legitimate"
        c.render(
            c.callout(
                "A <b>Class</b> column was found, but every labelled row in this batch is "
                f"<b>{present}</b>. Precision, recall, PR-AUC and MCC need both classes to be meaningful, "
                "so live metrics are skipped. Predictions, risk scores and the score distribution below "
                "are still valid — upload a batch that contains at least one fraud row and one legitimate "
                "row to unlock live evaluation.",
                "info",
                "info",
            )
        )

    if live is not None:
        c.render(
            c.section_head(
                "Live evaluation",
                "Ground-truth labels detected in the Class column — metrics computed on this upload only.",
                "fact_check",
                c.badge("Labels detected", "green", dot=True),
            )
        )
        c.render(
            c.stat_grid(
                [
                    {
                        "label": "Precision",
                        "value": f"{live['precision']:.3f}",
                        "icon": "target",
                        "bar": live["precision"],
                        "foot": "TP / (TP + FP)",
                    },
                    {
                        "label": "Recall",
                        "value": f"{live['recall']:.3f}",
                        "icon": "radar",
                        "bar": live["recall"],
                        "bar_tone": "fs-stat-bar--violet",
                        "foot": "TP / (TP + FN)",
                    },
                    {
                        "label": "F1-score",
                        "value": f"{live['f1']:.3f}",
                        "icon": "balance",
                        "bar": live["f1"],
                        "bar_tone": "fs-stat-bar--green",
                        "foot": "Harmonic mean",
                    },
                    {
                        "label": "PR-AUC",
                        "value": f"{live['pr_auc']:.3f}",
                        "icon": "show_chart",
                        "bar": live["pr_auc"],
                        "bar_tone": "fs-stat-bar--violet",
                        "foot": "Precision-recall AUC",
                    },
                    {
                        "label": "MCC",
                        "value": f"{live['mcc']:.3f}",
                        "icon": "query_stats",
                        "bar": max(0.0, min(1.0, float(live["mcc"]))),
                        "bar_tone": "fs-stat-bar--amber",
                        "foot": "Matthews correlation",
                    },
                ]
            )
        )
        c.render(
            c.callout(
                f"<b>TP</b> {int(live['TP'])} · <b>FP</b> {int(live['FP'])} · "
                f"<b>FN</b> {int(live['FN'])} · <b>TN</b> {int(live['TN'])} · "
                f"total cost <b>{float(live['total_cost']):.0f}</b> units at "
                f"{float(meta.get('cost_fn', 10)):.0f}× missed fraud + {float(meta.get('cost_fp', 1)):.0f}× false alarm.",
                "fact_check",
            )
        )

    dist = _batch_distribution(scored)
    if live is not None:
        left, right = st.columns([1, 1.22], gap="small")
        with left:
            with st.container(key="panel_batch_confusion"):
                c.render(
                    c.panel_head(
                        "Confusion matrix",
                        f"Batch outcomes at threshold {threshold:.2f}",
                        "grid_view",
                    )
                )
                st.echarts_chart(
                    charts.confusion_heatmap(live["TN"], live["FP"], live["FN"], live["TP"]),
                    height=280,
                    alt=(
                        f"Batch confusion matrix: {int(live['TN'])} true negatives, {int(live['FP'])} false positives, "
                        f"{int(live['FN'])} false negatives and {int(live['TP'])} true positives."
                    ),
                )
        with right:
            with st.container(key="panel_batch_distribution"):
                c.render(
                    c.panel_head(
                        "Score distribution",
                        "Distribution of fraud probabilities across the uploaded batch, with active threshold",
                        "bar_chart",
                    )
                )
                st.echarts_chart(
                    charts.batch_distribution_chart(dist, threshold),
                    height=280,
                    alt=(
                        f"Histogram of fraud probabilities in the uploaded batch of {n_total:,} transactions, "
                        f"with a marker at the active threshold of {threshold:.2f}."
                    ),
                )
    else:
        with st.container(key="panel_batch_distribution"):
            c.render(
                c.panel_head(
                    "Score distribution",
                    "Distribution of fraud probabilities across the uploaded batch, with active threshold",
                    "bar_chart",
                    c.badge("Upload a Class column for live metrics", "neutral"),
                )
            )
            st.echarts_chart(
                charts.batch_distribution_chart(dist, threshold),
                height=300,
                alt=(
                    f"Histogram of fraud probabilities in the uploaded batch of {n_total:,} transactions, "
                    f"with a marker at the active threshold of {threshold:.2f}."
                ),
            )

    c.render(
        c.section_head(
            "Scored transactions",
            "Top 50 highest-risk transactions from the batch. The download contains every row with its probability, decision and risk band.",
            "table_rows",
            c.badge(f"{n_fraud} flagged", "rose" if n_fraud else "green", dot=True),
        )
    )
    with st.container(key="panel_batch_table"):
        display = scored.sort_values("fraud_probability", ascending=False).head(50).copy().reset_index(drop=True)
        display.insert(0, "Time (h)", (display["Time"].astype(float) / 3600.0).round(2))
        display_cols = ["Time (h)", "Amount", "fraud_probability", "decision", "risk_level"]
        has_actual = "Class" in display.columns
        if has_actual:
            display["Actual"] = (
                display["Class"].map({0: "Legitimate", 1: "Fraud"}).fillna(display["Class"].astype(str))
            )
            display_cols.insert(2, "Actual")
        column_config: dict[str, Any] = {
            "Time (h)": st.column_config.NumberColumn("Time (h)", format="%.2f", help="Hours from the start of the 48-hour dataset window."),
            "Amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "Actual": st.column_config.TextColumn("Actual outcome", help="Ground truth label from the Class column: Legitimate or Fraud."),
            "fraud_probability": st.column_config.ProgressColumn(
                "Fraud probability",
                format="percent",
                min_value=0.0,
                max_value=1.0,
                help="Model probability of fraud (conditional bar shows risk at a glance).",
            ),
            "decision": st.column_config.TextColumn("Decision", help="Threshold applied to fraud_probability."),
            "risk_level": st.column_config.TextColumn("Risk band", help="Low / Suspicious / Fraud relative to the threshold."),
        }
        table = display[display_cols]
        styled = (
            table.style.map(_actual_style, subset=["Actual"])
            .map(_decision_style, subset=["decision"])
            .map(_risk_style, subset=["risk_level"])
        )
        st.dataframe(
            styled,
            hide_index=True,
            width="stretch",
            height=430,
            column_config=column_config,
            alt=(
                f"Table of the 50 highest-risk transactions in the batch. {n_fraud} of {n_total} "
                f"transactions are flagged as fraud at threshold {threshold:.2f}; the Decision, Risk band and "
                "Actual outcome columns are colour-coded."
            ),
        )
        st.caption(
            "Time is shown in hours from the start of the 48-hour dataset window. The probability column "
            "renders as a conditional bar; decisions, risk bands and actual outcomes are colour-coded. "
            "The download contains every row, not just the top 50."
        )

    st.download_button(
        "Download scored transactions (CSV)",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name="scored_transactions.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
    with st.expander("Preview scored output columns"):
        st.dataframe(
            scored.head(10),
            hide_index=True,
            width="stretch",
            alt="Preview of the first ten scored transactions including all original columns and appended prediction columns.",
        )
