"""Single-transaction fraud analysis page."""
from __future__ import annotations

from typing import Any

import streamlit as st

from src.config import FEATURES
from src.data import DataValidationError
from src.predict import ModelBundleError, risk_level, sample_transaction
from ui import charts, components as c, data

PRESETS = ["Custom (neutral)", "Legitimate example", "Fraud example"]
STATE_KEY = "single_result"
ERROR_KEY = "single_error"


def _defaults_for(predictor, preset: str) -> dict[str, float]:
    if preset == "Legitimate example":
        return {k: float(v) for k, v in sample_transaction(predictor, "legitimate").items()}
    if preset == "Fraud example":
        return {k: float(v) for k, v in sample_transaction(predictor, "fraud").items()}
    return {feature: 0.0 for feature in FEATURES}


def render(predictor, threshold: float, meta: dict[str, Any]) -> None:
    c.render(
        c.page_head(
            "Transaction analysis",
            "Score a single transaction",
            "Enter transaction features or load a held-out example, then inspect the decision, "
            "fraud probability and local SHAP drivers. V1–V28 are anonymised PCA components — "
            "leave them at 0 for a neutral custom transaction.",
            "radar",
        )
    )

    left, right = st.columns([1, 1.08], gap="large")

    with left:
        with st.container(key="panel_detection_form"):
            c.render(
                c.panel_head(
                    "Transaction input",
                    "Choose a quick-fill preset or enter your own feature values.",
                    "edit_note",
                )
            )
            preset = st.segmented_control(
                "Quick fill",
                PRESETS,
                default="Custom (neutral)",
                key="single_preset",
                help="Load a labelled example from the saved sample set, or start from a neutral all-zero transaction.",
                width="stretch",
            )
            preset = preset or "Custom (neutral)"
            defaults = _defaults_for(predictor, preset)

            with st.form("single_transaction_form", border=False):
                c1, c2 = st.columns(2, gap="small")
                time_value = c1.number_input(
                    "Time (seconds)",
                    min_value=0.0,
                    max_value=200_000.0,
                    value=float(defaults["Time"]),
                    step=1.0,
                    format="%.2f",
                    help="Seconds since the first transaction in the 2-day dataset window.",
                )
                amount_value = c2.number_input(
                    "Amount",
                    min_value=0.0,
                    max_value=1_000_000.0,
                    value=float(defaults["Amount"]),
                    step=1.0,
                    format="%.2f",
                    help="Transaction amount in the dataset's currency units.",
                )
                with st.expander("PCA features V1–V28 (advanced)", expanded=False):
                    st.caption(
                        "These 28 components are the result of a PCA transform in the original dataset. "
                        "They carry no direct business meaning."
                    )
                    v_values: dict[str, float] = {}
                    vcols = st.columns(4, gap="small")
                    for idx, feature in enumerate([f"V{j}" for j in range(1, 29)]):
                        v_values[feature] = vcols[idx % 4].number_input(
                            feature,
                            value=float(defaults.get(feature, 0.0)),
                            step=0.01,
                            format="%.6f",
                        )
                submitted = st.form_submit_button(
                    "Analyze transaction",
                    type="primary",
                    icon=":material/bolt:",
                    width="stretch",
                )

            c.render(
                c.callout(
                    "The decision threshold is controlled from the sidebar. "
                    f"Cost-optimised default: <b>{predictor.threshold:.2f}</b>. "
                    "Changing it re-evaluates this result instantly.",
                    "tune",
                )
            )

        if submitted:
            transaction = {"Time": float(time_value), "Amount": float(amount_value), **v_values}
            try:
                result = predictor.predict_one(transaction, threshold=threshold)
                explanation = None
                try:
                    explanation = predictor.explain(transaction, top_n=10)
                except Exception:
                    explanation = None
                st.session_state[STATE_KEY] = {
                    "transaction": transaction,
                    "probability": float(result["fraud_probability"]),
                    "explanation": explanation,
                }
                st.session_state.pop(ERROR_KEY, None)
            except (DataValidationError, ValueError, ModelBundleError) as exc:
                st.session_state[ERROR_KEY] = f"Invalid transaction: {exc}"
                st.session_state.pop(STATE_KEY, None)
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                st.session_state[ERROR_KEY] = f"Prediction failed: {exc}"
                st.session_state.pop(STATE_KEY, None)

    with right:
        error = st.session_state.get(ERROR_KEY)
        result_state = st.session_state.get(STATE_KEY)
        if error:
            st.error(error)

        if result_state:
            probability = float(result_state["probability"])
            decision = "FRAUD" if probability >= threshold else "LEGITIMATE"
            risk = risk_level(probability, threshold)
            transaction = result_state["transaction"]
            explanation = result_state.get("explanation")

            c.render(c.verdict_card(probability, threshold, decision, risk))

            if explanation is not None and not explanation.empty:
                expl_sorted = explanation.sort_values("shap_contribution", ascending=False)
                top_driver = expl_sorted.iloc[0]
                with st.container(key="panel_detection_shap"):
                    c.render(
                        c.panel_head(
                            "Why this decision?",
                            "Local SHAP contributions — how each feature pushed this transaction's fraud score",
                            "psychology",
                            c.badge("Local SHAP", "violet"),
                        )
                    )
                    st.echarts_chart(
                        charts.local_shap_chart(explanation),
                        height=60 + 27 * len(explanation),
                        alt=(
                            "Local SHAP feature contributions for this transaction. The largest positive "
                            f"contributor is {top_driver['feature']} at {float(top_driver['shap_contribution']):+.3f}, "
                            "pushing the transaction toward fraud; negative values push toward legitimate."
                        ),
                    )
                    st.caption(
                        "Rose bars push the prediction toward fraud; cyan bars push toward legitimate. "
                        "V1–V28 are anonymised, so drivers describe model behaviour only."
                    )
                    with st.expander("SHAP contribution table"):
                        table = expl_sorted[["feature", "value", "shap_contribution", "direction"]].copy()
                        table.columns = ["Feature", "Value", "SHAP contribution", "Direction"]
                        st.dataframe(
                            table,
                            hide_index=True,
                            width="stretch",
                            column_config={
                                "Value": st.column_config.NumberColumn(format="%.4f"),
                                "SHAP contribution": st.column_config.NumberColumn(format="%+.4f"),
                            },
                            alt="Table of local SHAP contributions per feature for the scored transaction.",
                        )
            else:
                st.info(
                    "Local SHAP is available for tree-based models only. "
                    "See the Model Performance page for global feature importance."
                )

            with st.expander("Transaction payload"):
                st.json({key: round(float(value), 6) for key, value in transaction.items()})
        else:
            with st.container(key="panel_detection_empty"):
                c.render(
                    c.empty_state(
                        "manage_search",
                        "Awaiting transaction",
                        "Configure the transaction on the left and select Analyze transaction to see the "
                        "model decision, fraud probability, risk band and local SHAP explanation.",
                        ["1 · Choose a preset", "2 · Tune features", "3 · Analyze"],
                    )
                )
                st.caption(
                    "Tip: pick the Fraud example preset to see a high-risk decision, or Legitimate example "
                    "to see a low-risk one. Both samples come from the saved held-out sample set."
                )
