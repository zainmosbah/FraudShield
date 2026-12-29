# -*- coding: utf-8 -*-
"""Streamlit application smoke and interaction tests using the official testing framework."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import DEFAULT_CONFIG

ROOT = Path(__file__).resolve().parents[1]

try:
    from streamlit.testing.v1 import AppTest

    HAS_APPTEST = True
except ImportError:  # pragma: no cover
    HAS_APPTEST = False

pytestmark = pytest.mark.skipif(
    not HAS_APPTEST or not DEFAULT_CONFIG.model_path.exists(),
    reason="streamlit testing framework or trained model bundle unavailable",
)

PAGE_LABELS = [
    ":material/space_dashboard: Overview",
    ":material/radar: Fraud Detection",
    ":material/upload_file: Batch Analysis",
    ":material/leaderboard: Model Performance",
    ":material/schema: Model Information",
]


def _fresh_app() -> "AppTest":
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, f"App raised on boot: {[e.value for e in at.exception]}"
    return at


def _goto(at: "AppTest", label: str) -> None:
    at.radio(key="nav_page").set_value(label).run()
    assert not at.exception, f"{label} raised: {[e.value for e in at.exception]}"


def _markdown(at: "AppTest") -> str:
    return "\n".join(str(m.value) for m in at.markdown)


def _click_button(at: "AppTest", label: str) -> None:
    matches = [b for b in at.button if b.label == label]
    assert matches, f"No button labelled {label!r}"
    matches[0].click().run()


# ---------------------------------------------------------------------------
# Shell, navigation and missing-model handling
# ---------------------------------------------------------------------------
def test_app_boots_without_exception():
    at = _fresh_app()
    # Hidden compatibility tabs keep the original smoke contract.
    labels = [t.label for t in at.tabs]
    assert any("Single transaction" in label for label in labels)
    assert any("Batch scoring" in label for label in labels)
    assert any("Model performance" in label for label in labels)
    # The real navigation is a five-page radio group in the sidebar.
    assert at.radio(key="nav_page").options == PAGE_LABELS


def test_every_page_renders_without_exception():
    at = _fresh_app()
    expected_copy = {
        PAGE_LABELS[0]: "Real-time intelligence for",
        PAGE_LABELS[1]: "Score a single transaction",
        PAGE_LABELS[2]: "Upload transaction file",
        PAGE_LABELS[3]: "Model performance",
        PAGE_LABELS[4]: "Model information",
    }
    for label, marker in expected_copy.items():
        _goto(at, label)
        assert marker in _markdown(at), f"{label} did not render its hero/header"
        assert at.radio(key="nav_page").value == label
    assert not at.error


def test_app_explains_missing_model(tmp_path, monkeypatch):
    """The app must show a helpful error instead of crashing when untrained."""
    missing = tmp_path / "missing.joblib"
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(missing))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert at.error


def test_threshold_slider_updates_topbar_and_session_state():
    at = _fresh_app()
    assert at.slider(key="threshold_slider").value == pytest.approx(0.20)
    at.slider(key="threshold_slider").set_value(0.50).run()
    assert not at.exception
    assert at.slider(key="threshold_slider").value == pytest.approx(0.50)
    md = _markdown(at)
    assert "Threshold 0.50" in md
    # The stored cost-optimal default is still displayed for comparison.
    assert "Cost-optimal 0.20" in md


# ---------------------------------------------------------------------------
# Fraud Detection page
# ---------------------------------------------------------------------------
def test_single_transaction_presets_produce_verdicts_and_shap():
    at = _fresh_app()
    _goto(at, PAGE_LABELS[1])
    assert at.segmented_control(key="single_preset").options == [
        "Custom (neutral)",
        "Legitimate example",
        "Fraud example",
    ]

    at.segmented_control(key="single_preset").set_value("Fraud example").run()
    _click_button(at, "Analyze transaction")
    fraud = at.session_state["single_result"]
    assert fraud["probability"] > 0.20
    md = _markdown(at)
    assert "Fraudulent transaction" in md
    assert "Why this decision?" in md
    assert any(e.label == "SHAP contribution table" for e in at.expander)
    assert any(e.label == "Transaction payload" for e in at.expander)
    assert len(at.echarts_chart) >= 1

    at.segmented_control(key="single_preset").set_value("Legitimate example").run()
    _click_button(at, "Analyze transaction")
    legit = at.session_state["single_result"]
    assert legit["probability"] < 0.20
    assert "Legitimate transaction" in _markdown(at)
    assert not at.exception
    assert not at.error


def test_single_transaction_respects_raised_threshold():
    at = _fresh_app()
    _goto(at, PAGE_LABELS[1])
    at.slider(key="threshold_slider").set_value(0.99).run()
    at.segmented_control(key="single_preset").set_value("Fraud example").run()
    _click_button(at, "Analyze transaction")
    result = at.session_state["single_result"]
    # The preset fraud probability is ~0.99965, so a 0.99 cut-off still catches
    # it; custom rows scoring below the cut-off are cleared instead.
    assert result["probability"] > 0.99
    assert "Fraudulent transaction" in _markdown(at)
    assert "Threshold 0.99" in _markdown(at)
    assert not at.exception


# ---------------------------------------------------------------------------
# Batch Analysis page
# ---------------------------------------------------------------------------
def test_batch_demo_shows_live_evaluation_table_and_download():
    at = _fresh_app()
    _goto(at, PAGE_LABELS[2])
    assert "No file loaded yet" in _markdown(at)

    at.toggle(key="batch_use_sample").set_value(True).run()
    assert not at.exception
    md = _markdown(at)
    assert "No file loaded yet" not in md
    # Four summary KPIs and five live-evaluation metrics.
    for label in (
        "Transactions scored",
        "Flagged as fraud",
        "Cleared as legitimate",
        "Highest fraud probability",
        "Live evaluation",
        "Precision",
        "Recall",
        "F1-score",
        "PR-AUC",
        "MCC",
    ):
        assert label in md, f"Missing batch output: {label}"
    assert "250" in md and "53" in md and "197" in md
    # The enriched demo batch contains real fraud and legitimate rows, so the
    # live metrics must be populated (precision 0.755, recall 0.800, F1 0.777).
    assert "0.755" in md and "0.800" in md and "0.777" in md and "0.943" in md and "0.719" in md

    frames = [d.value for d in at.dataframe]
    assert len(frames) == 2
    preview, schema_preview = frames
    assert len(preview) == 50
    assert list(preview.columns) == ["Time (h)", "Amount", "Actual", "fraud_probability", "decision", "risk_level"]
    # The table shows the 50 highest-risk rows, so with 53 flagged rows all
    # previewed decisions are FRAUD, sorted from the highest probability down.
    assert set(preview["decision"].unique()) == {"FRAUD"}
    assert preview["fraud_probability"].is_monotonic_decreasing
    assert {"Fraud", "Suspicious"} & set(preview["risk_level"].unique())
    # Second table previews the scored output columns that are written to the download.
    assert len(schema_preview) == 10
    assert {"fraud_probability", "decision", "risk_level", "threshold_used"} <= set(schema_preview.columns)

    assert len(at.download_button) == 1
    assert at.download_button[0].proto.url.startswith("/mock/media/")

    # Turning the demo batch off returns to the empty state.
    at.toggle(key="batch_use_sample").set_value(False).run()
    assert not at.exception
    assert "No file loaded yet" in _markdown(at)


def test_batch_single_class_labels_skip_live_metrics_gracefully(monkeypatch):
    """A labelled upload with only one class must explain itself, not crash or show zeros."""
    import io

    import pandas as pd
    import streamlit as st

    sample = pd.read_csv(DEFAULT_CONFIG.samples_dir / "test_sample.csv")  # 250 legitimate rows
    assert sample["Class"].nunique() == 1
    payload = sample.to_csv(index=False).encode("utf-8")

    class _Upload(io.BytesIO):
        name = "only_legitimate.csv"

    # AppTest cannot drive st.file_uploader directly; inject the uploaded file at
    # the Streamlit boundary so the Batch page's real upload path is exercised.
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: _Upload(payload))

    at = _fresh_app()
    _goto(at, PAGE_LABELS[2])
    assert not at.error
    md = _markdown(at)
    assert "every labelled row in this batch is" in md
    assert "live metrics are skipped" in md
    assert "No file loaded yet" not in md
    # Predictions, score distribution and the download still work.
    assert len(at.download_button) == 1
    assert at.download_button[0].proto.url.startswith("/mock/media/")
    assert len(at.dataframe) == 2
    preview = at.dataframe[0].value
    assert list(preview.columns) == ["Time (h)", "Amount", "Actual", "fraud_probability", "decision", "risk_level"]


# ---------------------------------------------------------------------------
# Model Performance page
# ---------------------------------------------------------------------------
def test_model_performance_page_metrics_tables_and_gallery():
    at = _fresh_app()
    _goto(at, PAGE_LABELS[3])
    md = _markdown(at)

    # Seven headline metrics from the authoritative test metrics.
    for label, value in (
        ("Accuracy", "0.9994"),
        ("Precision", "0.8523"),
        ("Recall", "0.7895"),
        ("F1-score", "0.8197"),
        ("PR-AUC", "0.8206"),
        ("ROC-AUC", "0.9771"),
        ("MCC", "0.8200"),
    ):
        assert label in md and value in md, f"Missing headline metric {label}={value}"

    # Confusion matrix, error economics, threshold/cost context.
    for copy in (
        "Confusion matrix",
        "Operating point &amp; error economics",
        "56,713 of 56,746 correct",
        "75 of 95 frauds caught",
        "20 missed frauds",
        "13 false alarms",
        "213 units",
        "3.75 units",
        "fs-candidate-table",
        "fs-cost-table",
        "Evaluation deep-dive",
    ):
        assert copy in md, f"Missing performance section: {copy}"

    # Sub-tabs live inside the Evaluation deep-dive section alongside the hidden compat tabs.
    tab_labels = [t.label for t in at.tabs]
    for label in ("Model comparison", "Cost scenarios", "Robustness & future data", "Original figures"):
        assert label in tab_labels

    # Candidate table HTML: selected row highlighted and all ten candidates listed.
    assert "fs-cand-row--selected" in md
    assert "XGBoost + class weights" in md and "Logistic Regression + undersampling" in md
    assert "fs-cand-pick" in md

    # Original-figure gallery is functional.
    select = at.selectbox(key="perf_figure_select")
    assert len(select.options) >= 20
    select.set_value("19_shap_summary.png").run()
    assert not at.exception
    assert len(at.image) == 1

    # Four full-width data tables back the visualisations (candidate, CV, time-based, expanded remains).
    assert len(at.dataframe) >= 2
    assert not at.error


# ---------------------------------------------------------------------------
# Model Information page
# ---------------------------------------------------------------------------
def test_model_information_page_methodology_and_docs():
    at = _fresh_app()
    _goto(at, PAGE_LABELS[4])
    md = _markdown(at)

    for copy in (
        "Methodology",
        "Model zoo",
        "Leakage prevention",
        "Training strategy",
        "Responsible use",
        "XGBoost + class weights",
        "Class weights",
        "SMOTE",
        "undersampling",
        "16.67%",
        "0.167%",
        "10 × FN + 1 × FP",
    ):
        assert copy in md, f"Missing information copy: {copy}"

    expander_labels = [e.label for e in at.expander]
    for label in (
        "Model card / metadata JSON",
        "Library versions",
        "Project deliverables",
        "EDA & methodology figures (original reports)",
    ):
        assert label in expander_labels, f"Missing expander: {label}"

    # Three JSON blocks: model metadata, library versions and structured payload blocks.
    assert len(at.json) >= 2

    select = at.selectbox(key="info_figure_select")
    assert len(select.options) >= 20
    select.set_value("22_leakage_demo.png").run()
    assert not at.exception
    assert len(at.image) == 1
    assert not at.error
