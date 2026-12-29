"""Reusable, display-only HTML components for the FraudShield UI.

All functions return HTML strings rendered through ``st.markdown(..., unsafe_allow_html=True)``
(except ``render`` helpers).  Values are escaped where they originate from
artifacts or user input.
"""
from __future__ import annotations

from html import escape
from typing import Any, Sequence

import streamlit as st


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------
def icon(name: str) -> str:
    return f'<span class="fs-ico" aria-hidden="true">{escape(name)}</span>'


def fmt_int(value: float | int) -> str:
    return f"{int(round(float(value))):,}"


def fmt_pct(value: float, digits: int = 1, already_pct: bool = False) -> str:
    pct = float(value) if already_pct else float(value) * 100.0
    return f"{pct:.{digits}f}%"


def fmt_dec(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def render(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def brand() -> str:
    return (
        '<div class="fs-brand">'
        '<div class="fs-brandmark">' + icon("shield") + "</div>"
        '<div><div class="fs-brandname">FraudShield<span>AI</span></div>'
        '<div class="fs-brandsub">Risk Intelligence Platform</div></div>'
        "</div>"
    )


def sidebar_label(text: str) -> str:
    return f'<div class="fs-side-label">{escape(text)}</div>'


def sidebar_model_card(meta: dict[str, Any], metrics: dict[str, Any], threshold: float) -> str:
    model_label = escape(str(meta.get("model_label", "ML model")))
    strategy = escape(str(meta.get("strategy", "n/a")).replace("_", " ").title())
    pr_auc = float(metrics.get("pr_auc", float("nan")))
    recall = float(metrics.get("recall", float("nan")))
    return (
        '<div class="fs-side-card">'
        '<div class="fs-side-card-head">'
        '<span class="fs-side-card-title">Active model</span>'
        '<span class="fs-badge fs-badge--green"><span class="fs-badge-dot"></span>Live</span>'
        "</div>"
        f'<div class="fs-side-model">{model_label}</div>'
        f'<div style="margin-top:.45rem;display:flex;gap:.35rem;flex-wrap:wrap;">'
        f'<span class="fs-chip fs-chip--violet">{strategy}</span>'
        f'<span class="fs-chip fs-chip--plain">Threshold {threshold:.2f}</span>'
        "</div>"
        '<div class="fs-side-metrics">'
        f'<div class="fs-side-metric"><b>{pr_auc:.3f}</b><span>Test PR-AUC</span></div>'
        f'<div class="fs-side-metric"><b>{recall:.3f}</b><span>Test recall</span></div>'
        "</div>"
        "</div>"
    )


def sidebar_footer(meta: dict[str, Any]) -> str:
    return (
        '<div class="fs-side-foot">'
        "V1–V28 are anonymised PCA components with no commercial meaning.<br/>"
        f'Demo build v{escape(str(meta.get("project_version", "1.0.0")))} · not a production fraud engine.'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Top bar + page headings
# ---------------------------------------------------------------------------
def topbar(page_title: str, model_label: str, threshold: float, stored_threshold: float) -> str:
    return (
        '<div class="fs-topbar">'
        '<div class="fs-topbar-left">'
        f'<span class="fs-topbar-app">{icon("shield")} FraudShield AI</span>'
        '<span class="fs-topbar-slash">/</span>'
        f'<span class="fs-topbar-page">{escape(page_title)}</span>'
        "</div>"
        '<div class="fs-topbar-right">'
        f'<span class="fs-status-pill"><span class="fs-status-dot"></span>Model live</span>'
        f'<span class="fs-chip fs-chip--cyan">{icon("balance")}Threshold {threshold:.2f}</span>'
        f'<span class="fs-chip fs-chip--blue fs-hide-sm">{icon("bolt")}{escape(model_label)}</span>'
        f'<span class="fs-chip fs-hide-md">Cost-optimal {stored_threshold:.2f}</span>'
        "</div>"
        "</div>"
    )


def page_head(eyebrow: str, title: str, subtitle: str, icon_name: str = "auto_graph") -> str:
    return (
        '<div class="fs-page-head">'
        f'<div class="fs-eyebrow">{icon(icon_name)}{escape(eyebrow)}</div>'
        f'<h1 class="fs-page-title">{title}</h1>'
        f'<p class="fs-page-sub">{subtitle}</p>'
        "</div>"
    )


def section_head(title: str, subtitle: str = "", icon_name: str = "insights", right_html: str = "") -> str:
    sub = f'<div class="fs-section-sub">{subtitle}</div>' if subtitle else ""
    right = f"<div>{right_html}</div>" if right_html else ""
    return (
        '<div class="fs-section-head">'
        f'<div><h2 class="fs-section-title">{icon(icon_name)}{escape(title)}</h2>{sub}</div>'
        f"{right}</div>"
    )


def panel_head(title: str, subtitle: str = "", icon_name: str = "insights", right_html: str = "") -> str:
    sub = f'<div class="fs-panel-sub">{subtitle}</div>' if subtitle else ""
    right = f"<div>{right_html}</div>" if right_html else ""
    return (
        '<div class="fs-panel-head">'
        f'<div><div class="fs-panel-title">{icon(icon_name)}{escape(title)}</div>{sub}</div>'
        f"{right}</div>"
    )


# ---------------------------------------------------------------------------
# Overview hero
# ---------------------------------------------------------------------------
def hero(meta: dict[str, Any], metrics: dict[str, Any], threshold: float) -> str:
    model_label = escape(str(meta.get("model_label", "XGBoost + class weights")))
    accuracy = fmt_pct(float(metrics.get("accuracy", 0.0)), 2)
    pr_auc = float(metrics.get("pr_auc", 0.0))
    tp = int(metrics.get("TP", 0))
    fp = int(metrics.get("FP", 0))
    fn = int(metrics.get("FN", 0))
    ring_value = max(0.0, min(100.0, pr_auc * 100.0))
    return (
        '<section class="fs-hero">'
        "<div>"
        f'<div class="fs-eyebrow"><span class="fs-pulse" style="width:7px;height:7px;border-radius:50%;background:#34D399;display:inline-block;"></span>AI Fraud Detection System</div>'
        '<h1>Real-time intelligence for <span class="fs-grad">every transaction.</span></h1>'
        "<p>Welcome to your fraud intelligence workspace. The "
        f"{model_label} risk engine scores anonymised card transactions against a cost-aware "
        f"<b style='color:#DBEAFE'>{threshold:.2f}</b> threshold — turning raw signals into "
        "clear decisions, ranked risk and transparent explanations.</p>"
        '<div class="fs-hero-chips">'
        f'<span class="fs-chip fs-chip--green">{icon("verified")}{accuracy} test accuracy</span>'
        f'<span class="fs-chip fs-chip--violet">{icon("auto_graph")}{pr_auc:.3f} PR-AUC</span>'
        f'<span class="fs-chip fs-chip--cyan">{icon("balance")}10:1 cost-aware threshold</span>'
        f'<span class="fs-chip fs-chip--plain">{icon("workspace_premium")}Top pick of 10 candidates</span>'
        "</div>"
        "</div>"
        '<div class="fs-hero-side">'
        f'<div class="fs-ring" style="--val:{ring_value:.1f}" role="img" aria-label="Precision-recall AUC {pr_auc:.3f}">'
        f'<div class="fs-ring-in"><b>{pr_auc:.3f}</b><small>PR-AUC</small></div>'
        "</div>"
        '<div class="fs-hero-stats">'
        f'<div class="fs-hero-stat"><b>{tp}</b><span>fraud caught</span></div>'
        f'<div class="fs-hero-stat"><b>{fp}</b><span>false alarms</span></div>'
        f'<div class="fs-hero-stat"><b>{fn}</b><span>missed fraud</span></div>'
        "</div>"
        "</div>"
        "</section>"
    )


# ---------------------------------------------------------------------------
# KPI cards
# ---------------------------------------------------------------------------
def kpi_grid(items: Sequence[dict[str, Any]], modifier: str = "") -> str:
    cards = []
    for item in items:
        tone = item.get("tone", "blue")
        icon_name = item.get("icon", "analytics")
        trend_html = ""
        if item.get("trend"):
            trend_tone = item.get("trend_tone", "neutral")
            trend_icon = item.get("trend_icon", "")
            icon_span = icon(trend_icon) if trend_icon else ""
            trend_html = f'<span class="fs-trend fs-trend--{trend_tone}">{icon_span}{item["trend"]}</span>'
        note = item.get("note", "")
        note_html = f"<span>{note}</span>" if note else ""
        cards.append(
            '<div class="fs-kpi">'
            '<div class="fs-kpi-top">'
            f'<span class="fs-kpi-label">{escape(str(item["label"]))}</span>'
            f'<span class="fs-icon-tile fs-tone-{tone}">{icon(icon_name)}</span>'
            "</div>"
            f'<div class="fs-kpi-value">{item["value"]}</div>'
            f'<div class="fs-kpi-foot">{trend_html}{note_html}</div>'
            "</div>"
        )
    return f'<div class="fs-kpi-grid {modifier}">' + "".join(cards) + "</div>"


def stat_grid(items: Sequence[dict[str, Any]]) -> str:
    cards = []
    for item in items:
        bar = item.get("bar")
        bar_html = ""
        if bar is not None:
            width = max(0.0, min(100.0, float(bar) * 100.0))
            bar_tone = item.get("bar_tone", "")
            bar_html = (
                f'<div class="fs-stat-bar {bar_tone}"><span style="width:{width:.1f}%"></span></div>'
            )
        foot = item.get("foot", "")
        foot_html = f'<div class="fs-stat-foot">{foot}</div>' if foot else ""
        small = " fs-stat-value--sm" if item.get("small") else ""
        icon_html = icon(item["icon"]) if item.get("icon") else ""
        cards.append(
            '<div class="fs-stat">'
            f'<div class="fs-stat-label"><span>{escape(str(item["label"]))}</span>{icon_html}</div>'
            f'<div class="fs-stat-value{small}">{item["value"]}</div>'
            f"{bar_html}{foot_html}"
            "</div>"
        )
    return '<div class="fs-stat-grid">' + "".join(cards) + "</div>"


# ---------------------------------------------------------------------------
# Badges, callouts, cards
# ---------------------------------------------------------------------------
def badge(text: str, tone: str = "neutral", dot: bool = False) -> str:
    dot_html = '<span class="fs-badge-dot"></span>' if dot else ""
    return f'<span class="fs-badge fs-badge--{tone}">{dot_html}{escape(text)}</span>'


def callout(text_html: str, icon_name: str = "info", tone: str = "info") -> str:
    cls = "fs-callout fs-callout--warn" if tone == "warn" else "fs-callout"
    return f'<div class="{cls}">{icon(icon_name)}<div>{text_html}</div></div>'


def empty_state(icon_name: str, title: str, text: str, steps: Sequence[str] | None = None) -> str:
    steps_html = ""
    if steps:
        chips = "".join(f'<span class="fs-chip">{escape(step)}</span>' for step in steps)
        steps_html = f'<div class="fs-empty-steps">{chips}</div>'
    return (
        '<div class="fs-empty">'
        f'<div class="fs-empty-icon">{icon(icon_name)}</div>'
        f"<h4>{escape(title)}</h4>"
        f"<p>{escape(text)}</p>"
        f"{steps_html}"
        "</div>"
    )


def card_grid(cards: Sequence[dict[str, Any]], modifier: str = "") -> str:
    items = []
    for card in cards:
        tone = card.get("tone")
        cls = "fs-card"
        if tone == "danger":
            cls += " fs-card--danger"
        elif tone == "good":
            cls += " fs-card--good"
        top = ""
        if card.get("icon") or card.get("kicker"):
            left = ""
            if card.get("kicker"):
                left = f'<span class="fs-kicker" style="font-size:.64rem;letter-spacing:.1em;text-transform:uppercase;color:#7E92B0;font-weight:600;">{escape(card["kicker"])}</span>'
            right = ""
            if card.get("icon"):
                right = f'<span class="fs-icon-tile fs-tone-{card.get("tone_name", "blue")}">{icon(card["icon"])}</span>'
            top = f'<div class="fs-card-top">{left}{right}</div>'
        body = f'<p>{card["body"]}</p>' if card.get("body") else ""
        bullets = ""
        if card.get("bullets"):
            bullets = "<ul>" + "".join(f"<li>{b}</li>" for b in card["bullets"]) + "</ul>"
        items.append(f'<div class="{cls}">{top}<h4>{escape(str(card["title"]))}</h4>{body}{bullets}</div>')
    return f'<div class="fs-card-grid {modifier}">' + "".join(items) + "</div>"


def pipeline_steps(steps: Sequence[tuple[str, str]]) -> str:
    items = []
    for idx, (title, text) in enumerate(steps, start=1):
        items.append(
            '<div class="fs-pipe-step">'
            f'<div class="fs-pipe-top"><span class="fs-pipe-num">{idx:02d}</span><h4>{escape(title)}</h4></div>'
            f"<p>{text}</p>"
            "</div>"
        )
    return '<div class="fs-pipe-grid">' + "".join(items) + "</div>"


def kv_grid(items: Sequence[tuple[str, str]], mono: bool = False, columns: int | None = None) -> str:
    cells = []
    for label, value in items:
        value_cls = "fs-mono" if mono else ""
        cells.append(f'<div class="fs-kv"><span>{escape(label)}</span><b class="{value_cls}">{value}</b></div>')
    modifier = f" fs-kv-grid--cols-{int(columns)}" if columns else ""
    return f'<div class="fs-kv-grid{modifier}">' + "".join(cells) + "</div>"


def metric_bars(rows: Sequence[tuple[str, float, str]]) -> str:
    items = []
    for name, value, tone in rows:
        width = max(0.0, min(100.0, float(value) * 100.0))
        items.append(
            '<div class="fs-metric-row">'
            f'<span class="fs-metric-name">{escape(name)}</span>'
            f'<span class="fs-metric-track"><span class="fs-metric-fill fs-metric-fill--{tone}" style="width:{width:.1f}%"></span></span>'
            f'<span class="fs-metric-val">{float(value):.3f}</span>'
            "</div>"
        )
    return '<div class="fs-metric-bars">' + "".join(items) + "</div>"


def compare_cards(cards: Sequence[dict[str, Any]]) -> str:
    items = []
    for card in cards:
        tone = card.get("tone", "good")
        bullets = ""
        if card.get("bullets"):
            bullets = "<ul>" + "".join(f"<li>{b}</li>" for b in card["bullets"]) + "</ul>"
        items.append(
            f'<div class="fs-compare fs-compare--{tone}">'
            f'<div class="fs-compare-kicker">{icon(card.get("icon", "science"))}{escape(card["kicker"])}</div>'
            f'<h4>{escape(card["title"])}</h4>'
            f'<div class="fs-compare-big">{card["big"]}<small>{card.get("unit", "")}</small></div>'
            f"{bullets}"
            "</div>"
        )
    return '<div class="fs-compare-grid">' + "".join(items) + "</div>"


# ---------------------------------------------------------------------------
# Single transaction verdict
# ---------------------------------------------------------------------------
def verdict_card(probability: float, threshold: float, decision: str, risk: str) -> str:
    prob = max(0.0, min(1.0, float(probability)))
    is_fraud = decision == "FRAUD"
    if is_fraud:
        tone, icon_name, state_class = "fraud", "gpp_bad", "fs-verdict--fraud"
        title = "Fraudulent transaction"
        desc = (
            f"Above the {threshold:.2f} decision threshold — the model recommends blocking "
            "or routing this transaction to manual review."
        )
        badge_tone = "fraud"
    elif risk == "Suspicious":
        tone, icon_name, state_class = "suspicious", "warning", "fs-verdict--suspicious"
        title = "Suspicious activity"
        desc = (
            f"Below the {threshold:.2f} decision threshold, so the decision is legitimate — "
            "but the risk band is elevated and manual review is advised."
        )
        badge_tone = "warn"
    else:
        tone, icon_name, state_class = "legit", "verified_user", "fs-verdict--legit"
        title = "Legitimate transaction"
        desc = (
            f"Well below the {threshold:.2f} decision threshold — no strong fraud signal "
            "was detected for this transaction."
        )
        badge_tone = "legit"

    confidence = prob if is_fraud else 1.0 - prob
    prob_text = f"{prob * 100:.2f}%" if prob < 0.995 else ">99.5%"
    meter_tone = {"fraud": "fraud", "suspicious": "suspicious", "legit": "legit"}[tone]
    return (
        f'<div class="fs-verdict {state_class}" role="status">'
        '<div class="fs-verdict-head">'
        f'<div class="fs-verdict-icon">{icon(icon_name)}</div>'
        "<div>"
        f'<div class="fs-verdict-kicker">Model decision {badge(decision, badge_tone, dot=True)}</div>'
        f'<div class="fs-verdict-title">{escape(title)}</div>'
        f'<div class="fs-verdict-desc">{escape(desc)}</div>'
        "</div>"
        "</div>"
        '<div class="fs-prob-panel">'
        '<div class="fs-prob-top">'
        '<span class="fs-prob-label">Fraud probability</span>'
        f'<span class="fs-prob-value">{prob_text}</span>'
        "</div>"
        f'<div class="fs-meter" style="--p:{prob:.4f};--t:{threshold:.4f}" role="img" aria-label="Fraud probability {prob:.4f} against threshold {threshold:.2f}">'
        f'<div class="fs-meter-fill fs-meter-fill--{meter_tone}"></div>'
        '<div class="fs-meter-mark"></div>'
        "</div>"
        '<div class="fs-meter-scale">'
        "<span>0.0</span>"
        f"<span>Decision threshold <b>{threshold:.2f}</b></span>"
        "<span>1.0</span>"
        "</div>"
        "</div>"
        '<div class="fs-mini-grid">'
        f'<div class="fs-mini"><span>Decision confidence</span><b>{confidence * 100:.1f}%</b></div>'
        f'<div class="fs-mini"><span>Risk band</span><b>{escape(risk)}</b></div>'
        f'<div class="fs-mini"><span>Threshold</span><b>{threshold:.2f}</b></div>'
        "</div>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Custom tables
# ---------------------------------------------------------------------------
def activity_table(df) -> str:
    rows = []
    for _, row in df.iterrows():
        is_fraud_decision = row["decision"] == "FRAUD"
        actual = int(row["Class"])
        prob = float(row["fraud_probability"])
        decision_badge = badge("Fraud" if is_fraud_decision else "Legit", "fraud" if is_fraud_decision else "legit", dot=True)
        actual_badge = badge("Fraud" if actual == 1 else "Legitimate", "fraud" if actual == 1 else "neutral")
        rows.append(
            "<tr>"
            f'<td class="fs-mono">{escape(str(row["window_time"]))}</td>'
            f'<td class="fs-right">${float(row["Amount"]):,.2f}</td>'
            f'<td class="fs-right"><span class="fs-prob-cell"><span>{prob * 100:.1f}%</span>'
            f'<span class="fs-prob-track"><span style="width:{max(4.0, min(100.0, prob * 100.0)):.1f}%"></span></span></span></td>'
            f"<td>{decision_badge}</td>"
            f"<td>{actual_badge}</td>"
            "</tr>"
        )
    return (
        '<div class="fs-table-wrap"><table class="fs-table">'
        "<thead><tr><th>Window time</th><th class=\"fs-right\">Amount</th>"
        '<th class="fs-right">Fraud probability</th><th>Model decision</th><th>Actual outcome</th></tr></thead>'
        "<tbody>" + "".join(rows) + "</tbody></table></div>"
    )


_STRATEGY_LABELS = {
    "class_weight": "Class weights",
    "smote": "SMOTE",
    "undersample": "Undersampling",
    "none": "No resampling",
}
_CANDIDATE_METRICS = ("precision", "recall", "f1", "pr_auc", "roc_auc", "mcc")


def candidate_table(df, selected_key: str) -> str:
    """Compact, colour-coded comparison of every model × imbalance candidate.

    The held-out test table has thirteen columns, which forces horizontal
    scrolling and truncates model names inside a half-width panel.  This
    compact HTML table keeps the seven decision metrics visible at once, folds
    the imbalance strategy under the model name, highlights the deployed row
    and marks the best value per metric.
    """
    best = {col: float(df[col].max()) for col in _CANDIDATE_METRICS if col in df.columns}
    rows = []
    for _, row in df.iterrows():
        selected = str(row.get("model_key", "")) == str(selected_key)
        strategy = str(row.get("strategy", ""))
        pill = '<span class="fs-cand-pick">Selected</span>' if selected else ""
        cells = [
            '<td class="fs-cand-model">'
            f'<span>{escape(str(row["model"]))}{pill}</span>'
            f"<em>{escape(_STRATEGY_LABELS.get(strategy, strategy))}</em></td>",
            f'<td class="fs-right">{float(row.get("threshold", 0.0)):.2f}</td>',
        ]
        for col in _CANDIDATE_METRICS:
            value = float(row[col])
            cls = "fs-right"
            if col == "pr_auc":
                cls += " fs-strong"
            if abs(value - best.get(col, -1.0)) < 1e-12:
                cls += " fs-cand-best"
            cells.append(f'<td class="{cls}">{value:.4f}</td>')
        row_cls = "fs-cand-row--selected" if selected else ""
        rows.append(f'<tr class="{row_cls}">' + "".join(cells) + "</tr>")
    return (
        '<div class="fs-table-wrap fs-cand-wrap"><table class="fs-table fs-candidate-table">'
        '<thead><tr><th>Model · strategy</th><th class="fs-right">Thresh</th>'
        '<th class="fs-right">Precision</th><th class="fs-right">Recall</th><th class="fs-right">F1</th>'
        '<th class="fs-right">PR-AUC</th><th class="fs-right">ROC-AUC</th><th class="fs-right">MCC</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def cost_scenario_table(df) -> str:
    """Compact table of cost-weight scenarios and their validation-optimal test outcomes.

    Nine numeric columns do not fit a half-width panel, so the two cost
    weights are merged into one ``FN : FP`` scenario column.  The 10:1 default
    row is highlighted and the lowest test cost is tinted cyan.
    """
    best_cost = float(df["test_total_cost"].min()) if "test_total_cost" in df.columns else -1.0
    rows = []
    for _, row in df.iterrows():
        fn_cost = int(row["cost_FN"])
        fp_cost = int(row["cost_FP"])
        default = fn_cost == 10 and fp_cost == 1
        pill = '<span class="fs-cand-pick">Default</span>' if default else ""
        cost = float(row["test_total_cost"])
        cost_cls = "fs-right fs-strong"
        if abs(cost - best_cost) < 1e-12:
            cost_cls += " fs-cand-best"
        cells = [
            f'<td class="fs-scenario-cell">{fn_cost} : {fp_cost}{pill}</td>',
            f'<td class="fs-right">{float(row["validation_optimal_threshold"]):.2f}</td>',
            f'<td class="fs-right">{float(row["test_precision"]):.4f}</td>',
            f'<td class="fs-right">{float(row["test_recall"]):.4f}</td>',
            f'<td class="fs-right">{float(row["test_f1"]):.4f}</td>',
            f'<td class="fs-right">{int(row["test_FP"])}</td>',
            f'<td class="fs-right">{int(row["test_FN"])}</td>',
            f'<td class="{cost_cls}">{cost:.0f}</td>',
        ]
        row_cls = "fs-cand-row--selected" if default else ""
        rows.append(f'<tr class="{row_cls}">' + "".join(cells) + "</tr>")
    return (
        '<div class="fs-table-wrap fs-cand-wrap"><table class="fs-table fs-cost-table">'
        '<thead><tr><th>Scenario · FN : FP</th><th class="fs-right">Thresh</th>'
        '<th class="fs-right">Precision</th><th class="fs-right">Recall</th><th class="fs-right">F1</th>'
        '<th class="fs-right">FP</th><th class="fs-right">FN</th><th class="fs-right">Test cost</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )
