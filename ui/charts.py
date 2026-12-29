"""ECharts option builders for the FraudShield dashboards.

Every function returns a JSON-serializable ECharts option dictionary consumed
by ``st.echarts_chart`` (theme ``streamlit``).  Colours follow the dark theme
tokens in :mod:`ui.theme`.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .theme import CHART, CYAN, VIOLET

TEXT_MUTED = "#8FA3BF"
TEXT_SOFT = "#B6C2D9"
FONT = "Inter"

AXIS_LINE = {"lineStyle": {"color": CHART["axis"]}}
SPLIT_LINE = {"lineStyle": {"color": CHART["grid"], "type": "dashed"}}


def _cat_axis(extra: dict | None = None) -> dict:
    axis = {
        "type": "category",
        "axisLine": AXIS_LINE,
        "axisTick": {"show": False},
        "axisLabel": {"color": TEXT_MUTED, "fontSize": 11, "fontFamily": FONT},
        "splitLine": {"show": False},
    }
    if extra:
        axis.update(extra)
    return axis


def _val_axis(extra: dict | None = None) -> dict:
    axis = {
        "type": "value",
        "axisLine": {"show": False},
        "axisTick": {"show": False},
        "axisLabel": {"color": TEXT_MUTED, "fontSize": 11, "fontFamily": FONT},
        "splitLine": SPLIT_LINE,
        "nameTextStyle": {"color": TEXT_MUTED, "fontSize": 11, "fontFamily": FONT},
    }
    if extra:
        axis.update(extra)
    return axis


def _legend(extra: dict | None = None) -> dict:
    legend = {
        "top": 0,
        "right": 0,
        "icon": "roundRect",
        "itemWidth": 10,
        "itemHeight": 10,
        "itemGap": 14,
        "textStyle": {"color": TEXT_SOFT, "fontSize": 11, "fontFamily": FONT},
    }
    if extra:
        legend.update(extra)
    return legend


def _tooltip(extra: dict | None = None) -> dict:
    tip = {
        "backgroundColor": "rgba(10, 17, 32, 0.94)",
        "borderColor": "rgba(148, 163, 184, 0.22)",
        "borderWidth": 1,
        "textStyle": {"color": "#E7EEFB", "fontSize": 12, "fontFamily": FONT},
        "extraCssText": "border-radius:10px;box-shadow:0 16px 34px -18px rgba(0,0,0,.8);",
    }
    if extra:
        tip.update(extra)
    return tip


def _gradient(color: str, top_opacity: float = 0.32, bottom_opacity: float = 0.02) -> dict:
    return {
        "type": "linear",
        "x": 0,
        "y": 0,
        "x2": 0,
        "y2": 1,
        "colorStops": [
            {"offset": 0, "color": _rgba(color, top_opacity)},
            {"offset": 1, "color": _rgba(color, bottom_opacity)},
        ],
    }


def _rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


# ---------------------------------------------------------------------------
# Overview charts
# ---------------------------------------------------------------------------
def fraud_distribution_donut(legit: int, fraud: int, prevalence_pct: float) -> dict:
    return {
        "tooltip": _tooltip({"trigger": "item", "formatter": "{b}<br/>{c} transactions ({d}%)"}),
        "legend": _legend({"bottom": 0, "top": "auto", "left": "center", "icon": "circle"}),
        "series": [
            {
                "type": "pie",
                "radius": ["64%", "84%"],
                "center": ["50%", "43%"],
                "minAngle": 4,
                "padAngle": 2,
                "avoidLabelOverlap": False,
                "label": {"show": False},
                "labelLine": {"show": False},
                "itemStyle": {"borderRadius": 6, "borderColor": "#0B1220", "borderWidth": 2},
                "emphasis": {"scale": True, "scaleSize": 5},
                "data": [
                    {"value": int(legit), "name": "Legitimate", "itemStyle": {"color": "#3B82F6"}},
                    {"value": int(fraud), "name": "Fraud", "itemStyle": {"color": "#FB7185"}},
                ],
            }
        ],
        "graphic": [
            {
                "type": "text",
                "left": "center",
                "top": "33%",
                "style": {
                    "text": f"{prevalence_pct:.2f}%",
                    "fill": "#FB7185",
                    "fontSize": 27,
                    "fontWeight": 750,
                    "fontFamily": FONT,
                    "textAlign": "center",
                },
            },
            {
                "type": "text",
                "left": "center",
                "top": "45%",
                "style": {
                    "text": "fraud prevalence",
                    "fill": TEXT_MUTED,
                    "fontSize": 11,
                    "fontFamily": FONT,
                    "textAlign": "center",
                },
            },
        ],
    }


def activity_chart(hourly: pd.DataFrame) -> dict:
    return {
        "legend": _legend(),
        "tooltip": _tooltip({"trigger": "axis", "axisPointer": {"type": "line", "lineStyle": {"color": "rgba(148,163,184,.3)"}}}),
        "dataset": {"source": hourly[["hour_label", "transactions", "fraud"]]},
        "grid": {"left": 6, "right": 26, "top": 46, "bottom": 6, "containLabel": True},
        "xAxis": _cat_axis(
            {
                "boundaryGap": False,
                "axisLabel": {
                    "color": TEXT_MUTED,
                    "fontSize": 10,
                    "interval": "auto",
                    "hideOverlap": True,
                    "fontFamily": FONT,
                },
            }
        ),
        "yAxis": [
            _val_axis({"name": "Transactions", "nameGap": 12}),
            _val_axis({"name": "Fraud cases", "nameGap": 10, "minInterval": 1, "splitLine": {"show": False}}),
        ],
        "series": [
            {
                "name": "Transactions",
                "type": "line",
                "smooth": True,
                "showSymbol": False,
                "symbol": "circle",
                "encode": {"x": "hour_label", "y": "transactions"},
                "lineStyle": {"width": 2.4, "color": CYAN},
                "itemStyle": {"color": CYAN},
                "areaStyle": {"color": _gradient(CYAN, 0.3, 0.01)},
                "tooltip": {"valueFormatter": "%,d"},
            },
            {
                "name": "Fraud cases",
                "type": "bar",
                "yAxisIndex": 1,
                "barWidth": "42%",
                "encode": {"x": "hour_label", "y": "fraud"},
                "itemStyle": {"color": "rgba(251, 113, 133, 0.85)", "borderRadius": [3, 3, 0, 0]},
                "tooltip": {"valueFormatter": "%,d"},
            },
        ],
    }


def score_distribution_chart(dist: pd.DataFrame) -> dict:
    """Small-multiple histograms: each class gets its own count axis.

    Plotting both classes on one axis (or overlaid dual axes) hides the rare
    fraud bars behind the 56k legitimate transactions, so legitimate and fraud
    are stacked as two aligned panels with independent y-scales.
    """
    buckets = dist["bucket"].tolist()
    legit = [int(v) for v in dist["legitimate"].tolist()]
    fraud = [int(v) for v in dist["fraud"].tolist()]
    legit_total = sum(legit)
    fraud_total = sum(fraud)
    label = {
        "color": TEXT_MUTED,
        "fontSize": 9.5,
        "fontFamily": FONT,
        "interval": 0,
        "rotate": 30,
        "margin": 8,
    }

    def row_title(text: str, top: int, color: str) -> dict:
        return {
            "text": text,
            "left": 4,
            "top": top,
            "textStyle": {"color": color, "fontSize": 11, "fontWeight": 600, "fontFamily": FONT},
        }

    return {
        "tooltip": _tooltip({"trigger": "axis", "axisPointer": {"type": "shadow"}}),
        "title": [
            row_title(f"Legitimate · {legit_total:,} transactions", 0, "#93C5FD"),
            row_title(f"Fraud · {fraud_total:,} transactions", 136, "#FDA4AF"),
        ],
        "grid": [
            {"left": 6, "right": 12, "top": 28, "height": 76, "containLabel": True},
            {"left": 6, "right": 12, "top": 160, "height": 76, "containLabel": True},
        ],
        "xAxis": [
            _cat_axis(
                {
                    "gridIndex": 0,
                    "data": buckets,
                    "axisLabel": {"show": False},
                    "axisLine": {"show": False},
                }
            ),
            _cat_axis({"gridIndex": 1, "data": buckets, "axisLabel": label}),
        ],
        "yAxis": [
            _val_axis(
                {
                    "gridIndex": 0,
                    "splitNumber": 3,
                    "axisLabel": {"color": TEXT_MUTED, "fontSize": 10, "fontFamily": FONT},
                }
            ),
            _val_axis(
                {
                    "gridIndex": 1,
                    "splitNumber": 3,
                    "minInterval": 1,
                    "axisLabel": {"color": TEXT_MUTED, "fontSize": 10, "fontFamily": FONT},
                }
            ),
        ],
        "series": [
            {
                "name": "Legitimate",
                "type": "bar",
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": legit,
                "barWidth": "58%",
                "itemStyle": {"color": "rgba(96, 165, 250, 0.7)", "borderRadius": [3, 3, 0, 0]},
                "tooltip": {"valueFormatter": "%,d"},
            },
            {
                "name": "Fraud",
                "type": "bar",
                "xAxisIndex": 1,
                "yAxisIndex": 1,
                "data": fraud,
                "barWidth": "58%",
                "itemStyle": {"color": "rgba(251, 113, 133, 0.9)", "borderRadius": [3, 3, 0, 0]},
                "tooltip": {"valueFormatter": "%,d"},
            },
        ],
    }


def batch_distribution_chart(dist: pd.DataFrame, threshold: float) -> dict:
    """Histogram of batch scores with a marker at the active threshold."""
    buckets = dist["bucket"].tolist()
    idx = int(np.clip(np.floor(threshold * 20), 0, len(buckets) - 1))
    return {
        "tooltip": _tooltip({"trigger": "axis", "axisPointer": {"type": "shadow"}}),
        "dataset": {"source": dist[["bucket", "count"]]},
        "grid": {"left": 6, "right": 12, "top": 30, "bottom": 6, "containLabel": True},
        "xAxis": _cat_axis(
            {
                "axisLabel": {"color": TEXT_MUTED, "fontSize": 10, "interval": 1, "rotate": 32, "fontFamily": FONT}
            }
        ),
        "yAxis": _val_axis({"name": "Transactions", "nameGap": 12, "minInterval": 1}),
        "series": [
            {
                "name": "Transactions",
                "type": "bar",
                "barWidth": "66%",
                "encode": {"x": "bucket", "y": "count"},
                "itemStyle": {"color": "rgba(56, 189, 248, 0.62)", "borderRadius": [4, 4, 0, 0]},
                "tooltip": {"valueFormatter": "%,d"},
                "markLine": {
                    "silent": True,
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "color": "rgba(251, 113, 133, 0.75)"},
                    "label": {
                        "formatter": f"Threshold {threshold:.2f}",
                        "color": "#FDA4AF",
                        "fontSize": 10,
                        "position": "insideEndTop",
                    },
                    "data": [{"xAxis": buckets[idx]}],
                },
            }
        ],
    }


def model_leaderboard_chart(table: pd.DataFrame, selected_key: str) -> dict:
    ordered = table.sort_values("pr_auc", ascending=True).reset_index(drop=True)
    data = []
    for _, row in ordered.iterrows():
        is_selected = row["model_key"] == selected_key
        if is_selected:
            color = {
                "type": "linear",
                "x": 0,
                "y": 0,
                "x2": 1,
                "y2": 0,
                "colorStops": [
                    {"offset": 0, "color": "#2563EB"},
                    {"offset": 1, "color": CYAN},
                ],
            }
        else:
            color = "rgba(59, 130, 246, 0.42)"
        data.append(
            {
                "value": round(float(row["pr_auc"]), 3),
                "itemStyle": {"color": color, "borderRadius": [0, 5, 5, 0]},
            }
        )
    return {
        "tooltip": _tooltip({"trigger": "item", "formatter": "{b}<br/>Test PR-AUC: {c}"}),
        "grid": {"left": 6, "right": 42, "top": 6, "bottom": 4, "containLabel": True},
        "xAxis": _val_axis({"max": 1.0, "axisLabel": {"color": TEXT_MUTED, "fontSize": 10}}),
        "yAxis": _cat_axis(
            {
                "data": ordered["model"].tolist(),
                "axisLabel": {"color": TEXT_SOFT, "fontSize": 11, "width": 190, "overflow": "truncate", "fontFamily": FONT},
            }
        ),
        "series": [
            {
                "name": "Test PR-AUC",
                "type": "bar",
                "barWidth": 14,
                "data": data,
                "label": {"show": True, "position": "right", "color": TEXT_SOFT, "fontSize": 10, "formatter": "{c}"},
            }
        ],
    }


# ---------------------------------------------------------------------------
# Performance charts
# ---------------------------------------------------------------------------
def roc_chart(roc_df: pd.DataFrame, auc: float) -> dict:
    return {
        "tooltip": _tooltip({"trigger": "axis", "axisPointer": {"type": "cross", "label": {"backgroundColor": "#1E293B"}}}),
        "dataset": {"source": roc_df},
        "grid": {"left": 10, "right": 16, "top": 32, "bottom": 8, "containLabel": True},
        "xAxis": _val_axis({"name": "False positive rate", "nameLocation": "middle", "nameGap": 26, "min": 0, "max": 1}),
        "yAxis": _val_axis(
            {
                "name": "True positive rate",
                "nameGap": 14,
                "min": 0,
                "max": 1.02,
                "nameTextStyle": {
                    "color": TEXT_MUTED,
                    "fontSize": 11,
                    "fontFamily": FONT,
                    "align": "left",
                },
            }
        ),
        "series": [
            {
                "name": f"XGBoost (AUC {auc:.3f})",
                "type": "line",
                "showSymbol": False,
                "smooth": False,
                "encode": {"x": "x", "y": "y"},
                "lineStyle": {"width": 2.6, "color": CYAN},
                "itemStyle": {"color": CYAN},
                "areaStyle": {"color": _gradient(CYAN, 0.22, 0.0)},
                "markLine": {
                    "silent": True,
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "color": "rgba(148, 163, 184, 0.4)"},
                    "label": {"show": False},
                    "data": [[{"coord": [0, 0]}, {"coord": [1, 1]}]],
                },
            }
        ],
    }


def pr_chart(pr_df: pd.DataFrame, pr_auc: float, prevalence: float) -> dict:
    return {
        "tooltip": _tooltip({"trigger": "axis", "axisPointer": {"type": "cross", "label": {"backgroundColor": "#1E293B"}}}),
        "dataset": {"source": pr_df},
        "grid": {"left": 10, "right": 16, "top": 32, "bottom": 8, "containLabel": True},
        "xAxis": _val_axis({"name": "Recall", "nameLocation": "middle", "nameGap": 26, "min": 0, "max": 1}),
        "yAxis": _val_axis(
            {
                "name": "Precision",
                "nameGap": 14,
                "min": 0,
                "max": 1.05,
                "nameTextStyle": {
                    "color": TEXT_MUTED,
                    "fontSize": 11,
                    "fontFamily": FONT,
                    "align": "left",
                },
            }
        ),
        "series": [
            {
                "name": f"XGBoost (PR-AUC {pr_auc:.3f})",
                "type": "line",
                "showSymbol": False,
                "smooth": False,
                "encode": {"x": "x", "y": "y"},
                "lineStyle": {"width": 2.6, "color": VIOLET},
                "itemStyle": {"color": VIOLET},
                "areaStyle": {"color": _gradient(VIOLET, 0.28, 0.0)},
                "markLine": {
                    "silent": True,
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "color": "rgba(251, 113, 133, 0.55)"},
                    "label": {"formatter": "No-skill baseline", "color": "#FDA4AF", "fontSize": 10, "position": "insideEndTop"},
                    "data": [{"yAxis": round(float(prevalence), 4)}],
                },
            }
        ],
    }


def confusion_heatmap(tn: int, fp: int, fn: int, tp: int) -> dict:
    def cell(name: str, x: int, y: int, value: int, bg: str, text_color: str) -> dict:
        return {
            "name": f"{name} · {value:,}",
            "value": [x, y, int(value)],
            "itemStyle": {
                "color": bg,
                "borderColor": "rgba(148, 163, 184, 0.16)",
                "borderWidth": 1,
                "borderRadius": 8,
            },
            "label": {
                "show": True,
                "formatter": f"{int(value):,}",
                "color": text_color,
                "fontSize": 22,
                "fontWeight": 700,
                "fontFamily": FONT,
            },
            "emphasis": {"itemStyle": {"borderColor": "rgba(147, 197, 253, 0.7)"}},
        }

    return {
        "tooltip": _tooltip({"trigger": "item", "formatter": "{b}"}),
        "grid": {"left": 8, "right": 10, "top": 10, "bottom": 8, "containLabel": True},
        "xAxis": _cat_axis(
            {
                "data": ["Predicted legitimate", "Predicted fraud"],
                "splitArea": {"show": False},
                "axisLabel": {"color": TEXT_SOFT, "fontSize": 11, "fontFamily": FONT},
                "axisLine": {"show": False},
                "axisTick": {"show": False},
            }
        ),
        "yAxis": _cat_axis(
            {
                "data": ["Actual fraud", "Actual legitimate"],
                "splitArea": {"show": False},
                "axisLabel": {"color": TEXT_SOFT, "fontSize": 11, "fontFamily": FONT},
                "axisLine": {"show": False},
                "axisTick": {"show": False},
            }
        ),
        "series": [
            {
                "name": "Confusion matrix",
                "type": "heatmap",
                "data": [
                    cell("True negative", 0, 1, tn, "rgba(59, 130, 246, 0.2)", "#DBEAFE"),
                    cell("True positive", 1, 0, tp, "rgba(52, 211, 153, 0.2)", "#D1FAE5"),
                    cell("False positive", 1, 1, fp, "rgba(251, 191, 36, 0.2)", "#FEF3C7"),
                    cell("False negative", 0, 0, fn, "rgba(251, 113, 133, 0.24)", "#FFE4E6"),
                ],
            }
        ],
    }


def threshold_metrics_chart(df: pd.DataFrame, threshold: float) -> dict:
    table = df[["threshold", "precision", "recall", "f1"]].copy()
    return {
        "legend": _legend(),
        "tooltip": _tooltip({"trigger": "axis"}),
        "dataset": {"source": table},
        "grid": {"left": 6, "right": 10, "top": 42, "bottom": 8, "containLabel": True},
        "xAxis": _val_axis({"name": "Threshold", "nameLocation": "middle", "nameGap": 26, "min": 0.01, "max": 0.99}),
        "yAxis": _val_axis({"min": 0, "max": 1.05}),
        "series": [
            {
                "name": "Precision",
                "type": "line",
                "showSymbol": False,
                "smooth": 0.15,
                "encode": {"x": "threshold", "y": "precision"},
                "lineStyle": {"width": 2.2, "color": CYAN},
                "itemStyle": {"color": CYAN},
                "markLine": {
                    "silent": True,
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "color": "rgba(231, 238, 251, 0.45)"},
                    "label": {"formatter": f"{threshold:.2f}", "color": "#E7EEFB", "fontSize": 10, "position": "insideEndTop"},
                    "data": [{"xAxis": threshold}],
                },
            },
            {
                "name": "Recall",
                "type": "line",
                "showSymbol": False,
                "smooth": 0.15,
                "encode": {"x": "threshold", "y": "recall"},
                "lineStyle": {"width": 2.2, "color": VIOLET},
                "itemStyle": {"color": VIOLET},
            },
            {
                "name": "F1",
                "type": "line",
                "showSymbol": False,
                "smooth": 0.15,
                "encode": {"x": "threshold", "y": "f1"},
                "lineStyle": {"width": 2.2, "color": "#34D399"},
                "itemStyle": {"color": "#34D399"},
            },
        ],
    }


def threshold_cost_chart(df: pd.DataFrame, threshold: float) -> dict:
    table = df[["threshold", "cost"]].copy()
    return {
        "tooltip": _tooltip({"trigger": "axis"}),
        "dataset": {"source": table},
        "grid": {"left": 6, "right": 16, "top": 32, "bottom": 8, "containLabel": True},
        "xAxis": _val_axis({"name": "Threshold", "nameLocation": "middle", "nameGap": 26, "min": 0.01, "max": 0.99}),
        "yAxis": _val_axis({"name": "Cost", "nameGap": 14}),
        "series": [
            {
                "name": "Validation cost (10×FN + 1×FP)",
                "type": "line",
                "showSymbol": False,
                "smooth": 0.15,
                "encode": {"x": "threshold", "y": "cost"},
                "lineStyle": {"width": 2.4, "color": "#FBBF24"},
                "itemStyle": {"color": "#FBBF24"},
                "areaStyle": {"color": _gradient("#FBBF24", 0.24, 0.0)},
                "markLine": {
                    "silent": True,
                    "symbol": ["none", "none"],
                    "lineStyle": {"type": "dashed", "color": "rgba(231, 238, 251, 0.45)"},
                    "label": {"formatter": f"Selected {threshold:.2f}", "color": "#E7EEFB", "fontSize": 10, "position": "insideEndTop"},
                    "data": [{"xAxis": threshold}],
                },
            }
        ],
    }


def importance_horizontal_bar(df: pd.DataFrame, decimals: int = 3) -> dict:
    ordered = df.sort_values("importance", ascending=True).reset_index(drop=True)
    data = []
    for idx, row in ordered.iterrows():
        is_top = idx == len(ordered) - 1
        color = (
            {
                "type": "linear",
                "x": 0,
                "y": 0,
                "x2": 1,
                "y2": 0,
                "colorStops": [
                    {"offset": 0, "color": "#7C3AED"},
                    {"offset": 1, "color": CYAN},
                ],
            }
            if is_top
            else "rgba(59, 130, 246, 0.55)"
        )
        data.append(
            {
                "value": round(float(row["importance"]), decimals),
                "itemStyle": {"color": color, "borderRadius": [0, 5, 5, 0]},
            }
        )
    return {
        "tooltip": _tooltip({"trigger": "item", "formatter": "{b}: {c}"}),
        "grid": {"left": 6, "right": 46, "top": 6, "bottom": 4, "containLabel": True},
        "xAxis": _val_axis(),
        "yAxis": _cat_axis(
            {
                "data": ordered["feature"].tolist(),
                "axisLabel": {"color": TEXT_SOFT, "fontSize": 11, "fontFamily": FONT},
            }
        ),
        "series": [
            {
                "name": "Importance",
                "type": "bar",
                "barWidth": 13,
                "data": data,
                "label": {"show": True, "position": "right", "color": TEXT_SOFT, "fontSize": 10, "formatter": "{c}"},
            }
        ],
    }


def local_shap_chart(df: pd.DataFrame) -> dict:
    ordered = df.sort_values("shap_contribution", ascending=True).reset_index(drop=True)
    low = float(ordered["shap_contribution"].min())
    high = float(ordered["shap_contribution"].max())
    span = max(high - low, 1e-6)
    # Leave breathing room at both ends so value labels never collide with axis labels.
    x_min = low - 0.14 * span if low < 0 else 0.0
    x_max = high + 0.14 * span if high > 0 else 0.0
    data = []
    for _, row in ordered.iterrows():
        value = round(float(row["shap_contribution"]), 4)
        positive = value >= 0
        data.append(
            {
                "value": value,
                "itemStyle": {
                    "color": "#FB7185" if positive else CYAN,
                    "borderRadius": [0, 4, 4, 0] if positive else [4, 0, 0, 4],
                },
                "label": {
                    "show": True,
                    "position": "right" if positive else "left",
                    "color": TEXT_SOFT,
                    "fontSize": 10,
                    "formatter": "{c}",
                },
            }
        )
    return {
        "tooltip": _tooltip({"trigger": "item", "formatter": "{b}: {c}"}),
        "grid": {"left": 6, "right": 30, "top": 10, "bottom": 6, "containLabel": True},
        "xAxis": _val_axis(
            {
                "min": round(x_min, 3),
                "max": round(x_max, 3),
                "axisLabel": {"color": TEXT_MUTED, "fontSize": 10},
            }
        ),
        "yAxis": _cat_axis(
            {
                "data": ordered["feature"].tolist(),
                "axisLabel": {"color": TEXT_SOFT, "fontSize": 11, "fontFamily": FONT},
            }
        ),
        "series": [
            {
                "name": "SHAP contribution",
                "type": "bar",
                "barWidth": 13,
                "data": data,
            }
        ],
    }


def grouped_bars(
    df: pd.DataFrame,
    category_col: str,
    series_cols: Sequence[str],
    colors: Sequence[str],
    decimals: int = 3,
) -> dict:
    categories = [str(v) for v in df[category_col].tolist()]
    series = []
    for column, color in zip(series_cols, colors):
        series.append(
            {
                "name": column,
                "type": "bar",
                "data": [round(float(v), decimals) for v in df[column].tolist()],
                "barWidth": "32%",
                "itemStyle": {"color": color, "borderRadius": [4, 4, 0, 0]},
                "label": {
                    "show": True,
                    "position": "top",
                    "color": TEXT_SOFT,
                    "fontSize": 9.5,
                    "fontFamily": FONT,
                    "formatter": "{c}",
                },
            }
        )
    return {
        "legend": _legend(),
        "tooltip": _tooltip({"trigger": "axis", "axisPointer": {"type": "shadow"}}),
        "grid": {"left": 6, "right": 10, "top": 44, "bottom": 6, "containLabel": True},
        "xAxis": _cat_axis(
            {"data": categories, "axisLabel": {"color": TEXT_SOFT, "fontSize": 11, "fontFamily": FONT, "interval": 0}}
        ),
        "yAxis": _val_axis({"min": 0, "max": 1.08}),
        "series": series,
    }


def cost_scenarios_chart(df: pd.DataFrame) -> dict:
    ordered = df.copy()
    ordered["scenario"] = ordered.apply(lambda r: f"{int(r['cost_FN'])} : {int(r['cost_FP'])}", axis=1)
    data = []
    for _, row in ordered.iterrows():
        highlight = int(row["cost_FN"]) == 10 and int(row["cost_FP"]) == 1
        data.append(
            {
                "value": round(float(row["test_total_cost"]), 1),
                "itemStyle": {
                    "color": CYAN if highlight else "rgba(59, 130, 246, 0.42)",
                    "borderRadius": [5, 5, 0, 0],
                },
            }
        )
    return {
        "tooltip": _tooltip({"trigger": "item", "formatter": "{b} &nbsp; cost: {c}"}),
        "grid": {"left": 6, "right": 10, "top": 28, "bottom": 6, "containLabel": True},
        "xAxis": _cat_axis(
            {
                "data": ordered["scenario"].tolist(),
                "name": "Missed fraud : false alarm cost ratio",
                "nameLocation": "middle",
                "nameGap": 28,
                "nameTextStyle": {"color": TEXT_MUTED, "fontSize": 11, "fontFamily": FONT},
                "axisLabel": {"color": TEXT_SOFT, "fontSize": 11, "fontFamily": FONT},
            }
        ),
        "yAxis": _val_axis({"name": "Test total cost", "nameGap": 12}),
        "series": [
            {
                "name": "Test total cost",
                "type": "bar",
                "barWidth": "46%",
                "data": data,
                "label": {"show": True, "position": "top", "color": TEXT_SOFT, "fontSize": 10, "formatter": "{c}"},
            }
        ],
    }


def horizontal_ranking_chart(
    labels: Iterable[str],
    values: Iterable[float],
    highlight: Iterable[bool] | None = None,
    decimals: int = 4,
    value_label: str = "Value",
) -> dict:
    labels = list(labels)
    values = [float(v) for v in values]
    highlight = list(highlight) if highlight is not None else [False] * len(values)
    order = sorted(range(len(values)), key=lambda i: values[i])
    data = []
    for idx in order:
        color = (
            {
                "type": "linear",
                "x": 0,
                "y": 0,
                "x2": 1,
                "y2": 0,
                "colorStops": [
                    {"offset": 0, "color": "#2563EB"},
                    {"offset": 1, "color": CYAN},
                ],
            }
            if highlight[idx]
            else "rgba(59, 130, 246, 0.42)"
        )
        data.append(
            {
                "value": round(values[idx], decimals),
                "itemStyle": {"color": color, "borderRadius": [0, 5, 5, 0]},
            }
        )
    return {
        "tooltip": _tooltip({"trigger": "item", "formatter": f"{{b}}<br/>{value_label}: {{c}}"}),
        "grid": {"left": 6, "right": 46, "top": 6, "bottom": 4, "containLabel": True},
        "xAxis": _val_axis(),
        "yAxis": _cat_axis(
            {
                "data": [labels[i] for i in order],
                "axisLabel": {"color": TEXT_SOFT, "fontSize": 10.5, "width": 224, "overflow": "truncate", "fontFamily": FONT},
            }
        ),
        "series": [
            {
                "name": value_label,
                "type": "bar",
                "barWidth": 13,
                "data": data,
                "label": {"show": True, "position": "right", "color": TEXT_SOFT, "fontSize": 10, "formatter": "{c}"},
            }
        ],
    }
