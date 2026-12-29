"""Visual design system for the FraudShield Streamlit application.

All styling lives here (single source of truth) so that pages and components
stay declarative.  Colour tokens mirror ``.streamlit/config.toml``.
"""
from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------
BG = "#070B14"
SURFACE = "#0B1220"
SURFACE_2 = "#0D1526"
BORDER = "rgba(148, 163, 184, 0.14)"
TEXT = "#E7EEFB"
TEXT_MUTED = "#93A4C0"
TEXT_DIM = "#7387A6"

BLUE = "#3B82F6"
ELECTRIC = "#2563EB"
CYAN = "#38BDF8"
CYAN_SOFT = "#7DD3FC"
VIOLET = "#A78BFA"
GREEN = "#34D399"
ROSE = "#FB7185"
AMBER = "#FBBF24"
SLATE = "#64748B"

# Chart palette (mirrors config.toml where it matters)
CHART = {
    "cyan": CYAN,
    "blue": "#60A5FA",
    "violet": VIOLET,
    "green": GREEN,
    "rose": ROSE,
    "amber": AMBER,
    "slate": "#475569",
    "muted": "#8FA3BF",
    "grid": "rgba(148, 163, 184, 0.09)",
    "axis": "rgba(148, 163, 184, 0.22)",
    "surface": "#0B1220",
}

GLOBAL_CSS = """
<style>
/* ==========================================================================
   FraudShield AI — premium dark FinTech design system
   ========================================================================== */
:root {
    --fs-bg: #070B14;
    --fs-surface: #0B1220;
    --fs-surface-2: #0D1526;
    --fs-surface-3: #101B30;
    --fs-border: rgba(148, 163, 184, 0.14);
    --fs-border-strong: rgba(96, 165, 250, 0.32);
    --fs-text: #E7EEFB;
    --fs-text-muted: #93A4C0;
    --fs-text-dim: #7387A6;
    --fs-blue: #3B82F6;
    --fs-electric: #2563EB;
    --fs-cyan: #38BDF8;
    --fs-cyan-soft: #7DD3FC;
    --fs-violet: #A78BFA;
    --fs-green: #34D399;
    --fs-rose: #FB7185;
    --fs-amber: #FBBF24;
    --fs-radius: 16px;
    --fs-shadow: 0 18px 40px -24px rgba(2, 6, 23, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.03);
    --fs-font: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --fs-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

html, body, .stApp, [class*="st-"] {
    font-family: var(--fs-font);
}

.stApp {
    background:
        radial-gradient(1100px 520px at 92% -8%, rgba(37, 99, 235, 0.13), transparent 62%),
        radial-gradient(900px 480px at -8% 108%, rgba(34, 211, 238, 0.06), transparent 60%),
        var(--fs-bg);
    color: var(--fs-text);
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

[data-testid="stHeader"] {
    background: transparent;
    height: 2.6rem;
}

[data-testid="stAppDeployButton"] {
    display: none !important;
}

[data-testid="stMainBlockContainer"],
.block-container {
    max-width: 1480px;
    padding-top: 0.65rem;
    padding-bottom: 3.25rem;
    padding-left: clamp(1rem, 3.2vw, 2.6rem);
    padding-right: clamp(1rem, 3.2vw, 2.6rem);
}

/* Typography ------------------------------------------------------------- */
h1, h2, h3, h4, h5, h6 {
    font-family: var(--fs-font);
    letter-spacing: -0.02em;
    color: #F4F7FD;
}

p, li, span, label, div {
    font-family: var(--fs-font);
}

[data-testid="stCaptionContainer"], .stCaption {
    color: var(--fs-text-dim);
    font-size: 0.8rem;
    line-height: 1.5;
}

[data-testid="stWidgetLabel"] p {
    font-size: 0.8rem;
    font-weight: 500;
    color: #B6C2D9;
}

hr {
    border-color: var(--fs-border) !important;
    margin: 0.9rem 0 !important;
}

/* Material Symbols helper ------------------------------------------------- */
/* Streamlit's native :material/ icon spans must keep the icon font even though
   the design system sets Inter on every span. */
[data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded' !important;
    font-weight: normal !important;
    font-style: normal !important;
    font-size: 18px !important;
    line-height: 1 !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    white-space: nowrap !important;
    word-wrap: normal !important;
    direction: ltr !important;
    font-feature-settings: 'liga' !important;
    -webkit-font-feature-settings: 'liga' !important;
    -webkit-font-smoothing: antialiased;
    display: inline-flex !important;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    width: 1em;
    height: 1em;
    overflow: hidden;
    user-select: none;
}

.fs-ico {
    font-family: 'Material Symbols Rounded';
    font-weight: normal;
    font-style: normal;
    font-size: 20px;
    line-height: 1;
    letter-spacing: normal;
    text-transform: none;
    display: inline-block;
    white-space: nowrap;
    word-wrap: normal;
    direction: ltr;
    font-feature-settings: 'liga';
    -webkit-font-feature-settings: 'liga';
    -webkit-font-smoothing: antialiased;
    font-variation-settings: 'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 24;
    vertical-align: middle;
    flex-shrink: 0;
}

/* ==========================================================================
   Sidebar
   ========================================================================== */
[data-testid="stSidebar"] {
    background:
        radial-gradient(360px 220px at 20% 0%, rgba(37, 99, 235, 0.14), transparent 70%),
        linear-gradient(180deg, #060A12 0%, #070C17 55%, #060A12 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.09);
}

[data-testid="stSidebarHeader"] {
    padding: 0.75rem 1rem 0 1rem;
    height: auto;
}

[data-testid="stSidebarUserContent"] {
    padding: 0.35rem 1rem 1.75rem 1rem;
}

[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] {
    border-radius: 9px;
}

.fs-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.15rem 0 0.65rem 0;
}

.fs-brandmark {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    background: linear-gradient(140deg, #2563EB 0%, #0EA5E9 55%, #22D3EE 100%);
    color: #04101F;
    box-shadow: 0 10px 24px -10px rgba(37, 99, 235, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.35);
    flex-shrink: 0;
}

.fs-brandmark .fs-ico {
    font-size: 23px;
    font-variation-settings: 'FILL' 1, 'wght' 500;
}

.fs-brandname {
    font-size: 1.04rem;
    font-weight: 750;
    letter-spacing: -0.02em;
    color: #F4F7FD;
    line-height: 1.15;
    white-space: nowrap;
}

.fs-brandname span {
    background: linear-gradient(92deg, #38BDF8, #A78BFA);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    margin-left: 0.22rem;
}

.fs-brandsub {
    font-size: 0.66rem;
    color: #7E92B0;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    margin-top: 0.22rem;
    white-space: nowrap;
}

.fs-side-label {
    font-size: 0.64rem;
    font-weight: 650;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #64799A;
    margin: 0.85rem 0 0.4rem 0.25rem;
}

/* Navigation radio rendered as a premium nav list */
.st-key-nav_page [data-testid="stRadio"] > label {
    display: none;
}

.st-key-nav_page [data-testid="stRadioGroup"] {
    gap: 0.22rem;
}

.st-key-nav_page [data-testid="stRadioOption"] {
    display: block;
    padding: 0.6rem 0.75rem;
    border-radius: 11px;
    border: 1px solid transparent;
    cursor: pointer;
    transition: background 0.18s ease, border-color 0.18s ease, transform 0.18s ease;
}

.st-key-nav_page [data-testid="stRadioOption"] > div {
    gap: 0.55rem;
}

.st-key-nav_page [data-testid="stRadioOption"] > div > div:first-child {
    display: none;
}

.st-key-nav_page [data-testid="stRadioOption"] p {
    font-size: 0.88rem !important;
    font-weight: 500;
    color: #A9B8D0 !important;
    margin: 0 !important;
    line-height: 1.25;
    display: flex;
    align-items: center;
    gap: 0.55rem;
    white-space: nowrap;
}

.st-key-nav_page [data-testid="stRadioOption"] p .material-symbols-rounded,
.st-key-nav_page [data-testid="stRadioOption"] [data-testid="stIconMaterial"] {
    font-size: 19px;
    color: #7387A6;
    transition: color 0.18s ease;
}

.st-key-nav_page [data-testid="stRadioOption"]:hover {
    background: rgba(148, 163, 184, 0.07);
    border-color: rgba(148, 163, 184, 0.12);
}

.st-key-nav_page [data-testid="stRadioOption"]:hover p {
    color: #E7EEFB !important;
}

.st-key-nav_page [data-testid="stRadioOption"]:has(input:checked),
.st-key-nav_page label:has(input:checked) [data-testid="stRadioOption"] {
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.26) 0%, rgba(14, 165, 233, 0.08) 100%);
    border-color: rgba(59, 130, 246, 0.36);
    box-shadow: inset 2px 0 0 #38BDF8, 0 8px 18px -14px rgba(37, 99, 235, 0.9);
}

.st-key-nav_page [data-testid="stRadioOption"]:has(input:checked) p,
.st-key-nav_page label:has(input:checked) [data-testid="stRadioOption"] p {
    color: #F4F7FD !important;
    font-weight: 600;
}

.st-key-nav_page [data-testid="stRadioOption"]:has(input:checked) .material-symbols-rounded,
.st-key-nav_page label:has(input:checked) [data-testid="stRadioOption"] .material-symbols-rounded {
    color: #7DD3FC;
}

/* Sidebar decision + model cards */
.fs-side-card {
    background: linear-gradient(180deg, rgba(16, 27, 48, 0.85), rgba(10, 17, 32, 0.85));
    border: 1px solid var(--fs-border);
    border-radius: 13px;
    padding: 0.8rem 0.85rem;
    margin-top: 0.55rem;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
}

.fs-side-card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.35rem;
}

.fs-side-card-title {
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #7E92B0;
    font-weight: 600;
}

.fs-side-model {
    font-size: 0.88rem;
    font-weight: 650;
    color: #E7EEFB;
    line-height: 1.3;
}

.fs-side-metrics {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.4rem;
    margin-top: 0.65rem;
}

.fs-side-metric {
    background: rgba(7, 11, 20, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.1);
    border-radius: 9px;
    padding: 0.45rem 0.55rem;
}

.fs-side-metric b {
    display: block;
    font-size: 0.98rem;
    font-weight: 700;
    color: #F4F7FD;
    letter-spacing: -0.01em;
    font-variant-numeric: tabular-nums;
}

.fs-side-metric span {
    display: block;
    font-size: 0.56rem;
    text-transform: uppercase;
    letter-spacing: 0.045em;
    color: #7387A6;
    white-space: nowrap;
}

.fs-side-foot {
    font-size: 0.68rem;
    color: #64799A;
    line-height: 1.5;
    margin-top: 0.75rem;
    padding-top: 0.7rem;
    border-top: 1px solid rgba(148, 163, 184, 0.09);
}

/* Sidebar slider accent */
.st-key-threshold_slider [data-testid="stSliderThumbValue"] {
    color: #7DD3FC !important;
    font-weight: 650;
    font-size: 0.78rem;
}

.st-key-threshold_slider [data-testid="stSlider"] {
    padding-top: 0.1rem;
}

.st-key-threshold_slider [data-testid="stWidgetLabel"] p {
    font-size: 0.8rem;
    color: #CBD7EA;
}

/* ==========================================================================
   Top bar
   ========================================================================== */
.fs-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.65rem 1rem;
    padding: 0.6rem 0.9rem 0.6rem 1rem;
    margin-bottom: 1.15rem;
    background: rgba(11, 18, 33, 0.58);
    border: 1px solid var(--fs-border);
    border-radius: 14px;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    box-shadow: 0 12px 30px -24px rgba(2, 6, 23, 0.9);
}

.fs-topbar-left {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    min-width: 0;
}

.fs-topbar-app {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #7E92B0;
}

.fs-topbar-app .fs-ico {
    font-size: 16px;
    color: #7DD3FC;
}

.fs-topbar-slash {
    color: #3E5375;
    font-size: 0.85rem;
}

.fs-topbar-page {
    font-size: 0.86rem;
    font-weight: 600;
    color: #E7EEFB;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.fs-topbar-right {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
}

.fs-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.3rem 0.65rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    color: #A7F3D0;
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(52, 211, 153, 0.26);
}

.fs-status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.18);
    animation: fs-pulse 2.2s ease-in-out infinite;
}

@keyframes fs-pulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.35); }
    50% { box-shadow: 0 0 0 5px rgba(52, 211, 153, 0); }
}

.fs-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
    padding: 0.28rem 0.6rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 500;
    color: #B6C9E6;
    background: rgba(148, 163, 184, 0.07);
    border: 1px solid rgba(148, 163, 184, 0.14);
    white-space: nowrap;
    line-height: 1.35;
}

.fs-chip .fs-ico {
    font-size: 14px;
    color: #7DD3FC;
}

.fs-chip--blue { color: #BFDBFE; background: rgba(37, 99, 235, 0.14); border-color: rgba(59, 130, 246, 0.28); }
.fs-chip--cyan { color: #A5F3FC; background: rgba(6, 182, 212, 0.11); border-color: rgba(34, 211, 238, 0.26); }
.fs-chip--violet { color: #DDD6FE; background: rgba(139, 92, 246, 0.13); border-color: rgba(167, 139, 250, 0.28); }
.fs-chip--green { color: #A7F3D0; background: rgba(16, 185, 129, 0.1); border-color: rgba(52, 211, 153, 0.26); }
.fs-chip--rose { color: #FECDD3; background: rgba(244, 63, 94, 0.11); border-color: rgba(251, 113, 133, 0.28); }
.fs-chip--amber { color: #FDE68A; background: rgba(245, 158, 11, 0.11); border-color: rgba(251, 191, 36, 0.26); }
.fs-chip--plain { color: #93A4C0; }

/* ==========================================================================
   Overview hero
   ========================================================================== */
.fs-hero {
    position: relative;
    overflow: hidden;
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(230px, 0.65fr);
    gap: 1.25rem 1.75rem;
    align-items: center;
    padding: 1.75rem 1.9rem;
    margin-bottom: 1.15rem;
    border-radius: 20px;
    border: 1px solid rgba(96, 165, 250, 0.2);
    background:
        radial-gradient(620px 300px at 88% 0%, rgba(37, 99, 235, 0.26), transparent 65%),
        radial-gradient(460px 280px at 4% 112%, rgba(34, 211, 238, 0.1), transparent 62%),
        linear-gradient(135deg, #0B1730 0%, #0A1222 56%, #0C1628 100%);
    box-shadow: 0 26px 60px -32px rgba(2, 6, 23, 0.95), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}

.fs-hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(148, 163, 184, 0.055) 1px, transparent 1px),
        linear-gradient(90deg, rgba(148, 163, 184, 0.055) 1px, transparent 1px);
    background-size: 42px 42px;
    mask-image: radial-gradient(ellipse 75% 85% at 78% 20%, #000 15%, transparent 72%);
    -webkit-mask-image: radial-gradient(ellipse 75% 85% at 78% 20%, #000 15%, transparent 72%);
    pointer-events: none;
}

.fs-hero > * {
    position: relative;
    z-index: 1;
}

.fs-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.7rem;
    font-weight: 650;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #7DD3FC;
}

.fs-hero h1 {
    margin: 0.6rem 0 0.65rem 0;
    font-size: clamp(1.7rem, 2.9vw, 2.55rem);
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.035em;
    color: #F4F7FD;
}

.fs-grad {
    background: linear-gradient(92deg, #60A5FA 0%, #38BDF8 46%, #A78BFA 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.fs-hero p {
    margin: 0 0 1.05rem 0;
    max-width: 64ch;
    font-size: 0.94rem;
    line-height: 1.62;
    color: #A9B8D0;
}

.fs-hero-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
}

.fs-hero-side {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.9rem;
    padding: 0.4rem 0.2rem;
}

.fs-ring {
    --val: 0;
    width: 142px;
    height: 142px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    background: conic-gradient(#38BDF8 0%, #60A5FA calc(var(--val) * 0.55%), #A78BFA calc(var(--val) * 1%), rgba(148, 163, 184, 0.13) 0);
    box-shadow: 0 0 42px -6px rgba(56, 189, 248, 0.28);
    position: relative;
}

.fs-ring::before {
    content: "";
    position: absolute;
    inset: -7px;
    border-radius: 50%;
    border: 1px dashed rgba(148, 163, 184, 0.18);
}

.fs-ring-in {
    width: 112px;
    height: 112px;
    border-radius: 50%;
    background: #0A1322;
    border: 1px solid rgba(148, 163, 184, 0.14);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.12rem;
    box-shadow: inset 0 0 24px rgba(2, 6, 23, 0.55);
}

.fs-ring-in b {
    font-size: 1.42rem;
    font-weight: 750;
    letter-spacing: -0.03em;
    color: #F4F7FD;
    line-height: 1;
    font-variant-numeric: tabular-nums;
}

.fs-ring-in small {
    font-size: 0.6rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7E92B0;
}

.fs-hero-stats {
    display: flex;
    gap: 0.55rem;
    width: 100%;
    justify-content: center;
}

.fs-hero-stat {
    flex: 1;
    max-width: 112px;
    text-align: center;
    padding: 0.5rem 0.45rem;
    border-radius: 11px;
    background: rgba(7, 11, 20, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.1);
}

.fs-hero-stat b {
    display: block;
    font-size: 1rem;
    font-weight: 700;
    color: #E7EEFB;
    line-height: 1.2;
}

.fs-hero-stat span {
    display: block;
    font-size: 0.62rem;
    letter-spacing: 0.05em;
    color: #7E92B0;
    margin-top: 0.15rem;
    white-space: nowrap;
}

/* ==========================================================================
   KPI cards
   ========================================================================== */
.fs-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.1rem;
}

.fs-kpi-grid--three {
    grid-template-columns: repeat(3, minmax(0, 1fr));
}

.fs-kpi-grid--five {
    grid-template-columns: repeat(5, minmax(0, 1fr));
}

.fs-kpi {
    position: relative;
    overflow: hidden;
    padding: 1.02rem 1.08rem 0.95rem 1.08rem;
    border-radius: 16px;
    border: 1px solid var(--fs-border);
    background: linear-gradient(180deg, rgba(17, 27, 48, 0.92) 0%, rgba(11, 18, 34, 0.94) 100%);
    box-shadow: var(--fs-shadow);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

.fs-kpi::after {
    content: "";
    position: absolute;
    top: 0;
    left: 16px;
    right: 16px;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(125, 211, 252, 0.35), transparent);
    opacity: 0.55;
}

.fs-kpi:hover {
    transform: translateY(-2px);
    border-color: rgba(96, 165, 250, 0.32);
    box-shadow: 0 24px 44px -24px rgba(2, 6, 23, 0.95), 0 0 0 1px rgba(59, 130, 246, 0.08);
}

.fs-kpi-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.6rem;
}

.fs-kpi-label {
    font-size: 0.77rem;
    font-weight: 550;
    color: #93A4C0;
    letter-spacing: 0.01em;
    line-height: 1.35;
}

.fs-icon-tile {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: grid;
    place-items: center;
    border: 1px solid transparent;
    flex-shrink: 0;
}

.fs-icon-tile .fs-ico {
    font-size: 19px;
}

.fs-tone-blue { background: rgba(59, 130, 246, 0.14); border-color: rgba(59, 130, 246, 0.24); color: #93C5FD; }
.fs-tone-cyan { background: rgba(34, 211, 238, 0.11); border-color: rgba(34, 211, 238, 0.24); color: #7DD3FC; }
.fs-tone-violet { background: rgba(139, 92, 246, 0.14); border-color: rgba(167, 139, 250, 0.26); color: #C4B5FD; }
.fs-tone-rose { background: rgba(244, 63, 94, 0.12); border-color: rgba(251, 113, 133, 0.26); color: #FDA4AF; }
.fs-tone-green { background: rgba(16, 185, 129, 0.12); border-color: rgba(52, 211, 153, 0.26); color: #6EE7B7; }
.fs-tone-amber { background: rgba(245, 158, 11, 0.12); border-color: rgba(251, 191, 36, 0.26); color: #FCD34D; }
.fs-tone-slate { background: rgba(148, 163, 184, 0.1); border-color: rgba(148, 163, 184, 0.2); color: #CBD5E1; }

.fs-kpi-value {
    margin: 0.5rem 0 0.28rem 0;
    font-size: clamp(1.6rem, 2.15vw, 2.02rem);
    font-weight: 750;
    letter-spacing: -0.035em;
    line-height: 1.08;
    color: #F4F7FD;
    font-variant-numeric: tabular-nums;
}

.fs-kpi-foot {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.3rem 0.4rem;
    font-size: 0.74rem;
    line-height: 1.4;
    color: #8FA3BF;
}

.fs-kpi-foot b {
    font-weight: 600;
    color: #C4D3E8;
}

.fs-trend {
    display: inline-flex;
    align-items: center;
    gap: 0.18rem;
    padding: 0.12rem 0.42rem;
    border-radius: 999px;
    font-size: 0.67rem;
    font-weight: 650;
    letter-spacing: 0.02em;
}

.fs-trend .fs-ico {
    font-size: 13px;
}

.fs-trend--good { color: #6EE7B7; background: rgba(16, 185, 129, 0.11); border: 1px solid rgba(52, 211, 153, 0.22); }
.fs-trend--warn { color: #FCD34D; background: rgba(245, 158, 11, 0.11); border: 1px solid rgba(251, 191, 36, 0.22); }
.fs-trend--bad { color: #FDA4AF; background: rgba(244, 63, 94, 0.11); border: 1px solid rgba(251, 113, 133, 0.22); }
.fs-trend--info { color: #93C5FD; background: rgba(59, 130, 246, 0.11); border: 1px solid rgba(59, 130, 246, 0.22); }
.fs-trend--neutral { color: #B6C2D9; background: rgba(148, 163, 184, 0.1); border: 1px solid rgba(148, 163, 184, 0.18); }

/* ==========================================================================
   Section headers + panels
   ========================================================================== */
.fs-section-head {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.4rem 1rem;
    margin: 1.55rem 0 0.75rem 0;
}

.fs-section-title {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    margin: 0;
    font-size: 1.06rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #EDF3FD;
}

.fs-section-title .fs-ico {
    font-size: 19px;
    color: #7DD3FC;
}

.fs-section-sub {
    font-size: 0.8rem;
    color: #8FA3BF;
    line-height: 1.5;
    margin-top: 0.15rem;
}

.fs-page-head {
    margin: 0.1rem 0 1.1rem 0;
}

.fs-page-head .fs-eyebrow {
    margin-bottom: 0.25rem;
}

.fs-page-title {
    margin: 0.35rem 0 0.4rem 0;
    font-size: clamp(1.55rem, 2.4vw, 2.05rem);
    font-weight: 800;
    letter-spacing: -0.035em;
    line-height: 1.12;
    color: #F4F7FD;
}

.fs-page-sub {
    margin: 0;
    max-width: 78ch;
    font-size: 0.9rem;
    line-height: 1.6;
    color: #93A4C0;
}

[class*="st-key-panel_"] {
    background: linear-gradient(180deg, rgba(15, 24, 44, 0.88) 0%, rgba(10, 17, 32, 0.92) 100%) !important;
    border: 1px solid var(--fs-border) !important;
    border-radius: 16px !important;
    padding: 1.02rem 1.1rem 0.95rem 1.1rem !important;
    box-shadow: var(--fs-shadow);
    transition: border-color 0.2s ease;
}

[class*="st-key-panel_"]:hover {
    border-color: rgba(96, 165, 250, 0.22) !important;
}

.fs-panel-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.35rem;
}

.fs-panel-title {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.94rem;
    font-weight: 650;
    color: #E7EEFB;
    letter-spacing: -0.01em;
    line-height: 1.35;
}

.fs-panel-title .fs-ico {
    font-size: 18px;
    color: #7DD3FC;
}

.fs-panel-sub {
    margin-top: 0.22rem;
    font-size: 0.77rem;
    line-height: 1.5;
    color: #8FA3BF;
}

/* Native bordered containers used as plain cards */
[class*="st-key-card_"] {
    background: rgba(13, 22, 40, 0.66) !important;
    border: 1px solid var(--fs-border) !important;
    border-radius: 15px !important;
    padding: 1rem 1.05rem !important;
    box-shadow: var(--fs-shadow);
}

/* ==========================================================================
   Performance stat grid
   ========================================================================== */
.fs-stat-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(158px, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.05rem;
}

.fs-stat {
    padding: 0.82rem 0.9rem 0.78rem 0.9rem;
    border-radius: 14px;
    border: 1px solid var(--fs-border);
    background: linear-gradient(180deg, rgba(16, 26, 46, 0.86), rgba(10, 17, 32, 0.9));
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
    transition: transform 0.18s ease, border-color 0.18s ease;
}

.fs-stat:hover {
    transform: translateY(-2px);
    border-color: rgba(96, 165, 250, 0.3);
}

.fs-stat-label {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.35rem;
    font-size: 0.67rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #7E92B0;
}

.fs-stat-label .fs-ico {
    font-size: 15px;
    color: #64809F;
}

.fs-stat-value {
    margin: 0.35rem 0 0.42rem 0;
    font-size: 1.42rem;
    font-weight: 750;
    letter-spacing: -0.03em;
    color: #F4F7FD;
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}

.fs-stat-value--sm {
    font-size: 1.2rem;
}

.fs-stat-bar {
    height: 4px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.13);
    overflow: hidden;
}

.fs-stat-bar span {
    display: block;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2563EB, #38BDF8);
}

.fs-stat-bar--violet span { background: linear-gradient(90deg, #7C3AED, #A78BFA); }
.fs-stat-bar--green span { background: linear-gradient(90deg, #059669, #34D399); }
.fs-stat-bar--amber span { background: linear-gradient(90deg, #D97706, #FBBF24); }
.fs-stat-bar--rose span { background: linear-gradient(90deg, #E11D48, #FB7185); }

.fs-stat-foot {
    margin-top: 0.4rem;
    font-size: 0.68rem;
    color: #7387A6;
    line-height: 1.35;
}

/* ==========================================================================
   Badges, chips inside content
   ========================================================================== */
.fs-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.18rem 0.52rem;
    border-radius: 999px;
    font-size: 0.66rem;
    font-weight: 650;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    border: 1px solid transparent;
    white-space: nowrap;
    line-height: 1.45;
}

.fs-badge-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: currentColor;
    box-shadow: 0 0 8px currentColor;
}

.fs-badge--fraud { color: #FDA4AF; background: rgba(244, 63, 94, 0.13); border-color: rgba(251, 113, 133, 0.3); }
.fs-badge--legit { color: #6EE7B7; background: rgba(16, 185, 129, 0.12); border-color: rgba(52, 211, 153, 0.28); }
.fs-badge--warn { color: #FCD34D; background: rgba(245, 158, 11, 0.12); border-color: rgba(251, 191, 36, 0.28); }
.fs-badge--blue { color: #93C5FD; background: rgba(59, 130, 246, 0.13); border-color: rgba(59, 130, 246, 0.28); }
.fs-badge--violet { color: #C4B5FD; background: rgba(139, 92, 246, 0.13); border-color: rgba(167, 139, 250, 0.28); }
.fs-badge--cyan { color: #A5F3FC; background: rgba(6, 182, 212, 0.11); border-color: rgba(34, 211, 238, 0.26); }
.fs-badge--neutral { color: #B6C2D9; background: rgba(148, 163, 184, 0.1); border-color: rgba(148, 163, 184, 0.18); }

/* ==========================================================================
   Single transaction verdict
   ========================================================================== */
.fs-verdict {
    position: relative;
    overflow: hidden;
    padding: 1.2rem 1.25rem;
    border-radius: 18px;
    border: 1px solid var(--fs-border);
    background: linear-gradient(160deg, rgba(16, 26, 46, 0.9), rgba(9, 15, 29, 0.94));
    box-shadow: 0 22px 48px -28px rgba(2, 6, 23, 0.95);
    margin-bottom: 0.85rem;
}

.fs-verdict::after {
    content: "";
    position: absolute;
    inset: 0;
    pointer-events: none;
    border-radius: inherit;
}

.fs-verdict--fraud {
    border-color: rgba(251, 113, 133, 0.38);
    background:
        radial-gradient(420px 200px at 100% 0%, rgba(244, 63, 94, 0.22), transparent 66%),
        linear-gradient(150deg, rgba(58, 9, 25, 0.6), rgba(10, 17, 32, 0.92));
    box-shadow: 0 24px 52px -28px rgba(244, 63, 94, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}

.fs-verdict--suspicious {
    border-color: rgba(251, 191, 36, 0.36);
    background:
        radial-gradient(420px 200px at 100% 0%, rgba(245, 158, 11, 0.18), transparent 66%),
        linear-gradient(150deg, rgba(52, 35, 6, 0.55), rgba(10, 17, 32, 0.92));
    box-shadow: 0 24px 52px -28px rgba(245, 158, 11, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}

.fs-verdict--legit {
    border-color: rgba(52, 211, 153, 0.32);
    background:
        radial-gradient(420px 200px at 100% 0%, rgba(16, 185, 129, 0.16), transparent 66%),
        linear-gradient(150deg, rgba(6, 46, 36, 0.5), rgba(10, 17, 32, 0.92));
    box-shadow: 0 24px 52px -28px rgba(16, 185, 129, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.05);
}

.fs-verdict-head {
    display: flex;
    align-items: center;
    gap: 0.9rem;
}

.fs-verdict-icon {
    width: 54px;
    height: 54px;
    border-radius: 15px;
    display: grid;
    place-items: center;
    flex-shrink: 0;
    border: 1px solid transparent;
}

.fs-verdict-icon .fs-ico {
    font-size: 29px;
    font-variation-settings: 'FILL' 1, 'wght' 500;
}

.fs-verdict--fraud .fs-verdict-icon { background: rgba(244, 63, 94, 0.16); border-color: rgba(251, 113, 133, 0.35); color: #FDA4AF; }
.fs-verdict--suspicious .fs-verdict-icon { background: rgba(245, 158, 11, 0.15); border-color: rgba(251, 191, 36, 0.32); color: #FCD34D; }
.fs-verdict--legit .fs-verdict-icon { background: rgba(16, 185, 129, 0.14); border-color: rgba(52, 211, 153, 0.32); color: #6EE7B7; }

.fs-verdict-kicker {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.66rem;
    font-weight: 650;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #8FA3BF;
    margin-bottom: 0.22rem;
}

.fs-verdict-title {
    font-size: clamp(1.3rem, 2.2vw, 1.68rem);
    font-weight: 780;
    letter-spacing: -0.03em;
    line-height: 1.12;
    color: #F4F7FD;
}

.fs-verdict-desc {
    margin-top: 0.3rem;
    font-size: 0.82rem;
    line-height: 1.5;
    color: #A9B8D0;
}

.fs-prob-panel {
    margin-top: 1rem;
    padding: 0.95rem 1rem 0.85rem 1rem;
    border-radius: 14px;
    background: rgba(7, 11, 20, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.12);
}

.fs-prob-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.6rem;
}

.fs-prob-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #8FA3BF;
}

.fs-prob-value {
    font-size: 1.72rem;
    font-weight: 780;
    letter-spacing: -0.035em;
    color: #F4F7FD;
    line-height: 1;
    font-variant-numeric: tabular-nums;
}

.fs-meter {
    position: relative;
    height: 8px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.14);
    margin: 0.25rem 0 0.55rem 0;
}

.fs-meter-fill {
    height: 100%;
    border-radius: 999px;
    width: calc(var(--p) * 100%);
    min-width: 3px;
    background: linear-gradient(90deg, #2563EB, #38BDF8 45%, #A78BFA 78%, #FB7185);
    box-shadow: 0 0 16px -2px rgba(56, 189, 248, 0.55);
    transition: width 0.4s ease;
}

.fs-meter-fill--fraud { background: linear-gradient(90deg, #F59E0B, #FB7185 60%, #F43F5E); box-shadow: 0 0 16px -2px rgba(251, 113, 133, 0.6); }
.fs-meter-fill--suspicious { background: linear-gradient(90deg, #38BDF8, #FBBF24 70%, #F59E0B); box-shadow: 0 0 16px -2px rgba(251, 191, 36, 0.5); }
.fs-meter-fill--legit { background: linear-gradient(90deg, #0EA5E9, #34D399); box-shadow: 0 0 16px -2px rgba(52, 211, 153, 0.5); }

.fs-meter-mark {
    position: absolute;
    top: -5px;
    bottom: -5px;
    left: calc(var(--t) * 100%);
    width: 2px;
    border-radius: 2px;
    background: #F4F7FD;
    box-shadow: 0 0 0 2px rgba(7, 11, 20, 0.7);
}

.fs-meter-scale {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.67rem;
    color: #7387A6;
    font-variant-numeric: tabular-nums;
}

.fs-meter-scale b {
    color: #C4D3E8;
    font-weight: 600;
}

.fs-mini-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.55rem;
    margin-top: 0.7rem;
}

.fs-mini {
    padding: 0.62rem 0.7rem;
    border-radius: 12px;
    background: rgba(11, 18, 33, 0.6);
    border: 1px solid rgba(148, 163, 184, 0.11);
}

.fs-mini span {
    display: block;
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #7387A6;
    margin-bottom: 0.22rem;
}

.fs-mini b {
    font-size: 0.92rem;
    font-weight: 650;
    color: #E7EEFB;
    font-variant-numeric: tabular-nums;
    line-height: 1.25;
}

/* ==========================================================================
   Content cards, steps, callouts, empty states
   ========================================================================== */
.fs-card-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
    gap: 0.8rem;
    margin-bottom: 0.9rem;
}

.fs-card-grid--two {
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
}

.fs-card-grid--three {
    grid-template-columns: repeat(3, minmax(0, 1fr));
}

.fs-card {
    padding: 1rem 1.02rem;
    border-radius: 15px;
    border: 1px solid var(--fs-border);
    background: linear-gradient(180deg, rgba(15, 24, 44, 0.76), rgba(10, 17, 32, 0.82));
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
    transition: transform 0.18s ease, border-color 0.18s ease;
    height: 100%;
}

.fs-card:hover {
    transform: translateY(-2px);
    border-color: rgba(96, 165, 250, 0.3);
}

.fs-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}

.fs-card h4 {
    margin: 0 0 0.32rem 0;
    font-size: 0.92rem;
    font-weight: 650;
    color: #EDF3FD;
    letter-spacing: -0.01em;
}

.fs-card p {
    margin: 0;
    font-size: 0.8rem;
    line-height: 1.58;
    color: #93A4C0;
}

.fs-card ul {
    margin: 0.45rem 0 0 0;
    padding-left: 1rem;
    font-size: 0.79rem;
    line-height: 1.55;
    color: #93A4C0;
}

.fs-card li {
    margin-bottom: 0.24rem;
}

.fs-card li::marker {
    color: #38BDF8;
}

.fs-card--danger {
    border-color: rgba(251, 113, 133, 0.28);
    background: linear-gradient(180deg, rgba(52, 10, 24, 0.4), rgba(10, 17, 32, 0.85));
}

.fs-card--good {
    border-color: rgba(52, 211, 153, 0.26);
    background: linear-gradient(180deg, rgba(6, 42, 34, 0.36), rgba(10, 17, 32, 0.85));
}

.fs-pipe-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(168px, 1fr));
    gap: 0.7rem;
    margin-bottom: 1rem;
}

.fs-pipe-step {
    position: relative;
    padding: 0.85rem 0.88rem 0.82rem 0.88rem;
    border-radius: 14px;
    border: 1px solid var(--fs-border);
    background: linear-gradient(180deg, rgba(15, 24, 44, 0.82), rgba(10, 17, 32, 0.86));
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.03);
    transition: border-color 0.18s ease, transform 0.18s ease;
    height: 100%;
}

.fs-pipe-step:hover {
    border-color: rgba(96, 165, 250, 0.34);
    transform: translateY(-2px);
}

.fs-pipe-top {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.5rem;
}

.fs-pipe-num {
    width: 26px;
    height: 26px;
    border-radius: 8px;
    display: grid;
    place-items: center;
    font-family: var(--fs-mono);
    font-size: 0.7rem;
    font-weight: 600;
    color: #7DD3FC;
    background: rgba(37, 99, 235, 0.16);
    border: 1px solid rgba(59, 130, 246, 0.3);
    flex-shrink: 0;
}

.fs-pipe-step h4 {
    margin: 0;
    font-size: 0.84rem;
    font-weight: 650;
    color: #EDF3FD;
}

.fs-pipe-step p {
    margin: 0;
    font-size: 0.76rem;
    line-height: 1.52;
    color: #8FA3BF;
}

.fs-callout {
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
    padding: 0.85rem 0.95rem;
    border-radius: 13px;
    border: 1px solid rgba(59, 130, 246, 0.24);
    background: linear-gradient(180deg, rgba(37, 99, 235, 0.1), rgba(13, 22, 40, 0.6));
    color: #C4D6EE;
    font-size: 0.82rem;
    line-height: 1.58;
    margin: 0.35rem 0 0.7rem 0;
}

.fs-callout .fs-ico {
    font-size: 18px;
    color: #7DD3FC;
    margin-top: 0.1rem;
}

.fs-callout b {
    color: #EDF3FD;
    font-weight: 650;
}

.fs-callout--warn {
    border-color: rgba(251, 191, 36, 0.26);
    background: linear-gradient(180deg, rgba(245, 158, 11, 0.09), rgba(13, 22, 40, 0.6));
}

.fs-callout--warn .fs-ico { color: #FCD34D; }

.fs-empty {
    padding: 2rem 1.4rem;
    border-radius: 18px;
    border: 1px dashed rgba(96, 165, 250, 0.3);
    background: linear-gradient(180deg, rgba(15, 24, 44, 0.55), rgba(9, 15, 29, 0.7));
    text-align: center;
}

.fs-empty-icon {
    width: 54px;
    height: 54px;
    margin: 0 auto 0.8rem auto;
    border-radius: 15px;
    display: grid;
    place-items: center;
    color: #7DD3FC;
    background: rgba(37, 99, 235, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.28);
}

.fs-empty-icon .fs-ico {
    font-size: 27px;
}

.fs-empty h4 {
    margin: 0 0 0.35rem 0;
    font-size: 1rem;
    font-weight: 650;
    color: #E7EEFB;
}

.fs-empty p {
    margin: 0 auto;
    max-width: 46ch;
    font-size: 0.83rem;
    line-height: 1.6;
    color: #93A4C0;
}

.fs-empty-steps {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 0.45rem;
    margin-top: 0.95rem;
}

/* Key/value + metric bars (HTML) */
.fs-kv-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.55rem;
    margin: 0.55rem 0 0.2rem 0;
}

.fs-kv-grid--cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.fs-kv-grid--cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.fs-kv-grid--cols-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.fs-kv-grid--cols-4 .fs-kv { padding: 0.6rem 0.6rem; }
.fs-kv-grid--cols-4 .fs-kv span { font-size: 0.55rem; letter-spacing: 0.06em; }
.fs-kv-grid--cols-4 .fs-kv b { font-size: 0.8rem; }

.fs-kv {
    padding: 0.65rem 0.72rem;
    border-radius: 12px;
    background: rgba(8, 14, 27, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.11);
}

.fs-kv span {
    display: block;
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #7387A6;
    margin-bottom: 0.22rem;
}

.fs-kv b {
    font-size: 0.85rem;
    font-weight: 600;
    color: #E7EEFB;
    font-variant-numeric: tabular-nums;
    line-height: 1.3;
    word-break: break-word;
}

.fs-kv b.fs-mono {
    font-family: var(--fs-mono);
    font-size: 0.8rem;
    color: #BFDBFE;
}

.fs-metric-bars {
    display: flex;
    flex-direction: column;
    gap: 0.55rem;
    margin-top: 0.45rem;
}

.fs-metric-row {
    display: grid;
    grid-template-columns: 92px minmax(0, 1fr) 62px;
    align-items: center;
    gap: 0.65rem;
}

.fs-metric-row .fs-metric-name {
    font-size: 0.76rem;
    color: #A9B8D0;
    font-weight: 500;
}

.fs-metric-row .fs-metric-track {
    height: 6px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.13);
    overflow: hidden;
}

.fs-metric-row .fs-metric-fill {
    display: block;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2563EB, #38BDF8);
}

.fs-metric-row .fs-metric-fill--violet { background: linear-gradient(90deg, #7C3AED, #A78BFA); }
.fs-metric-row .fs-metric-fill--green { background: linear-gradient(90deg, #059669, #34D399); }
.fs-metric-row .fs-metric-fill--amber { background: linear-gradient(90deg, #D97706, #FBBF24); }
.fs-metric-row .fs-metric-fill--rose { background: linear-gradient(90deg, #E11D48, #FB7185); }

.fs-metric-row .fs-metric-val {
    font-size: 0.8rem;
    font-weight: 650;
    color: #EDF3FD;
    text-align: right;
    font-variant-numeric: tabular-nums;
}

/* ==========================================================================
   Custom HTML tables (overview activity, comparisons)
   ========================================================================== */
.fs-table-wrap {
    width: 100%;
    overflow-x: auto;
    margin-top: 0.35rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.11);
    background: rgba(7, 12, 23, 0.35);
}

.fs-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    min-width: 620px;
}

.fs-table thead th {
    padding: 0.62rem 0.75rem;
    text-align: left;
    font-size: 0.63rem;
    font-weight: 650;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #7E92B0;
    background: rgba(13, 22, 40, 0.75);
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    white-space: nowrap;
}

.fs-table tbody td {
    padding: 0.64rem 0.75rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.07);
    color: #C4D3E8;
    vertical-align: middle;
    white-space: nowrap;
}

.fs-table tbody tr:last-child td {
    border-bottom: none;
}

.fs-table tbody tr {
    transition: background 0.15s ease;
}

.fs-table tbody tr:hover {
    background: rgba(96, 165, 250, 0.06);
}

.fs-table .fs-right {
    text-align: right;
    font-variant-numeric: tabular-nums;
}

.fs-table .fs-mono {
    font-family: var(--fs-mono);
    font-size: 0.77rem;
    color: #BFDBFE;
}

.fs-table .fs-strong {
    color: #EDF3FD;
    font-weight: 600;
}

/* Compact candidate comparison table (Model Performance) */
.fs-cand-wrap {
    margin-top: 0.2rem;
}

.fs-candidate-table {
    min-width: 558px;
    font-size: 0.755rem;
}

.fs-candidate-table thead th {
    padding: 0.5rem 0.5rem;
    font-size: 0.57rem;
    letter-spacing: 0.075em;
}

.fs-candidate-table tbody td {
    padding: 0.47rem 0.5rem;
}

.fs-candidate-table .fs-cand-model {
    white-space: normal;
    min-width: 148px;
    color: #E7EEFB;
    font-weight: 560;
    line-height: 1.25;
}

.fs-candidate-table .fs-cand-model em {
    display: block;
    margin-top: 0.12rem;
    font-style: normal;
    font-size: 0.62rem;
    font-weight: 500;
    letter-spacing: 0.02em;
    color: #7E92B0;
}

.fs-candidate-table .fs-cand-pick,
.fs-cost-table .fs-cand-pick {
    display: inline-block;
    margin-left: 0.35rem;
    padding: 0.06rem 0.36rem 0.04rem;
    border-radius: 999px;
    font-size: 0.5rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    vertical-align: 1px;
    color: #7DD3FC;
    background: rgba(14, 165, 233, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.32);
}

.fs-candidate-table .fs-cand-best {
    color: #7DD3FC;
    font-weight: 650;
}

.fs-candidate-table tbody tr.fs-cand-row--selected {
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.2), rgba(14, 165, 233, 0.04));
    box-shadow: inset 3px 0 0 #38BDF8;
}

.fs-candidate-table tbody tr.fs-cand-row--selected:hover {
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.28), rgba(14, 165, 233, 0.08));
}

.fs-candidate-table tbody tr.fs-cand-row--selected td {
    color: #F1F6FE;
}

.fs-candidate-table tbody tr.fs-cand-row--selected td.fs-cand-best {
    color: #7DD3FC;
}

/* Compact cost-scenario table */
.fs-cost-table {
    min-width: 500px;
    font-size: 0.775rem;
}

.fs-cost-table thead th {
    padding: 0.52rem 0.55rem;
    font-size: 0.58rem;
    letter-spacing: 0.075em;
}

.fs-cost-table tbody td {
    padding: 0.495rem 0.55rem;
}

.fs-cost-table .fs-scenario-cell {
    white-space: nowrap;
    color: #E7EEFB;
    font-weight: 600;
}

.fs-cost-table .fs-cand-best {
    color: #7DD3FC;
    font-weight: 650;
}

.fs-cost-table tbody tr.fs-cand-row--selected {
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.2), rgba(14, 165, 233, 0.04));
    box-shadow: inset 3px 0 0 #38BDF8;
}

.fs-cost-table tbody tr.fs-cand-row--selected:hover {
    background: linear-gradient(90deg, rgba(37, 99, 235, 0.28), rgba(14, 165, 233, 0.08));
}

.fs-cost-table tbody tr.fs-cand-row--selected td {
    color: #F1F6FE;
}

.fs-cost-table tbody tr.fs-cand-row--selected td.fs-cand-best {
    color: #7DD3FC;
}

.fs-prob-cell {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    justify-content: flex-end;
    min-width: 108px;
}

.fs-prob-cell .fs-prob-track {
    width: 54px;
    height: 4px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.14);
    overflow: hidden;
}

.fs-prob-cell .fs-prob-track span {
    display: block;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #38BDF8, #FB7185);
}

/* Comparison rows (leakage demo / robustness) */
.fs-compare-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 0.75rem;
    margin-top: 0.4rem;
}

.fs-compare {
    padding: 0.9rem 0.95rem;
    border-radius: 14px;
    border: 1px solid var(--fs-border);
    background: rgba(8, 14, 27, 0.55);
}

.fs-compare--bad {
    border-color: rgba(251, 113, 133, 0.3);
    background: linear-gradient(180deg, rgba(64, 12, 27, 0.4), rgba(8, 14, 27, 0.6));
}

.fs-compare--good {
    border-color: rgba(52, 211, 153, 0.3);
    background: linear-gradient(180deg, rgba(6, 44, 35, 0.4), rgba(8, 14, 27, 0.6));
}

.fs-compare-kicker {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.66rem;
    font-weight: 650;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #8FA3BF;
    margin-bottom: 0.45rem;
}

.fs-compare--bad .fs-compare-kicker { color: #FDA4AF; }
.fs-compare--good .fs-compare-kicker { color: #6EE7B7; }

.fs-compare h4 {
    margin: 0 0 0.45rem 0;
    font-size: 0.88rem;
    font-weight: 650;
    color: #EDF3FD;
}

.fs-compare-big {
    font-size: 1.55rem;
    font-weight: 780;
    letter-spacing: -0.035em;
    color: #F4F7FD;
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}

.fs-compare-big small {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #8FA3BF;
    margin-left: 0.3rem;
}

.fs-compare ul {
    margin: 0.5rem 0 0 0;
    padding-left: 1rem;
    font-size: 0.77rem;
    line-height: 1.55;
    color: #A9B8D0;
}

/* ==========================================================================
   Native Streamlit widget restyling
   ========================================================================== */
/* Inputs */
[data-baseweb="input"],
[data-baseweb="base-input"] {
    background-color: #0A1322 !important;
    border-color: rgba(148, 163, 184, 0.18) !important;
    border-radius: 10px !important;
}

[data-baseweb="input"]:focus-within,
[data-baseweb="base-input"]:focus-within {
    border-color: rgba(56, 189, 248, 0.65) !important;
    box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.11) !important;
}

[data-baseweb="input"] input {
    color: #E7EEFB !important;
    -webkit-text-fill-color: #E7EEFB !important;
    font-size: 0.86rem;
}

[data-testid="stNumberInput"] button {
    background-color: rgba(148, 163, 184, 0.07) !important;
    border-color: rgba(148, 163, 184, 0.14) !important;
    color: #B6C2D9 !important;
}

[data-testid="stNumberInput"] button:hover {
    background-color: rgba(56, 189, 248, 0.14) !important;
    color: #E7EEFB !important;
}

/* Buttons */
.stButton button,
.stDownloadButton button,
[data-testid="stFormSubmitButton"] button,
button[kind="secondary"],
button[kind="primary"],
button[kind="secondaryFormSubmit"],
button[kind="primaryFormSubmit"] {
    border-radius: 10px !important;
    border: 1px solid rgba(148, 163, 184, 0.2) !important;
    background: rgba(148, 163, 184, 0.06) !important;
    color: #E7EEFB !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    min-height: 2.5rem;
    transition: transform 0.16s ease, border-color 0.16s ease, background 0.16s ease, box-shadow 0.16s ease !important;
}

.stButton button:hover,
.stDownloadButton button:hover,
[data-testid="stFormSubmitButton"] button:hover {
    border-color: rgba(56, 189, 248, 0.5) !important;
    background: rgba(56, 189, 248, 0.1) !important;
    color: #FFFFFF !important;
    transform: translateY(-1px);
}

button[kind="primary"],
button[kind="primaryFormSubmit"],
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"] {
    background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 100%) !important;
    border: 1px solid rgba(125, 211, 252, 0.4) !important;
    color: #FFFFFF !important;
    box-shadow: 0 12px 26px -14px rgba(37, 99, 235, 0.9) !important;
}

button[kind="primary"]:hover,
button[kind="primaryFormSubmit"]:hover,
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background: linear-gradient(135deg, #3B82F6 0%, #22D3EE 100%) !important;
    border-color: rgba(186, 230, 253, 0.65) !important;
    box-shadow: 0 16px 32px -14px rgba(37, 99, 235, 1) !important;
    transform: translateY(-1px);
}

.stDownloadButton button {
    border-color: rgba(56, 189, 248, 0.4) !important;
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.2), rgba(14, 165, 233, 0.12)) !important;
    color: #E0F2FE !important;
}

/* Focus rings */
button:focus-visible,
[role="radio"]:focus-visible,
input:focus-visible {
    outline: 2px solid #38BDF8 !important;
    outline-offset: 2px !important;
}

/* Tabs (Streamlit 1.68 react-aria markup) */
[data-testid="stTabs"] [role="tablist"] {
    gap: 0.25rem;
    background: rgba(11, 18, 33, 0.6);
    border: 1px solid var(--fs-border);
    border-radius: 12px;
    padding: 0.28rem;
    width: fit-content;
    max-width: 100%;
    flex-wrap: wrap;
    height: auto;
    border-bottom: none !important;
}

[data-testid="stTabs"] [data-testid="stTab"] {
    display: flex;
    align-items: center;
    height: 2.05rem;
    padding: 0 0.85rem;
    border-radius: 9px;
    color: #93A4C0;
    font-size: 0.82rem;
    font-weight: 550;
    background: transparent;
    cursor: pointer;
    transition: background 0.16s ease, color 0.16s ease;
}

[data-testid="stTabs"] [data-testid="stTab"] p {
    font-size: 0.82rem;
    font-weight: 550;
    color: inherit;
    margin: 0;
}

[data-testid="stTabs"] [data-testid="stTab"]:hover {
    color: #E7EEFB;
    background: rgba(148, 163, 184, 0.08);
}

[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.3), rgba(14, 165, 233, 0.14));
    color: #F4F7FD;
    box-shadow: inset 0 0 0 1px rgba(96, 165, 250, 0.28);
}

[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p {
    color: #F4F7FD;
    font-weight: 600;
}

[data-testid="stTabs"] .react-aria-SelectionIndicator {
    display: none !important;
}

[data-testid="stTabs"] [role="tabpanel"] {
    padding-top: 0.85rem;
}

@media (max-width: 760px) {
    [data-testid="stTabs"] [role="tablist"] {
        width: 100%;
        flex-wrap: nowrap;
        overflow-x: auto;
        justify-content: flex-start;
    }
    [data-testid="stTabs"] [data-testid="stTab"] {
        flex-shrink: 0;
    }
}

/* Expanders */
[data-testid="stExpander"] {
    border: 1px solid var(--fs-border) !important;
    border-radius: 13px !important;
    background: rgba(11, 18, 33, 0.62) !important;
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    padding: 0.72rem 0.95rem !important;
    font-size: 0.84rem;
    font-weight: 550;
    color: #C9D6EA;
    transition: background 0.15s ease;
}

[data-testid="stExpander"] summary:hover {
    background: rgba(148, 163, 184, 0.06);
    color: #EDF3FD;
}

[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
    padding: 0.25rem 0.95rem 0.9rem 0.95rem;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(180deg, rgba(37, 99, 235, 0.08) 0%, rgba(10, 17, 32, 0.55) 100%) !important;
    border: 1.5px dashed rgba(96, 165, 250, 0.42) !important;
    border-radius: 16px !important;
    padding: 2rem 1.25rem !important;
    transition: border-color 0.2s ease, background 0.2s ease, box-shadow 0.2s ease;
    min-height: 168px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.75rem;
    text-align: center;
}

[data-testid="stFileUploaderDropzone"]::before {
    content: "Drag & drop your transactions CSV here";
    font-family: var(--fs-font);
    font-size: 0.92rem;
    font-weight: 580;
    letter-spacing: -0.01em;
    color: #DCE7F7;
    margin-bottom: 0.05rem;
}

[data-testid="stFileUploaderDropzone"][aria-disabled="true"]::before {
    content: "Demo batch loaded — uploads are paused while it is active";
    color: #8FA3BF;
    font-weight: 500;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(56, 189, 248, 0.8) !important;
    background: linear-gradient(180deg, rgba(37, 99, 235, 0.13) 0%, rgba(10, 17, 32, 0.65) 100%) !important;
    box-shadow: 0 0 0 4px rgba(56, 189, 248, 0.07);
}

[data-testid="stFileUploaderDropzoneInstructions"] {
    color: #A9B8D0;
}

[data-testid="stFileUploaderDropzoneInstructions"] span {
    font-size: 0.86rem !important;
    font-weight: 550;
    color: #D5E1F3 !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] small {
    font-size: 0.74rem !important;
    color: #7E92B0 !important;
}

[data-testid="stFileUploaderDropzone"] button {
    border-radius: 10px !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    background: rgba(148, 163, 184, 0.08) !important;
    color: #E7EEFB !important;
    font-weight: 550;
    font-size: 0.8rem !important;
}

[data-testid="stFileUploaderDropzone"] button:hover {
    border-color: rgba(56, 189, 248, 0.55) !important;
    background: rgba(56, 189, 248, 0.14) !important;
}

[data-testid="stFileUploaderFile"] {
    background: rgba(13, 22, 40, 0.7);
    border: 1px solid var(--fs-border);
    border-radius: 11px;
    padding: 0.5rem 0.65rem;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    font-size: 0.84rem;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid rgba(148, 163, 184, 0.1);
}

/* Progress */
[data-testid="stProgress"] > div > div {
    background: rgba(148, 163, 184, 0.14) !important;
    border-radius: 999px;
    height: 6px;
}

[data-testid="stProgress"] > div > div > div {
    background: linear-gradient(90deg, #2563EB, #38BDF8, #A78BFA) !important;
    border-radius: 999px;
}

/* Segmented control (quick fill presets) */
.st-key-single_preset [role="radiogroup"] {
    display: flex;
    gap: 0.3rem;
    background: rgba(11, 18, 33, 0.62);
    border-radius: 12px;
    padding: 0.28rem;
    border: 1px solid var(--fs-border);
    width: 100%;
    flex-wrap: wrap;
}

.st-key-single_preset [role="radiogroup"] button[data-variant="segmented_control"] {
    flex: 1 1 auto;
    min-height: 2.15rem;
    justify-content: center;
    border: 1px solid transparent !important;
    border-radius: 9px !important;
    background: transparent !important;
    color: #93A4C0 !important;
    box-shadow: none !important;
    transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease !important;
}

.st-key-single_preset [role="radiogroup"] button[data-variant="segmented_control"] p {
    font-size: 0.8rem !important;
    font-weight: 550 !important;
    color: inherit !important;
    margin: 0 !important;
    white-space: nowrap;
}

.st-key-single_preset [role="radiogroup"] button[data-variant="segmented_control"]:hover {
    background: rgba(148, 163, 184, 0.08) !important;
    color: #E7EEFB !important;
    transform: none !important;
}

.st-key-single_preset [role="radiogroup"] button[data-variant="segmented_control"][aria-checked="true"] {
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.34), rgba(14, 165, 233, 0.18)) !important;
    border-color: rgba(96, 165, 250, 0.38) !important;
    color: #F4F7FD !important;
    box-shadow: 0 8px 18px -14px rgba(37, 99, 235, 0.9) !important;
}

.st-key-single_preset [role="radiogroup"] button[data-variant="segmented_control"][aria-checked="true"] p {
    color: #F4F7FD !important;
    font-weight: 650 !important;
}

/* JSON viewer */
[data-testid="stJson"] {
    background: rgba(8, 14, 27, 0.65);
    border-radius: 11px;
    border: 1px solid rgba(148, 163, 184, 0.1);
    padding: 0.5rem;
}

/* Divider */
[data-testid="stDivider"] {
    border-color: rgba(148, 163, 184, 0.1) !important;
}

/* Form spacing */
[data-testid="stForm"] {
    border: none !important;
    padding: 0 !important;
}

/* Images */
[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.14);
}

/* Hide backwards-compatibility navigation container */
.st-key-compat_nav {
    display: none !important;
}

/* Scrollbars */
::-webkit-scrollbar {
    width: 10px;
    height: 10px;
}

::-webkit-scrollbar-track {
    background: transparent;
}

::-webkit-scrollbar-thumb {
    background: rgba(148, 163, 184, 0.2);
    border-radius: 999px;
    border: 2px solid transparent;
    background-clip: content-box;
}

::-webkit-scrollbar-thumb:hover {
    background: rgba(148, 163, 184, 0.34);
    background-clip: content-box;
    border: 2px solid transparent;
}

/* ==========================================================================
   Responsive
   ========================================================================== */
@media (max-width: 1180px) {
    .fs-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .fs-kpi-grid--five { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .fs-kpi-grid--three { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}

@media (max-width: 960px) {
    .fs-hero { grid-template-columns: 1fr; padding: 1.4rem 1.3rem; }
    .fs-hero-side { flex-direction: row; justify-content: flex-start; gap: 1.2rem; }
    .fs-hero-stats { width: auto; flex-direction: column; }
    .fs-hero-stat { max-width: none; text-align: left; padding: 0.45rem 0.65rem; }
    .fs-hide-md { display: none !important; }
    .fs-kv-grid--cols-3,
    .fs-kv-grid--cols-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .fs-card-grid--three { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"], .block-container {
        padding-left: 0.85rem;
        padding-right: 0.85rem;
        padding-top: 0.35rem;
    }
    .fs-kpi-grid,
    .fs-kpi-grid--three,
    .fs-kpi-grid--five { grid-template-columns: 1fr; }
    .fs-hero { padding: 1.2rem 1.05rem; border-radius: 16px; }
    .fs-hero-side { flex-direction: column; align-items: flex-start; }
    .fs-hero-stats { flex-direction: row; width: 100%; }
    .fs-topbar { padding: 0.55rem 0.7rem; }
    .fs-hide-sm { display: none !important; }
    .fs-mini-grid { grid-template-columns: 1fr; }
    .fs-kv-grid--cols-2,
    .fs-kv-grid--cols-3,
    .fs-kv-grid--cols-4 { grid-template-columns: 1fr; }
    .fs-card-grid--three { grid-template-columns: 1fr; }
    .fs-metric-row { grid-template-columns: 80px minmax(0, 1fr) 54px; }
    .fs-panel-head { flex-direction: column; gap: 0.35rem; }
}
</style>
"""


def inject_css() -> None:
    """Inject the global stylesheet once per rerun."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
