"""Centralized, minimal CSS for the Churn Workbench SaaS theme.

Avoids auto-generated Streamlit class names; styles only explicit custom `.rw-*`
classes and standard page typography.
"""

from __future__ import annotations

import streamlit as st

WORKBENCH_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.block-container {
    padding-top: 1.1rem;
    padding-bottom: 2.2rem;
    max-width: 1360px;
}

.rw-tabular {
    font-variant-numeric: tabular-nums;
}

/* Compact single-row header (~52px) */
.rw-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.65rem 1.05rem;
    margin-bottom: 1rem;
}
.rw-header-left {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
    flex-wrap: wrap;
}
.rw-header-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: #0F2942;
    letter-spacing: -0.015em;
    margin: 0;
}
.rw-header-domain {
    font-size: 0.80rem;
    font-weight: 600;
    color: #2563EB;
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    padding: 2px 9px;
    border-radius: 999px;
}
.rw-header-right {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}

/* Status & 3-State Risk Pills (always color + text) */
.rw-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    white-space: nowrap;
}
.rw-pill-online     { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
.rw-pill-offline    { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
.rw-pill-neutral    { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }
.rw-pill-low        { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
.rw-pill-borderline { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
.rw-pill-contact    { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }

.rw-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
}

/* Section eyebrows */
.rw-eyebrow {
    font-size: 0.71rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin: 0.8rem 0 0.4rem 0;
}
.rw-eyebrow-first {
    margin-top: 0;
}

/* Simulator Result Hero */
.rw-decision-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.75rem;
    margin-bottom: 0.75rem;
}
.rw-prob {
    font-size: 2.5rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.05;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
}
.rw-prob-sub {
    font-size: 0.79rem;
    color: #64748B;
    margin-top: 3px;
}

/* Cutoff Gauge Bar */
.rw-gauge-wrap {
    position: relative;
    margin: 0.4rem 0 1.45rem 0;
}
.rw-gauge-track {
    width: 100%;
    height: 10px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
}
.rw-gauge-fill {
    height: 100%;
    border-radius: 999px;
}
.rw-gauge-marker {
    position: absolute;
    top: -4px;
    bottom: -4px;
    width: 2px;
    background: #0F2942;
}
.rw-gauge-label {
    position: absolute;
    top: 14px;
    transform: translateX(-50%);
    font-size: 0.70rem;
    font-weight: 600;
    color: #334155;
    white-space: nowrap;
}

/* Action Callout */
.rw-callout {
    padding: 0.72rem 0.9rem;
    border-radius: 6px;
    font-size: 0.84rem;
    line-height: 1.45;
    margin-bottom: 0.9rem;
}
.rw-callout-contact    { background: #FEF2F2; border: 1px solid #FECACA; border-left: 4px solid #DC2626; color: #7F1D1D; }
.rw-callout-borderline { background: #FFFBEB; border: 1px solid #FDE68A; border-left: 4px solid #D97706; color: #78350F; }
.rw-callout-low        { background: #F0FDF4; border: 1px solid #BBF7D0; border-left: 4px solid #059669; color: #064E3B; }
.rw-callout-info       { background: #F8FAFC; border: 1px solid #E2E8F0; border-left: 4px solid #2563EB; color: #1E293B; }

/* KPI Strip */
.rw-kpi-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.6rem;
    margin-bottom: 1rem;
}
.rw-kpi {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 0.6rem 0.75rem;
}
.rw-kpi-label {
    font-size: 0.70rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
}
.rw-kpi-value {
    font-size: 1.12rem;
    font-weight: 700;
    color: #0F172A;
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}

/* Batch Summary Cards */
.rw-summary-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #0F2942;
    border-radius: 8px;
    padding: 0.85rem 1rem;
}
.rw-summary-accent { border-top-color: #2563EB; }
.rw-summary-risk   { border-top-color: #DC2626; }
.rw-summary-profit { border-top-color: #059669; }
.rw-summary-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
}
.rw-summary-num {
    font-size: 1.5rem;
    font-weight: 700;
    color: #0F172A;
    margin-top: 0.2rem;
    font-variant-numeric: tabular-nums;
}
.rw-summary-sub {
    font-size: 0.76rem;
    color: #64748B;
    margin-top: 0.15rem;
}

/* SHAP Driver Rows */
.rw-driver {
    margin-bottom: 0.6rem;
}
.rw-driver-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    margin-bottom: 4px;
}
.rw-driver-name { font-weight: 600; color: #1E293B; }
.rw-driver-up   { font-weight: 600; color: #B91C1C; font-variant-numeric: tabular-nums; }
.rw-driver-down { font-weight: 600; color: #0F766E; font-variant-numeric: tabular-nums; }
.rw-driver-track {
    width: 100%;
    height: 7px;
    background: #F1F5F9;
    border-radius: 4px;
    overflow: hidden;
}
.rw-driver-bar {
    height: 100%;
    border-radius: 4px;
}

/* 5-Step Linear Stepper for Train New Domain */
.rw-stepper {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 0.45rem;
    margin-bottom: 1rem;
}
.rw-step {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 0.5rem 0.65rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748B;
}
.rw-step-active {
    border-color: #2563EB;
    background: #EFF6FF;
    color: #0F2942;
}
.rw-step-done {
    border-color: #A7F3D0;
    background: #ECFDF5;
    color: #065F46;
}
.rw-step-badge {
    width: 20px;
    height: 20px;
    border-radius: 999px;
    background: #E2E8F0;
    color: #334155;
    font-size: 0.70rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.rw-step-active .rw-step-badge { background: #2563EB; color: #FFFFFF; }
.rw-step-done   .rw-step-badge { background: #059669; color: #FFFFFF; }
</style>
"""


def inject_styles() -> None:
    """Inject centralized workbench CSS once per page render."""
    st.markdown(WORKBENCH_CSS, unsafe_allow_html=True)
