"""Model Governance Page: API-sourced metrics, leakage audit trail, calibration & global SHAP."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from app.ui.components import METRIC_TOOLTIPS, format_feature_label


def render_governance_page(domain_cfg: dict[str, Any], all_domains: list[dict[str, Any]]) -> None:
    """Render Model Governance page using strictly API-sourced domain metadata."""
    display_name = domain_cfg.get("display_name", domain_cfg["domain_id"])
    metrics = domain_cfg.get("test_metrics", {})
    cal_method = str(domain_cfg.get("calibration_method", "—")).title()
    cutoff = float(domain_cfg.get("optimal_threshold", 0.50))
    label_map = domain_cfg.get("feature_labels", {})

    with st.container(border=True):
        st.markdown(f'<div class="rw-eyebrow rw-eyebrow-first">Holdout Performance &middot; {display_name}</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4, gap="medium")
        m1.metric("Test ROC-AUC", f"{metrics['roc_auc']:.4f}" if "roc_auc" in metrics else "—", help=METRIC_TOOLTIPS["roc_auc"])
        m2.metric("Test PR-AUC", f"{metrics['pr_auc']:.4f}" if "pr_auc" in metrics else "—", help=METRIC_TOOLTIPS["pr_auc"])
        m3.metric("Test Brier Score", f"{metrics['brier_score']:.4f}" if "brier_score" in metrics else "—", help=METRIC_TOOLTIPS["brier"])
        m4.metric("Training Cutoff (Fixed)", f"{cutoff*100:.0f}%", help=METRIC_TOOLTIPS["cutoff"])

        cal_note = f"**Calibration Method:** {cal_method}"
        if "brier_raw_val" in metrics:
            cal_note += f" (Validation raw Brier `{metrics['brier_raw_val']:.4f}` → calibrated holdout `{metrics.get('brier_score', 0.0):.4f}`)"
        if "net_profit_optimal" in metrics and "net_profit_default_050" in metrics:
            cal_note += (
                f" · **Holdout Net Profit:** `${metrics['net_profit_optimal']:,.0f}` at `{cutoff*100:.0f}%` cutoff "
                f"vs. `${metrics['net_profit_default_050']:,.0f}` at `50%` cutoff"
            )
        st.caption(cal_note)

    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown('<div class="rw-eyebrow rw-eyebrow-first">Global Feature Importance (SHAP)</div>', unsafe_allow_html=True)
            drivers = domain_cfg.get("global_shap_drivers", [])
            if drivers:
                df_drv = pd.DataFrame(
                    [
                        {
                            "Feature": d.get("label") or format_feature_label(d["feature"], label_map),
                            "Mean |SHAP|": float(d["mean_abs_shap"]),
                        }
                        for d in drivers[:10]
                    ]
                )
                chart = (
                    alt.Chart(df_drv)
                    .mark_bar(color="#0F2942", cornerRadiusEnd=4, height=22)
                    .encode(
                        x=alt.X("Mean |SHAP|:Q", title="Mean |SHAP| Impact", axis=alt.Axis(gridColor="#F1F5F9")),
                        y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                        tooltip=["Feature", "Mean |SHAP|"],
                    )
                    .properties(height=275)
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(chart, width="stretch")
            else:
                st.info("No global SHAP summary is stored for this domain.")

    with col_right:
        with st.container(border=True):
            st.markdown('<div class="rw-eyebrow rw-eyebrow-first">Leakage & Hygiene Audit Trail</div>', unsafe_allow_html=True)
            audit = domain_cfg.get("audit_summary", {})
            leaks = audit.get("leakage_warnings", [])
            ids = audit.get("id_warnings", [])
            dropped = audit.get("dropped_columns", [])

            if leaks:
                st.markdown(
                    '<div class="rw-callout rw-callout-borderline"><strong>Blocked Leakage Columns:</strong><br>'
                    + "<br>".join(f"&bull; {w}" for w in leaks)
                    + "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.caption("No post-event target leakage columns were flagged during training.")

            if ids:
                st.markdown(
                    '<div class="rw-callout rw-callout-info"><strong>Excluded Identifiers:</strong><br>'
                    + "<br>".join(f"&bull; {w}" for w in ids)
                    + "</div>",
                    unsafe_allow_html=True,
                )

            active_labels = [format_feature_label(s["name"], label_map) for s in domain_cfg.get("input_schema", [])]
            st.markdown(f"**Active Predictors ({len(active_labels)}):** " + ", ".join(active_labels))
            if dropped:
                st.caption(f"Total excluded columns ({len(dropped)}): " + ", ".join(format_feature_label(c) for c in dropped))

    with st.container(border=True):
        st.markdown('<div class="rw-eyebrow rw-eyebrow-first">Registered Domains Comparison</div>', unsafe_allow_html=True)
        rows = []
        for d in all_domains:
            dm = d.get("test_metrics", {})
            db = d.get("business_assumptions", {})
            rows.append(
                {
                    "Domain": d.get("display_name"),
                    "Source": "Built-in" if d.get("is_builtin") else "Custom Trained",
                    "Features": len(d.get("input_schema", [])),
                    "Calibration": str(d.get("calibration_method", "—")).title(),
                    "Training Cutoff": f"{float(d.get('optimal_threshold', 0.5))*100:.0f}%",
                    "ROC-AUC": dm.get("roc_auc"),
                    "PR-AUC": dm.get("pr_auc"),
                    "Brier": dm.get("brier_score"),
                    "Outreach Cost": f"${float(db.get('retention_cost', 0)):,.2f}",
                    "Retained Value": f"${float(db.get('saved_customer_value', 0)):,.0f}",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
