"""Reusable UI components: compact header, risk badges, cutoff bar, SHAP bars, and dialogs."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.ui.api_client import API_URL, delete_domain
from app.ui.state import classify_display_risk
from src.universal import DEFAULT_DOMAIN_ID, humanize_column

METRIC_TOOLTIPS: dict[str, str] = {
    "roc_auc": "ROC-AUC (0.50 to 1.00): Probability the model ranks a churning customer above a retained customer. Higher is better.",
    "pr_auc": "PR-AUC (0.00 to 1.00): Precision-Recall area focused strictly on catching churners in imbalanced data. Higher is better.",
    "brier": "Brier Score (0.00 to 1.00): Accuracy of predicted probabilities against actual outcomes. Lower is better.",
    "cutoff": "Decision Cutoff: Risk percentage at or above which retention outreach is recommended based on campaign unit economics.",
}


def format_feature_label(name: str, label_map: dict[str, str] | None = None) -> str:
    """Return a readable feature label with no raw snake_case."""
    if label_map and name in label_map and label_map[name]:
        return label_map[name]
    return humanize_column(name)


def render_compact_header(
    domain_cfg: dict[str, Any] | None,
    api_online: bool,
    econ: dict[str, Any] | None,
) -> None:
    """Render a compact single-row top header (~52px) so content stays above the fold."""
    domain_name = domain_cfg.get("display_name", "No Domain") if domain_cfg else "Unavailable"

    if api_online:
        api_pill = (
            '<span class="rw-pill rw-pill-online">'
            '<span class="rw-dot" style="background:#10B981;"></span>API Online</span>'
        )
    else:
        api_pill = (
            '<span class="rw-pill rw-pill-offline">'
            '<span class="rw-dot" style="background:#EF4444;"></span>API Offline</span>'
        )

    cutoff_pill = ""
    if econ is not None:
        eff_pct = econ["effective_cutoff"] * 100.0
        tag = "Live Economics Cutoff" if econ["is_overridden"] else "Training Cutoff (Fixed)"
        cutoff_pill = f'<span class="rw-pill rw-pill-neutral rw-tabular">{tag}: {eff_pct:.0f}%</span>'

    st.markdown(
        f"""
        <div class="rw-header">
            <div class="rw-header-left">
                <h1 class="rw-header-title">Retention Workbench</h1>
                <span class="rw-header-domain">{domain_name}</span>
            </div>
            <div class="rw-header-right">
                {cutoff_pill}
                {api_pill}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_offline_banner(error_message: str | None = None) -> None:
    """Show a clear, plain-language offline message (never a raw traceback)."""
    detail = f"\n\n**Details:** {error_message}" if error_message else ""
    st.error(
        f"**API server is offline** (`{API_URL}`). Metrics and predictions require the FastAPI backend.{detail}\n\n"
        "Start the server in a terminal and click **Rerun**:\n"
        "```powershell\n.\\.venv\\Scripts\\python.exe -m uvicorn app.api:app --reload\n```"
    )


def render_risk_pill_html(prob: float, cutoff: float) -> str:
    label, cls_suffix, _ = classify_display_risk(prob, cutoff)
    return f'<span class="rw-pill rw-pill-{cls_suffix}">{label.upper()}</span>'


def render_cutoff_bar(prob: float, cutoff: float, is_overridden: bool) -> None:
    """Render horizontal probability bar with a crisp vertical marker at the active cutoff."""
    prob_pct = min(max(prob * 100.0, 0.0), 100.0)
    cut_pct = min(max(cutoff * 100.0, 2.0), 96.0)
    _, _, fill_color = classify_display_risk(prob, cutoff)
    marker_txt = f"Live Cutoff ({cut_pct:.0f}%)" if is_overridden else f"Cutoff ({cut_pct:.0f}%)"

    st.markdown(
        f"""
        <div class="rw-gauge-wrap">
            <div class="rw-gauge-track">
                <div class="rw-gauge-fill" style="width:{max(prob_pct, 1.5):.1f}%; background:{fill_color};"></div>
            </div>
            <div class="rw-gauge-marker" style="left:{cut_pct:.1f}%;"></div>
            <div class="rw-gauge-label" style="left:{min(max(cut_pct, 8.0), 90.0):.1f}%;">{marker_txt}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_shap_drivers(drivers: list[dict[str, Any]], label_map: dict[str, str] | None = None) -> None:
    """Render clean directional horizontal attribution bars for the top 3 SHAP drivers."""
    if not drivers:
        st.caption("No per-account attribution drivers were returned by the API.")
        return

    max_abs = max((abs(float(d["impact"])) for d in drivers), default=1.0) or 1.0
    parts: list[str] = []
    for d in drivers:
        impact = float(d["impact"])
        width_pct = min(max((abs(impact) / max_abs) * 100.0, 8.0), 100.0)
        is_up = d.get("direction") == "increases_risk"
        bar_col = "#DC2626" if is_up else "#0D9488"
        val_cls = "rw-driver-up" if is_up else "rw-driver-down"
        direction_txt = "Increases risk" if is_up else "Reduces risk"
        readable = d.get("label") or format_feature_label(d["feature"], label_map)
        parts.append(
            f"""
            <div class="rw-driver">
                <div class="rw-driver-head">
                    <span class="rw-driver-name">{readable}</span>
                    <span class="{val_cls}">{direction_txt} ({impact:+.2f})</span>
                </div>
                <div class="rw-driver-track">
                    <div class="rw-driver-bar" style="width:{width_pct:.1f}%; background:{bar_col};"></div>
                </div>
            </div>
            """
        )
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_training_stepper(current_step: int) -> None:
    """Render the linear 5-step progress header for Train New Domain."""
    steps = [
        (1, "Upload"),
        (2, "Leakage Audit"),
        (3, "Configure"),
        (4, "Train"),
        (5, "Results"),
    ]
    blocks: list[str] = []
    for num, name in steps:
        if num < current_step:
            cls = "rw-step rw-step-done"
            badge = "&#10003;"
        elif num == current_step:
            cls = "rw-step rw-step-active"
            badge = str(num)
        else:
            cls = "rw-step"
            badge = str(num)
        blocks.append(f'<div class="{cls}"><span class="rw-step-badge">{badge}</span><span>{name}</span></div>')

    st.markdown(f'<div class="rw-stepper">{"".join(blocks)}</div>', unsafe_allow_html=True)


@st.dialog("Delete Custom Domain")
def open_delete_domain_dialog(domain_id: str, display_name: str) -> None:
    """Modal confirmation dialog before deleting a user-trained domain."""
    st.write(
        f"Are you sure you want to permanently delete **{display_name}** (`{domain_id}`)?\n\n"
        "This removes its saved model artifacts and configuration from the server. "
        "Retail Banking and other domains will not be affected."
    )
    c1, c2 = st.columns(2, gap="small")
    if c1.button("Cancel", width="stretch"):
        st.rerun()
    if c2.button("Confirm Delete", type="primary", width="stretch"):
        res = delete_domain(domain_id)
        if res.ok:
            st.session_state["active_domain_id"] = DEFAULT_DOMAIN_ID
            st.session_state["_synced_domain_id"] = None
            st.session_state["activation_banner"] = f"Deleted custom domain '{display_name}'."
            st.rerun()
        else:
            st.error(res.error or "Could not delete domain.")
