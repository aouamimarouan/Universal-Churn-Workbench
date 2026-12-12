"""Thin Streamlit entry point for the Universal Churn Workbench."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui.api_client import list_domains
from app.ui.components import (
    METRIC_TOOLTIPS,
    open_delete_domain_dialog,
    render_compact_header,
    render_offline_banner,
)
from app.ui.pages.batch_triage import render_batch_triage_page
from app.ui.pages.governance import render_governance_page
from app.ui.pages.simulator import render_simulator_page
from app.ui.pages.train_domain import render_train_domain_page
from app.ui.state import (
    NAV_PAGES,
    compute_active_economics,
    init_base_state,
    reset_economics_to_training,
    sync_domain_context,
)
from app.ui.styles import inject_styles
from src.universal import DEFAULT_DOMAIN_ID

st.set_page_config(
    page_title="Retention Workbench",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()

# Fetch registered domains strictly from the FastAPI backend (zero fake/hardcoded fallback metrics)
domains_res = list_domains()
if not domains_res.ok:
    render_compact_header(domain_cfg=None, api_online=False, econ=None)
    render_offline_banner(domains_res.error)
    if st.button("Retry Connection", type="primary"):
        st.rerun()
    st.stop()

all_domains: list[dict[str, Any]] = domains_res.data.get("domains", [])
default_domain_id: str = domains_res.data.get("default_domain", DEFAULT_DOMAIN_ID)
domain_map: dict[str, dict[str, Any]] = {d["domain_id"]: d for d in all_domains}
domain_ids = list(domain_map.keys())

if not domain_ids:
    render_compact_header(domain_cfg=None, api_online=True, econ=None)
    st.warning("No domains are registered on the API server.")
    st.stop()

init_base_state(domain_ids=domain_ids, default_domain_id=default_domain_id)

# ---------------------------------------------------------------------------
# Sidebar: Navigation, Domain Selector & Collapsible Scorecard / Economics
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="rw-eyebrow rw-eyebrow-first">Navigation</div>', unsafe_allow_html=True)
    selected_page = st.radio(
        "Workspace Page",
        options=NAV_PAGES,
        key="nav_page",
        label_visibility="collapsed",
    )

    st.markdown('<div class="rw-eyebrow">Active Domain</div>', unsafe_allow_html=True)
    selected_domain_id = st.selectbox(
        "Domain",
        options=domain_ids,
        format_func=lambda did: domain_map[did].get("display_name", did),
        key="active_domain_id",
        label_visibility="collapsed",
    )
    active_cfg = domain_map[selected_domain_id]
    sync_domain_context(active_cfg)

    is_builtin = bool(active_cfg.get("is_builtin", False)) or selected_domain_id == DEFAULT_DOMAIN_ID
    if st.button(
        "Delete domain...",
        disabled=is_builtin,
        help="Retail Banking is built-in and cannot be deleted." if is_builtin else "Delete this custom domain.",
        width="stretch",
    ):
        open_delete_domain_dialog(selected_domain_id, active_cfg.get("display_name", selected_domain_id))

    metrics = active_cfg.get("test_metrics", {})
    with st.expander("Model Scorecard", expanded=False):
        sc1, sc2 = st.columns(2)
        sc1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}" if "roc_auc" in metrics else "—", help=METRIC_TOOLTIPS["roc_auc"])
        sc2.metric("PR-AUC", f"{metrics['pr_auc']:.3f}" if "pr_auc" in metrics else "—", help=METRIC_TOOLTIPS["pr_auc"])
        sc3, sc4 = st.columns(2)
        sc3.metric("Brier", f"{metrics['brier_score']:.3f}" if "brier_score" in metrics else "—", help=METRIC_TOOLTIPS["brier"])
        sc4.metric(
            "Cutoff",
            f"{float(active_cfg.get('optimal_threshold', 0.5))*100:.0f}%",
            help=METRIC_TOOLTIPS["cutoff"],
        )
        st.caption(f"Calibration: **{str(active_cfg.get('calibration_method', '—')).title()}**")

    with st.expander("Unit Economics", expanded=False):
        st.number_input("Outreach Cost ($)", min_value=0.0, max_value=5000.0, step=5.0, key="econ_cost")
        st.number_input("Retained Account Value ($)", min_value=1.0, max_value=50000.0, step=25.0, key="econ_value")
        st.slider("Expected Save Rate (%)", min_value=5, max_value=95, key="econ_save_rate")

        econ = compute_active_economics(active_cfg)
        st.caption(
            f"Training cutoff (fixed): **{econ['training_cutoff']*100:.0f}%**  \n"
            f"Live break-even cutoff: **{econ['breakeven_cutoff']*100:.0f}%**"
        )
        if econ["is_overridden"]:
            st.button(
                "Reset to training defaults",
                on_click=reset_economics_to_training,
                args=(active_cfg,),
                width="stretch",
            )

econ = compute_active_economics(active_cfg)

# ---------------------------------------------------------------------------
# Compact Header, One-Shot Confirmation Banner & Page Router
# ---------------------------------------------------------------------------
render_compact_header(domain_cfg=active_cfg, api_online=True, econ=econ)

if "activation_banner" in st.session_state:
    st.success(st.session_state.pop("activation_banner"))

if selected_page == "Simulator":
    render_simulator_page(active_cfg, econ)
elif selected_page == "Batch Triage":
    render_batch_triage_page(active_cfg, econ)
elif selected_page == "Train New Domain":
    render_train_domain_page()
elif selected_page == "Model Governance":
    render_governance_page(active_cfg, all_domains)
