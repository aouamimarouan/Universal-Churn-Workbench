"""Centralized Streamlit session_state management, callbacks, and economics helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import streamlit as st

NAV_PAGES = [
    "Simulator",
    "Batch Triage",
    "Train New Domain",
    "Model Governance",
]

# Training workflow keys cleared on "Start over" and "Train another domain"
TRAIN_WORKFLOW_KEYS = [
    "train_file_fingerprint",
    "train_csv_bytes",
    "train_csv_name",
    "train_df_preview",
    "train_target_col",
    "train_inspect_sig",
    "train_inspect_report",
    "train_inspect_error",
    "train_selected_features",
    "train_value_col",
    "train_domain_name",
    "train_domain_desc",
    "train_cost",
    "train_saved_value",
    "train_save_rate",
    "train_result",
    "train_error",
    "train_step",
    "train_in_progress",
]


def init_base_state(domain_ids: list[str], default_domain_id: str) -> None:
    """Initialize top-level navigation, domain selection, and uploader counters."""
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in NAV_PAGES:
        st.session_state["nav_page"] = "Simulator"

    if "train_uploader_nonce" not in st.session_state:
        st.session_state["train_uploader_nonce"] = 0

    if "train_in_progress" not in st.session_state:
        st.session_state["train_in_progress"] = False

    if domain_ids:
        cur = st.session_state.get("active_domain_id")
        if cur not in domain_ids:
            st.session_state["active_domain_id"] = (
                default_domain_id if default_domain_id in domain_ids else domain_ids[0]
            )


def sync_domain_context(domain_cfg: dict[str, Any]) -> None:
    """Reset domain-scoped economics and results whenever the active domain changes."""
    domain_id = domain_cfg["domain_id"]
    if st.session_state.get("_synced_domain_id") == domain_id:
        return

    st.session_state["_synced_domain_id"] = domain_id
    biz = domain_cfg.get("business_assumptions", {})
    st.session_state["econ_cost"] = float(biz.get("retention_cost", 50.0))
    st.session_state["econ_value"] = float(biz.get("saved_customer_value", 500.0))
    st.session_state["econ_save_rate"] = int(round(float(biz.get("save_rate", 0.40)) * 100))

    st.session_state.pop("sim_last_result", None)
    st.session_state.pop("sim_last_payload", None)
    st.session_state.pop("sim_last_error", None)
    st.session_state["sim_auto_run"] = True

    st.session_state.pop("batch_raw_df", None)
    st.session_state.pop("batch_source_name", None)
    st.session_state.pop("batch_scored_df", None)
    st.session_state.pop("batch_error", None)


def reset_economics_to_training(domain_cfg: dict[str, Any]) -> None:
    """on_click callback: restore sidebar unit economics to training-time defaults."""
    biz = domain_cfg.get("business_assumptions", {})
    st.session_state["econ_cost"] = float(biz.get("retention_cost", 50.0))
    st.session_state["econ_value"] = float(biz.get("saved_customer_value", 500.0))
    st.session_state["econ_save_rate"] = int(round(float(biz.get("save_rate", 0.40)) * 100))


def compute_active_economics(domain_cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute consistent cutoff, expected-profit rule, and override status.

    If the user leaves economics at training defaults, the API's fixed training
    cutoff is used. If the user edits Outreach Cost, Retained Account Value, or
    Save Rate, the live break-even cutoff (cost / (save_rate * value)) is used
    for display-only risk classification, recommendation, and profit so all
    three always agree.
    """
    training_cutoff = float(domain_cfg.get("optimal_threshold", 0.50))
    biz = domain_cfg.get("business_assumptions", {})
    def_cost = float(biz.get("retention_cost", 50.0))
    def_val = float(biz.get("saved_customer_value", 500.0))
    def_rate = float(biz.get("save_rate", 0.40))

    cost = float(st.session_state.get("econ_cost", def_cost))
    value = float(st.session_state.get("econ_value", def_val))
    rate = float(st.session_state.get("econ_save_rate", int(round(def_rate * 100)))) / 100.0

    is_overridden = (
        abs(cost - def_cost) > 1e-6
        or abs(value - def_val) > 1e-6
        or abs(rate - def_rate) > 1e-4
    )
    breakeven = min(max(cost / max(rate * value, 1e-6), 0.01), 0.99)
    effective_cutoff = round(breakeven, 4) if is_overridden else training_cutoff

    return {
        "retention_cost": cost,
        "saved_value": value,
        "save_rate": rate,
        "training_cutoff": training_cutoff,
        "breakeven_cutoff": round(breakeven, 4),
        "effective_cutoff": effective_cutoff,
        "is_overridden": is_overridden,
    }


def classify_display_risk(prob: float, cutoff: float) -> tuple[str, str, str]:
    """Display-only 3-state classification (always paired with a text label).

    - Contact (red):      prob >= cutoff
    - Borderline (amber): cutoff - 0.03 <= prob < cutoff (within 3 pts below cutoff)
    - Low (green):        prob < cutoff - 0.03
    """
    if prob >= cutoff:
        return "Contact", "contact", "#DC2626"
    if prob >= max(cutoff - 0.03, 0.0):
        return "Borderline", "borderline", "#D97706"
    return "Low", "low", "#059669"


# ---------------------------------------------------------------------------
# Training Workflow Callbacks (safe before widget render)
# ---------------------------------------------------------------------------

def file_fingerprint(file_name: str, raw_bytes: bytes) -> str:
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    return f"{file_name}:{len(raw_bytes)}:{digest}"


def reset_training_flow() -> None:
    """on_click callback for 'Start over' and 'Train another domain'.

    Clears uploaded file, audit results, target/column selections, domain name,
    training results, and errors, and increments the file uploader nonce so
    Streamlit creates a fresh empty file_uploader widget.
    """
    for key in TRAIN_WORKFLOW_KEYS:
        st.session_state.pop(key, None)

    # Also clear any dynamic widget keys tied to the previous training session
    for k in list(st.session_state.keys()):
        if k.startswith("tw_"):
            st.session_state.pop(k, None)

    st.session_state["train_uploader_nonce"] = int(st.session_state.get("train_uploader_nonce", 0)) + 1
    st.session_state["train_in_progress"] = False
    st.session_state["train_step"] = 1


def discard_previous_file_state() -> None:
    """Clear audit, configuration, and training outputs when a different file is uploaded."""
    for key in [
        "train_target_col",
        "train_inspect_sig",
        "train_inspect_report",
        "train_inspect_error",
        "train_selected_features",
        "train_value_col",
        "train_domain_name",
        "train_domain_desc",
        "train_result",
        "train_error",
    ]:
        st.session_state.pop(key, None)
    for k in list(st.session_state.keys()):
        if k.startswith("tw_"):
            st.session_state.pop(k, None)
    st.session_state["train_step"] = 2


def activate_trained_domain(domain_id: str, display_name: str) -> None:
    """on_click callback for 'Use this model': select domain, open Simulator, show confirmation."""
    st.session_state["active_domain_id"] = domain_id
    st.session_state["_synced_domain_id"] = None  # force fresh economics/result sync
    st.session_state["nav_page"] = "Simulator"
    st.session_state["activation_banner"] = f"Active domain switched to {display_name}."
    st.session_state["sim_auto_run"] = True


def load_sample_training_file(csv_path: Path, suggested_name: str, cost: float, saved_val: float, save_rate: int) -> None:
    """on_click callback: load a built-in historical CSV into Step 1 and advance to Step 2."""
    if not csv_path.exists():
        st.session_state["train_error"] = f"Sample file not found: {csv_path.name}"
        return
    raw_bytes = csv_path.read_bytes()
    fp = file_fingerprint(csv_path.name, raw_bytes)
    discard_previous_file_state()
    st.session_state["train_file_fingerprint"] = fp
    st.session_state["train_csv_bytes"] = raw_bytes
    st.session_state["train_csv_name"] = csv_path.name
    st.session_state["train_domain_name"] = suggested_name
    st.session_state["train_cost"] = cost
    st.session_state["train_saved_value"] = saved_val
    st.session_state["train_save_rate"] = save_rate
    st.session_state["train_step"] = 2
