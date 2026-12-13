"""Simulator Page: Dynamic single-account risk scoring & SHAP attribution."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.ui.api_client import predict_single
from app.ui.components import (
    METRIC_TOOLTIPS,
    render_cutoff_bar,
    render_risk_pill_html,
    render_shap_drivers,
)
from app.ui.state import classify_display_risk
from src.universal import DEFAULT_DOMAIN_ID

BANK_PRESETS: dict[str, dict[str, Any]] = {
    "Low Risk": {
        "geography": "France",
        "gender": "Male",
        "age": 34,
        "tenure": 6,
        "num_of_products": 2,
        "is_active_member": 1,
        "has_cr_card": 1,
        "credit_score": 725,
        "balance": 0.0,
        "estimated_salary": 94000.0,
    },
    "Watchlist": {
        "geography": "Germany",
        "gender": "Female",
        "age": 44,
        "tenure": 5,
        "num_of_products": 1,
        "is_active_member": 1,
        "has_cr_card": 1,
        "credit_score": 635,
        "balance": 109500.0,
        "estimated_salary": 88500.0,
    },
    "High Risk": {
        "geography": "Germany",
        "gender": "Female",
        "age": 51,
        "tenure": 4,
        "num_of_products": 3,
        "is_active_member": 0,
        "has_cr_card": 1,
        "credit_score": 584,
        "balance": 142850.0,
        "estimated_salary": 108400.0,
    },
}

ACCOUNT_HINTS = ("geography", "country", "market", "gender", "age", "tenure", "months", "plan", "tier", "region")
FINANCIAL_HINTS = ("balance", "salary", "credit", "fee", "price", "mrr", "arr", "revenue", "spend", "charge", "payment", "amount")


def _classify_input_group(spec: dict[str, Any]) -> str:
    """Group any domain's input features into Account, Behavior, or Financial."""
    name = spec["name"].lower()
    if any(h in name for h in FINANCIAL_HINTS):
        return "Financial"
    if any(h in name for h in ACCOUNT_HINTS) or spec["kind"] == "categorical":
        return "Account"
    return "Behavior"


def _build_presets(domain_cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build 3 short-labeled presets (never truncated) for any domain."""
    if domain_cfg.get("domain_id") == DEFAULT_DOMAIN_ID:
        return BANK_PRESETS

    schema = domain_cfg.get("input_schema", [])
    baseline: dict[str, Any] = {}
    low_risk: dict[str, Any] = {}
    at_risk: dict[str, Any] = {}

    risk_up = ("inactive", "days_since", "last_login", "days_", "failure", "skip", "late", "ticket", "delay")
    risk_down = ("minute", "stream", "watch", "playlist", "tenure", "months", "active", "download", "usage", "profile")

    for spec in schema:
        name = spec["name"]
        kind = spec["kind"]
        default = spec.get("default")
        baseline[name] = default

        if kind == "numeric":
            lo = float(spec.get("min", 0.0))
            hi = float(spec.get("max", 100.0))
            med = float(default if default is not None else (lo + hi) / 2.0)
            is_int = spec.get("dtype") == "int"

            if any(t in name for t in risk_up):
                lv = lo + 0.08 * (med - lo)
                hv = med + 0.65 * (hi - med)
            elif any(t in name for t in risk_down):
                lv = med + 0.55 * (hi - med)
                hv = lo + 0.12 * (med - lo)
            else:
                lv, hv = med, med

            low_risk[name] = int(round(lv)) if is_int else round(lv, 2)
            at_risk[name] = int(round(hv)) if is_int else round(hv, 2)
        elif kind == "binary":
            opts = spec.get("options", [0, 1])
            pos = opts[-1] if len(opts) > 1 else default
            neg = opts[0] if opts else default
            if any(t in name for t in risk_down):
                low_risk[name], at_risk[name] = pos, neg
            elif any(t in name for t in risk_up):
                low_risk[name], at_risk[name] = neg, pos
            else:
                low_risk[name], at_risk[name] = default, default
        else:
            opts = spec.get("options", [])
            low_risk[name] = default
            at_risk[name] = opts[0] if opts else default

    return {
        "Low Risk": low_risk,
        "Baseline": baseline,
        "At Risk": at_risk,
    }


def _to_bool(val: Any, options: list[Any]) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val) >= 0.5
    txt = str(val).strip().lower()
    if txt in {"1", "true", "yes", "y"}:
        return True
    return len(options) == 2 and str(val) == str(options[1])


def _from_bool(flag: bool, options: list[Any]) -> Any:
    if len(options) == 2:
        first_str = str(options[0]).strip().lower()
        if first_str in {"0", "false", "no", "n"}:
            return options[1] if flag else options[0]
        return options[0] if flag else options[1]
    return int(flag)


def _render_field_widget(spec: dict[str, Any], widget_key: str, container: Any) -> Any:
    kind = spec["kind"]
    label = spec["label"]
    if kind == "categorical":
        opts = [str(o) for o in spec.get("options", [])]
        return container.selectbox(label, options=opts, key=widget_key)
    if kind == "binary":
        flag = container.toggle(label, key=widget_key)
        return _from_bool(flag, spec.get("options", [0, 1]))

    is_int = spec.get("dtype") == "int"
    lo = int(spec.get("min", 0)) if is_int else float(spec.get("min", 0.0))
    hi = int(spec.get("max", 100)) if is_int else float(spec.get("max", 100.0))
    step = int(spec.get("step", 1)) if is_int else float(spec.get("step", 1.0))

    if is_int and (hi - lo) <= 120:
        val = container.slider(label, min_value=lo, max_value=hi, step=step, key=widget_key)
        return int(val)
    val = container.number_input(label, min_value=lo, max_value=hi, step=step, key=widget_key)
    return int(val) if is_int else float(val)


def render_simulator_page(domain_cfg: dict[str, Any], econ: dict[str, Any]) -> None:
    """Render the Account Simulator page (grouped inputs left, decision card right)."""
    domain_id = domain_cfg["domain_id"]
    input_schema: list[dict[str, Any]] = domain_cfg.get("input_schema", [])
    presets = _build_presets(domain_cfg)

    if not input_schema:
        st.info("This domain does not expose any input features to simulate.")
        return

    # Initialize dynamic widget state cleanly before rendering widgets
    default_vals = list(presets.values())[1] if len(presets) >= 2 else {s["name"]: s.get("default") for s in input_schema}
    for sp in input_schema:
        fn = sp["name"]
        wk = f"sim_{domain_id}_{fn}"
        if wk not in st.session_state:
            rv = default_vals.get(fn, sp.get("default"))
            if sp["kind"] == "binary":
                st.session_state[wk] = _to_bool(rv, sp.get("options", [0, 1]))
            elif sp["kind"] == "numeric":
                st.session_state[wk] = int(round(float(rv))) if sp.get("dtype") == "int" else float(rv)
            else:
                opts = [str(o) for o in sp.get("options", [])]
                st.session_state[wk] = str(rv) if str(rv) in opts else (opts[0] if opts else "")

    def _apply_preset_cb(preset_vals: dict[str, Any]) -> None:
        for sp in input_schema:
            fn = sp["name"]
            wk = f"sim_{domain_id}_{fn}"
            rv = preset_vals.get(fn, sp.get("default"))
            if sp["kind"] == "binary":
                st.session_state[wk] = _to_bool(rv, sp.get("options", [0, 1]))
            elif sp["kind"] == "numeric":
                st.session_state[wk] = int(round(float(rv))) if sp.get("dtype") == "int" else float(rv)
            else:
                st.session_state[wk] = str(rv)
        st.session_state["sim_auto_run"] = True

    col_left, col_right = st.columns([1.05, 1.0], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown('<div class="rw-eyebrow rw-eyebrow-first">Presets</div>', unsafe_allow_html=True)
            p_cols = st.columns(len(presets), gap="small")
            for idx, (p_name, p_vals) in enumerate(presets.items()):
                p_cols[idx].button(
                    p_name,
                    key=f"sim_preset_{domain_id}_{idx}",
                    on_click=_apply_preset_cb,
                    args=(p_vals,),
                    width="stretch",
                )

            grouped: dict[str, list[dict[str, Any]]] = {"Account": [], "Behavior": [], "Financial": []}
            for sp in input_schema:
                grouped[_classify_input_group(sp)].append(sp)

            payload: dict[str, Any] = {}
            for group_name in ("Account", "Behavior", "Financial"):
                specs = grouped[group_name]
                if not specs:
                    continue
                st.markdown(f'<div class="rw-eyebrow">{group_name}</div>', unsafe_allow_html=True)
                grid_cols = st.columns(2, gap="medium")
                for i, sp in enumerate(specs):
                    wk = f"sim_{domain_id}_{sp['name']}"
                    payload[sp["name"]] = _render_field_widget(sp, wk, grid_cols[i % 2])

            st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
            submitted = st.button("Evaluate Account Risk", type="primary", width="stretch")

    should_run = submitted or st.session_state.get("sim_auto_run", False)
    if should_run:
        with st.spinner("Scoring account..."):
            api_res = predict_single(domain_id, payload)
        st.session_state["sim_auto_run"] = False
        if api_res.ok:
            st.session_state["sim_last_result"] = api_res.data
            st.session_state["sim_last_payload"] = dict(payload)
            st.session_state.pop("sim_last_error", None)
        else:
            st.session_state["sim_last_error"] = api_res.error

    with col_right:
        with st.container(border=True):
            if st.session_state.get("sim_last_error"):
                st.error(st.session_state["sim_last_error"])

            res = st.session_state.get("sim_last_result")
            if res is None or res.get("domain_id") != domain_id:
                st.markdown('<div class="rw-eyebrow rw-eyebrow-first">Assessment Output</div>', unsafe_allow_html=True)
                st.info("Adjust the account profile on the left and click **Evaluate Account Risk**.")
                return

            prob = float(res["churn_probability"])
            prob_pct = prob * 100.0
            eff_cutoff = econ["effective_cutoff"]
            cut_pct = eff_cutoff * 100.0
            delta_pts = prob_pct - cut_pct
            delta_word = "above" if delta_pts >= 0 else "below"

            risk_label, risk_cls, _ = classify_display_risk(prob, eff_cutoff)
            pill_html = render_risk_pill_html(prob, eff_cutoff)

            st.markdown(
                f"""
                <div class="rw-eyebrow rw-eyebrow-first">Risk Decision</div>
                <div class="rw-decision-head">
                    <div>
                        <div class="rw-prob">{prob_pct:.1f}%</div>
                        <div class="rw-prob-sub">
                            Calibrated churn risk ({abs(delta_pts):.1f} pts {delta_word} {cut_pct:.0f}% cutoff)
                        </div>
                    </div>
                    {pill_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            render_cutoff_bar(prob, eff_cutoff, econ["is_overridden"])

            if risk_label == "Contact":
                action_msg = (
                    f"<strong>Recommended Action — Contact:</strong> Enrol account in retention outreach. "
                    f"Risk meets or exceeds the <strong>{cut_pct:.0f}%</strong> cutoff."
                )
            elif risk_label == "Borderline":
                action_msg = (
                    f"<strong>Recommended Action — Borderline Monitor:</strong> Risk is within 3 percentage points "
                    f"below the <strong>{cut_pct:.0f}%</strong> cutoff. Watch closely or target if extra budget is available."
                )
            else:
                action_msg = (
                    f"<strong>Recommended Action — Low Risk:</strong> No paid outreach needed. "
                    f"Risk is comfortably below the <strong>{cut_pct:.0f}%</strong> cutoff."
                )
            st.markdown(f'<div class="rw-callout rw-callout-{risk_cls}">{action_msg}</div>', unsafe_allow_html=True)

            exp_saved = prob * econ["save_rate"] * econ["saved_value"]
            exp_profit = exp_saved - econ["retention_cost"]
            profit_color = "#065F46" if exp_profit >= 0 else "#64748B"
            profit_str = f"+${exp_profit:,.2f}" if exp_profit >= 0 else f"-${abs(exp_profit):,.2f}"

            st.markdown(
                f"""
                <div class="rw-kpi-row">
                    <div class="rw-kpi">
                        <div class="rw-kpi-label">Expected Saved</div>
                        <div class="rw-kpi-value">${exp_saved:,.2f}</div>
                    </div>
                    <div class="rw-kpi">
                        <div class="rw-kpi-label">Outreach Cost</div>
                        <div class="rw-kpi-value">${econ['retention_cost']:,.2f}</div>
                    </div>
                    <div class="rw-kpi">
                        <div class="rw-kpi-label">Expected Profit</div>
                        <div class="rw-kpi-value" style="color:{profit_color};">{profit_str}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if econ["is_overridden"]:
                st.caption(
                    f"Using live economics cutoff (**{cut_pct:.0f}%**) so recommendation and expected profit agree. "
                    f"Fixed training cutoff from model: **{econ['training_cutoff']*100:.0f}%**.",
                    help=METRIC_TOOLTIPS["cutoff"],
                )

            st.markdown('<div class="rw-eyebrow">Top 3 SHAP Risk Drivers</div>', unsafe_allow_html=True)
            render_shap_drivers(res.get("top_drivers", []), domain_cfg.get("feature_labels"))
