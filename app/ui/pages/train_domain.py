"""Train New Domain Page: Strict 5-step guided AutoML workflow.

Steps:
1. Upload        -> Upload CSV or load 1,500-row Spotify sample (fingerprint detects file swap)
2. Leakage Audit -> Pick target column, call /domains/inspect, review blocked leakage & IDs
3. Configure     -> Domain name, features, value column, and unit economics
4. Train         -> Pre-flight summary + double-submit protected /domains/train call
5. Results       -> Holdout metrics + Global SHAP chart + 'Use this model' / 'Train another domain'
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from app.ui.api_client import inspect_csv, train_domain
from app.ui.components import METRIC_TOOLTIPS, format_feature_label, render_training_stepper
from app.ui.state import (
    activate_trained_domain,
    discard_previous_file_state,
    file_fingerprint,
    load_sample_training_file,
    reset_training_flow,
)
from src.features import to_snake_case
from src.universal import PROJECT_ROOT

SPOTIFY_HIST_PATH = PROJECT_ROOT / "data" / "samples" / "spotify_churn_historical.csv"


def _set_step(step_num: int) -> None:
    st.session_state["train_step"] = step_num


def _render_step_1_upload() -> None:
    with st.container(border=True):
        st.subheader("Step 1: Upload Historical Dataset")
        st.caption("Upload a labeled CSV with a 2-class churn outcome column (for example: 0/1, Yes/No, or True/False).")

        nonce = int(st.session_state.get("train_uploader_nonce", 0))
        u_col, s_col = st.columns([2.2, 1.0], gap="medium")
        with u_col:
            uploaded = st.file_uploader(
                "Historical Customer CSV",
                type=["csv"],
                key=f"train_csv_uploader_{nonce}",
            )
        with s_col:
            st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
            st.button(
                "Load Spotify Sample (1,500 rows)",
                on_click=load_sample_training_file,
                args=(SPOTIFY_HIST_PATH, "Spotify Streaming", 4.0, 60.0, 35),
                disabled=not SPOTIFY_HIST_PATH.exists(),
                width="stretch",
            )

        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            fp = file_fingerprint(uploaded.name, raw_bytes)
            if st.session_state.get("train_file_fingerprint") != fp:
                # Different file uploaded: immediately discard previous file's audit & results
                discard_previous_file_state()
                st.session_state["train_file_fingerprint"] = fp
                st.session_state["train_csv_bytes"] = raw_bytes
                st.session_state["train_csv_name"] = uploaded.name
                st.session_state["train_domain_name"] = Path(uploaded.name).stem.replace("_", " ").title()
                st.session_state["train_cost"] = 15.0
                st.session_state["train_saved_value"] = 150.0
                st.session_state["train_save_rate"] = 35
                st.session_state["train_step"] = 2
                st.rerun()

        if st.session_state.get("train_csv_bytes"):
            try:
                df_prev = pd.read_csv(io.BytesIO(st.session_state["train_csv_bytes"]))
                st.success(
                    f"Loaded **{st.session_state['train_csv_name']}** "
                    f"({len(df_prev):,} rows × {df_prev.shape[1]} columns)."
                )
                with st.expander("Preview first 5 rows"):
                    st.dataframe(df_prev.head(5), hide_index=True, width="stretch")

                b1, b2 = st.columns([1.0, 1.0], gap="small")
                b1.button("Start over", on_click=reset_training_flow, width="stretch")
                b2.button("Continue to Leakage Audit", type="primary", on_click=_set_step, args=(2,), width="stretch")
            except Exception as exc:
                st.error(f"Could not read the uploaded CSV file: {exc}")
                st.button("Start over", on_click=reset_training_flow)
        else:
            st.info("Select a CSV file above or click **Load Spotify Sample (1,500 rows)** to begin.")


def _render_step_2_audit() -> None:
    raw_bytes: bytes | None = st.session_state.get("train_csv_bytes")
    csv_name: str = st.session_state.get("train_csv_name", "dataset.csv")
    if not raw_bytes:
        _set_step(1)
        st.rerun()
        return

    df_prev = pd.read_csv(io.BytesIO(raw_bytes))
    all_cols = list(df_prev.columns)
    likely = [
        c for c in all_cols
        if to_snake_case(c) in {"cancelled", "canceled", "exited", "churn", "churned", "attrited"}
    ]
    default_target = likely[0] if likely else all_cols[-1]
    if st.session_state.get("tw_target_col") not in all_cols:
        st.session_state["tw_target_col"] = default_target

    with st.container(border=True):
        top_l, top_r = st.columns([3.0, 1.0])
        top_l.subheader("Step 2: Target Selection & Leakage Audit")
        top_r.button("Start over", on_click=reset_training_flow, width="stretch", key="start_over_s2")
        st.caption(f"Dataset: **{csv_name}** ({len(df_prev):,} rows × {df_prev.shape[1]} columns)")

        c1, c2 = st.columns([1.4, 1.0], gap="medium")
        chosen_target = c1.selectbox("Churn Target Column", options=all_cols, key="tw_target_col")
        st.session_state["train_target_col"] = chosen_target
        t_vals = [str(v) for v in pd.unique(df_prev[chosen_target].dropna())][:8]
        c2.caption(f"Distinct values found ({len(t_vals)}): `{', '.join(t_vals)}`")

        sig = f"{st.session_state.get('train_file_fingerprint')}::{chosen_target}"
        if st.session_state.get("train_inspect_sig") != sig:
            with st.spinner("Scanning columns for identifiers and post-event target leakage..."):
                ins_res = inspect_csv(csv_name, raw_bytes, chosen_target)
            st.session_state["train_inspect_sig"] = sig
            if ins_res.ok:
                st.session_state["train_inspect_report"] = ins_res.data
                st.session_state.pop("train_inspect_error", None)
                # Seed Step 3 defaults from fresh audit
                st.session_state["tw_selected_features"] = list(ins_res.data["kept_features"])
                st.session_state["tw_value_col"] = ins_res.data.get("suggested_value_col") or "(None)"
            else:
                st.session_state["train_inspect_report"] = None
                st.session_state["train_inspect_error"] = ins_res.error

        if st.session_state.get("train_inspect_error"):
            st.error(st.session_state["train_inspect_error"])
            return

        report: dict[str, Any] | None = st.session_state.get("train_inspect_report")
        if report is None:
            return

        st.markdown(
            f"""
            <div class="rw-kpi-row">
                <div class="rw-kpi">
                    <div class="rw-kpi-label">Valid Rows</div>
                    <div class="rw-kpi-value">{report['row_count']:,}</div>
                </div>
                <div class="rw-kpi">
                    <div class="rw-kpi-label">Churn Rate ('{report['positive_label']}')</div>
                    <div class="rw-kpi-value">{report['churn_rate']*100:.1f}% ({report['positive_count']:,})</div>
                </div>
                <div class="rw-kpi">
                    <div class="rw-kpi-label">Clean Features Kept</div>
                    <div class="rw-kpi-value">{len(report['kept_features'])} of {report['column_count'] - 1}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if report.get("leakage_warnings"):
            items = "<br>".join(f"&bull; {w}" for w in report["leakage_warnings"])
            st.markdown(
                f'<div class="rw-callout rw-callout-borderline">'
                f'<strong>Post-Event Target Leakage Blocked:</strong> Automatically excluded from training:<br>{items}</div>',
                unsafe_allow_html=True,
            )

        if report.get("id_warnings"):
            items = "<br>".join(f"&bull; {w}" for w in report["id_warnings"])
            st.markdown(
                f'<div class="rw-callout rw-callout-info">'
                f'<strong>Identifiers & High-Cardinality Columns Excluded:</strong><br>{items}</div>',
                unsafe_allow_html=True,
            )

        audit_table = pd.DataFrame(
            [
                {
                    "Column": format_feature_label(c["name"]),
                    "Original Header": c["original_name"],
                    "Type": c["kind"].title(),
                    "Missing %": c["missing_pct"],
                    "Single-Feature AUC": c["single_feature_auc"] if c["single_feature_auc"] is not None else None,
                    "Decision": "Keep" if c["recommended_action"] == "keep" else f"Drop ({c['drop_reason'].replace('_', ' ')})",
                    "Reason": c["note"],
                }
                for c in report["columns"]
            ]
        )
        st.dataframe(audit_table, hide_index=True, width="stretch")

        nav1, nav2 = st.columns([1.0, 1.0], gap="small")
        nav1.button("Back to Upload", on_click=_set_step, args=(1,), width="stretch")
        nav2.button(
            "Continue to Configure",
            type="primary",
            on_click=_set_step,
            args=(3,),
            disabled=len(report["kept_features"]) == 0,
            width="stretch",
        )


def _render_step_3_configure() -> None:
    report: dict[str, Any] | None = st.session_state.get("train_inspect_report")
    if report is None:
        _set_step(2)
        st.rerun()
        return

    eligible = [
        c["name"]
        for c in report["columns"]
        if c["kind"] != "unsupported" and c["drop_reason"] != "suspected_leakage"
    ]
    if "tw_selected_features" not in st.session_state:
        st.session_state["tw_selected_features"] = [c for c in report["kept_features"] if c in eligible]
    if "tw_domain_name" not in st.session_state:
        st.session_state["tw_domain_name"] = st.session_state.get("train_domain_name", "Custom Domain")
    if "tw_domain_desc" not in st.session_state:
        st.session_state["tw_domain_desc"] = "Calibrated customer churn model with ROI threshold optimization"
    if "tw_cost" not in st.session_state:
        st.session_state["tw_cost"] = float(st.session_state.get("train_cost", 15.0))
    if "tw_saved_value" not in st.session_state:
        st.session_state["tw_saved_value"] = float(st.session_state.get("train_saved_value", 150.0))
    if "tw_save_rate" not in st.session_state:
        st.session_state["tw_save_rate"] = int(st.session_state.get("train_save_rate", 35))

    with st.container(border=True):
        top_l, top_r = st.columns([3.0, 1.0])
        top_l.subheader("Step 3: Configure Domain & Economics")
        top_r.button("Start over", on_click=reset_training_flow, width="stretch", key="start_over_s3")

        d1, d2 = st.columns([1.1, 1.7], gap="medium")
        domain_name = d1.text_input("Domain Name", key="tw_domain_name")
        domain_desc = d2.text_input("Short Description", key="tw_domain_desc")

        selected = st.multiselect(
            "Features Included in Training",
            options=eligible,
            format_func=format_feature_label,
            key="tw_selected_features",
        )

        numeric_opts = ["(None)"] + [
            c["name"] for c in report["columns"] if c["name"] in selected and c["kind"] == "numeric"
        ]
        if st.session_state.get("tw_value_col") not in numeric_opts:
            sug = report.get("suggested_value_col")
            st.session_state["tw_value_col"] = sug if sug in numeric_opts else "(None)"

        val_col = st.selectbox(
            "Monetary Value Column (for Batch Triage 'At-Risk Value')",
            options=numeric_opts,
            format_func=lambda x: "(None)" if x == "(None)" else format_feature_label(x),
            key="tw_value_col",
        )

        st.markdown('<div class="rw-eyebrow">Retention Campaign Unit Economics</div>', unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3, gap="medium")
        cost = e1.number_input("Outreach Cost ($)", min_value=0.0, step=1.0, key="tw_cost")
        saved = e2.number_input("Retained Account Value ($)", min_value=1.0, step=10.0, key="tw_saved_value")
        rate = e3.slider("Expected Save Rate (%)", min_value=5, max_value=95, key="tw_save_rate")

        # Persist configured values cleanly for Step 4
        st.session_state["train_domain_name"] = domain_name
        st.session_state["train_domain_desc"] = domain_desc
        st.session_state["train_selected_features"] = list(selected)
        st.session_state["train_value_col"] = "" if val_col == "(None)" else val_col
        st.session_state["train_cost"] = float(cost)
        st.session_state["train_saved_value"] = float(saved)
        st.session_state["train_save_rate"] = int(rate)

        valid_cfg = bool(domain_name.strip()) and len(selected) > 0
        if not valid_cfg:
            st.warning("Provide a Domain Name and select at least one feature to continue.")

        nav1, nav2 = st.columns([1.0, 1.0], gap="small")
        nav1.button("Back to Leakage Audit", on_click=_set_step, args=(2,), width="stretch")
        nav2.button(
            "Continue to Train",
            type="primary",
            on_click=_set_step,
            args=(4,),
            disabled=not valid_cfg,
            width="stretch",
        )


def _render_step_4_train() -> None:
    report: dict[str, Any] | None = st.session_state.get("train_inspect_report")
    raw_bytes: bytes | None = st.session_state.get("train_csv_bytes")
    if report is None or raw_bytes is None:
        _set_step(1)
        st.rerun()
        return

    domain_name = st.session_state.get("train_domain_name", "").strip()
    target_col = st.session_state.get("train_target_col", report["target_col"])
    selected_features = st.session_state.get("train_selected_features", report["kept_features"])
    val_col = st.session_state.get("train_value_col", "")
    cost = float(st.session_state.get("train_cost", 15.0))
    saved_val = float(st.session_state.get("train_saved_value", 150.0))
    save_rate = int(st.session_state.get("train_save_rate", 35))
    desc = st.session_state.get("train_domain_desc", "")

    with st.container(border=True):
        top_l, top_r = st.columns([3.0, 1.0])
        top_l.subheader("Step 4: Review & Train Model")
        top_r.button(
            "Start over",
            on_click=reset_training_flow,
            disabled=bool(st.session_state.get("train_in_progress", False)),
            width="stretch",
            key="start_over_s4",
        )

        st.markdown(
            f"""
            <div class="rw-callout rw-callout-info">
                <strong>Training Summary:</strong><br>
                &bull; <strong>Domain:</strong> {domain_name} (Target: <code>{target_col}</code>, {report['row_count']:,} rows)<br>
                &bull; <strong>Features:</strong> {len(selected_features)} verified features ({len(report['dropped_columns'])} IDs/leaks excluded)<br>
                &bull; <strong>Economics:</strong> ${cost:,.2f} outreach cost &middot; ${saved_val:,.2f} retained value &middot; {save_rate}% save rate<br>
                &bull; <strong>Pipeline:</strong> 70/15/15 Stratified Split &rarr; XGBoost (Balanced) &rarr; Probability Calibration &rarr; ROI Cutoff &rarr; SHAP
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.get("train_error"):
            st.error(st.session_state["train_error"])
            st.caption("Your uploaded file and selections have been preserved. Adjust settings or retry.")

        is_running = bool(st.session_state.get("train_in_progress", False))
        b1, b2 = st.columns([1.0, 1.4], gap="small")
        b1.button("Back to Configure", on_click=_set_step, args=(3,), disabled=is_running, width="stretch")
        run_train = b2.button(
            "Training in progress..." if is_running else "Train & Calibrate Model",
            type="primary",
            disabled=is_running,
            width="stretch",
        )

        if run_train and not st.session_state.get("train_in_progress", False):
            st.session_state["train_in_progress"] = True
            st.session_state.pop("train_error", None)
            try:
                with st.spinner("Training XGBoost, calibrating probabilities, and computing SHAP drivers..."):
                    res = train_domain(
                        file_name=st.session_state["train_csv_name"],
                        file_bytes=raw_bytes,
                        domain_name=domain_name,
                        target_col=target_col,
                        selected_features=selected_features,
                        value_column=val_col,
                        retention_cost=cost,
                        saved_customer_value=saved_val,
                        save_rate=save_rate / 100.0,
                        description=desc,
                    )
                if res.ok:
                    st.session_state["train_result"] = res.data
                    st.session_state["train_step"] = 5
                    st.rerun()
                else:
                    st.session_state["train_error"] = res.error or "Training failed. Check your data and try again."
                    st.rerun()
            finally:
                st.session_state["train_in_progress"] = False


def _render_step_5_results() -> None:
    cfg: dict[str, Any] | None = st.session_state.get("train_result")
    if cfg is None:
        _set_step(1)
        st.rerun()
        return

    tm = cfg.get("test_metrics", {})
    domain_id = cfg["domain_id"]
    display_name = cfg.get("display_name", domain_id)

    with st.container(border=True):
        st.subheader(f"Step 5: Training Complete — {display_name}")
        st.success(
            f"Saved **{display_name}** (`{domain_id}`) to the domain registry. "
            f"Evaluated on **{tm.get('test_rows', 0):,} untouched holdout accounts**."
        )

        m1, m2, m3, m4 = st.columns(4, gap="medium")
        m1.metric("Holdout ROC-AUC", f"{tm.get('roc_auc', 0.0):.3f}", help=METRIC_TOOLTIPS["roc_auc"])
        m2.metric("Holdout PR-AUC", f"{tm.get('pr_auc', 0.0):.3f}", help=METRIC_TOOLTIPS["pr_auc"])
        m3.metric(
            "Calibrated Brier",
            f"{tm.get('brier_score', 0.0):.4f}",
            delta=f"Raw: {tm.get('brier_raw_val', 0.0):.4f}",
            delta_color="off",
            help=METRIC_TOOLTIPS["brier"],
        )
        opt_profit = float(tm.get("net_profit_optimal", 0.0))
        opt_profit_str = f"${opt_profit:,.0f}" if opt_profit >= 0 else f"-${abs(opt_profit):,.0f}"
        m4.metric(
            "Training Cutoff (Fixed)",
            f"{float(cfg.get('optimal_threshold', 0.5))*100:.0f}%",
            delta=f"Holdout profit: {opt_profit_str}",
            delta_color="off",
            help=METRIC_TOOLTIPS["cutoff"],
        )

        g_drivers = cfg.get("global_shap_drivers", [])
        if g_drivers:
            st.markdown('<div class="rw-eyebrow">Top Global Churn Drivers (SHAP)</div>', unsafe_allow_html=True)
            gdf = pd.DataFrame(g_drivers[:8])
            chart = (
                alt.Chart(gdf)
                .mark_bar(color="#0F2942", cornerRadiusEnd=4, height=22)
                .encode(
                    x=alt.X("mean_abs_shap:Q", title="Mean |SHAP| Impact"),
                    y=alt.Y("label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                    tooltip=["label", "mean_abs_shap"],
                )
                .properties(height=220)
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(chart, width="stretch")

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        a1, a2 = st.columns(2, gap="medium")
        a1.button(
            "Use this model",
            type="primary",
            on_click=activate_trained_domain,
            args=(domain_id, display_name),
            width="stretch",
        )
        a2.button(
            "Train another domain",
            on_click=reset_training_flow,
            width="stretch",
        )


def render_train_domain_page() -> None:
    """Render the linear 5-step Train New Domain workflow."""
    step = int(st.session_state.get("train_step", 1))
    if st.session_state.get("train_result") is not None:
        step = 5
    elif step < 1 or step > 5:
        step = 1

    render_training_stepper(step)

    if step == 1:
        _render_step_1_upload()
    elif step == 2:
        _render_step_2_audit()
    elif step == 3:
        _render_step_3_configure()
    elif step == 4:
        _render_step_4_train()
    else:
        _render_step_5_results()
