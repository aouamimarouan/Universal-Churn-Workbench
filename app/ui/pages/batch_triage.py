"""Batch Triage Page: Upload CSV, summary cards, filterable risk table, and CSV export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.ui.api_client import predict_batch
from app.ui.components import format_feature_label
from app.ui.state import classify_display_risk
from src.features import to_snake_case
from src.universal import PROJECT_ROOT

BANK_SAMPLE_BATCH = PROJECT_ROOT / "data" / "samples" / "sample_customers_batch.csv"
SPOTIFY_SAMPLE_BATCH = PROJECT_ROOT / "data" / "samples" / "spotify_batch_test.csv"


def _matching_sample_csv(domain_cfg: dict[str, Any]) -> tuple[Path | None, str]:
    sample_rel = domain_cfg.get("sample_batch_csv")
    if sample_rel:
        p = PROJECT_ROOT / str(sample_rel)
        if p.exists():
            return p, "Load Banking Sample (25)"

    required = {s["name"] for s in domain_cfg.get("input_schema", [])}
    if SPOTIFY_SAMPLE_BATCH.exists():
        cols = {to_snake_case(c) for c in pd.read_csv(SPOTIFY_SAMPLE_BATCH, nrows=1).columns}
        if required and required.issubset(cols):
            return SPOTIFY_SAMPLE_BATCH, "Load Spotify Sample (25)"

    if BANK_SAMPLE_BATCH.exists():
        cols = {to_snake_case(c) for c in pd.read_csv(BANK_SAMPLE_BATCH, nrows=1).columns}
        if required and required.issubset(cols):
            return BANK_SAMPLE_BATCH, "Load Banking Sample (25)"

    return None, ""


def render_batch_triage_page(domain_cfg: dict[str, Any], econ: dict[str, Any]) -> None:
    """Render Portfolio Batch Triage page."""
    domain_id = domain_cfg["domain_id"]
    display_name = domain_cfg.get("display_name", domain_id)
    input_schema = domain_cfg.get("input_schema", [])
    required_cols = [s["name"] for s in input_schema]
    label_map = domain_cfg.get("feature_labels", {})

    sample_path, sample_label = _matching_sample_csv(domain_cfg)

    with st.container(border=True):
        c1, c2 = st.columns([2.4, 1.0], gap="small")
        with c1:
            uploaded = st.file_uploader(
                f"Upload {display_name} CSV for batch scoring",
                type=["csv"],
                key=f"batch_upload_{domain_id}",
            )
        with c2:
            st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
            use_sample = st.button(
                sample_label or "No Sample File",
                disabled=(sample_path is None),
                width="stretch",
                key=f"batch_sample_{domain_id}",
            )

        if uploaded is not None:
            try:
                st.session_state["batch_raw_df"] = pd.read_csv(uploaded)
                st.session_state["batch_source_name"] = uploaded.name
                st.session_state.pop("batch_error", None)
            except Exception as exc:
                st.session_state["batch_error"] = f"Could not read CSV file: {exc}"
        elif use_sample and sample_path is not None:
            st.session_state["batch_raw_df"] = pd.read_csv(sample_path)
            st.session_state["batch_source_name"] = sample_path.name
            st.session_state.pop("batch_error", None)

        if st.session_state.get("batch_error"):
            st.error(st.session_state["batch_error"])

        raw_df: pd.DataFrame | None = st.session_state.get("batch_raw_df")
        if raw_df is not None:
            df_norm = raw_df.rename(columns=to_snake_case).copy()
            missing = [c for c in required_cols if c not in df_norm.columns]

            r_left, r_right = st.columns([2.2, 1.0])
            r_left.caption(
                f"Loaded **{st.session_state.get('batch_source_name', 'CSV')}** "
                f"({len(raw_df):,} accounts) for **{display_name}**."
            )
            if missing:
                readable_missing = [format_feature_label(c, label_map) for c in missing]
                st.error(f"CSV is missing required columns: {', '.join(readable_missing)}")
            else:
                if r_right.button("Score Accounts", type="primary", width="stretch"):
                    records = df_norm[required_cols].to_dict(orient="records")
                    with st.spinner(f"Scoring {len(records):,} accounts..."):
                        api_res = predict_batch(domain_id, records)
                    if api_res.ok:
                        preds = api_res.data["predictions"]
                        scored = raw_df.copy()
                        scored["_churn_prob"] = [float(p["churn_probability"]) for p in preds]
                        scored["Primary Driver"] = [
                            (p["top_drivers"][0].get("label") or format_feature_label(p["top_drivers"][0]["feature"], label_map))
                            if p["top_drivers"]
                            else "—"
                            for p in preds
                        ]
                        st.session_state["batch_scored_df"] = scored
                        st.session_state.pop("batch_error", None)
                    else:
                        st.error(api_res.error or "Batch scoring failed.")

    scored_base: pd.DataFrame | None = st.session_state.get("batch_scored_df")
    if scored_base is None:
        st.info(
            "Upload a CSV file or load the sample cohort above, then click **Score Accounts** "
            "to rank customers by churn risk and expected retention profit."
        )
        return

    # Recompute display risk states & expected profit dynamically from active economics
    eff_cutoff = econ["effective_cutoff"]
    scored_view = scored_base.copy()
    scored_view["Churn Risk (%)"] = (scored_view["_churn_prob"] * 100.0).round(1)
    scored_view["Status"] = [classify_display_risk(p, eff_cutoff)[0] for p in scored_view["_churn_prob"]]
    scored_view["Expected Profit ($)"] = (
        scored_view["_churn_prob"] * econ["save_rate"] * econ["saved_value"] - econ["retention_cost"]
    ).round(2)
    scored_view = scored_view.sort_values("_churn_prob", ascending=False).reset_index(drop=True)

    total_n = len(scored_view)
    contact_mask = scored_view["Status"] == "Contact"
    borderline_n = int((scored_view["Status"] == "Borderline").sum())
    contact_n = int(contact_mask.sum())
    contact_pct = (contact_n / total_n * 100.0) if total_n else 0.0
    total_exp_profit = float(scored_view.loc[contact_mask, "Expected Profit ($)"].sum())
    profit_str = f"+${total_exp_profit:,.0f}" if total_exp_profit >= 0 else f"-${abs(total_exp_profit):,.0f}"

    val_col_name = domain_cfg.get("value_column")
    matched_val_col = (
        next((c for c in scored_view.columns if to_snake_case(c) == val_col_name), None)
        if val_col_name
        else None
    )

    if matched_val_col:
        k1, k2, k3, k4 = st.columns(4, gap="medium")
    else:
        k1, k2, k3 = st.columns(3, gap="medium")
        k4 = None

    k1.markdown(
        f'<div class="rw-summary-card"><div class="rw-summary-label">Accounts Scored</div>'
        f'<div class="rw-summary-num">{total_n:,}</div>'
        f'<div class="rw-summary-sub">{borderline_n:,} borderline (within 3 pts)</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="rw-summary-card rw-summary-risk"><div class="rw-summary-label">Accounts to Contact</div>'
        f'<div class="rw-summary-num">{contact_n:,}</div>'
        f'<div class="rw-summary-sub">{contact_pct:.1f}% at or above {eff_cutoff*100:.0f}% cutoff</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="rw-summary-card rw-summary-profit"><div class="rw-summary-label">Expected Net Profit</div>'
        f'<div class="rw-summary-num" style="color:{"#065F46" if total_exp_profit >= 0 else "#991B1B"};">'
        f'{profit_str}</div>'
        f'<div class="rw-summary-sub">Outreach cost: ${contact_n * econ["retention_cost"]:,.0f}</div></div>',
        unsafe_allow_html=True,
    )
    if k4 is not None and matched_val_col is not None:
        at_risk_val = float(pd.to_numeric(scored_view.loc[contact_mask, matched_val_col], errors="coerce").fillna(0).sum())
        k4.markdown(
            f'<div class="rw-summary-card rw-summary-accent">'
            f'<div class="rw-summary-label">At-Risk {domain_cfg.get("value_label", "Value")}</div>'
            f'<div class="rw-summary-num">${at_risk_val:,.0f}</div>'
            f'<div class="rw-summary-sub">Held by accounts to contact</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        f1, f2, f3 = st.columns([1.4, 1.0, 0.9], gap="medium")
        selected_states = f1.multiselect(
            "Filter by Risk Status",
            options=["Contact", "Borderline", "Low"],
            default=["Contact", "Borderline", "Low"],
        )
        contact_only = f2.toggle("Contact Only", value=False)
        f3.markdown("<div style='height:1.52rem'></div>", unsafe_allow_html=True)

        filtered = scored_view[scored_view["Status"].isin(selected_states)].copy()
        if contact_only:
            filtered = filtered[filtered["Status"] == "Contact"]

        export_df = filtered.drop(columns=["_churn_prob"]).copy()
        f3.download_button(
            "Download Scored CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{domain_id}_scored_accounts.csv",
            mime="text/csv",
            width="stretch",
        )

        # Put ID columns first, then risk columns, then readable context columns
        priority = ["Churn Risk (%)", "Status", "Expected Profit ($)", "Primary Driver"]
        other_cols = [c for c in export_df.columns if c not in priority]
        id_cols = [c for c in other_cols if "id" in c.lower() or "surname" in c.lower() or "name" in c.lower()][:2]
        rest = [c for c in other_cols if c not in id_cols]
        ordered = id_cols + priority + rest

        col_cfg: dict[str, Any] = {
            "Churn Risk (%)": st.column_config.ProgressColumn(
                "Churn Risk",
                format="%.1f%%",
                min_value=0.0,
                max_value=100.0,
            ),
            "Status": st.column_config.TextColumn("Risk Status"),
            "Expected Profit ($)": st.column_config.NumberColumn("Expected Profit", format="$%.2f"),
            "Primary Driver": st.column_config.TextColumn("Top SHAP Driver"),
        }
        if matched_val_col:
            col_cfg[matched_val_col] = st.column_config.NumberColumn(
                format_feature_label(to_snake_case(matched_val_col), label_map),
                format="$%,.2f",
            )

        st.dataframe(
            export_df[ordered],
            column_config=col_cfg,
            hide_index=True,
            width="stretch",
        )
