"""Phase 7: Retail Banking Customer Retention Workbench (Streamlit UI).

Connects to the FastAPI inference service (app/api.py) for single-account
risk assessment and batch portfolio triage.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import altair as alt
import httpx
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import RAW_FEATURE_COLS, to_snake_case

API_URL = os.getenv("CHURN_API_URL", "http://127.0.0.1:8000")
CONFIG_PATH = PROJECT_ROOT / "models" / "threshold_config.json"
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_customers_batch.csv"

FEATURE_LABELS: dict[str, str] = {
    "age": "Customer Age",
    "num_of_products": "Number of Products",
    "is_active_member": "Active Member Status",
    "geography_Germany": "Germany Market",
    "geography_France": "France Market",
    "geography_Spain": "Spain Market",
    "gender_Female": "Gender (Female)",
    "gender_Male": "Gender (Male)",
    "balance": "Account Balance",
    "balance_to_salary": "Balance-to-Salary Ratio",
    "estimated_salary": "Estimated Salary",
    "credit_score": "Credit Score",
    "tenure": "Tenure (Years)",
    "tenure_by_age": "Tenure-to-Age Ratio",
    "products_per_tenure": "Products per Year",
    "has_cr_card": "Credit Card Holder",
    "is_zero_balance": "Zero-Balance Account",
}

PRESETS: dict[str, dict] = {
    "Low-Risk Active": {
        "geography": "France",
        "gender": "Male",
        "age": 34,
        "tenure": 6,
        "num_of_products": 2,
        "is_active_member": True,
        "has_cr_card": True,
        "credit_score": 725,
        "balance": 0.0,
        "estimated_salary": 94000.0,
    },
    "Borderline Watchlist": {
        "geography": "Germany",
        "gender": "Female",
        "age": 44,
        "tenure": 5,
        "num_of_products": 1,
        "is_active_member": True,
        "has_cr_card": True,
        "credit_score": 635,
        "balance": 109500.0,
        "estimated_salary": 88500.0,
    },
    "High-Risk Deposit": {
        "geography": "Germany",
        "gender": "Female",
        "age": 51,
        "tenure": 4,
        "num_of_products": 3,
        "is_active_member": False,
        "has_cr_card": True,
        "credit_score": 584,
        "balance": 142850.0,
        "estimated_salary": 108400.0,
    },
}


def humanize_feature(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").title())


@st.cache_data(ttl=15)
def load_model_config() -> dict:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "optimal_threshold": 0.21,
        "calibration_method": "isotonic",
        "business_assumptions": {
            "retention_cost": 50.0,
            "saved_customer_value": 500.0,
            "save_rate": 0.40,
        },
        "test_metrics": {
            "roc_auc": 0.893,
            "pr_auc": 0.7247,
            "brier_score": 0.0926,
        },
    }


def check_api_health() -> tuple[bool, dict]:
    try:
        resp = httpx.get(f"{API_URL}/health", timeout=2.5)
        resp.raise_for_status()
        return True, resp.json()
    except Exception:
        return False, {}


def apply_preset(preset_name: str) -> None:
    for key, val in PRESETS[preset_name].items():
        st.session_state[f"input_{key}"] = val
    st.session_state["auto_score_trigger"] = True


def init_single_state() -> None:
    defaults = PRESETS["Borderline Watchlist"]
    for key, val in defaults.items():
        state_key = f"input_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = val
    if "auto_score_trigger" not in st.session_state:
        st.session_state["auto_score_trigger"] = True


st.set_page_config(
    page_title="Customer Retention Workbench",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle institutional styling (light canvas, crisp borders, tabular numbers, no chrome noise)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Tighten page spacing and hide default deploy/footer clutter */
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1360px;
    }
    #MainMenu, footer, [data-testid="stToolbarActions"], .stDeployButton {
        display: none !important;
    }

    /* Clean tabular numerals for financial figures */
    .tabular {
        font-variant-numeric: tabular-nums;
    }

    /* Header layout */
    .wb-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid #E2E8F0;
    }
    .wb-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }
    .wb-subtitle {
        font-size: 0.875rem;
        color: #64748B;
        margin: 0.25rem 0 0 0;
    }

    /* Status and Risk Badges */
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .pill-online  { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
    .pill-offline { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
    .pill-low     { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
    .pill-medium  { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
    .pill-high    { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }

    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
    }

    /* Section eyebrows */
    .section-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin: 0.85rem 0 0.45rem 0;
    }
    .section-label:first-child {
        margin-top: 0;
    }

    /* Executive Decision Card */
    .decision-top {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 1rem;
    }
    .prob-big {
        font-size: 2.65rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.05;
        letter-spacing: -0.03em;
        font-variant-numeric: tabular-nums;
    }
    .prob-caption {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 4px;
    }

    /* Risk gauge bar with ROI threshold marker */
    .gauge-wrap {
        position: relative;
        margin: 0.5rem 0 1.45rem 0;
    }
    .gauge-track {
        width: 100%;
        height: 10px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .gauge-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.25s ease;
    }
    .gauge-marker {
        position: absolute;
        top: -4px;
        bottom: -4px;
        width: 2px;
        background: #0F172A;
    }
    .gauge-marker-label {
        position: absolute;
        top: 15px;
        transform: translateX(-50%);
        font-size: 0.70rem;
        font-weight: 600;
        color: #334155;
        white-space: nowrap;
    }

    /* Action Callout Box */
    .action-box {
        padding: 0.75rem 0.9rem;
        border-radius: 6px;
        font-size: 0.85rem;
        line-height: 1.45;
        margin-bottom: 1rem;
    }
    .action-retain {
        background: #FEF2F2;
        border-left: 3px solid #DC2626;
        color: #7F1D1D;
    }
    .action-monitor {
        background: #F8FAFC;
        border-left: 3px solid #059669;
        color: #064E3B;
    }

    /* KPI mini-cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.65rem;
        margin-bottom: 1.15rem;
    }
    .kpi-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 0.65rem 0.75rem;
    }
    .kpi-label {
        font-size: 0.71rem;
        font-weight: 500;
        color: #64748B;
        margin-bottom: 0.2rem;
    }
    .kpi-val {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
    }

    /* SHAP Driver Rows */
    .driver-row {
        margin-bottom: 0.65rem;
    }
    .driver-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        margin-bottom: 4px;
    }
    .driver-name {
        font-weight: 600;
        color: #1E293B;
    }
    .driver-val-up   { color: #B91C1C; font-weight: 600; font-variant-numeric: tabular-nums; }
    .driver-val-down { color: #0F766E; font-weight: 600; font-variant-numeric: tabular-nums; }
    .driver-track {
        width: 100%;
        height: 7px;
        background: #F1F5F9;
        border-radius: 4px;
        overflow: hidden;
    }
    .driver-bar {
        height: 100%;
        border-radius: 4px;
    }

    /* Portfolio KPI cards */
    .batch-kpi {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.9rem 1.05rem;
    }
    .batch-kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
    }
    .batch-kpi-val {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.2rem;
        font-variant-numeric: tabular-nums;
    }
    .batch-kpi-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.15rem;
    }

    /* Tabs refinement */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding-left: 0.25rem !important;
        padding-right: 1.25rem !important;
    }

    /* Sidebar background */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

init_single_state()
config = load_model_config()
api_online, health_data = check_api_health()
cutoff = float(health_data.get("optimal_threshold", config.get("optimal_threshold", 0.21)))

# ---------------------------------------------------------------------------
# Sidebar: Model Governance & Unit Economics
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("#### Model Governance")
    metrics = config.get("test_metrics", {})
    st.markdown(
        f"""
        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px; padding:0.85rem; font-size:0.82rem; line-height:1.65; color:#334155;">
            <div><strong>Classifier:</strong> XGBoost (Balanced)</div>
            <div><strong>Calibration:</strong> {config.get('calibration_method', 'isotonic').title()}</div>
            <div><strong>ROI Cutoff:</strong> <span class="tabular">{cutoff*100:.0f}%</span></div>
            <hr style="border:none; border-top:1px solid #E2E8F0; margin:0.55rem 0;">
            <div style="display:flex; justify-content:space-between;"><span>Test ROC-AUC</span><strong class="tabular">{metrics.get('roc_auc', 0.893):.3f}</strong></div>
            <div style="display:flex; justify-content:space-between;"><span>Test PR-AUC</span><strong class="tabular">{metrics.get('pr_auc', 0.725):.3f}</strong></div>
            <div style="display:flex; justify-content:space-between;"><span>Test Brier Score</span><strong class="tabular">{metrics.get('brier_score', 0.093):.3f}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Retention Economics")
    st.caption("Used to estimate expected campaign benefit per account.")
    biz = config.get("business_assumptions", {})
    retention_cost = st.number_input(
        "Outreach Cost ($)",
        min_value=0.0,
        max_value=1000.0,
        value=float(biz.get("retention_cost", 50.0)),
        step=10.0,
    )
    saved_value = st.number_input(
        "Retained Account Value ($)",
        min_value=50.0,
        max_value=10000.0,
        value=float(biz.get("saved_customer_value", 500.0)),
        step=50.0,
    )
    save_rate = st.slider(
        "Campaign Save Rate (%)",
        min_value=5,
        max_value=95,
        value=int(round(float(biz.get("save_rate", 0.40)) * 100)),
    ) / 100.0

    st.markdown("---")
    st.caption(f"Inference endpoint: `{API_URL}`")

# ---------------------------------------------------------------------------
# Top Workbench Header
# ---------------------------------------------------------------------------
if api_online:
    status_html = (
        f'<span class="pill pill-online">'
        f'<span class="status-dot" style="background:#10B981;"></span>'
        f'API Online &middot; Cutoff {cutoff*100:.0f}%</span>'
    )
else:
    status_html = (
        '<span class="pill pill-offline">'
        '<span class="status-dot" style="background:#EF4444;"></span>'
        'API Offline</span>'
    )

st.markdown(
    f"""
    <div class="wb-header">
        <div>
            <h1 class="wb-title">Customer Retention Workbench</h1>
            <p class="wb-subtitle">Calibrated churn probability scoring, expected-value targeting, and per-account attribution</p>
        </div>
        <div>{status_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not api_online:
    st.warning(
        f"Cannot reach FastAPI at `{API_URL}`. Start the inference server first:\n\n"
        "```powershell\n.\\.venv\\Scripts\\python.exe -m uvicorn app.api:app --reload\n```"
    )

tab_single, tab_batch = st.tabs(["Account Assessment", "Portfolio Batch Scoring"])

# ===========================================================================
# TAB 1: SINGLE ACCOUNT ASSESSMENT
# ===========================================================================
with tab_single:
    col_inputs, col_output = st.columns([1.05, 1.0], gap="large")

    with col_inputs:
        with st.container(border=True):
            st.markdown('<div class="section-label">Sample Profiles</div>', unsafe_allow_html=True)
            p_cols = st.columns(3, gap="small")
            for idx, preset_name in enumerate(PRESETS):
                p_cols[idx].button(
                    preset_name,
                    key=f"preset_{idx}",
                    on_click=apply_preset,
                    args=(preset_name,),
                    width="stretch",
                )

            st.markdown('<div class="section-label">Demographics & Relationship</div>', unsafe_allow_html=True)
            r1c1, r1c2 = st.columns(2)
            geography = r1c1.selectbox("Market", ["France", "Germany", "Spain"], key="input_geography")
            gender = r1c2.selectbox("Gender", ["Female", "Male"], key="input_gender")

            r2c1, r2c2 = st.columns(2)
            age = r2c1.slider("Customer Age", min_value=18, max_value=95, key="input_age")
            tenure = r2c2.slider("Tenure (Years)", min_value=0, max_value=10, key="input_tenure")

            st.markdown('<div class="section-label">Products & Engagement</div>', unsafe_allow_html=True)
            r3c1, r3c2, r3c3 = st.columns(3)
            num_of_products = r3c1.selectbox("Products Held", [1, 2, 3, 4], key="input_num_of_products")
            is_active_member = r3c2.toggle("Active Member", key="input_is_active_member")
            has_cr_card = r3c3.toggle("Credit Card", key="input_has_cr_card")

            st.markdown('<div class="section-label">Financial Profile</div>', unsafe_allow_html=True)
            r4c1, r4c2, r4c3 = st.columns(3)
            balance = r4c1.number_input("Account Balance ($)", min_value=0.0, step=1000.0, key="input_balance")
            estimated_salary = r4c2.number_input("Est. Salary ($)", min_value=0.0, step=1000.0, key="input_estimated_salary")
            credit_score = r4c3.number_input("Credit Score", min_value=300, max_value=900, step=5, key="input_credit_score")

            st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
            submitted = st.button("Run Risk Assessment", type="primary", width="stretch")

    payload = {
        "credit_score": int(credit_score),
        "geography": geography,
        "gender": gender,
        "age": int(age),
        "tenure": int(tenure),
        "balance": float(balance),
        "num_of_products": int(num_of_products),
        "has_cr_card": int(bool(has_cr_card)),
        "is_active_member": int(bool(is_active_member)),
        "estimated_salary": float(estimated_salary),
    }

    should_run = submitted or st.session_state.get("auto_score_trigger", False)
    if should_run and api_online:
        try:
            resp = httpx.post(f"{API_URL}/predict", json=payload, timeout=10.0)
            resp.raise_for_status()
            st.session_state["last_single_result"] = resp.json()
            st.session_state["last_single_payload"] = payload
            st.session_state["auto_score_trigger"] = False
        except Exception as exc:
            st.session_state["last_single_error"] = str(exc)

    with col_output:
        with st.container(border=True):
            result = st.session_state.get("last_single_result")
            scored_payload = st.session_state.get("last_single_payload", payload)

            if result is None:
                st.markdown('<div class="section-label">Risk Decision</div>', unsafe_allow_html=True)
                st.caption("Start the FastAPI service and click Run Risk Assessment to score this account.")
            else:
                prob = float(result["churn_probability"])
                prob_pct = prob * 100.0
                tier = result["risk_tier"]
                will_churn = bool(result["will_churn"])
                thresh_pct = float(result["threshold_used"]) * 100.0

                tier_styles = {
                    "Low": ("pill-low", "#059669", "LOW RISK"),
                    "Medium": ("pill-medium", "#D97706", "MEDIUM RISK"),
                    "High": ("pill-high", "#DC2626", "HIGH RISK"),
                }
                pill_cls, bar_color, tier_label = tier_styles.get(tier, ("pill-medium", "#D97706", tier.upper()))

                st.markdown(
                    f"""
                    <div class="section-label">Risk Assessment Summary</div>
                    <div class="decision-top">
                        <div>
                            <div class="prob-big">{prob_pct:.1f}%</div>
                            <div class="prob-caption">Calibrated 12-month churn probability</div>
                        </div>
                        <span class="pill {pill_cls}">{tier_label}</span>
                    </div>
                    <div class="gauge-wrap">
                        <div class="gauge-track">
                            <div class="gauge-fill" style="width:{min(max(prob_pct, 1.5), 100):.1f}%; background:{bar_color};"></div>
                        </div>
                        <div class="gauge-marker" style="left:{thresh_pct:.1f}%;"></div>
                        <div class="gauge-marker-label" style="left:{thresh_pct:.1f}%;">ROI Cutoff ({thresh_pct:.0f}%)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if will_churn:
                    st.markdown(
                        f'<div class="action-box action-retain">'
                        f'<strong>Recommended Action:</strong> Enrol account in retention outreach. '
                        f'Risk exceeds the <strong>{thresh_pct:.0f}%</strong> expected-value threshold.</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="action-box action-monitor">'
                        f'<strong>Recommended Action:</strong> Standard monitoring only. '
                        f'Risk is below the <strong>{thresh_pct:.0f}%</strong> retention campaign threshold.</div>',
                        unsafe_allow_html=True,
                    )

                expected_saved = prob * save_rate * saved_value
                expected_net = expected_saved - retention_cost
                net_color = "#065F46" if expected_net >= 0 else "#64748B"
                net_sign = "+" if expected_net >= 0 else ""

                st.markdown(
                    f"""
                    <div class="kpi-grid">
                        <div class="kpi-card">
                            <div class="kpi-label">Expected Saved Value</div>
                            <div class="kpi-val">${expected_saved:,.0f}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Outreach Cost</div>
                            <div class="kpi-val">${retention_cost:,.0f}</div>
                        </div>
                        <div class="kpi-card">
                            <div class="kpi-label">Expected Net Benefit</div>
                            <div class="kpi-val" style="color:{net_color};">{net_sign}${expected_net:,.0f}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown('<div class="section-label">Top 3 Attribution Drivers (SHAP)</div>', unsafe_allow_html=True)
                drivers = result.get("top_drivers", [])
                max_abs = max((abs(float(d["impact"])) for d in drivers), default=1.0) or 1.0
                driver_html_parts = []
                for d in drivers:
                    impact = float(d["impact"])
                    width_pct = min(max((abs(impact) / max_abs) * 100.0, 8.0), 100.0)
                    is_up = d["direction"] == "increases_risk"
                    bar_col = "#DC2626" if is_up else "#0D9488"
                    val_cls = "driver-val-up" if is_up else "driver-val-down"
                    effect_txt = "Increases risk" if is_up else "Reduces risk"
                    driver_html_parts.append(
                        f"""
                        <div class="driver-row">
                            <div class="driver-meta">
                                <span class="driver-name">{humanize_feature(d['feature'])}</span>
                                <span class="{val_cls}">{effect_txt} ({impact:+.2f})</span>
                            </div>
                            <div class="driver-track">
                                <div class="driver-bar" style="width:{width_pct:.1f}%; background:{bar_col};"></div>
                            </div>
                        </div>
                        """
                    )
                st.markdown("".join(driver_html_parts), unsafe_allow_html=True)

                # Derived domain ratios summary
                bal_val = float(scored_payload["balance"])
                sal_val = max(float(scored_payload["estimated_salary"]), 1.0)
                ten_val = float(scored_payload["tenure"])
                age_val = max(float(scored_payload["age"]), 18.0)
                prod_val = float(scored_payload["num_of_products"])

                st.markdown(
                    f"""
                    <div class="section-label" style="margin-top:1rem;">Derived Pipeline Features</div>
                    <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:0.5rem; font-size:0.76rem; color:#475569; background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; padding:0.55rem 0.65rem;">
                        <div><div style="color:#94A3B8;">Bal / Salary</div><strong class="tabular">{bal_val / sal_val:.2f}x</strong></div>
                        <div><div style="color:#94A3B8;">Tenure / Age</div><strong class="tabular">{ten_val / age_val:.2f}</strong></div>
                        <div><div style="color:#94A3B8;">Prod / Yr</div><strong class="tabular">{prod_val / (ten_val + 1.0):.2f}</strong></div>
                        <div><div style="color:#94A3B8;">Zero Balance</div><strong>{'Yes' if bal_val == 0 else 'No'}</strong></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ===========================================================================
# TAB 2: PORTFOLIO BATCH SCORING
# ===========================================================================
with tab_batch:
    with st.container(border=True):
        up_col, btn_col = st.columns([2.2, 1.0], gap="medium")
        with up_col:
            uploaded_file = st.file_uploader(
                "Upload customer portfolio CSV (raw Kaggle format or snake_case)",
                type=["csv"],
                label_visibility="visible",
            )
        with btn_col:
            st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
            use_sample = st.button(
                "Load 25-Account Sample",
                width="stretch",
                disabled=not SAMPLE_CSV_PATH.exists(),
            )

        if uploaded_file is not None:
            st.session_state["batch_raw_df"] = pd.read_csv(uploaded_file)
            st.session_state["batch_source_name"] = uploaded_file.name
        elif use_sample and SAMPLE_CSV_PATH.exists():
            st.session_state["batch_raw_df"] = pd.read_csv(SAMPLE_CSV_PATH)
            st.session_state["batch_source_name"] = SAMPLE_CSV_PATH.name

        batch_raw_df: pd.DataFrame | None = st.session_state.get("batch_raw_df")
        if batch_raw_df is not None:
            df_norm = batch_raw_df.rename(columns=to_snake_case).copy()
            missing_cols = [c for c in RAW_FEATURE_COLS if c not in df_norm.columns]

            bar_l, bar_r = st.columns([2.2, 1.0])
            bar_l.caption(
                f"Active dataset: **{st.session_state.get('batch_source_name', 'Uploaded CSV')}** "
                f"({len(batch_raw_df):,} accounts)"
            )
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
            else:
                if bar_r.button("Score Portfolio", type="primary", width="stretch", disabled=not api_online):
                    records = df_norm[RAW_FEATURE_COLS].to_dict(orient="records")
                    try:
                        with st.spinner("Scoring accounts..."):
                            resp = httpx.post(
                                f"{API_URL}/predict-batch",
                                json={"customers": records},
                                timeout=60.0,
                            )
                            resp.raise_for_status()
                            batch_res = resp.json()

                        preds = batch_res["predictions"]
                        scored = batch_raw_df.copy()
                        scored["churn_probability"] = [float(p["churn_probability"]) for p in preds]
                        scored["churn_risk_pct"] = [round(float(p["churn_probability"]) * 100.0, 1) for p in preds]
                        scored["risk_tier"] = [p["risk_tier"] for p in preds]
                        scored["action_flagged"] = [bool(p["will_churn"]) for p in preds]
                        scored["primary_driver"] = [
                            humanize_feature(p["top_drivers"][0]["feature"]) if p["top_drivers"] else "—"
                            for p in preds
                        ]
                        scored = scored.sort_values("churn_probability", ascending=False).reset_index(drop=True)
                        st.session_state["batch_scored_df"] = scored
                    except Exception as exc:
                        st.error(f"Batch scoring failed: {exc}")

    scored_df: pd.DataFrame | None = st.session_state.get("batch_scored_df")
    if scored_df is not None:
        total_n = len(scored_df)
        flagged_mask = scored_df["action_flagged"]
        flagged_n = int(flagged_mask.sum())
        flagged_pct = (flagged_n / total_n * 100.0) if total_n else 0.0

        # Compute deposit balance at risk & projected campaign net profit
        bal_col = next((c for c in scored_df.columns if to_snake_case(c) == "balance"), None)
        balance_at_risk = float(scored_df.loc[flagged_mask, bal_col].sum()) if bal_col else 0.0
        expected_saved_total = float(
            (scored_df.loc[flagged_mask, "churn_probability"] * save_rate * saved_value).sum()
        )
        projected_net = expected_saved_total - (flagged_n * retention_cost)
        net_prefix = "+" if projected_net >= 0 else ""

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        k1.markdown(
            f'<div class="batch-kpi"><div class="batch-kpi-label">Accounts Scored</div>'
            f'<div class="batch-kpi-val">{total_n:,}</div>'
            f'<div class="batch-kpi-sub">Portfolio batch total</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="batch-kpi"><div class="batch-kpi-label">Flagged for Outreach</div>'
            f'<div class="batch-kpi-val">{flagged_n:,}</div>'
            f'<div class="batch-kpi-sub">{flagged_pct:.1f}% at or above {cutoff*100:.0f}% cutoff</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="batch-kpi"><div class="batch-kpi-label">Balance at Risk</div>'
            f'<div class="batch-kpi-val">${balance_at_risk:,.0f}</div>'
            f'<div class="batch-kpi-sub">Deposits held by flagged accounts</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="batch-kpi"><div class="batch-kpi-label">Projected Net ROI</div>'
            f'<div class="batch-kpi-val" style="color:{"#065F46" if projected_net >= 0 else "#991B1B"};">'
            f'{net_prefix}${projected_net:,.0f}</div>'
            f'<div class="batch-kpi-sub">Est. campaign cost: ${flagged_n * retention_cost:,.0f}</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

        # Two clean Altair charts side by side
        ch1, ch2 = st.columns(2, gap="medium")
        with ch1:
            with st.container(border=True):
                st.markdown('<div class="section-label">Risk Tier Breakdown</div>', unsafe_allow_html=True)
                tier_order = ["High", "Medium", "Low"]
                tier_counts = (
                    scored_df["risk_tier"]
                    .value_counts()
                    .reindex(tier_order, fill_value=0)
                    .reset_index()
                )
                tier_counts.columns = ["Risk Tier", "Accounts"]
                tier_chart = (
                    alt.Chart(tier_counts)
                    .mark_bar(cornerRadiusEnd=4, height=28)
                    .encode(
                        x=alt.X("Accounts:Q", title="Accounts", axis=alt.Axis(gridColor="#F1F5F9")),
                        y=alt.Y("Risk Tier:N", sort=tier_order, title=None),
                        color=alt.Color(
                            "Risk Tier:N",
                            scale=alt.Scale(
                                domain=["High", "Medium", "Low"],
                                range=["#DC2626", "#D97706", "#059669"],
                            ),
                            legend=None,
                        ),
                        tooltip=["Risk Tier", "Accounts"],
                    )
                    .properties(height=180)
                    .configure_view(strokeWidth=0)
                )
                st.altair_chart(tier_chart, width="stretch")

        with ch2:
            with st.container(border=True):
                st.markdown('<div class="section-label">Churn Probability Distribution</div>', unsafe_allow_html=True)
                hist = (
                    alt.Chart(scored_df)
                    .mark_bar(color="#0F2942", cornerRadiusTopLeft=3, cornerRadiusTopRight=3, opacity=0.85)
                    .encode(
                        x=alt.X("churn_risk_pct:Q", bin=alt.Bin(step=10, extent=[0, 100]), title="Churn Probability (%)"),
                        y=alt.Y("count():Q", title="Accounts", axis=alt.Axis(gridColor="#F1F5F9")),
                        tooltip=[alt.Tooltip("count():Q", title="Accounts")],
                    )
                )
                cutoff_rule = (
                    alt.Chart(pd.DataFrame({"cutoff": [cutoff * 100.0]}))
                    .mark_rule(color="#DC2626", strokeDash=[4, 4], strokeWidth=2)
                    .encode(x="cutoff:Q")
                )
                dist_chart = (hist + cutoff_rule).properties(height=180).configure_view(strokeWidth=0)
                st.altair_chart(dist_chart, width="stretch")

        # Triage table with filters & export
        with st.container(border=True):
            f1, f2, f3 = st.columns([1.4, 1.0, 1.0])
            selected_tiers = f1.multiselect(
                "Filter Risk Tiers",
                options=["High", "Medium", "Low"],
                default=["High", "Medium", "Low"],
            )
            flagged_only = f2.toggle("Show Flagged Accounts Only", value=False)
            f3.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
            f3.download_button(
                "Export Scored CSV",
                data=scored_df.drop(columns=["churn_risk_pct"]).to_csv(index=False).encode("utf-8"),
                file_name="scored_customers.csv",
                mime="text/csv",
                width="stretch",
            )

            view_df = scored_df[scored_df["risk_tier"].isin(selected_tiers)].copy()
            if flagged_only:
                view_df = view_df[view_df["action_flagged"]]

            # Build clean column order putting key triage columns up front
            id_cols = [c for c in ["CustomerId", "Surname", "customer_id", "surname"] if c in view_df.columns]
            context_cols = [
                c for c in ["Geography", "Age", "Balance", "NumOfProducts", "IsActiveMember",
                            "geography", "age", "balance", "num_of_products", "is_active_member"]
                if c in view_df.columns
            ]
            priority_cols = id_cols + ["churn_risk_pct", "risk_tier", "action_flagged", "primary_driver"] + context_cols
            seen = set()
            ordered_cols = [c for c in priority_cols if not (c in seen or seen.add(c))]

            col_cfg = {
                "churn_risk_pct": st.column_config.ProgressColumn(
                    "Churn Risk",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "risk_tier": st.column_config.TextColumn("Tier"),
                "action_flagged": st.column_config.CheckboxColumn("Retain?"),
                "primary_driver": st.column_config.TextColumn("Primary Driver"),
            }
            if bal_col:
                col_cfg[bal_col] = st.column_config.NumberColumn("Balance", format="$%,.0f")

            st.dataframe(
                view_df[ordered_cols],
                column_config=col_cfg,
                hide_index=True,
                width="stretch",
            )
