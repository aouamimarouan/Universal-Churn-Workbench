"""V2 Step 1: Multi-Domain Model Registry and Automated Dataset / Leakage Scanner.

Provides:
- Domain registry management under models/domains/<domain_id>/
- Automatic bootstrapping of the flagship 'retail_banking' domain from V1 artifacts
- Universal CSV inspection: target parsing, ID/high-cardinality detection,
  post-event target leakage detection (single-feature AUC / correlation),
  and UI input schema inference for dynamic form generation.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src.features import to_snake_case

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DOMAINS_DIR = MODELS_DIR / "domains"
DEFAULT_DOMAIN_ID = "retail_banking"

# Tokens that indicate administrative identifiers or PII rather than behavioral signals
ID_EXACT_NAMES = {
    "id",
    "uid",
    "uuid",
    "guid",
    "index",
    "row_number",
    "rownumber",
    "row_id",
    "customer_id",
    "customerid",
    "user_id",
    "userid",
    "account_id",
    "accountid",
    "member_id",
    "subscriber_id",
    "client_id",
    "email",
    "phone",
    "phone_number",
    "surname",
    "last_name",
    "first_name",
    "full_name",
    "name",
}

ID_SUFFIXES = ("_id", "_uuid", "_guid", "_email", "_phone")

POSITIVE_TARGET_TOKENS = {
    "1",
    "1.0",
    "true",
    "yes",
    "y",
    "churn",
    "churned",
    "exited",
    "exit",
    "cancelled",
    "canceled",
    "cancel",
    "left",
    "closed",
    "attrited",
    "inactive",
}

VALUE_COLUMN_HINTS = (
    "balance",
    "mrr",
    "arr",
    "monthly_fee",
    "monthly_charges",
    "total_charges",
    "revenue",
    "spend",
    "subscription_fee",
    "plan_price",
    "price",
    "amount",
)

LEAKAGE_AUC_THRESHOLD = 0.95
LEAKAGE_CORR_THRESHOLD = 0.90
MAX_CATEGORICAL_CARDINALITY = 40


@dataclass
class ColumnAudit:
    name: str
    original_name: str
    kind: Literal["numeric", "binary", "categorical", "unsupported"]
    recommended_action: Literal["keep", "drop"]
    drop_reason: Literal["none", "identifier", "constant_or_empty", "high_cardinality", "suspected_leakage"] = "none"
    note: str = ""
    missing_pct: float = 0.0
    n_unique: int = 0
    single_feature_auc: float | None = None
    abs_correlation: float | None = None
    ui_spec: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetInspectionReport:
    row_count: int
    column_count: int
    target_col: str
    original_target_col: str
    positive_label: str
    negative_label: str
    positive_count: int
    churn_rate: float
    suggested_value_col: str | None
    kept_features: list[str]
    dropped_columns: list[str]
    leakage_warnings: list[str]
    id_warnings: list[str]
    columns: list[ColumnAudit]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def slugify_domain(name: str) -> str:
    """Convert a human domain display name into a filesystem-safe slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "custom_domain"


def humanize_column(col_name: str) -> str:
    """Convert snake_case column name into a clean UI label."""
    custom = {
        "credit_score": "Credit Score",
        "num_of_products": "Number of Products",
        "has_cr_card": "Credit Card Holder",
        "is_active_member": "Active Member",
        "estimated_salary": "Estimated Salary",
        "mrr": "Monthly Recurring Revenue ($)",
        "arr": "Annual Recurring Revenue ($)",
    }
    if col_name in custom:
        return custom[col_name]
    return col_name.replace("_", " ").title()


# ---------------------------------------------------------------------------
# Target & Column Inspection Logic
# ---------------------------------------------------------------------------

def parse_binary_target(
    series: pd.Series,
    positive_label: Any | None = None,
) -> tuple[pd.Series, str, str]:
    """Parse a 2-class target column (0/1, True/False, Yes/No, Churned/Active) into int 0/1."""
    clean = series.dropna()
    unique_vals = list(pd.unique(clean))
    if len(unique_vals) != 2:
        raise ValueError(
            f"Target column must have exactly 2 distinct non-null values; found {len(unique_vals)}: {unique_vals[:5]}"
        )

    if positive_label is not None:
        matched = [v for v in unique_vals if str(v).strip().lower() == str(positive_label).strip().lower()]
        if not matched:
            raise ValueError(f"Specified positive_label '{positive_label}' not found in {unique_vals}")
        pos_val = matched[0]
    else:
        # 1. Match well-known positive churn tokens
        pos_candidates = [
            v for v in unique_vals if str(v).strip().lower() in POSITIVE_TARGET_TOKENS
        ]
        if len(pos_candidates) == 1:
            pos_val = pos_candidates[0]
        elif set(unique_vals) == {0, 1} or set(unique_vals) == {0.0, 1.0} or set(unique_vals) == {False, True}:
            pos_val = 1 if 1 in unique_vals else True
        else:
            # 2. Fall back to the minority class (churn is typically the rarer event)
            counts = clean.value_counts()
            pos_val = counts.idxmin()

    neg_val = [v for v in unique_vals if v != pos_val][0]
    y_bin = (series == pos_val).astype(int)
    return y_bin, str(pos_val), str(neg_val)


def _is_identifier_column(col_name: str, series: pd.Series, n_rows: int) -> tuple[bool, str]:
    """Detect administrative IDs, row counters, or PII columns."""
    if col_name in ID_EXACT_NAMES or col_name.endswith(ID_SUFFIXES):
        return True, f"Column name '{col_name}' matches an identifier/PII pattern."

    non_null = series.dropna()
    n_valid = len(non_null)
    if n_valid == 0:
        return False, ""

    n_unique = non_null.nunique()

    # Exact sequential / unique integer key on datasets with >= 30 rows
    if n_rows >= 30 and pd.api.types.is_integer_dtype(non_null) and n_unique == n_valid:
        return True, "100% unique integer values per row (likely primary key or row index)."

    # High-cardinality string column (e.g. customer names, UUIDs, hashes)
    if not pd.api.types.is_numeric_dtype(non_null):
        unique_ratio = n_unique / max(n_valid, 1)
        if n_unique > MAX_CATEGORICAL_CARDINALITY and unique_ratio > 0.50:
            return True, f"High-cardinality text ({n_unique:,} unique values, {unique_ratio*100:.0f}% unique)."

    return False, ""


def _compute_numeric_leakage(series: pd.Series, y: pd.Series) -> tuple[float | None, float | None]:
    """Return symmetric single-feature ROC-AUC (>=0.5) and |Pearson r| for a numeric column."""
    valid_mask = series.notna() & y.notna()
    if valid_mask.sum() < 20:
        return None, None
    x_val = pd.to_numeric(series[valid_mask], errors="coerce")
    y_val = y[valid_mask]
    ok = x_val.notna()
    x_val, y_val = x_val[ok], y_val[ok]
    if len(x_val) < 20 or y_val.nunique() < 2 or x_val.nunique() < 2:
        return None, None

    raw_auc = float(roc_auc_score(y_val, x_val))
    sym_auc = round(max(raw_auc, 1.0 - raw_auc), 4)
    corr = float(np.abs(np.corrcoef(x_val.to_numpy(dtype=float), y_val.to_numpy(dtype=float))[0, 1]))
    return sym_auc, round(corr, 4)


def _compute_categorical_leakage(series: pd.Series, y: pd.Series) -> float | None:
    """Compute smoothed empirical-Bayes single-feature AUC for a categorical column."""
    valid_mask = series.notna() & y.notna()
    if valid_mask.sum() < 20:
        return None
    s_val = series[valid_mask].astype(str)
    y_val = y[valid_mask]
    if y_val.nunique() < 2 or s_val.nunique() < 2:
        return None

    prior = float(y_val.mean())
    smoothing = 5.0
    stats = y_val.groupby(s_val).agg(["sum", "count"])
    # Leave-one-out smoothed target rate prevents tiny categories from faking high AUC
    row_sum = s_val.map(stats["sum"]).astype(float) - y_val.astype(float)
    row_cnt = s_val.map(stats["count"]).astype(float) - 1.0
    encoded = (row_sum + smoothing * prior) / np.maximum(row_cnt + smoothing, 1.0)

    raw_auc = float(roc_auc_score(y_val, encoded))
    return round(max(raw_auc, 1.0 - raw_auc), 4)


def _build_ui_spec(col_name: str, series: pd.Series, kind: str) -> dict[str, Any]:
    """Extract min/max/default/options metadata so Streamlit can auto-render widgets."""
    label = humanize_column(col_name)
    non_null = series.dropna()

    if kind == "binary":
        unique_vals = sorted(list(pd.unique(non_null)), key=lambda v: str(v))
        mode_val = non_null.mode().iloc[0] if not non_null.empty else unique_vals[0]
        if pd.api.types.is_bool_dtype(non_null):
            options = [False, True]
            default = bool(mode_val)
        elif pd.api.types.is_numeric_dtype(non_null):
            options = [int(v) if float(v).is_integer() else float(v) for v in unique_vals]
            default = int(mode_val) if float(mode_val).is_integer() else float(mode_val)
        else:
            options = [str(v) for v in unique_vals]
            default = str(mode_val)
        return {
            "name": col_name,
            "label": label,
            "kind": "binary",
            "options": options,
            "default": default,
        }

    if kind == "numeric":
        num = pd.to_numeric(non_null, errors="coerce").dropna()
        is_int = bool(pd.api.types.is_integer_dtype(non_null) or (num % 1 == 0).all())
        col_min = float(num.min()) if not num.empty else 0.0
        col_max = float(num.max()) if not num.empty else 100.0
        median = float(num.median()) if not num.empty else 0.0

        # Expand bounds slightly so user What-If testing isn't artificially cramped
        low_bound = 0.0 if col_min >= 0.0 and col_min <= 5.0 else round(col_min * (0.5 if col_min > 0 else 1.2), 2)
        high_bound = round(max(col_max * 1.25, col_max + 1.0), 2)

        if is_int:
            low_i = int(np.floor(min(low_bound, col_min)))
            high_i = int(np.ceil(max(high_bound, col_max)))
            def_i = int(round(median))
            span = max(high_i - low_i, 1)
            step = 1 if span <= 200 else (5 if span <= 2000 else 100)
            return {
                "name": col_name,
                "label": label,
                "kind": "numeric",
                "dtype": "int",
                "min": low_i,
                "max": high_i,
                "default": def_i,
                "step": step,
            }

        span_f = max(high_bound - low_bound, 1.0)
        step_f = 0.01 if span_f <= 5.0 else (1.0 if span_f <= 500.0 else 100.0)
        return {
            "name": col_name,
            "label": label,
            "kind": "numeric",
            "dtype": "float",
            "min": round(min(low_bound, col_min), 4),
            "max": round(max(high_bound, col_max), 4),
            "default": round(median, 2),
            "step": step_f,
        }

    # Categorical
    str_vals = non_null.astype(str)
    options = sorted(list(pd.unique(str_vals)))
    default_cat = str(str_vals.mode().iloc[0]) if not str_vals.empty else (options[0] if options else "")
    return {
        "name": col_name,
        "label": label,
        "kind": "categorical",
        "options": options,
        "default": default_cat,
    }


def inspect_dataset(
    df: pd.DataFrame,
    target_col: str,
    positive_label: Any | None = None,
) -> DatasetInspectionReport:
    """Scan any tabular churn CSV for schema types, IDs, and suspected post-event leakage."""
    if df.empty:
        raise ValueError("Uploaded dataset is empty.")

    orig_to_snake = {col: to_snake_case(col) for col in df.columns}
    snake_to_orig: dict[str, str] = {}
    for orig, snk in orig_to_snake.items():
        snake_to_orig.setdefault(snk, orig)

    target_snake = to_snake_case(target_col)
    df_norm = df.rename(columns=orig_to_snake).copy()
    if target_snake not in df_norm.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset columns.")

    # Drop rows where the target itself is missing before auditing
    valid_target_mask = df_norm[target_snake].notna()
    df_norm = df_norm.loc[valid_target_mask].reset_index(drop=True)
    n_rows = len(df_norm)

    y_bin, pos_str, neg_str = parse_binary_target(df_norm[target_snake], positive_label=positive_label)
    pos_count = int(y_bin.sum())
    churn_rate = round(float(y_bin.mean()), 4)

    audits: list[ColumnAudit] = []
    kept_features: list[str] = []
    dropped_columns: list[str] = []
    leakage_warnings: list[str] = []
    id_warnings: list[str] = []
    suggested_value_col: str | None = None

    for col in df_norm.columns:
        if col == target_snake:
            continue

        orig_name = snake_to_orig.get(col, col)
        s = df_norm[col]
        missing_pct = round(float(s.isna().mean() * 100.0), 2)
        non_null = s.dropna()
        n_unique = int(non_null.nunique())

        # 1. Empty or single-value constant column
        if n_unique <= 1 or missing_pct >= 95.0:
            note = "Constant or >95% missing values; carries no predictive signal."
            audits.append(
                ColumnAudit(
                    name=col,
                    original_name=orig_name,
                    kind="unsupported",
                    recommended_action="drop",
                    drop_reason="constant_or_empty",
                    note=note,
                    missing_pct=missing_pct,
                    n_unique=n_unique,
                )
            )
            dropped_columns.append(col)
            continue

        # 2. Identifier / PII check
        is_id, id_reason = _is_identifier_column(col, s, n_rows)
        if is_id:
            audits.append(
                ColumnAudit(
                    name=col,
                    original_name=orig_name,
                    kind="unsupported",
                    recommended_action="drop",
                    drop_reason="identifier",
                    note=id_reason,
                    missing_pct=missing_pct,
                    n_unique=n_unique,
                )
            )
            dropped_columns.append(col)
            id_warnings.append(f"{orig_name} ({col}): {id_reason}")
            continue

        # 3. Determine candidate feature kind
        is_bool = pd.api.types.is_bool_dtype(non_null)
        is_num = pd.api.types.is_numeric_dtype(non_null) and not is_bool

        if n_unique == 2 and (is_bool or is_num or all(str(v).lower() in {"yes", "no", "true", "false", "y", "n", "0", "1"} for v in pd.unique(non_null))):
            kind: Literal["numeric", "binary", "categorical", "unsupported"] = "binary"
        elif is_num:
            kind = "numeric"
        elif n_unique <= MAX_CATEGORICAL_CARDINALITY:
            kind = "categorical"
        else:
            note = f"Categorical column has {n_unique} unique levels (> {MAX_CATEGORICAL_CARDINALITY} limit)."
            audits.append(
                ColumnAudit(
                    name=col,
                    original_name=orig_name,
                    kind="unsupported",
                    recommended_action="drop",
                    drop_reason="high_cardinality",
                    note=note,
                    missing_pct=missing_pct,
                    n_unique=n_unique,
                )
            )
            dropped_columns.append(col)
            id_warnings.append(f"{orig_name} ({col}): {note}")
            continue

        # 4. Target leakage audit
        auc_val: float | None = None
        corr_val: float | None = None
        if kind in {"numeric", "binary"} and (is_num or is_bool):
            auc_val, corr_val = _compute_numeric_leakage(s.astype(float), y_bin)
        else:
            auc_val = _compute_categorical_leakage(s, y_bin)

        is_leaky = (
            (auc_val is not None and auc_val >= LEAKAGE_AUC_THRESHOLD)
            or (corr_val is not None and corr_val >= LEAKAGE_CORR_THRESHOLD)
        )
        if is_leaky:
            corr_txt = f", |r|={corr_val:.3f}" if corr_val is not None else ""
            leak_note = (
                f"Suspected post-event target leakage (single-feature AUC={auc_val:.3f}{corr_txt}). "
                "Near-perfect alignment with churn suggests this field is recorded during or after cancellation."
            )
            audits.append(
                ColumnAudit(
                    name=col,
                    original_name=orig_name,
                    kind=kind,
                    recommended_action="drop",
                    drop_reason="suspected_leakage",
                    note=leak_note,
                    missing_pct=missing_pct,
                    n_unique=n_unique,
                    single_feature_auc=auc_val,
                    abs_correlation=corr_val,
                    ui_spec=_build_ui_spec(col, s, kind),
                )
            )
            dropped_columns.append(col)
            leakage_warnings.append(f"{orig_name} ({col}): Single-feature AUC={auc_val:.3f}{corr_txt}")
            continue

        # 5. Clean predictive feature
        ui_spec = _build_ui_spec(col, s, kind)
        audits.append(
            ColumnAudit(
                name=col,
                original_name=orig_name,
                kind=kind,
                recommended_action="keep",
                drop_reason="none",
                note="Valid point-in-time predictor.",
                missing_pct=missing_pct,
                n_unique=n_unique,
                single_feature_auc=auc_val,
                abs_correlation=corr_val,
                ui_spec=ui_spec,
            )
        )
        kept_features.append(col)

        if suggested_value_col is None and kind == "numeric":
            if any(hint in col for hint in VALUE_COLUMN_HINTS):
                suggested_value_col = col

    return DatasetInspectionReport(
        row_count=n_rows,
        column_count=df_norm.shape[1],
        target_col=target_snake,
        original_target_col=snake_to_orig.get(target_snake, target_col),
        positive_label=pos_str,
        negative_label=neg_str,
        positive_count=pos_count,
        churn_rate=churn_rate,
        suggested_value_col=suggested_value_col,
        kept_features=kept_features,
        dropped_columns=dropped_columns,
        leakage_warnings=leakage_warnings,
        id_warnings=id_warnings,
        columns=audits,
    )


# ---------------------------------------------------------------------------
# Multi-Domain Model Registry
# ---------------------------------------------------------------------------

@dataclass
class LoadedDomainBundle:
    domain_id: str
    config: dict[str, Any]
    preprocessor: Any
    xgb_clf: xgb.XGBClassifier
    calibrator: Any


def _retail_banking_default_schema(threshold_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build the canonical domain_config.json for the flagship V1 Retail Banking model."""
    return {
        "domain_id": DEFAULT_DOMAIN_ID,
        "display_name": "Retail Banking",
        "description": "European retail banking deposit & product attrition (France, Germany, Spain)",
        "is_builtin": True,
        "target_col": "exited",
        "positive_label": "1",
        "value_column": "balance",
        "value_label": "Deposit Balance ($)",
        "optimal_threshold": float(threshold_cfg.get("optimal_threshold", 0.21)),
        "risk_tiers": threshold_cfg.get("risk_tiers", {"low_max": 0.21, "medium_max": 0.50}),
        "calibration_method": threshold_cfg.get("calibration_method", "isotonic"),
        "business_assumptions": threshold_cfg.get(
            "business_assumptions",
            {"retention_cost": 50.0, "saved_customer_value": 500.0, "save_rate": 0.40},
        ),
        "test_metrics": threshold_cfg.get("test_metrics", {}),
        "input_schema": [
            {"name": "geography", "label": "Market", "kind": "categorical", "options": ["France", "Germany", "Spain"], "default": "Germany"},
            {"name": "gender", "label": "Gender", "kind": "categorical", "options": ["Female", "Male"], "default": "Female"},
            {"name": "age", "label": "Customer Age", "kind": "numeric", "dtype": "int", "min": 18, "max": 95, "default": 44, "step": 1},
            {"name": "tenure", "label": "Tenure (Years)", "kind": "numeric", "dtype": "int", "min": 0, "max": 20, "default": 5, "step": 1},
            {"name": "num_of_products", "label": "Products Held", "kind": "numeric", "dtype": "int", "min": 1, "max": 4, "default": 1, "step": 1},
            {"name": "is_active_member", "label": "Active Member", "kind": "binary", "options": [0, 1], "default": 1},
            {"name": "has_cr_card", "label": "Credit Card Holder", "kind": "binary", "options": [0, 1], "default": 1},
            {"name": "balance", "label": "Account Balance ($)", "kind": "numeric", "dtype": "float", "min": 0.0, "max": 300000.0, "default": 109500.0, "step": 1000.0},
            {"name": "estimated_salary", "label": "Estimated Salary ($)", "kind": "numeric", "dtype": "float", "min": 0.0, "max": 250000.0, "default": 88500.0, "step": 1000.0},
            {"name": "credit_score", "label": "Credit Score", "kind": "numeric", "dtype": "int", "min": 300, "max": 900, "default": 635, "step": 5},
        ],
        "feature_names_out": threshold_cfg.get("feature_names_out", []),
        "feature_labels": {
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
        },
        "global_shap_drivers": [
            {"feature": "age", "label": "Customer Age", "mean_abs_shap": 0.884},
            {"feature": "num_of_products", "label": "Number of Products", "mean_abs_shap": 0.706},
            {"feature": "is_active_member", "label": "Active Member Status", "mean_abs_shap": 0.402},
            {"feature": "gender_Female", "label": "Gender (Female)", "mean_abs_shap": 0.248},
            {"feature": "geography_Germany", "label": "Germany Market", "mean_abs_shap": 0.215},
            {"feature": "balance_to_salary", "label": "Balance-to-Salary Ratio", "mean_abs_shap": 0.198},
            {"feature": "balance", "label": "Account Balance", "mean_abs_shap": 0.176},
            {"feature": "credit_score", "label": "Credit Score", "mean_abs_shap": 0.116},
            {"feature": "estimated_salary", "label": "Estimated Salary", "mean_abs_shap": 0.114},
            {"feature": "tenure_by_age", "label": "Tenure-to-Age Ratio", "mean_abs_shap": 0.109},
        ],
        "audit_summary": {
            "dropped_columns": [
                "row_number",
                "customer_id",
                "surname",
                "complain",
                "satisfaction_score",
                "card_type",
                "points_earned",
            ],
            "leakage_warnings": [
                "Complain (complain): Single-feature AUC=0.998, |r|=0.996"
            ],
            "id_warnings": [
                "RowNumber, CustomerId, Surname: Administrative identifiers dropped"
            ],
        },
        "sample_batch_csv": "data/samples/sample_customers_batch.csv",
    }


def ensure_builtin_retail_banking_domain(
    models_dir: Path = MODELS_DIR,
    domains_dir: Path = DOMAINS_DIR,
) -> Path:
    """Ensure the V1 Retail Banking artifacts are registered in models/domains/retail_banking/."""
    target_dir = domains_dir / DEFAULT_DOMAIN_ID
    target_dir.mkdir(parents=True, exist_ok=True)

    artifact_names = ["preprocessor.joblib", "xgb_model.ubj", "calibrator.joblib"]
    for fname in artifact_names:
        src_path = models_dir / fname
        dst_path = target_dir / fname
        if src_path.exists() and not dst_path.exists():
            shutil.copy2(src_path, dst_path)

    cfg_dst = target_dir / "domain_config.json"
    v1_cfg_path = models_dir / "threshold_config.json"
    if not cfg_dst.exists() and v1_cfg_path.exists():
        with open(v1_cfg_path, "r", encoding="utf-8") as f:
            v1_cfg = json.load(f)
        domain_cfg = _retail_banking_default_schema(v1_cfg)
        with open(cfg_dst, "w", encoding="utf-8") as f:
            json.dump(domain_cfg, f, indent=2)

    return target_dir


def _patch_loaded_sklearn_estimator(est: Any) -> None:
    """Backfill internal attributes expected by newer scikit-learn (>=1.7) on 1.6-pickled estimators."""
    from sklearn.impute import SimpleImputer

    if isinstance(est, SimpleImputer) and not hasattr(est, "_fill_dtype"):
        if hasattr(est, "_fit_dtype"):
            est._fill_dtype = est._fit_dtype
        elif hasattr(est, "statistics_"):
            est._fill_dtype = est.statistics_.dtype
        else:
            est._fill_dtype = object

    if hasattr(est, "steps") and isinstance(est.steps, list):
        for _, step in est.steps:
            _patch_loaded_sklearn_estimator(step)
    if hasattr(est, "transformers_") and isinstance(est.transformers_, list):
        for _, trans, _ in est.transformers_:
            if trans not in ("drop", "passthrough") and trans is not None:
                _patch_loaded_sklearn_estimator(trans)


class DomainRegistry:
    """Discovers, caches, and loads trained churn domain packs from models/domains/."""

    def __init__(self, domains_dir: Path = DOMAINS_DIR, models_dir: Path = MODELS_DIR) -> None:
        self.domains_dir = domains_dir
        self.models_dir = models_dir
        self._cache: dict[str, LoadedDomainBundle] = {}
        ensure_builtin_retail_banking_domain(models_dir=self.models_dir, domains_dir=self.domains_dir)

    def list_domains(self) -> list[dict[str, Any]]:
        """Return lightweight metadata for all registered domains (builtin first)."""
        self.domains_dir.mkdir(parents=True, exist_ok=True)
        summaries: list[dict[str, Any]] = []

        for sub in sorted(self.domains_dir.iterdir()):
            if not sub.is_dir():
                continue
            cfg_path = sub / "domain_config.json"
            if not cfg_path.exists():
                continue
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            summaries.append(cfg)

        summaries.sort(key=lambda c: (0 if c.get("domain_id") == DEFAULT_DOMAIN_ID else 1, c.get("display_name", "")))
        return summaries

    def get_domain_config(self, domain_id: str) -> dict[str, Any]:
        cfg_path = self.domains_dir / domain_id / "domain_config.json"
        if not cfg_path.exists():
            raise KeyError(f"Domain '{domain_id}' is not registered.")
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def load_domain(self, domain_id: str, force_reload: bool = False) -> LoadedDomainBundle:
        if not force_reload and domain_id in self._cache:
            return self._cache[domain_id]

        domain_dir = self.domains_dir / domain_id
        cfg_path = domain_dir / "domain_config.json"
        prep_path = domain_dir / "preprocessor.joblib"
        xgb_path = domain_dir / "xgb_model.ubj"
        cal_path = domain_dir / "calibrator.joblib"

        missing = [p.name for p in (cfg_path, prep_path, xgb_path, cal_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Domain '{domain_id}' is missing artifacts: {missing}")

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        # Compatibility shim for loading scikit-learn 1.6 pickled ColumnTransformers on newer sklearn (>=1.7)
        import sklearn.compose._column_transformer as _ct

        if not hasattr(_ct, "_RemainderColsList"):
            class _RemainderColsList(list):
                pass

            _ct._RemainderColsList = _RemainderColsList

        preprocessor = joblib.load(prep_path)
        _patch_loaded_sklearn_estimator(preprocessor)
        calibrator = joblib.load(cal_path)
        _patch_loaded_sklearn_estimator(calibrator)
        xgb_clf = xgb.XGBClassifier()
        xgb_clf.load_model(xgb_path)

        bundle = LoadedDomainBundle(
            domain_id=domain_id,
            config=cfg,
            preprocessor=preprocessor,
            xgb_clf=xgb_clf,
            calibrator=calibrator,
        )
        self._cache[domain_id] = bundle
        return bundle

    def invalidate(self, domain_id: str | None = None) -> None:
        if domain_id is None:
            self._cache.clear()
        else:
            self._cache.pop(domain_id, None)
