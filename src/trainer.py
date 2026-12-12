"""V2 Step 2: Universal Tabular Churn Auto-Trainer, Calibrator, and Artifact Exporter.

Trains a leakage-free, post-hoc calibrated XGBoost churn model on any historical
tabular dataset, optimizes the expected-value ROI cutoff, computes global SHAP
feature attributions, and registers an OS-independent domain bundle under
models/domains/<domain_id>/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import to_snake_case
from src.universal import (
    DOMAINS_DIR,
    POSITIVE_TARGET_TOKENS,
    humanize_column,
    inspect_dataset,
    parse_binary_target,
    slugify_domain,
)


class UniversalInputNormalizer(BaseEstimator, TransformerMixin):
    """Pickle-safe input normalizer for arbitrary domain schemas.

    Standardizes incoming column names to snake_case, coerces numeric fields,
    maps binary fields (0/1, True/False, Yes/No, or custom 2-value strings) to 0.0/1.0,
    and normalizes categorical values to clean strings while preserving missingness.
    """

    def __init__(
        self,
        numeric_cols: list[str] | None = None,
        binary_cols: list[str] | None = None,
        categorical_cols: list[str] | None = None,
    ) -> None:
        self.numeric_cols = numeric_cols or []
        self.binary_cols = binary_cols or []
        self.categorical_cols = categorical_cols or []

    def fit(self, X: pd.DataFrame, y: Iterable | None = None) -> "UniversalInputNormalizer":
        df = self._to_snake_df(X)
        self.all_cols_ = list(self.numeric_cols) + list(self.binary_cols) + list(self.categorical_cols)
        self.binary_pos_map_: dict[str, str] = {}

        for col in self.binary_cols:
            if col not in df.columns:
                continue
            vals = [str(v).strip().lower() for v in pd.unique(df[col].dropna())]
            pos_matches = [v for v in vals if v in POSITIVE_TARGET_TOKENS]
            if pos_matches:
                self.binary_pos_map_[col] = pos_matches[0]
            elif vals:
                self.binary_pos_map_[col] = sorted(vals)[-1]

        self.feature_names_in_ = np.asarray(self.all_cols_, dtype=object)
        self.n_features_in_ = len(self.all_cols_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._to_snake_df(X)
        missing = [c for c in self.all_cols_ if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required domain columns: {missing}")

        out = pd.DataFrame(index=df.index)

        for col in self.numeric_cols:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

        for col in self.binary_cols:
            out[col] = self._encode_binary_series(df[col], self.binary_pos_map_.get(col, "1"))

        for col in self.categorical_cols:
            s = df[col]
            out[col] = np.where(s.isna(), np.nan, s.astype(str).str.strip())
            out[col] = out[col].astype(object)

        return out[self.all_cols_]

    def get_feature_names_out(self, input_features: Iterable[str] | None = None) -> np.ndarray:
        return np.asarray(self.all_cols_, dtype=object)

    @staticmethod
    def _to_snake_df(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame input.")
        return X.rename(columns=to_snake_case).copy()

    @staticmethod
    def _encode_binary_series(s: pd.Series, pos_token: str) -> pd.Series:
        def _map_val(v: Any) -> float:
            if pd.isna(v):
                return np.nan
            if isinstance(v, (bool, np.bool_)):
                return 1.0 if bool(v) else 0.0
            if isinstance(v, (int, float, np.number)):
                return 1.0 if float(v) >= 0.5 else 0.0
            txt = str(v).strip().lower()
            if txt in {"1", "1.0", "true", "yes", "y"} or txt == pos_token:
                return 1.0
            return 0.0

        return s.map(_map_val).astype(float)


def build_universal_preprocessor(
    numeric_cols: list[str],
    binary_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    """Build a dynamic, leakage-free normalizer + ColumnTransformer pipeline."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))

    if binary_cols:
        bin_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
            ]
        )
        transformers.append(("bin", bin_pipe, binary_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    if not transformers:
        raise ValueError("At least one valid numeric, binary, or categorical feature is required.")

    ct = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            (
                "normalizer",
                UniversalInputNormalizer(
                    numeric_cols=numeric_cols,
                    binary_cols=binary_cols,
                    categorical_cols=categorical_cols,
                ),
            ),
            ("column_transformer", ct),
        ]
    )


def _derive_feature_labels(
    feature_names_out: list[str],
    categorical_cols: list[str],
) -> dict[str, str]:
    """Generate clean human-readable labels for raw and one-hot encoded SHAP features."""
    labels: dict[str, str] = {}
    cat_sorted = sorted(categorical_cols, key=len, reverse=True)

    for feat in feature_names_out:
        matched_cat = next((c for c in cat_sorted if feat.startswith(f"{c}_")), None)
        if matched_cat is not None:
            cat_val = feat[len(matched_cat) + 1 :]
            labels[feat] = f"{humanize_column(matched_cat)}: {cat_val}"
        else:
            labels[feat] = humanize_column(feat)
    return labels


def train_universal_domain(
    df: pd.DataFrame,
    domain_name: str,
    target_col: str,
    positive_label: Any | None = None,
    selected_features: list[str] | None = None,
    value_column: str | None = None,
    retention_cost: float = 15.0,
    saved_customer_value: float = 150.0,
    save_rate: float = 0.35,
    description: str = "",
    domains_dir: Path = DOMAINS_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, calibrate, threshold-optimize, and export a new domain model pack."""
    report = inspect_dataset(df, target_col=target_col, positive_label=positive_label)

    if report.row_count < 60:
        raise ValueError(f"Need at least 60 valid rows to train and calibrate reliably; found {report.row_count}.")
    if report.positive_count < 10 or (report.row_count - report.positive_count) < 10:
        raise ValueError("Need at least 10 positive and 10 negative examples for stratified splitting.")

    audit_by_name = {c.name: c for c in report.columns}
    if selected_features is not None:
        chosen = [to_snake_case(f) for f in selected_features]
        chosen = [f for f in chosen if f in audit_by_name and audit_by_name[f].kind != "unsupported"]
    else:
        chosen = list(report.kept_features)

    if not chosen:
        raise ValueError("No valid predictive features selected after dropping IDs and unsupported columns.")

    numeric_cols = [c for c in chosen if audit_by_name[c].kind == "numeric"]
    binary_cols = [c for c in chosen if audit_by_name[c].kind == "binary"]
    categorical_cols = [c for c in chosen if audit_by_name[c].kind == "categorical"]
    ordered_input_cols = numeric_cols + binary_cols + categorical_cols

    # Normalize raw dataframe columns and extract clean X, y
    df_norm = df.rename(columns={col: to_snake_case(col) for col in df.columns}).copy()
    df_norm = df_norm.loc[df_norm[report.target_col].notna()].reset_index(drop=True)
    y, pos_str, _ = parse_binary_target(df_norm[report.target_col], positive_label=positive_label)
    X = df_norm[ordered_input_cols].copy()

    # 1. Stratified 70 / 15 / 15 Split BEFORE fitting any statistics
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    # 2. Fit preprocessing pipeline strictly on Train
    preprocessor = build_universal_preprocessor(
        numeric_cols=numeric_cols,
        binary_cols=binary_cols,
        categorical_cols=categorical_cols,
    )
    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)
    feature_names_out = [str(f) for f in preprocessor.get_feature_names_out()]

    # 3. Fit cost-sensitive XGBoost on Train
    pos_weight = float(max((y_train == 0).sum() / max((y_train == 1).sum(), 1), 1.0))
    base_xgb = xgb.XGBClassifier(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    base_xgb.fit(X_train_proc, y_train)

    # 4. Post-hoc probability calibration on Validation
    raw_val_probs = base_xgb.predict_proba(X_val_proc)[:, 1]
    brier_raw = float(brier_score_loss(y_val, raw_val_probs))

    cal_sig = CalibratedClassifierCV(FrozenEstimator(base_xgb), method="sigmoid")
    cal_sig.fit(X_val_proc, y_val)
    brier_sig = float(brier_score_loss(y_val, cal_sig.predict_proba(X_val_proc)[:, 1]))

    cal_iso = CalibratedClassifierCV(FrozenEstimator(base_xgb), method="isotonic")
    cal_iso.fit(X_val_proc, y_val)
    brier_iso = float(brier_score_loss(y_val, cal_iso.predict_proba(X_val_proc)[:, 1]))

    # Prefer sigmoid on small validation sets (<150 rows) to prevent isotonic step overfitting
    if len(y_val) >= 150 and brier_iso <= brier_sig:
        best_cal = cal_iso
        best_method = "isotonic"
    else:
        best_cal = cal_sig
        best_method = "sigmoid"

    # 5. Expected-value ROI threshold sweep on Validation
    val_probs = best_cal.predict_proba(X_val_proc)[:, 1]
    thresholds = np.linspace(0.05, 0.90, 86)
    val_profits = []
    for t in thresholds:
        targeted = val_probs >= t
        saved = float(((targeted) & (y_val == 1)).sum()) * save_rate
        cost = float(targeted.sum()) * retention_cost
        val_profits.append((saved * saved_customer_value) - cost)

    best_idx = int(np.argmax(val_profits))
    optimal_threshold = float(round(thresholds[best_idx], 2))
    medium_max = float(round(max(min(optimal_threshold + 0.28, 0.85), 0.50), 2))
    if medium_max <= optimal_threshold:
        medium_max = float(round(min(optimal_threshold + 0.15, 0.95), 2))

    # 6. Unbiased Holdout Test Evaluation (15% untouched split)
    test_probs = best_cal.predict_proba(X_test_proc)[:, 1]
    test_opt_mask = test_probs >= optimal_threshold
    test_050_mask = test_probs >= 0.50

    profit_opt = (
        float(((test_opt_mask) & (y_test == 1)).sum()) * save_rate * saved_customer_value
        - float(test_opt_mask.sum()) * retention_cost
    )
    profit_050 = (
        float(((test_050_mask) & (y_test == 1)).sum()) * save_rate * saved_customer_value
        - float(test_050_mask.sum()) * retention_cost
    )

    # 7. Global SHAP attribution summary on Test split
    explainer = shap.TreeExplainer(base_xgb)
    shap_sample = X_test_proc[: min(len(X_test_proc), 300)]
    shap_vals = np.asarray(explainer.shap_values(shap_sample), dtype=float)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    feature_labels = _derive_feature_labels(feature_names_out, categorical_cols)

    top_global_order = np.argsort(mean_abs_shap)[::-1][:10]
    global_shap = [
        {
            "feature": feature_names_out[i],
            "label": feature_labels.get(feature_names_out[i], feature_names_out[i]),
            "mean_abs_shap": round(float(mean_abs_shap[i]), 4),
        }
        for i in top_global_order
    ]

    # 8. Persist OS-independent domain bundle
    domain_id = slugify_domain(domain_name)
    domain_dir = domains_dir / domain_id
    domain_dir.mkdir(parents=True, exist_ok=True)

    calibrator_obj = best_cal.calibrated_classifiers_[0].calibrators[0]
    joblib.dump(preprocessor, domain_dir / "preprocessor.joblib")
    joblib.dump(calibrator_obj, domain_dir / "calibrator.joblib")
    base_xgb.save_model(domain_dir / "xgb_model.ubj")

    resolved_val_col = to_snake_case(value_column) if value_column else report.suggested_value_col
    if resolved_val_col not in ordered_input_cols:
        resolved_val_col = None

    input_schema = [audit_by_name[c].ui_spec for c in ordered_input_cols]
    domain_config: dict[str, Any] = {
        "domain_id": domain_id,
        "display_name": domain_name.strip() or domain_id.replace("_", " ").title(),
        "description": description.strip() or f"Custom calibrated churn model trained on {report.row_count:,} records",
        "is_builtin": False,
        "target_col": report.target_col,
        "positive_label": pos_str,
        "value_column": resolved_val_col,
        "value_label": f"{humanize_column(resolved_val_col)} ($)" if resolved_val_col else "Account Value ($)",
        "optimal_threshold": optimal_threshold,
        "risk_tiers": {
            "low_max": optimal_threshold,
            "medium_max": medium_max,
        },
        "calibration_method": best_method,
        "business_assumptions": {
            "retention_cost": float(retention_cost),
            "saved_customer_value": float(saved_customer_value),
            "save_rate": float(save_rate),
        },
        "test_metrics": {
            "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
            "brier_score": round(float(brier_score_loss(y_test, test_probs)), 4),
            "brier_raw_val": round(brier_raw, 4),
            "net_profit_optimal": round(float(profit_opt), 2),
            "net_profit_default_050": round(float(profit_050), 2),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "churn_rate": report.churn_rate,
        },
        "audit_summary": {
            "dropped_columns": report.dropped_columns,
            "leakage_warnings": report.leakage_warnings,
            "id_warnings": report.id_warnings,
        },
        "global_shap_drivers": global_shap,
        "input_schema": input_schema,
        "feature_names_out": feature_names_out,
        "feature_labels": feature_labels,
        "sample_batch_csv": None,
    }

    with open(domain_dir / "domain_config.json", "w", encoding="utf-8") as f:
        json.dump(domain_config, f, indent=2)

    return domain_config


def _run_spotify_cli_demo() -> None:
    """Interactive terminal preview of Step 1 (Scanner) + Step 2 (Auto-Trainer) on Spotify data."""
    import tempfile
    from src.universal import DomainRegistry, PROJECT_ROOT

    hist_csv = PROJECT_ROOT / "data" / "samples" / "spotify_churn_historical.csv"
    batch_csv = PROJECT_ROOT / "data" / "samples" / "spotify_batch_test.csv"
    df_hist = pd.read_csv(hist_csv)

    print("\n" + "=" * 68)
    print("STEP 1 & 2 DEMO: UNIVERSAL AUTO-TRAINER ON SPOTIFY SUBSCRIPTION DATA")
    print("=" * 68)
    print(f"Loaded historical CSV: {hist_csv.name} ({len(df_hist):,} rows x {df_hist.shape[1]} cols)")

    with tempfile.TemporaryDirectory() as tmp:
        cfg = train_universal_domain(
            df=df_hist,
            domain_name="Spotify Streaming",
            target_col="cancelled",
            retention_cost=4.0,
            saved_customer_value=60.0,
            save_rate=0.35,
            domains_dir=Path(tmp),
        )

        audit = cfg["audit_summary"]
        print("\n[1] AUTOMATIC HYGIENE & LEAKAGE AUDIT")
        print(f"  - ID columns auto-dropped:      {audit['id_warnings']}")
        print(f"  - Leakage columns auto-dropped: {audit['leakage_warnings']}")
        print(f"  - Clean predictors kept ({len(cfg['input_schema'])}):   {[f['name'] for f in cfg['input_schema']]}")
        print(f"  - Auto-detected value column:   {cfg['value_column']}")

        m = cfg["test_metrics"]
        print("\n[2] HOLDOUT TEST RESULTS & CALIBRATION")
        print(f"  - Calibration selected: {cfg['calibration_method']} (Val raw Brier {m['brier_raw_val']:.4f} -> Test Brier {m['brier_score']:.4f})")
        print(f"  - Test ROC-AUC:         {m['roc_auc']:.4f}")
        print(f"  - Test PR-AUC:          {m['pr_auc']:.4f}")
        print(f"  - Optimal ROI Cutoff:   {cfg['optimal_threshold']:.2f} (Net Profit: ${m['net_profit_optimal']:,.0f} vs 0.50 cutoff: ${m['net_profit_default_050']:,.0f})")

        print("\n[3] TOP 5 GLOBAL SHAP CHURN DRIVERS (SPOTIFY)")
        for idx, d in enumerate(cfg["global_shap_drivers"][:5], start=1):
            print(f"  {idx}. {d['label']:<28} (mean |SHAP| = {d['mean_abs_shap']:.4f})")

        registry = DomainRegistry(domains_dir=Path(tmp))
        bundle = registry.load_domain("spotify_streaming")
        df_batch = pd.read_csv(batch_csv)
        X_proc = bundle.preprocessor.transform(df_batch)
        probs = np.clip(bundle.calibrator.predict(bundle.xgb_clf.predict_proba(X_proc)[:, 1]), 0.0, 1.0)

        preview = df_batch[["subscriber_id", "subscription_plan", "days_since_last_play", "payment_failures_90d"]].head(5).copy()
        preview["churn_prob"] = probs[:5].round(3)
        preview["retain_flag"] = probs[:5] >= cfg["optimal_threshold"]
        print("\n[4] SAMPLE SCORED ACTIVE SUBSCRIBERS (FIRST 5 OF 25)")
        print(preview.to_string(index=False))
        print("=" * 68 + "\n")


if __name__ == "__main__":
    _run_spotify_cli_demo()

