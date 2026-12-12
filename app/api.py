"""V2 Step 3: Universal Multi-Domain FastAPI Churn Inference & Auto-Training Service.

Supports:
- Built-in flagship 'retail_banking' domain + unlimited user-trained custom domains
- V1 backward-compatible endpoints:
    GET  /health
    POST /predict
    POST /predict-batch
- V2 universal multi-domain endpoints:
    GET    /domains
    GET    /domains/{domain_id}
    DELETE /domains/{domain_id}
    POST   /domains/inspect
    POST   /domains/train
    POST   /domains/{domain_id}/predict
    POST   /domains/{domain_id}/predict-batch
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import shap
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import to_snake_case
from src.trainer import train_universal_domain
from src.universal import (
    DEFAULT_DOMAIN_ID,
    DomainRegistry,
    LoadedDomainBundle,
    humanize_column,
    inspect_dataset,
)


# ---------------------------------------------------------------------------
# Request & Response Schemas
# ---------------------------------------------------------------------------

class CustomerInput(BaseModel):
    """Strict V1 schema for the flagship Retail Banking domain."""

    credit_score: int = Field(default=650, ge=300, le=900)
    geography: Literal["France", "Germany", "Spain"] = "France"
    gender: Literal["Female", "Male"] = "Female"
    age: int = Field(default=40, ge=18, le=100)
    tenure: int = Field(default=5, ge=0, le=20)
    balance: float = Field(default=50000.0, ge=0.0)
    num_of_products: int = Field(default=1, ge=1, le=4)
    has_cr_card: int = Field(default=1, ge=0, le=1)
    is_active_member: int = Field(default=1, ge=0, le=1)
    estimated_salary: float = Field(default=75000.0, ge=0.0)


class ShapDriver(BaseModel):
    feature: str
    label: str = ""
    impact: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    domain_id: str = DEFAULT_DOMAIN_ID
    churn_probability: float
    risk_tier: Literal["Low", "Medium", "High"]
    will_churn: bool
    threshold_used: float
    top_drivers: list[ShapDriver]


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerInput]


class UniversalBatchRequest(BaseModel):
    records: list[dict[str, Any]] | None = None
    customers: list[dict[str, Any]] | None = None


class BatchPredictionResponse(BaseModel):
    domain_id: str = DEFAULT_DOMAIN_ID
    count: int
    high_risk_count: int
    predictions: list[PredictionResponse]


# ---------------------------------------------------------------------------
# Application & Domain Registry State
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Universal Customer Churn Workbench API",
    version="2.0.0",
    description=(
        "Multi-domain calibrated XGBoost churn risk scoring, automated CSV leakage "
        "inspection, on-device domain training, ROI thresholding, and SHAP attribution."
    ),
)

app.state.registry = DomainRegistry()
app.state.explainers = {}


def _get_registry() -> DomainRegistry:
    return app.state.registry


def _get_bundle_and_explainer(domain_id: str) -> tuple[LoadedDomainBundle, shap.TreeExplainer]:
    registry = _get_registry()
    try:
        bundle = registry.load_domain(domain_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=f"Domain '{domain_id}' not found.") from exc

    explainers: dict[str, shap.TreeExplainer] = app.state.explainers
    if domain_id not in explainers:
        explainers[domain_id] = shap.TreeExplainer(bundle.xgb_clf)
    return bundle, explainers[domain_id]


def _classify_risk_tier(
    prob: float, low_max: float, medium_max: float
) -> Literal["Low", "Medium", "High"]:
    if prob < low_max:
        return "Low"
    if prob < medium_max:
        return "Medium"
    return "High"


def _validate_and_prepare_records(
    raw_records: list[dict[str, Any]],
    input_schema: list[dict[str, Any]],
) -> pd.DataFrame:
    """Validate and normalize arbitrary domain records against domain_config['input_schema']."""
    normalized_rows: list[dict[str, Any]] = []

    for row_idx, record in enumerate(raw_records):
        snake_rec = {to_snake_case(str(k)): v for k, v in record.items()}
        clean_row: dict[str, Any] = {}

        for spec in input_schema:
            name = spec["name"]
            kind = spec["kind"]
            val = snake_rec.get(name, spec.get("default"))

            if val is None or (isinstance(val, float) and np.isnan(val)):
                val = spec.get("default")

            if kind == "numeric":
                try:
                    num_val = float(val)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Row {row_idx}: field '{name}' expects a number, got {val!r}.",
                    ) from exc
                if not np.isfinite(num_val):
                    raise HTTPException(
                        status_code=422,
                        detail=f"Row {row_idx}: field '{name}' must be finite.",
                    )
                clean_row[name] = int(round(num_val)) if spec.get("dtype") == "int" else num_val

            elif kind == "categorical":
                str_val = str(val).strip()
                allowed = [str(opt) for opt in spec.get("options", [])]
                if allowed and str_val not in allowed:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Row {row_idx}: field '{name}' value {str_val!r} not in allowed options {allowed}.",
                    )
                clean_row[name] = str_val

            else:  # binary
                clean_row[name] = val

        normalized_rows.append(clean_row)

    return pd.DataFrame(normalized_rows)


def _score_domain_dataframe(domain_id: str, df: pd.DataFrame) -> list[PredictionResponse]:
    bundle, explainer = _get_bundle_and_explainer(domain_id)
    cfg = bundle.config

    optimal_threshold = float(cfg["optimal_threshold"])
    low_max = float(cfg["risk_tiers"]["low_max"])
    medium_max = float(cfg["risk_tiers"]["medium_max"])
    feature_names = list(cfg["feature_names_out"])
    feature_labels: dict[str, str] = cfg.get("feature_labels", {})

    X_proc = bundle.preprocessor.transform(df)
    raw_probs = bundle.xgb_clf.predict_proba(X_proc)[:, 1]
    cal_probs = np.clip(bundle.calibrator.predict(raw_probs), 0.0, 1.0)
    shap_matrix = np.asarray(explainer.shap_values(X_proc), dtype=float)

    responses: list[PredictionResponse] = []
    for i, prob in enumerate(cal_probs):
        prob_val = round(float(prob), 4)
        row_shap = np.asarray(shap_matrix[i], dtype=float)
        top_idx = np.argsort(np.abs(row_shap))[::-1][:3]

        top_drivers = [
            ShapDriver(
                feature=feature_names[idx],
                label=feature_labels.get(feature_names[idx], humanize_column(feature_names[idx])),
                impact=round(float(row_shap[idx]), 4),
                direction="increases_risk" if float(row_shap[idx]) >= 0 else "decreases_risk",
            )
            for idx in top_idx
        ]

        responses.append(
            PredictionResponse(
                domain_id=domain_id,
                churn_probability=prob_val,
                risk_tier=_classify_risk_tier(prob_val, low_max, medium_max),
                will_churn=bool(prob_val >= optimal_threshold),
                threshold_used=optimal_threshold,
                top_drivers=top_drivers,
            )
        )
    return responses


async def _read_uploaded_csv(file: UploadFile) -> pd.DataFrame:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    try:
        return pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV file: {exc}") from exc


# Warm default domain on startup so V1 & initial page loads are instantaneous
_get_bundle_and_explainer(DEFAULT_DOMAIN_ID)


# ---------------------------------------------------------------------------
# Health & V1 Backward-Compatible Endpoints (Retail Banking)
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check() -> dict[str, Any]:
    registry = _get_registry()
    bundle, explainer = _get_bundle_and_explainer(DEFAULT_DOMAIN_ID)
    cfg = bundle.config
    domains = registry.list_domains()
    return {
        "status": "ok",
        "version": "2.0.0",
        "default_domain": DEFAULT_DOMAIN_ID,
        "registered_domains": [d["domain_id"] for d in domains],
        "optimal_threshold": float(cfg["optimal_threshold"]),
        "calibration_method": cfg.get("calibration_method", "isotonic"),
        "shap_enabled": explainer is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_single_default(customer: CustomerInput) -> PredictionResponse:
    df = pd.DataFrame([customer.model_dump()])
    return _score_domain_dataframe(DEFAULT_DOMAIN_ID, df)[0]


@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch_default(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    if not payload.customers:
        raise HTTPException(status_code=400, detail="customers list cannot be empty")
    df = pd.DataFrame([c.model_dump() for c in payload.customers])
    preds = _score_domain_dataframe(DEFAULT_DOMAIN_ID, df)
    high_risk = sum(1 for p in preds if p.will_churn)
    return BatchPredictionResponse(
        domain_id=DEFAULT_DOMAIN_ID,
        count=len(preds),
        high_risk_count=high_risk,
        predictions=preds,
    )


# ---------------------------------------------------------------------------
# V2 Multi-Domain Registry, Inspection, Training & Scoring Endpoints
# ---------------------------------------------------------------------------

@app.get("/domains")
def list_domains() -> dict[str, Any]:
    registry = _get_registry()
    return {
        "default_domain": DEFAULT_DOMAIN_ID,
        "domains": registry.list_domains(),
    }


@app.get("/domains/{domain_id}")
def get_domain_details(domain_id: str) -> dict[str, Any]:
    registry = _get_registry()
    try:
        return registry.get_domain_config(domain_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/domains/{domain_id}")
def delete_domain(domain_id: str) -> dict[str, Any]:
    if domain_id == DEFAULT_DOMAIN_ID:
        raise HTTPException(status_code=400, detail="Cannot delete built-in retail_banking domain.")

    registry = _get_registry()
    domain_dir = registry.domains_dir / domain_id
    if not domain_dir.exists():
        raise HTTPException(status_code=404, detail=f"Domain '{domain_id}' not found.")

    shutil.rmtree(domain_dir)
    registry.invalidate(domain_id)
    app.state.explainers.pop(domain_id, None)
    return {"status": "deleted", "domain_id": domain_id}


@app.post("/domains/inspect")
async def inspect_domain_csv(
    file: UploadFile = File(...),
    target_col: str = Form(...),
    positive_label: str | None = Form(default=None),
) -> dict[str, Any]:
    df = await _read_uploaded_csv(file)
    pos_clean = positive_label if (positive_label and positive_label.strip()) else None
    try:
        report = inspect_dataset(df, target_col=target_col, positive_label=pos_clean)
        return report.to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/domains/train")
async def train_new_domain(
    file: UploadFile = File(...),
    domain_name: str = Form(...),
    target_col: str = Form(...),
    positive_label: str | None = Form(default=None),
    selected_features_json: str | None = Form(default=None),
    value_column: str | None = Form(default=None),
    retention_cost: float = Form(default=15.0),
    saved_customer_value: float = Form(default=150.0),
    save_rate: float = Form(default=0.35),
    description: str = Form(default=""),
) -> dict[str, Any]:
    df = await _read_uploaded_csv(file)
    pos_clean = positive_label if (positive_label and positive_label.strip()) else None
    val_col_clean = value_column if (value_column and value_column.strip()) else None

    selected_features: list[str] | None = None
    if selected_features_json and selected_features_json.strip():
        try:
            parsed = json.loads(selected_features_json)
            if isinstance(parsed, list):
                selected_features = [str(x) for x in parsed]
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid selected_features_json: {exc}") from exc

    registry = _get_registry()
    try:
        cfg = train_universal_domain(
            df=df,
            domain_name=domain_name,
            target_col=target_col,
            positive_label=pos_clean,
            selected_features=selected_features,
            value_column=val_col_clean,
            retention_cost=retention_cost,
            saved_customer_value=saved_customer_value,
            save_rate=save_rate,
            description=description,
            domains_dir=registry.domains_dir,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    domain_id = cfg["domain_id"]
    registry.invalidate(domain_id)
    app.state.explainers.pop(domain_id, None)
    _get_bundle_and_explainer(domain_id)
    return cfg


@app.post("/domains/{domain_id}/predict", response_model=PredictionResponse)
def predict_domain_single(
    domain_id: str,
    payload: dict[str, Any] = Body(...),
) -> PredictionResponse:
    bundle, _ = _get_bundle_and_explainer(domain_id)
    record = payload["features"] if ("features" in payload and isinstance(payload["features"], dict)) else payload
    df = _validate_and_prepare_records([record], bundle.config["input_schema"])
    return _score_domain_dataframe(domain_id, df)[0]


@app.post("/domains/{domain_id}/predict-batch", response_model=BatchPredictionResponse)
def predict_domain_batch(
    domain_id: str,
    payload: UniversalBatchRequest,
) -> BatchPredictionResponse:
    bundle, _ = _get_bundle_and_explainer(domain_id)
    rows = payload.records if payload.records is not None else payload.customers
    if not rows:
        raise HTTPException(status_code=400, detail="records list cannot be empty.")

    df = _validate_and_prepare_records(rows, bundle.config["input_schema"])
    preds = _score_domain_dataframe(domain_id, df)
    high_risk = sum(1 for p in preds if p.will_churn)
    return BatchPredictionResponse(
        domain_id=domain_id,
        count=len(preds),
        high_risk_count=high_risk,
        predictions=preds,
    )
