"""Phase 7: FastAPI inference service for Bank Customer Churn.

Loads OS-independent artifacts exported from Google Colab:
- models/preprocessor.joblib (ChurnFeatureEngineer + ColumnTransformer)
- models/xgb_model.ubj       (Trained XGBoost classifier in Universal Binary JSON)
- models/calibrator.joblib   (Fitted Isotonic/Sigmoid probability calibrator)
- models/threshold_config.json

Exposes:
- GET  /health        -> service health, ROI threshold, and SHAP status
- POST /predict       -> single-customer churn probability, risk tier, and top 3 SHAP drivers
- POST /predict-batch -> batch scoring for multiple customers
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgb_model.ubj"
CALIBRATOR_PATH = MODELS_DIR / "calibrator.joblib"
CONFIG_PATH = MODELS_DIR / "threshold_config.json"


class CustomerInput(BaseModel):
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
    impact: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    churn_probability: float
    risk_tier: Literal["Low", "Medium", "High"]
    will_churn: bool
    threshold_used: float
    top_drivers: list[ShapDriver]


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerInput]


class BatchPredictionResponse(BaseModel):
    count: int
    high_risk_count: int
    predictions: list[PredictionResponse]


def _classify_risk_tier(
    prob: float, low_max: float, medium_max: float
) -> Literal["Low", "Medium", "High"]:
    if prob < low_max:
        return "Low"
    if prob < medium_max:
        return "Medium"
    return "High"


app = FastAPI(
    title="Bank Customer Churn Prediction API",
    version="1.0.0",
    description="Calibrated XGBoost churn risk scoring with ROI thresholding and SHAP drivers.",
)

# Validate and load OS-independent artifacts once at startup
required_files = [PREPROCESSOR_PATH, XGB_MODEL_PATH, CALIBRATOR_PATH, CONFIG_PATH]
missing_files = [p.name for p in required_files if not p.exists()]
if missing_files:
    raise RuntimeError(
        f"Missing model artifacts in {MODELS_DIR}: {missing_files}. "
        "Export preprocessor.joblib, xgb_model.ubj, calibrator.joblib, and threshold_config.json."
    )

preprocessor = joblib.load(PREPROCESSOR_PATH)
calibrator = joblib.load(CALIBRATOR_PATH)

xgb_clf = xgb.XGBClassifier()
xgb_clf.load_model(XGB_MODEL_PATH)

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    threshold_config = json.load(f)

OPTIMAL_THRESHOLD = float(threshold_config["optimal_threshold"])
LOW_MAX = float(threshold_config["risk_tiers"]["low_max"])
MEDIUM_MAX = float(threshold_config["risk_tiers"]["medium_max"])
FEATURE_NAMES = list(threshold_config["feature_names_out"])
EXPLAINER = shap.TreeExplainer(xgb_clf)


def _predict_dataframe(df: pd.DataFrame) -> list[PredictionResponse]:
    X_proc = preprocessor.transform(df)
    raw_probs = xgb_clf.predict_proba(X_proc)[:, 1]
    cal_probs = np.clip(calibrator.predict(raw_probs), 0.0, 1.0)
    shap_matrix = EXPLAINER.shap_values(X_proc)

    responses: list[PredictionResponse] = []
    for i, prob in enumerate(cal_probs):
        prob_val = round(float(prob), 4)
        row_shap = np.asarray(shap_matrix[i], dtype=float)
        top_idx = np.argsort(np.abs(row_shap))[::-1][:3]

        top_drivers = [
            ShapDriver(
                feature=FEATURE_NAMES[idx],
                impact=round(float(row_shap[idx]), 4),
                direction="increases_risk" if float(row_shap[idx]) >= 0 else "decreases_risk",
            )
            for idx in top_idx
        ]

        responses.append(
            PredictionResponse(
                churn_probability=prob_val,
                risk_tier=_classify_risk_tier(prob_val, LOW_MAX, MEDIUM_MAX),
                will_churn=bool(prob_val >= OPTIMAL_THRESHOLD),
                threshold_used=OPTIMAL_THRESHOLD,
                top_drivers=top_drivers,
            )
        )
    return responses


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "optimal_threshold": OPTIMAL_THRESHOLD,
        "calibration_method": threshold_config.get("calibration_method", "isotonic"),
        "shap_enabled": EXPLAINER is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_single(customer: CustomerInput) -> PredictionResponse:
    df = pd.DataFrame([customer.model_dump()])
    return _predict_dataframe(df)[0]


@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    if not payload.customers:
        raise HTTPException(status_code=400, detail="customers list cannot be empty")
    df = pd.DataFrame([c.model_dump() for c in payload.customers])
    preds = _predict_dataframe(df)
    high_risk = sum(1 for p in preds if p.will_churn)
    return BatchPredictionResponse(
        count=len(preds),
        high_risk_count=high_risk,
        predictions=preds,
    )
