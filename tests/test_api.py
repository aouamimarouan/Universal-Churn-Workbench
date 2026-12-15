"""Phase 8: Automated FastAPI schema, edge-case, and artifact parity tests."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient

from app.api import app
from src.features import RAW_FEATURE_COLS, to_snake_case

client = TestClient(app)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["optimal_threshold"] == 0.21
    assert data["calibration_method"] == "isotonic"
    assert data["shap_enabled"] is True


def test_predict_high_risk_customer_schema_and_shap() -> None:
    payload = {
        "credit_score": 502,
        "geography": "Germany",
        "gender": "Female",
        "age": 48,
        "tenure": 8,
        "balance": 159660.80,
        "num_of_products": 3,
        "has_cr_card": 1,
        "is_active_member": 0,
        "estimated_salary": 113931.57,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["risk_tier"] == "High"
    assert data["will_churn"] is True
    assert data["threshold_used"] == 0.21
    assert len(data["top_drivers"]) == 3
    for driver in data["top_drivers"]:
        assert isinstance(driver["feature"], str)
        assert isinstance(driver["impact"], float)
        assert driver["direction"] in {"increases_risk", "decreases_risk"}


def test_predict_edge_case_zero_balance_zero_tenure_zero_salary() -> None:
    """Ensure zero balance, zero tenure, and zero salary never trigger division-by-zero."""
    payload = {
        "credit_score": 650,
        "geography": "France",
        "gender": "Male",
        "age": 30,
        "tenure": 0,
        "balance": 0.0,
        "num_of_products": 2,
        "has_cr_card": 0,
        "is_active_member": 1,
        "estimated_salary": 0.0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["risk_tier"] == "Low"
    assert data["will_churn"] is False


def test_predict_missing_optional_fields_uses_defaults() -> None:
    """Partial payloads should fall back cleanly to Pydantic defaults."""
    resp = client.post("/predict", json={"geography": "Germany", "age": 52})
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert len(data["top_drivers"]) == 3


def test_predict_rejects_invalid_inputs() -> None:
    # Negative balance
    bad_balance = client.post("/predict", json={"balance": -100.0})
    assert bad_balance.status_code == 422

    # Unsupported market outside training domain
    bad_geo = client.post("/predict", json={"geography": "Atlantis"})
    assert bad_geo.status_code == 422

    # Out-of-range age
    bad_age = client.post("/predict", json={"age": 12})
    assert bad_age.status_code == 422


def test_predict_batch_and_empty_list_guard() -> None:
    empty_resp = client.post("/predict-batch", json={"customers": []})
    assert empty_resp.status_code == 400

    sample_csv = PROJECT_ROOT / "data" / "samples" / "sample_customers_batch.csv"
    df = pd.read_csv(sample_csv).rename(columns=to_snake_case)
    records = df[RAW_FEATURE_COLS].to_dict(orient="records")

    resp = client.post("/predict-batch", json={"customers": records})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 25
    assert len(data["predictions"]) == 25
    assert 0 < data["high_risk_count"] < 25


def test_pipeline_joblib_matches_api_prediction() -> None:
    """Confirm models/pipeline.joblib deserializes cleanly and matches API output."""
    pipe = joblib.load(PROJECT_ROOT / "models" / "pipeline.joblib")
    sample = {
        "credit_score": 642,
        "geography": "Spain",
        "gender": "Male",
        "age": 43,
        "tenure": 5,
        "balance": 112400.0,
        "num_of_products": 1,
        "has_cr_card": 1,
        "is_active_member": 0,
        "estimated_salary": 84120.90,
    }
    pipe_prob = round(float(pipe.predict_proba(pd.DataFrame([sample]))[0, 1]), 4)
    api_prob = client.post("/predict", json=sample).json()["churn_probability"]
    assert pipe_prob == api_prob
