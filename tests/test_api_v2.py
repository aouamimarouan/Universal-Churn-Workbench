"""V2 Step 3: Multi-domain FastAPI HTTP integration tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import app
from src.universal import DEFAULT_DOMAIN_ID, DomainRegistry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPOTIFY_HIST_PATH = PROJECT_ROOT / "data" / "samples" / "spotify_churn_historical.csv"
SPOTIFY_BATCH_PATH = PROJECT_ROOT / "data" / "samples" / "spotify_batch_test.csv"


@pytest.fixture()
def isolated_client(tmp_path: Path):
    """Run API tests against an isolated domains directory seeded with retail_banking."""
    orig_registry = app.state.registry
    orig_explainers = dict(app.state.explainers)

    app.state.registry = DomainRegistry(domains_dir=tmp_path)
    app.state.explainers = {}
    try:
        yield TestClient(app)
    finally:
        app.state.registry = orig_registry
        app.state.explainers = orig_explainers


def test_domains_listing_and_builtin_protection(isolated_client: TestClient) -> None:
    resp = isolated_client.get("/domains")
    assert resp.status_code == 200
    body = resp.json()
    assert body["default_domain"] == DEFAULT_DOMAIN_ID
    assert any(d["domain_id"] == DEFAULT_DOMAIN_ID for d in body["domains"])

    detail = isolated_client.get(f"/domains/{DEFAULT_DOMAIN_ID}")
    assert detail.status_code == 200
    assert detail.json()["display_name"] == "Retail Banking"

    missing = isolated_client.get("/domains/does_not_exist")
    assert missing.status_code == 404

    protected = isolated_client.delete(f"/domains/{DEFAULT_DOMAIN_ID}")
    assert protected.status_code == 400


def test_inspect_spotify_csv_endpoint(isolated_client: TestClient) -> None:
    with open(SPOTIFY_HIST_PATH, "rb") as f:
        resp = isolated_client.post(
            "/domains/inspect",
            files={"file": ("spotify_churn_historical.csv", f, "text/csv")},
            data={"target_col": "cancelled"},
        )
    assert resp.status_code == 200
    report = resp.json()
    assert report["row_count"] == 1500
    assert report["positive_label"] == "Yes"
    assert report["suggested_value_col"] == "monthly_fee"
    assert any("subscriber_id" in w for w in report["id_warnings"])
    assert any("exit_survey_submitted" in w for w in report["leakage_warnings"])


def test_train_predict_batch_and_delete_spotify_domain(isolated_client: TestClient) -> None:
    # 1. Train Spotify domain over HTTP
    with open(SPOTIFY_HIST_PATH, "rb") as f:
        train_resp = isolated_client.post(
            "/domains/train",
            files={"file": ("spotify_churn_historical.csv", f, "text/csv")},
            data={
                "domain_name": "Spotify Streaming",
                "target_col": "cancelled",
                "retention_cost": "4.0",
                "saved_customer_value": "60.0",
                "save_rate": "0.35",
            },
        )
    assert train_resp.status_code == 200
    cfg = train_resp.json()
    assert cfg["domain_id"] == "spotify_streaming"

    # Confirm newly trained domain appears in /domains
    listed_ids = [d["domain_id"] for d in isolated_client.get("/domains").json()["domains"]]
    assert "spotify_streaming" in listed_ids

    # 2. Score single Spotify subscriber
    single_resp = isolated_client.post(
        "/domains/spotify_streaming/predict",
        json={
            "subscription_plan": "Individual",
            "country": "US",
            "monthly_fee": 11.99,
            "months_subscribed": 2,
            "minutes_streamed_30d": 95,
            "days_since_last_play": 24,
            "skip_rate": 0.62,
            "playlists_created": 0,
            "payment_failures_90d": 2,
            "offline_downloads": "No",
        },
    )
    assert single_resp.status_code == 200
    pred = single_resp.json()
    assert pred["domain_id"] == "spotify_streaming"
    assert 0.0 <= pred["churn_probability"] <= 1.0
    assert pred["will_churn"] is True
    assert len(pred["top_drivers"]) == 3
    assert all(d["label"] != "" for d in pred["top_drivers"])

    # Invalid category option rejected cleanly with 422
    bad_cat = isolated_client.post(
        "/domains/spotify_streaming/predict",
        json={"subscription_plan": "NonExistentPlan"},
    )
    assert bad_cat.status_code == 422

    # 3. Score 25-account Spotify batch CSV over HTTP
    batch_df = pd.read_csv(SPOTIFY_BATCH_PATH)
    batch_resp = isolated_client.post(
        "/domains/spotify_streaming/predict-batch",
        json={"records": batch_df.to_dict(orient="records")},
    )
    assert batch_resp.status_code == 200
    batch_body = batch_resp.json()
    assert batch_body["domain_id"] == "spotify_streaming"
    assert batch_body["count"] == 25
    assert len(batch_body["predictions"]) == 25

    # 4. Delete custom domain cleanly
    del_resp = isolated_client.delete("/domains/spotify_streaming")
    assert del_resp.status_code == 200
    assert isolated_client.get("/domains/spotify_streaming").status_code == 404
