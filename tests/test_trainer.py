"""V2 Step 2: End-to-end tests for the Universal Auto-Trainer and Spotify sample dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.trainer import train_universal_domain
from src.universal import DomainRegistry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPOTIFY_HIST_PATH = PROJECT_ROOT / "data" / "samples" / "spotify_churn_historical.csv"
SPOTIFY_BATCH_PATH = PROJECT_ROOT / "data" / "samples" / "spotify_batch_test.csv"


def test_train_universal_domain_on_spotify_sample(tmp_path: Path) -> None:
    df = pd.read_csv(SPOTIFY_HIST_PATH)
    cfg = train_universal_domain(
        df=df,
        domain_name="Spotify Streaming",
        target_col="cancelled",
        retention_cost=4.0,
        saved_customer_value=60.0,
        save_rate=0.35,
        domains_dir=tmp_path,
    )

    assert cfg["domain_id"] == "spotify_streaming"
    assert cfg["display_name"] == "Spotify Streaming"
    assert cfg["positive_label"] == "Yes"
    assert cfg["value_column"] == "monthly_fee"

    # Verify ID and post-event leakage columns were automatically excluded
    kept_names = {field["name"] for field in cfg["input_schema"]}
    assert "subscriber_id" not in kept_names
    assert "exit_survey_submitted" not in kept_names
    assert "days_since_last_play" in kept_names
    assert "subscription_plan" in kept_names
    assert "offline_downloads" in kept_names

    # Honest pre-churn test performance (strong signal, not 0.999 leakage)
    metrics = cfg["test_metrics"]
    assert 0.72 <= metrics["roc_auc"] <= 0.96
    assert metrics["brier_score"] <= metrics["brier_raw_val"]
    assert 0.05 <= cfg["optimal_threshold"] <= 0.90
    assert len(cfg["global_shap_drivers"]) >= 5

    # Verify DomainRegistry loads artifacts cleanly and scores the 25-row Spotify batch CSV
    registry = DomainRegistry(domains_dir=tmp_path)
    bundle = registry.load_domain("spotify_streaming")

    batch_df = pd.read_csv(SPOTIFY_BATCH_PATH)
    X_proc = bundle.preprocessor.transform(batch_df)
    raw_probs = bundle.xgb_clf.predict_proba(X_proc)[:, 1]
    cal_probs = np.clip(bundle.calibrator.predict(raw_probs), 0.0, 1.0)

    assert len(cal_probs) == 25
    assert not np.isnan(cal_probs).any()
    assert (cal_probs >= 0.0).all() and (cal_probs <= 1.0).all()


def test_train_universal_domain_rejects_tiny_dataset(tmp_path: Path) -> None:
    tiny = pd.DataFrame(
        {
            "monthly_fee": [10.0, 20.0, 10.0, 20.0],
            "cancelled": ["No", "Yes", "No", "Yes"],
        }
    )
    with pytest.raises(ValueError, match="at least 60 valid rows"):
        train_universal_domain(
            df=tiny,
            domain_name="Tiny Test",
            target_col="cancelled",
            domains_dir=tmp_path,
        )
