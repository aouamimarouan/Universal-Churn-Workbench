"""V2 Step 1: Unit tests for DomainRegistry and Automatic Leakage / ID Scanner."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.universal import (
    DEFAULT_DOMAIN_ID,
    DomainRegistry,
    inspect_dataset,
    parse_binary_target,
    slugify_domain,
)


def test_slugify_domain() -> None:
    assert slugify_domain("Spotify Streaming!") == "spotify_streaming"
    assert slugify_domain("  SaaS B2B - Enterprise ") == "saas_b2b_enterprise"


def test_registry_bootstraps_and_loads_retail_banking() -> None:
    registry = DomainRegistry()
    domains = registry.list_domains()
    assert len(domains) >= 1
    assert domains[0]["domain_id"] == DEFAULT_DOMAIN_ID
    assert domains[0]["display_name"] == "Retail Banking"
    assert len(domains[0]["input_schema"]) == 10

    bundle = registry.load_domain(DEFAULT_DOMAIN_ID)
    assert bundle.config["optimal_threshold"] == 0.21
    assert bundle.preprocessor is not None
    assert bundle.xgb_clf is not None
    assert bundle.calibrator is not None


def test_parse_binary_target_variants() -> None:
    s_yes_no = pd.Series(["No", "Yes", "No", "No", "Yes"])
    y1, pos1, neg1 = parse_binary_target(s_yes_no)
    assert pos1 == "Yes" and neg1 == "No"
    assert list(y1) == [0, 1, 0, 0, 1]

    s_text = pd.Series(["Active", "Cancelled", "Active", "Cancelled"])
    y2, pos2, neg2 = parse_binary_target(s_text)
    assert pos2 == "Cancelled" and neg2 == "Active"
    assert list(y2) == [0, 1, 0, 1]


def test_inspect_dataset_flags_ids_constants_and_numeric_leakage() -> None:
    rng = np.random.default_rng(42)
    n = 120
    y = rng.choice([0, 1], size=n, p=[0.78, 0.22])
    # Post-event leak matching target on 119/120 rows (like Complain)
    complain_leak = y.copy()
    complain_leak[0] = 1 - complain_leak[0]

    df = pd.DataFrame(
        {
            "RowNumber": np.arange(1, n + 1),
            "CustomerId": np.arange(10000, 10000 + n),
            "Email": [f"user{i}@example.com" for i in range(n)],
            "ConstantCol": ["same"] * n,
            "Complain": complain_leak,
            "MonthlyFee": rng.uniform(9.99, 49.99, size=n).round(2),
            "MinutesStreamed": rng.integers(20, 1500, size=n),
            "PlanTier": rng.choice(["Free", "Standard", "Premium"], size=n),
            "AutoPay": rng.choice([0, 1], size=n),
            "Churned": np.where(y == 1, "Yes", "No"),
        }
    )

    report = inspect_dataset(df, target_col="Churned")
    assert report.row_count == n
    assert report.positive_label == "Yes"
    assert report.suggested_value_col == "monthly_fee"

    by_name = {c.name: c for c in report.columns}
    assert by_name["row_number"].drop_reason == "identifier"
    assert by_name["customer_id"].drop_reason == "identifier"
    assert by_name["email"].drop_reason == "identifier"
    assert by_name["constant_col"].drop_reason == "constant_or_empty"
    assert by_name["complain"].drop_reason == "suspected_leakage"
    assert by_name["complain"].single_feature_auc is not None
    assert by_name["complain"].single_feature_auc >= 0.95

    assert set(report.kept_features) == {"monthly_fee", "minutes_streamed", "plan_tier", "auto_pay"}
    assert by_name["plan_tier"].kind == "categorical"
    assert by_name["auto_pay"].kind == "binary"
    assert by_name["monthly_fee"].kind == "numeric"


def test_inspect_dataset_flags_categorical_post_event_leakage() -> None:
    rng = np.random.default_rng(7)
    n = 150
    y = rng.choice([0, 1], size=n, p=[0.75, 0.25])
    exit_reason = np.where(
        y == 1,
        rng.choice(["Too Expensive", "Missing Songs"], size=n),
        "Still Subscribed",
    )

    df = pd.DataFrame(
        {
            "DaysInactive": rng.integers(0, 30, size=n),
            "ExitSurveyReason": exit_reason,
            "Cancelled": y,
        }
    )

    report = inspect_dataset(df, target_col="Cancelled")
    by_name = {c.name: c for c in report.columns}
    assert by_name["exit_survey_reason"].drop_reason == "suspected_leakage"
    assert "days_inactive" in report.kept_features
    assert "exit_survey_reason" not in report.kept_features
