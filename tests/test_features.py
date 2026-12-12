"""Phase 8: Unit tests for leakage-free preprocessing and feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import (
    ChurnFeatureEngineer,
    RAW_FEATURE_COLS,
    build_preprocessor,
    clean_raw_dataframe,
    to_snake_case,
)


def test_to_snake_case_standardization() -> None:
    assert to_snake_case("CreditScore") == "credit_score"
    assert to_snake_case("NumOfProducts") == "num_of_products"
    assert to_snake_case("HasCrCard") == "has_cr_card"
    assert to_snake_case("IsActiveMember") == "is_active_member"
    assert to_snake_case("Satisfaction Score") == "satisfaction_score"
    assert to_snake_case("Card Type") == "card_type"
    assert to_snake_case("Points Earned") == "points_earned"


def test_clean_raw_dataframe_drops_leakage_and_ids() -> None:
    raw = pd.DataFrame(
        [
            {
                "RowNumber": 1,
                "CustomerId": 15634602,
                "Surname": "Hargrave",
                "CreditScore": 619,
                "Geography": "France",
                "Gender": "Female",
                "Age": 42,
                "Tenure": 2,
                "Balance": 0.0,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 101348.88,
                "Exited": 1,
                "Complain": 1,
                "Satisfaction Score": 2,
                "Card Type": "DIAMOND",
                "Points Earned": 464,
            }
        ]
    )
    cleaned = clean_raw_dataframe(raw)

    for forbidden in [
        "row_number",
        "customer_id",
        "surname",
        "complain",
        "satisfaction_score",
        "card_type",
        "points_earned",
    ]:
        assert forbidden not in cleaned.columns

    assert list(cleaned.columns) == RAW_FEATURE_COLS + ["exited"]


def test_feature_engineer_zero_division_guards() -> None:
    """Verify zero balance, zero tenure, and zero salary produce finite values."""
    df = pd.DataFrame(
        [
            {
                "credit_score": 650,
                "geography": "France",
                "gender": "Male",
                "age": 18,
                "tenure": 0,
                "balance": 0.0,
                "num_of_products": 2,
                "has_cr_card": 0,
                "is_active_member": 1,
                "estimated_salary": 0.0,
            }
        ]
    )
    fe = ChurnFeatureEngineer().fit(df)
    out = fe.transform(df)

    assert out.loc[0, "is_zero_balance"] == 1
    assert out.loc[0, "products_per_tenure"] == 2.0  # 2 / (0 + 1)
    assert out.loc[0, "balance_to_salary"] == 0.0
    assert out.loc[0, "tenure_by_age"] == 0.0
    assert not out.isna().any().any()


def test_preprocessor_output_shape_and_unseen_category() -> None:
    train_df = pd.DataFrame(
        [
            {
                "credit_score": 619,
                "geography": "France",
                "gender": "Female",
                "age": 42,
                "tenure": 2,
                "balance": 0.0,
                "num_of_products": 1,
                "has_cr_card": 1,
                "is_active_member": 1,
                "estimated_salary": 101348.88,
            },
            {
                "credit_score": 502,
                "geography": "Germany",
                "gender": "Male",
                "age": 48,
                "tenure": 8,
                "balance": 159660.80,
                "num_of_products": 3,
                "has_cr_card": 1,
                "is_active_member": 0,
                "estimated_salary": 113931.57,
            },
            {
                "credit_score": 685,
                "geography": "Spain",
                "gender": "Male",
                "age": 31,
                "tenure": 4,
                "balance": 75000.0,
                "num_of_products": 2,
                "has_cr_card": 0,
                "is_active_member": 1,
                "estimated_salary": 65000.0,
            },
        ]
    )
    prep = build_preprocessor().fit(train_df)
    feature_names = list(prep.get_feature_names_out())
    assert len(feature_names) == 17

    # Unseen category in raw transform should encode cleanly to 0s without raising
    unseen_df = train_df.iloc[[0]].copy()
    unseen_df["geography"] = "UnseenCountry"
    X_unseen = prep.transform(unseen_df)
    assert X_unseen.shape == (1, 17)
    assert not np.isnan(X_unseen).any()
    assert not np.isinf(X_unseen).any()
