"""Phase 3: Leakage-free feature engineering and preprocessing pipeline.

Shared identically between Google Colab (training/export) and Local PC (FastAPI inference)
so joblib serialization has zero train-serve skew.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "exited"

# Columns dropped based on Phase 2 EDA & Leakage Audit:
# - Identifiers: row_number, customer_id, surname
# - Post-event target leakage (99.86% match with exited): complain
# - Post-complaint / contradictory synthetic noise: satisfaction_score, card_type, points_earned
DROPPED_COLS = [
    "row_number",
    "customer_id",
    "surname",
    "complain",
    "satisfaction_score",
    "card_type",
    "points_earned",
]

RAW_FEATURE_COLS = [
    "credit_score",
    "geography",
    "gender",
    "age",
    "tenure",
    "balance",
    "num_of_products",
    "has_cr_card",
    "is_active_member",
    "estimated_salary",
]

ENGINEERED_COLS = [
    "balance_to_salary",
    "tenure_by_age",
    "products_per_tenure",
    "is_zero_balance",
]

NUMERIC_COLS = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "num_of_products",
    "estimated_salary",
    "balance_to_salary",
    "tenure_by_age",
    "products_per_tenure",
]

BINARY_COLS = [
    "has_cr_card",
    "is_active_member",
    "is_zero_balance",
]

CATEGORICAL_COLS = [
    "geography",
    "gender",
]


def to_snake_case(name: str) -> str:
    """Standardize CamelCase or space-separated column names to snake_case."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name.strip())
    return re.sub(r"[\s_]+", "_", s).lower()


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to snake_case and drop IDs, leakage, and synthetic noise."""
    cleaned = df.rename(columns=to_snake_case).copy()
    cols_to_drop = [c for c in DROPPED_COLS if c in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)
    return cleaned


def make_stratified_splits(
    df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split cleaned data into 70% Train, 15% Validation, and 15% Test (stratified)."""
    cleaned = clean_raw_dataframe(df)
    X = cleaned[RAW_FEATURE_COLS].copy()
    y = cleaned[TARGET_COL].astype(int).copy()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add leakage-free banking domain ratios and flags inside the sklearn Pipeline."""

    def fit(self, X: pd.DataFrame, y: Iterable | None = None) -> "ChurnFeatureEngineer":
        df = self._normalize_input(X)
        self.feature_names_in_ = np.asarray(df.columns, dtype=object)
        self.n_features_in_ = df.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._normalize_input(X)

        balance = pd.to_numeric(df["balance"], errors="coerce").fillna(0.0)
        salary = pd.to_numeric(df["estimated_salary"], errors="coerce").fillna(0.0)
        tenure = pd.to_numeric(df["tenure"], errors="coerce").fillna(0.0)
        age = pd.to_numeric(df["age"], errors="coerce").fillna(18.0)
        products = pd.to_numeric(df["num_of_products"], errors="coerce").fillna(1.0)

        # Safe denominators prevent division-by-zero (e.g. tenure == 0 or salary == 0)
        df["balance_to_salary"] = balance / np.maximum(salary, 1.0)
        df["tenure_by_age"] = tenure / np.maximum(age, 18.0)
        df["products_per_tenure"] = products / np.maximum(tenure + 1.0, 1.0)
        df["is_zero_balance"] = (balance == 0.0).astype(int)

        return df[RAW_FEATURE_COLS + ENGINEERED_COLS]

    def get_feature_names_out(
        self, input_features: Iterable[str] | None = None
    ) -> np.ndarray:
        return np.asarray(RAW_FEATURE_COLS + ENGINEERED_COLS, dtype=object)

    @staticmethod
    def _normalize_input(X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=RAW_FEATURE_COLS)
        df = X.rename(columns=to_snake_case).copy()
        missing = [c for c in RAW_FEATURE_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")
        return df[RAW_FEATURE_COLS].copy()


def build_preprocessor() -> Pipeline:
    """Build the complete leakage-free feature engineering + ColumnTransformer pipeline."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("bin", binary_pipe, BINARY_COLS),
            ("cat", categorical_pipe, CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineer", ChurnFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )
