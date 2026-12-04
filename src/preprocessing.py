import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SERVICE_COLS


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Cleans raw types and creates domain-specific churn features. """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Clean types
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"])
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

        # Billing & usage features
        df["charges_per_tenure"] = df["TotalCharges"] / (df["tenure"] + 1.0)
        df["charge_increase_ratio"] = df["MonthlyCharges"] / (df["charges_per_tenure"] + 1e-5)
        df["service_count"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)

        # High-signal retention & risk flags
        df["has_auto_pay"] = (
            df["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)
        )
        df["has_protection"] = (
            (df["OnlineSecurity"] == "Yes") | (df["TechSupport"] == "Yes")
        ).astype(int)
        df["fiber_no_support"] = (
            (df["InternetService"] == "Fiber optic") & (df["TechSupport"] == "No")
        ).astype(int)

        # Non-linear tenure buckets
        df["tenure_bucket"] = pd.cut(
            df["tenure"],
            bins=[-1, 6, 12, 24, 48, np.inf],
            labels=["0-6m", "6-12m", "12-24m", "24-48m", "48m+"],
        ).astype(str)

        return df


def build_preprocessor() -> Pipeline:
    """Returns a leak-free preprocessing pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineering", TelcoFeatureEngineer()),
            ("column_transform", column_transformer),
        ]
    )
    
