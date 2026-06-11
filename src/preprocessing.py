"""Preprocessing pipeline construction."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_columns_by_type(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split dataframe columns into numerical and categorical groups."""
    numerical_columns = features.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numerical_columns
    ]
    return numerical_columns, categorical_columns


def create_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Create a ColumnTransformer for numerical and categorical features."""
    numerical_columns, categorical_columns = split_columns_by_type(features)

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
