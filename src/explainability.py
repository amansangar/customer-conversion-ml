"""Model-specific explainability helpers."""

from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline


def get_original_feature_name(encoded_feature: str, original_columns: list[str]) -> str:
    """Map an encoded feature name back to its source feature when possible."""
    if encoded_feature in original_columns:
        return encoded_feature
    for column in sorted(original_columns, key=len, reverse=True):
        if encoded_feature.startswith(f"{column}_"):
            return column
    return encoded_feature


def model_feature_importance(
    model: Pipeline,
    original_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return encoded and original-feature importances for supported models."""
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        empty = pd.DataFrame(
            columns=["feature", "importance", "original_feature"],
        )
        return empty, pd.DataFrame(columns=["feature", "importance"])

    preprocessor = model.named_steps["preprocessor"]
    encoded_features = preprocessor.get_feature_names_out()
    encoded_df = pd.DataFrame(
        {
            "feature": encoded_features,
            "importance": estimator.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    encoded_df["original_feature"] = encoded_df["feature"].map(
        lambda feature: get_original_feature_name(str(feature), original_columns)
    )
    original_df = (
        encoded_df.groupby("original_feature", as_index=False)["importance"]
        .sum()
        .rename(columns={"original_feature": "feature"})
        .sort_values("importance", ascending=False)
    )
    return encoded_df, original_df
