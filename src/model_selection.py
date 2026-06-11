"""Validation-first model selection helpers."""

from __future__ import annotations

import pandas as pd


def selected_thresholds_frame(threshold_results: pd.DataFrame) -> pd.DataFrame:
    """Return one validation-selected threshold row per model."""
    sort_columns = ["model", "f1", "precision", "recall"]
    ascending = [True, False, False, False]
    if "roc_auc" in threshold_results.columns:
        sort_columns.insert(2, "roc_auc")
        ascending.insert(2, False)

    return (
        threshold_results.sort_values(by=sort_columns, ascending=ascending)
        .groupby("model", as_index=False)
        .first()
        .sort_values(
            [column for column in ["f1", "roc_auc"] if column in threshold_results],
            ascending=False,
        )
        .reset_index(drop=True)
    )


def selected_business_thresholds_frame(
    business_threshold_results: pd.DataFrame,
) -> pd.DataFrame:
    """Return one business-value-selected threshold row per model."""
    return (
        business_threshold_results.sort_values(
            by=["model", "estimated_net_value", "f1", "precision"],
            ascending=[True, False, False, False],
        )
        .groupby("model", as_index=False)
        .first()
        .sort_values("estimated_net_value", ascending=False)
        .reset_index(drop=True)
    )


def select_best_model_by_validation(
    threshold_results: pd.DataFrame,
) -> tuple[str, float, pd.DataFrame]:
    """Select the final model from validation threshold tuning, not test results."""
    selected = selected_thresholds_frame(threshold_results)
    if selected.empty:
        raise ValueError("No validation threshold results are available for selection.")

    selected = selected.copy()
    selected["selection_metric"] = "validation_f1"
    selected["selection_rank"] = range(1, len(selected) + 1)
    best = selected.iloc[0]
    return str(best["model"]), float(best["threshold"]), selected


def add_validation_selection_columns(
    metrics_df: pd.DataFrame,
    selected_thresholds: pd.DataFrame,
    best_model_name: str,
) -> pd.DataFrame:
    """Annotate final test metrics with validation/CV selection context."""
    selected_thresholds = selected_thresholds.copy()
    if "roc_auc" not in selected_thresholds.columns:
        selected_thresholds["roc_auc"] = pd.NA
    validation_columns = selected_thresholds[
        ["model", "f1", "roc_auc", "selection_rank", "selection_metric"]
    ].rename(
        columns={
            "f1": "validation_f1",
            "roc_auc": "validation_roc_auc",
        }
    )
    merged = metrics_df.merge(validation_columns, on="model", how="left")
    merged["selected_by_validation"] = merged["model"] == best_model_name
    return merged.sort_values(
        ["selected_by_validation", "validation_f1", "f1", "roc_auc"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
