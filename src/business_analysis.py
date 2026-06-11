"""Business interpretation, lead ranking, and fairness slice analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COST_PER_CONTACT, VALUE_PER_CONVERSION


def lead_prioritisation_analysis(
    y_true: pd.Series,
    y_score: np.ndarray,
    cost_per_contact: float = COST_PER_CONTACT,
    value_per_conversion: float = VALUE_PER_CONVERSION,
) -> pd.DataFrame:
    """Simulate contacting top-ranked customers by predicted conversion probability."""
    ranked = pd.DataFrame(
        {
            "actual": y_true.to_numpy(),
            "score": y_score,
        }
    ).sort_values("score", ascending=False)

    overall_conversion_rate = float(ranked["actual"].mean())
    rows: list[dict[str, float | int | str]] = []

    for label, share in [
        ("top_10_percent", 0.10),
        ("top_20_percent", 0.20),
        ("top_30_percent", 0.30),
        ("all_customers", 1.00),
    ]:
        contacts = int(np.ceil(len(ranked) * share))
        selected = ranked.head(contacts)
        conversions = int(selected["actual"].sum())
        conversion_rate = float(selected["actual"].mean())
        expected_random_conversions = contacts * overall_conversion_rate
        net_value = conversions * value_per_conversion - contacts * cost_per_contact
        random_net_value = (
            expected_random_conversions * value_per_conversion
            - contacts * cost_per_contact
        )

        rows.append(
            {
                "segment": label,
                "contact_share": share,
                "customers_contacted": contacts,
                "actual_conversions": conversions,
                "actual_conversion_rate": conversion_rate,
                "overall_test_conversion_rate": overall_conversion_rate,
                "lift_vs_overall": (
                    conversion_rate / overall_conversion_rate
                    if overall_conversion_rate
                    else np.nan
                ),
                "cost_per_contact": cost_per_contact,
                "value_per_conversion": value_per_conversion,
                "estimated_contact_cost": contacts * cost_per_contact,
                "estimated_conversion_value": conversions * value_per_conversion,
                "estimated_net_value": net_value,
                "expected_random_conversions": expected_random_conversions,
                "estimated_random_net_value": random_net_value,
                "estimated_net_value_vs_random": net_value - random_net_value,
            }
        )

    return pd.DataFrame(rows)


def business_threshold_tuning_for_model(
    model_name: str,
    y_true: pd.Series,
    y_score: np.ndarray,
    thresholds: np.ndarray,
    cost_per_contact: float = COST_PER_CONTACT,
    value_per_conversion: float = VALUE_PER_CONVERSION,
) -> pd.DataFrame:
    """Tune a probability threshold for estimated campaign net value."""
    rows: list[dict[str, float | int | str]] = []
    actual = y_true.to_numpy()

    for threshold in thresholds:
        predicted = (y_score >= threshold).astype(int)
        contacts = int(predicted.sum())
        conversions = int(((actual == 1) & (predicted == 1)).sum())
        total_actual_conversions = int(actual.sum())
        false_positives = int(((actual == 0) & (predicted == 1)).sum())
        false_negatives = int(((actual == 1) & (predicted == 0)).sum())
        precision_denominator = conversions + false_positives
        recall_denominator = conversions + false_negatives
        precision = (
            conversions / precision_denominator if precision_denominator else 0.0
        )
        recall = conversions / recall_denominator if recall_denominator else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        net_value = conversions * value_per_conversion - contacts * cost_per_contact

        rows.append(
            {
                "model": model_name,
                "threshold": float(threshold),
                "customers_contacted": contacts,
                "actual_conversions": conversions,
                "actual_conversion_rate": conversions / contacts if contacts else 0.0,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "coverage_of_actual_conversions": (
                    conversions / total_actual_conversions
                    if total_actual_conversions
                    else np.nan
                ),
                "estimated_contact_cost": contacts * cost_per_contact,
                "estimated_conversion_value": conversions * value_per_conversion,
                "estimated_net_value": net_value,
            }
        )

    return pd.DataFrame(rows)


def select_business_thresholds(
    business_threshold_results: pd.DataFrame,
) -> dict[str, float]:
    """Select the best threshold per model by estimated net value."""
    selected = (
        business_threshold_results.sort_values(
            by=["model", "estimated_net_value", "f1", "precision"],
            ascending=[True, False, False, False],
        )
        .groupby("model", as_index=False)
        .first()
    )
    return {
        str(row["model"]): float(row["threshold"]) for _, row in selected.iterrows()
    }


def fairness_slice_analysis(
    X_test: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """Create simple diagnostic slice metrics for age and available demographics."""
    analysis_frame = X_test.copy()
    analysis_frame["actual"] = y_true.to_numpy()
    analysis_frame["predicted"] = y_pred

    slices: list[tuple[str, pd.Series]] = []
    if "age" in analysis_frame.columns:
        age_group = pd.cut(
            analysis_frame["age"],
            bins=[-np.inf, 29, 44, 59, np.inf],
            labels=["under_30", "30_to_44", "45_to_59", "60_plus"],
        )
        slices.append(("age_group", age_group.astype(str)))

    for column in ["education", "job", "marital"]:
        if column in analysis_frame.columns:
            slices.append((column, analysis_frame[column].astype(str)))

    rows: list[dict[str, float | int | str]] = []
    for slice_name, values in slices:
        temp = analysis_frame.assign(slice_value=values)
        for slice_value, group in temp.groupby("slice_value", dropna=False):
            actual = group["actual"]
            predicted = group["predicted"]
            true_positive = int(((actual == 1) & (predicted == 1)).sum())
            false_positive = int(((actual == 0) & (predicted == 1)).sum())
            false_negative = int(((actual == 1) & (predicted == 0)).sum())

            precision_denominator = true_positive + false_positive
            recall_denominator = true_positive + false_negative

            rows.append(
                {
                    "slice_feature": slice_name,
                    "slice_value": str(slice_value),
                    "number_of_customers": int(len(group)),
                    "actual_conversion_rate": float(actual.mean()),
                    "predicted_positive_rate": float(predicted.mean()),
                    "precision": (
                        true_positive / precision_denominator
                        if precision_denominator
                        else np.nan
                    ),
                    "recall": (
                        true_positive / recall_denominator
                        if recall_denominator
                        else np.nan
                    ),
                }
            )

    return pd.DataFrame(rows)
