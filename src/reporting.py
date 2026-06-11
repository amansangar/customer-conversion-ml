"""Runtime reporting helpers for generated coursework artifacts."""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn

from .artifacts import write_json


def write_auto_report(
    *,
    output_dir: Path,
    metrics_df: pd.DataFrame,
    best_model_name: str,
    business_impact: pd.DataFrame,
    dropped_columns: list[str],
    dataset_path: str,
    cost_per_contact: float,
    value_per_conversion: float,
) -> None:
    """Write a run-specific summary using metrics produced by the code."""
    best_row = metrics_df.loc[metrics_df["model"] == best_model_name].iloc[0]
    top_10 = business_impact.loc[business_impact["segment"] == "top_10_percent"].iloc[0]
    overall = business_impact.loc[business_impact["segment"] == "all_customers"].iloc[0]

    content = f"""# Auto Report Summary

Dataset file used: `{dataset_path}`

Columns dropped due to leakage risk: {", ".join(dropped_columns) if dropped_columns else "None"}

## Best Model

The final model was selected using validation-set F1-score before test evaluation. The selected model was **{best_model_name}**.

| Metric | Value |
| --- | ---: |
| Validation F1 used for selection | {best_row.get("validation_f1", 0.0):.4f} |
| Classification threshold | {best_row["threshold"]:.2f} |
| Test accuracy | {best_row["accuracy"]:.4f} |
| Test precision | {best_row["precision"]:.4f} |
| Test recall | {best_row["recall"]:.4f} |
| Test F1-score | {best_row["f1"]:.4f} |
| Test ROC-AUC | {best_row["roc_auc"]:.4f} |
| Test PR-AUC | {best_row["pr_auc"]:.4f} |

## Business Interpretation

The overall test-set conversion rate was {overall["actual_conversion_rate"]:.4f}. Contacting the top 10% of customers ranked by predicted conversion probability gave an observed conversion rate of {top_10["actual_conversion_rate"]:.4f}, equal to a lift of {top_10["lift_vs_overall"]:.2f} compared with the overall test set.

Using the illustrative assumptions of cost per contact = {cost_per_contact:g} and value per successful conversion = {value_per_conversion:g}, the estimated net value for the top 10% strategy was {top_10["estimated_net_value"]:.2f}. These values are examples for coursework discussion and are not real business figures.

## Responsible Use

Accuracy alone is not enough for this problem because the positive conversion class is much smaller than the non-conversion class. F1-score, recall, precision, ROC-AUC, PR-AUC, and confusion matrices provide a clearer view of whether the model actually identifies likely converters without producing too many wasted contacts.

The fairness slice file is a simple diagnostic, not a complete fairness audit. Any real deployment would need deeper legal, privacy, data protection, fairness, and human oversight review.
"""
    (output_dir / "auto_report_summary.md").write_text(content, encoding="utf-8")


def write_model_comparison_summary(
    *,
    output_dir: Path,
    metrics_df: pd.DataFrame,
    cv_metrics_df: pd.DataFrame | None,
    business_threshold_test_value_df: pd.DataFrame,
    probability_metrics_df: pd.DataFrame,
    business_impact: pd.DataFrame,
) -> None:
    """Write a concise markdown summary of runtime-generated comparisons."""
    best_test = metrics_df.sort_values(["f1", "roc_auc"], ascending=False).iloc[0]
    selected = metrics_df.loc[metrics_df["selected_by_validation"]].iloc[0]
    best_business = business_threshold_test_value_df.iloc[0]
    top_10 = business_impact.loc[business_impact["segment"] == "top_10_percent"].iloc[0]

    cv_note = "Cross-validation was not run in this mode."
    if cv_metrics_df is not None and not cv_metrics_df.empty:
        cv_best = cv_metrics_df.iloc[0]
        cv_note = (
            f"The strongest cross-validation F1 mean was {cv_best['f1_mean']:.4f} "
            f"for {cv_best['model']}."
        )

    content = f"""# Model Comparison Summary

The final model was **{selected["model"]}**, selected by validation F1-score before the test set was evaluated. Its validation F1-score was {selected.get("validation_f1", 0.0):.4f}; its final test F1-score was {selected["f1"]:.4f}.

The highest test F1 row in the final metrics table was **{best_test["model"]}** with F1={best_test["f1"]:.4f}. This is reported for transparency, but it was not used for final model selection.

{cv_note}

The best business-threshold test value row was **{best_business["model"]}** with an estimated net value of {best_business["estimated_net_value"]:.2f} under the illustrative cost assumptions.

For lead prioritisation, the top 10% ranked group had a conversion rate of {top_10["actual_conversion_rate"]:.4f} and lift of {top_10["lift_vs_overall"]:.2f}.

Probability quality rows generated: {len(probability_metrics_df)}
"""
    (output_dir / "model_comparison_summary.md").write_text(content, encoding="utf-8")


def write_run_summary(
    *,
    output_dir: Path,
    options,
    dataset_path: str,
    row_count: int,
    feature_count: int,
    train_count: int,
    validation_count: int,
    test_count: int,
    dropped_columns: list[str],
    best_model_name: str,
    thresholds: dict[str, float],
    business_thresholds: dict[str, float],
    metrics_df: pd.DataFrame,
    calibrated_metrics_df: pd.DataFrame,
) -> None:
    """Save machine-readable run metadata."""
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": options.mode,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "random_state": options.random_state,
        "dataset_path": dataset_path,
        "row_count": row_count,
        "feature_count": feature_count,
        "train_count": train_count,
        "validation_count_for_threshold_tuning": validation_count,
        "test_count": test_count,
        "dropped_columns": dropped_columns,
        "best_model_name": best_model_name,
        "model_selection_method": "validation_f1_with_roc_auc_tiebreak",
        "selected_f1_thresholds": thresholds,
        "selected_business_thresholds": business_thresholds,
        "cross_validation_ran": options.run_cross_validation,
        "calibration_ran": options.run_calibration,
        "calibration_method": options.calibration_method,
        "hyperparameter_tuning_ran": options.run_hyperparameter_tuning,
        "stability_check_ran": options.run_stability_check,
        "learning_curve_ran": options.run_learning_curve,
        "knn_max_samples": options.knn_max_samples,
        "skip_knn": options.skip_knn,
        "cost_per_contact": options.cost_per_contact,
        "value_per_conversion": options.value_per_conversion,
        "model_metrics": metrics_df.to_dict(orient="records"),
        "probability_metrics": calibrated_metrics_df.to_dict(orient="records"),
        "outputs_directory": str(output_dir),
    }
    write_json(output_dir / "run_summary.json", summary)
