"""Plotting utilities for project outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)
from sklearn.model_selection import learning_curve


def save_confusion_matrix(
    confusion_matrix: np.ndarray,
    output_path: Path,
    title: str = "Confusion Matrix - Best Model",
) -> None:
    """Save a confusion matrix chart."""
    fig, ax = plt.subplots(figsize=(6, 5))
    display = ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix,
        display_labels=["No conversion", "Conversion"],
    )
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_roc_curve(y_true: pd.Series, y_score: np.ndarray, output_path: Path) -> None:
    """Save the ROC curve for the best model."""
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_title("ROC Curve - Best Model")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_precision_recall_curve(
    y_true: pd.Series,
    y_score: np.ndarray,
    output_path: Path,
) -> None:
    """Save the precision-recall curve for the best model."""
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_score, ax=ax)
    baseline = float(y_true.mean())
    ax.axhline(baseline, linestyle="--", color="gray", label="Baseline conversion rate")
    ax.set_title("Precision-Recall Curve - Best Model")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_model_comparison_bar(
    metrics_df: pd.DataFrame,
    metric: str,
    output_path: Path,
    title: str,
) -> None:
    """Save a readable model comparison bar chart."""
    ordered = metrics_df.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(ordered["model"], ordered[metric], color="#2f6f8f")
    ax.set_xlabel(metric.replace("_", " ").upper())
    ax.set_title(title)
    ax.set_xlim(0, max(1.0, float(ordered[metric].max()) * 1.1))
    for index, value in enumerate(ordered[metric]):
        ax.text(value + 0.01, index, f"{value:.3f}", va="center")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_feature_importance_plot(
    importance_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 10,
) -> None:
    """Save the top feature importance chart."""
    top = importance_df.head(top_n).sort_values("importance_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["importance_mean"], color="#4d7c3f")
    ax.set_xlabel("Mean decrease in F1-score")
    ax.set_title("Top 10 Permutation Importances")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_lift_chart(business_impact: pd.DataFrame, output_path: Path) -> None:
    """Save a chart comparing ranked targeting to the overall conversion rate."""
    plot_data = business_impact.copy()
    plot_data["label"] = plot_data["segment"].str.replace("_", " ").str.title()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        plot_data["label"],
        plot_data["actual_conversion_rate"],
        color="#7a5c99",
        label="Ranked targeting",
    )
    baseline = float(plot_data["overall_test_conversion_rate"].iloc[0])
    ax.axhline(
        baseline,
        color="gray",
        linestyle="--",
        label="Overall test conversion rate",
    )
    ax.set_ylabel("Actual conversion rate")
    ax.set_title("Lift from Prioritising Customers by Predicted Probability")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_calibration_curve(
    calibration_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a probability calibration curve."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for variant, group in calibration_df.groupby("variant"):
        ax.plot(
            group["mean_predicted_probability"],
            group["fraction_positive"],
            marker="o",
            label=variant,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Actual conversion rate")
    ax.set_title("Probability Calibration Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_probability_distribution(
    y_true: pd.Series,
    y_score: np.ndarray,
    output_path: Path,
    title: str = "Predicted Probability Distribution",
) -> None:
    """Save probability distributions for converters and non-converters."""
    frame = pd.DataFrame({"actual": y_true.to_numpy(), "score": y_score})
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        frame.loc[frame["actual"] == 0, "score"],
        bins=30,
        alpha=0.65,
        label="No conversion",
        color="#486581",
        density=True,
    )
    ax.hist(
        frame.loc[frame["actual"] == 1, "score"],
        bins=30,
        alpha=0.65,
        label="Conversion",
        color="#2f855a",
        density=True,
    )
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_threshold_comparison_plot(
    threshold_results: pd.DataFrame,
    business_threshold_results: pd.DataFrame,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot precision, recall, F1 and normalised net value by threshold."""
    metric_data = threshold_results.loc[threshold_results["model"] == model_name].copy()
    business_data = business_threshold_results.loc[
        business_threshold_results["model"] == model_name
    ].copy()
    if metric_data.empty or business_data.empty:
        return

    merged = metric_data.merge(
        business_data[["threshold", "estimated_net_value"]],
        on="threshold",
        how="left",
    )
    net_value = merged["estimated_net_value"]
    if net_value.max() != net_value.min():
        merged["estimated_net_value_scaled"] = (net_value - net_value.min()) / (
            net_value.max() - net_value.min()
        )
    else:
        merged["estimated_net_value_scaled"] = 0.0

    fig, ax = plt.subplots(figsize=(8, 5))
    for metric in ["precision", "recall", "f1", "estimated_net_value_scaled"]:
        label = (
            "net value (scaled)" if metric == "estimated_net_value_scaled" else metric
        )
        ax.plot(merged["threshold"], merged[metric], label=label)
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Metric value")
    ax.set_title(f"Threshold Comparison - {model_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_model_importance_plot(
    importance_df: pd.DataFrame,
    output_path: Path,
    top_n: int = 10,
) -> None:
    """Save model-native feature importance chart."""
    if importance_df.empty:
        return
    top = importance_df.head(top_n).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["feature"], top["importance"], color="#805ad5")
    ax.set_xlabel("Model-native importance")
    ax.set_title("Top Model-Native Feature Importances")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_learning_curve_plot(
    estimator,
    features: pd.DataFrame,
    target: pd.Series,
    output_path: Path,
    cv: int = 3,
) -> pd.DataFrame:
    """Save a learning curve plot and return the underlying values."""
    train_sizes, train_scores, validation_scores = learning_curve(
        estimator,
        features,
        target,
        train_sizes=[0.2, 0.5, 1.0],
        cv=cv,
        scoring="f1",
        n_jobs=1,
    )
    curve_df = pd.DataFrame(
        {
            "train_size": train_sizes,
            "train_f1_mean": train_scores.mean(axis=1),
            "train_f1_std": train_scores.std(axis=1),
            "validation_f1_mean": validation_scores.mean(axis=1),
            "validation_f1_std": validation_scores.std(axis=1),
        }
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        curve_df["train_size"], curve_df["train_f1_mean"], marker="o", label="Train"
    )
    ax.plot(
        curve_df["train_size"],
        curve_df["validation_f1_mean"],
        marker="o",
        label="Validation",
    )
    ax.fill_between(
        curve_df["train_size"],
        curve_df["train_f1_mean"] - curve_df["train_f1_std"],
        curve_df["train_f1_mean"] + curve_df["train_f1_std"],
        alpha=0.15,
    )
    ax.fill_between(
        curve_df["train_size"],
        curve_df["validation_f1_mean"] - curve_df["validation_f1_std"],
        curve_df["validation_f1_mean"] + curve_df["validation_f1_std"],
        alpha=0.15,
    )
    ax.set_xlabel("Training examples")
    ax.set_ylabel("F1-score")
    ax.set_title("Learning Curve - Best Model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return curve_df
