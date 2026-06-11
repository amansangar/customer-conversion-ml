"""Probability calibration helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import CALIBRATION_FOLDS
from .evaluate import get_positive_class_scores, predict_with_threshold


def create_calibrated_model(
    estimator,
    folds: int = CALIBRATION_FOLDS,
    method: str = "sigmoid",
):
    """Wrap a pipeline in sigmoid probability calibration."""
    return CalibratedClassifierCV(
        estimator=clone(estimator),
        method=method,
        cv=folds,
    )


def probability_quality_row(
    model_name: str,
    variant: str,
    model,
    features: pd.DataFrame,
    target: pd.Series,
    threshold: float,
) -> dict[str, float | str]:
    """Summarise probability quality and threshold-based classification metrics."""
    y_score = get_positive_class_scores(model, features)
    y_pred = predict_with_threshold(y_score, threshold)
    return {
        "model": model_name,
        "variant": variant,
        "threshold": threshold,
        "brier_score": brier_score_loss(target, y_score),
        "log_loss": log_loss(target, y_score, labels=[0, 1]),
        "roc_auc": roc_auc_score(target, y_score),
        "pr_auc": average_precision_score(target, y_score),
        "precision": precision_score(target, y_pred, zero_division=0),
        "recall": recall_score(target, y_pred, zero_division=0),
        "f1": f1_score(target, y_pred, zero_division=0),
    }


def calibration_curve_frame(
    model_name: str,
    variant: str,
    model,
    features: pd.DataFrame,
    target: pd.Series,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Return calibration curve points as a dataframe."""
    y_score = get_positive_class_scores(model, features)
    fraction_positive, mean_predicted = calibration_curve(
        target,
        y_score,
        n_bins=n_bins,
        strategy="quantile",
    )
    return pd.DataFrame(
        {
            "model": model_name,
            "variant": variant,
            "bin": np.arange(1, len(mean_predicted) + 1),
            "mean_predicted_probability": mean_predicted,
            "fraction_positive": fraction_positive,
        }
    )
