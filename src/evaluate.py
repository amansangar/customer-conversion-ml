"""Evaluation and model selection helpers."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .config import (
    PERMUTATION_MAX_ROWS,
    PERMUTATION_REPEATS,
    RANDOM_STATE,
    THRESHOLD_MAX,
    THRESHOLD_MIN,
    THRESHOLD_STEP,
)

LOGGER = logging.getLogger(__name__)


def get_positive_class_scores(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return model scores for the positive class."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    if hasattr(model, "decision_function"):
        raw_scores = np.asarray(model.decision_function(features), dtype=float)
        score_range = raw_scores.max() - raw_scores.min()
        if score_range == 0:
            return np.full(shape=len(raw_scores), fill_value=0.5)
        return (raw_scores - raw_scores.min()) / score_range
    return model.predict(features)


def predict_with_threshold(y_score: np.ndarray, threshold: float) -> np.ndarray:
    """Convert positive-class scores into binary predictions."""
    return (y_score >= threshold).astype(int)


def threshold_grid() -> np.ndarray:
    """Return the threshold values used for validation-based tuning."""
    return np.round(
        np.arange(THRESHOLD_MIN, THRESHOLD_MAX + THRESHOLD_STEP, THRESHOLD_STEP),
        2,
    )


def tune_threshold_for_model(
    model_name: str,
    model: Pipeline,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> pd.DataFrame:
    """Evaluate validation-set F1 across thresholds for one model."""
    y_score = get_positive_class_scores(model, X_validation)
    rows: list[dict[str, float | str]] = []

    for threshold in threshold_grid():
        y_pred = predict_with_threshold(y_score, float(threshold))
        rows.append(
            {
                "model": model_name,
                "threshold": float(threshold),
                "accuracy": accuracy_score(y_validation, y_pred),
                "precision": precision_score(y_validation, y_pred, zero_division=0),
                "recall": recall_score(y_validation, y_pred, zero_division=0),
                "f1": f1_score(y_validation, y_pred, zero_division=0),
                "roc_auc": roc_auc_score(y_validation, y_score),
                "pr_auc": average_precision_score(y_validation, y_score),
            }
        )

    return pd.DataFrame(rows)


def tune_thresholds(
    fitted_models: dict[str, Pipeline],
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Tune each model threshold on validation data and return best thresholds."""
    all_rows = [
        tune_threshold_for_model(model_name, model, X_validation, y_validation)
        for model_name, model in fitted_models.items()
    ]
    threshold_results = pd.concat(all_rows, ignore_index=True)
    selected_thresholds = (
        threshold_results.sort_values(
            by=["model", "f1", "precision", "recall"],
            ascending=[True, False, False, False],
        )
        .groupby("model", as_index=False)
        .first()
    )
    thresholds = {
        str(row["model"]): float(row["threshold"])
        for _, row in selected_thresholds.iterrows()
    }
    return threshold_results, thresholds


def evaluate_model(
    model_name: str,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = 0.5,
) -> dict[str, object]:
    """Evaluate a fitted model and return metrics plus reusable artifacts."""
    y_score = get_positive_class_scores(model, X_test)
    y_pred = predict_with_threshold(y_score, threshold)

    metrics = {
        "model": model_name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_score),
        "pr_auc": average_precision_score(y_test, y_score),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["no_conversion", "conversion"],
            zero_division=0,
        ),
        "y_pred": y_pred,
        "y_score": y_score,
    }
    return metrics


def evaluate_models(
    fitted_models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    thresholds: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Evaluate each fitted model and return a metrics table and artifact map."""
    artifacts: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []

    for model_name, model in fitted_models.items():
        LOGGER.info("Scoring %s...", model_name)
        threshold = thresholds.get(model_name, 0.5) if thresholds else 0.5
        result = evaluate_model(model_name, model, X_test, y_test, threshold)
        artifacts[model_name] = result
        rows.append(
            {
                key: value
                for key, value in result.items()
                if key
                not in {
                    "confusion_matrix",
                    "classification_report",
                    "y_pred",
                    "y_score",
                }
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values(
        by=["f1", "roc_auc"],
        ascending=[False, False],
    )
    return metrics_df, artifacts


def select_best_model(metrics_df: pd.DataFrame) -> str:
    """Select the best model by F1-score, with ROC-AUC as a secondary metric."""
    return str(metrics_df.iloc[0]["model"])


def calculate_permutation_importance(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = PERMUTATION_REPEATS,
    max_rows: int = PERMUTATION_MAX_ROWS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Calculate permutation importance for original raw feature columns."""
    if len(X_test) > max_rows:
        X_sample = X_test.sample(n=max_rows, random_state=random_state)
        y_sample = y_test.loc[X_sample.index]
    else:
        X_sample = X_test
        y_sample = y_test

    importance = permutation_importance(
        model,
        X_sample,
        y_sample,
        scoring="f1",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    return (
        pd.DataFrame(
            {
                "feature": X_sample.columns,
                "importance_mean": importance.importances_mean,
                "importance_std": importance.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
