"""Model performance stability checks across multiple random splits."""

from __future__ import annotations

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .config import TEST_SIZE
from .evaluate import get_positive_class_scores, predict_with_threshold


def run_stability_check(
    model_name: str,
    model,
    features: pd.DataFrame,
    target: pd.Series,
    threshold: float,
    seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate one model over several stratified train/test splits."""
    rows: list[dict[str, float | int | str]] = []

    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=TEST_SIZE,
            random_state=seed,
            stratify=target,
        )
        fitted = clone(model).fit(X_train, y_train)
        scores = get_positive_class_scores(fitted, X_test)
        predictions = predict_with_threshold(scores, threshold)
        rows.append(
            {
                "model": model_name,
                "seed": seed,
                "threshold": threshold,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, scores),
                "pr_auc": average_precision_score(y_test, scores),
            }
        )

    results = pd.DataFrame(rows)
    summary = (
        results.drop(columns=["seed"])
        .groupby(["model", "threshold"], as_index=False)
        .agg(["mean", "std"])
    )
    summary.columns = [
        "_".join(column).rstrip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    return results, summary.reset_index(drop=True)
