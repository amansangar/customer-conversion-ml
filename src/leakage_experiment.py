"""Demonstrate why the contact duration feature is excluded from final modelling."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import LEAKAGE_COLUMNS, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE
from .data_loader import clean_column_names, read_bank_csv
from .evaluate import get_positive_class_scores, predict_with_threshold
from .feature_engineering import add_feature_engineering
from .preprocessing import create_preprocessor

LOGGER = logging.getLogger(__name__)


def run_leakage_experiment(
    dataset_path: Path,
    output_dir: Path,
    *,
    random_state: int = RANDOM_STATE,
    max_rows: int = 10000,
) -> pd.DataFrame:
    """Compare a leakage demo model with a realistic no-duration model."""
    df = clean_column_names(read_bank_csv(dataset_path))
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' was not found.")

    if not any(column in df.columns for column in LEAKAGE_COLUMNS):
        result = pd.DataFrame(
            [
                {
                    "experiment": "duration_leakage_demonstration",
                    "status": "skipped",
                    "reason": "No duration column was present in the dataset.",
                    "is_leakage_demo": True,
                }
            ]
        )
        result.to_csv(output_dir / "leakage_demonstration.csv", index=False)
        return result

    target = (
        df[TARGET_COLUMN]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0, "1": 1, "0": 0})
    )
    if target.isna().any():
        raise ValueError("Unexpected target values found during leakage experiment.")

    if len(df) > max_rows:
        df, _, target, _ = train_test_split(
            df,
            target.astype(int),
            train_size=max_rows,
            random_state=random_state,
            stratify=target,
        )
        LOGGER.info(
            "Leakage demonstration sampled %s rows for runtime reliability.",
            len(df),
        )
    else:
        target = target.astype(int)

    feature_frame = df.drop(columns=[TARGET_COLUMN])
    realistic_features = feature_frame.drop(
        columns=[
            column for column in LEAKAGE_COLUMNS if column in feature_frame.columns
        ]
    )
    leakage_features = feature_frame.copy()

    rows = [
        _fit_and_score(
            "realistic_without_duration",
            add_feature_engineering(realistic_features),
            target,
            is_leakage_demo=False,
            random_state=random_state,
        ),
        _fit_and_score(
            "leakage_demo_with_duration",
            add_feature_engineering(leakage_features),
            target,
            is_leakage_demo=True,
            random_state=random_state,
        ),
    ]
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "leakage_demonstration.csv", index=False)
    return result


def _fit_and_score(
    experiment: str,
    features: pd.DataFrame,
    target: pd.Series,
    *,
    is_leakage_demo: bool,
    random_state: int,
) -> dict[str, float | str | bool]:
    """Fit a compact model and return leakage demonstration metrics."""
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=random_state,
        stratify=target,
    )
    model = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(X_train)),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    scores = get_positive_class_scores(model, X_test)
    predictions = predict_with_threshold(scores, 0.5)

    return {
        "experiment": experiment,
        "status": "completed",
        "is_leakage_demo": is_leakage_demo,
        "note": (
            "Demonstration only; never used for final model selection."
            if is_leakage_demo
            else "Realistic pre-contact feature set."
        ),
        "rows_used": len(features),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, scores),
        "pr_auc": average_precision_score(y_test, scores),
    }
