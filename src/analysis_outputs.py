"""Extra analysis output helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def prediction_analysis_frame(
    X_test: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> pd.DataFrame:
    """Combine test rows with predictions and error labels."""
    frame = X_test.copy()
    frame["actual"] = y_true.to_numpy()
    frame["predicted"] = y_pred
    frame["conversion_probability"] = y_score
    frame["prediction_result"] = np.select(
        [
            (frame["actual"] == 1) & (frame["predicted"] == 1),
            (frame["actual"] == 0) & (frame["predicted"] == 1),
            (frame["actual"] == 1) & (frame["predicted"] == 0),
            (frame["actual"] == 0) & (frame["predicted"] == 0),
        ],
        ["true_positive", "false_positive", "false_negative", "true_negative"],
        default="unknown",
    )
    return frame


def save_error_analysis(
    X_test: pd.DataFrame,
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    output_dir: Path,
) -> pd.DataFrame:
    """Save full prediction analysis plus separate error/success case files."""
    frame = prediction_analysis_frame(X_test, y_true, y_pred, y_score)
    frame.to_csv(output_dir / "prediction_error_analysis.csv", index=False)

    for result_name in [
        "false_positive",
        "false_negative",
        "true_positive",
        "true_negative",
    ]:
        frame.loc[frame["prediction_result"] == result_name].to_csv(
            output_dir / f"{result_name}_examples.csv",
            index=False,
        )
    return frame


def save_top_leads(
    X_test: pd.DataFrame,
    y_true: pd.Series,
    y_score: np.ndarray,
    output_path: Path,
    top_n: int = 100,
) -> pd.DataFrame:
    """Save the highest probability leads from the test set."""
    leads = X_test.copy()
    leads["actual"] = y_true.to_numpy()
    leads["conversion_probability"] = y_score
    leads = leads.sort_values("conversion_probability", ascending=False).head(top_n)
    leads.to_csv(output_path, index=False)
    return leads
