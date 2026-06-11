"""Score new customer rows with the saved model artifact."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import LEAKAGE_COLUMNS, OUTPUTS_DIR, TARGET_COLUMN
from .data_loader import clean_column_names, read_bank_csv
from .evaluate import get_positive_class_scores, predict_with_threshold
from .feature_engineering import add_feature_engineering

LOGGER = logging.getLogger(__name__)


def default_model_path() -> Path:
    """Prefer the calibrated model for probability scoring when available."""
    calibrated_path = OUTPUTS_DIR / "calibrated_best_model.joblib"
    if calibrated_path.exists():
        return calibrated_path
    return OUTPUTS_DIR / "best_model.joblib"


def prepare_prediction_features(
    input_path: Path,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Read and align a prediction CSV to the saved training feature columns."""
    df = clean_column_names(read_bank_csv(input_path))
    drop_columns = [TARGET_COLUMN, *LEAKAGE_COLUMNS]
    features = df.drop(
        columns=[column for column in drop_columns if column in df.columns]
    )
    features = add_feature_engineering(features)

    missing_columns = [
        column for column in feature_columns if column not in features.columns
    ]
    if missing_columns:
        raise ValueError(
            "Input data is missing required feature columns: "
            + ", ".join(missing_columns)
        )

    return features[feature_columns]


def score_csv(
    input_path: Path,
    output_path: Path,
    model_path: Path,
    threshold: float | None = None,
    top_n: int | None = None,
    top_percent: float | None = None,
) -> pd.DataFrame:
    """Score an input CSV and save predictions."""
    validate_prediction_inputs(
        input_path=input_path,
        output_path=output_path,
        model_path=model_path,
        threshold=threshold,
        top_n=top_n,
        top_percent=top_percent,
    )
    artifact = joblib.load(model_path)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]
    selected_threshold = float(
        threshold if threshold is not None else artifact.get("threshold", 0.5)
    )

    features = prepare_prediction_features(input_path, feature_columns)
    scores = get_positive_class_scores(model, features)
    predictions = predict_with_threshold(scores, selected_threshold)

    output = clean_column_names(read_bank_csv(input_path))
    output["conversion_probability"] = scores
    output["predicted_conversion"] = predictions
    output["classification_threshold"] = selected_threshold

    if top_percent is not None:
        top_n = max(1, int(np.ceil(len(output) * (top_percent / 100))))
    if top_n is not None:
        output = output.sort_values(
            "conversion_probability",
            ascending=False,
        ).head(top_n)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output


def validate_prediction_inputs(
    *,
    input_path: Path,
    output_path: Path,
    model_path: Path,
    threshold: float | None,
    top_n: int | None,
    top_percent: float | None,
) -> None:
    """Validate scoring inputs before loading model artifacts or CSV files."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact was not found: {model_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"Prediction input file was not found: {input_path}")
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"Prediction output path is a directory: {output_path}")
    if threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    if top_n is not None and top_n <= 0:
        raise ValueError("top_n must be positive.")
    if top_percent is not None and not 0 < top_percent <= 100:
        raise ValueError("top_percent must be greater than 0 and at most 100.")
    if top_n is not None and top_percent is not None:
        raise ValueError("Use either top_n or top_percent, not both.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict customer conversion probabilities for a CSV file.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to a CSV file containing customer rows.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUTS_DIR / "predictions.csv",
        help="Where to save scored predictions.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=default_model_path(),
        help="Path to a saved joblib model artifact.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional classification threshold override.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Only save the top N rows ranked by conversion probability.",
    )
    parser.add_argument(
        "--top-percent",
        type=float,
        default=None,
        help="Only save the top percentage of rows ranked by conversion probability.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scored = score_csv(
        args.input,
        args.output,
        args.model_path,
        args.threshold,
        top_n=args.top_n,
        top_percent=args.top_percent,
    )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    LOGGER.info("Scored %s rows.", f"{len(scored):,}")
    LOGGER.info("Predictions saved to: %s", args.output)


if __name__ == "__main__":
    main()
