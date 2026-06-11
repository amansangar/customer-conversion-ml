"""Command-line options for the training pipeline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from .config import (
    CALIBRATION_FOLDS,
    CROSS_VALIDATION_FOLDS,
    OUTPUTS_DIR,
    PERMUTATION_MAX_ROWS,
    PERMUTATION_REPEATS,
    RANDOM_STATE,
)
from .train_models import DEFAULT_KNN_MAX_SAMPLES


@dataclass(frozen=True)
class RunOptions:
    """Runtime options for the project pipeline."""

    mode: str = "full"
    dataset_path: Path | None = None
    output_dir: Path = OUTPUTS_DIR
    random_state: int = RANDOM_STATE
    download_if_missing: bool = True
    run_cross_validation: bool = True
    run_calibration: bool = True
    run_hyperparameter_tuning: bool = True
    run_stability_check: bool = True
    run_learning_curve: bool = True
    include_extra_models: bool = True
    clean_output: bool = False
    calibration_method: str = "sigmoid"
    cv_folds: int = CROSS_VALIDATION_FOLDS
    calibration_folds: int = CALIBRATION_FOLDS
    permutation_repeats: int = PERMUTATION_REPEATS
    permutation_max_rows: int = PERMUTATION_MAX_ROWS
    hyperparameter_folds: int = 2
    hyperparameter_iter: int = 4
    cost_per_contact: float = 5.0
    value_per_conversion: float = 100.0
    top_leads: int = 100
    knn_max_samples: int = DEFAULT_KNN_MAX_SAMPLES
    skip_knn: bool = False


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate customer conversion prediction models.",
    )
    parser.add_argument(
        "--mode",
        choices=["fast", "full"],
        default="full",
        help="fast skips expensive extras; full runs the complete analysis.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Optional path to a specific Bank Marketing CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help="Directory for generated outputs.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help="Random seed used for splits and supported models.",
    )
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to download the UCI dataset when missing.",
    )
    parser.add_argument(
        "--cross-validation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable stratified cross-validation.",
    )
    parser.add_argument(
        "--calibration",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable calibrated probability model training.",
    )
    parser.add_argument(
        "--calibration-method",
        choices=["sigmoid", "isotonic"],
        default="sigmoid",
        help="Calibration method to use when calibration is enabled.",
    )
    parser.add_argument(
        "--hyperparameter-tuning",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable compact hyperparameter tuning.",
    )
    parser.add_argument(
        "--stability-check",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable multiple-split stability checks.",
    )
    parser.add_argument(
        "--learning-curve",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable learning curve generation.",
    )
    parser.add_argument(
        "--extra-models",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Include Extra Trees, Gradient Boosting and Hist Gradient Boosting.",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove existing files in the output directory before running.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=CROSS_VALIDATION_FOLDS,
        help="Number of cross-validation folds.",
    )
    parser.add_argument(
        "--calibration-folds",
        type=int,
        default=CALIBRATION_FOLDS,
        help="Number of folds for calibrated classifier training.",
    )
    parser.add_argument(
        "--permutation-repeats",
        type=int,
        default=None,
        help="Number of permutation importance repeats.",
    )
    parser.add_argument(
        "--permutation-max-rows",
        type=int,
        default=None,
        help="Maximum test rows used for permutation importance.",
    )
    parser.add_argument(
        "--hyperparameter-folds",
        type=int,
        default=2,
        help="Number of folds for hyperparameter tuning.",
    )
    parser.add_argument(
        "--hyperparameter-iter",
        type=int,
        default=4,
        help="Randomized search iterations per model.",
    )
    parser.add_argument(
        "--cost-per-contact",
        type=float,
        default=5.0,
        help="Illustrative marketing contact cost used in business analysis.",
    )
    parser.add_argument(
        "--value-per-conversion",
        type=float,
        default=100.0,
        help="Illustrative value per successful conversion used in business analysis.",
    )
    parser.add_argument(
        "--top-leads",
        type=int,
        default=100,
        help="Number of highest-probability test leads to export.",
    )
    parser.add_argument(
        "--knn-max-samples",
        type=int,
        default=DEFAULT_KNN_MAX_SAMPLES,
        help="Maximum stratified training rows used for KNN runtime reliability.",
    )
    parser.add_argument(
        "--skip-knn",
        action="store_true",
        help="Skip KNN while leaving all other models enabled.",
    )
    return parser.parse_args()


def options_from_args(args: argparse.Namespace) -> RunOptions:
    """Create RunOptions from parsed CLI arguments."""
    if args.knn_max_samples <= 0:
        raise ValueError("--knn-max-samples must be positive.")

    mode_defaults_to_full = args.mode == "full"
    run_cross_validation = (
        mode_defaults_to_full
        if args.cross_validation is None
        else args.cross_validation
    )
    run_calibration = (
        mode_defaults_to_full if args.calibration is None else args.calibration
    )
    run_hyperparameter_tuning = (
        mode_defaults_to_full
        if args.hyperparameter_tuning is None
        else args.hyperparameter_tuning
    )
    run_stability = (
        mode_defaults_to_full if args.stability_check is None else args.stability_check
    )
    run_learning_curve = (
        mode_defaults_to_full if args.learning_curve is None else args.learning_curve
    )
    include_extra_models = (
        mode_defaults_to_full if args.extra_models is None else args.extra_models
    )

    default_repeats = PERMUTATION_REPEATS if args.mode == "full" else 2
    default_max_rows = PERMUTATION_MAX_ROWS if args.mode == "full" else 1000

    return RunOptions(
        mode=args.mode,
        dataset_path=args.dataset_path,
        output_dir=args.output_dir,
        random_state=args.random_state,
        download_if_missing=args.download,
        run_cross_validation=run_cross_validation,
        run_calibration=run_calibration,
        run_hyperparameter_tuning=run_hyperparameter_tuning,
        run_stability_check=run_stability,
        run_learning_curve=run_learning_curve,
        include_extra_models=include_extra_models,
        clean_output=args.clean_output,
        calibration_method=args.calibration_method,
        cv_folds=args.cv_folds,
        calibration_folds=args.calibration_folds,
        permutation_repeats=args.permutation_repeats or default_repeats,
        permutation_max_rows=args.permutation_max_rows or default_max_rows,
        hyperparameter_folds=args.hyperparameter_folds,
        hyperparameter_iter=args.hyperparameter_iter,
        cost_per_contact=args.cost_per_contact,
        value_per_conversion=args.value_per_conversion,
        top_leads=args.top_leads,
        knn_max_samples=args.knn_max_samples,
        skip_knn=args.skip_knn,
    )
