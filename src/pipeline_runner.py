"""High-level orchestration for the customer conversion ML pipeline."""

from __future__ import annotations

import logging
from collections import OrderedDict

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .analysis_outputs import save_error_analysis, save_top_leads
from .artifacts import clean_output_dir, save_all_confusion_matrices
from .business_analysis import (
    business_threshold_tuning_for_model,
    fairness_slice_analysis,
    lead_prioritisation_analysis,
    select_business_thresholds,
)
from .calibration import (
    calibration_curve_frame,
    create_calibrated_model,
    probability_quality_row,
)
from .cli import RunOptions
from .config import DATA_DIR, TEST_SIZE, VALIDATION_SIZE, ensure_project_directories
from .cost_sensitivity import run_cost_sensitivity_analysis
from .data_loader import load_bank_marketing_data
from .eda import create_eda_outputs
from .evaluate import (
    calculate_permutation_importance,
    evaluate_model,
    evaluate_models,
    get_positive_class_scores,
    threshold_grid,
    tune_threshold_for_model,
    tune_thresholds,
)
from .explainability import model_feature_importance
from .feature_engineering import add_feature_engineering
from .leakage_experiment import run_leakage_experiment
from .logging_utils import configure_logging, timed_stage
from .model_selection import (
    add_validation_selection_columns,
    select_best_model_by_validation,
    selected_business_thresholds_frame,
)
from .plots import (
    save_calibration_curve,
    save_confusion_matrix,
    save_feature_importance_plot,
    save_learning_curve_plot,
    save_lift_chart,
    save_model_comparison_bar,
    save_model_importance_plot,
    save_precision_recall_curve,
    save_probability_distribution,
    save_roc_curve,
    save_threshold_comparison_plot,
)
from .reporting import (
    write_auto_report,
    write_model_comparison_summary,
    write_run_summary,
)
from .stability import run_stability_check
from .train_models import (
    create_model_dict,
    create_model_pipelines,
    cross_validate_model_pipelines,
    fit_models,
    tune_hyperparameters,
)

LOGGER = logging.getLogger(__name__)


def run(options: RunOptions | None = None) -> None:
    """Execute the modelling, evaluation, and artifact generation workflow."""
    options = options or RunOptions()
    configure_logging()
    ensure_project_directories()

    if options.clean_output:
        clean_output_dir(options.output_dir)
    options.output_dir.mkdir(parents=True, exist_ok=True)

    with timed_stage("loading data", LOGGER):
        data_dir = options.dataset_path.parent if options.dataset_path else None
        loaded = load_bank_marketing_data(
            download_if_missing=options.download_if_missing,
            data_dir=data_dir if data_dir is not None else DATA_DIR,
            dataset_path=options.dataset_path,
        )

    with timed_stage("preprocessing and EDA", LOGGER):
        X = add_feature_engineering(loaded.features)
        y = loaded.target
        create_eda_outputs(X, y, options.output_dir)

    with timed_stage("train/validation/test split", LOGGER):
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=options.random_state,
            stratify=y,
        )
        X_model_train, X_validation, y_model_train, y_validation = train_test_split(
            X_train,
            y_train,
            test_size=VALIDATION_SIZE,
            random_state=options.random_state,
            stratify=y_train,
        )

    base_models = create_model_dict(
        random_state=options.random_state,
        include_extra_models=options.include_extra_models,
        skip_knn=options.skip_knn,
    )
    best_params = {model_name: {} for model_name in base_models}

    if options.run_hyperparameter_tuning:
        with timed_stage("hyperparameter tuning", LOGGER):
            hyperparameter_results, best_params = tune_hyperparameters(
                base_models,
                X_model_train,
                y_model_train,
                folds=options.hyperparameter_folds,
                n_iter=options.hyperparameter_iter,
                random_state=options.random_state,
                knn_max_samples=options.knn_max_samples,
            )
            hyperparameter_results.to_csv(
                options.output_dir / "hyperparameter_tuning_results.csv",
                index=False,
            )

    cv_metrics_df: pd.DataFrame | None = None
    if options.run_cross_validation:
        with timed_stage("cross-validation", LOGGER):
            models_for_cv = create_model_dict(
                random_state=options.random_state,
                include_extra_models=False,
                skip_knn=options.skip_knn,
            )
            cv_metrics_df = cross_validate_model_pipelines(
                models_for_cv,
                X_train,
                y_train,
                folds=options.cv_folds,
                random_state=options.random_state,
                knn_max_samples=options.knn_max_samples,
            )
            cv_metrics_df.to_csv(
                options.output_dir / "cross_validation_metrics.csv",
                index=False,
            )

    with timed_stage("validation model training", LOGGER):
        tuning_pipelines = _build_pipelines_with_params(
            options,
            X_model_train,
            best_params,
        )
        fitted_tuning_models = fit_models(
            tuning_pipelines,
            X_model_train,
            y_model_train,
            knn_max_samples=options.knn_max_samples,
            random_state=options.random_state,
        )

    with timed_stage("threshold tuning and model selection", LOGGER):
        threshold_results, thresholds = tune_thresholds(
            fitted_tuning_models,
            X_validation,
            y_validation,
        )
        threshold_results.to_csv(
            options.output_dir / "threshold_tuning.csv",
            index=False,
        )
        (
            best_model_name,
            best_model_threshold,
            selected_thresholds_df,
        ) = select_best_model_by_validation(threshold_results)
        thresholds[best_model_name] = best_model_threshold
        selected_thresholds_df.to_csv(
            options.output_dir / "selected_thresholds.csv",
            index=False,
        )
        selected_thresholds_df.to_csv(
            options.output_dir / "model_selection_summary.csv",
            index=False,
        )

    with timed_stage("business threshold tuning", LOGGER):
        business_threshold_results = _business_threshold_tuning(
            fitted_tuning_models,
            X_validation,
            y_validation,
            options,
        )
        business_thresholds = select_business_thresholds(business_threshold_results)
        business_threshold_results.to_csv(
            options.output_dir / "business_threshold_tuning.csv",
            index=False,
        )
        selected_business_thresholds_frame(business_threshold_results).to_csv(
            options.output_dir / "selected_business_thresholds.csv",
            index=False,
        )

    with timed_stage("final model training", LOGGER):
        pipelines = _build_pipelines_with_params(options, X_train, best_params)
        fitted_models = fit_models(
            pipelines,
            X_train,
            y_train,
            knn_max_samples=options.knn_max_samples,
            random_state=options.random_state,
        )

    with timed_stage("test scoring", LOGGER):
        metrics_df, artifacts = evaluate_models(
            fitted_models,
            X_test,
            y_test,
            thresholds,
        )
        metrics_df = add_validation_selection_columns(
            metrics_df,
            selected_thresholds_df,
            best_model_name,
        )
        metrics_df.to_csv(options.output_dir / "model_metrics.csv", index=False)

        business_threshold_metrics_df, _ = evaluate_models(
            fitted_models,
            X_test,
            y_test,
            business_thresholds,
        )
        business_threshold_metrics_df.to_csv(
            options.output_dir / "business_threshold_model_metrics.csv",
            index=False,
        )
        business_threshold_test_value_df = _business_threshold_test_values(
            fitted_models,
            X_test,
            y_test,
            business_thresholds,
            options,
        )
        business_threshold_test_value_df.to_csv(
            options.output_dir / "business_threshold_test_value.csv",
            index=False,
        )

    best_model = fitted_models[best_model_name]
    best_artifacts = artifacts[best_model_name]

    with timed_stage("plotting and analysis outputs", LOGGER):
        _save_core_outputs(
            output_dir=options.output_dir,
            metrics_df=metrics_df,
            artifacts=artifacts,
            best_model_name=best_model_name,
            best_artifacts=best_artifacts,
            threshold_results=threshold_results,
            business_threshold_results=business_threshold_results,
            X_test=X_test,
            y_test=y_test,
            top_leads=options.top_leads,
        )

        importance_df = calculate_permutation_importance(
            best_model,
            X_test,
            y_test,
            n_repeats=options.permutation_repeats,
            max_rows=options.permutation_max_rows,
            random_state=options.random_state,
        )
        importance_df.to_csv(options.output_dir / "feature_importance.csv", index=False)
        save_feature_importance_plot(
            importance_df,
            options.output_dir / "feature_importance_top10.png",
        )

        encoded_importance_df, original_model_importance_df = model_feature_importance(
            best_model,
            X.columns.tolist(),
        )
        encoded_importance_df.to_csv(
            options.output_dir / "feature_importance_model_encoded.csv",
            index=False,
        )
        original_model_importance_df.to_csv(
            options.output_dir / "feature_importance_model_original.csv",
            index=False,
        )
        save_model_importance_plot(
            original_model_importance_df,
            options.output_dir / "feature_importance_model_original_top10.png",
        )

        business_impact = lead_prioritisation_analysis(
            y_test,
            best_artifacts["y_score"],
            cost_per_contact=options.cost_per_contact,
            value_per_conversion=options.value_per_conversion,
        )
        business_impact.to_csv(options.output_dir / "business_impact.csv", index=False)
        save_lift_chart(business_impact, options.output_dir / "lift_chart.png")

        fairness_df = fairness_slice_analysis(
            X_test,
            y_test,
            best_artifacts["y_pred"],
        )
        fairness_df.to_csv(
            options.output_dir / "fairness_slice_analysis.csv",
            index=False,
        )

    probability_metrics_df, calibrated_best_model, calibrated_threshold = (
        _run_probability_calibration(
            options=options,
            best_model_name=best_model_name,
            best_model=best_model,
            best_model_threshold=best_model_threshold,
            best_params=best_params,
            X_model_train=X_model_train,
            y_model_train=y_model_train,
            X_validation=X_validation,
            y_validation=y_validation,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
    )

    if options.run_learning_curve:
        with timed_stage("learning curve", LOGGER):
            learning_curve_df = save_learning_curve_plot(
                best_model,
                X_train,
                y_train,
                options.output_dir / "learning_curve_best_model.png",
                cv=min(3, options.cv_folds),
            )
            learning_curve_df.to_csv(
                options.output_dir / "learning_curve_best_model.csv",
                index=False,
            )

    if options.run_stability_check:
        with timed_stage("stability check", LOGGER):
            stability_seeds = [
                options.random_state,
                options.random_state + 7,
                options.random_state + 21,
            ]
            stability_df, stability_summary_df = run_stability_check(
                best_model_name,
                best_model,
                X,
                y,
                best_model_threshold,
                stability_seeds,
            )
            stability_df.to_csv(
                options.output_dir / "stability_metrics.csv", index=False
            )
            stability_summary_df.to_csv(
                options.output_dir / "stability_metrics_summary.csv",
                index=False,
            )

    with timed_stage("leakage demonstration", LOGGER):
        run_leakage_experiment(
            loaded.source_path,
            options.output_dir,
            random_state=options.random_state,
            max_rows=5000 if options.mode == "fast" else 10000,
        )

    with timed_stage("cost-sensitivity analysis", LOGGER):
        run_cost_sensitivity_analysis(
            y_test,
            best_artifacts["y_score"],
            options.output_dir,
        )

    with timed_stage("saving model artifacts and reports", LOGGER):
        _save_model_artifacts(
            options=options,
            loaded=loaded,
            X=X,
            metrics_df=metrics_df,
            best_model_name=best_model_name,
            best_model=best_model,
            best_model_threshold=best_model_threshold,
            business_threshold_results=business_threshold_results,
            fitted_models=fitted_models,
            calibrated_best_model=calibrated_best_model,
            calibrated_threshold=calibrated_threshold,
            probability_metrics_df=probability_metrics_df,
        )
        write_auto_report(
            output_dir=options.output_dir,
            metrics_df=metrics_df,
            best_model_name=best_model_name,
            business_impact=business_impact,
            dropped_columns=loaded.dropped_columns,
            dataset_path=str(loaded.source_path),
            cost_per_contact=options.cost_per_contact,
            value_per_conversion=options.value_per_conversion,
        )
        write_model_comparison_summary(
            output_dir=options.output_dir,
            metrics_df=metrics_df,
            cv_metrics_df=cv_metrics_df,
            business_threshold_test_value_df=business_threshold_test_value_df,
            probability_metrics_df=probability_metrics_df,
            business_impact=business_impact,
        )
        write_run_summary(
            output_dir=options.output_dir,
            options=options,
            dataset_path=str(loaded.source_path),
            row_count=len(X),
            feature_count=X.shape[1],
            train_count=len(X_train),
            validation_count=len(X_validation),
            test_count=len(X_test),
            dropped_columns=loaded.dropped_columns,
            best_model_name=best_model_name,
            thresholds=thresholds,
            business_thresholds=business_thresholds,
            metrics_df=metrics_df,
            calibrated_metrics_df=probability_metrics_df,
        )

    _log_final_summary(
        options=options,
        dataset_path=loaded.source_path,
        row_count=len(X),
        feature_count=X.shape[1],
        dropped_columns=loaded.dropped_columns,
        best_model_name=best_model_name,
        metrics_df=metrics_df,
    )


def _build_pipelines_with_params(
    options: RunOptions,
    training_features: pd.DataFrame,
    best_params: dict[str, dict[str, object]],
) -> OrderedDict:
    """Create model pipelines and apply tuned parameters when available."""
    models = create_model_dict(
        random_state=options.random_state,
        include_extra_models=options.include_extra_models,
        skip_knn=options.skip_knn,
    )
    pipelines = create_model_pipelines(models, training_features)
    for model_name, params in best_params.items():
        if model_name in pipelines and params:
            pipelines[model_name].set_params(**params)
    return pipelines


def _business_threshold_tuning(
    fitted_tuning_models: dict,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    options: RunOptions,
) -> pd.DataFrame:
    """Tune thresholds for estimated business value on validation data."""
    frames = []
    for model_name, model in fitted_tuning_models.items():
        validation_scores = get_positive_class_scores(model, X_validation)
        frames.append(
            business_threshold_tuning_for_model(
                model_name,
                y_validation,
                validation_scores,
                threshold_grid(),
                cost_per_contact=options.cost_per_contact,
                value_per_conversion=options.value_per_conversion,
            )
        )
    return pd.concat(frames, ignore_index=True)


def _business_threshold_test_values(
    fitted_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    business_thresholds: dict[str, float],
    options: RunOptions,
) -> pd.DataFrame:
    """Evaluate validation-selected business thresholds on the test set."""
    frames = []
    for model_name, model in fitted_models.items():
        test_scores = get_positive_class_scores(model, X_test)
        frames.append(
            business_threshold_tuning_for_model(
                model_name,
                y_test,
                test_scores,
                np.array([business_thresholds[model_name]]),
                cost_per_contact=options.cost_per_contact,
                value_per_conversion=options.value_per_conversion,
            )
        )
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values("estimated_net_value", ascending=False)
        .reset_index(drop=True)
    )


def _save_core_outputs(
    *,
    output_dir,
    metrics_df: pd.DataFrame,
    artifacts: dict[str, dict[str, object]],
    best_model_name: str,
    best_artifacts: dict[str, object],
    threshold_results: pd.DataFrame,
    business_threshold_results: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    top_leads: int,
) -> None:
    """Save the standard evaluation charts and CSV outputs."""
    (output_dir / "classification_report_best_model.txt").write_text(
        str(best_artifacts["classification_report"]),
        encoding="utf-8",
    )
    save_confusion_matrix(
        best_artifacts["confusion_matrix"],
        output_dir / "confusion_matrix_best_model.png",
    )
    confusion_matrix_df = save_all_confusion_matrices(artifacts, output_dir)
    confusion_matrix_df.to_csv(
        output_dir / "confusion_matrices_all_models.csv",
        index=False,
    )
    save_roc_curve(
        y_test, best_artifacts["y_score"], output_dir / "roc_curve_best_model.png"
    )
    save_precision_recall_curve(
        y_test,
        best_artifacts["y_score"],
        output_dir / "precision_recall_curve_best_model.png",
    )
    save_probability_distribution(
        y_test,
        best_artifacts["y_score"],
        output_dir / "predicted_probability_distribution_best_model.png",
        title=f"Predicted Probability Distribution - {best_model_name}",
    )
    save_threshold_comparison_plot(
        threshold_results,
        business_threshold_results,
        best_model_name,
        output_dir / "threshold_comparison_best_model.png",
    )
    save_error_analysis(
        X_test,
        y_test,
        best_artifacts["y_pred"],
        best_artifacts["y_score"],
        output_dir,
    )
    save_top_leads(
        X_test,
        y_test,
        best_artifacts["y_score"],
        output_dir / "top_leads.csv",
        top_n=top_leads,
    )
    save_model_comparison_bar(
        metrics_df,
        "f1",
        output_dir / "model_comparison_f1.png",
        "Model Comparison by Test F1-score",
    )
    save_model_comparison_bar(
        metrics_df,
        "roc_auc",
        output_dir / "model_comparison_roc_auc.png",
        "Model Comparison by Test ROC-AUC",
    )


def _run_probability_calibration(
    *,
    options: RunOptions,
    best_model_name: str,
    best_model,
    best_model_threshold: float,
    best_params: dict[str, dict[str, object]],
    X_model_train: pd.DataFrame,
    y_model_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, object | None, float | None]:
    """Run optional probability calibration and always save base quality outputs."""
    probability_metrics_rows = [
        probability_quality_row(
            best_model_name,
            "base",
            best_model,
            X_test,
            y_test,
            best_model_threshold,
        )
    ]
    calibration_frames = [
        calibration_curve_frame(best_model_name, "base", best_model, X_test, y_test)
    ]

    calibrated_best_model = None
    calibrated_threshold = None
    if options.run_calibration:
        with timed_stage("probability calibration", LOGGER):
            best_model_factory = OrderedDict(
                {
                    best_model_name: create_model_dict(
                        random_state=options.random_state,
                        include_extra_models=True,
                        skip_knn=False,
                    )[best_model_name]
                }
            )
            calibrated_tuning_base = create_model_pipelines(
                best_model_factory,
                X_model_train,
            )[best_model_name]
            if best_params.get(best_model_name):
                calibrated_tuning_base.set_params(**best_params[best_model_name])
            calibrated_tuning_model = create_calibrated_model(
                calibrated_tuning_base,
                folds=options.calibration_folds,
                method=options.calibration_method,
            )
            LOGGER.info("Calibrating %s for threshold tuning...", best_model_name)
            calibrated_tuning_model.fit(X_model_train, y_model_train)
            calibrated_threshold_results = tune_threshold_for_model(
                f"{best_model_name} (Calibrated)",
                calibrated_tuning_model,
                X_validation,
                y_validation,
            )
            calibrated_threshold_results.to_csv(
                options.output_dir / "calibrated_threshold_tuning.csv",
                index=False,
            )
            calibrated_threshold = float(
                calibrated_threshold_results.sort_values(
                    by=["f1", "precision", "recall"],
                    ascending=[False, False, False],
                ).iloc[0]["threshold"]
            )

            calibrated_final_base = create_model_pipelines(
                best_model_factory,
                X_train,
            )[best_model_name]
            if best_params.get(best_model_name):
                calibrated_final_base.set_params(**best_params[best_model_name])
            calibrated_best_model = create_calibrated_model(
                calibrated_final_base,
                folds=options.calibration_folds,
                method=options.calibration_method,
            )
            LOGGER.info("Training calibrated %s...", best_model_name)
            calibrated_best_model.fit(X_train, y_train)
            calibrated_artifacts = evaluate_model(
                f"{best_model_name} (Calibrated)",
                calibrated_best_model,
                X_test,
                y_test,
                threshold=calibrated_threshold,
            )
            probability_metrics_rows.append(
                probability_quality_row(
                    best_model_name,
                    f"calibrated_{options.calibration_method}",
                    calibrated_best_model,
                    X_test,
                    y_test,
                    calibrated_threshold,
                )
            )
            calibration_frames.append(
                calibration_curve_frame(
                    best_model_name,
                    f"calibrated_{options.calibration_method}",
                    calibrated_best_model,
                    X_test,
                    y_test,
                )
            )
            save_probability_distribution(
                y_test,
                calibrated_artifacts["y_score"],
                options.output_dir
                / "predicted_probability_distribution_calibrated.png",
                title=f"Predicted Probability Distribution - Calibrated {best_model_name}",
            )
            business_impact_calibrated = lead_prioritisation_analysis(
                y_test,
                calibrated_artifacts["y_score"],
                cost_per_contact=options.cost_per_contact,
                value_per_conversion=options.value_per_conversion,
            )
            business_impact_calibrated.to_csv(
                options.output_dir / "business_impact_calibrated.csv",
                index=False,
            )

    probability_metrics_df = pd.DataFrame(probability_metrics_rows)
    probability_metrics_df.to_csv(
        options.output_dir / "probability_calibration_metrics.csv",
        index=False,
    )
    calibration_df = pd.concat(calibration_frames, ignore_index=True)
    calibration_df.to_csv(options.output_dir / "calibration_curve.csv", index=False)
    save_calibration_curve(
        calibration_df,
        options.output_dir / "calibration_curve.png",
    )
    return probability_metrics_df, calibrated_best_model, calibrated_threshold


def _save_model_artifacts(
    *,
    options: RunOptions,
    loaded,
    X: pd.DataFrame,
    metrics_df: pd.DataFrame,
    best_model_name: str,
    best_model,
    best_model_threshold: float,
    business_threshold_results: pd.DataFrame,
    fitted_models: dict,
    calibrated_best_model,
    calibrated_threshold: float | None,
    probability_metrics_df: pd.DataFrame,
) -> None:
    """Persist trained model artifacts for scoring and review."""
    common_metadata = {
        "feature_columns": X.columns.tolist(),
        "dropped_columns": loaded.dropped_columns,
        "dataset_path": str(loaded.source_path),
        "model_selection_method": "validation_f1_with_roc_auc_tiebreak",
    }
    joblib.dump(
        {
            "best_model_name": best_model_name,
            "model": best_model,
            "threshold": best_model_threshold,
            "metrics": metrics_df.to_dict(orient="records"),
            **common_metadata,
        },
        options.output_dir / "best_model.joblib",
    )

    selected_business_df = selected_business_thresholds_frame(
        business_threshold_results
    )
    business_selected_model_name = str(selected_business_df.iloc[0]["model"])
    business_selected_threshold = float(selected_business_df.iloc[0]["threshold"])
    joblib.dump(
        {
            "best_model_name": business_selected_model_name,
            "selection_strategy": "business_net_value",
            "model": fitted_models[business_selected_model_name],
            "threshold": business_selected_threshold,
            "business_threshold_metrics": selected_business_df.to_dict(
                orient="records"
            ),
            **common_metadata,
        },
        options.output_dir / "business_selected_model.joblib",
    )

    if calibrated_best_model is not None and calibrated_threshold is not None:
        joblib.dump(
            {
                "best_model_name": best_model_name,
                "model_variant": f"calibrated_{options.calibration_method}",
                "model": calibrated_best_model,
                "threshold": calibrated_threshold,
                "metrics": probability_metrics_df.to_dict(orient="records"),
                **common_metadata,
            },
            options.output_dir / "calibrated_best_model.joblib",
        )


def _log_final_summary(
    *,
    options: RunOptions,
    dataset_path,
    row_count: int,
    feature_count: int,
    dropped_columns: list[str],
    best_model_name: str,
    metrics_df: pd.DataFrame,
) -> None:
    """Log a concise end-of-run summary."""
    best_row = metrics_df.loc[metrics_df["model"] == best_model_name].iloc[0]
    LOGGER.info("Customer Conversion ML project finished successfully.")
    LOGGER.info("Mode: %s", options.mode)
    LOGGER.info("Dataset used: %s", dataset_path)
    LOGGER.info("Rows: %s; features used: %s", f"{row_count:,}", feature_count)
    LOGGER.info(
        "Dropped leakage columns: %s",
        ", ".join(dropped_columns) if dropped_columns else "None",
    )
    LOGGER.info("Best model selected by validation F1: %s", best_model_name)
    LOGGER.info("Selected threshold: %.2f", best_row["threshold"])
    LOGGER.info(
        "Key test metrics: F1=%.4f, ROC-AUC=%.4f, PR-AUC=%.4f, "
        "Recall=%.4f, Precision=%.4f",
        best_row["f1"],
        best_row["roc_auc"],
        best_row["pr_auc"],
        best_row["recall"],
        best_row["precision"],
    )
    LOGGER.info("Outputs saved to: %s", options.output_dir.resolve())
