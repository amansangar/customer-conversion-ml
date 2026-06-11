from pathlib import Path
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest

from scripts.make_submission_zip import should_exclude
from src.business_analysis import (
    business_threshold_tuning_for_model,
    lead_prioritisation_analysis,
)
from src.data_loader import load_bank_marketing_data
from src.evaluate import threshold_grid, tune_threshold_for_model
from src.feature_engineering import add_feature_engineering
from src.main import RunOptions, options_from_args, run, selected_thresholds_frame
from src.predict import score_csv
from src.preprocessing import create_preprocessor
from src.train_models import (
    BASELINE_MODEL_NAME,
    create_model_dict,
    create_model_pipelines,
)


def make_tiny_dataset():
    X = pd.DataFrame(
        {
            "age": [24, 31, 45, 52, 38, 67, 29, 41, 55, 36],
            "campaign": [1, 2, 1, 3, 2, 1, 4, 2, 1, 3],
            "job": [
                "admin.",
                "technician",
                "services",
                "retired",
                "management",
                "retired",
                "student",
                "blue-collar",
                "admin.",
                "technician",
            ],
            "education": [
                "university.degree",
                "professional.course",
                "high.school",
                "basic.9y",
                "university.degree",
                "basic.4y",
                "high.school",
                "basic.6y",
                "university.degree",
                "professional.course",
            ],
        }
    )
    y = pd.Series([0, 1, 0, 1, 0, 1, 1, 0, 0, 1], name="y")
    return X, y


def test_preprocessing_pipeline_can_be_created():
    X, _ = make_tiny_dataset()
    preprocessor = create_preprocessor(X)
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == len(X)


def test_model_dictionary_can_be_created():
    models = create_model_dict()
    assert {
        "Majority Class Baseline",
        "Logistic Regression",
        "K-Nearest Neighbours",
        "Decision Tree",
        "Random Forest",
        "Extra Trees",
        "Gradient Boosting",
        "Hist Gradient Boosting",
    }.issubset(models.keys())


def test_tiny_dataset_can_pass_through_model_pipeline():
    X, y = make_tiny_dataset()
    models = create_model_dict()
    pipelines = create_model_pipelines(models, X)
    pipeline = pipelines["Logistic Regression"]
    pipeline.fit(X, y)
    predictions = pipeline.predict(X)
    assert len(predictions) == len(y)


def test_loader_maps_target_and_drops_duration(tmp_path):
    csv_path = tmp_path / "bank-additional-full.csv"
    csv_path.write_text(
        "\n".join(
            [
                "age;duration;job;y",
                "30;120;admin.;yes",
                "42;60;technician;no",
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_bank_marketing_data(download_if_missing=False, data_dir=tmp_path)

    assert "duration" not in loaded.features.columns
    assert loaded.target.tolist() == [1, 0]
    assert loaded.dropped_columns == ["duration"]


def test_missing_dataset_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bank_marketing_data(download_if_missing=False, data_dir=tmp_path)


def test_threshold_tuning_returns_best_threshold_row():
    X, y = make_tiny_dataset()
    pipeline = create_model_pipelines(create_model_dict(), X)["Logistic Regression"]
    pipeline.fit(X, y)

    results = tune_threshold_for_model("Logistic Regression", pipeline, X, y)

    assert {"threshold", "f1", "precision", "recall"}.issubset(results.columns)
    assert results["threshold"].between(0.05, 0.95).all()


def test_business_impact_calculation_has_expected_net_value():
    y = pd.Series([1, 0, 1, 0])
    scores = pd.Series([0.9, 0.8, 0.2, 0.1]).to_numpy()

    result = lead_prioritisation_analysis(
        y,
        scores,
        cost_per_contact=5,
        value_per_conversion=100,
    )
    top_50 = result.loc[result["segment"] == "top_20_percent"].iloc[0]

    assert top_50["customers_contacted"] == 1
    assert top_50["estimated_net_value"] == 95


def test_business_threshold_tuning_prefers_profitable_contacts():
    y = pd.Series([1, 0, 1, 0])
    scores = pd.Series([0.9, 0.7, 0.6, 0.1]).to_numpy()

    result = business_threshold_tuning_for_model(
        "Example",
        y,
        scores,
        threshold_grid(),
        cost_per_contact=5,
        value_per_conversion=100,
    )

    best = result.sort_values("estimated_net_value", ascending=False).iloc[0]
    assert best["estimated_net_value"] > 0
    assert 0.05 <= best["threshold"] <= 0.95


def test_prediction_script_scores_csv(tmp_path):
    X, y = make_tiny_dataset()
    pipeline = create_model_pipelines(create_model_dict(), X)["Logistic Regression"]
    pipeline.fit(X, y)

    model_path = tmp_path / "model.joblib"
    joblib.dump(
        {
            "model": pipeline,
            "feature_columns": X.columns.tolist(),
            "threshold": 0.5,
        },
        model_path,
    )
    input_path = tmp_path / "customers.csv"
    X.head(3).to_csv(input_path, index=False)
    output_path = tmp_path / "predictions.csv"

    scored = score_csv(input_path, output_path, model_path)

    assert output_path.exists()
    assert "conversion_probability" in scored.columns
    assert "predicted_conversion" in scored.columns
    assert len(scored) == 3


def test_feature_engineering_creates_expected_columns():
    X, _ = make_tiny_dataset()
    X["pdays"] = [999, 3, 999, 6, 999, 2, 999, 4, 999, 7]
    X["previous"] = [0, 1, 0, 2, 0, 1, 0, 3, 0, 1]
    X["poutcome"] = ["nonexistent", "success"] * 5

    engineered = add_feature_engineering(X)

    assert "was_previously_contacted" in engineered.columns
    assert "contact_intensity" in engineered.columns
    assert "campaign_high" in engineered.columns
    assert "age_band" in engineered.columns
    assert "previous_campaign_success" in engineered.columns


def test_output_schema_for_selected_thresholds():
    frame = pd.DataFrame(
        {
            "model": ["A", "A", "B"],
            "threshold": [0.2, 0.4, 0.3],
            "f1": [0.1, 0.5, 0.2],
            "precision": [0.2, 0.4, 0.3],
            "recall": [0.3, 0.6, 0.4],
        }
    )

    selected = selected_thresholds_frame(frame)

    assert {"model", "threshold", "f1", "precision", "recall"}.issubset(
        selected.columns
    )
    assert selected.loc[selected["model"] == "A", "threshold"].iloc[0] == 0.4


def test_options_from_args_fast_mode_disables_expensive_defaults(tmp_path):
    args = SimpleNamespace(
        mode="fast",
        dataset_path=None,
        output_dir=tmp_path,
        random_state=42,
        download=True,
        cross_validation=None,
        calibration=None,
        calibration_method="sigmoid",
        hyperparameter_tuning=None,
        stability_check=None,
        learning_curve=None,
        extra_models=None,
        clean_output=False,
        cv_folds=3,
        calibration_folds=3,
        permutation_repeats=None,
        permutation_max_rows=None,
        hyperparameter_folds=2,
        hyperparameter_iter=4,
        cost_per_contact=5.0,
        value_per_conversion=100.0,
        top_leads=100,
        knn_max_samples=1500,
        skip_knn=False,
    )

    options = options_from_args(args)

    assert not options.run_cross_validation
    assert not options.run_calibration
    assert not options.run_hyperparameter_tuning
    assert not options.run_stability_check
    assert not options.run_learning_curve
    assert not options.include_extra_models
    assert options.knn_max_samples == 1500


def test_packaging_excludes_unwanted_paths():
    root = Path.cwd()
    assert should_exclude(root / ".venv" / "file.py")
    assert should_exclude(
        root / "outputs" / "best_model.joblib",
        include_outputs=True,
    )


def test_prediction_errors_on_missing_required_columns(tmp_path):
    X, y = make_tiny_dataset()
    pipeline = create_model_pipelines(create_model_dict(), X)["Logistic Regression"]
    pipeline.fit(X, y)
    model_path = tmp_path / "model.joblib"
    joblib.dump(
        {
            "model": pipeline,
            "feature_columns": X.columns.tolist(),
            "threshold": 0.5,
        },
        model_path,
    )
    input_path = tmp_path / "bad_customers.csv"
    pd.DataFrame({"age": [30]}).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="missing required feature columns"):
        score_csv(input_path, tmp_path / "predictions.csv", model_path)


def test_prediction_top_n_limits_output(tmp_path):
    X, y = make_tiny_dataset()
    pipeline = create_model_pipelines(create_model_dict(), X)["Logistic Regression"]
    pipeline.fit(X, y)
    model_path = tmp_path / "model.joblib"
    joblib.dump(
        {
            "model": pipeline,
            "feature_columns": X.columns.tolist(),
            "threshold": 0.5,
        },
        model_path,
    )
    input_path = tmp_path / "customers.csv"
    X.to_csv(input_path, index=False)

    scored = score_csv(
        input_path,
        tmp_path / "top_predictions.csv",
        model_path,
        top_n=2,
    )

    assert len(scored) == 2


def synthetic_bank_csv(tmp_path):
    rows = []
    jobs = ["admin.", "technician", "services", "retired"]
    education = ["university.degree", "high.school", "basic.9y", "professional.course"]
    marital = ["single", "married", "divorced", "single"]
    for index in range(80):
        converted = index % 5 == 0 or index % 11 == 0
        rows.append(
            {
                "age": 24 + (index % 48),
                "job": jobs[index % len(jobs)],
                "marital": marital[index % len(marital)],
                "education": education[index % len(education)],
                "default": "no",
                "housing": "yes" if index % 2 else "no",
                "loan": "no",
                "contact": "cellular",
                "month": "may" if index % 2 else "jul",
                "day_of_week": "mon",
                "duration": 650 if converted else 80,
                "campaign": 1 + (index % 4),
                "pdays": 999 if index % 3 else 6,
                "previous": index % 3,
                "poutcome": "success" if converted and index % 2 else "nonexistent",
                "emp.var.rate": 1.1,
                "cons.price.idx": 93.2,
                "cons.conf.idx": -36.4,
                "euribor3m": 4.8,
                "nr.employed": 5191.0,
                "y": "yes" if converted else "no",
            }
        )
    csv_path = tmp_path / "bank-additional-full.csv"
    pd.DataFrame(rows).to_csv(csv_path, sep=";", index=False)
    return csv_path


def test_fast_pipeline_integration_outputs_and_artifact(tmp_path):
    csv_path = synthetic_bank_csv(tmp_path)
    output_dir = tmp_path / "outputs"

    run(
        RunOptions(
            mode="fast",
            dataset_path=csv_path,
            output_dir=output_dir,
            clean_output=True,
            download_if_missing=False,
            run_cross_validation=False,
            run_calibration=False,
            run_hyperparameter_tuning=False,
            run_stability_check=False,
            run_learning_curve=False,
            include_extra_models=False,
            permutation_repeats=1,
            permutation_max_rows=20,
            knn_max_samples=12,
            top_leads=5,
        )
    )

    required_outputs = [
        "model_metrics.csv",
        "best_model.joblib",
        "classification_report_best_model.txt",
        "business_impact.csv",
        "leakage_demonstration.csv",
        "cost_sensitivity_analysis.csv",
        "cost_sensitivity_summary.png",
        "model_selection_summary.csv",
    ]
    for filename in required_outputs:
        assert (output_dir / filename).exists()

    artifact = joblib.load(output_dir / "best_model.joblib")
    assert "duration" not in artifact["feature_columns"]

    metrics = pd.read_csv(output_dir / "model_metrics.csv")
    assert BASELINE_MODEL_NAME in set(metrics["model"])
    assert metrics["selected_by_validation"].sum() == 1


def test_prediction_script_scores_with_trained_artifact(tmp_path):
    csv_path = synthetic_bank_csv(tmp_path)
    output_dir = tmp_path / "outputs"
    run(
        RunOptions(
            mode="fast",
            dataset_path=csv_path,
            output_dir=output_dir,
            clean_output=True,
            download_if_missing=False,
            run_cross_validation=False,
            run_calibration=False,
            run_hyperparameter_tuning=False,
            run_stability_check=False,
            run_learning_curve=False,
            include_extra_models=False,
            permutation_repeats=1,
            permutation_max_rows=20,
            knn_max_samples=12,
        )
    )

    prediction_input = tmp_path / "prediction_rows.csv"
    source = pd.read_csv(csv_path, sep=";").drop(columns=["y"]).head(3)
    source.to_csv(prediction_input, sep=";", index=False)
    prediction_output = tmp_path / "predictions.csv"

    scored = score_csv(
        prediction_input,
        prediction_output,
        output_dir / "best_model.joblib",
        threshold=0.5,
    )

    assert prediction_output.exists()
    assert len(scored) == 3
    assert "conversion_probability" in scored.columns


def test_prediction_rejects_bad_threshold(tmp_path):
    X, y = make_tiny_dataset()
    pipeline = create_model_pipelines(create_model_dict(), X)["Logistic Regression"]
    pipeline.fit(X, y)
    model_path = tmp_path / "model.joblib"
    joblib.dump({"model": pipeline, "feature_columns": X.columns.tolist()}, model_path)
    input_path = tmp_path / "customers.csv"
    X.to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="threshold must be between 0 and 1"):
        score_csv(input_path, tmp_path / "predictions.csv", model_path, threshold=1.5)


def test_prediction_rejects_missing_paths_and_bad_limits(tmp_path):
    X, y = make_tiny_dataset()
    pipeline = create_model_pipelines(create_model_dict(), X)["Logistic Regression"]
    pipeline.fit(X, y)
    model_path = tmp_path / "model.joblib"
    joblib.dump({"model": pipeline, "feature_columns": X.columns.tolist()}, model_path)
    input_path = tmp_path / "customers.csv"
    X.to_csv(input_path, index=False)

    with pytest.raises(FileNotFoundError, match="Model artifact was not found"):
        score_csv(input_path, tmp_path / "predictions.csv", tmp_path / "missing.joblib")
    with pytest.raises(FileNotFoundError, match="Prediction input file was not found"):
        score_csv(tmp_path / "missing.csv", tmp_path / "predictions.csv", model_path)
    with pytest.raises(ValueError, match="top_n must be positive"):
        score_csv(input_path, tmp_path / "predictions.csv", model_path, top_n=0)
    with pytest.raises(ValueError, match="top_percent must be greater"):
        score_csv(input_path, tmp_path / "predictions.csv", model_path, top_percent=0)
