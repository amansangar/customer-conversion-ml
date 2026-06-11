"""Model definitions and training helpers."""

from __future__ import annotations

import logging
from collections import OrderedDict

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import (
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import CROSS_VALIDATION_FOLDS, RANDOM_STATE
from .preprocessing import create_preprocessor

LOGGER = logging.getLogger(__name__)

BASELINE_MODEL_NAME = "Majority Class Baseline"
KNN_MODEL_NAME = "K-Nearest Neighbours"
DEFAULT_KNN_MAX_SAMPLES = 1500

CORE_MODEL_NAMES = {
    BASELINE_MODEL_NAME,
    "Logistic Regression",
    KNN_MODEL_NAME,
    "Decision Tree",
    "Random Forest",
}


def create_model_dict(
    random_state: int = RANDOM_STATE,
    include_extra_models: bool = True,
    skip_knn: bool = False,
) -> OrderedDict[str, ClassifierMixin]:
    """Create the supervised learning models used in the comparison."""
    models: OrderedDict[str, ClassifierMixin] = OrderedDict(
        {
            BASELINE_MODEL_NAME: DummyClassifier(
                strategy="most_frequent",
                random_state=random_state,
            ),
            "Logistic Regression": LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="liblinear",
                random_state=random_state,
            ),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=25,
                class_weight="balanced",
                random_state=random_state,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=150,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
        }
    )
    if not skip_knn:
        models = OrderedDict(
            [
                (BASELINE_MODEL_NAME, models[BASELINE_MODEL_NAME]),
                ("Logistic Regression", models["Logistic Regression"]),
                (KNN_MODEL_NAME, KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
                ("Decision Tree", models["Decision Tree"]),
                ("Random Forest", models["Random Forest"]),
            ]
        )

    if not include_extra_models:
        return models

    models.update(
        {
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=150,
                min_samples_leaf=10,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.08,
                max_depth=3,
                min_samples_leaf=20,
                random_state=random_state,
            ),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.08,
                max_leaf_nodes=31,
                l2_regularization=0.01,
                class_weight="balanced",
                random_state=random_state,
            ),
        }
    )
    return models


def maybe_sample_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    max_samples: int | None,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return a stratified training sample when a model is intentionally capped."""
    if max_samples is None or max_samples <= 0 or len(X_train) <= max_samples:
        return X_train, y_train

    sampled_X, _, sampled_y, _ = train_test_split(
        X_train,
        y_train,
        train_size=max_samples,
        random_state=random_state,
        stratify=y_train,
    )
    return sampled_X, sampled_y


def create_model_pipelines(
    models: OrderedDict[str, ClassifierMixin],
    training_features: pd.DataFrame,
) -> OrderedDict[str, Pipeline]:
    """Wrap each estimator in a preprocessing and modelling pipeline."""
    pipelines: OrderedDict[str, Pipeline] = OrderedDict()
    for model_name, model in models.items():
        pipelines[model_name] = Pipeline(
            steps=[
                ("preprocessor", create_preprocessor(training_features)),
                ("model", model),
            ]
        )
    return pipelines


def fit_models(
    pipelines: OrderedDict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    knn_max_samples: int | None = DEFAULT_KNN_MAX_SAMPLES,
    random_state: int = RANDOM_STATE,
) -> OrderedDict[str, Pipeline]:
    """Fit all model pipelines."""
    fitted: OrderedDict[str, Pipeline] = OrderedDict()
    for model_name, pipeline in pipelines.items():
        fit_X, fit_y = X_train, y_train
        if model_name == KNN_MODEL_NAME:
            fit_X, fit_y = maybe_sample_training_data(
                X_train,
                y_train,
                knn_max_samples,
                random_state=random_state,
            )
            if len(fit_X) < len(X_train):
                LOGGER.info(
                    "Training %s on a stratified sample of %s rows "
                    "(--knn-max-samples).",
                    model_name,
                    len(fit_X),
                )
        LOGGER.info("Training %s...", model_name)
        fitted[model_name] = pipeline.fit(fit_X, fit_y)
    return fitted


def cross_validate_model_pipelines(
    models: OrderedDict[str, ClassifierMixin],
    features: pd.DataFrame,
    target: pd.Series,
    folds: int = CROSS_VALIDATION_FOLDS,
    random_state: int = RANDOM_STATE,
    knn_max_samples: int | None = DEFAULT_KNN_MAX_SAMPLES,
) -> pd.DataFrame:
    """Run stratified cross-validation for all model pipelines."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    rows: list[dict[str, float | str | int]] = []
    for model_name, pipeline in create_model_pipelines(models, features).items():
        model_features, model_target = features, target
        if model_name == KNN_MODEL_NAME:
            model_features, model_target = maybe_sample_training_data(
                features,
                target,
                knn_max_samples,
                random_state=random_state,
            )
        LOGGER.info("Cross-validating %s...", model_name)
        scores = cross_validate(
            pipeline,
            model_features,
            model_target,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )
        row: dict[str, float | str | int] = {"model": model_name, "folds": folds}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std())
        rows.append(row)

    return pd.DataFrame(rows).sort_values("f1_mean", ascending=False)


def hyperparameter_spaces() -> dict[str, dict[str, list[object]]]:
    """Return compact search spaces for coursework-friendly tuning."""
    return {
        "Logistic Regression": {
            "model__C": [0.1, 0.5, 1.0, 2.0, 5.0],
        },
        KNN_MODEL_NAME: {
            "model__n_neighbors": [3, 5, 9, 15, 21],
            "model__weights": ["uniform", "distance"],
            "model__metric": ["minkowski", "manhattan"],
        },
        "Decision Tree": {
            "model__max_depth": [4, 6, 8, 12, None],
            "model__min_samples_leaf": [10, 25, 50],
            "model__min_samples_split": [2, 20, 50],
        },
        "Random Forest": {
            "model__n_estimators": [100, 150],
            "model__max_depth": [8, 14, None],
            "model__min_samples_leaf": [5, 10, 25],
            "model__max_features": ["sqrt", "log2", 0.5],
        },
        "Extra Trees": {
            "model__n_estimators": [100, 150],
            "model__max_depth": [8, 14, None],
            "model__min_samples_leaf": [5, 10, 25],
            "model__max_features": ["sqrt", "log2", 0.5],
        },
        "Gradient Boosting": {
            "model__n_estimators": [50, 100, 150],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3],
            "model__min_samples_leaf": [10, 25],
        },
        "Hist Gradient Boosting": {
            "model__max_iter": [100, 150],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_leaf_nodes": [15, 31],
            "model__l2_regularization": [0.0, 0.01, 0.1],
        },
    }


def tune_hyperparameters(
    models: OrderedDict[str, ClassifierMixin],
    training_features: pd.DataFrame,
    training_target: pd.Series,
    folds: int = 2,
    n_iter: int = 4,
    random_state: int = RANDOM_STATE,
    knn_max_samples: int | None = DEFAULT_KNN_MAX_SAMPLES,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Tune compact hyperparameter spaces and return best params by model."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    search_spaces = hyperparameter_spaces()
    rows: list[dict[str, object]] = []
    best_params: dict[str, dict[str, object]] = {}

    for model_name, pipeline in create_model_pipelines(
        models, training_features
    ).items():
        if model_name not in CORE_MODEL_NAMES:
            best_params[model_name] = {}
            continue
        params = search_spaces.get(model_name, {})
        if not params:
            best_params[model_name] = {}
            continue

        parameter_count = len(list(ParameterGrid(params)))
        search_features, search_target = training_features, training_target
        if model_name == KNN_MODEL_NAME:
            search_features, search_target = maybe_sample_training_data(
                training_features,
                training_target,
                knn_max_samples,
                random_state=random_state,
            )

        search = RandomizedSearchCV(
            pipeline,
            param_distributions=params,
            n_iter=min(n_iter, parameter_count),
            scoring="f1",
            cv=cv,
            random_state=random_state,
            n_jobs=1,
            refit=True,
        )
        LOGGER.info("Hyperparameter tuning %s...", model_name)
        search.fit(search_features, search_target)
        best_params[model_name] = dict(search.best_params_)
        rows.append(
            {
                "model": model_name,
                "best_cv_f1": float(search.best_score_),
                "best_params": json_dumps_params(search.best_params_),
            }
        )

    return pd.DataFrame(rows).sort_values("best_cv_f1", ascending=False), best_params


def json_dumps_params(params: dict[str, object]) -> str:
    """Serialize parameter dictionaries consistently for CSV output."""
    import json

    return json.dumps(params, sort_keys=True)
