"""Scikit-learn DataFrame-preserving preprocessing and model pipeline builders.

All preprocessing transformers use ``set_output(transform="pandas")`` so that
column names and DataFrame structure are preserved end-to-end from raw input
DataFrames into the downstream estimator.
"""

from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - optional until xgboost is installed
    XGBClassifier = None

from disease_prediction.config import RANDOM_STATE, DiseaseConfig


def build_preprocessor(config: DiseaseConfig) -> ColumnTransformer:
    """Build a leak-free, DataFrame-preserving ``ColumnTransformer``.

    Numeric columns are imputed with the median and scaled using ``RobustScaler``.
    Categorical columns (when present) are imputed with the most frequent value
    and one-hot encoded with ``handle_unknown="ignore"``.

    Args:
        config: Disease configuration specifying numeric and categorical features.

    Returns:
        Configured ``ColumnTransformer`` whose ``transform`` output is a
        ``pandas.DataFrame`` with preserved feature names.
    """
    transformers: list[tuple[str, Any, list[str]]] = []

    if config.numeric_features:
        numeric_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", RobustScaler()),
            ]
        ).set_output(transform="pandas")
        transformers.append(("num", numeric_pipe, config.numeric_features))

    if config.categorical_features:
        categorical_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        ).set_output(transform="pandas")
        transformers.append(("cat", categorical_pipe, config.categorical_features))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def get_candidate_models(
    random_state: int = RANDOM_STATE,
) -> dict[str, tuple[BaseEstimator, dict[str, list[Any]]]]:
    """Return candidate estimators and their hyperparameter search grids.

    Args:
        random_state: Seed for reproducible model initialization.

    Returns:
        Mapping from model family name to ``(estimator, param_grid)``.
    """
    candidates: dict[str, tuple[BaseEstimator, dict[str, list[Any]]]] = {
        "logistic_regression": (
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            ),
            {
                "classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            },
        ),
        "random_forest": (
            RandomForestClassifier(
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [4, 8, None],
                "classifier__min_samples_leaf": [1, 3, 5],
            },
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(
                random_state=random_state,
            ),
            {
                "classifier__learning_rate": [0.03, 0.08, 0.15],
                "classifier__max_iter": [100, 200],
                "classifier__max_leaf_nodes": [15, 31],
                "classifier__l2_regularization": [0.0, 1.0],
            },
        ),
        "svc_rbf": (
            CalibratedClassifierCV(
                estimator=SVC(
                    kernel="rbf",
                    class_weight="balanced",
                    random_state=random_state,
                ),
                cv=3,
                ensemble=False,
            ),
            {
                "classifier__estimator__C": [0.5, 1.0, 5.0, 10.0],
                "classifier__estimator__gamma": ["scale", "auto"],
            },
        ),
    }

    if XGBClassifier is not None:
        candidates["xgboost"] = (
            XGBClassifier(
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
            },
        )

    return candidates


def build_training_pipeline(
    config: DiseaseConfig,
    estimator: BaseEstimator,
) -> Pipeline:
    """Combine a DataFrame-preserving preprocessor and classifier into a ``Pipeline``.

    Args:
        config: Disease configuration defining feature schemas.
        estimator: Scikit-learn compatible classifier instance.

    Returns:
        End-to-end ``Pipeline`` accepting a raw ``pandas.DataFrame`` of features.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(config)),
            ("classifier", estimator),
        ]
    )
