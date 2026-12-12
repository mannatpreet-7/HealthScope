"""Model training, cross-validation and evaluation.

Everything model-related goes through :func:`train_experiment`, which builds
leak-free sklearn pipelines (imputation and scaling are fit per fold) and returns
a self-contained result object for the views.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.config import FEATURES
from src.preprocessing import build_pipeline, split_features_target

METRIC_KEYS = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Balanced accuracy"]

# Metric keys use the same names throughout the UI ("F1-score", "ROC-AUC").
_SCORERS = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
}
_CV_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "balanced_accuracy": "Balanced accuracy",
}


def default_params() -> dict:
    """Sensible defaults for the interactive model controls."""
    return {
        "test_size": 0.20,
        "random_state": 42,
        "class_weight": "none",      # "none" | "balanced"
        "rf_n_estimators": 300,
        "rf_max_depth": 6,           # 0 means unlimited
        "rf_min_samples_leaf": 4,
        "logreg_C": 1.0,
    }


@dataclass
class ModelBundle:
    name: str
    pipeline: Pipeline
    y_true: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray
    metrics: Dict[str, float]
    cv: Dict[str, float]
    roc: pd.DataFrame
    confusion: np.ndarray
    importance: pd.Series
    importance_signed: bool


@dataclass
class Experiment:
    bundles: Dict[str, ModelBundle]
    feature_names: list
    y_test: np.ndarray
    y_train: np.ndarray
    n_train: int
    n_test: int
    params: dict = field(default_factory=dict)


# --- Estimators ------------------------------------------------------------
_LR_SIGNATURE = inspect.signature(LogisticRegression.__init__).parameters


def _make_log_regression(regularization: float, class_weight, random_state: int) -> LogisticRegression:
    """Build a logistic regression that works across scikit-learn versions.

    scikit-learn 1.10 replaced the ``C`` penalty parameter (and deprecated the
    ``liblinear`` solver) with ``alpha``, where ``alpha = 1 / C``. We pass
    whichever keyword the installed version understands so the project runs on
    both old and new releases without warnings.
    """
    if "alpha" in _LR_SIGNATURE:
        return LogisticRegression(
            alpha=1.0 / float(regularization),
            class_weight=class_weight,
            random_state=random_state,
            max_iter=5000,
        )
    return LogisticRegression(
        C=float(regularization),
        solver="liblinear",
        class_weight=class_weight,
        random_state=random_state,
        max_iter=2000,
    )


def build_estimators(params: dict) -> Dict[str, object]:
    class_weight = None if params.get("class_weight", "none") == "none" else "balanced"
    random_state = int(params.get("random_state", 42))

    max_depth = int(params.get("rf_max_depth", 0))
    max_depth = None if max_depth <= 0 else max_depth

    log_reg = _make_log_regression(
        regularization=float(params.get("logreg_C", 1.0)),
        class_weight=class_weight,
        random_state=random_state,
    )
    random_forest = RandomForestClassifier(
        n_estimators=int(params.get("rf_n_estimators", 300)),
        max_depth=max_depth,
        min_samples_leaf=int(params.get("rf_min_samples_leaf", 4)),
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1,
    )
    return {"Logistic Regression": log_reg, "Random Forest": random_forest}


# --- Evaluation helpers ----------------------------------------------------
def _evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
        "Balanced accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def _cross_validate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, random_state: int) -> Dict[str, float]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=_SCORERS, n_jobs=-1)
    return {
        _CV_LABELS[metric]: float(np.mean(scores[f"test_{metric}"]))
        for metric in _SCORERS
    }


def _extract_importance(pipeline: Pipeline) -> Tuple[pd.Series, bool]:
    """Return (importance, signed) from a fitted pipeline.

    Random forest exposes impurity importances (all positive). Logistic
    regression exposes coefficients whose *sign* is meaningful, so we keep it.
    """
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=FEATURES, name="importance"), False
    coef = np.ravel(model.coef_)
    return pd.Series(coef, index=FEATURES, name="coefficient"), True


# --- Main entry point ------------------------------------------------------
def train_experiment(df: pd.DataFrame, params: Optional[dict] = None) -> Experiment:
    params = {**default_params(), **(params or {})}
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(params["test_size"]),
        random_state=int(params["random_state"]),
        stratify=y,
    )

    bundles: Dict[str, ModelBundle] = {}
    for name, estimator in build_estimators(params).items():
        pipeline = build_pipeline(estimator)
        # fit ONLY on training data -> no leakage from the test split
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr})
        importance, signed = _extract_importance(pipeline)

        bundles[name] = ModelBundle(
            name=name,
            pipeline=pipeline,
            y_true=y_test.to_numpy(),
            y_pred=y_pred,
            y_proba=y_proba,
            metrics=_evaluate(y_test, y_pred, y_proba),
            cv=_cross_validate(build_pipeline(build_estimators(params)[name]), X, y, int(params["random_state"])),
            roc=roc_df,
            confusion=confusion_matrix(y_test, y_pred),
            importance=importance,
            importance_signed=signed,
        )

    return Experiment(
        bundles=bundles,
        feature_names=list(FEATURES),
        y_test=y_test.to_numpy(),
        y_train=y_train.to_numpy(),
        n_train=int(len(X_train)),
        n_test=int(len(X_test)),
        params=params,
    )


def metrics_table(experiment: Experiment, use_cv: bool = False) -> pd.DataFrame:
    """Comparison table of test (or cross-validated) metrics per model."""
    rows = {}
    for name, bundle in experiment.bundles.items():
        source = bundle.cv if use_cv else bundle.metrics
        rows[name] = {key: round(float(source[key]), 3) for key in METRIC_KEYS}
    return pd.DataFrame(rows)


def predict_single(bundle: ModelBundle, features: pd.DataFrame) -> Tuple[float, int]:
    """Return ``(probability_of_diabetes, predicted_class)`` for one patient."""
    proba = float(bundle.pipeline.predict_proba(features[FEATURES])[0, 1])
    return proba, int(proba >= 0.5)


def logreg_contributions(bundle: ModelBundle, features: pd.DataFrame) -> pd.Series:
    """Exact per-feature contributions (standardised value x coefficient).

    Contributions are in log-odds units, so they add up to the model's decision
    score. Only meaningful for the (linear) logistic regression model.
    """
    preprocess = bundle.pipeline.named_steps["preprocess"]
    model = bundle.pipeline.named_steps["model"]
    transformed = preprocess.transform(features[FEATURES])
    coef = np.ravel(model.coef_)
    contribution = np.ravel(transformed)[: len(FEATURES)] * coef
    return pd.Series(contribution, index=FEATURES, name="contribution")
