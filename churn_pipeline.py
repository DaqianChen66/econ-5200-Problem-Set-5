"""Churn prediction and assumption-based retention planning.

Preprocessing belongs in the unfitted pipeline passed to cross-validation.
The value calculation is a business scenario, not an estimated discount effect.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["tenure_months", "sessions_30d", "support_tickets", "monthly_fee"]
CATEGORICAL_FEATURES = ["risk_segment", "discount_segment"]
RETAINED_VALUE = 240.0  # USD of retained revenue per saved customer over six months.


def build_pipeline(
    model: str | BaseEstimator = "logistic",
    numeric_features: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
    seed: int = 42,
) -> Pipeline:
    """Return an unfitted preprocessing/estimator pipeline for use inside CV.

    ``model`` may be ``'logistic'``, ``'forest'``, or a sklearn estimator.
    Every call creates fresh transformers and clones a supplied estimator.
    No discount assignment, outcome, or simulation truth is selected by default.
    """
    numeric = list(NUMERIC_FEATURES if numeric_features is None else numeric_features)
    categorical = list(CATEGORICAL_FEATURES if categorical_features is None else categorical_features)
    if not numeric and not categorical:
        raise ValueError("At least one predictor is required.")
    if set(numeric) & set(categorical):
        raise ValueError("Numeric and categorical predictors must not overlap.")
    if isinstance(model, str):
        if model == "logistic":
            estimator = LogisticRegression(max_iter=1000, random_state=seed)
        elif model == "forest":
            estimator = RandomForestClassifier(
                n_estimators=150, min_samples_leaf=20, n_jobs=1, random_state=seed,
            )
        else:
            raise ValueError("model must be 'logistic', 'forest', or an estimator.")
    else:
        estimator = clone(model)
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    prep = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    return Pipeline([("prep", prep), ("model", estimator)])


def calibration_error(y_true: Any, y_prob: Any, n_bins: int = 10) -> float:
    """Return equal-width expected calibration error, including probability one.

    ECE is a bin-dependent descriptive diagnostic, not a calibration hypothesis test.
    """
    y, p = np.asarray(y_true), np.asarray(y_prob, dtype=float)
    if len(y) == 0 or y.shape != p.shape or n_bins < 1:
        raise ValueError("Use nonempty equal-length vectors and positive n_bins.")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be finite and between zero and one.")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum(
        np.mean(bins == b) * abs(np.mean(y[bins == b]) - np.mean(p[bins == b]))
        for b in range(n_bins) if np.any(bins == b)
    ))


def evaluate(model: BaseEstimator, X: pd.DataFrame, y: Any) -> dict[str, float]:
    """Return discrimination, threshold, and calibration metrics on unseen rows.

    Threshold metrics use 0.5. AUC is undefined (NaN) for a one-class sample.
    Average precision is the primary ranking metric; accuracy is supplementary.
    """
    outcome = np.asarray(y, dtype=int)
    if len(X) == 0 or len(X) != len(outcome):
        raise ValueError("X and y must have the same positive number of rows.")
    return score_metrics(outcome, model.predict_proba(X)[:, 1])


def score_metrics(y: Any, probabilities: Any) -> dict[str, float]:
    """Score fixed churn probabilities, including predictions resampled for a bootstrap."""
    outcome = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    prediction = p >= 0.5
    return {
        "accuracy": float(accuracy_score(outcome, prediction)),
        "precision": float(precision_score(outcome, prediction, zero_division=0)),
        "recall": float(recall_score(outcome, prediction, zero_division=0)),
        "f1": float(f1_score(outcome, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(outcome, p)) if len(np.unique(outcome)) == 2 else float("nan"),
        "average_precision": float(average_precision_score(outcome, p)),
        "brier": float(brier_score_loss(outcome, p)),
        "log_loss": float(log_loss(outcome, p, labels=[0, 1])),
        "ece": calibration_error(outcome, p),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(outcome.mean()),
    }


def targeting_value(
    model: BaseEstimator, X: pd.DataFrame, y: Any,
    cost: float, depth: float, save_rate: float,
) -> dict[str, float | int]:
    """Value top-risk targeting under an explicit assumed save rate.

    Select ceil(depth*n) rows, breaking ties by original row order. The plan
    assumes ``save_rate`` of predicted would-churn customers can be saved and
    charges ``cost`` for every targeted customer. Six-month retained revenue is
    RETAINED_VALUE per save. For experimentally mixed outcomes, risk predicts
    the experimental assignment mixture rather than untreated risk; the plan
    is consequently an illustrative assumption, not a causal policy valuation.
    ``y`` supplies observed lift only and never determines the ranking.
    """
    if not 0 < depth <= 1 or not 0 <= save_rate <= 1 or cost < 0:
        raise ValueError("Require 0 < depth <= 1, 0 <= save_rate <= 1, cost >= 0.")
    outcome = np.asarray(y)
    if len(X) == 0 or len(outcome) != len(X):
        raise ValueError("X and y must have the same positive number of rows.")
    p = np.asarray(model.predict_proba(X))[:, 1]
    k = max(1, int(np.ceil(depth * len(X))))
    top = np.argsort(-p, kind="stable")[:k]
    expected_saves = float(save_rate * p[top].sum())
    gross = RETAINED_VALUE * expected_saves
    spend = float(cost * k)
    return {
        "depth": float(depth), "n_targeted": k,
        "mean_risk": float(p[top].mean()),
        "observed_churn_rate": float(outcome[top].mean()),
        "lift": float(outcome[top].mean() / outcome.mean()) if outcome.mean() else float("nan"),
        "expected_saves": expected_saves,
        "gross_retained_revenue": gross,
        "discount_spend": spend,
        "net_value": gross - spend,
    }


def _learned_state(estimator: Any, prefix: str = "") -> dict[str, Any]:
    """Collect relevant fitted state, including counts invisible in transforms."""
    state = {}
    for attr in ("statistics_", "mean_", "scale_", "var_", "categories_", "n_samples_seen_"):
        if hasattr(estimator, attr):
            state[prefix + attr] = getattr(estimator, attr)
    if isinstance(estimator, Pipeline):
        for name, step in estimator.steps:
            state.update(_learned_state(step, prefix + name + "."))
    elif isinstance(estimator, ColumnTransformer) and hasattr(estimator, "transformers_"):
        for name, step, _ in estimator.transformers_:
            if not isinstance(step, str):
                state.update(_learned_state(step, prefix + name + "."))
    return state


def check_prep_fitted_on(
    model: Pipeline, X_train: pd.DataFrame, y_train: Any = None,
) -> None:
    """Assert fitted preprocessing matches a fresh fit on training rows only.

    Compares feature names, transformed values, and relevant learned state.
    This catches all-data preprocessing, scaler-only, and encoder-only leaks
    in this deterministic pipeline, without mutating the supplied model.
    It is a fitted-state diagnostic: identical learned state cannot prove row
    provenance, and supervised preprocessing needs y_train supplied.
    """
    message = "Preprocessing learned from rows outside X_train (or its fitted state was changed)."
    assert isinstance(model, Pipeline) and len(model.steps) >= 2, message
    fitted = model[:-1]
    fresh = clone(fitted).fit(X_train, y_train)
    try:
        actual, expected = fitted.transform(X_train), fresh.transform(X_train)
        if hasattr(actual, "toarray"):
            actual = actual.toarray()
        if hasattr(expected, "toarray"):
            expected = expected.toarray()
        assert actual.shape == expected.shape, message
        assert np.allclose(actual, expected, rtol=1e-10, atol=1e-10, equal_nan=True), message
        assert np.array_equal(fitted.get_feature_names_out(), fresh.get_feature_names_out()), message
        state_actual, state_expected = _learned_state(fitted), _learned_state(fresh)
        assert state_actual.keys() == state_expected.keys(), message
        for key in state_actual:
            a, b = state_actual[key], state_expected[key]
            if key.endswith("categories_"):
                assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b)), message
            elif np.asarray(a).dtype.kind not in "biufc" or np.asarray(b).dtype.kind not in "biufc":
                assert np.array_equal(a, b), message
            else:
                assert np.allclose(a, b, rtol=1e-10, atol=1e-10, equal_nan=True), message
    except (ValueError, AttributeError) as exc:
        raise AssertionError(message) from exc


def _demo_data(n: int = 1000, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Create small independent data for the module demonstration."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "tenure_months": rng.uniform(1, 60, n),
        "sessions_30d": rng.poisson(8, n).astype(float),
        "support_tickets": rng.poisson(1, n),
        "monthly_fee": rng.uniform(10, 60, n),
        "risk_segment": rng.choice(["low", "high"], n),
        "discount_segment": rng.choice(["none", "responsive"], n),
    })
    logits = -1.5 - 0.03 * X.tenure_months + 0.5 * X.support_tickets + (X.risk_segment == "high")
    y = (rng.random(n) < 1 / (1 + np.exp(-logits))).astype(int)
    X.loc[rng.random(n) < 0.1, "sessions_30d"] = np.nan
    return X, y


def run_demo() -> None:
    """Train on one sample and report metrics and targeting value on a fresh sample."""
    X, y = _demo_data()
    X_test, y_test = _demo_data(n=300, seed=43)
    model = build_pipeline().fit(X, y)
    check_prep_fitted_on(model, X)
    print("Unseen-row metrics:", evaluate(model, X_test, y_test))
    print("Assumption-based value:", targeting_value(model, X_test, y_test, 12, 0.1, 0.25))


if __name__ == "__main__":
    run_demo()
