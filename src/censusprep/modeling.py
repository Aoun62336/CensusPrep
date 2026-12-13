"""Baseline model training, scaling comparison, and feature importance analysis."""

from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from censusprep.config import MODELS_DIR, TARGET_COL, PipelineConfig
from censusprep.pipeline import fit_and_transform_splits


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Compute standard binary classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def _split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].to_numpy(dtype=int)
    return X, y


def run_baseline_benchmark(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    models_dir: Path | None = MODELS_DIR,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Train and evaluate baseline classifiers across CensusPrep presets.

    Returns:
        Tuple of (sorted metrics DataFrame, dictionary of fitted artifacts/predictions).
    """
    specs = [
        (
            "LogisticRegression (Linear + Standard)",
            PipelineConfig(preset="linear", scaler="standard"),
            LogisticRegression(max_iter=1000, random_state=random_state),
        ),
        (
            "LogisticRegression (Linear + MinMax)",
            PipelineConfig(preset="linear", scaler="minmax"),
            LogisticRegression(max_iter=1000, random_state=random_state),
        ),
        (
            "RandomForest (Tree)",
            PipelineConfig(preset="tree", scaler="none"),
            RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
        (
            "HistGradientBoosting (Tree)",
            PipelineConfig(preset="tree", scaler="none"),
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.08,
                max_leaf_nodes=31,
                random_state=random_state,
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, Any]] = {}

    for label, cfg, estimator in specs:
        prep, train_df, test_df = fit_and_transform_splits(train_raw, test_raw, cfg)
        X_train, y_train = _split_xy(train_df)
        X_test, y_test = _split_xy(test_df)

        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        y_prob = estimator.predict_proba(X_test)[:, 1]

        metrics = evaluate_predictions(y_test, y_pred, y_prob)
        rows.append({"model": label, "n_features": X_train.shape[1], **metrics})
        artifacts[label] = {
            "preprocessor": prep,
            "estimator": estimator,
            "X_test": X_test,
            "y_test": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
        }

    results_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)

    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        best_label = str(results_df.iloc[0]["model"])
        joblib.dump(artifacts[best_label]["estimator"], models_dir / "baseline_best_model.joblib")

    return results_df, artifacts


def compute_permutation_importance(
    estimator: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    top_n: int = 15,
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute top-N permutation feature importances scored by ROC-AUC."""
    result = permutation_importance(
        estimator,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return imp_df.sort_values("importance_mean", ascending=False).head(top_n).reset_index(drop=True)
