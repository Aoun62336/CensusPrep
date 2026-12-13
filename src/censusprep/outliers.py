"""Outlier capping using Interquartile Range (IQR) bounds derived solely from training data."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from censusprep.config import OUTLIER_CAP_COLS


class TrainingIQRClipper(BaseEstimator, TransformerMixin):
    """Winsorize selected numerical columns using training-derived IQR bounds."""

    def __init__(
        self,
        cols: tuple[str, ...] = OUTLIER_CAP_COLS,
        factor: float = 1.5,
    ) -> None:
        self.cols = cols
        self.factor = factor

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "TrainingIQRClipper":
        """Compute ``[Q1 - factor * IQR, Q3 + factor * IQR]`` on ``X``."""
        self.bounds_: dict[str, tuple[float, float]] = {}
        for col in self.cols:
            if col in X.columns:
                q1 = float(X[col].quantile(0.25))
                q3 = float(X[col].quantile(0.75))
                iqr = q3 - q1
                self.bounds_[col] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Clip each configured column to the fitted training bounds."""
        out = X.copy()
        for col, (lb, ub) in self.bounds_.items():
            if col in out.columns:
                out[col] = out[col].clip(lower=lb, upper=ub)
        return out
