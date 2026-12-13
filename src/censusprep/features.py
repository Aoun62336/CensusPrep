"""Leakage-free feature engineering and rare-category grouping transformers."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from censusprep.config import AGE_BINS, AGE_LABELS, WORK_HOURS_BINS, WORK_HOURS_LABELS


class CensusFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add interpretable demographic, work-schedule, and capital features."""

    def __init__(self, add_log_capital: bool = True) -> None:
        self.add_log_capital = add_log_capital

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CensusFeatureEngineer":
        """Stateless transformer; records input feature names."""
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``X`` enriched with derived features."""
        out = X.copy()
        out["age_group"] = pd.cut(
            out["age"],
            bins=list(AGE_BINS),
            labels=list(AGE_LABELS),
            right=True,
        ).astype(str)

        out["work_hours_category"] = pd.cut(
            out["hours-per-week"],
            bins=list(WORK_HOURS_BINS),
            labels=list(WORK_HOURS_LABELS),
            right=True,
        ).astype(str)

        out["capital_gain_present"] = (out["capital-gain"] > 0).astype(int)
        out["capital_loss_present"] = (out["capital-loss"] > 0).astype(int)

        if self.add_log_capital:
            out["log_capital_gain"] = np.log1p(np.clip(out["capital-gain"], 0, None))
            out["log_capital_loss"] = np.log1p(np.clip(out["capital-loss"], 0, None))
            out["net_capital"] = out["capital-gain"] - out["capital-loss"]

        return out


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group infrequent categorical levels learned from training data into ``'Other'``."""

    def __init__(
        self,
        cols: tuple[str, ...] = ("native-country",),
        min_freq: float = 0.01,
        other_label: str = "Other",
        enabled: bool = True,
    ) -> None:
        self.cols = cols
        self.min_freq = min_freq
        self.other_label = other_label
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "RareCategoryGrouper":
        """Record categories whose training frequency meets ``min_freq``."""
        self.kept_categories_: dict[str, set[str]] = {}
        if self.enabled:
            for col in self.cols:
                if col in X.columns:
                    freqs = X[col].value_counts(normalize=True)
                    self.kept_categories_[col] = set(freqs[freqs >= self.min_freq].index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Map any category outside the training vocabulary to ``other_label``."""
        out = X.copy()
        if not self.enabled:
            return out
        for col, kept in self.kept_categories_.items():
            if col in out.columns:
                out[col] = out[col].where(out[col].isin(kept), self.other_label)
        return out
