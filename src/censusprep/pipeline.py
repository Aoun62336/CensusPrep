"""End-to-end scikit-learn preprocessing pipeline builder and persistence helpers."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from censusprep.cleaning import clean_dataframe, encode_target
from censusprep.config import (
    BINARY_ENGINEERED_COLS,
    LOG_CAPITAL_COLS,
    NOMINAL_COLS,
    ORDINAL_CATEGORIES,
    ORDINAL_COLS,
    PipelineConfig,
    TARGET_COL,
)
from censusprep.features import CensusFeatureEngineer, RareCategoryGrouper
from censusprep.outliers import TrainingIQRClipper


class CleaningTransformer(BaseEstimator, TransformerMixin):
    """Stateless wrapper around ``clean_dataframe`` for pipeline integration."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CleaningTransformer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return clean_dataframe(X, encode_target_col=False)


def _select_continuous_cols(config: PipelineConfig) -> list[str]:
    cols = ["age", "education-num", "hours-per-week"]
    if config.include_fnlwgt:
        cols.insert(1, "fnlwgt")
    if config.preset == "linear":
        if config.add_log_capital:
            cols.extend(LOG_CAPITAL_COLS)
        else:
            cols.extend(["capital-gain", "capital-loss"])
    else:
        cols.extend(["capital-gain", "capital-loss"])
        if config.add_log_capital:
            cols.append("net_capital")
    return cols


def _select_nominal_cols(config: PipelineConfig) -> list[str]:
    if config.preset == "linear":
        return [c for c in NOMINAL_COLS if c != "education"]
    return list(NOMINAL_COLS)


def build_preprocessing_pipeline(config: PipelineConfig | None = None) -> Pipeline:
    """Construct a leakage-free scikit-learn Pipeline from a ``PipelineConfig``."""
    cfg = config or PipelineConfig()
    continuous_cols = _select_continuous_cols(cfg)
    nominal_cols = _select_nominal_cols(cfg)

    if cfg.scaler == "standard":
        num_transformer: object = StandardScaler()
    elif cfg.scaler == "minmax":
        num_transformer = MinMaxScaler()
    else:
        num_transformer = "passthrough"

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", num_transformer, continuous_cols),
            ("bin", "passthrough", list(BINARY_ENGINEERED_COLS)),
            (
                "ord",
                OrdinalEncoder(categories=ORDINAL_CATEGORIES, dtype=int),
                list(ORDINAL_COLS),
            ),
            (
                "nom",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="if_binary",
                    sparse_output=False,
                    dtype=int,
                ),
                nominal_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    column_transformer.set_output(transform="pandas")

    return Pipeline(
        steps=[
            ("clean", CleaningTransformer()),
            ("features", CensusFeatureEngineer(add_log_capital=cfg.add_log_capital)),
            (
                "rare",
                RareCategoryGrouper(
                    cols=("native-country",),
                    min_freq=cfg.rare_country_min_freq,
                    enabled=cfg.group_rare_countries,
                ),
            ),
            ("outliers", TrainingIQRClipper()),
            ("encode_scale", column_transformer),
        ]
    )


def fit_and_transform_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: PipelineConfig | None = None,
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    """Fit pipeline strictly on ``train_df`` predictors and transform both splits."""
    cfg = config or PipelineConfig()
    pipeline = build_preprocessing_pipeline(cfg)

    X_train = train_df.drop(columns=[TARGET_COL], errors="ignore")
    X_test = test_df.drop(columns=[TARGET_COL], errors="ignore")

    X_train_out = pipeline.fit_transform(X_train)
    X_test_out = pipeline.transform(X_test)

    if TARGET_COL in train_df.columns:
        y_train = (
            encode_target(train_df[TARGET_COL])
            if cfg.encode_target
            else clean_dataframe(train_df[[TARGET_COL]])[TARGET_COL]
        )
        X_train_out[TARGET_COL] = y_train.values

    if TARGET_COL in test_df.columns:
        y_test = (
            encode_target(test_df[TARGET_COL])
            if cfg.encode_target
            else clean_dataframe(test_df[[TARGET_COL]])[TARGET_COL]
        )
        X_test_out[TARGET_COL] = y_test.values

    return pipeline, X_train_out, X_test_out


def save_pipeline(pipeline: Pipeline, path: Path) -> Path:
    """Persist a fitted pipeline with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_pipeline(path: Path) -> Pipeline:
    """Load a persisted preprocessing pipeline."""
    return joblib.load(path)
