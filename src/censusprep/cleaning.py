"""Data cleaning, missing-value imputation, and target standardization."""

import numpy as np
import pandas as pd

from censusprep.config import MISSING_IMPUTE_COLS, TARGET_COL, TARGET_MAPPING


def _normalize_target_labels(series: pd.Series) -> pd.Series:
    """Strip whitespace and trailing periods, validating labels against ``TARGET_MAPPING``."""
    normalized = series.astype(str).str.strip().str.rstrip(".")
    unknown = set(normalized.unique()) - set(TARGET_MAPPING)
    if unknown:
        raise ValueError(f"Unexpected target labels: {sorted(unknown)}")
    return normalized


def encode_target(series: pd.Series) -> pd.Series:
    """Normalize income labels and map ``<=50K`` -> 0, ``>50K`` -> 1."""
    if pd.api.types.is_integer_dtype(series):
        invalid = set(series.dropna().unique()) - {0, 1}
        if invalid:
            raise ValueError(f"Unexpected integer target values: {sorted(invalid)}")
        return series.astype(int)

    return _normalize_target_labels(series).map(TARGET_MAPPING).astype(int)


def clean_dataframe(df: pd.DataFrame, encode_target_col: bool = False) -> pd.DataFrame:
    """Standardize whitespace, impute '?' as 'Unknown', and normalize the target column.

    Args:
        df: Raw or partially cleaned Census DataFrame.
        encode_target_col: When True, map ``income`` to binary integers (0/1).

    Returns:
        A cleaned copy of ``df`` with zero ``'?'`` strings or NaNs in imputed columns.
    """
    out = df.copy()

    obj_cols = out.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        out[col] = out[col].astype("object").where(out[col].notna(), np.nan)
        mask = out[col].notna()
        out.loc[mask, col] = out.loc[mask, col].astype(str).str.strip()

    out.replace("?", np.nan, inplace=True)

    for col in MISSING_IMPUTE_COLS:
        if col in out.columns:
            out[col] = out[col].fillna("Unknown")

    if TARGET_COL in out.columns:
        if encode_target_col:
            out[TARGET_COL] = encode_target(out[TARGET_COL])
        elif not pd.api.types.is_integer_dtype(out[TARGET_COL]):
            out[TARGET_COL] = _normalize_target_labels(out[TARGET_COL])

    return out
