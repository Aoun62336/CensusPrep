"""Integration tests validating raw data integrity, generated presets, and saved pipelines."""

import numpy as np
import pandas as pd

from censusprep.config import (
    BINARY_ENGINEERED_COLS,
    EXPECTED_TEST_ROWS,
    EXPECTED_TRAIN_ROWS,
    MODELS_DIR,
    ORDINAL_COLS,
    PROCESSED_DIR,
    TARGET_COL,
)
from censusprep.io import load_raw_splits, verify_raw_files
from censusprep.pipeline import load_pipeline

LINEAR_CONTINUOUS = [
    "age",
    "education-num",
    "hours-per-week",
    "log_capital_gain",
    "log_capital_loss",
    "net_capital",
]

TREE_CONTINUOUS = [
    "age",
    "education-num",
    "hours-per-week",
    "capital-gain",
    "capital-loss",
    "net_capital",
]


def test_raw_files_sha256_integrity() -> None:
    verify_raw_files()


def test_raw_record_and_column_counts() -> None:
    tr, te = load_raw_splits(verify_checksums=True)
    assert tr.shape == (EXPECTED_TRAIN_ROWS, 15)
    assert te.shape == (EXPECTED_TEST_ROWS, 15)


def test_generated_preset_datasets_valid() -> None:
    presets = [
        ("linear_standard", LINEAR_CONTINUOUS),
        ("linear_minmax", LINEAR_CONTINUOUS),
        ("tree", TREE_CONTINUOUS),
    ]

    for stem, cont_cols in presets:
        tr = pd.read_csv(PROCESSED_DIR / f"train_{stem}.csv")
        te = pd.read_csv(PROCESSED_DIR / f"test_{stem}.csv")

        assert tr.shape[0] == EXPECTED_TRAIN_ROWS
        assert te.shape[0] == EXPECTED_TEST_ROWS
        assert list(tr.columns) == list(te.columns)
        assert tr.isna().sum().sum() == 0
        assert te.isna().sum().sum() == 0
        assert np.isfinite(tr.to_numpy()).all()
        assert np.isfinite(te.to_numpy()).all()

        for df in (tr, te):
            assert set(df[TARGET_COL].unique()) == {0, 1}
            assert set(df["age_group"].unique()) == {0, 1, 2, 3}
            assert set(df["work_hours_category"].unique()) == {0, 1, 2}
            for bcol in BINARY_ENGINEERED_COLS:
                assert set(df[bcol].unique()) == {0, 1}

            non_ohe = set(cont_cols) | set(BINARY_ENGINEERED_COLS) | set(ORDINAL_COLS) | {TARGET_COL}
            ohe_cols = [c for c in df.columns if c not in non_ohe]
            assert len(ohe_cols) > 0
            assert set(np.unique(df[ohe_cols].to_numpy())).issubset({0, 1})

        if stem == "linear_standard":
            assert np.allclose(tr[cont_cols].mean(), 0.0, atol=1e-6)
            assert np.allclose(tr[cont_cols].std(ddof=0), 1.0, atol=1e-6)
            assert not any(c.startswith("education_") for c in tr.columns)
            assert "fnlwgt" not in tr.columns
            assert "sex_Female" not in tr.columns and "sex_Male" in tr.columns
        elif stem == "linear_minmax":
            assert (tr[cont_cols].min() >= -1e-9).all()
            assert (tr[cont_cols].max() <= 1.0 + 1e-9).all()


def test_saved_joblib_pipelines_roundtrip() -> None:
    _, te_raw = load_raw_splits(verify_checksums=False)
    sample_raw = te_raw.drop(columns=[TARGET_COL]).iloc[:50].copy()

    for stem in ("linear_standard", "linear_minmax", "tree"):
        pipe = load_pipeline(MODELS_DIR / f"preprocessor_{stem}.joblib")
        saved_te = pd.read_csv(PROCESSED_DIR / f"test_{stem}.csv").drop(columns=[TARGET_COL]).iloc[:50]
        transformed = pipe.transform(sample_raw).reset_index(drop=True)
        assert list(transformed.columns) == list(saved_te.columns)
        assert np.allclose(transformed.to_numpy(), saved_te.to_numpy(), atol=1e-9)
