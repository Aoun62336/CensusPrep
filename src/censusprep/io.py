"""Input/output helpers and raw-file cryptographic integrity verification."""

import hashlib
from pathlib import Path
import pandas as pd

from censusprep.config import RAW_COLUMNS, RAW_DIR, RAW_SHA256


def compute_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_files(raw_dir: Path = RAW_DIR) -> None:
    """Verify all raw UCI Adult dataset files exist and match expected SHA-256 digests."""
    for filename, expected_hash in RAW_SHA256.items():
        file_path = raw_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Missing required raw dataset file: {file_path}")
        actual_hash = compute_sha256(file_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Checksum mismatch for {filename}: expected {expected_hash}, got {actual_hash}"
            )


def load_raw_split(path: Path, is_test: bool = False) -> pd.DataFrame:
    """Load either the raw UCI training file or test file with standardized column names."""
    return pd.read_csv(
        path,
        header=None,
        names=list(RAW_COLUMNS),
        skiprows=1 if is_test else 0,
        skipinitialspace=True,
    )


def load_raw_splits(
    raw_dir: Path = RAW_DIR,
    verify_checksums: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw training and test DataFrames from ``raw_dir``."""
    if verify_checksums:
        verify_raw_files(raw_dir)
    train_df = load_raw_split(raw_dir / "adult.data", is_test=False)
    test_df = load_raw_split(raw_dir / "adult.test", is_test=True)
    return train_df, test_df


def save_dataframe(df: pd.DataFrame, path: Path) -> Path:
    """Write a DataFrame to CSV without an index, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
