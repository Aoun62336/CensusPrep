"""CensusPrep: Leakage-free preprocessing, modeling, and fairness auditing for UCI Adult Census data."""

from censusprep.cleaning import clean_dataframe, encode_target
from censusprep.config import PipelineConfig
from censusprep.features import CensusFeatureEngineer, RareCategoryGrouper
from censusprep.io import compute_sha256, load_raw_splits, verify_raw_files
from censusprep.outliers import TrainingIQRClipper
from censusprep.pipeline import (
    build_preprocessing_pipeline,
    fit_and_transform_splits,
    load_pipeline,
    save_pipeline,
)

__all__ = [
    "CensusFeatureEngineer",
    "PipelineConfig",
    "RareCategoryGrouper",
    "TrainingIQRClipper",
    "build_preprocessing_pipeline",
    "clean_dataframe",
    "compute_sha256",
    "encode_target",
    "fit_and_transform_splits",
    "load_pipeline",
    "load_raw_splits",
    "save_pipeline",
    "verify_raw_files",
]

__version__ = "1.0.0"
