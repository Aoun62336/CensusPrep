"""Central configuration, schemas, checksums, and preset options for CensusPrep."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
VIZ_DIR = PROJECT_ROOT / "visualizations"

RAW_SHA256: dict[str, str] = {
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
    "adult.names": "c248284c0b5de30c9e1958d6cdd168a34a654758b620e68f46aefa83fc0a576a",
}

EXPECTED_TRAIN_ROWS = 32561
EXPECTED_TEST_ROWS = 16281

RAW_COLUMNS: tuple[str, ...] = (
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
    "income",
)

NUMERICAL_COLS: tuple[str, ...] = (
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
)

NOMINAL_COLS: tuple[str, ...] = (
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
)

MISSING_IMPUTE_COLS: tuple[str, ...] = ("workclass", "occupation", "native-country")
OUTLIER_CAP_COLS: tuple[str, ...] = ("fnlwgt", "hours-per-week")
SENSITIVE_COLS: tuple[str, ...] = ("sex", "race")
TARGET_COL = "income"
TARGET_MAPPING: dict[str, int] = {"<=50K": 0, ">50K": 1}

AGE_BINS: tuple[float, ...] = (float("-inf"), 25.0, 40.0, 60.0, float("inf"))
AGE_LABELS: tuple[str, ...] = ("Young Adult", "Adult", "Middle-Aged", "Senior")

WORK_HOURS_BINS: tuple[float, ...] = (float("-inf"), 34.0, 40.0, float("inf"))
WORK_HOURS_LABELS: tuple[str, ...] = ("Part-time", "Standard Full-time", "Overtime")

ORDINAL_COLS: tuple[str, ...] = ("age_group", "work_hours_category")
ORDINAL_CATEGORIES: list[list[str]] = [list(AGE_LABELS), list(WORK_HOURS_LABELS)]

BINARY_ENGINEERED_COLS: tuple[str, ...] = ("capital_gain_present", "capital_loss_present")
LOG_CAPITAL_COLS: tuple[str, ...] = ("log_capital_gain", "log_capital_loss", "net_capital")

PresetType = Literal["linear", "tree"]
ScalerType = Literal["standard", "minmax", "none"]


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration controlling feature presets, scaling, and domain options."""

    preset: PresetType = "linear"
    scaler: ScalerType = "standard"
    include_fnlwgt: bool = False
    group_rare_countries: bool = True
    rare_country_min_freq: float = 0.01
    add_log_capital: bool = True
    encode_target: bool = True

    def __post_init__(self) -> None:
        if self.preset not in ("linear", "tree"):
            raise ValueError(f"Unsupported preset: {self.preset!r}. Expected 'linear' or 'tree'.")
        if self.scaler not in ("standard", "minmax", "none"):
            raise ValueError(
                f"Unsupported scaler: {self.scaler!r}. Expected 'standard', 'minmax', or 'none'."
            )
        if not 0.0 <= self.rare_country_min_freq < 1.0:
            raise ValueError("rare_country_min_freq must be in [0.0, 1.0).")
