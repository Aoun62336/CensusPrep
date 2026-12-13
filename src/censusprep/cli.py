"""Command-line interface for running CensusPrep preprocessing and inference."""

import argparse
from pathlib import Path
import pandas as pd

from censusprep.config import MODELS_DIR, PROCESSED_DIR, RAW_DIR, PipelineConfig
from censusprep.io import load_raw_splits, save_dataframe
from censusprep.pipeline import fit_and_transform_splits, load_pipeline, save_pipeline


PRESET_OUTPUTS: dict[str, tuple[PipelineConfig, str]] = {
    "linear_standard": (
        PipelineConfig(preset="linear", scaler="standard"),
        "linear_standard",
    ),
    "linear_minmax": (
        PipelineConfig(preset="linear", scaler="minmax"),
        "linear_minmax",
    ),
    "tree": (
        PipelineConfig(preset="tree", scaler="none"),
        "tree",
    ),
}


def run_all(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
) -> None:
    """Generate all ML-ready dataset presets and persist fitted pipelines."""
    train_raw, test_raw = load_raw_splits(raw_dir=raw_dir, verify_checksums=True)

    for key, (cfg, stem) in PRESET_OUTPUTS.items():
        pipe, train_out, test_out = fit_and_transform_splits(train_raw, test_raw, cfg)
        save_dataframe(train_out, processed_dir / f"train_{stem}.csv")
        save_dataframe(test_out, processed_dir / f"test_{stem}.csv")
        save_pipeline(pipe, models_dir / f"preprocessor_{stem}.joblib")
        print(
            f"[{key}] train={train_out.shape}, test={test_out.shape} "
            f"-> saved CSVs & preprocessor_{stem}.joblib"
        )


def transform_file(input_csv: Path, model_path: Path, output_csv: Path) -> None:
    """Transform an unseen CSV file using a saved preprocessing pipeline."""
    df = pd.read_csv(input_csv)
    pipe = load_pipeline(model_path)
    transformed = pipe.transform(df)
    save_dataframe(transformed, output_csv)
    print(f"Transformed {len(transformed):,} rows ({transformed.shape[1]} cols) -> {output_csv}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="censusprep",
        description="CensusPrep CLI: build ML-ready census datasets and transform new data.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run all preprocessing presets from raw UCI files.")
    run_cmd.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    run_cmd.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    run_cmd.add_argument("--models-dir", type=Path, default=MODELS_DIR)

    tx_cmd = sub.add_parser("transform", help="Transform a CSV using a saved joblib pipeline.")
    tx_cmd.add_argument("--input", type=Path, required=True)
    tx_cmd.add_argument("--model", type=Path, required=True)
    tx_cmd.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "run":
        run_all(args.raw_dir, args.processed_dir, args.models_dir)
    elif args.command == "transform":
        transform_file(args.input, args.model, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
