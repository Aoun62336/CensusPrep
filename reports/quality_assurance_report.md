# CensusPrep - Quality Assurance Report

## 1. Test Suite Architecture
Quality assurance is enforced across three focused `pytest` modules covering raw integrity, unit transformer behavior, zero-leakage guarantees, pipeline persistence, output schemas, and modeling/fairness smoke checks:

- `tests/test_preprocessing_pipeline.py`
  - `test_raw_files_sha256_integrity`: Verifies exact SHA-256 checksums of `adult.data`, `adult.test`, and `adult.names`.
  - `test_raw_record_and_column_counts`: Verifies `(32561, 15)` and `(16281, 15)` shapes.
  - `test_generated_preset_datasets_valid`: Validates all 6 generated CSVs (`linear_standard`, `linear_minmax`, `tree`) for exact row counts, column alignment, zero `NaN`/`inf`, binary `0`/`1` targets, ordinal ranges, OHE `{0, 1}` values, `drop='if_binary'`, collinearity pruning, and scaler statistics (`mean ≈ 0`, `std ≈ 1` or `[0, 1]`).
  - `test_saved_joblib_pipelines_roundtrip`: Loads persisted `models/preprocessor_*.joblib` artifacts and verifies transformed test slices match saved CSVs within `1e-9`.
- `tests/test_transformers_unit.py`
  - `test_clean_dataframe_edge_cases`: Validates whitespace trimming, `'?'` → `'Unknown'`, trailing `.` stripping, and target encoding.
  - `test_feature_engineer_extreme_values`: Validates extreme age/hours binning with zero `NaN`s, binary flags, `log1p`, and `net_capital`.
  - `test_rare_category_grouper_train_only_and_unseen`: Validates train-only frequency thresholding and unseen category fallback to `'Other'`.
  - `test_iqr_clipper_zero_leakage`: Confirms extreme test outliers are clipped to training-derived IQR bounds.
  - `test_ordinal_semantic_mapping`: Directly asserts exact semantic label-to-integer mappings (`Young Adult=0`..`Senior=3`, `Part-time=0`..`Overtime=2`).
  - `test_full_pipeline_zero_leakage_and_joblib_roundtrip`: Proves corrupting test splits with extreme values and unseen categories never alters fitted training bounds, rare-category vocabularies, or training outputs, and verifies `joblib` serialization parity.
  - `test_build_pipeline_handles_unknown_categories`: Verifies unseen nominal values transform cleanly without NaNs or errors.
- `tests/test_modeling_smoke.py`
  - `test_baseline_benchmark_and_fairness_smoke`: Runs end-to-end modeling (`4` classifiers), permutation importance, and `sex`/`race` fairness audits on stratified sample splits.

## 2. Verification Results
- Executed `.\.venv\Scripts\python.exe -m pytest -v` (Python `3.12.10`, `pytest 9.2.0`):
  - **12 passed, 0 failed, 0 warnings**
- Executed `.\.venv\Scripts\python.exe -m censusprep.cli run` to regenerate all 6 processed CSVs and 3 fitted `joblib` preprocessors cleanly.
- Executed all 3 notebooks (`01_eda_and_data_quality.ipynb`, `02_preprocessing_and_presets.ipynb`, `03_baseline_modeling_and_fairness.ipynb`) end-to-end via `jupyter nbconvert --execute` with exit code `0`, generating all 11 visualizations in `visualizations/`.
