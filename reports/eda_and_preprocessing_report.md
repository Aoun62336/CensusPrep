# CensusPrep - EDA & Preprocessing Report

## 1. Dataset Integrity & Exploration
- **Source:** UCI Adult Census Income Dataset (`data/raw/adult.data`, `adult.test`, `adult.names`), verified via SHA-256 checksums in `censusprep.io.verify_raw_files()`.
- **Split Sizes:** `32,561` training records and `16,281` test records (`48,842` total), `15` raw columns (`6` numerical, `8` categorical, `1` target `income`).
- **Target Imbalance:** ~76% `<=50K` vs. ~24% `>50K` across both splits.
- **Exact Duplicates:** `24` in train (`0.07%`), `5` in test (`0.03%`). Retained because anonymized census records without a unique person ID can represent distinct individuals.

## 2. Missingness Audit & Cleaning Decisions
- Raw missing values appear exclusively as `'?'` strings across three columns:
  - `workclass`: `1,836` (`5.64%`) train / `963` (`5.91%`) test
  - `occupation`: `1,843` (`5.66%`) train / `966` (`5.93%`) test
  - `native-country`: `583` (`1.79%`) train / `274` (`1.68%`) test
- **Co-occurrence Finding:** In all `1,836` training records where `workclass == '?'`, `occupation` is also `'?'`. Imputing both with column modes would fabricate an artificial correlation; replacing `'?'` with `'Unknown'` preserves missingness signal cleanly.
- Leading/trailing whitespace is stripped from string columns, and trailing periods in `adult.test` target labels (`<=50K.`, `>50K.`) are stripped before binary target encoding (`<=50K` → `0`, `>50K` → `1`).

## 3. Feature Engineering & Outliers (Zero Leakage)
- **Derived Features (`CensusFeatureEngineer`):**
  - `age_group`: `Young Adult` (`<=25`), `Adult` (`26-40`), `Middle-Aged` (`41-60`), `Senior` (`>60`) -> ordinal `0`-`3`.
  - `work_hours_category`: `Part-time` (`<=34`), `Standard Full-time` (`35-40`), `Overtime` (`>40`) -> ordinal `0`-`2`.
  - `capital_gain_present`, `capital_loss_present`: binary `0`/`1` flags for zero-inflated capital columns (`>91%` zeros).
  - `log_capital_gain`, `log_capital_loss`, `net_capital`: skew-mitigating transforms for continuous/linear modeling.
- **Rare Category Grouping (`RareCategoryGrouper`):**
  - Fitted on training data (`min_freq = 0.01`), keeping `['Mexico', 'United-States', 'Unknown']` and grouping all rarer or unseen `native-country` values into `'Other'`.
- **Outlier Capping (`TrainingIQRClipper`):**
  - Training-derived IQR bounds `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` applied to both splits:
    - `fnlwgt`: `[-61009.0, 415887.0]`
    - `hours-per-week`: `[32.5, 52.5]`
  - `age`, `education-num`, `capital-gain`, and `capital-loss` retained unmodified (`0` rows dropped).

## 4. Production Presets Generated
All encoders and scalers are fitted **strictly on the training split** and persisted as `joblib` pipelines in `models/`:

| Preset | Output Files | Shape (Train / Test) | Design Choices |
|---|---|---:|---|
| `linear_standard` | `train_linear_standard.csv`, `test_linear_standard.csv` | `(32561, 58)` / `(16281, 58)` | Drops collinear `education` OHE & `fnlwgt`; `drop='if_binary'`; rare countries grouped; `log1p` capital + `StandardScaler`; binary `0`/`1` target |
| `linear_minmax` | `train_linear_minmax.csv`, `test_linear_minmax.csv` | `(32561, 58)` / `(16281, 58)` | Same feature set as `linear_standard`, scaled to `[0, 1]` via `MinMaxScaler` |
| `tree` | `train_tree.csv`, `test_tree.csv` | `(32561, 74)` / `(16281, 74)` | Retains raw `capital-gain`/`capital-loss` + `net_capital` and all nominal columns unscaled (`drop='if_binary'`); binary `0`/`1` target |
