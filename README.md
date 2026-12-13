# CensusPrep

**Leakage-free data cleaning, feature engineering, preprocessing, baseline modeling, and demographic fairness auditing for the UCI Adult Census Income dataset.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-12%20passed-2ea44f)
![License](https://img.shields.io/badge/License-MIT-blue)

---

## Problem & Motivation

Predicting whether an individual earns above or below `50K` from raw 1994 US Census data (`32,561` training rows and `16,281` test rows) fails easily if raw files are fed straight into models:

- **Hidden Missingness & Format Bugs:** Missing values are encoded as `'?'` strings (and in all `1,836` training rows where `workclass` is `'?'`, `occupation` is also `'?'`), extra whitespace is common, and `adult.test` contains a metadata first line plus trailing periods on labels (`<=50K.`, `>50K.`).
- **Skewness & Outliers:** `capital-gain` (`91.67%` zeros, skewness `11.95`) and `capital-loss` (`95.33%` zeros) are heavily skewed, while `hours-per-week` ranges from `1` to `99`.
- **Collinearity & High Cardinality:** `education` and `education-num` encode the exact same 16 levels, `fnlwgt` has near-zero correlation (`-0.01`) with income, and `native-country` contains over 40 sparse categories.
- **Train-Test Data Leakage & Fairness Risk:** Computing scalers, outlier caps, or rare-category thresholds across combined data leaks test information, while overall accuracy alone hides subgroup disparities across `sex` and `race`.

**CensusPrep** solves these challenges with a modular `scikit-learn` package (`src/censusprep/`) whose encoders, rare-category vocabularies, IQR bounds, and scalers are fitted **strictly on the training split** and serialized with `joblib` for reproducible inference on unseen data.

---

## Key Capabilities

- **Cryptographic Raw Validation (`io.py`):** Verifies `adult.data`, `adult.test`, and `adult.names` against expected SHA-256 checksums before loading.
- **Zero-Leakage Cleaning & Feature Engineering (`cleaning.py`, `features.py`, `outliers.py`):**
  - Strips whitespace, normalizes target labels (`<=50K` -> `0`, `>50K` -> `1`), and maps `'?'` to `'Unknown'` to preserve missingness co-occurrence signals.
  - Engineers `age_group`, `work_hours_category` (computed before clipping so overtime is preserved), `capital_gain_present`, `capital_loss_present`, `log1p` capital features, and `net_capital`.
  - Groups rare/unseen `native-country` values (`< 1%` in train) into `'Other'` (retaining `Mexico`, `United-States`, `Unknown`).
  - Winsorizes `fnlwgt` (`[-61009.0, 415887.0]`) and `hours-per-week` (`[32.5, 52.5]`) using training-derived IQR bounds (`0` rows dropped).
- **Model-Specific Presets (`pipeline.py`, `data/processed/`):**
  - `linear_standard` & `linear_minmax` (**58 columns**): Prunes collinear `education` OHE (retaining `education-num`) and `fnlwgt`, uses `drop='if_binary'`, applies `log1p` capital transforms, and scales continuous predictors (`StandardScaler` or `MinMaxScaler`).
  - `tree` (**74 columns**): Retains unscaled numericals (raw `capital-gain`, `capital-loss`, `net_capital`) alongside ordinal and OHE predictors.
- **Single-Command CLI (`cli.py`):** Rebuilds all presets and `joblib` preprocessors or transforms new unseen CSVs in one command.
- **Baseline Benchmarking & Fairness Auditing (`modeling.py`, `fairness.py`):** Evaluates 4 classifiers (`HistGradientBoosting`, `RandomForest`, `LogisticRegression`), extracts permutation importance, and quantifies Demographic Parity and Equalized Odds gaps across `sex` and `race`.

---

## Results & Proofs

### Baseline Benchmark (`16,281` Test Records)

| Model & Preset | Features | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| `HistGradientBoosting (Tree)` | 73 | **0.8730** | **0.7082** | **0.9278** | **0.8263** |
| `RandomForest (Tree)` | 73 | 0.8649 | 0.6663 | 0.9179 | 0.8060 |
| `LogisticRegression (Linear + Standard)` | 57 | 0.8549 | 0.6615 | 0.9077 | 0.7704 |
| `LogisticRegression (Linear + MinMax)` | 57 | 0.8527 | 0.6563 | 0.9056 | 0.7623 |

![Baseline Classifier Performance Across CensusPrep Presets](visualizations/08_model_benchmark.png)

### Fairness Audit & Verification Highlights

- **Top Predictive Signals (Permutation Importance on `HistGradientBoosting`):** `marital-status_Married-civ-spouse` (`0.0676` ROC-AUC drop), `capital-gain` (`0.0568`), `age` (`0.0493`), and `education-num` (`0.0282`).
- **Subgroup Fairness Gaps (`HistGradientBoosting`):**
  - **By `sex`:** `Female` TPR `0.5881` vs. `Male` TPR `0.6643` (Equal Opportunity / Equalized Odds gap: `0.0762`; Demographic Parity difference: `0.1771`).
  - **By `race`:** TPR ranges from `0.4211` (`Amer-Indian-Eskimo`) to `0.6767` (`Asian-Pac-Islander`) (Equal Opportunity / Equalized Odds gap: `0.2556`; Demographic Parity difference: `0.1892`).
- **Automated Quality Proof:** `12` unit, zero-leakage, integration, and modeling smoke tests pass (`12 passed, 0 warnings`) in `tests/`, and all `3` notebooks execute end-to-end generating `11` diagnostic charts in [visualizations/](visualizations/).

![Subgroup Fairness Rates by Sex](visualizations/10_fairness_by_sex.png)

---

## Project Structure & Documentation

```text
CensusPrep/
├── data/
│   ├── raw/                  # Unmodified UCI dataset files & DATASET_SOURCE.md
│   └── processed/            # Generated preset CSVs (linear_standard, linear_minmax, tree)
├── models/                   # Persisted joblib preprocessors & baseline_best_model.joblib
├── notebooks/                # 3 executed analysis notebooks (EDA, Preprocessing, Modeling/Fairness)
├── reports/                  # Consolidated EDA/Preprocessing, Modeling/Fairness, and QA reports
├── src/censusprep/           # Modular Python package (CLI, transformers, pipeline, modeling, fairness)
├── tests/                    # 12 unit, zero-leakage, integration, and modeling smoke tests
├── visualizations/           # 11 diagnostic PNG charts generated by the notebooks
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

- **Notebooks:** [01_eda_and_data_quality.ipynb](notebooks/01_eda_and_data_quality.ipynb) | [02_preprocessing_and_presets.ipynb](notebooks/02_preprocessing_and_presets.ipynb) | [03_baseline_modeling_and_fairness.ipynb](notebooks/03_baseline_modeling_and_fairness.ipynb)
- **Reports:** [EDA & Preprocessing Report](reports/eda_and_preprocessing_report.md) | [Modeling & Fairness Report](reports/modeling_and_fairness_report.md) | [Quality Assurance Report](reports/quality_assurance_report.md)

---

## Quickstart

### 1. Clone & Set Up Environment (Python 3.11+)

```bash
git clone https://github.com/Aoun62336/CensusPrep.git
cd CensusPrep
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux (bash/zsh):**
  ```bash
  source .venv/bin/activate
  ```

### 2. Install Package & Dev Dependencies

```bash
pip install -e ".[dev]"
```

### 3. Run Pipeline, Inference, & Tests

```bash
# Regenerate all processed preset CSVs (data/processed/) and fitted preprocessors (models/)
python -m censusprep.cli run
# (Or use the installed console entry point: censusprep run)

# Transform an unseen CSV using a saved preprocessor pipeline
python -m censusprep.cli transform --input path/to/new_records.csv --model models/preprocessor_linear_standard.joblib --output path/to/transformed.csv

# Run the automated test suite
python -m pytest -v
```

---

## Roadmap

- Add a GitHub Actions CI workflow to run `pytest` and raw SHA-256 validation automatically on every push and pull request.
- Implement subgroup-calibrated threshold post-processing in `fairness.py` to mitigate the observed `sex` and `race` TPR gaps.
- Add cross-validated hyperparameter tuning benchmarks alongside the baseline models.

---

## Dataset Attribution & License

- **Dataset:** UCI Machine Learning Repository: [Adult Dataset](https://archive.ics.uci.edu/dataset/2/adult) (Barry Becker & Ronny Kohavi, 1996; DOI: `10.24432/C5XW20`; **CC BY 4.0**). See [data/raw/DATASET_SOURCE.md](data/raw/DATASET_SOURCE.md).
- **Source Code:** Licensed under the [MIT License](LICENSE).
