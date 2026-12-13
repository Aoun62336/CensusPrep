# CensusPrep

**Clean, leakage-free data preparation, baseline modeling, and fairness auditing for the UCI Adult Census Income dataset.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-12%20passed-2ea44f)
![License](https://img.shields.io/badge/License-MIT-blue)

---

## What Is CensusPrep?

CensusPrep turns the raw 1994 US Census Adult dataset (`32,561` training rows and `16,281` test rows) into clean, model-ready datasets and evaluates baseline classifiers that predict whether a person earns `>50K` or `<=50K` per year.

Raw census files cannot be fed directly into machine learning models: missing values are stored as `'?'`, test labels contain trailing dots (`>50K.`), capital columns are over 91% zeros with extreme spikes, and `education` duplicates `education-num`. Cleaning those issues carelessly across both splits causes **data leakage** (test data secretly influencing training rules), while judging models on accuracy alone hides unfair error gaps across `sex` and `race`.

CensusPrep solves both problems by fitting **every rule strictly on the training split** and saving reusable `scikit-learn` pipelines (`joblib`) that prepare unseen data the exact same way.

### Quick Example (Raw Input -> Cleaned Output)

Here is what happens to a real record from the dataset (`Row #27` in `adult.data`):

| Field | Raw Input | After CensusPrep (`tree`) | Why It Changed |
|---|---|---|---|
| `workclass` / `occupation` | `'?'` / `'?'` | `workclass_Unknown=1`, `occupation_Unknown=1` | Missing values always appear together here (`1,836 / 1,836` in train), so keeping `'Unknown'` preserves that signal instead of guessing fake jobs. |
| `hours-per-week` | `60` | `work_hours_category=2` (`Overtime`), `hours-per-week=52.5` | Work-hour group is created first so overtime is kept, then extreme hours are clipped to the training IQR cap (`[32.5, 52.5]`). |
| `native-country` | `'South'` | `native-country_Other=1` | Countries below `1%` of training rows are grouped into `'Other'` so rare or unseen countries never break inference. |
| `income` | `'>50K'` | `1` | Spaces and trailing dots (like `<=50K.` in `adult.test`) are stripped and mapped to `0` / `1`. |

---

## How the Pipeline Works

```text
Raw UCI Files (adult.data, adult.test)
   │
   ├──► 1. Verify SHA-256 Checksums      [src/censusprep/io.py]
   ├──► 2. Clean Text & '?' -> 'Unknown' [src/censusprep/cleaning.py]
   ├──► 3. Engineer Age, Hours, Capital  [src/censusprep/features.py]
   ├──► 4. Fit Rare Countries & IQR Caps [features.py, outliers.py]   <-- Train split only
   └──► 5. Encode, Scale & Save Presets  [src/censusprep/pipeline.py]
            │
            ├──► linear_standard / linear_minmax (58 cols, scaled)  --> data/processed/ & models/
            └──► tree (74 cols, unscaled)                           --> data/processed/ & models/
```

**Why two dataset formats?**
- **Linear (`linear_standard`, `linear_minmax` - `58` columns):** Drops duplicate `education` text columns (keeps numeric `education-num`) and uninformative `fnlwgt`, applies `log1p` to skewed capital values, and scales numbers using `StandardScaler` or `MinMaxScaler`.
- **Tree (`tree` - `74` columns):** Keeps raw unscaled numbers (`capital-gain`, `capital-loss`, `net_capital`) and all categories for tree-based models.

---

## Results & Proofs

### 1. Model Benchmark (`16,281` Test Records)

| Model & Dataset Format | Features | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| `HistGradientBoosting (Tree)` | 73 | **0.8730** | **0.7082** | **0.9278** | **0.8263** |
| `RandomForest (Tree)` | 73 | 0.8649 | 0.6663 | 0.9179 | 0.8060 |
| `LogisticRegression (Linear + Standard)` | 57 | 0.8549 | 0.6615 | 0.9077 | 0.7704 |
| `LogisticRegression (Linear + MinMax)` | 57 | 0.8527 | 0.6563 | 0.9056 | 0.7623 |

![Baseline Classifier Performance Across CensusPrep Presets](visualizations/08_model_benchmark.png)

### 2. Fairness Audit & Verification Proof

- **Top Income Predictors:** `marital-status_Married-civ-spouse` (`0.0676` ROC-AUC drop when permuted), `capital-gain` (`0.0568`), `age` (`0.0493`), and `education-num` (`0.0282`).
- **Why Fairness Auditing Matters:** Even at `87.30%` overall accuracy, `HistGradientBoosting` catches high earners at lower true-positive rates (TPR) for some groups:
  - **By `sex`:** `58.81%` TPR for `Female` vs. `66.43%` for `Male` (`0.0762` Equal Opportunity / Equalized Odds gap; `0.1771` Demographic Parity difference).
  - **By `race`:** `42.11%` TPR for `Amer-Indian-Eskimo` vs. `67.67%` for `Asian-Pac-Islander` (`0.2556` Equal Opportunity / Equalized Odds gap; `0.1892` Demographic Parity difference).
- **Automated Quality Proof:** All `12` tests in [tests/](tests/test_transformers_unit.py) pass (`12 passed, 0 warnings`), verifying SHA-256 raw file integrity, zero data leakage, extreme/unseen value handling, `joblib` round-trips, and modeling/fairness smoke checks. All `3` notebooks also run end-to-end and generate all `11` charts in [visualizations/](visualizations/).

![Subgroup Fairness Rates by Sex](visualizations/10_fairness_by_sex.png)

---

## Quickstart

Requires **Python 3.11+**.

### 1. Clone the Repository

```bash
git clone https://github.com/Aoun62336/CensusPrep.git
cd CensusPrep
```

### 2. Create & Activate a Virtual Environment

Create the environment:

```bash
python -m venv .venv
```

Activate it using the command for your terminal:

- **Git Bash (Windows):**
  ```bash
  source .venv/Scripts/activate
  ```
- **Windows PowerShell:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Windows Command Prompt (`cmd`):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **macOS / Linux Terminal (`bash` / `zsh`):**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Dependencies

```bash
pip install -e ".[dev]"
```

### 4. Run the Pipeline, Transform New Data, & Run Tests

```bash
# 1. Build all 6 processed CSV files (data/processed/) and 3 preprocessors (models/)
python -m censusprep.cli run

# 2. Transform a new CSV file using a saved preprocessor
python -m censusprep.cli transform --input path/to/new_records.csv --model models/preprocessor_linear_standard.joblib --output path/to/transformed.csv

# 3. Run all 12 automated tests
python -m pytest -v
```

*(Once installed, you can also run `censusprep run` or `censusprep transform ...` directly.)*

---

## Project Layout & Reports

```text
CensusPrep/
├── data/
│   ├── raw/                  # Original UCI files (adult.data, adult.test, adult.names) & source notes
│   └── processed/            # Output CSVs: train/test for linear_standard, linear_minmax, and tree
├── models/                   # Saved joblib preprocessors + baseline_best_model.joblib
├── notebooks/                # 3 executed Jupyter notebooks (EDA, Preprocessing, Modeling & Fairness)
├── reports/                  # Full written reports (EDA/Preprocessing, Modeling/Fairness, QA)
├── src/censusprep/           # Modular Python package (CLI, transformers, pipeline, modeling, fairness)
├── tests/                    # 12 unit, zero-leakage, integration, and smoke tests
├── visualizations/           # 11 diagnostic PNG charts
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

- **Notebooks:** [01 EDA & Data Quality](notebooks/01_eda_and_data_quality.ipynb) | [02 Preprocessing & Presets](notebooks/02_preprocessing_and_presets.ipynb) | [03 Baseline Modeling & Fairness](notebooks/03_baseline_modeling_and_fairness.ipynb)
- **Reports:** [EDA & Preprocessing Report](reports/eda_and_preprocessing_report.md) | [Modeling & Fairness Report](reports/modeling_and_fairness_report.md) | [Quality Assurance Report](reports/quality_assurance_report.md)

---

## Roadmap

- Add GitHub Actions CI to automatically run `pytest` and raw checksum checks on every push.
- Add subgroup threshold post-processing in [fairness.py](src/censusprep/fairness.py) to reduce `sex` and `race` TPR gaps.
- Add cross-validated hyperparameter tuning alongside the baseline models.

---

## Dataset & License

- **Dataset:** UCI Machine Learning Repository: [Adult Dataset](https://archive.ics.uci.edu/dataset/2/adult) (Barry Becker & Ronny Kohavi, 1996; DOI: `10.24432/C5XW20`; **CC BY 4.0**). See [data/raw/DATASET_SOURCE.md](data/raw/DATASET_SOURCE.md).
- **Code License:** [MIT License](LICENSE).
