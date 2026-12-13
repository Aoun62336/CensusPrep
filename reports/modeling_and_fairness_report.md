# CensusPrep - Baseline Modeling & Fairness Audit Report

## 1. Baseline Benchmark Results (`test` split, `16,281` records)
Four baseline classifiers were trained on the `32,561`-row training split (`random_state=42`) and evaluated on the held-out `16,281`-row test split (`censusprep.modeling.run_baseline_benchmark`):

| Model & Preset | Features | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HistGradientBoosting (Tree)` | 73 | **0.8730** | 0.7742 | **0.6526** | **0.7082** | **0.9278** | **0.8263** |
| `RandomForest (Tree)` | 73 | 0.8649 | **0.7997** | 0.5710 | 0.6663 | 0.9179 | 0.8060 |
| `LogisticRegression (Linear + Standard)` | 57 | 0.8549 | 0.7369 | 0.6001 | 0.6615 | 0.9077 | 0.7704 |
| `LogisticRegression (Linear + MinMax)` | 57 | 0.8527 | 0.7312 | 0.5954 | 0.6563 | 0.9056 | 0.7623 |

### Key Takeaways
- `HistGradientBoostingClassifier` on the `tree` preset leads across ROC-AUC (`0.9278`), PR-AUC (`0.8263`), F1 (`0.7082`), and Accuracy (`0.8730`).
- For linear models, `StandardScaler` consistently outperforms `MinMaxScaler` across every metric (`+0.0021` ROC-AUC, `+0.0081` PR-AUC, `+0.0052` F1) while achieving `0.9077` ROC-AUC with only `57` collinearity-pruned features.

## 2. Top Predictive Features (Permutation Importance on `HistGradientBoosting`)
Top predictors ranked by mean ROC-AUC drop (`n_repeats=5`, `random_state=42`):
1. `marital-status_Married-civ-spouse` (`0.0676`)
2. `capital-gain` (`0.0568`)
3. `age` (`0.0493`)
4. `education-num` (`0.0282`)
5. `capital-loss` (`0.0145`)
6. `hours-per-week` (`0.0112`)
7. `occupation_Exec-managerial` (`0.0033`) & `occupation_Prof-specialty` (`0.0025`)

## 3. Subgroup Fairness Audit (`HistGradientBoosting`)
Evaluated using `censusprep.fairness` against test-split demographic attributes (`sex` and `race`):

### Fairness by `sex`
| Subgroup | Count | Base Rate | Selection Rate | Accuracy | TPR | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Female` | 5,421 | 0.1088 | 0.0810 | 0.9382 | 0.5881 | 0.0190 | 0.9472 |
| `Male` | 10,860 | 0.2998 | 0.2581 | 0.8404 | 0.6643 | 0.0842 | 0.9098 |

- **Demographic Parity Difference:** `0.1771` (Ratio: `0.3138`)
- **Equal Opportunity (TPR) Gap:** `0.0762`
- **Equalized Odds Gap:** `0.0762`

### Fairness by `race`
| Subgroup | Count | Base Rate | Selection Rate | Accuracy | TPR | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Amer-Indian-Eskimo` | 159 | 0.1195 | 0.0566 | 0.9245 | 0.4211 | 0.0071 | 0.9613 |
| `Asian-Pac-Islander` | 480 | 0.2771 | 0.2458 | 0.8521 | 0.6767 | 0.0807 | 0.9047 |
| `Black` | 1,561 | 0.1147 | 0.0807 | 0.9289 | 0.5419 | 0.0210 | 0.9498 |
| `Other` | 135 | 0.1852 | 0.0963 | 0.8963 | 0.4800 | 0.0091 | 0.9636 |
| `White` | 13,946 | 0.2503 | 0.2134 | 0.8666 | 0.6599 | 0.0644 | 0.9244 |

- **Demographic Parity Difference:** `0.1892` (Ratio: `0.2303`)
- **Equal Opportunity (TPR) Gap:** `0.2556` (`0.4211` vs. `0.6767`)
- **Equalized Odds Gap:** `0.2556`

### Audit Conclusion
Historical 1994 census income base rates differ substantially by `sex` and `race`, and an unmitigated classifier amplifies disparities in true-positive recall across subgroups (notably a `7.6` percentage-point TPR gap by sex and `25.6` percentage-point TPR gap across race groups). Any downstream deployment should apply subgroup-calibrated thresholds or post-processing fairness constraints rather than using raw model predictions directly.
