"""Smoke test for baseline modeling and demographic fairness auditing."""

import numpy as np

from censusprep.cleaning import clean_dataframe
from censusprep.config import SENSITIVE_COLS
from censusprep.fairness import compute_subgroup_metrics, summarize_fairness_gaps
from censusprep.io import load_raw_splits
from censusprep.modeling import compute_permutation_importance, run_baseline_benchmark


def test_baseline_benchmark_and_fairness_smoke() -> None:
    tr_raw, te_raw = load_raw_splits(verify_checksums=False)
    tr_sub = tr_raw.sample(n=1500, random_state=42).reset_index(drop=True)
    te_sub = te_raw.sample(n=500, random_state=42).reset_index(drop=True)

    results_df, artifacts = run_baseline_benchmark(tr_sub, te_sub, models_dir=None, random_state=42)
    assert len(results_df) == 4
    assert (results_df["roc_auc"] > 0.75).all()

    best_name = str(results_df.iloc[0]["model"])
    best = artifacts[best_name]
    imp_df = compute_permutation_importance(
        best["estimator"],
        best["X_test"],
        best["y_test"],
        top_n=10,
        n_repeats=2,
        random_state=42,
    )
    assert imp_df.shape == (10, 3)

    te_clean = clean_dataframe(te_sub)
    for attr in SENSITIVE_COLS:
        sub_df = compute_subgroup_metrics(
            best["y_test"], best["y_pred"], best["y_prob"], te_clean[attr]
        )
        gaps = summarize_fairness_gaps(sub_df)
        assert len(sub_df) >= 2
        assert np.isfinite(gaps["demographic_parity_diff"])
        assert np.isfinite(gaps["equal_opportunity_diff"])
