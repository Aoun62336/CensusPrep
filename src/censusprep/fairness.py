"""Subgroup fairness auditing across sensitive demographic attributes."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, roc_auc_score


def compute_subgroup_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    group_series: pd.Series,
) -> pd.DataFrame:
    """Compute base rate, selection rate, TPR, FPR, precision, and AUC per subgroup."""
    rows: list[dict[str, float | int | str]] = []
    groups = group_series.astype(str).reset_index(drop=True)

    for grp in sorted(groups.unique()):
        mask = (groups == grp).to_numpy()
        yt = y_true[mask]
        yp = y_pred[mask]
        ypr = y_prob[mask]

        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
        auc = float(roc_auc_score(yt, ypr)) if len(np.unique(yt)) == 2 else np.nan

        rows.append(
            {
                "subgroup": grp,
                "count": int(mask.sum()),
                "base_rate": float(yt.mean()),
                "selection_rate": float(yp.mean()),
                "accuracy": float(accuracy_score(yt, yp)),
                "precision": float(precision_score(yt, yp, zero_division=0)),
                "tpr": float(tpr) if not np.isnan(tpr) else np.nan,
                "fpr": float(fpr) if not np.isnan(fpr) else np.nan,
                "roc_auc": auc,
            }
        )

    return pd.DataFrame(rows)


def summarize_fairness_gaps(subgroup_df: pd.DataFrame) -> dict[str, float]:
    """Summarize Demographic Parity and Equalized Odds disparities across subgroups."""
    sel_max = float(subgroup_df["selection_rate"].max())
    sel_min = float(subgroup_df["selection_rate"].min())
    dp_diff = sel_max - sel_min
    dp_ratio = (sel_min / sel_max) if sel_max > 0 else np.nan

    tpr_valid = subgroup_df["tpr"].dropna()
    fpr_valid = subgroup_df["fpr"].dropna()
    tpr_gap = float(tpr_valid.max() - tpr_valid.min()) if len(tpr_valid) >= 2 else np.nan
    fpr_gap = float(fpr_valid.max() - fpr_valid.min()) if len(fpr_valid) >= 2 else np.nan
    eq_odds = float(np.nanmax([tpr_gap, fpr_gap]))

    return {
        "demographic_parity_diff": dp_diff,
        "demographic_parity_ratio": float(dp_ratio),
        "equal_opportunity_diff": tpr_gap,
        "fpr_diff": fpr_gap,
        "equalized_odds_diff": eq_odds,
    }
