"""Statistical analysis utilities: Friedman, Wilcoxon, Nemenyi, effect sizes, and CIs."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def friedman_test_with_effect_size(
    matrix_df: pd.DataFrame,
) -> dict[str, Any]:
    """Run Friedman test across columns (methods) blocked by rows (runs/sensors).

    Returns chi2 statistic, p-value, Kendall's W effect size, and average ranks.
    """
    clean = matrix_df.dropna(axis=0, how="any")
    n_blocks, k_methods = clean.shape
    if n_blocks < 2 or k_methods < 3:
        raise ValueError(
            f"Friedman test requires >= 2 blocks and >= 3 methods, got shape {clean.shape}."
        )

    arrays = [clean[col].to_numpy(dtype=np.float64) for col in clean.columns]
    stat, p_val = stats.friedmanchisquare(*arrays)
    kendall_w = float(stat / (n_blocks * (k_methods - 1)))

    # Lower metric (RMSE/MAE) = better = rank 1
    ranks = clean.rank(axis=1, method="average", ascending=True)
    avg_ranks = {str(col): float(ranks[col].mean()) for col in clean.columns}

    return {
        "n_blocks": int(n_blocks),
        "k_methods": int(k_methods),
        "friedman_stat": float(stat),
        "p_value": float(p_val),
        "kendall_w": kendall_w,
        "average_ranks": avg_ranks,
    }


def wilcoxon_posthoc(
    matrix_df: pd.DataFrame,
    *,
    baseline_col: str | None = None,
) -> pd.DataFrame:
    """Run pairwise (or vs-baseline) Wilcoxon signed-rank tests with Holm correction."""
    clean = matrix_df.dropna(axis=0, how="any")
    cols = list(clean.columns)
    pairs = (
        [(baseline_col, c) for c in cols if c != baseline_col]
        if baseline_col is not None
        else list(itertools.combinations(cols, 2))
    )

    rows: list[dict[str, Any]] = []
    for a, b in pairs:
        va = clean[a].to_numpy(dtype=np.float64)
        vb = clean[b].to_numpy(dtype=np.float64)
        diff = va - vb
        if np.allclose(diff, 0.0):
            stat, p_val = 0.0, 1.0
        else:
            stat, p_val = stats.wilcoxon(va, vb, zero_method="wilcox", alternative="two-sided")
        n = len(diff)
        # Rank-biserial proxy from signed differences
        r_rb = float((np.sum(diff > 0) - np.sum(diff < 0)) / max(1, n))
        rows.append(
            {
                "method_a": str(a),
                "method_b": str(b),
                "wilcoxon_stat": float(stat),
                "p_raw": float(p_val),
                "mean_diff_a_minus_b": float(np.mean(diff)),
                "rank_biserial_r": r_rb,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        # Holm-Bonferroni step-down adjustment
        m = len(out)
        order = np.argsort(out["p_raw"].to_numpy())
        adj = np.empty(m, dtype=np.float64)
        prev = 0.0
        for rank_idx, orig_idx in enumerate(order):
            val = min(1.0, float(out.loc[orig_idx, "p_raw"]) * (m - rank_idx))
            prev = max(prev, val)
            adj[orig_idx] = prev
        out["p_holm"] = adj
    return out


def nemenyi_posthoc(
    matrix_df: pd.DataFrame,
    *,
    alpha: float = 0.05,
    baseline_col: str | None = None,
) -> pd.DataFrame:
    """Run Nemenyi post-hoc test using average ranks and studentized range distribution."""
    clean = matrix_df.dropna(axis=0, how="any")
    n_blocks, k_methods = clean.shape
    ranks = clean.rank(axis=1, method="average", ascending=True)
    avg_ranks = {str(col): float(ranks[col].mean()) for col in clean.columns}

    se = float(np.sqrt(k_methods * (k_methods + 1) / (6.0 * n_blocks)))
    q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k_methods, np.inf) / np.sqrt(2.0))
    cd = q_crit * se

    cols = list(clean.columns)
    pairs = (
        [(baseline_col, c) for c in cols if c != baseline_col]
        if baseline_col is not None
        else list(itertools.combinations(cols, 2))
    )

    rows: list[dict[str, Any]] = []
    for a, b in pairs:
        diff_rank = abs(avg_ranks[str(a)] - avg_ranks[str(b)])
        q_obs = diff_rank / se * np.sqrt(2.0)
        p_val = float(stats.studentized_range.sf(q_obs, k_methods, np.inf))
        rows.append(
            {
                "method_a": str(a),
                "method_b": str(b),
                "avg_rank_a": avg_ranks[str(a)],
                "avg_rank_b": avg_ranks[str(b)],
                "rank_diff": float(diff_rank),
                "critical_difference": float(cd),
                "significant_at_alpha": bool(diff_rank > cd),
                "p_nemenyi": p_val,
            }
        )
    return pd.DataFrame(rows)


def bootstrap_mean_ci(
    values: np.ndarray | pd.Series,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via deterministic percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)])
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return float(arr.mean()), lo, hi
