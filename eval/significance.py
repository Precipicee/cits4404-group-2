"""Pairwise statistical significance testing for algorithm comparison.

Uses Wilcoxon signed-rank test (paired, non-parametric) to compare algorithms
across their per-seed performance values. The sample size is small (n=5 seeds),
which limits statistical power — see docstrings for caveats.
"""
import collections

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from eval.runner import ALGORITHMS


def pairwise_wilcoxon(records, metric="test_mean"):
    """Compute pairwise Wilcoxon signed-rank test p-values across algorithms.

    Args:
        records: List of dicts from run_all (each with 'algo', 'seed', metric).
        metric: Key to extract from each record (e.g., "test_mean" or "train_score").

    Returns:
        Dict of dicts {algo_A: {algo_B: p_value}}, with NaN on the diagonal.
        Uses two-sided test; does not assume one algorithm is a priori better.

    Note:
        With n=5 paired samples, even maximally different ranks yield p ≈ 0.06
        (two-sided). This is the floor for significance detection at this sample size.
        Treat p-values as rough indicators rather than hard decision boundaries.
    """
    by_algo = collections.defaultdict(list)
    for rec in records:
        by_algo[rec["algo"]].append((rec["seed"], rec[metric]))

    # Sort by seed to ensure pairing is consistent.
    for algo in by_algo:
        by_algo[algo].sort(key=lambda x: x[0])

    result = {}
    for algo_a in ALGORITHMS:
        result[algo_a] = {}
        if algo_a not in by_algo:
            continue
        vals_a = np.array([v for _, v in by_algo[algo_a]])

        for algo_b in ALGORITHMS:
            if algo_a == algo_b:
                result[algo_a][algo_b] = np.nan
                continue
            if algo_b not in by_algo:
                result[algo_a][algo_b] = np.nan
                continue

            vals_b = np.array([v for _, v in by_algo[algo_b]])

            # Wilcoxon signed-rank test: paired samples, two-sided.
            _, p_value = wilcoxon(vals_a, vals_b, alternative="two-sided")
            result[algo_a][algo_b] = p_value

    return result


def pairwise_wilcoxon_table(records, metric="test_mean"):
    """Return pairwise p-value matrix as a pandas DataFrame.

    Rows and columns follow ALGORITHMS order. Diagonal is NaN. Rounded to 3 decimals.

    Args:
        records: List of dicts from run_all.
        metric: Key to extract (e.g., "test_mean" or "train_score").

    Returns:
        DataFrame with algorithm names as index/columns and p-values as entries.
    """
    pvals = pairwise_wilcoxon(records, metric=metric)
    df = pd.DataFrame(
        {algo: [pvals[algo].get(other, np.nan) for other in ALGORITHMS]
         for algo in ALGORITHMS},
        index=ALGORITHMS,
    )
    return df.round(3)


def print_significance_summary(records, alpha=0.05, metric="test_mean"):
    """Print a concise summary of significant pairwise differences.

    Args:
        records: List of dicts from run_all.
        alpha: Significance threshold (default 0.05).
        metric: Key to extract (e.g., "test_mean" or "train_score").

    Prints:
        - Header noting the n=5 limitation.
        - List of (algo_a, algo_b, p-value) pairs where p < alpha.
        - Note if no pairs are significant.
    """
    pvals = pairwise_wilcoxon(records, metric=metric)

    print(f"\n--- Pairwise Wilcoxon Signed-Rank Test (α={alpha}, n=5 seeds, two-sided) ---")
    print(f"Metric: {metric}")
    print("Note: n=5 means p-value floor ≈ 0.06; interpret results cautiously.\n")

    sig_pairs = []
    for algo_a in ALGORITHMS:
        for algo_b in ALGORITHMS:
            if algo_a < algo_b:  # Avoid duplicates; only upper triangle
                p = pvals.get(algo_a, {}).get(algo_b, np.nan)
                if not np.isnan(p) and p < alpha:
                    sig_pairs.append((algo_a, algo_b, p))

    if sig_pairs:
        sig_pairs.sort(key=lambda x: x[2])
        for algo_a, algo_b, p in sig_pairs:
            print(f"  {algo_a:12} vs {algo_b:12}  p = {p:.4f}")
    else:
        print("  No significant pairs at this α level.")
