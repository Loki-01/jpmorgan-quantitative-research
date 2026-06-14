"""
FICO Score Quantization — Rating Map Builder
=============================================
JPMorgan Chase – Quantitative Research Virtual Experience
Task 4: Find optimal FICO bucket boundaries using two methods:
    1. MSE minimization     (approximation view)
    2. Log-likelihood maximization via Dynamic Programming (statistical view)

A lower rating number = better credit score (fewer defaults).

Usage:
    python fico_quantization.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════════════════════
# 1.  LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════

df = pd.read_csv('Task_3_and_4_Loan_Data.csv')
fico    = df['fico_score'].values
default = df['default'].values

FICO_MIN = int(fico.min())   # 408
FICO_MAX = int(fico.max())   # 850


# ══════════════════════════════════════════════════════════════════════════════
# 2.  METHOD 1 — MSE MINIMISATION
#
#   Goal: partition FICO scores into K buckets such that the sum of squared
#         deviations from each bucket's mean is minimised.
#
#   Approach: Dynamic Programming over unique FICO score values.
#
#   Let dp[i][k] = min MSE when using k buckets to cover the first i scores.
#   Transition:
#       dp[i][k] = min_{j < i} ( dp[j][k-1] + cost(j+1, i) )
#   where cost(a, b) = sum of (x - mean(x_a..x_b))^2  for x in [a..b]
# ══════════════════════════════════════════════════════════════════════════════

def mse_cost_matrix(scores: np.ndarray) -> np.ndarray:
    """
    Pre-compute cost[i][j] = MSE of assigning scores[i..j] to one bucket.
    Uses prefix sums for O(n^2) instead of O(n^3).
    """
    n = len(scores)
    prefix_sum  = np.zeros(n + 1)
    prefix_sum2 = np.zeros(n + 1)
    for i, s in enumerate(scores):
        prefix_sum[i+1]  = prefix_sum[i]  + s
        prefix_sum2[i+1] = prefix_sum2[i] + s * s

    cost = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            count = j - i + 1
            s     = prefix_sum[j+1]  - prefix_sum[i]
            s2    = prefix_sum2[j+1] - prefix_sum2[i]
            mean  = s / count
            cost[i][j] = s2 - count * mean * mean   # = sum((x - mean)^2)
    return cost


def mse_optimal_buckets(scores: np.ndarray, k: int):
    """
    Find k bucket boundaries minimising total MSE via DP.

    Returns
    -------
    boundaries : list of (low, high) FICO score pairs for each bucket
    bucket_ids : array mapping each score to a bucket index
    total_mse  : float
    """
    unique_scores = np.sort(np.unique(scores))
    n = len(unique_scores)
    cost = mse_cost_matrix(unique_scores)

    # dp[i][b] = min total MSE using b buckets over unique_scores[0..i]
    INF = float('inf')
    dp   = np.full((n, k + 1), INF)
    split = np.zeros((n, k + 1), dtype=int)

    # Base case: 1 bucket covering first i+1 unique scores
    for i in range(n):
        dp[i][1] = cost[0][i]
        split[i][1] = 0

    # Fill DP table
    for b in range(2, k + 1):
        for i in range(b - 1, n):
            for j in range(b - 2, i):
                val = dp[j][b - 1] + cost[j + 1][i]
                if val < dp[i][b]:
                    dp[i][b] = val
                    split[i][b] = j + 1

    # Back-track to find boundaries
    boundaries_idx = []
    i, b = n - 1, k
    while b > 0:
        j = split[i][b]
        boundaries_idx.append((j, i))
        i = j - 1
        b -= 1
    boundaries_idx.reverse()

    boundaries = [(int(unique_scores[lo]), int(unique_scores[hi]))
                  for lo, hi in boundaries_idx]
    total_mse  = dp[n - 1][k]

    # Map every raw score to a bucket (rating: 1 = best, k = worst)
    # Ratings ordered so rating 1 = highest FICO = lowest default risk
    bucket_ids = np.zeros(len(scores), dtype=int)
    for rating, (lo, hi) in enumerate(boundaries, start=1):
        mask = (scores >= lo) & (scores <= hi)
        bucket_ids[mask] = len(boundaries) - rating + 1  # invert: 1=best

    return boundaries, bucket_ids, total_mse


# ══════════════════════════════════════════════════════════════════════════════
# 3.  METHOD 2 — LOG-LIKELIHOOD MAXIMISATION (Dynamic Programming)
#
#   Goal: find bucket boundaries that maximise the log-likelihood of
#         observing the default pattern, treating each bucket as having
#         a fixed PD = k_i / n_i.
#
#   Log-likelihood:
#       L = Σ_i [ k_i * log(p_i) + (n_i - k_i) * log(1 - p_i) ]
#   where p_i = k_i / n_i  (MLE of PD within bucket i)
#
#   We use DP over all unique FICO score values:
#       dp[i][b] = max log-likelihood using b buckets over scores[0..i]
# ══════════════════════════════════════════════════════════════════════════════

def ll_bucket(n: int, k: int) -> float:
    """Log-likelihood contribution of one bucket with n records and k defaults."""
    if n == 0:
        return 0.0
    p = k / n
    if p == 0 or p == 1:
        # Edge case: pure bucket — log-likelihood contribution is 0
        return 0.0
    return k * np.log(p) + (n - k) * np.log(1 - p)


def ll_cost_matrix(scores: np.ndarray, defaults: np.ndarray):
    """
    Pre-compute ll[i][j] = log-likelihood of assigning scores[i..j] to one bucket.
    Uses prefix sums for O(n^2).
    """
    n = len(scores)
    prefix_n = np.zeros(n + 1, dtype=int)   # count of records
    prefix_k = np.zeros(n + 1, dtype=int)   # count of defaults

    for i in range(n):
        prefix_n[i+1] = prefix_n[i] + 1
        prefix_k[i+1] = prefix_k[i] + defaults[i]

    ll = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ni = prefix_n[j+1] - prefix_n[i]
            ki = prefix_k[j+1] - prefix_k[i]
            ll[i][j] = ll_bucket(ni, ki)
    return ll


def ll_optimal_buckets(scores: np.ndarray, defaults: np.ndarray, k: int):
    """
    Find k bucket boundaries maximising total log-likelihood via DP.

    Returns
    -------
    boundaries : list of (low, high) FICO score pairs
    bucket_ids : array mapping each raw score to a rating
    total_ll   : float
    """
    # Aggregate defaults by unique FICO score
    df_agg = (pd.DataFrame({'fico': scores, 'default': defaults})
                .groupby('fico')
                .agg(n=('default', 'count'), k=('default', 'sum'))
                .reset_index()
                .sort_values('fico'))

    unique_scores = df_agg['fico'].values
    n_arr         = df_agg['n'].values
    k_arr         = df_agg['k'].values
    m             = len(unique_scores)

    # Pre-compute ll cost using aggregated arrays
    prefix_n = np.concatenate([[0], np.cumsum(n_arr)])
    prefix_k = np.concatenate([[0], np.cumsum(k_arr)])

    def ll_range(i, j):
        ni = prefix_n[j+1] - prefix_n[i]
        ki = prefix_k[j+1] - prefix_k[i]
        return ll_bucket(ni, ki)

    # DP
    NEG_INF = float('-inf')
    dp    = np.full((m, k + 1), NEG_INF)
    split = np.zeros((m, k + 1), dtype=int)

    for i in range(m):
        dp[i][1] = ll_range(0, i)
        split[i][1] = 0

    for b in range(2, k + 1):
        for i in range(b - 1, m):
            for j in range(b - 2, i):
                val = dp[j][b - 1] + ll_range(j + 1, i)
                if val > dp[i][b]:
                    dp[i][b] = val
                    split[i][b] = j + 1

    # Back-track
    boundaries_idx = []
    i, b = m - 1, k
    while b > 0:
        j = split[i][b]
        boundaries_idx.append((j, i))
        i = j - 1
        b -= 1
    boundaries_idx.reverse()

    boundaries = [(int(unique_scores[lo]), int(unique_scores[hi]))
                  for lo, hi in boundaries_idx]
    total_ll   = dp[m - 1][k]

    bucket_ids = np.zeros(len(scores), dtype=int)
    for rating, (lo, hi) in enumerate(boundaries, start=1):
        mask = (scores >= lo) & (scores <= hi)
        bucket_ids[mask] = len(boundaries) - rating + 1

    return boundaries, bucket_ids, total_ll


# ══════════════════════════════════════════════════════════════════════════════
# 4.  RATING MAP BUILDER  ← the main deliverable
# ══════════════════════════════════════════════════════════════════════════════

def build_rating_map(fico_scores: np.ndarray,
                     defaults:    np.ndarray,
                     n_buckets:   int = 5,
                     method:      str = 'log_likelihood') -> dict:
    """
    Build a FICO → Rating mapping.

    Parameters
    ----------
    fico_scores : array of FICO scores
    defaults    : array of default indicators (0/1)
    n_buckets   : number of rating buckets (default = 5)
    method      : 'mse' or 'log_likelihood'

    Returns
    -------
    dict with:
        'rating_map'  : function that maps a FICO score → rating (1=best)
        'boundaries'  : list of (low, high) per bucket ordered best → worst
        'bucket_stats': DataFrame with stats per bucket
    """
    if method == 'mse':
        boundaries, bucket_ids, score = mse_optimal_buckets(fico_scores, n_buckets)
        method_label = f'MSE Minimisation (total MSE = {score:,.1f})'
    else:
        boundaries, bucket_ids, score = ll_optimal_buckets(fico_scores, defaults, n_buckets)
        method_label = f'Log-Likelihood Maximisation (LL = {score:,.2f})'

    # Bucket stats
    rows = []
    for rating, (lo, hi) in enumerate(sorted(boundaries, reverse=True), start=1):
        mask = (fico_scores >= lo) & (fico_scores <= hi)
        n    = mask.sum()
        k    = defaults[mask].sum()
        pd_  = k / n if n > 0 else 0
        rows.append({
            'Rating':        rating,
            'FICO Low':      lo,
            'FICO High':     hi,
            'N Records':     n,
            'N Defaults':    k,
            'PD (%)':        round(pd_ * 100, 2),
        })
    stats_df = pd.DataFrame(rows)

    # Rating map function
    sorted_bounds = sorted(boundaries, reverse=True)  # high FICO first = rating 1

    def rating_map(fico: int) -> int:
        for r, (lo, hi) in enumerate(sorted_bounds, start=1):
            if lo <= fico <= hi:
                return r
        return n_buckets  # fallback: worst rating

    return {
        'rating_map':   rating_map,
        'boundaries':   sorted_bounds,
        'bucket_stats': stats_df,
        'method':       method_label,
        'score':        score,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5.  VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_results(fico, default, mse_result, ll_result, n_buckets):
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('FICO Score Quantization — Rating Map Builder\n'
                 'JPMorgan Chase QR — Task 4',
                 fontsize=14, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    colors_rating = ['#1a9641','#a6d96a','#ffffbf','#fdae61','#d7191c']

    # ── Plot 1: FICO distribution with MSE bucket boundaries ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(fico, bins=60, color='steelblue', alpha=0.7, edgecolor='white')
    for lo, hi in mse_result['boundaries']:
        ax1.axvline(lo, color='#d62728', lw=1.5, ls='--', alpha=0.8)
    ax1.axvline(mse_result['boundaries'][-1][1], color='#d62728', lw=1.5, ls='--', alpha=0.8)
    ax1.set_xlabel('FICO Score', fontsize=10)
    ax1.set_ylabel('Count', fontsize=10)
    ax1.set_title(f'MSE Method — {n_buckets} Buckets\n(dashed = boundaries)',
                  fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # ── Plot 2: FICO distribution with LL bucket boundaries ──
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.hist(fico, bins=60, color='steelblue', alpha=0.7, edgecolor='white')
    for lo, hi in ll_result['boundaries']:
        ax2.axvline(lo, color='#2ca02c', lw=1.5, ls='--', alpha=0.8)
    ax2.axvline(ll_result['boundaries'][-1][1], color='#2ca02c', lw=1.5, ls='--', alpha=0.8)
    ax2.set_xlabel('FICO Score', fontsize=10)
    ax2.set_ylabel('Count', fontsize=10)
    ax2.set_title(f'Log-Likelihood Method — {n_buckets} Buckets\n(dashed = boundaries)',
                  fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # ── Plot 3: PD by rating — MSE ──
    ax3 = fig.add_subplot(gs[1, 0])
    mse_stats = mse_result['bucket_stats']
    bars = ax3.bar(mse_stats['Rating'].astype(str),
                   mse_stats['PD (%)'],
                   color=colors_rating[:n_buckets], edgecolor='white', width=0.6)
    for bar, (_, row) in zip(bars, mse_stats.iterrows()):
        ax3.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f"FICO {row['FICO Low']}–{row['FICO High']}\nn={row['N Records']:,}",
                 ha='center', va='bottom', fontsize=8)
    ax3.set_xlabel('Rating (1 = Best)', fontsize=10)
    ax3.set_ylabel('Probability of Default (%)', fontsize=10)
    ax3.set_title('PD per Rating — MSE Method', fontsize=11, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')

    # ── Plot 4: PD by rating — Log-Likelihood ──
    ax4 = fig.add_subplot(gs[1, 1])
    ll_stats = ll_result['bucket_stats']
    bars = ax4.bar(ll_stats['Rating'].astype(str),
                   ll_stats['PD (%)'],
                   color=colors_rating[:n_buckets], edgecolor='white', width=0.6)
    for bar, (_, row) in zip(bars, ll_stats.iterrows()):
        ax4.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f"FICO {row['FICO Low']}–{row['FICO High']}\nn={row['N Records']:,}",
                 ha='center', va='bottom', fontsize=8)
    ax4.set_xlabel('Rating (1 = Best)', fontsize=10)
    ax4.set_ylabel('Probability of Default (%)', fontsize=10)
    ax4.set_title('PD per Rating — Log-Likelihood Method', fontsize=11, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')

    plt.savefig('fico_quantization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Chart saved → fico_quantization.png")


# ══════════════════════════════════════════════════════════════════════════════
# 6.  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    N_BUCKETS = 5

    print("\n" + "═" * 62)
    print("  FICO SCORE QUANTIZATION — RATING MAP BUILDER")
    print(f"  Dataset: {len(fico):,} borrowers | "
          f"FICO range: {FICO_MIN}–{FICO_MAX} | "
          f"Default rate: {default.mean():.1%}")
    print("═" * 62)

    # ── Method 1: MSE ──
    print(f"\n  Building {N_BUCKETS}-bucket map using MSE minimisation...")
    mse_result = build_rating_map(fico, default, N_BUCKETS, method='mse')

    print(f"\n  Method : {mse_result['method']}")
    print(mse_result['bucket_stats'].to_string(index=False))

    # ── Method 2: Log-Likelihood ──
    print(f"\n  Building {N_BUCKETS}-bucket map using Log-Likelihood DP...")
    ll_result = build_rating_map(fico, default, N_BUCKETS, method='log_likelihood')

    print(f"\n  Method : {ll_result['method']}")
    print(ll_result['bucket_stats'].to_string(index=False))

    # ── Visualisation ──
    print()
    plot_results(fico, default, mse_result, ll_result, N_BUCKETS)

    # ── Demo: use the rating map function ──
    print("\n" + "═" * 62)
    print("  RATING MAP DEMO — Log-Likelihood Method")
    print("═" * 62)
    test_ficos = [420, 510, 580, 630, 670, 710, 760, 820]
    ll_map = ll_result['rating_map']
    print(f"\n  {'FICO Score':<15} {'Rating':<10} {'Interpretation'}")
    print("  " + "-" * 45)
    labels = {1: 'Excellent — Very Low Risk',
              2: 'Good — Low Risk',
              3: 'Fair — Moderate Risk',
              4: 'Poor — High Risk',
              5: 'Very Poor — Very High Risk'}
    for f in test_ficos:
        r = ll_map(f)
        print(f"  {f:<15} {r:<10} {labels.get(r, '')}")

    # ── Comparison summary ──
    print("\n" + "═" * 62)
    print("  BOUNDARY COMPARISON: MSE vs LOG-LIKELIHOOD")
    print("═" * 62)
    print(f"\n  {'Rating':<8} {'MSE Boundaries':<22} {'LL Boundaries'}")
    print("  " + "-" * 50)
    for mse_row, ll_row in zip(
        mse_result['bucket_stats'].itertuples(),
        ll_result['bucket_stats'].itertuples()
    ):
        print(f"  {mse_row.Rating:<8} "
              f"{mse_row._2}–{mse_row._3:<15}    "
              f"{ll_row._2}–{ll_row._3}")

    print("\n  Key insight: Log-Likelihood places boundaries where the change")
    print("  in default rate is steepest — more informative for credit risk.")
    print("  MSE places boundaries to minimise score variance — more uniform")
    print("  bucket sizes but less sensitive to default rate changes.")
    print("═" * 62)
