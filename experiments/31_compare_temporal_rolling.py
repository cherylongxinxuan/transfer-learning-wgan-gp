"""
31: Compare Rolling-Window Temporal Transfer Conditions (Expansion 2)

Reads `results/temporal_transfer/all_conditions_per_roll_results.csv`
(produced by `30_train_temporal_rolling.py`) and produces:

  1. A summary table: mean +/- std of every metric per (condition, technique)
     pair across all rolls -- the headline numbers, but not the whole story
     given only 8 rolls (see point 3).
  2. Per-roll trend plots (metric-over-time, one line per condition, one plot
     per technique) for overall_score plus each of the 6 raw metrics -- shows
     whether performance drifts/improves as more rolls accumulate, which a
     single mean would hide.
  3. Paired Wilcoxon signed-rank tests, roll-by-roll, run separately per
     technique, between:
       - combined_l2sp        vs static_spatial_baseline   (does the full
         professor's design beat today's static method?)
       - combined_l2sp        vs temporal_only_rolling      (does the AAPL
         ensemble step add anything beyond rolling alone?)
       - combined_weight_avg  vs static_spatial_baseline
       - combined_weight_avg  vs temporal_only_rolling
     (same paired-test logic as Expansion 1's ada_main_effect() in
     24_aggregate_multi_timeframe.py, applied here to conditions instead of
     ADA on/off.)

Safe to run after only some (condition, technique) combinations have been
trained (e.g. a 2-condition, 2-technique, 2-roll pilot) -- skips comparisons
whose conditions/techniques aren't present yet.

  4. Per-roll distribution-evolution plots: for each (condition, technique)
     pair, a small-multiples grid of real-vs-synthetic histograms (one per
     roll) plus a single CDF-overlay plot colored by roll -- lets you SEE the
     match tighten week-by-week instead of just reading the KS-statistic
     trend line. Discovered directly from the `*_synthetic_returns.npy` files
     already saved by `evaluate_roll()` in `30_train_temporal_rolling.py` (not
     from the CSV, which only updates once a technique's full 8-roll block
     finishes) -- so these can be regenerated while a run is still in
     progress and will show exactly how far it's gotten.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_DIR = Path('results/temporal_transfer')
PLOTS_DIR = Path('plots/temporal_transfer')
# Real returns are the same for every roll/condition/technique -- the fixed
# holdout that evaluate_roll() in 30_train_temporal_rolling.py scores every
# roll against. Duplicated as a local constant rather than imported: numbered
# scripts like 30_*.py can't be imported as normal Python modules (module
# names can't start with a digit).
META_HOLDOUT_PATH = Path('data/raw/prices/META_holdout.csv')

SYN_RETURNS_RE = re.compile(r'^(?P<technique>[a-z]+)_roll(?P<roll>\d+)_synthetic_returns\.npy$')

METRIC_COLS = ['ks_statistic', 'wasserstein_distance', 'mean_error',
               'std_error', 'acf_mae', 'vol_acf_mae', 'overall_score']

# Strict one-week-ahead metrics (see score_oneweek() in 30_train_temporal_rolling.py)
# -- scored against each roll's own real one-week-ahead slice (~4-5 daily
# returns) rather than the fixed holdout METRIC_COLS above uses, so only the
# 4 metrics still meaningful at that sample size are present; no acf_mae/
# vol_acf_mae equivalent.
ONEWEEK_METRIC_COLS = ['oneweek_ks_statistic', 'oneweek_wasserstein_distance',
                       'oneweek_mean_error', 'oneweek_std_error', 'oneweek_overall_score']

CONDITION_LABELS = {
    'meta_only_rolling':       'META-only rolling (no transfer)',
    'static_spatial_baseline': 'Static spatial (no rolling)',
    'temporal_only_rolling':   'Temporal-only rolling (1x AAPL init)',
    'combined_l2sp':           'Combined: L2-SP anchor',
    'combined_weight_avg':     'Combined: weight averaging',
}

TECHNIQUE_LABELS = {
    'plain': 'Plain fine-tuning',
    'sf':    'Shallow-Freeze',
    'pu':    'Progressive Unfreezing',
    'rk':    'Reinit-Last-K',
}

PAIRED_COMPARISONS = [
    ('combined_l2sp', 'static_spatial_baseline'),
    ('combined_l2sp', 'temporal_only_rolling'),
    ('combined_weight_avg', 'static_spatial_baseline'),
    ('combined_weight_avg', 'temporal_only_rolling'),
]


def load_results() -> pd.DataFrame:
    csv_path = RESULTS_DIR / 'all_conditions_per_roll_results.csv'
    if not csv_path.exists():
        raise SystemExit(
            f"{csv_path} not found -- run experiments/30_train_temporal_rolling.py first."
        )
    df = pd.read_csv(csv_path)
    if 'technique' not in df.columns:
        # Predates the per-technique extension -- treat all rows as 'plain'.
        df['technique'] = 'plain'
    return df


def load_holdout_returns() -> np.ndarray:
    prices = pd.read_csv(META_HOLDOUT_PATH, index_col=0)['price'].to_numpy()
    return np.diff(np.log(prices))


def discover_condition_technique_pairs() -> list:
    """Scan results/temporal_transfer/*/ directly for saved synthetic-returns
    files rather than the aggregated CSV -- a technique's CSV rows only
    appear once ALL its rolls finish, but each roll's .npy file is written
    immediately inside evaluate_roll(), so this picks up in-progress runs."""
    if not RESULTS_DIR.exists():
        return []
    pairs = set()
    for condition_dir in RESULTS_DIR.iterdir():
        if not condition_dir.is_dir():
            continue
        for f in condition_dir.glob('*_synthetic_returns.npy'):
            m = SYN_RETURNS_RE.match(f.name)
            if m:
                pairs.add((condition_dir.name, m.group('technique')))
    return sorted(pairs)


def discover_rolls(condition: str, technique: str) -> list:
    """Roll indices with a saved synthetic-returns file for this
    (condition, technique) pair -- adapts to however far an in-progress run
    has gotten."""
    rolls = []
    for f in (RESULTS_DIR / condition).glob(f'{technique}_roll*_synthetic_returns.npy'):
        m = SYN_RETURNS_RE.match(f.name)
        if m:
            rolls.append(int(m.group('roll')))
    return sorted(rolls)


def load_synthetic_returns(condition: str, technique: str, k: int) -> np.ndarray:
    return np.load(RESULTS_DIR / condition / f'{technique}_roll{k}_synthetic_returns.npy')


def plot_distribution_evolution(condition: str, technique: str, holdout_returns: np.ndarray,
                                 out_dir: Path) -> None:
    """Two panels showing how well the synthetic distribution matches the
    real holdout distribution, roll by roll:
      1. Small-multiples grid: real vs. synthetic histogram overlay per roll.
      2. CDF overlay: one line per roll, colored by roll index, against a
         bold reference line for the real CDF -- visualizes exactly what the
         KS statistic (max CDF gap) measures, so convergence is visible
         directly rather than requiring you to trust a single number.
    """
    rolls = discover_rolls(condition, technique)
    if not rolls:
        return
    label = f"{CONDITION_LABELS.get(condition, condition)} [{TECHNIQUE_LABELS.get(technique, technique)}]"
    out_dir.mkdir(parents=True, exist_ok=True)

    syn_by_roll = {k: load_synthetic_returns(condition, technique, k) for k in rolls}

    # Shared x-limits across all subplots/lines for fair visual comparison
    # (0.5/99.5 percentile clip so a handful of outlier synthetic samples
    # don't blow out the axis for every roll).
    all_vals = np.concatenate([holdout_returns] + list(syn_by_roll.values()))
    lo, hi = np.percentile(all_vals, [0.5, 99.5])

    # --- Panel A: small-multiples grid ---
    n = len(rolls)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows), squeeze=False)
    for i, k in enumerate(rolls):
        ax = axes[i // ncols][i % ncols]
        syn = syn_by_roll[k]
        ks_stat, _ = stats.ks_2samp(holdout_returns, syn)
        ax.hist(holdout_returns, bins=30, range=(lo, hi), density=True, alpha=0.45,
                color='black', label='Real (holdout)')
        ax.hist(syn, bins=30, range=(lo, hi), density=True, alpha=0.45,
                color='tab:orange', label='Synthetic')
        ax.set_title(f'Roll {k}  (KS={ks_stat:.3f})', fontsize=9)
        ax.set_xlim(lo, hi)
        if i == 0:
            ax.legend(fontsize=7)
    for i in range(n, nrows * ncols):
        axes[i // ncols][i % ncols].axis('off')
    fig.suptitle(f'Distribution match by roll -- {label}', fontsize=11)
    fig.tight_layout()
    grid_path = out_dir / f'distribution_evolution_{condition}_{technique}_grid.png'
    fig.savefig(grid_path, dpi=150)
    plt.close(fig)
    print(f"  Saved distribution grid: {grid_path}")

    # --- Panel B: CDF overlay, colored by roll ---
    fig, ax = plt.subplots(figsize=(8, 6))
    real_sorted = np.sort(holdout_returns)
    real_cdf = np.arange(1, len(real_sorted) + 1) / len(real_sorted)
    ax.plot(real_sorted, real_cdf, color='black', linewidth=2.5, label='Real (holdout)', zorder=10)

    cmap = plt.cm.viridis
    vmax = max(rolls) if max(rolls) > min(rolls) else min(rolls) + 1
    norm = plt.Normalize(vmin=min(rolls), vmax=vmax)
    for k in rolls:
        syn_sorted = np.sort(syn_by_roll[k])
        syn_cdf = np.arange(1, len(syn_sorted) + 1) / len(syn_sorted)
        ax.plot(syn_sorted, syn_cdf, color=cmap(norm(k)), linewidth=1.2, alpha=0.85)
    ax.set_xlim(lo, hi)
    ax.set_xlabel('Log-return')
    ax.set_ylabel('Empirical CDF')
    ax.set_title(f'CDF match evolution across rolls -- {label}')
    ax.legend(fontsize=9)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label='Roll (week)')
    fig.tight_layout()
    cdf_path = out_dir / f'distribution_evolution_{condition}_{technique}_cdf.png'
    fig.savefig(cdf_path, dpi=150)
    plt.close(fig)
    print(f"  Saved CDF evolution plot: {cdf_path}")


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in METRIC_COLS + ONEWEEK_METRIC_COLS if c in df.columns]
    summary = df.groupby(['condition', 'technique'])[cols].agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary = summary.reset_index().sort_values(['technique', 'overall_score_mean'])
    return summary


def plot_metric_trends(df: pd.DataFrame, out_dir: Path, metric_cols: list = None,
                        prefix: str = 'trend') -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_cols = metric_cols or METRIC_COLS
    metric_cols = [m for m in metric_cols if m in df.columns]
    conditions_present = [c for c in CONDITION_LABELS if c in df['condition'].unique()]
    techniques_present = [t for t in TECHNIQUE_LABELS if t in df['technique'].unique()]
    colors = plt.cm.tab10(np.linspace(0, 1, len(conditions_present)))

    for technique in techniques_present:
        df_t = df[df['technique'] == technique]
        for metric in metric_cols:
            fig, ax = plt.subplots(figsize=(9, 5))
            for color, condition in zip(colors, conditions_present):
                sub = df_t[df_t['condition'] == condition].sort_values('roll')
                if sub.empty:
                    continue
                ax.plot(sub['roll'], sub[metric], 'o-', color=color,
                        label=CONDITION_LABELS[condition], linewidth=2, markersize=5)
            ax.set_xlabel('Roll (week)')
            ax.set_ylabel(metric)
            ax.set_title(f'{metric} across rolls, by condition '
                         f'[{TECHNIQUE_LABELS[technique]}] (lower = better)')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3, linestyle='--')
            fig.tight_layout()
            path = out_dir / f'{prefix}_{metric}_{technique}.png'
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"  Saved trend plot: {path}")


def paired_wilcoxon(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    techniques_present = [t for t in TECHNIQUE_LABELS if t in df['technique'].unique()]
    for technique in techniques_present:
        df_t = df[df['technique'] == technique]
        for cond_a, cond_b in PAIRED_COMPARISONS:
            if cond_a not in df_t['condition'].unique() or cond_b not in df_t['condition'].unique():
                print(f"  [{technique}] Skipping {cond_a} vs {cond_b}: one or both conditions not yet trained.")
                continue
            a = df_t[df_t['condition'] == cond_a].set_index('roll')
            b = df_t[df_t['condition'] == cond_b].set_index('roll')
            common_rolls = a.index.intersection(b.index)
            if len(common_rolls) < 3:
                print(f"  [{technique}] Skipping {cond_a} vs {cond_b}: only {len(common_rolls)} common rolls (<3).")
                continue
            for metric in METRIC_COLS:
                a_vals = a.loc[common_rolls, metric]
                b_vals = b.loc[common_rolls, metric]
                diff = a_vals.values - b_vals.values
                if np.allclose(diff, 0):
                    stat, pval = np.nan, 1.0
                else:
                    stat, pval = stats.wilcoxon(a_vals, b_vals)
                rows.append({
                    'technique': technique,
                    'condition_a': cond_a, 'condition_b': cond_b, 'metric': metric,
                    'n_rolls': len(common_rolls),
                    'mean_a': a_vals.mean(), 'mean_b': b_vals.mean(),
                    'mean_diff_a_minus_b': diff.mean(),
                    'wilcoxon_stat': stat, 'wilcoxon_pvalue': pval,
                    'a_better': diff.mean() < 0,  # lower = better
                })
    return pd.DataFrame(rows)


def main(condition_filter=None, technique_filter=None):
    print("\n" + "="*90)
    print("31: COMPARE ROLLING-WINDOW TEMPORAL TRANSFER CONDITIONS")
    print("="*90)

    print("\n--- Per-roll distribution evolution plots ---")
    pairs = discover_condition_technique_pairs()
    if condition_filter:
        pairs = [(c, t) for c, t in pairs if c == condition_filter]
    if technique_filter:
        pairs = [(c, t) for c, t in pairs if t == technique_filter]
    if pairs:
        holdout_returns = load_holdout_returns()
        for condition, technique in pairs:
            plot_distribution_evolution(condition, technique, holdout_returns, PLOTS_DIR)
    else:
        print("  No synthetic-returns files found yet -- run 30_train_temporal_rolling.py first.")

    if condition_filter or technique_filter:
        # A filtered run is for watching one pair's distribution plots while
        # training is still in progress -- skip the aggregate CSV-based
        # sections below, which need the full results table.
        print(f"\n{'='*90}\n✓ DISTRIBUTION PLOTS COMPLETE (filtered)\n{'='*90}")
        print(f"\nPlots: {PLOTS_DIR}")
        return

    df = load_results()
    print(f"\nLoaded {len(df)} rows across conditions: {sorted(df['condition'].unique().tolist())}")
    print(f"Techniques present: {sorted(df['technique'].unique().tolist())}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = summary_table(df)
    print("\n--- Summary (mean +/- std across rolls, by technique, sorted by overall_score) ---")
    print(summary.to_string(index=False))
    summary.to_csv(RESULTS_DIR / 'condition_summary.csv', index=False)

    print("\n--- Per-roll trend plots (vs. fixed holdout) ---")
    plot_metric_trends(df, PLOTS_DIR)

    print("\n--- Per-roll trend plots (vs. one-week-ahead slice) ---")
    plot_metric_trends(df, PLOTS_DIR, metric_cols=ONEWEEK_METRIC_COLS, prefix='trend_oneweek')

    print("\n--- Paired Wilcoxon comparisons (roll-by-roll) ---")
    pw = paired_wilcoxon(df)
    if len(pw):
        print(pw.to_string(index=False))
        pw.to_csv(RESULTS_DIR / 'paired_wilcoxon_comparisons.csv', index=False)
    else:
        print("  No comparisons available yet -- need at least 2 conditions with >=3 common rolls.")

    print(f"\n{'='*90}")
    print("✓ COMPARISON COMPLETE")
    print(f"{'='*90}")
    print(f"\nResults: {RESULTS_DIR}")
    print(f"Plots:   {PLOTS_DIR}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--condition', type=str, default=None,
        help="Only generate distribution-evolution plots for this condition "
             "(e.g. 'combined_l2sp'). Skips the aggregate summary/trend/Wilcoxon "
             "sections, which need the full results table. Useful for watching "
             "one pair while 30_train_temporal_rolling.py is still running.",
    )
    parser.add_argument(
        '--technique', type=str, default=None,
        help="Only generate distribution-evolution plots for this technique "
             "('plain','sf','pu','rk'). Same filtered-run behavior as --condition.",
    )
    args = parser.parse_args()
    main(condition_filter=args.condition, technique_filter=args.technique)
