"""
42: Compare Basket vs Single-Source Pretraining (Expansion 3)

Reads `results/basket_source/all_cells_results.csv` (produced by
41_finetune_from_basket.py) and produces:

  1. A summary table: overall_score (and each raw metric) per
     (condition, technique, data_amount) cell.
  2. Score-vs-data-amount plots (the headline plot): one line per condition,
     per technique -- shows whether basket_homogeneous/basket_mixed at 3-month
     data approaches single_source_aapl's 1-year quality. This is the actual
     answer to "does basket pretraining let META reach the same quality with
     less target data."
  3. A secondary analysis: Wasserstein distance between each condition's
     pooled SOURCE return distribution and META's own return distribution,
     related to that condition's resulting overall_score -- operationalizes
     the original report's untested "Key Assumption (Transferability):
     d(p_S, p_T) is small" as an actual measurement instead of an assertion.
     Only 3 data points (one per condition), so this is a reported
     observation, not a statistical test.
  4. Distribution and ACF comparison plots, one set per (technique,
     data_amount), overlaying all 3 conditions' synthetic returns against the
     real holdout -- using the SAME plot_distribution_comparison() /
     plot_distribution_multivariant_sidebyside() / plot_acf_multivariant_sidebyside()
     utilities every other compare script in this study already uses
     (02_finetune_baseline.py, 09_compare_sf.py, etc.), reusing each cell's
     already-saved synthetic_returns.npy / metrics.npz -- no regeneration.

Safe to run after only some cells have been trained -- skips whatever isn't
present yet.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.configs import tl_config as tl_cfg
from experiments.utils.visualization import (
    plot_distribution_comparison,
    plot_distribution_multivariant_sidebyside,
    plot_acf_multivariant_sidebyside,
)

RESULTS_DIR = Path('results/basket_source')
PLOTS_DIR = Path('plots/basket_source')
RAW_DIR = Path('data/raw/prices')
BASKET_DIR = RAW_DIR / 'basket'
META_HOLDOUT_PATH = RAW_DIR / 'META_holdout.csv'

METRIC_COLS = ['ks_statistic', 'wasserstein_distance', 'mean_error',
               'std_error', 'acf_mae', 'vol_acf_mae', 'overall_score']

CONDITION_LABELS = {
    # First word of each label must be distinct: plot_distribution_multivariant_sidebyside()
    # (experiments/utils/visualization.py) derives each panel's short title from
    # name.split()[0] -- labels sharing a first word (e.g. both starting "Basket:")
    # collide into the same panel title.
    'single_source_aapl': 'AAPL-only (single source)',
    'basket_homogeneous': 'Homogeneous basket (in-sector)',
    'basket_mixed':        'Mixed basket (+XOM)',
}

TECHNIQUE_LABELS = {
    'plain': 'Plain fine-tuning',
    'sf':    'Shallow-Freeze',
    'pu':    'Progressive Unfreezing',
    'rk':    'Reinit-Last-K',
}

# Basket composition, matching 40_pretrain_basket_source.py -- needed to
# recompute each condition's pooled source-return distribution for the
# Wasserstein secondary analysis.
BASKETS = {
    'single_source_aapl': ['AAPL'],
    'basket_homogeneous': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA'],
    'basket_mixed':        ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'XOM'],
}


def load_results() -> pd.DataFrame:
    csv_path = RESULTS_DIR / 'all_cells_results.csv'
    if not csv_path.exists():
        raise SystemExit(
            f"{csv_path} not found -- run experiments/41_finetune_from_basket.py first."
        )
    return pd.read_csv(csv_path)


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    summary = df.sort_values(['technique', 'data_amount', 'overall_score'])
    return summary[['condition', 'technique', 'data_amount'] + METRIC_COLS]


def plot_score_vs_data_amount(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    conditions_present = [c for c in CONDITION_LABELS if c in df['condition'].unique()]
    techniques_present = [t for t in TECHNIQUE_LABELS if t in df['technique'].unique()]
    colors = plt.cm.tab10(np.linspace(0, 1, len(conditions_present)))
    amount_order = {'3m': 0, '1y': 1}

    for technique in techniques_present:
        df_t = df[df['technique'] == technique]
        for metric in METRIC_COLS:
            fig, ax = plt.subplots(figsize=(7, 5))
            for color, condition in zip(colors, conditions_present):
                sub = df_t[df_t['condition'] == condition].copy()
                if sub.empty:
                    continue
                sub['order'] = sub['data_amount'].map(amount_order)
                sub = sub.sort_values('order')
                ax.plot(sub['data_amount'], sub[metric], 'o-', color=color,
                        label=CONDITION_LABELS[condition], linewidth=2, markersize=8)
            ax.set_xlabel('Target data amount')
            ax.set_ylabel(metric)
            ax.set_title(f'{metric} vs data amount [{TECHNIQUE_LABELS[technique]}] (lower = better)')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3, linestyle='--')
            fig.tight_layout()
            path = out_dir / f'vs_data_amount_{metric}_{technique}.png'
            fig.savefig(path, dpi=150)
            plt.close(fig)
            print(f"  Saved: {path}")


def load_pooled_source_returns(tickers: list) -> np.ndarray:
    all_returns = []
    for ticker in tickers:
        path = RAW_DIR / f'{ticker}_1y.csv' if ticker == 'AAPL' else BASKET_DIR / f'{ticker}_1y.csv'
        if not path.exists():
            print(f"  ⚠ {path} not found -- skipping {ticker} in pooled-distance calculation")
            continue
        prices = pd.read_csv(path, index_col=0)['price'].to_numpy()
        all_returns.append(np.diff(np.log(prices)))
    return np.concatenate(all_returns) if all_returns else np.array([])


def transferability_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """For each condition, compute Wasserstein distance between its pooled
    SOURCE return distribution and META's own 1-year return distribution,
    and relate it to that condition's mean overall_score across all its
    trained cells."""
    meta_path = RAW_DIR / 'META_1y.csv'
    if not meta_path.exists():
        print(f"  ⚠ {meta_path} not found -- skipping transferability analysis")
        return pd.DataFrame()
    meta_prices = pd.read_csv(meta_path, index_col=0)['price'].to_numpy()
    meta_returns = np.diff(np.log(meta_prices))

    rows = []
    for condition, tickers in BASKETS.items():
        if condition not in df['condition'].unique():
            continue
        source_returns = load_pooled_source_returns(tickers)
        if len(source_returns) == 0:
            continue
        distance = stats.wasserstein_distance(source_returns, meta_returns)
        mean_score = df[df['condition'] == condition]['overall_score'].mean()
        rows.append({
            'condition': condition,
            'tickers': ','.join(tickers),
            'wasserstein_to_meta': distance,
            'mean_overall_score': mean_score,
        })
    return pd.DataFrame(rows).sort_values('wasserstein_to_meta')


def plot_transferability(trans_df: pd.DataFrame, out_dir: Path) -> None:
    if trans_df.empty:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(trans_df['wasserstein_to_meta'], trans_df['mean_overall_score'], s=80, color='tab:blue')
    for _, row in trans_df.iterrows():
        ax.annotate(CONDITION_LABELS.get(row['condition'], row['condition']),
                     (row['wasserstein_to_meta'], row['mean_overall_score']),
                     textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax.set_xlabel('Wasserstein distance: pooled source vs META (smaller = more similar)')
    ax.set_ylabel('Mean overall_score across all trained cells (lower = better)')
    ax.set_title('Does source-target distributional similarity predict transfer quality?')
    ax.grid(True, alpha=0.3, linestyle='--')
    fig.tight_layout()
    path = out_dir / 'transferability_wasserstein_vs_score.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def load_holdout_returns() -> np.ndarray:
    prices = pd.read_csv(META_HOLDOUT_PATH, index_col=0)['price'].to_numpy()
    return np.diff(np.log(prices))


def plot_distribution_and_acf_comparisons(df: pd.DataFrame, out_dir: Path) -> None:
    """One set of plots per (technique, data_amount), overlaying all 3
    conditions' synthetic returns against the real holdout -- reusing the
    same visualization utilities every other compare script in this study
    already uses, and each cell's already-saved synthetic_returns.npy /
    metrics.npz (no regeneration, no re-evaluation)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    holdout_returns = load_holdout_returns()
    techniques_present = [t for t in TECHNIQUE_LABELS if t in df['technique'].unique()]

    for technique in techniques_present:
        for data_amount in sorted(df['data_amount'].unique()):
            cell_df = df[(df['technique'] == technique) & (df['data_amount'] == data_amount)]
            conditions_here = [c for c in CONDITION_LABELS if c in cell_df['condition'].unique()]
            if not conditions_here:
                continue

            syn_dict, acf_dict = {}, {}
            for condition in conditions_here:
                cell_dir = RESULTS_DIR / condition / technique / data_amount
                syn_path = cell_dir / 'synthetic_returns.npy'
                metrics_path = cell_dir / 'metrics.npz'
                if not syn_path.exists() or not metrics_path.exists():
                    continue
                label = CONDITION_LABELS[condition]
                syn_dict[label] = np.load(syn_path)
                metrics = np.load(metrics_path)
                if 'syn_acf' in metrics:
                    acf_dict[label] = metrics['syn_acf']

            if not syn_dict:
                continue

            suffix = f'{technique}_{data_amount}'
            plot_distribution_comparison(
                real_returns=holdout_returns, synthetic_dict=syn_dict,
                title=f"Distribution Comparison -- {TECHNIQUE_LABELS[technique]}, {data_amount}",
                bins=tl_cfg.TL_HISTOGRAM_BINS,
                save_path=str(out_dir / f'distribution_overlay_{suffix}.png'),
            )
            print(f"  Saved: {out_dir / f'distribution_overlay_{suffix}.png'}")

            plot_distribution_multivariant_sidebyside(
                real_returns=holdout_returns, synthetic_dict=syn_dict,
                title=f"Distribution Comparison (side-by-side) -- {TECHNIQUE_LABELS[technique]}, {data_amount}",
                bins=tl_cfg.TL_HISTOGRAM_BINS,
                save_path=str(out_dir / f'distribution_sidebyside_{suffix}.png'),
            )
            print(f"  Saved: {out_dir / f'distribution_sidebyside_{suffix}.png'}")

            if acf_dict:
                real_metrics_path = RESULTS_DIR / conditions_here[0] / technique / data_amount / 'metrics.npz'
                real_acf = np.load(real_metrics_path)['real_acf']
                plot_acf_multivariant_sidebyside(
                    real_acf=real_acf, synthetic_acf_dict=acf_dict, max_lag=tl_cfg.TL_ACF_LAGS,
                    title=f"ACF Comparison -- {TECHNIQUE_LABELS[technique]}, {data_amount}",
                    save_path=str(out_dir / f'acf_sidebyside_{suffix}.png'),
                )
                print(f"  Saved: {out_dir / f'acf_sidebyside_{suffix}.png'}")


def main():
    print("\n" + "="*90)
    print("42: COMPARE BASKET VS SINGLE-SOURCE PRETRAINING (Expansion 3)")
    print("="*90)

    df = load_results()
    print(f"\nLoaded {len(df)} rows across conditions: {sorted(df['condition'].unique().tolist())}")
    print(f"Techniques present: {sorted(df['technique'].unique().tolist())}")
    print(f"Data amounts present: {sorted(df['data_amount'].unique().tolist())}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = summary_table(df)
    print("\n--- Summary (all cells) ---")
    print(summary.to_string(index=False))
    summary.to_csv(RESULTS_DIR / 'summary_table.csv', index=False)

    print("\n--- Score-vs-data-amount plots ---")
    plot_score_vs_data_amount(df, PLOTS_DIR)

    print("\n--- Distribution and ACF comparison plots ---")
    plot_distribution_and_acf_comparisons(df, PLOTS_DIR)

    print("\n--- Transferability analysis (Wasserstein distance vs transfer quality) ---")
    trans_df = transferability_analysis(df)
    if not trans_df.empty:
        print(trans_df.to_string(index=False))
        trans_df.to_csv(RESULTS_DIR / 'transferability_analysis.csv', index=False)
        plot_transferability(trans_df, PLOTS_DIR)
    else:
        print("  Not enough data yet for transferability analysis.")

    print(f"\n{'='*90}")
    print("✓ COMPARISON COMPLETE")
    print(f"{'='*90}")
    print(f"\nResults: {RESULTS_DIR}")
    print(f"Plots:   {PLOTS_DIR}")


if __name__ == '__main__':
    main()
