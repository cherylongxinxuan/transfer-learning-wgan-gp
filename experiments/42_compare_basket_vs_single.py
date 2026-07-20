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

RESULTS_DIR = Path('results/basket_source')
PLOTS_DIR = Path('plots/basket_source')
RAW_DIR = Path('data/raw/prices')
BASKET_DIR = RAW_DIR / 'basket'

METRIC_COLS = ['ks_statistic', 'wasserstein_distance', 'mean_error',
               'std_error', 'acf_mae', 'vol_acf_mae', 'overall_score']

CONDITION_LABELS = {
    'single_source_aapl': 'Single-source (AAPL only)',
    'basket_homogeneous': 'Basket: in-sector tech',
    'basket_mixed':        'Basket: + out-of-sector (XOM)',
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
