"""
32: Backfill One-Week-Ahead Evaluation (Expansion 2)

`30_train_temporal_rolling.py` originally only scored each roll against a
fixed distant holdout. That undercuts the professor's actual rationale for
the rolling design ("more realistic test") -- see score_oneweek() in
30_train_temporal_rolling.py for the fix: score each roll against its own
real one-week-ahead slice too, restricted to the 4 metrics that stay
meaningful at ~5 observations (KS statistic, Wasserstein distance, mean
error, std error).

Rolls trained BEFORE that fix landed already have everything needed to add
this retroactively, with NO retraining and NO regenerating synthetic
samples: `evaluate_roll()` already saved each roll's synthetic returns to
`results/temporal_transfer/{condition}/{technique}_roll{k}_synthetic_returns.npy`.
This script just re-scores those saved arrays against the real one-week-ahead
slice and fills in the new columns on the existing results CSV.

Usage:
    python experiments/32_backfill_oneweek_eval.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))
from importlib import import_module
_rolling = import_module('30_train_temporal_rolling')
score_oneweek = _rolling.score_oneweek
roll_path = _rolling.roll_path

RESULTS_DIR = Path('results/temporal_transfer')
CSV_PATH = RESULTS_DIR / 'all_conditions_per_roll_results.csv'

ONEWEEK_COLS = ['oneweek_n_real_returns', 'oneweek_ks_statistic',
                'oneweek_wasserstein_distance', 'oneweek_mean_error',
                'oneweek_std_error', 'oneweek_overall_score']


def load_oneweek_returns(k: int) -> np.ndarray:
    prices = pd.read_csv(roll_path('META', k, eval_slice=True), index_col=0)['price'].to_numpy()
    return np.diff(np.log(prices))


def main():
    print("\n" + "="*90)
    print("32: BACKFILL ONE-WEEK-AHEAD EVALUATION")
    print("="*90)

    if not CSV_PATH.exists():
        raise SystemExit(f"{CSV_PATH} not found -- run 30_train_temporal_rolling.py first.")
    df = pd.read_csv(CSV_PATH)

    missing = df[ONEWEEK_COLS[-1]].isna() if ONEWEEK_COLS[-1] in df.columns else pd.Series(True, index=df.index)
    to_backfill = df[missing]
    print(f"\n{len(to_backfill)} / {len(df)} rows missing one-week scores.")

    oneweek_returns_cache = {}
    n_filled, n_skipped = 0, 0
    for idx, row in to_backfill.iterrows():
        condition, technique, k = row['condition'], row['technique'], int(row['roll'])
        syn_path = RESULTS_DIR / condition / f'{technique}_roll{k}_synthetic_returns.npy'
        if not syn_path.exists():
            print(f"  [skip] {condition}/{technique} roll {k}: {syn_path} not found.")
            n_skipped += 1
            continue

        syn_returns = np.load(syn_path)
        if k not in oneweek_returns_cache:
            oneweek_returns_cache[k] = load_oneweek_returns(k)
        oneweek_returns = oneweek_returns_cache[k]

        scores = score_oneweek(oneweek_returns, syn_returns)
        for col, val in scores.items():
            df.loc[idx, col] = val
        n_filled += 1
        print(f"  [{condition}/{technique} roll {k}] oneweek_score={scores['oneweek_overall_score']:.4f} "
              f"(n={scores['oneweek_n_real_returns']})")

    df.to_csv(CSV_PATH, index=False)
    print(f"\n{'='*90}")
    print(f"✓ BACKFILL COMPLETE -- filled {n_filled}, skipped {n_skipped} (no saved synthetic returns)")
    print(f"{'='*90}")
    print(f"\nResults: {CSV_PATH}")


if __name__ == '__main__':
    main()
