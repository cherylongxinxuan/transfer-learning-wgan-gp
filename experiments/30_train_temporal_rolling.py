"""
30: Rolling-Window Temporal Transfer — 5-Condition Training (Expansion 2)

Implements the professor's rolling-window ensemble design (temporal transfer)
alongside three controls, so the effect of (a) rolling at all and (b) the
AAPL ensemble step specifically can each be isolated:

  1. meta_only_rolling    -- META-native model (pretrained on META's own 1y
                             data, never touches AAPL weights), then rolled
                             forward with META-only weekly bursts. Control:
                             does rolling help with ZERO spatial transfer?
  2. static_spatial_baseline -- the existing final_finetune_META_3m model,
                             not retrained at all, evaluated against every
                             roll's holdout. Today's method, no rolling.
  3. temporal_only_rolling -- starts from the existing final_finetune_META_1y
                             model (spatial transfer ONCE, as init), then
                             rolled forward with META-only weekly bursts (no
                             further AAPL involvement). Isolates "does
                             rolling help" from "does re-ensembling with AAPL
                             help".
  4. combined_l2sp         -- the professor's design: each roll, AAPL's own
                             model is rolled forward too, and its weights
                             anchor META's continued training via an L2-SP
                             penalty (Li et al. 2018).
  5. combined_weight_avg   -- same rolling AAPL update as (4), but combined
                             via literal weight-space averaging ("model
                             soup", Wortsman et al. 2022) instead of L2-SP.

Conditions 4 and 5 share the SAME rolling AAPL chain (computed once) since
the AAPL-side update doesn't depend on which combination method is used for
META -- avoids duplicating that training.

Each roll is evaluated against the SAME fixed existing META holdout (Oct-Dec
2022, ~63 daily returns -- the same one used throughout the rest of the
study), using that roll's own training window as generation context (same
convention as the rest of the study). NOT the one-week-ahead "_eval" slice
`00_prepare_data.py --rolling` also downloads -- with only ~4 returns, that's
far too short for ACF (needs >50 lags) or any other stylized-facts metric to
be statistically meaningful; see META_HOLDOUT_PATH's comment below.

Prerequisites:
- Run `python experiments/00_prepare_data.py --rolling` first.
- Run 01/02_*.py first (this script reuses the existing AAPL/META baseline
  checkpoints as starting points -- see SOURCE_* constants below).
"""

import sys
import os
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import tl_config as tl_cfg
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_FINETUNE_3M_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

from experiments.configs import finetune_3m_config as cfg
sys.modules['config'] = cfg

import numpy as np
import pandas as pd
from src.environments import WGANSimulator
from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.evaluation import StylizedFactsEvaluator
from experiments.utils.scoring import compute_score


# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

WINDOW_WEEKS = 13
STEP_WEEKS = 1
N_ROLLS = 8
BURST_ITERS = 300                    # short retraining burst per roll (not a full retrain)
META_NATIVE_PRETRAIN_ITERS = 15000   # one-time only, condition 1's from-scratch baseline
L2SP_LAMBDA = 0.01
SEED = tl_cfg.TL_FINETUNE_3M_SEED

ROLLING_DATA_DIR = Path('data/raw/prices/temporal_transfer')
RUNS_DIR = Path('runs/temporal_transfer')
RESULTS_DIR = Path('results/temporal_transfer')

# Existing baseline checkpoints reused as starting points (already trained by
# 01_pretrain_source.py / 02_finetune_baseline.py -- not retrained here).
AAPL_SOURCE_DIR = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)
AAPL_SOURCE_NAME = tl_cfg.TL_SOURCE_RUN_NAME
META_1Y_DIR = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_FINETUNE_1Y_RUN_NAME)
META_1Y_NAME = tl_cfg.TL_FINETUNE_1Y_RUN_NAME
META_3M_DIR = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_FINETUNE_3M_RUN_NAME)
META_3M_NAME = tl_cfg.TL_FINETUNE_3M_RUN_NAME
META_1Y_PRICE_PATH = 'data/raw/prices/META_1y.csv'
# Fixed evaluation target for every roll/condition (Oct-Dec 2022, ~63 daily
# returns -- the same holdout used throughout the rest of the study). NOT the
# per-roll one-week-ahead "_eval" slice: with only ~4 returns, a 1-week slice
# is far too short for ACF (needs >50 lags) or any of the other stylized-facts
# metrics to be statistically meaningful -- confirmed by a crash during
# pilot-testing this script (ValueError: shape mismatch in autocorrelation_metrics,
# since acf() silently truncates nlags when there isn't enough data). Reusing
# the existing 3-month holdout instead means every roll's numbers are directly
# comparable to the original study's own headline metrics, and still captures
# the "walk-forward" idea: as training data creeps closer to Sep 30 2022, does
# performance on the SAME real future (Oct-Dec 2022) improve?
META_HOLDOUT_PATH = 'data/raw/prices/META_holdout.csv'


def roll_path(ticker: str, k: int, eval_slice: bool = False) -> str:
    suffix = '_eval' if eval_slice else ''
    return str(ROLLING_DATA_DIR / f'{ticker}_roll{k}{suffix}.csv')


def condition_run_dir(condition: str, run_name: str) -> str:
    return os.path.join(str(RUNS_DIR / condition), run_name)


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────

def evaluate_roll(trainer: TLTrainer, k: int, condition: str) -> dict:
    """Generate synthetic returns using roll k's own training window as
    context, score against the FIXED existing META holdout (Oct-Dec 2022 --
    see META_HOLDOUT_PATH's comment for why not the one-week-ahead slice),
    save the raw metrics + synthetic returns, and return a flat metrics row."""
    holdout_prices = trainer.load_price_data(META_HOLDOUT_PATH)
    holdout_returns = np.diff(np.log(holdout_prices))
    context_prices = trainer.load_price_data(roll_path('META', k))
    syn_returns = trainer.generate_samples(
        context_prices=context_prices, n_samples=tl_cfg.TL_N_EVAL_SAMPLES
    )

    evaluator = StylizedFactsEvaluator()
    metrics = evaluator.evaluate_all(holdout_returns, syn_returns)
    metrics['overall_score'] = compute_score(metrics)

    out_dir = RESULTS_DIR / condition
    out_dir.mkdir(parents=True, exist_ok=True)
    saveable = {k2: v for k2, v in metrics.items() if isinstance(v, np.ndarray)}
    np.savez(out_dir / f'roll{k}_metrics.npz', **saveable)
    np.save(out_dir / f'roll{k}_synthetic_returns.npy', syn_returns)

    row = {'condition': condition, 'roll': k}
    for key in ('ks_statistic', 'wasserstein_distance', 'mean_error', 'std_error',
                'acf_mae', 'vol_acf_mae', 'overall_score'):
        row[key] = float(metrics.get(key, np.nan))
    print(f"    [{condition} roll {k}] overall_score={row['overall_score']:.4f}  "
          f"KS={row['ks_statistic']:.4f}")
    return row


# ─────────────────────────────────────────────
# Condition 1: META-only rolling (no spatial transfer at all)
# ─────────────────────────────────────────────

def run_condition_1_meta_only_rolling() -> list:
    condition = 'meta_only_rolling'
    print(f"\n{'='*90}\nCONDITION 1: {condition} (no AAPL involvement, ever)\n{'='*90}")

    native_dir = condition_run_dir(condition, 'meta_native_pretrain')
    trainer = TLTrainer(seed=SEED)
    meta_1y_prices = trainer.load_price_data(META_1Y_PRICE_PATH)
    trainer.pretrain_source(
        source_data=meta_1y_prices, artifact_dir=native_dir, run_name='meta_native_pretrain',
        n_iterations=META_NATIVE_PRETRAIN_ITERS,
    )

    rows = []
    prior_dir, prior_name = native_dir, 'meta_native_pretrain'
    for k in range(N_ROLLS):
        run_name = f'roll{k}'
        artifact_dir = condition_run_dir(condition, run_name)
        trainer = TLTrainer(seed=SEED)
        roll_data = trainer.load_price_data(roll_path('META', k))
        trainer.finetune_target(
            source_artifact_dir=prior_dir, source_run_name=prior_name,
            target_data=roll_data, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=BURST_ITERS,
        )
        eval_trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
        eval_trainer.simulator = eval_trainer.load_trained_model(artifact_dir, run_name)
        rows.append(evaluate_roll(eval_trainer, k, condition))
        prior_dir, prior_name = artifact_dir, run_name
    return rows


# ─────────────────────────────────────────────
# Condition 2: static spatial baseline (no rolling)
# ─────────────────────────────────────────────

def run_condition_2_static_spatial() -> list:
    condition = 'static_spatial_baseline'
    print(f"\n{'='*90}\nCONDITION 2: {condition} (existing 3m baseline, no rolling)\n{'='*90}")

    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    trainer.simulator = trainer.load_trained_model(META_3M_DIR, META_3M_NAME)

    return [evaluate_roll(trainer, k, condition) for k in range(N_ROLLS)]


# ─────────────────────────────────────────────
# Condition 3: temporal-only rolling (one-time spatial init)
# ─────────────────────────────────────────────

def run_condition_3_temporal_only_rolling() -> list:
    condition = 'temporal_only_rolling'
    print(f"\n{'='*90}\nCONDITION 3: {condition} (one-time AAPL init, then META-only rolling)\n{'='*90}")

    rows = []
    prior_dir, prior_name = META_1Y_DIR, META_1Y_NAME
    for k in range(N_ROLLS):
        run_name = f'roll{k}'
        artifact_dir = condition_run_dir(condition, run_name)
        trainer = TLTrainer(seed=SEED)
        roll_data = trainer.load_price_data(roll_path('META', k))
        trainer.finetune_target(
            source_artifact_dir=prior_dir, source_run_name=prior_name,
            target_data=roll_data, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=BURST_ITERS,
        )
        eval_trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
        eval_trainer.simulator = eval_trainer.load_trained_model(artifact_dir, run_name)
        rows.append(evaluate_roll(eval_trainer, k, condition))
        prior_dir, prior_name = artifact_dir, run_name
    return rows


# ─────────────────────────────────────────────
# Shared AAPL rolling chain (conditions 4 & 5)
# ─────────────────────────────────────────────

def roll_aapl_forward() -> dict:
    print(f"\n{'='*90}\nROLLING AAPL SOURCE FORWARD (shared by conditions 4 & 5)\n{'='*90}")
    checkpoints = {}
    prior_dir, prior_name = AAPL_SOURCE_DIR, AAPL_SOURCE_NAME
    for k in range(N_ROLLS):
        run_name = f'aapl_roll{k}'
        artifact_dir = condition_run_dir('aapl_rolling', run_name)
        trainer = TLTrainer(seed=SEED)
        roll_data = trainer.load_price_data(roll_path('AAPL', k))
        trainer.finetune_target(
            source_artifact_dir=prior_dir, source_run_name=prior_name,
            target_data=roll_data, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=BURST_ITERS,
        )
        checkpoints[k] = (artifact_dir, run_name)
        prior_dir, prior_name = artifact_dir, run_name
        print(f"    [aapl_rolling roll {k}] -> {artifact_dir}")
    return checkpoints


# ─────────────────────────────────────────────
# Condition 4: combined ensemble, L2-SP anchor
# ─────────────────────────────────────────────

def run_condition_4_combined_l2sp(aapl_checkpoints: dict) -> list:
    condition = 'combined_l2sp'
    print(f"\n{'='*90}\nCONDITION 4: {condition}\n{'='*90}")

    rows = []
    prior_meta_dir, prior_meta_name = META_1Y_DIR, META_1Y_NAME
    for k in range(N_ROLLS):
        run_name = f'roll{k}'
        artifact_dir = condition_run_dir(condition, run_name)

        trainer = TLTrainer(seed=SEED)
        aapl_dir, aapl_name = aapl_checkpoints[k]
        anchor_weights = trainer.get_generator_trainable_snapshot(aapl_dir, aapl_name)

        # finetune_target() doesn't expose anchor params, so build the
        # simulator manually here: load prior META weights, train with the
        # L2-SP penalty active toward this roll's AAPL snapshot.
        simulator = WGANSimulator(
            rng=trainer.rng, artifact_dir=artifact_dir, run_name=run_name,
            anchor_g_weights=anchor_weights, l2sp_lambda=L2SP_LAMBDA,
        )
        simulator.g_net.load_weights(os.path.join(prior_meta_dir, f'{prior_meta_name}_generator.weights.h5'))
        simulator.c_net.load_weights(os.path.join(prior_meta_dir, f'{prior_meta_name}_critic.weights.h5'))
        trainer.simulator = simulator

        roll_data = trainer.load_price_data(roll_path('META', k))
        original_iters = cfg.WGAN_N_ITERATIONS
        cfg.WGAN_N_ITERATIONS = BURST_ITERS
        simulator.train(roll_data)
        cfg.WGAN_N_ITERATIONS = original_iters

        eval_trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
        eval_trainer.simulator = eval_trainer.load_trained_model(artifact_dir, run_name)
        rows.append(evaluate_roll(eval_trainer, k, condition))
        prior_meta_dir, prior_meta_name = artifact_dir, run_name
    return rows


# ─────────────────────────────────────────────
# Condition 5: combined ensemble, weight-space averaging
# ─────────────────────────────────────────────

def run_condition_5_combined_weight_avg(aapl_checkpoints: dict) -> list:
    condition = 'combined_weight_avg'
    print(f"\n{'='*90}\nCONDITION 5: {condition}\n{'='*90}")

    rows = []
    prior_meta_dir, prior_meta_name = META_1Y_DIR, META_1Y_NAME
    for k in range(N_ROLLS):
        run_name = f'roll{k}'
        artifact_dir = condition_run_dir(condition, run_name)

        trainer = TLTrainer(seed=SEED)
        aapl_dir, aapl_name = aapl_checkpoints[k]

        # Load both generators' full weight sets (get_weights(), including
        # non-trainable BatchNorm stats) and average them ("model soup").
        aapl_sim = WGANSimulator(rng=trainer.rng)
        aapl_sim.g_net.load_weights(os.path.join(aapl_dir, f'{aapl_name}_generator.weights.h5'))

        simulator = WGANSimulator(rng=trainer.rng, artifact_dir=artifact_dir, run_name=run_name)
        simulator.g_net.load_weights(os.path.join(prior_meta_dir, f'{prior_meta_name}_generator.weights.h5'))
        simulator.c_net.load_weights(os.path.join(prior_meta_dir, f'{prior_meta_name}_critic.weights.h5'))

        combined = trainer.combine_weights(
            aapl_sim.g_net.get_weights(), simulator.g_net.get_weights(), alpha=0.5
        )
        simulator.g_net.set_weights(combined)
        trainer.simulator = simulator

        roll_data = trainer.load_price_data(roll_path('META', k))
        original_iters = cfg.WGAN_N_ITERATIONS
        cfg.WGAN_N_ITERATIONS = BURST_ITERS
        simulator.train(roll_data)
        cfg.WGAN_N_ITERATIONS = original_iters

        eval_trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
        eval_trainer.simulator = eval_trainer.load_trained_model(artifact_dir, run_name)
        rows.append(evaluate_roll(eval_trainer, k, condition))
        prior_meta_dir, prior_meta_name = artifact_dir, run_name
    return rows


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main(conditions=None, n_rolls=None):
    """conditions: optional list of ints (1-5) to run only a subset, e.g.
    for a pilot run of conditions [1, 2] before committing to the full set.
    n_rolls: optional override of N_ROLLS (e.g. 2 for a quick pilot) -- uses
    the first n_rolls of the already-downloaded 8 rolls, no new download
    needed."""
    global N_ROLLS
    if n_rolls is not None:
        N_ROLLS = n_rolls
    conditions = conditions or [1, 2, 3, 4, 5]
    print("\n" + "="*90)
    print("30: ROLLING-WINDOW TEMPORAL TRANSFER -- 5-CONDITION TRAINING")
    print(f"Conditions to run: {conditions}  |  N_ROLLS={N_ROLLS}")
    print("="*90)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []

    if 1 in conditions:
        all_rows += run_condition_1_meta_only_rolling()
    if 2 in conditions:
        all_rows += run_condition_2_static_spatial()
    if 3 in conditions:
        all_rows += run_condition_3_temporal_only_rolling()

    aapl_checkpoints = None
    if 4 in conditions or 5 in conditions:
        aapl_checkpoints = roll_aapl_forward()
    if 4 in conditions:
        all_rows += run_condition_4_combined_l2sp(aapl_checkpoints)
    if 5 in conditions:
        all_rows += run_condition_5_combined_weight_avg(aapl_checkpoints)

    df = pd.DataFrame(all_rows)
    out_csv = RESULTS_DIR / 'all_conditions_per_roll_results.csv'
    if out_csv.exists():
        # Merge with any previously-run conditions (e.g. a pilot run) rather
        # than clobbering them, so partial/incremental runs accumulate.
        existing = pd.read_csv(out_csv)
        existing = existing[~existing['condition'].isin(df['condition'].unique())]
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(out_csv, index=False)

    print(f"\n{'='*90}")
    print("✓ ROLLING-WINDOW TRAINING COMPLETE")
    print(f"{'='*90}")
    print(f"\nResults: {out_csv}")
    print("\nNext step: python experiments/31_compare_temporal_rolling.py")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--conditions', type=str, default=None,
        help="Comma-separated condition numbers to run (1-5), e.g. '1,2' for a pilot. "
             "Omit to run all 5.",
    )
    parser.add_argument(
        '--rolls', type=int, default=None,
        help="Override the number of rolls (e.g. 2 for a quick pilot). "
             "Uses the first N of the already-downloaded 8 rolls. Omit for all 8.",
    )
    args = parser.parse_args()
    conditions_arg = [int(c) for c in args.conditions.split(',')] if args.conditions else None
    main(conditions=conditions_arg, n_rolls=args.rolls)
