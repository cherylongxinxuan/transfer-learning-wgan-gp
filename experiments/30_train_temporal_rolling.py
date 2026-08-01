"""
30: Rolling-Window Temporal Transfer -- 5-Condition x 4-Technique Training (Expansion 2)

Implements the professor's rolling-window ensemble design (temporal transfer)
alongside three controls, so the effect of (a) rolling at all and (b) the
AAPL ensemble step specifically can each be isolated:

  1. meta_only_rolling    -- META-native model (pretrained on META's own 1y
                             data, never touches AAPL weights), then rolled
                             forward with META-only weekly bursts. Control:
                             does rolling help with ZERO spatial transfer?
  2. static_spatial_baseline -- the existing final_finetune_META_3m model
                             (or its SF/PU/RK equivalent), not retrained at
                             all, evaluated against every roll's holdout.
                             Today's method, no rolling.
  3. temporal_only_rolling -- starts with ONE spatial transfer from AAPL
                             (using the given technique), then rolled forward
                             with META-only weekly bursts (no further AAPL
                             involvement). Isolates "does rolling help" from
                             "does re-ensembling with AAPL help".
  4. combined_l2sp         -- the professor's design: each roll, AAPL's own
                             model is rolled forward too, and its weights
                             anchor META's continued training via an L2-SP
                             penalty (Li et al. 2018).
  5. combined_weight_avg   -- same rolling AAPL update as (4), but combined
                             via literal weight-space averaging ("model
                             soup", Wortsman et al. 2022) instead of L2-SP.

Every condition (except the no-training static baseline) is run once per
TECHNIQUE -- plain full fine-tuning (today's method) plus the study's three
actual transfer-learning strategies (Shallow-Freeze, Progressive Unfreezing,
Reinit-Last-K), each reusing that technique's best hyperparameters already
found by the existing grid searches (see TECHNIQUE_HPARAMS below). This is
"full per-technique coverage" -- the most expensive option, but the only one
that actually exercises SF/PU/RK inside the rolling backtest instead of just
plain fine-tuning.

SF and PU are safe to call on every roll (they load prior weights with no
reinitialisation and just reapply their freeze/phase pattern). RK is NOT --
every call unconditionally re-randomises its last-K Dense layers and rebuilds
a fresh critic, so it is only allowed to do that on roll 0 (mirroring how RK
is used everywhere else in the study: reinit once, at the transfer moment,
then keep training); rolls 1-7 call it again with `reinit=False`, which keeps
the same trainable mask (last-K Dense + all BatchNorm layers unfrozen) but
does NOT re-randomise the already-adapted head. See `roll_update()` below.

AAPL's own weekly self-update chain (used by conditions 4 & 5) stays plain
fine-tuning always, shared/computed once across all 4 technique variants --
SF/PU/RK freeze early layers on the premise that they encode transferable
structure carried over from a DIFFERENT source domain; that premise doesn't
apply to AAPL continuing to train on its own newest data.

Conditions 4 and 5 share the SAME rolling AAPL chain (computed once) since
the AAPL-side update doesn't depend on which combination method -- or which
META-side technique -- is being used.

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
- Run the SF/PU/RK grid searches (07/14/21_*.py) first -- this script reuses
  their best checkpoints for condition 2's per-technique static baselines.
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

import gc
import numpy as np
import pandas as pd
import tensorflow as tf
from src.environments import WGANSimulator
from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.evaluation import StylizedFactsEvaluator
from experiments.utils.scoring import compute_score, ONE_WEEK_METRIC_TARGETS


def _release_tf_memory() -> None:
    """Free the Keras backend session + force a GC pass. Without this, the
    ~300+ WGANSimulator instances this script constructs across a full run
    (2 per roll: one to train, one to evaluate) each leave behind a traced
    @tf.function/XLA-compiled graph that never gets reclaimed -- memory grows
    roughly linearly with "models built so far" until the OOM killer steps
    in (confirmed via /var/log/kern.log during a real full-scale run: the
    process reached ~30.6GB RSS on a 31GB machine before being killed, about
    150 models deep). Safe to call between rolls because nothing here holds
    a live reference to a previous roll's model object across the loop
    boundary -- every roll reloads its source weights fresh from a file path."""
    tf.keras.backend.clear_session()
    gc.collect()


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

# ─────────────────────────────────────────────
# Per-technique config
# ─────────────────────────────────────────────

TECHNIQUES = ['plain', 'sf', 'pu', 'rk']

# Best hyperparameters already found by the existing grid searches
# (results/final_{shallow_freeze,progressive_unfreezing,reinit_k}/
#  grid_search_evaluation/best_*configuration.json) -- reused as-is, no new
# tuning needed.
TECHNIQUE_HPARAMS = {
    'sf': dict(freeze_mode=13, learning_rate=1e-4),
    'pu': dict(n_unfreeze_steps=2, learning_rate=1e-4),
    'rk': dict(k=4, gen_lr=1e-5),
}

# Existing per-technique checkpoints reused directly for condition 2's
# static baseline (no training needed there).
STATIC_CHECKPOINTS = {
    'plain': (META_3M_DIR, META_3M_NAME),
    'sf': (os.path.join(tl_cfg.SF_RUNS_DIR, 'sf_freeze_13_lr_1e-04'), 'sf_freeze_13_lr_1e-04'),
    'pu': (os.path.join(tl_cfg.PU_RUNS_DIR, 'pu_steps_2_lr_1e-04'), 'pu_steps_2_lr_1e-04'),
    'rk': (os.path.join(tl_cfg.RK_RUNS_DIR, 'rk_k4_lr1_00e-05'), 'rk_k4_lr1_00e-05'),
}


def roll_path(ticker: str, k: int, eval_slice: bool = False) -> str:
    suffix = '_eval' if eval_slice else ''
    return str(ROLLING_DATA_DIR / f'{ticker}_roll{k}{suffix}.csv')


def condition_run_dir(condition: str, run_name: str) -> str:
    return os.path.join(str(RUNS_DIR / condition), run_name)


def roll_update(trainer: TLTrainer, technique: str, source_dir: str, source_name: str,
                 data_path: str, artifact_dir: str, run_name: str, n_iterations: int,
                 roll_index: int, anchor_g_weights=None, l2sp_lambda: float = 0.0) -> None:
    """Dispatch one roll's META-side update to the right TLTrainer method for
    `technique`, forwarding an optional L2-SP anchor (used by condition 4).

    `roll_index` matters only for 'rk': it reinitialises the last-K Dense
    layers on roll 0 only (the "transfer moment"), then continues training
    that same head without re-randomising it on every subsequent roll --
    see the module docstring and finetune_target_reinit_last_k()'s `reinit`
    parameter for why calling it naively every roll would be wrong.
    """
    if technique == 'plain':
        data = trainer.load_price_data(data_path)
        trainer.finetune_target(
            source_artifact_dir=source_dir, source_run_name=source_name,
            target_data=data, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=n_iterations,
            anchor_g_weights=anchor_g_weights, l2sp_lambda=l2sp_lambda,
        )
    elif technique == 'sf':
        trainer.finetune_target_shallow_freeze(
            source_artifact_dir=source_dir, source_run_name=source_name,
            target_data_path=data_path, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=n_iterations,
            anchor_g_weights=anchor_g_weights, l2sp_lambda=l2sp_lambda,
            **TECHNIQUE_HPARAMS['sf'],
        )
    elif technique == 'pu':
        trainer.finetune_target_progressive_unfreezing(
            source_artifact_dir=source_dir, source_run_name=source_name,
            target_data_path=data_path, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=n_iterations,
            anchor_g_weights=anchor_g_weights, l2sp_lambda=l2sp_lambda,
            **TECHNIQUE_HPARAMS['pu'],
        )
    elif technique == 'rk':
        data = trainer.load_price_data(data_path)
        trainer.finetune_target_reinit_last_k(
            source_artifact_dir=source_dir, source_run_name=source_name,
            target_data=data, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=n_iterations, reinit=(roll_index == 0),
            anchor_g_weights=anchor_g_weights, l2sp_lambda=l2sp_lambda,
            **TECHNIQUE_HPARAMS['rk'],
        )
    else:
        raise ValueError(f"Unknown technique: {technique}")


def write_pseudo_source_checkpoint(g_weights, c_weights, out_dir: str, out_name: str) -> tuple:
    """Save an in-memory (already weight-averaged) weight set as a normal
    on-disk checkpoint, so a TLTrainer finetune_target_* method (which all
    load their source from a file path) can use it as `source_dir/source_name`
    without any changes to their loading logic. Used by condition 5."""
    os.makedirs(out_dir, exist_ok=True)
    tmp_sim = WGANSimulator(rng=np.random.default_rng(SEED))
    tmp_sim.g_net.set_weights(g_weights)
    tmp_sim.c_net.set_weights(c_weights)
    tmp_sim.g_net.save_weights(os.path.join(out_dir, f'{out_name}_generator.weights.h5'))
    tmp_sim.c_net.save_weights(os.path.join(out_dir, f'{out_name}_critic.weights.h5'))
    return out_dir, out_name


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────

def score_oneweek(oneweek_real_returns: np.ndarray, syn_returns: np.ndarray) -> dict:
    """Strict one-week-ahead score: real returns are the actual week
    immediately following this roll's training window (not the distant fixed
    holdout) -- this is the "more realistic test" the rolling design is
    actually meant to enable. Only ~5 daily returns though, so restricted to
    the metrics that stay meaningful at that sample size: KS statistic,
    Wasserstein distance, mean error, std error. Deliberately calls
    distribution_metrics()/moment_metrics() directly rather than
    evaluate_all() -- the ACF-based metrics need 50+ lags of data and
    evaluate_all() would crash on a ~5-observation real sample the same way
    the original one-week-eval design did before it was replaced with the
    fixed holdout (see META_HOLDOUT_PATH's comment)."""
    evaluator = StylizedFactsEvaluator()
    metrics = evaluator.distribution_metrics(oneweek_real_returns, syn_returns)
    metrics.update(evaluator.moment_metrics(oneweek_real_returns, syn_returns))
    return {
        'oneweek_n_real_returns': len(oneweek_real_returns),
        'oneweek_ks_statistic': float(metrics.get('ks_statistic', np.nan)),
        'oneweek_wasserstein_distance': float(metrics.get('wasserstein_distance', np.nan)),
        'oneweek_mean_error': float(metrics.get('mean_error', np.nan)),
        'oneweek_std_error': float(metrics.get('std_error', np.nan)),
        'oneweek_overall_score': compute_score(metrics, metric_targets=ONE_WEEK_METRIC_TARGETS),
    }


def evaluate_roll(trainer: TLTrainer, k: int, condition: str, technique: str) -> dict:
    """Generate synthetic returns using roll k's own training window as
    context, then score them TWO ways:
      1. Against the FIXED existing META holdout (Oct-Dec 2022) -- full
         6-metric stylized-facts battery, statistically robust (~63 real
         returns), comparable to the rest of the study. See
         META_HOLDOUT_PATH's comment for why this isn't the one-week-ahead
         slice.
      2. Against roll k's own real one-week-ahead slice -- the genuine
         walk-forward test matching the professor's actual "more realistic
         test" rationale for the rolling design. See score_oneweek().
    Saves the raw metrics + synthetic returns, and returns a flat row with
    both sets of scores."""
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
    np.savez(out_dir / f'{technique}_roll{k}_metrics.npz', **saveable)
    np.save(out_dir / f'{technique}_roll{k}_synthetic_returns.npy', syn_returns)

    row = {'condition': condition, 'technique': technique, 'roll': k}
    for key in ('ks_statistic', 'wasserstein_distance', 'mean_error', 'std_error',
                'acf_mae', 'vol_acf_mae', 'overall_score'):
        row[key] = float(metrics.get(key, np.nan))

    oneweek_prices = trainer.load_price_data(roll_path('META', k, eval_slice=True))
    oneweek_returns = np.diff(np.log(oneweek_prices))
    row.update(score_oneweek(oneweek_returns, syn_returns))

    print(f"    [{condition}/{technique} roll {k}] overall_score={row['overall_score']:.4f}  "
          f"KS={row['ks_statistic']:.4f}  |  oneweek_score={row['oneweek_overall_score']:.4f} "
          f"(n={row['oneweek_n_real_returns']})")
    return row


# ─────────────────────────────────────────────
# Condition 1: META-only rolling (no spatial transfer at all)
# ─────────────────────────────────────────────

def pretrain_meta_native() -> tuple:
    """One-time META-native pretrain (15,000 iters), shared as the roll-0
    starting point across all 4 technique variants of condition 1 -- there is
    no transfer/freeze concept to apply before this point exists, so there is
    nothing technique-specific about the pretrain itself."""
    condition = 'meta_only_rolling'
    native_dir = condition_run_dir(condition, 'meta_native_pretrain')
    trainer = TLTrainer(seed=SEED)
    meta_1y_prices = trainer.load_price_data(META_1Y_PRICE_PATH)
    trainer.pretrain_source(
        source_data=meta_1y_prices, artifact_dir=native_dir, run_name='meta_native_pretrain',
        n_iterations=META_NATIVE_PRETRAIN_ITERS,
    )
    _release_tf_memory()
    return native_dir, 'meta_native_pretrain'


def run_condition_1_meta_only_rolling(technique: str, native_ckpt: tuple) -> list:
    condition = 'meta_only_rolling'
    print(f"\n{'='*90}\nCONDITION 1 [{technique}]: {condition} (no AAPL involvement, ever)\n{'='*90}")

    rows = []
    prior_dir, prior_name = native_ckpt
    for k in range(N_ROLLS):
        run_name = f'{technique}_roll{k}'
        artifact_dir = condition_run_dir(condition, run_name)
        trainer = TLTrainer(seed=SEED)
        roll_update(trainer, technique, prior_dir, prior_name, roll_path('META', k),
                    artifact_dir, run_name, BURST_ITERS, k)
        eval_trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
        eval_trainer.simulator = eval_trainer.load_trained_model(artifact_dir, run_name)
        rows.append(evaluate_roll(eval_trainer, k, condition, technique))
        prior_dir, prior_name = artifact_dir, run_name
        _release_tf_memory()
    return rows


# ─────────────────────────────────────────────
# Condition 2: static spatial baseline (no rolling)
# ─────────────────────────────────────────────

def run_condition_2_static_spatial(technique: str) -> list:
    condition = 'static_spatial_baseline'
    ckpt_dir, ckpt_name = STATIC_CHECKPOINTS[technique]
    print(f"\n{'='*90}\nCONDITION 2 [{technique}]: {condition} "
          f"(existing {ckpt_name} checkpoint, no rolling)\n{'='*90}")

    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    trainer.simulator = trainer.load_trained_model(ckpt_dir, ckpt_name)

    rows = [evaluate_roll(trainer, k, condition, technique) for k in range(N_ROLLS)]
    _release_tf_memory()
    return rows


# ─────────────────────────────────────────────
# Condition 3: temporal-only rolling (one-time spatial init)
# ─────────────────────────────────────────────

def run_condition_3_temporal_only_rolling(technique: str) -> list:
    condition = 'temporal_only_rolling'
    print(f"\n{'='*90}\nCONDITION 3 [{technique}]: {condition} "
          f"(one-time AAPL init, then META-only rolling)\n{'='*90}")

    rows = []
    if technique == 'plain':
        # Reuse the existing full-fine-tune 1-year checkpoint as-is (already
        # trained by 02_finetune_baseline.py) rather than repeating that cost.
        prior_dir, prior_name = META_1Y_DIR, META_1Y_NAME
    else:
        # No pre-existing SF/PU/RK checkpoint trained on the 1-year window
        # exists (the grid searches only ran at the 3-month data amount).
        # Roll 0's 13-week window is itself ~3 months, so this IS that
        # technique's normal transfer step, applied once, directly from the
        # AAPL source -- consistent with how each technique is used
        # everywhere else in the study (and with condition 2's checkpoints).
        prior_dir, prior_name = AAPL_SOURCE_DIR, AAPL_SOURCE_NAME
    for k in range(N_ROLLS):
        run_name = f'{technique}_roll{k}'
        artifact_dir = condition_run_dir(condition, run_name)
        trainer = TLTrainer(seed=SEED)
        roll_update(trainer, technique, prior_dir, prior_name, roll_path('META', k),
                    artifact_dir, run_name, BURST_ITERS, k)
        eval_trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
        eval_trainer.simulator = eval_trainer.load_trained_model(artifact_dir, run_name)
        rows.append(evaluate_roll(eval_trainer, k, condition, technique))
        prior_dir, prior_name = artifact_dir, run_name
        _release_tf_memory()
    return rows


# ─────────────────────────────────────────────
# Shared AAPL rolling chain (conditions 4 & 5, ALL techniques)
# ─────────────────────────────────────────────

def roll_aapl_forward() -> dict:
    """Always plain fine-tuning, computed ONCE and shared across all 4
    technique variants of conditions 4 & 5 -- see module docstring for why
    SF/PU/RK's freeze/reinit logic doesn't apply to a same-domain update."""
    print(f"\n{'='*90}\nROLLING AAPL SOURCE FORWARD (shared by conditions 4 & 5, all techniques)\n{'='*90}")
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
        _release_tf_memory()
    return checkpoints


# ─────────────────────────────────────────────
# Condition 4: combined ensemble, L2-SP anchor
# ─────────────────────────────────────────────

def run_condition_4_combined_l2sp(technique: str, aapl_checkpoints: dict) -> list:
    condition = 'combined_l2sp'
    print(f"\n{'='*90}\nCONDITION 4 [{technique}]: {condition}\n{'='*90}")

    rows = []
    if technique == 'plain':
        prior_meta_dir, prior_meta_name = META_1Y_DIR, META_1Y_NAME
    else:
        prior_meta_dir, prior_meta_name = AAPL_SOURCE_DIR, AAPL_SOURCE_NAME
    for k in range(N_ROLLS):
        run_name = f'{technique}_roll{k}'
        artifact_dir = condition_run_dir(condition, run_name)

        trainer = TLTrainer(seed=SEED)
        aapl_dir, aapl_name = aapl_checkpoints[k]
        anchor_weights = trainer.get_generator_trainable_snapshot(aapl_dir, aapl_name)

        roll_update(trainer, technique, prior_meta_dir, prior_meta_name, roll_path('META', k),
                    artifact_dir, run_name, BURST_ITERS, k,
                    anchor_g_weights=anchor_weights, l2sp_lambda=L2SP_LAMBDA)

        eval_trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
        eval_trainer.simulator = eval_trainer.load_trained_model(artifact_dir, run_name)
        rows.append(evaluate_roll(eval_trainer, k, condition, technique))
        prior_meta_dir, prior_meta_name = artifact_dir, run_name
        _release_tf_memory()
    return rows


# ─────────────────────────────────────────────
# Condition 5: combined ensemble, weight-space averaging
# ─────────────────────────────────────────────

def run_condition_5_combined_weight_avg(technique: str, aapl_checkpoints: dict) -> list:
    condition = 'combined_weight_avg'
    print(f"\n{'='*90}\nCONDITION 5 [{technique}]: {condition}\n{'='*90}")

    rows = []
    if technique == 'plain':
        prior_meta_dir, prior_meta_name = META_1Y_DIR, META_1Y_NAME
    else:
        prior_meta_dir, prior_meta_name = AAPL_SOURCE_DIR, AAPL_SOURCE_NAME
    for k in range(N_ROLLS):
        run_name = f'{technique}_roll{k}'
        artifact_dir = condition_run_dir(condition, run_name)

        trainer = TLTrainer(seed=SEED)
        aapl_dir, aapl_name = aapl_checkpoints[k]

        # Load both generators' full weight sets (get_weights(), including
        # non-trainable BatchNorm stats) and average them ("model soup").
        aapl_sim = WGANSimulator(rng=trainer.rng)
        aapl_sim.g_net.load_weights(os.path.join(aapl_dir, f'{aapl_name}_generator.weights.h5'))

        prior_sim = WGANSimulator(rng=trainer.rng)
        prior_sim.g_net.load_weights(os.path.join(prior_meta_dir, f'{prior_meta_name}_generator.weights.h5'))
        prior_sim.c_net.load_weights(os.path.join(prior_meta_dir, f'{prior_meta_name}_critic.weights.h5'))

        combined_g = trainer.combine_weights(
            aapl_sim.g_net.get_weights(), prior_sim.g_net.get_weights(), alpha=0.5
        )

        # The technique methods all load their source from a file path, so
        # persist the combined weights as a small intermediate checkpoint
        # before dispatching -- a thin adapter, no changes to the technique
        # methods themselves needed beyond what condition 4 already required.
        pseudo_dir, pseudo_name = write_pseudo_source_checkpoint(
            combined_g, prior_sim.c_net.get_weights(),
            condition_run_dir(condition, f'{technique}_roll{k}_pseudo_source'), 'pseudo_source',
        )

        roll_update(trainer, technique, pseudo_dir, pseudo_name, roll_path('META', k),
                    artifact_dir, run_name, BURST_ITERS, k)

        eval_trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
        eval_trainer.simulator = eval_trainer.load_trained_model(artifact_dir, run_name)
        rows.append(evaluate_roll(eval_trainer, k, condition, technique))
        prior_meta_dir, prior_meta_name = artifact_dir, run_name
        _release_tf_memory()
    return rows


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def save_results(rows: list) -> None:
    """Merge `rows` into the on-disk results CSV, keyed on (condition,
    technique) pairs (so reruns of the same pair overwrite it, and everything
    else is left alone) -- called after EVERY condition finishes, not just
    once at the very end of main(), so a crash partway through the full run
    doesn't lose already-completed conditions' aggregated results (only the
    per-roll .npz/.npy files used to survive a crash before; see the OOM
    postmortem in the module docstring / project plan)."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / 'all_conditions_per_roll_results.csv'
    if out_csv.exists():
        existing = pd.read_csv(out_csv)
        if 'technique' not in existing.columns:
            # Older single-technique results predate this column -- treat
            # them all as 'plain' rather than dropping them silently.
            existing['technique'] = 'plain'
        new_keys = set(map(tuple, df[['condition', 'technique']].drop_duplicates().values.tolist()))
        existing_keys = existing[['condition', 'technique']].apply(tuple, axis=1)
        existing = existing[~existing_keys.isin(new_keys)]
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(out_csv, index=False)
    print(f"  [saved] {out_csv} ({len(df)} total rows)")


def main(conditions=None, n_rolls=None, techniques=None):
    """conditions: optional list of ints (1-5) to run only a subset, e.g.
    for a pilot run of conditions [1, 2] before committing to the full set.
    n_rolls: optional override of N_ROLLS (e.g. 2 for a quick pilot) -- uses
    the first n_rolls of the already-downloaded 8 rolls, no new download
    needed.
    techniques: optional list of technique names ('plain','sf','pu','rk') to
    run only a subset, e.g. for a cheap pilot before committing to all 4."""
    global N_ROLLS
    if n_rolls is not None:
        N_ROLLS = n_rolls
    conditions = conditions or [1, 2, 3, 4, 5]
    techniques = techniques or TECHNIQUES
    print("\n" + "="*90)
    print("30: ROLLING-WINDOW TEMPORAL TRANSFER -- 5-CONDITION x 4-TECHNIQUE TRAINING")
    print(f"Conditions to run: {conditions}  |  Techniques: {techniques}  |  N_ROLLS={N_ROLLS}")
    print("="*90)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if 1 in conditions:
        native_ckpt = pretrain_meta_native()
        for technique in techniques:
            save_results(run_condition_1_meta_only_rolling(technique, native_ckpt))
    if 2 in conditions:
        for technique in techniques:
            save_results(run_condition_2_static_spatial(technique))
    if 3 in conditions:
        for technique in techniques:
            save_results(run_condition_3_temporal_only_rolling(technique))

    aapl_checkpoints = None
    if 4 in conditions or 5 in conditions:
        aapl_checkpoints = roll_aapl_forward()
    if 4 in conditions:
        for technique in techniques:
            save_results(run_condition_4_combined_l2sp(technique, aapl_checkpoints))
    if 5 in conditions:
        for technique in techniques:
            save_results(run_condition_5_combined_weight_avg(technique, aapl_checkpoints))

    print(f"\n{'='*90}")
    print("✓ ROLLING-WINDOW TRAINING COMPLETE")
    print(f"{'='*90}")
    print(f"\nResults: {RESULTS_DIR / 'all_conditions_per_roll_results.csv'}")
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
    parser.add_argument(
        '--techniques', type=str, default=None,
        help="Comma-separated technique names to run ('plain','sf','pu','rk'), "
             "e.g. 'plain,sf' for a pilot. Omit to run all 4.",
    )
    args = parser.parse_args()
    conditions_arg = [int(c) for c in args.conditions.split(',')] if args.conditions else None
    techniques_arg = [t.strip() for t in args.techniques.split(',')] if args.techniques else None
    main(conditions=conditions_arg, n_rolls=args.rolls, techniques=techniques_arg)
