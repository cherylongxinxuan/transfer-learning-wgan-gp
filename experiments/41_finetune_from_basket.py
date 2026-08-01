"""
41: Finetune From Basket vs Single-Source (Expansion 3: multi-stock pretrained source)

Runs the finetuning grid: 3 conditions x 4 techniques x 2 data amounts = 24
cells, reusing existing checkpoints wherever they genuinely already exist and
training only what's new.

Conditions:
  single_source_aapl  -- today's existing AAPL-only source (reused checkpoint)
  basket_homogeneous  -- AAPL,MSFT,GOOGL,AMZN,NVDA pooled source (new)
  basket_mixed        -- AAPL,MSFT,GOOGL,AMZN,XOM  pooled source (new)

Techniques: plain, SF, PU, RK -- reusing each technique's best hyperparameters
already found by the original grid searches (same fixed-recipe approach used
throughout Expansion 2), not a fresh grid search per basket.

Data amounts: 1y, 3m -- the only two with real, previously-tuned configs
(finetune_1y_config.py / finetune_3m_config.py); 9m/6m were considered and
dropped since the data exists but no tuned config has ever existed for them.

Reuse map for single_source_aapl (the only condition with pre-existing
checkpoints -- basket_homogeneous/basket_mixed are entirely new, all 16 cells):
  plain/3m, sf/3m, pu/3m, rk/3m  -- reused unchanged from the original study.
  plain/1y                       -- RE-RUN fresh, not reused. The existing
                                     checkpoint was trained with
                                     finetune_3m_config's learning rate by
                                     mistake: 02_finetune_baseline.py sets
                                     sys.modules['config'] once (to the 3m
                                     config) before TLTrainer is ever
                                     imported, and finetune_target() has no
                                     learning_rate parameter -- it reads
                                     WGAN_GENERATOR_LR/WGAN_CRITIC_LR from
                                     tl_trainer.py's module-level `cfg`,
                                     which stays bound to whatever was active
                                     at that first import for the rest of the
                                     process. So the "1y" finetune silently
                                     used the 3m config's (lower) LR instead
                                     of its own tuned value. Pre-existing bug,
                                     not introduced here -- reusing it as-is
                                     would bias this comparison, so it's
                                     re-run correctly instead (see
                                     _finetune_plain() below for the fix).
  sf/1y, pu/1y, rk/1y             -- RE-RUN fresh: no 1-year SF/PU/RK
                                     checkpoint has ever existed anywhere in
                                     this codebase (the original grid
                                     searches only ever ran at 3-month data).

Prerequisites:
- Run 00_prepare_data.py, 00_prepare_data.py --basket, and
  40_pretrain_basket_source.py first.
"""

import sys
import os
import gc
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import tl_config as tl_cfg
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_FINETUNE_3M_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

from experiments.configs import finetune_1y_config as cfg_1y
from experiments.configs import finetune_3m_config as cfg_3m
sys.modules['config'] = cfg_3m  # architecture params (WINDOW_SIZE/HORIZON) -- identical either way

import numpy as np
import pandas as pd
import tensorflow as tf
from experiments.utils import tl_trainer as tl_trainer_module
from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.evaluation import StylizedFactsEvaluator
from experiments.utils.scoring import compute_score

RESULTS_DIR = Path('results/basket_source')
RUNS_DIR = Path('runs/basket_source_finetune')
BASKET_PRETRAIN_DIR = Path('runs/basket_source')

AAPL_SOURCE_DIR = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)
AAPL_SOURCE_NAME = tl_cfg.TL_SOURCE_RUN_NAME
META_HOLDOUT_PATH = 'data/raw/prices/META_holdout.csv'

CONDITIONS = {
    'single_source_aapl': (AAPL_SOURCE_DIR, AAPL_SOURCE_NAME),
    'basket_homogeneous': (str(BASKET_PRETRAIN_DIR / 'basket_homogeneous'), 'basket_homogeneous'),
    'basket_mixed':        (str(BASKET_PRETRAIN_DIR / 'basket_mixed'), 'basket_mixed'),
}

DATA_AMOUNTS = {
    '1y': dict(cfg=cfg_1y, seed=tl_cfg.TL_FINETUNE_1Y_SEED, path='data/raw/prices/META_1y.csv'),
    '3m': dict(cfg=cfg_3m, seed=tl_cfg.TL_FINETUNE_3M_SEED, path='data/raw/prices/META_3m.csv'),
}

TECHNIQUES = ['plain', 'sf', 'pu', 'rk']
TECHNIQUE_HPARAMS = {
    'sf': dict(freeze_mode=13, learning_rate=1e-4),
    'pu': dict(n_unfreeze_steps=2, learning_rate=1e-4),
    'rk': dict(k=4, gen_lr=1e-5),
}

# Existing checkpoints reusable for single_source_aapl only -- see module
# docstring for why 1y is absent for every technique. Each run's weight
# files live in a subdirectory named after the run itself
# (BASE_DIR/run_name/run_name_generator.weights.h5), so the stored
# artifact_dir must include that subdirectory, not just the pipeline's base
# runs dir.
EXISTING_CHECKPOINTS = {
    ('single_source_aapl', 'plain', '3m'): (os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_FINETUNE_3M_RUN_NAME), tl_cfg.TL_FINETUNE_3M_RUN_NAME),
    ('single_source_aapl', 'sf', '3m'):    (os.path.join(tl_cfg.SF_RUNS_DIR, 'sf_freeze_13_lr_1e-04'), 'sf_freeze_13_lr_1e-04'),
    ('single_source_aapl', 'pu', '3m'):    (os.path.join(tl_cfg.PU_RUNS_DIR, 'pu_steps_2_lr_1e-04'), 'pu_steps_2_lr_1e-04'),
    ('single_source_aapl', 'rk', '3m'):    (os.path.join(tl_cfg.RK_RUNS_DIR, 'rk_k4_lr1_00e-05'), 'rk_k4_lr1_00e-05'),
}


def _release_tf_memory() -> None:
    tf.keras.backend.clear_session()
    gc.collect()


def _finetune_plain(trainer, source_dir, source_name, target_data, artifact_dir, run_name,
                     n_iterations, gen_lr, crit_lr) -> None:
    """finetune_target() has no learning_rate parameter -- see module
    docstring for why this must mutate tl_trainer's module-level `cfg`
    object directly to get the correct data-amount's tuned LR within one
    process (mirrors the same temporarily-override-then-restore pattern
    finetune_target() already uses internally for WGAN_N_ITERATIONS)."""
    original_gen_lr = tl_trainer_module.cfg.WGAN_GENERATOR_LR
    original_crit_lr = tl_trainer_module.cfg.WGAN_CRITIC_LR
    tl_trainer_module.cfg.WGAN_GENERATOR_LR = gen_lr
    tl_trainer_module.cfg.WGAN_CRITIC_LR = crit_lr
    try:
        trainer.finetune_target(
            source_artifact_dir=source_dir, source_run_name=source_name,
            target_data=target_data, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=n_iterations,
        )
    finally:
        tl_trainer_module.cfg.WGAN_GENERATOR_LR = original_gen_lr
        tl_trainer_module.cfg.WGAN_CRITIC_LR = original_crit_lr


def run_finetune(trainer, technique, source_dir, source_name, target_data_path, artifact_dir,
                  run_name, n_iterations, gen_lr, crit_lr) -> None:
    if technique == 'plain':
        target_data = trainer.load_price_data(target_data_path)
        _finetune_plain(trainer, source_dir, source_name, target_data, artifact_dir, run_name,
                         n_iterations, gen_lr, crit_lr)
    elif technique == 'sf':
        trainer.finetune_target_shallow_freeze(
            source_artifact_dir=source_dir, source_run_name=source_name,
            target_data_path=target_data_path, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=n_iterations, **TECHNIQUE_HPARAMS['sf'],
        )
    elif technique == 'pu':
        trainer.finetune_target_progressive_unfreezing(
            source_artifact_dir=source_dir, source_run_name=source_name,
            target_data_path=target_data_path, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=n_iterations, **TECHNIQUE_HPARAMS['pu'],
        )
    elif technique == 'rk':
        target_data = trainer.load_price_data(target_data_path)
        trainer.finetune_target_reinit_last_k(
            source_artifact_dir=source_dir, source_run_name=source_name,
            target_data=target_data, artifact_dir=artifact_dir, run_name=run_name,
            n_iterations=n_iterations, **TECHNIQUE_HPARAMS['rk'],
        )
    else:
        raise ValueError(f"Unknown technique: {technique}")


def evaluate(trainer: TLTrainer, condition: str, technique: str, data_amount: str,
             target_data_path: str) -> dict:
    holdout_prices = trainer.load_price_data(META_HOLDOUT_PATH)
    holdout_returns = np.diff(np.log(holdout_prices))
    context_prices = trainer.load_price_data(target_data_path)
    syn_returns = trainer.generate_samples(
        context_prices=context_prices, n_samples=tl_cfg.TL_N_EVAL_SAMPLES
    )

    evaluator = StylizedFactsEvaluator()
    metrics = evaluator.evaluate_all(holdout_returns, syn_returns)
    metrics['overall_score'] = compute_score(metrics)

    out_dir = RESULTS_DIR / condition / technique / data_amount
    out_dir.mkdir(parents=True, exist_ok=True)
    saveable = {k: v for k, v in metrics.items() if isinstance(v, np.ndarray)}
    np.savez(out_dir / 'metrics.npz', **saveable)
    np.save(out_dir / 'synthetic_returns.npy', syn_returns)

    row = {'condition': condition, 'technique': technique, 'data_amount': data_amount}
    for key in ('ks_statistic', 'wasserstein_distance', 'mean_error', 'std_error',
                'acf_mae', 'vol_acf_mae', 'overall_score'):
        row[key] = float(metrics.get(key, np.nan))
    print(f"    [{condition}/{technique}/{data_amount}] overall_score={row['overall_score']:.4f}  "
          f"KS={row['ks_statistic']:.4f}")
    return row


def run_cell(condition: str, technique: str, data_amount: str) -> dict:
    source_dir, source_name = CONDITIONS[condition]
    amt = DATA_AMOUNTS[data_amount]
    target_data_path = amt['path']
    n_iterations = amt['cfg'].WGAN_N_ITERATIONS
    gen_lr = amt['cfg'].WGAN_GENERATOR_LR
    crit_lr = amt['cfg'].WGAN_CRITIC_LR

    key = (condition, technique, data_amount)
    if key in EXISTING_CHECKPOINTS:
        artifact_dir, run_name = EXISTING_CHECKPOINTS[key]
        print(f"  [{condition}/{technique}/{data_amount}] reusing existing checkpoint: "
              f"{artifact_dir}/{run_name}")
    else:
        run_name = f'{condition}_{technique}_{data_amount}'
        artifact_dir = str(RUNS_DIR / run_name)
        os.makedirs(artifact_dir, exist_ok=True)
        trainer = TLTrainer(seed=amt['seed'])
        run_finetune(trainer, technique, source_dir, source_name, target_data_path, artifact_dir,
                     run_name, n_iterations, gen_lr, crit_lr)
        _release_tf_memory()

    eval_trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    eval_trainer.simulator = eval_trainer.load_trained_model(artifact_dir, run_name)
    row = evaluate(eval_trainer, condition, technique, data_amount, target_data_path)
    _release_tf_memory()
    return row


def save_results(rows: list) -> None:
    """Merge into the on-disk results CSV, keyed on (condition, technique,
    data_amount) -- saved after EVERY cell, not once at the end, so a crash
    partway through doesn't lose already-completed cells (lesson learned
    the hard way in Expansion 2, applied proactively here)."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / 'all_cells_results.csv'
    if out_csv.exists():
        existing = pd.read_csv(out_csv)
        key_cols = ['condition', 'technique', 'data_amount']
        new_keys = set(map(tuple, df[key_cols].drop_duplicates().values.tolist()))
        existing_keys = existing[key_cols].apply(tuple, axis=1)
        existing = existing[~existing_keys.isin(new_keys)]
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(out_csv, index=False)
    print(f"  [saved] {out_csv} ({len(df)} total rows)")


def main(conditions=None, techniques=None, data_amounts=None):
    conditions = conditions or list(CONDITIONS.keys())
    techniques = techniques or TECHNIQUES
    data_amounts = data_amounts or list(DATA_AMOUNTS.keys())
    print("\n" + "="*90)
    print("41: FINETUNE FROM BASKET VS SINGLE-SOURCE (Expansion 3)")
    print(f"Conditions: {conditions}  |  Techniques: {techniques}  |  Data amounts: {data_amounts}")
    print("="*90)

    for condition in conditions:
        for technique in techniques:
            for data_amount in data_amounts:
                row = run_cell(condition, technique, data_amount)
                save_results([row])

    print(f"\n{'='*90}")
    print("✓ FINETUNE GRID COMPLETE")
    print(f"{'='*90}")
    print(f"\nResults: {RESULTS_DIR / 'all_cells_results.csv'}")
    print("\nNext step: python experiments/42_compare_basket_vs_single.py")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--conditions', type=str, default=None,
        help="Comma-separated condition names, e.g. 'single_source_aapl,basket_homogeneous'. "
             "Omit to run all 3.",
    )
    parser.add_argument(
        '--techniques', type=str, default=None,
        help="Comma-separated technique names ('plain','sf','pu','rk'). Omit to run all 4.",
    )
    parser.add_argument(
        '--data-amounts', type=str, default=None,
        help="Comma-separated data amounts ('1y','3m'). Omit to run both.",
    )
    args = parser.parse_args()
    conditions_arg = args.conditions.split(',') if args.conditions else None
    techniques_arg = args.techniques.split(',') if args.techniques else None
    data_amounts_arg = args.data_amounts.split(',') if args.data_amounts else None
    main(conditions=conditions_arg, techniques=techniques_arg, data_amounts=data_amounts_arg)
