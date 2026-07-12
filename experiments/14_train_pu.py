"""
14: Progressive Unfreezing — Grid Search, Ranking, and Best-Eval Save

Steps:
  1. Grid search: train 15 PU configurations (5 unfreeze-step counts × 3 LRs)
  2. Rank all configs by 6 evaluation metrics
  3. Evaluate the best config on the holdout set and save results to
     PU_RESULTS_DIR/best_pu/ so that 16_compare_pu.py can load them
     without re-running inference.

Prerequisites:
- Run 01_pretrain_source.py and 02_finetune_baseline.py first
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import pu_config as cfg
sys.modules['config'] = cfg

from experiments.configs import tl_config as tl_cfg
import os

import json
import numpy as np
import pandas as pd
from itertools import product
from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.evaluation import StylizedFactsEvaluator
from experiments.utils.scoring import METRIC_TARGETS, compute_score


# ─────────────────────────────────────────────
# Seeds
# ─────────────────────────────────────────────
# Single-element by default so run_name/artifact paths are IDENTICAL to before
# (no seed suffix) and existing results stay valid. Pass multiple seeds to get
# seed-averaged rankings — needed once results are compared across episodes.
SEEDS = [tl_cfg.TL_FINETUNE_3M_SEED]


def _seed_suffix(seed):
    return f"_seed{seed}" if len(SEEDS) > 1 else ""


# ─────────────────────────────────────────────
# Grid search training
# ─────────────────────────────────────────────

def train_config(n_unfreeze_steps, learning_rate, source_artifact_dir, target_train_path,
                 config_idx, total_configs, seed=None):
    seed = seed if seed is not None else tl_cfg.TL_FINETUNE_3M_SEED
    config_name    = f"pu_steps_{n_unfreeze_steps}_lr_{learning_rate:.0e}{_seed_suffix(seed)}"
    run_artifact_dir = os.path.join(tl_cfg.PU_RUNS_DIR, config_name)
    os.makedirs(run_artifact_dir, exist_ok=True)

    print(f"\n[{config_idx}/{total_configs}] Training: {config_name}")
    print(f"  Unfreeze steps: {n_unfreeze_steps}, LR: {learning_rate:.0e}, seed: {seed}")

    try:
        trainer = TLTrainer(seed=seed)
        trainer.finetune_target_progressive_unfreezing(
            source_artifact_dir=source_artifact_dir,
            source_run_name=tl_cfg.TL_SOURCE_RUN_NAME,
            target_data_path=target_train_path,
            artifact_dir=run_artifact_dir,
            run_name=config_name,
            n_unfreeze_steps=n_unfreeze_steps,
            learning_rate=learning_rate,
            n_iterations=cfg.WGAN_N_ITERATIONS,
        )
        print(f"  ✓ Training complete")
        return {'config_name': config_name, 'n_unfreeze_steps': n_unfreeze_steps,
                'learning_rate': learning_rate, 'seed': seed, 'status': 'success'}
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return {'config_name': config_name, 'n_unfreeze_steps': n_unfreeze_steps,
                'learning_rate': learning_rate, 'seed': seed, 'status': f'failed: {e}'}


# ─────────────────────────────────────────────
# Ranking
# ─────────────────────────────────────────────

def evaluate_all_runs(holdout_path):
    results = []
    run_names = sorted(
        d for d in os.listdir(tl_cfg.PU_RUNS_DIR)
        if d.startswith('pu_steps_') and os.path.isdir(os.path.join(tl_cfg.PU_RUNS_DIR, d))
    )

    for idx, run_name in enumerate(run_names, 1):
        print(f"[{idx}/{len(run_names)}] Evaluating {run_name}...", end=' ', flush=True)
        run_dir = os.path.join(tl_cfg.PU_RUNS_DIR, run_name)
        try:
            trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
            trainer.simulator = trainer.load_trained_model(run_dir, run_name)

            holdout_prices  = trainer.load_price_data(holdout_path)
            holdout_returns = np.diff(np.log(holdout_prices))
            train_prices    = trainer.load_price_data(
                f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv'
            )
            syn_returns = trainer.generate_samples(
                context_prices=train_prices, n_samples=tl_cfg.TL_N_EVAL_SAMPLES
            )

            evaluator = StylizedFactsEvaluator()
            metrics   = evaluator.evaluate_all(holdout_returns, syn_returns)

            # Parse from name: pu_steps_{n}_lr_{lr}[_seed{s}]
            parts = run_name.split('_')
            n_unfreeze_steps = int(parts[parts.index('steps') + 1])
            learning_rate    = float(parts[parts.index('lr') + 1])
            seed = int(run_name.split('seed')[1]) if 'seed' in run_name else tl_cfg.TL_FINETUNE_3M_SEED

            results.append({
                'run_name':             run_name,
                'n_unfreeze_steps':     n_unfreeze_steps,
                'learning_rate':        learning_rate,
                'seed':                 seed,
                'ks_statistic':         metrics.get('ks_statistic', np.nan),
                'wasserstein_distance': metrics.get('wasserstein_distance', np.nan),
                'mean_error':           metrics.get('mean_error', np.nan),
                'std_error':            metrics.get('std_error', np.nan),
                'acf_mae':              metrics.get('acf_mae', np.nan),
                'vol_acf_mae':          metrics.get('vol_acf_mae', np.nan),
                '_syn_returns':         syn_returns,
            })
            print("✓")
        except Exception as e:
            print(f"✗ {e}")

    return results


# ─────────────────────────────────────────────
# Save best-eval results
# ─────────────────────────────────────────────

def save_best_eval(best_row: dict, holdout_path: str):
    """Save the best config's full evaluation to PU_RESULTS_DIR/best_pu/."""
    run_name = best_row['run_name']
    run_dir  = os.path.join(tl_cfg.PU_RUNS_DIR, run_name)
    out_dir  = os.path.join(tl_cfg.PU_RESULTS_DIR, 'best_pu')
    os.makedirs(out_dir, exist_ok=True)

    best_row.pop('_syn_returns', None)

    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    trainer.simulator = trainer.load_trained_model(run_dir, run_name)

    holdout_prices  = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    train_prices    = trainer.load_price_data(f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv')
    syn_returns     = trainer.generate_samples(
        context_prices=train_prices, n_samples=tl_cfg.TL_N_EVAL_SAMPLES
    )

    evaluator    = StylizedFactsEvaluator()
    full_metrics = evaluator.evaluate_all(holdout_returns, syn_returns)

    saveable = {
        k: v if isinstance(v, np.ndarray) else float(v)
        for k, v in full_metrics.items()
    }
    np.savez(os.path.join(out_dir, 'evaluation_metrics.npz'), **saveable)
    np.save(os.path.join(out_dir, 'synthetic_returns.npy'), syn_returns)

    best_config = {
        'run_name':         run_name,
        'runs_dir':         tl_cfg.PU_RUNS_DIR,
        'n_unfreeze_steps': best_row['n_unfreeze_steps'],
        'learning_rate':    best_row['learning_rate'],
        'seed':             best_row.get('seed'),
        'overall_score':    best_row['overall_score'],
    }
    with open(os.path.join(out_dir, 'best_config.json'), 'w') as f:
        json.dump(best_config, f, indent=2)

    print(f"✓ Best-eval results saved to: {out_dir}")
    return out_dir


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    print("\n" + "="*90)
    print("PROGRESSIVE UNFREEZING: GRID SEARCH + RANKING + BEST-EVAL SAVE")
    print("="*90 + "\n")

    source_artifact_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)
    target_train_path   = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv'
    holdout_path        = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'

    if not os.path.exists(source_artifact_dir):
        raise FileNotFoundError(f"Source artifacts not found: {source_artifact_dir}")
    if not os.path.exists(target_train_path):
        raise FileNotFoundError(f"Target data not found: {target_train_path}")

    os.makedirs(tl_cfg.PU_RUNS_DIR, exist_ok=True)

    # ── Step 1: Grid search ──────────────────────────────────────────────────
    unfreeze_steps_options = [1, 2, 3, 4, 5]
    learning_rates         = [1e-5, 5e-5, 1e-4]
    total_configs          = len(unfreeze_steps_options) * len(learning_rates)

    total_runs = total_configs * len(SEEDS)
    print(f"Grid search: {len(unfreeze_steps_options)} step options × {len(learning_rates)} LRs "
          f"× {len(SEEDS)} seed(s) = {total_runs} runs\n")
    print("="*90)
    print("STEP 1: TRAINING ALL CONFIGURATIONS")
    print("="*90)

    train_results = []
    i = 0
    for seed in SEEDS:
        for n_steps, lr in product(unfreeze_steps_options, learning_rates):
            i += 1
            train_results.append(
                train_config(n_steps, lr, source_artifact_dir, target_train_path, i, total_runs, seed=seed)
            )

    log_df   = pd.DataFrame(train_results)
    log_file = os.path.join(tl_cfg.PU_RUNS_DIR, 'training_log.csv')
    log_df.to_csv(log_file, index=False)

    successful = (log_df['status'] == 'success').sum()
    print(f"\n✓ {successful}/{total_runs} runs trained successfully. Log: {log_file}\n")

    # ── Step 2: Ranking ──────────────────────────────────────────────────────
    print("="*90)
    print("STEP 2: EVALUATING AND RANKING ALL CONFIGURATIONS")
    print("="*90 + "\n")

    eval_results = evaluate_all_runs(holdout_path)
    print(f"\n✓ Evaluated {len(eval_results)} configurations\n")

    for r in eval_results:
        r_display = {k: v for k, v in r.items() if k != '_syn_returns'}
        r['overall_score'] = compute_score(r_display)

    display_cols = ['run_name', 'n_unfreeze_steps', 'learning_rate', 'seed',
                    'ks_statistic', 'wasserstein_distance', 'mean_error',
                    'std_error', 'acf_mae', 'vol_acf_mae', 'overall_score']
    display_rows = [{k: r[k] for k in display_cols} for r in eval_results]
    results_df   = pd.DataFrame(display_rows).sort_values('overall_score')

    experiment_dir = os.path.join(tl_cfg.PU_RESULTS_DIR, 'grid_search_evaluation')
    os.makedirs(experiment_dir, exist_ok=True)

    rankings_csv = os.path.join(experiment_dir, 'pu_rankings.csv')
    results_df.to_csv(rankings_csv, index=False)
    print(results_df.to_string(index=False))

    # ── Step 2b: seed-averaged ranking (selection basis when len(SEEDS) > 1) ──
    metric_cols = ['ks_statistic', 'wasserstein_distance', 'mean_error',
                   'std_error', 'acf_mae', 'vol_acf_mae', 'overall_score']
    agg_df = (
        results_df.groupby(['n_unfreeze_steps', 'learning_rate'])[metric_cols]
        .agg(['mean', 'std'])
    )
    agg_df.columns = ['_'.join(c) for c in agg_df.columns]
    agg_df = agg_df.reset_index().sort_values('overall_score_mean')
    agg_csv = os.path.join(experiment_dir, 'pu_rankings_seed_averaged.csv')
    agg_df.to_csv(agg_csv, index=False)
    if len(SEEDS) > 1:
        print(f"\nSeed-averaged rankings (n_seeds={len(SEEDS)}):")
        print(agg_df.to_string(index=False))

    best_agg = agg_df.iloc[0]
    winning_group = results_df[
        (results_df['n_unfreeze_steps'] == best_agg['n_unfreeze_steps']) &
        (results_df['learning_rate'] == best_agg['learning_rate'])
    ]
    best_display = winning_group.iloc[
        (winning_group['overall_score'] - best_agg['overall_score_mean']).abs().argsort().iloc[0]
    ]
    print(f"\n{'='*90}")
    print("BEST CONFIGURATION")
    print(f"{'='*90}")
    print(f"\nModel: PU (steps={best_display['n_unfreeze_steps']}, lr={best_display['learning_rate']:.0e})")
    print(f"Overall Score: {best_display['overall_score']:.4f}")
    print(f"  KS Statistic:     {best_display['ks_statistic']:.6f}")
    print(f"  Wasserstein Dist: {best_display['wasserstein_distance']:.6f}")
    print(f"  ACF MAE:          {best_display['acf_mae']:.6f}")

    best_info = {
        'model':            f"PU (steps={best_display['n_unfreeze_steps']}, lr={best_display['learning_rate']:.0e})",
        'run_name':         best_display['run_name'],
        'n_unfreeze_steps': int(best_display['n_unfreeze_steps']),
        'learning_rate':    float(best_display['learning_rate']),
        'overall_score':    float(best_display['overall_score']),
        'n_seeds':          len(SEEDS),
        'overall_score_mean_across_seeds': float(best_agg['overall_score_mean']),
        'overall_score_std_across_seeds':  float(best_agg['overall_score_std']) if not np.isnan(best_agg['overall_score_std']) else 0.0,
        'metrics': {
            'ks':          float(best_display['ks_statistic']),
            'wasserstein': float(best_display['wasserstein_distance']),
            'mean_error':  float(best_display['mean_error']),
            'std_error':   float(best_display['std_error']),
            'acf_mae':     float(best_display['acf_mae']),
            'vol_acf_mae': float(best_display['vol_acf_mae']),
        }
    }
    best_json = os.path.join(experiment_dir, 'best_pu_configuration.json')
    with open(best_json, 'w') as f:
        json.dump(best_info, f, indent=2)
    print(f"\n✓ Rankings saved to: {rankings_csv}")
    print(f"✓ Best config saved to: {best_json}")

    # ── Step 3: Save best-eval results ───────────────────────────────────────
    print(f"\n{'='*90}")
    print("STEP 3: SAVING BEST-EVAL RESULTS")
    print(f"{'='*90}\n")

    best_full = next(r for r in eval_results if r['run_name'] == best_display['run_name'])
    save_best_eval(best_full, holdout_path)

    print(f"\n{'='*90}")
    print("✓ PROGRESSIVE UNFREEZING PIPELINE COMPLETE")
    print(f"{'='*90}")
    print("\nNext steps:")
    print("  python experiments/15_train_pu_ada.py  (ADA augmentation sweep)")
    print("  python experiments/16_compare_pu.py    (comparison plots)")
    print("="*90 + "\n")


if __name__ == '__main__':
    main()
