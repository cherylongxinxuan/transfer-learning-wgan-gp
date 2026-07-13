"""
15: Progressive Unfreezing + ADA — Sweep, Ranking, and Best-Eval Save

Takes the best PU configuration (from 14_train_pu.py) and applies Gaussian
noise augmentation (ADA) during training.

Steps:
  1. Load best PU config (n_unfreeze_steps, learning_rate) from
     PU_RESULTS_DIR/best_pu/best_config.json
  2. Sweep 16 (ada_p, ada_noise) combinations
  3. Rank all configs by 6 evaluation metrics
  4. Save the best config's full evaluation to PU_RESULTS_DIR/best_pu_ada/
     so that 16_compare_pu.py can load pre-computed results.

Prerequisites:
- Run 14_train_pu.py first
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import pu_config as cfg
sys.modules['config'] = cfg

from experiments.configs import tl_config as tl_cfg
import os
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_FINETUNE_3M_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

import csv
import json
import numpy as np
import pandas as pd
from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.evaluation import StylizedFactsEvaluator
from experiments.utils.scoring import METRIC_TARGETS, compute_score
from experiments.configs.episodes import episode_banner

# Single-element by default so run_name/artifact paths are IDENTICAL to before
# (no seed suffix) and existing results stay valid.
SEEDS = [tl_cfg.TL_FINETUNE_3M_SEED]


def _seed_suffix(seed):
    return f"_seed{seed}" if len(SEEDS) > 1 else ""


# ─────────────────────────────────────────────
# Load best PU config at import time
# ─────────────────────────────────────────────

def _load_best_pu_config():
    config_path = os.path.join(tl_cfg.PU_RESULTS_DIR, 'best_pu', 'best_config.json')
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Best PU config not found: {config_path}\n"
            "Please run 14_train_pu.py first."
        )
    with open(config_path) as f:
        return json.load(f)


BEST_PU_CONFIG  = _load_best_pu_config()
N_UNFREEZE_STEPS = BEST_PU_CONFIG['n_unfreeze_steps']
LEARNING_RATE    = BEST_PU_CONFIG['learning_rate']

# (ada_p, ada_noise) grid — identical to SF ADA sweep
ADA_CONFIGS = [
    (0.0, 0.0),
    (0.2, 0.01), (0.2, 0.02), (0.2, 0.05),
    (0.5, 0.01), (0.5, 0.02), (0.5, 0.05),
    (0.8, 0.01), (0.8, 0.02), (0.8, 0.05),
    (0.2, 0.1),  (0.2, 0.2),
    (0.5, 0.1),  (0.5, 0.2),
    (0.8, 0.1),  (0.8, 0.2),
]

# ─────────────────────────────────────────────
# ADA sweep training
# ─────────────────────────────────────────────

def train_ada_config(trainer, run_name, ada_p, ada_noise):
    artifact_dir = os.path.join(tl_cfg.PU_ADA_RUNS_DIR, run_name)
    os.makedirs(artifact_dir, exist_ok=True)

    try:
        trainer.finetune_target_progressive_unfreezing(
            source_artifact_dir=os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME),
            source_run_name=tl_cfg.TL_SOURCE_RUN_NAME,
            target_data_path=tl_cfg.TARGET_3M_PATH,
            artifact_dir=artifact_dir,
            run_name=run_name,
            n_unfreeze_steps=N_UNFREEZE_STEPS,
            learning_rate=LEARNING_RATE,
            n_iterations=cfg.WGAN_N_ITERATIONS,
            use_ada=True,
            ada_p=ada_p,
            ada_noise=ada_noise,
        )
        return {'status': 'success', 'error': ''}
    except Exception as e:
        import traceback
        return {'status': 'failed', 'error': str(e)}


# ─────────────────────────────────────────────
# Ranking
# ─────────────────────────────────────────────

def evaluate_all_ada_runs(holdout_path):
    results  = []
    run_names = sorted(
        d for d in os.listdir(tl_cfg.PU_ADA_RUNS_DIR)
        if d.startswith('pu_') and os.path.isdir(os.path.join(tl_cfg.PU_ADA_RUNS_DIR, d))
    )

    for idx, run_name in enumerate(run_names, 1):
        print(f"[{idx}/{len(run_names)}] Evaluating {run_name}...", end=' ', flush=True)
        run_dir = os.path.join(tl_cfg.PU_ADA_RUNS_DIR, run_name)
        try:
            trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
            trainer.simulator = trainer.load_trained_model(run_dir, run_name)

            holdout_prices  = trainer.load_price_data(holdout_path)
            holdout_returns = np.diff(np.log(holdout_prices))
            train_prices    = trainer.load_price_data(
                tl_cfg.TARGET_3M_PATH
            )
            syn_returns = trainer.generate_samples(
                context_prices=train_prices, n_samples=tl_cfg.TL_N_EVAL_SAMPLES
            )

            evaluator = StylizedFactsEvaluator()
            metrics   = evaluator.evaluate_all(holdout_returns, syn_returns)

            # Parse from name: pu_steps_{n}_ada_p{p}_noise{noise}
            parts     = run_name.split('_')
            ada_p_val = ada_noise_val = None
            for part in parts:
                if part.startswith('adap'):
                    ada_p_val = float(part.replace('adap', ''))
                elif part.startswith('p') and len(part) > 1 and part[1:].replace('.', '', 1).isdigit():
                    ada_p_val = float(part[1:])
                elif part.startswith('noise'):
                    ada_noise_val = float(part.replace('noise', ''))
            seed = int(run_name.split('seed')[1]) if 'seed' in run_name else tl_cfg.TL_FINETUNE_3M_SEED

            results.append({
                'run_name':             run_name,
                'n_unfreeze_steps':     N_UNFREEZE_STEPS,
                'ada_p':                ada_p_val,
                'ada_noise':            ada_noise_val,
                'seed':                 seed,
                'ks_statistic':         metrics.get('ks_statistic', np.nan),
                'wasserstein_distance': metrics.get('wasserstein_distance', np.nan),
                'mean_error':           metrics.get('mean_error', np.nan),
                'std_error':            metrics.get('std_error', np.nan),
                'acf_mae':              metrics.get('acf_mae', np.nan),
                'vol_acf_mae':          metrics.get('vol_acf_mae', np.nan),
            })
            print("✓")
        except Exception as e:
            print(f"✗ {str(e)[:60]}")

    return results


# ─────────────────────────────────────────────
# Save best-eval results
# ─────────────────────────────────────────────

def save_best_eval(best_row: dict, holdout_path: str):
    """Save the best ADA config's full evaluation to PU_RESULTS_DIR/best_pu_ada/."""
    run_name = best_row['run_name']
    run_dir  = os.path.join(tl_cfg.PU_ADA_RUNS_DIR, run_name)
    out_dir  = os.path.join(tl_cfg.PU_RESULTS_DIR, 'best_pu_ada')
    os.makedirs(out_dir, exist_ok=True)

    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    trainer.simulator = trainer.load_trained_model(run_dir, run_name)

    holdout_prices  = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    train_prices    = trainer.load_price_data(tl_cfg.TARGET_3M_PATH)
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
        'model':            f"PU+ADA (steps={best_row['n_unfreeze_steps']}, p={best_row['ada_p']}, noise={best_row['ada_noise']})",
        'run_name':         run_name,
        'runs_dir':         tl_cfg.PU_ADA_RUNS_DIR,
        'n_unfreeze_steps': best_row['n_unfreeze_steps'],
        'ada_p':            best_row['ada_p'],
        'ada_noise':        best_row['ada_noise'],
        'seed':             best_row.get('seed'),
        'overall_score':    best_row['overall_score'],
    }
    with open(os.path.join(out_dir, 'best_config.json'), 'w') as f:
        json.dump(best_config, f, indent=2)

    print(f"✓ Best ADA eval saved to: {out_dir}")
    return out_dir


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    print("\n" + episode_banner())
    print("\n" + "="*90)
    print("PROGRESSIVE UNFREEZING + ADA: SWEEP + RANKING + BEST-EVAL SAVE")
    print("="*90)
    print(f"\nFixed PU hyperparams: n_unfreeze_steps={N_UNFREEZE_STEPS}, lr={LEARNING_RATE:.0e}")
    print(f"ADA sweep: {len(ADA_CONFIGS)} (ada_p, ada_noise) combinations\n")

    holdout_path = tl_cfg.TARGET_HOLDOUT_PATH
    os.makedirs(tl_cfg.PU_ADA_RUNS_DIR, exist_ok=True)

    # ── Step 1: ADA sweep training ───────────────────────────────────────────
    print("="*90)
    print("STEP 1: TRAINING ADA CONFIGURATIONS")
    print("="*90 + "\n")

    summary_path = os.path.join(tl_cfg.PU_ADA_RUNS_DIR, 'ada_sweep_summary.csv')
    fieldnames   = ['run_name', 'ada_p', 'ada_noise', 'seed', 'status', 'error']

    total_runs = len(ADA_CONFIGS) * len(SEEDS)
    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        i = 0
        for seed in SEEDS:
            trainer = TLTrainer(seed=seed)
            for ada_p, ada_noise in ADA_CONFIGS:
                i += 1
                run_name = f'pu_steps_{N_UNFREEZE_STEPS}_ada_p{ada_p:g}_noise{ada_noise:g}{_seed_suffix(seed)}'
                print(f"[{i}/{total_runs}] {run_name} (p={ada_p}, noise={ada_noise}, seed={seed})")
                res = train_ada_config(trainer, run_name, ada_p, ada_noise)
                writer.writerow({'run_name': run_name, 'ada_p': ada_p,
                                 'ada_noise': ada_noise, 'seed': seed, **res})
                f.flush()
                print(f"  {'✓' if res['status'] == 'success' else '✗'} {res['status']}\n")

    print(f"✓ Sweep summary saved to: {summary_path}\n")

    # ── Step 2: Ranking ──────────────────────────────────────────────────────
    print("="*90)
    print("STEP 2: EVALUATING AND RANKING ADA CONFIGURATIONS")
    print("="*90 + "\n")

    eval_results = evaluate_all_ada_runs(holdout_path)
    print(f"\n✓ Evaluated {len(eval_results)} configurations\n")

    for r in eval_results:
        r['overall_score'] = compute_score(r)

    display_cols = ['run_name', 'ada_p', 'ada_noise', 'seed',
                    'ks_statistic', 'wasserstein_distance', 'mean_error',
                    'std_error', 'acf_mae', 'vol_acf_mae', 'overall_score']
    results_df = pd.DataFrame([{k: r[k] for k in display_cols} for r in eval_results])
    results_df = results_df.sort_values('overall_score')

    experiment_dir = os.path.join(tl_cfg.PU_RESULTS_DIR, 'ada_noise_sweep_evaluation')
    os.makedirs(experiment_dir, exist_ok=True)

    rankings_csv = os.path.join(experiment_dir, 'pu_ada_rankings.csv')
    results_df.to_csv(rankings_csv, index=False)

    pd.set_option('display.max_rows', None)
    pd.set_option('display.width', 150)
    print(results_df.to_string(index=False))

    # ── Step 2b: seed-averaged ranking (selection basis when len(SEEDS) > 1) ──
    metric_cols = ['ks_statistic', 'wasserstein_distance', 'mean_error',
                   'std_error', 'acf_mae', 'vol_acf_mae', 'overall_score']
    agg_df = (
        results_df.groupby(['ada_p', 'ada_noise'])[metric_cols]
        .agg(['mean', 'std'])
    )
    agg_df.columns = ['_'.join(c) for c in agg_df.columns]
    agg_df = agg_df.reset_index().sort_values('overall_score_mean')
    agg_csv = os.path.join(experiment_dir, 'pu_ada_rankings_seed_averaged.csv')
    agg_df.to_csv(agg_csv, index=False)
    if len(SEEDS) > 1:
        print(f"\nSeed-averaged rankings (n_seeds={len(SEEDS)}):")
        print(agg_df.to_string(index=False))

    best_agg = agg_df.iloc[0]
    winning_group = results_df[
        (results_df['ada_p'] == best_agg['ada_p']) &
        (results_df['ada_noise'] == best_agg['ada_noise'])
    ]
    best_display = winning_group.iloc[
        (winning_group['overall_score'] - best_agg['overall_score_mean']).abs().argsort().iloc[0]
    ]
    print(f"\n{'='*90}")
    print("BEST ADA CONFIGURATION")
    print(f"{'='*90}")
    print(f"\nModel: PU+ADA (steps={N_UNFREEZE_STEPS}, p={best_display['ada_p']}, noise={best_display['ada_noise']:.2f})")
    print(f"Overall Score: {best_display['overall_score']:.4f}")
    print(f"  KS Statistic:     {best_display['ks_statistic']:.6f}")
    print(f"  Wasserstein Dist: {best_display['wasserstein_distance']:.6f}")

    best_info = {
        'model':            f"PU+ADA (steps={N_UNFREEZE_STEPS}, p={best_display['ada_p']}, noise={best_display['ada_noise']:.2f})",
        'n_unfreeze_steps': N_UNFREEZE_STEPS,
        'ada_p':            float(best_display['ada_p']),
        'ada_noise':        float(best_display['ada_noise']),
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
        },
    }
    best_json = os.path.join(experiment_dir, 'best_pu_ada_configuration.json')
    with open(best_json, 'w') as f:
        json.dump(best_info, f, indent=2)
    print(f"\n✓ Rankings saved to: {rankings_csv}")
    print(f"✓ Best ADA config saved to: {best_json}")

    # ── Step 3: Save best-eval results ───────────────────────────────────────
    print(f"\n{'='*90}")
    print("STEP 3: SAVING BEST ADA EVAL RESULTS")
    print(f"{'='*90}\n")

    best_full = next(r for r in eval_results if r['run_name'] == best_display['run_name'])
    save_best_eval(best_full, holdout_path)

    print(f"\n{'='*90}")
    print("✓ PU + ADA PIPELINE COMPLETE")
    print(f"{'='*90}")
    print("\nNext step: python experiments/16_compare_pu.py")
    print("="*90 + "\n")


if __name__ == '__main__':
    main()
