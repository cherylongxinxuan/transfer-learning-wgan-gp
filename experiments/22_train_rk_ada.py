"""
22: Reinit-Last-K + ADA — Sweep, Ranking, and Best-Eval Save

Takes the best RK configuration (from 21_train_rk.py) and applies Gaussian
noise augmentation (ADA) during training.

Steps:
  1. Load best RK config (k) from RK_RESULTS_DIR/best_rk/best_config.json
  2. Sweep 18 (ada_p, ada_noise) combinations (6 × 3 grid)
  3. Rank all configs by 6 evaluation metrics
  4. Save the best config's full evaluation to RK_RESULTS_DIR/best_rk_ada/
     so that 23_compare_rk.py can load pre-computed results.

Prerequisites:
- Run 21_train_rk.py first
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import rk_config as cfg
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
# Load best RK config at import time
# ─────────────────────────────────────────────

def _load_best_rk_config():
    config_path = os.path.join(tl_cfg.RK_RESULTS_DIR, 'best_rk', 'best_config.json')
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Best RK config not found: {config_path}\n"
            "Please run 21_train_rk.py first."
        )
    with open(config_path) as f:
        return json.load(f)


BEST_RK_CONFIG = _load_best_rk_config()
BEST_K         = BEST_RK_CONFIG['k']
BEST_RUN_NAME  = BEST_RK_CONFIG['run_name']

# Reconstruct LR from run name: rk_k{k}_lr{lr_formatted}
# e.g. rk_k2_lr1_00e-05 → lr=1e-5
def _parse_lr_from_run_name(run_name):
    # run_name format: rk_k{k}_lr{formatted_lr}, with "." replaced by "_"
    # e.g. rk_k2_lr1_00e-05 → lr part is "1_00e-05" → "1.00e-05" → 1e-5
    parts   = run_name.split('_lr')
    lr_raw  = parts[-1]                        # e.g. "1_00e-05"
    # find 'e' to split mantissa and exponent
    e_idx   = lr_raw.index('e')
    mantissa = lr_raw[:e_idx].replace('_', '.')  # "1_00" → "1.00"
    exponent = lr_raw[e_idx:]                    # "e-05"
    return float(mantissa + exponent)


BEST_LR = _parse_lr_from_run_name(BEST_RUN_NAME)

# ADA grid (6 × 3 = 18 configs) — matches original RK branch
ADA_P_VALUES     = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
ADA_NOISE_VALUES = [0.01, 0.05, 0.1]

def _ada_run_name(k, lr, ada_p, ada_noise, seed=None):
    base = (
        f"rk_k{k}_lr{lr:.2e}_ada_p{ada_p}_noise{ada_noise}"
        .replace("+", "").replace(".", "_")
    )
    if len(SEEDS) > 1:
        seed = seed if seed is not None else tl_cfg.TL_FINETUNE_3M_SEED
        base = f"{base}_seed{seed}"
    return base


# ─────────────────────────────────────────────
# ADA sweep training
# ─────────────────────────────────────────────

def train_ada_config(trainer, run_name, target_data, ada_p, ada_noise):
    artifact_dir = os.path.join(tl_cfg.RK_ADA_RUNS_DIR, run_name)
    os.makedirs(artifact_dir, exist_ok=True)

    source_artifact_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_FINETUNE_1Y_RUN_NAME)

    try:
        trainer.finetune_target_reinit_last_k(
            source_artifact_dir=source_artifact_dir,
            source_run_name=tl_cfg.TL_FINETUNE_1Y_RUN_NAME,
            target_data=target_data,
            artifact_dir=artifact_dir,
            run_name=run_name,
            n_iterations=cfg.WGAN_N_ITERATIONS,
            gen_lr=BEST_LR,
            crit_lr=cfg.WGAN_CRITIC_LR,
            k=BEST_K,
            use_ada=True,
            ada_p=ada_p,
            ada_noise=ada_noise,
        )
        return {'status': 'success', 'error': ''}
    except Exception as e:
        return {'status': 'failed', 'error': str(e)}


# ─────────────────────────────────────────────
# Ranking
# ─────────────────────────────────────────────

def evaluate_all_ada_runs(holdout_path):
    results   = []
    run_names = sorted(
        d for d in os.listdir(tl_cfg.RK_ADA_RUNS_DIR)
        if d.startswith('rk_') and os.path.isdir(os.path.join(tl_cfg.RK_ADA_RUNS_DIR, d))
    )

    for idx, run_name in enumerate(run_names, 1):
        print(f"[{idx}/{len(run_names)}] Evaluating {run_name}...", end=' ', flush=True)
        run_dir = os.path.join(tl_cfg.RK_ADA_RUNS_DIR, run_name)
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

            # Parse ada_p and ada_noise from run name
            # Format: rk_k{k}_lr{lr}_ada_p{p}_noise{noise}[_seed{s}] (dots → underscores)
            import re
            ada_p_match    = re.search(r'ada_p([\d_]+)_noise', run_name)
            ada_noise_match = re.search(r'_noise([\d_]+?)(?:_seed\d+)?$', run_name)
            ada_p_val    = float(ada_p_match.group(1).replace('_', '.'))  if ada_p_match    else np.nan
            ada_noise_val = float(ada_noise_match.group(1).replace('_', '.')) if ada_noise_match else np.nan
            seed = int(run_name.split('seed')[1]) if 'seed' in run_name else tl_cfg.TL_FINETUNE_3M_SEED

            results.append({
                'run_name':             run_name,
                'k':                    BEST_K,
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
    """Save the best ADA config's full evaluation to RK_RESULTS_DIR/best_rk_ada/."""
    run_name = best_row['run_name']
    run_dir  = os.path.join(tl_cfg.RK_ADA_RUNS_DIR, run_name)
    out_dir  = os.path.join(tl_cfg.RK_RESULTS_DIR, 'best_rk_ada')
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
        'model':         f"RK+ADA (K={best_row['k']}, p={best_row['ada_p']}, noise={best_row['ada_noise']})",
        'run_name':      run_name,
        'runs_dir':      tl_cfg.RK_ADA_RUNS_DIR,
        'k':             best_row['k'],
        'ada_p':         best_row['ada_p'],
        'ada_noise':     best_row['ada_noise'],
        'seed':          best_row.get('seed'),
        'overall_score': best_row['overall_score'],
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
    print("REINIT-LAST-K + ADA: SWEEP + RANKING + BEST-EVAL SAVE")
    print("="*90)
    print(f"\nFixed RK hyperparams: K={BEST_K}, lr={BEST_LR:.0e}")
    print(f"ADA sweep: {len(ADA_P_VALUES) * len(ADA_NOISE_VALUES)} (ada_p, ada_noise) combinations\n")

    holdout_path = tl_cfg.TARGET_HOLDOUT_PATH
    os.makedirs(tl_cfg.RK_ADA_RUNS_DIR, exist_ok=True)

    # Pre-load target prices
    trainer_tmp = TLTrainer(seed=tl_cfg.TL_FINETUNE_3M_SEED)
    target_data = trainer_tmp.load_price_data(tl_cfg.TARGET_3M_PATH)

    # ── Step 1: ADA sweep training ───────────────────────────────────────────
    print("="*90)
    print("STEP 1: TRAINING ADA CONFIGURATIONS")
    print("="*90 + "\n")

    summary_path = os.path.join(tl_cfg.RK_ADA_RUNS_DIR, 'ada_sweep_summary.csv')
    fieldnames   = ['run_name', 'ada_p', 'ada_noise', 'seed', 'status', 'error']

    total = len(ADA_P_VALUES) * len(ADA_NOISE_VALUES) * len(SEEDS)

    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        i = 0
        for seed in SEEDS:
            trainer = TLTrainer(seed=seed)
            for ada_p in ADA_P_VALUES:
                for ada_noise in ADA_NOISE_VALUES:
                    i += 1
                    run_name = _ada_run_name(BEST_K, BEST_LR, ada_p, ada_noise, seed=seed)
                    print(f"[{i}/{total}] {run_name} (p={ada_p}, noise={ada_noise}, seed={seed})")
                    res = train_ada_config(trainer, run_name, target_data, ada_p, ada_noise)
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

    display_cols = ['run_name', 'k', 'ada_p', 'ada_noise', 'seed',
                    'ks_statistic', 'wasserstein_distance', 'mean_error',
                    'std_error', 'acf_mae', 'vol_acf_mae', 'overall_score']
    results_df = pd.DataFrame([{k: r[k] for k in display_cols} for r in eval_results])
    results_df = results_df.sort_values('overall_score')

    experiment_dir = os.path.join(tl_cfg.RK_RESULTS_DIR, 'ada_sweep_evaluation')
    os.makedirs(experiment_dir, exist_ok=True)

    rankings_csv = os.path.join(experiment_dir, 'rk_ada_rankings.csv')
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
    agg_csv = os.path.join(experiment_dir, 'rk_ada_rankings_seed_averaged.csv')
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
    print(f"\nModel: RK+ADA (K={BEST_K}, p={best_display['ada_p']}, noise={best_display['ada_noise']:.2f})")
    print(f"Overall Score: {best_display['overall_score']:.4f}")
    print(f"  KS Statistic:     {best_display['ks_statistic']:.6f}")
    print(f"  Wasserstein Dist: {best_display['wasserstein_distance']:.6f}")

    best_json = os.path.join(experiment_dir, 'best_rk_ada_configuration.json')
    with open(best_json, 'w') as f:
        json.dump({
            'model':         f"RK+ADA (K={BEST_K}, p={best_display['ada_p']}, noise={best_display['ada_noise']:.2f})",
            'k':             BEST_K,
            'ada_p':         float(best_display['ada_p']),
            'ada_noise':     float(best_display['ada_noise']),
            'overall_score': float(best_display['overall_score']),
            'n_seeds':       len(SEEDS),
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
        }, f, indent=2)
    print(f"\n✓ Rankings saved to: {rankings_csv}")
    print(f"✓ Best ADA config saved to: {best_json}")

    # ── Step 3: Save best-eval results ───────────────────────────────────────
    print(f"\n{'='*90}")
    print("STEP 3: SAVING BEST ADA EVAL RESULTS")
    print(f"{'='*90}\n")

    best_full = next(r for r in eval_results if r['run_name'] == best_display['run_name'])
    save_best_eval(best_full, holdout_path)

    print(f"\n{'='*90}")
    print("✓ RK + ADA PIPELINE COMPLETE")
    print(f"{'='*90}")
    print("\nNext step: python experiments/23_compare_rk.py")
    print("="*90 + "\n")


if __name__ == '__main__':
    main()
