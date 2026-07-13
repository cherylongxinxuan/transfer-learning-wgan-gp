"""
02: Baseline Finetuning (1y and 3m)

Finetunes the pretrained AAPL source model on META:
  - 1y finetune: full-data gold-standard baseline
  - 3m finetune: limited-data baseline (the gap TL methods aim to close)

Both runs evaluate on the META holdout set and save results so that
04_evaluate_baseline.py can generate comparison plots without re-running inference.

Prerequisites:
- Run 00_prepare_data.py and 01_pretrain_source.py first
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

# Set env vars before TF imports; use 3m seed (more conservative) as default
from experiments.configs import tl_config as tl_cfg
import os
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_FINETUNE_3M_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

from experiments.configs import finetune_1y_config as cfg_1y
from experiments.configs import finetune_3m_config as cfg_3m
sys.modules['config'] = cfg_3m  # architecture params come from here

import numpy as np
from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.evaluation import StylizedFactsEvaluator
from experiments.utils.visualization import plot_distribution_comparison
from experiments.configs.episodes import episode_banner


def finetune_and_evaluate(period: str, cfg, seed: int, run_name: str, train_data_path: str):
    """Train one finetune run and save evaluation results."""

    print(f"\n{'='*70}")
    print(f"FINETUNING: META {period.upper()}")
    print(f"{'='*70}")
    print(f"Run Name: {run_name}")
    print(f"Iterations: {cfg.WGAN_N_ITERATIONS}")
    print(f"Seed: {seed}\n")

    source_artifact_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)
    source_gen_path = os.path.join(source_artifact_dir, f'{tl_cfg.TL_SOURCE_RUN_NAME}_generator.weights.h5')

    if not os.path.exists(source_gen_path):
        raise FileNotFoundError(
            f"Source artifacts not found: {source_artifact_dir}\n"
            "Please run 01_pretrain_source.py first."
        )

    if not os.path.exists(train_data_path):
        raise FileNotFoundError(f"Target data not found: {train_data_path}")

    trainer = TLTrainer(seed=seed)
    target_prices = trainer.load_price_data(train_data_path)
    print(f"✓ Loaded {len(target_prices)} price points\n")

    artifact_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, run_name)
    os.makedirs(artifact_dir, exist_ok=True)

    trainer.finetune_target(
        source_artifact_dir=source_artifact_dir,
        source_run_name=tl_cfg.TL_SOURCE_RUN_NAME,
        target_data=target_prices,
        artifact_dir=artifact_dir,
        run_name=run_name,
        n_iterations=cfg.WGAN_N_ITERATIONS
    )

    # Evaluation
    holdout_path = tl_cfg.TARGET_HOLDOUT_PATH
    if not os.path.exists(holdout_path):
        print(f"  ⚠ Holdout not found: {holdout_path} — skipping evaluation")
        return

    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))

    trainer.load_trained_model(artifact_dir, run_name)
    synthetic_returns = trainer.generate_samples(
        context_prices=target_prices,
        n_samples=tl_cfg.TL_N_EVAL_SAMPLES,
        align_distribution=False
    )

    evaluator = StylizedFactsEvaluator()
    results = evaluator.evaluate_all(holdout_returns, synthetic_returns)
    evaluator.print_summary(results, experiment_name=f"META {period} Finetune")

    results_dir = os.path.join(tl_cfg.BASELINE_RESULTS_DIR, run_name)
    os.makedirs(results_dir, exist_ok=True)

    saveable = {
        k: v if isinstance(v, np.ndarray) else float(v)
        for k, v in results.items()
    }
    np.savez(os.path.join(results_dir, 'evaluation_metrics.npz'), **saveable)
    np.save(os.path.join(results_dir, 'synthetic_returns.npy'), synthetic_returns)

    plot_distribution_comparison(
        real_returns=holdout_returns,
        synthetic_dict={f'{period} META finetune': synthetic_returns},
        title=f"META {period} Finetuning vs Holdout",
        bins=tl_cfg.TL_HISTOGRAM_BINS,
        save_path=os.path.join(results_dir, 'distribution_comparison.png')
    )

    print(f"\n✓ Results saved to: {results_dir}")


def main():
    print("\n" + episode_banner())
    print("\n" + "="*70)
    print("BASELINE FINETUNING: 1y + 3m")
    print("="*70)

    finetune_and_evaluate(
        period='1y',
        cfg=cfg_1y,
        seed=tl_cfg.TL_FINETUNE_1Y_SEED,
        run_name=tl_cfg.TL_FINETUNE_1Y_RUN_NAME,
        train_data_path=tl_cfg.TARGET_1Y_PATH,
    )

    finetune_and_evaluate(
        period='3m',
        cfg=cfg_3m,
        seed=tl_cfg.TL_FINETUNE_3M_SEED,
        run_name=tl_cfg.TL_FINETUNE_3M_RUN_NAME,
        train_data_path=tl_cfg.TARGET_3M_PATH,
    )

    print("\n" + "="*70)
    print("✓ BASELINE FINETUNING COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("  python experiments/03_inspect_architecture.py")
    print("  python experiments/04_evaluate_baseline.py")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
