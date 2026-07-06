"""
04: Target Domain Finetuning (3m META - Baseline)

Finetune pretrained WGAN on META 3m data.
This establishes the baseline performance with insufficient data.
Future TL techniques will aim to improve this.

Prerequisites:
- Run 02_pretrain_source.py first to create source artifacts
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

# Load 3m finetuning config BEFORE importing modules that use config
from experiments.configs import finetune_3m_config as cfg
sys.modules['config'] = cfg  # Override global config

# Set deterministic environment before importing TensorFlow-using modules
from experiments.configs import tl_config as tl_cfg
import os
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_FINETUNE_3M_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

import numpy as np
import pandas as pd
from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.evaluation import StylizedFactsEvaluator
from experiments.utils.visualization import plot_distribution_comparison
from experiments.configs import tl_config as tl_cfg
import os


def main():
    """Finetune on target domain (META 3m)."""
    
    print("\n" + "="*70)
    print("STEP 3: TARGET DOMAIN FINETUNING (3m - To Be Improved)")
    print("="*70)
    print(f"Target Asset: {tl_cfg.TL_TARGET_ASSET}")
    print(f"Period: 3m")
    print(f"Iterations: {cfg.WGAN_N_ITERATIONS}")
    print(f"Run Name: {tl_cfg.TL_FINETUNE_3M_RUN_NAME}")
    print("="*70 + "\n")
    
    # Initialize trainer
    trainer = TLTrainer(seed=tl_cfg.TL_FINETUNE_3M_SEED)
    
    # Check source artifacts exist
    source_artifact_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)
    source_gen_path = os.path.join(source_artifact_dir, f'{tl_cfg.TL_SOURCE_RUN_NAME}_generator.weights.h5')
    
    if not os.path.exists(source_gen_path):
        raise FileNotFoundError(
            f"Source artifacts not found: {source_artifact_dir}\n"
            f"Please run 02_pretrain_source.py first!"
        )
    
    # Load target training data
    target_train_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv'
    
    print(f"Loading target training data from: {target_train_path}")
    
    if not os.path.exists(target_train_path):
        raise FileNotFoundError(
            f"Target data not found: {target_train_path}\n"
            f"Please ensure you have META 3m data in the data/raw/prices/ directory."
        )
    
    target_prices = trainer.load_price_data(target_train_path)
    print(f"✓ Loaded {len(target_prices)} price points\n")
    
    # Setup artifact directory
    artifact_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    os.makedirs(artifact_dir, exist_ok=True)
    
    # Finetune
    trainer.finetune_target(
        source_artifact_dir=source_artifact_dir,
        source_run_name=tl_cfg.TL_SOURCE_RUN_NAME,
        target_data=target_prices,
        artifact_dir=artifact_dir,
        run_name=tl_cfg.TL_FINETUNE_3M_RUN_NAME,
        n_iterations=cfg.WGAN_N_ITERATIONS
    )
    
    # === EVALUATION ===
    print("\n" + "="*70)
    print("EVALUATION: Generating synthetic samples for holdout comparison")
    print("="*70 + "\n")
    
    # Load holdout data
    holdout_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'
    
    if not os.path.exists(holdout_path):
        print(f"⚠ Holdout data not found: {holdout_path}")
        print("Skipping evaluation. Run this script again after adding holdout data.\n")
        return
    
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    print(f"✓ Loaded {len(holdout_returns)} holdout returns\n")
    
    # Load trained model and generate samples
    trainer.load_trained_model(artifact_dir, tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    
    # Use target training data as context for generation
    synthetic_returns = trainer.generate_samples(
        context_prices=target_prices,
        n_samples=tl_cfg.TL_N_EVAL_SAMPLES,
        align_distribution=False  # No alignment for baseline
    )
    
    # Evaluate
    evaluator = StylizedFactsEvaluator()
    results = evaluator.evaluate_all(holdout_returns, synthetic_returns)
    
    # Print results
    evaluator.print_summary(results, experiment_name="META 3m Finetune (Baseline)")
    
    # Save results
    results_dir = os.path.join(tl_cfg.BASELINE_RESULTS_DIR, tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    os.makedirs(results_dir, exist_ok=True)
    
    # Save metrics (convert numpy scalars to float for proper saving)
    results_file = os.path.join(results_dir, 'evaluation_metrics.npz')
    saveable = {}
    for k, v in results.items():
        if isinstance(v, np.ndarray):
            saveable[k] = v
        elif isinstance(v, (int, float, np.integer, np.floating, np.generic)):
            saveable[k] = float(v)  # Convert to Python float
    np.savez(results_file, **saveable)
    print(f"✓ Saved evaluation metrics to: {results_file}")
    
    # Save returns for later comparison
    returns_file = os.path.join(results_dir, 'synthetic_returns.npy')
    np.save(returns_file, synthetic_returns)
    print(f"✓ Saved synthetic returns to: {returns_file}")
    
    # Plot distribution
    plot_path = os.path.join(results_dir, 'distribution_comparison.png')
    plot_distribution_comparison(
        real_returns=holdout_returns,
        synthetic_dict={'3m META finetune': synthetic_returns},
        title="META 3m Finetuning vs Holdout",
        bins=tl_cfg.TL_HISTOGRAM_BINS,
        save_path=plot_path
    )
    
    print("\n" + "="*70)
    print("✓ 3M FINETUNING COMPLETE!")
    print("="*70)
    print(f"\nArtifacts saved to: {artifact_dir}")
    print(f"Results saved to: {results_dir}")
    print("\n" + "="*70)
    print("\nNext steps:")
    print("  1. Run: python experiments/05_compare_baseline.py (compare 1y vs 3m)")
    print("  2. Future: Explore TL techniques to improve 3m performance")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
