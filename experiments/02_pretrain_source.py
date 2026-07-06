"""
02: Source Domain Pretraining

Pretrain WGAN-GP on AAPL 1y data (source domain).
This creates reusable pretrained weights for transfer learning.

Run this ONCE, then reuse the artifacts for all finetuning experiments.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

# Set deterministic environment before importing TensorFlow-using modules
from experiments.configs import tl_config as tl_cfg
import os
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_PRETRAIN_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

# Load source-specific config BEFORE importing modules that use config
from experiments.configs import source_config as cfg
sys.modules['config'] = cfg  # Override global config

import numpy as np
from experiments.utils.tl_trainer import TLTrainer
from experiments.configs import tl_config as tl_cfg
import os


def main():
    """Pretrain on source domain (AAPL 1y)."""
    
    print("\n" + "="*70)
    print("STEP 1: SOURCE DOMAIN PRETRAINING")
    print("="*70)
    print(f"Source Asset: {tl_cfg.TL_SOURCE_ASSET}")
    print(f"Period: {tl_cfg.TL_SOURCE_PERIOD}")
    print(f"Iterations: {cfg.WGAN_N_ITERATIONS}")
    print(f"Run Name: {tl_cfg.TL_SOURCE_RUN_NAME}")
    print("="*70 + "\n")
    
    # Initialize trainer
    trainer = TLTrainer(seed=tl_cfg.TL_PRETRAIN_SEED)
    
    # Load source data
    source_data_path = f'data/raw/prices/{tl_cfg.TL_SOURCE_ASSET}_{tl_cfg.TL_SOURCE_PERIOD}.csv'
    
    print(f"Loading source data from: {source_data_path}")
    
    if not os.path.exists(source_data_path):
        raise FileNotFoundError(
            f"Source data not found: {source_data_path}\n"
            f"Please ensure you have AAPL 1y data in the data/raw/prices/ directory."
        )
    
    source_prices = trainer.load_price_data(source_data_path)
    print(f"✓ Loaded {len(source_prices)} price points\n")
    
    # Setup artifact directory
    artifact_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)
    os.makedirs(artifact_dir, exist_ok=True)
    
    # Pretrain
    trainer.pretrain_source(
        source_data=source_prices,
        artifact_dir=artifact_dir,
        run_name=tl_cfg.TL_SOURCE_RUN_NAME,
        n_iterations=cfg.WGAN_N_ITERATIONS
    )
    
    print("\n" + "="*70)
    print("✓ SOURCE PRETRAINING COMPLETE!")
    print("="*70)
    print(f"\nArtifacts saved to: {artifact_dir}")
    print("\nSaved files:")
    print(f"  - {tl_cfg.TL_SOURCE_RUN_NAME}_generator.weights.h5")
    print(f"  - {tl_cfg.TL_SOURCE_RUN_NAME}_critic.weights.h5")
    print(f"  - {tl_cfg.TL_SOURCE_RUN_NAME}_scaler_x.joblib")
    print(f"  - {tl_cfg.TL_SOURCE_RUN_NAME}_scaler_y.joblib")
    print(f"  - {tl_cfg.TL_SOURCE_RUN_NAME}_losses.npz")
    print(f"  - {tl_cfg.TL_SOURCE_RUN_NAME}_training_losses.png")
    print("\n" + "="*70)
    print("\nNext steps:")
    print("  1. Run: python experiments/03_finetune_1y.py")
    print("  2. Run: python experiments/04_finetune_3m.py")
    print("  3. Run: python experiments/05_compare_baseline.py")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
