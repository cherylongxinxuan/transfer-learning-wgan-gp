"""
10b: ADA (Adversarial Data Augmentation) Noise Sweep

Tests different Gaussian noise augmentation parameters during training.
This applies Gaussian noise to a random fraction of samples during each training step.

Approach:
- Load pretrained source model (AAPL 1y)
- For each (ada_p, ada_noise) configuration:
  - ada_p: Probability of applying noise (0.0 to 1.0)
  - ada_noise: Standard deviation of Gaussian noise
  - Finetune with noise augmentation enabled
  - Evaluate on holdout

Saves artifacts under `runs/final_shallow_freeze_ada_noise`.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import finetune_3m_config as cfg
sys.modules['config'] = cfg
from experiments.configs import tl_config as tl_cfg

import os
import csv
import numpy as np
from experiments.utils.tl_trainer import TLTrainer

# Parameters
FREEZE_MODE = 13
LEARNING_RATE = 1e-5
N_ITERATIONS = cfg.WGAN_N_ITERATIONS
SOURCE_ARTIFACT_DIR = './runs/final_baseline'
SOURCE_RUN_NAME = tl_cfg.TL_SOURCE_RUN_NAME
TARGET_DATA_PATH = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv'

# Grid search for ADA hyperparameters
# (ada_p, ada_noise) tuples to test
ADA_CONFIGS = [
    # Baseline (no augmentation)
    (0.0, 0.0),
    # Low probability, small noise
    (0.2, 0.01),
    (0.2, 0.02),
    (0.2, 0.05),
    # Medium probability, small noise
    (0.5, 0.01),
    (0.5, 0.02),
    (0.5, 0.05),
    # High probability, small noise
    (0.8, 0.01),
    (0.8, 0.02),
    (0.8, 0.05),
    # Low probability, medium noise
    (0.2, 0.1),
    (0.2, 0.2),
    # Medium probability, medium noise
    (0.5, 0.1),
    (0.5, 0.2),
    # High probability, medium noise
    (0.8, 0.1),
    (0.8, 0.2),
]

RUNS_ROOT = './runs/final_shallow_freeze_ada_noise'
os.makedirs(RUNS_ROOT, exist_ok=True)

summary_path = os.path.join(RUNS_ROOT, 'grid_search_ada_noise_summary.csv')
fieldnames = ['run_name', 'ada_p', 'ada_noise', 'artifact_dir', 'status', 'error']

def run_config(trainer, run_name, ada_p, ada_noise):
    """
    Run finetuning with Gaussian noise augmentation during training.
    
    Args:
        trainer: TLTrainer instance
        run_name: Name of this run
        ada_p: Probability of applying noise to each sample
        ada_noise: Standard deviation of Gaussian noise
    """
    artifact_dir = os.path.join(RUNS_ROOT, run_name)
    os.makedirs(artifact_dir, exist_ok=True)
    
    try:
        # Finetune on original target data with ADA enabled
        trainer.finetune_target_shallow_freeze(
            source_artifact_dir=SOURCE_ARTIFACT_DIR,
            source_run_name=SOURCE_RUN_NAME,
            target_data_path=TARGET_DATA_PATH,
            artifact_dir=artifact_dir,
            run_name=run_name,
            freeze_mode=FREEZE_MODE,
            learning_rate=LEARNING_RATE,
            n_iterations=N_ITERATIONS,
            use_ada=True,
            ada_p=ada_p,
            ada_noise=ada_noise
        )
        
        return {
            'status': 'success',
            'error': ''
        }
    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        print(f"  ❌ Error: {error_msg}")
        return {
            'status': 'failed',
            'error': str(e)
        }


def main():
    trainer = TLTrainer(seed=tl_cfg.TL_FINETUNE_3M_SEED)
    
    print(f"\n{'='*80}")
    print(f"10b: ADVERSARIAL DATA AUGMENTATION (ADA) NOISE SWEEP")
    print(f"Testing Gaussian noise augmentation during training")
    print(f"{'='*80}\n")
    
    with open(summary_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ada_p, ada_noise in ADA_CONFIGS:
            run_name = f'ada_p{ada_p:g}_noise{ada_noise:g}'
            print(f'Running ADA configuration: {run_name} (p={ada_p}, noise={ada_noise})')
            res = run_config(trainer, run_name, ada_p, ada_noise)
            row = {
                'run_name': run_name,
                'ada_p': ada_p,
                'ada_noise': ada_noise,
                'artifact_dir': os.path.join(RUNS_ROOT, run_name),
                'status': res['status'],
                'error': res['error']
            }
            writer.writerow(row)
            f.flush()
            print()

    print(f'\n✓ Done. Summary: {summary_path}')
    print(f"\nNext step: python experiments/10c_select_best_ada_noise.py")


if __name__ == '__main__':
    main()
