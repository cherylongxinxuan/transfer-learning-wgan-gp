"""
SCRIPT B: Simple Grid Search - Train and Save Runs Only

Grid search over:
- freeze_mode: 'none', 6, 13, 20, 'all-but-last' (5 unique freezing depths)
- learning_rate: 1e-5, 5e-5, 1e-4 (3 learning rates)

For each config:
1. Train with shallow freeze
2. Save artifacts
3. Log training info

NO evaluation, NO visualization - just training and saving.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import finetune_3m_config as cfg
sys.modules['config'] = cfg

import os
import json
import pandas as pd
from itertools import product
from experiments.utils.tl_trainer import TLTrainer
from experiments.configs import tl_config as tl_cfg


def train_config(freeze_mode, learning_rate, source_artifact_dir, target_train_path, config_idx, total_configs):
    """Train a single configuration."""
    
    config_name = f"sf_freeze_{freeze_mode}_lr_{learning_rate:.0e}"
    run_artifact_dir = os.path.join(tl_cfg.SF_RUNS_DIR, config_name)
    os.makedirs(run_artifact_dir, exist_ok=True)
    
    print(f"\n[{config_idx}/{total_configs}] Training: {config_name}")
    print(f"  Freeze mode: {freeze_mode}")
    print(f"  Learning rate: {learning_rate:.0e}")
    print(f"  Save dir: {run_artifact_dir}")
    
    try:
        # Train
        trainer = TLTrainer(seed=tl_cfg.TL_FINETUNE_3M_SEED)
        
        trainer.finetune_target_shallow_freeze(
            source_artifact_dir=source_artifact_dir,
            source_run_name=tl_cfg.TL_SOURCE_RUN_NAME,
            target_data_path=target_train_path,
            artifact_dir=run_artifact_dir,
            run_name=config_name,
            freeze_mode=freeze_mode,
            learning_rate=learning_rate,
            n_iterations=cfg.WGAN_N_ITERATIONS,
        )
        
        print(f"  ✓ Training complete")
        
        return {
            'config_name': config_name,
            'freeze_mode': freeze_mode,
            'learning_rate': learning_rate,
            'run_dir': run_artifact_dir,
            'status': 'success'
        }
        
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return {
            'config_name': config_name,
            'freeze_mode': freeze_mode,
            'learning_rate': learning_rate,
            'run_dir': run_artifact_dir,
            'status': f'failed: {str(e)}'
        }


def main():
    """Main entry point."""
    
    print("\n" + "="*80)
    print("GRID SEARCH: SHALLOW FREEZE (FREEZE MODES × LEARNING RATES)")
    print("="*80 + "\n")
    
    # Setup paths
    source_artifact_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)
    target_train_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv'

    print(f"Source artifacts: {source_artifact_dir}")
    print(f"Target data: {target_train_path}")
    print(f"Save to: {tl_cfg.SF_RUNS_DIR}\n")

    # Check prerequisites
    if not os.path.exists(source_artifact_dir):
        raise FileNotFoundError(f"Source artifacts not found: {source_artifact_dir}")
    if not os.path.exists(target_train_path):
        raise FileNotFoundError(f"Target data not found: {target_train_path}")

    os.makedirs(tl_cfg.SF_RUNS_DIR, exist_ok=True)
    
    # Grid search parameters (unique freezing depths)
    freeze_modes = ['none', 6, 13, 20, 'all-but-last']  # 0%, ~25%, ~50%, ~75%, ~99.9%
    learning_rates = [1e-5, 5e-5, 1e-4]
    
    print(f"Grid search space:")
    print(f"  Freeze modes: {freeze_modes}")
    print(f"    - 'none': 0% frozen (full finetuning)")
    print(f"    - 6: ~25% frozen (very shallow freeze)")
    print(f"    - 13: ~50% frozen (moderate freeze)")
    print(f"    - 20: ~75% frozen (aggressive freeze)")
    print(f"    - 'all-but-last': ~99.9% frozen (ultra-conservative)")
    print(f"  Learning rates: {learning_rates}\n")
    
    total_configs = len(freeze_modes) * len(learning_rates)
    print(f"Total configurations: {total_configs}\n")
    
    print("="*80)
    print("TRAINING ALL CONFIGURATIONS")
    print("="*80)
    
    # Run all configs
    results = []
    config_idx = 1
    
    for freeze_mode, lr in product(freeze_modes, learning_rates):
        result = train_config(
            freeze_mode, lr,
            source_artifact_dir, target_train_path,
            config_idx, total_configs
        )
        results.append(result)
        config_idx += 1
    
    # Save training log
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80 + "\n")
    
    results_df = pd.DataFrame(results)
    
    # Count successes
    successful = (results_df['status'] == 'success').sum()
    failed = (results_df['status'] != 'success').sum()
    
    print(f"Total trained: {successful}")
    print(f"Failed: {failed}")
    print(f"Success rate: {100*successful/len(results_df):.1f}%\n")
    
    # Save log
    log_file = os.path.join(tl_cfg.SF_RUNS_DIR, 'training_log.csv')
    results_df.to_csv(log_file, index=False)
    print(f"✓ Training log saved: {log_file}\n")
    
    # Print all configs
    print("="*80)
    print("TRAINED CONFIGURATIONS")
    print("="*80 + "\n")
    print(results_df.to_string(index=False))
    
    print("\n" + "="*80)
    print("✓ GRID SEARCH COMPLETE")
    print("="*80)
    print(f"\nAll runs saved to: {tl_cfg.SF_RUNS_DIR}")
    print("Next: Run evaluation/visualization scripts on best configurations\n")


if __name__ == '__main__':
    main()
