"""
01: Source Domain Pretraining

Pretrain WGAN-GP on AAPL 1y data (source domain).
Creates reusable pretrained weights for all transfer learning experiments.

Run this ONCE; reuse artifacts for all finetuning experiments.

Prerequisites:
- Run 00_prepare_data.py first
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import tl_config as tl_cfg
import os
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_PRETRAIN_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

from experiments.configs import source_config as cfg
sys.modules['config'] = cfg

import numpy as np
from experiments.utils.tl_trainer import TLTrainer
from experiments.configs.episodes import episode_banner


def main():
    print("\n" + episode_banner())
    print("\n" + "="*70)
    print("STEP 1: SOURCE DOMAIN PRETRAINING")
    print("="*70)
    print(f"Source Asset: {tl_cfg.TL_SOURCE_ASSET}")
    print(f"Period: {tl_cfg.TL_SOURCE_PERIOD}")
    print(f"Iterations: {cfg.WGAN_N_ITERATIONS}")
    print(f"Run Name: {tl_cfg.TL_SOURCE_RUN_NAME}")
    print("="*70 + "\n")

    trainer = TLTrainer(seed=tl_cfg.TL_PRETRAIN_SEED)

    source_data_path = tl_cfg.SOURCE_1Y_PATH
    print(f"Loading source data from: {source_data_path}")

    if not os.path.exists(source_data_path):
        raise FileNotFoundError(
            f"Source data not found: {source_data_path}\n"
            f"Please run 00_prepare_data.py first."
        )

    source_prices = trainer.load_price_data(source_data_path)
    print(f"✓ Loaded {len(source_prices)} price points\n")

    artifact_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)
    os.makedirs(artifact_dir, exist_ok=True)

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
    print("\nNext step: python experiments/02_finetune_baseline.py")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
