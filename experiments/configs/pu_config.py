"""
Progressive Unfreezing Finetuning Configuration (META 3m)

Matches the finetune_3m_config from the final/progressive-unfreezing branch.
Uses 7500 iterations (same as 1y finetune) — longer schedule to allow gradual unfreezing phases.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
import config as base_cfg

# Import all base config settings
from config import *

# Override WGAN parameters for 3m finetuning (short dataset)
WGAN_WINDOW_SIZE = 20       # Reduced for limited data (63 log returns)
HORIZON = 5                 # Standard 5-day horizon
WGAN_N_ITERATIONS = 7500    # Finetuning schedule (same as 1y)
WGAN_BATCH_SIZE = 16        # Reduced to fit dataset (~39 samples)

# Extra gentle finetuning for limited data
WGAN_CRITIC_ITERS = 3       # Moderate critic training
WGAN_CRITIC_LR = 8e-6       # Extra low LR for small dataset
WGAN_GENERATOR_LR = 1.5e-4  # Lower generator LR to avoid overfitting
WGAN_GP_LAMBDA = 5.         # Lighter gradient penalty for finetuning
WGAN_Z_DIM = 64

# Training settings
FINETUNE_3M_SEED = 44
