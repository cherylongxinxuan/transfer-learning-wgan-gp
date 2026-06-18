"""
Source Domain Pretraining Configuration (AAPL 1y)

Inherits base config and sets WGAN hyperparameters for source pretraining.
Uses full-sized model with 252 price points (251 log returns).
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
import config as base_cfg

# Import all base config settings
from config import *

# Override WGAN parameters for source pretraining
WGAN_WINDOW_SIZE = 20       # Must match target domains for weight transfer
HORIZON = 5                 # Standard 5-day horizon
WGAN_N_ITERATIONS = 15000   # Full training schedule
WGAN_BATCH_SIZE = 64        # Larger batches for stability

# Conservative training from scratch (prevent chaos)
WGAN_CRITIC_ITERS = 5       # Balanced critic training
WGAN_CRITIC_LR = 5e-5       # Lower, more stable critic LR
WGAN_GENERATOR_LR = 2e-4    # Higher generator LR to keep pace
WGAN_GP_LAMBDA = 10.        # Standard gradient penalty
WGAN_Z_DIM = 64

# Training settings
SOURCE_SEED = 42
