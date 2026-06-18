"""
Target Domain Finetuning Configuration (META 1y)

Inherits base config and sets WGAN hyperparameters for 1y finetuning.
Uses full-sized model with 252 price points (251 log returns).
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
import config as base_cfg

# Import all base config settings
from config import *

# Override WGAN parameters for 1y finetuning
WGAN_WINDOW_SIZE = 20       # Must match source for weight transfer
HORIZON = 5                 # Standard 5-day horizon
WGAN_N_ITERATIONS = 7500    # Finetuning schedule (half of source)
WGAN_BATCH_SIZE = 64        # Standard batch size

# Gentler finetuning from pretrained weights
WGAN_CRITIC_ITERS = 3       # Moderate critic training
WGAN_CRITIC_LR = 1e-5       # Very low LR for careful adaptation
WGAN_GENERATOR_LR = 2e-4    # Moderate generator LR
WGAN_GP_LAMBDA = 5.         # Lighter gradient penalty for finetuning
WGAN_Z_DIM = 64

# Training settings
FINETUNE_1Y_SEED = 43
