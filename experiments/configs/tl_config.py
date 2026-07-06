"""
Transfer Learning Configuration for WGAN-GP Experiments

This config defines shared settings for:
- Artifact directories (three separate pipeline sets)
- Data asset/period names
- Evaluation settings
- Seeds

Training hyperparameters (window size, batch size, iterations, LRs) are in:
- source_config.py (for pretraining)
- finetune_1y_config.py (for 1y finetuning)
- finetune_3m_config.py (for 3m finetuning)

Pipeline overview:
  Baseline  (scripts 00-05): pretrain AAPL → finetune META 1y/3m → compare
  SF        (scripts 06-10): grid search shallow-freeze configs on META 3m
  SF+ADA    (scripts 10a-11): ADA noise sweep on top of best SF config
  Analysis  (scripts 12-13): consolidated comparisons across all three
"""

# ==================== Evaluation Settings ====================
TL_N_EVAL_SAMPLES = 10000          # Number of synthetic samples for evaluation (smooth distributions)
TL_HISTOGRAM_BINS = 50             # Bins for histogram plots
TL_ACF_LAGS = 50                   # Lags for autocorrelation analysis

# ==================== Stylized Facts Settings ====================
TL_CONFIDENCE_LEVEL = 1.96         # For ACF confidence bands (95%)
TL_MAX_POWER_LAW_SAMPLES = 100     # Samples for power law fitting

# ==================== Artifact Directories ====================
# Baseline pipeline — scripts 00-05
BASELINE_RUNS_DIR    = './runs/final_baseline'
BASELINE_PLOTS_DIR   = './plots/final_baseline'
BASELINE_RESULTS_DIR = './results/final_baseline'

# Shallow-freeze pipeline — scripts 06-10
SF_RUNS_DIR    = './runs/final_shallow_freeze'
SF_PLOTS_DIR   = './plots/final_shallow_freeze'
SF_RESULTS_DIR = './results/final_shallow_freeze'

# Shallow-freeze + ADA pipeline — scripts 10a-11
SF_ADA_RUNS_DIR  = './runs/final_shallow_freeze_ada_noise'
SF_ADA_PLOTS_DIR = './plots/final_shallow_freeze_ada_noise'

# Progressive Unfreezing pipeline — scripts 14-16
PU_RUNS_DIR    = './runs/final_progressive_unfreezing'
PU_PLOTS_DIR   = './plots/final_progressive_unfreezing'
PU_RESULTS_DIR = './results/final_progressive_unfreezing'

# Progressive Unfreezing + ADA pipeline
PU_ADA_RUNS_DIR = './runs/final_progressive_unfreezing_ada_noise'

# Reinit-K pipeline — scripts 21-23
RK_RUNS_DIR    = './runs/final_reinit_k'
RK_PLOTS_DIR   = './plots/final_reinit_k'
RK_RESULTS_DIR = './results/final_reinit_k'

# Reinit-K + ADA pipeline
RK_ADA_RUNS_DIR    = './runs/final_reinit_k_ada_noise'
RK_ADA_RESULTS_DIR = './results/final_reinit_k_ada_noise'

# ==================== Data Settings ====================
TL_SOURCE_ASSET = 'AAPL'
TL_TARGET_ASSET = 'META'
TL_SOURCE_PERIOD = '1y'
TL_TARGET_PERIODS = ['1y', '3m']  # For baseline comparison

# ==================== Run Names ====================
TL_SOURCE_RUN_NAME = f'final_source_{TL_SOURCE_ASSET}_{TL_SOURCE_PERIOD}'
TL_FINETUNE_1Y_RUN_NAME = f'final_finetune_{TL_TARGET_ASSET}_1y'
TL_FINETUNE_3M_RUN_NAME = f'final_finetune_{TL_TARGET_ASSET}_3m'

# ==================== Seeds ====================
TL_PRETRAIN_SEED = 42
TL_FINETUNE_1Y_SEED = 43
TL_FINETUNE_3M_SEED = 44
TL_EVAL_SEED = 45

# ==================== Method-Specific Iterations ====================
# Each TL method used a different iteration budget in its source branch.
# SF used 700 (early-stopping / small-data regime).
# PU and RK used 7500 (same as 1y finetune) — longer schedule was intentional.
SF_N_ITERATIONS = 700
PU_N_ITERATIONS = 7500
RK_N_ITERATIONS = 7500
