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

# ==================== Data File Paths ====================
# Defaults to the original study's flat data/raw/prices/ layout. Overridden
# below when EPISODE_ID selects a non-zero Expansion-1 episode.
SOURCE_1Y_PATH      = f'data/raw/prices/{TL_SOURCE_ASSET}_{TL_SOURCE_PERIOD}.csv'
TARGET_1Y_PATH      = f'data/raw/prices/{TL_TARGET_ASSET}_1y.csv'
TARGET_3M_PATH      = f'data/raw/prices/{TL_TARGET_ASSET}_3m.csv'
TARGET_HOLDOUT_PATH = f'data/raw/prices/{TL_TARGET_ASSET}_holdout.csv'

# ==================== Episode Override (Expansion 1) ====================
# Set EPISODE_ID=<n> in the environment before running 01/02/07/08/14/15/
# 21/22_*.py to redirect every *_RUNS_DIR/*_RESULTS_DIR/*_PLOTS_DIR and the
# target data paths above to that episode's namespaced location (see
# experiments/configs/episodes.py) instead of the original study's.
# EPISODE_ID=0 or unset leaves everything exactly as the original study —
# no behaviour change, matching how these scripts worked before Expansion 1.
import os as _os
_episode_id_str = _os.environ.get('EPISODE_ID')
if _episode_id_str is not None and int(_episode_id_str) != 0:
    from experiments.configs.episodes import (
        get_episode, episode_runs_dir, episode_results_dir,
        episode_plots_dir, episode_price_path,
    )
    _ep = get_episode(int(_episode_id_str))

    BASELINE_RUNS_DIR    = episode_runs_dir(_ep, 'final_baseline')
    BASELINE_PLOTS_DIR   = episode_plots_dir(_ep, 'final_baseline')
    BASELINE_RESULTS_DIR = episode_results_dir(_ep, 'final_baseline')

    SF_RUNS_DIR    = episode_runs_dir(_ep, 'final_shallow_freeze')
    SF_PLOTS_DIR   = episode_plots_dir(_ep, 'final_shallow_freeze')
    SF_RESULTS_DIR = episode_results_dir(_ep, 'final_shallow_freeze')

    SF_ADA_RUNS_DIR  = episode_runs_dir(_ep, 'final_shallow_freeze_ada_noise')
    SF_ADA_PLOTS_DIR = episode_plots_dir(_ep, 'final_shallow_freeze_ada_noise')

    PU_RUNS_DIR    = episode_runs_dir(_ep, 'final_progressive_unfreezing')
    PU_PLOTS_DIR   = episode_plots_dir(_ep, 'final_progressive_unfreezing')
    PU_RESULTS_DIR = episode_results_dir(_ep, 'final_progressive_unfreezing')

    PU_ADA_RUNS_DIR = episode_runs_dir(_ep, 'final_progressive_unfreezing_ada_noise')

    RK_RUNS_DIR    = episode_runs_dir(_ep, 'final_reinit_k')
    RK_PLOTS_DIR   = episode_plots_dir(_ep, 'final_reinit_k')
    RK_RESULTS_DIR = episode_results_dir(_ep, 'final_reinit_k')

    RK_ADA_RUNS_DIR    = episode_runs_dir(_ep, 'final_reinit_k_ada_noise')
    RK_ADA_RESULTS_DIR = episode_results_dir(_ep, 'final_reinit_k_ada_noise')

    SOURCE_1Y_PATH      = episode_price_path(_ep, _ep.source_asset, '1y')
    TARGET_1Y_PATH      = episode_price_path(_ep, _ep.target_asset, '1y')
    TARGET_3M_PATH      = episode_price_path(_ep, _ep.target_asset, '3m')
    TARGET_HOLDOUT_PATH = episode_price_path(_ep, _ep.target_asset, 'holdout')
