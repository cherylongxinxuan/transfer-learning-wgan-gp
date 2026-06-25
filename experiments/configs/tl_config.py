"""
Transfer Learning Configuration for WGAN-GP Baseline Experiments

This config defines shared settings for:
- Artifact directories
- Data asset/period names
- Evaluation settings
- Seeds

Training hyperparameters (window size, batch size, iterations, LRs) are in:
- source_config.py (for pretraining)
- finetune_1y_config.py (for 1y finetuning)
- finetune_3m_config.py (for 3m finetuning)
"""

# ==================== Evaluation Settings ====================
TL_N_EVAL_SAMPLES = 10000          # Number of synthetic samples for evaluation (smooth distributions)
TL_HISTOGRAM_BINS = 50             # Bins for histogram plots
TL_ACF_LAGS = 50                   # Lags for autocorrelation analysis

# ==================== Stylized Facts Settings ====================
TL_CONFIDENCE_LEVEL = 1.96         # For ACF confidence bands (95%)
TL_MAX_POWER_LAW_SAMPLES = 100     # Samples for power law fitting

# ==================== Artifact Directories ====================
# MUST CHANGE THIS EVERYTIME TO AVOVID OVERWRITING PREVIOUS RUNS
TL_RUNS_DIR = './runs/testing_shallow_freeze'
TL_PLOTS_DIR = './plots/testing_shallow_freeze'
TL_RESULTS_DIR = './results/testing_shallow_freeze'

# ==================== Data Settings ====================
TL_SOURCE_ASSET = 'AAPL'
TL_TARGET_ASSET = 'META'
TL_SOURCE_PERIOD = '1y'
TL_TARGET_PERIODS = ['1y', '3m']  # For baseline comparison

# ==================== Run Names ====================
TL_SOURCE_RUN_NAME = f'testing_source_{TL_SOURCE_ASSET}_{TL_SOURCE_PERIOD}'
TL_FINETUNE_1Y_RUN_NAME = f'testing_finetune_{TL_TARGET_ASSET}_1y'
TL_FINETUNE_3M_RUN_NAME = f'testing_finetune_{TL_TARGET_ASSET}_3m'

# ==================== Seeds ====================
TL_PRETRAIN_SEED = 42
TL_FINETUNE_1Y_SEED = 43
TL_FINETUNE_3M_SEED = 44
TL_EVAL_SEED = 45
