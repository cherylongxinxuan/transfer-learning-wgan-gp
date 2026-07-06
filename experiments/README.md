# WGAN-GP Transfer Learning Experiments

Conditional WGAN-GP trained on AAPL (source domain), transferred to META (target domain).
The central question: can transfer learning techniques close the gap between training with 3 months of data vs 1 year?

---

## Research Setup

| | Detail |
|---|---|
| Source domain | AAPL — 1 year of daily prices |
| Target domain | META — 1 year (gold standard) + 3 months (limited-data baseline) |
| Holdout set | META — most recent period, never seen during training |
| Evaluation | KS statistic, Wasserstein distance, Mean/Std error, ACF MAE, Vol ACF MAE |

**The gap**: 3m finetuning produces significantly worse synthetic distributions than 1y finetuning. Each TL method tries to close this gap using only the 3m target data.

---

## Transfer Learning Methods

### Shallow Freeze (SF)
Pretrain on AAPL, then freeze the first N generator layers and finetune only the later layers on META 3m. The idea is to preserve source-domain features in the frozen layers while adapting the output layers to the target distribution.

Grid search: 5 freeze depths (`none`, 6, 13, 20, `all-but-last`) × 3 learning rates = 15 configs.

### Progressive Unfreezing (PU)
Start with all generator layers frozen, then progressively unfreeze layers from the output backwards over several phases. This gives later layers time to adapt before earlier (more general) layers are disturbed.

Grid search: 5 unfreeze step counts (1–5) × 3 learning rates = 15 configs.

### Reinit-Last-K (RK)
Instead of starting from the pretrained source model, start from the **1y finetuned META model**. Reinitialise the final K Dense layers (resetting their weights), freeze all earlier layers, and finetune only the reinitialised layers on META 3m. The rationale is that the 1y model already knows the target distribution well — RK forces the output layers to re-learn from scratch with 3m data while keeping the earlier layers stable.

Grid search: 5 K values (1–5) × 3 learning rates = 15 configs.

### ADA (Adaptive Data Augmentation)
Applied as a second stage after finding the best config for each method above. Adds Gaussian noise to the training data during finetuning to regularise against the limited 3m dataset.

---

## Script Structure

Scripts are grouped by method. Each method uses 3 scripts: grid search → ADA sweep → comparison plots.

```
experiments/
├── configs/
│   ├── tl_config.py              # All paths, seeds, and shared settings
│   ├── pretrain_config.py        # WGAN-GP config for source pretraining
│   └── finetune_3m_config.py     # WGAN-GP config for target finetuning
├── utils/
│   ├── tl_trainer.py             # TLTrainer: all training methods live here
│   ├── evaluation.py             # StylizedFactsEvaluator, WeightChangeAnalyzer
│   ├── visualization.py          # All plotting functions
│   └── results_io.py             # load_results, load_training_losses, load_weight_changes
│
├── 00_prepare_data.py            # Download prices + compute log-returns
├── 01_pretrain_source.py         # Pretrain WGAN-GP on AAPL 1y (run once)
├── 02_finetune_baseline.py       # Finetune on META 1y + 3m (baseline)
├── 03_inspect_architecture.py    # Print model summary + generate diagrams
├── 04_evaluate_baseline.py       # Baseline comparison plots
│
├── 07_train_sf.py                # SF: grid search → rank → save best eval
├── 08_train_sf_ada.py            # SF+ADA: sweep → rank → save best eval
├── 09_compare_sf.py              # SF comparison plots (4 methods)
│
├── 14_train_pu.py                # PU: grid search → rank → save best eval
├── 15_train_pu_ada.py            # PU+ADA: sweep → rank → save best eval
├── 16_compare_pu.py              # PU comparison plots (4 methods)
│
├── 21_train_rk.py                # RK: grid search → rank → save best eval
├── 22_train_rk_ada.py            # RK+ADA: sweep → rank → save best eval
└── 23_compare_rk.py              # RK comparison plots (4 methods)
```

---

## How to Run

All commands are run from the **repo root**, not from `experiments/`.

### Step 1 — Data + Baseline (run once)

```bash
# Download AAPL and META prices, compute log-returns
python experiments/00_prepare_data.py

# Pretrain WGAN-GP on AAPL 1y — takes ~30–60 min, run only once
python experiments/01_pretrain_source.py

# Finetune on META 1y and 3m to establish baselines
python experiments/02_finetune_baseline.py

# (Optional) Print model architecture and generate architecture diagrams
python experiments/03_inspect_architecture.py

# Generate baseline comparison plots
python experiments/04_evaluate_baseline.py
```

### Step 2 — Transfer Learning Methods

After Step 1 completes, all three method groups can run independently (in parallel if you have multiple GPUs, or sequentially on one).

**Shallow Freeze**
```bash
python experiments/07_train_sf.py       # ~2–3 hrs: 15 grid search configs
python experiments/08_train_sf_ada.py   # ~2–3 hrs: 16 ADA configs
python experiments/09_compare_sf.py     # fast: loads pre-saved results
```

**Progressive Unfreezing**
```bash
python experiments/14_train_pu.py       # ~2–3 hrs: 15 grid search configs
python experiments/15_train_pu_ada.py   # ~2–3 hrs: 16 ADA configs
python experiments/16_compare_pu.py     # fast: loads pre-saved results
```

**Reinit-Last-K**
```bash
python experiments/21_train_rk.py       # ~2–3 hrs: 15 grid search configs
python experiments/22_train_rk_ada.py   # ~3 hrs: 18 ADA configs
python experiments/23_compare_rk.py     # fast: loads pre-saved results
```

### Full end-to-end (sequential)

```bash
python experiments/00_prepare_data.py
python experiments/01_pretrain_source.py
python experiments/02_finetune_baseline.py
python experiments/04_evaluate_baseline.py
python experiments/07_train_sf.py && python experiments/08_train_sf_ada.py && python experiments/09_compare_sf.py
python experiments/14_train_pu.py && python experiments/15_train_pu_ada.py && python experiments/16_compare_pu.py
python experiments/21_train_rk.py && python experiments/22_train_rk_ada.py && python experiments/23_compare_rk.py
```

---

## Outputs

Each training script saves the best configuration's full evaluation so the compare scripts can run fast without reloading model weights.

```
runs/
├── final_baseline/               # Pretrained source + 1y/3m finetune weights
├── final_shallow_freeze/         # All 15 SF grid search runs
├── final_shallow_freeze_ada_noise/
├── final_progressive_unfreezing/
├── final_progressive_unfreezing_ada_noise/
├── final_reinit_k/
└── final_reinit_k_ada_noise/

results/
├── final_baseline/
│   ├── final_finetune_META_1y/   # evaluation_metrics.npz, synthetic_returns.npy
│   └── final_finetune_META_3m/
├── final_shallow_freeze/
│   ├── best_sf/                  # best_config.json, evaluation_metrics.npz, synthetic_returns.npy
│   └── best_sf_ada/
├── final_progressive_unfreezing/
│   ├── best_pu/
│   └── best_pu_ada/
└── final_reinit_k/
    ├── best_rk/
    └── best_rk_ada/

plots/
├── final_baseline/
├── final_shallow_freeze/comparison/
├── final_progressive_unfreezing/comparison/
└── final_reinit_k/comparison/
```

Each `best_*/` directory contains:
- `best_config.json` — winning hyperparameters and overall score
- `evaluation_metrics.npz` — all 6 metrics + ACF arrays
- `synthetic_returns.npy` — generated returns for the winning config

---

## Evaluation Metrics

All metrics are lower-is-better.

| Metric | What it measures | Target |
|---|---|---|
| KS Statistic | Distributional distance (Kolmogorov-Smirnov) | < 0.10 |
| Wasserstein Distance | Earth mover's distance between real and synthetic | < 0.05 |
| Mean Error | Absolute error in mean log-return | < 0.01 |
| Std Error | Absolute error in return volatility | < 0.02 |
| ACF MAE | Mean error in returns autocorrelation across lags | < 0.05 |
| Vol ACF MAE | Mean error in \|returns\| autocorrelation (volatility clustering) | < 0.05 |

Each training script ranks all grid search configs using a composite score: the average of each metric normalised to its target (capped at 1.0). Lower composite score = better.

---

## Comparison Plots

Each compare script (`09`, `16`, `23`) produces the same set of plots for its 4 methods:

| Plot | Description |
|---|---|
| Distribution overlay | KDE + histogram: all methods vs real returns |
| Distribution side-by-side | One panel per method, shared axes |
| ACF overlay | Returns ACF for all methods vs real |
| Vol ACF overlay | \|Returns\| ACF (volatility clustering) for all methods |
| ACF side-by-side | One panel per method |
| Training curves | Critic + generator loss for each method |
| Weight adaptation bar chart | Avg L2 weight change per method from source |
| `comparison_table.csv` | All 6 metrics for each method |

Each compare script is self-contained and always shows exactly 4 methods:

| Script | Methods compared |
|---|---|
| `09_compare_sf.py` | 1y Finetune · 3m Finetune · Shallow Freeze · SF+ADA |
| `16_compare_pu.py` | 1y Finetune · 3m Finetune · Progressive Unfreeze · PU+ADA |
| `23_compare_rk.py` | 1y Finetune · 3m Finetune · Reinit-K · RK+ADA |

---

## Configuration

All shared settings live in `experiments/configs/tl_config.py`:
- Asset names, data paths, run/results/plot directories
- Seeds for reproducibility (`TL_PRETRAIN_SEED`, `TL_FINETUNE_3M_SEED`, `TL_EVAL_SEED`)
- Evaluation settings (`TL_N_EVAL_SAMPLES`, `TL_HISTOGRAM_BINS`)

WGAN-GP architecture and training hyperparameters are in `finetune_3m_config.py` (used by all finetuning scripts) and `pretrain_config.py` (used by `01_pretrain_source.py`).

---

## Troubleshooting

**`FileNotFoundError: Best SF/PU/RK config not found`**
The ADA script ran before the grid search script. Run `07_train_sf.py` (or `14`, `21`) first.

**`Source artifacts not found`**
Run `01_pretrain_source.py` first. For RK specifically, also run `02_finetune_baseline.py` (RK starts from the 1y finetuned model).

**`Target data not found`**
Run `00_prepare_data.py` to download and prepare all price data.

**GPU memory issues**
Reduce `TL_N_EVAL_SAMPLES` in `tl_config.py`.

**Skipping already-trained configs**
Training scripts check whether a run directory already exists and skip it. Safe to re-run after interruption.
