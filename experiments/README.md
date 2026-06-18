# Transfer Learning Baseline Experiments

Complete infrastructure for WGAN-GP transfer learning baseline experiments.

## 📁 Structure

```
experiments/
├── configs/
│   └── tl_config.py              # All hyperparameters and settings
├── utils/
│   ├── __init__.py
│   ├── tl_trainer.py             # Transfer learning workflow manager
│   ├── evaluation.py             # Stylized facts evaluator
│   └── visualization.py          # Plotting utilities
├── 02_pretrain_source.py         # Step 1: Pretrain on AAPL (run once)
├── 03_finetune_1y.py             # Step 2: Finetune on META 1y (gold standard)
├── 04_finetune_3m.py             # Step 3: Finetune on META 3m (baseline)
└── 05_compare_baseline.py        # Step 4: Compare all results
```

## 🚀 Quick Start

### Prerequisites

Ensure you have the required data in `data/raw/prices/`:
- `AAPL_1y.csv` - Source domain training data
- `META_1y.csv` - Target domain training data (1 year)
- `META_3m.csv` - Target domain training data (3 months)
- `META_holdout.csv` - Test data for evaluation

### Running the Baseline

```bash
# 1. Source pretraining (run once, ~30-60 min depending on hardware)
python experiments/02_pretrain_source.py

# 2. Target finetuning - 1y (gold standard)
python experiments/03_finetune_1y.py

# 3. Target finetuning - 3m (baseline to improve)
python experiments/04_finetune_3m.py

# 4. Compare results
python experiments/05_compare_baseline.py
```

## 📊 Expected Results

After running all scripts, you'll have:

### Saved Artifacts (`runs/`)
```
runs/
├── source_AAPL_1y/              # Pretrained source weights (reusable)
│   ├── *_generator.h5
│   ├── *_critic.h5
│   ├── *_scaler_x.joblib
│   ├── *_scaler_y.joblib
│   └── *_training_losses.png
├── finetune_META_1y/            # 1y finetuned weights
└── finetune_META_3m/            # 3m finetuned weights
```

### Evaluation Results (`results/`)
```
results/
├── finetune_META_1y/
│   ├── evaluation_metrics.npz   # All metrics
│   ├── synthetic_returns.npy    # Generated samples
│   └── distribution_comparison.png
└── finetune_META_3m/
    └── ... (same structure)
```

### Comparison Plots (`plots/baseline_comparison/`)
```
plots/baseline_comparison/
├── distribution_comparison_baseline.png  # Main result (like reference plot)
├── stylized_facts_comparison.png
├── acf_comparison.png
├── vol_acf_comparison.png
├── moment_comparison.png
└── baseline_comparison_table.csv
```

## 🎯 Baseline Research Goals

This baseline establishes:

1. **Source Pretrained Model**: AAPL 1y → reusable weights
2. **Gold Standard**: META 1y finetuning → best achievable performance
3. **The Gap**: META 3m finetuning → poor performance with limited data
4. **Motivation**: Show 3m << 1y, justifying need for TL techniques

### Key Metrics (lower is better)

| Metric | 1y (goal) | 3m (baseline) |
|--------|-----------|---------------|
| KS Statistic | ~0.03-0.05 | ~0.10-0.15 |
| Wasserstein | ~0.04-0.06 | ~0.15-0.25 |

**Expected finding**: 3m data produces significantly worse synthetic distributions than 1y.

## 🔬 Future Transfer Learning Experiments

Once baseline is established, implement TL techniques on **3m data only**:

```
experiments/
├── 06_tl_technique_ewc_3m.py         # Elastic Weight Consolidation
├── 07_tl_technique_lwf_3m.py         # Learning Without Forgetting
├── 08_tl_technique_progressive_3m.py # Progressive fine-tuning
└── 09_compare_all_tl.py              # Compare all TL methods
```

Goal: Make 3m + TL approach or match 1y performance.

## ⚙️ Configuration

Edit `experiments/configs/tl_config.py` to modify:

- Training iterations: `TL_SOURCE_ITERATIONS`, `TL_FINETUNE_ITERATIONS`
- Learning rates: `TL_FINETUNE_GENERATOR_LR`, `TL_FINETUNE_CRITIC_LR`
- Evaluation: `TL_N_EVAL_SAMPLES`, `TL_HISTOGRAM_BINS`
- Paths: `TL_RUNS_DIR`, `TL_PLOTS_DIR`, `TL_RESULTS_DIR`

Current settings:
- Source pretraining: **15,000 iterations**
- Target finetuning: **7,500 iterations** (both 1y and 3m for fair comparison)
- Evaluation samples: **10,000** (for smooth distributions)

## 📈 Evaluation Metrics

### Distribution Matching
- **KS Statistic**: Kolmogorov-Smirnov test (how different are distributions?)
- **Wasserstein Distance**: Earth mover's distance (cost to transform one dist to another)

### Moment Matching  
- Mean, Std, Skewness, Kurtosis errors

### Stylized Facts
- **ACF**: Returns should have ~zero autocorrelation
- **Volatility Clustering**: |Returns| show high autocorrelation
- **Heavy Tails**: Financial returns have fat tails

Lower values = better match to real data.

## 🐛 Troubleshooting

### "Source artifacts not found"
Run `02_pretrain_source.py` first.

### "Target data not found"  
Ensure data files exist in `data/raw/prices/`.

### "Holdout data not found"
Add `META_holdout.csv` to evaluate models.

### GPU memory issues
Reduce `TL_N_EVAL_SAMPLES` or evaluation batch size in `tl_trainer.py`.

## 📝 Notes

- **Source pretraining**: Takes longest (~30-60min), but run only once
- **Finetuning**: Faster (~15-30min each), reuses source weights
- **align_distribution=False**: Baseline uses raw generated returns (better for TL research)
- **Reproducibility**: Fixed seeds in config for reproducible results

## 🎓 For Your Thesis/Paper

Use baseline comparison to:
1. Show performance degrades significantly with less data (3m vs 1y)
2. Establish quantitative gap TL needs to close
3. Provide reference plots (especially distribution comparison)
4. Justify need for transfer learning approaches

## 📚 References

Evaluation framework adapted from:
- HMM-WGAN stylized facts analysis
- Financial time series stylized facts literature
