# Shallow Freeze Transfer Learning (final/shallow-freeze branch)

## What Was Implemented

### 1. Main Script: `experiments/06_shallow_freeze.py`

Comprehensive grid search and evaluation for shallow-freeze transfer learning with 4 variants:

**4 Variants Tested:**
1. **Baseline** - Shallow freeze + grid search
2. **+ ADA** - Add adversarial domain adaptation
3. **+ Weaker Critic** - Reduce critic capacity (hidden_dim=64)
4. **+ ADA + Weaker Critic** - Combine all strategies

**Grid Search Parameters:**
- **Freeze modes**: `none`, `all-but-last`, `all-but-2`, layer 0, 1, 2
- **Learning rates**: `1e-5`, `5e-5`, `1e-4`
- **For ADA**: `ada_weight = 0.5`
- **For weaker critic**: `critic_hidden_dim = 64`

**Outputs:**
```
results/exp_shallow_freeze_final/
├── grid_search_baseline/
│   └── grid_search_results.csv          # All configurations tested
├── grid_search_ada/
├── grid_search_weaker_critic/
├── grid_search_ada_weaker/
├── comparison_plots/
│   ├── distribution_comparison.png      # Histograms
│   ├── distribution_kde.png             # KDE curves
│   ├── stylized_facts.png               # KS, Wasserstein, ACF, etc.
│   ├── acf_comparison.png               # Temporal structure
│   └── moment_comparison.png            # Mean, std, skew, kurtosis
├── shallow_freeze_summary.csv           # Final comparison table
└── shallow_freeze_grid_search.json      # Detailed results
```

### 2. TLTrainer Additions: `experiments/utils/tl_trainer.py`

**New Method:** `finetune_target_shallow_freeze()`
- Loads source pretrained weights (NO REINITIALIZATION)
- Freezes selected layers by setting `layer.trainable = False`
- Custom learning rate support
- Supports optional ADA and weaker critic variations

**Key Feature:** Only unfrozen layers are trained, frozen layers keep their weights fixed

**Helper Method:** `_compute_freeze_index()`
- Translates freeze modes to layer indices
- Ensures no reinitialization of frozen layers

## How to Use

```bash
# Run the full grid search and evaluation
python experiments/06_shallow_freeze.py
```

This will:
1. **Grid search** all configurations of all 4 variants
2. **Train** best performing configuration for each variant
3. **Evaluate** against baselines (1y, 3m)
4. **Generate** comparison plots and metrics tables

## Expected Results

The script will show:
- Best KS statistic for each variant
- Comparison with 1y baseline (gold standard)
- Comparison with 3m baseline (limited data)
- Visualization of improvements in distribution matching

## Key Design Choices

✅ **No Reinitialization**
- Source weights loaded and frozen layers preserved
- Only gradient updates on unfrozen layers

✅ **Layer Freezing Strategy**
- Early layers (generic features) frozen
- Later layers (domain-specific) trainable
- Acts as regularization for small dataset (63 returns)

✅ **Grid Search Design**
- Systematic search over freeze depth + learning rate
- Best configuration selected by KS statistic (lower = better)
- Results saved for reproducibility

✅ **4 Variants for Comparison**
- Baseline: Just shallow freeze
- ADA: Add adversarial adaptation
- Weaker Critic: Reduce overfitting
- Combined: Best of both strategies

## Next Steps

1. **Analyze Results**
   - Which variant performs best?
   - How much improvement over 3m baseline?
   - How close to 1y baseline?

2. **Detailed Analysis**
   - Check weight changes for each variant
   - Examine training curves
   - Compare moment matching improvements

3. **Further Refinement**
   - Use best variant as baseline
   - Try additional strategies (e.g., progressive unfreezing)
   - Fine-tune hyperparameters of best variant

## File Structure

```
final/shallow-freeze branch:
├── experiments/
│   ├── 06_shallow_freeze.py             ✨ NEW
│   └── utils/
│       └── tl_trainer.py                ✨ UPDATED
├── results/
│   └── exp_shallow_freeze_final/        📊 Output directory
└── SHALLOW_FREEZE_README.md             📝 This file
```

## Technical Details

### Freeze Mode Legend
- `none`: Don't freeze any layers
- `all-but-last`: Freeze all except output layer
- `all-but-2`: Freeze all except last 2 layers  
- `0`, `1`, `2`: Freeze layers 0-N, keep N+1 onwards trainable

### Why Shallow Freeze?
- **Limited data**: 3m has only ~63 returns for training
- **Transfer learning**: Early CNN layers learn general patterns from AAPL
- **Domain adaptation**: Later layers adapt to META distribution
- **Regularization**: Frozen layers act as implicit regularization

### ADA (Adversarial Domain Adaptation)
- Adds domain discriminator during training
- Encourages generator to produce domain-invariant features
- Weight controls tradeoff between matching and domain adaptation

### Weaker Critic
- Reduces critic capacity (64 hidden instead of 128/256)
- Prevents critic from overfitting on small dataset
- Makes training more stable

