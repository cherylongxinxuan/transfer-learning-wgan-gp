# Adversarial Data Augmentation (ADA) via Training-Time Noise Augmentation

## Overview

Adversarial Data Augmentation (ADA) here refers to **training-time augmentation via additive Gaussian noise**. During each training step, Gaussian noise is added to a random fraction of real and fake samples, regularizing the critic and improving generalization.

## The Problem

When finetuning on a small target dataset (e.g., META 3-month = 63 log-returns):
- Limited training samples lead to overfitting
- Critic may overfit to distinguishing limited real samples from generated samples
- Shallow freezing helps but the critic can still memorize

## The Solution: Training-Time Noise Augmentation

Add Gaussian noise to both real and fake samples during training:

1. **Per-sample random decision**: For each sample in a batch, with probability `ada_p`, apply noise
2. **Gaussian noise**: Draw noise from `N(0, ada_noise²)` and add to sample
3. **Applied to both real and fake**: Same noise augmentation applied to real and fake sequences
4. **Regularization effect**: Critic must be robust to noise, improving generalization

## Approach

### Step-by-Step Process

```
1. Load Pretrained Source Model (AAPL 1y)
   ↓
2. For each training step:
   - Generate fake sequences from noise + history
   - With probability ada_p:
     * Draw Gaussian noise ~ N(0, ada_noise²)
     * Add noise to both real and fake batches
   - Evaluate critic on augmented (or original) sequences
   - Train critic and generator as usual
   ↓
3. Finetune on target data (META 3m)
   - Freeze shallow layers (as usual)
   - Use noise augmentation during training
   - Reduces critic overfitting
   ↓
4. Evaluate on holdout
```

## Mathematical Formulation

```
Standard training step:
  real_in = real_sequences
  fake_in = fake_sequences
  critic_loss = E[C(fake_in)] - E[C(real_in)] + λ*GP

With ADA noise augmentation:
  With probability ada_p per sample:
    real_in = real_sequences + N(0, ada_noise²)
    fake_in = fake_sequences + N(0, ada_noise²)
  
  critic_loss = E[C(fake_in)] + E[C(real_in)] + λ*GP
  
  The noise acts as regularization, preventing critic from overfitting
```

## Implementation

### 10a Script Flow

```python
1. Load source pretrained model (AAPL 1y)
2. For each ada_weight in [0.01, 0.02, ..., 1.0]:
   a. Generate M = N × ada_weight synthetic samples
   b. Combine with target data
   c. Finetune on augmented dataset
   d. Save artifacts
```

### Data Augmentation Process (in code)

```python
# Load target training data
target_prices = load_price_data('META_3m.csv')
target_logrets = np.diff(np.log(target_prices))  # Shape: (63,)

# Generate synthetic augmentation
n_synthetic = int(len(target_logrets) * ada_weight)
synthetic_returns = trainer.generate_samples(
    context_prices=target_prices,
    n_samples=n_synthetic
)

# Combine
augmented_returns = np.concatenate([target_logrets, synthetic_returns])
# Shape: (63 + n_synthetic,)

# Finetune on augmented_returns
```

## Why This Works for Transfer Learning

1. **Source knowledge**: Synthetic data still encodes source domain patterns
2. **Regularization**: More samples = harder to overfit
3. **Diversity**: Synthetic samples differ from original, creating richer training distribution
4. **Smooth transition**: Allows gentle adaptation from source to target
5. **Tunable**: `ada_weight` gives control over source-target balance

## Training Flow

```
WGAN Finetuning with ADA:
========================

Load: Pretrained Generator G (trained on AAPL)

For ada_weight in [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.5, 0.75, 1.0]:
  1. Generate n_synthetic = N × ada_weight samples from G
  2. Augment: D_train = [D_target, D_synthetic]
  3. Finetune G on D_train (shallow freeze, 700 iterations)
  4. Save weights and losses
  
Evaluate: Each variant on META holdout

Best: Select ada_weight with lowest KS + Wasserstein
```

## Results to Expect

As ada_weight increases (more synthetic augmentation):

**Good outcome**:
- ✓ Lower KS statistic (better distribution match)
- ✓ Lower Wasserstein distance
- ✓ Better convergence in finetuning
- ✓ More stable training curves

**Bad outcome**:
- ✗ KS/Wasserstein increase (too much synthetic bias)
- ✗ Model overfits to source patterns
- ✗ Loss divergence
- ✗ Generated sequences become unrealistic

Most likely: **Inverted-U curve** where optimal ada_weight gives best performance, with too much/too little augmentation hurting results.

## Grid Search Strategy

**10a: Comprehensive ADA Sweep**
```
ada_weight ∈ [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.5, 0.75, 1.0]
            (9 values covering 1% to 100% augmentation)
```

Tests full range from minimal to heavy augmentation.

**10c: Select Best**
- Evaluates all 9 configurations
- Ranks by KS + Wasserstein
- Identifies optimal augmentation level
- Outputs best ada_weight

**11: Final Runs (Optional)**
- Confirms best ada_weight with multiple seeds
- Creates final evaluation plots

## Comparison: Original vs Augmented

```
Without ADA (ada_weight=0):
  Training: 63 META samples
  Risk: Overfitting
  
With ADA (ada_weight=0.5):
  Training: 63 + (63×0.5) = 94.5 samples
  Benefit: 50% more training data
  Reality: 50% synthetic, but helps regularization
  
With ADA (ada_weight=1.0):
  Training: 63 + 63 = 126 samples
  Benefit: Doubled dataset size
  Trade-off: Now 50% synthetic (source domain)
```

## Key Differences from Standard Finetuning

| Aspect | Standard FT | ADA FT |
|--------|------------|--------|
| Training data | 63 META samples | 63 + synthetic samples |
| Data composition | 100% target | Mixed target + source |
| Finetuning iterations | 700 | 700 (same) |
| Generator changes | Adapt to target | Adapt with regularization |
| Regularization | Shallow freeze | Shallow freeze + data aug |

## Running ADA Experiments

```bash
# Step 1: Comprehensive sweep (9 ada_weight values)
python experiments/10a_bestgs_ada_sweep.py
# Output: runs/final_shallow_freeze_ada/{configs}

# Step 2: Evaluate and select best
python experiments/10c_select_best_ada.py
# Output: runs/best_ada_config.csv with best ada_weight

# Step 3: Analyze results
cat runs/best_ada_config.csv
# → Shows which ada_weight gave best KS/Wasserstein

# Step 4: (Optional) Run final variants with top picks
python experiments/11_bestgs_ada_combo.py
```

## Summary

**Adversarial Data Augmentation (ADA)** expands limited target training data by mixing it with synthetic samples from the source-trained generator. The `ada_weight` parameter controls augmentation strength, allowing systematic exploration of the source-target data trade-off. The comprehensive 9-point sweep in 10a identifies the optimal augmentation level for AAPL→META transfer learning.

