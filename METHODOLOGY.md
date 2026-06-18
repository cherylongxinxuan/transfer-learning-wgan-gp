# WGAN-GP Transfer Learning Experiment Methodology

## Executive Summary

Your experiment tests whether a deep learning model trained on one stock (AAPL) can be *transferred* to generate synthetic price paths for another stock (META) with limited data. You compare two scenarios:
- **1y baseline**: META with full year of data → high-quality synthetic paths
- **3m baseline**: META with only 3 months of data → poor-quality synthetic paths (TL techniques will improve this)

---

## Step-by-Step Pipeline

### PHASE 1: SOURCE DOMAIN PRETRAINING (AAPL 1y)
**Goal**: Learn general patterns of stock price movements from abundant data (AAPL)

#### Data Used:
- **Asset**: AAPL (Apple)
- **Period**: 1 year (252 trading days) ≈ **251 log-returns**
- **Window**: Last 20 historical returns = context for prediction

#### Training Configuration:
```
WGAN_WINDOW_SIZE = 20        # Use last 20 days of returns to predict next 5
HORIZON = 5                  # Predict 5 days ahead
WGAN_BATCH_SIZE = 64         # Process 64 training samples per iteration
WGAN_N_ITERATIONS = 15,000   # Full training schedule (many iterations = good learning)
WGAN_CRITIC_ITERS = 5        # Train critic 5x per generator update (stable learning)
WGAN_CRITIC_LR = 5e-5        # Conservative learning rate for critic
WGAN_GENERATOR_LR = 2e-4     # Higher LR for generator to keep pace
WGAN_Z_DIM = 64              # 64-dimensional latent noise vector
```

#### How Training Sequences Are Created:
```
Log-returns: [r₀, r₁, r₂, ..., r₂₅₀]

For each position i from 20 to 251-5:
  Context window: [r_{i-20}, r_{i-19}, ..., r_{i-1}] (20 returns)
  Target window:  [r_i, r_{i+1}, r_{i+2}, r_{i+3}, r_{i+4}] (5 returns)

Total training samples: 251 - 20 - 5 + 1 = 227 samples per epoch
```

#### What Gets Saved:
- `final_source_AAPL_1y_generator.weights.h5` - Pretrained generator weights
- `final_source_AAPL_1y_critic.weights.h5` - Pretrained critic weights
- `final_source_AAPL_1y_scaler_x.joblib` - Normalizes input (context) windows
- `final_source_AAPL_1y_scaler_y.joblib` - Normalizes output (future returns)
- `final_source_AAPL_1y_losses.npz` - Critic and generator loss curves
- `final_source_AAPL_1y_training_losses.png` - Plot of training curves

---

### PHASE 2A: TARGET DOMAIN FINETUNING - 1Y (META 1y)
**Goal**: Establish "gold standard" performance with sufficient data

#### Data Used:
- **Asset**: META (Meta/Facebook)
- **Period**: 1 year ≈ **251 log-returns**
- **Dataset Size**: Similar to source, so model should perform well

#### Training Configuration:
```
WGAN_WINDOW_SIZE = 20        # Same window size as source (architecture compatibility)
HORIZON = 5                  # Predict 5 days ahead
WGAN_BATCH_SIZE = 64         # Same batch size
WGAN_N_ITERATIONS = 7,500    # SHORTER (half of pretraining - gentler adaptation)
WGAN_CRITIC_ITERS = 3        # FEWER critic updates (lighter training)
WGAN_CRITIC_LR = 1e-5        # MUCH LOWER LR (careful weight adjustment)
WGAN_GENERATOR_LR = 2e-4     # Same generator LR
WGAN_GP_LAMBDA = 5.          # LOWER gradient penalty (less aggressive regularization)
WGAN_Z_DIM = 64              # Same latent dimension
```

#### What Happens:
1. **Load** pretrained weights from source
   ```
   g_net.load_weights('final_source_AAPL_1y_generator.weights.h5')
   c_net.load_weights('final_source_AAPL_1y_critic.weights.h5')
   ```
2. **Fine-tune** on META data (adjust weights slightly to META patterns)
   - Very low learning rates = conservative updates
   - Fewer iterations = don't overfit to limited target data
3. **Save** finetuned artifacts
   ```
   final_finetune_META_1y_generator.weights.h5
   final_finetune_META_1y_critic.weights.h5
   ```

#### Expected Result:
High-quality synthetic returns that match META's distribution well ✓

---

### PHASE 2B: TARGET DOMAIN FINETUNING - 3M (META 3m)
**Goal**: Test model performance with LIMITED data (shows where TL helps)

#### Data Used:
- **Asset**: META (Meta/Facebook)
- **Period**: 3 months ≈ **63 log-returns** (⅓ of 1y)
- **Dataset Size**: VERY LIMITED → model will struggle without TL

#### Training Configuration:
```
WGAN_WINDOW_SIZE = 20        # Same as source (keep architecture same)
HORIZON = 5                  # Predict 5 days ahead
WGAN_BATCH_SIZE = 16         # SMALLER (only ~39 training samples total, can't fit 64)
WGAN_N_ITERATIONS = 7,500    # Same as 1y
WGAN_CRITIC_ITERS = 3        # Same as 1y
WGAN_CRITIC_LR = 8e-6        # EVEN LOWER (extra-careful with tiny dataset)
WGAN_GENERATOR_LR = 1.5e-4   # LOWER than 1y (prevent overfitting to 39 samples)
WGAN_GP_LAMBDA = 5.          # Same as 1y
WGAN_Z_DIM = 64              # Same latent dimension
```

#### Available Training Data:
```
With 63 log-returns, window=20, horizon=5:
Number of training samples = 63 - 20 - 5 + 1 = 39 samples

These are stretched across 7,500 iterations with batch size 16:
Epochs per iteration ≈ 16/39 ≈ 0.41 → goes through data 7,500×0.41 ≈ 3,000× per training
```

#### What Happens:
1. Load pretrained weights (same as 1y)
2. Attempt to fine-tune on 39 training samples (very difficult!)
3. Model will overfit, produce low-quality synthetic returns
4. **This is the "baseline" showing the problem TL solves**

#### Expected Result:
Poor-quality synthetic returns (KS statistic ~0.15-0.20) ✗
*Future TL techniques will improve this to match 1y performance*

---

## PHASE 3: EVALUATION & COMPARISON

### How Many Synthetic Samples Are Generated?

#### Configuration:
```python
TL_N_EVAL_SAMPLES = 10,000  # Generate 10,000 synthetic paths for evaluation
```

### Generation Process Explained (Step-by-Step):

**Step 1: Extract Historical Context Windows**
```
Given TARGET holdout prices: [p₀, p₁, p₂, ..., p_T]
Convert to log-returns: [r₀, r₁, r₂, ..., r_{T-1}]

Extract ALL possible context windows:
  Window 1: [r₀, r₁, ..., r₁₉] → predict [r₂₀, r₂₁, r₂₂, r₂₃, r₂₄]
  Window 2: [r₁, r₂, ..., r₂₀] → predict [r₂₁, r₂₂, r₂₃, r₂₄, r₂₅]
  ...
  Window N: [r_{T-21}, ..., r_{T-1}] → predict [r_T, r_{T+1}, ...]

For META 1y (251 returns):
  Num windows = 251 - 20 - 5 + 1 = 227 possible contexts

For META 3m (63 returns):
  Num windows = 63 - 20 - 5 + 1 = 39 possible contexts
```

**Step 2: Normalize Context Windows**
```python
# Use the scaler_x from training to normalize
x_norm = scaler_x.transform(all_context_windows)
# Shape: (N_contexts, 20)
```

**Step 3: Smart Sampling Strategy**
```python
TL_N_EVAL_SAMPLES = 10,000
N_CONTEXTS = min(1000, len(context_windows))  # Use up to 1,000 diverse contexts

# To generate 10,000 samples from N_CONTEXTS contexts:
n_samples_per_context = 10,000 / N_CONTEXTS

For 227 contexts (1y case):
  n_samples_per_context = 10,000 / 227 ≈ 44 samples per context
  Total: 227 contexts × 44 samples = 9,988 ≈ 10,000 ✓

For 39 contexts (3m case):
  n_samples_per_context = 10,000 / 39 ≈ 256 samples per context
  Total: 39 contexts × 256 samples = 9,984 ≈ 10,000 ✓

For large datasets (1000+ contexts):
  Use only 1,000 contexts to avoid redundancy
  n_samples_per_context = 10,000 / 1,000 = 10
```

**Step 4: Generate Synthetic Returns**
```
For each round of generation:
  For each of the N_CONTEXTS windows:
    - Draw fresh random noise: Z ~ N(0,1) of size (1, 64)
    - Generator forward pass:
      synthetic_return = G(context, noise)
      Shape: (1, 5)  ← 5-day returns!
    - Inverse normalization:
      actual_return = scaler_y.inverse_transform(synthetic_return)

  Repeat multiple times to get 10,000 total samples
```

### What Gets Evaluated:

For **both 1y and 3m** finetuned models, you generate 10,000 synthetic paths and compare to **META holdout test data**:

#### 1. **Distribution Matching** (lower is better)
```
KS Statistic:          Compare CDFs of real vs synthetic
Wasserstein Distance:  Optimal transport distance between distributions
Mean Error:            |E[synthetic] - E[real]|
Std Error:             |σ[synthetic] - σ[real]|
```

#### 2. **Temporal Structure** (lower is better)
```
ACF MAE:      Mean abs error in autocorrelation function
              (Real returns have ~0 ACF, as they should be efficient)
Vol ACF MAE:  ACF of absolute returns capturing volatility clustering
              (Real markets show high autocorr in vol)
```

#### 3. **Moment Matching** (lower is better)
```
Skewness Error:  |skew[synthetic] - skew[real]|
Kurtosis Error:  |kurt[synthetic] - kurt[real]|
                 (Financial returns have fat tails, high kurtosis)
```

#### 4. **Weight Changes** (adaptation diagnostic)
```
L2 norm of weight differences per layer
Percentage change in weight magnitudes
  → Shows degree of adaptation during finetuning
  → 1y data allows more adaptation than 3m
```

#### 5. **Training Curves**
```
Critic loss curve:      Should oscillate, trend downward
Generator loss curve:   Should decrease as model improves
  → Shows convergence behavior
  → 1y converges smoothly, 3m converges noisily
```

---

## Key Parameters Explained

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `WGAN_WINDOW_SIZE` | 20 | Use last 20 days of returns to make predictions |
| `HORIZON` | 5 | Predict 5 days into the future |
| `WGAN_Z_DIM` | 64 | Latent noise has 64 dimensions (model's "creativity") |
| `WGAN_BATCH_SIZE` | 64 (1y), 16 (3m) | Process 64/16 samples per training step |
| `WGAN_N_ITERATIONS` | 15,000 (pretrain), 7,500 (finetune) | How many training steps to run |
| `WGAN_CRITIC_ITERS` | 5 (pretrain), 3 (finetune) | Train critic this many times per generator update |
| `WGAN_CRITIC_LR` | 5e-5 (pretrain), 1e-5 (1y), 8e-6 (3m) | Learning rate (smaller = more conservative) |
| `WGAN_GENERATOR_LR` | 2e-4 (pretrain/1y), 1.5e-4 (3m) | Generator learning rate |
| `WGAN_GP_LAMBDA` | 10 (pretrain), 5 (finetune) | Gradient penalty strength |
| `TL_N_EVAL_SAMPLES` | 10,000 | Generate 10,000 synthetic paths for evaluation |

---

## The Generator Network (How Prediction Works)

### Architecture:
```
INPUT: Last 20 days of returns + 64-dim random noise
  │
  ├─→ [CNN Branch 1: kernels=(3,3)]     ─→ Global Max Pool
  ├─→ [CNN Branch 2: kernels=(5,5)]     ─→ Global Max Pool
  └─→ [CNN Branch 3: kernels=(7,7)]     ─→ Global Max Pool
       │
       └─→ Concatenate (192 features)
  
  + Noise expansion via Dense(128→64)
  
  ├─→ Dense(512, ReLU) → BatchNorm → Dropout
  ├─→ Dense(256, ReLU) → BatchNorm → Dropout
  ├─→ Dense(128, ReLU) → BatchNorm
  ├─→ Dense(64, ReLU)
  └─→ Dense(5, Linear)   ← OUTPUT: 5-day returns!

Total trainable parameters: ~400K
```

### How Prediction Happens:

```python
# Input: historical context + noise
context = [r₋₁₉, r₋₁₈, ..., r₋₁, r₀]  # Last 20 days
noise = [z₁, z₂, ..., z₆₄]              # Random latent vector

# CNN feature extraction from context (parallel branches at different scales)
features_short = CNN_3x3(context)     # Short-term patterns
features_medium = CNN_5x5(context)    # Medium-term patterns  
features_long = CNN_7x7(context)      # Long-term patterns

# Noise expansion
noise_features = Dense(noise)

# Combine all features
combined = concatenate([features_short, features_medium, features_long, noise_features])

# Prediction network
h = Dense(512)(combined)
h = ReLU(h) + BatchNorm(h)
h = Dropout(h)
h = Dense(256)(h)
h = ReLU(h) + BatchNorm(h)
h = Dropout(h)
h = Dense(128)(h)
h = ReLU(h)
h = Dense(64)(h)
h = ReLU(h)

# Final prediction
output = Dense(5, linear)(h)  # [r₁, r₂, r₃, r₄, r₅]

return output  → These are normalized returns!
                  (Must apply scaler_y.inverse_transform() to get actual returns)
```

### Why CNN?
- Different kernel sizes capture patterns at multiple time scales
- Conv1D naturally captures temporal dependencies
- Global pooling aggregates information without losing structure

---

## The Critic Network (How Discrimination Works)

### Architecture:
```
INPUT: Concatenated sequence [20 historical returns] + [5 future returns]
       Total: 25 time steps
  │
  ├─→ Conv1D(128, kernel=7) → LeakyReLU → Dropout
  ├─→ Conv1D(128, kernel=5) → LeakyReLU → Dropout
  ├─→ Conv1D(256, kernel=5) → LeakyReLU
  ├─→ Conv1D(128, kernel=3) → LeakyReLU → Dropout
  ├─→ Conv1D(64, kernel=3) → LeakyReLU
  │
  ├─→ [GlobalMaxPool] + [GlobalAvgPool] → Concatenate
  │
  ├─→ Dense(256) → LeakyReLU → Dropout
  ├─→ Dense(128) → LeakyReLU → Dropout
  ├─→ Dense(64) → LeakyReLU
  └─→ Dense(1, Linear)   ← OUTPUT: "Realness score"

Total trainable parameters: ~200K
```

### How Discrimination Works:

```python
# Input: sequence of returns
sequence = [r₋₁₉, ..., r₀, r₁, ..., r₅]  # 25 returns total

# CNN feature extraction at multiple scales
features = Conv1D(multiple_kernels)(sequence)

# Rich representation via pooling
features_max = GlobalMaxPool(features)    # "Peaks" of sequence
features_avg = GlobalAvgPool(features)    # "Average" pattern
features = concatenate([features_max, features_avg])

# Classification network
h = Dense(256)(features)
h = LeakyReLU(h, alpha=0.2)
h = Dropout(h, rate=0.4)
h = Dense(128)(h)
h = LeakyReLU(h, alpha=0.2)
h = Dropout(h, rate=0.4)
h = Dense(64)(h)
h = LeakyReLU(h, alpha=0.2)

# Final judgment
score = Dense(1, linear)(h)  # Single real number

return score  # Positive = real, Negative = fake
```

### Why WGAN-GP?

**Wasserstein GAN with Gradient Penalty** is better than standard GANs because:
1. **Wasserstein distance** = true measure of distribution similarity (no mode collapse)
2. **Gradient penalty** = enforces Lipschitz constraint (stable training)
3. **Results**: Smooth training curves, consistent sample quality

---

## Training Dynamics: Generator vs Critic

### The Adversarial Game:

**Round N:**

1. **Critic Update** (do this 3-5 times):
   ```
   Draw batch of real sequences from training data
   Generate fake sequences using generator
   
   Critic loss:
     L = E[C(fake)] - E[C(real)] + λ·GP
   
   Goal: Maximize this (make real_score >> fake_score)
   (Optimizer minimizes, so using negative in code)
   ```

2. **Generator Update** (do this once):
   ```
   Generate fake sequences
   
   Generator loss:
     L = -E[C(fake)]
   
   Goal: Minimize this (fool critic into thinking fake=real)
   ```

### Result:
- **Early iterations**: Critic easily distinguishes fake from real
- **Mid iterations**: Critic and generator trade blows
- **Late iterations**: Generator produces distributions critic can't distinguish
- **Competition drives both toward better performance**

---

## Expected Results

### 1Y Baseline (Plenty of Data):
```
KS Statistic:      ~0.06-0.08  (excellent match)
Wasserstein:       ~0.01       (very close distributions)
Mean Error:        <0.0001     (means match perfectly)
Std Error:         <0.0005     (volatilities match)
ACF MAE:           ~0.03       (temporal structure matched)
Vol ACF MAE:       ~0.04       (volatility clustering matched)
Weight Adaptation: ~5-10% L2 change per layer
```

### 3M Baseline (Limited Data):
```
KS Statistic:      ~0.15-0.20  (poor match)
Wasserstein:       ~0.04-0.05  (distributions distant)
Mean Error:        ~0.0005     (bias in mean)
Std Error:         ~0.001-0.002 (biased volatility)
ACF MAE:           ~0.08       (temporal structure wrong)
Vol ACF MAE:       ~0.12       (volatility clustering wrong)
Weight Adaptation: ~20-30% L2 change per layer (overfitting)
```

---

## Key Takeaways

✓ **Pretraining** on abundant source data (AAPL 1y, 251 returns)
  ↓
✓ **Transfer** weights to target domain (META)
  ↓
✓ **Finetune** on target data:
  - **1y data**: Model adapts conservatively, produces good distributions
  - **3m data**: Model struggles with 39 training samples, poor quality
  ↓  
✓ **Evaluation**: Generate 10,000 synthetic paths, compare to holdout using 6+ metrics
  ↓
✓ **Conclusion**: TL on 3m data should bridge the gap from 0.15-0.20 KS down toward 0.06-0.08
