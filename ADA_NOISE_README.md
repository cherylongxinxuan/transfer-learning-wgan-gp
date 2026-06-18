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

## Key Hyperparameters

**ada_p**: Probability of applying noise to each sample
- 0.0: No augmentation (baseline)
- 0.2: 20% of samples get noise
- 0.5: 50% of samples get noise
- 0.8: 80% of samples get noise

**ada_noise**: Standard deviation of Gaussian noise
- 0.01: Very small noise
- 0.05: Small noise
- 0.1: Medium noise
- 0.2: Large noise

## Guidelines

- **Too low p** (< 0.1): Minimal regularization benefit
- **Optimal p** (0.2 - 0.8): Good regularization without destroying signal
- **Too high p** (1.0): Every sample augmented, may lose target signal
- **Too small noise** (< 0.01): Minimal effect
- **Optimal noise** (0.05 - 0.2): Provides regularization without overwhelming
- **Too large noise** (> 0.3): Destroys price signal, confuses learning

## Implementation Details

The augmentation is applied in the `_train_step` method of WGANSimulator:

```python
# During critic training
if self.use_ada:
    # Randomly select which samples to augment
    mask = tf.cast(
        tf.random.uniform((batch_size, 1), 0, 1) < ada_p,
        tf.float32
    )
    # Generate Gaussian noise
    noise = tf.random.normal(shape, stddev=ada_noise) * mask
    # Apply to both real and fake sequences
    real_in = real_sequences + noise
    fake_in = fake_sequences + noise

# Evaluate critic on augmented sequences
real_score = self.c_net(real_in, training=True)
fake_score = self.c_net(fake_in, training=True)
```

## Experiment Scripts

### 10b: Noise Parametr Sweep
Tests 16 configurations across ada_p and ada_noise values.

```bash
python experiments/10b_bestgs_ada_noise_sweep.py
```

Output: `runs/final_shallow_freeze_ada_noise/grid_search_ada_noise_summary.csv`

### 10c: Select Best Configuration
Evaluates all 10b runs and ranks by KS + Wasserstein distance.

```bash
python experiments/10c_select_best_ada_noise.py
```

Output: `runs/best_ada_noise_config.csv` with `best_ada_p` and `best_ada_noise`

## Why This Works

1. **Regularization**: Noise prevents critic from perfectly memorizing real samples
2. **Robustness**: Forces critic to learn robust features, not exploiting overfitting
3. **Signal preservation**: Unlike dropout, noise doesn't remove information, just corrupts
4. **Simple**: No additional networks or complex losses needed
5. **Efficient**: Adds negligible computational cost during training

## Running the Full Experiment

```bash
# 1. Run comprehensive noise sweep
python experiments/10b_bestgs_ada_noise_sweep.py  # ~30-60 mins

# 2. Evaluate and select best
python experiments/10c_select_best_ada_noise.py  # ~10 mins

# 3. Compare with baselines
python experiments/09_compare_baselines_with_best_gs_sf.py
```

## Expected Results

Good noise augmentation typically improves:
- **KS Statistic**: Lower is better (improved distribution match)
- **Wasserstein Distance**: Lower is better (improved sample quality)
- **Generalization**: Better performance on unseen data

Likely optimal ranges:
- **ada_p**: 0.3 - 0.7
- **ada_noise**: 0.05 - 0.15
