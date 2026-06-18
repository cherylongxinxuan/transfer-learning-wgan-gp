# Ranking Score System Explanation

## Overview

The overall score is a normalized metric that ranks models by how well their generated samples match the real data distribution. **Lower score = better model.**

---

## The 6 Metrics

Each model is evaluated on 6 different metrics that capture different aspects of distribution quality:

### 1. KS Statistic (Kolmogorov-Smirnov)
- **Measures:** Maximum difference between two cumulative distributions
- **Range:** 0 to 1 (0 = identical, 1 = completely different)
- **Target:** 0.1 (good distribution match)
- **Interpretation:** How well do synthetic returns match real returns across the entire distribution?
- **Good value:** < 0.1 means excellent match

### 2. Wasserstein Distance
- **Measures:** Minimum transport cost to transform one distribution to another (Earth Mover's Distance)
- **Range:** 0 to ∞ (0 = identical)
- **Target:** 0.05 (optimal transport cost)
- **Interpretation:** How much "work" is needed to transform synthetic distribution to real distribution?
- **Good value:** < 0.05 means distributions are very similar

### 3. Mean Error
- **Measures:** |synthetic_mean - real_mean|
- **Range:** 0 to ∞ (0 = perfect mean)
- **Target:** 0.01 (mean close to true mean)
- **Interpretation:** Does the generator capture the average return correctly?
- **Good value:** < 0.01 means synthetic mean matches real mean

### 4. Std Error (Volatility Error)
- **Measures:** |synthetic_std - real_std|
- **Range:** 0 to ∞ (0 = perfect volatility)
- **Target:** 0.02 (volatility close to true volatility)
- **Interpretation:** Does the generator capture volatility correctly?
- **Good value:** < 0.02 means synthetic volatility matches real volatility

### 5. ACF MAE (Autocorrelation Function Mean Absolute Error)
- **Measures:** Average absolute difference between ACF of synthetic vs real returns
- **Range:** 0 to ∞ (0 = perfect ACF match)
- **Target:** 0.05 (ACF lags match)
- **Interpretation:** Does the generator capture temporal dependencies (memory effects)?
- **Good value:** < 0.05 means autocorrelation structure is preserved

### 6. Vol ACF MAE (Volatility ACF MAE)
- **Measures:** ACF MAE for squared returns (volatility clustering)
- **Range:** 0 to ∞ (0 = perfect vol ACF match)
- **Target:** 0.05 (volatility autocorrelation matches)
- **Interpretation:** Does the generator capture volatility clustering patterns?
- **Good value:** < 0.05 means volatility clustering is realistic

---

## Scoring Algorithm

### Step 1: Normalize Each Metric to Target Value

Each metric is normalized relative to its target threshold:

```
normalized_score = actual_metric_value / target_value
```

**Example for KS Statistic:**
- If actual KS = 0.08 and target = 0.1
- normalized_score = 0.08 / 0.1 = 0.8 (80% of target distance)

**Over-performance cap at 1.0:**
- If actual KS = 0.02 and target = 0.1
- normalized_score = min(0.02/0.1, 1.0) = 0.2 (excellent, but capped)
- This prevents one excellent metric from dominating the score

### Step 2: Average All 6 Normalized Scores

```
overall_score = (score_KS + score_WD + score_ME + score_SE + score_ACF + score_VOL_ACF) / 6
```

**Range:** 0 to 1+ (lower is better)
- **0.0:** Perfect on all metrics (impossible in practice)
- **0.5:** On average, 50% of target quality
- **1.0:** On average, at target quality
- **1.5+:** Far from targets on most metrics

---

## Concrete Example

### Configuration: ADA (p=0.5, noise=0.1)

**Raw Metrics:**
```
KS Statistic:     0.06     (target: 0.1)
Wasserstein:      0.03     (target: 0.05)
Mean Error:       0.008    (target: 0.01)
Std Error:        0.015    (target: 0.02)
ACF MAE:          0.04     (target: 0.05)
Vol ACF MAE:      0.045    (target: 0.05)
```

**Normalized Scores:**
```
KS:       0.06 / 0.1   = 0.60
WD:       0.03 / 0.05  = 0.60
ME:       0.008 / 0.01 = 0.80
SE:       0.015 / 0.02 = 0.75
ACF:      0.04 / 0.05  = 0.80
Vol_ACF:  0.045 / 0.05 = 0.90
```

**Overall Score:**
```
(0.60 + 0.60 + 0.80 + 0.75 + 0.80 + 0.90) / 6 = 4.45 / 6 = 0.742
```

**Interpretation:** 
A score of 0.742 means this configuration is, on average, 74% of the way to target quality. To improve, we'd want metrics closer to or below their targets.

---

## Score Interpretation Guide

| Score Range | Quality | Meaning |
|-----------|---------|---------|
| 0.0 - 0.3 | **Excellent** | Beating or at targets on all metrics |
| 0.3 - 0.5 | **Very Good** | 30-50% of target distance on average |
| 0.5 - 0.7 | **Good** | 50-70% of target distance on average |
| 0.7 - 0.9 | **Fair** | 70-90% of target distance on average |
| 0.9+ | **Poor** | Far from targets on most metrics |

---

## Why This Scoring System?

### 1. **Equal Weighting**
Each of the 6 metrics gets equal importance. No single metric dominates (e.g., KS doesn't outweigh ACF). This ensures balanced quality across all dimensions.

### 2. **Target-Based**
Targets are realistic, hard-coded thresholds representing "good" performance. This makes scores interpretable across different experiments and different time periods.

### 3. **Normalized**
Converts all metrics to 0-1 scale for comparability:
- KS ranges from 0-1 naturally
- Wasserstein can be any value (0 to infinity)
- Normalization makes them comparable

### 4. **Balanced**
Caps at 1.0 to reward over-performance without double-counting:
- If KS = 0.05 (very good), score = 0.5, not "infinite good"
- Prevents one excellent metric from swamping others
- Encourages balanced improvement

### 5. **Lower Is Better**
Minimization is the standard optimization direction:
- Easier to understand and optimize
- `min(0.1, 0.2, 0.15)` is clearer than `max` versions
- Aligns with machine learning conventions

---

## Using the Ranking System

### When Comparing Two Configurations

**Config A: ADA (p=0.5, noise=0.1) → Score: 0.542**
**Config B: ADA (p=0.2, noise=0.05) → Score: 0.687**

Config A is better because it has a lower score (0.542 < 0.687).

### When Interpreting Individual Metrics

Even if overall scores are similar, check individual metrics:
- Config A: Good KS (0.06) but poor Wasserstein (0.12)
- Config B: Okay KS (0.08) but good Wasserstein (0.04)

Choose based on which aspects matter most for your use case.

### When Tracking Improvement

```
Baseline (no augmentation):  overall_score = 0.847
After ADA tuning:            overall_score = 0.542
Improvement:                 (0.847 - 0.542) / 0.847 = 36% better
```

---

## Example: Full Rankings Output

```
Rank  Model                     Overall Score  KS      Wasserstein  Mean Error
──────────────────────────────────────────────────────────────────────────────
1.    ADA (p=0.5, noise=0.10)      0.542     0.0621    0.0341     0.0089
2.    ADA (p=0.5, noise=0.15)      0.558     0.0745    0.0382     0.0106
3.    ADA (p=0.5, noise=0.05)      0.601     0.0892    0.0431     0.0125
4.    ADA (p=0.8, noise=0.10)      0.623     0.1034    0.0512     0.0147
5.    ADA (p=0.2, noise=0.10)      0.687     0.1248    0.0623     0.0189
...
16.   ADA (p=0.0, noise=0.0)       0.847     0.1563    0.0891     0.0287
```

The #1 configuration (p=0.5, noise=0.10) with score 0.542 indicates the best combination of noise augmentation parameters. The baseline (p=0.0, noise=0.0) with score 0.847 shows that ADA noise augmentation improves performance significantly.

---

## Links to Ranking Scripts

- **Full Shallow-Freeze Grid Search:** [08_grid_search_ranking.py](experiments/08_grid_search_ranking.py)
- **ADA Noise Sweep Ranking:** [10d_ada_noise_ranking.py](experiments/10d_ada_noise_ranking.py)

Both scripts use this same scoring methodology to provide objective, comparable rankings across configurations.
