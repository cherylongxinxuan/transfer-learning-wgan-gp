# Rolling-Window Temporal Transfer (Expansion 2)

## Overview

The original study only ever transfers across **assets** (AAPL source -> META target), at one
fixed point in time. This expansion asks a different question: instead of (or alongside)
transferring across assets, can a model transfer across **time** -- updating itself week by week
as new data arrives, the way a real deployed simulator would have to?

This was proposed by the user's professor as a rolling-window ensemble: each week, both the AAPL
source model and the META target model update on the newest week of data (dropping the oldest),
and the META update is built from an **ensemble** of the freshly-updated AAPL model and the
previous week's META model. The open question the professor flagged: *how do you actually combine
two GAN's worth of weights?*

## The Problem

Two things need testing, not just one:
1. Does updating a model incrementally, week over week ("rolling"), help at all, compared to a
   static model trained once and never touched again?
2. Does folding in a freshly-updated *source-domain* model at every roll (the professor's actual
   proposal) add anything beyond just rolling the target model forward on its own?

Conflating these two questions would make it impossible to tell whether any observed improvement
comes from the rolling itself or from the cross-asset ensembling specifically.

## The Design: 5 Conditions

| # | Condition | Rolls? | Uses AAPL? |
|---|---|---|---|
| 1 | `meta_only_rolling` | Yes | Never (native META-only pretrain, no spatial transfer at all) |
| 2 | `static_spatial_baseline` | No | Once (existing `final_finetune_META_3m`, unchanged) |
| 3 | `temporal_only_rolling` | Yes | Once, as the starting point only (existing `final_finetune_META_1y`) |
| 4 | `combined_l2sp` | Yes | Every roll, via an **L2-SP anchor** |
| 5 | `combined_weight_avg` | Yes | Every roll, via **weight-space averaging** |

Conditions 4 and 5 are both attempts at the professor's design, answering the "how to combine"
question two different ways (see below) -- both were cheap enough to build, so both were built
rather than picking one.

## Rolling mechanics

- **13-week training window per roll, 1-week step, 8 rolls** (2 months of walk-forward backtest).
  13 weeks matches the existing 3-month low-data regime's span, so results are directly comparable
  to the original study's baseline.
- Each roll drops the oldest week and adds the newest, then retrains for a **short burst** (300
  iterations by default -- not a full 7,500+ iteration retrain).
- Roll 7 (the last one) ends exactly at the original study's 2022-10-01 split date, so its
  one-week-ahead evaluation slice falls inside the existing holdout period -- directly comparable
  to the original static baseline's evaluation point.
- Each roll is scored against its own one-week-ahead holdout (the 7 days immediately after that
  roll's training window), using the roll's own training window as generation context -- same
  convention as the rest of the study.

## The combination methods

**L2-SP anchor (condition 4).** Rather than literally merging two models, this keeps the previous
week's META model as the actual training starting point, but adds a penalty term to the generator
loss that pulls its weights toward the freshly-updated AAPL model:

```
g_loss = -E[critic(fake)] + l2sp_lambda * sum((meta_weights - aapl_anchor_weights)^2)
```

This reframes "combine two models" as "one model, plus a regularizer toward a second one" --
better-grounded in the transfer-learning literature (Li et al., 2018) than literally averaging
unrelated parameters, and it keeps the WGAN-GP training dynamics intact (it's still one model
training normally).

**Weight averaging / "model soup" (condition 5).** The more literal reading of "ensemble the two
models": average the AAPL and META generators' weights element-wise before continuing training.

```
combined_weights = 0.5 * aapl_weights + 0.5 * meta_weights
```

Simpler, and a closer match to what "ensemble" usually means, but a less theoretically justified
thing to do to two models that were trained on related-but-different data.

Both variants reuse the *same* rolling AAPL update each week (computed once, not duplicated),
since which combination method is used for META doesn't change how AAPL itself gets rolled
forward.

## Preventing catastrophic forgetting in the rolling AAPL updates

Repeated small weekly updates to the AAPL model risk drifting away from its original, stable,
full-year-pretrained structure. The same L2-SP mechanism built for the combination step doubles as
the fix here too -- one mechanism, two uses.

## Running it

```bash
# One-time: download the rolling price data (AAPL + META, 8 rolls each)
python experiments/00_prepare_data.py --rolling

# Pilot first (cheap, no combination logic): conditions 1-2, 2 rolls only
python experiments/30_train_temporal_rolling.py --conditions 1,2 --rolls 2

# Full run, once the pilot looks sane
python experiments/30_train_temporal_rolling.py

# Compare: summary table + per-roll trend plots + paired Wilcoxon tests
python experiments/31_compare_temporal_rolling.py
```

`30_train_temporal_rolling.py` accumulates results incrementally in
`results/temporal_transfer/all_conditions_per_roll_results.csv` -- running a subset of conditions
now and the rest later merges rather than overwrites.

## What this doesn't answer (yet)

Output-space/mixture-of-generators ensembling (sampling from both generators and combining
synthetic paths, rather than combining weights) remains a stretch goal, only worth building if
both (4) and (5) underperform the controls -- not implemented here.

## References

- Li, X., Grandvalet, Y., & Davoine, F. (2018). *Explicit Inductive Bias for Transfer Learning
  with Convolutional Networks* (L2-SP). ICML.
- Wortsman, M. et al. (2022). *Model Soups: Averaging Weights of Multiple Fine-tuned Models
  Improves Accuracy Without Increasing Inference Time*. ICML.
- Izmailov, P. et al. (2018). *Averaging Weights Leads to Wider Optima and Better Generalization*
  (Stochastic Weight Averaging). UAI.
- Kirkpatrick, J. et al. (2017). *Overcoming Catastrophic Forgetting in Neural Networks* (EWC).
  PNAS. (Alternative to L2-SP for the AAPL rolling update if uniform anchoring proves too rigid.)
- Tolstikhin, I. et al. (2017). *AdaGAN: Boosting Generative Models*. NeurIPS. (Relevant if the
  output-space mixture-of-generators stretch goal is pursued later.)
