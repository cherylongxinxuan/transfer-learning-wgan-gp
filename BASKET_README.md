# Multi-Stock Pretrained Source (Expansion 3)

## Overview

The rest of this study pretrains on a single source asset (AAPL) before transferring to META.
This expansion asks: does pretraining on a **basket** of several source stocks give META a better
starting point than one source stock alone -- and does it let META reach the same generative
quality with **less** target data?

## The Design: 3 Conditions

| # | Condition | Source | New pretrain? |
|---|---|---|---|
| 1 | `single_source_aapl` | AAPL only (today's method) | No -- reuses the existing pretrained checkpoint |
| 2 | `basket_homogeneous` | AAPL, MSFT, GOOGL, AMZN, NVDA | Yes |
| 3 | `basket_mixed` | AAPL, MSFT, GOOGL, AMZN, **XOM** | Yes |

Conditions 2 and 3 are deliberately the **same size** (5 tickers) -- only the last slot changes
from an in-sector stock (NVDA) to an out-of-sector one (XOM). This isolates *composition* from
*size*: any difference between them is attributable to swapping in a dissimilar stock, not to
having more or fewer tickers.

## Pooling mechanism

Naive pooling, not per-ticker conditioning: `WGANSimulator.train_multi_source()` builds sliding
`(x, y)` windows from every basket ticker's log-returns, concatenates them into one pooled
dataset, fits `scaler_x`/`scaler_y` once on the pooled set, then trains exactly like the existing
`train()` always has. No architecture changes -- the generator/critic don't know which ticker a
given training window came from. This mirrors how real multi-instrument foundation models (e.g.
Kronos) are pretrained on a blend of instruments.

## Techniques and hyperparameters

All 4 techniques studied elsewhere -- plain fine-tuning, Shallow-Freeze, Progressive Unfreezing,
Reinit-Last-K -- reusing the exact same best hyperparameters already found by the original grid
searches (same fixed-recipe approach as Expansion 2, not a fresh grid search per basket):

| Technique | Hyperparameters |
|---|---|
| plain | full fine-tune |
| SF | `freeze_mode=13, learning_rate=1e-4` |
| PU | `n_unfreeze_steps=2, learning_rate=1e-4` |
| RK | `k=4, gen_lr=1e-5` |

## Data amounts: 1y and 3m only

9-month and 6-month META data is downloaded (part of the original study) but has never actually
been used -- no `finetune_9m_config.py`/`finetune_6m_config.py` exist anywhere in this codebase,
only `finetune_1y_config.py` and `finetune_3m_config.py` do (each with its own hand-tuned learning
rate). Rather than inventing untested hyperparameters for 9m/6m, this expansion scopes to the two
data amounts with real, previously-validated configs. This still answers the core question: does
`basket_homogeneous` at 3-month data close the gap to `single_source_aapl` at 1-year data?

## A pre-existing bug this expansion works around

`02_finetune_baseline.py` (part of the original study, unrelated to this expansion) sets
`sys.modules['config']` to the 3-month config once, before `TLTrainer` is ever imported.
`TLTrainer.finetune_target()` (the plain fine-tuning method) has no `learning_rate` parameter --
it reads `WGAN_GENERATOR_LR`/`WGAN_CRITIC_LR` straight from that module-level binding, which stays
fixed to the 3-month config's values for the rest of the process. So the existing "1-year"
baseline checkpoint was actually trained with the 3-month config's (lower) learning rate, not its
own tuned value.

This doesn't affect SF/PU/RK (they all take `learning_rate` as an explicit parameter) or the
existing 3-month baseline -- only the existing plain/1-year checkpoint. Rather than reuse that
checkpoint as-is (which would bias this comparison), `41_finetune_from_basket.py` re-trains it
fresh with the correct learning rate (see `_finetune_plain()`'s docstring in that file). Nothing
in the original study's own files or reported results is touched.

## What's reused vs. newly trained

Only `single_source_aapl` has any pre-existing checkpoints, and even then, only the 3-month ones:

| Cell | Status |
|---|---|
| `single_source_aapl` / plain,sf,pu,rk / 3m | Reused unchanged |
| `single_source_aapl` / plain,sf,pu,rk / 1y | New (no 1-year SF/PU/RK checkpoint has ever existed; plain/1y re-run per the bug above) |
| `basket_homogeneous` / all 4 techniques / both amounts | New |
| `basket_mixed` / all 4 techniques / both amounts | New |

20 of the 24 total cells are genuinely new work; 4 are reused.

## Running it

```bash
# One-time: download AAPL/META (if not already) and the basket tickers
python experiments/00_prepare_data.py
python experiments/00_prepare_data.py --basket

# One-time: pretrain both baskets (~15,000 iterations each)
python experiments/40_pretrain_basket_source.py

# The 24-cell finetune grid
python experiments/41_finetune_from_basket.py

# Compare: summary table, score-vs-data-amount plots, transferability analysis
python experiments/42_compare_basket_vs_single.py
```

Both `40_*.py` and `41_*.py` support `--conditions`/`--techniques`/`--data-amounts` (and `40_*.py`
a `--basket` flag) for running a subset at a time -- useful for a pilot before committing to the
full grid. `41_finetune_from_basket.py` saves results incrementally after every cell, and releases
TF/Keras memory after every cell too, so a partial or interrupted run doesn't lose completed work
or accumulate memory across the grid (both lessons learned the hard way during Expansion 2, applied
proactively here).

## What this doesn't answer (yet)

Per-ticker conditioning (a one-hot/embedding input so the generator/critic know which basket
ticker a given window came from, rather than naive pooling) remains a stretch goal -- a bigger
architecture change, only worth building if naive pooling's results are promising enough to
justify a more faithful multi-task version.

## References

- Shi et al. (2025). *Kronos: A Foundation Model for the Language of Financial Markets*.
  arXiv:2508.02739 -- directly analogous: a single model pretrained across many instruments in the
  "language of markets," then applied per-instrument.
- *Generative Machine Learning for Multivariate Equity Returns*. arXiv:2311.14735 -- generative
  modelling across a multivariate panel of securities, precedent for pooled-basket generative
  training.
- *A Robust Transferable Deep Learning Framework for Cross-sectional Investment Strategy*.
  arXiv:1910.01491 -- precedent for shared parameters trained jointly across many securities then
  specialized to one.
- Ben-David et al. (2010). *A Theory of Learning from Different Domains* (H-divergence) -- and the
  more recent *Beyond H-Divergence: Domain Adaptation Theory with Jensen-Shannon Divergence*
  (arXiv:2007.15567) -- theoretical grounding for using distributional distance to predict when a
  given basket will help vs. cause negative transfer.
