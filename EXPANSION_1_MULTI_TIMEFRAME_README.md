# Expansion 1: Multiple Time Frames + Aggregation

## Context

The original study (AAPL source -> META target, WGAN-GP transfer learning) evaluates every
method — Shallow-Freeze (SF), Progressive Unfreezing (PU), Reinit-Last-K (RK), each with an
optional ADA sweep — on a single 15-month window: source/target pretraining Oct 2021-Sep 2022,
holdout Oct-Dec 2022. A prior analysis in this project (comparing the archived FYP report numbers
against a rerun of the pipeline after several bug fixes) found that **which method "wins" is not
stable**: the archived report concluded Shallow-Freeze+ADA was the best overall method, but the
rerun's own composite scoring showed Reinit-K winning instead, and ADA *hurting* every method
rather than helping. With only one 15-month window ever tested, there was no way to tell whether
either result reflects a real, regime-robust property of the methods, or just noise/luck tied to
that one period.

Expansion 1 addresses this by re-running the same methodology across **multiple, independent
time-frame episodes** spanning different market regimes, and applying a formal statistical
procedure — not just "whichever method has the lowest score this time" — to determine which
method (if any) actually prevails across regimes.

## Key concepts

**Development vs. validation episodes.** Letting every method re-tune its hyperparameters on
every episode would make the comparison unfair: a method can look strong on a given period purely
because grid search got to cherry-pick hyperparameters for that period after the fact. This is
the same data-snooping/backtest-overfitting problem that afflicts the *original* single-episode
study (where the "best" configs were selected via grid search on the very holdout the results
were then reported against). Expansion 1 fixes this with a **nested design**: hyperparameters are
tuned only on two "development" episodes, then frozen and reused verbatim on three untouched
"validation" episodes. "Which method prevails" is answered only from the validation episodes.

**Embargo / blocked splits.** Adjacent episodes need at least ~1 month of calendar gap between
one episode's holdout and the next episode's pretrain window, or they risk being the same market
regime cut in half rather than genuinely independent draws (volatility clustering means nearby
periods are autocorrelated). All 5 episodes' gaps were checked and are >= 28 calendar days
(matching the model's own W=20-trading-day context window).

**Rank-based multi-dataset statistical comparison.** Rather than just averaging raw scores, each
episode's 6 methods are ranked 1 (best) to 6 (worst), then:
- A **Friedman test** asks whether the 6 methods have different average rank across episodes at
  all (omnibus test).
- If significant, **Nemenyi post-hoc** (critical-difference diagram) and **pairwise Wilcoxon
  signed-rank with Holm-Bonferroni correction** identify which specific method pairs differ.
- A **bootstrap over episodes** (resampling with replacement) gives an intuitive "method X won in
  Y% of resamples" statement, since Friedman's asymptotics are weak with only 3-5 episodes.
- The whole rank analysis is repeated **per raw metric**, not just the composite score, since the
  composite can hide which method wins on distributional fit vs. temporal structure.
- The **ADA main effect** is isolated separately from method choice via matched-pair Wilcoxon
  tests (method vs. method+ADA), to answer "does ADA help on average" independent of which base
  method it's attached to.

**Seed averaging.** Every result in the original study was a single fixed-seed run. Comparing
methods across episodes requires knowing the noise floor first — otherwise a seed-driven fluke
could be mistaken for a real regime effect. Grid-search and ADA-sweep scripts now support an
optional multi-seed mode (default: unchanged single-seed behavior).

## What was implemented

### 1. Stage-0 prerequisites (committed to `combined`, shared by all future expansions)
- **`experiments/utils/scoring.py`** (new) — extracts the `METRIC_TARGETS`/`compute_score()`
  block that was duplicated verbatim across `07/08/14/15/21/22_*.py` into one place.
- **`07/08/14/15/21/22_*.py`** — added an optional `SEEDS` list (default: the single original
  seed, so run names/artifact paths and existing results are byte-for-byte unchanged). When
  multiple seeds are configured, results are grouped by hyperparameter combination and ranked by
  seed-averaged `overall_score` (mean + std), with a representative middle-scoring seed used for
  the final best-eval save.
- **Two pre-existing bugs found and fixed while testing the aggregation script**:
  `15_train_pu_ada.py` and `22_train_rk_ada.py` were the only two of the six grid-search/ADA
  scripts whose final `best_*_configuration.json` omitted the raw per-metric breakdown (`metrics`
  sub-dict) that the other four scripts include — only `overall_score` was recorded. This silently
  broke any per-metric (as opposed to composite-score) analysis for PU+ADA and RK+ADA. Fixed in
  both scripts, and the two already-existing episode-0 JSON files were backfilled from their
  co-located `evaluation_metrics.npz` (no retraining needed — the underlying evaluation had
  already computed these numbers, they just weren't written to the JSON).

### 2. Episode infrastructure (on `expansion-1/multi-timeframe`, branched off `combined`)
- **`experiments/configs/episodes.py`** (new) — defines the 5 episodes as a list of `Episode`
  dataclasses (id, slug, label, role, asset pair, date ranges), plus helpers
  (`development_episodes()`, `validation_episodes()`, `episode_runs_dir()`,
  `episode_results_dir()`, `episode_plots_dir()`, `episode_price_path()`) that generate
  namespaced artifact paths for episodes 1-4 while leaving episode 0 (the original study) pointed
  at its existing, un-namespaced paths.
- **`experiments/configs/tl_config.py`** — added `SOURCE_1Y_PATH`/`TARGET_1Y_PATH`/
  `TARGET_3M_PATH`/`TARGET_HOLDOUT_PATH` constants (defaulting to the original flat paths), plus
  an `EPISODE_ID` environment-variable override block: if `EPISODE_ID=<n>` (n != 0) is set before
  importing this module, every `*_RUNS_DIR`/`*_RESULTS_DIR`/`*_PLOTS_DIR` and target data path
  constant is transparently redirected to that episode's namespaced location. `EPISODE_ID=0` or
  unset leaves everything exactly as before — verified with an explicit before/after comparison.
- **`experiments/01/02/04/07/08/09/14/15/16/21/22/23_*.py`** — replaced ~24 hardcoded
  `f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv'`-style path literals with the new `tl_cfg.*`
  constants, so the `EPISODE_ID` override actually takes effect end-to-end rather than only
  redirecting artifact directories. **This is what makes episodes genuinely runnable**: e.g.
  `EPISODE_ID=1 python experiments/01_pretrain_source.py` now pretrains on Episode 1's data and
  saves to Episode 1's namespaced run directory, with zero further code changes needed.
- **`experiments/00_prepare_data.py`** — added `download_episode(episode)` and a `--episode N`
  CLI flag, alongside the original `download_all()` (unchanged, still the default with no flag).
  **Verified live**: `python experiments/00_prepare_data.py --episode 1` was run against the real
  Yahoo Finance API and successfully downloaded all 6 price windows for the COVID-crash episode
  (confirming, among other things, that yfinance's `META` ticker correctly resolves pre-June-2022
  history from when the company was still listed as `FB`).
- **`experiments/24_aggregate_multi_timeframe.py`** (new) — implements the full statistical
  procedure described above. Loads whatever `(episode, method)` results already exist (skipping
  missing combinations with a warning, so it's usable incrementally, not just once all 5 episodes
  are fully trained), builds rank matrices, runs Friedman/Nemenyi/Wilcoxon-Holm/bootstrap analyses
  separately for development vs. validation episode subsets and separately per metric, isolates
  the ADA main effect, and renders a critical-difference diagram.

## How to run it

```bash
# One-time: download a new episode's price data (episode 0 already exists)
python experiments/00_prepare_data.py --episode 1

# Run the full per-method pipeline for that episode (each step reads EPISODE_ID from the
# environment via tl_config.py's override -- no other flags needed)
EPISODE_ID=1 python experiments/01_pretrain_source.py
EPISODE_ID=1 python experiments/02_finetune_baseline.py
EPISODE_ID=1 python experiments/07_train_sf.py
EPISODE_ID=1 python experiments/08_train_sf_ada.py
EPISODE_ID=1 python experiments/14_train_pu.py
EPISODE_ID=1 python experiments/15_train_pu_ada.py
EPISODE_ID=1 python experiments/21_train_rk.py
EPISODE_ID=1 python experiments/22_train_rk_ada.py

# Repeat for episodes 2, 3, 4 once episode 1 (the second development episode) is done and its
# hyperparameters are locked in for the validation episodes (see plan section 1.0/1.2 for the
# locking procedure -- not automated, a deliberate manual checkpoint).

# Once at least 3 episodes have results, this produces the rankings/tests/CD-diagram:
python experiments/24_aggregate_multi_timeframe.py
```

## What is NOT done yet (explicitly out of scope for this session)

Actually training episodes 1-4 was **not** run in this session — each episode's full grid search
(15 configs) + ADA sweep (16 configs) per method, times 3 methods, is a multi-hour-to-multi-day
GPU workload, not something to kick off synchronously inside an interactive session. What *was*
verified end-to-end: the data-download step (live, against Episode 1), the `EPISODE_ID` path
redirection (both directory and data-file paths, for multiple scripts), and the full statistical
aggregation pipeline (against real Episode-0 data, and against synthetic multi-episode data
engineered so the ground-truth "best method" was known in advance, to confirm the Friedman test,
bootstrap, and CD diagram all correctly recover it).

Also not automated: the "lock hyperparameters after 2 development episodes" step is a manual
judgment call (pick the config with the best *average* rank across episodes 0 and 1), not a
script, since it's a one-time decision meant to be made deliberately rather than silently.

## Papers referenced and what each is for

- **Demsar, J. (2006).** *Statistical Comparisons of Classifiers over Multiple Data Sets.*
  Journal of Machine Learning Research, 7:1-30.
  The core reference for the whole statistical procedure: ranking methods per dataset (here,
  per episode), then Friedman test + Nemenyi post-hoc + critical-difference diagrams to determine
  whether one method's superiority is significant across multiple datasets rather than a
  single-dataset artifact. Directly implemented in `24_aggregate_multi_timeframe.py`.

- **Bailey, D., Borwein, J., Lopez de Prado, M., & Zhu, Q. (2017).** *The Probability of Backtest
  Overfitting.* Journal of Computational Finance.
  Motivates the development/validation episode split: repeatedly tuning hyperparameters and
  reporting results on the same data (which is what the original single-episode study did, and
  what letting every method re-tune on every episode would repeat) inflates apparent performance
  and can make an overfit configuration look like a genuine finding.

- **White, H. (2000).** *A Reality Check for Data Snooping.* Econometrica, 68(5).
  Same family of concern as above — formal grounding for why comparing many hyperparameter
  configurations against the same holdout, then reporting only the winner, requires correction
  or a held-out validation set to be a fair comparison.

- **Bergmeir, C., & Benitez, J.M. (2012).** *On the use of cross-validation for time series
  predictor evaluation.* Information Sciences, 191.
  Grounds the embargo/gap rule between episodes: naive adjacency in time-series splits leaks
  information via autocorrelation even without literal data overlap, so gapped/blocked splits are
  needed instead of arbitrary calendar-adjacent windows.

- **Lopez de Prado, M. (2018).** *Advances in Financial Machine Learning.* Wiley.
  Source of the purging/embargo concept (Combinatorial Purged Cross-Validation) applied in a
  lightweight form to the episode boundaries, and general grounding for treating this as a
  financial-ML backtesting design problem rather than a generic ML cross-validation one.

See also the main expansion plan document (in this session's plan history) for the citations
specific to Expansion 2 (temporal transfer / model-combination literature) and Expansion 3
(multi-stock pretraining literature), which are not yet implemented.
