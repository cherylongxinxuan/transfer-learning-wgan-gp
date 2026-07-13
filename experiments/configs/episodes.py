"""
Episode definitions for Expansion 1: multiple time frames + aggregation.

Each "episode" is a full instance of the AAPL(source) -> META(target) study
— 1y source pretraining window, 1y/3m target finetuning windows, and a 3m
holdout — anchored at a different point in market history, so the fixed
AAPL->META asset pair is tested across different market regimes instead of
just one. This isolates the *time* dimension: everything else (assets,
window/horizon, evaluation metrics) stays identical to the original study.

Why these 5 episodes, and why split into development/validation roles, is
explained in the expansion plan (episode-1 planning doc, sections 1.0-1.1).
Summary:
  - "development" episodes (0 and 1) are where grid search + ADA sweeps are
    run; whichever hyperparameters win there (by average rank across BOTH
    dev episodes) get locked and reused verbatim on the "validation"
    episodes (2, 3, 4) with no further tuning. Comparing methods on the
    validation episodes only is what makes "which method prevails" an
    unbiased answer rather than a re-run of the original single-episode
    grid-search-then-report-the-same-holdout pattern.
  - Episode 0 is the original, already-completed study (Oct 2021-Sep 2022,
    holdout Oct-Dec 2022) and is NOT re-downloaded or re-trained here; its
    existing runs/results/plots under the un-namespaced final_* directories
    (see tl_config.py) are reused as-is.
  - Episode 1 (COVID crash) is deliberately the most different regime
    available, specifically so hyperparameters chosen from just these two
    development episodes aren't overfit to one type of market.

Embargo rule: adjacent episodes (in calendar time, not list order) leave at
least ~1 month between one episode's holdout end and the next episode's
pretrain start. The sliding-window construction uses W=20 trading days
(~28 calendar days) as context, so anything closer than that risks the two
episodes not being statistically independent draws of market behaviour
(see Bergmeir & Benitez, 2012, on blocked/gapped splits for time series
cross-validation). Verified gaps (chronological order): calm_bull (2017-10)
-> covid_crash (2019-01) = 457d; covid_crash (2020-04) -> post_covid_meltup
(2020-06) = 61d; post_covid_meltup (2021-09) -> rate_hike_selloff (2021-10)
= 30d; rate_hike_selloff (2023-01) -> ai_rally_2023 (2023-02) = 31d.
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Episode:
    id: int
    slug: str            # short filesystem-safe identifier
    label: str            # human-readable regime label
    role: str             # 'development' or 'validation'
    source_asset: str
    target_asset: str
    source_start: str     # 1y pretrain window start (source asset)
    target_1y_start: str  # 1y finetune window start (target asset)
    target_3m_start: str  # 3m finetune window start (target asset)
    split: str             # end of pretrain/finetune window == start of holdout
    holdout_end: str       # end of holdout window
    regime_note: str = ""


EPISODES = [
    Episode(
        id=0, slug="rate_hike_selloff", label="Rate-hike selloff",
        role="development",
        source_asset="AAPL", target_asset="META",
        source_start="2021-10-01", target_1y_start="2021-10-01",
        target_3m_start="2022-07-01", split="2022-10-01", holdout_end="2023-01-01",
        regime_note=(
            "High vol, aggressive Fed tightening, mega-cap tech drawdown "
            "(META fell ~64% in 2022). This is the ORIGINAL study episode: "
            "already downloaded/trained under experiments/00-23. Do not "
            "re-download or re-train — reuse the existing runs/final_*, "
            "results/final_*, plots/final_* artifacts directly."
        ),
    ),
    Episode(
        id=1, slug="covid_crash", label="COVID crash stress test",
        role="development",
        source_asset="AAPL", target_asset="META",
        source_start="2019-01-01", target_1y_start="2019-01-01",
        target_3m_start="2019-10-01", split="2020-01-01", holdout_end="2020-04-01",
        regime_note=(
            "Trains on a calm 2019 and holds out Jan-Mar 2020, so the crash "
            "itself falls in the untouched holdout: the hardest available "
            "generalization stress test (an abrupt regime break), and "
            "deliberately the most different regime from Episode 0 so "
            "hyperparameter selection isn't overfit to one market type."
        ),
    ),
    Episode(
        id=2, slug="calm_bull_2017", label="Calm bull / low-VIX",
        role="validation",
        source_asset="AAPL", target_asset="META",
        source_start="2016-07-01", target_1y_start="2016-07-01",
        target_3m_start="2017-04-01", split="2017-07-01", holdout_end="2017-10-01",
        regime_note=(
            "One of the lowest historical VIX stretches — tests whether a "
            "model shaped by noisier regimes over-generates tail risk in a "
            "genuinely calm market."
        ),
    ),
    Episode(
        id=3, slug="post_covid_meltup", label="Post-COVID melt-up",
        role="validation",
        source_asset="AAPL", target_asset="META",
        source_start="2020-06-01", target_1y_start="2020-06-01",
        target_3m_start="2021-03-01", split="2021-06-01", holdout_end="2021-09-01",
        regime_note=(
            "Stimulus-driven low-vol uptrend — a different flavor from both "
            "the crash and the 2022 selloff; tests transfer into a rising "
            "market after tuning only on falling/crashing regimes."
        ),
    ),
    Episode(
        id=4, slug="ai_rally_2023", label="2023 AI-rally recovery",
        role="validation",
        source_asset="AAPL", target_asset="META",
        source_start="2023-02-01", target_1y_start="2023-02-01",
        target_3m_start="2023-11-01", split="2024-02-01", holdout_end="2024-05-01",
        regime_note=(
            "Mega-cap-tech-led recovery both AAPL and META participated in "
            "directly — tests whether thematic similarity transfers better "
            "than temporal adjacency. Starts Feb 2023 (not Jan) to keep a "
            "~1-month embargo gap after Episode 0's Dec-2022 holdout ends."
        ),
    ),
]


def get_episode(episode_id: int) -> Episode:
    for ep in EPISODES:
        if ep.id == episode_id:
            return ep
    raise KeyError(f"Unknown episode id: {episode_id}. Valid ids: {[e.id for e in EPISODES]}")


def development_episodes():
    return [ep for ep in EPISODES if ep.role == "development"]


def validation_episodes():
    return [ep for ep in EPISODES if ep.role == "validation"]


# ==================== Namespaced artifact paths ====================
# Episode 0 reuses the existing un-namespaced tl_config.py paths (it's the
# original study) — these helpers are only for episodes 1-4, so they raise
# loudly if misused for episode 0 rather than silently pointing somewhere
# that collides with the original results.

def episode_runs_dir(episode: Episode, pipeline: str) -> str:
    if episode.id == 0:
        raise ValueError("Episode 0 uses tl_config.py's existing *_RUNS_DIR constants directly.")
    return f"./runs/episode_{episode.id}_{episode.slug}/{pipeline}"


def episode_results_dir(episode: Episode, pipeline: str) -> str:
    if episode.id == 0:
        raise ValueError("Episode 0 uses tl_config.py's existing *_RESULTS_DIR constants directly.")
    return f"./results/episode_{episode.id}_{episode.slug}/{pipeline}"


def episode_plots_dir(episode: Episode, pipeline: str) -> str:
    if episode.id == 0:
        raise ValueError("Episode 0 uses tl_config.py's existing *_PLOTS_DIR constants directly.")
    return f"./plots/episode_{episode.id}_{episode.slug}/{pipeline}"


def episode_price_path(episode: Episode, ticker: str, period: str) -> str:
    """e.g. 'data/raw/prices/episode_1_covid_crash/AAPL_1y.csv'.
    Episode 0 keeps prices at the existing un-namespaced data/raw/prices/*.csv."""
    if episode.id == 0:
        return f"data/raw/prices/{ticker}_{period}.csv"
    return f"data/raw/prices/episode_{episode.id}_{episode.slug}/{ticker}_{period}.csv"


# ==================== Episode context banner ====================
# Every 0X_train_*.py / 01/02/04/09/16/23_*.py script should print
# episode_banner() at the very start of main(). Forgetting to set EPISODE_ID
# before running one of these scripts doesn't raise an error -- tl_config.py
# silently falls back to episode 0's original, un-namespaced paths -- which
# means a forgotten env var writes straight into (and overwrites) the
# original study's results. The banner makes the resolved target impossible
# to miss instead of relying on a human noticing an absent env var.

def current_episode_id() -> int:
    """Resolve the active episode id from the EPISODE_ID env var (0 = the
    original study, un-namespaced paths). Mirrors the exact same env var
    tl_config.py itself reads, so this always agrees with wherever a script
    is actually about to read/write."""
    val = os.environ.get('EPISODE_ID')
    return int(val) if val is not None else 0


def episode_banner() -> str:
    """Human-readable banner describing which episode is active and where
    outputs will be written. Print this at the very start of every
    trainable script's main()."""
    eid = current_episode_id()
    bar = "=" * 90
    if eid == 0:
        return (
            f"{bar}\n"
            "EPISODE 0 (original study -- rate_hike_selloff, Oct 2021-Sep 2022)\n"
            "Outputs -> the ORIGINAL un-namespaced runs/ results/ plots/ paths.\n"
            "If you meant to target a different episode, Ctrl-C now and set "
            "EPISODE_ID=<n> first.\n"
            f"{bar}"
        )
    ep = get_episode(eid)
    return (
        f"{bar}\n"
        f"EPISODE {ep.id}: {ep.label} (slug={ep.slug}, role={ep.role})\n"
        f"Outputs -> runs|results|plots/episode_{ep.id}_{ep.slug}/...\n"
        f"{bar}"
    )
