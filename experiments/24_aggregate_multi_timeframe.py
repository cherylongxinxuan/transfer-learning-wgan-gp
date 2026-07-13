"""
24: Aggregate Multi-Timeframe Results — "Which Method Prevails" Analysis

Implements the statistical procedure from the Expansion-1 plan (multiple
time frames + aggregation), section 1.3. Every episode (0-4) runs the exact
same full pipeline -- pretrain, baseline finetune, then a full grid search +
ADA sweep per method -- so each episode contributes its OWN best-tuned
config per method (SF, SF+ADA, PU, PU+ADA, RK, RK+ADA). This script then
asks: aggregated across all 5 episodes, is there a method that consistently
prevails, or does the ranking vary regime to regime? This is deliberately
NOT "rank by lowest average overall_score" -- that alone can't distinguish
a genuine, regime-robust advantage from noise given only 5 episodes. What
this script does instead:

  1. Loads overall_score + the 6 raw metrics for every (episode, method)
     cell that has been trained so far (skipping missing ones with a
     warning, so it's usable incrementally before all 5 episodes are done).
  2. Builds an episodes x methods rank matrix across ALL episodes together.
  3. Runs a Friedman test (omnibus: do the 6 methods have different average
     rank across episodes at all?), then Nemenyi post-hoc + a critical-
     difference diagram, plus pairwise Wilcoxon+Holm-Bonferroni as a
     cross-check.
  4. Bootstraps over episodes (resampling with replacement) to give an
     intuitive "method X was best in Y% of resamples" statement, since
     Friedman's asymptotics are weak with only 5 episodes.
  5. Repeats the rank analysis per raw metric (not just overall_score),
     since a composite score can hide which method wins on distribution
     shape vs. temporal structure.
  6. Isolates the ADA main effect: does adding ADA help, on average, across
     regimes, independent of which base method it's attached to?
  7. Reports worst-case rank and rank variance per method, not just mean
     rank -- a method that's usually best but occasionally very bad is a
     different risk profile than one that's consistently mid-table.

Known limitation (accepted by design, not a bug): since each episode's
score is that episode's own grid-search winner, this describes each
method's best-case ceiling per regime, not a single fixed recipe's
generalization across regimes (Bailey, Borwein, Lopez de Prado & Zhu, 2017,
"The Probability of Backtest Overfitting"; White, 2000, "A Reality Check
for Data Snooping"). Worth stating plainly when reporting results.

References (see also EXPANSION_1_MULTI_TIMEFRAME.md):
  - Demsar, J. (2006). Statistical Comparisons of Classifiers over Multiple
    Data Sets. JMLR 7:1-30. The central method in use here: each dataset
    (episode) contributes its own best-tuned model per algorithm (method),
    compared across datasets via Friedman + Nemenyi + critical-difference
    diagrams. This is exactly that paper's setup, not an adaptation of it.
"""

from __future__ import annotations

import sys
import json
import warnings
from pathlib import Path
from itertools import combinations

sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from scipy import stats

from experiments.configs.episodes import EPISODES, episode_results_dir, current_episode_id

# This script aggregates ACROSS every episode in one run, so it must know
# episode 0's TRUE original results paths regardless of whatever EPISODE_ID
# happens to be set to in the shell (e.g. left over from training episode 1
# just before). Deliberately NOT importing tl_config here and reading its
# *_RESULTS_DIR constants -- those are env-var-dependent (see
# experiments/configs/tl_config.py's EPISODE_ID override) and would silently
# point at the wrong episode's directory if EPISODE_ID were still set.
if current_episode_id() != 0:
    print(
        f"WARNING: EPISODE_ID={current_episode_id()} is set in the environment, "
        f"but this script always aggregates ALL episodes (0-4) in one run and "
        f"ignores EPISODE_ID for episode-0 path resolution by design. "
        f"Unset it (unset EPISODE_ID) to avoid confusion in future runs."
    )

METRIC_COLS = ['ks_statistic', 'wasserstein_distance', 'mean_error',
               'std_error', 'acf_mae', 'vol_acf_mae', 'overall_score']

# Method -> (pipeline dir name, results subpath, json key holding the
# metrics dict is 'metrics' with a slightly different key naming than
# METRIC_COLS -- see _extract_metrics()).
METHOD_SOURCES = {
    'SF':      ('final_shallow_freeze',             'grid_search_evaluation/best_configuration.json'),
    'SF+ADA':  ('final_shallow_freeze',             'ada_noise_sweep_evaluation/best_ada_noise_configuration.json'),
    'PU':      ('final_progressive_unfreezing',     'grid_search_evaluation/best_pu_configuration.json'),
    'PU+ADA':  ('final_progressive_unfreezing',     'ada_noise_sweep_evaluation/best_pu_ada_configuration.json'),
    'RK':      ('final_reinit_k',                   'grid_search_evaluation/best_rk_configuration.json'),
    'RK+ADA':  ('final_reinit_k',                   'ada_sweep_evaluation/best_rk_ada_configuration.json'),
}

# Episode-0-specific base dirs: hardcoded to the ORIGINAL study's canonical
# paths (matching tl_config.py's un-overridden defaults) as plain strings,
# not read from tl_config.py, so this mapping is correct no matter what
# EPISODE_ID is set to when this script happens to run.
EPISODE_0_RESULTS_DIR = {
    'final_shallow_freeze':         './results/final_shallow_freeze',
    'final_progressive_unfreezing': './results/final_progressive_unfreezing',
    'final_reinit_k':               './results/final_reinit_k',
}

NEMENYI_Q_ALPHA_005 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
    6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
}


def _extract_metrics(info: dict) -> dict:
    """best_*.json stores raw metrics under info['metrics'] with short key
    names (ks, wasserstein, mean_error, std_error, acf_mae, vol_acf_mae);
    normalise to METRIC_COLS naming."""
    m = info.get('metrics', {})
    return {
        'ks_statistic':         m.get('ks', np.nan),
        'wasserstein_distance': m.get('wasserstein', np.nan),
        'mean_error':           m.get('mean_error', np.nan),
        'std_error':            m.get('std_error', np.nan),
        'acf_mae':              m.get('acf_mae', np.nan),
        'vol_acf_mae':          m.get('vol_acf_mae', np.nan),
        'overall_score':        info.get('overall_score', np.nan),
    }


def load_episode_method_results() -> pd.DataFrame:
    """Scan every (episode, method) combination and load whatever results
    already exist. Missing combinations are skipped with a warning -- this
    script is meant to be runnable incrementally, not only once all 5
    episodes are fully trained."""
    rows = []
    for episode in EPISODES:
        for method, (pipeline, rel_path) in METHOD_SOURCES.items():
            if episode.id == 0:
                base_dir = EPISODE_0_RESULTS_DIR[pipeline]
            else:
                base_dir = episode_results_dir(episode, pipeline)
            json_path = Path(base_dir) / rel_path
            if not json_path.exists():
                warnings.warn(
                    f"Missing results for episode {episode.id} ({episode.slug}), "
                    f"method {method}: {json_path} not found -- skipping."
                )
                continue
            with open(json_path) as f:
                info = json.load(f)
            metrics = _extract_metrics(info)
            rows.append({
                'episode_id': episode.id, 'episode_slug': episode.slug,
                'episode_label': episode.label, 'episode_role': episode.role,
                'method': method, **metrics,
            })
    if not rows:
        raise SystemExit(
            "No (episode, method) results found anywhere. Run at least "
            "01/02/07/08/14/15/21/22_*.py for episode 0 (or EPISODE_ID=N "
            "for a new episode) before running this script."
        )
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# Rank matrix + Friedman + Nemenyi + bootstrap
# ─────────────────────────────────────────────

def build_score_matrix(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """episodes (rows) x methods (cols) matrix of raw metric values.
    Only keeps episodes that have ALL methods present (Friedman requires a
    complete block design)."""
    wide = df.pivot(index='episode_slug', columns='method', values=metric)
    complete = wide.dropna(axis=0, how='any')
    dropped = set(wide.index) - set(complete.index)
    if dropped:
        warnings.warn(
            f"Dropping episodes with incomplete method coverage for "
            f"metric={metric}: {sorted(dropped)}"
        )
    return complete


def rank_matrix(score_matrix: pd.DataFrame, lower_is_better: bool = True) -> pd.DataFrame:
    ranks = score_matrix.rank(axis=1, ascending=lower_is_better, method='average')
    return ranks


def friedman_test(score_matrix: pd.DataFrame):
    """Returns (statistic, pvalue). Requires >= 3 blocks (episodes) and
    >= 3 treatments (methods) for scipy to run; raises informatively
    otherwise since that's a real design constraint here, not a bug."""
    n, k = score_matrix.shape
    if n < 3:
        raise ValueError(
            f"Friedman test needs >= 3 episodes (blocks); only {n} available "
            f"with complete method coverage. Train more validation episodes."
        )
    cols = [score_matrix[c].values for c in score_matrix.columns]
    stat, pval = stats.friedmanchisquare(*cols)
    return stat, pval


def nemenyi_critical_difference(k: int, n: int, alpha: float = 0.05) -> float:
    """Standard Nemenyi post-hoc critical difference (Demsar 2006, eq. 6):
    CD = q_alpha * sqrt(k(k+1) / (6N)). Two methods' average ranks differing
    by more than CD are considered significantly different."""
    if k not in NEMENYI_Q_ALPHA_005:
        raise ValueError(f"No q_alpha table entry for k={k} methods (have 2-10).")
    if alpha != 0.05:
        raise NotImplementedError("Only alpha=0.05 q_alpha table is embedded; "
                                   "extend NEMENYI_Q_ALPHA_005 for other alphas.")
    q_alpha = NEMENYI_Q_ALPHA_005[k]
    return q_alpha * np.sqrt(k * (k + 1) / (6.0 * n))


def pairwise_wilcoxon_holm(score_matrix: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Wilcoxon signed-rank test between every method pair, with
    Holm-Bonferroni correction across the k*(k-1)/2 comparisons. Cross-check
    for Nemenyi that doesn't rely on the studentized-range approximation."""
    methods = list(score_matrix.columns)
    pairs = list(combinations(methods, 2))
    raw_pvals = []
    for a, b in pairs:
        diff = score_matrix[a].values - score_matrix[b].values
        if np.allclose(diff, 0):
            raw_pvals.append(1.0)
            continue
        try:
            _, p = stats.wilcoxon(score_matrix[a], score_matrix[b])
        except ValueError:
            p = np.nan
        raw_pvals.append(p)

    # Holm-Bonferroni step-down: sort ascending by raw p-value, adjust each
    # by the number of remaining hypotheses, then enforce monotonicity
    # (each adjusted p-value >= the previous one in sorted order).
    order = np.argsort(raw_pvals)
    m = len(pairs)
    holm_pvals = [np.nan] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        p = raw_pvals[idx]
        if np.isnan(p):
            holm_pvals[idx] = np.nan
            continue
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        holm_pvals[idx] = running_max

    return pd.DataFrame({
        'method_a': [p[0] for p in pairs],
        'method_b': [p[1] for p in pairs],
        'raw_pvalue': raw_pvals,
        'holm_adjusted_pvalue': holm_pvals,
        'significant_at_0.05': [(not np.isnan(p)) and p < 0.05 for p in holm_pvals],
    }).sort_values('holm_adjusted_pvalue')


def bootstrap_best_method(score_matrix: pd.DataFrame, n_boot: int = 1000,
                           lower_is_better: bool = True, seed: int = 0) -> pd.Series:
    """Resample episodes with replacement n_boot times; each time, recompute
    mean rank and record which method wins. Returns win-frequency per
    method -- a more intuitive, less asymptotics-dependent confidence
    statement than the Friedman p-value alone when n_episodes is small."""
    rng = np.random.default_rng(seed)
    n = len(score_matrix)
    methods = list(score_matrix.columns)
    wins = {m: 0 for m in methods}
    ranks = rank_matrix(score_matrix, lower_is_better=lower_is_better)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        resampled = ranks.iloc[idx]
        mean_rank = resampled.mean(axis=0)
        winner = mean_rank.idxmin()
        wins[winner] += 1
    return pd.Series(wins).sort_values(ascending=False) / n_boot


# ─────────────────────────────────────────────
# ADA main effect
# ─────────────────────────────────────────────

def ada_main_effect(df: pd.DataFrame, episode_ids: list[int]) -> dict:
    """Does adding ADA help on average, independent of base method? Uses
    matched pairs (method, method+ADA) per validation episode and a
    Wilcoxon signed-rank test on the paired overall_score differences."""
    sub = df[df['episode_id'].isin(episode_ids)]
    pairs = [('SF', 'SF+ADA'), ('PU', 'PU+ADA'), ('RK', 'RK+ADA')]
    diffs = []
    for base, ada in pairs:
        base_scores = sub[sub['method'] == base].set_index('episode_id')['overall_score']
        ada_scores  = sub[sub['method'] == ada].set_index('episode_id')['overall_score']
        common = base_scores.index.intersection(ada_scores.index)
        for ep_id in common:
            diffs.append({
                'episode_id': ep_id, 'base_method': base,
                'overall_score_base': base_scores[ep_id],
                'overall_score_ada': ada_scores[ep_id],
                'ada_minus_base': ada_scores[ep_id] - base_scores[ep_id],
            })
    diffs_df = pd.DataFrame(diffs)
    result = {'n_pairs': len(diffs_df), 'diffs': diffs_df}
    if len(diffs_df) >= 3 and not np.allclose(diffs_df['ada_minus_base'], 0):
        stat, pval = stats.wilcoxon(diffs_df['overall_score_ada'], diffs_df['overall_score_base'])
        result['wilcoxon_stat'] = stat
        result['wilcoxon_pvalue'] = pval
        result['mean_ada_minus_base'] = diffs_df['ada_minus_base'].mean()
        result['ada_helps'] = result['mean_ada_minus_base'] < 0  # lower overall_score = better
    else:
        result['wilcoxon_stat'] = np.nan
        result['wilcoxon_pvalue'] = np.nan
        result['mean_ada_minus_base'] = diffs_df['ada_minus_base'].mean() if len(diffs_df) else np.nan
        result['ada_helps'] = None
    return result


# ─────────────────────────────────────────────
# Critical-difference diagram
# ─────────────────────────────────────────────

def plot_cd_diagram(avg_ranks: pd.Series, cd: float, out_path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    methods = avg_ranks.index.tolist()
    ranks = avg_ranks.values
    k = len(methods)

    fig, ax = plt.subplots(figsize=(8, 0.6 * k + 2))
    order = np.argsort(ranks)
    y_positions = np.arange(k, 0, -1)

    for y, idx in zip(y_positions, order):
        ax.plot([1, k], [y, y], color='lightgray', linewidth=0.5, zorder=0)
        ax.scatter(ranks[idx], y, color='steelblue', zorder=2, s=60)
        ax.text(ranks[idx], y + 0.15, f"{methods[idx]}\n(rank={ranks[idx]:.2f})",
                ha='center', va='bottom', fontsize=9)

    # Draw CD bars linking methods not significantly different (within CD).
    sorted_ranks = sorted(zip(ranks, methods))
    bar_y = 0.3
    i = 0
    while i < len(sorted_ranks):
        j = i
        while j + 1 < len(sorted_ranks) and sorted_ranks[j + 1][0] - sorted_ranks[i][0] <= cd:
            j += 1
        if j > i:
            ax.plot([sorted_ranks[i][0], sorted_ranks[j][0]], [bar_y, bar_y],
                     color='black', linewidth=2)
            bar_y -= 0.25
        i = j + 1

    ax.set_xlabel(f"Average rank (lower = better). Critical difference (Nemenyi, alpha=0.05) = {cd:.3f}")
    ax.set_yticks([])
    ax.set_title(title)
    ax.set_xlim(0.5, k + 0.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved CD diagram: {out_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def analyze_subset(df: pd.DataFrame, episode_ids: list[int], subset_name: str,
                    out_dir: Path, plots_dir: Path) -> None:
    print(f"\n{'='*90}\n{subset_name.upper()} EPISODES ANALYSIS (ids={episode_ids})\n{'='*90}")
    sub = df[df['episode_id'].isin(episode_ids)]
    if sub['episode_id'].nunique() == 0:
        print("  No results available for this subset yet -- skipping.")
        return

    for metric in METRIC_COLS:
        score_matrix = build_score_matrix(sub, metric)
        if len(score_matrix) < 3 or score_matrix.shape[1] < 2:
            print(f"  [{metric}] insufficient complete episodes/methods "
                  f"({score_matrix.shape}) -- skipping statistical tests.")
            continue

        ranks = rank_matrix(score_matrix)
        avg_ranks = ranks.mean(axis=0).sort_values()
        worst_rank = ranks.max(axis=0)
        rank_std = ranks.std(axis=0)

        summary = pd.DataFrame({
            'avg_rank': avg_ranks,
            'worst_rank': worst_rank.reindex(avg_ranks.index),
            'rank_std': rank_std.reindex(avg_ranks.index),
        })
        print(f"\n  --- {metric} ---")
        print(summary.to_string())

        try:
            stat, pval = friedman_test(score_matrix)
            print(f"  Friedman: statistic={stat:.4f}, p-value={pval:.4f}"
                  f"{'  (significant at 0.05)' if pval < 0.05 else '  (not significant at 0.05)'}")
        except ValueError as e:
            print(f"  Friedman: skipped ({e})")
            stat, pval = np.nan, np.nan

        k, n = score_matrix.shape[1], score_matrix.shape[0]
        try:
            cd = nemenyi_critical_difference(k, n)
            print(f"  Nemenyi critical difference (alpha=0.05): {cd:.4f}")
            if metric == 'overall_score':
                plot_cd_diagram(
                    avg_ranks, cd,
                    plots_dir / f"{subset_name}_cd_diagram_{metric}.png",
                    title=f"Critical-Difference Diagram — {subset_name} episodes — {metric}",
                )
        except (ValueError, NotImplementedError) as e:
            print(f"  Nemenyi: skipped ({e})")

        pw = pairwise_wilcoxon_holm(score_matrix)
        print("  Pairwise Wilcoxon + Holm-Bonferroni:")
        print(pw.to_string(index=False))

        boot = bootstrap_best_method(score_matrix)
        print("  Bootstrap-over-episodes win frequency:")
        print(boot.to_string())

        out_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_dir / f"{subset_name}_{metric}_rank_summary.csv")
        pw.to_csv(out_dir / f"{subset_name}_{metric}_pairwise_wilcoxon.csv", index=False)
        boot.to_csv(out_dir / f"{subset_name}_{metric}_bootstrap_win_freq.csv")

    print(f"\n  --- ADA main effect ({subset_name} episodes) ---")
    ada_result = ada_main_effect(sub, episode_ids)
    if ada_result['n_pairs'] == 0:
        print("  No matched (method, method+ADA) pairs available yet.")
    else:
        print(f"  n_pairs={ada_result['n_pairs']}, "
              f"mean(ADA - base) overall_score = {ada_result['mean_ada_minus_base']:.4f}")
        if ada_result['ada_helps'] is not None:
            verdict = "ADA helps on average" if ada_result['ada_helps'] else "ADA hurts on average"
            print(f"  Wilcoxon p-value={ada_result['wilcoxon_pvalue']:.4f} -> {verdict}")
        ada_result['diffs'].to_csv(out_dir / f"{subset_name}_ada_main_effect.csv", index=False)


def main():
    print("\n" + "="*90)
    print("24: AGGREGATE MULTI-TIMEFRAME RESULTS")
    print("="*90)

    df = load_episode_method_results()
    print(f"\nLoaded {len(df)} (episode, method) result rows across "
          f"{df['episode_id'].nunique()} episode(s): "
          f"{sorted(df['episode_id'].unique().tolist())}")

    out_dir = Path("results/expansion1_multi_timeframe")
    plots_dir = Path("plots/expansion1_multi_timeframe")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "all_episode_method_results.csv", index=False)

    # Every episode gets the same full grid-search + ADA-sweep treatment
    # (no development/validation split, no locked hyperparameters -- each
    # episode's score is that episode's own grid-search winner). Analyzed
    # as one set: this is design (A) from the plan ("best-case ceiling per
    # method"), the standard Demsar (2006) multi-dataset comparison setup.
    all_ids = [ep.id for ep in EPISODES]
    analyze_subset(df, all_ids, "all_episodes", out_dir, plots_dir)

    print(f"\n{'='*90}")
    print("✓ AGGREGATION COMPLETE")
    print(f"{'='*90}")
    print(f"\nResults: {out_dir}")
    print(f"Plots:   {plots_dir}")
    print("\nNote: each episode's score is that episode's OWN grid-search/ADA-sweep")
    print("winner -- this describes each method's best-case ceiling per regime,")
    print("not a single fixed recipe's generalization across regimes.")


if __name__ == '__main__':
    main()
