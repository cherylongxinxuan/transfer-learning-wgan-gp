"""
Centralized composite scoring for TL grid-search / ADA-sweep evaluation.

Previously this METRIC_TARGETS dict and compute_score() function were duplicated
verbatim across 07_train_sf.py, 08_train_sf_ada.py, 14_train_pu.py,
15_train_pu_ada.py, 21_train_rk.py, and 22_train_rk_ada.py. Centralizing here
means every method's "overall_score" is guaranteed to use the same targets/
formula, which matters once results are compared across methods and across
multiple time-frame episodes (see experiments/24_aggregate_multi_timeframe.py).

Scoring method: each metric is normalised against a target threshold, capped
at 1.0 (so no single metric can dominate by being catastrophically bad), then
averaged. Lower overall_score is better. See SCORING_EXPLANATION.md for the
full rationale behind the specific target values.
"""

import numpy as np

METRIC_TARGETS = {
    'ks_statistic':         0.1,
    'wasserstein_distance': 0.05,
    'mean_error':           0.01,
    'std_error':            0.02,
    'acf_mae':              0.05,
    'vol_acf_mae':          0.05,
}

# Subset used for scoring against a real sample too small for the ACF-based
# metrics to be meaningful (e.g. a single week ~= 5 daily returns -- the
# stylized-facts autocorrelation metrics need 50+ lags of data, so acf_mae/
# vol_acf_mae are excluded here rather than computed on garbage-small n).
# See experiments/30_train_temporal_rolling.py's one-week-ahead evaluation.
ONE_WEEK_METRIC_TARGETS = {
    'ks_statistic':         0.1,
    'wasserstein_distance': 0.05,
    'mean_error':           0.01,
    'std_error':            0.02,
}


def compute_score(metrics: dict, metric_targets: dict = None) -> float:
    """Normalised average over `metric_targets` (default: all 6 stylized-facts
    metrics, METRIC_TARGETS), each capped at 1.0. Lower is better."""
    targets = metric_targets if metric_targets is not None else METRIC_TARGETS
    scores = [
        min(metrics.get(k, float('inf')) / t, 1.0)
        for k, t in targets.items()
        if not np.isnan(metrics.get(k, float('nan')))
    ]
    return float(np.mean(scores)) if scores else float('inf')
