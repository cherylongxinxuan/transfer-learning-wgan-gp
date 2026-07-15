"""
09: Shallow Freeze — Method Comparison

Compares the 4 methods for the Shallow Freeze experiment:
  1. 1y Finetune  (baseline gold standard)
  2. 3m Finetune  (limited-data baseline)
  3. Shallow Freeze (best grid-search config)
  4. SF + ADA     (best ADA noise config)

Generates all comparison plots:
  - Distribution overlay (all methods vs real)
  - Distribution side-by-side (one panel per method, shared axes)
  - ACF + Vol ACF (overlay and side-by-side)
  - Training curves
  - Summary metrics table (CSV)
  - N-panel consolidated grid (distribution + ACF per method)
  - Weight adaptation bar chart

All results are loaded from pre-saved .npz / .npy files written by
07_train_sf.py and 08_train_sf_ada.py — no model re-evaluation needed.

Adding a future method (e.g. Progressive Unfreeze):
  - Add one dict to METHODS below
  - Ensure the method's training script saves results to the same
    standardised layout: {results_dir}/{run_name}/evaluation_metrics.npz
    and synthetic_returns.npy  (plus best_config.json for training curves)

For the NEXT method group, copy this file, rename it (e.g. 16_compare_pu.py),
and update the METHODS list to include the new entries.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import tl_config as tl_cfg
import os
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_EVAL_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

from experiments.configs import finetune_3m_config as finetune_cfg
sys.modules['config'] = finetune_cfg

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from experiments.utils.evaluation import WeightChangeAnalyzer
from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.visualization import (
    plot_distribution_comparison,
    plot_autocorrelation,
    plot_training_curves,
    plot_distribution_multivariant_sidebyside,
    plot_acf_multivariant_sidebyside,
)
from experiments.utils.results_io import load_results, load_training_losses, load_weight_changes
from experiments.configs.episodes import episode_banner


# ═══════════════════════════════════════════════════════════════════════════
# METHODS REGISTRY
# Add one entry per TL method. Order controls legend / plot order.
# ═══════════════════════════════════════════════════════════════════════════

METHODS = [
    {
        'name':        '1y Finetune',
        'results_dir': tl_cfg.BASELINE_RESULTS_DIR,
        'run_name':    tl_cfg.TL_FINETUNE_1Y_RUN_NAME,
        'runs_dir':    tl_cfg.BASELINE_RUNS_DIR,
        'color':       '#2E7D32',   # dark green
    },
    {
        'name':        '3m Finetune',
        'results_dir': tl_cfg.BASELINE_RESULTS_DIR,
        'run_name':    tl_cfg.TL_FINETUNE_3M_RUN_NAME,
        'runs_dir':    tl_cfg.BASELINE_RUNS_DIR,
        'color':       '#E65100',   # dark orange
    },
    {
        'name':        'Shallow Freeze',
        'results_dir': tl_cfg.SF_RESULTS_DIR,
        'run_name':    'best_sf',   # written by 07_train_sf.py
        'runs_dir':    tl_cfg.SF_RUNS_DIR,
        'color':       '#DC143C',   # crimson
    },
    {
        'name':        'SF + ADA',
        'results_dir': tl_cfg.SF_RESULTS_DIR,
        'run_name':    'best_sf_ada',  # written by 08_train_sf_ada.py
        'runs_dir':    tl_cfg.SF_ADA_RUNS_DIR,
        'color':       '#7B68EE',   # medium slate blue
    },
    # ── Add new methods below ───────────────────────────────────────────────
    # {
    #     'name':        'Progressive Unfreeze',
    #     'results_dir': tl_cfg.PU_RESULTS_DIR,
    #     'run_name':    'best_pu',
    #     'runs_dir':    tl_cfg.PU_RUNS_DIR,
    #     'color':       '#0288D1',
    # },
]


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def load_method(method: dict):
    """Load evaluation_metrics and synthetic_returns for one method."""
    metrics, syn_returns = load_results(method['results_dir'], method['run_name'])
    return metrics, syn_returns


def get_actual_run_name(method: dict) -> str:
    """
    For TL methods (SF, ADA), the run_name in METHODS is a standardised alias
    (e.g. 'best_sf'). The actual trained run name is stored in best_config.json.
    Baseline methods have a 1:1 mapping.
    """
    cfg_path = os.path.join(method['results_dir'], method['run_name'], 'best_config.json')
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            return json.load(f).get('run_name', method['run_name'])
    return method['run_name']


# ═══════════════════════════════════════════════════════════════════════════
# Plot generators
# ═══════════════════════════════════════════════════════════════════════════

def plot_distribution_npanel(real_returns, loaded_methods, output_dir):
    """N-panel distribution grid: one column per method, shared axes."""
    n = len(loaded_methods)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 6), sharey=False)
    if n == 1:
        axes = [axes]

    all_ret = [real_returns] + [m['syn_returns'] for m in loaded_methods]
    x_min = min(r.min() for r in all_ret)
    x_max = max(r.max() for r in all_ret)
    x_range = np.linspace(x_min, x_max, 300)

    max_density = max(
        max(gaussian_kde(r)(x_range).max() for r in all_ret), 1e-9
    )

    for ax, m in zip(axes, loaded_methods):
        real_kde = gaussian_kde(real_returns)
        syn_kde  = gaussian_kde(m['syn_returns'])

        ax.hist(real_returns, bins=50, density=True, alpha=0.3, color='#1565C0', edgecolor='none')
        ax.plot(x_range, real_kde(x_range), color='#1565C0', linewidth=2.5, label='Real')
        ax.hist(m['syn_returns'], bins=50, density=True, alpha=0.25, color=m['color'], edgecolor='none')
        ax.plot(x_range, syn_kde(x_range), color=m['color'], linewidth=2.5, label=m['name'])

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(0, max_density * 1.15)
        ax.set_title(f"Real vs {m['name']}", fontsize=11, fontweight='bold')
        ax.set_xlabel('Log-return', fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')

    plt.suptitle(f"{tl_cfg.TL_TARGET_ASSET}: Distribution Comparison ({n}-panel)", fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(output_dir, '01_distribution_npanel.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    print(f"  ✓ {path}")
    plt.close()


def plot_acf_npanel(real_acf, real_vol_acf, loaded_methods, output_dir, max_lag=50):
    """N-panel ACF grid for returns and volatility clustering."""
    n = len(loaded_methods)
    conf = 1.96 / np.sqrt(len(real_acf))

    for acf_type, real_acf_arr, fname, ylabel in [
        ('Returns ACF', real_acf, '02_acf_npanel.png', 'Autocorrelation'),
        ('Vol ACF (|returns|)', real_vol_acf, '03_vol_acf_npanel.png', 'Autocorrelation'),
    ]:
        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), sharey=True)
        if n == 1:
            axes = [axes]

        for ax, m in zip(axes, loaded_methods):
            syn_acf = m['metrics'].get('syn_acf' if 'Returns' in acf_type else 'syn_vol_acf',
                                       np.zeros_like(real_acf_arr))
            ax.fill_between(range(max_lag + 1), -conf, conf, color='gray', alpha=0.15)
            ax.axhline(0, color='black', linewidth=0.8, alpha=0.5)
            ax.plot(real_acf_arr[:max_lag + 1], 'o-', color='#1565C0', linewidth=2, markersize=4, label='Real')
            ax.plot(syn_acf[:max_lag + 1], 's-', color=m['color'], linewidth=2, markersize=4, label=m['name'])
            ax.set_title(f"Real vs {m['name']}", fontsize=11, fontweight='bold')
            ax.set_xlabel('Lag (days)', fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3, linestyle='--')

        plt.suptitle(f"{acf_type} Comparison ({n}-panel)", fontsize=13, fontweight='bold')
        plt.tight_layout()
        path = os.path.join(output_dir, fname)
        plt.savefig(path, bbox_inches='tight', dpi=150)
        print(f"  ✓ {path}")
        plt.close()


def plot_weight_adaptation_bar(loaded_methods, output_dir):
    """Bar chart of average L2 weight change per method."""
    from matplotlib.patches import Patch

    source_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)
    analyzer = WeightChangeAnalyzer()

    names, weights, colors = [], [], []
    for m in loaded_methods:
        actual_run = get_actual_run_name(m)
        actual_runs_dir = m.get('runs_dir', m['results_dir'])

        wc = load_weight_changes(
            source_dir, tl_cfg.TL_SOURCE_RUN_NAME,
            os.path.join(actual_runs_dir, actual_run),
            actual_run, analyzer
        )
        summary = analyzer.summarize_adaptation(wc) if wc is not None else None
        avg_l2 = summary['avg_l2_change'] if summary else 0.0

        names.append(m['name'])
        weights.append(avg_l2)
        colors.append(m['color'])

    fig, ax = plt.subplots(figsize=(max(10, 3 * len(names)), 7))
    x_pos = np.arange(len(names))
    bars = ax.bar(x_pos, weights, color=colors, alpha=0.85, edgecolor='black', linewidth=1.5)

    for bar, w in zip(bars, weights):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height(),
                f'{w:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_xlabel('Method', fontsize=13, fontweight='bold')
    ax.set_ylabel('Avg L2 Weight Change', fontsize=13, fontweight='bold')
    ax.set_title('Weight Adaptation Magnitude', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_axisbelow(True)

    legend_elements = [Patch(facecolor=colors[i], edgecolor='black', label=names[i])
                       for i in range(len(names))]
    ax.legend(handles=legend_elements, fontsize=11, loc='upper left', framealpha=0.95)

    plt.tight_layout()
    path = os.path.join(output_dir, '07_weight_adaptation.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    print(f"  ✓ {path}")
    plt.close()

    print("\n  Weight Adaptation Summary:")
    for name, w in zip(names, weights):
        print(f"    {name:30s}: {w:.6f}")


def build_metrics_table(loaded_methods) -> pd.DataFrame:
    metric_keys   = ['ks_statistic', 'wasserstein_distance', 'mean_error', 'std_error', 'acf_mae', 'vol_acf_mae']
    metric_labels = ['KS Statistic', 'Wasserstein Distance', 'Mean Error', 'Std Error', 'ACF MAE', 'Vol ACF MAE']

    data = {'Metric': metric_labels}
    for m in loaded_methods:
        fmts = []
        for k in metric_keys:
            v = m['metrics'].get(k, float('nan'))
            fmts.append(f"{v:.4f}" if 'error' not in k else f"{v:.6f}")
        data[m['name']] = fmts

    return pd.DataFrame(data)


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + episode_banner())
    print("\n" + "="*80)
    print("SHALLOW FREEZE METHOD COMPARISON")
    print("="*80 + "\n")

    # ── Verify prerequisites ─────────────────────────────────────────────────
    missing = []
    for m in METHODS:
        results_path = os.path.join(m['results_dir'], m['run_name'], 'evaluation_metrics.npz')
        if not os.path.exists(results_path):
            missing.append(f"  {m['name']}: {results_path}")
    if missing:
        print("Missing prerequisite results:")
        for msg in missing:
            print(msg)
        print("\nPlease run the training scripts first:")
        print("  02_finetune_baseline.py  (for 1y/3m Finetune)")
        print("  07_train_sf.py           (for Shallow Freeze)")
        print("  08_train_sf_ada.py       (for SF + ADA)")
        sys.exit(1)

    # ── Load holdout data ────────────────────────────────────────────────────
    holdout_path = tl_cfg.TARGET_HOLDOUT_PATH
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    print(f"✓ Loaded {len(holdout_returns)} holdout returns\n")

    # ── Load all method results ──────────────────────────────────────────────
    print("Loading method results...")
    loaded_methods = []
    for m in METHODS:
        metrics, syn_returns = load_method(m)
        loaded_methods.append({**m, 'metrics': metrics, 'syn_returns': syn_returns})
        print(f"  ✓ {m['name']}")
    print()

    real_acf     = loaded_methods[0]['metrics']['real_acf']
    real_vol_acf = loaded_methods[0]['metrics']['real_vol_acf']

    # ── Output directory ─────────────────────────────────────────────────────
    output_dir = os.path.join(tl_cfg.SF_PLOTS_DIR, 'comparison')
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}\n")

    # ── 1. Distribution overlay ───────────────────────────────────────────────
    print("1. Distribution overlay...")
    syn_dict = {m['name']: m['syn_returns'] for m in loaded_methods}
    color_map = {m['name']: m['color'] for m in loaded_methods}
    plot_distribution_comparison(
        real_returns=holdout_returns,
        synthetic_dict=syn_dict,
        title=f"{tl_cfg.TL_TARGET_ASSET}: Distribution Comparison (all methods)",
        bins=tl_cfg.TL_HISTOGRAM_BINS,
        save_path=os.path.join(output_dir, '00_distribution_overlay.png')
    )

    # ── 2. Distribution side-by-side ──────────────────────────────────────────
    print("2. Distribution side-by-side...")
    plot_distribution_multivariant_sidebyside(
        holdout_returns, syn_dict,
        title=f"{tl_cfg.TL_TARGET_ASSET}: Distribution Matching (Side-by-Side)",
        save_path=os.path.join(output_dir, '01b_distribution_sidebyside.png'),
        shared_axes=True
    )

    # ── 3. N-panel distribution grid ───────────────────────────────────────────
    print("3. N-panel distribution grid...")
    plot_distribution_npanel(holdout_returns, loaded_methods, output_dir)

    # ── 4. ACF overlay ───────────────────────────────────────────────────────
    print("4. ACF overlay...")
    syn_acf_dict     = {m['name']: m['metrics']['syn_acf']     for m in loaded_methods}
    syn_vol_acf_dict = {m['name']: m['metrics']['syn_vol_acf'] for m in loaded_methods}
    plot_autocorrelation(real_acf, syn_acf_dict,
                         title="Autocorrelation Function (all methods)",
                         save_path=os.path.join(output_dir, '04_acf_overlay.png'))
    plot_autocorrelation(real_vol_acf, syn_vol_acf_dict,
                         title="Volatility Clustering |Returns| ACF (all methods)",
                         save_path=os.path.join(output_dir, '05_vol_acf_overlay.png'))

    # ── 5. ACF side-by-side ───────────────────────────────────────────────────
    print("5. ACF side-by-side...")
    plot_acf_multivariant_sidebyside(real_acf, syn_acf_dict,
                                     title="Autocorrelation Function (Side-by-Side)",
                                     save_path=os.path.join(output_dir, '04b_acf_sidebyside.png'))
    plot_acf_multivariant_sidebyside(real_vol_acf, syn_vol_acf_dict,
                                     title="Volatility Clustering |Returns| ACF (Side-by-Side)",
                                     save_path=os.path.join(output_dir, '05b_vol_acf_sidebyside.png'))

    # ── 6. N-panel ACF + Vol ACF grid ─────────────────────────────────────────
    print("6. N-panel ACF grids...")
    plot_acf_npanel(real_acf, real_vol_acf, loaded_methods, output_dir)

    # ── 7. Training curves ────────────────────────────────────────────────────
    print("7. Training curves...")
    losses_dict = {}
    for m in loaded_methods:
        actual_run = get_actual_run_name(m)
        c_loss, g_loss = load_training_losses(
            os.path.join(m['runs_dir'], actual_run), actual_run
        )
        if c_loss is not None:
            losses_dict[m['name']] = (c_loss, g_loss)

    if losses_dict:
        plot_training_curves(losses_dict,
                             save_path=os.path.join(output_dir, '06_training_curves.png'))
    else:
        print("  ⚠ Training curves skipped (loss files not found)")

    # ── 8. Weight adaptation bar chart ───────────────────────────────────────
    print("8. Weight adaptation chart...")
    try:
        plot_weight_adaptation_bar(loaded_methods, output_dir)
    except Exception as e:
        print(f"  ⚠ Weight adaptation skipped: {e}")

    # ── 9. Summary metrics table ──────────────────────────────────────────────
    print("9. Summary metrics table...")
    df = build_metrics_table(loaded_methods)
    print("\n" + df.to_string(index=False))
    table_path = os.path.join(output_dir, 'comparison_table.csv')
    df.to_csv(table_path, index=False)
    print(f"\n  ✓ {table_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("COMPARISON SUMMARY (KS Statistic, lower is better)")
    print(f"{'='*80}\n")

    baseline_ks = loaded_methods[1]['metrics']['ks_statistic']  # 3m Finetune
    for m in loaded_methods:
        ks = m['metrics']['ks_statistic']
        imp = ((baseline_ks - ks) / baseline_ks) * 100
        sign = 'better' if imp > 0 else 'worse'
        print(f"  {m['name']:25s}: KS = {ks:.4f}  ({abs(imp):.1f}% {sign} vs 3m baseline)")

    print(f"\n✓ All plots saved to: {output_dir}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
