"""
04: Baseline Evaluation

Generates all comparison plots for the 1y vs 3m baseline finetuning runs:
  - Overlay distribution comparison (histogram + KDE)
  - Side-by-side distribution, ACF, Vol ACF, and moment plots
  - Training curves
  - Weight changes and adaptation diagnostic
  - Summary metrics CSV table

Prerequisites:
- Run 02_finetune_baseline.py first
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

import numpy as np
import pandas as pd
from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.evaluation import StylizedFactsEvaluator, WeightChangeAnalyzer
from experiments.utils.visualization import (
    plot_distribution_comparison,
    plot_distribution_with_kde,
    plot_autocorrelation,
    plot_stylized_facts,
    plot_moment_comparison,
    plot_training_curves,
    plot_weight_changes,
    plot_adaptation_diagnostic,
    plot_acf_multivariant_sidebyside,
    plot_distribution_multivariant_sidebyside,
    plot_moment_comparison,
)
from experiments.utils.results_io import load_results as _load_results, load_training_losses, load_weight_changes as _load_weight_changes
from experiments.configs.episodes import episode_banner


def load_results(run_name):
    metrics, syn_returns = _load_results(tl_cfg.BASELINE_RESULTS_DIR, run_name)
    print(f"  Loaded results for: {run_name}")
    return metrics, syn_returns


def main():
    print("\n" + episode_banner())
    print("\n" + "="*70)
    print("BASELINE EVALUATION: 1y vs 3m Finetuning")
    print("="*70 + "\n")

    for run_name in [tl_cfg.TL_FINETUNE_1Y_RUN_NAME, tl_cfg.TL_FINETUNE_3M_RUN_NAME]:
        run_dir = os.path.join(tl_cfg.BASELINE_RESULTS_DIR, run_name)
        if not os.path.exists(run_dir):
            raise FileNotFoundError(
                f"Results not found: {run_dir}\n"
                "Please run 02_finetune_baseline.py first."
            )

    holdout_path = tl_cfg.TARGET_HOLDOUT_PATH
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    print(f"✓ Loaded {len(holdout_returns)} holdout returns\n")

    print("Loading experiment results...")
    results_1y, syn_returns_1y = load_results(tl_cfg.TL_FINETUNE_1Y_RUN_NAME)
    results_3m, syn_returns_3m = load_results(tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    print("✓ Results loaded\n")

    results_dict = {
        '1y finetune': results_1y,
        '3m finetune': results_3m,
    }

    # ── Output directories ──────────────────────────────────────────────────
    overlay_dir = tl_cfg.BASELINE_PLOTS_DIR
    sidebyside_dir = os.path.join(tl_cfg.BASELINE_PLOTS_DIR, 'final_final_baseline')
    os.makedirs(overlay_dir, exist_ok=True)
    os.makedirs(sidebyside_dir, exist_ok=True)

    evaluator = StylizedFactsEvaluator()

    # ── Overlay plots ───────────────────────────────────────────────────────
    print("Creating overlay distribution plot...")
    plot_distribution_comparison(
        real_returns=holdout_returns,
        synthetic_dict={'1y finetune': syn_returns_1y, '3m finetune': syn_returns_3m},
        title=f"{tl_cfg.TL_TARGET_ASSET}: Real holdout vs simulated",
        bins=tl_cfg.TL_HISTOGRAM_BINS,
        save_path=os.path.join(overlay_dir, 'distribution_comparison_baseline.png')
    )

    print("Creating KDE distribution plot...")
    plot_distribution_with_kde(
        real_returns=holdout_returns,
        synthetic_dict={'1y finetune': syn_returns_1y, '3m finetune': syn_returns_3m},
        title=f"{tl_cfg.TL_TARGET_ASSET}: Distribution Matching (Real vs Synthetic)",
        bins=tl_cfg.TL_HISTOGRAM_BINS,
        save_path=os.path.join(overlay_dir, 'distribution_kde_baseline.png')
    )

    print("Creating stylized facts comparison...")
    evaluator.compare_experiments(results_dict)
    plot_stylized_facts(results_dict, save_path=os.path.join(overlay_dir, 'stylized_facts_comparison.png'))

    print("Creating ACF comparison plots...")
    real_acf = results_1y['real_acf']
    syn_acf_dict = {'1y finetune': results_1y['syn_acf'], '3m finetune': results_3m['syn_acf']}
    plot_autocorrelation(real_acf, syn_acf_dict,
                         title="Autocorrelation Function Comparison",
                         save_path=os.path.join(overlay_dir, 'acf_comparison.png'))

    real_vol_acf = results_1y['real_vol_acf']
    syn_vol_acf_dict = {'1y finetune': results_1y['syn_vol_acf'], '3m finetune': results_3m['syn_vol_acf']}
    plot_autocorrelation(real_vol_acf, syn_vol_acf_dict,
                         title="Volatility Clustering (|returns| ACF) Comparison",
                         save_path=os.path.join(overlay_dir, 'vol_acf_comparison.png'))

    print("Creating moment comparison plot...")
    plot_moment_comparison(results_dict, save_path=os.path.join(overlay_dir, 'moment_comparison.png'))

    print("Creating training curves plot...")
    c_losses_1y, g_losses_1y = load_training_losses(
        os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_FINETUNE_1Y_RUN_NAME),
        tl_cfg.TL_FINETUNE_1Y_RUN_NAME
    )
    c_losses_3m, g_losses_3m = load_training_losses(
        os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_FINETUNE_3M_RUN_NAME),
        tl_cfg.TL_FINETUNE_3M_RUN_NAME
    )
    if c_losses_1y is not None and c_losses_3m is not None:
        plot_training_curves(
            {'1y finetune': (c_losses_1y, g_losses_1y), '3m finetune': (c_losses_3m, g_losses_3m)},
            save_path=os.path.join(overlay_dir, 'training_curves.png')
        )
    else:
        print("  ⚠ Skipping training curves (loss files not found)")

    print("Computing weight changes...")
    analyzer = WeightChangeAnalyzer()
    source_artifact_dir = os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)

    wc_1y = _load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_FINETUNE_1Y_RUN_NAME),
        tl_cfg.TL_FINETUNE_1Y_RUN_NAME, analyzer
    )
    wc_3m = _load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join(tl_cfg.BASELINE_RUNS_DIR, tl_cfg.TL_FINETUNE_3M_RUN_NAME),
        tl_cfg.TL_FINETUNE_3M_RUN_NAME, analyzer
    )

    if wc_1y is not None and wc_3m is not None:
        wc_dict = {'1y finetune': wc_1y, '3m finetune': wc_3m}
        plot_weight_changes(wc_dict, save_path=os.path.join(overlay_dir, 'weight_changes.png'))
        plot_adaptation_diagnostic(wc_dict, {},
                                   {'1y finetune': results_1y, '3m finetune': results_3m},
                                   save_path=os.path.join(overlay_dir, 'adaptation_diagnostic.png'))
        for name, wc in wc_dict.items():
            analyzer.print_weight_changes(wc, name)
    else:
        print("  ℹ Skipping weight changes (model weights not found)")

    # ── Side-by-side plots ───────────────────────────────────────────────────
    print("\nCreating side-by-side distribution plots...")
    plot_distribution_multivariant_sidebyside(holdout_returns,
                                 {'1y finetune': syn_returns_1y, '3m finetune': syn_returns_3m},
                                 title=f"{tl_cfg.TL_TARGET_ASSET}: Distribution Matching (Side-by-Side)",
                                 save_path=os.path.join(sidebyside_dir, 'distribution_comparison_sidebyside.png'))

    print("Creating side-by-side ACF plots...")
    plot_acf_multivariant_sidebyside(real_acf, syn_acf_dict,
                                    title="Autocorrelation Function (Side-by-Side)",
                                    save_path=os.path.join(sidebyside_dir, 'acf_comparison_sidebyside.png'))

    plot_acf_multivariant_sidebyside(real_vol_acf, syn_vol_acf_dict,
                                    title="Volatility Clustering (|Returns| ACF) (Side-by-Side)",
                                    save_path=os.path.join(sidebyside_dir, 'vol_acf_comparison_sidebyside.png'))

    print("Creating side-by-side moment plots...")
    plot_moment_comparison(results_dict,
                           save_path=os.path.join(sidebyside_dir, 'moment_comparison_sidebyside.png'))

    if c_losses_1y is not None and c_losses_3m is not None:
        plot_training_curves(
            {'1y finetune': (c_losses_1y, g_losses_1y), '3m finetune': (c_losses_3m, g_losses_3m)},
            save_path=os.path.join(sidebyside_dir, 'training_curves.png')
        )

    # ── Summary table ────────────────────────────────────────────────────────
    print("\nCreating summary table...")
    metric_keys = ['ks_statistic', 'wasserstein_distance', 'mean_error', 'std_error', 'acf_mae', 'vol_acf_mae']
    metric_labels = ['KS Statistic', 'Wasserstein Distance', 'Mean Error', 'Std Error', 'ACF MAE', 'Vol ACF MAE']

    summary_data = {'Metric': metric_labels}
    for label, res in [('1y Finetune', results_1y), ('3m Finetune', results_3m)]:
        fmts = [f"{res[k]:.4f}" if 'error' not in k else f"{res[k]:.6f}" for k in metric_keys]
        summary_data[label] = fmts

    df = pd.DataFrame(summary_data)
    print("\n" + df.to_string(index=False))
    table_path = os.path.join(overlay_dir, 'baseline_comparison_table.csv')
    df.to_csv(table_path, index=False)
    print(f"\n✓ Saved summary table to: {table_path}")

    # ── Conclusion ───────────────────────────────────────────────────────────
    ks_1y = results_1y['ks_statistic']
    ks_3m = results_3m['ks_statistic']
    gap = ((ks_3m - ks_1y) / ks_3m) * 100

    print(f"\n{'='*70}")
    print("BASELINE SUMMARY")
    print(f"{'='*70}")
    print(f"\n1y finetune (gold standard): KS = {ks_1y:.4f}")
    print(f"3m finetune (baseline):      KS = {ks_3m:.4f}")
    print(f"Performance gap:             {gap:.1f}% worse with 3m data")
    print(f"\n✓ All plots saved to: {overlay_dir}")
    print(f"✓ Side-by-side plots saved to: {sidebyside_dir}")
    print(f"\nNext step: python experiments/07_train_sf.py")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
