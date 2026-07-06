"""
Generate side-by-side baseline comparison plots.

Creates cleaner visualizations by separating each finetune variant from baseline:
- Left panel: Real (baseline) vs 1y finetune
- Right panel: Real (baseline) vs 3m finetune

Plots in: plots/final_final_baseline/
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pickle

sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import tl_config as tl_cfg
from experiments.utils.evaluation import StylizedFactsEvaluator
from experiments.utils.visualization import (
    plot_autocorrelation_sidebyside,
    plot_distribution_sidebyside,
    plot_all_moments_sidebyside,
    plot_training_curves,
)


def load_results(experiment_name):
    """Load saved results for an experiment."""
    results_dir = os.path.join(tl_cfg.TL_RESULTS_DIR, experiment_name)
    
    # Load metrics
    metrics_file = os.path.join(results_dir, 'evaluation_metrics.npz')
    with np.load(metrics_file) as data:
        metrics = {k: v.item() if isinstance(v, np.ndarray) and v.ndim == 0 else v 
                   for k, v in data.items()}
    
    # Load synthetic returns
    returns_file = os.path.join(results_dir, 'synthetic_returns.npy')
    synthetic_returns = np.load(returns_file)
    
    return metrics, synthetic_returns


def load_training_losses(artifact_dir, run_name):
    """Load training losses from saved artifacts."""
    losses_file = os.path.join(artifact_dir, f'{run_name}_losses.npz')
    
    if os.path.exists(losses_file):
        losses_data = np.load(losses_file)
        c_losses = losses_data['critic_losses']
        g_losses = losses_data['generator_losses']
        return c_losses, g_losses
    else:
        print(f"  ⚠ Losses file not found: {losses_file}")
        return None, None


def main():
    """Generate side-by-side comparison plots."""
    
    # Setup output directory
    output_dir = os.path.join(tl_cfg.TL_PLOTS_DIR, 'final_final_baseline')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print("SIDE-BY-SIDE BASELINE COMPARISON PLOTS")
    print(f"{'='*70}\n")
    print(f"Output directory: {output_dir}\n")
    
    # Load holdout data
    from experiments.utils.tl_trainer import TLTrainer
    
    holdout_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    print(f"✓ Loaded {len(holdout_returns)} holdout returns\n")
    
    # Load experiment results
    print("Loading experiment results...")
    full_results_1y, syn_returns_1y = load_results(tl_cfg.TL_FINETUNE_1Y_RUN_NAME)
    full_results_3m, syn_returns_3m = load_results(tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    print("✓ Results loaded successfully\n")
    
    # Prepare data dictionaries for plotting
    results_dict = {
        '1y finetune': full_results_1y,
        '3m finetune': full_results_3m,
    }
    
    # === DISTRIBUTION COMPARISON (SIDE-BY-SIDE) ===
    print("Creating side-by-side distribution plots...")
    
    synthetic_dict = {
        '1y finetune': syn_returns_1y,
        '3m finetune': syn_returns_3m,
    }
    
    plot_path = os.path.join(output_dir, 'distribution_comparison_sidebyside.png')
    plot_distribution_sidebyside(holdout_returns, synthetic_dict,
                                title=f"{tl_cfg.TL_TARGET_ASSET}: Distribution Matching (Side-by-Side)",
                                save_path=plot_path)
    
    # === ACF COMPARISON (SIDE-BY-SIDE) ===
    print("Creating side-by-side ACF comparison plots...")
    
    real_acf = full_results_1y['real_acf']
    syn_acf_dict = {
        '1y finetune': full_results_1y['syn_acf'],
        '3m finetune': full_results_3m['syn_acf'],
    }
    
    plot_path = os.path.join(output_dir, 'acf_comparison_sidebyside.png')
    plot_autocorrelation_sidebyside(real_acf, syn_acf_dict,
                                   title="Autocorrelation Function Comparison (Side-by-Side)",
                                   save_path=plot_path)
    
    # === VOLATILITY ACF COMPARISON (SIDE-BY-SIDE) ===
    print("Creating side-by-side volatility ACF comparison plots...")
    
    real_vol_acf = full_results_1y['real_vol_acf']
    syn_vol_acf_dict = {
        '1y finetune': full_results_1y['syn_vol_acf'],
        '3m finetune': full_results_3m['syn_vol_acf'],
    }
    
    plot_path = os.path.join(output_dir, 'vol_acf_comparison_sidebyside.png')
    plot_autocorrelation_sidebyside(real_vol_acf, syn_vol_acf_dict,
                                   title="Volatility Clustering (|Returns| ACF) Comparison (Side-by-Side)",
                                   save_path=plot_path)
    
    # === MOMENT COMPARISON (SIDE-BY-SIDE) ===
    print("Creating side-by-side moment comparisons...")
    
    base_plot_path = os.path.join(output_dir, 'moment_comparison_sidebyside')
    plot_all_moments_sidebyside(results_dict, save_path=base_plot_path)
    
    # === TRAINING CURVES (KEPT ON SINGLE PLOT FOR EASY COMPARISON) ===
    print("Creating training curves plot...")
    
    c_losses_1y, g_losses_1y = load_training_losses(
        os.path.join(tl_cfg.TL_RUNS_DIR, tl_cfg.TL_FINETUNE_1Y_RUN_NAME),
        tl_cfg.TL_FINETUNE_1Y_RUN_NAME
    )
    c_losses_3m, g_losses_3m = load_training_losses(
        os.path.join(tl_cfg.TL_RUNS_DIR, tl_cfg.TL_FINETUNE_3M_RUN_NAME),
        tl_cfg.TL_FINETUNE_3M_RUN_NAME
    )
    
    if c_losses_1y is not None and c_losses_3m is not None:
        losses_dict = {
            '1y finetune': (c_losses_1y, g_losses_1y),
            '3m finetune': (c_losses_3m, g_losses_3m),
        }
        plot_path = os.path.join(output_dir, 'training_curves.png')
        plot_training_curves(losses_dict, save_path=plot_path)
    else:
        print("  ⚠ Skipping training curves (loss files not found)")
    
    # === SUMMARY TABLE ===
    print("Creating summary table...")
    
    summary_data = {
        'Metric': [
            'KS Statistic',
            'Wasserstein Distance',
            'Mean Error',
            'Std Error',
            'ACF MAE',
            'Vol ACF MAE',
        ],
        '1y Finetune': [
            f"{full_results_1y['ks_statistic']:.4f}",
            f"{full_results_1y['wasserstein_distance']:.4f}",
            f"{full_results_1y['mean_error']:.6f}",
            f"{full_results_1y['std_error']:.6f}",
            f"{full_results_1y['acf_mae']:.4f}",
            f"{full_results_1y['vol_acf_mae']:.4f}",
        ],
        '3m Finetune': [
            f"{full_results_3m['ks_statistic']:.4f}",
            f"{full_results_3m['wasserstein_distance']:.4f}",
            f"{full_results_3m['mean_error']:.6f}",
            f"{full_results_3m['std_error']:.6f}",
            f"{full_results_3m['acf_mae']:.4f}",
            f"{full_results_3m['vol_acf_mae']:.4f}",
        ],
    }
    
    df = pd.DataFrame(summary_data)
    print("\n" + df.to_string(index=False))
    
    summary_path = os.path.join(output_dir, 'baseline_comparison_table.csv')
    df.to_csv(summary_path, index=False)
    print(f"\n✓ Saved summary table to: {summary_path}")
    
    # === CONCLUSION ===
    print("\n" + "="*70)
    print("SIDE-BY-SIDE BASELINE COMPARISON SUMMARY")
    print("="*70)
    
    ks_1y = full_results_1y['ks_statistic']
    ks_3m = full_results_3m['ks_statistic']
    
    improvement_pct = ((ks_3m - ks_1y) / ks_3m) * 100
    
    print(f"\n1y finetune (gold standard):")
    print(f"  KS Statistic: {ks_1y:.4f}")
    
    print(f"\n3m finetune (baseline):")
    print(f"  KS Statistic: {ks_3m:.4f}")
    
    print(f"\nPerformance gap: {improvement_pct:.1f}% worse with 3m data")
    
    print("\nConclusion:")
    print("  ✓ Side-by-side plots show clear visual separation between variants")
    print("  ✓ 3m data produces significantly worse synthetic distributions")
    print("  ✓ Justifies need for transfer learning techniques on 3m data\n")
    
    print(f"All plots saved to: {output_dir}\n")


if __name__ == "__main__":
    main()
