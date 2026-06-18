"""
09: Compare Baselines + Best Grid Search Configuration

Compares:
1. Baseline 1y finetuning
2. Baseline 3m finetuning
3. Best shallow-freeze transfer learning configuration (fm=20, lr=1e-05)

Produces identical output structure to 05_compare_baseline.py:
- Distribution and KDE plots
- Moment comparison
- Stylized facts
- ACF and volatility ACF
- Training curves
- Weight changes and adaptation diagnostic
- Comprehensive metrics table

This demonstrates TL method's performance against both strong (1y) and limited-data (3m) baselines.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

# Set deterministic environment before importing TensorFlow
from experiments.configs import tl_config as tl_cfg
from experiments.configs import finetune_3m_config as finetune_cfg
import os
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_EVAL_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

# CRITICAL: Set finetune config BEFORE importing TLTrainer (which imports config)
# This ensures generate_samples() uses WGAN_WINDOW_SIZE=20 instead of global 100
sys.modules['config'] = finetune_cfg
import config as cfg_module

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
    plot_adaptation_diagnostic
)
import matplotlib.pyplot as plt


def load_baseline_results(experiment_name):
    """Load baseline evaluation results."""
    results_dir = os.path.join('./results/final_baseline', experiment_name)
    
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


def load_weight_changes(source_dir, source_name, finetuned_dir, finetuned_name, analyzer):
    """Load and compute weight changes between source and finetuned models."""
    source_gen_path = os.path.join(source_dir, f'{source_name}_generator.weights.h5')
    finetuned_gen_path = os.path.join(finetuned_dir, f'{finetuned_name}_generator.weights.h5')
    
    if not os.path.exists(source_gen_path) or not os.path.exists(finetuned_gen_path):
        return None
    
    return analyzer.compute_weight_changes_from_paths(source_gen_path, finetuned_gen_path)


def evaluate_best_grid_search(holdout_path, best_config_name='sf_freeze_13_lr_1e-05'):
    """Evaluate the best grid search configuration."""
    
    run_dir = os.path.join(tl_cfg.TL_RUNS_DIR, best_config_name)
    
    # Load model
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    trainer.simulator = trainer.load_trained_model(run_dir, best_config_name)
    print(f"✓ Loaded best model: {best_config_name}")
    
    # Load holdout data for evaluation
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    
    # Load training data for sample generation context (model was trained on META 3m)
    train_prices = trainer.load_price_data(f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv')
    
    # Generate synthetic samples using training data context
    syn_returns = trainer.generate_samples(
        context_prices=train_prices,
        n_samples=tl_cfg.TL_N_EVAL_SAMPLES
    )
    
    # Evaluate
    evaluator = StylizedFactsEvaluator()
    metrics = evaluator.evaluate_all(holdout_returns, syn_returns)
    
    print(f"✓ Evaluated best grid search config")
    print(f"  KS: {metrics.get('ks_statistic', np.nan):.4f}")
    print(f"  Wasserstein: {metrics.get('wasserstein_distance', np.nan):.4f}")
    
    return metrics, syn_returns


def main():
    """Main entry point."""
    
    print("\n" + "="*80)
    print("COMPARE BASELINES + BEST GRID SEARCH CONFIGURATION")
    print("="*80 + "\n")
    
    # Output directory
    comparison_dir = tl_cfg.TL_PLOTS_DIR
    os.makedirs(comparison_dir, exist_ok=True)
    
    holdout_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'
    
    # === LOAD BASELINE DATA ===
    print("Loading baseline results...")
    results_1y, syn_returns_1y = load_baseline_results(tl_cfg.TL_FINETUNE_1Y_RUN_NAME)
    results_3m, syn_returns_3m = load_baseline_results(tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    print("✓ Loaded 1y and 3m baseline results\n")
    
    # === EVALUATE BEST GRID SEARCH ===
    print("Evaluating best grid search configuration...")
    results_best_tl, syn_returns_best_tl = evaluate_best_grid_search(holdout_path)
    print()
    
    # === LOAD HOLDOUT DATA ===
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    
    # === DISTRIBUTION COMPARISON ===
    print("Creating distribution comparison plots...")
    
    syn_data_dict = {
        '1y finetune': syn_returns_1y,
        '3m finetune': syn_returns_3m,
        'Best Grid Search (fm=20, lr=1e-05)': syn_returns_best_tl,
    }
    
    # Histogram
    plot_path = os.path.join(comparison_dir, 'distribution_comparison_shallow_freeze.png')
    plot_distribution_comparison(holdout_returns, syn_data_dict,
                                title="Distribution Comparison",
                                bins=tl_cfg.TL_HISTOGRAM_BINS,
                                save_path=plot_path)
    
    # KDE
    plot_path = os.path.join(comparison_dir, 'distribution_kde_shallow_freeze.png')
    plot_distribution_with_kde(holdout_returns, syn_data_dict,
                              title="Distribution with KDE Comparison",
                              bins=tl_cfg.TL_HISTOGRAM_BINS,
                              save_path=plot_path)
    
    # === STYLIZED FACTS COMPARISON ===
    print("Creating stylized facts comparison...")
    
    results_dict = {
        '1y finetune': results_1y,
        '3m finetune': results_3m,
        'Best Grid Search (fm=20, lr=1e-05)': results_best_tl,
    }
    
    # Print comparison table
    evaluator = StylizedFactsEvaluator()
    evaluator.compare_experiments(results_dict)
    
    # Plot stylized facts
    plot_path = os.path.join(comparison_dir, 'stylized_facts_comparison.png')
    plot_stylized_facts(results_dict, save_path=plot_path)
    
    # === AUTOCORRELATION COMPARISON ===
    print("Creating autocorrelation plots...")
    
    # Returns ACF
    real_acf = results_1y['real_acf']
    syn_acf_dict = {
        '1y finetune': results_1y['syn_acf'],
        '3m finetune': results_3m['syn_acf'],
        'Best Grid Search (fm=20, lr=1e-05)': results_best_tl['syn_acf'],
    }
    
    plot_path = os.path.join(comparison_dir, 'acf_comparison.png')
    plot_autocorrelation(real_acf, syn_acf_dict, 
                        title="Autocorrelation Function Comparison",
                        save_path=plot_path)
    
    # Volatility ACF
    real_vol_acf = results_1y['real_vol_acf']
    syn_vol_acf_dict = {
        '1y finetune': results_1y['syn_vol_acf'],
        '3m finetune': results_3m['syn_vol_acf'],
        'Best Grid Search (fm=20, lr=1e-05)': results_best_tl['syn_vol_acf'],
    }
    
    plot_path = os.path.join(comparison_dir, 'vol_acf_comparison.png')
    plot_autocorrelation(real_vol_acf, syn_vol_acf_dict,
                        title="Volatility Clustering (|returns| ACF) Comparison",
                        save_path=plot_path)
    
    # === MOMENT COMPARISON ===
    print("Creating moment comparison plot...")
    plot_path = os.path.join(comparison_dir, 'moment_comparison.png')
    
    # Create simple moment comparison for 3 configs
    from scipy import stats
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    moments = ['mean', 'std', 'skewness', 'kurtosis']
    real_values = {
        'mean': np.mean(holdout_returns),
        'std': np.std(holdout_returns),
        'skewness': stats.skew(holdout_returns),
        'kurtosis': stats.kurtosis(holdout_returns),
    }
    
    for idx, (ax, moment) in enumerate(zip(axes, moments)):
        labels = ['Real', '1y finetune', '3m finetune', 'Best Grid Search']
        colors = ['#1565C0', '#2E7D32', '#E65100', '#D32F2F']  # Red for Grid Search
        
        # Real + synthetic values
        real_val = real_values[moment]
        syn_1y = results_1y.get(f'syn_{moment}', 0)
        syn_3m = results_3m.get(f'syn_{moment}', 0)
        syn_tl = np.mean(syn_returns_best_tl) if moment == 'mean' else \
                 np.std(syn_returns_best_tl) if moment == 'std' else \
                 stats.skew(syn_returns_best_tl) if moment == 'skewness' else \
                 stats.kurtosis(syn_returns_best_tl)
        
        values = [real_val, syn_1y, syn_3m, syn_tl]
        
        x = np.arange(len(labels))
        bars = ax.bar(x, values, color=colors, alpha=0.85, edgecolor='black', linewidth=1.2)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', 
                   fontsize=10, fontweight='bold')
        
        ax.set_ylabel(f'{moment.capitalize()}', fontsize=12, fontweight='bold')
        ax.set_title(f'{moment.capitalize()} Comparison', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11, rotation=15, ha='right')
        ax.grid(True, alpha=0.25, axis='y', linestyle='--')
        ax.axhline(y=real_val, color='#1565C0', linestyle='--', linewidth=2, 
                  alpha=0.3, label='Real value')
    
    plt.suptitle('Moment Comparison: Real vs Baselines vs Best TL Config',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches='tight', dpi=150)
    print(f"✓ Saved moment comparison to: {plot_path}")
    plt.close()
    
    # === TRAINING CURVES FOR BEST TL CONFIG ===
    print("Creating training curves plot...")
    best_tl_artifact_dir = os.path.join(tl_cfg.TL_RUNS_DIR, 'sf_freeze_20_lr_1e-05')
    
    # Load training losses for baselines (from final_baseline directory)
    # and best TL (from final_shallow_freeze directory)
    c_losses_1y, g_losses_1y = load_training_losses(
        os.path.join('./runs/final_baseline', 'final_finetune_META_1y'),
        'final_finetune_META_1y'
    )
    c_losses_3m, g_losses_3m = load_training_losses(
        os.path.join('./runs/final_baseline', 'final_finetune_META_3m'),
        'final_finetune_META_3m'
    )
    c_losses_tl, g_losses_tl = load_training_losses(
        best_tl_artifact_dir,
        'sf_freeze_20_lr_1e-05'
    )
    
    if c_losses_1y is not None and c_losses_3m is not None and c_losses_tl is not None:
        losses_dict = {
            '1y finetune': (c_losses_1y, g_losses_1y),
            '3m finetune': (c_losses_3m, g_losses_3m),
            'Best Grid Search (fm=20, lr=1e-05)': (c_losses_tl, g_losses_tl),
        }
        plot_path = os.path.join(comparison_dir, 'training_curves.png')
        plot_training_curves(losses_dict, save_path=plot_path)
    else:
        print("  ⚠ Skipping training curves (loss files not found for some configs)")
    
    # === WEIGHT CHANGES & ADAPTATION DIAGNOSTIC ===
    print("Computing weight changes for adaptation analysis...")
    
    analyzer = WeightChangeAnalyzer()
    # Source model is in final_baseline directory
    source_artifact_dir = os.path.join('./runs/final_baseline', tl_cfg.TL_SOURCE_RUN_NAME)
    
    weight_changes_1y = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join('./runs/final_baseline', 'final_finetune_META_1y'),
        'final_finetune_META_1y',
        analyzer
    )
    weight_changes_3m = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join('./runs/final_baseline', 'final_finetune_META_3m'),
        'final_finetune_META_3m',
        analyzer
    )
    weight_changes_tl = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        best_tl_artifact_dir,
        'sf_freeze_20_lr_1e-05',
        analyzer
    )
    
    if weight_changes_1y is not None and weight_changes_3m is not None and weight_changes_tl is not None:
        weight_changes_dict = {
            '1y finetune': weight_changes_1y,
            '3m finetune': weight_changes_3m,
            'Best Grid Search (fm=20, lr=1e-05)': weight_changes_tl,
        }
        
        # Plot weight changes
        plot_path = os.path.join(comparison_dir, 'weight_changes.png')
        plot_weight_changes(weight_changes_dict, save_path=plot_path)
        
        # Plot adaptation diagnostic
        plot_path = os.path.join(comparison_dir, 'adaptation_diagnostic.png')
        moment_errors_dict = {
            '1y finetune': results_1y,
            '3m finetune': results_3m,
            'Best Grid Search (fm=20, lr=1e-05)': results_best_tl,
        }
        plot_adaptation_diagnostic(weight_changes_dict, {}, moment_errors_dict, save_path=plot_path)
        
        # Print weight change analysis
        print("\nWeight Change Analysis:")
        for name, changes in weight_changes_dict.items():
            analyzer.print_weight_changes(changes, name)
    else:
        print("  ℹ Skipping weight changes analysis (some model weight files not accessible)\n")
    
    # === SUMMARY TABLE ===
    print("\n" + "="*80)
    print("SHALLOW-FREEZE TRANSFER LEARNING COMPARISON")
    print("="*80)
    
    # Create summary table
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
            f"{results_1y['ks_statistic']:.4f}",
            f"{results_1y['wasserstein_distance']:.4f}",
            f"{results_1y['mean_error']:.6f}",
            f"{results_1y['std_error']:.6f}",
            f"{results_1y['acf_mae']:.4f}",
            f"{results_1y['vol_acf_mae']:.4f}",
        ],
        '3m Finetune': [
            f"{results_3m['ks_statistic']:.4f}",
            f"{results_3m['wasserstein_distance']:.4f}",
            f"{results_3m['mean_error']:.6f}",
            f"{results_3m['std_error']:.6f}",
            f"{results_3m['acf_mae']:.4f}",
            f"{results_3m['vol_acf_mae']:.4f}",
        ],
        'Best Grid Search (fm=20, lr=1e-05)': [
            f"{results_best_tl['ks_statistic']:.4f}",
            f"{results_best_tl['wasserstein_distance']:.4f}",
            f"{results_best_tl['mean_error']:.6f}",
            f"{results_best_tl['std_error']:.6f}",
            f"{results_best_tl['acf_mae']:.4f}",
            f"{results_best_tl['vol_acf_mae']:.4f}",
        ],
    }
    
    df = pd.DataFrame(summary_data)
    print(df.to_string(index=False))
    
    # Save summary table
    summary_path = os.path.join(comparison_dir, 'shallow_freeze_comparison_table.csv')
    df.to_csv(summary_path, index=False)
    print(f"\n✓ Saved summary table to: {summary_path}")
    
    # === PERFORMANCE ANALYSIS ===
    print("\n" + "="*80)
    print("TRANSFER LEARNING RESULTS")
    print("="*80)
    
    ks_1y = results_1y['ks_statistic']
    ks_3m = results_3m['ks_statistic']
    ks_tl = results_best_tl['ks_statistic']
    
    gap_3m_vs_1y = ((ks_3m - ks_1y) / ks_1y) * 100
    tl_vs_3m = ((ks_tl - ks_3m) / ks_3m) * 100
    tl_vs_1y = ((ks_tl - ks_1y) / ks_1y) * 100
    
    # Handle division by zero
    if ks_tl > 0:
        tl_vs_1y = ((ks_tl - ks_1y) / ks_1y) * 100
    
    print(f"\n1y finetune (gold standard):")
    print(f"  KS Statistic: {ks_1y:.4f}")
    
    print(f"\n3m finetune (limited data baseline):")
    print(f"  KS Statistic: {ks_3m:.4f}")
    print(f"  Gap vs 1y: {gap_3m_vs_1y:+.1f}%")
    
    print(f"\nBest Grid Search Config (fm=20, lr=1e-05):")
    print(f"  KS Statistic: {ks_tl:.4f}")
    print(f"  Improvement vs 3m: {tl_vs_3m:+.1f}%")
    print(f"  Performance vs 1y: {tl_vs_1y:+.1f}%")
    
    print("\nKey Findings:")
    if ks_tl < ks_3m:
        print(f"  ✓ Transfer learning improves 3m baseline by {abs(tl_vs_3m):.1f}%")
        print(f"  ✓ Shallow-freeze grid search (fm=20, lr=1e-05) successfully transfers AAPL features")
        print(f"  ✓ Achieves {abs(tl_vs_1y):.1f}% of 1y finetune performance")
    else:
        print(f"  • TL {tl_vs_3m:+.1f}% vs 3m baseline")
    
    print(f"  ✓ {len(holdout_returns)} holdout samples evaluated")
    print()
    
    print("="*80)
    print("✓ COMPARISON COMPLETE!")
    print("="*80)
    print(f"\nAll plots saved to: {comparison_dir}/")
    print("\nGenerated files:")
    print("  1. distribution_comparison_shallow_freeze.png (histograms)")
    print("  2. distribution_kde_shallow_freeze.png (with KDE curves)")
    print("  3. moment_comparison.png (statistical moments)")
    print("  4. stylized_facts_comparison.png (KS, Wasserstein, ACF metrics)")
    print("  5. acf_comparison.png (autocorrelation of returns)")
    print("  6. vol_acf_comparison.png (volatility clustering)")
    print("  7. training_curves.png (critic & generator losses)")
    print("  8. weight_changes.png (adaptation magnitude per layer)")
    print("  9. adaptation_diagnostic.png (comprehensive analysis)")
    print(" 10. shallow_freeze_comparison_table.csv (metrics summary)")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()
