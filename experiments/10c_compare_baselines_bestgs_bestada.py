"""
10c: Compare Baselines + Best ADA Noise Configuration

Compares:
1. Baseline 1y finetuning
2. Baseline 3m finetuning
3. Best ADA noise transfer learning configuration (from 10d ranking)

Produces comprehensive output structure:
- Distribution and KDE plots
- Moment comparison
- Stylized facts
- ACF and volatility ACF
- Training curves
- Weight changes and adaptation diagnostic
- Comprehensive metrics table

This demonstrates ADA noise augmentation's performance against both strong (1y) and limited-data (3m) baselines.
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

# CRITICAL: Set finetune config BEFORE importing TLTrainer
sys.modules['config'] = finetune_cfg
import config as cfg_module

import json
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


def get_best_ada_config():
    """Load best ADA noise configuration from 10d ranking results."""
    ranking_results_dir = './results/final_shallow_freeze/ada_noise_sweep_evaluation'
    best_config_file = os.path.join(ranking_results_dir, 'best_ada_noise_configuration.json')
    
    if not os.path.exists(best_config_file):
        print(f"❌ Error: Best config file not found at {best_config_file}")
        print(f"   Did you run 10d_ada_noise_ranking.py?")
        return None
    
    with open(best_config_file, 'r') as f:
        best_config = json.load(f)
    
    return best_config


def evaluate_best_ada_config(holdout_path, best_config):
    """Evaluate the best ADA noise configuration."""
    
    best_ada_p = best_config['ada_p']
    best_ada_noise = best_config['ada_noise']
    
    # Construct run_name from ada_p and ada_noise if not present
    if 'run_name' in best_config:
        best_run_name = best_config['run_name']
    else:
        best_run_name = f'ada_p{best_ada_p:g}_noise{best_ada_noise:g}'
    
    run_dir = os.path.join('./runs/final_shallow_freeze_ada_noise', best_run_name)
    
    # Load model
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    trainer.simulator = trainer.load_trained_model(run_dir, best_run_name)
    print(f"✓ Loaded best ADA config: {best_run_name} (p={best_ada_p}, noise={best_ada_noise})")
    
    # Load holdout data for evaluation
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    
    # Load training data for sample generation context
    train_prices = trainer.load_price_data(f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv')
    
    # Generate synthetic samples
    syn_returns = trainer.generate_samples(
        context_prices=train_prices,
        n_samples=tl_cfg.TL_N_EVAL_SAMPLES
    )
    
    # Evaluate
    evaluator = StylizedFactsEvaluator()
    metrics = evaluator.evaluate_all(holdout_returns, syn_returns)
    
    print(f"✓ Evaluated best ADA noise config")
    print(f"  KS: {metrics.get('ks_statistic', np.nan):.4f}")
    print(f"  Wasserstein: {metrics.get('wasserstein_distance', np.nan):.4f}")
    
    return best_run_name, best_ada_p, best_ada_noise, metrics, syn_returns


def main():
    """Main entry point."""
    
    print("\n" + "="*80)
    print("COMPARE BASELINES + BEST ADA NOISE CONFIGURATION")
    print("="*80 + "\n")
    
    # Get best ADA config
    print("Loading best ADA noise configuration...")
    best_config = get_best_ada_config()
    if best_config is None:
        return
    print()
    
    # Output directory
    comparison_dir = './plots/final_shallow_freeze_ada_noise'
    os.makedirs(comparison_dir, exist_ok=True)
    
    holdout_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'
    
    # === LOAD BASELINE DATA ===
    print("Loading baseline results...")
    results_1y, syn_returns_1y = load_baseline_results(tl_cfg.TL_FINETUNE_1Y_RUN_NAME)
    results_3m, syn_returns_3m = load_baseline_results(tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    print("✓ Loaded 1y and 3m baseline results\n")
    
    # === EVALUATE BEST ADA CONFIG ===
    print("Evaluating best ADA noise configuration...")
    best_run_name, best_ada_p, best_ada_noise, results_best_ada, syn_returns_best_ada = \
        evaluate_best_ada_config(holdout_path, best_config)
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
        f'Best ADA (p={best_ada_p}, noise={best_ada_noise:.4f})': syn_returns_best_ada,
    }
    
    # Histogram
    plot_path = os.path.join(comparison_dir, '01_distribution_comparison.png')
    plot_distribution_comparison(holdout_returns, syn_data_dict,
                                title="Distribution Comparison: Baselines vs Best ADA",
                                bins=tl_cfg.TL_HISTOGRAM_BINS,
                                save_path=plot_path)
    
    # KDE
    plot_path = os.path.join(comparison_dir, '02_distribution_kde.png')
    plot_distribution_with_kde(holdout_returns, syn_data_dict,
                              title="Distribution with KDE Comparison",
                              bins=tl_cfg.TL_HISTOGRAM_BINS,
                              save_path=plot_path)
    
    # === STYLIZED FACTS COMPARISON ===
    print("Creating stylized facts comparison...")
    
    results_dict = {
        '1y finetune': results_1y,
        '3m finetune': results_3m,
        f'Best ADA (p={best_ada_p}, noise={best_ada_noise:.4f})': results_best_ada,
    }
    
    # Print comparison table
    evaluator = StylizedFactsEvaluator()
    evaluator.compare_experiments(results_dict)
    
    # Plot stylized facts
    plot_path = os.path.join(comparison_dir, '04_stylized_facts.png')
    plot_stylized_facts(results_dict, save_path=plot_path)
    
    # === AUTOCORRELATION COMPARISON ===
    print("Creating autocorrelation plots...")
    
    # Returns ACF
    real_acf = results_1y['real_acf']
    syn_acf_dict = {
        '1y finetune': results_1y['syn_acf'],
        '3m finetune': results_3m['syn_acf'],
        f'Best ADA (p={best_ada_p}, noise={best_ada_noise:.4f})': results_best_ada['syn_acf'],
    }
    
    plot_path = os.path.join(comparison_dir, '05_acf_comparison.png')
    plot_autocorrelation(real_acf, syn_acf_dict, 
                        title="Autocorrelation Function (ACF) Comparison",
                        save_path=plot_path)
    
    # Volatility ACF
    real_vol_acf = results_1y['real_vol_acf']
    syn_vol_acf_dict = {
        '1y finetune': results_1y['syn_vol_acf'],
        '3m finetune': results_3m['syn_vol_acf'],
        f'Best ADA (p={best_ada_p}, noise={best_ada_noise:.4f})': results_best_ada['syn_vol_acf'],
    }
    
    plot_path = os.path.join(comparison_dir, '06_vol_acf_comparison.png')
    plot_autocorrelation(real_vol_acf, syn_vol_acf_dict,
                        title="Volatility Clustering (|returns| ACF) Comparison",
                        save_path=plot_path)
    
    # === MOMENT COMPARISON ===
    print("Creating moment comparison plot...")
    plot_path = os.path.join(comparison_dir, '03_moment_comparison.png')
    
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
        labels = ['Real', '1y finetune', '3m finetune', f'Best ADA\n(p={best_ada_p}, noise={best_ada_noise:.2f})']
        colors = ['#1565C0', '#2E7D32', '#E65100', '#D32F2F']
        
        real_val = real_values[moment]
        syn_1y = results_1y.get(f'syn_{moment}', 0)
        syn_3m = results_3m.get(f'syn_{moment}', 0)
        syn_ada = np.mean(syn_returns_best_ada) if moment == 'mean' else \
                  np.std(syn_returns_best_ada) if moment == 'std' else \
                  stats.skew(syn_returns_best_ada) if moment == 'skewness' else \
                  stats.kurtosis(syn_returns_best_ada)
        
        values = [real_val, syn_1y, syn_3m, syn_ada]
        
        x = np.arange(len(labels))
        bars = ax.bar(x, values, color=colors, alpha=0.85, edgecolor='black', linewidth=1.2)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', 
                   fontsize=10, fontweight='bold')
        
        ax.set_ylabel(f'{moment.capitalize()}', fontsize=12, fontweight='bold')
        ax.set_title(f'{moment.capitalize()} Comparison', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10, rotation=10, ha='right')
        ax.grid(True, alpha=0.25, axis='y', linestyle='--')
        ax.axhline(y=real_val, color='#1565C0', linestyle='--', linewidth=2, 
                  alpha=0.3, label='Real value')
    
    plt.suptitle('Moment Comparison: Real vs Baselines vs Best ADA Config',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(plot_path, bbox_inches='tight', dpi=150)
    print(f"✓ Saved moment comparison")
    plt.close()
    
    # === TRAINING CURVES ===
    print("Creating training curves plot...")
    best_ada_artifact_dir = os.path.join('./runs/final_shallow_freeze_ada_noise', best_run_name)
    
    c_losses_1y, g_losses_1y = load_training_losses(
        os.path.join('./runs/final_baseline', 'final_finetune_META_1y'),
        'final_finetune_META_1y'
    )
    c_losses_3m, g_losses_3m = load_training_losses(
        os.path.join('./runs/final_baseline', 'final_finetune_META_3m'),
        'final_finetune_META_3m'
    )
    c_losses_ada, g_losses_ada = load_training_losses(
        best_ada_artifact_dir,
        best_run_name
    )
    
    if c_losses_1y is not None and c_losses_3m is not None and c_losses_ada is not None:
        losses_dict = {
            '1y finetune': (c_losses_1y, g_losses_1y),
            '3m finetune': (c_losses_3m, g_losses_3m),
            f'Best ADA (p={best_ada_p}, noise={best_ada_noise:.4f})': (c_losses_ada, g_losses_ada),
        }
        plot_path = os.path.join(comparison_dir, '07_training_curves.png')
        plot_training_curves(losses_dict, save_path=plot_path)
    else:
        print("  ⚠ Skipping training curves (loss files not found)")
    
    # === WEIGHT CHANGES & ADAPTATION DIAGNOSTIC ===
    print("Computing weight changes for adaptation analysis...")
    
    analyzer = WeightChangeAnalyzer()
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
    weight_changes_ada = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        best_ada_artifact_dir,
        best_run_name,
        analyzer
    )
    
    if weight_changes_1y is not None and weight_changes_3m is not None and weight_changes_ada is not None:
        weight_changes_dict = {
            '1y finetune': weight_changes_1y,
            '3m finetune': weight_changes_3m,
            f'Best ADA (p={best_ada_p}, noise={best_ada_noise:.4f})': weight_changes_ada,
        }
        
        plot_path = os.path.join(comparison_dir, '08_weight_changes.png')
        plot_weight_changes(weight_changes_dict, save_path=plot_path)
        
        plot_path = os.path.join(comparison_dir, '09_adaptation_diagnostic.png')
        moment_errors_dict = {
            '1y finetune': results_1y,
            '3m finetune': results_3m,
            f'Best ADA (p={best_ada_p}, noise={best_ada_noise:.4f})': results_best_ada,
        }
        plot_adaptation_diagnostic(weight_changes_dict, {}, moment_errors_dict, save_path=plot_path)
        
        print("\nWeight Change Analysis:")
        for name, changes in weight_changes_dict.items():
            analyzer.print_weight_changes(changes, name)
    else:
        print("  ℹ Skipping weight changes analysis (some model files not accessible)\n")
    
    # === SUMMARY TABLE ===
    print("\n" + "="*80)
    print("ADA NOISE TRANSFER LEARNING COMPARISON")
    print("="*80)
    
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
        f'Best ADA (p={best_ada_p}, noise={best_ada_noise:.4f})': [
            f"{results_best_ada['ks_statistic']:.4f}",
            f"{results_best_ada['wasserstein_distance']:.4f}",
            f"{results_best_ada['mean_error']:.6f}",
            f"{results_best_ada['std_error']:.6f}",
            f"{results_best_ada['acf_mae']:.4f}",
            f"{results_best_ada['vol_acf_mae']:.4f}",
        ],
    }
    
    df = pd.DataFrame(summary_data)
    print(df.to_string(index=False))
    
    # Save summary table
    summary_path = os.path.join(comparison_dir, '10_comparison_table.csv')
    df.to_csv(summary_path, index=False)
    print(f"\n✓ Saved summary table")
    
    # === PERFORMANCE ANALYSIS ===
    print("\n" + "="*80)
    print("ADA NOISE TRANSFER LEARNING RESULTS")
    print("="*80)
    
    ks_1y = results_1y['ks_statistic']
    ks_3m = results_3m['ks_statistic']
    ks_ada = results_best_ada['ks_statistic']
    
    gap_3m_vs_1y = ((ks_3m - ks_1y) / ks_1y) * 100
    ada_vs_3m = ((ks_ada - ks_3m) / ks_3m) * 100
    ada_vs_1y = ((ks_ada - ks_1y) / ks_1y) * 100
    
    print(f"\n1y finetune (gold standard):")
    print(f"  KS Statistic: {ks_1y:.4f}")
    
    print(f"\n3m finetune (limited data baseline):")
    print(f"  KS Statistic: {ks_3m:.4f}")
    print(f"  Gap vs 1y: {gap_3m_vs_1y:+.1f}%")
    
    print(f"\nBest ADA Noise Config (p={best_ada_p}, noise={best_ada_noise:.4f}):")
    print(f"  KS Statistic: {ks_ada:.4f}")
    print(f"  Improvement vs 3m: {ada_vs_3m:+.1f}%")
    print(f"  Performance vs 1y: {ada_vs_1y:+.1f}%")
    
    print("\nKey Findings:")
    if ks_ada < ks_3m:
        print(f"  ✓ ADA noise augmentation improves 3m baseline by {abs(ada_vs_3m):.1f}%")
        print(f"  ✓ Best config successfully transferred AAPL features with noise regularization")
        print(f"  ✓ Achieves {abs(ada_vs_1y):.1f}% of 1y finetune performance")
    else:
        print(f"  • ADA {ada_vs_3m:+.1f}% vs 3m baseline")
    
    print(f"  ✓ {len(holdout_returns)} holdout samples evaluated")
    print()
    
    print("="*80)
    print("✓ COMPARISON COMPLETE!")
    print("="*80)
    print(f"\nAll plots saved to: {comparison_dir}/")
    print("\nGenerated files:")
    print("  01. distribution_comparison.png")
    print("  02. distribution_kde.png")
    print("  03. moment_comparison.png")
    print("  04. stylized_facts.png")
    print("  05. acf_comparison.png")
    print("  06. vol_acf_comparison.png")
    print("  07. training_curves.png")
    print("  08. weight_changes.png")
    print("  09. adaptation_diagnostic.png")
    print("  10. comparison_table.csv")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()
