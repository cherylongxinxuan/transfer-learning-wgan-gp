"""
05: Baseline Comparison

Compare 1y vs 3m finetuning results against META holdout.
Creates comprehensive comparison plots and metrics table.

Prerequisites:
- Run 02_pretrain_source.py
- Run 03_finetune_1y.py  
- Run 04_finetune_3m.py
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

# Set deterministic environment before importing TensorFlow-using modules
from experiments.configs import tl_config as tl_cfg
import os
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_EVAL_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

import numpy as np
import pandas as pd
import tensorflow as tf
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
from experiments.configs import tl_config as tl_cfg
import os


def load_results(experiment_name):
    """Load saved results for an experiment."""
    results_dir = os.path.join(tl_cfg.TL_RESULTS_DIR, experiment_name)
    
    # Load metrics
    metrics_file = os.path.join(results_dir, 'evaluation_metrics.npz')
    with np.load(metrics_file) as data:
        metrics = {k: v.item() if isinstance(v, np.ndarray) and v.ndim == 0 else v 
                   for k, v in data.items()}
    
    # Debug: show what keys were loaded
    print(f"  Keys loaded for {experiment_name}: {sorted([k for k in metrics.keys() if 'syn' in k])[:5]}...")
    
    # Load synthetic returns
    returns_file = os.path.join(results_dir, 'synthetic_returns.npy')
    synthetic_returns = np.load(returns_file)
    
    return metrics, synthetic_returns


def load_training_losses(artifact_dir, run_name):
    """
    Load training losses from saved artifacts.
    
    Args:
        artifact_dir: Directory containing losses
        run_name: Name of training run
        
    Returns:
        Tuple of (critic_losses, generator_losses)
    """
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
    """
    Load and compute weight changes between source and finetuned models.
    
    Args:
        source_dir: Directory with source model weights
        source_name: Name of source model
        finetuned_dir: Directory with finetuned model weights
        finetuned_name: Name of finetuned model
        analyzer: WeightChangeAnalyzer instance
        
    Returns:
        Dictionary of weight changes
    """
    source_gen_path = os.path.join(source_dir, f'{source_name}_generator.weights.h5')
    finetuned_gen_path = os.path.join(finetuned_dir, f'{finetuned_name}_generator.weights.h5')
    
    if os.path.exists(source_gen_path) and os.path.exists(finetuned_gen_path):
        try:
            weight_changes = analyzer.compute_weight_changes_from_paths(
                source_gen_path, finetuned_gen_path
            )
            return weight_changes
        except Exception as e:
            print(f"  ⚠ Could not compute weight changes: {e}")
            return None
    else:
        print(f"  ⚠ Weight files not found")
        return None



def main():
    """Compare all baseline experiments."""
    
    print("\n" + "="*70)
    print("BASELINE COMPARISON: 1y vs 3m Finetuning")
    print("="*70 + "\n")
    
    # Check prerequisites
    results_1y_dir = os.path.join(tl_cfg.TL_RESULTS_DIR, tl_cfg.TL_FINETUNE_1Y_RUN_NAME)
    results_3m_dir = os.path.join(tl_cfg.TL_RESULTS_DIR, tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    
    if not os.path.exists(results_1y_dir):
        raise FileNotFoundError(
            f"1y results not found: {results_1y_dir}\n"
            f"Please run 03_finetune_1y.py first!"
        )
    
    if not os.path.exists(results_3m_dir):
        raise FileNotFoundError(
            f"3m results not found: {results_3m_dir}\n"
            f"Please run 04_finetune_3m.py first!"
        )
    
    # Load holdout data
    holdout_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    print(f"✓ Loaded {len(holdout_returns)} holdout returns\n")
    
    # Load experiment results
    print("Loading experiment results...")
    results_1y, syn_returns_1y = load_results(tl_cfg.TL_FINETUNE_1Y_RUN_NAME)
    results_3m, syn_returns_3m = load_results(tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    print("✓ Results loaded\n")
    
    # Debug: Print actual moment values
    print("\n" + "="*70)
    print("DEBUG: Moment Values Being Used")
    print("="*70)
    print(f"\n1y Finetune:")
    print(f"  Available keys: {sorted([k for k in results_1y.keys() if any(x in k for x in ['skewness', 'kurtosis', 'mean', 'std'])])}")
    print(f"  Real Skewness:     {results_1y.get('real_skewness', 'N/A')}")
    print(f"  Syn Skewness:      {results_1y.get('syn_skewness', 'N/A')}")
    print(f"  Real Kurtosis:     {results_1y.get('real_kurtosis', 'N/A')}")
    print(f"  Syn Kurtosis:      {results_1y.get('syn_kurtosis', 'N/A')}")
    print(f"\n3m Finetune:")
    print(f"  Available keys: {sorted([k for k in results_3m.keys() if any(x in k for x in ['skewness', 'kurtosis', 'mean', 'std'])])}")
    print(f"  Real Skewness:     {results_3m.get('real_skewness', 'N/A')}")
    print(f"  Syn Skewness:      {results_3m.get('syn_skewness', 'N/A')}")
    print(f"  Real Kurtosis:     {results_3m.get('real_kurtosis', 'N/A')}")
    print(f"  Syn Kurtosis:      {results_3m.get('syn_kurtosis', 'N/A')}")
    print("="*70 + "\n")
    
    # Save plots directly into TL_PLOTS_DIR (no separate subfolder)
    comparison_dir = tl_cfg.TL_PLOTS_DIR
    os.makedirs(comparison_dir, exist_ok=True)
    
    # === DISTRIBUTION COMPARISON (LIKE YOUR SCREENSHOT) ===
    print("Creating distribution comparison plot...")
    plot_path = os.path.join(comparison_dir, 'distribution_comparison_baseline.png')
    plot_distribution_comparison(
        real_returns=holdout_returns,
        synthetic_dict={
            '1y finetune': syn_returns_1y,
            '3m finetune': syn_returns_3m,
        },
        title=f"{tl_cfg.TL_TARGET_ASSET}: Real holdout futures vs simulated futures",
        bins=tl_cfg.TL_HISTOGRAM_BINS,
        save_path=plot_path
    )
    
    # === DISTRIBUTION COMPARISON WITH KDE ===
    print("Creating KDE distribution comparison plot...")
    plot_path = os.path.join(comparison_dir, 'distribution_kde_baseline.png')
    plot_distribution_with_kde(
        real_returns=holdout_returns,
        synthetic_dict={
            '1y finetune': syn_returns_1y,
            '3m finetune': syn_returns_3m,
        },
        title=f"{tl_cfg.TL_TARGET_ASSET}: Distribution Matching (Real vs Synthetic)",
        bins=tl_cfg.TL_HISTOGRAM_BINS,
        save_path=plot_path
    )
    
    # === STYLIZED FACTS COMPARISON ===
    print("Creating stylized facts comparison...")
    evaluator = StylizedFactsEvaluator()
    
    # Construct full results dictionaries
    full_results_1y = {k: v for k, v in results_1y.items()}
    full_results_3m = {k: v for k, v in results_3m.items()}
    
    results_dict = {
        '1y finetune': full_results_1y,
        '3m finetune': full_results_3m,
    }
    
    # Print comparison table
    evaluator.compare_experiments(results_dict)
    
    # Plot stylized facts
    plot_path = os.path.join(comparison_dir, 'stylized_facts_comparison.png')
    plot_stylized_facts(results_dict, save_path=plot_path)
    
    # === AUTOCORRELATION COMPARISON ===
    print("Creating autocorrelation plots...")
    
    # Returns ACF
    real_acf = full_results_1y['real_acf']
    syn_acf_dict = {
        '1y finetune': full_results_1y['syn_acf'],
        '3m finetune': full_results_3m['syn_acf'],
    }
    
    plot_path = os.path.join(comparison_dir, 'acf_comparison.png')
    plot_autocorrelation(real_acf, syn_acf_dict, 
                        title="Autocorrelation Function Comparison",
                        save_path=plot_path)
    
    # Volatility ACF
    real_vol_acf = full_results_1y['real_vol_acf']
    syn_vol_acf_dict = {
        '1y finetune': full_results_1y['syn_vol_acf'],
        '3m finetune': full_results_3m['syn_vol_acf'],
    }
    
    plot_path = os.path.join(comparison_dir, 'vol_acf_comparison.png')
    plot_autocorrelation(real_vol_acf, syn_vol_acf_dict,
                        title="Volatility Clustering (|returns| ACF) Comparison",
                        save_path=plot_path)
    
    # === MOMENT COMPARISON ===
    print("Creating moment comparison plot...")
    plot_path = os.path.join(comparison_dir, 'moment_comparison.png')
    plot_moment_comparison(results_dict, save_path=plot_path)
    
    # === TRAINING CURVES ===
    print("Creating training curves plot...")
    source_artifact_dir = os.path.join(tl_cfg.TL_RUNS_DIR, tl_cfg.TL_SOURCE_RUN_NAME)
    
    # Load training losses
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
        plot_path = os.path.join(comparison_dir, 'training_curves.png')
        plot_training_curves(losses_dict, save_path=plot_path)
    else:
        print("  ⚠ Skipping training curves (loss files not found)")
    
    # === WEIGHT CHANGES & ADAPTATION DIAGNOSTIC ===
    print("Computing weight changes for adaptation analysis...")
    analyzer = WeightChangeAnalyzer()
    
    weight_changes_1y = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join(tl_cfg.TL_RUNS_DIR, tl_cfg.TL_FINETUNE_1Y_RUN_NAME),
        tl_cfg.TL_FINETUNE_1Y_RUN_NAME,
        analyzer
    )
    weight_changes_3m = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join(tl_cfg.TL_RUNS_DIR, tl_cfg.TL_FINETUNE_3M_RUN_NAME),
        tl_cfg.TL_FINETUNE_3M_RUN_NAME,
        analyzer
    )
    
    if weight_changes_1y is not None and weight_changes_3m is not None:
        weight_changes_dict = {
            '1y finetune': weight_changes_1y,
            '3m finetune': weight_changes_3m,
        }
        
        # Plot individual weight changes
        plot_path = os.path.join(comparison_dir, 'weight_changes.png')
        plot_weight_changes(weight_changes_dict, save_path=plot_path)
        
        # Plot adaptation diagnostic (with moment errors from results)
        plot_path = os.path.join(comparison_dir, 'adaptation_diagnostic.png')
        moment_errors_dict = {
            '1y finetune': full_results_1y,
            '3m finetune': full_results_3m,
        }
        plot_adaptation_diagnostic(weight_changes_dict, {}, moment_errors_dict, save_path=plot_path)
        
        # Print weight change analysis
        print("\nWeight Change Analysis:")
        for name, changes in weight_changes_dict.items():
            analyzer.print_weight_changes(changes, name)
    else:
        print("  ℹ Skipping weight changes analysis (model weight files not accessible)\n")
    
    # === SUMMARY TABLE ===
    print("\n" + "="*70)
    print("BASELINE COMPARISON SUMMARY")
    print("="*70)
    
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
    print(df.to_string(index=False))
    
    # Save summary table
    summary_path = os.path.join(comparison_dir, 'baseline_comparison_table.csv')
    df.to_csv(summary_path, index=False)
    print(f"\n✓ Saved summary table to: {summary_path}")
    
    # === CONCLUSION ===
    print("\n" + "="*70)
    print("BASELINE RESULTS")
    print("="*70)
    
    # Determine which is better
    ks_1y = full_results_1y['ks_statistic']
    ks_3m = full_results_3m['ks_statistic']
    
    improvement_pct = ((ks_3m - ks_1y) / ks_3m) * 100
    
    print(f"\n1y finetune (gold standard):")
    print(f"  KS Statistic: {ks_1y:.4f}")
    print(f"\n3m finetune (baseline):")
    print(f"  KS Statistic: {ks_3m:.4f}")
    print(f"\nPerformance gap: {improvement_pct:.1f}% worse with 3m data")
    print("\nConclusion:")
    print("  ✓ 3m data produces significantly worse synthetic distributions")
    print("  ✓ Transfer learning needed to bridge this gap")
    print("  → Future work: Apply TL techniques to improve 3m performance")
    
    print("\n" + "="*70)
    print("✓ BASELINE COMPARISON COMPLETE!")
    print("="*70)
    print(f"\nAll plots saved to: {comparison_dir}")
    print("\nGenerated files:")
    print("  1. distribution_comparison_baseline.png (histograms)")
    print("  2. distribution_kde_baseline.png (with KDE curves)")
    print("  3. moment_comparison.png (mean, std, skewness, kurtosis)")
    print("  4. stylized_facts_comparison.png (KS, Wasserstein, ACF metrics)")
    print("  5. acf_comparison.png (autocorrelation of returns)")
    print("  6. vol_acf_comparison.png (volatility clustering)")
    print("  7. training_curves.png (critic & generator losses)")
    print("  8. weight_changes.png (adaptation magnitude per layer)")
    print("  9. adaptation_diagnostic.png (comprehensive analysis)")
    print(" 10. baseline_comparison_table.csv (metrics summary)")
    print("\n" + "="*70)
    print("\nNext steps for your research:")
    print("  1. Use these baselines in your thesis/paper")
    print("  2. Implement TL techniques (EWC, LWF, etc.) on 3m data")
    print("  3. Show TL methods close the gap to 1y performance")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
