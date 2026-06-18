"""
12: Consolidated 2x2 Comparison Matrix

Generates 2x2 grid plots comparing all four variants:
- Top-left: Real vs 1y finetune
- Top-right: Real vs 3m finetune
- Bottom-left: Real vs Best Shallow Freeze
- Bottom-right: Real vs Best ADA Noise

Color scheme:
- Blue: Real (holdout)
- Green: 1y finetune
- Orange: 3m finetune
- Crimson: Best Shallow Freeze
- Purple: Best ADA Noise

This provides a comprehensive side-by-side view of all methods.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import tl_config as tl_cfg
from experiments.configs import finetune_3m_config as finetune_cfg
import os
os.environ.setdefault('PYTHONHASHSEED', str(tl_cfg.TL_EVAL_SEED))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
os.environ.setdefault('TF_CUDNN_DETERMINISM', '1')

sys.modules['config'] = finetune_cfg
import config as cfg_module

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.evaluation import StylizedFactsEvaluator, WeightChangeAnalyzer


def load_baseline_results(experiment_name):
    """Load baseline evaluation results from final_baseline."""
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


def load_best_sf_config():
    """Load the best shallow freeze configuration from JSON."""
    import json
    
    config_path = './results/final_shallow_freeze/grid_search_evaluation/best_configuration.json'
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        model_name = config.get('model', 'Best Shallow Freeze')
        # Extract fm value for run directory
        import re
        match = re.search(r'fm=(\d+)', model_name)
        if match:
            fm = match.group(1)
            run_name = f'sf_freeze_{fm}_lr_1e-05'
        else:
            run_name = 'sf_freeze_13_lr_1e-05'
        
        return model_name, run_name, config
    else:
        return 'Best SF', 'sf_freeze_13_lr_1e-05', {}


def load_best_ada_config():
    """Load the best ADA noise configuration from JSON."""
    import json
    
    config_path = './results/final_shallow_freeze/ada_noise_sweep_evaluation/best_ada_noise_configuration.json'
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        model_name = config.get('model', 'Best ADA Noise')
        ada_p = config.get('ada_p')
        ada_noise = config.get('ada_noise')
        run_name = f'ada_p{ada_p}_noise{ada_noise}'
        
        return model_name, run_name, config
    else:
        return 'Best ADA', 'ada_p0.8_noise0.2', {}


def evaluate_model(holdout_path, run_dir, run_name):
    """Evaluate a given model."""
    
    # Load model
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    trainer.simulator = trainer.load_trained_model(run_dir, run_name)
    
    # Load holdout data
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    
    # Load training data for context
    train_prices = trainer.load_price_data(f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv')
    
    # Generate synthetic samples
    syn_returns = trainer.generate_samples(
        context_prices=train_prices,
        n_samples=tl_cfg.TL_N_EVAL_SAMPLES
    )
    
    # Evaluate
    evaluator = StylizedFactsEvaluator()
    metrics = evaluator.evaluate_all(holdout_returns, syn_returns)
    
    return metrics, syn_returns


def load_weight_changes(source_dir, source_name, finetuned_dir, finetuned_name, analyzer):
    """Load and compute weight changes between source and finetuned models."""
    source_gen_path = os.path.join(source_dir, f'{source_name}_generator.weights.h5')
    finetuned_gen_path = os.path.join(finetuned_dir, f'{finetuned_name}_generator.weights.h5')
    
    if not os.path.exists(source_gen_path) or not os.path.exists(finetuned_gen_path):
        return None
    
    return analyzer.compute_weight_changes_from_paths(source_gen_path, finetuned_gen_path)


def plot_distribution_2x2(real_returns, variants_dict, title, save_path=None):
    """
    Plot distribution in 2x2 grid for all four variants with SHARED AXES.
    
    Args:
        real_returns: Array of real log-returns
        variants_dict: Dict of {variant_name: (color, synthetic_returns_array)}
        title: Plot title
        save_path: Path to save figure
    """
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    # Calculate shared x and y axis limits across all variants
    all_returns = [real_returns]
    for _, (_, syn_returns) in variants_dict.items():
        all_returns.append(syn_returns)
    
    x_min = min(r.min() for r in all_returns)
    x_max = max(r.max() for r in all_returns)
    
    # Calculate shared y-axis limit (max density across all variants)
    max_density = 0
    x_range_shared = np.linspace(x_min, x_max, 200)
    
    real_kde = gaussian_kde(real_returns)
    max_density = max(max_density, real_kde(x_range_shared).max())
    
    for _, (_, syn_returns) in variants_dict.items():
        syn_kde = gaussian_kde(syn_returns)
        max_density = max(max_density, syn_kde(x_range_shared).max())
    
    max_y = max_density * 1.1
    
    for ax, (name, (color, syn_returns)) in zip(axes, variants_dict.items()):
        # Plot real histogram and KDE
        ax.hist(real_returns, bins=50, alpha=0.35, density=True, 
                label='Real (Holdout)', color='#1565C0', edgecolor='none')
        real_kde = gaussian_kde(real_returns)
        ax.plot(x_range_shared, real_kde(x_range_shared), color='#1565C0', linewidth=3, 
                label='Real (Holdout) - KDE', linestyle='-')
        
        # Plot synthetic histogram and KDE
        ax.hist(syn_returns, bins=50, alpha=0.3, density=True,
                label=name, color=color, edgecolor='none')
        syn_kde = gaussian_kde(syn_returns)
        ax.plot(x_range_shared, syn_kde(x_range_shared), color=color, linewidth=2.5, 
               label=f'{name} - KDE', linestyle='-', alpha=0.9)
        
        # SHARED AXES
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(0, max_y)
        
        ax.set_xlabel('Log-return', fontsize=11, fontweight='bold')
        ax.set_ylabel('Density', fontsize=11, fontweight='bold')
        ax.set_title(f'Real vs {name}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, framealpha=0.95, loc='best')
        ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_acf_2x2(real_acf, variants_dict, max_lag=50, title="Autocorrelation Function (2x2)", save_path=None):
    """
    Plot ACF in 2x2 grid for all four variants with SHARED AXES.
    
    Args:
        real_acf: Real returns ACF
        variants_dict: Dict of {variant_name: (color, acf_array)}
        max_lag: Maximum lag to plot
        title: Plot title
        save_path: Path to save figure
    """
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    # Confidence bands (95%)
    conf_level = 1.96 / np.sqrt(len(real_acf))
    
    # Calculate shared y-axis limits across all variants
    all_acf_values = list(real_acf[:max_lag+1])
    for _, (_, syn_acf) in variants_dict.items():
        all_acf_values.extend(syn_acf[:max_lag+1])
    
    y_min = min(all_acf_values) * 1.1
    y_max = max(all_acf_values) * 1.1
    
    for ax, (name, (color, syn_acf)) in zip(axes, variants_dict.items()):
        # Confidence bands
        ax.fill_between(range(max_lag+1), -conf_level, conf_level, 
                       color='gray', alpha=0.15)
        ax.axhline(0, linestyle='-', color='black', alpha=0.5, linewidth=1.2)
        
        # Plot real ACF (bold, always shown)
        ax.plot(range(max_lag+1), real_acf[:max_lag+1], 'o-', 
                label='Real', markersize=6, linewidth=2.5, color='#1565C0', alpha=0.95)
        
        # Plot synthetic ACF for this variant
        ax.plot(range(max_lag+1), syn_acf[:max_lag+1], 's-',
                label=name, markersize=5, linewidth=2.5, alpha=0.85, color=color)
        
        # SHARED AXES
        ax.set_xlim(-1, max_lag+1)
        ax.set_ylim(y_min, y_max)
        
        ax.set_xlabel('Lag (days)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Autocorrelation', fontsize=11, fontweight='bold')
        ax.set_title(f'Real vs {name}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10, loc='best', framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_weight_adaptation_consolidated(weights_dict, colors_dict, output_dir):
    """Generate consolidated weight adaptation magnitude bar plot."""
    
    print("Creating weight adaptation magnitude plot...")
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    variants = list(weights_dict.keys())
    weights = list(weights_dict.values())
    colors = [colors_dict.get(v, '#555555') for v in variants]
    
    # Create bars
    x_pos = np.arange(len(variants))
    bars = ax.bar(x_pos, weights, color=colors, alpha=0.85, edgecolor='black', linewidth=1.5)
    
    # Add value labels on top of bars
    for bar, weight in zip(bars, weights):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{weight:.4f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Styling
    ax.set_xlabel('Method', fontsize=13, fontweight='bold')
    ax.set_ylabel('Avg L2 Weight Change', fontsize=13, fontweight='bold')
    ax.set_title('Weight Adaptation Magnitude', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(variants, fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_axisbelow(True)
    
    # Add legend with colors
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[i], edgecolor='black', label=variants[i])
                       for i in range(len(variants))]
    ax.legend(handles=legend_elements, fontsize=11, loc='upper left', framealpha=0.95)
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, '04_weight_adaptation_magnitude.png')
    plt.savefig(plot_path, bbox_inches='tight', dpi=150)
    print(f"✓ Saved: {plot_path}")
    plt.close()
    
    print("\nWeight Adaptation Summary:")
    for variant, weight in weights_dict.items():
        print(f"  {variant:30s}: {weight:.6f}")


def generate_consolidated_plots(output_dir):
    """Generate all 2x2 consolidated comparison plots."""
    
    print(f"\n{'='*80}")
    print("GENERATING CONSOLIDATED 2x2 COMPARISON PLOTS")
    print(f"{'='*80}\n")
    
    os.makedirs(output_dir, exist_ok=True)
    
    holdout_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'
    
    # === LOAD ALL RESULTS ===
    print("Loading all baseline and TL results...")
    results_1y, syn_returns_1y = load_baseline_results(tl_cfg.TL_FINETUNE_1Y_RUN_NAME)
    results_3m, syn_returns_3m = load_baseline_results(tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    
    # Load best SF config
    sf_model_name, sf_run_name, sf_config = load_best_sf_config()
    print(f"\n✓ Best SF: {sf_model_name}")
    sf_run_dir = os.path.join('runs/final_shallow_freeze', sf_run_name)
    results_sf, syn_returns_sf = evaluate_model(holdout_path, sf_run_dir, sf_run_name)
    
    # Load best ADA config
    ada_model_name, ada_run_name, ada_config = load_best_ada_config()
    print(f"✓ Best ADA: {ada_model_name}")
    ada_run_dir = os.path.join('runs/final_shallow_freeze_ada_noise', ada_run_name)
    results_ada, syn_returns_ada = evaluate_model(holdout_path, ada_run_dir, ada_run_name)
    print()
    
    # === LOAD HOLDOUT DATA ===
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    
    # === COLOR MAPPING ===
    color_map = {
        '1y Finetune': '#2E7D32',      # Dark green
        '3m Finetune': '#E65100',      # Dark orange
        sf_model_name: '#DC143C',      # Crimson
        ada_model_name: '#7B68EE',     # Medium Slate Blue (purple)
    }
    
    variants_dict_dist = {
        '1y Finetune': (color_map['1y Finetune'], syn_returns_1y),
        '3m Finetune': (color_map['3m Finetune'], syn_returns_3m),
        sf_model_name: (color_map[sf_model_name], syn_returns_sf),
        ada_model_name: (color_map[ada_model_name], syn_returns_ada),
    }
    
    variants_dict_acf = {
        '1y Finetune': (color_map['1y Finetune'], results_1y['syn_acf']),
        '3m Finetune': (color_map['3m Finetune'], results_3m['syn_acf']),
        sf_model_name: (color_map[sf_model_name], results_sf['syn_acf']),
        ada_model_name: (color_map[ada_model_name], results_ada['syn_acf']),
    }
    
    variants_dict_vol_acf = {
        '1y Finetune': (color_map['1y Finetune'], results_1y['syn_vol_acf']),
        '3m Finetune': (color_map['3m Finetune'], results_3m['syn_vol_acf']),
        sf_model_name: (color_map[sf_model_name], results_sf['syn_vol_acf']),
        ada_model_name: (color_map[ada_model_name], results_ada['syn_vol_acf']),
    }
    
    # === DISTRIBUTION COMPARISON (2x2) ===
    print("Creating 2x2 distribution comparison plot...")
    plot_path = os.path.join(output_dir, '01_distribution_comparison_2x2.png')
    plot_distribution_2x2(holdout_returns, variants_dict_dist,
                         title=f"{tl_cfg.TL_TARGET_ASSET}: Distribution Matching (2x2 Consolidated)",
                         save_path=plot_path)
    
    # === ACF COMPARISON (2x2) ===
    print("Creating 2x2 ACF comparison plot...")
    real_acf = results_1y['real_acf']
    plot_path = os.path.join(output_dir, '02_acf_comparison_2x2.png')
    plot_acf_2x2(real_acf, variants_dict_acf,
                title=f"Autocorrelation Function (2x2 Consolidated)",
                save_path=plot_path)
    
    # === VOLATILITY ACF COMPARISON (2x2) ===
    print("Creating 2x2 volatility ACF comparison plot...")
    real_vol_acf = results_1y['real_vol_acf']
    plot_path = os.path.join(output_dir, '03_vol_acf_comparison_2x2.png')
    plot_acf_2x2(real_vol_acf, variants_dict_vol_acf,
                title=f"Volatility Clustering (|Returns| ACF) (2x2 Consolidated)",
                save_path=plot_path)
    
    # === SUMMARY TABLE ===
    print("Creating consolidated summary table...")
    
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
        sf_model_name: [
            f"{results_sf['ks_statistic']:.4f}",
            f"{results_sf['wasserstein_distance']:.4f}",
            f"{results_sf['mean_error']:.6f}",
            f"{results_sf['std_error']:.6f}",
            f"{results_sf['acf_mae']:.4f}",
            f"{results_sf['vol_acf_mae']:.4f}",
        ],
        ada_model_name: [
            f"{results_ada['ks_statistic']:.4f}",
            f"{results_ada['wasserstein_distance']:.4f}",
            f"{results_ada['mean_error']:.6f}",
            f"{results_ada['std_error']:.6f}",
            f"{results_ada['acf_mae']:.4f}",
            f"{results_ada['vol_acf_mae']:.4f}",
        ],
    }
    
    df = pd.DataFrame(summary_data)
    print("\n" + df.to_string(index=False))
    
    summary_path = os.path.join(output_dir, 'consolidated_comparison_table.csv')
    df.to_csv(summary_path, index=False)
    print(f"\n✓ Saved summary table to: {summary_path}")
    
    # === WEIGHT ADAPTATION MAGNITUDE ===
    print("\nLoading weight adaptation data...")
    
    analyzer = WeightChangeAnalyzer()
    source_artifact_dir = os.path.join('./runs/final_baseline', tl_cfg.TL_SOURCE_RUN_NAME)
    
    weight_changes_1y = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join('./runs/final_baseline', 'final_finetune_META_1y'),
        'final_finetune_META_1y',
        analyzer
    )
    summary_1y = analyzer.summarize_adaptation(weight_changes_1y) if weight_changes_1y else None
    weights_1y = summary_1y['avg_l2_change'] if summary_1y else 0
    
    weight_changes_3m = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join('./runs/final_baseline', 'final_finetune_META_3m'),
        'final_finetune_META_3m',
        analyzer
    )
    summary_3m = analyzer.summarize_adaptation(weight_changes_3m) if weight_changes_3m else None
    weights_3m = summary_3m['avg_l2_change'] if summary_3m else 0
    
    weight_changes_sf = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join('runs/final_shallow_freeze', sf_run_name),
        sf_run_name,
        analyzer
    )
    summary_sf = analyzer.summarize_adaptation(weight_changes_sf) if weight_changes_sf else None
    weights_sf = summary_sf['avg_l2_change'] if summary_sf else 0
    
    weight_changes_ada = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join('runs/final_shallow_freeze_ada_noise', ada_run_name),
        ada_run_name,
        analyzer
    )
    summary_ada = analyzer.summarize_adaptation(weight_changes_ada) if weight_changes_ada else None
    weights_ada = summary_ada['avg_l2_change'] if summary_ada else 0
    
    # Create weight adaptation plot
    weights_dict = {
        '1y Finetune': weights_1y,
        '3m Finetune': weights_3m,
        sf_model_name: weights_sf,
        ada_model_name: weights_ada,
    }
    
    colors_dict = {
        '1y Finetune': '#2E7D32',
        '3m Finetune': '#E65100',
        sf_model_name: '#DC143C',
        ada_model_name: '#7B68EE',
    }
    
    plot_weight_adaptation_consolidated(weights_dict, colors_dict, output_dir)
    
    # === CONCLUSIONS ===
    print(f"\n{'='*80}")
    print("CONSOLIDATED COMPARISON SUMMARY")
    print(f"{'='*80}")
    
    print(f"\nKS Statistics (lower is better):")
    print(f"  1y Finetune:         {results_1y['ks_statistic']:.4f}")
    print(f"  3m Finetune:         {results_3m['ks_statistic']:.4f}")
    print(f"  {sf_model_name}:  {results_sf['ks_statistic']:.4f}")
    print(f"  {ada_model_name}:  {results_ada['ks_statistic']:.4f}")
    
    print(f"\nImprovement over baselines (vs 3m, KS metric):")
    improvement_sf = ((results_3m['ks_statistic'] - results_sf['ks_statistic']) / results_3m['ks_statistic']) * 100
    improvement_ada = ((results_3m['ks_statistic'] - results_ada['ks_statistic']) / results_3m['ks_statistic']) * 100
    print(f"  SF:  {improvement_sf:.1f}% {'better' if improvement_sf > 0 else 'worse'}")
    print(f"  ADA: {improvement_ada:.1f}% {'better' if improvement_ada > 0 else 'worse'}")
    
    best_model = sf_model_name if results_sf['ks_statistic'] < results_ada['ks_statistic'] else ada_model_name
    print(f"\n✓ Best overall: {best_model}")
    print(f"\n✓ All plots saved to: {output_dir}\n")


def main():
    """Generate consolidated 2x2 comparison plots."""
    
    print(f"\n{'='*80}")
    print("CONSOLIDATED COMPARISON: ALL VARIANTS (2x2 MATRIX)")
    print(f"{'='*80}\n")
    
    output_dir = os.path.join(tl_cfg.TL_PLOTS_DIR, 'consolidated_2x2_comparison')
    generate_consolidated_plots(output_dir)
    
    print("="*80)
    print("CONSOLIDATED COMPARISON COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
