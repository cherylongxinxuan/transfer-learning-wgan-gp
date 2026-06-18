"""
10: Side-by-Side Shallow Freeze Comparison

Compares 1y vs 3m vs Best Grid Search in side-by-side panels:
- Left: Real vs 1y finetune
- Center: Real vs 3m finetune
- Right: Real vs Best Grid Search (fm=20, lr=1e-05)

Color scheme:
- Blue: Real (holdout)
- Green: 1y finetune
- Orange: 3m finetune
- Crimson: Best Grid Search

Generates for both shallow freeze and ada_noise variants.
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
from experiments.utils.tl_trainer import TLTrainer
from experiments.utils.evaluation import StylizedFactsEvaluator
from experiments.utils.visualization import (
    plot_distribution_multivariant_sidebyside,
    plot_acf_multivariant_sidebyside,
    plot_training_curves,
)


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


def load_training_losses(artifact_dir, run_name):
    """Load training losses from saved artifacts."""
    losses_file = os.path.join(artifact_dir, f'{run_name}_losses.npz')
    
    if os.path.exists(losses_file):
        losses_data = np.load(losses_file)
        c_losses = losses_data['critic_losses']
        g_losses = losses_data['generator_losses']
        return c_losses, g_losses
    else:
        return None, None


def load_best_grid_search_config(variant_name='base'):
    """Load the best grid search configuration from JSON."""
    import json
    
    if variant_name == 'base':
        config_path = './results/final_shallow_freeze/grid_search_evaluation/best_configuration.json'
    else:  # ada_noise
        config_path = './results/final_shallow_freeze/ada_noise_sweep_evaluation/best_ada_noise_configuration.json'
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        return config.get('model', 'Best Grid Search'), config
    else:
        # Fallback if file doesn't exist
        return 'Best Grid Search', {'model': 'Best Grid Search'}


def evaluate_best_grid_search(holdout_path, run_name, config_name):
    """Evaluate the best grid search configuration."""
    
    run_dir = os.path.join(tl_cfg.TL_RUNS_DIR, run_name)
    
    # Load model
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    trainer.simulator = trainer.load_trained_model(run_dir, run_name)
    print(f"✓ Loaded best model: {run_name}")
    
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
    
    print(f"✓ Evaluated best grid search config")
    
    return metrics, syn_returns


def generate_sidebyside_plots(output_dir, variant_name='base'):
    """Generate side-by-side plots for a given variant."""
    
    print(f"\n{'='*80}")
    print(f"GENERATING SIDE-BY-SIDE PLOTS: {variant_name.upper()}")
    print(f"{'='*80}\n")
    
    os.makedirs(output_dir, exist_ok=True)
    
    holdout_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'
    
    # === LOAD BASELINE DATA ===
    print("Loading baseline results...")
    results_1y, syn_returns_1y = load_baseline_results(tl_cfg.TL_FINETUNE_1Y_RUN_NAME)
    results_3m, syn_returns_3m = load_baseline_results(tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    print("✓ Loaded 1y and 3m baseline results\n")
    
    # === CONFIGURE FOR VARIANT ===
    if variant_name == 'base':
        run_name = 'sf_freeze_13_lr_1e-05'
        config_name = 'Base Shallow Freeze'
    else:  # ada_noise
        run_name = 'sf_freeze_13_lr_1e-05_ada'
        config_name = 'Shallow Freeze + ADA Noise'
    
    # === LOAD BEST GRID SEARCH CONFIG ===
    best_model_name, best_config = load_best_grid_search_config(variant_name)
    print(f"Best Grid Search Config: {best_model_name}")
    
    # === EVALUATE BEST GRID SEARCH ===
    print(f"Evaluating best grid search configuration ({config_name})...")
    results_best_tl, syn_returns_best_tl = evaluate_best_grid_search(holdout_path, run_name, config_name)
    print()
    
    # === LOAD HOLDOUT DATA ===
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    holdout_prices = trainer.load_price_data(holdout_path)
    holdout_returns = np.diff(np.log(holdout_prices))
    
    # === DISTRIBUTION COMPARISON (SIDE-BY-SIDE) ===
    print("Creating side-by-side distribution plots...")
    
    syn_data_dict = {
        '1y finetune': syn_returns_1y,
        '3m finetune': syn_returns_3m,
        best_model_name: syn_returns_best_tl,
    }
    
    plot_path = os.path.join(output_dir, 'distribution_comparison_sidebyside.png')
    plot_distribution_multivariant_sidebyside(holdout_returns, syn_data_dict,
                                             title=f"{tl_cfg.TL_TARGET_ASSET}: Distribution Matching (Side-by-Side) - {config_name}",
                                             save_path=plot_path, shared_axes=True)
    
    # === ACF COMPARISON (SIDE-BY-SIDE) ===
    print("Creating side-by-side ACF comparison plots...")
    
    real_acf = results_1y['real_acf']
    syn_acf_dict = {
        '1y finetune': results_1y['syn_acf'],
        '3m finetune': results_3m['syn_acf'],
        best_model_name: results_best_tl['syn_acf'],
    }
    
    plot_path = os.path.join(output_dir, 'acf_comparison_sidebyside.png')
    plot_acf_multivariant_sidebyside(real_acf, syn_acf_dict,
                                    title=f"Autocorrelation Function (Side-by-Side) - {config_name}",
                                    save_path=plot_path)
    
    # === VOLATILITY ACF COMPARISON (SIDE-BY-SIDE) ===
    print("Creating side-by-side volatility ACF comparison plots...")
    
    real_vol_acf = results_1y['real_vol_acf']
    syn_vol_acf_dict = {
        '1y finetune': results_1y['syn_vol_acf'],
        '3m finetune': results_3m['syn_vol_acf'],
        best_model_name: results_best_tl['syn_vol_acf'],
    }
    
    plot_path = os.path.join(output_dir, 'vol_acf_comparison_sidebyside.png')
    plot_acf_multivariant_sidebyside(real_vol_acf, syn_vol_acf_dict,
                                    title=f"Volatility Clustering (|Returns| ACF) (Side-by-Side) - {config_name}",
                                    save_path=plot_path)
    
    # === TRAINING CURVES (SINGLE PLOT) ===
    print("Creating training curves plot...")
    
    c_losses_1y, g_losses_1y = load_training_losses(
        os.path.join('./runs/final_baseline', tl_cfg.TL_FINETUNE_1Y_RUN_NAME),
        tl_cfg.TL_FINETUNE_1Y_RUN_NAME
    )
    c_losses_3m, g_losses_3m = load_training_losses(
        os.path.join('./runs/final_baseline', tl_cfg.TL_FINETUNE_3M_RUN_NAME),
        tl_cfg.TL_FINETUNE_3M_RUN_NAME
    )
    c_losses_tl, g_losses_tl = load_training_losses(
        os.path.join(tl_cfg.TL_RUNS_DIR, run_name),
        run_name
    )
    
    if c_losses_1y is not None and c_losses_3m is not None and c_losses_tl is not None:
        losses_dict = {
            '1y finetune': (c_losses_1y, g_losses_1y),
            '3m finetune': (c_losses_3m, g_losses_3m),
            'Best Grid Search': (c_losses_tl, g_losses_tl),
        }
        plot_path = os.path.join(output_dir, 'training_curves.png')
        plot_training_curves(losses_dict, save_path=plot_path)
    else:
        print("  ⚠ Skipping training curves (some loss files not found)")
    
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
        best_model_name: [
            f"{results_best_tl['ks_statistic']:.4f}",
            f"{results_best_tl['wasserstein_distance']:.4f}",
            f"{results_best_tl['mean_error']:.6f}",
            f"{results_best_tl['std_error']:.6f}",
            f"{results_best_tl['acf_mae']:.4f}",
            f"{results_best_tl['vol_acf_mae']:.4f}",
        ],
    }
    
    df = pd.DataFrame(summary_data)
    print("\n" + df.to_string(index=False))
    
    summary_path = os.path.join(output_dir, 'comparison_table.csv')
    df.to_csv(summary_path, index=False)
    print(f"\n✓ Saved summary table to: {summary_path}")
    
    # === CONCLUSION ===
    print(f"\n{'='*80}")
    print(f"SHALLOW FREEZE COMPARISON ({config_name})")
    print(f"{'='*80}")
    
    ks_1y = results_1y['ks_statistic']
    ks_3m = results_3m['ks_statistic']
    ks_tl = results_best_tl['ks_statistic']
    
    improvement_vs_1y = ((ks_1y - ks_tl) / ks_1y) * 100
    improvement_vs_3m = ((ks_3m - ks_tl) / ks_3m) * 100
    
    print(f"\nKS Statistics (lower is better):")
    print(f"  1y finetune:          {ks_1y:.4f}")
    print(f"  3m finetune:          {ks_3m:.4f}")
    print(f"  {best_model_name}:     {ks_tl:.4f}")
    
    print(f"\nPerformance vs baselines:")
    print(f"  vs 1y: {improvement_vs_1y:.1f}% {'better' if improvement_vs_1y > 0 else 'worse'}")
    print(f"  vs 3m: {improvement_vs_3m:.1f}% {'better' if improvement_vs_3m > 0 else 'worse'}")
    
    print(f"\n✓ All plots saved to: {output_dir}\n")


def main():
    """Generate side-by-side plots for both shallow freeze variants."""
    
    print(f"\n{'='*80}")
    print("SHALLOW FREEZE SIDE-BY-SIDE COMPARISON PLOTS")
    print(f"{'='*80}\n")
    
    # Generate for base shallow freeze
    output_dir_base = os.path.join(tl_cfg.TL_PLOTS_DIR, 'final_final_shallow_freeze')
    generate_sidebyside_plots(output_dir_base, variant_name='base')
    
    # Generate for shallow freeze + ada noise
    output_dir_ada = os.path.join(tl_cfg.TL_PLOTS_DIR, 'final_final_shallow_freeze_ada_noise')
    try:
        generate_sidebyside_plots(output_dir_ada, variant_name='ada_noise')
    except Exception as e:
        print(f"\n⚠ Could not generate ada_noise variant plots: {e}\n")
    
    print("\n" + "="*80)
    print("SIDE-BY-SIDE COMPARISON COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
