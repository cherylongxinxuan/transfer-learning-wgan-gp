"""
11: Side-by-Side ADA Noise Comparison

Compares 1y vs 3m vs Best ADA Noise in side-by-side panels:
- Left: Real vs 1y finetune
- Center: Real vs 3m finetune
- Right: Real vs Best ADA Noise (dynamic config from JSON)

Color scheme:
- Blue: Real (holdout)
- Green: 1y finetune
- Orange: 3m finetune
- Crimson: Best ADA Noise

Generates side-by-side comparison plots for ADA noise variant.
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


def load_best_ada_noise_config():
    """Load the best ADA noise configuration from JSON."""
    import json
    
    config_path = './results/final_shallow_freeze/ada_noise_sweep_evaluation/best_ada_noise_configuration.json'
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Extract model name and convert to run directory name
        model_name = config.get('model', 'Best ADA Noise')
        ada_p = config.get('ada_p')
        ada_noise = config.get('ada_noise')
        
        # Convert to run directory format: ada_p0.8_noise0.2
        run_name = f'ada_p{ada_p}_noise{ada_noise}'
        
        return model_name, run_name, config
    else:
        print("⚠ Best ADA noise config not found. Using fallback...")
        return 'Best ADA Noise', 'ada_p0.8_noise0.2', {}


def evaluate_best_ada_noise(holdout_path, run_name, config_name):
    """Evaluate the best ADA noise configuration."""
    
    run_dir = os.path.join('runs/final_shallow_freeze_ada_noise', run_name)
    
    # Load model
    trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
    trainer.simulator = trainer.load_trained_model(run_dir, run_name)
    print(f"✓ Loaded best ADA model: {run_name}")
    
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
    
    print(f"✓ Evaluated best ADA noise config")
    
    return metrics, syn_returns


def generate_sidebyside_plots(output_dir):
    """Generate side-by-side plots for ADA noise variant."""
    
    print(f"\n{'='*80}")
    print("GENERATING SIDE-BY-SIDE PLOTS: ADA NOISE")
    print(f"{'='*80}\n")
    
    os.makedirs(output_dir, exist_ok=True)
    
    holdout_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'
    
    # === LOAD BASELINE DATA ===
    print("Loading baseline results...")
    results_1y, syn_returns_1y = load_baseline_results(tl_cfg.TL_FINETUNE_1Y_RUN_NAME)
    results_3m, syn_returns_3m = load_baseline_results(tl_cfg.TL_FINETUNE_3M_RUN_NAME)
    print("✓ Loaded 1y and 3m baseline results\n")
    
    # === LOAD BEST ADA NOISE CONFIG ===
    best_model_name, run_name, best_config = load_best_ada_noise_config()
    print(f"Best ADA Noise Config: {best_model_name}")
    
    # === EVALUATE BEST ADA NOISE ===
    print(f"Evaluating best ADA noise configuration...")
    results_best_ada, syn_returns_best_ada = evaluate_best_ada_noise(holdout_path, run_name, best_model_name)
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
        best_model_name: syn_returns_best_ada,
    }
    
    plot_path = os.path.join(output_dir, 'distribution_comparison_sidebyside.png')
    plot_distribution_multivariant_sidebyside(holdout_returns, syn_data_dict,
                                             title=f"{tl_cfg.TL_TARGET_ASSET}: Distribution Matching (Side-by-Side) - ADA Noise",
                                             save_path=plot_path, shared_axes=True)
    
    # === ACF COMPARISON (SIDE-BY-SIDE) ===
    print("Creating side-by-side ACF comparison plots...")
    
    real_acf = results_1y['real_acf']
    syn_acf_dict = {
        '1y finetune': results_1y['syn_acf'],
        '3m finetune': results_3m['syn_acf'],
        best_model_name: results_best_ada['syn_acf'],
    }
    
    plot_path = os.path.join(output_dir, 'acf_comparison_sidebyside.png')
    plot_acf_multivariant_sidebyside(real_acf, syn_acf_dict,
                                    title=f"Autocorrelation Function (Side-by-Side) - ADA Noise",
                                    save_path=plot_path)
    
    # === VOLATILITY ACF COMPARISON (SIDE-BY-SIDE) ===
    print("Creating side-by-side volatility ACF comparison plots...")
    
    real_vol_acf = results_1y['real_vol_acf']
    syn_vol_acf_dict = {
        '1y finetune': results_1y['syn_vol_acf'],
        '3m finetune': results_3m['syn_vol_acf'],
        best_model_name: results_best_ada['syn_vol_acf'],
    }
    
    plot_path = os.path.join(output_dir, 'vol_acf_comparison_sidebyside.png')
    plot_acf_multivariant_sidebyside(real_vol_acf, syn_vol_acf_dict,
                                    title=f"Volatility Clustering (|Returns| ACF) (Side-by-Side) - ADA Noise",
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
    c_losses_ada, g_losses_ada = load_training_losses(
        os.path.join('runs/final_shallow_freeze_ada_noise', run_name),
        run_name
    )
    
    if c_losses_1y is not None and c_losses_3m is not None and c_losses_ada is not None:
        losses_dict = {
            '1y finetune': (c_losses_1y, g_losses_1y),
            '3m finetune': (c_losses_3m, g_losses_3m),
            'Best ADA Noise': (c_losses_ada, g_losses_ada),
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
            f"{results_best_ada['ks_statistic']:.4f}",
            f"{results_best_ada['wasserstein_distance']:.4f}",
            f"{results_best_ada['mean_error']:.6f}",
            f"{results_best_ada['std_error']:.6f}",
            f"{results_best_ada['acf_mae']:.4f}",
            f"{results_best_ada['vol_acf_mae']:.4f}",
        ],
    }
    
    df = pd.DataFrame(summary_data)
    print("\n" + df.to_string(index=False))
    
    summary_path = os.path.join(output_dir, 'comparison_table.csv')
    df.to_csv(summary_path, index=False)
    print(f"\n✓ Saved summary table to: {summary_path}")
    
    # === CONCLUSION ===
    print(f"\n{'='*80}")
    print("ADA NOISE COMPARISON")
    print(f"{'='*80}")
    
    ks_1y = results_1y['ks_statistic']
    ks_3m = results_3m['ks_statistic']
    ks_ada = results_best_ada['ks_statistic']
    
    improvement_vs_1y = ((ks_1y - ks_ada) / ks_1y) * 100
    improvement_vs_3m = ((ks_3m - ks_ada) / ks_3m) * 100
    
    print(f"\nKS Statistics (lower is better):")
    print(f"  1y finetune:          {ks_1y:.4f}")
    print(f"  3m finetune:          {ks_3m:.4f}")
    print(f"  {best_model_name}:     {ks_ada:.4f}")
    
    print(f"\nPerformance vs baselines:")
    print(f"  vs 1y: {improvement_vs_1y:.1f}% {'better' if improvement_vs_1y > 0 else 'worse'}")
    print(f"  vs 3m: {improvement_vs_3m:.1f}% {'better' if improvement_vs_3m > 0 else 'worse'}")
    
    print(f"\n✓ All plots saved to: {output_dir}\n")


def main():
    """Generate side-by-side plots for ADA noise."""
    
    print(f"\n{'='*80}")
    print("ADA NOISE SIDE-BY-SIDE COMPARISON PLOTS")
    print(f"{'='*80}\n")
    
    # Generate for ADA noise
    output_dir = os.path.join(tl_cfg.TL_PLOTS_DIR, 'final_final_ada_noise_sidebyside')
    generate_sidebyside_plots(output_dir)
    
    print("\n" + "="*80)
    print("ADA NOISE SIDE-BY-SIDE COMPARISON COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
