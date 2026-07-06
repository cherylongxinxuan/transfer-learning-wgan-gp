"""
10d: ADA Noise Sweep Ranking - Find Best Configuration

Comprehensive evaluation of all 10b ADA noise sweep runs:
1. Load each trained model
2. Evaluate all 6 metrics (KS, Wasserstein, Mean Error, Std Error, ACF MAE, Vol ACF MAE)
3. Compute overall score from metrics
4. Rank by overall score
5. Identify best (ada_p, ada_noise) configuration

This mirrors 08_grid_search_ranking.py but for ADA noise parameters.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import finetune_3m_config as cfg
sys.modules['config'] = cfg

import os
import json
import csv
import numpy as np
import pandas as pd
from experiments.utils.tl_trainer import TLTrainer
from experiments.configs import tl_config as tl_cfg
from experiments.utils.evaluation import StylizedFactsEvaluator


def evaluate_ada_noise_runs(holdout_path, runs_root):
    """Evaluate all ADA noise sweep runs and return metrics."""
    
    ada_runs = []
    
    # Find all ADA noise runs in the root directory
    for run_name in sorted(os.listdir(runs_root)):
        run_dir = os.path.join(runs_root, run_name)
        if not os.path.isdir(run_dir):
            continue
        
        # Skip non-config directories (only process ada_p* directories)
        if not run_name.startswith('ada_p'):
            continue
        
        run_path = os.path.join(run_dir, run_name)
        ada_runs.append((run_name, run_path, run_dir))
    
    results = []
    
    for config_idx, (run_name, run_path, run_dir) in enumerate(ada_runs, 1):
        print(f"[{config_idx}/{len(ada_runs)}] {run_name}...", end=' ', flush=True)
        
        try:
            # Load trained model from this ADA noise run
            trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
            trainer.simulator = trainer.load_trained_model(run_dir, run_name)
            
            # Load holdout data for evaluation
            holdout_prices = trainer.load_price_data(holdout_path)
            holdout_returns = np.diff(np.log(holdout_prices))
            
            # Load training data for sample generation context
            # (model was fine-tuned on META 3m, so use that for context windows)
            train_prices = trainer.load_price_data(f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv')
            
            # Generate synthetic samples using training data context
            syn_returns = trainer.generate_samples(
                context_prices=train_prices,
                n_samples=tl_cfg.TL_N_EVAL_SAMPLES
            )
            
            # Evaluate using all 6 metrics
            evaluator = StylizedFactsEvaluator()
            metrics = evaluator.evaluate_all(holdout_returns, syn_returns)
            
            # Parse ada_p and ada_noise from config name
            # Format: ada_p{p_value}_noise{noise_value}
            # Examples: ada_p0.2_noise0.05, ada_p0_noise0, ada_p0.5_noise0.1
            parts = run_name.split('_')
            # After split: ['ada', 'p{value}', 'noise{value}']
            ada_p_str = parts[1].replace('p', '')  # 'p0.2' -> '0.2'
            ada_noise_str = parts[2].replace('noise', '')  # 'noise0.05' -> '0.05'
            
            ada_p = float(ada_p_str)
            ada_noise = float(ada_noise_str)
            
            result = {
                'config': run_name,
                'ada_p': ada_p,
                'ada_noise': ada_noise,
                'ks_statistic': metrics.get('ks_statistic', np.nan),
                'wasserstein_distance': metrics.get('wasserstein_distance', np.nan),
                'mean_error': metrics.get('mean_error', np.nan),
                'std_error': metrics.get('std_error', np.nan),
                'acf_mae': metrics.get('acf_mae', np.nan),
                'vol_acf_mae': metrics.get('vol_acf_mae', np.nan),
            }
            
            results.append(result)
            print("✓")
            
        except Exception as e:
            print(f"✗ {str(e)[:50]}")
    
    return results


def compute_overall_score(metrics_dict):
    """
    Compute overall score from all 6 metrics. Lower is better.
    
    Each metric is normalized to a target value, then averaged.
    This gives equal weight to each metric in the final score.
    
    Target values (lower = better performance):
    - KS Statistic: 0.1        (difference in distributions)
    - Wasserstein Distance: 0.05  (optimal transport distance)
    - Mean Error: 0.01         (mean of returns close to true mean)
    - Std Error: 0.02          (volatility close to true volatility)
    - ACF MAE: 0.05            (autocorrelation matching)
    - Vol ACF MAE: 0.05        (volatility autocorrelation matching)
    """
    targets = {
        'ks_statistic': 0.1,
        'wasserstein_distance': 0.05,
        'mean_error': 0.01,
        'std_error': 0.02,
        'acf_mae': 0.05,
        'vol_acf_mae': 0.05,
    }
    
    scores = {}
    for metric_key, target_val in targets.items():
        metric_val = metrics_dict.get(metric_key, float('inf'))
        if np.isnan(metric_val):
            metric_val = float('inf')
        # Normalize: actual_value / target_value (capped at 1.0 for over-performance)
        normalized = min(metric_val / target_val, 1.0)
        scores[metric_key] = normalized
    
    # Return average of all normalized scores
    return np.mean(list(scores.values()))


def main():
    """Main entry point."""
    
    print("\n" + "="*100)
    print("ADA NOISE SWEEP RANKING: FIND BEST (ada_p, ada_noise) CONFIGURATION")
    print("="*100 + "\n")
    
    runs_root = tl_cfg.SF_ADA_RUNS_DIR
    experiment_dir = os.path.join(tl_cfg.SF_RESULTS_DIR, 'ada_noise_sweep_evaluation')
    os.makedirs(experiment_dir, exist_ok=True)
    
    holdout_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'
    
    # === EVALUATE ADA NOISE SWEEP ===
    print("EVALUATING ADA NOISE SWEEP CONFIGURATIONS")
    print("-" * 100)
    
    ada_results = evaluate_ada_noise_runs(holdout_path, runs_root)
    print(f"\n✓ Evaluated {len(ada_results)} configurations\n")
    
    if not ada_results:
        print("❌ No ADA noise results found. Did you run 10b_bestgs_ada_noise_sweep.py?")
        return
    
    # === BUILD RANKING TABLE ===
    print("BUILDING RANKING TABLE")
    print("-" * 100 + "\n")
    
    all_results = []
    
    # Add ADA noise results
    for result in ada_results:
        display_result = {
            'Model': f"ADA (p={result['ada_p']}, noise={result['ada_noise']:.2f})",
            'ada_p': result['ada_p'],
            'ada_noise': result['ada_noise'],
            'KS': result['ks_statistic'],
            'Wasserstein': result['wasserstein_distance'],
            'Mean Error': result['mean_error'],
            'Std Error': result['std_error'],
            'ACF MAE': result['acf_mae'],
            'Vol ACF MAE': result['vol_acf_mae'],
        }
        score = compute_overall_score({
            'ks_statistic': result['ks_statistic'],
            'wasserstein_distance': result['wasserstein_distance'],
            'mean_error': result['mean_error'],
            'std_error': result['std_error'],
            'acf_mae': result['acf_mae'],
            'vol_acf_mae': result['vol_acf_mae'],
        })
        display_result['Overall Score'] = score
        all_results.append(display_result)
    
    # Create DataFrame and sort by score (lower is better)
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df = results_df.sort_values('Overall Score')
        
        # Save comprehensive table
        table_csv = os.path.join(experiment_dir, 'ada_noise_rankings.csv')
        results_df.to_csv(table_csv, index=False)
        
        # Print full table
        pd.set_option('display.max_rows', None)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 150)
        print(results_df.to_string(index=False))
        
        # === BEST CONFIGURATION ===
        print("\n" + "="*100)
        print("BEST CONFIGURATION (by Overall Score)")
        print("="*100 + "\n")
        
        best_result = results_df.iloc[0]
        
        print(f"Model: {best_result['Model']}")
        print(f"Overall Score: {best_result['Overall Score']:.4f}\n")
        print(f"Individual Metrics:")
        print(f"  KS Statistic:      {best_result['KS']:.6f}")
        print(f"  Wasserstein Dist:  {best_result['Wasserstein']:.6f}")
        print(f"  Mean Error:        {best_result['Mean Error']:.6f}")
        print(f"  Std Error:         {best_result['Std Error']:.6f}")
        print(f"  ACF MAE:           {best_result['ACF MAE']:.6f}")
        print(f"  Vol ACF MAE:       {best_result['Vol ACF MAE']:.6f}\n")
        
        # Save best config
        best_info = {
            'model': best_result['Model'],
            'ada_p': float(best_result['ada_p']),
            'ada_noise': float(best_result['ada_noise']),
            'overall_score': float(best_result['Overall Score']),
            'metrics': {
                'ks': float(best_result['KS']),
                'wasserstein': float(best_result['Wasserstein']),
                'mean_error': float(best_result['Mean Error']),
                'std_error': float(best_result['Std Error']),
                'acf_mae': float(best_result['ACF MAE']),
                'vol_acf_mae': float(best_result['Vol ACF MAE']),
            }
        }
        
        best_json = os.path.join(experiment_dir, 'best_ada_noise_configuration.json')
        with open(best_json, 'w') as f:
            json.dump(best_info, f, indent=2)
        
        # Also save to runs directory for easy access
        best_csv_global = os.path.join('./runs', 'best_ada_noise_by_ranking.csv')
        with open(best_csv_global, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['best_ada_p', 'best_ada_noise', 'overall_score'])
            writer.writeheader()
            writer.writerow({
                'best_ada_p': best_result['ada_p'],
                'best_ada_noise': best_result['ada_noise'],
                'overall_score': best_result['Overall Score']
            })
        
        print(f"✓ Full rankings saved to: {table_csv}")
        print(f"✓ Best config saved to: {best_json}")
        print(f"✓ Best config (CSV) saved to: {best_csv_global}\n")
        
        # === TOP 5 SUMMARY ===
        print("="*100)
        print("TOP 5 BEST CONFIGURATIONS")
        print("="*100 + "\n")
        
        for rank, (idx, row) in enumerate(results_df.head(5).iterrows(), 1):
            print(f"{rank}. {row['Model']}")
            print(f"   Score: {row['Overall Score']:.4f}")
            print(f"   KS={row['KS']:.4f}, WD={row['Wasserstein']:.4f}, ME={row['Mean Error']:.4f}")
            print()


if __name__ == '__main__':
    main()
