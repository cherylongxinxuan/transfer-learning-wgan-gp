"""
08: Grid Search Ranking - Find Best Configuration

Simple evaluation of all grid search runs:
1. Evaluate each config's 6 metrics
2. Rank by overall score
3. Identify best configuration

No visualizations - just metrics and rankings.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from experiments.configs import finetune_3m_config as cfg
sys.modules['config'] = cfg

import os
import json
import numpy as np
import pandas as pd
from experiments.utils.tl_trainer import TLTrainer
from experiments.configs import tl_config as tl_cfg
from experiments.utils.evaluation import StylizedFactsEvaluator


def evaluate_grid_search_runs(holdout_path):
    """Evaluate all grid search runs and return metrics."""
    
    grid_search_runs = []
    runs_dir = tl_cfg.TL_RUNS_DIR
    
    # Find all shallow-freeze runs
    for run_name in sorted(os.listdir(runs_dir)):
        if not run_name.startswith('sf_'):
            continue
        
        run_dir = os.path.join(runs_dir, run_name)
        if not os.path.isdir(run_dir):
            continue
        
        run_path = os.path.join(run_dir, run_name)
        grid_search_runs.append((run_name, run_path))
    
    results = []
    
    for config_idx, (run_name, run_path) in enumerate(grid_search_runs, 1):
        print(f"[{config_idx}/{len(grid_search_runs)}] {run_name}...", end=' ', flush=True)
        
        try:
            # Load trained model
            trainer = TLTrainer(seed=tl_cfg.TL_EVAL_SEED)
            trainer.simulator = trainer.load_trained_model(
                os.path.dirname(run_path),
                run_name
            )
            
            # Load holdout data for evaluation
            holdout_prices = trainer.load_price_data(holdout_path)
            holdout_returns = np.diff(np.log(holdout_prices))
            
            # Load training data for sample generation context (model was trained on META 3m)
            train_prices = trainer.load_price_data(f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_3m.csv')
            
            # Generate synthetic samples using training data context
            # (model extracts windows from its training distribution, not test data)
            syn_returns = trainer.generate_samples(
                context_prices=train_prices,
                n_samples=tl_cfg.TL_N_EVAL_SAMPLES
            )
            
            # Evaluate
            evaluator = StylizedFactsEvaluator()
            metrics = evaluator.evaluate_all(holdout_returns, syn_returns)
            
            # Parse freeze mode and learning rate from config name
            parts = run_name.split('_')
            freeze_idx = parts.index('freeze') + 1
            lr_idx = parts.index('lr') + 1
            
            freeze_mode = parts[freeze_idx]
            try:
                freeze_mode = int(freeze_mode)
            except:
                pass
            learning_rate = float(parts[lr_idx])
            
            result = {
                'config': run_name,
                'freeze_mode': freeze_mode,
                'learning_rate': learning_rate,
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
            print(f"✗ {e}")
    
    return results


def compute_overall_score(metrics_dict):
    """Compute overall score from all 6 metrics. Lower is better."""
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
        normalized = min(metric_val / target_val, 1.0)
        scores[metric_key] = normalized
    
    return np.mean(list(scores.values()))


def main():
    """Main entry point."""
    
    print("\n" + "="*90)
    print("GRID SEARCH RANKING: FIND BEST CONFIGURATION")
    print("="*90 + "\n")
    
    experiment_dir = os.path.join(tl_cfg.TL_RESULTS_DIR, 'grid_search_evaluation')
    os.makedirs(experiment_dir, exist_ok=True)
    
    holdout_path = f'data/raw/prices/{tl_cfg.TL_TARGET_ASSET}_holdout.csv'
    
    # === EVALUATE GRID SEARCH ===
    print("EVALUATING GRID SEARCH CONFIGURATIONS")
    print("-" * 90)
    
    grid_results = evaluate_grid_search_runs(holdout_path)
    print(f"\n✓ Evaluated {len(grid_results)} configurations\n")
    
    # === BUILD RANKING TABLE ===
    print("BUILDING RANKING TABLE")
    print("-" * 90 + "\n")
    
    all_results = []
    
    # Add grid search results
    for result in grid_results:
        display_result = {
            'Model': f"SF (fm={result['freeze_mode']}, lr={result['learning_rate']:.0e})",
            'Freeze Mode': result['freeze_mode'],
            'Learning Rate': f"{result['learning_rate']:.0e}",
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
    
    # Create DataFrame and sort by score
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df = results_df.sort_values('Overall Score')
        
        # Save table
        table_csv = os.path.join(experiment_dir, 'grid_search_rankings.csv')
        results_df.to_csv(table_csv, index=False)
        
        # Print table
        print(results_df.to_string(index=False))
        
        # === BEST CONFIGURATION ===
        print("\n" + "="*90)
        print("BEST CONFIGURATION (by Overall Score)")
        print("="*90 + "\n")
        
        # Get the first row (lowest score) - use iloc[0] not idxmin() to avoid index issues
        best_result = results_df.iloc[0]
        
        print(f"Model: {best_result['Model']}")
        print(f"Overall Score: {best_result['Overall Score']:.4f}\n")
        print(f"Metrics:")
        print(f"  KS Statistic:      {best_result['KS']:.6f}")
        print(f"  Wasserstein Dist:  {best_result['Wasserstein']:.6f}")
        print(f"  Mean Error:        {best_result['Mean Error']:.6f}")
        print(f"  Std Error:         {best_result['Std Error']:.6f}")
        print(f"  ACF MAE:           {best_result['ACF MAE']:.6f}")
        print(f"  Vol ACF MAE:       {best_result['Vol ACF MAE']:.6f}\n")
        
        # Save best config
        best_info = {
            'model': best_result['Model'],
            'config_name': best_result['Model'].replace('SF (fm=', '').replace(')', ''),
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
        
        best_json = os.path.join(experiment_dir, 'best_configuration.json')
        with open(best_json, 'w') as f:
            json.dump(best_info, f, indent=2)
        
        print(f"✓ Rankings saved to: {table_csv}")
        print(f"✓ Best config saved to: {best_json}\n")


if __name__ == '__main__':
    main()
