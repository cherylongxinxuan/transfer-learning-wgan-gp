"""
Evaluation Metrics for WGAN-GP Transfer Learning

Implements stylized facts and distribution comparison metrics.
Adapted from HMM-WGAN evaluation framework for single-asset TL.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
from scipy import stats
from scipy.stats import ks_2samp
from statsmodels.tsa.stattools import acf
import warnings
warnings.filterwarnings('ignore')


class StylizedFactsEvaluator:
    """
    Evaluates synthetic returns against real returns using stylized facts.
    
    Key metrics:
    - Distribution matching (KS test, Wasserstein distance)
    - Moment matching (mean, std, skewness, kurtosis)
    - Autocorrelation structure
    - Volatility clustering
    - Heavy tail analysis
    """
    
    def __init__(self):
        """Initialize evaluator."""
        pass
    
    def evaluate_all(self, real_returns, synthetic_returns):
        """
        Compute all evaluation metrics.
        
        Args:
            real_returns: Array of real log-returns
            synthetic_returns: Array of synthetic log-returns
            
        Returns:
            Dictionary of evaluation metrics
        """
        results = {}
        
        # Distribution matching
        results.update(self.distribution_metrics(real_returns, synthetic_returns))
        
        #Moment matching
        results.update(self.moment_metrics(real_returns, synthetic_returns))
        
        # Autocorrelation
        results.update(self.autocorrelation_metrics(real_returns, synthetic_returns))
        
        # Volatility clustering
        results.update(self.volatility_clustering_metrics(real_returns, synthetic_returns))
        
        # Heavy tails
        results.update(self.heavy_tail_metrics(real_returns, synthetic_returns))
        
        return results
    
    def distribution_metrics(self, real_returns, synthetic_returns):
        """
        Compare distributions using statistical tests.
        
        Lower values = better match
        """
        # Kolmogorov-Smirnov test
        ks_stat, ks_pval = ks_2samp(real_returns, synthetic_returns)
        
        # Wasserstein distance (Earth Mover's Distance)
        wasserstein = stats.wasserstein_distance(real_returns, synthetic_returns)
        
        return {
            'ks_statistic': ks_stat,
            'ks_pvalue': ks_pval,
            'wasserstein_distance': wasserstein,
        }
    
    def moment_metrics(self, real_returns, synthetic_returns):
        """
        Compare statistical moments.
        
        Lower absolute errors = better match
        """
        real_mean = np.mean(real_returns)
        real_std = np.std(real_returns)
        real_skew = stats.skew(real_returns)
        real_kurt = stats.kurtosis(real_returns)
        
        syn_mean = np.mean(synthetic_returns)
        syn_std = np.std(synthetic_returns)
        syn_skew = stats.skew(synthetic_returns)
        syn_kurt = stats.kurtosis(synthetic_returns)
        
        return {
            'real_mean': real_mean,
            'real_std': real_std,
            'real_skewness': real_skew,
            'real_kurtosis': real_kurt,
            'syn_mean': syn_mean,
            'syn_std': syn_std,
            'syn_skewness': syn_skew,
            'syn_kurtosis': syn_kurt,
            'mean_error': abs(syn_mean - real_mean),
            'std_error': abs(syn_std - real_std),
            'skewness_error': abs(syn_skew - real_skew),
            'kurtosis_error': abs(syn_kurt - real_kurt),
        }
    
    def autocorrelation_metrics(self, real_returns, synthetic_returns, max_lag=50):
        """
        Compare autocorrelation structure.
        
        Returns should have ~zero autocorrelation (efficient market hypothesis).
        """
        # Compute ACF
        real_acf = acf(real_returns, nlags=max_lag, fft=True)
        syn_acf = acf(synthetic_returns, nlags=max_lag, fft=True)
        
        # Mean absolute error in ACF
        acf_mae = np.mean(np.abs(real_acf - syn_acf))
        
        # Max absolute error
        acf_max_error = np.max(np.abs(real_acf - syn_acf))
        
        return {
            'acf_mae': acf_mae,
            'acf_max_error': acf_max_error,
            'real_acf': real_acf,
            'syn_acf': syn_acf,
        }
    
    def volatility_clustering_metrics(self, real_returns, synthetic_returns, max_lag=50):
        """
        Measure volatility clustering through ACF of absolute returns.
        
        Financial returns show volatility clustering (high autocorr in |returns|).
        """
        # ACF of absolute returns
        real_vol_acf = acf(np.abs(real_returns), nlags=max_lag, fft=True)
        syn_vol_acf = acf(np.abs(synthetic_returns), nlags=max_lag, fft=True)
        
        # Mean absolute error
        vol_acf_mae = np.mean(np.abs(real_vol_acf - syn_vol_acf))
        
        # Max error
        vol_acf_max_error = np.max(np.abs(real_vol_acf - syn_vol_acf))
        
        return {
            'vol_acf_mae': vol_acf_mae,
            'vol_acf_max_error': vol_acf_max_error,
            'real_vol_acf': real_vol_acf,
            'syn_vol_acf': syn_vol_acf,
        }
    
    def heavy_tail_metrics(self, real_returns, synthetic_returns):
        """
        Analyze heavy-tailed behavior.
        
        Financial returns exhibit heavy tails (fat tails, high kurtosis).
        """
        # Already have kurtosis from moment_metrics
        # Here we add tail probability comparisons
        
        # Define tail as beyond 2 std deviations
        real_std = np.std(real_returns)
        syn_std = np.std(synthetic_returns)
        
        # Left tail (< -2σ)
        real_left_tail = np.mean(real_returns < -2 * real_std)
        syn_left_tail = np.mean(synthetic_returns < -2 * syn_std)
        
        # Right tail (> 2σ)
        real_right_tail = np.mean(real_returns > 2 * real_std)
        syn_right_tail = np.mean(synthetic_returns > 2 * syn_std)
        
        return {
            'real_left_tail_prob': real_left_tail,
            'real_right_tail_prob': real_right_tail,
            'syn_left_tail_prob': syn_left_tail,
            'syn_right_tail_prob': syn_right_tail,
            'left_tail_error': abs(syn_left_tail - real_left_tail),
            'right_tail_error': abs(syn_right_tail - real_right_tail),
        }
    
    def print_summary(self, results, experiment_name="Experiment"):
        """
        Print a formatted summary of evaluation results.
        """
        print(f"\n{'='*60}")
        print(f"EVALUATION RESULTS: {experiment_name}")
        print(f"{'='*60}\n")
        
        print("Distribution Matching:")
        print(f"  KS Statistic:        {results['ks_statistic']:.4f}")
        print(f"  KS p-value:          {results['ks_pvalue']:.4f}")
        print(f"  Wasserstein:         {results['wasserstein_distance']:.4f}")
        
        print("\nMoment Matching:")
        print(f"  Mean Error:          {results['mean_error']:.6f}")
        print(f"  Std Error:           {results['std_error']:.6f}")
        print(f"  Skewness Error:      {results['skewness_error']:.4f}")
        print(f"  Kurtosis Error:      {results['kurtosis_error']:.4f}")
        
        print("\nAutocorrelation:")
        print(f"  ACF MAE:             {results['acf_mae']:.4f}")
        print(f"  ACF Max Error:       {results['acf_max_error']:.4f}")
        
        print("\nVolatility Clustering:")
        print(f"  Vol ACF MAE:         {results['vol_acf_mae']:.4f}")
        print(f"  Vol ACF Max Error:   {results['vol_acf_max_error']:.4f}")
        
        print("\nHeavy Tails:")
        print(f"  Left Tail Error:     {results['left_tail_error']:.4f}")
        print(f"  Right Tail Error:    {results['right_tail_error']:.4f}")
        
        print(f"\n{'='*60}\n")
    
    def compare_experiments(self, results_dict):
        """
        Compare multiple experiments side-by-side.
        
        Args:
            results_dict: Dictionary of {experiment_name: results}
        """
        print(f"\n{'='*70}")
        print(f"COMPARISON ACROSS EXPERIMENTS")
        print(f"{'='*70}\n")
        
        # Key metrics to compare
        metrics = [
            ('ks_statistic', 'KS Statistic'),
            ('wasserstein_distance', 'Wasserstein'),
            ('mean_error', 'Mean Error'),
            ('std_error', 'Std Error'),
            ('acf_mae', 'ACF MAE'),
            ('vol_acf_mae', 'Vol ACF MAE'),
        ]
        
        print(f"{'Metric':<20}", end='')
        for name in results_dict.keys():
            print(f"{name:<15}", end='')
        print()
        print("-" * 70)
        
        for metric_key, metric_name in metrics:
            print(f"{metric_name:<20}", end='')
            for results in results_dict.values():
                value = results.get(metric_key, float('nan'))
                print(f"{value:<15.4f}", end='')
            print()
        
        print(f"\n{'='*70}\n")
        
        # Determine best performing experiment for key metrics
        print("Best Performing (lower is better):")
        for metric_key, metric_name in metrics:
            best_name = min(results_dict.keys(), 
                          key=lambda k: results_dict[k].get(metric_key, float('inf')))
            best_value = results_dict[best_name][metric_key]
            print(f"  {metric_name:<20}: {best_name} ({best_value:.4f})")
        
        print()


class WeightChangeAnalyzer:
    """
    Analyzes weight changes between source and finetuned models.
    
    Computes:
    - L2 norm of weight differences per layer
    - Percentage change in weights
    - Average adaptation magnitude
    """
    
    def __init__(self):
        """Initialize analyzer."""
        pass
    
    def compute_weight_changes(self, source_model, finetuned_model):
        """
        Compute weight changes between source and finetuned models.
        
        Args:
            source_model: Keras model with source pretrained weights
            finetuned_model: Keras model with finetuned weights
            
        Returns:
            Dictionary of {layer_name: (l2_change, pct_change)}
        """
        import tensorflow as tf
        
        weight_changes = {}
        
        source_weights = {w.name: w.numpy() for w in source_model.trainable_weights}
        finetuned_weights = {w.name: w.numpy() for w in finetuned_model.trainable_weights}
        
        for layer_name in source_weights.keys():
            if layer_name in finetuned_weights:
                source_w = source_weights[layer_name]
                finetuned_w = finetuned_weights[layer_name]
                
                # L2 norm of difference
                diff = finetuned_w - source_w
                l2_norm = np.sqrt(np.sum(diff ** 2))
                
                # Percentage change
                source_l2 = np.sqrt(np.sum(source_w ** 2))
                if source_l2 > 0:
                    pct_change = (l2_norm / source_l2) * 100
                else:
                    pct_change = 0.0
                
                # Layer name cleanup (remove ":0" suffix)
                clean_name = layer_name.split(':')[0]
                weight_changes[clean_name] = (l2_norm, pct_change)
        
        return weight_changes
    
    def compute_weight_changes_from_paths(self, source_weights_path, finetuned_weights_path):
        """
        Compute weight changes from saved .h5 weight files.
        
        Args:
            source_weights_path: Path to source model .h5 file
            finetuned_weights_path: Path to finetuned model .h5 file
            
        Returns:
            Dictionary of {layer_name: (l2_change, pct_change)}
        """
        import h5py
        import re
        
        weight_changes = {}
        
        try:
            with h5py.File(source_weights_path, 'r') as source_f, \
                 h5py.File(finetuned_weights_path, 'r') as finetuned_f:
                
                # Get all layer names (filter out metadata keys)
                def get_weight_keys(h5_group):
                    """Recursively get weight dataset paths from HDF5 group."""
                    keys = []
                    for k in h5_group.keys():
                        obj = h5_group[k]
                        if isinstance(obj, h5py.Dataset):
                            # It's a weight array
                            keys.append(k)
                        elif isinstance(obj, h5py.Group):
                            # It's a group, recurse
                            subkeys = get_weight_keys(obj)
                            keys.extend([f"{k}/{sk}" for sk in subkeys])
                    return keys
                
                layer_names = get_weight_keys(source_f)
                
                for layer_path in layer_names:
                    try:
                        if layer_path in finetuned_f:
                            source_w = source_f[layer_path][:]
                            finetuned_w = finetuned_f[layer_path][:]
                            
                            # L2 norm of difference
                            diff = finetuned_w - source_w
                            l2_norm = np.sqrt(np.sum(diff ** 2))
                            
                            # Percentage change
                            source_l2 = np.sqrt(np.sum(source_w ** 2))
                            if source_l2 > 0:
                                pct_change = (l2_norm / source_l2) * 100
                            else:
                                pct_change = 0.0
                            
                            # Simplify layer path for display
                            display_name = layer_path.split('/')[-1]
                            weight_changes[display_name] = (l2_norm, pct_change)
                    except Exception as layer_e:
                        continue
        except Exception as e:
            raise RuntimeError(f"Failed to load weight files: {e}")
        
        return weight_changes
    
    def summarize_adaptation(self, weight_changes):
        """
        Create summary statistics of weight adaptation.
        
        Args:
            weight_changes: Dictionary from compute_weight_changes
            
        Returns:
            Dictionary with summary metrics
        """
        l2_changes = [w[0] for w in weight_changes.values()]
        pct_changes = [w[1] for w in weight_changes.values()]
        
        return {
            'avg_l2_change': np.mean(l2_changes),
            'max_l2_change': np.max(l2_changes),
            'std_l2_change': np.std(l2_changes),
            'avg_pct_change': np.mean(pct_changes),
            'max_pct_change': np.max(pct_changes),
            'n_layers': len(weight_changes),
        }
    
    def print_weight_changes(self, weight_changes, experiment_name="Experiment"):
        """
        Print formatted weight change analysis.
        
        Args:
            weight_changes: Dictionary from compute_weight_changes
            experiment_name: Name of experiment
        """
        print(f"\n{'='*70}")
        print(f"ADAPTATION ANALYSIS: {experiment_name}")
        print(f"{'='*70}\n")
        
        print(f"{'Layer':<30} {'L2 Change':<20} {'% Change':<15}")
        print("-" * 65)
        
        for layer_name, (l2_change, pct_change) in weight_changes.items():
            print(f"{layer_name:<30} {l2_change:<20.6f} {pct_change:<15.2f}%")
        
        summary = self.summarize_adaptation(weight_changes)
        print(f"\n{'='*70}")
        print("Summary Statistics:")
        print(f"  Average L2 change:   {summary['avg_l2_change']:.6f}")
        print(f"  Max L2 change:       {summary['max_l2_change']:.6f}")
        print(f"  Std L2 change:       {summary['std_l2_change']:.6f}")
        print(f"  Average % change:    {summary['avg_pct_change']:.2f}%")
        print(f"  Max % change:        {summary['max_pct_change']:.2f}%")
        print(f"  Layers analyzed:     {summary['n_layers']}")
        print(f"{'='*70}\n")

