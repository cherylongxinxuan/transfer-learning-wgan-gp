"""
Visualization Utilities for Transfer Learning Evaluation

Creates plots for:
- Distribution comparison (histograms)
- Autocorrelation functions
- QQ-plots
- Stylized facts summaries
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns

# Set nice default style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['font.size'] = 10

# Standardised color scheme — extend here when adding new methods
COLOR_MAP = {
    '1y finetune':  '#2E7D32',   # dark green
    '1y':           '#2E7D32',
    '3m finetune':  '#E65100',   # dark orange
    '3m':           '#E65100',
    'real':         '#1565C0',   # dark blue
    'Shallow Freeze': '#DC143C', # crimson
    'SF + ADA':     '#7B68EE',   # medium slate blue
    'Progressive Unfreeze': '#0288D1',  # blue
    'PU + ADA':     '#00838F',   # teal
    'Reinit-K':     '#6A1B9A',   # deep purple
    'RK + ADA':     '#AD1457',   # deep pink
    # Expansion 3 (multi-stock basket source) -- exact labels from
    # experiments/42_compare_basket_vs_single.py's CONDITION_LABELS. Without
    # these, all 3 fall through get_color()'s keyword matching (none contain
    # 'sf'/'pu'/'rk'/'ada'/etc.) to the same default grey, making every
    # condition indistinguishable on the same plot.
    'AAPL-only (single source)':      '#F9A825',  # amber
    'Homogeneous basket (in-sector)': '#00ACC1',  # cyan
    'Mixed basket (+XOM)':            '#8D6E63',  # brown
}


def get_color(name):
    """Return a colour for the given experiment name."""
    if name in COLOR_MAP:
        return COLOR_MAP[name]
    name_lower = name.lower()
    if any(k in name_lower for k in ['reinit', 'rk']):
        return '#6A1B9A'
    if any(k in name_lower for k in ['best pu', 'progressive', 'pu']):
        return '#0288D1'
    if any(k in name_lower for k in ['ada', 'augment']):
        return '#00838F'
    if any(k in name_lower for k in ['best', 'grid search', 'shallow', 'sf']):
        return '#D32F2F'
    return '#555555'


def plot_distribution_comparison(real_returns, synthetic_dict, title="Distribution Comparison",
                                 bins=50, save_path=None):
    """
    Plot histogram comparison of real vs synthetic returns.
    
    Args:
        real_returns: Array of real log-returns
        synthetic_dict: Dict of {experiment_name: synthetic_returns_array}
        title: Plot title
        bins: Number of histogram bins
        save_path: Path to save figure (if None, displays only)
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot real distribution first
    ax.hist(real_returns, bins=bins, alpha=0.6, density=True,
            label='Real (Holdout)', color=get_color('real'),
            edgecolor='none')

    # Plot synthetic distributions
    for name, syn_returns in synthetic_dict.items():
        color = get_color(name)
        ax.hist(syn_returns, bins=bins, alpha=0.5, density=True,
                label=name, color=color, edgecolor='none')
    
    ax.set_xlabel('Log-return', fontsize=12, fontweight='bold')
    ax.set_ylabel('Density', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, framealpha=0.95, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved distribution plot to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_autocorrelation(real_acf, synthetic_acf_dict, max_lag=50, 
                        title="Autocorrelation Function", save_path=None):
    """
    Plot ACF comparison with improved formatting.
    
    Args:
        real_acf: Real returns ACF
        synthetic_acf_dict: Dict of {experiment_name: acf_array}
        max_lag: Maximum lag to plot
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Confidence bands (95%)
    conf_level = 1.96 / np.sqrt(len(real_acf))
    ax.fill_between(range(max_lag+1), -conf_level, conf_level, 
                   color='gray', alpha=0.15, label='95% Confidence Band')
    ax.axhline(0, linestyle='-', color='black', alpha=0.5, linewidth=1.2)
    
    # Plot real ACF
    ax.plot(range(max_lag+1), real_acf[:max_lag+1], 'o-', 
            label='Real', markersize=5, linewidth=2, color='#1565C0', alpha=0.9)
    
    # Plot synthetic ACFs with distinct colors
    colors_syn = {
        '1y finetune': '#2E7D32',
        '3m finetune': '#E65100',
        'Best Grid Search (fm=20, lr=1e-05)': '#D32F2F',
    }
    for i, (name, syn_acf) in enumerate(synthetic_acf_dict.items()):
        color = colors_syn.get(name, plt.cm.Set2(i))
        ax.plot(range(max_lag+1), syn_acf[:max_lag+1], 'o-',
                label=name, markersize=4, linewidth=2, alpha=0.85, color=color)
    
    ax.set_xlabel('Lag (days)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Autocorrelation', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best', framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim([-0.4, 1.05])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved ACF plot to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_qq_comparison(real_returns, synthetic_dict, save_path=None):
    """
    Create QQ-plots comparing synthetic to real distributions.
    
    Args:
        real_returns: Array of real log-returns
        synthetic_dict: Dict of {experiment_name: synthetic_returns_array}
        save_path: Path to save figure
    """
    n_experiments = len(synthetic_dict)
    fig, axes = plt.subplots(1, n_experiments, figsize=(6*n_experiments, 5))
    
    if n_experiments == 1:
        axes = [axes]
    
    for ax, (name, syn_returns) in zip(axes, synthetic_dict.items()):
        # QQ plot
        stats.probplot(syn_returns, dist="norm", plot=ax)
        ax.set_title(f'QQ Plot: {name}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"✓ Saved QQ plot to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_stylized_facts(results_dict, save_path=None):
    """
    Create a summary plot of key stylized facts metrics (distribution & temporal).
    
    Args:
        results_dict: Dict of {experiment_name: evaluation_results}
        save_path: Path to save figure
    """
    # Key metrics to visualize
    metrics = [
        ('ks_statistic', 'KS Statistic'),
        ('wasserstein_distance', 'Wasserstein Distance'),
        ('mean_error', 'Mean Error'),
        ('std_error', 'Std Error'),
        ('acf_mae', 'ACF MAE'),
        ('vol_acf_mae', 'Vol ACF MAE'),
    ]
    
    # Extract data
    experiment_names = list(results_dict.keys())
    n_experiments = len(experiment_names)
    
    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    
    colors_map = {
        '1y finetune': '#2E7D32',
        '3m finetune': '#E65100',
        'Best Grid Search (fm=20, lr=1e-05)': '#D32F2F',
    }
    
    for i, (ax, (metric_key, metric_name)) in enumerate(zip(axes, metrics)):
        values = [results_dict[name].get(metric_key, 0) for name in experiment_names]
        
        colors = [colors_map.get(name, '#1565C0') for name in experiment_names]
        
        bars = ax.bar(range(n_experiments), values, color=colors, alpha=0.8, 
                     edgecolor='none')
        ax.set_xticks(range(n_experiments))
        ax.set_xticklabels(experiment_names, rotation=45, ha='right', fontsize=11)
        ax.set_ylabel(metric_name, fontsize=11, fontweight='bold')
        ax.set_title(f'({chr(65+i)}) {metric_name} (lower is better)', 
                    fontsize=12, fontweight='bold')
        ax.grid(True, axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', 
                   fontsize=9, fontweight='bold')
    
    plt.suptitle('Distribution Matching & Temporal Structure Metrics', 
                fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved stylized facts plot to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_moment_comparison(results_dict, save_path=None):
    """
    Compare moments (mean, std, skewness, kurtosis) across all baselines.
    Shows: Real (holdout), Baseline 1y, Baseline 3m
    
    Args:
        results_dict: Dict of {experiment_name: evaluation_results}
        save_path: Path to save figure
    """
    moments = ['mean', 'std', 'skewness', 'kurtosis']
    experiment_names = list(results_dict.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    # Color mapping: Real=Blue, 1y=Green, 3m=Orange
    color_map = {
        '1y finetune': '#2E7D32',    # Dark green
        '3m finetune': '#E65100',    # Dark orange
    }
    
    for ax, moment in zip(axes, moments):
        real_key = f'real_{moment}'
        syn_key = f'syn_{moment}'
        error_key = f'{moment}_error'
        
        # Create data for all three: Real, 1y, 3m
        labels = ['Real (Holdout)', 'Baseline 1y', 'Baseline 3m']
        values = []
        errors_list = []
        bar_colors = []
        
        # Real from first experiment (always blue)
        real_val = results_dict[experiment_names[0]].get(real_key, 0)
        values.append(float(real_val) if real_val is not None else 0)
        errors_list.append(0)  # No error for real
        bar_colors.append('#1565C0')  # Dark blue for real
        
        # Synthetic from each experiment with their respective colors
        for exp_name in experiment_names:
            # Get synthetic value and its error
            syn_val = results_dict[exp_name].get(syn_key, None)
            error = results_dict[exp_name].get(error_key, 0)
            
            # Convert to float if not None
            if syn_val is not None:
                syn_val = float(syn_val)
            else:
                syn_val = 0  # Default to 0 if missing
            
            values.append(syn_val)
            errors_list.append(float(error) if error is not None else 0)
            bar_colors.append(color_map.get(exp_name, '#555555'))
        
        x = np.arange(len(labels))
        bars = ax.bar(x, values, color=bar_colors, alpha=0.8, edgecolor='none')
        
        # Add value and error labels
        for i, (bar, error) in enumerate(zip(bars, errors_list)):
            height = bar.get_height()
            if error > 1e-6:  # Only show error if it's meaningful
                label_text = f'{height:.4f}\nerror: {error:.4f}'
            else:
                label_text = f'{height:.4f}'
            
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   label_text, ha='center', va='bottom', 
                   fontsize=9, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='gray'))
        
        ax.set_ylabel(f'{moment.capitalize()}', fontsize=12, fontweight='bold')
        ax.set_title(f'{moment.capitalize()} Comparison Across Baselines', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        ax.grid(True, axis='y', alpha=0.3, linestyle='--')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.7, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved moment comparison to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_distribution_with_kde(real_returns, synthetic_dict, title="Distribution Comparison",
                               bins=50, save_path=None):
    """
    Plot histogram + KDE comparison of real vs synthetic returns.
    
    Args:
        real_returns: Array of real log-returns
        synthetic_dict: Dict of {experiment_name: synthetic_returns_array}
        title: Plot title
        bins: Number of histogram bins
        save_path: Path to save figure
    """
    from scipy.stats import gaussian_kde
    
    fig, ax = plt.subplots(figsize=(13, 7))
    
    # Standardized colors
    colors_map = {
        '1y finetune': '#2E7D32',    # Dark green
        '3m finetune': '#E65100',    # Dark orange
        'real': '#1565C0',           # Dark blue
        'Best Grid Search (fm=20, lr=1e-05)': '#D32F2F',  # Dark red
    }
    
    # Plot real histogram with KDE
    ax.hist(real_returns, bins=bins, alpha=0.4, density=True, 
            label='Real (Holdout) - Histogram', color=colors_map['real'],
            edgecolor='none')
    
    # Real KDE
    real_kde = gaussian_kde(real_returns)
    x_range = np.linspace(real_returns.min(), real_returns.max(), 200)
    ax.plot(x_range, real_kde(x_range), color=colors_map['real'], linewidth=3, 
            label='Real (Holdout) - KDE', linestyle='-')
    
    # Plot synthetic distributions
    for name, syn_returns in synthetic_dict.items():
        color = colors_map.get(name, '#555555')
        
        # Histogram
        ax.hist(syn_returns, bins=bins, alpha=0.25, density=True,
                label=f'{name} - Histogram', color=color, edgecolor='none')
        
        # KDE
        syn_kde = gaussian_kde(syn_returns)
        ax.plot(x_range, syn_kde(x_range), color=color, linewidth=2.5, 
               label=f'{name} - KDE', linestyle='-', alpha=0.9)
    
    ax.set_xlabel('Log-return', fontsize=12, fontweight='bold')
    ax.set_ylabel('Density', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, framealpha=0.95, loc='best', ncol=2)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved KDE distribution plot to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_curves(losses_dict, save_path=None, pu_losses_csv=None):
    """
    Plot training curves (critic and generator losses) for multiple experiments.

    Args:
        losses_dict: Dict of {experiment_name: (critic_losses, generator_losses)}
        save_path: Path to save figure
        pu_losses_csv: Optional path to phase-annotated PU losses CSV.  When
            provided the PU critic loss is drawn as a continuous line from the
            CSV with vertical lines at phase boundaries.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    names = list(losses_dict.keys())

    # ── Critic loss ──────────────────────────────────────────────────────────
    ax = axes[0]
    for name, (c_losses, _) in losses_dict.items():
        iterations = np.arange(len(c_losses))
        window     = max(1, len(c_losses) // 100)
        c_smooth   = pd.Series(c_losses).rolling(window=window, center=True).mean()
        color      = get_color(name)
        ax.plot(iterations, c_smooth, color=color, linewidth=2.5, label=name, alpha=0.9)

    if pu_losses_csv and os.path.exists(pu_losses_csv):
        pu_df = pd.read_csv(pu_losses_csv)
        ax.plot(pu_df['iteration'], pu_df['critic_loss'],
                color=get_color('Progressive Unfreeze'), linewidth=2.5,
                label='Progressive Unfreeze', alpha=0.9)
        if 'phase' in pu_df.columns:
            for phase in sorted(pu_df['phase'].unique())[:-1]:
                boundary = pu_df[pu_df['phase'] == phase]['iteration'].max()
                ax.axvline(boundary, color='gray', linestyle=':', alpha=0.6, linewidth=1.5)

    ax.set_xlabel('Iteration', fontsize=12, fontweight='bold')
    ax.set_ylabel('Critic Loss', fontsize=12, fontweight='bold')
    ax.set_title('(A) Critic Loss Trajectory', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11, loc='best', framealpha=0.95)
    ax.grid(True, alpha=0.3)

    # ── Generator loss ────────────────────────────────────────────────────────
    ax = axes[1]
    for name, (_, g_losses) in losses_dict.items():
        iterations = np.arange(len(g_losses))
        window     = max(1, len(g_losses) // 100)
        g_smooth   = pd.Series(g_losses).rolling(window=window, center=True).mean()
        color      = get_color(name)
        ax.plot(iterations, g_smooth, color=color, linewidth=2.5, label=name, alpha=0.9)

    if pu_losses_csv and os.path.exists(pu_losses_csv):
        pu_df = pd.read_csv(pu_losses_csv)
        ax.plot(pu_df['iteration'], pu_df['generator_loss'],
                color=get_color('Progressive Unfreeze'), linewidth=2.5,
                label='Progressive Unfreeze', alpha=0.9)

    ax.set_xlabel('Iteration', fontsize=12, fontweight='bold')
    ax.set_ylabel('Generator Loss', fontsize=12, fontweight='bold')
    ax.set_title('(B) Generator Loss Trajectory', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved training curves to: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_progressive_unfreezing_losses(csv_path, save_path=None, experiment_name='Progressive Unfreeze'):
    """
    Plot phase-annotated training losses for a progressive unfreezing run.

    Each phase is coloured differently; vertical dotted lines mark transitions.
    """
    losses_df = pd.read_csv(csv_path)

    if 'phase' not in losses_df.columns:
        print(f"⚠ No 'phase' column in {csv_path} — skipping phase-annotated plot")
        return

    fig, ax = plt.subplots(1, 1, figsize=(16, 6))

    phases      = sorted(losses_df['phase'].unique())
    base_color  = get_color(experiment_name)
    phase_alphas = np.linspace(0.4, 1.0, len(phases))

    for phase, alpha in zip(phases, phase_alphas):
        phase_data = losses_df[losses_df['phase'] == phase]
        ax.plot(phase_data['iteration'], phase_data['critic_loss'],
                color=base_color, linewidth=2.5, alpha=alpha,
                label=f'Phase {phase}')

        if phase < phases[-1]:
            boundary = phase_data['iteration'].max()
            ax.axvline(boundary, color='gray', linestyle=':', alpha=0.6, linewidth=2)

    ax.set_xlabel('Iteration', fontsize=13, fontweight='bold')
    ax.set_ylabel('Critic Loss', fontsize=13, fontweight='bold')
    ax.set_title(f'Progressive Unfreezing — Phase-Annotated Critic Loss ({experiment_name})',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best', framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved PU phase-annotated losses to: {save_path}")
    else:
        plt.show()

    plt.close()


def plot_weight_changes(weight_changes_dict, save_path=None):
    """
    Visualize weight changes (L2 norm, % change) for adaptation diagnostics.
    
    Args:
        weight_changes_dict: Dict of {experiment_name: {layer_name: (l2_change, pct_change)}}
        save_path: Path to save figure
    """
    experiment_names = list(weight_changes_dict.keys())
    n_experiments = len(experiment_names)
    
    fig, axes = plt.subplots(1, n_experiments, figsize=(7*n_experiments, 5))
    
    if n_experiments == 1:
        axes = [axes]
    
    # Find max L2 change across all experiments for consistent y-axis
    max_l2 = 0
    for changes in weight_changes_dict.values():
        for layer in changes.values():
            max_l2 = max(max_l2, layer[0])
    
    for ax, (name, changes) in zip(axes, weight_changes_dict.items()):
        # Extract layer names and metrics
        layers = list(changes.keys())
        l2_changes = [changes[layer][0] for layer in layers]
        pct_changes = [changes[layer][1] for layer in layers]
        
        # Plot L2 norm changes
        x = np.arange(len(layers))
        if '1y' in name:
            bar_color = '#2E7D32'
        elif '3m' in name:
            bar_color = '#E65100'
        else:  # Best Grid Search
            bar_color = '#D32F2F'
        colors_bar = [bar_color for _ in layers]
        
        bars = ax.bar(x, l2_changes, color=colors_bar, alpha=0.7, edgecolor='none')
        
        # Add percentage labels on bars
        for i, (bar, pct) in enumerate(zip(bars, pct_changes)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{pct:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        ax.set_xlabel('Layer', fontsize=11, fontweight='bold')
        ax.set_ylabel('L2 Weight Change', fontsize=11, fontweight='bold')
        ax.set_title(f'{name}\n(Adaptation Magnitude)', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(layers, fontsize=10)
        ax.set_ylim([0, max_l2 * 1.15])  # Consistent y-axis across experiments
        ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved weight changes plot to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_adaptation_diagnostic(weight_changes_dict, training_curves_dict, 
                               moment_errors_dict, save_path=None):
    """
    Create a comprehensive adaptation diagnostic showing:
    - Weight change magnitude (how much weights changed)
    - Training convergence (loss curves)
    - Performance improvement (moment errors)
    
    Args:
        weight_changes_dict: Dict of {exp_name: {layer: (l2_change, pct_change)}}
        training_curves_dict: Dict of {exp_name: (critic_losses, gen_losses)}
        moment_errors_dict: Dict of {exp_name: {mean_error, std_error, ...}}
        save_path: Path to save figure
    """
    experiment_names = list(weight_changes_dict.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Average weight change per experiment
    ax = axes[0, 0]
    avg_changes = []
    for name in experiment_names:
        changes = weight_changes_dict[name]
        avg_l2 = np.mean([changes[layer][0] for layer in changes.keys()])
        avg_changes.append(avg_l2)
    
    colors = []
    for name in experiment_names:
        if '1y' in name:
            colors.append('#2E7D32')
        elif '3m' in name:
            colors.append('#E65100')
        else:  # Best Grid Search
            colors.append('#D32F2F')
    bars = ax.bar(experiment_names, avg_changes, color=colors, alpha=0.7, edgecolor='none')
    ax.set_ylabel('Avg L2 Weight Change', fontsize=11, fontweight='bold')
    ax.set_title('(A) Weight Adaptation Magnitude', fontsize=12, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.4f}', ha='center', va='bottom', fontsize=9)
    
    # 2. Layer-wise weight changes
    ax = axes[0, 1]
    for i, name in enumerate(experiment_names):
        changes = weight_changes_dict[name]
        layers = list(changes.keys())
        layer_indices = np.arange(len(layers))
        l2_changes = [changes[layer][0] for layer in layers]
        
        if '1y' in name:
            color = '#2E7D32'
        elif '3m' in name:
            color = '#E65100'
        else:  # Best Grid Search
            color = '#D32F2F'
        ax.plot(layer_indices, l2_changes, 'o-', label=name, color=color, linewidth=2, markersize=6)
    
    ax.set_xlabel('Layer Index', fontsize=11, fontweight='bold')
    ax.set_ylabel('L2 Weight Change', fontsize=11, fontweight='bold')
    ax.set_title('(B) Layer-wise Adaptation Pattern', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 3. Distribution matching metrics
    ax = axes[1, 0]
    
    # Only show if moment_errors_dict is provided
    if moment_errors_dict:
        metrics_list = ['mean_error', 'std_error', 'acf_mae']
        x = np.arange(len(metrics_list))
        width = 0.35
        
        for i, name in enumerate(experiment_names):
            metric_values = [moment_errors_dict.get(name, {}).get(m, 0) for m in metrics_list]
            offset = (i - len(experiment_names)/2 + 0.5) * width
            if '1y' in name:
                color = '#2E7D32'
            elif '3m' in name:
                color = '#E65100'
            else:  # Best Grid Search
                color = '#D32F2F'
            ax.bar(x + offset, metric_values, width, label=name, color=color, alpha=0.7)
        
        ax.set_xlabel('Metric', fontsize=11, fontweight='bold')
        ax.set_ylabel('Error (lower is better)', fontsize=11, fontweight='bold')
        ax.set_title('(C) Distribution Matching Performance', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_list, rotation=45, ha='right')
        ax.legend(fontsize=10)
        ax.grid(True, axis='y', alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'Moment errors\nnot available', 
               ha='center', va='center', fontsize=12, transform=ax.transAxes)
        ax.set_title('(C) Distribution Matching Performance', fontsize=12, fontweight='bold')
        ax.axis('off')
    
    # 4. Summary text
    ax = axes[1, 1]
    ax.axis('off')
    
    summary_text = "ADAPTATION DIAGNOSTIC SUMMARY\n\n"
    for name in experiment_names:
        summary_text += f"{name}:\n"
        changes = weight_changes_dict[name]
        avg_l2 = np.mean([changes[layer][0] for layer in changes.keys()])
        avg_pct = np.mean([changes[layer][1] for layer in changes.keys()])
        
        summary_text += f"  • Avg weight change: {avg_l2:.4f} ({avg_pct:.1f}%)\n"
        
        # Only show moment errors if available
        if moment_errors_dict and name in moment_errors_dict:
            summary_text += f"  • Mean error: {moment_errors_dict[name].get('mean_error', 0):.6f}\n"
            summary_text += f"  • Std error: {moment_errors_dict[name].get('std_error', 0):.6f}\n"
            summary_text += f"  • ACF MAE: {moment_errors_dict[name].get('acf_mae', 0):.4f}\n"
        
        summary_text += "\n"
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', fontfamily='monospace',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved adaptation diagnostic to: {save_path}")
    else:
        plt.show()
    
    plt.close()


# ============================================================================
# MULTI-VARIANT SIDE-BY-SIDE COMPARISON (with 4 variants: Real + 3 configs)
# ============================================================================

def plot_distribution_multivariant_sidebyside(real_returns, synthetic_dict, 
                                             title="Distribution Comparison (Multi-Variant)",
                                             bins=50, save_path=None, shared_axes=True):
    """
    Plot distribution in side-by-side panels for multiple variants.
    Supports up to 4 variants: typically 1y, 3m, and Best TL config.
    
    Args:
        real_returns: Array of real log-returns
        synthetic_dict: Dict of {variant_name: synthetic_returns_array}
                       e.g., {'1y finetune', '3m finetune', 'Best Grid Search'}
        title: Plot title
        bins: Number of histogram bins
        save_path: Path to save figure
        shared_axes: If True, use same y-axis scale across all panels for better comparison
    """
    from scipy.stats import gaussian_kde
    
    sorted_names = sorted(synthetic_dict.keys())
    n_panels = len(sorted_names)
    
    if n_panels <= 2:
        fig, axes = plt.subplots(1, n_panels, figsize=(7*n_panels, 6))
    elif n_panels == 3:
        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        axes = axes.flatten()
    
    if n_panels == 1:
        axes = [axes]
    
    color_map = {
        '1y finetune': '#2E7D32',    # Dark green
        '3m finetune': '#E65100',    # Dark orange
    }
    
    # Any other variant (Best Grid Search, SF, etc.) gets crimson
    for name in sorted_names:
        if name not in color_map:
            color_map[name] = '#DC143C'  # Crimson
    
    # Calculate shared y-axis limit if requested
    max_y = 0
    if shared_axes:
        all_densities = []
        for syn_returns in synthetic_dict.values():
            x_range = np.linspace(min(real_returns.min(), syn_returns.min()), 
                                 max(real_returns.max(), syn_returns.max()), 200)
            real_kde = gaussian_kde(real_returns)
            syn_kde = gaussian_kde(syn_returns)
            all_densities.extend(real_kde(x_range))
            all_densities.extend(syn_kde(x_range))
        max_y = max(all_densities) * 1.1
    
    for ax, name in zip(axes, sorted_names):
        syn_returns = synthetic_dict[name]
        color = color_map.get(name, '#555555')
        
        # Plot real histogram and KDE
        ax.hist(real_returns, bins=bins, alpha=0.35, density=True, 
                label='Real (Holdout)', color='#1565C0', edgecolor='none')
        real_kde = gaussian_kde(real_returns)
        x_range = np.linspace(min(real_returns.min(), syn_returns.min()), 
                             max(real_returns.max(), syn_returns.max()), 200)
        ax.plot(x_range, real_kde(x_range), color='#1565C0', linewidth=3, 
                label='Real (Holdout) - KDE', linestyle='-')
        
        # Plot synthetic histogram and KDE
        ax.hist(syn_returns, bins=bins, alpha=0.3, density=True,
                label=name, color=color, edgecolor='none')
        syn_kde = gaussian_kde(syn_returns)
        ax.plot(x_range, syn_kde(x_range), color=color, linewidth=2.5, 
               label=f'{name} - KDE', linestyle='-', alpha=0.9)
        
        ax.set_xlabel('Log-return', fontsize=12, fontweight='bold')
        ax.set_ylabel('Density', fontsize=12, fontweight='bold')
        
        # Extract short name for title
        if 'Best' in name:
            short_name = 'Best TL'
        else:
            short_name = name.split()[0]
        ax.set_title(f'Real vs {short_name}', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9, framealpha=0.95, loc='best')
        ax.grid(True, alpha=0.3, linestyle='--')
        
        if shared_axes and max_y > 0:
            ax.set_ylim(0, max_y)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved multi-variant distribution plot to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_acf_multivariant_sidebyside(real_acf, synthetic_acf_dict, max_lag=50,
                                    title="Autocorrelation Function Comparison",
                                    save_path=None):
    """
    Plot ACF comparison in side-by-side panels for multiple variants.
    
    Args:
        real_acf: Real returns ACF
        synthetic_acf_dict: Dict of {variant_name: acf_array}
        max_lag: Maximum lag to plot
        title: Plot title
        save_path: Path to save figure
    """
    sorted_names = sorted(synthetic_acf_dict.keys())
    n_panels = len(sorted_names)
    
    if n_panels <= 2:
        fig, axes = plt.subplots(1, n_panels, figsize=(7*n_panels, 6))
    elif n_panels == 3:
        fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    else:
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        axes = axes.flatten()
    
    if n_panels == 1:
        axes = [axes]
    
    # Confidence bands (95%)
    conf_level = 1.96 / np.sqrt(len(real_acf))
    
    color_map = {'1y finetune': '#2E7D32', '3m finetune': '#E65100'}
    
    # Any other variant (Best Grid Search, SF, etc.) gets crimson
    for name in sorted_names:
        if name not in color_map:
            color_map[name] = '#DC143C'  # Crimson
    
    for ax, name in zip(axes, sorted_names):
        # Confidence bands
        ax.fill_between(range(max_lag+1), -conf_level, conf_level, 
                       color='gray', alpha=0.15)
        ax.axhline(0, linestyle='-', color='black', alpha=0.5, linewidth=1.2)
        
        # Plot real ACF (bold, always shown)
        ax.plot(range(max_lag+1), real_acf[:max_lag+1], 'o-', 
                label='Real', markersize=6, linewidth=2.5, color='#1565C0', alpha=0.95)
        
        # Plot synthetic ACF for this variant
        syn_acf = synthetic_acf_dict[name]
        color = color_map.get(name, '#555555')
        ax.plot(range(max_lag+1), syn_acf[:max_lag+1], 's-',
                label=name, markersize=5, linewidth=2.5, alpha=0.85, color=color)
        
        ax.set_xlabel('Lag (days)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Autocorrelation', fontsize=12, fontweight='bold')
        
        # Extract short name for title
        if 'Best' in name:
            short_name = 'Best TL'
        else:
            short_name = name.split()[0]
        ax.set_title(f'Real vs {short_name}', fontsize=13, fontweight='bold')
        ax.legend(fontsize=11, loc='best', framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_ylim([-0.4, 1.05])
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"✓ Saved multi-variant ACF plot to: {save_path}")
    else:
        plt.show()
    
    plt.close()
