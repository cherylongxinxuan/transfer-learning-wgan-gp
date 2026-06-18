"""
13: Consolidated Weight Adaptation Magnitude

Generates a single consolidated bar chart comparing weight adaptation magnitude
for all four variants:
- 1y Finetune (Green)
- 3m Finetune (Orange)
- Best Shallow Freeze (Crimson)
- Best ADA Noise (Purple)

This shows the average L2 norm of weight changes during adaptation.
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
import matplotlib.pyplot as plt
import json

from experiments.utils.evaluation import WeightChangeAnalyzer


def load_weight_changes(source_dir, source_name, finetuned_dir, finetuned_name, analyzer):
    """Load and compute weight changes between source and finetuned models."""
    source_gen_path = os.path.join(source_dir, f'{source_name}_generator.weights.h5')
    finetuned_gen_path = os.path.join(finetuned_dir, f'{finetuned_name}_generator.weights.h5')
    
    if not os.path.exists(source_gen_path):
        print(f"    ⚠ Source weights not found: {source_gen_path}")
        return None
    if not os.path.exists(finetuned_gen_path):
        print(f"    ⚠ Finetuned weights not found: {finetuned_gen_path}")
        return None
    
    return analyzer.compute_weight_changes_from_paths(source_gen_path, finetuned_gen_path)


def load_best_configs():
    """Load best configurations."""
    import json
    
    configs = {}
    
    # Best SF config
    sf_config_path = './results/final_shallow_freeze/grid_search_evaluation/best_configuration.json'
    if os.path.exists(sf_config_path):
        with open(sf_config_path, 'r') as f:
            sf_config = json.load(f)
        configs['sf'] = {
            'model_name': sf_config.get('model', 'Best SF'),
            'fm': 13,  # Extract from model name or use default
        }
    
    # Best ADA config
    ada_config_path = './results/final_shallow_freeze/ada_noise_sweep_evaluation/best_ada_noise_configuration.json'
    if os.path.exists(ada_config_path):
        with open(ada_config_path, 'r') as f:
            ada_config = json.load(f)
        configs['ada'] = {
            'model_name': ada_config.get('model', 'Best ADA'),
            'ada_p': ada_config.get('ada_p'),
            'ada_noise': ada_config.get('ada_noise'),
        }
    
    return configs


def plot_weight_adaptation_consolidated(output_dir):
    """Generate consolidated weight adaptation magnitude plot."""
    
    print(f"\n{'='*80}")
    print("GENERATING CONSOLIDATED WEIGHT ADAPTATION MAGNITUDE PLOT")
    print(f"{'='*80}\n")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load configurations
    configs = load_best_configs()
    sf_model_name = configs['sf']['model_name']
    sf_fm = configs['sf']['fm']
    
    ada_model_name = configs['ada']['model_name']
    ada_p = configs['ada']['ada_p']
    ada_noise = configs['ada']['ada_noise']
    
    # === LOAD WEIGHT ADAPTATION DATA ===
    print("Loading weight adaptation data for all variants...")
    
    analyzer = WeightChangeAnalyzer()
    source_artifact_dir = os.path.join('./runs/final_baseline', tl_cfg.TL_SOURCE_RUN_NAME)
    
    # 1y finetune
    print(f"  Loading 1y finetune...")
    weight_changes_1y = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join('./runs/final_baseline', 'final_finetune_META_1y'),
        'final_finetune_META_1y',
        analyzer
    )
    weights_1y = analyzer.summarize_adaptation(weight_changes_1y)['avg_l2_change'] if weight_changes_1y else 0
    
    # 3m finetune
    print(f"  Loading 3m finetune...")
    weight_changes_3m = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join('./runs/final_baseline', 'final_finetune_META_3m'),
        'final_finetune_META_3m',
        analyzer
    )
    weights_3m = analyzer.summarize_adaptation(weight_changes_3m)['avg_l2_change'] if weight_changes_3m else 0
    
    # Best SF
    print(f"  Loading {sf_model_name}...")
    sf_run_name = f'sf_freeze_{sf_fm}_lr_1e-05'
    weight_changes_sf = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join('runs/final_shallow_freeze', sf_run_name),
        sf_run_name,
        analyzer
    )
    weights_sf = analyzer.summarize_adaptation(weight_changes_sf)['avg_l2_change'] if weight_changes_sf else 0
    
    # Best ADA
    print(f"  Loading {ada_model_name}...")
    ada_run_name = f'ada_p{ada_p}_noise{ada_noise}'
    weight_changes_ada = load_weight_changes(
        source_artifact_dir, tl_cfg.TL_SOURCE_RUN_NAME,
        os.path.join('runs/final_shallow_freeze_ada_noise', ada_run_name),
        ada_run_name,
        analyzer
    )
    weights_ada = analyzer.summarize_adaptation(weight_changes_ada)['avg_l2_change'] if weight_changes_ada else 0
    print()
    
    # === CREATE CONSOLIDATED BAR PLOT ===
    print("Creating consolidated weight adaptation magnitude plot...")
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Data
    variants = ['1y Finetune', '3m Finetune', sf_model_name, ada_model_name]
    weights = [weights_1y, weights_3m, weights_sf, weights_ada]
    colors = ['#2E7D32', '#E65100', '#DC143C', '#7B68EE']  # Green, Orange, Crimson, Purple
    
    # Create bars
    x_pos = np.arange(len(variants))
    bars = ax.bar(x_pos, weights, color=colors, alpha=0.85, edgecolor='black', linewidth=1.5)
    
    # Add value labels on top of bars
    for i, (bar, weight) in enumerate(zip(bars, weights)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{weight:.4f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Styling
    ax.set_xlabel('Method', fontsize=13, fontweight='bold')
    ax.set_ylabel('Avg L2 Weight Change', fontsize=13, fontweight='bold')
    ax.set_title('Weight Adaptation Magnitude (Consolidated)', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(variants, fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_axisbelow(True)
    
    # Add legend with colors
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2E7D32', edgecolor='black', label='1y Finetune'),
        Patch(facecolor='#E65100', edgecolor='black', label='3m Finetune'),
        Patch(facecolor='#DC143C', edgecolor='black', label=sf_model_name),
        Patch(facecolor='#7B68EE', edgecolor='black', label=ada_model_name),
    ]
    ax.legend(handles=legend_elements, fontsize=11, loc='upper left', framealpha=0.95)
    
    plt.tight_layout()
    
    # Save
    plot_path = os.path.join(output_dir, 'weight_adaptation_magnitude_consolidated.png')
    plt.savefig(plot_path, bbox_inches='tight', dpi=150)
    print(f"✓ Saved: {plot_path}\n")
    
    plt.close()
    
    # === PRINT SUMMARY ===
    print(f"{'='*80}")
    print("WEIGHT ADAPTATION MAGNITUDE SUMMARY")
    print(f"{'='*80}\n")
    
    print("Average L2 Weight Change (Adaptation Magnitude):")
    for variant, weight in zip(variants, weights):
        print(f"  {variant:30s}: {weight:.6f}")
    
    best_idx = np.argmin(weights)
    worst_idx = np.argmax(weights)
    print(f"\n✓ Least adapted (most transfer):   {variants[best_idx]} ({weights[best_idx]:.6f})")
    print(f"✓ Most adapted (most fine-tuning): {variants[worst_idx]} ({weights[worst_idx]:.6f})")
    print()
    
    return weights, variants


def main():
    """Generate consolidated weight adaptation plot."""
    
    print(f"\n{'='*80}")
    print("CONSOLIDATED WEIGHT ADAPTATION MAGNITUDE PLOT")
    print(f"{'='*80}\n")
    
    output_dir = os.path.join(tl_cfg.TL_PLOTS_DIR, 'consolidated_weight_adaptation')
    plot_weight_adaptation_consolidated(output_dir)
    
    print("="*80)
    print("WEIGHT ADAPTATION PLOT COMPLETE")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
