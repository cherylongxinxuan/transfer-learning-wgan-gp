"""
03: Architecture Inspection

Loads the pretrained source model and:
  1. Prints a detailed text summary of generator and critic architectures,
     including layer types, parameter counts, and freezing mode analysis.
  2. Generates visual architecture diagrams saved to plots/architecture_diagrams/.

Prerequisites:
- Run 01_pretrain_source.py first
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from src.environments import WGANSimulator
from experiments.configs import tl_config as tl_cfg
from experiments.utils.tl_trainer import TLTrainer


# ─────────────────────────────────────────────
# Text inspection (from 06_inspect_architecture.py)
# ─────────────────────────────────────────────

def inspect_generator(source_artifact_dir, source_run_name):
    print("\n" + "="*80)
    print("GENERATOR ARCHITECTURE INSPECTION")
    print("="*80 + "\n")

    rng = np.random.RandomState(42)
    simulator = WGANSimulator(rng=rng, artifact_dir='./tmp', run_name='inspect')

    source_gen_path = os.path.join(source_artifact_dir, source_run_name, f'{source_run_name}_generator.weights.h5')
    print(f"Loading: {source_gen_path}\n")
    simulator.g_net.load_weights(source_gen_path)

    print("="*80)
    print("FULL GENERATOR ARCHITECTURE")
    print("="*80)
    simulator.g_net.summary()

    n_layers = len(simulator.g_net.layers)
    total_params = simulator.g_net.count_params()

    print("\n" + "="*80)
    print("DETAILED LAYER ANALYSIS")
    print("="*80 + "\n")
    print(f"Total layers: {n_layers}")
    print(f"Total parameters: {total_params:,}\n")
    print(f"{'Idx':<4} {'Layer Name':<30} {'Layer Type':<20} {'Parameters':<12} {'Trainable':<10}")
    print("-"*80)

    for i, layer in enumerate(simulator.g_net.layers):
        print(f"{i:<4} {layer.name:<30} {layer.__class__.__name__:<20} "
              f"{layer.count_params():<12,} {'Yes' if layer.trainable else 'No':<10}")

    print("\n" + "="*80)
    print("FREEZE MODE ANALYSIS")
    print("="*80 + "\n")
    print("Unique freezing depths:")
    print("  'none':       0% frozen (full finetuning)")
    print("  6:            ~25% frozen")
    print("  13:           ~50% frozen")
    print("  20:           ~75% frozen")
    print("  'all-but-last': ~99.9% frozen\n")

    trainer = TLTrainer(seed=42)
    trainer.simulator = simulator

    freeze_modes = ['none', 6, 13, 20, 'all-but-last']
    for freeze_mode in freeze_modes:
        freeze_index = trainer._compute_freeze_index(freeze_mode, n_layers)
        trainable_params = sum(
            l.count_params() for i, l in enumerate(simulator.g_net.layers) if i >= freeze_index
        )
        frozen_params = total_params - trainable_params
        pct_trainable = 100 * trainable_params / total_params

        print(f"Freeze mode: '{freeze_mode}'")
        print(f"  Frozen layers: 0-{freeze_index-1}" if freeze_index > 0 else "  Frozen layers: None")
        print(f"  Trainable layers: {freeze_index}-{n_layers-1}" if freeze_index < n_layers else "  Trainable layers: None")
        print(f"  Frozen:    {frozen_params:,} ({100-pct_trainable:.1f}%)")
        print(f"  Trainable: {trainable_params:,} ({pct_trainable:.1f}%)\n")

    print("="*80)
    print("LAYER FREEZING STRATEGY TABLE")
    print("="*80 + "\n")
    print(f"{'Layer':<35} {'none':<8} {'6':<8} {'13':<8} {'20':<8} {'all-but':<8}")
    print("-"*75)

    for i, layer in enumerate(simulator.g_net.layers):
        states = {}
        for fm in ['none', 6, 13, 20, 'all-but-last']:
            fi = trainer._compute_freeze_index(fm, n_layers)
            states[fm] = 'T' if i >= fi else 'F'
        layer_label = f"{i}: {layer.name[:28]}"
        print(f"{layer_label:<35} {states['none']:<8} {states[6]:<8} {states[13]:<8} {states[20]:<8} {states['all-but-last']:<8}")

    print("\nLegend: T=Trainable, F=Frozen\n")

    return simulator


def inspect_critic(source_artifact_dir, source_run_name):
    print("\n" + "="*80)
    print("CRITIC ARCHITECTURE INSPECTION")
    print("="*80 + "\n")

    rng = np.random.RandomState(42)
    simulator = WGANSimulator(rng=rng, artifact_dir='./tmp', run_name='inspect')

    source_critic_path = os.path.join(source_artifact_dir, source_run_name, f'{source_run_name}_critic.weights.h5')
    print(f"Loading: {source_critic_path}\n")
    simulator.c_net.load_weights(source_critic_path)

    print("="*80)
    print("FULL CRITIC ARCHITECTURE")
    print("="*80)
    simulator.c_net.summary()

    n_layers = len(simulator.c_net.layers)
    total_params = simulator.c_net.count_params()

    print("\n" + "="*80)
    print("DETAILED LAYER ANALYSIS")
    print("="*80 + "\n")
    print(f"Total layers: {n_layers}")
    print(f"Total parameters: {total_params:,}\n")
    print(f"{'Idx':<4} {'Layer Name':<30} {'Layer Type':<20} {'Parameters':<12}")
    print("-"*70)

    for i, layer in enumerate(simulator.c_net.layers):
        print(f"{i:<4} {layer.name:<30} {layer.__class__.__name__:<20} {layer.count_params():<12,}")

    return simulator


# ─────────────────────────────────────────────
# Visual diagrams (from 06a_visualize_architecture.py)
# ─────────────────────────────────────────────

COLOR_MAP = {
    'InputLayer':               '#2563EB',
    'Conv1D':                   '#DC2626',
    'Dense':                    '#059669',
    'Concatenate':              '#7C3AED',
    'Add':                      '#EA580C',
    'Reshape':                  '#BE185D',
    'Flatten':                  '#BE185D',
    'Lambda':                   '#CA8A04',
    'GaussianNoise':            '#EA580C',
    'LeakyReLU':                '#16A34A',
    'Dropout':                  '#E11D48',
    'GlobalAveragePooling1D':   '#0891B2',
    'BatchNormalization':       '#64748B',
}


def visualize_architecture(network, title, output_path, figsize=(16, 28)):
    layers_info = [
        {'index': i, 'name': l.name, 'type': l.__class__.__name__, 'params': l.count_params()}
        for i, l in enumerate(network.layers)
    ]
    total_params = network.count_params()

    fig = plt.figure(figsize=figsize, facecolor='#F5F6FA')
    ax = fig.add_subplot(111, facecolor='#F5F6FA')

    ax.text(0.5, 0.98, title, ha='center', va='top', fontsize=20, fontweight='bold',
            transform=ax.transAxes, color='#0F172A')
    ax.text(0.5, 0.942, f"Total Parameters: {total_params:,} | Total Layers: {len(layers_info)}",
            ha='center', va='top', fontsize=12, transform=ax.transAxes,
            color='#475569', style='italic', fontweight='500')

    n_layers = len(layers_info)
    y_spacing = 0.92 / n_layers

    for i, layer_info in enumerate(layers_info):
        y_pos = 0.92 - (i + 0.5) * y_spacing
        color = COLOR_MAP.get(layer_info['type'], '#6B7280')
        box_width = 0.8
        box_height = y_spacing * 0.8

        ax.add_patch(FancyBboxPatch(
            (0.1 + 0.004, y_pos - box_height/2 - 0.004), box_width, box_height,
            boxstyle="round,pad=0.02", edgecolor='none', facecolor='#000000',
            alpha=0.08, transform=ax.transAxes, zorder=1))

        ax.add_patch(FancyBboxPatch(
            (0.1, y_pos - box_height/2), box_width, box_height,
            boxstyle="round,pad=0.02", edgecolor=color, linewidth=3,
            facecolor=color, transform=ax.transAxes, zorder=2))

        ax.text(0.08, y_pos + box_height/2 - 0.01, f"{i}",
                ha='center', va='top', fontsize=11, fontweight='bold',
                transform=ax.transAxes, color=color, zorder=5,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=color, linewidth=2))

        ax.text(0.5, y_pos + 0.008, layer_info['name'],
                ha='center', va='center', fontsize=12, fontweight='bold',
                transform=ax.transAxes, color='white')
        ax.text(0.5, y_pos - 0.015, layer_info['type'],
                ha='center', va='center', fontsize=10, style='italic',
                transform=ax.transAxes, color='white', alpha=0.95)

        params = layer_info['params']
        params_text = f"{params:,} params • {100*params/total_params:.2f}%" if params > 0 else "0 params"
        ax.text(0.5, y_pos - 0.032, params_text,
                ha='center', va='center', fontsize=9,
                transform=ax.transAxes, color='white', alpha=0.9, fontweight='500')

        if i < n_layers - 1:
            next_y = 0.92 - (i + 1.5) * y_spacing
            ax.add_patch(FancyArrowPatch(
                (0.5, y_pos - box_height/2 - 0.01),
                (0.5, next_y + box_height/2 + 0.01),
                arrowstyle='->', mutation_scale=30, linewidth=3,
                color='#94A3B8', alpha=0.7,
                transform=ax.transAxes, zorder=1,
                connectionstyle="arc3,rad=0"))

    unique_types = sorted(set(l['type'] for l in layers_info))
    legend_elements = [
        mpatches.Patch(facecolor=COLOR_MAP[t], edgecolor=COLOR_MAP[t], linewidth=2, label=t, alpha=0.9)
        for t in unique_types if t in COLOR_MAP
    ]
    if legend_elements:
        legend = ax.legend(handles=legend_elements, loc='lower center',
                           ncol=min(6, len(legend_elements)), fontsize=11,
                           bbox_to_anchor=(0.5, -0.015), frameon=True,
                           framealpha=0.95, edgecolor='#CBD5E1', fancybox=True, shadow=True)
        legend.get_frame().set_facecolor('#FFFFFF')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#F5F6FA', edgecolor='none')
    print(f"✓ Saved diagram: {output_path}")
    plt.close()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    print("\n" + "="*80)
    print("ARCHITECTURE INSPECTION")
    print("="*80)

    source_artifact_dir = tl_cfg.BASELINE_RUNS_DIR
    source_run_name = tl_cfg.TL_SOURCE_RUN_NAME

    if not os.path.exists(source_artifact_dir):
        raise FileNotFoundError(
            f"Source artifacts not found: {source_artifact_dir}\n"
            "Please run 01_pretrain_source.py first."
        )

    # Text inspection
    inspect_generator(source_artifact_dir, source_run_name)
    inspect_critic(source_artifact_dir, source_run_name)

    # Visual diagrams
    print("\n" + "="*80)
    print("GENERATING ARCHITECTURE DIAGRAMS")
    print("="*80 + "\n")

    output_dir = './plots/architecture_diagrams'
    os.makedirs(output_dir, exist_ok=True)

    rng = np.random.RandomState(42)
    sim = WGANSimulator(rng=rng, artifact_dir='./tmp', run_name='inspect')

    gen_path = os.path.join(source_artifact_dir, source_run_name, f'{source_run_name}_generator.weights.h5')
    critic_path = os.path.join(source_artifact_dir, source_run_name, f'{source_run_name}_critic.weights.h5')

    sim.g_net.load_weights(gen_path)
    sim.c_net.load_weights(critic_path)

    visualize_architecture(
        sim.g_net,
        "WGAN-GP Generator Architecture\n(Top: Input → Bottom: Output)",
        os.path.join(output_dir, 'generator_architecture_diagram.png'),
        figsize=(14, 20)
    )

    visualize_architecture(
        sim.c_net,
        "WGAN-GP Critic Architecture\n(Top: Input → Bottom: Output)",
        os.path.join(output_dir, 'critic_architecture_diagram.png'),
        figsize=(14, 18)
    )

    print("\n" + "="*80)
    print(f"✓ Architecture inspection complete")
    print(f"  Diagrams saved to: {output_dir}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
