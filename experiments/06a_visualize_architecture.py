"""
Generate accurate architecture diagrams from model inspection.

Creates clean layer-by-layer flow diagrams showing:
- Generator architecture (input → output progression) 
- Critic architecture (input → output progression)
- Layer types with color-coding
- Parameter counts for each layer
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


def visualize_architecture(network, title, output_path, figsize=(16, 28)):
    """Create a professional, beautiful network architecture diagram with larger boxes."""
    
    # Extract layer information
    layers_info = []
    total_params = network.count_params()
    
    for i, layer in enumerate(network.layers):
        layer_info = {
            'index': i,
            'name': layer.name,
            'type': layer.__class__.__name__,
            'params': layer.count_params(),
        }
        layers_info.append(layer_info)
    
    # Create figure with professional styling
    fig = plt.figure(figsize=figsize, facecolor='#F5F6FA')
    ax = fig.add_subplot(111, facecolor='#F5F6FA')
    
    # Modern, vibrant color scheme (accessible & beautiful)
    color_map = {
        'InputLayer': '#2563EB',       # Deep blue
        'Conv1D': '#DC2626',           # Deep red
        'Dense': '#059669',            # Deep green
        'Concatenate': '#7C3AED',      # Purple
        'Add': '#EA580C',              # Orange
        'Reshape': '#BE185D',          # Pink
        'Flatten': '#BE185D',          # Pink
        'Lambda': '#CA8A04',           # Amber
        'GaussianNoise': '#EA580C',    # Orange
        'LeakyReLU': '#16A34A',        # Light green
        'Dropout': '#E11D48',          # Rose
        'GlobalAveragePooling1D': '#0891B2',  # Cyan
        'BatchNormalization': '#64748B',      # Slate
    }
    
    # Enhanced text colors for better contrast (all white for dark backgrounds)
    text_color = 'white'
    
    # Title section
    ax.text(0.5, 0.98, title, ha='center', va='top', fontsize=20, fontweight='bold',
            transform=ax.transAxes, color='#0F172A')
    
    # Subtitle with network info
    info_text = f"Total Parameters: {total_params:,} | Total Layers: {len(layers_info)}"
    ax.text(0.5, 0.942, info_text, ha='center', va='top', fontsize=12, 
            transform=ax.transAxes, color='#475569', style='italic', fontweight='500')
    
    # Layer visualization
    n_layers = len(layers_info)
    y_spacing = 0.92 / n_layers
    
    # Draw each layer with enhanced styling
    for i, layer_info in enumerate(layers_info):
        y_pos = 0.92 - (i + 0.5) * y_spacing
        layer_type = layer_info['type']
        color = color_map.get(layer_type, '#6B7280')
        
        # Create enhanced box with shadow effect
        box_width = 0.8
        box_height = y_spacing * 0.8
        
        # Subtle shadow
        shadow = FancyBboxPatch((0.1 + 0.004, y_pos - box_height/2 - 0.004), 
                               box_width, box_height,
                               boxstyle="round,pad=0.02", 
                               edgecolor='none', facecolor='#000000', 
                               alpha=0.08, transform=ax.transAxes, zorder=1)
        ax.add_patch(shadow)
        
        # Main box with bold border
        box = FancyBboxPatch((0.1, y_pos - box_height/2), box_width, box_height,
                            boxstyle="round,pad=0.02", 
                            edgecolor=color, linewidth=3,
                            facecolor=color, transform=ax.transAxes, zorder=2)
        ax.add_patch(box)
        
        # Layer index on left side (centered vertically with top line)
        idx_x = 0.08
        ax.text(idx_x, y_pos + box_height/2 - 0.01, f"{i}", 
               ha='center', va='top', fontsize=11, fontweight='bold',
               transform=ax.transAxes, color=color, zorder=5,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                        edgecolor=color, linewidth=2))
        
        # Main content - layer name
        ax.text(0.5, y_pos + 0.008, layer_info['name'], 
               ha='center', va='center', fontsize=12, fontweight='bold',
               transform=ax.transAxes, color=text_color)
        
        # Layer type
        ax.text(0.5, y_pos - 0.015, layer_type, 
               ha='center', va='center', fontsize=10, style='italic',
               transform=ax.transAxes, color=text_color, alpha=0.95)
        
        # Parameter info - bottom of box
        params = layer_info['params']
        if params > 0:
            pct = 100 * params / total_params
            params_text = f"{params:,} params • {pct:.2f}%"
        else:
            params_text = "0 params"
        
        ax.text(0.5, y_pos - 0.032, params_text, 
               ha='center', va='center', fontsize=9,
               transform=ax.transAxes, color=text_color, alpha=0.9, fontweight='500')
        
        # Draw arrow to next layer
        if i < n_layers - 1:
            next_y_pos = 0.92 - (i + 1.5) * y_spacing
            arrow_height = next_y_pos - y_pos + box_height
            
            # Arrow with gradient-like appearance
            arrow = FancyArrowPatch((0.5, y_pos - box_height/2 - 0.01),
                                   (0.5, next_y_pos + box_height/2 + 0.01),
                                   arrowstyle='->', mutation_scale=30, linewidth=3,
                                   color='#94A3B8', alpha=0.7,
                                   transform=ax.transAxes, zorder=1,
                                   connectionstyle="arc3,rad=0")
            ax.add_patch(arrow)
    
    # Enhanced legend with better styling
    legend_elements = []
    unique_types = sorted(set(l['type'] for l in layers_info))
    
    for layer_type in unique_types:
        if layer_type in color_map:
            patch = mpatches.Patch(facecolor=color_map[layer_type], 
                                  edgecolor=color_map[layer_type],
                                  linewidth=2, label=layer_type, alpha=0.9)
            legend_elements.append(patch)
    
    if legend_elements:
        legend = ax.legend(handles=legend_elements, loc='lower center', 
                          ncol=min(6, len(legend_elements)), fontsize=11,
                          bbox_to_anchor=(0.5, -0.015), frameon=True, 
                          framealpha=0.95, edgecolor='#CBD5E1', 
                          fancybox=True, shadow=True)
        legend.get_frame().set_facecolor('#FFFFFF')
        legend.get_frame().set_linewidth(1.5)
    
    # Clean styling
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Save with high quality
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', 
               facecolor='#F5F6FA', edgecolor='none')
    print(f"✓ Saved: {output_path}")
    plt.close()


def main():
    """Generate architecture visualizations."""
    
    print("\n" + "="*80)
    print("GENERATING ARCHITECTURE DIAGRAMS")
    print("="*80 + "\n")
    
    # Setup paths
    source_artifact_dir = os.path.join('./runs/final_baseline')
    source_run_name = tl_cfg.TL_SOURCE_RUN_NAME
    output_dir = './plots/architecture_diagrams'
    
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(source_artifact_dir):
        print(f"ERROR: Source artifacts not found: {source_artifact_dir}")
        exit(1)
    
    # Load models
    print("Loading models...")
    rng = np.random.RandomState(42)
    simulator = WGANSimulator(rng=rng, artifact_dir='./tmp', run_name='inspect')
    
    source_gen_path = os.path.join(source_artifact_dir, source_run_name, f'{source_run_name}_generator.weights.h5')
    source_critic_path = os.path.join(source_artifact_dir, source_run_name, f'{source_run_name}_critic.weights.h5')
    
    simulator.g_net.load_weights(source_gen_path)
    simulator.c_net.load_weights(source_critic_path)
    
    print("✓ Models loaded\n")
    
    # Generate diagrams
    print("Generating generator architecture diagram...")
    visualize_architecture(
        simulator.g_net,
        "WGAN-GP Generator Architecture\n(Bottom: Input → Top: Output)",
        os.path.join(output_dir, 'generator_architecture_diagram.png'),
        figsize=(14, 20)
    )
    
    print("Generating critic architecture diagram...")
    visualize_architecture(
        simulator.c_net,
        "WGAN-GP Critic Architecture\n(Bottom: Input → Top: Output)",
        os.path.join(output_dir, 'critic_architecture_diagram.png'),
        figsize=(14, 18)
    )
    
    print("\n" + "="*80)
    print(f"✓ Architecture diagrams saved to: {output_dir}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
