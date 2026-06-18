"""
Visualize Layer Architecture and Freezing Strategy

Shows:
- Layer sizes, parameters, types
- Which layers can be frozen
- Effect of different freeze modes on trainable parameters
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import os
import numpy as np
from src.environments import WGANSimulator
from experiments.configs import tl_config as tl_cfg
from experiments.utils.tl_trainer import TLTrainer


def inspect_generator_architecture(source_artifact_dir, source_run_name):
    """Load pretrained model and inspect its architecture."""
    
    print("\n" + "="*80)
    print("GENERATOR ARCHITECTURE INSPECTION")
    print("="*80 + "\n")
    
    # Create simulator
    rng = np.random.RandomState(42)
    simulator = WGANSimulator(rng=rng, artifact_dir='./tmp', run_name='inspect')
    
    # Load pretrained weights (weights are in subdirectory)
    source_gen_path = os.path.join(source_artifact_dir, source_run_name, f'{source_run_name}_generator.weights.h5')
    print(f"Loading: {source_gen_path}\n")
    simulator.g_net.load_weights(source_gen_path)
    
    # Print full architecture
    print("="*80)
    print("FULL GENERATOR ARCHITECTURE")
    print("="*80)
    simulator.g_net.summary()
    
    # Detailed layer analysis
    print("\n" + "="*80)
    print("DETAILED LAYER ANALYSIS")
    print("="*80 + "\n")
    
    n_layers = len(simulator.g_net.layers)
    total_params = simulator.g_net.count_params()
    
    print(f"Total layers: {n_layers}")
    print(f"Total parameters: {total_params:,}\n")
    print(f"{'Idx':<4} {'Layer Name':<30} {'Layer Type':<20} {'Parameters':<12} {'Trainable':<10}")
    print("-"*80)
    
    for i, layer in enumerate(simulator.g_net.layers):
        layer_name = layer.name
        layer_type = layer.__class__.__name__
        params = layer.count_params()
        trainable = "Yes" if layer.trainable else "No"
        
        print(f"{i:<4} {layer_name:<30} {layer_type:<20} {params:<12,} {trainable:<10}")
    
    # Analyze freeze modes
    print("\n" + "="*80)
    print("FREEZE MODE ANALYSIS")
    print("="*80 + "\n")
    
    print("Testing unique freezing depths:")
    print("  'none': 0% frozen (full finetuning)")
    print("  6: ~25% frozen (very shallow freeze)")
    print("  13: ~50% frozen (moderate freeze)")
    print("  20: ~75% frozen (aggressive freeze)")
    print("  'all-but-last': ~99.9% frozen (ultra-conservative)\n")
    
    trainer = TLTrainer(seed=42)
    trainer.simulator = simulator
    
    freeze_modes = ['none', 6, 13, 20, 'all-but-last']
    
    for freeze_mode in freeze_modes:
        freeze_index = trainer._compute_freeze_index(freeze_mode, n_layers)
        
        # Count trainable params for this mode
        trainable_params = 0
        for i, layer in enumerate(simulator.g_net.layers):
            if i >= freeze_index:
                trainable_params += layer.count_params()
        
        frozen_params = total_params - trainable_params
        pct_trainable = 100 * trainable_params / total_params
        
        print(f"Freeze mode: '{freeze_mode}'")
        print(f"  Freeze index: {freeze_index}")
        print(f"  Frozen layers: 0-{freeze_index-1}" if freeze_index > 0 else f"  Frozen layers: None")
        print(f"  Trainable layers: {freeze_index}-{n_layers-1}" if freeze_index < n_layers else f"  Trainable layers: None")
        print(f"  Frozen parameters: {frozen_params:,} ({100-pct_trainable:.1f}%)")
        print(f"  Trainable parameters: {trainable_params:,} ({pct_trainable:.1f}%)")
        print()
    
    # Show which layers freeze at each mode
    print("\n" + "="*80)
    print("LAYER FREEZING STRATEGY")
    print("="*80 + "\n")
    
    print("Layer-by-layer breakdown (which layers are frozen/trainable):\n")
    print(f"{'Layer':<10} {'none':<8} {'6':<8} {'13':<8} {'20':<8} {'all-but':<8}")
    print("-"*80)
    
    for i, layer in enumerate(simulator.g_net.layers):
        layer_name = f"{i}: {layer.name[:25]}"
        
        states = {}
        for freeze_mode in ['none', 6, 13, 20, 'all-but-last']:
            freeze_index = trainer._compute_freeze_index(freeze_mode, n_layers)
            state = "T" if i >= freeze_index else "F"  # T=trainable, F=frozen
            states[freeze_mode] = state
        
        print(f"{layer_name:<10} {states['none']:<8} {states[6]:<8} {states[13]:<8} {states[20]:<8} {states['all-but-last']:<8}")
    
    print("\nLegend: T=Trainable, F=Frozen\n")


def inspect_critic_architecture(source_artifact_dir, source_run_name):
    """Load pretrained critic and inspect its architecture."""
    
    print("\n" + "="*80)
    print("CRITIC ARCHITECTURE INSPECTION")
    print("="*80 + "\n")
    
    # Create simulator
    rng = np.random.RandomState(42)
    simulator = WGANSimulator(rng=rng, artifact_dir='./tmp', run_name='inspect')
    
    # Load pretrained weights (weights are in subdirectory)
    source_critic_path = os.path.join(source_artifact_dir, source_run_name, f'{source_run_name}_critic.weights.h5')
    print(f"Loading: {source_critic_path}\n")
    simulator.c_net.load_weights(source_critic_path)
    
    # Print architecture
    print("="*80)
    print("FULL CRITIC ARCHITECTURE")
    print("="*80)
    simulator.c_net.summary()
    
    # Detailed layer analysis
    print("\n" + "="*80)
    print("DETAILED LAYER ANALYSIS")
    print("="*80 + "\n")
    
    n_layers = len(simulator.c_net.layers)
    total_params = simulator.c_net.count_params()
    
    print(f"Total layers: {n_layers}")
    print(f"Total parameters: {total_params:,}\n")
    print(f"{'Idx':<4} {'Layer Name':<30} {'Layer Type':<20} {'Parameters':<12}")
    print("-"*80)
    
    for i, layer in enumerate(simulator.c_net.layers):
        layer_name = layer.name
        layer_type = layer.__class__.__name__
        params = layer.count_params()
        
        print(f"{i:<4} {layer_name:<30} {layer_type:<20} {params:<12,}")


if __name__ == '__main__':
    
    # Setup paths
    source_artifact_dir = os.path.join('./runs/final_baseline')
    source_run_name = tl_cfg.TL_SOURCE_RUN_NAME
    
    if not os.path.exists(source_artifact_dir):
        print(f"ERROR: Source artifacts not found: {source_artifact_dir}")
        exit(1)
    
    # Inspect both networks
    inspect_generator_architecture(source_artifact_dir, source_run_name)
    inspect_critic_architecture(source_artifact_dir, source_run_name)
    
    print("\n✓ Architecture inspection complete\n")
