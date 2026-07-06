"""
Shared I/O helpers for loading experiment artifacts.

Used by comparison and evaluation scripts to avoid copy-pasting
the same file-loading logic across multiple scripts.
"""

import os
import numpy as np


def load_results(results_dir, experiment_name):
    """Load saved evaluation metrics and synthetic returns for an experiment.

    Args:
        results_dir: Root results directory (e.g. tl_cfg.BASELINE_RESULTS_DIR).
        experiment_name: Sub-directory name for this run (e.g. tl_cfg.TL_FINETUNE_1Y_RUN_NAME).

    Returns:
        Tuple of (metrics dict, synthetic_returns ndarray).
    """
    experiment_dir = os.path.join(results_dir, experiment_name)

    metrics_file = os.path.join(experiment_dir, 'evaluation_metrics.npz')
    with np.load(metrics_file) as data:
        metrics = {k: v.item() if isinstance(v, np.ndarray) and v.ndim == 0 else v
                   for k, v in data.items()}

    returns_file = os.path.join(experiment_dir, 'synthetic_returns.npy')
    synthetic_returns = np.load(returns_file)

    return metrics, synthetic_returns


def load_training_losses(artifact_dir, run_name):
    """Load critic and generator training losses from a run directory.

    Args:
        artifact_dir: Directory containing the losses .npz file.
        run_name: Name of the training run (used to find the file).

    Returns:
        Tuple of (critic_losses, generator_losses); both None if file missing.
    """
    losses_file = os.path.join(artifact_dir, f'{run_name}_losses.npz')

    if os.path.exists(losses_file):
        data = np.load(losses_file)
        return data['critic_losses'], data['generator_losses']

    print(f"  ⚠ Losses file not found: {losses_file}")
    return None, None


def load_weight_changes(source_dir, source_name, finetuned_dir, finetuned_name, analyzer):
    """Compute per-layer generator weight changes between source and finetuned model.

    Args:
        source_dir: Directory containing the source model weights.
        source_name: Run name of the source model.
        finetuned_dir: Directory containing the finetuned model weights.
        finetuned_name: Run name of the finetuned model.
        analyzer: WeightChangeAnalyzer instance.

    Returns:
        Weight-changes dict, or None if weight files are missing.
    """
    source_path = os.path.join(source_dir, f'{source_name}_generator.weights.h5')
    finetuned_path = os.path.join(finetuned_dir, f'{finetuned_name}_generator.weights.h5')

    if not os.path.exists(source_path) or not os.path.exists(finetuned_path):
        print(f"  ⚠ Weight files not found for {finetuned_name}")
        return None

    try:
        return analyzer.compute_weight_changes_from_paths(source_path, finetuned_path)
    except Exception as e:
        print(f"  ⚠ Could not compute weight changes: {e}")
        return None
