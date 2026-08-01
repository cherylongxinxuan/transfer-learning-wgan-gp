"""
Transfer Learning Trainer for WGAN-GP

Manages the complete TL workflow:
1. Source pretraining
2. Target finetuning (loading pretrained weights)
3. Generation and evaluation
"""

import sys
import gc
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
import random
import tensorflow as tf
import pandas as pd
import joblib
import os
from src.environments import WGANSimulator
import config as cfg


class TLTrainer:
    """Manages transfer learning workflow for WGAN-GP simulator."""
    
    def __init__(self, seed=42):
        """Initialize trainer with random seed for reproducibility."""
        # Process-level seeding
        try:
            import os
            os.environ.setdefault('PYTHONHASHSEED', str(seed))
        except Exception:
            pass

        random.seed(seed)
        np.random.seed(seed)
        try:
            tf.random.set_seed(seed)
        except Exception:
            pass

        # Prefer single-threaded execution for more deterministic behaviour
        try:
            tf.config.threading.set_inter_op_parallelism_threads(1)
            tf.config.threading.set_intra_op_parallelism_threads(1)
        except Exception:
            pass

        # Numpy Generator for components that use it
        self.rng = np.random.default_rng(seed)
        self.simulator = None
        
    def pretrain_source(self, source_data, artifact_dir, run_name, n_iterations=15000):
        """
        Pretrain WGAN on source domain data.
        
        Args:
            source_data: Price data for source domain (e.g., AAPL)
            artifact_dir: Directory to save artifacts
            run_name: Name for this pretraining run
            n_iterations: Number of training iterations
            
        Returns:
            Path to saved artifacts directory
        """
        print(f"\n{'='*60}")
        print(f"SOURCE PRETRAINING: {run_name}")
        print(f"{'='*60}")
        print(f"Data points: {len(source_data)}")
        print(f"Iterations: {n_iterations}")
        print(f"Artifact dir: {artifact_dir}")
        print(f"\nActive Config:")
        print(f"  WGAN_WINDOW_SIZE: {cfg.WGAN_WINDOW_SIZE}")
        print(f"  HORIZON: {cfg.HORIZON}")
        print(f"  WGAN_BATCH_SIZE: {cfg.WGAN_BATCH_SIZE}")
        print(f"  WGAN_N_ITERATIONS: {n_iterations}")
        print(f"  WGAN_GENERATOR_LR: {cfg.WGAN_GENERATOR_LR}")
        print(f"  WGAN_CRITIC_LR: {cfg.WGAN_CRITIC_LR}\n")
        
        # Create simulator with artifact saving enabled
        self.simulator = WGANSimulator(
            rng=self.rng,
            artifact_dir=artifact_dir,
            run_name=run_name
        )
        
        # Temporarily override iteration count for pretraining
        original_iters = cfg.WGAN_N_ITERATIONS
        cfg.WGAN_N_ITERATIONS = n_iterations
        
        # Train and save artifacts
        self.simulator.train(source_data)
        
        # Restore original config
        cfg.WGAN_N_ITERATIONS = original_iters
        
        print(f"\n✓ Source pretraining complete!")
        print(f"  Artifacts saved to: {artifact_dir}\n")

        return artifact_dir

    def pretrain_source_basket(self, source_data_list, artifact_dir, run_name, n_iterations=15000):
        """
        Pretrain WGAN on a POOLED BASKET of source domain data (Expansion 3:
        multi-stock pretrained source). Mirrors pretrain_source() exactly,
        except training on multiple tickers' pooled sliding windows
        (WGANSimulator.train_multi_source()) instead of one series.

        Args:
            source_data_list: List of price data arrays, one per basket ticker
            artifact_dir: Directory to save artifacts
            run_name: Name for this pretraining run
            n_iterations: Number of training iterations

        Returns:
            Path to saved artifacts directory
        """
        print(f"\n{'='*60}")
        print(f"BASKET SOURCE PRETRAINING: {run_name}")
        print(f"{'='*60}")
        print(f"Basket size: {len(source_data_list)} tickers")
        print(f"Data points per ticker: {[len(d) for d in source_data_list]}")
        print(f"Iterations: {n_iterations}")
        print(f"Artifact dir: {artifact_dir}")
        print(f"\nActive Config:")
        print(f"  WGAN_WINDOW_SIZE: {cfg.WGAN_WINDOW_SIZE}")
        print(f"  HORIZON: {cfg.HORIZON}")
        print(f"  WGAN_BATCH_SIZE: {cfg.WGAN_BATCH_SIZE}")
        print(f"  WGAN_N_ITERATIONS: {n_iterations}")
        print(f"  WGAN_GENERATOR_LR: {cfg.WGAN_GENERATOR_LR}")
        print(f"  WGAN_CRITIC_LR: {cfg.WGAN_CRITIC_LR}\n")

        self.simulator = WGANSimulator(
            rng=self.rng,
            artifact_dir=artifact_dir,
            run_name=run_name
        )

        original_iters = cfg.WGAN_N_ITERATIONS
        cfg.WGAN_N_ITERATIONS = n_iterations

        self.simulator.train_multi_source(source_data_list)

        cfg.WGAN_N_ITERATIONS = original_iters

        print(f"\n✓ Basket source pretraining complete!")
        print(f"  Artifacts saved to: {artifact_dir}\n")

        return artifact_dir

    def finetune_target(self, source_artifact_dir, source_run_name,
                       target_data, artifact_dir, run_name, n_iterations=7500,
                       anchor_g_weights=None, l2sp_lambda=0.0):
        """
        Finetune pretrained WGAN on target domain data.

        Args:
            source_artifact_dir: Directory containing source pretrained artifacts
            source_run_name: Name of source pretraining run
            target_data: Price data for target domain (e.g., META)
            artifact_dir: Directory to save finetuned artifacts
            run_name: Name for this finetuning run
            n_iterations: Number of finetuning iterations
            anchor_g_weights: Optional list of generator weight snapshots to anchor toward
                (L2-SP penalty); None disables it
            l2sp_lambda: L2-SP penalty strength (only used if anchor_g_weights is set)

        Returns:
            Path to saved artifacts directory
        """
        print(f"\n{'='*60}")
        print(f"TARGET FINETUNING: {run_name}")
        print(f"{'='*60}")
        print(f"Loading source: {source_run_name}")
        print(f"Data points: {len(target_data)}")
        print(f"Iterations: {n_iterations}")
        print(f"Artifact dir: {artifact_dir}")
        print(f"\nActive Config:")
        print(f"  WGAN_WINDOW_SIZE: {cfg.WGAN_WINDOW_SIZE}")
        print(f"  HORIZON: {cfg.HORIZON}")
        print(f"  WGAN_BATCH_SIZE: {cfg.WGAN_BATCH_SIZE}")
        print(f"  WGAN_N_ITERATIONS: {n_iterations}")
        print(f"  WGAN_GENERATOR_LR: {cfg.WGAN_GENERATOR_LR}")
        print(f"  WGAN_CRITIC_LR: {cfg.WGAN_CRITIC_LR}\n")
        
        # Create new simulator with artifact saving
        self.simulator = WGANSimulator(
            rng=self.rng,
            artifact_dir=artifact_dir,
            run_name=run_name,
            anchor_g_weights=anchor_g_weights,
            l2sp_lambda=l2sp_lambda,
        )

        # Load pretrained source weights
        source_gen_path = os.path.join(source_artifact_dir, f'{source_run_name}_generator.weights.h5')
        source_critic_path = os.path.join(source_artifact_dir, f'{source_run_name}_critic.weights.h5')
        
        print(f"Loading pretrained weights...")
        print(f"  Generator: {source_gen_path}")
        print(f"  Critic: {source_critic_path}")
        
        self.simulator.g_net.load_weights(source_gen_path)
        self.simulator.c_net.load_weights(source_critic_path)
        
        print(f"✓ Weights loaded successfully!\n")
        
        # Temporarily override iteration count for finetuning
        original_iters = cfg.WGAN_N_ITERATIONS
        cfg.WGAN_N_ITERATIONS = n_iterations
        
        # Finetune and save artifacts
        print(f"Starting finetuning...")
        self.simulator.train(target_data)
        
        # Restore original config
        cfg.WGAN_N_ITERATIONS = original_iters
        
        print(f"\n✓ Target finetuning complete!")
        print(f"  Artifacts saved to: {artifact_dir}\n")
        
        return artifact_dir
    
    def finetune_target_shallow_freeze(self, source_artifact_dir, source_run_name,
                                      target_data_path, artifact_dir, run_name,
                                      freeze_mode='all-but-last', learning_rate=1e-5,
                                      n_iterations=700, batch_size=None, critic_iters=None,
                                      critic_lr=None, use_ada=False, ada_p=0.0, ada_noise=0.0,
                                      anchor_g_weights=None, l2sp_lambda=0.0):
        """
        Finetune with selective layer freezing (shallow freeze strategy).

        Args:
            source_artifact_dir: Directory containing source pretrained artifacts
            source_run_name: Name of source pretraining run
            target_data_path: Path to target training data CSV
            artifact_dir: Directory to save finetuned artifacts
            run_name: Name for this finetuning run
            freeze_mode: Which layers to freeze ('none', 'all-but-last', 'all-but-2', or int)
            learning_rate: Custom learning rate for finetuning
            n_iterations: Number of finetuning iterations
            batch_size: Custom batch size (None = use config default)
            critic_iters: Custom critic iterations per generator update (None = use config default)
            critic_lr: Custom critic learning rate override
            use_ada: Enable Adversarial Data Augmentation (Gaussian noise during training)
            ada_p: Probability of applying noise to each sample (0.0 to 1.0)
            ada_noise: Standard deviation of Gaussian noise to add
            anchor_g_weights: Optional list of generator weight snapshots to anchor toward
                (L2-SP penalty); None disables it
            l2sp_lambda: L2-SP penalty strength (only used if anchor_g_weights is set)
        """
        print(f"\n{'='*60}")
        print(f"SHALLOW FREEZE FINETUNING: {run_name}")
        print(f"{'='*60}")
        print(f"Loading source: {source_run_name}")
        print(f"Freeze mode: {freeze_mode}")
        print(f"Learning rate: {learning_rate:.0e}")
        if use_ada:
            print(f"ADA: enabled (p={ada_p}, noise={ada_noise:.4f})")
        print()
        
        # Load target data
        target_prices = self.load_price_data(target_data_path)
        print(f"Target data points: {len(target_prices)}")
        
        # Create simulator with artifact saving and ADA configuration
        self.simulator = WGANSimulator(
            rng=self.rng,
            artifact_dir=artifact_dir,
            run_name=run_name,
            critic_lr=critic_lr,
            use_ada=use_ada,
            ada_p=ada_p,
            ada_noise=ada_noise,
            anchor_g_weights=anchor_g_weights,
            l2sp_lambda=l2sp_lambda,
        )

        # Load pretrained source weights (NO REINITIALIZATION)
        source_gen_path = os.path.join(source_artifact_dir, f'{source_run_name}_generator.weights.h5')
        source_critic_path = os.path.join(source_artifact_dir, f'{source_run_name}_critic.weights.h5')
        
        print(f"Loading source weights...")
        print(f"  Generator: {source_gen_path}")
        print(f"  Critic: {source_critic_path}")
        
        self.simulator.g_net.load_weights(source_gen_path)
        self.simulator.c_net.load_weights(source_critic_path)
        print(f"✓ Weights loaded (NO REINITIALIZATION)")
        
        # === FREEZE LAYERS ===
        n_gen_layers = len(self.simulator.g_net.layers)
        freeze_index = self._compute_freeze_index(freeze_mode, n_gen_layers)
        
        print(f"\nFreezing generator layers 0-{freeze_index-1} (keeping {n_gen_layers - freeze_index} trainable)")
        for i, layer in enumerate(self.simulator.g_net.layers):
            layer.trainable = (i >= freeze_index)
        
        print(f"Trainable generator parameters: {self.simulator.g_net.count_params()}")
        
        # === CUSTOM HYPERPARAMETERS ===
        # Override global config temporarily
        original_gen_lr = cfg.WGAN_GENERATOR_LR
        original_critic_lr = cfg.WGAN_CRITIC_LR
        cfg.WGAN_GENERATOR_LR = learning_rate
        # Allow overriding critic LR separately (useful for weaker-critic sweeps)
        if critic_lr is not None:
            cfg.WGAN_CRITIC_LR = critic_lr
        else:
            cfg.WGAN_CRITIC_LR = learning_rate
        
        original_iters = cfg.WGAN_N_ITERATIONS
        cfg.WGAN_N_ITERATIONS = n_iterations
        
        original_batch_size = cfg.WGAN_BATCH_SIZE
        original_critic_iters = cfg.WGAN_CRITIC_ITERS
        
        if batch_size is not None:
            cfg.WGAN_BATCH_SIZE = batch_size
        
        if critic_iters is not None:
            cfg.WGAN_CRITIC_ITERS = critic_iters
        
        print(f"Training config:")
        print(f"  Learning rate: {learning_rate:.0e}")
        print(f"  Iterations: {n_iterations}")
        print(f"  Batch size: {cfg.WGAN_BATCH_SIZE}")
        print(f"  Critic iters: {cfg.WGAN_CRITIC_ITERS}")
        
        # Train (with frozen layers)
        print(f"\nStarting shallow-freeze finetuning...")
        self.simulator.train(target_prices)
        
        # Restore original config
        cfg.WGAN_GENERATOR_LR = original_gen_lr
        cfg.WGAN_CRITIC_LR = original_critic_lr
        cfg.WGAN_N_ITERATIONS = original_iters
        cfg.WGAN_BATCH_SIZE = original_batch_size
        cfg.WGAN_CRITIC_ITERS = original_critic_iters
        
        print(f"\n✓ Shallow-freeze finetuning complete!")
        print(f"  Artifacts saved to: {artifact_dir}\n")
        
        return artifact_dir
    
    def _compute_freeze_index(self, freeze_mode, n_layers):
        """
        Compute which layer index to freeze up to.

        Args:
            freeze_mode: 'none', 'all-but-last', 'all-but-2', or int
            n_layers: Total number of layers

        Returns:
            Layer index - freeze layers 0 to (index-1), keep index and beyond trainable
        """
        if freeze_mode == 'none':
            return 0  # Freeze nothing
        elif freeze_mode == 'all-but-last':
            return max(0, n_layers - 1)  # Freeze all but last
        elif freeze_mode == 'all-but-2':
            return max(0, n_layers - 2)  # Freeze all but last 2
        elif isinstance(freeze_mode, int):
            return max(0, freeze_mode)
        else:
            raise ValueError(f"Unknown freeze mode: {freeze_mode}")

    def finetune_target_progressive_unfreezing(self, source_artifact_dir, source_run_name,
                                              target_data_path, artifact_dir, run_name,
                                              n_unfreeze_steps=3, learning_rate=1e-5,
                                              n_iterations=700, batch_size=None, critic_iters=None,
                                              critic_lr=None, use_ada=False, ada_p=0.0, ada_noise=0.0,
                                              anchor_g_weights=None, l2sp_lambda=0.0):
        """
        Finetune with progressive unfreezing strategy.

        Divides training into (n_unfreeze_steps + 1) phases:
          Phase 0: All layers frozen
          Phase k: Unfreeze top k layers
          ...
          Phase n: Unfreeze top n layers (mostly unfrozen)
        """
        print(f"\n{'='*60}")
        print(f"PROGRESSIVE UNFREEZING FINETUNING: {run_name}")
        print(f"{'='*60}")
        print(f"Loading source: {source_run_name}")
        print(f"Number of unfreezing steps: {n_unfreeze_steps}")
        print(f"Learning rate: {learning_rate:.0e}")
        if use_ada:
            print(f"ADA: enabled (p={ada_p}, noise={ada_noise:.4f})")
        print()

        target_prices = self.load_price_data(target_data_path)
        print(f"Target data points: {len(target_prices)}")

        iterations_per_phase = n_iterations // (n_unfreeze_steps + 1)
        remaining_iterations = n_iterations % (n_unfreeze_steps + 1)

        print(f"Total iterations: {n_iterations}")
        print(f"Iterations per phase: {iterations_per_phase}")
        print(f"Progressive unfreezing phases: {n_unfreeze_steps + 1}\n")

        original_gen_lr    = cfg.WGAN_GENERATOR_LR
        original_critic_lr = cfg.WGAN_CRITIC_LR
        original_iters     = cfg.WGAN_N_ITERATIONS
        original_batch     = cfg.WGAN_BATCH_SIZE
        original_c_iters   = cfg.WGAN_CRITIC_ITERS

        cfg.WGAN_GENERATOR_LR = learning_rate
        cfg.WGAN_CRITIC_LR    = critic_lr if critic_lr is not None else learning_rate

        self.simulator = WGANSimulator(
            rng=self.rng,
            artifact_dir=artifact_dir,
            run_name=run_name,
            use_ada=use_ada,
            ada_p=ada_p,
            ada_noise=ada_noise,
            anchor_g_weights=anchor_g_weights,
            l2sp_lambda=l2sp_lambda,
        )

        source_gen_path    = os.path.join(source_artifact_dir, f'{source_run_name}_generator.weights.h5')
        source_critic_path = os.path.join(source_artifact_dir, f'{source_run_name}_critic.weights.h5')

        print(f"Loading source weights...")
        self.simulator.g_net.load_weights(source_gen_path)
        self.simulator.c_net.load_weights(source_critic_path)
        print(f"✓ Weights loaded (NO REINITIALIZATION)\n")

        if batch_size is not None:
            cfg.WGAN_BATCH_SIZE = batch_size
        if critic_iters is not None:
            cfg.WGAN_CRITIC_ITERS = critic_iters

        n_gen_layers = len(self.simulator.g_net.layers)
        print(f"Total generator layers: {n_gen_layers}\n")

        all_losses = []
        global_iteration = 0

        for phase in range(n_unfreeze_steps + 1):
            freeze_index = self._compute_unfreeze_phase_index(phase, n_gen_layers, n_unfreeze_steps)

            if phase > 0:
                # Rebuild a fresh simulator for this phase so _train_step
                # retraces with the correct frozen/trainable split baked in
                # from the start. _train_step is a @tf.function that traces
                # ONCE per instance and reuses that trace for later calls
                # with the same input signature -- toggling layer.trainable
                # on the SAME already-trained instance (what this code did
                # before this fix) silently had NO effect on the actual
                # gradient computation, since the compiled graph was already
                # fixed to phase 0's (all-trainable) variable set. Confirmed
                # directly: freezing every layer on an already-traced
                # simulator and re-calling _train_step still updated the
                # "frozen" weights. This mirrors exactly how Shallow-Freeze/
                # Reinit-Last-K already work correctly -- freeze applied to
                # a fresh instance BEFORE its first training call -- and
                # carries forward the previous phase's trained weights via
                # get_weights()/set_weights(), so no learning is lost.
                # freeze_index, iteration allocation, and learning rate are
                # completely unchanged; only the optimizer resets at each
                # phase boundary now, which is an unavoidable consequence of
                # the freeze actually taking effect for the first time, not
                # a new design choice (optimizer continuity across phases
                # was never actually being exercised before, since gradients
                # only ever flowed to phase 0's variable set regardless of
                # phase).
                prior_g_weights = self.simulator.g_net.get_weights()
                prior_c_weights = self.simulator.c_net.get_weights()
                # Release the previous phase's simulator/traced graph before
                # building the next one -- rebuilding per phase (the fix
                # above) means PU now constructs up to n_unfreeze_steps+1
                # WGANSimulator instances per roll instead of 1, and nothing
                # released the earlier ones between phases (the caller's
                # per-roll _release_tf_memory() only fires once per roll,
                # after this whole method returns) -- confirmed this
                # reintroduced the same OOM failure mode fixed earlier
                # (fresh kern.log entries, ~29GB RSS, right when PU runs).
                del self.simulator
                tf.keras.backend.clear_session()
                gc.collect()
                self.simulator = WGANSimulator(
                    rng=self.rng,
                    artifact_dir=artifact_dir,
                    run_name=run_name,
                    use_ada=use_ada,
                    ada_p=ada_p,
                    ada_noise=ada_noise,
                    anchor_g_weights=anchor_g_weights,
                    l2sp_lambda=l2sp_lambda,
                )
                self.simulator.g_net.set_weights(prior_g_weights)
                self.simulator.c_net.set_weights(prior_c_weights)

            for i, layer in enumerate(self.simulator.g_net.layers):
                layer.trainable = (i >= freeze_index)

            phase_iterations = (iterations_per_phase + remaining_iterations
                                if phase == n_unfreeze_steps else iterations_per_phase)

            print(f"┌─ Phase {phase}/{n_unfreeze_steps}: Unfreeze top {phase} layer(s)")
            print(f"│  Frozen layers: 0-{freeze_index-1}")
            print(f"│  Trainable layers: {freeze_index}-{n_gen_layers-1}")
            print(f"│  Trainable parameters: {self.simulator.g_net.count_params()}")
            print(f"│  Training iterations: {phase_iterations}/{n_iterations}")
            print(f"└─ Starting training...\n")

            cfg.WGAN_N_ITERATIONS = phase_iterations
            self.simulator.train(target_prices)

            loss_npz_path = os.path.join(artifact_dir, f'{run_name}_losses.npz')
            if os.path.exists(loss_npz_path):
                loss_data  = np.load(loss_npz_path)
                c_losses   = loss_data['critic_losses']
                g_losses   = loss_data['generator_losses']
                log_interval = max(1, phase_iterations // len(c_losses)) if len(c_losses) > 0 else 1
                for i, (c_loss, g_loss) in enumerate(zip(c_losses, g_losses)):
                    all_losses.append({
                        'iteration':      global_iteration + i * log_interval,
                        'phase':          phase,
                        'critic_loss':    float(c_loss),
                        'generator_loss': float(g_loss),
                    })
                global_iteration += phase_iterations

            print()

        if all_losses:
            merged_df = pd.DataFrame(all_losses)
            loss_csv_path = os.path.join(artifact_dir, f'{run_name}_losses.csv')
            merged_df.to_csv(loss_csv_path, index=False)
            print(f"✓ Saved phase-annotated losses to {loss_csv_path}\n")

        cfg.WGAN_GENERATOR_LR = original_gen_lr
        cfg.WGAN_CRITIC_LR    = original_critic_lr
        cfg.WGAN_N_ITERATIONS = original_iters
        cfg.WGAN_BATCH_SIZE   = original_batch
        cfg.WGAN_CRITIC_ITERS = original_c_iters

        print(f"\n✓ Progressive unfreezing finetuning complete!")
        print(f"  Artifacts saved to: {artifact_dir}\n")
        return artifact_dir

    def _compute_unfreeze_phase_index(self, phase, n_layers, n_unfreeze_steps):
        """Return freeze_index for a given progressive-unfreezing phase."""
        if phase == 0:
            return 0  # all frozen
        return max(0, n_layers - phase)

    # ──────────────────────────────────────────────────────────────────────────
    # Reinit-Last-K
    # ──────────────────────────────────────────────────────────────────────────

    def finetune_target_reinit_last_k(self, source_artifact_dir, source_run_name,
                                      target_data, artifact_dir, run_name,
                                      n_iterations=None, gen_lr=None, crit_lr=None,
                                      k=None, use_ada=False, ada_p=0.0, ada_noise=0.0,
                                      anchor_g_weights=None, l2sp_lambda=0.0, reinit=True):
        """
        Finetune with reinit-last-k transfer learning strategy.

        Reinitialises the final K Dense layers (the "head") and freezes all
        earlier layers.  Preserves learned feature extractors while retraining
        the task-specific output mapping.

        Args:
            source_artifact_dir: Directory directly containing the source weight files
                (no trailing run-name subdir — weights are at
                 source_artifact_dir/{source_run_name}_generator.weights.h5)
            target_data: Price data array for the target domain
            n_iterations: Training iterations (None = cfg.WGAN_N_ITERATIONS)
            gen_lr: Generator LR (None = cfg value)
            crit_lr: Critic LR (None = cfg value)
            k: Number of final Dense layers to reinitialise (int > 0)
            use_ada: Enable Gaussian noise augmentation
            anchor_g_weights: Optional list of generator weight snapshots to anchor toward
                (L2-SP penalty); None disables it
            l2sp_lambda: L2-SP penalty strength (only used if anchor_g_weights is set)
            reinit: If True (default), randomly reinitialise the last K Dense layers and
                rebuild a fresh critic, as usual. If False, apply the SAME trainable mask
                (last K Dense layers + all BatchNorm layers unfrozen, rest frozen) but keep
                the loaded weights as-is and continue training the existing critic instead
                of rebuilding it — for continuing an already-adapted head across repeated
                calls (e.g. rolling-window updates) without discarding prior learning.
        """
        n_iterations = n_iterations or cfg.WGAN_N_ITERATIONS

        print(f"\n{'='*70}")
        print(f"REINIT-LAST-K FINETUNING: {run_name}")
        print(f"{'='*70}")
        print(f"Loading source: {source_run_name}")
        print(f"K={k}, LR={gen_lr or cfg.WGAN_GENERATOR_LR:.0e}, iterations={n_iterations}")
        print(f"Reinit: {reinit}")
        if use_ada:
            print(f"ADA: enabled (p={ada_p}, noise={ada_noise:.4f})")
        print()

        self.simulator = WGANSimulator(
            rng=self.rng,
            artifact_dir=artifact_dir,
            run_name=run_name,
            critic_lr=crit_lr,
            use_ada=use_ada,
            ada_p=ada_p,
            ada_noise=ada_noise,
            anchor_g_weights=anchor_g_weights,
            l2sp_lambda=l2sp_lambda,
        )

        source_gen_path    = os.path.join(source_artifact_dir, f'{source_run_name}_generator.weights.h5')
        source_critic_path = os.path.join(source_artifact_dir, f'{source_run_name}_critic.weights.h5')

        print(f"Loading pretrained weights from:")
        print(f"  {source_gen_path}")
        self.simulator.g_net.load_weights(source_gen_path)
        self.simulator.c_net.load_weights(source_critic_path)
        print(f"✓ Weights loaded (NO REINITIALIZATION of CNN layers)\n")

        # Load source scalers if available
        scaler_x_path = os.path.join(source_artifact_dir, f'{source_run_name}_scaler_x.joblib')
        scaler_y_path = os.path.join(source_artifact_dir, f'{source_run_name}_scaler_y.joblib')
        if os.path.exists(scaler_x_path) and os.path.exists(scaler_y_path):
            self.simulator.scaler_x = joblib.load(scaler_x_path)
            self.simulator.scaler_y = joblib.load(scaler_y_path)
            print(f"✓ Source scalers loaded")
        else:
            print(f"  ⚠ Source scalers not found — using fresh scalers")

        # Apply reinit-last-k (or, if reinit=False, just reapply the same
        # trainable mask to a continuation call without re-randomising weights
        # — see the `reinit` docstring above)
        if isinstance(k, int) and k > 0:
            last_k_indices, n_trainable = self._reinit_generator_last_k_layers(
                self.simulator.g_net, k=k, reinit_weights=reinit
            )
            action = "Reinitialized" if reinit else "Continuing (not reinitialized)"
            print(f"  → {action} layers at indices: {last_k_indices}")
            print(f"  → Trainable parameters: {n_trainable:,}")
        else:
            print(f"  Transfer strategy: FULL FINETUNING (k not set)")

        if reinit:
            # Fresh critic (always retrained from scratch on target)
            print(f"\n  Reinitializing critic (trained fresh on target)...")
            self.simulator.c_net = self.simulator._build_critic()
        else:
            print(f"\n  Continuing with loaded critic (not reinitialized)...")

        gen_lr_to_use  = gen_lr or cfg.WGAN_GENERATOR_LR
        crit_lr_to_use = crit_lr or cfg.WGAN_CRITIC_LR
        self.simulator.g_opt, self.simulator.c_opt = self._create_separate_optimizers(
            self.simulator.g_net, self.simulator.c_net,
            gen_lr=gen_lr_to_use, crit_lr=crit_lr_to_use
        )

        original_iters = cfg.WGAN_N_ITERATIONS
        cfg.WGAN_N_ITERATIONS = n_iterations
        self.simulator.train(target_data)
        cfg.WGAN_N_ITERATIONS = original_iters

        print(f"\n✓ Reinit-Last-K finetuning complete!")
        print(f"  Artifacts saved to: {artifact_dir}\n")
        return artifact_dir

    def _identify_dense_layers(self, model):
        """Return list of (layer_index, layer) for all Dense layers in model."""
        return [
            (i, layer) for i, layer in enumerate(model.layers)
            if isinstance(layer, tf.keras.layers.Dense)
        ]

    def _reinit_generator_last_k_layers(self, model, k, reinit_weights=True):
        """
        Apply the reinit-last-k trainable mask (last K Dense layers + all
        BatchNorm layers unfrozen, everything else frozen). If
        `reinit_weights` is True (default), also randomly reinitialise the
        weights of those last K Dense layers; if False, leave the currently
        loaded weights untouched (for continuing an already-adapted head).

        Returns (last_k_indices, n_trainable_params).
        """
        action = "Reinitialising" if reinit_weights else "Keeping (continuation)"
        print(f"\n{'='*60}")
        print(f"REINIT-LAST-K: {action} final {k} Dense layers")
        print(f"{'='*60}")

        dense_layers = self._identify_dense_layers(model)
        n_dense = len(dense_layers)

        if n_dense == 0:
            raise ValueError("No Dense layers found in the generator.")
        if k > n_dense:
            print(f"  ⚠ Requested k={k} but only {n_dense} Dense layers — clamping to {n_dense}")
            k = n_dense

        last_k_indices = [idx for idx, _ in dense_layers[-k:]]

        print(f"\n  Dense layers ({n_dense} total):")
        for idx, (layer_idx, layer) in enumerate(dense_layers):
            marker = " ← REINIT" if (reinit_weights and layer_idx in last_k_indices) else ""
            print(f"    [{idx}] Layer {layer_idx} ({layer.name}): units={getattr(layer, 'units', '?')}{marker}")

        # Reinitialise weights (skipped on continuation calls)
        if reinit_weights:
            for _, layer in dense_layers[-k:]:
                layer.kernel.assign(tf.keras.initializers.GlorotUniform()(layer.kernel.shape))
                if layer.bias is not None:
                    layer.bias.assign(tf.keras.initializers.Zeros()(layer.bias.shape))

        # Set trainable flags
        for idx, layer in enumerate(model.layers):
            if idx in last_k_indices:
                layer.trainable = True
            elif isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = True  # keep BN adapting to target
            else:
                layer.trainable = False

        n_trainable = sum(tf.size(w).numpy() for w in model.trainable_variables)
        print(f"\n  Trainable parameters: {n_trainable:,} / {sum(tf.size(w).numpy() for w in model.weights):,} total")
        print(f"{'='*60}\n")
        return last_k_indices, n_trainable

    def _create_separate_optimizers(self, generator_model, critic_model, gen_lr, crit_lr):
        """Create fresh Adam optimizers for generator and critic."""
        g_opt = tf.keras.optimizers.Adam(gen_lr,  beta_1=0.0, beta_2=0.9)
        c_opt = tf.keras.optimizers.Adam(crit_lr, beta_1=0.0, beta_2=0.9)
        print(f"  ✓ Optimizers reset (gen_lr={gen_lr:.0e}, crit_lr={crit_lr:.0e})")
        return g_opt, c_opt

    def load_trained_model(self, artifact_dir, run_name):
        """
        Load a trained model from artifacts.
        
        Args:
            artifact_dir: Directory containing model artifacts
            run_name: Name of the training run
            
        Returns:
            Loaded simulator ready for generation
        """
        print(f"Loading trained model: {run_name}")
        
        # Create simulator (no artifact saving needed for loading)
        self.simulator = WGANSimulator(rng=self.rng)
        
        # Load weights
        gen_path = os.path.join(artifact_dir, f'{run_name}_generator.weights.h5')
        critic_path = os.path.join(artifact_dir, f'{run_name}_critic.weights.h5')
        
        self.simulator.g_net.load_weights(gen_path)
        self.simulator.c_net.load_weights(critic_path)
        
        # Load scalers (critical for correct generation)
        scaler_x_path = os.path.join(artifact_dir, f'{run_name}_scaler_x.joblib')
        scaler_y_path = os.path.join(artifact_dir, f'{run_name}_scaler_y.joblib')
        
        self.simulator.scaler_x = joblib.load(scaler_x_path)
        self.simulator.scaler_y = joblib.load(scaler_y_path)
        
        print(f"✓ Model loaded: {run_name}\n")
        
        return self.simulator
    
    def combine_weights(self, weights_a, weights_b, alpha=0.5):
        """
        Element-wise interpolation of two same-architecture weight lists
        (e.g. from `model.get_weights()`). alpha=0.5 -> simple average
        ("model soup" -- Wortsman et al. 2022). Returns a new weight list
        suitable for `model.set_weights(...)`.

        Used by Expansion 2's rolling-window temporal-transfer ensemble to
        combine GAN(aapl, t=s+1)'s and GAN(meta, t=s)'s generator weights
        before continuing training on the new META week.
        """
        if len(weights_a) != len(weights_b):
            raise ValueError(
                f"Weight lists have different lengths: {len(weights_a)} vs {len(weights_b)} "
                "-- both models must share the same architecture."
            )
        return [alpha * wa + (1 - alpha) * wb for wa, wb in zip(weights_a, weights_b)]

    def get_generator_trainable_snapshot(self, artifact_dir, run_name):
        """
        Load a trained generator's weights and return a PER-LAYER snapshot
        (aligned to g_net.layers, each entry that layer's full get_weights()
        as tf.constant tensors), detached from the live model. Used as an
        L2-SP anchor (Li et al. 2018) in another WGANSimulator's _train_step
        -- see WGANSimulator's anchor_g_weights/l2sp_lambda constructor
        params.

        Deliberately NOT a flat trainable_variables list: this snapshot is
        always taken from a fresh, fully-trainable model (this method loads
        weights into a brand-new WGANSimulator), but the model it gets
        anchored onto may have most layers frozen (Shallow-Freeze,
        Reinit-Last-K) -- a flat trainable_variables-vs-trainable_variables
        zip silently misaligns as soon as the two models have a different
        set of trainable layers (confirmed: this crashed with a shape
        mismatch the first time L2-SP was combined with a frozen-layer
        technique). Per-layer indexing is stable regardless of which layers
        end up trainable on the receiving end.
        """
        gen_path = os.path.join(artifact_dir, f'{run_name}_generator.weights.h5')
        anchor_sim = WGANSimulator(rng=self.rng)
        anchor_sim.g_net.load_weights(gen_path)
        return [[tf.constant(w) for w in layer.get_weights()] for layer in anchor_sim.g_net.layers]

    def generate_samples(self, context_prices, n_samples=10000, align_distribution=False):
        """
        Generate synthetic log-returns from trained model using diverse context windows.
        
        Uses multiple historical context windows (not just the last one) to generate
        samples, which produces smoother, more diverse distributions.
        
        Args:
            context_prices: Historical prices to use as context
            n_samples: Number of samples to generate
            align_distribution: Whether to align to historical mean/std
            
        Returns:
            Array of generated log-returns (flattened)
        """
        if self.simulator is None:
            raise ValueError("No model loaded. Call load_trained_model() first.")
        
        print(f"Generating {n_samples} synthetic samples...")
        
        log_returns = np.diff(np.log(context_prices))
        
        # Extract ALL possible context windows from historical data
        x_data = []
        for i in range(cfg.WGAN_WINDOW_SIZE, len(log_returns) - cfg.HORIZON + 1):
            x_data.append(log_returns[i - cfg.WGAN_WINDOW_SIZE:i])
        
        if len(x_data) == 0:
            raise ValueError(f"Not enough data for context windows. Need at least {cfg.WGAN_WINDOW_SIZE + cfg.HORIZON} returns.")
        
        x_norm = self.simulator.scaler_x.transform(np.array(x_data))
        
        # Use multiple diverse contexts for generation (key for smooth distributions!)
        n_contexts = min(1000, len(x_norm))
        n_samples_per_context = max(1, n_samples // n_contexts)
        
        print(f"  Using {n_contexts} diverse context windows, {n_samples_per_context} samples each")
        
        context_batch = x_norm[:n_contexts]
        
        all_samples = []
        for _ in range(n_samples_per_context):
            # Fresh noise for each round
            noise = self.rng.normal(size=(n_contexts, cfg.WGAN_Z_DIM))
            
            # Generate from all contexts simultaneously
            gen_norm = self.simulator.g_net([context_batch, noise], training=False).numpy()
            gen_returns = self.simulator.scaler_y.inverse_transform(gen_norm)
            
            all_samples.append(gen_returns)
        
        # Concatenate all batches
        all_returns = np.concatenate(all_samples, axis=0)
        
        # Optional alignment
        if align_distribution:
            hist_mean, hist_std = log_returns.mean(), log_returns.std()
            gen_mean, gen_std = all_returns.mean(), all_returns.std()
            if gen_std > 0:
                all_returns = hist_mean + (all_returns - gen_mean) / gen_std * hist_std
        
        print(f"✓ Generated {len(all_returns.flatten())} samples\n")
        
        return all_returns.flatten()
    
    def load_price_data(self, filepath):
        """
        Load price data from CSV file.
        
        Args:
            filepath: Path to CSV file with price data
            
        Returns:
            Numpy array of prices
        """
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        
        # Assume first column is the price (or only column)
        if df.shape[1] == 1:
            prices = df.iloc[:, 0].values
        else:
            # If multiple columns, take 'Close' or first column
            if 'Close' in df.columns:
                prices = df['Close'].values
            else:
                prices = df.iloc[:, 0].values
        
        return prices
