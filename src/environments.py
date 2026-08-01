"""
Market Simulators for Transfer Learning Research

16/2 Recent changes to WGANSimulator class:
1. Artifact saving: Added artifact_dir and run_name parameters to __init__
   - Saves generator/critic weights (.h5 files)
   - Saves training loss history (.npz files)
   - Generates and saves loss plots (.png files)
   - Saves scalers (scaler_x, scaler_y as .joblib files) for reproducible generation
2. Loss tracking: _train_step now returns (c_loss, g_loss) for monitoring
   - Critic loss is averaged over all critic iterations (cleaner logging)
3. Distribution alignment: Made mean/std alignment optional via align_distribution parameter
   - Default is False (raw generated returns, better for TL research)
   - Set to True to rescale returns to match historical statistics
4. Safety checks: Added validation in train_and_generate_returns to prevent silent failures
5. Type safety: Fixed _train_step signature to use tf.float32 (prevents mixed precision issues)
"""

import tensorflow as tf
import config as cfg
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize, differential_evolution
from numpy.linalg import LinAlgError
import warnings
from arch import arch_model
from sklearn.preprocessing import RobustScaler
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from pathlib import Path
import joblib

policy = tf.keras.mixed_precision.global_policy()


class BaseMarketSimulator:
    """Abstract base class for all market simulators."""

    def __init__(self, rng):
        self.rng = rng

    def generate_historical_data(self, n_days):
        """Generates a path of historical prices."""
        raise NotImplementedError

    def generate_training_paths(self, hist_prices, n_paths):
        """Generates training paths based on parameters estimated from historical data."""
        raise NotImplementedError

    def generate_test_path(self, hist_prices, hist_vols=None):
        """Generates a test path based on the simulator's true parameters."""
        raise NotImplementedError


class GBMSimulator(BaseMarketSimulator):
    """A simulator for the Geometric Brownian Motion (GBM) process."""

    def __init__(self, rng, use_true_params=False):
        super().__init__(rng)
        if use_true_params:
            self.mu, self.sigma = cfg.GBM_MU_TRUE * cfg.DT, cfg.GBM_SIGMA_TRUE * np.sqrt(cfg.DT)
        else:
            self.mu, self.sigma = None, None

    def _gbm_step(self, s_prev, mu, sigma):
        """Computes a single step of a GBM path."""
        z = self.rng.standard_normal()
        return s_prev * np.exp((mu - .5 * sigma ** 2) + sigma * z)

    @staticmethod
    def _estimate_params(hist_prices):
        """Estimates daily GBM parameters (drift and volatility) from historical prices."""
        log_returns = np.diff(np.log(hist_prices))
        sigma_est = log_returns.std(ddof=1)
        mu_est = log_returns.mean() + .5 * sigma_est ** 2
        return mu_est, sigma_est

    def generate_historical_data(self, n_days):
        prices = [cfg.S0]
        for _ in range(n_days):
            prices.append(self._gbm_step(prices[-1], self.mu, self.sigma))
        return np.array(prices), None

    def generate_test_path(self, hist_prices, hist_vols=None):
        path = [hist_prices[-1]]
        for _ in range(cfg.HORIZON):
            path.append(self._gbm_step(path[-1], self.mu, self.sigma))
        return np.array(path), None

    def generate_training_paths(self, hist_prices, n_paths):
        mu_train, sigma_train = self._estimate_params(hist_prices)
        print(f"    [SIM] Estimated GBM Params -> mu: {mu_train:.6f}, sigma: {sigma_train:.6f}")
        start_price = hist_prices[-1]

        paths = []
        for _ in range(n_paths):
            path = [start_price]
            for t in range(cfg.HORIZON):
                path.append(self._gbm_step(path[-1], mu_train, sigma_train))
            paths.append(path)
        return paths


class CEVSimulator(BaseMarketSimulator):
    """A simulator for the Constant Elasticity of Variance (CEV) process."""

    def __init__(self, rng, use_true_params=False):
        super().__init__(rng)
        if use_true_params:
            self.mu, self.sigma, self.gamma = cfg.CEV_MU_TRUE, cfg.CEV_SIGMA_TRUE, cfg.CEV_GAMMA_TRUE
        else:
            self.mu, self.sigma, self.gamma = None, None, None

    def _cev_step(self, s_prev, mu, sigma, gamma):
        """Computes a single step of a CEV path using the Euler-Maruyama scheme."""
        z = self.rng.standard_normal()
        # Ensure price remains non-negative.
        return max(s_prev + mu * s_prev * cfg.DT + sigma * (s_prev ** gamma) * z * np.sqrt(cfg.DT), 1e-9)

    @staticmethod
    def _neg_log_likelihood(params, hist_prices):
        """Calculates the negative log-likelihood for the CEV model."""
        mu, sigma, gamma = params
        s_prev, s_curr = hist_prices[:-1], hist_prices[1:]
        mean = s_prev * (1 + mu * cfg.DT)
        var = (sigma ** 2) * (s_prev ** (2 * gamma)) * cfg.DT
        return -np.sum(norm.logpdf(s_curr, loc=mean, scale=np.sqrt(np.maximum(var, 1e-9))))

    def _estimate_params(self, hist_prices):
        """Estimates CEV parameters by minimizing the negative log-likelihood."""
        log_returns = np.diff(np.log(hist_prices))
        mu_init = np.mean(log_returns) / cfg.DT
        sigma_init = np.std(log_returns) / np.sqrt(cfg.DT)

        start_points = [(mu_init, sigma_init, .5), (.1, .2, .8), (.1, .3, 1.), (.1, .4, .7), (.2, .2, 1.1)]
        best_result, best_likelihood = None, -np.inf
        for start_point in start_points:
            try:
                result = minimize(self._neg_log_likelihood, np.array(start_point), args=(hist_prices,),
                                  method='L-BFGS-B', bounds=[(-1., 1.), (1e-6, 5.), (0., 2.)])
                if result.success and -result.fun > best_likelihood:
                    best_result, best_likelihood = result, -result.fun
            except (ValueError, LinAlgError):
                continue

        if best_result is None or not best_result.success:
            warnings.warn("CEV parameter estimation failed to converge.", UserWarning)
            return None
        return best_result.x

    def generate_historical_data(self, n_days):
        prices = [cfg.S0]
        for _ in range(n_days):
            prices.append(self._cev_step(prices[-1], self.mu, self.sigma, self.gamma))
        return np.array(prices), None

    def generate_test_path(self, hist_prices, hist_vols=None):
        path = [hist_prices[-1]]
        for _ in range(cfg.HORIZON):
            path.append(self._cev_step(path[-1], self.mu, self.sigma, self.gamma))
        return np.array(path), None

    def generate_training_paths(self, hist_prices, n_paths):
        params = self._estimate_params(hist_prices)
        if params is None:
            return None

        mu_est, sigma_est, gamma_est = params
        print(f"    [SIM] Estimated CEV Params -> mu: {mu_est:.4f}, sigma: {sigma_est:.4f}, gamma: {gamma_est:.4f}")
        start_price = hist_prices[-1]

        paths = []
        for _ in range(n_paths):
            path = [start_price]
            for t in range(cfg.HORIZON):
                path.append(self._cev_step(path[-1], mu_est, sigma_est, gamma_est))
            paths.append(path)
        return paths


class HestonSimulator(BaseMarketSimulator):
    """A simulator for the Heston stochastic volatility process."""

    def __init__(self, rng, use_true_params=False):
        super().__init__(rng)
        if use_true_params:
            self.mu, self.kappa, self.theta, self.xi, self.rho = (
                cfg.MU_TRUE, cfg.KAPPA_TRUE, cfg.THETA_TRUE, cfg.XI_TRUE, cfg.RHO_TRUE)
        else:
            self.mu, self.kappa, self.theta, self.xi, self.rho = None, None, None, None, None

    def _heston_step(self, s_prev, v_prev, mu, kappa, theta, xi, rho):
        """Computes a single step of the Heston model for price and variance."""
        z_v = self.rng.standard_normal()
        z_s = rho * z_v + np.sqrt(1 - rho ** 2) * self.rng.standard_normal()

        v_prev_safe = max(v_prev, 0)
        # Discretize variance process, ensuring non-negativity.
        v_next = max(v_prev_safe + kappa * (theta - v_prev_safe) * cfg.DT + xi * np.sqrt(v_prev_safe) *
                     np.sqrt(cfg.DT) * z_v, 0)
        # Discretize the stock price process.
        s_next = max(s_prev * np.exp((mu - .5 * v_prev_safe) * cfg.DT + np.sqrt(v_prev_safe) *
                                     np.sqrt(cfg.DT) * z_s), 1e-9)
        return s_next, v_next

    @staticmethod
    def _neg_quasi_likelihood(params, log_returns, variance_proxy):
        """Calculates the negative quasi-log-likelihood for the Heston model."""
        mu, kappa, theta, xi, rho = params
        # Feller condition violation implies invalid parameters.
        if not (kappa > 0 and theta > 0 and xi > 0 and abs(rho) < 1 and 2 * kappa * theta >= xi ** 2):
            return np.inf

        r, v = log_returns, variance_proxy
        log_lik = -.5 * (np.log(2 * np.pi * v * cfg.DT) + (r - (mu - .5 * v) * cfg.DT) ** 2 / (v * cfg.DT))
        return -np.sum(log_lik[np.isfinite(log_lik)])

    def _estimate_params(self, hist_prices):
        """Estimates Heston parameters using a GARCH(1,1) variance proxy."""
        log_returns = np.diff(np.log(hist_prices))
        try:
            np.random.seed(self.rng.integers(2 ** 31))
            garch = arch_model(log_returns * 100, vol='GARCH', p=1, q=1)
            garch_fit = garch.fit(disp='off')
            if garch_fit.convergence_flag != 0:
                warnings.warn("GARCH(1,1) model for variance proxy failed to converge.", UserWarning)
                return None

            proxy_variance = garch_fit.conditional_volatility ** 2 / 10000
        except (ValueError, LinAlgError) as e:
            warnings.warn(f"GARCH(1,1) estimation failed with error: {e}", UserWarning)
            return None

        best_result = None
        try:
            de_seed = self.rng.integers(2 ** 31)
            best_result = differential_evolution(self._neg_quasi_likelihood,
                                                 [(-.2, .4), (.2, 8.), (.005, .2), (.05, .8), (-.95, .95)],
                                                 args=(log_returns, proxy_variance),
                                                 seed=de_seed, maxiter=200, popsize=10, tol=1e-4)
        except (ValueError, LinAlgError):
            warnings.warn("Differential evolution for Heston failed.", UserWarning)

        if best_result is None or not best_result.success:
            warnings.warn("Heston parameter estimation failed to converge.", UserWarning)
            return None

        # Final check on Feller condition
        _, kappa_hat, theta_hat, xi_hat, _ = best_result.x
        if 2 * kappa_hat * theta_hat < xi_hat ** 2:
            warnings.warn("Estimated Heston parameters do not meet Feller condition.", UserWarning)
            return None
        return best_result.x

    def generate_historical_data(self, n_days):
        prices, vols = [cfg.S0], [cfg.V0]
        for _ in range(n_days):
            s_next, v_next = self._heston_step(
                prices[-1], vols[-1], self.mu, self.kappa, self.theta, self.xi, self.rho)
            prices.append(s_next)
            vols.append(v_next)
        return np.array(prices), np.array(vols)

    def generate_test_path(self, hist_prices, hist_vols=None):
        if hist_vols is None:
            raise ValueError("Heston simulator requires historical volatilities for test path generation.")

        prices, vols = [hist_prices[-1]], [hist_vols[-1]]
        for _ in range(cfg.HORIZON):
            s_next, v_next = self._heston_step(
                prices[-1], vols[-1], self.mu, self.kappa, self.theta, self.xi, self.rho)
            prices.append(s_next)
            vols.append(v_next)
        return np.array(prices), np.array(vols)

    def generate_training_paths(self, hist_prices, n_paths):
        params = self._estimate_params(hist_prices)
        if params is None:
            return None

        mu_est, kappa_est, theta_est, xi_est, rho_est = params
        print(f"    [SIM] Estimated Heston Params -> mu: {mu_est:.4f}, kappa: {kappa_est:.4f}, "
              f"theta: {theta_est:.4f}, xi: {xi_est:.4f}, rho: {rho_est:.4f}")
        start_price, start_vol = hist_prices[-1], theta_est  # Start variance from its long-run mean

        paths = []
        for _ in range(n_paths):
            path = [start_price]
            current_vol = start_vol
            for t in range(cfg.HORIZON):
                s_next, v_next = self._heston_step(path[-1], current_vol, mu_est, kappa_est, theta_est, xi_est, rho_est)
                path.append(s_next)
                current_vol = v_next
            paths.append(path)
        return paths


class WGANSimulator(BaseMarketSimulator):
    """A data-driven market simulator using a Wasserstein GAN with Gradient Penalty (WGAN-GP)."""

    def __init__(self, rng, artifact_dir=None, run_name='default', critic_lr=None,
                 use_ada=False, ada_p=0.0, ada_noise=0.0,
                 anchor_g_weights=None, l2sp_lambda=0.0):
        """Initialize the WGAN simulator with optional artifact saving and ADA.

        Args:
            rng: Random number generator for reproducibility
            artifact_dir: Directory to save training artifacts (weights, losses, plots).
                         If None, artifacts are not saved.
            run_name: Name/label for this training run (used in saved filenames)
            critic_lr: Custom learning rate for critic optimizer (None = use cfg default)
            use_ada: Enable Adversarial Data Augmentation (Gaussian noise during training)
            ada_p: Probability of applying noise to each sample (0.0 to 1.0)
            ada_noise: Standard deviation of Gaussian noise to add
            anchor_g_weights: Optional PER-LAYER snapshot of a second model's
                generator weights (e.g. from
                TLTrainer.get_generator_trainable_snapshot()) -- a list
                aligned to g_net.layers, each entry that layer's full
                get_weights() as tf.constant tensors (or [] for layers with
                no weights). NOT a flat trainable_variables list: which
                layers end up trainable varies by TL technique (Shallow-
                Freeze/Reinit-Last-K freeze most of the model before
                training even starts), so matching must be done per-layer,
                filtered to currently-trainable weights, not by a fixed
                flat-list zip. When set, an L2-SP penalty (Li et al. 2018)
                anchors the generator's trainable weights toward these
                values during training -- used by Expansion 2's rolling-
                window temporal-transfer ensemble to combine a second (e.g.
                source-domain) model's weights into this generator's
                training without literally averaging weights. None
                (default) = no anchor, unchanged behaviour from before.
            l2sp_lambda: Weight of the L2-SP anchor penalty. Ignored if
                anchor_g_weights is None.
        """
        super().__init__(rng)
        # Build generator (g_net) and critic (c_net) networks
        self.g_net = self._build_generator()
        self.c_net = self._build_critic()

        # Set learning rates
        self.critic_lr = critic_lr or cfg.WGAN_CRITIC_LR

        self.g_opt = tf.keras.optimizers.Adam(cfg.WGAN_GENERATOR_LR, .0, .9)
        self.c_opt = tf.keras.optimizers.Adam(self.critic_lr, .0, .9)
        self.scaler_x = RobustScaler()  # For scaling historical context
        self.scaler_y = RobustScaler()  # For scaling future returns

        # Artifact saving configuration
        self.artifact_dir = artifact_dir
        self.run_name = run_name
        if self.artifact_dir:
            Path(self.artifact_dir).mkdir(parents=True, exist_ok=True)

        # ADA configuration (Adversarial Data Augmentation - Gaussian noise during training)
        self.use_ada = use_ada
        self.ada_p = ada_p
        self.ada_noise = ada_noise

        # L2-SP anchor configuration (Expansion 2: rolling-window temporal transfer)
        self.anchor_g_weights = anchor_g_weights
        self.l2sp_lambda = l2sp_lambda

    @staticmethod
    def _build_generator():
        """Builds the Generator network for creating synthetic price paths."""
        hist_input = tf.keras.layers.Input(shape=(cfg.WGAN_WINDOW_SIZE,), name='historical_input')
        noise_input = tf.keras.layers.Input(shape=(cfg.WGAN_Z_DIM,), name='noise_input')
        hist_reshaped = tf.keras.layers.Reshape((cfg.WGAN_WINDOW_SIZE, 1))(hist_input)

        # Multi-branch CNN to capture features at different time scales
        conv1 = tf.keras.layers.Conv1D(64, 3, activation='relu', padding='same')(hist_reshaped)
        conv1 = tf.keras.layers.Conv1D(64, 3, activation='relu', padding='same')(conv1)
        pool1 = tf.keras.layers.GlobalMaxPooling1D()(conv1)

        conv2 = tf.keras.layers.Conv1D(64, 5, activation='relu', padding='same')(hist_reshaped)
        conv2 = tf.keras.layers.Conv1D(64, 5, activation='relu', padding='same')(conv2)
        pool2 = tf.keras.layers.GlobalMaxPooling1D()(conv2)

        conv3 = tf.keras.layers.Conv1D(32, 7, activation='relu', padding='same')(hist_reshaped)
        conv3 = tf.keras.layers.Conv1D(32, 7, activation='relu', padding='same')(conv3)
        pool3 = tf.keras.layers.GlobalMaxPooling1D()(conv3)

        hist_features = tf.keras.layers.concatenate([pool1, pool2, pool3])
        noise_expanded = tf.keras.layers.Dense(128, 'relu')(noise_input)
        noise_expanded = tf.keras.layers.Dense(64, 'relu')(noise_expanded)
        combined = tf.keras.layers.concatenate([hist_features, noise_expanded])

        x = tf.keras.layers.Dense(512, 'relu')(combined)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(.1)(x)
        x = tf.keras.layers.Dense(256, 'relu')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(.1)(x)
        x = tf.keras.layers.Dense(128, 'relu')(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dense(64, 'relu')(x)
        output = tf.keras.layers.Dense(cfg.HORIZON, 'linear', dtype=tf.float32)(x)
        return tf.keras.Model([hist_input, noise_input], output)

    @staticmethod
    def _build_critic():
        """Builds the Critic network to differentiate real vs. generated paths."""
        total_dim = cfg.WGAN_WINDOW_SIZE + cfg.HORIZON
        input_layer = tf.keras.layers.Input(shape=(total_dim,))
        reshaped = tf.keras.layers.Reshape((total_dim, 1))(input_layer)

        x = tf.keras.layers.Conv1D(128, 7, padding='same')(reshaped)
        x = tf.keras.layers.LeakyReLU(.2)(x)
        x = tf.keras.layers.Conv1D(128, 5, padding='same')(x)
        x = tf.keras.layers.LeakyReLU(.2)(x)
        x = tf.keras.layers.Dropout(.2)(x)
        x = tf.keras.layers.Conv1D(256, 5, padding='same')(x)
        x = tf.keras.layers.LeakyReLU(.2)(x)
        x = tf.keras.layers.Conv1D(128, 3, padding='same')(x)
        x = tf.keras.layers.LeakyReLU(.2)(x)
        x = tf.keras.layers.Dropout(.2)(x)
        x = tf.keras.layers.Conv1D(64, 3, padding='same')(x)
        x = tf.keras.layers.LeakyReLU(.2)(x)

        # Global pooling to create a rich feature vector
        global_max = tf.keras.layers.GlobalMaxPooling1D()(x)
        global_avg = tf.keras.layers.GlobalAveragePooling1D()(x)
        combined = tf.keras.layers.concatenate([global_max, global_avg])

        x = tf.keras.layers.Dense(256)(combined)
        x = tf.keras.layers.LeakyReLU(.2)(x)
        x = tf.keras.layers.Dropout(.4)(x)
        x = tf.keras.layers.Dense(128)(x)
        x = tf.keras.layers.LeakyReLU(.2)(x)
        x = tf.keras.layers.Dropout(.4)(x)
        x = tf.keras.layers.Dense(64)(x)
        x = tf.keras.layers.LeakyReLU(.2)(x)
        output = tf.keras.layers.Dense(1, 'linear', dtype=tf.float32)(x)
        return tf.keras.Model(input_layer, output)

    def _gradient_penalty(self, real, fake):
        """Calculates the gradient penalty for the WGAN-GP loss function."""
        alpha = tf.random.uniform(shape=(tf.shape(real)[0], 1), minval=0., maxval=1.)
        interpolated = alpha * real + (1. - alpha) * fake
        with tf.GradientTape() as tape:
            tape.watch(interpolated)
            pred = self.c_net(interpolated, training=True)
        grads = tape.gradient(pred, interpolated)
        return tf.reduce_mean((tf.norm(grads, axis=1) - 1.) ** 2)

    @tf.function(input_signature=[
        tf.TensorSpec(shape=(None, cfg.WGAN_WINDOW_SIZE + cfg.HORIZON), dtype=tf.float32)],
        jit_compile=True, reduce_retracing=True)
    def _train_step(self, real_sequences):
        """Performs a single training step for the generator and critic.
        
        Returns:
            Tuple of (critic_loss, generator_loss) for tracking training progress
        """
        hist_batch = real_sequences[:, :cfg.WGAN_WINDOW_SIZE]

        # Train the Critic (discriminator) - tries to distinguish real from fake
        # Average critic loss across multiple updates for cleaner logging
        c_loss_acc = tf.zeros((), dtype=tf.float32)  # Use TensorFlow scalar for XLA compatibility
        for _ in range(cfg.WGAN_CRITIC_ITERS):
            noise = tf.random.normal((tf.shape(hist_batch)[0], cfg.WGAN_Z_DIM))
            with tf.GradientTape() as tape:
                fake_future = self.g_net([hist_batch, noise], training=True)
                fake_sequences = tf.concat([hist_batch, fake_future], axis=1)
                real_in = real_sequences
                fake_in = fake_sequences

                # Apply simple ADA: additive Gaussian noise to a fraction of inputs
                if self.use_ada:
                    p = tf.constant(self.ada_p, dtype=tf.float32)
                    noise_sigma = tf.constant(self.ada_noise, dtype=tf.float32)
                    # Mask per-sample whether to augment (per sample, 1D mask reshaped to (batch_size, 1))
                    mask = tf.cast(tf.random.uniform((tf.shape(real_in)[0], 1), 0, 1) < p, tf.float32)
                    aug_noise_real = tf.random.normal(tf.shape(real_in), stddev=noise_sigma) * mask
                    aug_noise_fake = tf.random.normal(tf.shape(fake_in), stddev=noise_sigma) * mask
                    real_in = real_in + aug_noise_real
                    fake_in = fake_in + aug_noise_fake
                
                real_score = self.c_net(real_in, training=True)
                fake_score = self.c_net(fake_in, training=True)
                gp = self._gradient_penalty(real_in, fake_in)
                # WGAN-GP critic loss: E[C(fake)] - E[C(real)] + λ*GP
                # Critic wants to maximize real_score - fake_score (Wasserstein distance)
                # When minimizing with optimizer, we use this formulation
                # A well-trained critic will have this negative (real >> fake) + positive GP
                c_loss = tf.reduce_mean(fake_score) - tf.reduce_mean(real_score) + cfg.WGAN_GP_LAMBDA * gp
            self.c_opt.apply_gradients(
                zip(tape.gradient(c_loss, self.c_net.trainable_variables), self.c_net.trainable_variables))
            c_loss_acc += c_loss
        
        c_loss = c_loss_acc / tf.cast(cfg.WGAN_CRITIC_ITERS, tf.float32)

        # Train the Generator - tries to fool the critic
        noise = tf.random.normal((tf.shape(hist_batch)[0], cfg.WGAN_Z_DIM))
        with tf.GradientTape() as tape:
            fake_future = self.g_net([hist_batch, noise], training=True)
            fake_sequences = tf.concat([hist_batch, fake_future], axis=1)
            # Generator tries to minimize negative critic score (maximize realness)
            g_loss = -tf.reduce_mean(self.c_net(fake_sequences, training=True))
            # L2-SP anchor (Expansion 2, Li et al. 2018): pulls trainable weights
            # toward a second model's snapshot (e.g. a rolling-updated source
            # model) instead of literally averaging weights. self.anchor_g_weights
            # is a static Python attribute (None or a fixed-length per-layer
            # snapshot) for the lifetime of this instance, so this branch and
            # the loop below are resolved once at trace time -- no retracing
            # risk. Matched by LAYER INDEX, not a flat zip against
            # trainable_variables: anchor_g_weights is always a snapshot of
            # the FULL (unfrozen) source model, but self.g_net may have most
            # layers frozen (Shallow-Freeze, Reinit-Last-K) -- zipping the
            # (shorter, differently-starting) trainable_variables list
            # against the full anchor list silently misaligned them and
            # crashed with a shape mismatch the first time this combination
            # was actually exercised (L2-SP + a frozen-layer technique).
            if self.anchor_g_weights is not None:
                l2sp_terms = []
                for layer, anchor_weights in zip(self.g_net.layers, self.anchor_g_weights):
                    if not anchor_weights:
                        continue
                    for w, a in zip(layer.weights, anchor_weights):
                        if w.trainable:
                            l2sp_terms.append(tf.reduce_sum(tf.square(w - a)))
                if l2sp_terms:
                    g_loss = g_loss + self.l2sp_lambda * tf.add_n(l2sp_terms)
        self.g_opt.apply_gradients(
            zip(tape.gradient(g_loss, self.g_net.trainable_variables), self.g_net.trainable_variables))

        return c_loss, g_loss

    def _build_windows(self, hist_prices):
        """Build sliding-window (x, y) training pairs from one price series:
        each sample is [history_window] -> [future_horizon] of log-returns.
        Extracted from train() so train_multi_source() (Expansion 3) can
        reuse it per-ticker before pooling -- pure extraction, no behavior
        change to train()."""
        log_returns = np.diff(np.log(hist_prices))
        x, y = [], []
        for i in range(cfg.WGAN_WINDOW_SIZE, len(log_returns) - cfg.HORIZON + 1):
            x.append(log_returns[i - cfg.WGAN_WINDOW_SIZE:i])
            y.append(log_returns[i:i + cfg.HORIZON])
        return np.array(x), np.array(y)

    def train(self, hist_prices):
        """Trains the WGAN-GP on historical prices and saves artifacts if configured.

        Training artifacts include:
        - Generator and Critic weights (saved as .h5 files)
        - Scalers for input/output normalization (saved as .joblib files)
        - Training loss history (saved as numpy arrays)
        - Loss plots (saved as .png images)
        """
        print("    [SIM] Training WGAN-GP simulator...")
        x, y = self._build_windows(hist_prices)
        self._fit_and_train(x, y)

    def train_multi_source(self, hist_prices_list):
        """Trains on a POOLED basket of price series (Expansion 3: multi-stock
        pretrained source). Builds sliding windows from EACH series in
        hist_prices_list via _build_windows(), concatenates them into one
        pooled (x, y) set, fits scaler_x/scaler_y ONCE on the pooled data
        (not per-ticker), then continues with the identical training
        loop/artifact-saving as train(). Naive pooling -- no per-ticker
        conditioning input, generator/critic architecture unchanged --
        matching how multi-instrument foundation models like Kronos are
        pretrained on a blend of instruments."""
        print(f"    [SIM] Training WGAN-GP simulator on pooled basket of {len(hist_prices_list)} tickers...")
        xs, ys = [], []
        for hist_prices in hist_prices_list:
            x, y = self._build_windows(hist_prices)
            xs.append(x)
            ys.append(y)
        x = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        self._fit_and_train(x, y)

    def _fit_and_train(self, x, y):
        """Shared by train() and train_multi_source(): fit scalers on
        (x, y), build the dataset, run the training loop, save artifacts.
        Identical to what train() always did, just factored out so the
        pooled-basket path doesn't duplicate it."""
        # Scale data for better neural network performance
        x_norm = self.scaler_x.fit_transform(x)
        y_norm = self.scaler_y.fit_transform(y)
        x_norm += self.rng.normal(0, .005, x_norm.shape)  # Add noise for regularization
        y_norm += self.rng.normal(0, .005, y_norm.shape)

        # Create a TensorFlow dataset for efficient training
        dataset = tf.data.Dataset.from_tensor_slices(np.concatenate([x_norm, y_norm], axis=1).astype(np.float32))
        dataset = (dataset.cache()
                   .shuffle(len(x_norm))
                   .batch(cfg.WGAN_BATCH_SIZE, drop_remainder=True)
                   .repeat().prefetch(tf.data.AUTOTUNE))
        dataset_iter = iter(dataset)

        # Initialize loss tracking
        c_losses, g_losses = [], []
        log_interval = 100  # Log losses every 100 iterations
        
        # Debug: Track loss components at certain iterations
        debug_iterations = [0, 1000, 5000, 10000, 14900]

        # Run the training loop and collect losses
        # Standard WGAN training loop
        for i in tqdm(range(cfg.WGAN_N_ITERATIONS), desc="    [SIM] WGAN Training"):
            # Perform training step and record losses
            c_loss, g_loss = self._train_step(next(dataset_iter))
            
            # Debug: Print loss components at key iterations
            if i in debug_iterations:
                # Get detailed breakdown of critic loss components
                batch = next(dataset_iter)
                hist_batch = batch[:, :cfg.WGAN_WINDOW_SIZE]
                noise = tf.random.normal((tf.shape(hist_batch)[0], cfg.WGAN_Z_DIM))
                fake_future = self.g_net([hist_batch, noise], training=False)
                fake_sequences = tf.concat([hist_batch, fake_future], axis=1)
                
                real_score = tf.reduce_mean(self.c_net(batch, training=False))
                fake_score = tf.reduce_mean(self.c_net(fake_sequences, training=False))
                gp = self._gradient_penalty(batch, fake_sequences)
                
                wasserstein = fake_score - real_score
                gp_term = cfg.WGAN_GP_LAMBDA * gp
                
                print(f"\n[Iter {i}] Critic Loss Breakdown:")
                print(f"  Real score: {real_score.numpy():.4f}")
                print(f"  Fake score: {fake_score.numpy():.4f}")
                print(f"  Wasserstein (F-R): {wasserstein.numpy():.4f}")
                print(f"  GP term (λ*GP): {gp_term.numpy():.4f}")
                print(f"  Total C_loss: {(wasserstein + gp_term).numpy():.4f}\n")
            
            # Track losses periodically to avoid memory overhead
            if i % log_interval == 0:
                c_losses.append(float(c_loss.numpy()))
                g_losses.append(float(g_loss.numpy()))
        
        # Save artifacts if artifact directory is configured
        if self.artifact_dir:
            print(f"    [SIM] Saving artifacts to {self.artifact_dir}...")
            
            # Save generator and critic weights
            gen_path = os.path.join(self.artifact_dir, f'{self.run_name}_generator.weights.h5')
            critic_path = os.path.join(self.artifact_dir, f'{self.run_name}_critic.weights.h5')
            self.g_net.save_weights(gen_path)
            self.c_net.save_weights(critic_path)
            print(f"    [SIM] Saved generator weights to {gen_path}")
            print(f"    [SIM] Saved critic weights to {critic_path}")
            
            # Save scalers for reproducible generation (critical for transfer learning)
            scaler_x_path = os.path.join(self.artifact_dir, f'{self.run_name}_scaler_x.joblib')
            scaler_y_path = os.path.join(self.artifact_dir, f'{self.run_name}_scaler_y.joblib')
            joblib.dump(self.scaler_x, scaler_x_path)
            joblib.dump(self.scaler_y, scaler_y_path)
            print(f"    [SIM] Saved scalers to {scaler_x_path} and {scaler_y_path}")
            
            # Save loss histories as numpy arrays for later analysis
            loss_path = os.path.join(self.artifact_dir, f'{self.run_name}_losses.npz')
            np.savez(loss_path, 
                     critic_losses=np.array(c_losses), 
                     generator_losses=np.array(g_losses),
                     iterations=np.arange(0, cfg.WGAN_N_ITERATIONS, log_interval))
            print(f"    [SIM] Saved loss history to {loss_path}")
            
            # Save losses as CSV for easy analysis
            loss_csv_path = os.path.join(self.artifact_dir, f'{self.run_name}_losses.csv')
            loss_df = pd.DataFrame({
                'iteration': np.arange(0, cfg.WGAN_N_ITERATIONS, log_interval),
                'critic_loss': c_losses,
                'generator_loss': g_losses
            })
            loss_df.to_csv(loss_csv_path, index=False)
            print(f"    [SIM] Saved loss CSV to {loss_csv_path}")
            
            # Plot and save training loss curves
            self._plot_losses(c_losses, g_losses, log_interval)
            print("    [SIM] Training artifacts saved successfully.")
    
    def _plot_losses(self, c_losses, g_losses, log_interval):
        """Plot and save training loss curves.
        
        Args:
            c_losses: List of critic losses
            g_losses: List of generator losses
            log_interval: Interval at which losses were logged
        """
        iterations = np.arange(0, len(c_losses) * log_interval, log_interval)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot critic loss
        ax1.plot(iterations, c_losses, linewidth=1.5, color='#2E86AB', alpha=0.8)
        ax1.set_xlabel('Iteration', fontsize=11)
        ax1.set_ylabel('Critic Loss', fontsize=11)
        ax1.set_title('WGAN Critic Loss During Training', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Plot generator loss
        ax2.plot(iterations, g_losses, linewidth=1.5, color='#A23B72', alpha=0.8)
        ax2.set_xlabel('Iteration', fontsize=11)
        ax2.set_ylabel('Generator Loss', fontsize=11)
        ax2.set_title('WGAN Generator Loss During Training', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save the plot
        plot_path = os.path.join(self.artifact_dir, f'{self.run_name}_training_losses.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"    [SIM] Saved loss plot to {plot_path}")

    def generate_training_paths(self, hist_prices, n_paths, align_distribution=False):
        """Generates synthetic training paths using the trained WGAN.
        
        Args:
            hist_prices: Historical price data to use as context
            n_paths: Number of synthetic paths to generate
            align_distribution: If True, rescale generated returns to match historical mean/std.
                              If False, use raw generated returns without alignment.
        
        Returns:
            List of synthetic price paths
        """
        print("    [SIM] Generating training paths from trained WGAN...")
        log_returns = np.diff(np.log(hist_prices))
        context = self.scaler_x.transform(log_returns[-cfg.WGAN_WINDOW_SIZE:].reshape(1, -1))
        hist_mean, hist_std = log_returns.mean(), log_returns.std()

        paths = []
        for _ in range(n_paths):
            noise = self.rng.normal(size=(1, cfg.WGAN_Z_DIM))
            gen_norm = self.g_net([context, noise], training=False).numpy()

            # Inverse transform to get generated returns
            gen_returns = self.scaler_y.inverse_transform(gen_norm)[0]
            
            # Optional: rescale to match historical distribution
            # This ensures generated paths have similar statistical properties to training data
            if align_distribution and gen_returns.std() > 0:
                gen_returns = hist_mean + (gen_returns - gen_returns.mean()) / gen_returns.std() * hist_std

            # Convert log-returns to a price path
            path = [hist_prices[-1]]
            for ret in gen_returns:
                path.append(path[-1] * np.exp(ret))
            paths.append(path)
        return paths

    def train_and_generate_returns(self, hist_prices, n_total_paths, align_distribution=False):
        """Trains the WGAN and generates a large set of log-returns for statistical analysis.
        
        Args:
            hist_prices: Historical price data for training
            n_total_paths: Total number of return samples to generate
            align_distribution: If True, rescale generated returns to match historical mean/std.
                              If False, use raw generated returns without alignment.
        
        Returns:
            Tuple of (historical_returns, generated_returns)
        """
        print("    [WGAN] Training WGAN-GP for statistical analysis...")
        self.train(hist_prices)

        print("    [WGAN] Generating log-return distributions from trained model...")
        log_returns = np.diff(np.log(hist_prices))
        x_data = []
        for i in range(cfg.WGAN_WINDOW_SIZE, len(log_returns) - cfg.HORIZON + 1):
            x_data.append(log_returns[i - cfg.WGAN_WINDOW_SIZE:i])
        x_norm = self.scaler_x.transform(np.array(x_data))

        # Prepare historical contexts for generation
        n_contexts = min(1000, len(x_norm))
        if n_contexts == 0:
            raise ValueError("Not enough data to form context windows (check WGAN_WINDOW_SIZE/HORIZON).")
        
        n_samples_per_context = max(1, n_total_paths // n_contexts)
        print(f"    [WGAN] Using {n_contexts} historical windows, generating {n_samples_per_context} samples each.")
        test_hist_contexts = tf.constant(x_norm[:n_contexts])

        all_generated = []
        for _ in range(n_samples_per_context):
            test_noise = tf.random.normal((n_contexts, cfg.WGAN_Z_DIM))
            generated_batch = self.g_net([test_hist_contexts, test_noise], training=False).numpy()
            all_generated.append(generated_batch)

        generated_returns = np.concatenate(all_generated, axis=0)
        generated_returns = self.scaler_y.inverse_transform(generated_returns)

        # Optional: align generated distribution with historical distribution
        # This is useful for ensuring statistical consistency with training data
        if align_distribution:
            hist_mean, hist_std = log_returns.mean(), log_returns.std()
            gen_mean, gen_std = generated_returns.mean(), generated_returns.std()
            if gen_std > 0:
                centered_returns = hist_mean + (generated_returns - gen_mean) / gen_std * hist_std
            else:
                centered_returns = generated_returns + (hist_mean - gen_mean)
            return log_returns, centered_returns.flatten()
        else:
            return log_returns, generated_returns.flatten()