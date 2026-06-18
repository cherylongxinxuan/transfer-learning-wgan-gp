import numpy as np

# --- Reproduction Seeds ---
TRUE_SIM_SEED = 888
GBM_SIM_SEED = 888
CEV_SIM_SEED = 888
HESTON_SIM_SEED = 888
WGAN_SIM_SEED = 888

# --- General Simulation Settings ---
N_PARALLEL_WORLDS = 50  # Number of parallel simulations for robust metric calculation.
S0 = 100.  # Initial stock price for all simulations.
W0 = 10000.  # Initial portfolio wealth for all agents.
HISTORICAL_DAYS = 1008  # Number of days for historical data generation (~4 years).
DT = 1 / 252  # Daily time step, assuming 252 trading days a year.
RISK_FREE_RATE_YEARLY = .03  # Annual risk-free rate.
RISK_FREE_RATE_DAILY = RISK_FREE_RATE_YEARLY * DT
STATE_WINDOW = 5  # Rolling window size for state features (e.g., return, volatility).
TIME_IDX = 2  # The index for the time remaining (t_remaining) in the current episode.

# --- Reinforcement Learning Agent Hyperparameters ---
EPISODES = 1500  # Number of training episodes for the agent.
HORIZON = 5  # Investment horizon for each episode (in days).
ACTION_GRID = np.linspace(-.5, 1., 41)  # Portfolio weights for the risky asset.
BUFFER_CAPACITY = 10000  # Total capacity of the replay buffer.
BATCH_SIZE = 32  # Batch size for sampling from the replay buffer.
GAMMA_RL_DQN = .97  # Discount factor for the DQN agent.
GAMMA_RL_SPERL = .95  # Discount factor for the SPERL agent.
TAU = .005  # Soft update factor for the target network.
EPS_START = 1.  # Initial exploration rate (epsilon).
EPS_MIN = 0.05  # Minimum exploration rate.
EPS_DECAY = 0.997  # Multiplicative decay factor for epsilon.
LAMBDA_SPERL = 1.  # Risk-aversion penalty for SPERL's mean-variance utility.

# --- WGAN-GP Simulator Hyperparameters ---
WGAN_WINDOW_SIZE = 100  # Number of historical returns for the generator's input condition.
WGAN_Z_DIM = 64  # Dimension of the latent noise vector (z).
WGAN_N_ITERATIONS = 15000  # Total training steps (batches) for the WGAN-GP.
WGAN_BATCH_SIZE = 64  # Batch size for sampling for the WGAN-GP.
WGAN_CRITIC_ITERS = 2  # Number of critic updates per generator update.
WGAN_CRITIC_LR = 5e-5  # Learning rate for the WGAN critic optimizer.
WGAN_GENERATOR_LR = 2e-4  # Learning rate for the WGAN generator optimizer.
WGAN_GP_LAMBDA = 12.  # Coefficient for the gradient penalty in the WGAN-GP loss.

# --- True Market Environment Parameters ---
# Geometric Brownian Motion (GBM)
GBM_MU_TRUE = .12  # Annualized drift.
GBM_SIGMA_TRUE = .2  # Annualized volatility.

# Constant Elasticity of Variance (CEV)
CEV_MU_TRUE = .12  # Annualized drift.
CEV_SIGMA_TRUE = .2  # Volatility parameter.
CEV_GAMMA_TRUE = .85  # Elasticity parameter.

# Heston Stochastic Volatility Model
V0 = .04  # Initial variance.
MU_TRUE = .12  # True drift of the stock price.
KAPPA_TRUE = 2.  # Mean-reversion rate for variance.
THETA_TRUE = .04  # Long-run average variance.
XI_TRUE = .3  # Volatility of volatility (vol-of-vol).
RHO_TRUE = -.7  # Correlation between stock and variance processes.