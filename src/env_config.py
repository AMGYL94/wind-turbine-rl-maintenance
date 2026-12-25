"""Environment configuration.

Single location for every numerical parameter used by the replay environment.
The default values are used in the reported evaluation; sensitivity analyses
vary only the parameters named in their scripts.
"""

# ---------------------------------------------------------------------------
# Health-indicator constants
# ---------------------------------------------------------------------------
HEALTH = {
    "clip": 10.0,               # health magnitude clipped to [0, 10]
    "valid_rows": 30,           # min status-0 observations for a valid day
    "ewma_alpha": 0.35,         # causal EWMA smoothing
    "charge_amp": 0.05,         # battery-charge activity threshold (A)
    "threshold_quantile": 0.99,  # calibration quantile for alarm thresholds
    "persist_days": 3,          # persistence criterion (days)
}

# Risk proxy weights
RISK = {
    "beta_h": 0.5,
    "beta_p": 0.35,
    "beta_t": 0.15,
}

# ---------------------------------------------------------------------------
# Reward parameters (normalized, dimensionless)
# ---------------------------------------------------------------------------
REWARD = {
    "c_m": 0.01,      # per-step monitoring cost
    "lambda_r": 0.02,  # risk weight in the continue reward
    "c_e": 0.05,      # one-time escalation cost
    "C_i": 0.20,      # intervention cost (anomaly) - no escalation discount
    "C_false": 0.10,  # false-intervention penalty (normal episode)
    "P_prem": 0.80,   # premature-intervention penalty
    "C_f": 1.0,       # failure penalty (reference unit, largest magnitude)
    "r_ok": 0.2,      # normal-exhaustion terminal reward
}

# ---------------------------------------------------------------------------
# Safety constraint
# ---------------------------------------------------------------------------
SAFETY = {
    "tau_critical": 0.8,  # q_t > tau_critical  =>  continue action masked
}

# ---------------------------------------------------------------------------
# Episode construction
# ---------------------------------------------------------------------------
EPISODE = {
    "horizon_days": 30,  # fixed decision horizon ending at the recorded end
    "warmup_days": 10,   # causal warm-up days before the episode window
}

# ---------------------------------------------------------------------------
# DQN training hyperparameters
# ---------------------------------------------------------------------------
DQN = {
    "hidden": [64, 64],       # MLP hidden widths (5-dim state -> 3 actions)
    "gamma": 0.99,            # discount factor (varied in the sensitivity analysis)
    "lr": 1e-3,
    "batch_size": 64,
    "buffer_size": 50000,
    "train_epochs": 3000,     # experience-collection episodes per run
    "updates_per_epoch": 8,   # gradient updates per collected episode
    "target_update_freq": 1000,  # hard target-network sync (gradient steps)
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_anneal_frac": 0.6,  # fraction of epochs over which eps decays
    "seeds": [0, 1, 2],       # fixed evaluation seeds
}
