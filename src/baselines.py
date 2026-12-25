"""Non-RL baseline policies for the wind-turbine maintenance decision problem.

All policies consume exactly the observable state vector
``obs = [h, dh, p, e, a]`` (float32) and return an action in {0, 1, 2}.
They never receive episode metadata (anomaly/normal identity, event/turbine
IDs, endpoints, remaining time, or future observations).

- FixedThresholdPolicy: intervene when h_t >= tau_h, else continue.
- PersistencePolicy:    intervene when h_t >= tau_h for k consecutive valid
                        decision days (counter held on unavailable days).
- MyopicPolicy:         label-blind, chooses the action with the best immediate
                        one-step score under the configured reward model, using the
                        causal risk proxy q_t as a decision weight
                        (risk-weighted immediate utility; q_t is NOT a
                        calibrated probability). Escalation is a one-time
                        transition: once e=1 it is structurally unavailable.
"""

from __future__ import annotations

import numpy as np

from env_config import HEALTH, RISK, REWARD
from replay_env import ACT_CONTINUE, ACT_ESCALATE, ACT_INTERVENE


def q_from_state(h: float, dh: float, p: float) -> float:
    """Causal risk proxy, computed from the observation only.

    Identical formula to the environment's ``q`` (single definition).
    """
    q = (
        RISK["beta_h"] * min(float(h), HEALTH["clip"]) / HEALTH["clip"]
        + RISK["beta_p"] * min(float(p), 3.0) / 3.0
        + RISK["beta_t"] * max(0.0, float(dh)) / HEALTH["clip"]
    )
    return float(min(1.0, max(0.0, q)))


def argmax_tiebreak(values):
    """Highest value; on exact tie, the lowest index (deterministic)."""
    return int(max(range(len(values)), key=lambda i: (values[i], -i)))


class FixedThresholdPolicy:
    """Conventional two-decision threshold baseline: intervene when the
    current clipped health magnitude h_t reaches tau_h; otherwise continue.

    This baseline does not use escalation.
    """

    name = "fixed_threshold"

    def __init__(self, tau_h: float):
        self.tau_h = float(tau_h)

    def reset(self):
        pass

    def choose_action(self, obs: np.ndarray) -> int:
        h = float(obs[0])
        return ACT_INTERVENE if h >= self.tau_h else ACT_CONTINUE


class PersistencePolicy:
    """Intervene when h_t >= tau_h for at least k consecutive VALID decision
    days.

    Counter semantics (simplest causal implementation consistent with the
    state/hold semantics):
      - valid day (a=1), h >= tau_h : counter += 1
      - valid day (a=1), h <  tau_h : counter = 0
      - unavailable day (a=0)       : counter held (no increment, no reset)
    The baseline uses its own valid-day counter; it does not use the state
    persistence variable p_t (which is tied to the health pipeline's alarm
    threshold, not to tau_h). It does not use escalation.
    """

    name = "persistence"

    def __init__(self, tau_h: float, k: int):
        self.tau_h = float(tau_h)
        self.k = int(k)

    def reset(self):
        self._count = 0

    def choose_action(self, obs: np.ndarray) -> int:
        h, a = float(obs[0]), float(obs[4])
        if a > 0.5:
            self._count = self._count + 1 if h >= self.tau_h else 0
        return ACT_INTERVENE if self._count >= self.k else ACT_CONTINUE


class MyopicPolicy:
    """Label-blind myopic cost-sensitive policy.

    At each day the policy chooses the action with the best IMMEDIATE
    one-step score under the reward model, ignoring future
    consequences. It never observes the episode's anomaly/normal identity,
    event/turbine identity, endpoint, or remaining time.

    The environment's intervention reward depends on the hidden terminal type
    (anomaly vs normal branch). Because the policy is label-blind it cannot
    form an expectation; instead it evaluates a deterministic RISK-WEIGHTED
    immediate utility with the causal risk proxy q_t as a continuous decision
    weight between the two branches:

        U_int(s_t) = q_t * (C_f q_t - C_i - P_prem (1 - q_t))
                     + (1 - q_t) * (-C_false)

    q_t is a bounded causal risk score derived from [h, dh, p]; it is NOT a
    calibrated probability of anomaly membership or failure, and U_int is a
    decision score, not an expected reward.

    Action scores (escalation is structurally unavailable once e=1; the
    policy then chooses between continue and intervene only):
        continue : -c_m - lambda_r q_t
        escalate : -c_e (from e=0 only; not scored at e=1)
        intervene: U_int(s_t) above

    Ties are broken deterministically toward the lowest action index.
    """

    name = "myopic"

    def __init__(self, reward: dict | None = None):
        self.rw = dict(REWARD if reward is None else {**REWARD, **reward})

    def reset(self):
        pass

    def intervene_value(self, q: float) -> float:
        """Label-blind risk-weighted immediate intervention score."""
        anom = (self.rw["C_f"] * q - self.rw["C_i"]
                - self.rw["P_prem"] * (1.0 - q))
        return float(q * anom + (1.0 - q) * (-self.rw["C_false"]))

    def action_values(self, obs: np.ndarray):
        h, dh, p, e = (float(obs[0]), float(obs[1]), float(obs[2]),
                       float(obs[3]))
        q = q_from_state(h, dh, p)
        v_cont = -self.rw["c_m"] - self.rw["lambda_r"] * q
        v_esc = (-self.rw["c_e"] if e < 0.5
                 else -np.inf)   # structurally unavailable once escalated
        v_int = self.intervene_value(q)
        return v_cont, v_esc, v_int, q

    def choose_action(self, obs: np.ndarray) -> int:
        v_cont, v_esc, v_int, _ = self.action_values(obs)
        return argmax_tiebreak([v_cont, v_esc, v_int])
