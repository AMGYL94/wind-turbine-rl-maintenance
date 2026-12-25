"""Gymnasium replay environment for the wind-turbine maintenance decision problem.

- State:      s_t = [h_t, dh_t, p_t, e_t, a_t]
- Actions:    0 continue, 1 escalate (one-time transition), 2 intervene (terminates)
- Risk proxy: q_t = min(1, 0.5 h/10 + 0.35 min(p,3)/3 + 0.15 max(0, dh/10))
- Structural: e_t = 1  =>  escalate structurally unavailable (both variants)
- Safety:     q_t > 0.8  =>  continue masked (constrained variant only)

info semantics: ``info["date"]``/``info["step"]``/``info["q"]`` report the
decision-time day; ``obs`` and ``info["action_mask"]`` describe the returned
NEXT state (Gymnasium convention), i.e. the state the agent must act on in the
next decision step. At terminal transitions the episode is over and the mask
is irrelevant (consumers replace it with all-ones).

Episode data are prepared offline (see ``prepare_episodes.py``) and supplied as
``Episode`` objects. All metadata (episode/turbine IDs, event type, dates)
appear only in the ``info`` dict, never in the observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as Date
from typing import Dict, Optional, Sequence

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from env_config import HEALTH, RISK, REWARD, SAFETY, EPISODE

ACT_CONTINUE, ACT_ESCALATE, ACT_INTERVENE = 0, 1, 2
ACTION_NAMES = {0: "continue", 1: "escalate", 2: "intervene"}


def load_episodes(csv_path):
    """Load the prepared episode dataset (see prepare_episodes.py) into
    ``Episode`` objects, grouped by episode_id in file order."""
    import csv as _csv
    from collections import OrderedDict

    groups = OrderedDict()
    with open(csv_path, encoding="utf-8") as f:
        for row in _csv.DictReader(f):
            groups.setdefault(row["episode_id"], []).append(row)
    episodes = []
    for eid, rows in groups.items():
        first = rows[0]
        days = [
            DayRecord(
                date=Date.fromisoformat(r["date"]),
                h=float(r["h"]),
                dh=float(r["dh"]),
                p=float(r["p"]),
                a=float(r["a"]),
                n_operating=int(r["n_operating"]),
            )
            for r in rows
        ]
        episodes.append(
            Episode(
                episode_id=eid,
                event_id=int(first["event_id"]),
                turbine_id=int(first["turbine_id"]),
                event_type=first["event_type"],
                endpoint=Date.fromisoformat(first["endpoint"]),
                days=days,
            )
        )
    return episodes


@dataclass(frozen=True)
class DayRecord:
    """One calendar day of prepared health information (no agent-driven state)."""

    date: Date
    h: float          # clipped health magnitude [0, 10]
    dh: float         # causal health trend [-10, 10]
    p: float          # persistence / run length [0, horizon]
    a: float          # availability flag {0, 1}
    n_operating: int  # raw operating-row count (metadata only)


@dataclass(frozen=True)
class Episode:
    """A 30-day replay episode ending at the recorded endpoint."""

    episode_id: str
    event_id: int
    turbine_id: int
    event_type: str          # "anomaly" | "normal"
    endpoint: Date
    days: Sequence[DayRecord]

    @property
    def n_steps(self) -> int:
        return len(self.days)

    @property
    def start_date(self) -> Date:
        return self.days[0].date

    @property
    def end_date(self) -> Date:
        return self.days[-1].date


class WindMaintenanceEnv(gym.Env):
    """Replay-based maintenance decision environment.

    Parameters
    ----------
    episodes : sequence of Episode
        Prepared replay episodes (anomaly and normal).
    mask_enabled : bool
        Enforce the safety action mask (True = constrained environment,
        False = unconstrained environment). The two variants differ ONLY in
        this enforcement.
    reward_overrides : dict, optional
        Optional reward parameter overrides (see env_config.REWARD).
    """

    metadata = {"render_modes": []}

    def __init__(self, episodes, mask_enabled: bool = True,
                 reward_overrides: Optional[dict] = None,
                 safety_overrides: Optional[dict] = None, seed=None):
        super().__init__()
        self.episodes: Dict[str, Episode] = {ep.episode_id: ep for ep in episodes}
        self.episode_ids = list(self.episodes)
        self.mask_enabled = bool(mask_enabled)
        self.rw = dict(REWARD)
        if reward_overrides:
            self.rw.update(reward_overrides)
        self.sf = dict(SAFETY)
        if safety_overrides:
            self.sf.update(safety_overrides)

        self.observation_space = spaces.Box(
            low=np.array([0.0, -10.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([10.0, 10.0, float(EPISODE["horizon_days"]), 1.0, 1.0],
                          dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)

        self._rng = np.random.default_rng(seed)
        self._ep: Optional[Episode] = None
        self._t = 0
        self._escalated = 0
        self._cum = 0.0

    # ------------------------------------------------------------------
    # Risk proxy (single definition used for reward, mask and logging)
    # ------------------------------------------------------------------
    def q(self, h: float, dh: float, p: float) -> float:
        q = (
            RISK["beta_h"] * min(float(h), HEALTH["clip"]) / HEALTH["clip"]
            + RISK["beta_p"] * min(float(p), 3.0) / 3.0
            + RISK["beta_t"] * max(0.0, float(dh)) / HEALTH["clip"]
        )
        return float(min(1.0, max(0.0, q)))

    def _current_q(self) -> float:
        d = self._ep.days[self._t]
        return self.q(d.h, d.dh, d.p)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        eid = None
        if options and "episode_id" in options:
            eid = options["episode_id"]
            if eid not in self.episodes:
                raise ValueError(
                    f"unknown episode_id {eid!r}; available: {sorted(self.episodes)}")
        if eid is None:
            eid = str(self._rng.choice(self.episode_ids))
        self._ep = self.episodes[eid]
        self._t = 0
        self._escalated = 0
        self._cum = 0.0
        return self._obs(), self._info(terminal_reason=None)

    def action_mask(self) -> np.ndarray:
        """Structural + safety mask of available actions (1 = available).

        Structural (BOTH variants): escalation is a one-time transition into
        persistent enhanced-monitoring mode; once escalated (e=1) the escalate
        action is structurally unavailable.

        Safety (``mask_enabled`` only): when q_t > tau_critical the continue
        action is unavailable. If the episode is already escalated and the
        risk is critical, intervention is the only admissible action.
        """
        mask = np.ones(3, dtype=np.int8)
        if self._escalated == 1:
            mask[ACT_ESCALATE] = 0
        if self.mask_enabled and self._current_q() > self.sf["tau_critical"]:
            mask[ACT_CONTINUE] = 0
        return mask

    def step(self, action):
        action = int(action)
        if action not in ACTION_NAMES:
            raise ValueError(f"invalid action {action!r}")
        mask = self.action_mask()
        if mask[action] == 0:
            raise ValueError(
                f"action {action} ({ACTION_NAMES[action]}) not admissible on "
                f"{self._ep.days[self._t].date}: structural "
                f"(e={self._escalated}, q={self._current_q():.3f}) or safety "
                f"(tau_critical={self.sf['tau_critical']}) mask forbids it")

        t0 = self._t                    # decision-time step
        d = self._ep.days[t0]           # decision-time day
        q = self.q(d.h, d.dh, d.p)
        terminal = False
        reason = None

        if action == ACT_INTERVENE:
            if self._ep.event_type == "anomaly":
                r = (self.rw["C_f"] * q - self.rw["C_i"]
                     - self.rw["P_prem"] * (1.0 - q))
            else:
                r = -self.rw["C_false"]
            terminal, reason = True, "intervention"
        else:
            if action == ACT_CONTINUE:
                r = -self.rw["c_m"] - self.rw["lambda_r"] * q
            else:  # escalate (only reachable from e=0; structural mask blocks
                   # action 1 once escalated, so the else branch is dead code)
                if self._escalated == 0:
                    r = -self.rw["c_e"]
                    self._escalated = 1
                else:
                    r = 0.0
            if t0 == self._ep.n_steps - 1:
                # Endpoint reached without intervention: apply terminal
                # reward exactly once.
                if self._ep.event_type == "anomaly":
                    r += -self.rw["C_f"]
                    reason = "anomaly_endpoint_failure"
                else:
                    r += self.rw["r_ok"]
                    reason = "normal_endpoint_exhaustion"
                terminal = True
            else:
                self._t += 1

        self._cum += r
        info = self._info(terminal_reason=reason, t0=t0, date0=d.date,
                          q=q, action=action, reward=float(r))
        return self._obs(), float(r), terminal, False, info

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        d = self._ep.days[self._t]
        return np.array([d.h, d.dh, d.p, float(self._escalated), d.a],
                        dtype=np.float32)

    def _info(self, terminal_reason, t0=None, date0=None, **kw) -> dict:
        # Report the decision-time day/step (t0); ``_obs()`` returns the next
        # state per Gymnasium convention. Fall back to the current position
        # (used by reset()).
        if t0 is None:
            t0 = self._t
        if date0 is None and self._ep is not None:
            date0 = self._ep.days[t0].date
        info = {
            "episode_id": self._ep.episode_id,
            "event_id": self._ep.event_id,
            "turbine_id": self._ep.turbine_id,
            "event_type": self._ep.event_type,
            "date": date0.isoformat() if date0 is not None else None,
            "step": int(t0),
            "escalated": int(self._escalated),
            "action_mask": self.action_mask(),
            "cumulative_reward": self._cum,
            "terminal_reason": terminal_reason,
        }
        info.update(kw)
        return info
