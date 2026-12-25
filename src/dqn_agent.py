"""PyTorch DQN agent for the wind-turbine maintenance decision problem.

Standard deep Q-network over the 5-dim state space with the discrete
3-action space (0 continue, 1 escalate, 2 intervene). The safety action mask
(``q_t > tau_critical`` forbids continue) is consumed exactly as the
environment exposes it in ``info["action_mask"]``; the constrained variant
enforces it in epsilon-greedy exploration, greedy evaluation, and the
Bellman target (masked max over allowed actions). The unconstrained variant
uses an all-ones mask throughout, so the two variants differ ONLY by the
safety mask used in evaluation.

Hyperparameters are defined in ``env_config.DQN``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from env_config import DQN


def _masked_argmax(q: np.ndarray, mask: np.ndarray) -> int:
    """Highest Q-value over allowed actions; on exact tie the lowest index."""
    qq = np.where(mask > 0, q, -np.inf)
    return int(np.argmax(qq))


class QNetwork(nn.Module):
    """Small MLP Q-function: state (5) -> action values (3)."""

    def __init__(self, in_dim: int = 5, n_actions: int = 3,
                 hidden: Optional[Sequence[int]] = None):
        super().__init__()
        hidden = list(DQN["hidden"] if hidden is None else hidden)
        layers = [nn.Linear(in_dim, hidden[0]), nn.ReLU()]
        for w_in, w_out in zip(hidden[:-1], hidden[1:]):
            layers += [nn.Linear(w_in, w_out), nn.ReLU()]
        layers.append(nn.Linear(hidden[-1], n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-capacity FIFO replay buffer over numpy arrays."""

    def __init__(self, capacity: int, rng: np.random.Generator | None = None):
        self.capacity = int(capacity)
        self._rng = rng if rng is not None else np.random.default_rng(0)
        self._s, self._a, self._r = None, None, None
        self._s2, self._done, self._mask2 = None, None, None
        self._pos = 0
        self._size = 0

    def add(self, s, a, r, s2, done, mask2):
        if self._s is None:
            self._s = np.empty((self.capacity, len(s)), dtype=np.float32)
            self._s2 = np.empty_like(self._s)
            self._a = np.empty(self.capacity, dtype=np.int64)
            self._r = np.empty(self.capacity, dtype=np.float32)
            self._done = np.empty(self.capacity, dtype=np.bool_)
            self._mask2 = np.empty((self.capacity, 3), dtype=np.int8)
        i = self._pos
        self._s[i] = s
        self._a[i] = a
        self._r[i] = r
        self._s2[i] = s2
        self._done[i] = done
        self._mask2[i] = mask2
        self._pos = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self._rng.integers(0, self._size, size=batch_size)
        return (
            torch.from_numpy(self._s[idx]),
            torch.from_numpy(self._a[idx]),
            torch.from_numpy(self._r[idx]),
            torch.from_numpy(self._s2[idx]),
            torch.from_numpy(self._done[idx]),
            torch.from_numpy(self._mask2[idx]),
        )

    def __len__(self) -> int:
        return self._size


class DQNAgent:
    """Standard DQN with a periodically hard-synced target network."""

    def __init__(self, in_dim: int = 5, n_actions: int = 3,
                 seed: int = 0, device: str = "cpu",
                 lr: Optional[float] = None, gamma: Optional[float] = None):
        torch.manual_seed(seed)
        self.seed = int(seed)
        self.device = device
        self.q = QNetwork(in_dim, n_actions).to(device)
        self.target = QNetwork(in_dim, n_actions).to(device)
        self.target.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(
            self.q.parameters(), lr=DQN["lr"] if lr is None else float(lr))
        self.gamma = float(DQN["gamma"] if gamma is None else gamma)
        self.target_update_freq = int(DQN["target_update_freq"])
        self.steps = 0
        self._rng = np.random.default_rng(seed)
        self._n_actions = int(n_actions)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------
    def act(self, obs: np.ndarray, epsilon: float,
            mask: Optional[np.ndarray] = None) -> int:
        """Epsilon-greedy over the actions allowed by ``mask`` (if given)."""
        if mask is None:
            mask = np.ones(self._n_actions, dtype=np.int8)
        if self._rng.random() < epsilon:
            allowed = np.flatnonzero(mask > 0)
            return int(self._rng.choice(allowed))
        return self.greedy_action(obs, mask)

    def greedy_action(self, obs: np.ndarray,
                      mask: Optional[np.ndarray] = None) -> int:
        """Highest Q-value among allowed actions (masked argmax)."""
        if mask is None:
            mask = np.ones(self._n_actions, dtype=np.int8)
        self.q.eval()
        with torch.no_grad():
            q = self.q(torch.as_tensor(np.asarray(obs, dtype=np.float32),
                                       device=self.device)).cpu().numpy()
        return _masked_argmax(q, np.asarray(mask))

    # ------------------------------------------------------------------
    # Learning
    # ------------------------------------------------------------------
    def train_step(self, batch) -> float:
        """One gradient step with the masked-argmax Bellman target."""
        s, a, r, s2, done, mask2 = batch
        q_s = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q2 = self.target(s2)
            q2 = q2.masked_fill(
                torch.as_tensor(mask2 == 0, dtype=torch.bool), -1e9)
            q_max = q2.max(dim=1).values
            target = r + self.gamma * q_max * (~done).float()
        loss = nn.functional.smooth_l1_loss(q_s, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target.load_state_dict(self.q.state_dict())
        return float(loss.detach().cpu().item())

    def train_mode(self):
        self.q.train()

    def eval_mode(self):
        self.q.eval()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"seed": self.seed, "state_dict": self.q.state_dict(),
                    "config": DQN}, path)

    @classmethod
    def load(cls, path, **kwargs):
        ckpt = torch.load(path, map_location="cpu")
        agent = cls(seed=ckpt["seed"], **kwargs)
        agent.q.load_state_dict(ckpt["state_dict"])
        agent.target.load_state_dict(ckpt["state_dict"])
        return agent
