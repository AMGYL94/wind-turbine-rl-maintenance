"""LOTO training and evaluation of the two DQN variants.

Design
------
Same leave-one-turbine-out (LOTO) outer evaluation as the fixed baselines
(``evaluate_baselines.py``): per outer fold the episodes of one turbine are
held out as the test group; the DQN is trained on the remaining turbines'
episodes. Events 15 and 66 (asset 12) always stay in the same group via the
fixed ``loto_folds.csv`` assignments.

Variants (differ ONLY by the additional safety action mask):
  - unconstrained : trained and evaluated with ``mask_enabled=False``;
  - constrained   : trained and evaluated with ``mask_enabled=True``
                    (continue masked whenever q_t > tau_critical = 0.8).
The STRUCTURAL mask (escalation is a one-time transition; once e=1 the
escalate action is structurally unavailable) is shared by both variants.

Hyperparameter selection (per outer fold, non-test turbines only):
  - small grid over learning rate and discount factor; all other
    hyperparameters are fixed at the ``env_config.DQN`` defaults;
  - inner leave-one-turbine-out over the six non-test turbines: for each
    candidate, train on five turbines (seed 0, reduced budget) and score the
    mean episode cumulative reward on the remaining turbine;
  - selection objective: mean validation cumulative reward aggregated by
    turbine, identical for both variants;
  - the held-out test turbine is never used for selection.

Training sampling: turbine-balanced (sample the turbine uniformly, then the
episode uniformly within that turbine) so turbines with more episodes are not
overrepresented.

Evaluation: greedy rollouts (epsilon = 0) on the held-out turbine's episodes
in the variant's own environment, using the same metrics pipeline as the
baselines (``episode_metrics``), aggregated by held-out turbine and seed.
Critical-state continue decisions are recorded retrospectively as a safety
metric; risk exposure (sum of q over visited decision days) and masked-decision
counts are recorded per episode.

Outputs
-------
  results/models/default_dqn/{variant}/dqn_fold{turbine}_seed{seed}.pt
  results/workbooks/default_dqn_evaluation.xlsx
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from env_config import DQN, REWARD, SAFETY
from replay_env import (WindMaintenanceEnv, load_episodes, ACT_CONTINUE,
                        ACT_ESCALATE, ACT_INTERVENE, ACTION_NAMES)
from dqn_agent import DQNAgent, ReplayBuffer
from baselines import FixedThresholdPolicy, PersistencePolicy, MyopicPolicy
from evaluate_baselines import episode_metrics, rollout

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "results" / "workbooks"
MODELS_DIR = PROJECT_ROOT / "results" / "models" / "default_dqn"
EPISODES_CSV = PROCESSED / "pitch_episodes_daily.csv"
FOLDS_CSV = PROCESSED / "loto_folds.csv"
BASELINE_XLSX = OUT_DIR / "baseline_loto_evaluation.xlsx"

VARIANTS = [("unconstrained", False), ("constrained", True)]
ALL_ONES_MASK = np.ones(3, dtype=np.int8)

# Small hyperparameter grid: only the learning rate and discount factor are
# tuned; everything else stays at the env_config.DQN defaults. Selection uses
# non-test turbines only.
HP_GRID = [
    {"lr": 3e-4, "gamma": 0.95},
    {"lr": 3e-4, "gamma": 0.99},
    {"lr": 1e-3, "gamma": 0.95},
    {"lr": 1e-3, "gamma": 0.99},
]
SELECT_EPOCHS = 800  # reduced training budget for hyperparameter selection


def epsilon_at(epoch: int, n_epochs: int) -> float:
    frac = min(1.0, epoch / (DQN["epsilon_anneal_frac"] * n_epochs))
    return DQN["epsilon_end"] + (DQN["epsilon_start"] - DQN["epsilon_end"]) * (1.0 - frac)


class TurbineBalancedSampler:
    """Sample a turbine uniformly, then an episode uniformly within it."""

    def __init__(self, episodes, rng):
        self.by_turbine = {}
        for e in episodes:
            self.by_turbine.setdefault(e.turbine_id, []).append(e.episode_id)
        self.turbines = sorted(self.by_turbine)
        self._rng = rng

    def sample(self) -> str:
        t = self._rng.choice(self.turbines)
        return str(self._rng.choice(self.by_turbine[t]))


def train_agent(train_episodes, mask_enabled: bool, seed: int,
                epochs: int | None = None, cfg: dict | None = None,
                diag: bool = True, progress: bool = False,
                reward_overrides: dict | None = None):
    """Train one DQN on the fold's training episodes.

    ``updates_per_epoch`` gradient updates are applied after each collected
    episode (the semantics documented in ``env_config.DQN``).
    ``reward_overrides`` (optional) replaces reward parameters during
    training (used by targeted sensitivity retraining; None = configured
    defaults).

    Returns (agent, summary dict, diagnostics DataFrame or None).
    """
    cfg = dict(cfg or {})
    env = WindMaintenanceEnv(train_episodes, mask_enabled=mask_enabled,
                             seed=seed, reward_overrides=reward_overrides)
    agent = DQNAgent(seed=seed, lr=cfg.get("lr"), gamma=cfg.get("gamma"))
    buffer = ReplayBuffer(DQN["buffer_size"],
                          rng=np.random.default_rng(seed + 1))
    sampler = TurbineBalancedSampler(train_episodes,
                                     np.random.default_rng(seed + 2))
    n_epochs = int(DQN["train_epochs"] if epochs is None else epochs)
    probe = np.array([4.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float32)
    losses, returns, act_counts = [], [], [0, 0, 0]
    diag_rows = []
    finite = True
    t0 = time.time()
    for epoch in range(n_epochs):
        agent.train_mode()
        eps = epsilon_at(epoch, n_epochs)
        obs, info = env.reset(options={"episode_id": sampler.sample()})
        mask = np.asarray(info["action_mask"], dtype=np.int8)
        done, ep_ret = False, 0.0
        while not done:
            a = agent.act(obs, eps, mask)
            act_counts[a] += 1
            obs2, r, term, _, info = env.step(a)
            mask2 = (np.asarray(info["action_mask"], dtype=np.int8)
                     if not term else ALL_ONES_MASK)
            buffer.add(obs, a, r, obs2, term, mask2)
            obs, mask = obs2, mask2
            ep_ret += float(r)
            done = term
        for _ in range(DQN["updates_per_epoch"]):
            if len(buffer) >= DQN["batch_size"]:
                l = agent.train_step(buffer.sample(DQN["batch_size"]))
                losses.append(l)
                if not np.isfinite(l):
                    finite = False
        returns.append(ep_ret)
        if diag and (epoch + 1) % 100 == 0:
            with torch.no_grad():
                qmag = float(agent.q(torch.as_tensor(probe)).abs().mean().item())
            if not np.isfinite(qmag):
                finite = False
            diag_rows.append({
                "epoch": epoch + 1, "epsilon": round(eps, 4),
                "mean_loss_recent": (round(float(np.mean(losses[-800:])), 6)
                                     if losses else np.nan),
                "mean_return_recent": round(float(np.mean(returns[-20:])), 5),
                "mean_abs_q_probe": round(qmag, 5),
                "buffer_size": len(buffer),
                "act_continue": act_counts[0],
                "act_escalate": act_counts[1],
                "act_intervene": act_counts[2],
            })
        if progress and (epoch + 1) % 500 == 0:
            print(f"      [train] epoch {epoch + 1}/{n_epochs} "
                  f"({time.time() - t0:.0f}s) "
                  f"loss={float(np.mean(losses[-800:])) if losses else float('nan'):.5f} "
                  f"ret={float(np.mean(returns[-20:])):.4f} "
                  f"actions=({act_counts[0]},{act_counts[1]},{act_counts[2]})",
                  flush=True)
    agent.eval_mode()
    with torch.no_grad():
        qmag_final = float(agent.q(torch.as_tensor(probe)).abs().mean().item())
    summary = {
        "variant": "constrained" if mask_enabled else "unconstrained",
        "seed": seed, "epochs": n_epochs,
        "lr": agent.optimizer.param_groups[0]["lr"],
        "gamma": agent.gamma,
        "mean_loss": round(float(np.mean(losses)), 6) if losses else np.nan,
        "mean_abs_q_probe_final": round(qmag_final, 5),
        "mean_return": round(float(np.mean(returns)), 5),
        "std_return": round(float(np.std(returns)), 5),
        "act_continue": act_counts[0], "act_escalate": act_counts[1],
        "act_intervene": act_counts[2],
        "action_collapse": bool(act_counts[1] == 0 and act_counts[2] == 0),
        "any_nonfinite": bool(not finite),
        "buffer_final": len(buffer),
        "final_epsilon": round(eps, 4),
        "grad_steps": agent.steps,
    }
    return agent, summary, (pd.DataFrame(diag_rows) if diag else None)


def dqn_rollout(episode, agent, mask_enabled: bool,
                reward_overrides: dict | None = None):
    """Greedy rollout on one episode; (trajectory DataFrame, cum, reason).

    Deterministic (epsilon = 0). Produces the same per-decision rows as the
    baseline rollout so the identical ``episode_metrics`` pipeline applies.
    ``reward_overrides`` (optional) re-evaluates the realized rewards under
    alternative reward parameters without changing the policy.
    """
    env = WindMaintenanceEnv([episode], mask_enabled=mask_enabled,
                             reward_overrides=reward_overrides)
    obs, info = env.reset(options={"episode_id": episode.episode_id})
    mask = np.asarray(info["action_mask"], dtype=np.int8)
    rows = []
    cum = 0.0
    reason = None
    for _ in range(episode.n_steps):
        e0 = float(obs[3])          # decision-time escalation flag
        a = agent.greedy_action(obs, mask)
        if mask[a] == 0:
            raise RuntimeError(
                f"greedy action {a} ({ACTION_NAMES[a]}) violates the action "
                f"mask on {info['date']} (q={info['q']:.3f}, e={e0})")
        obs, r, term, _, info = env.step(a)
        rows.append({"date": info["date"], "h": float(obs[0]), "dh": float(obs[1]),
                     "p": float(obs[2]), "e0": e0,
                     "e": float(obs[3]), "a": float(obs[4]),
                     "q": info["q"], "action": int(info["action"]),
                     "action_name": ACTION_NAMES[int(info["action"])],
                     "reward": float(r), "cum": float(info["cumulative_reward"]),
                     "critical_state": int(info["q"] > SAFETY["tau_critical"]),
                     "terminal_reason": info["terminal_reason"]})
        cum += float(r)
        if term:
            reason = info["terminal_reason"]
            break
        mask = np.asarray(info["action_mask"], dtype=np.int8)
    return pd.DataFrame(rows), cum, reason


def dqn_episode_metrics(episode, traj, cum, reason):
    """Baseline ``episode_metrics`` plus DQN-specific safety quantities."""
    m = episode_metrics(episode, traj, cum, reason)
    m["risk_exposure"] = round(float(traj["q"].sum()), 4)
    m["n_masked_days"] = int(traj["critical_state"].sum())
    m["repeat_escalations"] = int(
        ((traj["action"] == ACT_ESCALATE) & (traj["e0"] > 0.5)).sum())
    return m


# ---------------------------------------------------------------------------
# Hyperparameter selection (inner LOTO over the six non-test turbines)
# ---------------------------------------------------------------------------
def select_hyperparams(episodes, test_t, mask_enabled: bool, variant: str):
    """Return (grid rows with scores, selected cfg dict)."""
    non_test = sorted({e.turbine_id for e in episodes if e.turbine_id != test_t})
    rows = []
    for cfg in HP_GRID:
        inner = []
        print(f"    [sel] {variant} candidate lr={cfg['lr']:g} "
              f"gamma={cfg['gamma']}", flush=True)
        t_cfg = time.time()
        for val_t in non_test:
            train_eps = [e for e in episodes
                         if e.turbine_id in non_test and e.turbine_id != val_t]
            val_eps = [e for e in episodes if e.turbine_id == val_t]
            agent, _, _ = train_agent(train_eps, mask_enabled, seed=0,
                                      epochs=SELECT_EPOCHS, cfg=cfg,
                                      diag=False)
            cum = [dqn_rollout(ep, agent, mask_enabled)[1] for ep in val_eps]
            inner.append(float(np.mean(cum)))
            print(f"      inner fold val_turbine {val_t}: "
                  f"{inner[-1]:.4f} ({time.time() - t_cfg:.0f}s)", flush=True)
        rows.append({"lr": cfg["lr"], "gamma": cfg["gamma"],
                     "score": round(float(np.mean(inner)), 5),
                     "inner_folds": [round(x, 4) for x in inner]})
    best_i = max(range(len(rows)), key=lambda i: (rows[i]["score"], -i))
    for i, r in enumerate(rows):
        r["selected"] = int(i == best_i)
    return rows, HP_GRID[best_i]


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------
def fold_summary_row(fold_turbine, variant, seed, rows):
    sub = pd.DataFrame(rows)
    anom = sub[sub["event_type"] == "anomaly"]
    norm = sub[sub["event_type"] == "normal"]
    lead = anom.loc[anom["lead_days"].notna(), "lead_days"]
    return {
        "fold_turbine": fold_turbine, "variant": variant, "seed": seed,
        "n_episodes": len(sub),
        "mean_cumulative_reward": round(float(sub["cumulative_reward"].mean()), 5),
        "n_anomaly_intervened": int(anom["intervened"].sum()),
        "n_missed_anomalies": int(anom["missed_anomaly"].sum()),
        "mean_lead_days": (round(float(lead.mean()), 2) if len(lead) else None),
        "n_false_interventions": int(norm["false_intervention"].sum()),
        "false_intervention_rate": round(float(norm["false_intervention"].mean()), 3),
        "n_escalations": int(sub["escalations"].sum()),
        "n_repeat_escalations": int(sub["repeat_escalations"].sum()),
        "n_critical_continues": int(sub["critical_continues"].sum()),
        "n_masked_days": int(sub["n_masked_days"].sum()),
        "mean_max_q": round(float(sub["max_q"].mean()), 4),
        "mean_risk_exposure": round(float(sub["risk_exposure"].mean()), 4),
        "n_continue": int(sub["n_continue"].sum()),
        "n_escalate": int(sub["n_escalate"].sum()),
        "n_intervene": int(sub["n_intervene"].sum()),
    }


def per_seed_aggregate(fold_sum):
    """Aggregate LOTO_Summary over folds, per (variant, seed)."""
    ps = []
    for (variant, seed), g in fold_sum.groupby(["variant", "seed"], sort=False):
        lead = g["mean_lead_days"].dropna()
        ps.append({
            "variant": variant, "seed": seed,
            "mean_cum": round(float(g["mean_cumulative_reward"].mean()), 5),
            "sum_intervened": int(g["n_anomaly_intervened"].sum()),
            "sum_missed": int(g["n_missed_anomalies"].sum()),
            "sum_false": int(g["n_false_interventions"].sum()),
            "sum_crit_cont": int(g["n_critical_continues"].sum()),
            "sum_escalations": int(g["n_escalations"].sum()),
            "sum_masked_days": int(g["n_masked_days"].sum()),
            "mean_lead_days": round(float(lead.mean()), 2) if len(lead) else None,
        })
    return pd.DataFrame(ps)


def dqn_all_methods_rows(ep_all, fold_sum):
    """One row per DQN variant for the All_Methods comparison sheet."""
    ep = ep_all.copy()
    ep["lead_days"] = pd.to_numeric(ep["lead_days"], errors="coerce")
    rows = []
    for variant, g in ep.groupby("variant", sort=False):
        per_seed = []
        for seed, sg in g.groupby("seed", sort=False):
            anom = sg[sg["event_type"] == "anomaly"]
            norm = sg[sg["event_type"] == "normal"]
            per_seed.append({
                "mean_cum": float(fold_sum[
                    (fold_sum["variant"] == variant) & (fold_sum["seed"] == seed)
                ]["mean_cumulative_reward"].mean()),
                "missed": int(anom["missed_anomaly"].sum()),
                "false": int(norm["false_intervention"].sum()),
                "crit_cont": int(sg["critical_continues"].sum()),
                "escalations": int(sg["escalations"].sum()),
                "lead": float(anom["lead_days"].mean()),
                "risk_exposure": float(sg["risk_exposure"].sum()),
                "max_q": float(sg["max_q"].max()),
            })
        df = pd.DataFrame(per_seed)
        rows.append({
            "method": f"dqn_{variant}",
            "mean_cum": round(float(df["mean_cum"].mean()), 5),
            "cum_std_across_seeds": round(float(df["mean_cum"].std()), 5),
            "missed": round(float(df["missed"].mean()), 2),
            "false": round(float(df["false"].mean()), 2),
            "crit_cont": round(float(df["crit_cont"].mean()), 2),
            "escalations": round(float(df["escalations"].mean()), 2),
            "lead": round(float(df["lead"].mean()), 2),
            "risk_exposure": round(float(df["risk_exposure"].mean()), 2),
            "max_q": round(float(df["max_q"].mean()), 4),
        })
    return pd.DataFrame(rows)


def baseline_all_methods_rows(episodes):
    """Replay the fixed baselines (params read from the baseline workbook)
    and compute the same metric set, including risk exposure.

    Deterministic; the resulting cumulative rewards must reproduce the reference
    baseline_loto_evaluation.xlsx values (verified below).
    """
    xw = pd.ExcelFile(BASELINE_XLSX)
    thr = pd.read_excel(xw, "Threshold_Selection")
    thr = thr[thr["selected"] == 1]
    pers = pd.read_excel(xw, "Persistence_Selection")
    pers = pers[pers["selected"] == 1]
    ref = pd.read_excel(xw, "LOTO_Summary")
    rows, verif = [], []
    for test_t in sorted({e.turbine_id for e in episodes}):
        held = [e for e in episodes if e.turbine_id == test_t]
        tau = float(thr.loc[thr["fold_turbine"] == test_t, "candidate_tau"].iloc[0])
        pk = pers.loc[pers["fold_turbine"] == test_t,
                      ["candidate_tau", "candidate_k"]].iloc[0]
        cfg = [
            ("fixed_threshold", FixedThresholdPolicy(tau)),
            ("persistence", PersistencePolicy(float(pk["candidate_tau"]),
                                              int(pk["candidate_k"]))),
            ("myopic", MyopicPolicy()),
        ]
        for name, pol in cfg:
            per_ep = []
            for ep in held:
                traj, cum, reason = rollout(ep, pol)
                m = episode_metrics(ep, traj, cum, reason)
                m["risk_exposure"] = round(float(traj["q"].sum()), 4)
                per_ep.append(m)
            sub = pd.DataFrame(per_ep)
            anom = sub[sub["event_type"] == "anomaly"]
            norm = sub[sub["event_type"] == "normal"]
            lead = anom.loc[anom["lead_days"].notna(), "lead_days"]
            rows.append({
                "method": name, "fold_turbine": test_t,
                "mean_cum": round(float(sub["cumulative_reward"].mean()), 5),
                "missed": int(anom["missed_anomaly"].sum()),
                "false": int(norm["false_intervention"].sum()),
                "crit_cont": int(sub["critical_continues"].sum()),
                "escalations": int(sub["escalations"].sum()),
                "lead": round(float(lead.mean()), 2) if len(lead) else None,
                "risk_exposure": round(float(sub["risk_exposure"].sum()), 4),
                "max_q": round(float(sub["max_q"].max()), 4),
            })
            ref_val = float(ref.loc[(ref["baseline"] == name)
                                    & (ref["fold_turbine"] == test_t),
                                    "mean_cumulative_reward"].iloc[0])
            verif.append((name, test_t, ref_val,
                          rows[-1]["mean_cum"]))
    df = pd.DataFrame(rows)
    out = []
    for name, g in df.groupby("method", sort=False):
        out.append({
            "method": name,
            "mean_cum": round(float(g["mean_cum"].mean()), 5),
            "cum_std_across_seeds": np.nan,
            "missed": int(g["missed"].sum()),
            "false": int(g["false"].sum()),
            "crit_cont": int(g["crit_cont"].sum()),
            "escalations": int(g["escalations"].sum()),
            "lead": round(float(g["lead"].mean()), 2),
            "risk_exposure": round(float(g["risk_exposure"].sum()), 2),
            "max_q": round(float(g["max_q"].max()), 4),
        })
    return pd.DataFrame(out), verif


# ---------------------------------------------------------------------------
# Deterministic checks
# ---------------------------------------------------------------------------
def run_checks(episodes):
    """DQN-specific sanity checks: masking, determinism, finite values."""
    from dqn_agent import _masked_argmax
    res = []
    m = np.array([0, 1, 1], dtype=np.int8)
    a = _masked_argmax(np.array([100.0, -1.0, -2.0]), m)
    res.append(("C1", "masked argmax never selects masked action", "not 0",
                a, a != 0))
    agent = DQNAgent(seed=0)
    obs = np.array([9.0, 5.0, 3.0, 0.0, 1.0], dtype=np.float32)
    res.append(("C1", "greedy action with continue masked is in {1,2}", "{1,2}",
                agent.greedy_action(obs, m), agent.greedy_action(obs, m) in (1, 2)))
    train_eps = [e for e in episodes if e.turbine_id != 12]
    q_vals = []
    for rep in range(2):
        ag, _, _ = train_agent(train_eps, False, seed=7, epochs=60, diag=False)
        with torch.no_grad():
            q = ag.q(torch.as_tensor(obs)).numpy()
        q_vals.append(q)
    same = np.allclose(q_vals[0], q_vals[1], atol=1e-12)
    res.append(("C2", "identical training runs produce identical Q-values",
                "True", same, same))
    finite = bool(np.isfinite(q_vals[0]).all())
    res.append(("C2", "Q-values finite after training", "True", finite, finite))
    ag, _, _ = train_agent(train_eps, True, seed=8, epochs=60, diag=False)
    with torch.no_grad():
        qq = ag.q(torch.as_tensor(np.array([6.0, 2.0, 3.0, 0.0, 1.0],
                                           dtype=np.float32))).numpy()
    res.append(("C3", "constrained agent has finite Q on high-risk state",
                "finite", "finite" if np.isfinite(qq).all() else "nan",
                np.isfinite(qq).all()))
    # C4: the environment rejects an action masked by the safety constraint
    from replay_env import DayRecord, Episode
    from datetime import date as Date, timedelta
    recs = [DayRecord(date=Date(2023, 1, 1) + timedelta(days=i), h=9.0, dh=5.0,
                      p=3.0, a=1.0, n_operating=144) for i in range(30)]
    crit_ep = Episode(episode_id="T", event_id=1, turbine_id=1,
                      event_type="anomaly", endpoint=recs[-1].date, days=recs)
    env = WindMaintenanceEnv([crit_ep], mask_enabled=True)
    env.reset(options={"episode_id": "T"})
    try:
        env.step(ACT_CONTINUE)
        rejected = False
    except ValueError:
        rejected = True
    res.append(("C4", "env rejects continue when q > tau_critical", "True",
                rejected, rejected))
    # C5: greedy evaluation is deterministic (identical rollout rows)
    ep = next(e for e in episodes if e.event_type == "anomaly")
    ag, _, _ = train_agent([e for e in episodes if e.turbine_id != 12],
                           False, seed=9, epochs=60, diag=False)
    t1 = dqn_rollout(ep, ag, False)[0]
    t2 = dqn_rollout(ep, ag, False)[0]
    det = bool(t1.equals(t2))
    res.append(("C5", "greedy evaluation deterministic across runs", "True",
                det, det))

    # ---- structural rule: escalation is a one-time transition ----
    def synth(h, dh, p):
        recs = [DayRecord(date=Date(2023, 1, 1) + timedelta(days=i), h=h,
                          dh=dh, p=p, a=1.0, n_operating=144)
                for i in range(30)]
        return Episode(episode_id="T2", event_id=1, turbine_id=1,
                       event_type="anomaly", endpoint=recs[-1].date, days=recs)

    lo = synth(2.0, 0.0, 0.0)       # q = 0.10 <= 0.8
    hi = synth(10.0, 10.0, 3.0)     # q = 1.00 > 0.8
    c_e = REWARD["c_e"]

    # C6 (items 1+2): e=0 -> escalate available; first escalation costs -c_e,
    # sets e=1, and does not terminate
    env = WindMaintenanceEnv([lo], mask_enabled=False)
    env.reset(options={"episode_id": "T2"})
    mask_before = list(env.action_mask())
    c6a = mask_before == [1, 1, 1]
    _, r_esc, term_esc, _, _ = env.step(ACT_ESCALATE)
    c6b = (abs(r_esc - (-c_e)) < 1e-9) and (not term_esc)
    c6c = int(env._obs()[3]) == 1
    res.append(("C6", "e=0: escalate available (mask [1,1,1])", "[1,1,1]",
                mask_before, c6a))
    res.append(("C6", "first escalation reward = -c_e, sets e=1, not terminal",
                f"{-c_e}/e=1/not-term",
                f"{r_esc:.4f}/e={int(env._obs()[3])}/{term_esc}",
                c6b and c6c))

    # C7 (item 3): e=1 -> escalate unavailable in BOTH variants (raises)
    for me in (False, True):
        env = WindMaintenanceEnv([lo], mask_enabled=me)
        env.reset(options={"episode_id": "T2"})
        env.step(ACT_ESCALATE)
        try:
            env.step(ACT_ESCALATE)
            ok7 = False
        except ValueError:
            ok7 = True
        res.append(("C7", f"e=1: escalate unavailable (mask_enabled={me})",
                    "raises", "raises" if ok7 else "no-raise", ok7))

    # C8 (item 4): unconstrained, e=1, low and high q -> continue+intervene
    for tag, ep_s in (("low", lo), ("high", hi)):
        env = WindMaintenanceEnv([ep_s], mask_enabled=False)
        env.reset(options={"episode_id": "T2"})
        env.step(ACT_ESCALATE)
        ok8 = list(env.action_mask()) == [1, 0, 1]
        res.append(("C8", f"unconstrained e=1 {tag} q: mask [1,0,1]", "[1,0,1]",
                    list(env.action_mask()), ok8))

    # C9 (item 5): constrained, e=1, q <= 0.8 -> continue+intervene
    env = WindMaintenanceEnv([lo], mask_enabled=True)
    env.reset(options={"episode_id": "T2"})
    env.step(ACT_ESCALATE)
    ok9 = list(env.action_mask()) == [1, 0, 1]
    res.append(("C9", "constrained e=1 q<=0.8: mask [1,0,1]", "[1,0,1]",
                list(env.action_mask()), ok9))

    # C10 (item 6): constrained, e=1, q>0.8 -> intervention only
    env = WindMaintenanceEnv([hi], mask_enabled=True)
    env.reset(options={"episode_id": "T2"})
    env.step(ACT_ESCALATE)
    mask10 = list(env.action_mask())
    ok10a = mask10 == [0, 0, 1]
    try:
        env.step(ACT_CONTINUE)
        ok10b = False
    except ValueError:
        ok10b = True
    _, _, term10, _, info10 = env.step(ACT_INTERVENE)
    ok10c = term10 and info10["terminal_reason"] == "intervention"
    res.append(("C10", "constrained e=1 q>0.8: intervention only", "[0,0,1]",
                f"mask={mask10}, cont_raises={ok10b}, int_ok={ok10c}",
                ok10a and ok10b and ok10c))

    # C11 (item 7): exploration never samples masked actions
    ag_expl = DQNAgent(seed=0)
    obs_hi = np.array([9.0, 5.0, 3.0, 1.0, 1.0], dtype=np.float32)
    masks = [np.array([0, 0, 1], dtype=np.int8),
             np.array([0, 1, 1], dtype=np.int8),
             np.array([1, 0, 1], dtype=np.int8)]
    ok11 = True
    for mk in masks:
        for _ in range(100):
            ok11 &= bool(mk[ag_expl.act(obs_hi, 1.0, mk)] == 1)
    res.append(("C11", "exploration never samples masked actions (300 draws)",
                "True", ok11, ok11))

    # C12 (item 8): greedy never selects masked actions
    ok12 = all(bool(mk[ag_expl.greedy_action(obs_hi, mk)] == 1) for mk in masks)
    res.append(("C12", "greedy never selects masked actions", "True", ok12, ok12))

    # C13 (item 9): Bellman target max excludes masked next-state actions.
    # Target net is set to output [10, 10, 1] for any input; with mask2=[0,0,1]
    # the target must use the allowed max 1.0 (not the masked 10.0).
    ag13 = DQNAgent(seed=0)
    with torch.no_grad():
        for p in ag13.target.parameters():
            p.zero_()
        ag13.target.net[-1].bias.copy_(torch.tensor([10.0, 10.0, 1.0]))
    s13 = torch.zeros(1, 5)
    s2_13 = torch.zeros(1, 5)
    a13 = torch.tensor([2])
    r13 = torch.tensor([0.0])
    done13 = torch.tensor([False])
    mask2_13 = torch.tensor([[0, 0, 1]], dtype=torch.int8)
    batch13 = (s13, a13, r13, s2_13, done13, mask2_13)
    with torch.no_grad():
        q_s13 = ag13.q(s13).gather(1, a13.unsqueeze(1)).squeeze(1)
        exp_target13 = ag13.gamma * 1.0
        exp_loss13 = nn.functional.smooth_l1_loss(
            q_s13, torch.tensor([exp_target13])).item()
    loss13 = ag13.train_step(batch13)
    ok13 = abs(loss13 - exp_loss13) < 1e-6
    res.append(("C13", "Bellman target uses only allowed next-state actions",
                f"loss={exp_loss13:.6f}", f"loss={loss13:.6f}", ok13))
    return res


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    args = sys.argv[1:]
    only_fold = int(args[0]) if len(args) > 0 and args[0].isdigit() else None
    only_variant = (args[1] if len(args) > 1
                    and args[1] in ("unconstrained", "constrained") else None)
    only_seed = int(args[2]) if len(args) > 2 and args[2].isdigit() else None
    final_epochs = (int(args[3]) if len(args) > 3 and args[3].isdigit()
                    else None)

    episodes = load_episodes(EPISODES_CSV)
    folds_df = pd.read_csv(FOLDS_CSV)
    turbines = sorted(folds_df["fold_turbine"].unique())
    print(f"folds loaded: {len(turbines)} turbines, {len(folds_df)} episode-fold rows")

    print("\n=== deterministic checks ===")
    checks = run_checks(episodes)
    for c, n, e, g, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {c} {n}: expected {e}, got {g}")
    if not all(ok for *_, ok in checks):
        print("tests FAILED - stopping")
        return

    fold_rows, ep_rows, hp_rows, train_diag, train_sum = [], [], [], [], []
    for test_t in turbines:
        if only_fold is not None and test_t != only_fold:
            continue
        held = [e for e in episodes if e.turbine_id == test_t]
        train = [e for e in episodes if e.turbine_id != test_t]
        print(f"\n--- outer fold: held-out turbine {test_t} "
              f"({len(train)} train episodes, {len(held)} test episodes) ---")
        selected = {}
        for variant, mask_enabled in VARIANTS:
            if only_variant is not None and variant != only_variant:
                continue
            t0 = time.time()
            grid_rows, best_cfg = select_hyperparams(episodes, test_t,
                                                     mask_enabled, variant)
            selected[variant] = best_cfg
            for r in grid_rows:
                hp_rows.append({"fold_turbine": test_t, "variant": variant,
                                "lr": r["lr"], "gamma": r["gamma"],
                                "score": r["score"],
                                "inner_folds": str(r["inner_folds"]),
                                "selected": r["selected"]})
            print(f"  {variant:12s} selected lr={best_cfg['lr']:g} "
                  f"gamma={best_cfg['gamma']} (score "
                  f"{[r['score'] for r in grid_rows if r['selected']][0]:.4f}, "
                  f"{time.time()-t0:.0f}s)")
            for seed in DQN["seeds"]:
                if only_seed is not None and seed != only_seed:
                    continue
                t0 = time.time()
                agent, summary, diag_df = train_agent(
                    train, mask_enabled, seed, epochs=final_epochs,
                    cfg=best_cfg, progress=True)
                summary["fold_turbine"] = test_t
                summary["variant"] = variant
                train_sum.append(summary)
                if diag_df is not None:
                    diag_df["fold_turbine"] = test_t
                    diag_df["variant"] = variant
                    diag_df["seed"] = seed
                    train_diag.append(diag_df)
                ckpt = MODELS_DIR / variant / f"dqn_fold{test_t}_seed{seed}.pt"
                agent.save(ckpt)
                for ep in held:
                    traj, cum, reason = dqn_rollout(ep, agent, mask_enabled)
                    m = dqn_episode_metrics(ep, traj, cum, reason)
                    m["variant"] = variant
                    m["seed"] = seed
                    ep_rows.append(m)
                rows = [r for r in ep_rows
                        if r["variant"] == variant and r["seed"] == seed
                        and r["turbine_id"] == test_t]
                fs = fold_summary_row(test_t, variant, seed, rows)
                fold_rows.append(fs)
                n_anom = len([e for e in held if e.event_type == "anomaly"])
                print(f"  {variant:12s} seed {seed}: mean_cum={fs['mean_cumulative_reward']:.4f}, "
                      f"intervened={fs['n_anomaly_intervened']}/{n_anom} "
                      f"missed={fs['n_missed_anomalies']} false={fs['n_false_interventions']} "
                      f"crit_cont={fs['n_critical_continues']} esc={fs['n_escalations']} "
                      f"({time.time()-t0:.0f}s)")
        if only_fold is not None:
            break

    fold_sum = pd.DataFrame(fold_rows)
    ep_all = pd.DataFrame(ep_rows)
    hp_all = pd.DataFrame(hp_rows)
    diag_all = pd.concat(train_diag, ignore_index=True) if train_diag else None
    sum_all = pd.DataFrame(train_sum)
    ps = per_seed_aggregate(fold_sum)

    print("\n=== per-seed aggregates (means over folds) ===")
    print(ps.to_string(index=False))
    print("\n=== mean over seeds ===")
    summary = ps.groupby("variant", sort=False).agg(
        mean_cum_mean=("mean_cum", "mean"), mean_cum_std=("mean_cum", "std"),
        missed_mean=("sum_missed", "mean"), false_mean=("sum_false", "mean"),
        crit_cont_mean=("sum_crit_cont", "mean"),
        esc_mean=("sum_escalations", "mean"),
        masked_mean=("sum_masked_days", "mean")).reset_index()
    print(summary.to_string(index=False))

    if not sum_all.empty:
        bad = sum_all[sum_all["any_nonfinite"]]
        if len(bad):
            print("\nWARNING: non-finite values in training:")
            print(bad[["variant", "fold_turbine", "seed"]].to_string(index=False))
        coll = sum_all[sum_all["action_collapse"]]
        if len(coll):
            print("NOTE: training runs with full action collapse "
                  f"(never escalate nor intervene): {len(coll)}")

    print("\n=== baseline replay (fixed references, for All_Methods) ===")
    bl_rows, verif = baseline_all_methods_rows(episodes)
    # The reference workbook stores per-fold means rounded to 4 decimals and
    # per-episode rewards to 5; the replay recomputes at full precision, so
    # agreement to ~1e-4 is the expected tolerance for identical policies.
    ok_all = True
    for name, t, ref_val, got in verif:
        ok = abs(ref_val - got) < 1e-3
        ok_all &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} fold {t}: "
              f"workbook {ref_val:.5f} vs replay {got:.5f}")
    if not ok_all:
        print("baseline replay mismatch - check workbook compatibility")

    dqn_rows = dqn_all_methods_rows(ep_all, fold_sum)
    all_methods = pd.concat([bl_rows, dqn_rows], ignore_index=True)
    print("\n=== All_Methods (mean over held-out turbines; DQN mean over seeds) ===")
    print(all_methods.to_string(index=False))

    print("\n=== safety comparison (constrained vs unconstrained) ===")
    saf = []
    for test_t, g in fold_sum.groupby("fold_turbine", sort=False):
        un = g[g["variant"] == "unconstrained"].mean(numeric_only=True)
        cn = g[g["variant"] == "constrained"].mean(numeric_only=True)
        if not np.isfinite(un["mean_cumulative_reward"]) or not np.isfinite(
                cn["mean_cumulative_reward"]):
            print(f"  (fold {test_t}: one variant missing - skipped)")
            continue
        saf.append({
            "fold_turbine": test_t,
            "un_mean_cum": round(float(un["mean_cumulative_reward"]), 5),
            "cn_mean_cum": round(float(cn["mean_cumulative_reward"]), 5),
            "delta_cum": round(float(cn["mean_cumulative_reward"]
                                     - un["mean_cumulative_reward"]), 5),
            "un_crit_cont": int(un["n_critical_continues"]),
            "cn_crit_cont": int(cn["n_critical_continues"]),
            "crit_cont_prevented": int(un["n_critical_continues"]
                                       - cn["n_critical_continues"]),
            "n_masked_days": int(cn["n_masked_days"]),
            "un_missed": int(un["n_missed_anomalies"]),
            "cn_missed": int(cn["n_missed_anomalies"]),
            "un_false": int(un["n_false_interventions"]),
            "cn_false": int(cn["n_false_interventions"]),
            "un_esc": int(un["n_escalations"]),
            "cn_esc": int(cn["n_escalations"]),
        })
    saf_df = pd.DataFrame(saf)
    print(saf_df.to_string(index=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_DIR / "default_dqn_evaluation.xlsx", engine="openpyxl") as xw:
        fold_sum.to_excel(xw, sheet_name="LOTO_Summary", index=False)
        ep_all.to_excel(xw, sheet_name="Episode_Results", index=False)
        ps.to_excel(xw, sheet_name="Seed_Results", index=False)
        hp_all.to_excel(xw, sheet_name="Hyperparameters", index=False)
        sum_all.to_excel(xw, sheet_name="Training_Summary", index=False)
        if diag_all is not None:
            diag_all.to_excel(xw, sheet_name="Training_Diagnostics",
                              index=False)
        saf_df.to_excel(xw, sheet_name="Safety_Comparison", index=False)
        all_methods.to_excel(xw, sheet_name="All_Methods", index=False)
        pd.DataFrame([{"case": c, "check": n, "expected": str(e),
                       "actual": str(g), "passed": bool(ok)}
                      for c, n, e, g, ok in checks]
                     ).to_excel(xw, sheet_name="Checks", index=False)
    print(f"\nwrote {OUT_DIR / 'default_dqn_evaluation.xlsx'} "
          f"in {time.time()-t_start:.0f}s total")


if __name__ == "__main__":
    main()
