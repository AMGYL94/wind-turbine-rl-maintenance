"""Myopic policy with 1/2/3-day intervention confirmation.

Confirmation counter increments on a valid day when intervention is the
myopic argmax. It resets when intervention is no longer preferred or the
observation is unavailable. While confirmation is pending, the best remaining
admissible action is chosen. k=1 reduces exactly to the original policy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from env_config import REWARD
from replay_env import load_episodes

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
SUMMARIES = ROOT / "results" / "summaries"


def q_value(d):
    return min(1.0, max(0.0,
        0.5 * min(d.h, 10.0) / 10.0
        + 0.35 * min(d.p, 3.0) / 3.0
        + 0.15 * max(0.0, d.dh) / 10.0))


def values(q, e, c_false):
    vc = -REWARD["c_m"] - REWARD["lambda_r"] * q
    ve = -REWARD["c_e"] if e == 0 else -1e9
    vi = q * (REWARD["C_f"] * q - REWARD["C_i"]
              - REWARD["P_prem"] * (1 - q)) + (1 - q) * (-c_false)
    return [vc, ve, vi]


def remaining(v, e):
    v = list(v)
    v[2] = -1e9
    if e == 1:
        v[1] = -1e9
    return max(range(3), key=lambda i: (v[i], -i))


def rollout(ep, k, c_false):
    t = 0
    esc = 0
    cum = 0.0
    count = 0
    actions = []
    while True:
        d = ep.days[t]
        q = q_value(d)
        v = values(q, esc, c_false)
        pref = max(range(3), key=lambda i: (v[i], -i))
        if k == 1:
            action = pref
        elif d.a <= 0.5:
            count = 0
            action = remaining(v, esc)
        elif pref == 2:
            count += 1
            action = 2 if count >= k else remaining(v, esc)
        else:
            count = 0
            action = pref
        if action == 2:
            reward = ((REWARD["C_f"] * q - REWARD["C_i"]
                       - REWARD["P_prem"] * (1 - q))
                      if ep.event_type == "anomaly"
                      else -c_false)
            actions.append(action)
            return cum + reward, "intervention", actions, t
        reward = (-REWARD["c_m"] - REWARD["lambda_r"] * q
                  if action == 0 else (-REWARD["c_e"] if esc == 0 else 0.0))
        esc = 1 if action == 1 else esc
        if t == len(ep.days) - 1:
            reward += (-REWARD["C_f"] if ep.event_type == "anomaly"
                       else REWARD["r_ok"])
            actions.append(action)
            return cum + reward, (
                "anomaly_endpoint_failure" if ep.event_type == "anomaly"
                else "normal_endpoint_exhaustion"), actions, t
        cum += reward
        actions.append(action)
        t += 1


def main():
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(PROCESSED / "pitch_episodes_daily.csv")
    turbines = sorted({e.turbine_id for e in episodes})
    rows = []
    for c_false in [0.10, 0.20]:
        for k in [1, 2, 3]:
            recs = []
            for ep in episodes:
                cum, reason, actions, t = rollout(ep, k, c_false)
                recs.append({
                    "episode_id": ep.episode_id,
                    "turbine_id": ep.turbine_id,
                    "event_type": ep.event_type,
                    "cumulative_reward": cum,
                    "reason": reason,
                    "intervened": int(reason == "intervention"),
                    "missed": int(reason == "anomaly_endpoint_failure"),
                    "false": int(reason == "intervention"
                                 and ep.event_type == "normal"),
                    "lead": (ep.endpoint - ep.days[t].date).days
                    if reason == "intervention" else None,
                    "escalations": sum(1 for a in actions if a == 1),
                })
            df = pd.DataFrame(recs)
            fold_c, fold_l = [], []
            for t in turbines:
                s = df[df.turbine_id == t]
                fold_c.append(s.cumulative_reward.mean())
                lead = s[(s.event_type == "anomaly") & s.lead.notna()].lead
                if len(lead):
                    fold_l.append(lead.mean())
            rows.append({
                "false_penalty": c_false,
                "confirmation_days": k,
                "mean_cumulative_reward": float(np.mean(fold_c)),
                "missed_anomalies": int(df.missed.sum()),
                "false_interventions": int(df.false.sum()),
                "mean_lead_days": float(np.mean(fold_l)),
                "escalations": int(df.escalations.sum()),
            })
    out = pd.DataFrame(rows)
    out.to_csv(SUMMARIES / "myopic_confirmation_periods.csv", index=False)
    print(out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
