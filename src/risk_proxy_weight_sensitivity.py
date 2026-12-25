"""Risk-proxy weight sensitivity using processed episodes and fixed checkpoints.

Diagnostic only: five weight configurations are replayed without retraining.
The original weights are restored after the analysis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from baselines import MyopicPolicy
from env_config import RISK
from evaluate_baselines import episode_metrics, rollout
from replay_env import load_episodes
from train_dqn import dqn_episode_metrics, dqn_rollout
from dqn_agent import DQNAgent

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "results" / "models" / "default_dqn"
SUMMARIES = ROOT / "results" / "summaries"

CONFIGS = {
    "original": (0.50, 0.35, 0.15),
    "equal": (1 / 3, 1 / 3, 1 / 3),
    "magnitude_emphasized": (0.60, 0.30, 0.10),
    "persistence_emphasized": (0.35, 0.50, 0.15),
    "trend_emphasized": (0.40, 0.30, 0.30),
}
ORIGINAL = CONFIGS["original"]


def q_value(d, w):
    return min(1.0, max(0.0,
        w[0] * min(d.h, 10.0) / 10.0
        + w[1] * min(d.p, 3.0) / 3.0
        + w[2] * max(0.0, d.dh) / 10.0))


def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.std() == 0 or y.std() == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def aggregate(df, turbines):
    fold_c, fold_l = [], []
    for t in turbines:
        s = df[df.turbine_id == t]
        fold_c.append(float(s.cumulative_reward.mean()))
        lead = s[(s.event_type == "anomaly") & s.lead_days.notna()].lead_days
        if len(lead):
            fold_l.append(float(lead.mean()))
    return {
        "mean_cum": float(np.mean(fold_c)),
        "lead": float(np.mean(fold_l)) if fold_l else np.nan,
        "missed": int(df[df.event_type == "anomaly"].missed_anomaly.sum()),
        "false": int(df[df.event_type == "normal"].false_intervention.sum()),
    }


def main():
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(PROCESSED / "pitch_episodes_daily.csv")
    turbines = sorted({e.turbine_id for e in episodes})
    rows = []

    try:
        for name, w in CONFIGS.items():
            RISK.update({"beta_h": w[0], "beta_p": w[1], "beta_t": w[2]})
            base_q = [q_value(d, ORIGINAL) for e in episodes for d in e.days if d.a == 1]
            cfg_q = [q_value(d, w) for e in episodes for d in e.days if d.a == 1]

            anom_q = [q_value(d, w) for e in episodes if e.event_type == "anomaly"
                      for d in e.days if d.a == 1]
            norm_q = [q_value(d, w) for e in episodes if e.event_type == "normal"
                      for d in e.days if d.a == 1]
            anom_eps = sum(any(q_value(d, w) > 0.8 for d in e.days if d.a == 1)
                           for e in episodes if e.event_type == "anomaly")
            norm_eps = sum(any(q_value(d, w) > 0.8 for d in e.days if d.a == 1)
                           for e in episodes if e.event_type == "normal")

            # Myopic.
            my_rows = []
            for ep in episodes:
                traj, cum, reason = rollout(ep, MyopicPolicy())
                m = episode_metrics(ep, traj, cum, reason)
                m["risk_exposure"] = float(traj["q"].sum())
                my_rows.append(m)
            my = aggregate(pd.DataFrame(my_rows), turbines)

            # DQN-U / DQN-C fixed checkpoints.
            dqn_rows = {}
            for variant, mask_enabled in [("unconstrained", False),
                                          ("constrained", True)]:
                per_seed = []
                for seed in [0, 1, 2]:
                    recs = []
                    for test_t in turbines:
                        agent = DQNAgent.load(
                            MODELS / variant / f"dqn_fold{test_t}_seed{seed}.pt")
                        agent.eval_mode()
                        for ep in [e for e in episodes if e.turbine_id == test_t]:
                            traj, cum, reason = dqn_rollout(ep, agent, mask_enabled)
                            recs.append(dqn_episode_metrics(ep, traj, cum, reason))
                    per_seed.append(aggregate(pd.DataFrame(recs), turbines))
                dqn_rows[variant] = {
                    "reward": float(np.mean([x["mean_cum"] for x in per_seed])),
                    "missed": float(np.mean([x["missed"] for x in per_seed])),
                    "false": float(np.mean([x["false"] for x in per_seed])),
                    "lead": float(np.mean([x["lead"] for x in per_seed])),
                }

            rows.append({
                "configuration": name,
                "beta_h": w[0], "beta_p": w[1], "beta_t": w[2],
                "anomaly_mean_q": float(np.mean(anom_q)),
                "anomaly_max_q": float(np.max(anom_q)),
                "normal_mean_q": float(np.mean(norm_q)),
                "normal_max_q": float(np.max(norm_q)),
                "anomaly_episodes_gt_0.8": int(anom_eps),
                "normal_episodes_gt_0.8": int(norm_eps),
                "pooled_correlation_with_original": pearson(cfg_q, base_q),
                "myopic_reward": my["mean_cum"],
                "myopic_missed": my["missed"],
                "myopic_false": my["false"],
                "myopic_lead": my["lead"],
                "dqn_u_reward": dqn_rows["unconstrained"]["reward"],
                "dqn_u_missed": dqn_rows["unconstrained"]["missed"],
                "dqn_u_false": dqn_rows["unconstrained"]["false"],
                "dqn_u_lead": dqn_rows["unconstrained"]["lead"],
                "dqn_c_reward": dqn_rows["constrained"]["reward"],
                "dqn_c_missed": dqn_rows["constrained"]["missed"],
                "dqn_c_false": dqn_rows["constrained"]["false"],
                "dqn_c_lead": dqn_rows["constrained"]["lead"],
            })
    finally:
        RISK.update({"beta_h": ORIGINAL[0], "beta_p": ORIGINAL[1],
                     "beta_t": ORIGINAL[2]})

    out = pd.DataFrame(rows)
    out.to_csv(SUMMARIES / "risk_proxy_weight_sensitivity.csv", index=False)
    print(out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
