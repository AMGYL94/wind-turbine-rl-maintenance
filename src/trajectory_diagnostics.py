"""Compact trajectory diagnostics for the three representative case episodes."""

from __future__ import annotations

import datetime
from pathlib import Path

import pandas as pd

from dqn_agent import DQNAgent
from replay_env import load_episodes
from train_dqn import dqn_rollout

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "results" / "models" / "default_dqn"
SUMMARIES = ROOT / "results" / "summaries"
CASES = ["A04", "A31", "N20"]


def main():
    episodes = {e.episode_id: e for e in load_episodes(
        PROCESSED / "pitch_episodes_daily.csv")}
    meta = pd.read_csv(ROOT / "data" / "selected_episodes.csv")
    meta = meta.set_index("episode_id")
    rows = []
    for eid in CASES:
        ep = episodes[eid]
        m = meta.loc[eid]
        for variant in ["unconstrained", "constrained"]:
            agent = DQNAgent.load(
                MODELS / variant / f"dqn_fold{ep.turbine_id}_seed0.pt")
            agent.eval_mode()
            traj, cum, reason = dqn_rollout(ep, agent,
                                            variant == "constrained")
            hit = traj[traj.action == 2]
            row = {
                "episode_id": eid,
                "event_type": ep.event_type,
                "turbine_id": ep.turbine_id,
                "replay_start": m.replay_start,
                "recorded_event_start": m.recorded_event_start,
                "recorded_event_end": m.recorded_event_end,
                "anomaly_onset_date": m.anomaly_onset_date,
                "anomaly_onset_day_index": m.anomaly_onset_day_index,
                "replay_end": m.replay_end,
                "variant": variant,
                "seed": 0,
                "outcome": reason,
                "cumulative_reward": cum,
                "intervention_date": hit.iloc[0]["date"] if len(hit) else None,
                "intervention_day_index": int(hit.index[0]) if len(hit) else None,
                "lead_days": (ep.endpoint - datetime.date.fromisoformat(
                    hit.iloc[0]["date"])).days if len(hit) else None,
                "q_at_intervention": float(hit.iloc[0]["q"])
                if len(hit) else None,
            }
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(SUMMARIES / "trajectory_diagnostics.csv", index=False)
    print(out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
