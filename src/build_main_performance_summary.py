"""Replay the five evaluated policies and write the main performance summary.

This is checkpoint-based evaluation over the 21 held-out episodes. It does not
retrain any model. The output is the release's machine-readable main table:
fixed threshold, persistence, myopic, DQN-U, and DQN-C, with TP/FP/TN/FN,
accuracy, precision, recall and F1 added to the existing decision metrics.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from baselines import FixedThresholdPolicy, PersistencePolicy, MyopicPolicy
from evaluate_baselines import episode_metrics, rollout
from replay_env import load_episodes
from train_dqn import dqn_episode_metrics, dqn_rollout

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
WORKBOOKS = ROOT / "results" / "workbooks"
MODELS = ROOT / "results" / "models" / "default_dqn"
SUMMARIES = ROOT / "results" / "summaries"
EPISODES_CSV = PROCESSED / "pitch_episodes_daily.csv"


def classification(df: pd.DataFrame) -> dict:
    tp = int(((df.intervened == 1) & (df.event_type == "anomaly")).sum())
    fp = int(((df.intervened == 1) & (df.event_type == "normal")).sum())
    tn = int(((df.intervened == 0) & (df.event_type == "normal")).sum())
    fn = int(((df.intervened == 0) & (df.event_type == "anomaly")).sum())
    n = len(df)
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "F1": 2 * precision * recall / (precision + recall)
        if precision + recall else np.nan,
    }


def summarize(df: pd.DataFrame, turbines) -> dict:
    fold_cum, fold_lead = [], []
    for t in turbines:
        sub = df[df.turbine_id == t]
        fold_cum.append(float(sub.cumulative_reward.mean()))
        lead = sub[(sub.event_type == "anomaly") & sub.lead_days.notna()].lead_days
        if len(lead):
            fold_lead.append(float(lead.mean()))
    out = {
        "mean_cum": float(np.mean(fold_cum)),
        "lead_turbine": float(np.mean(fold_lead)) if fold_lead else np.nan,
        "missed": int(df[df.event_type == "anomaly"].missed_anomaly.sum()),
        "false": int(df[df.event_type == "normal"].false_intervention.sum()),
        "escalations": int(df.escalations.sum()),
        "critical_continues": int(df.critical_continues.sum()),
        "risk_exposure": float(df.risk_exposure.sum()),
    }
    out.update(classification(df))
    return out


def main():
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(EPISODES_CSV)
    turbines = sorted({e.turbine_id for e in episodes})

    base = pd.read_excel(WORKBOOKS / "baseline_loto_evaluation.xlsx",
                         sheet_name=None)
    thr = base["Threshold_Selection"]
    thr = thr[thr.selected == 1].set_index("fold_turbine")
    pers = base["Persistence_Selection"]
    pers = pers[pers.selected == 1].set_index("fold_turbine")

    rows = []
    for method in ["fixed_threshold", "persistence", "myopic"]:
        recs = []
        for test_t in turbines:
            held = [e for e in episodes if e.turbine_id == test_t]
            for ep in held:
                if method == "fixed_threshold":
                    pol = FixedThresholdPolicy(float(thr.loc[test_t, "candidate_tau"]))
                elif method == "persistence":
                    pol = PersistencePolicy(
                        float(pers.loc[test_t, "candidate_tau"]),
                        int(pers.loc[test_t, "candidate_k"]),
                    )
                else:
                    pol = MyopicPolicy()
                traj, cum, reason = rollout(ep, pol)
                m = episode_metrics(ep, traj, cum, reason)
                m["risk_exposure"] = float(traj["q"].sum())
                recs.append(m)
        rows.append({"method": method, **summarize(pd.DataFrame(recs), turbines)})

    seed_rows = []
    for variant in ["unconstrained", "constrained"]:
        for seed in [0, 1, 2]:
            recs = []
            for test_t in turbines:
                held = [e for e in episodes if e.turbine_id == test_t]
                from dqn_agent import DQNAgent
                agent = DQNAgent.load(
                    MODELS / variant / f"dqn_fold{test_t}_seed{seed}.pt")
                agent.eval_mode()
                for ep in held:
                    traj, cum, reason = dqn_rollout(ep, agent, variant == "constrained")
                    recs.append(dqn_episode_metrics(ep, traj, cum, reason))
            seed_rows.append({
                "method": f"dqn_{variant}",
                "variant": variant,
                "seed": seed,
                **summarize(pd.DataFrame(recs), turbines),
            })
    seed_df = pd.DataFrame(seed_rows)

    dqn_rows = []
    for method in ["dqn_unconstrained", "dqn_constrained"]:
        sub = seed_df[seed_df.method == method]
        row = {"method": method}
        for c in ["mean_cum", "lead_turbine", "missed", "false", "escalations",
                  "critical_continues", "risk_exposure", "TP", "FP", "TN", "FN",
                  "accuracy", "precision", "recall", "F1"]:
            row[c] = float(sub[c].mean())
            row[f"{c}_std"] = float(sub[c].std(ddof=1))
        rows.append(row)

    main_df = pd.DataFrame(rows)
    main_df.to_csv(SUMMARIES / "main_performance_with_classification.csv",
                   index=False)
    seed_df.to_csv(SUMMARIES / "episode_classification_seed_level.csv",
                   index=False)
    print(main_df.to_string(index=False), flush=True)
    print(f"wrote {SUMMARIES / 'main_performance_with_classification.csv'}")


if __name__ == "__main__":
    main()
