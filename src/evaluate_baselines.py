"""LOTO evaluation of the three non-RL baselines.

Design
------
Leave-one-turbine-out (LOTO) outer evaluation: one turbine per fold is the
held-out test group; all of its episodes (anomaly + normal) are excluded from
parameter selection. Events 15 and 66 (asset 12) always stay together.

Parameter selection (threshold / persistence), per outer fold, uses nested
inner LOTO over the six non-test turbines: each candidate's score is the mean
of per-turbine mean cumulative reward over the inner held-out turbines.
Selection maximizes the same normalized cumulative-reward objective used for
evaluation. Deterministic tie-breaking: (1) higher score, (2) fewer
interventions on the inner validation episodes, (3) smaller tau_h,
(4) smaller k, (5) earlier grid order.

Baselines run in the UNCONSTRAINED environment (mask disabled) so results
represent the baseline rules themselves; critical-state continue decisions
(q_t > 0.8) are recorded retrospectively as a safety metric.

Outputs
-------
  data/processed/loto_folds.csv   (deterministic fold assignments for DQN)
  results/workbooks/baseline_loto_evaluation.xlsx
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from env_config import REWARD, SAFETY
from replay_env import (WindMaintenanceEnv, load_episodes, ACT_CONTINUE,
                        ACT_ESCALATE, ACT_INTERVENE, ACTION_NAMES)
from baselines import FixedThresholdPolicy, PersistencePolicy, MyopicPolicy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "results" / "workbooks"
EPISODES_CSV = PROCESSED / "pitch_episodes_daily.csv"
BASELINE_XLSX = OUT_DIR / "baseline_loto_evaluation.xlsx"

TAU_GRID = [2, 3, 4, 5, 6, 7, 8]
K_GRID = [2, 3, 4, 5]
PERSISTENCE_GRID = [(t, k) for t in TAU_GRID for k in K_GRID]


# ---------------------------------------------------------------------------
# Episode rollouts
# ---------------------------------------------------------------------------
def rollout(episode, policy, reward=None):
    """Run one episode under ``policy`` in the unconstrained environment.

    Returns (trajectory DataFrame, cumulative reward, terminal reason).
    The policy receives only the observation array.
    """
    env = WindMaintenanceEnv([episode], mask_enabled=False,
                             reward_overrides=reward)
    obs, _ = env.reset(options={"episode_id": episode.episode_id})
    policy.reset()
    rows = []
    cum = 0.0
    reason = None
    for _ in range(episode.n_steps):
        obs, r, term, _, info = env.step(policy.choose_action(obs))
        assert isinstance(obs, np.ndarray) and obs.shape == (5,)
        rows.append({"date": info["date"], "h": float(obs[0]), "dh": float(obs[1]),
                     "p": float(obs[2]), "e": float(obs[3]), "a": float(obs[4]),
                     "q": info["q"], "action": int(info["action"]),
                     "action_name": ACTION_NAMES[int(info["action"])],
                     "reward": float(r), "cum": float(info["cumulative_reward"]),
                     "critical_state": int(info["q"] > SAFETY["tau_critical"]),
                     "terminal_reason": info["terminal_reason"]})
        cum += float(r)
        if term:
            reason = info["terminal_reason"]
            break
    return pd.DataFrame(rows), cum, reason


def episode_metrics(episode, traj, cum, reason):
    """Compact per-episode metrics over actually visited decision states."""
    intervened = reason == "intervention"
    missed = reason == "anomaly_endpoint_failure"
    act = traj["action"].values
    n_cont = int((act == ACT_CONTINUE).sum())
    n_esc = int((act == ACT_ESCALATE).sum())
    n_int = int((act == ACT_INTERVENE).sum())
    crit_cont = int(((traj["action"] == ACT_CONTINUE) & traj["critical_state"].astype(bool)).sum())
    lead = None
    if intervened:
        iv_date = pd.to_datetime(traj.iloc[-1]["date"]).date()
        lead = (episode.endpoint - iv_date).days
    return {
        "episode_id": episode.episode_id, "event_id": episode.event_id,
        "turbine_id": episode.turbine_id, "event_type": episode.event_type,
        "cumulative_reward": round(cum, 5), "terminal_reason": reason,
        "intervened": int(intervened), "missed_anomaly": int(missed),
        "false_intervention": int(intervened and episode.event_type == "normal"),
        "lead_days": lead,
        "escalations": n_esc, "critical_continues": crit_cont,
        "max_q": round(float(traj["q"].max()), 4),
        "n_continue": n_cont, "n_escalate": n_esc, "n_intervene": n_int,
    }


# ---------------------------------------------------------------------------
# LOTO folds
# ---------------------------------------------------------------------------
def build_folds(episodes):
    turbines = sorted({ep.turbine_id for ep in episodes})
    folds = []
    for test_t in turbines:
        for ep in episodes:
            folds.append({"episode_id": ep.episode_id, "turbine_id": ep.turbine_id,
                          "event_type": ep.event_type,
                          "fold_turbine": test_t,
                          "role": "test" if ep.turbine_id == test_t else "train"})
    return pd.DataFrame(folds), turbines


# ---------------------------------------------------------------------------
# Parameter selection (inner LOTO within the non-test turbines)
# ---------------------------------------------------------------------------
def select_params(episodes, turbines, test_t, build_policy, candidates):
    """Inner-LOTO selection on the six non-test turbines.

    Returns (selected candidate, diagnostics list).
    """
    train_turbines = [t for t in turbines if t != test_t]
    diag = []
    for cand in candidates:
        inner_rewards, inner_interventions = [], []
        for inner_t in train_turbines:
            ep_list = [e for e in episodes if e.turbine_id == inner_t]
            rew, ints = [], 0
            for ep in ep_list:
                pol = build_policy(cand)
                traj, cum, reason = rollout(ep, pol)
                rew.append(cum)
                ints += int(reason == "intervention")
            inner_rewards.append(float(np.mean(rew)))
            inner_interventions.append(ints)
        diag.append({"candidate": cand,
                     "score": round(float(np.mean(inner_rewards)), 5),
                     "inner_mean_rewards": [round(x, 4) for x in inner_rewards],
                     "inner_interventions": inner_interventions})
    # deterministic selection: score, then fewer interventions, then
    # smaller tau_h, then smaller k, then grid order
    best = None
    for i, d in enumerate(diag):
        cand = d["candidate"]
        t = cand[0] if isinstance(cand, tuple) else cand
        k = cand[1] if isinstance(cand, tuple) else None
        tot_int = sum(d["inner_interventions"])
        key_best = (-d["score"], tot_int, t, k if k is not None else 0, i)
        if best is None or key_best < best[0]:
            best = (key_best, cand, d)
    return best[1], best[2], diag


# ---------------------------------------------------------------------------
# Deterministic tests
# ---------------------------------------------------------------------------
def run_deterministic_tests(episodes):
    """Returns list of (case, check, expected, actual, passed)."""
    from datetime import date as Date, timedelta
    from replay_env import DayRecord, Episode

    res = []

    def synth(days, etype="anomaly"):
        recs = [DayRecord(date=Date(2023, 1, 1) + timedelta(days=i), h=h, dh=0.0,
                          p=0.0, a=a, n_operating=144 if a else 0)
                for i, (h, a) in enumerate(days)]
        return Episode(episode_id="T", event_id=1, turbine_id=1,
                       event_type=etype, endpoint=recs[-1].date, days=recs)

    # --- threshold ---
    pol = FixedThresholdPolicy(tau_h=4.0)
    a1 = pol.choose_action(np.array([1.0, 0, 0, 0, 1], dtype=np.float32))
    a2 = pol.choose_action(np.array([5.0, 0, 0, 0, 1], dtype=np.float32))
    res.append(("T1", "below threshold -> continue", "continue", ACTION_NAMES[a1],
                a1 == ACT_CONTINUE))
    res.append(("T1", "at/above threshold -> intervene", "intervene",
                ACTION_NAMES[a2], a2 == ACT_INTERVENE))
    traj, cum, reason = rollout(synth([(1, 1)] * 5 + [(5, 1)] * 5), pol)
    res.append(("T1", "intervention terminates episode", "intervention", reason,
                reason == "intervention"))
    res.append(("T1", "termination on first threshold day", "step 6",
                len(traj), len(traj) == 6))

    # --- persistence ---
    polK = PersistencePolicy(tau_h=4.0, k=3)
    traj, _, reason = rollout(synth([(1, 1), (5, 1), (5, 1), (1, 1)] + [(1, 1)] * 10), polK)
    res.append(("T2", "isolated short excursion -> no intervention",
                "endpoint", reason, reason == "anomaly_endpoint_failure"))
    traj, _, reason = rollout(synth([(1, 1), (5, 1), (5, 1), (5, 1)] + [(5, 1)] * 10), polK)
    res.append(("T2", "sufficiently long run -> intervention", "intervention",
                reason, reason == "intervention"))
    res.append(("T2", "intervention on k-th consecutive day", "day 4",
                len(traj), len(traj) == 4))
    # invalid day holds the counter: 5,5,<invalid>,5,5 with k=3
    # counter: 1, 2, hold 2, 3 -> intervention on the 4th decision day
    traj, _, reason = rollout(
        synth([(5, 1), (5, 1), (5, 0), (5, 1), (5, 1)] + [(5, 1)] * 10), polK)
    res.append(("T2", "counter held across unavailable day -> intervene on 4th day",
                "day 4", len(traj), len(traj) == 4 and reason == "intervention"))
    # reset on valid below-threshold day
    polK2 = PersistencePolicy(tau_h=4.0, k=3)
    traj, _, reason = rollout(
        synth([(5, 1), (5, 1), (1, 1), (5, 1), (5, 1), (5, 1)] + [(5, 1)] * 10), polK2)
    res.append(("T2", "counter resets on below-threshold valid day",
                "day 6", len(traj), len(traj) == 6 and reason == "intervention"))

    # --- myopic ---
    polM = MyopicPolicy()
    obs_low = np.array([0.5, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    v = polM.action_values(obs_low)
    res.append(("T3", "myopic q from obs matches fixed formula",
                round(v[3], 4), round(MyopicPolicy().action_values(obs_low)[3], 4),
                abs(v[3] - 0.025) < 1e-9))
    res.append(("T3", "low risk -> continue chosen",
                "continue", ACTION_NAMES[polM.choose_action(obs_low)],
                polM.choose_action(obs_low) == ACT_CONTINUE))
    obs_high = np.array([9.0, 5.0, 3.0, 0.0, 1.0], dtype=np.float32)
    res.append(("T3", "high risk -> intervene chosen",
                "intervene", ACTION_NAMES[polM.choose_action(obs_high)],
                polM.choose_action(obs_high) == ACT_INTERVENE))
    # risk-weighted utility formula check
    q = v[3]
    exp_int = q * (REWARD["C_f"] * q - REWARD["C_i"] - REWARD["P_prem"] * (1 - q)) \
        + (1 - q) * (-REWARD["C_false"])
    res.append(("T3", "label-blind intervention value formula",
                round(exp_int, 6), round(polM.intervene_value(q), 6),
                abs(polM.intervene_value(q) - exp_int) < 1e-12))
    # deterministic tie-breaking (value-level unit check)
    from baselines import argmax_tiebreak
    res.append(("T3", "tie-break: lowest index on exact tie",
                "0/1/2",
                f"{argmax_tiebreak([0, 0, 0])}/{argmax_tiebreak([-1, 0, 0])}/"
                f"{argmax_tiebreak([-1, -1, 0])}",
                argmax_tiebreak([0, 0, 0]) == 0 and argmax_tiebreak([-1, 0, 0]) == 1
                and argmax_tiebreak([-1, -1, 0]) == 2))
    # e=1 (already escalated): escalate is structurally unavailable, so the
    # policy chooses between continue and intervene only; q just below the
    # intervention break-even root -> continue, q just above -> intervene
    q_root = (0.9 + np.sqrt(0.81 + 0.72)) / 3.6   # v_int = 0 at this q
    for tag, qq, exp_act in [("below", q_root - 0.05, ACT_CONTINUE),
                             ("above", q_root + 0.05, ACT_INTERVENE)]:
        dh_q = (qq - 0.5 * 4.0 / 10.0 - 0.35 * 3.0 / 3.0) * 10.0 / 0.15
        obs_q = np.array([4.0, dh_q, 3.0, 1.0, 1.0], dtype=np.float32)
        got_act = polM.choose_action(obs_q)
        res.append(("T3", f"e=1, q {tag} break-even root -> {ACTION_NAMES[exp_act]}",
                    ACTION_NAMES[exp_act], ACTION_NAMES[got_act], got_act == exp_act))

    # --- leakage ---
    leak_ok = True
    for ep in episodes:
        for pol in [FixedThresholdPolicy(4.0), PersistencePolicy(4.0, 3), MyopicPolicy()]:
            env = WindMaintenanceEnv([ep], mask_enabled=False)
            obs, _ = env.reset(options={"episode_id": ep.episode_id})
            pol.reset()
            for _ in range(5):
                obs, *_ = env.step(pol.choose_action(obs))
                if not (isinstance(obs, np.ndarray) and obs.shape == (5,)):
                    leak_ok = False
    res.append(("L", "policies receive only 5-dim observation arrays",
                "True", leak_ok, leak_ok))
    return res


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_fold(episodes, turbines, test_t, baselines_cfg):
    """Evaluate the configured baselines on the held-out turbine's episodes."""
    held = [e for e in episodes if e.turbine_id == test_t]
    rows = []
    for name, pol in baselines_cfg:
        for ep in held:
            traj, cum, reason = rollout(ep, pol)
            m = episode_metrics(ep, traj, cum, reason)
            m["baseline"] = name
            rows.append(m)
    return pd.DataFrame(rows)


def main():
    t_start = time.time()
    only_turbine = int(sys.argv[1]) if len(sys.argv) > 1 else None
    episodes = load_episodes(EPISODES_CSV)
    folds_df, turbines = build_folds(episodes)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(PROCESSED / "loto_folds.csv", index=False)
    print(f"folds saved: {len(turbines)} turbines, {len(folds_df)} episode-fold rows")

    print("\n=== deterministic tests ===")
    checks = run_deterministic_tests(episodes)
    for c, n, e, g, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {c} {n}: expected {e}, got {g}")
    if not all(ok for *_, ok in checks):
        print("tests FAILED - stopping")
        return

    fold_summaries, ep_results, thr_sel, pers_sel, safety_rows = [], [], [], [], []
    for test_t in turbines:
        if only_turbine is not None and test_t != only_turbine:
            continue
        print(f"\n--- outer fold: held-out turbine {test_t} ---")
        t0 = time.time()

        # parameter selection (inner LOTO on the 6 non-test turbines)
        thr_best, thr_diag, thr_all = select_params(
            episodes, turbines, test_t,
            lambda cand: FixedThresholdPolicy(cand), TAU_GRID)
        pers_best, pers_diag, pers_all = select_params(
            episodes, turbines, test_t,
            lambda cand: PersistencePolicy(cand[0], cand[1]), PERSISTENCE_GRID)

        for d in thr_all:
            thr_sel.append({"fold_turbine": test_t, "candidate_tau": d["candidate"],
                            "inner_score": d["score"], "selected": int(d["candidate"] == thr_best)})
        for d in pers_all:
            pers_sel.append({"fold_turbine": test_t,
                             "candidate_tau": d["candidate"][0],
                             "candidate_k": d["candidate"][1],
                             "inner_score": d["score"],
                             "selected": int(d["candidate"] == pers_best)})
        print(f"  selected threshold tau_h={thr_best} "
              f"(score {thr_diag['score']}); persistence (tau_h,k)={pers_best} "
              f"(score {pers_diag['score']})")

        baselines_cfg = [
            ("fixed_threshold", FixedThresholdPolicy(thr_best)),
            ("persistence", PersistencePolicy(pers_best[0], pers_best[1])),
            ("myopic", MyopicPolicy()),
        ]
        res = evaluate_fold(episodes, turbines, test_t, baselines_cfg)
        ep_results.append(res)

        for name, _ in baselines_cfg:
            sub = res[res["baseline"] == name]
            n = len(sub)
            anom = sub[sub["event_type"] == "anomaly"]
            norm = sub[sub["event_type"] == "normal"]
            fold_summaries.append({
                "fold_turbine": test_t, "baseline": name, "n_episodes": n,
                "mean_cumulative_reward": round(float(sub["cumulative_reward"].mean()), 4),
                "n_anomaly_intervened": int(anom["intervened"].sum()),
                "n_missed_anomalies": int(anom["missed_anomaly"].sum()),
                "mean_lead_days": (round(float(anom.loc[anom["lead_days"].notna(), "lead_days"].mean()), 2)
                                   if (anom["lead_days"].notna()).any() else None),
                "n_false_interventions": int(norm["false_intervention"].sum()),
                "false_intervention_rate": round(float(norm["false_intervention"].mean()), 3),
                "n_escalations": int(sub["escalations"].sum()),
                "n_critical_continues": int(sub["critical_continues"].sum()),
                "mean_max_q": round(float(sub["max_q"].mean()), 4),
                "n_continue": int(sub["n_continue"].sum()),
                "n_escalate": int(sub["n_escalate"].sum()),
                "n_intervene": int(sub["n_intervene"].sum()),
            })
        for ep in [e for e in episodes if e.turbine_id == test_t]:
            for name, pol in baselines_cfg:
                traj, cum, reason = rollout(ep, pol)
                m = episode_metrics(ep, traj, cum, reason)
                safety_rows.append({"fold_turbine": test_t, "baseline": name,
                                    "episode_id": ep.episode_id,
                                    "n_critical_days": int((traj["critical_state"] == 1).sum()),
                                    "n_critical_continues": m["critical_continues"],
                                    "max_q": m["max_q"],
                                    "terminal_reason": m["terminal_reason"]})
        print(f"  fold done in {time.time()-t0:.1f}s")

    ep_all = pd.concat(ep_results, ignore_index=True)
    fold_sum = pd.DataFrame(fold_summaries)
    safety = pd.DataFrame(safety_rows)
    sel_thr = pd.DataFrame(thr_sel)
    sel_pers = pd.DataFrame(pers_sel)

    print("\n=== aggregate (mean across held-out turbines) ===")
    agg = fold_sum.groupby("baseline", sort=False).agg(
        mean_cum=("mean_cumulative_reward", "mean"),
        total_intervened=("n_anomaly_intervened", "sum"),
        total_missed=("n_missed_anomalies", "sum"),
        total_false=("n_false_interventions", "sum"),
        false_rate=("false_intervention_rate", "mean"),
        total_crit_cont=("n_critical_continues", "sum"),
        mean_max_q=("mean_max_q", "mean")).reset_index()
    print(agg.to_string(index=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(BASELINE_XLSX, engine="openpyxl") as xw:
        fold_sum.to_excel(xw, sheet_name="LOTO_Summary", index=False)
        ep_all.to_excel(xw, sheet_name="Episode_Results", index=False)
        sel_thr.to_excel(xw, sheet_name="Threshold_Selection", index=False)
        sel_pers.to_excel(xw, sheet_name="Persistence_Selection", index=False)
        safety.to_excel(xw, sheet_name="Safety_Metrics", index=False)
        pd.DataFrame([{"case": c, "check": n, "expected": str(e), "actual": str(g),
                       "passed": bool(ok)} for c, n, e, g, ok in checks]
                     ).to_excel(xw, sheet_name="Checks", index=False)
    print(f"\nwrote {BASELINE_XLSX} in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
