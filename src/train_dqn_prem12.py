"""Targeted retraining experiment with P_prem = 1.20.

Purpose
-------
The evaluation-only sensitivity screening showed that raising the
premature-intervention penalty to 1.20 changes the relative ranking of the
DQN and myopic policies. This experiment retrains both DQN variants with
P_prem = 1.20 to separate policy adaptation from evaluation-only reward
reweighting.

Protocol (identical to the default training protocol except for the reward):
- same 7 LOTO folds (data/processed/loto_folds.csv), same 3 seeds, same 3000
  final epochs, turbine-balanced sampling, and structural masking;
- no new hyperparameter search: the fold-specific (lr, gamma) selected in the
  default training run for each (fold, variant) are reused from
  results/workbooks/default_dqn_evaluation.xlsx / Hyperparameters (selected == 1);
- architecture, replay buffer, exploration, and target-network updates are
  unchanged;
- the only methodological change is P_prem: 0.80 -> 1.20.

Models are saved under results/models/premature_penalty_dqn/ (clearly separated
from the default models); no selection models are saved.

Outputs
-------
  results/workbooks/premature_penalty_retraining_evaluation.xlsx
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from env_config import REWARD, SAFETY
from replay_env import load_episodes, ACT_ESCALATE, ACT_INTERVENE, ACTION_NAMES
from dqn_agent import DQNAgent
from baselines import MyopicPolicy
from evaluate_baselines import episode_metrics, rollout
from train_dqn import (train_agent, dqn_rollout, dqn_episode_metrics,
                       fold_summary_row, per_seed_aggregate)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "results" / "workbooks"
MODELS_DIR = PROJECT_ROOT / "results" / "models" / "premature_penalty_dqn"
EPISODES_CSV = PROCESSED / "pitch_episodes_daily.csv"
FOLDS_CSV = PROCESSED / "loto_folds.csv"
DEFAULT_XLSX = OUT_DIR / "default_dqn_evaluation.xlsx"
SENSITIVITY_XLSX = OUT_DIR / "parameter_sensitivity_screening.xlsx"
OUT_XLSX = OUT_DIR / "premature_penalty_retraining_evaluation.xlsx"

P_PREM_12 = {"P_prem": 1.20}          # the only reward change
SEEDS = [0, 1, 2]
VARIANTS = [("unconstrained", False), ("constrained", True)]


def load_default_hyperparams():
    """Fold-specific (lr, gamma) selected in the default run (no new search)."""
    hp = pd.read_excel(DEFAULT_XLSX, "Hyperparameters")
    hp = hp[hp["selected"] == 1]
    out = {}
    for _, r in hp.iterrows():
        out[(int(r["fold_turbine"]), r["variant"])] = (float(r["lr"]),
                                                       float(r["gamma"]))
    return out


def run_checks(episodes):
    """Quick checks for the targeted experiment."""
    res = []
    from replay_env import WindMaintenanceEnv
    from datetime import date as Date, timedelta
    from replay_env import DayRecord, Episode

    def synth(h, dh, p):
        recs = [DayRecord(date=Date(2023, 1, 1) + timedelta(days=i), h=h,
                          dh=dh, p=p, a=1.0, n_operating=144)
                for i in range(30)]
        return Episode(episode_id="T3", event_id=1, turbine_id=1,
                       event_type="anomaly", endpoint=recs[-1].date, days=recs)

    # P1: env applies the P_prem override to the intervention reward
    ep = synth(7.0, 3.0, 3.0)   # q = 0.35 + 0.35 + 0.045 = 0.745
    env12 = WindMaintenanceEnv([ep], mask_enabled=True,
                               reward_overrides=P_PREM_12)
    env12.reset(options={"episode_id": "T3"})
    q = env12._current_q()
    _, r12, *_ = env12.step(ACT_INTERVENE)
    exp12 = 1.0 * q - REWARD["C_i"] - 1.20 * (1 - q)
    env08 = WindMaintenanceEnv([ep], mask_enabled=True)
    env08.reset(options={"episode_id": "T3"})
    _, r08, *_ = env08.step(ACT_INTERVENE)
    exp08 = 1.0 * q - REWARD["C_i"] - REWARD["P_prem"] * (1 - q)
    res.append(("P1", "env intervention reward uses P_prem=1.20",
                f"{exp12:.5f}", f"{r12:.5f}", abs(r12 - exp12) < 1e-9))
    res.append(("P1", "differs from default-P_prem reward",
                f"{exp08:.5f}", f"{r08:.5f}",
                abs(r12 - exp08) > 1e-6))

    # P2: myopic with P_prem=1.20 is more conservative (intervenes later)
    pol12 = MyopicPolicy(reward=P_PREM_12)
    pol08 = MyopicPolicy()
    obs = np.array([6.0, 2.0, 2.0, 0.0, 1.0], dtype=np.float32)
    q = MyopicPolicy().action_values(obs)[3]
    v_int_12 = pol12.action_values(obs)[2]
    v_int_08 = pol08.action_values(obs)[2]
    res.append(("P2", "myopic P_prem=1.20 intervention value < default at q"
                f"={q:.3f}", f"{v_int_08:.5f}", f"{v_int_12:.5f}",
                v_int_12 < v_int_08))

    # P3: reproducibility of training under the override (same seed twice)
    train = [e for e in episodes if e.turbine_id != 12]
    q_vals = []
    for _ in range(2):
        ag, _, _ = train_agent(train, False, seed=7, epochs=60, diag=False,
                               reward_overrides=P_PREM_12)
        with torch.no_grad():
            qv = ag.q(torch.as_tensor(np.array([4.0, 1.0, 1.0, 0.0, 1.0],
                                               dtype=np.float32))).numpy()
        q_vals.append(qv)
    same = bool(np.allclose(q_vals[0], q_vals[1], atol=1e-12))
    res.append(("P3", "training under P_prem=1.20 is reproducible",
                "True", same, same))
    fin = bool(np.isfinite(q_vals[0]).all())
    res.append(("P3", "Q-values finite", "True", fin, fin))
    return res


def main():
    t_start = time.time()
    args = sys.argv[1:]
    only_fold = int(args[0]) if len(args) > 0 and args[0].isdigit() else None
    only_seed = int(args[1]) if len(args) > 1 and args[1].isdigit() else None
    final_epochs = (int(args[2]) if len(args) > 2 and args[2].isdigit()
                    else None)

    episodes = load_episodes(EPISODES_CSV)
    folds_df = pd.read_csv(FOLDS_CSV)
    turbines = sorted(folds_df["fold_turbine"].unique())
    hp = load_default_hyperparams()
    print(f"folds: {len(turbines)} turbines; default hyperparameters reused:")
    for t in turbines:
        for v, _ in VARIANTS:
            lr, gm = hp[(t, v)]
            print(f"  fold {t:>2} {v:12s} lr={lr:g} gamma={gm}")

    print("\n=== checks ===")
    checks = run_checks(episodes)
    for c, n, e, g, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {c} {n}: expected {e}, got {g}")
    if not all(ok for *_, ok in checks):
        print("tests FAILED - stopping")
        return

    fold_rows, ep_rows, train_sum = [], [], []
    for test_t in turbines:
        if only_fold is not None and test_t != only_fold:
            continue
        held = [e for e in episodes if e.turbine_id == test_t]
        train = [e for e in episodes if e.turbine_id != test_t]
        print(f"\n--- outer fold: held-out turbine {test_t} "
              f"({len(train)} train, {len(held)} test episodes) ---")
        for variant, mask_enabled in VARIANTS:
            lr, gm = hp[(test_t, variant)]
            for seed in SEEDS:
                if only_seed is not None and seed != only_seed:
                    continue
                t0 = time.time()
                agent, summary, _ = train_agent(
                    train, mask_enabled, seed, epochs=final_epochs,
                    cfg={"lr": lr, "gamma": gm}, progress=True,
                    reward_overrides=P_PREM_12)
                summary["fold_turbine"] = test_t
                summary["variant"] = variant
                train_sum.append(summary)
                ckpt = MODELS_DIR / variant / \
                    f"dqn_prem12_fold{test_t}_seed{seed}.pt"
                agent.save(ckpt)
                for ep in held:
                    traj, cum, reason = dqn_rollout(
                        ep, agent, mask_enabled, reward_overrides=P_PREM_12)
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
    sum_all = pd.DataFrame(train_sum)
    ps = per_seed_aggregate(fold_sum)
    print("\n=== per-seed aggregates (means over folds) ===")
    print(ps.to_string(index=False))
    print("\n=== mean +/- std over seeds ===")
    agg = ps.groupby("variant", sort=False).agg(
        mean_cum=("mean_cum", "mean"), cum_std=("mean_cum", "std"),
        missed=("sum_missed", "mean"), false=("sum_false", "mean"),
        crit_cont=("sum_crit_cont", "mean"), esc=("sum_escalations", "mean"),
        lead=("mean_lead_days", "mean")).reset_index()
    print(agg.to_string(index=False))

    # ------------------------------------------------------------------
    # Myopic under P_prem = 1.20 (rebuilt decision rule, cheap rerun)
    # ------------------------------------------------------------------
    def myopic_eval(reward_override):
        rows = []
        for ep in episodes:
            traj, cum, reason = rollout(ep, MyopicPolicy(reward=reward_override),
                                        reward=reward_override)
            m = episode_metrics(ep, traj, cum, reason)
            m["risk_exposure"] = round(float(traj["q"].sum()), 4)
            rows.append(m)
        df = pd.DataFrame(rows)
        anom = df[df["event_type"] == "anomaly"]
        norm = df[df["event_type"] == "normal"]
        fold_cum = df.groupby("turbine_id")["cumulative_reward"].mean()
        lead = anom.loc[anom["lead_days"].notna(), "lead_days"]
        return {
            "mean_cum": round(float(fold_cum.mean()), 5),
            "missed": int(anom["missed_anomaly"].sum()),
            "false": int(norm["false_intervention"].sum()),
            "lead": round(float(lead.mean()), 2) if len(lead) else None,
            "escalations": int(df["escalations"].sum()),
            "crit_cont": int(df["critical_continues"].sum()),
            "risk_exposure": round(float(df["risk_exposure"].sum()), 2),
        }

    myo12 = myopic_eval(P_PREM_12)
    myo08 = myopic_eval(None)
    print("\n=== myopic (recomputed) ===")
    print(f"  P_prem=0.80: {myo08}")
    print(f"  P_prem=1.20: {myo12}")

    # ------------------------------------------------------------------
    # Comparison with default-reward references (default evaluation workbook)
    # ------------------------------------------------------------------
    am = pd.read_excel(DEFAULT_XLSX, "All_Methods").set_index("method")
    sens = pd.read_excel(SENSITIVITY_XLSX, "Method_Summary")
    sens_c = sens[(sens["scenario"] == "C_prem")].set_index("method")
    comp_rows = [
        {"method": "myopic", "trained_Pprem": 0.80, "evaluated_Pprem": 0.80,
         "mean_cum": float(am.loc["myopic", "mean_cum"]), "cum_std": np.nan,
         "missed": int(am.loc["myopic", "missed"]),
         "false": int(am.loc["myopic", "false"]),
         "lead": float(am.loc["myopic", "lead"]),
         "escalations": int(am.loc["myopic", "escalations"]),
         "crit_cont": int(am.loc["myopic", "crit_cont"]),
         "risk_exposure": float(am.loc["myopic", "risk_exposure"]),
         "note": "default-reward baseline"},
        {"method": "myopic", "trained_Pprem": 1.20, "evaluated_Pprem": 1.20,
         **myo12, "cum_std": np.nan,
         "note": "decision rule rebuilt under P_prem=1.20"},
        {"method": "dqn_unconstrained", "trained_Pprem": 0.80,
         "evaluated_Pprem": 1.20,
         "mean_cum": float(sens_c.loc["dqn_unconstrained", "mean_cum"]),
         "cum_std": float(sens_c.loc["dqn_unconstrained", "cum_std"]),
         "missed": round(float(sens_c.loc["dqn_unconstrained", "missed"]), 3),
         "false": round(float(sens_c.loc["dqn_unconstrained", "false"]), 3),
         "lead": float(sens_c.loc["dqn_unconstrained", "lead"]),
         "escalations": round(float(sens_c.loc["dqn_unconstrained", "escalations"]), 3),
         "crit_cont": round(float(sens_c.loc["dqn_unconstrained", "crit_cont"]), 3),
         "risk_exposure": float(sens_c.loc["dqn_unconstrained", "risk_exposure"]),
         "note": "default-trained policy, re-evaluated under P_prem=1.20"},
        {"method": "dqn_constrained", "trained_Pprem": 0.80,
         "evaluated_Pprem": 1.20,
         "mean_cum": float(sens_c.loc["dqn_constrained", "mean_cum"]),
         "cum_std": float(sens_c.loc["dqn_constrained", "cum_std"]),
         "missed": round(float(sens_c.loc["dqn_constrained", "missed"]), 3),
         "false": round(float(sens_c.loc["dqn_constrained", "false"]), 3),
         "lead": float(sens_c.loc["dqn_constrained", "lead"]),
         "escalations": round(float(sens_c.loc["dqn_constrained", "escalations"]), 3),
         "crit_cont": round(float(sens_c.loc["dqn_constrained", "crit_cont"]), 3),
         "risk_exposure": float(sens_c.loc["dqn_constrained", "risk_exposure"]),
         "note": "default-trained policy, re-evaluated under P_prem=1.20"},
    ]
    for variant, _ in VARIANTS:
        sub = ps[ps["variant"] == variant]
        comp_rows.append({
            "method": f"dqn_{variant}", "trained_Pprem": 1.20,
            "evaluated_Pprem": 1.20,
            "mean_cum": round(float(sub["mean_cum"].mean()), 5),
            "cum_std": round(float(sub["mean_cum"].std()), 5),
            "missed": round(float(sub["sum_missed"].mean()), 3),
            "false": round(float(sub["sum_false"].mean()), 3),
            "lead": round(float(sub["mean_lead_days"].mean()), 2),
            "escalations": round(float(sub["sum_escalations"].mean()), 3),
            "crit_cont": round(float(sub["sum_crit_cont"].mean()), 3),
            "risk_exposure": np.nan,
            "note": "retrained under P_prem=1.20"})
    # risk exposure for the retrained runs (sum over 21 held-out episodes, per seed)
    for variant, _ in VARIANTS:
        per_seed_exp = ep_all[ep_all["variant"] == variant].groupby(
            "seed")["risk_exposure"].sum()
        for r in comp_rows:
            if (r["method"] == f"dqn_{variant}"
                    and r["trained_Pprem"] == 1.20):
                r["risk_exposure"] = round(
                    float(per_seed_exp.mean()), 2)
    comp = pd.DataFrame(comp_rows)
    comp["rank"] = comp.groupby("evaluated_Pprem",
                                sort=False)["mean_cum"].rank(
        ascending=False).astype(int)
    print("\n=== Comparison (P_prem=1.20; trained/evaluated settings explicit) ===")
    print(comp.to_string(index=False))

    # ------------------------------------------------------------------
    # Safety comparison (constrained vs unconstrained, P_prem=1.20)
    # ------------------------------------------------------------------
    saf = []
    for test_t, g in fold_sum.groupby("fold_turbine", sort=False):
        un = g[g["variant"] == "unconstrained"].mean(numeric_only=True)
        cn = g[g["variant"] == "constrained"].mean(numeric_only=True)
        if not np.isfinite(un["mean_cumulative_reward"]) or not np.isfinite(
                cn["mean_cumulative_reward"]):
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
            "un_false": int(un["n_false_interventions"]),
            "cn_false": int(cn["n_false_interventions"]),
            "un_esc": int(un["n_escalations"]),
            "cn_esc": int(cn["n_escalations"]),
        })
    saf_df = pd.DataFrame(saf)
    print("\n=== safety comparison (P_prem=1.20) ===")
    print(saf_df.to_string(index=False))

    # ------------------------------------------------------------------
    # Workbook
    # ------------------------------------------------------------------
    ok126 = len(ep_all) == 126 and list(
        ep_all.groupby(["variant", "seed"]).size().unique()) == [21]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
        fold_sum.to_excel(w, sheet_name="LOTO_Summary", index=False)
        ep_all.to_excel(w, sheet_name="Episode_Results", index=False)
        ps.to_excel(w, sheet_name="Seed_Results", index=False)
        comp.to_excel(w, sheet_name="Comparison_Default", index=False)
        saf_df.to_excel(w, sheet_name="Safety_Comparison", index=False)
        pd.DataFrame([{"case": c, "check": n, "expected": str(e),
                       "actual": str(g), "passed": bool(ok)}
                      for c, n, e, g, ok in checks]
                     ).to_excel(w, sheet_name="Checks", index=False)
        pd.DataFrame([{"item": "episode rows (126 expected)",
                       "value": len(ep_all), "verified": ok126},
                      {"item": "models trained (42 expected)",
                       "value": len(sum_all), "verified": len(sum_all) == 42},
                      {"item": "any non-finite training values",
                       "value": int(sum_all["any_nonfinite"].sum()),
                       "verified": int(sum_all["any_nonfinite"].sum()) == 0},
                      {"item": "action collapse runs",
                       "value": int(sum_all["action_collapse"].sum()),
                       "verified": True}]
                     ).to_excel(w, sheet_name="Run_Verification", index=False)
    print(f"\nwrote {OUT_XLSX} in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
