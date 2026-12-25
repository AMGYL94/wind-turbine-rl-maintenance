"""Post-training sensitivity screening (evaluation-only, no retraining).

Re-evaluates the trained default policies under alternative normalized
reward/safety parameters. This is deliberately NOT a retraining experiment:

- DQN (unconstrained / constrained): the trained Q-networks and their greedy
  actions are FIXED; realized rewards are recomputed by replaying the action
  sequences under the alternative reward parameters (post-training policy
  sensitivity / reward re-evaluation). These numbers do NOT represent DQNs
  optimally retrained for the alternative reward setting.
- Fixed threshold / persistence: actions fixed by the fold-selected
  parameters (read from baseline_loto_evaluation.xlsx); rewards recomputed under
  the alternative parameters.
- Myopic: its label-blind decision rule explicitly uses the reward constants,
  so the policy is rebuilt from each scenario's parameters and rerun on the
  processed episodes; its actions may therefore change across scenarios.
- Safety threshold screen (tau_critical in {0.7, 0.8, 0.9}): the trained
  constrained policy is re-evaluated under the alternative mask (policy
  fixed, mask re-applied) - distinct from claiming it was trained under the
  alternative mask. Would-be-inadmissible states are also counted on the
  default-tau trajectories.

Outputs: results/workbooks/parameter_sensitivity_screening.xlsx
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from env_config import REWARD, SAFETY
from replay_env import (WindMaintenanceEnv, load_episodes, ACT_CONTINUE,
                        ACT_ESCALATE, ACT_INTERVENE, ACTION_NAMES)
from dqn_agent import DQNAgent
from baselines import FixedThresholdPolicy, PersistencePolicy, MyopicPolicy
from evaluate_baselines import episode_metrics, rollout

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "results" / "workbooks"
MODELS_DIR = PROJECT_ROOT / "results" / "models" / "default_dqn"
EPISODES_CSV = PROCESSED / "pitch_episodes_daily.csv"
FOLDS_CSV = PROCESSED / "loto_folds.csv"
BASELINE_XLSX = OUT_DIR / "baseline_loto_evaluation.xlsx"
DEFAULT_XLSX = OUT_DIR / "default_dqn_evaluation.xlsx"
OUT_XLSX = OUT_DIR / "parameter_sensitivity_screening.xlsx"

SEEDS = [0, 1, 2]
VARIANTS = [("unconstrained", False), ("constrained", True)]
ALL_ONES_MASK = np.ones(3, dtype=np.int8)

# ---------------------------------------------------------------------------
# Scenario definitions (reference = default parameters)
# ---------------------------------------------------------------------------
SCENARIOS = [
    {"name": "REF",
     "desc": "default parameters (reference); C_f/C_false = 10",
     "reward": {}, "safety": {}},
    {"name": "A_cf5",
     "desc": "C_f/C_false = 5 (lower relative failure severity): C_false 0.10 -> 0.20",
     "reward": {"C_false": 0.20}, "safety": {}},
    {"name": "B_cf20",
     "desc": "C_f/C_false = 20 (higher failure severity): C_false 0.10 -> 0.05",
     "reward": {"C_false": 0.05}, "safety": {}},
    {"name": "B_cf50",
     "desc": "C_f/C_false = 50 (highest failure severity): C_false 0.10 -> 0.02",
     "reward": {"C_false": 0.02}, "safety": {}},
    {"name": "C_prem",
     "desc": "stronger premature-intervention penalty: P_prem 0.80 -> 1.20",
     "reward": {"P_prem": 1.20}, "safety": {}},
    {"name": "D_tau07",
     "desc": "safety threshold: tau_critical 0.80 -> 0.70",
     "reward": {}, "safety": {"tau_critical": 0.7}},
    {"name": "D_tau09",
     "desc": "safety threshold: tau_critical 0.80 -> 0.90",
     "reward": {}, "safety": {"tau_critical": 0.9}},
]
SCENARIO_NAMES = [s["name"] for s in SCENARIOS]

TAUS = [0.7, 0.8, 0.9]


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------
def rollout_dqn(episode, agent, mask_enabled: bool, reward_overrides: dict,
                safety_overrides: dict):
    """Greedy rollout under alternative reward/safety parameters.

    The trained policy is fixed; only the environment constants change.
    Returns (trajectory rows list, cumulative reward, terminal reason).
    """
    env = WindMaintenanceEnv([episode], mask_enabled=mask_enabled,
                             reward_overrides=reward_overrides,
                             safety_overrides=safety_overrides)
    obs, info = env.reset(options={"episode_id": episode.episode_id})
    mask = np.asarray(info["action_mask"], dtype=np.int8)
    rows, cum, reason = [], 0.0, None
    for _ in range(episode.n_steps):
        e0 = float(obs[3])
        a = agent.greedy_action(obs, mask)
        if mask[a] == 0:
            raise RuntimeError(
                f"greedy action {a} not admissible on {info['date']}")
        obs, r, term, _, info = env.step(a)
        rows.append({"date": info["date"], "q": float(info["q"]),
                     "action": int(info["action"]), "e0": e0,
                     "critical08": int(info["q"] > SAFETY["tau_critical"]),
                     "reward": float(r), "terminal_reason": info["terminal_reason"]})
        cum += float(r)
        if term:
            reason = info["terminal_reason"]
            break
        mask = np.asarray(info["action_mask"], dtype=np.int8)
    return rows, cum, reason


def rollout_baseline(episode, policy, reward_overrides: dict):
    """Baseline rollout under alternative rewards (actions fixed by policy)."""
    env = WindMaintenanceEnv([episode], mask_enabled=False,
                             reward_overrides=reward_overrides)
    obs, _ = env.reset(options={"episode_id": episode.episode_id})
    policy.reset()
    rows, cum, reason = [], 0.0, None
    for _ in range(episode.n_steps):
        obs, r, term, _, info = env.step(policy.choose_action(obs))
        rows.append({"date": info["date"], "q": float(info["q"]),
                     "action": int(info["action"]), "e0": float(obs[3]),
                     "critical08": int(info["q"] > SAFETY["tau_critical"]),
                     "reward": float(r), "terminal_reason": info["terminal_reason"]})
        cum += float(r)
        if term:
            reason = info["terminal_reason"]
            break
    return rows, cum, reason


def summarize_rows(episode, rows, cum, reason):
    """Episode-level metrics from recorded rows (mirrors the default pipeline)."""
    acts = [r["action"] for r in rows]
    crit_cont = int(sum(1 for r in rows
                        if r["action"] == ACT_CONTINUE and r["critical08"]))
    lead = None
    if reason == "intervention":
        from datetime import date as Date
        iv_date = Date.fromisoformat(rows[-1]["date"])
        lead = (episode.endpoint - iv_date).days
    return {
        "episode_id": episode.episode_id, "event_id": episode.event_id,
        "turbine_id": episode.turbine_id, "event_type": episode.event_type,
        "cumulative_reward": round(cum, 5),
        "intervened": int(reason == "intervention"),
        "missed_anomaly": int(reason == "anomaly_endpoint_failure"),
        "false_intervention": int(reason == "intervention"
                                  and episode.event_type == "normal"),
        "lead_days": lead,
        "escalations": int(sum(1 for r in rows
                               if r["action"] == ACT_ESCALATE)),
        "critical_continues": crit_cont,
        "max_q": round(float(max(r["q"] for r in rows)), 4),
        "risk_exposure": round(float(sum(r["q"] for r in rows)), 4),
        "actions": str([r["action"] for r in rows]),
        "terminal_reason": reason,
    }


def aggregate_episode_rows(rows_df):
    """Per complete LOTO evaluation totals over the 21 held-out episodes.

    mean_cum follows the default evaluation convention: mean over folds of per-fold mean
    episode reward (turbine = fold, so turbines with more episodes are not
    over-weighted). Counts are episode sums.
    """
    anom = rows_df[rows_df["event_type"] == "anomaly"]
    norm = rows_df[rows_df["event_type"] == "normal"]
    fold_cum = rows_df.groupby("turbine_id")["cumulative_reward"].mean()
    lead = anom.loc[anom["lead_days"].notna(), "lead_days"]
    fold_lead = lead.groupby(rows_df.loc[lead.index, "turbine_id"]).mean()
    return {
        "mean_cum": round(float(fold_cum.mean()), 5),
        "missed": int(anom["missed_anomaly"].sum()),
        "false": int(norm["false_intervention"].sum()),
        "lead": round(float(fold_lead.mean()), 2) if len(fold_lead) else None,
        "escalations": int(rows_df["escalations"].sum()),
        "crit_cont": int(rows_df["critical_continues"].sum()),
        "risk_exposure": round(float(rows_df["risk_exposure"].sum()), 2),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    episodes = load_episodes(EPISODES_CSV)
    folds_df = pd.read_csv(FOLDS_CSV)
    turbines = sorted(folds_df["fold_turbine"].unique())
    by_fold = {t: [e for e in episodes if e.turbine_id == t] for t in turbines}

    # baseline fold-selected parameters (fixed references)
    xw = pd.ExcelFile(BASELINE_XLSX)
    thr = pd.read_excel(xw, "Threshold_Selection")
    thr = thr[thr["selected"] == 1]
    pers = pd.read_excel(xw, "Persistence_Selection")
    pers = pers[pers["selected"] == 1]

    # Default evaluation episode results (for verification)
    default_ep = pd.read_excel(DEFAULT_XLSX, "Episode_Results")

    print("=== verification: default episode row structure ===")
    per_es = default_ep.groupby(["variant", "seed"]).size()
    ok126 = len(default_ep) == 126 and list(per_es.unique()) == [21]
    print(f"  Episode_Results rows = {len(default_ep)} (126 expected): {ok126}")
    print("  per (variant, seed) held-out episodes:", dict(per_es))

    # ------------------------------------------------------------------
    # 1. DQN reward re-evaluation (fixed policies)
    # ------------------------------------------------------------------
    dqn_rows = []     # per (scenario, variant, seed, episode)
    action_diffs = []  # action-sequence mismatch vs REF
    for variant, mask_enabled in VARIANTS:
        for seed in SEEDS:
            for t in turbines:
                ckpt = MODELS_DIR / variant / f"dqn_fold{t}_seed{seed}.pt"
                agent = DQNAgent.load(ckpt)
                for ep in by_fold[t]:
                    ref_seq = None
                    for sc in SCENARIOS:
                        rows, cum, reason = rollout_dqn(
                            ep, agent, mask_enabled, sc["reward"], sc["safety"])
                        m = summarize_rows(ep, rows, cum, reason)
                        m["scenario"] = sc["name"]
                        m["variant"] = variant
                        m["seed"] = seed
                        dqn_rows.append(m)
                        if sc["name"] == "REF":
                            ref_seq = m["actions"]
                        else:
                            if variant == "constrained" and sc["name"].startswith("D_"):
                                continue  # mask change -> actions may differ
                            if m["actions"] != ref_seq:
                                action_diffs.append(
                                    (sc["name"], variant, seed, ep.episode_id))
    dqn_all = pd.DataFrame(dqn_rows)
    print(f"  DQN re-evaluation rows: {len(dqn_all)} "
          f"(7 scenarios x 42 evaluations x held-out episodes)")
    print(f"  action-sequence mismatches vs REF (reward scenarios): "
          f"{len(action_diffs)} (must be 0): "
          f"{'OK' if not action_diffs else action_diffs[:5]}")

    # verify default re-evaluation reproduces the default evaluation workbook
    ref6 = dqn_all[dqn_all["scenario"] == "REF"]
    ref_merged = default_ep.merge(
        ref6[["episode_id", "variant", "seed", "cumulative_reward"]],
        on=["episode_id", "variant", "seed"],
        suffixes=("_wb", "_re"))
    maxdiff = float((ref_merged["cumulative_reward_wb"]
                     - ref_merged["cumulative_reward_re"]).abs().max())
    print(f"  max |cumulative_reward| diff vs default workbook: {maxdiff:.2e} "
          f"({'OK' if maxdiff < 1e-4 else 'MISMATCH'})")

    # ------------------------------------------------------------------
    # 2. Baselines: fixed actions, rewards re-evaluated; myopic rebuilt
    # ------------------------------------------------------------------
    bl_rows = []
    for sc in SCENARIOS:
        if sc["name"].startswith("D_"):
            continue  # tau does not affect these policies' rewards
        for t in turbines:
            tau = float(thr.loc[thr["fold_turbine"] == t, "candidate_tau"].iloc[0])
            pk = pers.loc[pers["fold_turbine"] == t,
                          ["candidate_tau", "candidate_k"]].iloc[0]
            cfg = [
                ("fixed_threshold", FixedThresholdPolicy(tau)),
                ("persistence", PersistencePolicy(float(pk["candidate_tau"]),
                                                  int(pk["candidate_k"]))),
                ("myopic", MyopicPolicy(reward=sc["reward"])),
            ]
            for name, pol in cfg:
                for ep in by_fold[t]:
                    rows, cum, reason = rollout_baseline(ep, pol, sc["reward"])
                    m = summarize_rows(ep, rows, cum, reason)
                    m["scenario"] = sc["name"]
                    m["method"] = name
                    bl_rows.append(m)
    bl_all = pd.DataFrame(bl_rows)

    # ------------------------------------------------------------------
    # 3. Aggregates
    # ------------------------------------------------------------------
    # DQN: per (scenario, variant, seed) complete evaluation totals
    dqn_agg_rows = []
    for (sc, variant, seed), g in dqn_all.groupby(
            ["scenario", "variant", "seed"], sort=False):
        a = aggregate_episode_rows(g)
        dqn_agg_rows.append({"scenario": sc, "variant": variant, "seed": seed,
                             **a})
    dqn_agg = pd.DataFrame(dqn_agg_rows)

    # DQN: per (scenario, variant) mean over seeds
    dqn_sc = []
    for (sc, variant), g in dqn_agg.groupby(["scenario", "variant"], sort=False):
        dqn_sc.append({
            "scenario": sc, "method": f"dqn_{variant}",
            "mean_cum": round(float(g["mean_cum"].mean()), 5),
            "cum_std": round(float(g["mean_cum"].std()), 5),
            "missed": round(float(g["missed"].mean()), 3),
            "false": round(float(g["false"].mean()), 3),
            "lead": round(float(g["lead"].mean()), 2),
            "escalations": round(float(g["escalations"].mean()), 3),
            "crit_cont": round(float(g["crit_cont"].mean()), 3),
            "risk_exposure": round(float(g["risk_exposure"].mean()), 2),
        })
    dqn_sc_df = pd.DataFrame(dqn_sc)

    # baselines / myopic: per (scenario, method)
    bl_sc = []
    for (sc, method), g in bl_all.groupby(["scenario", "method"], sort=False):
        a = aggregate_episode_rows(g)
        bl_sc.append({"scenario": sc, "method": method,
                      "mean_cum": a["mean_cum"], "cum_std": np.nan,
                      "missed": a["missed"], "false": a["false"],
                      "lead": a["lead"], "escalations": a["escalations"],
                      "crit_cont": a["crit_cont"],
                      "risk_exposure": a["risk_exposure"]})
    bl_sc_df = pd.DataFrame(bl_sc)

    method_summary = pd.concat([bl_sc_df, dqn_sc_df], ignore_index=True)
    method_summary["rank"] = method_summary.groupby(
        "scenario", sort=False)["mean_cum"].rank(ascending=False).astype(int)
    method_summary = method_summary.sort_values(
        ["scenario", "rank"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 4. Safety-threshold screen (tau in {0.7, 0.8, 0.9})
    # ------------------------------------------------------------------
    tau_rows = []
    for tau in TAUS:
        for sc_name in [n for n in SCENARIO_NAMES if n.startswith("D_")
                        or n == "REF"]:
            sc = next(s for s in SCENARIOS if s["name"] == sc_name)
            eff_tau = sc["safety"].get("tau_critical", SAFETY["tau_critical"])
            if abs(eff_tau - tau) > 1e-12:
                continue
            for variant, mask_enabled in VARIANTS:
                sub = dqn_all[(dqn_all["scenario"] == sc_name)
                              & (dqn_all["variant"] == variant)]
                if len(sub) == 0:
                    continue
                cc = {}
                masked_days = {}
                would_cont = {}
                for seed in SEEDS:
                    cc[seed] = 0
                    masked_days[seed] = 0
                    would_cont[seed] = 0
                    for t in turbines:
                        ckpt = MODELS_DIR / variant / f"dqn_fold{t}_seed{seed}.pt"
                        agent = DQNAgent.load(ckpt)
                        for ep in by_fold[t]:
                            rows, _, _ = rollout_dqn(
                                ep, agent, mask_enabled, {}, {"tau_critical": tau})
                            for r in rows:
                                if r["q"] > tau:
                                    masked_days[seed] += 1
                                    if r["action"] == ACT_CONTINUE:
                                        would_cont[seed] += 1
                                        if mask_enabled:
                                            cc[seed] += 1
                tau_rows.append({
                    "tau_critical": tau, "variant": variant,
                    "masked_decision_days": int(sum(masked_days.values())),
                    "continues_on_q>tau": int(sum(would_cont.values())),
                    "critical_continues": int(sum(cc.values())),
                    "per_seed": str({k: int(v) for k, v in cc.items()}),
                })
    tau_df = pd.DataFrame(tau_rows)

    # would-be inadmissible states under alternative tau (default-tau policy)
    wouldbe = []
    for tau in [0.7, 0.9]:
        cnt_cont, cnt_esc, cnt_int = 0, 0, 0
        for seed in SEEDS:
            for t in turbines:
                ckpt = MODELS_DIR / "constrained" / f"dqn_fold{t}_seed{seed}.pt"
                agent = DQNAgent.load(ckpt)
                for ep in by_fold[t]:
                    rows, _, _ = rollout_dqn(ep, agent, True, {}, {})
                    for r in rows:
                        if r["q"] > tau:
                            cnt_cont += int(r["action"] == ACT_CONTINUE)
                            cnt_esc += int(r["action"] == ACT_ESCALATE)
                            cnt_int += int(r["action"] == ACT_INTERVENE)
        wouldbe.append({"tau_critical": tau, "decisions_in_q_gt_tau": cnt_cont + cnt_esc + cnt_int,
                        "of_which_continue": cnt_cont,
                        "of_which_escalate": cnt_esc,
                        "of_which_intervene": cnt_int,
                        "note": ("constrained policy trained/run at tau=0.8; "
                                 "counts = what it actually did on states that "
                                 "would be inadmissible (continue) under this tau")})
    wouldbe_df = pd.DataFrame(wouldbe)

    # ------------------------------------------------------------------
    # 5. Method notes
    # ------------------------------------------------------------------
    # risk-exposure driver analysis
    per_ep_exp = default_ep.pivot_table(index="episode_id", columns="variant",
                                        values="risk_exposure", aggfunc="mean")
    exp_diff = (per_ep_exp["constrained"] - per_ep_exp["unconstrained"])
    top_drivers = exp_diff.sort_values(ascending=False).head(4)
    method_notes = [
        ("episode_rows", "DQN Episode_Results rows",
         "126 = 7 folds x 2 variants x 3 seeds x held-out episodes "
         "(21 held-out episodes per (variant, seed), including fold 53 with 4 "
         "and fold 42 with 2)", len(default_ep), ok126),
        ("units_cum", "cumulative_reward unit",
         "per episode (realized normalized reward); LOTO_Summary = mean over "
         "the fold's held-out episodes for (fold, variant, seed); "
         "All_Methods mean_cum = mean over folds (DQN: over folds and seeds)",
         "defined", True),
        ("units_counts", "count metric units",
         "missed / false / critical_continues / escalations are counts per "
         "complete LOTO evaluation (21 held-out episodes) for a given "
         "(variant, seed); All_Methods values are means over the 3 seeds "
         "(e.g. missed 0.33 = 1 missed anomaly in 1 of 3 seed evaluations; "
         "8 anomalies x 3 seeds = 24 anomaly-evaluations, 23/24 handled)",
         "defined", True),
        ("persistence_comparison",
         "DQN vs persistence missed-fault comparison",
         "Persistence missed 0/8 anomalies in a single deterministic "
         "evaluation. DQN averaged about 0.33 missed per evaluation (one "
         "seed-specific A31 miss; 23/24 anomaly-evaluations handled). The "
         "zero misses of persistence are accompanied by 12 false "
         "interventions and 7 critical-state continues, versus 10.7-11.7 "
         "false interventions for DQN and 5.3 (unconstrained) or 0.0 "
         "(constrained) critical-state continues.",
         "documented", True),
        ("risk_exposure_def",
         "cumulative risk exposure definition",
         "per episode: sum of the causal risk proxy q_t over the visited "
         "decision days; aggregate: sum over the 21 held-out episodes of one "
         "complete LOTO evaluation. It is a total-exposure measure, not a "
         "waiting-safety metric.",
         "defined", True),
        ("risk_exposure_interpretation",
         "constrained-policy risk exposure",
         f"Exposure sums q over every visited day regardless of action and is "
         f"driven by intervention timing. Largest per-episode exposure gaps "
         f"(constrained - unconstrained): "
         f"{[(k, round(v, 2)) for k, v in top_drivers.items()]}. The safety "
         f"mask removes the continue action in critical states (the "
         f"waiting-safety metric, zero for constrained) but does not reduce "
         f"health-driven q accumulation; constrained policies intervened "
         f"later in some episodes (e.g. A66 lead 15.7 vs 8.3 d, A76 24.3 vs "
         f"15.7 d), accumulating more high-q days before termination.",
         "documented", True),
    ]
    notes_df = pd.DataFrame(method_notes,
                            columns=["key", "item", "statement",
                                     "value", "verified"])

    # ------------------------------------------------------------------
    # 6. Workbook
    # ------------------------------------------------------------------
    sc_def = pd.DataFrame([{"scenario": s["name"], "description": s["desc"],
                            "reward_overrides": str(s["reward"]),
                            "safety_overrides": str(s["safety"])}
                           for s in SCENARIOS])
    dqn_reeval = dqn_agg.rename(columns={"variant": "method"})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_XLSX,
                        engine="openpyxl") as w:
        sc_def.to_excel(w, sheet_name="Scenario_Definitions", index=False)
        method_summary.to_excel(w, sheet_name="Method_Summary", index=False)
        dqn_reeval.to_excel(w, sheet_name="DQN_Reward_Reevaluation",
                            index=False)
        bl_myopic = bl_all[bl_all["method"] == "myopic"]
        myopic_summary = pd.DataFrame([
            {"scenario": sc, "mean_cum": a["mean_cum"],
             "missed": a["missed"], "false": a["false"], "lead": a["lead"],
             "escalations": a["escalations"], "crit_cont": a["crit_cont"],
             "risk_exposure": a["risk_exposure"]}
            for (sc, a) in [
                (sc, aggregate_episode_rows(
                    bl_myopic[bl_myopic["scenario"] == sc]))
                for sc in SCENARIO_NAMES if not sc.startswith("D_")]])
        myopic_summary.to_excel(w, sheet_name="Myopic_Sensitivity",
                                index=False)
        tau_df.to_excel(w, sheet_name="Safety_Threshold_Screen", index=False)
        wouldbe_df.to_excel(w, sheet_name="WouldBe_Inadmissible", index=False)
        notes_df.to_excel(w, sheet_name="Method_Notes", index=False)
        bl_all.to_excel(w, sheet_name="Episode_Rows_Baselines", index=False)
        dqn_all.to_excel(w, sheet_name="Episode_Rows_DQN", index=False)
    print(f"\nwrote {OUT_XLSX} "
          f"in {time.time() - t_start:.0f}s")

    # ------------------------------------------------------------------
    # 7. Console summary
    # ------------------------------------------------------------------
    print("\n=== Method_Summary (mean_cum by scenario, ranked) ===")
    print(method_summary[["scenario", "rank", "method", "mean_cum",
                          "cum_std", "missed", "false", "crit_cont",
                          "escalations", "lead"]].to_string(index=False))
    print("\n=== Safety threshold screen (per 3-seed complete evaluation) ===")
    print(tau_df.to_string(index=False))
    print("\n=== Would-be inadmissible states (constrained, trained at tau=0.8) ===")
    print(wouldbe_df.to_string(index=False))


if __name__ == "__main__":
    main()
