"""Evaluate original and zero-discount constrained DQN checkpoints.

Read-only with respect to existing models and results. Writes the gamma=0
comparison workbook.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from train_dqn import (
    dqn_all_methods_rows,
    dqn_episode_metrics,
    dqn_rollout,
    fold_summary_row,
    per_seed_aggregate,
)
from train_dqn_gamma0 import (
    EVAL_XLSX,
    GAMMA0,
    GAMMA0_DIR,
    MANIFEST,
    ORIGINAL_MODELS,
    divergence_rows,
    load_agent,
    n20_detail,
    selected_lrs,
)
from replay_env import load_episodes
from env_config import SAFETY

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
EPISODES_CSV = PROCESSED / "pitch_episodes_daily.csv"


def main():
    t_start = time.time()
    episodes = load_episodes(EPISODES_CSV)
    turbines = sorted({e.turbine_id for e in episodes})
    lrs = selected_lrs()

    ep_rows = []
    fold_rows = []
    for variant, model_dir in [
        ("original_constrained", ORIGINAL_MODELS),
        ("gamma0_constrained", GAMMA0_DIR),
    ]:
        for fold in turbines:
            held = [e for e in episodes if e.turbine_id == fold]
            for seed in [0, 1, 2]:
                agent = load_agent(model_dir / f"dqn_fold{fold}_seed{seed}.pt")
                for ep in held:
                    traj, cum, reason = dqn_rollout(ep, agent, True)
                    m = dqn_episode_metrics(ep, traj, cum, reason)
                    m["variant"] = variant
                    m["seed"] = seed
                    ep_rows.append(m)
                rows = [r for r in ep_rows if r["variant"] == variant
                        and r["seed"] == seed and r["turbine_id"] == fold]
                fold_rows.append(fold_summary_row(fold, variant, seed, rows))

    ep_all = pd.DataFrame(ep_rows)
    fold_sum = pd.DataFrame(fold_rows)
    seed_results = per_seed_aggregate(fold_sum)

    seed_extra = []
    for variant in ["original_constrained", "gamma0_constrained"]:
        for seed in [0, 1, 2]:
            sub = ep_all[(ep_all.variant == variant) & (ep_all.seed == seed)]
            anom = sub[sub.event_type == "anomaly"]
            norm = sub[sub.event_type == "normal"]
            fs = fold_sum[(fold_sum.variant == variant) & (fold_sum.seed == seed)]
            seed_extra.append({
                "variant": variant, "seed": seed,
                "risk_exposure": float(sub["risk_exposure"].sum()),
                "max_q": float(sub["max_q"].max()),
                "lead_pooled": float(anom["lead_days"].dropna().mean())
                if anom["lead_days"].notna().any() else None,
                "lead_turbine": float(fs["mean_lead_days"].dropna().mean())
                if fs["mean_lead_days"].notna().any() else None,
                "false_rate": float(norm["false_intervention"].mean()),
                "n_intervened": int(anom["intervened"].sum()),
            })
    seed_results = seed_results.merge(pd.DataFrame(seed_extra),
                                      on=["variant", "seed"], how="left")

    all_methods = dqn_all_methods_rows(ep_all, fold_sum)
    all_methods["variant"] = all_methods["method"].str.replace(
        "dqn_", "", regex=False)
    all_extra = []
    for variant in ["original_constrained", "gamma0_constrained"]:
        sg = seed_results[seed_results.variant == variant]
        all_extra.append({
            "variant": variant,
            "false_rate": float(sg["false_rate"].mean()),
            "lead_pooled": float(sg["lead_pooled"].mean()),
            "lead_turbine": float(sg["lead_turbine"].mean()),
            "risk_exposure": float(sg["risk_exposure"].mean()),
            "max_q": float(sg["max_q"].max()),
            "n_intervened": float(sg["n_intervened"].mean()),
        })
    all_methods = all_methods.merge(pd.DataFrame(all_extra),
                                    on="variant", how="left")

    turbine_rows = []
    for asset in turbines:
        anom_n = len([e for e in episodes if e.turbine_id == asset
                      and e.event_type == "anomaly"])
        norm_n = len([e for e in episodes if e.turbine_id == asset
                      and e.event_type == "normal"])
        row = {"turbine_id": asset, "anomaly_episodes": anom_n,
               "normal_episodes": norm_n}
        for variant, tag in [("original_constrained", "original"),
                             ("gamma0_constrained", "gamma0")]:
            ms, fs = [], []
            for seed in [0, 1, 2]:
                s = ep_all[(ep_all.variant == variant) & (ep_all.seed == seed)
                           & (ep_all.turbine_id == asset)]
                ms.append(int(s["missed_anomaly"].sum()))
                fs.append(int(s["false_intervention"].sum()))
            row[f"{tag}_missed_mean"] = float(np.mean(ms))
            row[f"{tag}_missed_seeds"] = str(tuple(ms))
            row[f"{tag}_false_mean"] = float(np.mean(fs))
            row[f"{tag}_false_seeds"] = str(tuple(fs))
        turbine_rows.append(row)
    turbine_counts = pd.DataFrame(turbine_rows)

    change_rows = []
    for ep in episodes:
        for seed in [0, 1, 2]:
            o = ep_all[(ep_all.variant == "original_constrained")
                       & (ep_all.seed == seed)
                       & (ep_all.episode_id == ep.episode_id)].iloc[0]
            g = ep_all[(ep_all.variant == "gamma0_constrained")
                       & (ep_all.seed == seed)
                       & (ep_all.episode_id == ep.episode_id)].iloc[0]
            same_lead = ((pd.isna(o.lead_days) and pd.isna(g.lead_days))
                         or (not pd.isna(o.lead_days) and not pd.isna(g.lead_days)
                             and o.lead_days == g.lead_days))
            change_rows.append({
                "episode_id": ep.episode_id, "event_id": ep.event_id,
                "turbine_id": ep.turbine_id, "event_type": ep.event_type,
                "seed": seed,
                "orig_reason": o.terminal_reason, "g0_reason": g.terminal_reason,
                "orig_missed": int(o.missed_anomaly),
                "g0_missed": int(g.missed_anomaly),
                "orig_false": int(o.false_intervention),
                "g0_false": int(g.false_intervention),
                "orig_lead": o.lead_days, "g0_lead": g.lead_days,
                "orig_cum": float(o.cumulative_reward),
                "g0_cum": float(g.cumulative_reward),
                "orig_escalations": int(o.escalations),
                "g0_escalations": int(g.escalations),
                "outcome_changed": int(o.terminal_reason != g.terminal_reason)
                or int(o.missed_anomaly != g.missed_anomaly)
                or int(o.false_intervention != g.false_intervention),
                "only_timing_changed": int(
                    o.terminal_reason == g.terminal_reason
                    and o.missed_anomaly == g.missed_anomaly
                    and o.false_intervention == g.false_intervention
                    and not same_lead),
            })
    episode_changes = pd.DataFrame(change_rows)

    div_rows = []
    for ep in episodes:
        for seed in [0, 1, 2]:
            a0 = load_agent(ORIGINAL_MODELS / f"dqn_fold{ep.turbine_id}_seed{seed}.pt")
            a1 = load_agent(GAMMA0_DIR / f"dqn_fold{ep.turbine_id}_seed{seed}.pt")
            row = divergence_rows(ep, a0, a1)
            row["seed"] = seed
            div_rows.append(row)
    divergence = pd.DataFrame(div_rows)

    n20 = next(e for e in episodes if e.episode_id == "N20")
    n20_orig, _, _ = n20_detail(
        n20, load_agent(ORIGINAL_MODELS / "dqn_fold53_seed0.pt"))
    n20_g0, _, _ = n20_detail(
        n20, load_agent(GAMMA0_DIR / "dqn_fold53_seed0.pt"))
    n20_orig.insert(0, "configuration", "original")
    n20_g0.insert(0, "configuration", "gamma0")
    n20_diag = pd.concat([n20_orig, n20_g0], ignore_index=True)

    same_ckpt = []
    for ep in [e for e in episodes if e.turbine_id == 53]:
        agent = load_agent(GAMMA0_DIR / "dqn_fold53_seed0.pt")
        traj, _, _ = dqn_rollout(ep, agent, True)
        eflag = 0
        for _, r in traj.iterrows():
            if eflag == 1 and r["action"] == 0:
                same_ckpt.append({"episode_id": ep.episode_id,
                                  "event_type": ep.event_type,
                                  "date": r["date"], "h": r["h"],
                                  "dh": r["dh"], "p": r["p"],
                                  "q": r["q"], "action": r["action"]})
            if r["action"] == 1:
                eflag = 1
    same_ckpt = pd.DataFrame(same_ckpt)

    manifest = pd.read_csv(MANIFEST) if MANIFEST.exists() else pd.DataFrame()

    orig_c = all_methods[all_methods.variant == "original_constrained"].iloc[0]
    checks = pd.DataFrame([
        {"check": "21 gamma0 checkpoints",
         "expected": "21", "passed": len(list(GAMMA0_DIR.glob("*.pt"))) == 21},
        {"check": "all 21 folds/seeds evaluated",
         "expected": "126 episode rows", "passed": len(ep_all) == 126},
        {"check": "gamma0 critical continues zero",
         "expected": "0", "passed": int(
             ep_all[ep_all.variant == "gamma0_constrained"]
             ["critical_continues"].sum()) == 0},
        {"check": "original C mean reward reproduces -0.29116",
         "expected": "-0.29116",
         "passed": abs(float(orig_c["mean_cum"]) + 0.29116) < 1e-4},
        {"check": "manifest has 21 runs",
         "expected": "21", "passed": len(manifest) == 21},
    ])

    runtime = time.time() - t_start
    with pd.ExcelWriter(EVAL_XLSX, engine="openpyxl") as xw:
        all_methods.to_excel(xw, sheet_name="All_Methods", index=False)
        seed_results.to_excel(xw, sheet_name="Seed_Results", index=False)
        fold_sum.to_excel(xw, sheet_name="LOTO_Summary", index=False)
        ep_all.to_excel(xw, sheet_name="Episode_Results", index=False)
        turbine_counts.to_excel(xw, sheet_name="Turbine_Counts", index=False)
        episode_changes.to_excel(xw, sheet_name="Episode_Changes", index=False)
        divergence.to_excel(xw, sheet_name="Decision_Divergence", index=False)
        n20_diag.to_excel(xw, sheet_name="N20_Diagnostics", index=False)
        same_ckpt.to_excel(xw, sheet_name="Same_Ckpt_Continue", index=False)
        checks.to_excel(xw, sheet_name="Checks", index=False)
        manifest.to_excel(xw, sheet_name="Run_Manifest", index=False)
        pd.DataFrame([{"evaluation_runtime_s": round(runtime, 2)}]).to_excel(
            xw, sheet_name="Evaluation_Runtime", index=False)

    print(all_methods.to_string(index=False), flush=True)
    print(checks.to_string(index=False), flush=True)
    print(f"evaluation runtime {runtime:.1f}s", flush=True)
    print(f"wrote {EVAL_XLSX}", flush=True)


if __name__ == "__main__":
    main()
