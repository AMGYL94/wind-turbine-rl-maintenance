"""Train and evaluate constrained DQN with gamma = 0.

Separate driver for the zero-discount DQN-C experiment.  It:
- loads the seven fold-specific constrained learning rates already selected;
- trains 7 folds x 3 seeds with gamma=0, keeping every other setting fixed;
- evaluates the zero-discount checkpoints and the original checkpoints on the
  same held-out episodes and seeds;
- writes a comparison workbook, run manifest, and N20 diagnostics.

It does not modify existing checkpoints, workbooks, or configurations.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dqn_agent import DQNAgent, _masked_argmax
from env_config import DQN, REWARD, SAFETY
from replay_env import load_episodes
from train_dqn import (
    dqn_all_methods_rows,
    dqn_episode_metrics,
    dqn_rollout,
    fold_summary_row,
    per_seed_aggregate,
    train_agent,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "results" / "workbooks"
MODELS = PROJECT_ROOT / "results" / "models"
ORIGINAL_MODELS = MODELS / "default_dqn" / "constrained"
GAMMA0_DIR = MODELS / "zero_discount_dqn_c" / "constrained"
DEFAULT_XLSX = OUT_DIR / "default_dqn_evaluation.xlsx"
EVAL_XLSX = OUT_DIR / "zero_discount_dqn_c_evaluation.xlsx"
MANIFEST = PROJECT_ROOT / "results" / "manifests" / "zero_discount_dqn_c_run_manifest.csv"
GAMMA0 = 0.0
EPISODES_CSV = PROCESSED / "pitch_episodes_daily.csv"


def selected_lrs() -> dict[int, float]:
    hp = pd.read_excel(DEFAULT_XLSX, sheet_name="Hyperparameters")
    sel = hp[(hp["variant"] == "constrained") & (hp["selected"] == 1)]
    return {int(r.fold_turbine): float(r.lr) for _, r in sel.iterrows()}


def load_agent(path: Path) -> DQNAgent:
    agent = DQNAgent.load(path)
    agent.eval_mode()
    return agent


def save_agent(agent: DQNAgent, path: Path, seed: int, lr: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "seed": seed,
            "state_dict": agent.q.state_dict(),
            "config": {**DQN, "gamma": GAMMA0, "lr": lr},
        },
        path,
    )


def rollout_metrics(ep, agent: DQNAgent):
    traj, cum, reason = dqn_rollout(ep, agent, True)
    m = dqn_episode_metrics(ep, traj, cum, reason)
    return m, traj


def divergence_rows(ep, a_orig: DQNAgent, a_g0: DQNAgent):
    """First action difference under the same shared history."""
    t = 0
    escalated = 0
    while True:
        d = ep.days[t]
        q = min(
            1.0,
            max(
                0.0,
                0.5 * min(d.h, 10.0) / 10.0
                + 0.35 * min(d.p, 3.0) / 3.0
                + 0.15 * max(0.0, d.dh) / 10.0,
            ),
        )
        mask = np.ones(3, dtype=np.int8)
        if escalated == 1:
            mask[1] = 0
        if q > SAFETY["tau_critical"]:
            mask[0] = 0
        obs = np.array([d.h, d.dh, d.p, float(escalated), d.a], dtype=np.float32)
        with torch.no_grad():
            q0 = a_orig.q(torch.as_tensor(obs)).cpu().numpy()
            q1 = a_g0.q(torch.as_tensor(obs)).cpu().numpy()
        act0 = _masked_argmax(q0, mask)
        act1 = _masked_argmax(q1, mask)
        if act0 != act1:
            return {
                "episode_id": ep.episode_id,
                "event_id": ep.event_id,
                "turbine_id": ep.turbine_id,
                "event_type": ep.event_type,
                "day_index": t,
                "date": d.date.isoformat(),
                "h": d.h,
                "dh": d.dh,
                "p": d.p,
                "a": d.a,
                "e": escalated,
                "q": q,
                "mask": str(mask.tolist()),
                "Q_orig_continue": float(q0[0]),
                "Q_orig_escalate": float(q0[1]),
                "Q_orig_intervene": float(q0[2]),
                "Q_g0_continue": float(q1[0]),
                "Q_g0_escalate": float(q1[1]),
                "Q_g0_intervene": float(q1[2]),
                "action_orig": int(act0),
                "action_g0": int(act1),
                "diverged": True,
            }
        if act0 == 2:
            return {"episode_id": ep.episode_id, "event_id": ep.event_id,
                    "turbine_id": ep.turbine_id, "event_type": ep.event_type,
                    "diverged": False}
        if act0 == 1:
            escalated = 1
        if t == len(ep.days) - 1:
            return {"episode_id": ep.episode_id, "event_id": ep.event_id,
                    "turbine_id": ep.turbine_id, "event_type": ep.event_type,
                    "diverged": False}
        t += 1


def n20_detail(ep, agent: DQNAgent):
    traj, cum, reason = dqn_rollout(ep, agent, True)
    rows = []
    t = 0
    escalated = 0
    while True:
        d = ep.days[t]
        q = min(
            1.0,
            max(
                0.0,
                0.5 * min(d.h, 10.0) / 10.0
                + 0.35 * min(d.p, 3.0) / 3.0
                + 0.15 * max(0.0, d.dh) / 10.0,
            ),
        )
        mask = np.ones(3, dtype=np.int8)
        if escalated == 1:
            mask[1] = 0
        if q > SAFETY["tau_critical"]:
            mask[0] = 0
        obs = np.array([d.h, d.dh, d.p, float(escalated), d.a], dtype=np.float32)
        with torch.no_grad():
            qv = agent.q(torch.as_tensor(obs)).cpu().numpy()
        act = _masked_argmax(qv, mask)
        rows.append({
            "day_index": t, "date": d.date.isoformat(), "h": d.h, "dh": d.dh,
            "p": d.p, "a": d.a, "e": escalated, "q": q,
            "mask": str(mask.tolist()),
            "Q_continue": float(qv[0]), "Q_escalate": float(qv[1]),
            "Q_intervene": float(qv[2]), "action": int(act),
        })
        if act == 2:
            break
        if act == 1:
            escalated = 1
        if t == len(ep.days) - 1:
            break
        t += 1
    return pd.DataFrame(rows), cum, reason


def main():
    t_start = time.time()
    episodes = load_episodes(EPISODES_CSV)
    turbines = sorted({e.turbine_id for e in episodes})
    lrs = selected_lrs()
    GAMMA0_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    manifest = []
    train_summaries = []
    ep_rows = []
    fold_rows = []

    print("=== gamma=0 constrained training ===", flush=True)
    for fold in turbines:
        train = [e for e in episodes if e.turbine_id != fold]
        held = [e for e in episodes if e.turbine_id == fold]
        for seed in [0, 1, 2]:
            t0 = time.time()
            agent, summary, diag = train_agent(
                train, True, seed, epochs=DQN["train_epochs"],
                cfg={"lr": lrs[fold], "gamma": GAMMA0},
                diag=True, progress=True,
            )
            runtime = time.time() - t0
            ckpt = GAMMA0_DIR / f"dqn_fold{fold}_seed{seed}.pt"
            save_agent(agent, ckpt, seed, lrs[fold])
            summary = dict(summary)
            summary["fold_turbine"] = fold
            summary["variant"] = "gamma0_constrained"
            summary["runtime_s"] = runtime
            summary["checkpoint"] = str(ckpt)
            train_summaries.append(summary)
            manifest.append({
                "fold_turbine": fold, "seed": seed, "lr": lrs[fold],
                "gamma": GAMMA0, "epochs": DQN["train_epochs"],
                "runtime_s": round(runtime, 2),
                "checkpoint": ckpt.relative_to(PROJECT_ROOT).as_posix(),
                "mean_loss": summary.get("mean_loss"),
                "mean_return": summary.get("mean_return"),
                "std_return": summary.get("std_return"),
                "action_collapse": summary.get("action_collapse"),
                "any_nonfinite": summary.get("any_nonfinite"),
                "grad_steps": summary.get("grad_steps"),
            })
            for ep in held:
                m, _ = rollout_metrics(ep, agent)
                m["variant"] = "gamma0_constrained"
                m["seed"] = seed
                ep_rows.append(m)
            rows = [r for r in ep_rows if r["variant"] == "gamma0_constrained"
                    and r["seed"] == seed and r["turbine_id"] == fold]
            fold_rows.append(fold_summary_row(fold, "gamma0_constrained", seed, rows))
            print(f"  fold {fold} seed {seed}: {runtime:.1f}s "
                  f"mean_cum={fold_rows[-1]['mean_cumulative_reward']}", flush=True)

    print("\n=== original constrained evaluation ===", flush=True)
    for fold in turbines:
        held = [e for e in episodes if e.turbine_id == fold]
        for seed in [0, 1, 2]:
            agent = load_agent(ORIGINAL_MODELS / f"dqn_fold{fold}_seed{seed}.pt")
            for ep in held:
                m, _ = rollout_metrics(ep, agent)
                m["variant"] = "original_constrained"
                m["seed"] = seed
                ep_rows.append(m)
            rows = [r for r in ep_rows if r["variant"] == "original_constrained"
                    and r["seed"] == seed and r["turbine_id"] == fold]
            fold_rows.append(fold_summary_row(fold, "original_constrained", seed, rows))

    ep_all = pd.DataFrame(ep_rows)
    fold_sum = pd.DataFrame(fold_rows)
    seed_results = per_seed_aggregate(fold_sum)
    all_methods = dqn_all_methods_rows(ep_all, fold_sum)
    all_methods["variant"] = all_methods["method"].str.replace(
        "dqn_", "", regex=False)

    # Add false-intervention rate and turbine-level lead mean.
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
    seed_extra = pd.DataFrame(seed_extra)
    seed_results = seed_results.merge(seed_extra, on=["variant", "seed"], how="left")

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
    all_methods = all_methods.merge(pd.DataFrame(all_extra), on="variant", how="left")

    # Turbine counts: mean over seeds for each variant.
    turbine_rows = []
    for asset in turbines:
        anom_n = len([e for e in episodes if e.turbine_id == asset and e.event_type == "anomaly"])
        norm_n = len([e for e in episodes if e.turbine_id == asset and e.event_type == "normal"])
        row = {"turbine_id": asset, "anomaly_episodes": anom_n, "normal_episodes": norm_n}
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

    # Episode changes, seed by seed.
    change_rows = []
    for ep in episodes:
        for seed in [0, 1, 2]:
            o = ep_all[(ep_all.variant == "original_constrained") & (ep_all.seed == seed)
                       & (ep_all.episode_id == ep.episode_id)].iloc[0]
            g = ep_all[(ep_all.variant == "gamma0_constrained") & (ep_all.seed == seed)
                       & (ep_all.episode_id == ep.episode_id)].iloc[0]
            change_rows.append({
                "episode_id": ep.episode_id, "event_id": ep.event_id,
                "turbine_id": ep.turbine_id, "event_type": ep.event_type, "seed": seed,
                "orig_reason": o.terminal_reason, "g0_reason": g.terminal_reason,
                "orig_missed": int(o.missed_anomaly), "g0_missed": int(g.missed_anomaly),
                "orig_false": int(o.false_intervention), "g0_false": int(g.false_intervention),
                "orig_lead": o.lead_days, "g0_lead": g.lead_days,
                "orig_cum": float(o.cumulative_reward), "g0_cum": float(g.cumulative_reward),
                "orig_escalations": int(o.escalations), "g0_escalations": int(g.escalations),
                "outcome_changed": int(o.terminal_reason != g.terminal_reason)
                or int(o.missed_anomaly != g.missed_anomaly)
                or int(o.false_intervention != g.false_intervention),
                "only_timing_changed": int(o.terminal_reason == g.terminal_reason
                                           and o.missed_anomaly == g.missed_anomaly
                                           and o.false_intervention == g.false_intervention
                                           and o.lead_days != g.lead_days),
            })
    episode_changes = pd.DataFrame(change_rows)

    # First divergence under shared history.
    div_rows = []
    for ep in episodes:
        for seed in [0, 1, 2]:
            a0 = load_agent(ORIGINAL_MODELS / f"dqn_fold{ep.turbine_id}_seed{seed}.pt")
            a1 = load_agent(GAMMA0_DIR / f"dqn_fold{ep.turbine_id}_seed{seed}.pt")
            div_rows.append(divergence_rows(ep, a0, a1))
    divergence = pd.DataFrame(div_rows)

    # N20 diagnostics: original and gamma0.
    n20 = next(e for e in episodes if e.episode_id == "N20")
    n20_orig, n20_orig_cum, n20_orig_reason = n20_detail(
        n20, load_agent(ORIGINAL_MODELS / "dqn_fold53_seed0.pt"))
    n20_g0, n20_g0_cum, n20_g0_reason = n20_detail(
        n20, load_agent(GAMMA0_DIR / "dqn_fold53_seed0.pt"))
    n20_orig.insert(0, "configuration", "original")
    n20_g0.insert(0, "configuration", "gamma0")
    n20_diag = pd.concat([n20_orig, n20_g0], ignore_index=True)

    # Same-checkpoint post-escalation continue search under fold 53 seed 0.
    same_ckpt = []
    for ep in [e for e in episodes if e.turbine_id == 53]:
        agent = load_agent(GAMMA0_DIR / "dqn_fold53_seed0.pt")
        traj, cum, reason = dqn_rollout(ep, agent, True)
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

    # Verification.
    checks = []
    checks.append(("gamma0 only changed parameter", "all runs gamma=0 and original lrs",
                   bool((pd.DataFrame(manifest)["gamma"] == 0.0).all())))
    checks.append(("21 training runs completed", "21", len(manifest) == 21))
    checks.append(("21 gamma0 checkpoints", "21", len(list(GAMMA0_DIR.glob("*.pt"))) == 21))
    checks.append(("all held-out episode evaluations", "126 episode rows",
                   len(ep_all) == 126))
    checks.append(("constrained critical continues zero", "0",
                   int(ep_all[ep_all.variant == "gamma0_constrained"]["critical_continues"].sum()) == 0))
    checks.append(("no non-finite training", "True",
                   not any(bool(x) for x in pd.DataFrame(manifest)["any_nonfinite"])))
    checks.append(("original C mean reward reproduces -0.29116", "-0.29116",
                   abs(float(all_methods.loc[all_methods.variant == "original_constrained", "mean_cum"].iloc[0]) + 0.29116) < 1e-4))
    checks = pd.DataFrame(checks, columns=["check", "expected", "passed"])

    runtime_total = time.time() - t_start
    readme = pd.DataFrame([
        {"item": "purpose", "value": "zero-discount DQN-C sensitivity experiment"},
        {"item": "gamma", "value": 0.0},
        {"item": "runs", "value": 21},
        {"item": "folds", "value": str(turbines)},
        {"item": "seeds", "value": "[0, 1, 2]"},
        {"item": "training_epochs", "value": DQN["train_epochs"]},
        {"item": "total_runtime_s", "value": round(runtime_total, 1)},
        {"item": "total_runtime_min", "value": round(runtime_total / 60, 1)},
    ])

    with pd.ExcelWriter(EVAL_XLSX, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        all_methods.to_excel(xw, sheet_name="All_Methods", index=False)
        seed_results.to_excel(xw, sheet_name="Seed_Results", index=False)
        fold_sum.to_excel(xw, sheet_name="LOTO_Summary", index=False)
        ep_all.to_excel(xw, sheet_name="Episode_Results", index=False)
        turbine_counts.to_excel(xw, sheet_name="Turbine_Counts", index=False)
        episode_changes.to_excel(xw, sheet_name="Episode_Changes", index=False)
        divergence.to_excel(xw, sheet_name="Decision_Divergence", index=False)
        n20_diag.to_excel(xw, sheet_name="N20_Diagnostics", index=False)
        pd.DataFrame(same_ckpt).to_excel(xw, sheet_name="Same_Ckpt_Continue", index=False)
        checks.to_excel(xw, sheet_name="Checks", index=False)
        pd.DataFrame(manifest).to_excel(xw, sheet_name="Run_Manifest", index=False)
        pd.DataFrame(train_summaries).to_excel(xw, sheet_name="Training_Summary", index=False)

    pd.DataFrame(manifest).to_csv(MANIFEST, index=False)
    print("\n=== all methods ===", flush=True)
    print(all_methods.to_string(index=False), flush=True)
    print("\n=== checks ===", flush=True)
    print(checks.to_string(index=False), flush=True)
    print(f"\nwrote {EVAL_XLSX}", flush=True)
    print(f"wrote {MANIFEST}", flush=True)
    print(f"total runtime {runtime_total/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
