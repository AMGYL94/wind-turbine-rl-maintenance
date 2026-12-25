"""Reconstruct DQN-C inner-validation models and match persistence by FPR.

- Trains only the 42 selected-configuration inner-validation models:
  7 outer folds x 6 inner validation turbines, seed 0, 800 epochs.
- Verifies reconstructed inner-fold rewards against the stored Hyperparameters.
- Selects a persistence (tau_h, k) per outer fold by validation false-rate
  matching, with the specified tie-breaks.
- Applies the selected persistence configuration to the held-out turbine and
  compares with the existing original DQN-C held-out results.

Existing files are read-only. Checkpoints and comparison results are written
to dedicated paths.
"""

from __future__ import annotations

import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines import PersistencePolicy
from env_config import DQN
from evaluate_baselines import episode_metrics, rollout
from replay_env import load_episodes
from train_dqn import dqn_episode_metrics, dqn_rollout, train_agent

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "results" / "workbooks"
EVAL_XLSX = OUT_DIR / "default_dqn_evaluation.xlsx"
BASELINE_XLSX = OUT_DIR / "baseline_loto_evaluation.xlsx"
VALIDATION_DIR = PROJECT_ROOT / "results" / "models" / "inner_validation_dqn_c"
RESULT_XLSX = OUT_DIR / "validation_matched_persistence_evaluation.xlsx"
MANIFEST = PROJECT_ROOT / "results" / "manifests" / "inner_validation_dqn_c_run_manifest.csv"
EPISODES_CSV = PROCESSED / "pitch_episodes_daily.csv"
INNER_EPOCHS = 800
SEED = 0
TAU_GRID = [2, 3, 4, 5, 6, 7, 8]
K_GRID = [2, 3, 4, 5]
CANDIDATES = [(t, k) for t in TAU_GRID for k in K_GRID]


def selected_configs() -> dict[int, dict]:
    hp = pd.read_excel(EVAL_XLSX, sheet_name="Hyperparameters")
    sel = hp[(hp["variant"] == "constrained") & (hp["selected"] == 1)]
    out = {}
    for _, r in sel.iterrows():
        out[int(r.fold_turbine)] = {
            "lr": float(r.lr),
            "gamma": float(r.gamma),
            "inner_folds": list(ast.literal_eval(str(r.inner_folds))),
        }
    return out


def save_agent(agent, path: Path, lr: float, gamma: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "seed": SEED,
            "state_dict": agent.q.state_dict(),
            "config": {**DQN, "lr": lr, "gamma": gamma},
        },
        path,
    )


def cls_metrics(df: pd.DataFrame) -> dict:
    tp = int(((df.intervened == 1) & (df.event_type == "anomaly")).sum())
    fp = int(((df.intervened == 1) & (df.event_type == "normal")).sum())
    tn = int(((df.intervened == 0) & (df.event_type == "normal")).sum())
    fn = int(((df.intervened == 0) & (df.event_type == "anomaly")).sum())
    acc = (tp + tn) / 21
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else np.nan
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, accuracy=acc,
                precision=prec, recall=rec, F1=f1)


def main():
    t_start = time.time()
    episodes = load_episodes(EPISODES_CSV)
    turbines = sorted({e.turbine_id for e in episodes})
    configs = selected_configs()
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    validation_rows = []
    reward_check_rows = []
    manifest = []

    print("=== reconstructing 42 inner-validation models ===", flush=True)
    for test_t in turbines:
        non_test = [t for t in turbines if t != test_t]
        cfg = configs[test_t]
        stored = cfg["inner_folds"]
        assert len(non_test) == len(stored) == 6
        for idx, val_t in enumerate(non_test):
            train_eps = [e for e in episodes
                         if e.turbine_id in non_test and e.turbine_id != val_t]
            val_eps = [e for e in episodes if e.turbine_id == val_t]
            t0 = time.time()
            agent, summary, _ = train_agent(
                train_eps, True, SEED, epochs=INNER_EPOCHS,
                cfg={"lr": cfg["lr"], "gamma": cfg["gamma"]},
                diag=False, progress=False,
            )
            runtime = time.time() - t0
            ckpt = VALIDATION_DIR / f"outer{test_t}_val{val_t}.pt"
            save_agent(agent, ckpt, cfg["lr"], cfg["gamma"])
            cums = []
            for ep in val_eps:
                traj, cum, reason = dqn_rollout(ep, agent, True)
                m = dqn_episode_metrics(ep, traj, cum, reason)
                m.update({"outer_fold": test_t, "val_turbine": val_t,
                          "seed": SEED})
                validation_rows.append(m)
                cums.append(float(cum))
            rec = float(np.mean(cums))
            diff = rec - float(stored[idx])
            reward_check_rows.append({
                "outer_fold": test_t, "inner_fold": val_t,
                "stored_inner_reward": float(stored[idx]),
                "reconstructed_inner_reward": rec,
                "difference": diff,
                "abs_difference": abs(diff),
            })
            manifest.append({
                "outer_fold": test_t, "inner_fold": val_t,
                "lr": cfg["lr"], "gamma": cfg["gamma"],
                "epochs": INNER_EPOCHS, "seed": SEED,
                "runtime_s": round(runtime, 2),
                "checkpoint": ckpt.relative_to(PROJECT_ROOT).as_posix(),
            })
            print(f"  outer {test_t} inner {val_t}: {runtime:.1f}s "
                  f"reproduced={rec:.4f} stored={stored[idx]:.4f} "
                  f"diff={diff:+.4f}", flush=True)

    val_df = pd.DataFrame(validation_rows)
    reward_check = pd.DataFrame(reward_check_rows)
    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(MANIFEST, index=False)

    # DQN-C validation target FPR per outer fold.
    selected_rows = []
    for test_t in turbines:
        sub = val_df[(val_df.outer_fold == test_t) & (val_df.event_type == "normal")]
        target = float(sub["false_intervention"].mean())
        selected_rows.append({"outer_fold": test_t, "target_fpr": target})

    # Evaluate all persistence candidates on the same inner-validation episodes.
    pers_val_rows = []
    for test_t in turbines:
        non_test = [t for t in turbines if t != test_t]
        val_eps = [e for e in episodes if e.turbine_id in non_test]
        for tau, k in CANDIDATES:
            pol = PersistencePolicy(tau, k)
            rows = []
            per_turbine_rewards = []
            for vt in non_test:
                ep_rows = []
                for ep in [e for e in val_eps if e.turbine_id == vt]:
                    traj, cum, reason = rollout(ep, pol)
                    m = episode_metrics(ep, traj, cum, reason)
                    ep_rows.append(m)
                per_turbine_rewards.append(np.mean([m["cumulative_reward"] for m in ep_rows]))
                rows.extend(ep_rows)
            df = pd.DataFrame(rows)
            tp = int(((df.intervened == 1) & (df.event_type == "anomaly")).sum())
            fp = int(((df.intervened == 1) & (df.event_type == "normal")).sum())
            fn = int(((df.intervened == 0) & (df.event_type == "anomaly")).sum())
            tn = int(((df.intervened == 0) & (df.event_type == "normal")).sum())
            fpr = fp / (fp + tn) if fp + tn else np.nan
            recall = tp / (tp + fn) if tp + fn else np.nan
            reward = float(np.mean(per_turbine_rewards))
            pers_val_rows.append({
                "outer_fold": test_t, "tau_h": tau, "k": k,
                "validation_fpr": fpr, "validation_recall": recall,
                "validation_reward": reward,
                "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            })
    pers_val = pd.DataFrame(pers_val_rows)

    # Select matching persistence configuration per outer fold.
    selected_rows = []
    for test_t in turbines:
        target = float(val_df[(val_df.outer_fold == test_t)
                              & (val_df.event_type == "normal")]
                       ["false_intervention"].mean())
        sub = pers_val[pers_val.outer_fold == test_t].copy()
        sub["mismatch"] = (sub["validation_fpr"] - target).abs()
        sub = sub.sort_values(
            ["mismatch", "validation_recall", "validation_reward", "tau_h", "k"],
            ascending=[True, False, False, True, True],
        )
        best = sub.iloc[0]
        selected_rows.append({
            "outer_fold": test_t, "target_fpr": target,
            "tau_h": int(best.tau_h), "k": int(best.k),
            "achieved_validation_fpr": float(best.validation_fpr),
            "mismatch": float(best.mismatch),
            "validation_recall": float(best.validation_recall),
            "validation_reward": float(best.validation_reward),
            "validation_TP": int(best.TP), "validation_FP": int(best.FP),
            "validation_TN": int(best.TN), "validation_FN": int(best.FN),
        })
    selected = pd.DataFrame(selected_rows)

    # Apply selected persistence to held-out turbine (no adjustment).
    held_rows = []
    for _, row in selected.iterrows():
        test_t = int(row.outer_fold)
        pol = PersistencePolicy(int(row.tau_h), int(row.k))
        for ep in [e for e in episodes if e.turbine_id == test_t]:
            traj, cum, reason = rollout(ep, pol)
            m = episode_metrics(ep, traj, cum, reason)
            m.update({"outer_fold": test_t, "tau_h": int(row.tau_h),
                      "k": int(row.k), "risk_exposure": float(traj["q"].sum())})
            held_rows.append(m)
    held = pd.DataFrame(held_rows)

    # Existing original DQN-C held-out results.
    dqn = pd.read_excel(EVAL_XLSX, sheet_name="Episode_Results")
    dqn = dqn[dqn.variant == "constrained"].copy()

    # Classification metrics.
    pers_cls = cls_metrics(held)
    dqn_seed_cls = []
    for seed in [0, 1, 2]:
        dqn_seed_cls.append({"seed": seed, **cls_metrics(dqn[dqn.seed == seed])})
    dqn_cls = pd.DataFrame(dqn_seed_cls)
    dqn_cls_mean = dqn_cls.drop(columns="seed").mean()
    dqn_cls_std = dqn_cls.drop(columns="seed").std(ddof=1)

    # Aggregate metrics, turbine-level, and reward/lead aggregation.
    def aggregate_persistence(df):
        fold_c, fold_lead = [], []
        for t in turbines:
            s = df[df.turbine_id == t]
            fold_c.append(float(s.cumulative_reward.mean()))
            ls = s[(s.event_type == "anomaly") & s.lead_days.notna()].lead_days
            if len(ls):
                fold_lead.append(float(ls.mean()))
        return {
            "mean_cum": float(np.mean(fold_c)),
            "lead_turbine": float(np.mean(fold_lead)) if fold_lead else np.nan,
            "missed": int(df[df.event_type == "anomaly"].missed_anomaly.sum()),
            "false": int(df[df.event_type == "normal"].false_intervention.sum()),
            "escalations": int(df.escalations.sum()),
            "critical_continues": int(df.critical_continues.sum()),
            "risk_exposure": float(df.risk_exposure.sum()),
        }

    pers_agg = aggregate_persistence(held)
    pers_agg.update(pers_cls)

    dqn_agg_rows = []
    for seed in [0, 1, 2]:
        s = dqn[dqn.seed == seed]
        fold_c, fold_lead = [], []
        for t in turbines:
            g = s[s.turbine_id == t]
            fold_c.append(float(g.cumulative_reward.mean()))
            ls = g[(g.event_type == "anomaly") & g.lead_days.notna()].lead_days
            if len(ls):
                fold_lead.append(float(ls.mean()))
        m = cls_metrics(s)
        dqn_agg_rows.append({
            "seed": seed, "mean_cum": float(np.mean(fold_c)),
            "lead_turbine": float(np.mean(fold_lead)) if fold_lead else np.nan,
            "missed": int(s[s.event_type == "anomaly"].missed_anomaly.sum()),
            "false": int(s[s.event_type == "normal"].false_intervention.sum()),
            "escalations": int(s.escalations.sum()),
            "critical_continues": int(s.critical_continues.sum()),
            "risk_exposure": float(s.risk_exposure.sum()),
            **m,
        })
    dqn_agg = pd.DataFrame(dqn_agg_rows)

    # Turbine-level counts.
    turbine_rows = []
    for t in turbines:
        row = {"turbine_id": t,
               "anomaly_episodes": int(len([e for e in episodes if e.turbine_id == t and e.event_type == "anomaly"])),
               "normal_episodes": int(len([e for e in episodes if e.turbine_id == t and e.event_type == "normal"])),
               "persistence_missed": int(held[(held.turbine_id == t) & (held.event_type == "anomaly")].missed_anomaly.sum()),
               "persistence_false": int(held[(held.turbine_id == t) & (held.event_type == "normal")].false_intervention.sum())}
        for seed in [0, 1, 2]:
            s = dqn[(dqn.turbine_id == t) & (dqn.seed == seed)]
            row[f"dqn_seed{seed}_missed"] = int(s[s.event_type == "anomaly"].missed_anomaly.sum())
            row[f"dqn_seed{seed}_false"] = int(s[s.event_type == "normal"].false_intervention.sum())
        row["dqn_missed_mean"] = float(np.mean([row[f"dqn_seed{s}_missed"] for s in [0, 1, 2]]))
        row["dqn_false_mean"] = float(np.mean([row[f"dqn_seed{s}_false"] for s in [0, 1, 2]]))
        turbine_rows.append(row)
    turbine_df = pd.DataFrame(turbine_rows)

    # Aggregate comparison table.
    metric_cols = ["mean_cum", "lead_turbine", "missed", "false", "escalations",
                   "critical_continues", "risk_exposure", "TP", "FP", "TN", "FN",
                   "accuracy", "precision", "recall", "F1"]
    pers_row = {"method": "persistence_matched",
                **{c: pers_agg[c] for c in metric_cols}}
    dqn_mean = {c: float(dqn_agg[c].mean()) for c in metric_cols}
    dqn_std = {f"{c}_std": float(dqn_agg[c].std(ddof=1)) for c in metric_cols}
    agg = pd.DataFrame([pers_row, {"method": "dqn_c_original_mean",
                                   **dqn_mean, **dqn_std}])

    checks = pd.DataFrame([
        {"check": "42 inner-validation checkpoints",
         "value": len(list(VALIDATION_DIR.glob("*.pt")))},
        {"check": "42 reconstructed reward checks", "value": len(reward_check)},
        {"check": "max abs validation reward discrepancy",
         "value": float(reward_check.abs_difference.max())},
        {"check": "validations with |diff| <= 0.001",
         "value": int((reward_check.abs_difference <= 0.001).sum())},
        {"check": "selected persistence rows", "value": len(selected)},
        {"check": "held-out episodes evaluated", "value": len(held)},
    ])

    runtime = time.time() - t_start
    with pd.ExcelWriter(RESULT_XLSX, engine="openpyxl") as xw:
        selected.to_excel(xw, sheet_name="Selected_Params", index=False)
        reward_check.to_excel(xw, sheet_name="Validation_Rewards", index=False)
        val_df.to_excel(xw, sheet_name="Validation_Predictions", index=False)
        pers_val.to_excel(xw, sheet_name="Persistence_Validation", index=False)
        held.to_excel(xw, sheet_name="HeldOut_Persistence", index=False)
        dqn_agg.to_excel(xw, sheet_name="DQNC_HeldOut_Seeds", index=False)
        turbine_df.to_excel(xw, sheet_name="Turbine_Counts", index=False)
        agg.to_excel(xw, sheet_name="Aggregate", index=False)
        checks.to_excel(xw, sheet_name="Checks", index=False)
        manifest_df.to_excel(xw, sheet_name="Run_Manifest", index=False)
        pd.DataFrame([{"runtime_s": runtime}]).to_excel(
            xw, sheet_name="Runtime", index=False)

    print("\n=== selected persistence ===", flush=True)
    print(selected.to_string(index=False), flush=True)
    print("\n=== aggregate ===", flush=True)
    print(agg.to_string(index=False), flush=True)
    print("\n=== checks ===", flush=True)
    print(checks.to_string(index=False), flush=True)
    print(f"total runtime {runtime/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
