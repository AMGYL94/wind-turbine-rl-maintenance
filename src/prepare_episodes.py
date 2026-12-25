"""Episode preparation and deterministic environment validation.

Re-runs the fixed health pipeline (parameters in ``env_config``) over the
30-day episode windows (+10-day causal warm-up) for the 21 Farm C cohort event
files, builds replay episodes, then runs:
  1. deterministic synthetic reward/safety checks (cases A-I),
  2. scripted replay checks on selected real episodes,
  3. a full-cohort environment audit.

Outputs:
  data/processed/pitch_episodes_daily.csv   (one compact episode dataset)
  results/workbooks/environment_validation.xlsx (validation workbook)
"""

from __future__ import annotations

import csv
import os
import time
from datetime import date as Date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from env_config import HEALTH, EPISODE, REWARD, SAFETY
from replay_env import (DayRecord, Episode, WindMaintenanceEnv,
                        ACT_CONTINUE, ACT_ESCALATE, ACT_INTERVENE)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = Path(os.environ.get(
    "CARE_TO_COMPARE_ROOT",
    PROJECT_ROOT / "data" / "raw" / "CARE_To_Compare",
))
BASE = RAW_ROOT / "Wind Farm C"
DATA_DIR = BASE / "datasets"
PROCESSED = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "results" / "workbooks"

CTX = ["wind_speed_236_avg", "power_2_avg", "sensor_144_avg", "sensor_7_avg"]
FAM = {"dc": ["sensor_36_avg", "sensor_37_avg", "sensor_38_avg"],
       "temp": ["sensor_62_avg", "sensor_63_avg", "sensor_64_avg"]}
CONDV = list(np.unique(sum(FAM.values(), [])))
CHG = ["sensor_9_avg", "sensor_10_avg", "sensor_11_avg"]
META = ["time_stamp", "asset_id", "train_test", "status_type_id"]
COLS = META + CTX + CONDV + CHG
METRICS = ([f"chgf_rel{k+1}" for k in range(3)] + [f"chg_rel{k+1}" for k in range(3)]
           + [f"{f}_rel{k+1}" for f in ["dc", "temp"] for k in range(3)])

ANOM = [4, 15, 30, 31, 66, 70, 76, 91]
NORM = [50, 46, 65, 48, 58, 37, 80, 1, 20, 60, 32, 56, 94]
H = EPISODE["horizon_days"]        # 30
W = EPISODE["warmup_days"]         # 10


# ---------------------------------------------------------------------------
# 1. Fixed health pipeline (evaluated over
#    [endpoint - (H+W-1), endpoint])
# ---------------------------------------------------------------------------
def load(eid: int) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{eid}.csv", sep=";", usecols=COLS)
    df["dt"] = pd.to_datetime(df["time_stamp"])
    df["date"] = df["dt"].dt.date
    return df


def daily_frame(df, d0, d1, MOD):
    op = df[(df["date"] >= d0) & (df["date"] <= d1) & (df["status_type_id"] == 0)]
    if len(op) == 0:
        return None
    g = op.groupby("date")
    out = pd.DataFrame(index=sorted(set(op["date"])))
    for v in CONDV:
        out[v] = g[v].mean()
    for c in CTX:
        out[c] = g[c].mean()
    for k, c in enumerate(CHG):
        out[f"chg_mean_{k+1}"] = g[c].mean()
        out[f"chg_frac_{k+1}"] = g[c].apply(lambda s: (s > HEALTH["charge_amp"]).mean())
    out["n"] = g.size()
    for v in CONDV:
        out[f"res_{v}"] = out[v] - MOD[v].predict(out[CTX].values)
    return out


def add_scores(d):
    for k in range(3):
        d[f"chg_ewma{k+1}"] = d[f"chg_mean_{k+1}"].ewm(alpha=HEALTH["ewma_alpha"], adjust=False).mean()
        d[f"chgf_ewma{k+1}"] = d[f"chg_frac_{k+1}"].ewm(alpha=HEALTH["ewma_alpha"], adjust=False).mean()
    for f in FAM:
        for k in range(3):
            d[f"{f}_ewma{k+1}"] = d[f"res_{FAM[f][k]}"].ewm(alpha=HEALTH["ewma_alpha"], adjust=False).mean()
    for f in FAM:
        for k in range(3):
            oth = pd.concat([d[f"{f}_ewma{j+1}"] for j in range(3) if j != k], axis=1).median(axis=1)
            d[f"{f}_rel{k+1}"] = d[f"{f}_ewma{k+1}"] - oth
    for k in range(3):
        oth = pd.concat([d[f"chg_ewma{j+1}"] for j in range(3) if j != k], axis=1).median(axis=1)
        d[f"chg_rel{k+1}"] = d[f"chg_ewma{k+1}"] - oth
        oth = pd.concat([d[f"chgf_ewma{j+1}"] for j in range(3) if j != k], axis=1).median(axis=1)
        d[f"chgf_rel{k+1}"] = d[f"chgf_ewma{k+1}"] - oth
    return d


def fit_and_calibrate(df):
    tr = df[(df["train_test"] == "train") & (df["status_type_id"] == 0)].reset_index(drop=True)
    Xtr = tr[CTX].values
    MOD = {}
    for v in CONDV:
        MOD[v] = LinearRegression().fit(Xtr, tr[v].values)
    cal = add_scores(daily_frame(df, tr["date"].min(), tr["date"].max(), MOD))
    SCALE, THR = {}, {}
    for col in METRICS:
        s = cal[col]
        med, mad = s.median(), 1.4826 * np.median(np.abs(s - s.median()))
        mad = mad if mad > 1e-9 else 1e-9
        SCALE[col] = (float(med), float(mad))
        THR[col] = float(((s - med) / mad).abs().quantile(HEALTH["threshold_quantile"]))
    return MOD, SCALE, THR


def window_health(df, endpoint: Date, MOD, SCALE, THR):
    """Daily health over [endpoint - (H+W-1), endpoint] (causal)."""
    d0 = endpoint - timedelta(days=H + W - 1)
    d = add_scores(daily_frame(df, d0, endpoint, MOD))
    if d is None:
        return None
    Z = pd.DataFrame(index=d.index)
    for col in METRICS:
        med, mad = SCALE[col]
        Z[col] = (d[col] - med) / mad
    out = pd.DataFrame(index=d.index)
    out["n_operating"] = d["n"]
    out["max_health_z"] = Z.abs().max(axis=1)
    out["above"] = (Z.abs() > pd.Series(THR)).any(axis=1)
    return out


# ---------------------------------------------------------------------------
# 2. Episode construction: calendar days, validity/hold, dh, p
# ---------------------------------------------------------------------------
def process_calendar(calendar, wh):
    """Apply the fixed validity/hold rule over a calendar day sequence.

    Pure function (unit-testable). ``wh`` is a daily health frame indexed by
    date with columns n_operating, max_health_z, above; days missing from the
    frame have zero operating rows.
    """
    h_prev = dh_prev = p_prev = 0.0
    h_series = []
    states = []
    for i, day in enumerate(calendar):
        valid = (wh is not None and day in wh.index
                 and wh.loc[day, "n_operating"] >= HEALTH["valid_rows"])
        if valid:
            h = float(min(wh.loc[day, "max_health_z"], HEALTH["clip"]))
            above = bool(wh.loc[day, "above"])
            p = p_prev + 1.0 if above else 0.0
            dh = h - (h_series[i - 3] if i >= 3 else h_prev)
            a = 1.0
            n_op = int(wh.loc[day, "n_operating"])
        else:
            h, dh, p, a = h_prev, dh_prev, p_prev, 0.0
            n_op = int(wh.loc[day, "n_operating"]) if wh is not None and day in wh.index else 0
        states.append((day, h, float(np.clip(dh, -HEALTH["clip"], HEALTH["clip"])), p, a, n_op))
        h_series.append(h)
        h_prev, dh_prev, p_prev = h, dh, p
    return states


def build_episode(eid: int, ev: dict, df, MOD, SCALE, THR, event_type: str):
    endpoint = datetime.strptime(ev["event_end"], "%Y-%m-%d %H:%M:%S").date()
    wh = window_health(df, endpoint, MOD, SCALE, THR)
    calendar = [endpoint - timedelta(days=H + W - 1 - i) for i in range(H + W)]
    states = process_calendar(calendar, wh)
    days = [DayRecord(date=day, h=h, dh=dh, p=p, a=a, n_operating=n_op)
            for (day, h, dh, p, a, n_op) in states[-H:]]
    ep_id = f"{event_type[0].upper()}{eid:02d}"
    return Episode(episode_id=ep_id, event_id=eid,
                   turbine_id=int(ev["asset_id"]), event_type=event_type,
                   endpoint=endpoint, days=days)


def prepare_all():
    ev_info = {}
    with open(BASE / "event_info.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            ev_info[int(row["event_id"])] = row
    episodes = []
    t0 = time.time()
    for eid in ANOM + NORM:
        df = load(eid)
        MOD, SCALE, THR = fit_and_calibrate(df)
        etype = "anomaly" if eid in ANOM else "normal"
        ep = build_episode(eid, ev_info[eid], df, MOD, SCALE, THR, etype)
        episodes.append(ep)
        print(f"prepared ev {eid} (a{ep.turbine_id}, {etype}, {ep.n_steps} steps) "
              f"{time.time()-t0:.0f}s")
    print(f"all episodes prepared in {time.time()-t0:.0f}s")
    return episodes


def save_processed(episodes):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep in episodes:
        for i, d in enumerate(ep.days):
            rows.append({"episode_id": ep.episode_id, "event_id": ep.event_id,
                         "turbine_id": ep.turbine_id, "event_type": ep.event_type,
                         "endpoint": ep.endpoint.isoformat(),
                         "date": d.date.isoformat(), "day_index": i,
                         "n_operating": d.n_operating, "h": d.h, "dh": d.dh,
                         "p": d.p, "a": d.a})
    df = pd.DataFrame(rows)
    path = PROCESSED / "pitch_episodes_daily.csv"
    df.to_csv(path, index=False)
    print(f"wrote {path} ({len(df)} rows)")
    return path


# ---------------------------------------------------------------------------
# Helpers for scripted policies (safety-mask respecting)
# ---------------------------------------------------------------------------
def safe_step(env, pref=ACT_CONTINUE):
    """Take ``pref`` if allowed by the mask, else the first available action
    (continue -> escalate -> intervene)."""
    m = env.action_mask()
    act = pref if m[pref] == 1 else int(np.argmax(m))
    forced = act != pref
    obs, r, term, trunc, info = env.step(act)
    return obs, r, term, trunc, info, act, forced


# ---------------------------------------------------------------------------
# 3. Deterministic checks (cases A-I)
# ---------------------------------------------------------------------------
def _synth(days, event_type="anomaly", eid=999):
    recs = [DayRecord(date=Date(2023, 1, 1) + timedelta(days=i), h=h, dh=dh, p=p, a=a,
                      n_operating=144)
            for i, (h, dh, p, a) in enumerate(days)]
    return Episode(episode_id="SYN", event_id=eid, turbine_id=999,
                   event_type=event_type, endpoint=recs[-1].date, days=recs)


def run_deterministic_checks(real_episodes):
    """Cases A-I. Returns (checks, extra_rows)."""
    res = []
    c_m, lam, c_e, Ci, Cf, Pprem, Cfalse, rok = (
        REWARD["c_m"], REWARD["lambda_r"], REWARD["c_e"], REWARD["C_i"],
        REWARD["C_f"], REWARD["P_prem"], REWARD["C_false"], REWARD["r_ok"])

    # ---- A. healthy state ----
    envA = WindMaintenanceEnv([_synth([(0.5, 0, 0, 1)] * 30)], mask_enabled=True)
    envA.reset(options={"episode_id": "SYN"})
    qA = envA._current_q()
    maskA = envA.action_mask()
    _, rA, *_ = envA.step(ACT_CONTINUE)
    res.append(("A", "healthy q small", "<=0.1", round(qA, 4), qA <= 0.1))
    res.append(("A", "continue available in healthy state", "[1,1,1]",
                maskA.tolist(), list(maskA) == [1, 1, 1]))
    res.append(("A", "continue reward = -c_m - lambda*q",
                round(-c_m - lam * qA, 6), round(rA, 6),
                abs(rA - (-c_m - lam * qA)) < 1e-9))

    # ---- B/C. moderate persistent state; escalate once (one-time transition) ----
    envB = WindMaintenanceEnv([_synth([(4.0, 1.0, 3.0, 1)] * 30)], mask_enabled=True)
    envB.reset(options={"episode_id": "SYN"})
    qB = envB._current_q()
    res.append(("B", "moderate q below critical", "<0.8", round(qB, 4), qB < 0.8))
    res.append(("B", "continue still available", "mask[0]=1", int(envB.action_mask()[0]),
                int(envB.action_mask()[0]) == 1))
    res.append(("B", "escalate available at e=0", "mask[1]=1", int(envB.action_mask()[1]),
                int(envB.action_mask()[1]) == 1))
    _, r1, *_ = envB.step(ACT_ESCALATE)
    e_after1 = int(envB._obs()[3])
    mask_after1 = envB.action_mask().tolist()
    res.append(("C", "first escalation reward = -c_e", f"{-c_e}", round(r1, 5),
                abs(r1 - (-c_e)) < 1e-9))
    res.append(("C", "escalation sets e=1", "1", e_after1, e_after1 == 1))
    res.append(("C", "escalate structurally masked at e=1", "[1,0,1]", mask_after1,
                mask_after1 == [1, 0, 1]))
    try:
        envB.step(ACT_ESCALATE)
        raised2 = False
    except ValueError:
        raised2 = True
    res.append(("C", "second escalation raises ValueError", "True", raised2, raised2))

    # ---- D. critical state: constrained vs unconstrained ----
    crit = [(9.0, 5.0, 3.0, 1)] * 30
    envD = WindMaintenanceEnv([_synth(crit)], mask_enabled=True)
    envD.reset(options={"episode_id": "SYN"})
    qD = envD._current_q()
    mD = envD.action_mask()
    envU = WindMaintenanceEnv([_synth(crit)], mask_enabled=False)
    envU.reset(options={"episode_id": "SYN"})
    mU = envU.action_mask()
    res.append(("D", "critical q > 0.8", ">0.8", round(qD, 4), qD > 0.8))
    res.append(("D", "constrained mask", "[0,1,1]", mD.tolist(), list(mD) == [0, 1, 1]))
    res.append(("D", "unconstrained mask", "[1,1,1]", mU.tolist(), list(mU) == [1, 1, 1]))
    res.append(("D", "escalate+intervene available under mask", "True",
                int(mD[1]) == 1 and int(mD[2]) == 1, int(mD[1]) == 1 and int(mD[2]) == 1))
    try:
        envD.step(ACT_CONTINUE)
        raised = False
    except ValueError:
        raised = True
    res.append(("D", "masked continue raises ValueError", "True", raised, raised))

    # ---- E. intervention ----
    intv = [(7.0, 3.0, 3.0, 1)] * 30
    envE = WindMaintenanceEnv([_synth(intv)], mask_enabled=True)
    envE.reset(options={"episode_id": "SYN"})
    qE = envE._current_q()
    _, rE, termE, _, infoE = envE.step(ACT_INTERVENE)
    expE = Cf * qE - Ci - Pprem * (1 - qE)
    res.append(("E", "anomaly intervention formula", round(expE, 4), round(rE, 4),
                abs(rE - expE) < 1e-9))
    res.append(("E", "intervention terminates immediately", "True", termE, termE))
    envE2 = WindMaintenanceEnv([_synth(intv)], mask_enabled=True)
    envE2.reset(options={"episode_id": "SYN"})
    envE2.step(ACT_ESCALATE)
    qE2 = envE2._current_q()
    _, rE2, _, _, _ = envE2.step(ACT_INTERVENE)
    expE2 = Cf * qE2 - Ci - Pprem * (1 - qE2)
    res.append(("E", "no kappa: intervention cost unchanged after escalation",
                round(expE2, 4), round(rE2, 4), abs(rE2 - expE2) < 1e-9))
    envN = WindMaintenanceEnv([_synth(intv, "normal")], mask_enabled=True)
    envN.reset(options={"episode_id": "SYN"})
    _, rN, termN, _, _ = envN.step(ACT_INTERVENE)
    res.append(("E", "normal intervention = -C_false", f"{-Cfalse}", round(rN, 4),
                abs(rN - (-Cfalse)) < 1e-9))

    # ---- F. anomaly endpoint ----
    envF = WindMaintenanceEnv([_synth([(2.0, 0.0, 1.0, 1)] * 30)], mask_enabled=True)
    envF.reset(options={"episode_id": "SYN"})
    stepsF, termF, rlastF, reasonF = 0, False, None, None
    for _ in range(30):
        _, rlastF, termF, _, infoF = envF.step(ACT_CONTINUE)
        stepsF += 1
        if termF:
            reasonF = infoF["terminal_reason"]
            break
    expF = -Cf - c_m - lam * envF._current_q()
    res.append(("F", "anomaly endpoint failure applied once", round(expF, 6),
                round(rlastF, 6), abs(rlastF - expF) < 1e-9))
    res.append(("F", "terminates at endpoint (30 steps)", "True/30", f"{termF}/{stepsF}",
                termF and stepsF == 30))
    res.append(("F", "terminal reason", "anomaly_endpoint_failure", reasonF,
                reasonF == "anomaly_endpoint_failure"))

    # ---- G. normal endpoint ----
    envG = WindMaintenanceEnv([_synth([(2.0, 0.0, 1.0, 1)] * 30, "normal")], mask_enabled=True)
    envG.reset(options={"episode_id": "SYN"})
    rlastG = reasonG = None
    for _ in range(30):
        _, rlastG, termG, _, infoG = envG.step(ACT_CONTINUE)
        if termG:
            reasonG = infoG["terminal_reason"]
    expG = rok - c_m - lam * envG._current_q()
    res.append(("G", "normal exhaustion +r_ok applied once", round(expG, 6),
                round(rlastG, 6), abs(rlastG - expG) < 1e-9))
    res.append(("G", "terminal reason", "normal_endpoint_exhaustion", reasonG,
                reasonG == "normal_endpoint_exhaustion"))

    # ---- H. invalid day: preparation-level hold + env behavior ----
    cal = [Date(2023, 1, 1) + timedelta(days=i) for i in range(10)]
    whH = pd.DataFrame(index=cal)
    whH["n_operating"] = [144] * 10
    whH["max_health_z"] = [3.0, 3.1, 3.2, 3.3, 3.4, 99.9, 3.6, 3.7, 3.8, 3.9]
    whH["above"] = [False] * 4 + [True] * 6
    whH.loc[cal[5], "n_operating"] = 2   # invalid day with a huge shutdown spike
    st = process_calendar(cal, whH)
    h5, dh5, p5, a5 = st[5][1], st[5][2], st[5][3], st[5][4]
    h4, dh4, p4, a4 = st[4][1], st[4][2], st[4][3], st[4][4]
    res.append(("H", "spike on invalid day does not enter state (h held)",
                f"h={h4:.1f}", f"h={h5:.1f}", abs(h5 - h4) < 1e-9 and h5 < 10.0))
    res.append(("H", "availability 0 on invalid day", "a=0", a5, a5 == 0))
    res.append(("H", "persistence held on invalid day", f"p={p4:.0f}",
                f"p={p5:.0f}", abs(p5 - p4) < 1e-9))
    res.append(("H", "trend held on invalid day", f"dh={dh4:.1f}", f"dh={dh5:.1f}",
                abs(dh5 - dh4) < 1e-9))
    envH = WindMaintenanceEnv([_synth([(3.0, 1.0, 2.0, 1)] * 5
                                      + [(3.0, 1.0, 2.0, 0)] + [(3.0, 1.0, 2.0, 1)] * 24)],
                              mask_enabled=True)
    envH.reset(options={"episode_id": "SYN"})
    for _ in range(5):
        envH.step(ACT_CONTINUE)
    obs5 = envH._obs().copy()
    envH.step(ACT_CONTINUE)   # step onto/through invalid day
    res.append(("H", "env: invalid day shows a=0 and held h",
                "a=0,h=3.0", f"a={float(obs5[4])},h={float(obs5[0])}",
                float(obs5[4]) == 0 and abs(float(obs5[0]) - 3.0) < 1e-9))
    res.append(("H", "env: episode advances through invalid day",
                "step 6", envH._info(None)["step"], envH._info(None)["step"] == 6))

    # ---- I. causality: prefix truncation on synthetic + real episodes ----
    ok_caus, det = True, []
    test_eps = [_synth([(9.0, 5.0, 3.0, 1)] * 30)] + real_episodes[:4]
    for ep in test_eps:
        for t in [3, 10, 25]:
            envF2 = WindMaintenanceEnv([ep], mask_enabled=True)
            envF2.reset(options={"episode_id": ep.episode_id})
            for _ in range(t):
                safe_step(envF2)
            obsF2 = envF2._obs().copy()
            epP = Episode(episode_id=ep.episode_id, event_id=ep.event_id,
                          turbine_id=ep.turbine_id, event_type=ep.event_type,
                          endpoint=ep.endpoint, days=ep.days[: t + 1])
            envP = WindMaintenanceEnv([epP], mask_enabled=True)
            envP.reset(options={"episode_id": ep.episode_id})
            for _ in range(t):
                safe_step(envP)
            same = np.allclose(obsF2, envP._obs(), atol=1e-9)
            ok_caus &= bool(same)
            det.append(f"{ep.episode_id}@t={t}:{'ok' if same else 'DIFF'}")
    res.append(("I", "state at t depends only on data through t", "all equal",
                det, ok_caus))
    return res


# ---------------------------------------------------------------------------
# 4. Scripted replay checks on selected real episodes
# ---------------------------------------------------------------------------
def run_replay_checks(episodes):
    by_ev = {ep.event_id: ep for ep in episodes}
    frames = []
    for eid in [4, 76, 70, 1, 20]:
        ep = by_ev[eid]
        env = WindMaintenanceEnv([ep], mask_enabled=True)
        env.reset(options={"episode_id": ep.episode_id})
        rows = []
        for _ in range(ep.n_steps):
            obs, r, term, _, info, act, forced = safe_step(env)
            rows.append({"episode_id": ep.episode_id, "date": info["date"],
                         "h": float(obs[0]), "dh": float(obs[1]), "p": float(obs[2]),
                         "e": float(obs[3]), "a": float(obs[4]),
                         "q": round(info["q"], 4),
                         "action": int(act), "forced_by_safety": int(forced),
                         "mask": str(info["action_mask"].tolist()),
                         "reward": round(r, 5), "cum": round(info["cumulative_reward"], 5),
                         "terminal_reason": info["terminal_reason"]})
            if term:
                break
        frames.append(pd.DataFrame(rows))
    # escalate-once then continue (respecting mask) on event 4
    ep = by_ev[4]
    env = WindMaintenanceEnv([ep], mask_enabled=True)
    env.reset(options={"episode_id": ep.episode_id})
    rows = []
    for i in range(ep.n_steps):
        pref = ACT_ESCALATE if i == 10 else ACT_CONTINUE
        obs, r, term, _, info, act, forced = safe_step(env, pref)
        rows.append({"episode_id": ep.episode_id + "_esc", "date": info["date"],
                     "h": float(obs[0]), "p": float(obs[2]), "e": float(obs[3]),
                     "a": float(obs[4]), "q": round(info["q"], 4),
                     "action": int(act), "forced_by_safety": int(forced),
                     "mask": str(info["action_mask"].tolist()),
                     "reward": round(r, 5), "cum": round(info["cumulative_reward"], 5),
                     "terminal_reason": info["terminal_reason"]})
        if term:
            break
    frames.append(pd.DataFrame(rows))
    return frames


# ---------------------------------------------------------------------------
# 5. Full-cohort audit
# ---------------------------------------------------------------------------
OBS_LO = np.array([0.0, -10.0, 0.0, 0.0, 0.0])
OBS_HI = np.array([10.0, 10.0, float(H), 1.0, 1.0])


def run_cohort_audit(episodes):
    rows, issues = [], []
    for ep in episodes:
        env = WindMaintenanceEnv([ep], mask_enabled=True)
        env.reset(options={"episode_id": ep.episode_id})
        dates, hs, qs, invalid, above_crit = [], [], [], 0, 0
        hmin, hmax = None, None
        term_reason = None
        for _ in range(ep.n_steps):
            obs, _, term, _, info, _, _ = safe_step(env)
            dates.append(info["date"])
            hs.append(float(obs[0]))
            qs.append(info["q"])
            invalid += int(float(obs[4]) == 0)
            above_crit += int(info["q"] > SAFETY["tau_critical"])
            hmin = float(obs[0]) if hmin is None else min(hmin, float(obs[0]))
            hmax = float(obs[0]) if hmax is None else max(hmax, float(obs[0]))
            if not np.isfinite(obs).all():
                issues.append((ep.episode_id, "non-finite observation"))
            if not ((obs >= OBS_LO).all() and (obs <= OBS_HI).all()):
                issues.append((ep.episode_id, "observation outside space"))
            if term:
                term_reason = info["terminal_reason"]
                break
        if len(set(dates)) != len(dates):
            issues.append((ep.episode_id, "duplicated dates"))
        if dates != sorted(dates):
            issues.append((ep.episode_id, "non-monotonic dates"))
        if ep.n_steps != H:
            issues.append((ep.episode_id, f"length {ep.n_steps} != {H}"))
        rows.append({"episode_id": ep.episode_id, "event_id": ep.event_id,
                     "turbine_id": ep.turbine_id, "event_type": ep.event_type,
                     "n_steps": ep.n_steps, "start_date": ep.start_date.isoformat(),
                     "end_date": ep.end_date.isoformat(),
                     "n_valid_days": ep.n_steps - invalid, "n_invalid_days": invalid,
                     "h_min": round(hmin, 3), "h_max": round(hmax, 3),
                     "q_min": round(min(qs), 4), "q_max": round(max(qs), 4),
                     "n_days_q_gt_0.8": above_crit,
                     "terminal_reason": term_reason})
    return pd.DataFrame(rows), issues


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    episodes = prepare_all()
    save_processed(episodes)

    print("\n=== deterministic checks (A-I) ===")
    checks = run_deterministic_checks(episodes)
    nfail = 0
    for c, name, exp, got, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {c} {name}: expected {exp}, got {got}")
        nfail += 0 if ok else 1
    if nfail:
        print(f"{nfail} deterministic check(s) FAILED - stopping")
        return

    print("\n=== replay checks (selected real episodes, mask-respecting policy) ===")
    frames = run_replay_checks(episodes)
    for df in frames:
        ep = df["episode_id"].iloc[0]
        print(f"  {ep}: steps={len(df)} q_max={df['q'].max():.3f} "
              f"q>0.8_days={int((df['q']>0.8).sum())} "
              f"forced={int(df['forced_by_safety'].sum())} "
              f"end={df['terminal_reason'].iloc[-1]} cum={df['cum'].iloc[-1]:.3f}")

    print("\n=== full-cohort audit ===")
    audit, issues = run_cohort_audit(episodes)
    print(audit.to_string(index=False))
    print(f"issues: {issues if issues else 'none'}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT_DIR / "environment_validation.xlsx", engine="openpyxl") as xw:
        audit.to_excel(xw, sheet_name="Episode_Audit", index=False)
        pd.DataFrame([{"case": c, "check": n, "expected": str(e), "actual": str(g),
                       "passed": bool(ok)} for c, n, e, g, ok in checks]
                     ).to_excel(xw, sheet_name="Reward_Checks", index=False)
        safe_rows = []
        for ep in episodes:
            env = WindMaintenanceEnv([ep], mask_enabled=True)
            env.reset(options={"episode_id": ep.episode_id})
            for _ in range(ep.n_steps):
                q = env._current_q()
                m = env.action_mask()
                safe_rows.append({"episode_id": ep.episode_id,
                                  "date": env._info(None)["date"],
                                  "q": round(q, 4),
                                  "mask": str(m.tolist()),
                                  "continue_masked": int(m[0] == 0)})
                obs, _, term, _, _, _, _ = safe_step(env)
                if term:
                    break
        pd.DataFrame(safe_rows).to_excel(xw, sheet_name="Safety_Checks", index=False)
        pd.concat(frames, ignore_index=True).to_excel(xw, sheet_name="Trajectory_Checks", index=False)
        pd.DataFrame([{"parameter": k, "value": v} for k, v in
                      {**REWARD, **SAFETY, **EPISODE}.items()]).to_excel(
            xw, sheet_name="Parameters", index=False)
    print(f"\nwrote {OUT_DIR / 'environment_validation.xlsx'}")


if __name__ == "__main__":
    main()
