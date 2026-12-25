"""Diagnostic common-mode temperature analysis.

Adds a diagnostic median-of-temperature-EWMA-residuals series to the fixed
temperature pipeline. It uses the original training-year calibration and the
99th-percentile convention. It is not part of the RL health state.

Set CARE_TO_COMPARE_ZIP to the original archive, or place an extracted
CARE_To_Compare tree under data/raw/CARE_To_Compare.
"""

from __future__ import annotations

import csv
import io
import math
import os
import statistics
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from env_config import HEALTH

ROOT = Path(__file__).resolve().parents[1]
SUMMARIES = ROOT / "results" / "summaries"
ANOM = [4, 15, 30, 31, 66, 70, 76, 91]
CTX = ["wind_speed_236_avg", "power_2_avg", "sensor_144_avg", "sensor_7_avg"]
COND = ["sensor_36_avg", "sensor_37_avg", "sensor_38_avg",
        "sensor_62_avg", "sensor_63_avg", "sensor_64_avg"]
CHG = ["sensor_9_avg", "sensor_10_avg", "sensor_11_avg"]
META = ["time_stamp", "asset_id", "train_test", "status_type_id"]
ZIP_ENV = os.environ.get("CARE_TO_COMPARE_ZIP")
RAW_ROOT = Path(os.environ.get(
    "CARE_TO_COMPARE_ROOT", ROOT / "data" / "raw" / "CARE_To_Compare"))


def reader(eid):
    if ZIP_ENV:
        z = zipfile.ZipFile(ZIP_ENV)
        f = z.open(f"CARE_To_Compare/Wind Farm C/datasets/{eid}.csv")
        return z, f
    return None, open(RAW_ROOT / "Wind Farm C" / "datasets" / f"{eid}.csv",
                      "rb")


def event_info():
    if ZIP_ENV:
        z = zipfile.ZipFile(ZIP_ENV)
        raw = z.read("CARE_To_Compare/Wind Farm C/event_info.csv")
        text = raw.decode("utf-8-sig")
    else:
        text = (RAW_ROOT / "Wind Farm C" / "event_info.csv").read_text(
            encoding="utf-8-sig")
    return {int(r["event_id"]): r
            for r in csv.DictReader(io.StringIO(text), delimiter=";")}


def solve(a, b):
    n = len(a)
    m = [a[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        piv = m[c][c]
        for r in range(n):
            if r == c:
                continue
            f = m[r][c] / piv
            if f:
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def median(v):
    return statistics.median(v)


def quantile(v, q):
    s = sorted(v)
    pos = (len(s) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (pos - lo)


def ewma(v, alpha=HEALTH["ewma_alpha"]):
    out, p = [], None
    for x in v:
        p = x if p is None else alpha * x + (1 - alpha) * p
        out.append(p)
    return out


def build(eid, info):
    end = date.fromisoformat(info[eid]["event_end"][:10])
    d0 = end - timedelta(days=39)
    z, f = reader(eid)
    head = f.readline().decode("utf-8-sig").rstrip("\r\n").split(";")
    idx = {c: head.index(c) for c in META + CTX + COND + CHG}
    xtx = [[0.0] * 5 for _ in range(5)]
    xty = [[0.0] * 5 for _ in range(len(COND))]
    allagg, ep = {}, {}
    tmin = tmax = None
    try:
        for line in f:
            parts = line.decode("utf-8").rstrip("\r\n").split(";")
            dt = date.fromisoformat(parts[idx["time_stamp"]][:10])
            if int(float(parts[idx["status_type_id"]] or 0)) != 0:
                continue
            vals = [float(parts[idx[c]]) for c in CTX + COND + CHG]
            ctx, cond, chg = vals[:4], vals[4:10], vals[10:]
            if parts[idx["train_test"]] == "train":
                x = [1.0] + ctx
                for a in range(5):
                    for b in range(5):
                        xtx[a][b] += x[a] * x[b]
                for j in range(6):
                    for a in range(5):
                        xty[j][a] += x[a] * cond[j]
                tmin = dt if tmin is None or dt < tmin else tmin
                tmax = dt if tmax is None or dt > tmax else tmax
            for agg, ok in ((allagg, True), (ep, d0 <= dt <= end)):
                if not ok:
                    continue
                if dt not in agg:
                    agg[dt] = [0] + [0.0] * 13 + [0] * 3
                r = agg[dt]
                r[0] += 1
                for k, v in enumerate(ctx):
                    r[1 + k] += v
                for k, v in enumerate(cond):
                    r[5 + k] += v
                for k, v in enumerate(chg):
                    r[11 + k] += v
                    if v > HEALTH["charge_amp"]:
                        r[14 + k] += 1
    finally:
        if z is not None:
            z.close()
        f.close()
    mods = [solve([r[:] for r in xtx], xty[j][:]) for j in range(6)]
    train = {d: v for d, v in allagg.items() if tmin <= d <= tmax}

    def daily(agg):
        out = []
        for d in sorted(agg):
            r = agg[d]
            n = r[0]
            ctx = [r[1 + k] / n for k in range(4)]
            cond = [r[5 + k] / n for k in range(6)]
            chg = [r[11 + k] / n for k in range(3)]
            chgf = [r[14 + k] / n for k in range(3)]
            x = [1.0] + ctx
            res = [cond[j] - sum(x[i] * mods[j][i] for i in range(5))
                   for j in range(6)]
            out.append({"date": d, "n": n, "raw": cond, "res": res,
                        "chg": chg, "chgf": chgf})
        for k in range(3):
            for r, v in zip(out, ewma([r["chg"][k] for r in out])):
                r[f"chg_ewma{k+1}"] = v
            for r, v in zip(out, ewma([r["chgf"][k] for r in out])):
                r[f"chgf_ewma{k+1}"] = v
        for fam, off in (("dc", 0), ("temp", 3)):
            for k in range(3):
                for r, v in zip(out, ewma([r["res"][off + k] for r in out])):
                    r[f"{fam}_ewma{k+1}"] = v
        for k in range(3):
            for r in out:
                r[f"chg_rel{k+1}"] = r[f"chg_ewma{k+1}"] - median(
                    [r[f"chg_ewma{j+1}"] for j in range(3) if j != k])
                r[f"chgf_rel{k+1}"] = r[f"chgf_ewma{k+1}"] - median(
                    [r[f"chgf_ewma{j+1}"] for j in range(3) if j != k])
        for fam in ("dc", "temp"):
            for k in range(3):
                for r in out:
                    r[f"{fam}_rel{k+1}"] = r[f"{fam}_ewma{k+1}"] - median(
                        [r[f"{fam}_ewma{j+1}"] for j in range(3) if j != k])
        for r in out:
            r["common"] = median([r["temp_ewma1"], r["temp_ewma2"],
                                  r["temp_ewma3"]])
        return out

    tr, ed = daily(train), daily(ep)
    metrics = [f"chgf_rel{k}" for k in range(1, 4)] + \
              [f"chg_rel{k}" for k in range(1, 4)] + \
              [f"dc_rel{k}" for k in range(1, 4)] + \
              [f"temp_rel{k}" for k in range(1, 4)]
    stats = {}
    for c in metrics + ["common"]:
        values = [r[c] for r in tr]
        m = median(values)
        mad = 1.4826 * median([abs(v - m) for v in values])
        mad = mad if mad > 1e-9 else 1e-9
        stats[c] = (m, mad, quantile([abs((v - m) / mad) for v in values], 0.99))
    for r in ed:
        for c in metrics:
            r["z_" + c] = (r[c] - stats[c][0]) / stats[c][1]
    return tr, ed, stats, metrics


def main():
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    info = event_info()
    rows, event4_days = [], []
    for eid in ANOM:
        tr, ed, stats, metrics = build(eid, info)
        ed = [r for r in ed if r["date"] >=
              date.fromisoformat(info[eid]["event_end"][:10]) -
              timedelta(days=29)]
        valid = [r for r in ed if r["n"] >= 30]
        for r in valid:
            r["z_common"] = (r["common"] - stats["common"][0]) / stats["common"][1]
            r["temp_abn"] = any(abs(r["z_" + f"temp_rel{k}"]) >
                                stats[f"temp_rel{k}"][2] for k in range(1, 4))
            r["any12"] = any(abs(r["z_" + c]) > stats[c][2] for c in metrics)
            r["common_abn"] = r["z_common"] > stats["common"][2]
            r["raw_med"] = [median([x["raw"][k] for x in tr]) for k in range(3)]
        common = [r for r in valid if r["common_abn"]]
        rows.append({
            "event_id": eid,
            "asset_id": int(info[eid]["asset_id"]),
            "valid_days": len(valid),
            "max_common_residual_c": max(r["common"] for r in valid),
            "max_common_z": max(r["z_common"] for r in valid),
            "common_threshold_z": stats["common"][2],
            "common_abnormal_days": len(common),
            "common_days_without_temp_axis": sum(1 for r in common
                                                if not r["temp_abn"]),
            "common_days_without_any12": sum(1 for r in common
                                              if not r["any12"]),
        })
        if eid == 4:
            for r in valid:
                event4_days.append({
                    "date": r["date"].isoformat(),
                    "common_residual_c": r["common"],
                    "common_z": r["z_common"],
                    "temp_axis_abnormal": int(r["temp_abn"]),
                    "any12_abnormal": int(r["any12"]),
                })
    pd.DataFrame(rows).to_csv(
        SUMMARIES / "common_mode_temperature_summary.csv", index=False)
    pd.DataFrame(event4_days).to_csv(
        SUMMARIES / "common_mode_temperature_event4_days.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
