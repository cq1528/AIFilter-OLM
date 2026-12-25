"""Transient time-series and protection-setpoint evaluation on the NPP dataset.

Uses the calibrated v2 stack (seed-specific artifacts) applied to the cached
test blocks (C0 natural, C2 white 3% nominal, C7 composite severe).
Reports per-block:
  * full / transient-window RMSE;
  * lag (s) by level cross-correlation around the event;
  * excursion attenuation (%) at the reference extreme;
  * hold-last-value error and degraded fraction (for the gated output);
and, on fixed protection setpoints, the crossing-time delay / miss / premature
counts per method.
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import npp
import metrics as M
import baselines as B
import uncertainty_v2 as U2

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache_npp")
WARM = 64
TAU = 0.02
CONDS = ("C0_natural", "C2_white_0.03", "C7_composite_severe")
METHODS = ["Raw", "EMA(0.12)", "Butterworth(0.5Hz)", "Kalman-CV", "Kalman-Huber",
           "AIFilter-ensemble", "AIFilter-v2-shrunk", "AIFilter-v2-gated"]

SETPOINTS = [
    ("tavg", (315.0 - 280.0) / 50.0, +1, "Tavg 高 315°C"),
    ("pzr_press", (16.2 - 5.0) / 12.0, +1, "稳压器压力高 16.2 MPa"),
    ("pzr_press", (13.0 - 5.0) / 12.0, -1, "稳压器压力低 13.0 MPa"),
    ("pzr_level", 0.25, -1, "稳压器水位低 25%"),
    ("sg_level", 0.25, -1, "SG 水位低 25%"),
    ("sg_level", 0.80, +1, "SG 水位高 80%"),
]


def event_time(run):
    if run["type"] == "steady":
        return None
    return float(run["params"]["t0"])


def stack_from_cache(seed, blk, art, models, members_cache={}):
    raw = blk["raw"].astype(np.float64); ref = blk["ref"].astype(np.float64)
    est = blk["estimate"].astype(np.float64); sig = blk["uncertainty"].astype(np.float64)
    pa = blk["anomaly_prob"].astype(np.float64); rep = blk["repair_applied"].astype(np.float64)
    w, nu, mt = U2.apply_shrinkage(raw, est, sig, pa, rep, art["shrinkage"])
    X = U2.build_features(raw, mt, sig, pa, rep, nu=nu, w=w, est_net=est)
    r_lr, r_hgb, eh = U2.score_stack(models, X)
    g = U2.gate(r_hgb, mt, art["theta_safe_v2"], art["theta_flag_v2"])
    return dict(raw=raw, ref=ref, est=est, sig=sig, pa=pa, rep=rep, w=w, mt=mt,
                risk=r_hgb, gate=g)


def cross_lag(ref, pred, i0, i1, max_lag=30):
    """Lag (samples >=0) of pred behind ref by level cross-correlation."""
    a = max(i0, max_lag + 1); b = min(i1, len(ref))
    if b - a < 60:
        return np.nan
    r = ref[a - max_lag:b] - np.mean(ref[a - max_lag:b])
    best, bk = -np.inf, 0
    for k in range(0, max_lag + 1):
        p = pred[a - k:b - k]
        p = p - p.mean()
        den = np.sqrt(np.sum(r[-len(p):] ** 2) * np.sum(p ** 2)) + 1e-12
        c = float(np.sum(r[-len(p):] * p) / den)
        if c > best:
            best, bk = c, k
    return bk


def find_crossing(x, thr, direction, start=0, hold=3, hyst=0.0):
    """First index >= start where x stays beyond thr (direction=+1 above)."""
    x = np.asarray(x, dtype=np.float64)
    if direction > 0:
        cond = x > thr + hyst
    else:
        cond = x < thr - hyst
    run = 0
    for i in range(max(start, 0), len(x)):
        if cond[i]:
            run += 1
            if run >= hold:
                return i - hold + 1
        else:
            run = 0
    return None


def main():
    runs = npp.load_runs()
    rows, sp_rows = [], []
    for seed in (0, 1, 2):
        split = npp.make_splits(runs, seed)
        adir = os.path.join(ROOT, "module", f"artifacts_npp_seed{seed}")
        art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
        models = pickle.load(open(os.path.join(adir, "uncertainty_v2.pkl"), "rb"))
        for rid in split["test"]:
            run = runs[rid]
            ev_t = event_time(run); ev = None if ev_t is None else int(round(ev_t * 10))
            for ch in npp.EVAL_CHANNELS:
                for cond in CONDS:
                    blk = np.load(os.path.join(CACHE, f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                    o = stack_from_cache(seed, blk, art, models)
                    raw, ref, gate = o["raw"], o["ref"], o["gate"]
                    preds = {
                        "Raw": raw,
                        "EMA(0.12)": B.BASELINES["EMA(0.12)"](raw),
                        "Butterworth(0.5Hz)": B.BASELINES["Butterworth(0.5Hz)"](raw),
                        "Kalman-CV": B.BASELINES["Kalman-CV"](raw),
                        "Kalman-Huber": B.BASELINES["Kalman-Huber"](raw),
                        "AIFilter-ensemble": o["est"],
                        "AIFilter-v2-shrunk": o["mt"],
                        "AIFilter-v2-gated": gate["value"],
                    }
                    # ---------------- block-level transient metrics -------
                    if ev is not None:
                        a = max(WARM, ev - 20); b = min(len(ref), ev + 400)
                        pre_a, pre_b = max(0, ev - 60), max(0, ev - 10)
                        pre = float(np.mean(ref[pre_a:pre_b]))
                        seg = ref[ev:b]
                        if len(seg) > 20:
                            ext_rel = int(np.argmax(np.abs(seg - pre)))
                            ext_idx = ev + ext_rel
                            ref_ext = float(ref[ext_idx]); amp_ref = abs(ref_ext - pre)
                            sgn = np.sign(ref_ext - pre)
                        else:
                            amp_ref, sgn, ext_idx = 0.0, 0.0, ev
                        for m in METHODS:
                            p = preds[m][a:b]
                            e = M.error_metrics(preds[m], ref, raw, warmup=WARM)
                            rmse_t = float(np.sqrt(np.mean((p - ref[a:b]) ** 2)))
                            if amp_ref > 0.03:
                                amp_pred = sgn * (float(preds[m][ext_idx]) - pre)
                                atten = 1.0 - amp_pred / amp_ref
                                lag = cross_lag(ref, preds[m], max(ev - 10, WARM), min(ev + 300, len(ref))) * 0.1
                            else:
                                atten, lag = np.nan, np.nan
                            row = {"seed": seed, "run": rid, "type": run["type"], "channel": ch,
                                   "cond": cond, "method": m, "event_t": ev_t,
                                   "rmse_full": e["rmse"], "rmse_transient": rmse_t,
                                   "snr_gain_db": e["snr_gain_db"],
                                   "exc_amp_ref": amp_ref, "atten": atten, "lag_s": lag}
                            if m == "AIFilter-v2-gated":
                                dmask = gate["degraded"][a:b]
                                row["deg_frac_transient"] = float(dmask.mean())
                                row["hold_frac_transient"] = float((gate["held_steps"][a:b] > 0).mean())
                                if dmask.any():
                                    row["hold_max_err_transient"] = float(np.max(np.abs(preds[m][a:b][dmask] - ref[a:b][dmask])))
                                    row["hold_mean_err_transient"] = float(np.mean(np.abs(preds[m][a:b][dmask] - ref[a:b][dmask])))
                                else:
                                    row["hold_max_err_transient"] = 0.0
                                    row["hold_mean_err_transient"] = 0.0
                            rows.append(row)
                        # ---------------- protection setpoint events ------
                        for sch, thr, direction, label in SETPOINTS:
                            if sch != ch:
                                continue
                            t_ref = find_crossing(ref, thr, direction, start=30)
                            if t_ref is None:
                                continue
                            # require the reference to remain beyond for at least 2 s (real event)
                            beyond = (ref[t_ref:t_ref + 20] > thr) if direction > 0 else (ref[t_ref:t_ref + 20] < thr)
                            if beyond.mean() < 0.8:
                                continue
                            for m in METHODS:
                                t_p = find_crossing(preds[m], thr, direction, start=0)
                                if t_p is None:
                                    sp_rows.append({"seed": seed, "run": rid, "type": run["type"],
                                                    "channel": ch, "cond": cond, "setpoint": label,
                                                    "method": m, "t_ref_s": t_ref * 0.1, "missed": 1,
                                                    "delay_s": np.nan, "premature": 0})
                                else:
                                    d = (t_p - t_ref) * 0.1
                                    sp_rows.append({"seed": seed, "run": rid, "type": run["type"],
                                                    "channel": ch, "cond": cond, "setpoint": label,
                                                    "method": m, "t_ref_s": t_ref * 0.1, "missed": 0,
                                                    "delay_s": d, "premature": int(d < -1.0)})
        print(f"[seed {seed}] transient rows={len(rows)} setpoint rows={len(sp_rows)}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "npp_transient_metrics.csv"), index=False)
    pd.DataFrame(sp_rows).to_csv(os.path.join(RES, "npp_setpoint_events.csv"), index=False)
    print("saved npp_transient_metrics.csv / npp_setpoint_events.csv")


if __name__ == "__main__":
    main()
