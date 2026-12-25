"""Transient time-series and protection-setpoint evaluation (v3).

Fixes relative to the first version (reviewer points 5 and 6):
  * lag is estimated from a POOLED level cross-correlation across all blocks
    of a condition (per-block argmax is dominated by measurement noise and
    biases e.g. Raw away from zero); block bootstrap gives a 95 % CI;
  * the method crossing search starts after the warm-up (WARM=64 samples)
    so that filter start-up transients cannot be counted as premature
    set-point trips;
  * the gated output now uses the conservative-fallback gate (accepted ->
    shrunk estimate; degraded -> base ensemble estimate) instead of holding
    the last value; the error during degraded samples is reported.
Outputs: results/npp_transient_metrics_v3.csv, npp_lag_pooled_v3.csv,
         npp_setpoint_events_v3.csv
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
CONDS = ("C0_natural", "C2_white_0.03", "C7_composite_severe")
METHODS = ["Raw", "EMA(0.12)", "Butterworth(0.5Hz)", "Kalman-CV", "Kalman-Huber",
           "AIFilter-ensemble", "AIFilter-v2-shrunk", "AIFilter-v2-gated"]
MAX_LAG = 30          # samples = 3 s
SETPOINTS = [
    ("tavg", (315.0 - 280.0) / 50.0, +1, "Tavg 高 315°C"),
    ("pzr_press", (16.2 - 5.0) / 12.0, +1, "稳压器压力高 16.2 MPa"),
    ("pzr_press", (13.0 - 5.0) / 12.0, -1, "稳压器压力低 13.0 MPa"),
    ("pzr_level", 0.25, -1, "稳压器水位低 25%"),
    ("sg_level", 0.25, -1, "SG 水位低 25%"),
    ("sg_level", 0.80, +1, "SG 水位高 80%"),
]


def event_time(run):
    return None if run["type"] == "steady" else float(run["params"]["t0"])


def stack_from_cache(blk, art, models):
    raw = blk["raw"].astype(np.float64); ref = blk["ref"].astype(np.float64)
    est = blk["estimate"].astype(np.float64); sig = blk["uncertainty"].astype(np.float64)
    pa = blk["anomaly_prob"].astype(np.float64); rep = blk["repair_applied"].astype(np.float64)
    w, nu, mt = U2.apply_shrinkage(raw, est, sig, pa, rep, art["shrinkage"])
    X = U2.build_features(raw, mt, sig, pa, rep, nu=nu, w=w, est_net=est)
    r_lr, r_hgb, eh = U2.score_stack(models, X)
    g = U2.gate_select(r_hgb, mt, est, art["theta_safe_v2"], art["theta_flag_v2"])
    return dict(raw=raw, ref=ref, est=est, mt=mt, risk=r_hgb, gate=g)


TAUS = np.arange(0.0, 2.51, 0.05)      # candidate lags (s), 0.05 s grid


def lag_curve(ref, pred, a, b):
    """SSE(tau) = mean_t ( pred(t) - ref(t - tau) )^2 for tau on TAUS.

    Least-squares fractional alignment avoids the noise-induced bias of
    argmax cross-correlation on smooth transient signals (Raw -> 0 by
    construction in expectation; EMA(0.12) at 10 Hz -> ~0.7 s, its low-frequency
    group delay)."""
    tt = np.arange(len(ref), dtype=np.float64)
    out = np.empty(len(TAUS))
    for j, tau in enumerate(TAUS):
        rs = np.interp(tt - tau * 10.0, tt, ref, left=ref[0])
        out[j] = float(np.mean((pred[a:b] - rs[a:b]) ** 2))
    return out


def find_crossing(x, thr, direction, start=0, hold=3):
    x = np.asarray(x, dtype=np.float64)
    cond = (x > thr) if direction > 0 else (x < thr)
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
    rows, sp_rows, lag_store = [], [], {}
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
                    o = stack_from_cache(blk, art, models)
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
                    if ev is not None:
                        a = max(WARM, ev - 20); b = min(len(ref), ev + 400)
                        pre = float(np.mean(ref[max(0, ev - 60):max(1, ev - 10)]))
                        seg = ref[ev:b]
                        ext_rel = int(np.argmax(np.abs(seg - pre))) if len(seg) > 20 else 0
                        ext_idx = ev + ext_rel
                        amp_ref = abs(float(ref[ext_idx]) - pre) if len(seg) > 20 else 0.0
                        sgn = np.sign(float(ref[ext_idx]) - pre) if len(seg) > 20 else 0.0
                        for m in METHODS:
                            p = preds[m][a:b]
                            e = M.error_metrics(preds[m], ref, raw, warmup=WARM)
                            rmse_t = float(np.sqrt(np.mean((p - ref[a:b]) ** 2)))
                            atten = np.nan
                            if amp_ref > 0.03:
                                amp_pred = sgn * (float(preds[m][ext_idx]) - pre)
                                atten = 1.0 - amp_pred / amp_ref
                                lag_store.setdefault((cond, m), []).append(
                                    lag_curve(ref, preds[m], max(WARM, ev), min(len(ref), ev + 400)))
                            row = {"seed": seed, "run": rid, "type": run["type"], "channel": ch,
                                   "cond": cond, "method": m, "event_t": ev_t,
                                   "rmse_full": e["rmse"], "rmse_transient": rmse_t,
                                   "snr_gain_db": e["snr_gain_db"], "exc_amp_ref": amp_ref,
                                   "atten": atten}
                            if m == "AIFilter-v2-gated":
                                dm = gate["degraded"][a:b]
                                row["deg_frac_transient"] = float(dm.mean())
                                if dm.any():
                                    row["deg_err_max"] = float(np.max(np.abs(p[dm] - ref[a:b][dm])))
                                    row["deg_err_mean"] = float(np.mean(np.abs(p[dm] - ref[a:b][dm])))
                                else:
                                    row["deg_err_max"] = 0.0; row["deg_err_mean"] = 0.0
                            rows.append(row)
                        # ---------------- protection setpoints ------------
                        for sch, thr, direction, label in SETPOINTS:
                            if sch != ch:
                                continue
                            t_ref = find_crossing(ref, thr, direction, start=30)
                            if t_ref is None:
                                continue
                            beyond = (ref[t_ref:t_ref + 20] > thr) if direction > 0 else (ref[t_ref:t_ref + 20] < thr)
                            if beyond.mean() < 0.8:
                                continue
                            for m in METHODS:
                                t_p = find_crossing(preds[m], thr, direction, start=WARM)
                                if t_p is None:
                                    sp_rows.append({"seed": seed, "run": rid, "type": run["type"], "channel": ch,
                                                    "cond": cond, "setpoint": label, "method": m,
                                                    "t_ref_s": t_ref * 0.1, "missed": 1, "delay_s": np.nan,
                                                    "premature": 0})
                                else:
                                    d = (t_p - t_ref) * 0.1
                                    sp_rows.append({"seed": seed, "run": rid, "type": run["type"], "channel": ch,
                                                    "cond": cond, "setpoint": label, "method": m,
                                                    "t_ref_s": t_ref * 0.1, "missed": 0, "delay_s": d,
                                                    "premature": int(d < -1.0)})
        print(f"[seed {seed}] rows={len(rows)} setpoint rows={len(sp_rows)}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "npp_transient_metrics_v3.csv"), index=False)
    pd.DataFrame(sp_rows).to_csv(os.path.join(RES, "npp_setpoint_events_v3.csv"), index=False)
    # pooled least-squares lag + block-bootstrap CI
    rng = np.random.default_rng(20261222)
    lag_rows = []
    for (cond, m), lst in lag_store.items():
        C = np.vstack(lst)                      # blocks x len(TAUS)
        mean_c = C.mean(axis=0)
        j = int(np.argmin(mean_c))
        nb = len(lst)
        boots = []
        for _ in range(400):
            idx = rng.integers(0, nb, nb)
            boots.append(float(TAUS[int(np.argmin(C[idx].mean(axis=0)))]))
        lag_rows.append({"cond": cond, "method": m, "n_blocks": nb, "lag_s": float(TAUS[j]),
                         "lag_ci_low": float(np.quantile(boots, 0.025)),
                         "lag_ci_high": float(np.quantile(boots, 0.975)),
                         "sse_min": float(mean_c[j])})
    pd.DataFrame(lag_rows).to_csv(os.path.join(RES, "npp_lag_pooled_v3.csv"), index=False)
    print(pd.DataFrame(lag_rows).pivot(index="method", columns="cond", values="lag_s").to_string())


if __name__ == "__main__":
    main()
