"""Fault-detection evaluation on the NPP simulator test runs.

Fault types injected on one channel (base noise C2 white 3%):
  stuck, drift, bias_step, noise_surge, dropout, spike_burst.
Two detector families:
  (a) single-channel detectors derived from the AIFilter v2 outputs:
        - deg5   : degraded (rho > theta_safe) for 5 consecutive samples
        - low10  : low_confidence (rho > theta_flag) for 10 consecutive
        - anom3  : anomaly_prob > 0.5 for 3 consecutive samples
  (b) 2-out-of-3 redundancy consistency monitor over three redundant sensors
      of the same variable (independent noise draws): channel i is flagged
      when |mu_i - median(other two)| > H = 0.04 FS for M = 5 consecutive
      samples; alarm when any channel is flagged while the other two agree
      within H (the two-out-of-three logic).
Outputs per seed: results/npp_fault_cases_seed{s}.csv
                  results/npp_fault_fa_seed{s}.csv
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import npp
import noise as NZ
from npp_v2 import V2Filter

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache_npp")
COND = "C2_white_0.03"
FAULTS = ["stuck", "drift", "bias_step", "noise_surge", "dropout", "spike_burst"]
TARGET_CH = ["tavg", "pzr_press", "pzr_level", "sg_level"]
ONSET = 300            # 30 s
N = 1200
H_RED = 0.04
M_RED = 5
RULES = {"deg5": ("degraded", 5), "low10": ("low_conf", 10), "anom3": ("anom", 3),
         "risk99_5": ("risk99", 5)}


DRIFT_SLOPE_PCT = 0.05          # main slow-drift rate, %FS/s (linear from 30 s)
DRIFT_SWEEP_PCT = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)   # %FS/s


def inject_fault(raw, ftype, seed, slope_pct=None):
    rng = np.random.default_rng(seed)
    y = np.asarray(raw, dtype=np.float64).copy()
    t0 = ONSET
    if ftype == "stuck":
        y[t0:] = y[t0 - 1]
    elif ftype == "drift":
        sl = DRIFT_SLOPE_PCT if slope_pct is None else float(slope_pct)
        y[t0:] += (sl / 100.0 / 10.0) * np.arange(len(y) - t0)   # per-sample at 10 Hz
    elif ftype == "bias_step":
        y[t0:] += 0.05                                  # +5 %FS
    elif ftype == "noise_surge":
        y[t0:] += rng.normal(0.0, 0.06, len(y) - t0)
    elif ftype == "dropout":
        y[t0:] = 0.0
    elif ftype == "spike_burst":
        # bursts of impulses (EMI-like) over 30 s, amplitude 0.10-0.25 FS
        t = t0
        while t < len(y):
            for k in range(int(rng.integers(3, 9))):
                if t + k < len(y):
                    y[t + k] += rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.25)
            t += int(rng.integers(15, 40))
    return y


def first_consec(flags, onset=0, k=1):
    """First index >= onset where flags stays True for k consecutive samples."""
    flags = np.asarray(flags, dtype=bool)
    run = 0
    for i in range(onset, len(flags)):
        if flags[i]:
            run += 1
            if run >= k:
                return i - k + 1
        else:
            run = 0
    return None


def alarm_episodes(flags, k):
    """Count alarm onset episodes of a k-consecutive debounced binary alarm."""
    a = np.asarray(flags, dtype=bool)
    out = np.zeros(len(a), dtype=bool)
    run = 0
    on = False
    for i in range(len(a)):
        run = run + 1 if a[i] else 0
        now = run >= k
        if now and not on:
            out[i] = True
        on = now
    return out


def main(seed):
    t_start = time.time()
    runs = npp.load_runs()
    split = npp.make_splits(runs, seed)
    v2 = V2Filter(seed)
    case_rows, fa_rows, drift_rows = [], [], []

    # ---------- fault-free single-channel false alarms (all conditions) ----
    from npp_transient_eval import stack_from_cache
    import json, pickle
    adir = os.path.join(ROOT, "module", f"artifacts_npp_seed{seed}")
    art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
    models = pickle.load(open(os.path.join(adir, "uncertainty_v2.pkl"), "rb"))
    # 99th-percentile risk threshold from fault-free calibration blocks
    risks_cal = []
    _rng = np.random.default_rng(9000 + seed)
    _fit_rids = sorted(int(v) for v in _rng.permutation(list(split["cal"]))[:4])
    for rid in _fit_rids:
        for ch in npp.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                blk = np.load(os.path.join(CACHE, f"cal_s{seed}_r{rid}_{ch}_{cond}.npz"))
                oc = stack_from_cache(seed, blk, art, models)
                risks_cal.append(oc["risk"][64:])
    theta99 = float(np.quantile(np.concatenate(risks_cal), 0.99))
    json.dump({"seed": seed, "theta99": theta99}, open(os.path.join(RES, f"npp_fault_theta99_seed{seed}.json"), "w"))
    print(f"[seed {seed}] theta99 risk={theta99:.4f} ({time.time()-t_start:.0f}s)", flush=True)
    for cond in NZ.COND_NAMES:
        block_hours = 0.0
        fa_stat = {r: [0, 0.0] for r in RULES}     # episodes, n_blocks
        for rid in split["test"]:
            for ch in npp.EVAL_CHANNELS:
                blk = np.load(os.path.join(CACHE, f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                o = stack_from_cache(seed, blk, art, models)
                flags = {"degraded": o["gate"]["degraded"],
                         "low_conf": o["gate"]["low_confidence"],
                         "anom": o["pa"] > 0.5, "risk99": o["risk"] > theta99}
                for rname, (key, k) in RULES.items():
                    ep = alarm_episodes(flags[key][64:], k)
                    fa_stat[rname][0] += int(ep.sum()); fa_stat[rname][1] += 1
        for rname, (key, k) in RULES.items():
            ep, nb = fa_stat[rname]
            fa_rows.append({"seed": seed, "family": "single_channel", "detector": rname,
                            "cond": cond, "blocks": nb, "episodes": ep,
                            "episode_rate_per_block": ep / nb,
                            "episodes_per_hour": ep / (nb * 120.0 / 3600.0),
                            "blocks_with_alarm": np.nan})
    print(f"[seed {seed}] FA single-channel done ({time.time()-t_start:.0f}s)", flush=True)

    # ---------- fault injection: single channel + 2oo3 ---------------------
    # healthy triplet estimates (3 independent noise draws) under C2
    base_raw, triple = {}, {}
    for rid in split["test"]:
        ref_run = runs[rid]["channels"]
        for ch in TARGET_CH:
            ref = ref_run[ch]
            raws = []
            mus = []
            for j, rep in enumerate((11, 12, 13)):
                raw, _ = NZ.observe(ref, COND, rid, ch, rep, base_seed=1234 + seed)
                out = v2.run(raw)
                raws.append(raw); mus.append(out["mt"])
            base_raw[(rid, ch)] = raws
            triple[(rid, ch)] = mus
            # redundancy FA on healthy triplets
            M3 = np.stack(mus)
            med_res = np.zeros_like(M3)
            for i in range(3):
                other = np.median(np.delete(M3, i, axis=0), axis=0)
                med_res[i] = np.abs(M3[i] - other)
            flag = med_res > H_RED
            # per-channel flag needs M_RED consecutive; system alarm when one
            # channel flagged and the other two agree within H_RED
            sysalarm = np.zeros(N, dtype=bool)
            for i in range(3):
                j, k = [x for x in range(3) if x != i]
                agree = np.abs(M3[j] - M3[k]) <= H_RED
                sysalarm |= (flag[i] & agree)
            # debounce system alarm M_RED consecutive
            kk = 0; tmp = np.zeros(N, bool)
            for t in range(N):
                kk = kk + 1 if sysalarm[t] else 0
                if kk >= M_RED:
                    tmp[t] = True
            ep = alarm_episodes(tmp[64:], 1).sum()
            fa_rows.append({"seed": seed, "family": "2oo3", "detector": "redundancy_2oo3",
                            "cond": COND, "blocks": 1, "episodes": int(ep),
                            "episode_rate_per_block": float(ep),
                            "episodes_per_hour": float(ep) / (120.0 / 3600.0),
                            "blocks_with_alarm": int(ep > 0)})
    # aggregate per-block FA for 2oo3 as separate summary rows later

    for rid in split["test"]:
        run = runs[rid]; ref_run = run["channels"]
        for ch in TARGET_CH:
            ref = ref_run[ch]
            mus_h = triple[(rid, ch)]
            for fi, ftype in enumerate(FAULTS):
                raw_h = base_raw[(rid, ch)][2]
                raw_f = inject_fault(raw_h, ftype, seed=1000 + seed * 100 + rid * 7 + fi)
                out = v2.run(raw_f)
                # single-channel alarms
                flags = {"degraded": out["degraded"], "low_conf": out["low_confidence"],
                         "anom": out["anomaly_prob"] > 0.5, "risk99": out["risk"] > theta99}
                rec = {"seed": seed, "run": rid, "type": run["type"], "channel": ch,
                       "fault": ftype, "onset": ONSET * 0.1, "theta99": theta99}
                any_det = False
                for rname, (key, k) in RULES.items():
                    ia = first_consec(flags[key], onset=ONSET, k=k)
                    det = ia is not None
                    rec[f"single_{rname}_det"] = int(det)
                    rec[f"single_{rname}_delay"] = (ia - ONSET) * 0.1 if det else np.nan
                # redundancy detector using faulty channel as member 1 (B)
                M3 = np.stack([mus_h[0], out["mt"], mus_h[2]])
                dets, delays = [], []
                # system alarm: any flagged channel + other two agree
                flag_t = np.zeros(N, dtype=bool)
                for i in range(3):
                    j, k = [x for x in range(3) if x != i]
                    res = np.abs(M3[i] - np.median(M3[[j, k]], axis=0)) > H_RED
                    agree = np.abs(M3[j] - M3[k]) <= H_RED
                    flag_t |= (res & agree)
                kk = 0; alarm = np.zeros(N, bool)
                for t in range(N):
                    kk = kk + 1 if flag_t[t] else 0
                    if kk >= M_RED:
                        alarm[t] = True
                ia = first_consec(alarm, onset=ONSET, k=1)
                rec["red_det"] = int(ia is not None)
                rec["red_delay"] = (ia - ONSET) * 0.1 if ia is not None else np.nan
                # multi-channel single-channel alarm: any of the three single-channel deg5
                case_rows.append(rec)
                # ---------------- slow-drift slope sweep ------------------
                for sp in DRIFT_SWEEP_PCT:
                    raw_d = inject_fault(raw_h, "drift", seed=900 + seed * 100 + rid * 7 + fi, slope_pct=sp)
                    od = v2.run(raw_d)
                    flagsd = {"degraded": od["degraded"], "low_conf": od["low_confidence"],
                              "anom": od["anomaly_prob"] > 0.5, "risk99": od["risk"] > theta99}
                    recd = {"seed": seed, "run": rid, "type": run["type"], "channel": ch,
                            "slope_pct_per_s": sp, "theta99": theta99}
                    for rname, (key, k) in RULES.items():
                        ia = first_consec(flagsd[key], onset=ONSET, k=k)
                        recd[f"single_{rname}_det"] = int(ia is not None)
                        recd[f"single_{rname}_delay"] = (ia - ONSET) * 0.1 if ia is not None else np.nan
                    M3d = np.stack([mus_h[0], od["mt"], mus_h[2]])
                    flag_td = np.zeros(N, dtype=bool)
                    for i in range(3):
                        j, k = [x for x in range(3) if x != i]
                        res = np.abs(M3d[i] - np.median(M3d[[j, k]], axis=0)) > H_RED
                        agree = np.abs(M3d[j] - M3d[k]) <= H_RED
                        flag_td |= (res & agree)
                    kk = 0; alarmd = np.zeros(N, bool)
                    for t in range(N):
                        kk = kk + 1 if flag_td[t] else 0
                        if kk >= M_RED:
                            alarmd[t] = True
                    iad = first_consec(alarmd, onset=ONSET, k=1)
                    recd["red_det"] = int(iad is not None)
                    recd["red_delay"] = (iad - ONSET) * 0.1 if iad is not None else np.nan
                    drift_rows.append(recd)
        print(f"[seed {seed}] run {rid} done ({time.time()-t_start:.0f}s)", flush=True)
    pd.DataFrame(case_rows).to_csv(os.path.join(RES, f"npp_fault_cases_seed{seed}.csv"), index=False)
    pd.DataFrame(fa_rows).to_csv(os.path.join(RES, f"npp_fault_fa_seed{seed}.csv"), index=False)
    pd.DataFrame(drift_rows).to_csv(os.path.join(RES, f"npp_drift_sweep_seed{seed}.csv"), index=False)
    print(f"[seed {seed}] done ({time.time()-t_start:.0f}s)", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
