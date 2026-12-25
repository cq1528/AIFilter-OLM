# -*- coding: utf-8 -*-
"""Continuous (non-reset) streaming ACI control (reviewer B5).

conformal_v4.py resets the ACI level a_t at every test block, which does not
match the online streaming deployment of the filter and cannot be justified
by the long-run average coverage guarantee of Gibbs & Candes (2021).  This
script runs ACI continuously over all 192 test blocks of one seed in a fixed
stream order (run -> channel -> condition), without resetting a_t between
blocks.  The calibration quantile function is the same empirical quantile
function of the 109,056 calibration scores as in conformal_v4.

Outputs
  results/conformal_v5_blocks.csv   per-block coverage/width for aci_stream
  results/tables_v6/v6_aci_stream_summary.csv
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pur1 as D
import noise as NZ
import uncertainty_v2 as U2

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
TV6 = os.path.join(RES, "tables_v6")
os.makedirs(TV6, exist_ok=True)
WARM = 64; C0 = 0.002; ALPHAS = (0.10, 0.05, 0.01); GAMMA = 0.01


def main(seeds=(0, 1, 2)):
    rows = []
    for seed in seeds:
        t0 = time.time()
        art = json.load(open(os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}",
                                          "calibration_v2.json"), encoding="utf-8"))
        shrink = {"theta": art["shrinkage"]["theta"], "lam": art["shrinkage"]["lam"]}
        s_cal = []
        for rid in art["conformal_runs"]:
            for ch in D.EVAL_CHANNELS:
                for cond in NZ.COND_NAMES:
                    b = np.load(os.path.join(RES, "cache", f"cal_s{seed}_r{rid}_{ch}_{cond}.npz"))
                    raw = b["raw"].astype(np.float64); ref = b["ref"].astype(np.float64)
                    mu = b["estimate"].astype(np.float64); sg = b["uncertainty"].astype(np.float64)
                    pa = b["anomaly_prob"].astype(np.float64); rp = b["repair_applied"].astype(np.float64)
                    _, _, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, shrink)
                    s_cal.append(np.abs(mt[WARM:] - ref[WARM:]) / (sg[WARM:] + C0))
        s_sorted = np.sort(np.concatenate(s_cal)); ncs = len(s_sorted)

        def qfun(level):
            if level <= 0: return 0.0
            if level >= 1: return float(s_sorted[-1])
            pos = level * (ncs - 1); i0 = int(np.floor(pos)); f = pos - i0
            return float(s_sorted[i0] + f * (s_sorted[min(i0 + 1, ncs - 1)] - s_sorted[i0]))

        runs = D.load_runs(); split = D.make_splits(runs, seed)
        test_runs = sorted(int(v) for v in split["test"])
        # stream blocks in run -> channel -> condition order
        blocks = []
        for rid in test_runs:
            for ch in D.EVAL_CHANNELS:
                for cond in NZ.COND_NAMES:
                    b = np.load(os.path.join(RES, "cache", f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                    raw = b["raw"].astype(np.float64); ref = b["ref"].astype(np.float64)
                    mu = b["estimate"].astype(np.float64); sg = b["uncertainty"].astype(np.float64)
                    pa = b["anomaly_prob"].astype(np.float64); rp = b["repair_applied"].astype(np.float64)
                    _, _, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, shrink)
                    s = np.abs(mt[WARM:] - ref[WARM:]) / (sg[WARM:] + C0)
                    blocks.append((rid, ch, cond, s, float(np.mean(sg[WARM:] + C0))))
        for alpha in ALPHAS:
            lvl = 1.0 - alpha; a_t = alpha
            for rid, ch, cond, s, scale in blocks:
                hits = 0; widths = 0.0
                for sv in s:
                    q_t = qfun(1.0 - a_t)
                    miss = sv > q_t
                    if not miss: hits += 1
                    a_t = min(0.5, max(0.002, a_t + GAMMA * (alpha - (1.0 if miss else 0.0))))
                    widths += 2 * q_t
                cov = hits / len(s)
                rows.append({"seed": seed, "run": rid, "channel": ch, "cond": cond,
                             "method": "aci_stream", "alpha": alpha, "coverage": cov,
                             "mean_width": widths / len(s) * scale, "n": len(s),
                             "block_pass": bool(cov >= lvl), "a_final": a_t})
        print(f"[seed {seed}] stream ACI done {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "conformal_v5_blocks.csv"), index=False)
    out = (df.groupby(["alpha", "cond"])
             .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                  width_mean=("mean_width", "mean"), block_pass_rate=("block_pass", "mean"),
                  n_blocks=("coverage", "size")).reset_index())
    alla = df.groupby("alpha").agg(coverage_mean=("coverage", "mean"),
                                   coverage_std=("coverage", "std"),
                                   width_mean=("mean_width", "mean"),
                                   block_pass_rate=("block_pass", "mean"),
                                   n_blocks=("coverage", "size")).reset_index()
    alla["cond"] = "ALL"
    out = pd.concat([out, alla[out.columns]], ignore_index=True)
    out.to_csv(os.path.join(TV6, "v6_aci_stream_summary.csv"), index=False)
    print(out[out.cond == "ALL"].round(3).to_string(index=False))
    print(out[(out.alpha == 0.05) & (out.cond != "ALL")].round(3).to_string(index=False))


if __name__ == "__main__":
    main(tuple(int(a) for a in sys.argv[1:]) or (0, 1, 2))
