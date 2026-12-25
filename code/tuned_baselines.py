# -*- coding: utf-8 -*-
"""Tuned classical baselines (reviewer B2) + comparison with AIFilter-v2-shrunk.

For every seed the classical filter hyper-parameters are selected on the 4 FIT
calibration runs (same runs used to fit the shrinkage weights and risk models)
by minimising pooled post-warm-up MSE over all 3 eval channels x 8 noise
conditions.  The selected parameters are then frozen and evaluated on the 8
test runs of that seed.

Grids
  MA      window w in {3,5,7,9,11,13,17,21,25,33,41}
  EMA     alpha in {0.02,0.03,0.05,0.08,0.12,0.18,0.25,0.35,0.5}
  Butter  cutoff in {0.1,0.2,0.3,0.5,0.8,1.2,1.8,2.5} Hz (fs=10)
  Median  w in {3,5,7,9,11,15,21}
  SG      (w,poly) in {5,7,9,11,15,21,31} x {2,3}, w>poly
  Kalman  q in {1e-6,1e-5,1e-4,1e-3,1e-2}, r in {1e-3,1e-2,1e-1,1}
          (grid searched on 2000-sample windows of nfd-1-cps fit blocks)

Outputs
  results/bench_tuned_pur1.csv
  results/tables_v6/v6_tuned_params.csv
  results/tables_v6/v6_tuned_stats.csv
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
import baselines as B
import metrics as M

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
TV6 = os.path.join(RES, "tables_v6")
os.makedirs(TV6, exist_ok=True)
SEEDS = (0, 1, 2)
WARM = 64


def make_obs(runs, split, seed):
    fit_runs = json.load(open(os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}",
                                           "calibration_v2.json"), encoding="utf-8"))["fit_runs"]
    fit_blocks = []
    for rid in fit_runs:
        for ch in D.EVAL_CHANNELS:
            ref = runs[rid]["channels"][ch]
            for cond in NZ.COND_NAMES:
                raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=1234 + seed)
                fit_blocks.append((raw, ref))
    return fit_runs, fit_blocks


def sse(fn, blocks, param):
    tot = 0.0; n = 0
    for raw, ref in blocks:
        p = fn(raw, *param) if isinstance(param, tuple) else fn(raw, param)
        e = p[WARM:] - ref[WARM:]
        tot += float(np.sum(e * e)); n += len(e)
    return tot / n, n


def main():
    runs = D.load_runs()
    all_rows = []
    param_rows = []
    t0 = time.time()
    for seed in SEEDS:
        split = D.make_splits(runs, seed)
        fit_runs, fit_blocks = make_obs(runs, split, seed)
        print(f"[seed {seed}] fit blocks {len(fit_blocks)} ({time.time()-t0:.0f}s)", flush=True)
        # --- vectorised filter grids
        best = {}
        cand = []
        for w in (3, 5, 7, 9, 11, 13, 17, 21, 25, 33, 41):
            cand.append(("MA(w)", B.moving_average, w, {"w": w}))
        for a in (0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5):
            cand.append(("EMA(a)", B.ema, a, {"alpha": a}))
        for c in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 1.8, 2.5):
            cand.append(("Butter(c)", B.butterworth, c, {"cutoff": c}))
        for w in (3, 5, 7, 9, 11, 15, 21):
            cand.append(("Median(w)", B.median_causal, w, {"w": w}))
        for w in (5, 7, 9, 11, 15, 21, 31):
            for poly in (2, 3):
                if w > poly + 1:
                    cand.append(("SG(w,p)", B.savgol_causal, (w, poly), {"w": w, "poly": poly}))
        for nm, fn, prm, meta in cand:
            mse, n = sse(fn, fit_blocks, prm)
            if nm not in best or mse < best[nm][0]:
                best[nm] = (mse, meta)
        # Kalman grid on nfd-1-cps 2000-sample windows
        sub = []
        for rid in fit_runs:
            ref = runs[rid]["channels"]["nfd-1-cps"]
            for cond in NZ.COND_NAMES:
                raw, _ = NZ.observe(ref, cond, rid, "nfd-1-cps", 0, base_seed=1234 + seed)
                seg = raw[:2200].copy(); rseg = ref[:2200]
                sub.append((seg, rseg))
        kbest = None
        for q in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            for r in (1e-3, 1e-2, 1e-1, 1.0):
                tot = 0.0; n = 0
                for raw, ref in sub:
                    p = B.kalman_fixed(raw, q=q, r=r)
                    e = p[WARM:] - ref[WARM:]
                    tot += float(np.sum(e * e)); n += len(e)
                if kbest is None or tot / n < kbest[0]:
                    kbest = (tot / n, {"q": q, "r": r})
        best["Kalman-CV"] = kbest
        for nm, (mse, meta) in best.items():
            param_rows.append({"seed": seed, "method": nm + "(tuned)", "fit_rmse": float(np.sqrt(mse)), **meta})
        print(f"[seed {seed}] grids done ({time.time()-t0:.0f}s):", {k: round(float(np.sqrt(v[0])), 5) for k, v in best.items()}, flush=True)

        # --- evaluate tuned filters on test blocks
        kw = {"MA(w)": ("MA(tuned)", B.moving_average, best["MA(w)"][1]["w"]),
              "EMA(a)": ("EMA(tuned)", B.ema, best["EMA(a)"][1]["alpha"]),
              "Butter(c)": ("Butterworth(tuned)", B.butterworth, best["Butter(c)"][1]["cutoff"]),
              "Median(w)": ("Median(tuned)", B.median_causal, best["Median(w)"][1]["w"]),
              "SG(w,p)": ("Savitzky-Golay(tuned)", B.savgol_causal,
                          (best["SG(w,p)"][1]["w"], best["SG(w,p)"][1]["poly"]))}
        for rid in split["test"]:
            for ch in D.EVAL_CHANNELS:
                ref = runs[rid]["channels"][ch]
                for cond in NZ.COND_NAMES:
                    raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=1234 + seed)
                    for nm, fn, prm in kw.values():
                        p = fn(raw, prm) if not isinstance(prm, tuple) else fn(raw, *prm)
                        e = p[WARM:] - ref[WARM:]
                        all_rows.append({"seed": seed, "run": rid, "channel": ch, "cond": cond,
                                         "method": nm, "rmse": float(np.sqrt(np.mean(e * e)))})
                    km = best["Kalman-CV"][1]
                    p = B.kalman_fixed(raw, q=km["q"], r=km["r"])
                    e = p[WARM:] - ref[WARM:]
                    all_rows.append({"seed": seed, "run": rid, "channel": ch, "cond": cond,
                                     "method": "Kalman-CV(tuned)", "rmse": float(np.sqrt(np.mean(e * e)))})
        print(f"[seed {seed}] test eval done ({time.time()-t0:.0f}s)", flush=True)

    td = pd.DataFrame(all_rows)
    td.to_csv(os.path.join(RES, "bench_tuned_pur1.csv"), index=False)
    pd.DataFrame(param_rows).to_csv(os.path.join(TV6, "v6_tuned_params.csv"), index=False)

    # --- compare with AIFilter-v2-shrunk (run-level n=13)
    bench = pd.read_csv(os.path.join(RES, "bench_all_pur1_v3.csv"))
    ai = bench[bench.method == "AIFilter-v2-shrunk"][["seed", "run", "channel", "cond", "rmse"]].copy()
    ai["method"] = "AIFilter-v2-shrunk"
    long = pd.concat([ai, td], ignore_index=True)
    rows = []
    for m, g in td.groupby("method"):
        b = long[long.method == m].groupby(["run", "seed"])["rmse"].mean().groupby("run").mean()
        a = long[long.method == "AIFilter-v2-shrunk"].groupby(["run", "seed"])["rmse"].mean().groupby("run").mean()
        common = a.index.intersection(b.index)
        av, bv = a.loc[common].values, b.loc[common].values
        w = M.paired_wilcoxon(av, bv)
        rows.append({"method": m, "n_runs": int(len(common)),
                     "ai_mean": float(av.mean()), "base_mean": float(bv.mean()),
                     "mean_diff": float(np.mean(av - bv)),
                     "median_diff": float(np.median(av - bv)),
                     "win_rate": float(np.mean(av < bv)), "p_wilcox": float(w["p"]),
                     "pooled_ai": float(ai.groupby("method").rmse.mean().iloc[0]),
                     "pooled_base": float(g.rmse.mean())})
    st = pd.DataFrame(rows)
    st["p_holm"] = M.holm(st.p_wilcox.values)
    st.to_csv(os.path.join(TV6, "v6_tuned_stats.csv"), index=False)
    print(st.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
