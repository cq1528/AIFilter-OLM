# -*- coding: utf-8 -*-
"""Re-tune the Kalman-CV baseline on FULL fit blocks (nfd-1-cps, all 8 cond)."""
from __future__ import annotations

import json
import os
import sys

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
WARM = 64


def main():
    runs = D.load_runs()
    td = pd.read_csv(os.path.join(RES, "bench_tuned_pur1.csv"))
    td = td[td.method != "Kalman-CV(tuned)"].copy()
    pr = pd.read_csv(os.path.join(TV6, "v6_tuned_params.csv"))
    pr = pr[pr.method != "Kalman-CV(tuned)"].copy()
    new_rows, new_params = [], []
    for seed in (0, 1, 2):
        split = D.make_splits(runs, seed)
        fit_runs = json.load(open(os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}",
                                               "calibration_v2.json"), encoding="utf-8"))["fit_runs"]
        blocks = []
        for rid in fit_runs:
            for ch in D.EVAL_CHANNELS:
                ref = runs[rid]["channels"][ch]
                for cond in NZ.COND_NAMES:
                    raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=1234 + seed)
                    blocks.append((raw, ref))
        best = None
        for q in (1e-5, 1e-4, 1e-3):
            for r in (1e-2, 1e-1, 1.0):
                sse = 0.0; n = 0
                for raw, ref in blocks:
                    p = B.kalman_fixed(raw, q=q, r=r)
                    e = p[WARM:] - ref[WARM:]
                    sse += float(np.sum(e * e)); n += len(e)
                if best is None or sse / n < best[0]:
                    best = (sse / n, q, r)
        print(f"seed {seed} Kalman fit rmse={np.sqrt(best[0]):.5f} q={best[1]:.0e} r={best[2]}", flush=True)
        new_params.append({"seed": seed, "method": "Kalman-CV(tuned)", "fit_rmse": float(np.sqrt(best[0])),
                           "q": best[1], "r": best[2]})
        q, r = best[1], best[2]
        for rid in split["test"]:
            for ch in D.EVAL_CHANNELS:
                ref = runs[rid]["channels"][ch]
                for cond in NZ.COND_NAMES:
                    raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=1234 + seed)
                    p = B.kalman_fixed(raw, q=q, r=r)
                    e = p[WARM:] - ref[WARM:]
                    new_rows.append({"seed": seed, "run": rid, "channel": ch, "cond": cond,
                                     "method": "Kalman-CV(tuned)", "rmse": float(np.sqrt(np.mean(e * e)))})
    td = pd.concat([td, pd.DataFrame(new_rows)], ignore_index=True)
    td.to_csv(os.path.join(RES, "bench_tuned_pur1.csv"), index=False)
    pr = pd.concat([pr, pd.DataFrame(new_params)], ignore_index=True)
    pr.to_csv(os.path.join(TV6, "v6_tuned_params.csv"), index=False)

    # recompute stats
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
        rows.append({"method": m, "n_runs": int(len(common)), "ai_mean": float(av.mean()),
                     "base_mean": float(bv.mean()), "mean_diff": float(np.mean(av - bv)),
                     "median_diff": float(np.median(av - bv)), "win_rate": float(np.mean(av < bv)),
                     "p_wilcox": float(w["p"]),
                     "pooled_ai": float(ai.rmse.mean()), "pooled_base": float(g.rmse.mean())})
    st = pd.DataFrame(rows); st["p_holm"] = M.holm(st.p_wilcox.values)
    st.to_csv(os.path.join(TV6, "v6_tuned_stats.csv"), index=False)
    print(st.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
