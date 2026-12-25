"""Run-level statistics (v3): accounts for within-run dependence.

Reviewer point 9: the 576 blocks come from the same set of runs (different
seeds / channels / noise conditions), so block-level Wilcoxon p-values are
optimistic.  Here the statistical unit is the RUN (seed, run): channels are
averaged first, then
  * condition-wise paired Wilcoxon over the 24 run units (3 seeds x 8 runs);
  * overall paired comparison over the 192 run-condition units, with Holm
    correction across baselines and a hierarchical cluster bootstrap that
    resamples the 24 runs (with all their conditions) 2000 times.

Outputs:
  results/bench_all_pur1_v3.csv
  results/tables_v3/table3_stats_runlevel.csv
  results/tables_v3/table3b_stats_overall_runlevel.csv
  results/tables_v3/table2_main_pur1_v3.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pur1
import noise as NZ
import metrics as M
import aggregate_results as AR

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
TAB = os.path.join(RES, "tables_v3")
os.makedirs(TAB, exist_ok=True)
SEEDS = (0, 1, 2)
CONDS = list(NZ.COND_NAMES)
NBOOT = 2000


def build_bench():
    runs = pur1.load_runs()
    classical = pd.read_csv(os.path.join(RES, "bench_classical_pur1.csv"))
    ai = AR.collect_ai_main(runs)
    shr = pd.concat([pd.read_csv(os.path.join(RES, f"shrink_eval_seed{s}.csv")) for s in SEEDS], ignore_index=True)
    shr["method"] = "AIFilter-v2-shrunk"
    parts = [classical, ai, shr]
    for arch in ("tcn", "gru", "dae"):
        for sd in SEEDS:
            fp = os.path.join(RES, f"bench_learn_pur1_{arch}_seed{sd}.csv")
            df = pd.read_csv(fp)
            for sfx, tag in (("shrunk", f"{arch.upper()}-v2-shrunk"), ("ensemble", f"{arch.upper()}-ensemble")):
                d2 = df[["seed", "run", "channel", "cond"]].copy()
                d2["method"] = tag
                d2["rmse"] = df[f"rmse_{sfx}"]
                parts.append(d2)
    kal = pd.concat([pd.read_csv(os.path.join(RES, f"bench_kalman_shrink_pur1_seed{s}.csv")) for s in SEEDS],
                    ignore_index=True)
    kal["method"] = "Kalman-CV+shrink"
    parts.append(kal[["seed", "run", "channel", "cond", "method", "rmse"]])
    bench = pd.concat(parts, ignore_index=True)
    bench.to_csv(os.path.join(RES, "bench_all_pur1_v3.csv"), index=False)
    return bench


def main():
    bench = build_bench()
    order = ["Raw", "MA(13)", "EMA(0.12)", "Butterworth(0.5Hz)", "Median(9)", "Savitzky-Golay(11,2)",
             "Kalman-CV", "Kalman-Huber", "Kalman-Adaptive", "Kalman-CV+shrink",
             "TCN-ensemble", "GRU-ensemble", "DAE-ensemble",
             "TCN-v2-shrunk", "GRU-v2-shrunk", "DAE-v2-shrunk", "AIFilter-ensemble", "AIFilter-v2-shrunk"]
    # main table (same layout as before)
    t2 = []
    for cond in CONDS:
        for m in order:
            d = bench[(bench["cond"] == cond) & (bench["method"] == m)]
            if len(d) == 0:
                continue
            t2.append({"cond": cond, "method": m, "n_blocks": len(d),
                       "rmse_mean": d["rmse"].mean(), "rmse_std": d["rmse"].std(ddof=0),
                       "rmse_median": d["rmse"].median()})
    pd.DataFrame(t2).to_csv(os.path.join(TAB, "table2_main_pur1_v3.csv"), index=False)

    base_methods = [m for m in order if m not in ("Raw", "AIFilter-ensemble", "AIFilter-v2-shrunk")]
    # run-level aggregation: (seed, run) x cond, mean over channels
    unit = bench.groupby(["method", "cond", "seed", "run"])["rmse"].mean().reset_index()

    rows = []
    for ai_method in ("AIFilter-v2-shrunk", "AIFilter-ensemble"):
        for cond in CONDS:
            a = unit[(unit["method"] == ai_method) & (unit["cond"] == cond)].set_index(["seed", "run"])["rmse"]
            recs, ps = [], []
            for m in base_methods:
                b = unit[(unit["method"] == m) & (unit["cond"] == cond)].set_index(["seed", "run"])["rmse"]
                common = a.index.intersection(b.index)
                av, bv = a.loc[common].values, b.loc[common].values
                w = M.paired_wilcoxon(av, bv)
                recs.append({"ai_method": ai_method, "cond": cond, "baseline": m, "n_runs": len(common),
                             "ai_mean": float(av.mean()), "base_mean": float(bv.mean()),
                             "median_diff": float(np.median(av - bv)),
                             "win_rate_run": float(np.mean(av < bv)), "p_raw": w["p"]})
                ps.append(w["p"])
            adj = M.holm(ps)
            for rc, pv in zip(recs, adj):
                rc["p_holm"] = float(pv)
                rc["significant_05"] = bool(pv < 0.05)
                rows.append(rc)
    t3 = pd.DataFrame(rows)
    t3.to_csv(os.path.join(TAB, "table3_stats_runlevel.csv"), index=False)

    # overall: 192 run-condition units + cluster bootstrap over 24 runs
    rng = np.random.default_rng(20261222)
    clusters = unit[["seed", "run"]].drop_duplicates().reset_index(drop=True)
    cidx = {(int(r.seed), int(r.run)): i for i, r in clusters.iterrows()}
    ncl = len(clusters)
    unit["cid"] = [cidx[(int(s), int(r))] for s, r in zip(unit["seed"], unit["run"])]
    boot_idx = rng.integers(0, ncl, size=(NBOOT, ncl))
    overall = []
    for ai_method in ("AIFilter-v2-shrunk", "AIFilter-ensemble"):
        a = unit[unit["method"] == ai_method].set_index(["cond", "seed", "run"])["rmse"]
        recs, ps, pboots = [], [], []
        for m in base_methods:
            b = unit[unit["method"] == m].set_index(["cond", "seed", "run"])["rmse"]
            common = a.index.intersection(b.index)
            av, bv = a.loc[common].values, b.loc[common].values
            w = M.paired_wilcoxon(av, bv)
            diff = av - bv
            # cluster bootstrap over cid
            cid = np.array([cidx[(int(s), int(r))] for _, s, r in common])
            per_cl = np.array([diff[cid == c].mean() for c in range(ncl)])
            bm = per_cl[boot_idx].mean(axis=1)
            ci_lo, ci_hi = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
            p_boot = 2 * min(float((bm >= 0).mean()), float((bm <= 0).mean()))
            recs.append({"ai_method": ai_method, "baseline": m, "n_run_cond": len(common),
                         "ai_mean": float(av.mean()), "base_mean": float(bv.mean()),
                         "median_diff": float(np.median(diff)), "win_rate_runcond": float(np.mean(av < bv)),
                         "p_wilcox_runcond": w["p"], "boot_ci_low": ci_lo, "boot_ci_high": ci_hi,
                         "p_boot": float(p_boot)})
            ps.append(w["p"]); pboots.append(p_boot)
        adj = M.holm(ps)
        for rc, pv in zip(recs, adj):
            rc["p_holm_wilcox"] = float(pv)
            overall.append(rc)
    t3b = pd.DataFrame(overall)
    t3b.to_csv(os.path.join(TAB, "table3b_stats_overall_runlevel.csv"), index=False)
    print(t3b[t3b.ai_method == "AIFilter-v2-shrunk"][["baseline", "ai_mean", "base_mean", "median_diff",
                                                      "win_rate_runcond", "p_holm_wilcox", "p_boot"]].round(5).to_string())
    sig = t3[(t3.ai_method == "AIFilter-v2-shrunk") & (t3.p_holm < 0.05) & (t3.win_rate_run > 0.5)]
    print("run-level sig & better:", len(sig), "of", len(t3[t3.ai_method == "AIFilter-v2-shrunk"]))


if __name__ == "__main__":
    main()
