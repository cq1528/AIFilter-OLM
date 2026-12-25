"""Structural ablations of the retrained AIFilter on the PUR-1 benchmark
(conditions C2_W0.03 and C7_composite, 3 seeds x 8 runs x 3 channels).

Variants (all without safety gate, to isolate the denoising backbone):
  full_ungated  - 5-member ensemble + anomaly repair (from cache)
  single_member - 1 member + anomaly repair (no ensemble dispersion)
  no_repair     - 5-member ensemble without anomaly repair
Output: results/ablation_pur1.csv
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pur1
import noise as NZ
import metrics as M
from fastfilter import FastStreamingFilter, load_members

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache")
CONDS = ["C2_white_0.03", "C7_composite_severe"]
SEEDS = (0, 1, 2)


def main():
    runs = pur1.load_runs()
    rows = []
    for seed in SEEDS:
        split = pur1.make_splits(runs, seed)
        members = load_members(os.path.join(ROOT, "module", f"models_pur1_seed{seed}"), 5)
        f_single = FastStreamingFilter([members[0]], theta_flag=1e9, theta_safe=1e9)
        f_norep = FastStreamingFilter(members, use_repair=False, use_degradation=False)
        for rid in split["test"]:
            r = runs[rid]
            for ch in pur1.EVAL_CHANNELS:
                ref = r["channels"][ch]
                for cond in CONDS:
                    raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=1234 + seed)
                    key = {"seed": seed, "run": rid, "channel": ch, "cond": cond}
                    # full ungated from cache
                    b = np.load(os.path.join(CACHE, f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                    est = b["estimate"].astype(np.float64)
                    rows.append({**key, "variant": "full_ungated",
                                 "ms_per_step": float(b["ms_per_step"]),
                                 **M.error_metrics(est, ref, raw, 64)})
                    t0 = time.perf_counter()
                    v = f_single.filter_sequence(raw)["value"]
                    ms = (time.perf_counter() - t0) * 1000 / len(raw)
                    rows.append({**key, "variant": "single_member", "ms_per_step": ms,
                                 **M.error_metrics(v, ref, raw, 64)})
                    t0 = time.perf_counter()
                    v = f_norep.filter_sequence(raw)["value"]
                    ms = (time.perf_counter() - t0) * 1000 / len(raw)
                    rows.append({**key, "variant": "no_repair", "ms_per_step": ms,
                                 **M.error_metrics(v, ref, raw, 64)})
        print(f"seed {seed} ablations done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "ablation_pur1.csv"), index=False)
    print(df.groupby(["cond", "variant"])[["rmse", "snr_gain_db"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
