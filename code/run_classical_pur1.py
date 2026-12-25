"""Evaluate causal classical baselines on the PUR-1 semi-synthetic benchmark.

Output: results/bench_classical_pur1.csv  (one row per seed x run x channel x
condition x method with error and excursion-alarm metrics).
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

import pur1
import noise as NZ
import baselines as B
import metrics as M

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
SEEDS = (0, 1, 2)


def channel_thresholds(runs, split):
    thr = {}
    for ch in pur1.EVAL_CHANNELS:
        v = np.concatenate([runs[i]["channels"][ch] for i in split["train"]])
        thr[ch] = float(np.quantile(v, 0.95))
    return thr


def main():
    runs = pur1.load_runs()
    rows = []
    for seed in SEEDS:
        split = pur1.make_splits(runs, seed)
        thr = channel_thresholds(runs, split)
        print(f"seed {seed} alarm thresholds {thr}", flush=True)
        for rid in split["test"]:
            r = runs[rid]
            for ch in pur1.EVAL_CHANNELS:
                ref = r["channels"][ch]
                for cond in NZ.COND_NAMES:
                    raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=1234 + seed)
                    ref_state = NZ.reference_alarm(ref, thr[ch])
                    for name, fn in B.BASELINES.items():
                        t0 = time.perf_counter()
                        pred = fn(raw)
                        dt = (time.perf_counter() - t0) * 1000.0 / len(raw)
                        e = M.error_metrics(pred, ref, raw, warmup=64)
                        a = M.alarm_metrics(pred, ref_state, warmup=64, thr=thr[ch])
                        rows.append({"seed": seed, "run": rid, "channel": ch,
                                     "cond": cond, "method": name,
                                     "ms_per_step": dt, **e, **a})
        print(f"seed {seed} done ({len(rows)} rows)", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    df.to_csv(os.path.join(RES, "bench_classical_pur1.csv"), index=False)
    print(df.groupby(["cond", "method"])["rmse"].mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
