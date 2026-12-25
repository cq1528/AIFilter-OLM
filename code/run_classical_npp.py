"""Evaluate causal classical baselines on the NPP simulator test blocks."""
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
import baselines as B
import metrics as M

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")


def main():
    runs = npp.load_runs()
    rows = []
    for seed in (0, 1, 2):
        split = npp.make_splits(runs, seed)
        for rid in split["test"]:
            r = runs[rid]
            for ch in npp.EVAL_CHANNELS:
                ref = r["channels"][ch]
                for cond in NZ.COND_NAMES:
                    raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=1234 + seed)
                    for name, fn in B.BASELINES.items():
                        t0 = time.perf_counter()
                        pred = fn(raw)
                        dt = (time.perf_counter() - t0) * 1000.0 / len(raw)
                        e = M.error_metrics(pred, ref, raw, warmup=64)
                        rows.append({"seed": seed, "run": rid, "channel": ch, "cond": cond,
                                     "type": r["type"], "method": name,
                                     "ms_per_step": dt, **e})
        print(f"[npp classical] seed {seed} done ({len(rows)} rows)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "bench_classical_npp.csv"), index=False)
    print(df.groupby(["cond", "method"])["rmse"].mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
