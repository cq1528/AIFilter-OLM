# -*- coding: utf-8 -*-
"""Exact per-block false-alarm share for single-channel rules (reviewer B8).

Replaces the Poisson approximation 1-exp(-episodes/blocks) of Table S8b by
the measured fraction of test blocks with at least one debounced alarm
episode, recomputed from the cached NPP test blocks with the same rule
definitions as npp_fault_eval.py.

Output: results/tables_v6/v6_fault_fa_actual.csv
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
import noise as NZ
import uncertainty_v2 as U2
import npp_transient_eval as T
from npp_fault_eval import alarm_episodes, RULES

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache_npp")
TV6 = os.path.join(RES, "tables_v6")
os.makedirs(TV6, exist_ok=True)


def main():
    rows = []
    for seed in (0, 1, 2):
        adir = os.path.join(ROOT, "module", f"artifacts_npp_seed{seed}")
        art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
        models = pickle.load(open(os.path.join(adir, "uncertainty_v2.pkl"), "rb"))
        th99 = json.load(open(os.path.join(RES, f"npp_fault_theta99_seed{seed}.json")))["theta99"]
        split = npp.make_splits(npp.load_runs(), seed)
        for cond in NZ.COND_NAMES:
            cnt = {r: 0 for r in RULES}; nb = 0
            for rid in split["test"]:
                for ch in npp.EVAL_CHANNELS:
                    blk = np.load(os.path.join(CACHE, f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                    o = T.stack_from_cache(seed, blk, art, models)
                    flags = {"degraded": o["gate"]["degraded"], "low_conf": o["gate"]["low_confidence"],
                             "anom": o["pa"] > 0.5, "risk99": o["risk"] > th99}
                    nb += 1
                    for rname, (key, k) in RULES.items():
                        if alarm_episodes(flags[key][64:], k).sum() > 0:
                            cnt[rname] += 1
            for rname in RULES:
                rows.append({"seed": seed, "cond": cond, "detector": rname, "blocks": nb,
                             "blocks_with_alarm": cnt[rname]})
        print("seed", seed, "done", flush=True)
    df = pd.DataFrame(rows)
    g = df.groupby(["cond", "detector"]).agg(blocks=("blocks", "sum"),
                                             blocks_with_alarm=("blocks_with_alarm", "sum")).reset_index()
    g["block_fa_rate"] = g["blocks_with_alarm"] / g["blocks"]
    g.to_csv(os.path.join(TV6, "v6_fault_fa_actual.csv"), index=False)
    print(g.pivot(index="detector", columns="cond", values="block_fa_rate").round(3).to_string())
    print(g[g.cond == "C2_white_0.03"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
