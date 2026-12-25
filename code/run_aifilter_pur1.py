"""Evaluate the PUR-1-retrained AIFilter ensemble on calibration and test runs.

For every (seed, run, channel, condition) the raw reference and the base
ensemble outputs (estimate mu, ensemble dispersion sigma, anomaly probability,
repair flag) are cached as .npz under results/cache/.  Decision-level
quantities (calibrated risk, conformal intervals, safety gating) are derived
from the cache by calibrate_v2.py without recomputing the network.

Run:  python run_aifilter_pur1.py <seed>
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pur1
import noise as NZ
from fastfilter import FastStreamingFilter, load_members

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache")
NCAL = 1200


def _run_block(filt, raw, ref, path):
    t0 = time.perf_counter()
    out = filt.filter_sequence(raw)
    ms = (time.perf_counter() - t0) * 1000.0 / len(raw)
    np.savez_compressed(
        path, raw=raw.astype(np.float32), ref=ref.astype(np.float32),
        estimate=out["estimate"].astype(np.float32),
        uncertainty=out["uncertainty"].astype(np.float32),
        anomaly_prob=out["anomaly_prob"].astype(np.float32),
        repair_applied=out["repair_applied"].astype(np.uint8),
        ms_per_step=np.float32(ms))
    return ms


def main(seed):
    runs = pur1.load_runs()
    split = pur1.make_splits(runs, seed)
    os.makedirs(CACHE, exist_ok=True)
    models = os.path.join(ROOT, "module", f"models_pur1_seed{seed}")
    members = load_members(models, 5)
    filt = FastStreamingFilter(members, use_degradation=False)  # base outputs only

    t0 = time.time()
    for rid in split["cal"]:
        r = runs[rid]
        for ch in pur1.EVAL_CHANNELS:
            ref = r["channels"][ch]
            for cond in NZ.COND_NAMES:
                raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=4321 + seed)
                n = min(NCAL, len(ref))
                path = os.path.join(CACHE, f"cal_s{seed}_r{rid}_{ch}_{cond}.npz")
                _run_block(filt, raw[:n], ref[:n], path)
    print(f"[seed {seed}] calibration blocks cached ({time.time() - t0:.0f}s)", flush=True)

    for rid in split["test"]:
        r = runs[rid]
        for ch in pur1.EVAL_CHANNELS:
            ref = r["channels"][ch]
            for cond in NZ.COND_NAMES:
                raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=1234 + seed)
                path = os.path.join(CACHE, f"test_s{seed}_r{rid}_{ch}_{cond}.npz")
                _run_block(filt, raw, ref, path)
        print(f"[seed {seed}] test run {rid} cached ({time.time() - t0:.0f}s)", flush=True)
    print(f"[seed {seed}] all cached in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
