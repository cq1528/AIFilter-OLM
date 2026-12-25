"""Cache base-ensemble outputs on the NPP simulator dataset (cal + test)."""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import npp
import noise as NZ
from fastfilter import FastStreamingFilter, load_members

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache_npp")


def _cache_block(filt, raw, ref, path):
    t0 = time.perf_counter()
    out = filt.filter_sequence(raw)
    ms = (time.perf_counter() - t0) * 1000.0 / len(raw)
    np.savez_compressed(path, raw=raw.astype(np.float32), ref=ref.astype(np.float32),
                        estimate=out["estimate"].astype(np.float32),
                        uncertainty=out["uncertainty"].astype(np.float32),
                        anomaly_prob=out["anomaly_prob"].astype(np.float32),
                        repair_applied=out["repair_applied"].astype(np.uint8),
                        ms_per_step=np.float32(ms))


def main(seed):
    runs = npp.load_runs()
    split = npp.make_splits(runs, seed)
    os.makedirs(CACHE, exist_ok=True)
    members = load_members(os.path.join(ROOT, "module", f"models_npp_seed{seed}"), 5)
    filt = FastStreamingFilter(members, use_degradation=False)
    t0 = time.time()
    for kind, bseed in (("cal", 4321 + seed), ("test", 1234 + seed)):
        for rid in split[kind]:
            r = runs[rid]
            for ch in npp.EVAL_CHANNELS:
                ref = r["channels"][ch]
                for cond in NZ.COND_NAMES:
                    raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=bseed)
                    _cache_block(filt, raw, ref, os.path.join(CACHE, f"{kind}_s{seed}_r{rid}_{ch}_{cond}.npz"))
        print(f"[npp seed {seed}] {kind} cached ({time.time()-t0:.0f}s)", flush=True)
    print(f"[npp seed {seed}] all cached in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
