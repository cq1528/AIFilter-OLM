"""Fair shrinkage baseline: Kalman-CV with its OWN shrinkage weights.

The original baseline reused the shrinkage weights fitted for the AI ensemble.
Here theta is fitted afresh on the FIT calibration runs (4 runs) using the same
8-feature shrinkage specification, with the Kalman filter's own outputs:
  mu_net  = Kalman-CV output k_t
  sigma   = 32-sample rolling std of the Kalman innovation (x - k)
  p_anom  = 0, repair = 0 (not defined for a classical filter)
The blended output y_t = w_t x_t + (1 - w_t) k_t is evaluated on the test runs.

Output: results/bench_kalman_shrink_pur1_seed{s}.csv (overwrites)
        results/kalman_shrink_theta.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pur1
import noise as NZ
import baselines as B
import metrics as M
import uncertainty_v2 as U2

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache")
WARM = 64
TAU = 0.02
N_FIT = 4


def kalman_feats(raw, kal):
    raw = np.asarray(raw, np.float64); kal = np.asarray(kal, np.float64)
    res = raw - kal
    sig_k = U2._rolling(res, 32, np.std)
    sig_k = np.maximum(sig_k, 1e-4)
    z = np.zeros_like(raw)
    return sig_k, z, z


def fit_theta(split, seed):
    rng = np.random.default_rng(9000 + seed)
    fit_rids = sorted(int(v) for v in rng.permutation(list(split["cal"]))[:N_FIT])
    RAW, MU, REF, SG, PA, RP = [], [], [], [], [], []
    for rid in fit_rids:
        for ch in pur1.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                d = np.load(os.path.join(CACHE, f"cal_s{seed}_r{rid}_{ch}_{cond}.npz"))
                raw, ref = d["raw"].astype(np.float64), d["ref"].astype(np.float64)
                kal = B.kalman_fixed(raw)
                sg, pa, rp = kalman_feats(raw, kal)
                sl = slice(WARM, None)
                RAW.append(raw[sl]); MU.append(kal[sl]); REF.append(ref[sl])
                SG.append(sg[sl]); PA.append(pa[sl]); RP.append(rp[sl])
    cat = lambda L: np.concatenate(L)
    sh = U2.fit_shrinkage(cat(RAW), cat(MU), cat(SG), cat(PA), cat(RP), cat(REF), lam=1e-3)
    return sh, fit_rids


def run(seed):
    runs = pur1.load_runs(); split = pur1.make_splits(runs, seed)
    sh, fit_rids = fit_theta(split, seed)
    print(f"[seed {seed}] Kalman own theta={np.round(sh['theta'], 3).tolist()} fit={fit_rids}", flush=True)
    rows = []
    for rid in split["test"]:
        for ch in pur1.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                d = np.load(os.path.join(CACHE, f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                raw, ref = d["raw"].astype(np.float64), d["ref"].astype(np.float64)
                kal = B.kalman_fixed(raw)
                sg, pa, rp = kalman_feats(raw, kal)
                nu, F, w = U2.shrinkage_weight(raw, kal, sg, pa, rp, sh)
                y = w * raw + (1.0 - w) * kal
                e = M.error_metrics(y, ref, raw, WARM)
                rows.append({"seed": seed, "run": rid, "channel": ch, "cond": cond,
                             "method": "Kalman-CV+shrink", "ms_per_step": np.nan,
                             **e, "w_mean": float(w[WARM:].mean())})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, f"bench_kalman_shrink_pur1_seed{seed}.csv"), index=False)
    print(f"[seed {seed}] Kalman own-shrink rmse mean={df.rmse.mean():.4f}", flush=True)
    return sh


if __name__ == "__main__":
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    out = {}
    for s in seeds:
        out[str(s)] = run(s)
    with open(os.path.join(RES, "kalman_shrink_theta.json"), "w") as f:
        json.dump(out, f, indent=2)
