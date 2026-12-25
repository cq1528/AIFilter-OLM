"""Cache sample-level uncertainty scores on PUR-1 test blocks (v3 artifacts)
for risk-coverage and reliability-diagram figures.

Output: results/v3_cache/test_scores.npz with arrays
  p_sigma_iso, p_lr, p_hgb : float32 (n,)
  bad : bool (n,), err : float32 (n,), cond_idx : int8 (n,)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pur1
import noise as NZ
import uncertainty_v2 as U2

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache")
OUT = os.path.join(RES, "v3_cache")
os.makedirs(OUT, exist_ok=True)
WARM = 64
TAU = 0.02
CONDS = list(NZ.COND_NAMES)

p_iso, p_lr, p_hgb, bad, err, cidx = [], [], [], [], [], []
t0 = time.time()
for seed in (0, 1, 2):
    runs = pur1.load_runs(); split = pur1.make_splits(runs, seed)
    adir = os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}")
    art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
    models = pickle.load(open(os.path.join(adir, "uncertainty_v2.pkl"), "rb"))
    iso = pickle.load(open(os.path.join(adir, "iso_sigma.pkl"), "rb"))
    for rid in split["test"]:
        for ch in pur1.EVAL_CHANNELS:
            for ci, cond in enumerate(CONDS):
                d = np.load(os.path.join(CACHE, f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                raw = d["raw"].astype(np.float64); ref = d["ref"].astype(np.float64)
                mu = d["estimate"].astype(np.float64); sig = d["uncertainty"].astype(np.float64)
                pa = d["anomaly_prob"].astype(np.float64); rep = d["repair_applied"].astype(np.float64)
                w, nu, mt = U2.apply_shrinkage(raw, mu, sig, pa, rep, art["shrinkage"])
                X = U2.build_features(raw, mt, sig, pa, rep, nu=nu, w=w, est_net=mu)
                r_lr, r_hgb, eh = U2.score_stack(models, X)
                sl = slice(WARM, None)
                e = np.abs(mt[sl] - ref[sl])
                p_iso.append(iso.predict(sig[sl]).astype(np.float32))
                p_lr.append(r_lr[sl].astype(np.float32))
                p_hgb.append(r_hgb[sl].astype(np.float32))
                err.append(e.astype(np.float32))
                bad.append((e > TAU))
                cidx.append(np.full(len(e), ci, dtype=np.int8))
    print(f"seed {seed} done ({time.time()-t0:.0f}s)", flush=True)

np.savez_compressed(os.path.join(OUT, "test_scores.npz"),
                    p_sigma_iso=np.concatenate(p_iso), p_lr=np.concatenate(p_lr),
                    p_hgb=np.concatenate(p_hgb), err=np.concatenate(err),
                    bad=np.concatenate(bad), cond_idx=np.concatenate(cidx))
print("saved", os.path.join(OUT, "test_scores.npz"))
