"""Simple sigma-recalibration baseline for uncertainty quality.

Compares, on the identical per-sample error target |mu_tilde - ref| > tau:
  * sigma_iso  : raw ensemble dispersion sigma mapped to a probability by
                 one-dimensional isotonic regression fitted on calibration data
                 (a "simple rescaling" of sigma; rank-preserving);
  * risk_lr    : logistic regression on the 14-D feature vector;
  * risk_hgb   : HistGBDT on the same features (proposed calibrated risk).
For each test block we report AUROC, Spearman, risk@95% coverage and a
probability-scale ECE (10 quantile bins of the score).
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pur1
import noise as NZ
import metrics as M
import uncertainty_v2 as U2

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache")
TAU = 0.02
WARM = 64


def ece_prob(prob, bad, n_bins=10):
    prob = np.asarray(prob, np.float64); bad = np.asarray(bad, np.float64)
    edges = np.quantile(prob, np.linspace(0, 1, n_bins + 1))
    tot, wsum = 0.0, 0.0
    for k in range(n_bins):
        m = (prob >= edges[k]) & (prob <= edges[k + 1] if k == n_bins - 1 else prob < edges[k + 1])
        if m.sum() < 5:
            continue
        w = m.mean()
        tot += w * abs(prob[m].mean() - bad[m].mean()); wsum += w
    return float(tot / max(wsum, 1e-12))


def load(seed, kind, rid, ch, cond):
    d = np.load(os.path.join(CACHE, f"{kind}_s{seed}_r{rid}_{ch}_{cond}.npz"))
    return {k: d[k] for k in d.files}


def run(seed):
    runs = pur1.load_runs(); split = pur1.make_splits(runs, seed)
    art = json.load(open(os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}", "calibration_v2.json")))
    models = pickle.load(open(os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}", "uncertainty_v2.pkl"), "rb"))
    sh = art["shrinkage"]
    # fit isotonic sigma -> P(bad) on calibration blocks
    sig_c, bad_c = [], []
    for rid in split["cal"]:
        for ch in pur1.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                b = load(seed, "cal", rid, ch, cond)
                raw, ref, mu, sig = [b[k].astype(np.float64) for k in ("raw", "ref", "estimate", "uncertainty")]
                pa, rep = b["anomaly_prob"].astype(np.float64), b["repair_applied"].astype(np.float64)
                w, nu, mt = U2.apply_shrinkage(raw, mu, sig, pa, rep, sh)
                sl = slice(WARM, None)
                sig_c.append(sig[sl]); bad_c.append((np.abs(mt[sl] - ref[sl]) > TAU).astype(np.float64))
    sig_c, bad_c = np.concatenate(sig_c), np.concatenate(bad_c)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(sig_c, bad_c)
    rows = []
    for rid in split["test"]:
        for ch in pur1.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                b = load(seed, "test", rid, ch, cond)
                raw, ref, mu, sig = [b[k].astype(np.float64) for k in ("raw", "ref", "estimate", "uncertainty")]
                pa, rep = b["anomaly_prob"].astype(np.float64), b["repair_applied"].astype(np.float64)
                w, nu, mt = U2.apply_shrinkage(raw, mu, sig, pa, rep, sh)
                X = U2.build_features(raw, mt, sig, pa, rep, nu=nu, w=w, est_net=mu)
                r_lr, r_hgb, _ = U2.score_stack(models, X)
                sl = slice(WARM, None)
                err = np.abs(mt[sl] - ref[sl]); bad = (err > TAU).astype(np.float64)
                r_iso = iso.predict(sig[sl])
                for nm, sc in (("sigma_iso", r_iso), ("risk_lr", r_lr[sl]), ("risk_hgb", r_hgb[sl])):
                    rc = M.risk_coverage(sc, err, TAU)
                    rows.append({"seed": seed, "run": rid, "channel": ch, "cond": cond, "score": nm,
                                 "auroc": M.auroc(sc, bad), "spearman": M.spearman(sc, err),
                                 "ece_prob": ece_prob(sc, bad), **rc})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, f"recal_eval_seed{seed}.csv"), index=False)
    print(f"[seed {seed}] recal done, n={len(df)}", flush=True)
    print(df.groupby("score")[["auroc", "spearman", "ece_prob", "risk@95cov"]].mean().round(4).to_string())


if __name__ == "__main__":
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    for s in seeds:
        run(s)
