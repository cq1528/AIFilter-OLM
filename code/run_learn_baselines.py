"""Evaluate fair learning baselines (TCN / GRU / DAE) on the PUR-1 benchmark.

For each architecture and outer seed:
  * fit the identical closed-form noise-adaptive shrinkage layer on the
    calibration runs (held-out from both training and test);
  * evaluate ensemble-only and shrinkage-calibrated estimates on all 8 test
    runs x 3 channels x 8 conditions;
  * report the same error and sigma-quality metrics as the main study.

Usage: python run_learn_baselines.py <arch> <seed>
Output: results/bench_learn_pur1_<arch>_seed<seed>.csv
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
import uncertainty_v2 as U2
import learn_models as LM

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
WARM = 64
TAU = 0.02
NCAL = 1200


def fit_shrink(models, runs, split, seed):
    A = np.zeros((8, 8)); b = np.zeros(8)
    sxy = [0.0, 0.0, 0.0, 0.0, 0.0]  # Sx, Sy, Sxx, Sxy, n for linear sigma->err
    for rid in split["cal"]:
        for ch in pur1.EVAL_CHANNELS:
            ref = runs[rid]["channels"][ch]
            for cond in NZ.COND_NAMES:
                raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=4321 + seed)
                n = min(NCAL, len(ref))
                out = LM.filter_sequence(models, raw[:n])
                refb = ref[:n]; sl = slice(WARM, None)
                mu, sig, pa, rep = (out["estimate"], out["uncertainty"],
                                    out["anomaly_prob"], out["repair_applied"])
                nu, F = U2.shrinkage_features(raw[:n], mu, sig, pa, rep)
                d = raw[:n] - mu; err = mu - refb
                FD = F[sl] * d[sl, None]
                A += FD.T @ FD; b += -(FD.T @ err[sl])
                mu_t = d * 0.0  # placeholder
                # linear recalibration of sigma vs shrunk error
                # apply provisional theta unavailable; accumulate after theta
    # second pass for sigma->err (uses fitted theta)
    return A, b


def main(arch, seed):
    import torch
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
    runs = pur1.load_runs()
    split = pur1.make_splits(runs, seed)
    mdir = os.path.join(ROOT, "module", f"models_pur1_{arch}_seed{seed}")
    models = LM.load_models([os.path.join(mdir, f"denoiser_{i}.pt") for i in range(5)], arch)
    t0 = time.time()
    A, b = fit_shrink(models, runs, split, seed)
    theta = np.linalg.solve(A + 1e-3 * np.eye(8), b)
    shrink = {"theta": [float(v) for v in theta], "lam": 1e-3,
              "features": U2.SHRINK_FEATURES}
    print(f"[{arch} seed {seed}] theta={np.round(theta, 3).tolist()} ({time.time()-t0:.0f}s)", flush=True)

    # second pass over a subset (first 2 calibration runs) for a simple linear
    # sigma->|err| recalibration map (cheap, held-out from training/test)
    S = np.zeros(5)
    for rid in split["cal"][:2]:
        for ch in pur1.EVAL_CHANNELS:
            ref = runs[rid]["channels"][ch]
            for cond in NZ.COND_NAMES:
                raw, _ = NZ.observe(ref, cond, rid, ch, 0, base_seed=4321 + seed)
                n = min(NCAL, len(ref))
                out = LM.filter_sequence(models, raw[:n])
                sl = slice(WARM, None)
                w, nu, mt = U2.apply_shrinkage(raw[:n], out["estimate"], out["uncertainty"],
                                               out["anomaly_prob"], out["repair_applied"], shrink)
                sig = out["uncertainty"][sl]; err = np.abs(mt[sl] - ref[:n][sl])
                S += [sig.sum(), err.sum(), (sig * sig).sum(), (sig * err).sum(), len(sig)]
    Sx, Sy, Sxx, Sxy, nn = S
    den = Sxx - Sx * Sx / nn
    a_lin = float((Sxy - Sx * Sy / nn) / den) if den > 0 else 0.0
    b_lin = float(Sy / nn - a_lin * Sx / nn)
    print(f"[{arch} seed {seed}] sigma recal a={a_lin:.3f} b={b_lin:.5f}", flush=True)

    rows = []
    for rid in split["test"]:
        ref = runs[rid]
        for ch in pur1.EVAL_CHANNELS:
            reff = ref["channels"][ch]
            for cond in NZ.COND_NAMES:
                raw, _ = NZ.observe(reff, cond, rid, ch, 0, base_seed=1234 + seed)
                out = LM.filter_sequence(models, raw)
                mu, sig, pa, rep = (out["estimate"], out["uncertainty"],
                                    out["anomaly_prob"], out["repair_applied"])
                w, nu, mt = U2.apply_shrinkage(raw, mu, sig, pa, rep, shrink)
                e_ens = M.error_metrics(mu, reff, raw, WARM)
                e_shr = M.error_metrics(mt, reff, raw, WARM)
                sl = slice(WARM, None)
                err = np.abs(mt[sl] - reff[sl]); sg = sig[sl]
                rc = M.risk_coverage(sg, err, TAU)
                rows.append({"arch": arch, "seed": seed, "run": rid, "channel": ch, "cond": cond,
                             "rmse_ensemble": e_ens["rmse"], "rmse_ensemble_active": e_ens["rmse_active"],
                             "rmse_shrunk": e_shr["rmse"], "rmse_shrunk_active": e_shr["rmse_active"],
                             "mae_shrunk": e_shr["mae"], "snr_gain_db_shrunk": e_shr["snr_gain_db"],
                             "osc_red_pct_shrunk": e_shr["oscillation_reduction_pct"],
                             "w_mean": float(w[sl].mean()),
                             "u_auroc_sigma": M.auroc(sg, err > TAU),
                             "u_spearman_sigma": M.spearman(sg, err),
                             "u_risk95cov_sigma": rc["risk@95cov"],
                             "u_ece_sigma": M.ece_regression(a_lin * sg + b_lin, err)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, f"bench_learn_pur1_{arch}_seed{seed}.csv"), index=False)
    print(f"[{arch} seed {seed}] done {len(out)} rows ({time.time()-t0:.0f}s) "
          f"rmse ens/shr={out.rmse_ensemble.mean():.4f}/{out.rmse_shrunk.mean():.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
