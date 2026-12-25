# -*- coding: utf-8 -*-
"""Separate runtime measurement for AIFilter-ensemble vs full v2-shrunk (B8)."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pur1 as D
import noise as NZ
import uncertainty_v2 as U2
from fastfilter import FastStreamingFilter, load_members

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
TV6 = os.path.join(RES, "tables_v6")
WARM = 64


def main():
    runs = D.load_runs()
    seed = 0
    split = D.make_splits(runs, seed)
    rid = split["test"][0]
    adir = os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}")
    art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
    models = pickle.load(open(os.path.join(adir, "uncertainty_v2.pkl"), "rb"))
    members = load_members(os.path.join(ROOT, "module", f"models_pur1_seed{seed}"), 5)
    filt = FastStreamingFilter(members, use_degradation=False)
    rec = []
    for cond in ("C0_natural", "C2_white_0.03", "C4_colored_spike", "C6_drift_bias_quant"):
        for ch in D.EVAL_CHANNELS:
            blk = np.load(os.path.join(RES, "cache", f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
            raw = blk["raw"].astype(np.float64); ref = blk["ref"].astype(np.float64)
            n = len(raw)
            t0 = time.perf_counter(); base = filt.filter_sequence(raw); t_base = time.perf_counter() - t0
            t0 = time.perf_counter()
            est = base["estimate"].astype(np.float64); sig = base["uncertainty"].astype(np.float64)
            pa = base["anomaly_prob"].astype(np.float64); rep = base["repair_applied"].astype(np.float64)
            w, nu, mt = U2.apply_shrinkage(raw, est, sig, pa, rep, art["shrinkage"])
            X = U2.build_features(raw, mt, sig, pa, rep, nu=nu, w=w, est_net=est)
            r_lr, r_hgb, eh = U2.score_stack(models, X)
            g = U2.gate_select(r_hgb, mt, est, art["theta_safe_v2"], art["theta_flag_v2"])
            q = art["conformal_q_norm"]["0.05"]
            lo = mt - float(q) * (sig + art["conformal_c0"]); hi = mt + float(q) * (sig + art["conformal_c0"])
            t_full = time.perf_counter() - t0 + t_base
            rec.append({"cond": cond, "channel": ch, "n": n,
                        "ensemble_ms": 1000 * t_base / n, "full_ms": 1000 * t_full / n})
    d = pd.DataFrame(rec)
    out = pd.DataFrame([
        {"method": "AIFilter-ensemble", "ms_per_step": d.ensemble_ms.mean(),
         "std_ms": d.ensemble_ms.std(ddof=1), "n_blocks": len(d)},
        {"method": "AIFilter-v2-shrunk", "ms_per_step": d.full_ms.mean(),
         "std_ms": d.full_ms.std(ddof=1), "n_blocks": len(d)}])
    out.to_csv(os.path.join(TV6, "v6_runtime.csv"), index=False)
    print(d.round(4).to_string(index=False))
    print(out.round(4).to_string(index=False))
    # update table10_runtime
    p = os.path.join(RES, "tables", "table10_runtime.csv")
    t = pd.read_csv(p)
    for _, r in out.iterrows():
        t.loc[t.method == r.method, "ms_per_step"] = r.ms_per_step
    t.to_csv(p, index=False)


if __name__ == "__main__":
    main()
