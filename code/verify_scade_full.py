# -*- coding: utf-8 -*-
"""Full-suite SCADE v3 verification (reviewer B7).

Runs the compiled SCADE executable on ALL 576 PUR-1 test blocks (3 seeds x 8
test runs x 3 channels x 8 conditions) and compares its outputs with the
float64 NumPy pipeline (standard libm exp/log/sqrt, same folded 9-digit risk
constants) evaluated from the cached ensemble outputs.  This complements the
48-case verification and quantifies the end-to-end deviation of the SCADE
dataflow (Taylor-atanh approximations + 5-digit output formatting) from the
floating-point pipeline, including gating decisions and final RMSE.

Outputs
  results/tables_v6/v6_scade_full_blocks.csv
  results/tables_v6/v6_scade_full_summary.json
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pur1 as D
import noise as NZ
import uncertainty_v2 as U2
from verify_scade_v3 import write_scenario, read_csv, sig_bound, ABS_FLOOR

ROOT = os.path.dirname(HERE)
ANE = ROOT
RES = os.path.join(ROOT, "results")
TV6 = os.path.join(RES, "tables_v6")
WORK = os.path.join(RES, "scade_full_fp")
os.makedirs(TV6, exist_ok=True); os.makedirs(WORK, exist_ok=True)
WARM = 64; TAU = 0.02
SEEDS = (0, 1, 2)
CONDS = ["C0_natural", "C1_white_0.01", "C2_white_0.03", "C3_white_0.06",
         "C4_colored_spike", "C5_impulse_emi", "C6_drift_bias_quant", "C7_composite_severe"]
PRIMARY = ["value", "estimate", "ensemble", "uncertainty", "confidence", "anomaly_prob"]
FIELDS = ["value", "estimate", "confidence", "uncertainty", "anomaly_prob",
          "ensemble", "weight", "risk"]


def one_block(args):
    seed, rid, ch, cond = args
    stage = os.path.join(ANE, "scade_verify", f"seed{seed}", "AIFilter_SCADE2020")
    simdir = os.path.join(stage, "Simulation")
    exe = os.path.join(simdir, "AIFilter__AIFilter.exe")
    tag = f"s{seed}_r{rid}_{ch}_{cond}"
    in_path = os.path.join(WORK, tag + ".in")
    out_path = os.path.join(WORK, tag + ".csv")
    cache = np.load(os.path.join(RES, "cache", f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
    raw = cache["raw"].astype(np.float64)
    if not os.path.exists(out_path):
        write_scenario(in_path, raw)
        import subprocess
        r = subprocess.run([exe, "-scenario", in_path, "-out", out_path], cwd=simdir,
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0 or not os.path.exists(out_path):
            raise RuntimeError(tag + " failed " + r.stderr[-500:])
    return tag


def main():
    tasks = []
    for seed in SEEDS:
        split = D.make_splits(D.load_runs(), seed)
        for rid in split["test"]:
            for ch in D.EVAL_CHANNELS:
                for cond in CONDS:
                    tasks.append((seed, rid, ch, cond))
    print("blocks:", len(tasks), flush=True)
    t0 = time.time()
    done = 0
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for tag in ex.map(one_block, tasks):
            done += 1
            if done % 48 == 0:
                print(f"  {done}/{len(tasks)} ({time.time()-t0:.0f}s)", flush=True)
    print("all SCADE runs finished in", round(time.time() - t0, 1), "s", flush=True)

    rows = []
    mx = {k: 0.0 for k in FIELDS}
    q999 = {k: [] for k in FIELDS}
    mean_abs = {k: 0.0 for k in FIELDS}
    n_samp = 0
    flips = 0; n_tot = 0
    sq_scade = 0.0; sq_ref = 0.0; sq_mirror_rmse = 0.0; n_eval = 0
    for seed in SEEDS:
        adir = os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}")
        art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
        rf = json.load(open(os.path.join(adir, "risk_lr_closed_form.json"), encoding="utf-8"))
        w9 = np.asarray(rf["w"], np.float64); b9 = float(rf["b"])
        cal = json.load(open(os.path.join(ANE, "scade_verify", f"seed{seed}", "source",
                                          "ai_adaptive_filter", "artifacts", "calibration.json"),
                             encoding="utf-8"))
        th_s = float(cal["theta_risk_safe"]); th_f = float(cal["theta_risk_flag"])
        shrink = art["shrinkage"]
        split = D.make_splits(D.load_runs(), seed)
        for rid in split["test"]:
            for ch in D.EVAL_CHANNELS:
                for cond in CONDS:
                    c = np.load(os.path.join(RES, "cache", f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                    raw = c["raw"].astype(np.float64); ref = c["ref"].astype(np.float64)
                    mu = c["estimate"].astype(np.float64); sg = c["uncertainty"].astype(np.float64)
                    pa = c["anomaly_prob"].astype(np.float64); rp = c["repair_applied"].astype(np.float64)
                    w, nu, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, shrink)
                    X = U2.build_features(raw, mt, sg, pa, rp, nu=nu, w=w, est_net=mu)
                    risk = 1.0 / (1.0 + np.exp(-np.clip(b9 + X @ w9, -30.0, 30.0)))
                    deg = risk > th_s
                    value = np.where(deg, mu, mt)
                    held = np.zeros(len(risk), np.int64); run = 0
                    for t in range(len(risk)):
                        run = run + 1 if deg[t] else 0; held[t] = run
                    tc = np.clip((cal["a"] * sg + cal["b"]) / cal["tol"], 0.0, 30.0)
                    conf = np.clip(np.exp(-tc), 1e-4, 1.0)
                    refd = {"value": value, "estimate": mt, "confidence": conf, "uncertainty": sg,
                        "anomaly_prob": pa, "ensemble": mu, "weight": w, "risk": risk}
                    tag = f"s{seed}_r{rid}_{ch}_{cond}"
                    sc = read_csv(os.path.join(WORK, tag + ".csv"))
                    n = len(raw); n_samp += n; n_tot += n
                    rec = {"seed": seed, "run": rid, "channel": ch, "cond": cond, "n": n}
                    for k in FIELDS:
                        d = np.abs(sc[k] - refd[k])
                        mx[k] = max(mx[k], float(d.max()))
                        q999[k].append(float(np.quantile(d, 0.999)))
                        mean_abs[k] += float(d.mean()) * n
                        rec[f"max_{k}"] = float(d.max())
                    for k in ("degraded", "accepted", "low_confidence", "escalate"):
                        sb = sc[k].astype(bool)
                        rb = refd.get(k)
                        if k == "degraded": rb = deg
                        elif k == "accepted": rb = ~deg
                        elif k == "low_confidence": rb = risk > th_f
                        else: rb = held > 40
                        flips += int(np.sum(sb != rb))
                    sl = slice(WARM, None)
                    sq_scade += float(np.sum((sc["value"][sl] - ref[sl]) ** 2))
                    sq_ref += float(np.sum((value[sl] - ref[sl]) ** 2))
                    n_eval += len(ref[sl])
                    rows.append(rec)
    for k in FIELDS:
        mean_abs[k] /= n_samp
    summary = {"n_blocks": len(rows), "n_samples": int(n_samp),
               "max_abs_diff": mx, "mean_abs_diff": mean_abs,
               "p999_abs_diff": {k: float(np.max(q999[k])) for k in FIELDS},
               "gating_flag_disagreements": int(flips),
               "rmse_scade_value": float(np.sqrt(sq_scade / n_eval)),
               "rmse_reference_value": float(np.sqrt(sq_ref / n_eval)),
               "rmse_diff": float(abs(np.sqrt(sq_scade / n_eval) - np.sqrt(sq_ref / n_eval)))}
    json.dump(summary, open(os.path.join(TV6, "v6_scade_full_summary.json"), "w"), indent=2)
    pd.DataFrame(rows).to_csv(os.path.join(TV6, "v6_scade_full_blocks.csv"), index=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
