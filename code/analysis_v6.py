# -*- coding: utf-8 -*-
"""Supplementary analyses requested by the NET pre-submission review (v6).

A) Mechanism of the fallback gate: shrinkage weight w and RMSE of mu vs
   mu_tilde on samples degraded by the v2 risk gate (B4).
B) Noisy-reference sensitivity in C0: RMSE against the recorded raw reference
   and against a centred low-pass reference, plus high-frequency energy ratio
   d(output)/d(raw) (B1).
C) Reliability-diagram bin means for the three scores (A6) and conditional ECE.
D) Bad-point rate by condition for the C0 AUC discussion (B8).

Outputs in results/tables_v6/:
  v6_mechanism.csv, v6_c0_sensitivity.csv, v6_reliability_bins.csv,
  v6_cond_ece.csv, v6_badrate_cond.csv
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
import pur1 as D
import noise as NZ
import baselines as B
import uncertainty_v2 as U2

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
TV6 = os.path.join(RES, "tables_v6")
os.makedirs(TV6, exist_ok=True)
WARM = 64
TAU = 0.02
SEEDS = (0, 1, 2)
CONDS = ["C0_natural", "C1_white_0.01", "C2_white_0.03", "C3_white_0.06",
         "C4_colored_spike", "C5_impulse_emi", "C6_drift_bias_quant", "C7_composite_severe"]


def load(p):
    d = np.load(p); return {k: d[k] for k in d.files}


def part_a_mechanism():
    agg = {}
    for seed in SEEDS:
        adir = os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}")
        art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
        models = pickle.load(open(os.path.join(adir, "uncertainty_v2.pkl"), "rb"))
        split = D.make_splits(D.load_runs(), seed)
        for rid in split["test"]:
            for ch in D.EVAL_CHANNELS:
                for cond in CONDS:
                    blk = load(os.path.join(RES, "cache", f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                    raw = blk["raw"].astype(np.float64); ref = blk["ref"].astype(np.float64)
                    mu = blk["estimate"].astype(np.float64); sg = blk["uncertainty"].astype(np.float64)
                    pa = blk["anomaly_prob"].astype(np.float64); rp = blk["repair_applied"].astype(np.float64)
                    w, nu, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, art["shrinkage"])
                    X = U2.build_features(raw, mt, sg, pa, rp, nu=nu, w=w, est_net=mu)
                    _, r_hgb, _ = U2.score_stack(models, X)
                    g = U2.gate_select(r_hgb, mt, mu, art["theta_safe_v2"], art["theta_flag_v2"])
                    sl = slice(WARM, None)
                    deg = g["degraded"][sl]
                    ww = w[sl]; rr = ref[sl]; mm = mu[sl]; tt = mt[sl]
                    key = (seed, cond)
                    a = agg.setdefault(key, dict(n=0, w_sum=0.0, w_deg_sum=0.0, n_deg=0,
                                                 mu_deg=0.0, mt_deg=0.0, k_deg=0,
                                                 mu_all=0.0, mt_all=0.0, w_acc=0.0, n_acc=0,
                                                 deg_better=0, n_deg_bad=0))
                    a["n"] += len(ww)
                    a["w_sum"] += float(ww.sum())
                    a["mu_all"] += float(np.sum((mm - rr) ** 2))
                    a["mt_all"] += float(np.sum((tt - rr) ** 2))
                    if deg.any():
                        a["n_deg"] += int(deg.sum())
                        a["w_deg_sum"] += float(ww[deg].sum())
                        e_mu = np.abs(mm[deg] - rr[deg]); e_mt = np.abs(tt[deg] - rr[deg])
                        a["mu_deg"] += float(np.sum((mm[deg] - rr[deg]) ** 2))
                        a["mt_deg"] += float(np.sum((tt[deg] - rr[deg]) ** 2))
                        a["deg_better"] += int(np.sum(e_mu < e_mt))
                        a["n_deg_bad"] += int(np.sum(e_mt > TAU))
                    acc = ~deg
                    if acc.any():
                        a["n_acc"] += int(acc.sum()); a["w_acc_sum"] = a.get("w_acc_sum", 0.0) + float(ww[acc].sum())
    rows = []
    for (seed, cond), a in sorted(agg.items()):
        rows.append({"seed": seed, "cond": cond, "n": a["n"],
                     "w_mean": a["w_sum"] / a["n"],
                     "w_mean_deg": a["w_deg_sum"] / max(a["n_deg"], 1),
                     "w_mean_acc": a.get("w_acc_sum", 0.0) / max(a["n_acc"], 1),
                     "rmse_mu_all": np.sqrt(a["mu_all"] / a["n"]),
                     "rmse_mt_all": np.sqrt(a["mt_all"] / a["n"]),
                     "rmse_mu_deg": np.sqrt(a["mu_deg"] / max(a["n_deg"], 1)),
                     "rmse_mt_deg": np.sqrt(a["mt_deg"] / max(a["n_deg"], 1)),
                     "deg_frac": a["n_deg"] / a["n"],
                     "share_deg_mu_better": a["deg_better"] / max(a["n_deg"], 1)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TV6, "v6_mechanism_by_seed_cond.csv"), index=False)
    g = df.groupby("cond").agg(n=("n", "sum"),
                              w_mean=("w_mean", "mean"), w_mean_deg=("w_mean_deg", "mean"),
                              w_mean_acc=("w_mean_acc", "mean"),
                              rmse_mu_all=("rmse_mu_all", "mean"), rmse_mt_all=("rmse_mt_all", "mean"),
                              rmse_mu_deg=("rmse_mu_deg", "mean"), rmse_mt_deg=("rmse_mt_deg", "mean"),
                              deg_frac=("deg_frac", "mean"),
                              share_deg_mu_better=("share_deg_mu_better", "mean")).reindex(CONDS + ["ALL"])
    al = df.copy(); al["cond"] = "ALL"
    al = al.groupby("cond").mean(numeric_only=True).reindex(["ALL"])
    g.loc["ALL"] = al.iloc[0]
    g = g.reset_index()
    g.to_csv(os.path.join(TV6, "v6_mechanism.csv"), index=False)
    print("A) mechanism\n", g.round(4).to_string(index=False))
    return g


def centered_ma(x, w=61):
    x = np.asarray(x, np.float64)
    k = np.ones(w) / w
    y = np.convolve(x, k, mode="same")
    return y


def part_b_c0():
    rows = []
    for seed in SEEDS:
        adir = os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}")
        art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
        split = D.make_splits(D.load_runs(), seed)
        for rid in split["test"]:
            for ch in D.EVAL_CHANNELS:
                blk = load(os.path.join(RES, "cache", f"test_s{seed}_r{rid}_{ch}_C0_natural.npz"))
                raw = blk["raw"].astype(np.float64); ref = blk["ref"].astype(np.float64)
                mu = blk["estimate"].astype(np.float64); sg = blk["uncertainty"].astype(np.float64)
                pa = blk["anomaly_prob"].astype(np.float64); rp = blk["repair_applied"].astype(np.float64)
                w, nu, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, art["shrinkage"])
                outs = {"Raw": raw, "MA(13)": B.moving_average(raw), "EMA(0.12)": B.ema(raw),
                        "Butterworth(0.5Hz)": B.butterworth(raw), "Median(9)": B.median_causal(raw),
                        "Savitzky-Golay(11,2)": B.savgol_causal(raw), "Kalman-CV": B.kalman_fixed(raw),
                        "AIFilter-ensemble": mu, "AIFilter-v2-shrunk": mt}
                rs = centered_ma(raw, 61)
                for nm, y in outs.items():
                    y = y[WARM:]; r0 = ref[WARM:]; rs0 = rs[WARM:]
                    hf = float(np.std(np.diff(y)) / max(np.std(np.diff(r0)), 1e-12))
                    rows.append({"seed": seed, "cond": "C0_natural", "method": nm,
                                 "rmse_vs_rawref": float(np.sqrt(np.mean((y - r0) ** 2))),
                                 "rmse_vs_smoothref": float(np.sqrt(np.mean((y - rs0) ** 2))),
                                 "hf_ratio": hf, "w_mean": float(w[WARM:].mean())})
    df = pd.DataFrame(rows)
    g = df.groupby("method").agg(rmse_vs_rawref=("rmse_vs_rawref", "mean"),
                                 rmse_vs_smoothref=("rmse_vs_smoothref", "mean"),
                                 hf_ratio=("hf_ratio", "mean"), w_mean=("w_mean", "mean"),
                                 n=("seed", "size")).reset_index()
    g.to_csv(os.path.join(TV6, "v6_c0_sensitivity.csv"), index=False)
    print("B) C0 sensitivity\n", g.round(4).to_string(index=False))
    return g


def part_cd():
    d = np.load(os.path.join(RES, "v3_cache", "test_scores.npz"))
    bad = d["bad"].astype(float)
    rows = []
    for key, sc in (("sigma_iso", d["p_sigma_iso"].astype(float)),
                    ("risk_lr", d["p_lr"].astype(float)),
                    ("risk_hgb", d["p_hgb"].astype(float))):
        o = np.argsort(sc, kind="mergesort")
        for k, idx in enumerate(np.array_split(o, 10)):
            x = float(sc[idx].mean()); y = float(bad[idx].mean())
            rows.append({"score": key, "bin": k + 1, "pred_mean": x, "obs_mean": y, "n": len(idx)})
    rb = pd.DataFrame(rows)
    rb.to_csv(os.path.join(TV6, "v6_reliability_bins.csv"), index=False)
    print("C) reliability bins\n", rb.round(4).to_string(index=False))
    # conditional ECE & bad rate from p_uncertainty
    pu = pd.read_csv(os.path.join(RES, "tables_v3", "p_uncertainty.csv"))
    ce = pu.pivot_table(index="score", columns="cond", values="ece_prob").reset_index()
    ce.to_csv(os.path.join(TV6, "v6_cond_ece.csv"), index=False)
    br = pu[pu.score == "risk_hgb"][["cond", "bad_rate"]].copy()
    br.to_csv(os.path.join(TV6, "v6_badrate_cond.csv"), index=False)
    print("D) cond ece\n", ce.round(3).to_string(index=False))
    print(ce.columns.tolist())
    print(br.round(4).to_string(index=False))


if __name__ == "__main__":
    part_a_mechanism()
    part_b_c0()
    part_cd()
