# -*- coding: utf-8 -*-
"""Unified gate-rule evaluation (v6).

Fixes the mixed bad-point definition of the capture rate (reviewer A2):
all rules are scored against ONE common bad-point set defined on the proposed
shrunk estimate  |mu_tilde_t - r_t| > 2 % FS.  The capture rate is the share
of these bad points that the rule rejects (degraded mask).  Accepted risk and
final bad rate are computed from the sample actually output (value_t), so they
measure the exposure the operator sees.  Also adds the ungated reference rows
(no gate: value = mu_tilde or mu), the protocol-matched v1_fit thresholds and
the closed-form logistic risk (risk_lr) gate, and run-level (n=13) paired
tests over the 13 distinct PUR-1 test runs.

Outputs
  results/decision_eval_v6_seed{s}.csv
  results/tables_v6/p_decision_v6.csv              (block-pooled rule means)
  results/tables_v6/p_decision_tests_v6.csv        (run-level paired tests)
"""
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
import metrics as M
import uncertainty_v2 as U2

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
TV6 = os.path.join(RES, "tables_v6")
os.makedirs(TV6, exist_ok=True)
TAU = 0.02
WARM = 64
SEEDS = (0, 1, 2)
CONDS = ["C0_natural", "C1_white_0.01", "C2_white_0.03", "C3_white_0.06",
         "C4_colored_spike", "C5_impulse_emi", "C6_drift_bias_quant", "C7_composite_severe"]
COLS = ["accepted_rate", "accepted_risk", "bad_capture_rate", "final_bad_rate",
        "rmse_final", "rmse_est", "escalate_n", "low_conf_rate"]


def load(p):
    d = np.load(p)
    return {k: d[k] for k in d.files}


def row(key, rname, g, value, bad_mt, ref, sl, degrade=None, accepted=None):
    """g: gate dict or None for ungated; value: array; centre: value itself."""
    val = np.asarray(value, np.float64)[sl]
    refs = np.asarray(ref, np.float64)[sl]
    b = bad_mt[sl]
    if g is None:
        acc = np.ones(len(val), bool)
        deg = np.zeros(len(val), bool)
        low = np.zeros(len(val), bool)
        esc = 0; max_held = 0
    else:
        acc = g["accepted"][sl]; deg = g["degraded"][sl]
        low = g["low_confidence"][sl]; esc = int(g["escalate"][sl].sum())
        max_held = int(g["held_steps"][sl].max())
    return {**key, "rule": rname,
            "accepted_rate": float(acc.mean()),
            "degraded_rate": float(deg.mean()),
            "low_conf_rate": float(low.mean()),
            "accepted_risk": float(np.mean(np.abs(val - refs)[acc] > TAU)) if acc.any() else np.nan,
            "bad_capture_rate": float(deg[b].mean()) if b.any() else np.nan,
            "rmse_final": float(np.sqrt(np.mean((val - refs) ** 2))),
            "rmse_est": float(np.sqrt(np.mean((val - refs) ** 2))),  # overwritten for gates below
            "final_bad_rate": float(np.mean(np.abs(val - refs) > TAU)),
            "max_held": max_held, "escalate_n": esc}


def main(seeds=SEEDS):
    for seed in seeds:
        t0 = time.time()
        adir = os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}")
        art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
        models = pickle.load(open(os.path.join(adir, "uncertainty_v2.pkl"), "rb"))
        rf = json.load(open(os.path.join(adir, "risk_lr_closed_form.json"), encoding="utf-8"))
        th5 = json.load(open(os.path.join(TV6, "decision_v5_thresholds.json"), encoding="utf-8"))[str(seed)]
        shrink = art["shrinkage"]
        th_v1s, th_v1f = art["theta_safe_v1"], art["theta_flag_v1"]          # 8 cal runs (legacy)
        th_fs, th_ff = th5["th_fit_safe"], th5["th_fit_flag"]                # 4 fit runs
        th_hs, th_hf = art["theta_safe_v2"], art["theta_flag_v2"]            # HGB fit
        th_ss, th_sf = art["theta_safe_strict"], art["theta_flag_strict"]    # strict HGB fit
        th_ls, th_lf = rf["theta_safe"], rf["theta_flag"]                    # LR fit
        w_lr = np.asarray(rf["w"], np.float64); b_lr = float(rf["b"])
        split = D.make_splits(D.load_runs(), seed)
        rows = []
        for rid in split["test"]:
            for ch in D.EVAL_CHANNELS:
                for cond in CONDS:
                    blk = load(os.path.join(RES, "cache", f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                    raw = blk["raw"].astype(np.float64); ref = blk["ref"].astype(np.float64)
                    mu = blk["estimate"].astype(np.float64); sg = blk["uncertainty"].astype(np.float64)
                    pa = blk["anomaly_prob"].astype(np.float64); rp = blk["repair_applied"].astype(np.float64)
                    w, nu, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, shrink)
                    X = U2.build_features(raw, mt, sg, pa, rp, nu=nu, w=w, est_net=mu)
                    r_lr = 1.0 / (1.0 + np.exp(-np.clip(X @ w_lr + b_lr, -30, 30)))
                    _, r_hgb, _ = U2.score_stack(models, X)
                    sl = slice(WARM, None)
                    bad_mt = np.abs(mt - ref) > TAU
                    e_net = np.abs(mu - ref)
                    key = {"seed": seed, "run": rid, "channel": ch, "cond": cond}

                    def emit(rname, g, center, rmse_est):
                        r = row(key, rname, g, g["value"] if g is not None else center, bad_mt, ref, sl)
                        r["rmse_est"] = rmse_est
                        rows.append(r)

                    emit("v1_sigma_hold_on_mu", U2.gate(sg, mu, th_v1s, th_v1f), mu,
                         float(np.sqrt(np.mean((mu[sl] - ref[sl]) ** 2))))
                    emit("v1_fit_hold_on_mu", U2.gate(sg, mu, th_fs, th_ff), mu,
                         float(np.sqrt(np.mean((mu[sl] - ref[sl]) ** 2))))
                    emit("v1_sigma_hold_on_shrunk", U2.gate(sg, mt, th_v1s, th_v1f), mt,
                         float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))))
                    emit("v1_fit_hold_on_shrunk", U2.gate(sg, mt, th_fs, th_ff), mt,
                         float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))))
                    emit("v1_sigma_select", U2.gate_select(sg, mt, mu, th_v1s, th_v1f), mt,
                         float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))))
                    emit("v1_fit_select", U2.gate_select(sg, mt, mu, th_fs, th_ff), mt,
                         float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))))
                    emit("v2_risk_hold_on_shrunk", U2.gate(r_hgb, mt, th_hs, th_hf), mt,
                         float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))))
                    emit("v2_risk_select", U2.gate_select(r_hgb, mt, mu, th_hs, th_hf), mt,
                         float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))))
                    emit("v2_risk_lr_select", U2.gate_select(r_lr, mt, mu, th_ls, th_lf), mt,
                         float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))))
                    emit("v2_strict_select", U2.gate_select(r_hgb, mt, mu, th_ss, th_sf), mt,
                         float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))))
                    # ungated references: mu_tilde and mu
                    rows.append({**key, "rule": "ungated_shrunk",
                                 "accepted_rate": 1.0, "degraded_rate": 0.0, "low_conf_rate": 0.0,
                                 "accepted_risk": float(bad_mt[sl].mean()),
                                 "bad_capture_rate": 0.0, "final_bad_rate": float(bad_mt[sl].mean()),
                                 "rmse_final": float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))),
                                 "rmse_est": float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))),
                                 "max_held": 0, "escalate_n": 0})
                    rows.append({**key, "rule": "ungated_ensemble",
                                 "accepted_rate": 1.0, "degraded_rate": 0.0, "low_conf_rate": 0.0,
                                 "accepted_risk": float(np.mean(e_net[sl] > TAU)),
                                 "bad_capture_rate": 0.0,
                                 "final_bad_rate": float(np.mean(e_net[sl] > TAU)),
                                 "rmse_final": float(np.sqrt(np.mean((mu[sl] - ref[sl]) ** 2))),
                                 "rmse_est": float(np.sqrt(np.mean((mt[sl] - ref[sl]) ** 2))),
                                 "max_held": 0, "escalate_n": 0})
        pd.DataFrame(rows).to_csv(os.path.join(RES, f"decision_eval_v6_seed{seed}.csv"), index=False)
        print(f"seed {seed} done {time.time() - t0:.1f}s", flush=True)


def aggregate():
    d = pd.concat([pd.read_csv(os.path.join(RES, f"decision_eval_v6_seed{s}.csv")) for s in SEEDS],
                  ignore_index=True)
    rules_ord = ["v1_sigma_hold_on_mu", "v1_sigma_hold_on_shrunk", "v1_sigma_select",
                 "v1_fit_hold_on_mu", "v1_fit_hold_on_shrunk", "v1_fit_select",
                 "v2_risk_hold_on_shrunk", "v2_risk_select", "v2_risk_lr_select",
                 "v2_strict_select", "ungated_shrunk", "ungated_ensemble"]
    g = d.groupby(["rule", "cond"])[COLS].mean().reindex(
        pd.MultiIndex.from_product([rules_ord, CONDS], names=["rule", "cond"])).reset_index()
    gall = d.groupby("rule")[COLS].mean().reindex(rules_ord).reset_index()
    gall["cond"] = "ALL"
    g = pd.concat([g, gall[g.columns]], ignore_index=True)
    g.to_csv(os.path.join(TV6, "p_decision_v6.csv"), index=False)
    print(g[g.cond == "ALL"].round(4).to_string(index=False))
    # run-level paired tests: seeds averaged within run, channels & conds averaged within run
    pairs = [("v2_risk_select", "v1_sigma_hold_on_mu"),
             ("v2_risk_select", "v1_fit_hold_on_mu"),
             ("v2_risk_select", "v1_fit_hold_on_shrunk"),
             ("v2_risk_select", "v1_fit_select"),
             ("v1_fit_select", "v1_sigma_select"),
             ("v2_risk_select", "v2_risk_lr_select"),
             ("v2_risk_lr_select", "v2_risk_select"),
             ("v2_risk_lr_select", "v1_fit_select"),
             ("v2_risk_select", "ungated_shrunk"),
             ("v2_risk_select", "v2_strict_select"),
             ("v2_strict_select", "v2_risk_select")]
    rows = []
    for ma, mb in pairs:
        for mc in COLS:
            A = d[d.rule == ma].groupby(["run", "seed"])[mc].mean().groupby("run").mean()
            B = d[d.rule == mb].groupby(["run", "seed"])[mc].mean().groupby("run").mean()
            common = A.index.intersection(B.index)
            av, bv = A.loc[common].values, B.loc[common].values
            ok = np.isfinite(av) & np.isfinite(bv)
            av, bv = av[ok], bv[ok]
            w = M.paired_wilcoxon(av, bv)
            rows.append({"a": ma, "b": mb, "metric": mc, "n_runs": int(len(av)),
                         "a_mean": float(av.mean()), "b_mean": float(bv.mean()),
                         "diff": float(np.mean(av - bv)), "p_wilcox": float(w["p"])})
    dt = pd.DataFrame(rows)
    dt.to_csv(os.path.join(TV6, "p_decision_tests_v6.csv"), index=False)
    print(dt[dt.metric.isin(["rmse_final", "bad_capture_rate", "accepted_risk"])].round(4).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "agg":
        aggregate()
    else:
        main()
        aggregate()
