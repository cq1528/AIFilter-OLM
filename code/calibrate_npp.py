"""Fit and evaluate the v2 uncertainty stack per outer seed:
noise-adaptive shrinkage + calibrated risk + conformal intervals +
risk-controlled safety gate.

Requires results/cache/ produced by run_aifilter_pur1.py.

Outputs:
  module/artifacts_npp_seed{s}/uncertainty_v2.pkl   (risk models)
  module/artifacts_npp_seed{s}/calibration_v2.json  (shrinkage, thresholds, quantiles)
  results/shrink_eval_seed{s}.csv                    (per-block denoising metrics of mu_tilde)
  results/uncertainty_eval_seed{s}.csv               (per-block x score quality)
  results/decision_eval_seed{s}.csv                  (per-block x rule)
  results/conformal_eval_seed{s}.csv                 (per-block x alpha x interval)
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

import npp as pur1
import noise as NZ
import metrics as M
import uncertainty_v2 as U2
from aifilter.simulator import alarm_state

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache_npp")
TAU = 0.02
WARM = 64
ALPHAS = (0.10, 0.05, 0.01)
C0 = 0.002


def _load(key):
    d = np.load(os.path.join(CACHE, key))
    return {k: d[k] for k in d.files}


def _shrink_fit(runs, split, seed):
    RAW, MU, REF, SG, PA, RP = [], [], [], [], [], []
    for rid in split["cal"]:
        for ch in pur1.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                b = _load(f"cal_s{seed}_r{rid}_{ch}_{cond}.npz")
                sl = slice(WARM, None)
                RAW.append(b["raw"].astype(np.float64)[sl])
                MU.append(b["estimate"].astype(np.float64)[sl])
                REF.append(b["ref"].astype(np.float64)[sl])
                SG.append(b["uncertainty"].astype(np.float64)[sl])
                PA.append(b["anomaly_prob"].astype(np.float64)[sl])
                RP.append(b["repair_applied"].astype(np.float64)[sl])
    cat = lambda L: np.concatenate(L)
    return U2.fit_shrinkage(cat(RAW), cat(MU), cat(SG), cat(PA), cat(RP), cat(REF), lam=1e-3)


def _cal_dataset(runs, split, seed, shrink):
    Xs, sig, err, err_net = [], [], [], []
    for rid in split["cal"]:
        for ch in pur1.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                b = _load(f"cal_s{seed}_r{rid}_{ch}_{cond}.npz")
                raw = b["raw"].astype(np.float64); mu = b["estimate"].astype(np.float64)
                ref = b["ref"].astype(np.float64); sg = b["uncertainty"].astype(np.float64)
                pa = b["anomaly_prob"].astype(np.float64); rp = b["repair_applied"].astype(np.float64)
                w, nu, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, shrink)
                X = U2.build_features(raw, mt, sg, pa, rp, nu=nu, w=w, est_net=mu)
                sl = slice(WARM, None)
                Xs.append(X[sl]); sig.append(sg[sl])
                err.append(np.abs(mt[sl] - ref[sl])); err_net.append(np.abs(mu[sl] - ref[sl]))
    return (np.concatenate(Xs), np.concatenate(sig),
            np.concatenate(err), np.concatenate(err_net))


def _binned_line(sigma, err, nbin=20):
    edges = np.quantile(sigma, np.linspace(0, 1, nbin + 1))
    xs, ys = [], []
    for k in range(nbin):
        m = (sigma >= edges[k]) & (sigma <= edges[k + 1] if k == nbin - 1 else sigma < edges[k + 1])
        if m.sum() < 10:
            continue
        xs.append(float(np.median(sigma[m]))); ys.append(float(np.mean(err[m])))
    a, b = np.polyfit(xs, ys, 1)
    return float(a), float(b)


def run_seed(seed):
    runs = pur1.load_runs()
    split = pur1.make_splits(runs, seed)
    t0 = time.time()
    thr_ch = {ch: float(np.quantile(np.concatenate(
        [runs[i]["channels"][ch] for i in split["train"]]), 0.95)) for ch in pur1.EVAL_CHANNELS}

    shrink = _shrink_fit(runs, split, seed)
    print(f"[seed {seed}] shrinkage theta={np.round(shrink['theta'], 3).tolist()}", flush=True)

    Xc, sig_c, err_c, err_net_c = _cal_dataset(runs, split, seed, shrink)
    bad_c = (err_c > TAU).astype(float)
    print(f"[seed {seed}] cal samples={len(Xc)} bad_rate(mu_tilde)={bad_c.mean():.4f} "
          f"bad_rate(mu)={(err_net_c > TAU).mean():.4f}", flush=True)

    models = U2.fit_stack(Xc, err_c, TAU, seed=seed)
    r_lr_c, r_hgb_c, eh_c = U2.score_stack(models, Xc)
    lin_a, lin_b = _binned_line(sig_c, err_c)

    theta_flag_v1 = float(np.quantile(sig_c, 0.90))
    theta_safe_v1 = float(np.quantile(sig_c, 0.95))
    # v2 balanced: matched acceptance on cal (95% accept / 20% low-confidence flag)
    th_safe_v2 = float(np.quantile(r_hgb_c, 0.95))
    th_flag_v2 = float(np.quantile(r_hgb_c, 0.80))
    _acc = r_hgb_c <= th_safe_v2
    cov_safe_v2, risk_safe_v2 = float(_acc.mean()), float(bad_c[_acc].mean())
    _flg = r_hgb_c <= th_flag_v2
    cov_flag_v2, risk_flag_v2 = float(_flg.mean()), float(bad_c[_flg].mean())
    # v2 strict: risk-controlled thresholds via Wilson 95% UCB (targets 5% / 1%)
    th_safe_strict, cov_strict, risk_strict = U2.pick_threshold(r_hgb_c, bad_c, 0.05)
    th_flag_strict, cov_fstrict, risk_fstrict = U2.pick_threshold(r_hgb_c, bad_c, 0.01)
    if th_flag_strict > th_safe_strict:
        th_flag_strict = th_safe_strict
    th_safe_lr, cov_safe_lr, risk_safe_lr = U2.pick_threshold(r_lr_c, bad_c, 0.05)

    s_norm = err_c / (sig_c + C0)
    q = {str(al): U2.conformal_quantile(s_norm, al) for al in ALPHAS}
    q_abs = {str(al): U2.conformal_quantile(err_c, al) for al in ALPHAS}

    outdir = os.path.join(ROOT, "module", f"artifacts_npp_seed{seed}")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "uncertainty_v2.pkl"), "wb") as f:
        pickle.dump(models, f)
    art = {"seed": seed, "tau": TAU, "features": U2.FEATURES,
           "shrinkage": shrink, "lin_a": lin_a, "lin_b": lin_b,
           "theta_flag_v1": theta_flag_v1, "theta_safe_v1": theta_safe_v1,
           "theta_safe_v2": th_safe_v2, "theta_flag_v2": th_flag_v2,
           "v2_cal_accept_cov_safe": cov_safe_v2, "v2_cal_accept_risk_safe": risk_safe_v2,
           "v2_cal_accept_cov_flag": cov_flag_v2, "v2_cal_accept_risk_flag": risk_flag_v2,
           "theta_safe_strict": th_safe_strict, "theta_flag_strict": th_flag_strict,
           "strict_cal_cov": cov_strict, "strict_cal_risk": risk_strict,
           "theta_safe_lr": th_safe_lr, "lr_cal_cov": cov_safe_lr, "lr_cal_risk": risk_safe_lr,
           "conformal_c0": C0, "conformal_q_norm": q, "conformal_q_abs": q_abs,
           "n_cal_samples": int(len(Xc))}
    with open(os.path.join(outdir, "calibration_v2.json"), "w", encoding="utf-8") as f:
        json.dump(art, f, indent=2, ensure_ascii=False)
    print(f"[seed {seed}] cal done ({time.time()-t0:.0f}s) v1 th_safe={theta_safe_v1:.5f} "
          f"v2 theta_safe={th_safe_v2:.4f} theta_flag={th_flag_v2:.4f} "
          f"strict th={th_safe_strict:.4f} cov={cov_strict:.3f} calrisk={risk_strict:.3f}", flush=True)

    # ------------------------------------------------------------- test ----
    rows_s, rows_u, rows_d, rows_c = [], [], [], []
    for rid in split["test"]:
        for ch in pur1.EVAL_CHANNELS:
            refstate = alarm_state(runs[rid]["channels"][ch], thr_ch[ch], 0.004, 3)
            for cond in NZ.COND_NAMES:
                blk = _load(f"test_s{seed}_r{rid}_{ch}_{cond}.npz")
                raw = blk["raw"].astype(np.float64); ref = blk["ref"].astype(np.float64)
                mu = blk["estimate"].astype(np.float64); sig = blk["uncertainty"].astype(np.float64)
                pa = blk["anomaly_prob"].astype(np.float64); rep = blk["repair_applied"].astype(np.float64)
                w, nu, mt = U2.apply_shrinkage(raw, mu, sig, pa, rep, shrink)
                X = U2.build_features(raw, mt, sig, pa, rep, nu=nu, w=w, est_net=mu)
                r_lr, r_hgb, eh = U2.score_stack(models, X)
                e = np.abs(mt - ref); e_net = np.abs(mu - ref)
                sl = slice(WARM, None)
                key = {"seed": seed, "run": rid, "channel": ch, "cond": cond}
                rows_s.append({**key, "w_mean": float(w[sl].mean()),
                               "rmse_est": float(np.sqrt(np.mean((mu[sl] - ref[sl]) ** 2))),
                               **M.error_metrics(mt, ref, raw, WARM),
                               **M.alarm_metrics(mt, refstate, WARM, thr=thr_ch[ch])})
                # uncertainty-score quality evaluated on the SAME target (mu_tilde error)
                for nm, sc in (("sigma_v1", sig[sl]), ("risk_lr", r_lr[sl]),
                               ("risk_hgb", r_hgb[sl])):
                    rc = M.risk_coverage(sc, e[sl], TAU)
                    row = {**key, "score": nm, "auroc": M.auroc(sc, e[sl] > TAU),
                           "spearman": M.spearman(sc, e[sl]), **rc,
                           "ece": (M.ece_regression(lin_a * sig[sl] + lin_b, e[sl])
                                   if nm == "sigma_v1" else M.ece_regression(eh[sl], e[sl])),
                           "mean_score": float(np.mean(sc))}
                    rows_u.append(row)
                # decisions: v1 on mu with sigma gate, v2 on mu_tilde with risk gate
                for rule, score, center, ts, tf, ee in (
                        ("v1_sigma_quantile", sig, mu, theta_safe_v1, theta_flag_v1, e_net),
                        ("v2_calibrated_risk", r_hgb, mt, th_safe_v2, th_flag_v2, e),
                        ("v2_strict_risk", r_hgb, mt, th_safe_strict, th_flag_strict, e)):
                    g = U2.gate(score, center, ts, tf)
                    val = g["value"]; acc = g["accepted"][sl]
                    bad = ee[sl] > TAU
                    rows_d.append({**key, "rule": rule,
                                   "accepted_rate": float(acc.mean()),
                                   "degraded_rate": float(g["degraded"][sl].mean()),
                                   "low_conf_rate": float(g["low_confidence"][sl].mean()),
                                   "accepted_risk": float(bad[acc].mean()) if acc.any() else np.nan,
                                   "bad_capture_rate": float(g["degraded"][sl][bad].mean()) if bad.any() else np.nan,
                                   "rmse_final": float(np.sqrt(np.mean((val[sl] - ref[sl]) ** 2))),
                                   "rmse_est": float(np.sqrt(np.mean((center[sl] - ref[sl]) ** 2))),
                                   "max_held": int(g["held_steps"][sl].max()),
                                   "escalate_n": int(g["escalate"][sl].sum())})
                for alpha in ALPHAS:
                    qn, qa = q[str(alpha)], q_abs[str(alpha)]
                    out_n = M.interval_metrics(mt - qn * (sig + C0), mt + qn * (sig + C0), ref, WARM)
                    out_a = M.interval_metrics(mt - qa, mt + qa, ref, WARM)
                    rows_c.append({**key, "alpha": alpha, "method": "normalized_sigma", **out_n})
                    rows_c.append({**key, "alpha": alpha, "method": "absolute", **out_a})
    pd.DataFrame(rows_s).to_csv(os.path.join(RES, f"shrink_eval_seed_npp{seed}.csv"), index=False)
    pd.DataFrame(rows_u).to_csv(os.path.join(RES, f"uncertainty_eval_seed_npp{seed}.csv"), index=False)
    pd.DataFrame(rows_d).to_csv(os.path.join(RES, f"decision_eval_seed_npp{seed}.csv"), index=False)
    pd.DataFrame(rows_c).to_csv(os.path.join(RES, f"conformal_eval_seed_npp{seed}.csv"), index=False)
    print(f"[seed {seed}] evaluated in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    for s in seeds:
        run_seed(s)
