"""v3 calibration protocol: independent fit / conformal subsets, probabilistic
ECE, factorial gate ablation and conservative-fallback gate output.

Changes w.r.t. the original v2 calibration:
  * the 8 held-out calibration runs of each outer seed are split (seeded
    permutation) into 4 FIT runs and 4 CONFORMAL runs;
  * shrinkage theta, risk models (logistic / HistGBDT), gate thresholds,
    sigma -> P(bad) isotonic map and the sigma -> E|e| line are fitted on FIT;
  * split-conformal quantiles q_norm / q_abs are computed on CONFORMAL only;
  * v1 sigma quantile thresholds (legacy heuristic baseline) are kept at the
    90/95 % quantiles of sigma over all 8 calibration runs so that the legacy
    baseline and the SCADE v1 constants are reproduced unchanged;
  * probability-scale ECE (binary calibration of P(bad)) is computed for
    sigma_iso, risk_lr and risk_hgb;
  * decision evaluation covers factorial rules (v1/v2 score x hold/fallback
    output) so that the contribution of the point estimate and of the risk
    score can be separated.

Usage: python calibrate_v3.py pur1 [seeds...]   |   python calibrate_v3.py npp [seeds...]
Outputs (overwrite): artifacts_*_seed{s}/{uncertainty_v2.pkl,iso_sigma.pkl,calibration_v2.json}
                     results/{shrink,uncertainty,decision,conformal}_eval_seed{s}.csv  (PUR-1)
                     results/{...}_seed_npp{s}.csv                                    (NPP)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import noise as NZ
import metrics as M
import uncertainty_v2 as U2
from aifilter.simulator import alarm_state

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
TAU = 0.02
WARM = 64
ALPHAS = (0.10, 0.05, 0.01)
C0 = 0.002
N_FIT = 4


def ece_prob(prob, bad, n_bins=10):
    """Expected calibration error of a probability score (equal-frequency bins)."""
    prob = np.asarray(prob, np.float64); bad = np.asarray(bad, np.float64)
    edges = np.quantile(prob, np.linspace(0, 1, n_bins + 1))
    tot, wsum = 0.0, 0.0
    for k in range(n_bins):
        m = (prob >= edges[k]) & (prob <= edges[k + 1] if k == n_bins - 1 else prob < edges[k + 1])
        if m.sum() < 5:
            continue
        w = float(m.mean())
        tot += w * abs(float(prob[m].mean()) - float(bad[m].mean())); wsum += w
    return float(tot / max(wsum, 1e-12))


class Ctx:
    def __init__(self, ds):
        self.ds = ds
        if ds == "pur1":
            import pur1 as D
            self.D = D
            self.CACHE = os.path.join(RES, "cache")
            self.art_name = "artifacts_pur1_seed{}"
            self.sfx = ""
        else:
            import npp as D
            self.D = D
            self.CACHE = os.path.join(RES, "cache_npp")
            self.art_name = "artifacts_npp_seed{}"
            self.sfx = "_npp"

    def load(self, key):
        d = np.load(os.path.join(self.CACHE, key))
        return {k: d[k] for k in d.files}


def fit_rids_and_conf(split, seed):
    cal = list(split["cal"])
    rng = np.random.default_rng(9000 + seed)
    perm = rng.permutation(cal)
    return sorted(int(v) for v in perm[:N_FIT]), sorted(int(v) for v in perm[N_FIT:])


def shrink_fit(ctx, rids, seed):
    RAW, MU, REF, SG, PA, RP = [], [], [], [], [], []
    for rid in rids:
        for ch in ctx.D.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                b = ctx.load(f"cal_s{seed}_r{rid}_{ch}_{cond}.npz")
                sl = slice(WARM, None)
                RAW.append(b["raw"].astype(np.float64)[sl])
                MU.append(b["estimate"].astype(np.float64)[sl])
                REF.append(b["ref"].astype(np.float64)[sl])
                SG.append(b["uncertainty"].astype(np.float64)[sl])
                PA.append(b["anomaly_prob"].astype(np.float64)[sl])
                RP.append(b["repair_applied"].astype(np.float64)[sl])
    cat = lambda L: np.concatenate(L)
    return U2.fit_shrinkage(cat(RAW), cat(MU), cat(SG), cat(PA), cat(RP), cat(REF), lam=1e-3)


def cal_dataset(ctx, rids, seed, shrink):
    Xs, sig, err, err_net = [], [], [], []
    for rid in rids:
        for ch in ctx.D.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                b = ctx.load(f"cal_s{seed}_r{rid}_{ch}_{cond}.npz")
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


def conformal_scores(ctx, rids, seed, shrink):
    s_norm, e_abs = [], []
    for rid in rids:
        for ch in ctx.D.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                b = ctx.load(f"cal_s{seed}_r{rid}_{ch}_{cond}.npz")
                raw = b["raw"].astype(np.float64); ref = b["ref"].astype(np.float64)
                mu = b["estimate"].astype(np.float64); sg = b["uncertainty"].astype(np.float64)
                pa = b["anomaly_prob"].astype(np.float64); rp = b["repair_applied"].astype(np.float64)
                w, nu, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, shrink)
                sl = slice(WARM, None)
                e = np.abs(mt[sl] - ref[sl])
                s_norm.append(e / (sg[sl] + C0)); e_abs.append(e)
    return np.concatenate(s_norm), np.concatenate(e_abs)


def binned_line(sigma, err, nbin=20):
    edges = np.quantile(sigma, np.linspace(0, 1, nbin + 1))
    xs, ys = [], []
    for k in range(nbin):
        m = (sigma >= edges[k]) & (sigma <= edges[k + 1] if k == nbin - 1 else sigma < edges[k + 1])
        if m.sum() < 10:
            continue
        xs.append(float(np.median(sigma[m]))); ys.append(float(np.mean(err[m])))
    a, b = np.polyfit(xs, ys, 1)
    return float(a), float(b)


def sigma_v1_thresholds(ctx, seed, split):
    vals = []
    for rid in split["cal"]:
        for ch in ctx.D.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                b = ctx.load(f"cal_s{seed}_r{rid}_{ch}_{cond}.npz")
                vals.append(b["uncertainty"].astype(np.float64)[WARM:])
    s = np.concatenate(vals)
    return float(np.quantile(s, 0.90)), float(np.quantile(s, 0.95))


def run_seed(ctx, seed):
    t0 = time.time()
    D = ctx.D
    runs = D.load_runs()
    split = D.make_splits(runs, seed)
    fit_rids, conf_rids = fit_rids_and_conf(split, seed)
    print(f"[{ctx.ds} seed {seed}] fit={fit_rids} conf={conf_rids}", flush=True)

    shrink = shrink_fit(ctx, fit_rids, seed)
    Xc, sig_c, err_c, err_net_c = cal_dataset(ctx, fit_rids, seed, shrink)
    bad_c = (err_c > TAU).astype(float)
    models = U2.fit_stack(Xc, err_c, TAU, seed=seed)
    r_lr_c, r_hgb_c, eh_c = U2.score_stack(models, Xc)
    lin_a, lin_b = binned_line(sig_c, err_c)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(sig_c, bad_c)

    th_flag_v1, th_safe_v1 = sigma_v1_thresholds(ctx, seed, split)
    th_safe_v2 = float(np.quantile(r_hgb_c, 0.95))
    th_flag_v2 = float(np.quantile(r_hgb_c, 0.80))
    th_safe_strict, cov_strict, risk_strict = U2.pick_threshold(r_hgb_c, bad_c, 0.05)
    th_flag_strict, cov_fstrict, risk_fstrict = U2.pick_threshold(r_hgb_c, bad_c, 0.01)
    if th_flag_strict > th_safe_strict:
        th_flag_strict = th_safe_strict
    th_safe_lr, cov_safe_lr, risk_safe_lr = U2.pick_threshold(r_lr_c, bad_c, 0.05)

    s_norm_c, e_abs_c = conformal_scores(ctx, conf_rids, seed, shrink)
    q = {str(al): U2.conformal_quantile(s_norm_c, al) for al in ALPHAS}
    q_abs = {str(al): U2.conformal_quantile(e_abs_c, al) for al in ALPHAS}

    outdir = os.path.join(ROOT, "module", ctx.art_name.format(seed))
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "uncertainty_v2.pkl"), "wb") as f:
        pickle.dump(models, f)
    with open(os.path.join(outdir, "iso_sigma.pkl"), "wb") as f:
        pickle.dump(iso, f)
    art = {"seed": seed, "tau": TAU, "features": U2.FEATURES,
           "protocol": "v3: 4 fit runs / 4 conformal runs",
           "fit_runs": fit_rids, "conformal_runs": conf_rids,
           "shrinkage": shrink, "lin_a": lin_a, "lin_b": lin_b,
           "theta_flag_v1": th_flag_v1, "theta_safe_v1": th_safe_v1,
           "theta_safe_v2": th_safe_v2, "theta_flag_v2": th_flag_v2,
           "theta_safe_strict": th_safe_strict, "theta_flag_strict": th_flag_strict,
           "strict_cal_cov": cov_strict, "strict_cal_risk": risk_strict,
           "theta_safe_lr": th_safe_lr, "lr_cal_cov": cov_safe_lr, "lr_cal_risk": risk_safe_lr,
           "conformal_c0": C0, "conformal_q_norm": q, "conformal_q_abs": q_abs,
           "n_fit_samples": int(len(Xc)), "n_conformal_scores": int(len(s_norm_c))}
    with open(os.path.join(outdir, "calibration_v2.json"), "w", encoding="utf-8") as f:
        json.dump(art, f, indent=2, ensure_ascii=False)
    print(f"[{ctx.ds} seed {seed}] fit done ({time.time()-t0:.0f}s) n_fit={len(Xc)} "
          f"th_v2={th_safe_v2:.4f}/{th_flag_v2:.4f} strict={th_safe_strict:.4f} "
          f"q95={q['0.05']:.3f} qabs95={q_abs['0.05']:.4f}", flush=True)

    # ------------------------------------------------------------- test ----
    rows_s, rows_u, rows_d, rows_c = [], [], [], []
    for rid in split["test"]:
        for ch in D.EVAL_CHANNELS:
            refstate = alarm_state(runs[rid]["channels"][ch],
                                   float(np.quantile(np.concatenate([runs[i]["channels"][ch] for i in split["train"]]), 0.95)),
                                   0.004, 3)
            for cond in NZ.COND_NAMES:
                blk = ctx.load(f"test_s{seed}_r{rid}_{ch}_{cond}.npz")
                raw = blk["raw"].astype(np.float64); ref = blk["ref"].astype(np.float64)
                mu = blk["estimate"].astype(np.float64); sig = blk["uncertainty"].astype(np.float64)
                pa = blk["anomaly_prob"].astype(np.float64); rep = blk["repair_applied"].astype(np.float64)
                w, nu, mt = U2.apply_shrinkage(raw, mu, sig, pa, rep, shrink)
                X = U2.build_features(raw, mt, sig, pa, rep, nu=nu, w=w, est_net=mu)
                r_lr, r_hgb, eh = U2.score_stack(models, X)
                sl = slice(WARM, None)
                e = np.abs(mt - ref); e_net = np.abs(mu - ref)
                bad = e[sl] > TAU
                key = {"seed": seed, "run": rid, "channel": ch, "cond": cond}
                rows_s.append({**key, "w_mean": float(w[sl].mean()),
                               "rmse_est": float(np.sqrt(np.mean((mu[sl] - ref[sl]) ** 2))),
                               **M.error_metrics(mt, ref, raw, WARM),
                               **M.alarm_metrics(mt, refstate, WARM, thr=float(np.quantile(
                                   np.concatenate([runs[i]["channels"][ch] for i in split["train"]]), 0.95)))})
                # ---------------- uncertainty scores ------------------------
                p_iso = iso.predict(sig[sl])
                for nm, sc, pr in (("sigma_v1", sig[sl], None),
                                   ("sigma_iso", p_iso, p_iso),
                                   ("risk_lr", r_lr[sl], r_lr[sl]),
                                   ("risk_hgb", r_hgb[sl], r_hgb[sl])):
                    rc = M.risk_coverage(sc, e[sl], TAU)
                    rows_u.append({**key, "score": nm, "auroc": M.auroc(sc, bad),
                                   "spearman": M.spearman(sc, e[sl]), **rc,
                                   "ece_prob": (ece_prob(pr, bad) if pr is not None else np.nan),
                                   "ece_reg": (M.ece_regression(lin_a * sig[sl] + lin_b, e[sl])
                                               if nm == "sigma_v1" else
                                               (M.ece_regression(eh[sl], e[sl]) if nm in ("risk_lr", "risk_hgb") else np.nan)),
                                   "mean_score": float(np.mean(sc)), "bad_rate": float(bad.mean())})
                # ---------------- decision rules (factorial) ----------------
                def rule_row(rname, g, center, basis):
                    acc = g["accepted"][sl]; deg = g["degraded"][sl]
                    val = g["value"][sl]
                    b = basis[sl] > TAU
                    return {**key, "rule": rname,
                            "accepted_rate": float(acc.mean()), "degraded_rate": float(deg.mean()),
                            "low_conf_rate": float(g["low_confidence"][sl].mean()),
                            "accepted_risk": float(b[acc].mean()) if acc.any() else np.nan,
                            "bad_capture_rate": float(deg[b].mean()) if b.any() else np.nan,
                            "rmse_final": float(np.sqrt(np.mean((val - ref[sl]) ** 2))),
                            "rmse_est": float(np.sqrt(np.mean((center[sl] - ref[sl]) ** 2))),
                            "final_bad_rate": float(np.mean(np.abs(val - ref[sl]) > TAU)),
                            "max_held": int(g["held_steps"][sl].max()),
                            "escalate_n": int(g["escalate"][sl].sum())}
                g1 = U2.gate(sig, mu, th_safe_v1, th_flag_v1)
                rows_d.append(rule_row("v1_sigma_hold_on_mu", g1, mu, e_net))
                g2 = U2.gate(sig, mt, th_safe_v1, th_flag_v1)
                rows_d.append(rule_row("v1_sigma_hold_on_shrunk", g2, mt, e))
                g3 = U2.gate_select(sig, mt, mu, th_safe_v1, th_flag_v1)
                rows_d.append(rule_row("v1_sigma_select", g3, mt, e))
                g4 = U2.gate(r_hgb, mt, th_safe_v2, th_flag_v2)
                rows_d.append(rule_row("v2_risk_hold_on_shrunk", g4, mt, e))
                g5 = U2.gate_select(r_hgb, mt, mu, th_safe_v2, th_flag_v2)
                rows_d.append(rule_row("v2_risk_select", g5, mt, e))
                g6 = U2.gate_select(r_hgb, mt, mu, th_safe_strict, th_flag_strict)
                rows_d.append(rule_row("v2_strict_select", g6, mt, e))
                # ---------------- conformal intervals ----------------------
                for alpha in ALPHAS:
                    qn, qa = q[str(alpha)], q_abs[str(alpha)]
                    out_n = M.interval_metrics(mt - qn * (sig + C0), mt + qn * (sig + C0), ref, WARM)
                    out_a = M.interval_metrics(mt - qa, mt + qa, ref, WARM)
                    rows_c.append({**key, "alpha": alpha, "method": "normalized_sigma", **out_n})
                    rows_c.append({**key, "alpha": alpha, "method": "absolute", **out_a})
    sfx = ctx.sfx
    pd.DataFrame(rows_s).to_csv(os.path.join(RES, f"shrink_eval_seed{sfx}{seed}.csv"), index=False)
    pd.DataFrame(rows_u).to_csv(os.path.join(RES, f"uncertainty_eval_seed{sfx}{seed}.csv"), index=False)
    pd.DataFrame(rows_d).to_csv(os.path.join(RES, f"decision_eval_seed{sfx}{seed}.csv"), index=False)
    pd.DataFrame(rows_c).to_csv(os.path.join(RES, f"conformal_eval_seed{sfx}{seed}.csv"), index=False)
    print(f"[{ctx.ds} seed {seed}] evaluated in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "pur1"
    seeds = [int(a) for a in sys.argv[2:]] or [0, 1, 2]
    ctx = Ctx(ds)
    for s in seeds:
        run_seed(ctx, s)
