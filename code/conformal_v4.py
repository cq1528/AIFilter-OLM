"""Conformal-prediction stress tests beyond pooled split conformal (v4).

Reviewer round 2, point 3: split conformal is calibrated on only 4 runs (96
blocks) of strongly dependent samples, so the exchangeability assumption is
fragile; pooled split conformal already shows under-coverage on C6.  This
script compares four conformal constructions on the same PUR-1 test blocks:

  split_norm   pooled split conformal on normalised scores |e|/(sigma+c0)
  block_norm   block-level conformal: per-block (1-alpha) score quantile as
               the conformity statistic; guarantee is at block level
               P(coverage of a new block >= 1-alpha) >= 1-alpha.
               Requires ceil((n_cal_blocks + 1) (1 - alpha)) <= n_cal_blocks.
               With n_cal_blocks = 96 this holds for alpha >= 1/97 ~ 0.0103
               (so alpha = 0.05 is attainable, alpha = 0.01 is NOT: the code
               falls back to the maximum block statistic and the row at
               alpha = 0.01 is empirical only, flagged guarantee_attained=0).
  weighted_norm  Tibshirani et al. (2019) density-ratio weighted conformal:
               w(x) = dP_test/dP_cal estimated by logistic regression on the
               14 UQ features; weighted quantile per test block
  aci_norm     Gibbs & Candes (2021) adaptive conformal inference on the
               calibration quantile function, gamma=0.01, reset per block

Outputs
  results/conformal_v4_blocks.csv   per-block coverage / width
  results/conformal_v4_summary.csv  aggregate by method, alpha, cond
Usage: python conformal_v4.py [seeds...]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pur1 as D
import noise as NZ
import metrics as M
import uncertainty_v2 as U2

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
WARM = 64
C0 = 0.002
ALPHAS = (0.10, 0.05, 0.01)
ACI_GAMMA = 0.01


def load_cal(seed, shrink, conf_runs):
    """Conformal calibration blocks: scores s=|e|/(sigma+c0) after warm-up."""
    blocks = []  # (run, ch, cond, s)
    for rid in conf_runs:
        for ch in D.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                b = np.load(os.path.join(RES, "cache", f"cal_s{seed}_r{rid}_{ch}_{cond}.npz"))
                raw = b["raw"].astype(np.float64); ref = b["ref"].astype(np.float64)
                mu = b["estimate"].astype(np.float64); sg = b["uncertainty"].astype(np.float64)
                pa = b["anomaly_prob"].astype(np.float64); rp = b["repair_applied"].astype(np.float64)
                w, nu, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, shrink)
                sl = slice(WARM, None)
                s = np.abs(mt[sl] - ref[sl]) / (sg[sl] + C0)
                blocks.append((rid, ch, cond, s))
    return blocks


def load_test(seed, shrink, test_runs):
    blocks = []
    Xs = []
    for rid in test_runs:
        for ch in D.EVAL_CHANNELS:
            for cond in NZ.COND_NAMES:
                b = np.load(os.path.join(RES, "cache", f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                raw = b["raw"].astype(np.float64); ref = b["ref"].astype(np.float64)
                mu = b["estimate"].astype(np.float64); sg = b["uncertainty"].astype(np.float64)
                pa = b["anomaly_prob"].astype(np.float64); rp = b["repair_applied"].astype(np.float64)
                w, nu, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, shrink)
                sl = slice(WARM, None)
                s = np.abs(mt[sl] - ref[sl]) / (sg[sl] + C0)
                X = U2.build_features(raw, mt, sg, pa, rp, nu=nu, w=w, est_net=mu)
                blocks.append((rid, ch, cond, s, sg[sl] + C0))
                Xs.append(X[sl])
    return blocks, np.concatenate(Xs)


def weighted_quantile(scores, weights, level):
    """Smallest score with cumulative normalised weight >= level."""
    o = np.argsort(scores)
    s = np.asarray(scores)[o]; w = np.asarray(weights)[o]
    c = np.cumsum(w) / np.sum(w)
    j = np.searchsorted(c, level, side="left")
    return float(s[min(j, len(s) - 1)])


N_CAL_BLOCKS = 96  # 4 conformal runs x 3 channels x 8 conditions


def block_guarantee_attained(alpha):
    """Finite-sample block-level conformal guarantee exists iff
    ceil((n+1)(1-alpha)) <= n."""
    return int(np.ceil((N_CAL_BLOCKS + 1) * (1 - alpha)) <= N_CAL_BLOCKS)


def main(seeds=(0, 1, 2)):
    rows = []
    for seed in seeds:
        t0 = time.time()
        art = json.load(open(os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}",
                                          "calibration_v2.json"), encoding="utf-8"))
        shrink = {"theta": art["shrinkage"]["theta"], "lam": art["shrinkage"]["lam"]}
        conf_runs = art["conformal_runs"]
        runs = D.load_runs()
        split = D.make_splits(runs, seed)
        test_runs = sorted(int(v) for v in split["test"])
        cal = load_cal(seed, shrink, conf_runs)
        test, Xt = load_test(seed, shrink, test_runs)

        # pooled cal scores
        s_cal = np.concatenate([b[3] for b in cal])
        n_cal = len(s_cal)
        Xc = []
        for rid, ch, cond, s in cal:
            b = np.load(os.path.join(RES, "cache", f"cal_s{seed}_r{rid}_{ch}_{cond}.npz"))
            raw = b["raw"].astype(np.float64); mu = b["estimate"].astype(np.float64)
            sg = b["uncertainty"].astype(np.float64); pa = b["anomaly_prob"].astype(np.float64)
            rp = b["repair_applied"].astype(np.float64)
            w, nu, mt = U2.apply_shrinkage(raw, mu, sg, pa, rp, shrink)
            Xc.append(U2.build_features(raw, mt, sg, pa, rp, nu=nu, w=w, est_net=mu)[WARM:])
        Xc = np.concatenate(Xc)

        # density ratio w(x) = p_test(x)/p_cal(x) via logistic regression
        st = StandardScaler().fit(np.vstack([Xc[::3], Xt[::3]]))
        zc = st.transform(Xc[::3]); zt = st.transform(Xt[::3])
        Z = np.vstack([zc, zt]); y = np.r_[np.zeros(len(zc)), np.ones(len(zt))]
        lr = LogisticRegression(max_iter=300, C=1.0).fit(Z, y)
        pc = lr.predict_proba(st.transform(Xc))[:, 1]
        pt = lr.predict_proba(st.transform(Xt))[:, 1]
        wc = np.clip(pc / np.clip(1.0 - pc, 1e-4, 1.0) * n_cal / len(Xt), 0.02, 50.0)
        wt = np.clip(pt / np.clip(1.0 - pt, 1e-4, 1.0), 0.02, 50.0)
        print(f"[seed {seed}] density-ratio weights: cal med={np.median(wc):.2f} "
              f"test med={np.median(wt):.2f} ESS={wc.sum()**2/np.sum(wc**2):.0f}/{n_cal}", flush=True)

        for alpha in ALPHAS:
            lvl = 1.0 - alpha
            q_split = U2.conformal_quantile(s_cal, alpha)
            # block-level conformal: per-block (1-alpha) quantile of scores
            sb = np.array([np.quantile(b[3], lvl) for b in cal])
            q_block = U2.conformal_quantile(sb, alpha)
            # weighted conformal: normalised cumulative weights incl. test mass
            # ACI: calibration quantile function lookup
            s_sorted = np.sort(s_cal)
            ncs = len(s_sorted)

            def qfun(level):
                if level <= 0:
                    return 0.0
                if level >= 1:
                    return float(s_sorted[-1])
                pos = level * (ncs - 1)
                i0 = int(np.floor(pos)); f = pos - i0
                return float(s_sorted[i0] + f * (s_sorted[min(i0 + 1, ncs - 1)] - s_sorted[i0]))

            # weighted quantile per block (denominator includes mean test weight)
            ends = np.cumsum([len(b[3]) for b in test])
            starts = np.r_[0, ends[:-1]]
            test_wbar = np.array([wt[a:b].mean() for a, b in zip(starts, ends)])
            denom = wc.sum() + test_wbar
            order = np.argsort(s_cal); ss = s_cal[order]; cw = np.cumsum(wc[order])
            qw_b = np.empty(len(test))
            for k in range(len(test)):
                target = lvl * denom[k]
                j = np.searchsorted(cw, target, side="left")
                qw_b[k] = float(ss[min(j, ncs - 1)])

            # per block evaluation
            for i, (rid, ch, cond, s, scale) in enumerate(test):
                # 1) pooled split
                cov = float(np.mean(s <= q_split))
                width = 2 * q_split * float(np.mean(scale))
                rows.append(dict(seed=seed, run=rid, channel=ch, cond=cond, method="split_norm",
                                 alpha=alpha, coverage=cov, mean_width=width, n=len(s),
                                 block_pass=bool(cov >= lvl)))
                # 2) block-level
                cov = float(np.mean(s <= q_block))
                width = 2 * q_block * float(np.mean(scale))
                rows.append(dict(seed=seed, run=rid, channel=ch, cond=cond, method="block_norm",
                                 alpha=alpha, coverage=cov, mean_width=width, n=len(s),
                                 block_pass=bool(cov >= lvl),
                                 guarantee_attained=block_guarantee_attained(alpha)))
                # 3) weighted
                qw = qw_b[i]
                cov = float(np.mean(s <= qw))
                width = 2 * qw * float(np.mean(scale))
                rows.append(dict(seed=seed, run=rid, channel=ch, cond=cond, method="weighted_norm",
                                 alpha=alpha, coverage=cov, mean_width=width, n=len(s),
                                 block_pass=bool(cov >= lvl)))
                # 4) ACI on the calibration quantile function
                a_t = alpha
                hits = 0
                widths = 0.0
                for sv in s:
                    q_t = qfun(1.0 - a_t)
                    miss = sv > q_t
                    if not miss:
                        hits += 1
                    a_t = min(0.5, max(0.002, a_t + ACI_GAMMA * (alpha - (1.0 if miss else 0.0))))
                    widths += 2 * q_t
                cov = hits / len(s)
                width = widths / len(s) * float(np.mean(scale))
                rows.append(dict(seed=seed, run=rid, channel=ch, cond=cond, method="aci_norm",
                                 alpha=alpha, coverage=cov, mean_width=width, n=len(s),
                                 block_pass=bool(cov >= lvl)))
        print(f"[seed {seed}] done in {time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "conformal_v4_blocks.csv"), index=False)
    g = (df.groupby(["method", "alpha", "cond"])
           .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                width_mean=("mean_width", "mean"), block_pass_rate=("block_pass", "mean"),
                n_blocks=("coverage", "size"), guarantee_attained=("guarantee_attained", "max")).reset_index())
    ga = (df.groupby(["method", "alpha"])
            .agg(coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
                 width_mean=("mean_width", "mean"), block_pass_rate=("block_pass", "mean"),
                 n_blocks=("coverage", "size"), guarantee_attained=("guarantee_attained", "max")).reset_index())
    ga["cond"] = "ALL"
    out = pd.concat([g, ga], ignore_index=True)
    out.to_csv(os.path.join(RES, "conformal_v4_summary.csv"), index=False)
    print(out[out.cond == "ALL"].round(3).to_string(index=False))


if __name__ == "__main__":
    ss = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    main(ss)
