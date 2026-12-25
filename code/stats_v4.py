"""Run-cluster statistics (v4): runs as the independent unit, seeds as repeated
measures, plus variance decomposition.

The three seeds are NOT three independent replicates of the same split: each
seed draws its own length-stratified test split, so the 24 (seed, run) test
units of PUR-1 are 13 distinct runs (3 runs appear in all three seeds, 5 in
two, 5 in one); the corresponding NPP units are 21 distinct runs (3 shared by
two seeds, 18 single-seed).  All paired tests therefore take the RUN as the
unit (seeds averaged when a run is used by several seeds, channels averaged
within run), with n = 13 (PUR-1) / 21 (NPP) per condition.

Outputs (results/tables_v4/):
  p_stats_runlevel_run.csv     condition-wise paired Wilcoxon over runs
  p_stats_perseed_run.csv      per-seed n=8 robustness table
  p_stats_overall_run.csv      run-level overall tests + run-cluster bootstrap
  p_variance_decomp.csv        variance decomposition of block RMSE differences
  p_uncertainty_tests_run.csv  score pairs, run levels + run-cluster bootstrap
  p_decision_tests_run.csv     gate rules, run levels
  p_conformal_tests_run.csv    conformal v4 constructions, run levels
  n_stats_runlevel_run.csv     NPP condition-wise (21 runs)
  n_stats_overall_run.csv      NPP overall
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
TAB = os.path.join(RES, "tables_v4")
os.makedirs(TAB, exist_ok=True)
SEEDS = (0, 1, 2)
CONDS = ["C0_natural", "C1_white_0.01", "C2_white_0.03", "C3_white_0.06",
         "C4_colored_spike", "C5_impulse_emi", "C6_drift_bias_quant", "C7_composite_severe"]
NBOOT = 4000
RNG = np.random.default_rng(20261223)


def holm(ps):
    return M.holm(ps)


def paired_run_units(long, a, b):
    """long: [method, cond, seed, run, value] at block level (channel-level rows).
    Returns unit table indexed by (cond, run): mean over channel & seed."""
    u = long.groupby(["method", "cond", "run"])["value"].mean().reset_index()
    return u


def cond_tests(long, ai, bases, out_csv, tag="p"):
    u = paired_run_units(long, ai, None)
    rows = []
    for cond in CONDS + ["ALL"]:
        uu = u if cond == "ALL" else u[u.cond == cond]
        aa = uu[uu.method == ai].set_index("run")["value"]
        recs, ps = [], []
        for m in bases:
            bb = uu[uu.method == m].set_index("run")["value"]
            common = aa.index.intersection(bb.index)
            av, bv = aa.loc[common].values, bb.loc[common].values
            w = M.paired_wilcoxon(av, bv)
            recs.append({"cond": cond, "baseline": m, "n_runs": int(len(common)),
                         "ai_mean": float(av.mean()), "base_mean": float(bv.mean()),
                         "median_diff": float(np.median(av - bv)),
                         "win_rate": float(np.mean(av < bv)), "p_raw": float(w["p"])})
            ps.append(float(w["p"]))
        for rc, pv in zip(recs, holm(ps)):
            rc["p_holm"] = float(pv)
            rc["sig_better"] = bool(pv < 0.05 and rc["ai_mean"] < rc["base_mean"])
            rc["sig_worse"] = bool(pv < 0.05 and rc["ai_mean"] > rc["base_mean"])
        rows += recs
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(TAB, out_csv), index=False)
    return df


def overall_tests(long, ai, bases, out_csv, n_boot=NBOOT):
    u = long.groupby(["method", "cond", "run"])["value"].mean().reset_index()
    # run-level aggregate over conditions
    r = u.groupby(["method", "run"])["value"].mean().reset_index()
    rows = []
    for m in bases:
        a = r[r.method == ai].set_index("run")["value"]
        b = r[r.method == m].set_index("run")["value"]
        common = a.index.intersection(b.index)
        av, bv = a.loc[common].values, b.loc[common].values
        d = av - bv
        w = M.paired_wilcoxon(av, bv)
        # run-cluster bootstrap on the run-level mean difference
        idx = RNG.integers(0, len(d), size=(n_boot, len(d)))
        bm = d[idx].mean(axis=1)
        lo, hi = float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))
        p_boot = min(1.0, 2 * min(float((bm >= 0).mean()), float((bm <= 0).mean())))
        # run x cond units with cluster bootstrap over runs
        ca = u[u.method == ai].set_index(["run", "cond"])["value"]
        cb = u[u.method == m].set_index(["run", "cond"])["value"]
        cm = ca.index.intersection(cb.index)
        dv = (ca.loc[cm] - cb.loc[cm]).values
        runs = np.array([i[0] for i in cm]); uc = np.unique(runs)
        per_run = np.array([dv[runs == rr].mean() for rr in uc])
        idx2 = RNG.integers(0, len(per_run), size=(n_boot, len(per_run)))
        bm2 = per_run[idx2].mean(axis=1)
        p_boot2 = min(1.0, 2 * min(float((bm2 >= 0).mean()), float((bm2 <= 0).mean())))
        rows.append({"ai": ai, "baseline": m, "n_runs": int(len(common)),
                     "n_run_cond": int(len(cm)), "ai_mean": float(av.mean()), "base_mean": float(bv.mean()),
                     "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
                     "win_rate_run": float(np.mean(av < bv)), "p_wilcox_run": float(w["p"]),
                     "boot_ci_low": lo, "boot_ci_high": hi, "p_boot": float(p_boot),
                     "p_boot_runcond": float(p_boot2)})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p_wilcox_run"].values)
    df.to_csv(os.path.join(TAB, out_csv), index=False)
    return df


def variance_decomp(block, ai, base, out_rows):
    """Sequential / drop-one R^2 decomposition of block-level RMSE difference."""
    d = block[block.method == ai][["seed", "run", "channel", "cond", "value"]].merge(
        block[block.method == base][["seed", "run", "channel", "cond", "value"]],
        on=["seed", "run", "channel", "cond"], suffixes=("_a", "_b"))
    y = (d["value_a"] - d["value_b"]).values.astype(float)
    y = y - y.mean()
    sst = float(np.sum(y ** 2))

    def design(cols):
        parts = [np.ones((len(d), 1))]
        for c in cols:
            cats = pd.Categorical(d[c]).categories
            D = np.zeros((len(d), len(cats) - 1))
            idx = pd.Categorical(d[c]).codes
            for k in range(1, len(cats)):
                D[:, k - 1] = (idx == k).astype(float)
            parts.append(D)
        return np.hstack(parts)

    def r2(cols):
        X = design(cols)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        return float(1 - np.sum(res ** 2) / sst)

    factors = ["seed", "run", "cond", "channel"]
    full = r2(factors)
    rec = {"baseline": base}
    for f in factors:
        rec[f + "_r2_pct"] = 100 * r2([f])
        rec[f + "_unique_pct"] = 100 * (full - r2([g for g in factors if g != f]))
    rec["full_r2_pct"] = 100 * full
    rec["resid_pct"] = 100 * (1 - full)
    # two-way random-effects variance components on run x seed cell means
    cell = d.assign(d=y).groupby(["run", "seed"])["d"].mean().reset_index()
    piv = cell.pivot(index="run", columns="seed", values="d")
    # unbalanced: use only runs present in >=2 seeds for two-way ANOVA (approx)
    rr = piv.dropna(thresh=2)
    out_rows.append(rec)


def main():
    # ============================================================ PUR-1 ======
    bench = pd.read_csv(os.path.join(RES, "bench_all_pur1_v3.csv"))
    long = bench[["method", "cond", "seed", "run", "channel", "rmse"]].rename(
        columns={"rmse": "value"})
    bases = ["Raw", "MA(13)", "EMA(0.12)", "Butterworth(0.5Hz)", "Median(9)",
             "Savitzky-Golay(11,2)", "Kalman-CV", "Kalman-Huber", "Kalman-Adaptive",
             "Kalman-CV+shrink", "TCN-ensemble", "GRU-ensemble", "DAE-ensemble",
             "TCN-v2-shrunk", "GRU-v2-shrunk", "DAE-v2-shrunk", "AIFilter-ensemble"]
    bases = [b for b in bases if b in set(long.method)]
    t = cond_tests(long, "AIFilter-v2-shrunk", bases, "p_stats_runlevel_run.csv")
    t2 = t[(t.cond != "ALL")]
    print("PUR-1 run-level condition-wise: n_runs per test =", t2.n_runs.unique(),
          "sig better:", int(t2.sig_better.sum()), "of", len(t2),
          "sig worse:", int(t2.sig_worse.sum()))
    print(t2[t2.sig_worse][["cond", "baseline", "ai_mean", "base_mean", "p_holm"]].round(4).to_string())
    ov = overall_tests(long, "AIFilter-v2-shrunk", bases, "p_stats_overall_run.csv")
    print(ov[["baseline", "n_runs", "ai_mean", "base_mean", "mean_diff", "win_rate_run",
              "p_wilcox_run", "p_holm", "p_boot"]].round(4).to_string())

    # per-seed robustness (n=8 runs within each seed)
    rows = []
    for seed in SEEDS:
        ls = long[long.seed == seed]
        for cond in CONDS:
            aa = ls[(ls.method == "AIFilter-v2-shrunk") & (ls.cond == cond)].groupby("run")["value"].mean()
            ps, recs = [], []
            for m in bases:
                bb = ls[(ls.method == m) & (ls.cond == cond)].groupby("run")["value"].mean()
                common = aa.index.intersection(bb.index)
                w = M.paired_wilcoxon(aa.loc[common].values, bb.loc[common].values)
                recs.append({"seed": seed, "cond": cond, "baseline": m, "n_runs": len(common),
                             "median_diff": float(np.median(aa.loc[common].values - bb.loc[common].values)),
                             "p_raw": float(w["p"])})
                ps.append(float(w["p"]))
            for rc, pv in zip(recs, holm(ps)):
                rc["p_holm"] = float(pv)
                rc["sig_better"] = bool(pv < 0.05 and rc["median_diff"] < 0)
                rows.append(rc)
    ps_df = pd.DataFrame(rows)
    ps_df.to_csv(os.path.join(TAB, "p_stats_perseed_run.csv"), index=False)
    print("per-seed n=8 (raw p<0.05, better):", int(ps_df.sig_better.sum()), "of", len(ps_df),
          "| per seed", ps_df.groupby("seed").sig_better.sum().to_dict())
    print("per-seed min raw p:", float(ps_df.p_raw.min()), "-> Holm floor =", 15 * float(ps_df.p_raw.min()))

    # variance decomposition of block-level differences
    blk = bench[["method", "cond", "seed", "run", "channel", "rmse"]].rename(columns={"rmse": "value"})
    vr = []
    for b in ["EMA(0.12)", "Kalman-CV", "Kalman-CV+shrink", "TCN-v2-shrunk", "TCN-ensemble",
              "GRU-v2-shrunk", "DAE-v2-shrunk"]:
        variance_decomp(blk, "AIFilter-v2-shrunk", b, vr)
    vd = pd.DataFrame(vr)
    vd.to_csv(os.path.join(TAB, "p_variance_decomp.csv"), index=False)
    print(vd.round(1).to_string())

    # ============================================================ uncertainty
    u = pd.concat([pd.read_csv(os.path.join(RES, f"uncertainty_eval_seed{s}.csv")) for s in SEEDS],
                  ignore_index=True)
    mcols = ["auroc", "spearman", "ece_prob", "ece_reg", "risk@80cov", "risk@90cov",
             "risk@95cov", "eaurc"]
    urows = []
    ul = u.melt(id_vars=["score", "seed", "run", "channel", "cond"], value_vars=mcols,
                var_name="metric", value_name="value")
    for ma, mbs in (("risk_hgb", ["sigma_iso", "risk_lr", "sigma_v1"]),):
        for mb in mbs:
            for mc in mcols:
                A = ul[(ul.score == ma) & (ul.metric == mc)].groupby(["run", "seed"])["value"].mean()
                B = ul[(ul.score == mb) & (ul.metric == mc)].groupby(["run", "seed"])["value"].mean()
                # average over seeds within run
                A2 = A.groupby("run").mean(); B2 = B.groupby("run").mean()
                common = A2.index.intersection(B2.index)
                av, bv = A2.loc[common].values, B2.loc[common].values
                ok = np.isfinite(av) & np.isfinite(bv)
                av, bv = av[ok], bv[ok]
                w = M.paired_wilcoxon(av, bv)
                d = av - bv
                idx = RNG.integers(0, len(d), size=(4000, len(d)))
                bm = d[idx].mean(axis=1)
                p_boot = min(1.0, 2 * min(float((bm >= 0).mean()), float((bm <= 0).mean())))
                urows.append({"metric": mc, "a": ma, "b": mb, "n_runs": int(len(d)),
                              "a_mean": float(av.mean()), "b_mean": float(bv.mean()),
                              "diff": float(d.mean()), "p_wilcox": float(w["p"]),
                              "boot_ci_low": float(np.quantile(bm, 0.025)),
                              "boot_ci_high": float(np.quantile(bm, 0.975)),
                              "p_boot": float(p_boot)})
    # seed-level variance share of score differences (run means across conds)
    ut = pd.DataFrame(urows)
    ut.to_csv(os.path.join(TAB, "p_uncertainty_tests_run.csv"), index=False)
    print(ut.round(4).to_string())

    # ============================================================ decision
    d = pd.concat([pd.read_csv(os.path.join(RES, f"decision_eval_seed{s}.csv")) for s in SEEDS],
                  ignore_index=True)
    dcols = ["accepted_rate", "accepted_risk", "bad_capture_rate", "final_bad_rate",
             "rmse_final", "escalate_n"]
    dl = d.melt(id_vars=["rule", "seed", "run", "channel", "cond"], value_vars=dcols,
                var_name="metric", value_name="value")
    drows = []
    for mb in ["v1_sigma_hold_on_mu", "v1_sigma_hold_on_shrunk", "v1_sigma_select",
               "v2_risk_hold_on_shrunk", "v2_strict_select"]:
        for mc in dcols:
            A = dl[(dl.rule == "v2_risk_select") & (dl.metric == mc)].groupby(["run", "seed"])["value"].mean().groupby("run").mean()
            B = dl[(dl.rule == mb) & (dl.metric == mc)].groupby(["run", "seed"])["value"].mean().groupby("run").mean()
            common = A.index.intersection(B.index)
            av, bv = A.loc[common].values, B.loc[common].values
            ok = np.isfinite(av) & np.isfinite(bv)
            av, bv = av[ok], bv[ok]
            w = M.paired_wilcoxon(av, bv)
            drows.append({"a": "v2_risk_select", "b": mb, "metric": mc, "n_runs": int(len(av)),
                          "a_mean": float(av.mean()), "b_mean": float(bv.mean()),
                          "diff": float(np.mean(av - bv)), "p_wilcox": float(w["p"])})
    dt = pd.DataFrame(drows)
    dt.to_csv(os.path.join(TAB, "p_decision_tests_run.csv"), index=False)
    print(dt.round(4).to_string())

    # ============================================================ conformal
    cv = os.path.join(RES, "conformal_v4_blocks.csv")
    if os.path.exists(cv):
        c = pd.read_csv(cv)
        crows = []
        for alpha in (0.10, 0.05, 0.01):
            for mc in ("coverage", "mean_width"):
                # simpler: run x cond units
                cc = c[c.alpha == alpha].copy()
                for mb in ("block_norm", "weighted_norm", "aci_norm"):
                    A = cc[cc.method == "split_norm"].groupby(["run", "cond"])[mc].mean()
                    B = cc[cc.method == mb].groupby(["run", "cond"])[mc].mean()
                    common = A.index.intersection(B.index)
                    # average over conditions per run
                    A2 = A.loc[common].groupby(level=0).mean(); B2 = B.loc[common].groupby(level=0).mean()
                    av, bv = A2.values, B2.values
                    w = M.paired_wilcoxon(av, bv)
                    crows.append({"alpha": alpha, "metric": mc, "a": "split_norm", "b": mb,
                                  "n_runs": len(av), "a_mean": float(av.mean()),
                                  "b_mean": float(bv.mean()), "diff": float(np.mean(av - bv)),
                                  "p_wilcox": float(w["p"])})
        ct = pd.DataFrame(crows)
        ct.to_csv(os.path.join(TAB, "p_conformal_tests_run.csv"), index=False)
        print(ct.round(4).to_string())

    # ============================================================ NPP ========
    cl = pd.read_csv(os.path.join(RES, "bench_classical_npp.csv"))
    longn = cl[["method", "cond", "seed", "run", "channel", "rmse"]].rename(columns={"rmse": "value"})
    for s in SEEDS:
        sh = pd.read_csv(os.path.join(RES, f"shrink_eval_seed_npp{s}.csv"))
        longn = pd.concat([longn, pd.DataFrame({
            "method": "AIFilter-v2-shrunk", "cond": sh.cond, "seed": sh.seed, "run": sh.run,
            "channel": sh.channel, "value": sh.rmse})], ignore_index=True)
    nbases = ["MA(13)", "EMA(0.12)", "Butterworth(0.5Hz)", "Median(9)", "Savitzky-Golay(11,2)",
              "Kalman-CV", "Kalman-Huber", "Kalman-Adaptive"]
    nt = cond_tests(longn, "AIFilter-v2-shrunk", nbases, "n_stats_runlevel_run.csv")
    nt2 = nt[nt.cond != "ALL"]
    print("NPP run-level: n_runs=", nt2.n_runs.unique(), "sig better", int(nt2.sig_better.sum()),
          "of", len(nt2), "sig worse", int(nt2.sig_worse.sum()))
    print(nt2[nt2.sig_worse][["cond", "baseline", "ai_mean", "base_mean", "p_holm"]].round(4).to_string())
    nov = overall_tests(longn, "AIFilter-v2-shrunk", nbases, "n_stats_overall_run.csv")
    print(nov[["baseline", "n_runs", "ai_mean", "base_mean", "mean_diff", "p_wilcox_run", "p_holm"]].round(4).to_string())
    print("distinct NPP runs:", longn.run.nunique(), "| per-seed:", longn.groupby("seed").run.nunique().to_dict())


if __name__ == "__main__":
    main()
