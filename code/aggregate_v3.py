"""Aggregate v3 evaluation outputs into paper tables (results/tables_v3/*.csv)."""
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
TAB = os.path.join(RES, "tables_v3")
os.makedirs(TAB, exist_ok=True)
SEEDS = (0, 1, 2)
CONDS = ["C0_natural", "C1_white_0.01", "C2_white_0.03", "C3_white_0.06",
         "C4_colored_spike", "C5_impulse_emi", "C6_drift_bias_quant", "C7_composite_severe"]


def concat(pattern, suffix=""):
    return pd.concat([pd.read_csv(os.path.join(RES, pattern.format(s=s, sfx=suffix))) for s in SEEDS], ignore_index=True)


def add_all(df, by):
    a = df.groupby(by, as_index=False).mean(numeric_only=True)
    a["cond"] = "ALL"
    return pd.concat([df, a], ignore_index=True)


def run_tests(df, val, rule_a, rules_b, unit=("seed", "run"), metric_cols=None):
    """Run-level paired Wilcoxon: average over channels & (optionally) conds first."""
    cols = ["rule", "seed", "run", "cond"] + metric_cols
    d = df[cols].copy()
    unit = list(unit)
    rows = []
    for mb in rules_b:
        a = d[d["rule"] == rule_a].groupby(unit)[metric_cols].mean()
        b = d[d["rule"] == mb].groupby(unit)[metric_cols].mean()
        common = a.index.intersection(b.index)
        rec = {"rule_a": rule_a, "rule_b": mb, "n_units": len(common)}
        for mc in metric_cols:
            av, bv = a.loc[common, mc].values, b.loc[common, mc].values
            ok = np.isfinite(av) & np.isfinite(bv)
            w = M.paired_wilcoxon(av[ok], bv[ok])
            rec[f"{mc}_a"] = float(np.mean(av[ok])); rec[f"{mc}_b"] = float(np.mean(bv[ok]))
            rec[f"{mc}_diff"] = float(np.mean(av[ok] - bv[ok])); rec[f"{mc}_p"] = w["p"]
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    # ================================================== PUR-1 ==============
    bench = pd.read_csv(os.path.join(RES, "bench_all_pur1_v3.csv"))
    t2 = (bench.groupby(["cond", "method"])
          .agg(n_blocks=("rmse", "size"), rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
               rmse_median=("rmse", "median")).reset_index())
    t2.to_csv(os.path.join(TAB, "p_main_rmse.csv"), index=False)

    u = concat("uncertainty_eval_seed{s}.csv")
    cols = ["auroc", "spearman", "ece_prob", "ece_reg", "risk@80cov", "risk@90cov", "risk@95cov", "eaurc"]
    pu = u.groupby(["score", "cond"])[cols + ["mean_score", "bad_rate"]].mean().reset_index()
    pu["cond"] = pu["cond"].astype(str)
    ua = u.groupby("score")[cols + ["mean_score", "bad_rate"]].mean().reset_index(); ua["cond"] = "ALL"
    pd.concat([pu, ua], ignore_index=True).to_csv(os.path.join(TAB, "p_uncertainty.csv"), index=False)
    # run-level paired tests between scores on the same blocks
    ut = []
    for ma in ("risk_hgb",):
        for mb in ("sigma_iso", "risk_lr", "sigma_v1"):
            A = u[u.score == ma].groupby(["seed", "run", "cond"])[cols].mean()
            B = u[u.score == mb].groupby(["seed", "run", "cond"])[cols].mean()
            common = A.index.intersection(B.index)
            for mc in cols:
                av, bv = A.loc[common, mc].values, B.loc[common, mc].values
                ok = np.isfinite(av) & np.isfinite(bv)
                w = M.paired_wilcoxon(av[ok], bv[ok])
                ut.append({"metric": mc, "a": ma, "b": mb, "n": int(ok.sum()), "a_mean": float(np.mean(av[ok])),
                           "b_mean": float(np.mean(bv[ok])), "diff": float(np.mean(av[ok] - bv[ok])), "p": w["p"]})
    pd.DataFrame(ut).to_csv(os.path.join(TAB, "p_uncertainty_tests.csv"), index=False)

    d = concat("decision_eval_seed{s}.csv")
    dcols = ["accepted_rate", "degraded_rate", "low_conf_rate", "accepted_risk", "bad_capture_rate",
             "rmse_final", "rmse_est", "final_bad_rate", "escalate_n", "max_held"]
    pd_ = d.groupby(["rule", "cond"])[dcols].mean().reset_index()
    da = d.groupby("rule")[dcols].mean().reset_index(); da["cond"] = "ALL"
    pd.concat([pd_, da], ignore_index=True).to_csv(os.path.join(TAB, "p_decision.csv"), index=False)
    dt = run_tests(d, "rule", "v2_risk_select",
                   ["v1_sigma_hold_on_mu", "v1_sigma_hold_on_shrunk", "v1_sigma_select",
                    "v2_risk_hold_on_shrunk", "v2_strict_select"],
                   unit=("seed", "run"),
                   metric_cols=["accepted_rate", "accepted_risk", "bad_capture_rate", "final_bad_rate",
                                "rmse_final", "escalate_n"])
    dt.to_csv(os.path.join(TAB, "p_decision_tests.csv"), index=False)

    c = concat("conformal_eval_seed{s}.csv")
    pc = c.groupby(["method", "alpha", "cond"]).agg(coverage_mean=("coverage", "mean"),
                                                    coverage_std=("coverage", "std"),
                                                    width_mean=("mean_width", "mean")).reset_index()
    ca = c.groupby(["method", "alpha"]).agg(coverage_mean=("coverage", "mean"),
                                            coverage_std=("coverage", "std"),
                                            width_mean=("mean_width", "mean")).reset_index(); ca["cond"] = "ALL"
    pd.concat([pc, ca], ignore_index=True).to_csv(os.path.join(TAB, "p_conformal.csv"), index=False)

    shr = concat("shrink_eval_seed{s}.csv")
    shr.groupby("cond")["w_mean"].mean().reset_index().to_csv(os.path.join(TAB, "p_shrink_weight.csv"), index=False)

    # ================================================== NPP ================
    cl = pd.read_csv(os.path.join(RES, "bench_classical_npp.csv"))
    shrn = concat("shrink_eval_seed{sfx}{s}.csv", "_npp")
    rows = []
    for (cond, m), g in cl.groupby(["cond", "method"]):
        rows.append({"cond": cond, "method": m, "n_blocks": len(g), "rmse_mean": g.rmse.mean(),
                     "rmse_std": g.rmse.std(), "rmse_median": g.rmse.median()})
    for cond, g in shrn.groupby("cond"):
        rows.append({"cond": cond, "method": "AIFilter-ensemble", "n_blocks": len(g),
                     "rmse_mean": g.rmse_est.mean(), "rmse_std": g.rmse_est.std(), "rmse_median": g.rmse_est.median()})
        rows.append({"cond": cond, "method": "AIFilter-v2-shrunk", "n_blocks": len(g),
                     "rmse_mean": g.rmse.mean(), "rmse_std": g.rmse.std(), "rmse_median": g.rmse.median()})
    nmain = pd.DataFrame(rows)
    nmain.to_csv(os.path.join(TAB, "n_main_rmse.csv"), index=False)

    # run-level NPP stats vs the 8 classical baselines
    long = []
    for _, r in cl.iterrows():
        long.append({"method": r["method"], "cond": r["cond"], "seed": int(r["seed"]), "run": int(r["run"]),
                     "channel": r["channel"], "rmse": float(r["rmse"])})
    for _, r in shrn.iterrows():
        long.append({"method": "AIFilter-v2-shrunk", "cond": r["cond"], "seed": int(r["seed"]), "run": int(r["run"]),
                     "channel": r["channel"], "rmse": float(r["rmse"])})
    long = pd.DataFrame(long)
    unit = long.groupby(["method", "cond", "seed", "run"])["rmse"].mean().reset_index()
    classical8 = ["MA(13)", "EMA(0.12)", "Butterworth(0.5Hz)", "Median(9)", "Savitzky-Golay(11,2)",
                  "Kalman-CV", "Kalman-Huber", "Kalman-Adaptive"]
    ns = []
    for cond in CONDS:
        a = unit[(unit.method == "AIFilter-v2-shrunk") & (unit.cond == cond)].set_index(["seed", "run"])["rmse"]
        recs, ps = [], []
        for m in classical8:
            b = unit[(unit.method == m) & (unit.cond == cond)].set_index(["seed", "run"])["rmse"]
            common = a.index.intersection(b.index)
            av, bv = a.loc[common].values, b.loc[common].values
            w = M.paired_wilcoxon(av, bv)
            recs.append({"cond": cond, "baseline": m, "n_runs": len(common), "ai_mean": float(av.mean()),
                         "base_mean": float(bv.mean()), "median_diff": float(np.median(av - bv)),
                         "win_rate_run": float(np.mean(av < bv)), "p_raw": w["p"]})
            ps.append(w["p"])
        for rc, pv in zip(recs, M.holm(ps)):
            rc["p_holm"] = float(pv); ns.append(rc)
    pd.DataFrame(ns).to_csv(os.path.join(TAB, "n_stats_runlevel.csv"), index=False)

    for tag, pat, sfx in (("n", "uncertainty_eval_seed{sfx}{s}.csv", "_npp"),
                          ("n", "decision_eval_seed{sfx}{s}.csv", "_npp"),
                          ("n", "conformal_eval_seed{sfx}{s}.csv", "_npp")):
        pass
    nu = concat("uncertainty_eval_seed{sfx}{s}.csv", "_npp")
    nu_p = nu.groupby(["score", "cond"])[cols].mean().reset_index()
    nu_a = nu.groupby("score")[cols].mean().reset_index(); nu_a["cond"] = "ALL"
    pd.concat([nu_p, nu_a], ignore_index=True).to_csv(os.path.join(TAB, "n_uncertainty.csv"), index=False)

    nd = concat("decision_eval_seed{sfx}{s}.csv", "_npp")
    nd_p = nd.groupby(["rule", "cond"])[dcols].mean().reset_index()
    nd_a = nd.groupby("rule")[dcols].mean().reset_index(); nd_a["cond"] = "ALL"
    pd.concat([nd_p, nd_a], ignore_index=True).to_csv(os.path.join(TAB, "n_decision.csv"), index=False)
    ndt = run_tests(nd, "rule", "v2_risk_select",
                    ["v1_sigma_hold_on_mu", "v1_sigma_hold_on_shrunk", "v1_sigma_select",
                     "v2_risk_hold_on_shrunk", "v2_strict_select"],
                    unit=("seed", "run"),
                    metric_cols=["accepted_rate", "accepted_risk", "bad_capture_rate", "final_bad_rate",
                                 "rmse_final", "escalate_n"])
    ndt.to_csv(os.path.join(TAB, "n_decision_tests.csv"), index=False)

    nc = concat("conformal_eval_seed{sfx}{s}.csv", "_npp")
    nc_p = nc.groupby(["method", "alpha", "cond"]).agg(coverage_mean=("coverage", "mean"),
                                                       coverage_std=("coverage", "std"),
                                                       width_mean=("mean_width", "mean")).reset_index()
    nc_a = nc.groupby(["method", "alpha"]).agg(coverage_mean=("coverage", "mean"),
                                               coverage_std=("coverage", "std"),
                                               width_mean=("mean_width", "mean")).reset_index(); nc_a["cond"] = "ALL"
    pd.concat([nc_p, nc_a], ignore_index=True).to_csv(os.path.join(TAB, "n_conformal.csv"), index=False)

    # ---------------------- NPP fault detection ----------------------------
    if all(os.path.exists(os.path.join(RES, f"npp_fault_cases_seed{s}.csv")) for s in SEEDS):
        fc = concat("npp_fault_cases_seed{s}.csv")
        rules = ["single_anom3", "single_low10", "single_risk99_5", "single_deg5", "red"]
        out = []
        for f in ["stuck", "drift", "bias_step", "noise_surge", "dropout", "spike_burst"]:
            d = fc[fc.fault == f]
            rec = {"fault": f, "n_cases": len(d)}
            for rr in rules:
                rec[f"{rr}_rate"] = float(d[f"{rr}_det"].mean())
                rec[f"{rr}_delay_med"] = float(np.nanmedian(d[f"{rr}_delay"])) if d[f"{rr}_det"].any() else np.nan
            out.append(rec)
        pd.DataFrame(out).to_csv(os.path.join(TAB, "n_fault.csv"), index=False)

        fa = concat("npp_fault_fa_seed{s}.csv")
        fa_g = fa.groupby(["family", "detector", "cond"]).agg(episodes=("episodes", "sum"),
                                                              blocks=("blocks", "sum"),
                                                              blocks_with_alarm=("blocks_with_alarm", "sum")).reset_index()
        fa_g["episodes_per_hour"] = fa_g["episodes"] / (fa_g["blocks"] * 120.0 / 3600.0)
        fa_g["block_fa_rate"] = np.where(fa_g["family"] == "2oo3",
                                         fa_g["blocks_with_alarm"] / fa_g["blocks"],
                                         1.0 - np.exp(-fa_g["episodes"] / fa_g["blocks"]))
        fa_g.to_csv(os.path.join(TAB, "n_fault_fa.csv"), index=False)

    if all(os.path.exists(os.path.join(RES, f"npp_drift_sweep_seed{s}.csv")) for s in SEEDS):
        ds = concat("npp_drift_sweep_seed{s}.csv")
        out = []
        for sp, g in ds.groupby("slope_pct_per_s"):
            rec = {"slope_pct_per_s": sp, "n_cases": len(g)}
            for rr in ["single_anom3", "single_low10", "single_risk99_5", "red"]:
                rec[f"{rr}_rate"] = float(g[f"{rr}_det"].mean())
                rec[f"{rr}_delay_med"] = float(np.nanmedian(g[f"{rr}_delay"])) if g[f"{rr}_det"].any() else np.nan
            out.append(rec)
        pd.DataFrame(out).to_csv(os.path.join(TAB, "n_drift_sweep.csv"), index=False)

    # ---------------------- NPP transient / setpoint ------------------------
    tp = os.path.join(RES, "npp_transient_metrics_v3.csv")
    if os.path.exists(tp):
        tr = pd.read_csv(tp)
        def agg_tr(g):
            att = g["atten"].dropna()
            return pd.Series({"n_blocks": len(g), "rmse_full": g["rmse_full"].mean(),
                              "rmse_transient": g["rmse_transient"].mean(),
                              "atten_med_pct": 100 * att.median() if len(att) else np.nan,
                              "atten_mean_pct": 100 * att.mean() if len(att) else np.nan,
                              "deg_frac": g["deg_frac_transient"].mean() if "deg_frac_transient" in g else np.nan,
                              "deg_err_max": g["deg_err_max"].mean() if "deg_err_max" in g else np.nan,
                              "deg_err_mean": g["deg_err_mean"].mean() if "deg_err_mean" in g else np.nan})
        t = tr.groupby(["cond", "method"]).apply(agg_tr, include_groups=False).reset_index()
        lp = os.path.join(RES, "npp_lag_pooled_v3.csv")
        if os.path.exists(lp):
            L = pd.read_csv(lp)
            t = t.merge(L[["cond", "method", "lag_s", "lag_ci_low", "lag_ci_high", "n_blocks"]]
                        .rename(columns={"n_blocks": "n_blocks_lag"}), on=["cond", "method"], how="left")
        t.to_csv(os.path.join(TAB, "n_transient.csv"), index=False)

    sp = os.path.join(RES, "npp_setpoint_events_v3.csv")
    if os.path.exists(sp):
        S = pd.read_csv(sp)
        def agg_sp(g):
            ok = g["missed"] == 0
            d = g.loc[ok, "delay_s"]
            return pd.Series({"n_events": len(g), "missed_rate": g["missed"].mean(),
                              "on_time_rate": float((ok & (g["delay_s"].abs() <= 1.0)).mean()),
                              "premature_rate": float((ok & (g["delay_s"] < -1.0)).mean()),
                              "delay_med": float(d.median()) if len(d) else np.nan,
                              "delay_mean": float(d.mean()) if len(d) else np.nan,
                              "delay_p95": float(d.quantile(0.95)) if len(d) else np.nan})
        s = S.groupby(["cond", "method"]).apply(agg_sp, include_groups=False).reset_index()
        s.to_csv(os.path.join(TAB, "n_setpoint.csv"), index=False)
        # by setpoint type (C2)
        b = S[S.cond == "C2_white_0.03"].groupby(["setpoint", "method"]).apply(agg_sp, include_groups=False).reset_index()
        b.to_csv(os.path.join(TAB, "n_setpoint_bytype.csv"), index=False)

    print("tables_v3 written:", len(os.listdir(TAB)))


if __name__ == "__main__":
    main()
