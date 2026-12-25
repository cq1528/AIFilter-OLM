"""Aggregate all per-block evaluation files into paper-ready tables with
statistical tests.  Outputs markdown + CSV under results/tables/.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pur1
import noise as NZ
import metrics as M

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(RES, "cache")
TAB = os.path.join(RES, "tables")
os.makedirs(TAB, exist_ok=True)
WARM = 64
TAU = 0.02
SEEDS = (0, 1, 2)


def _thresholds(runs, split):
    return {ch: float(np.quantile(np.concatenate(
        [runs[i]["channels"][ch] for i in split["train"]]), 0.95))
        for ch in pur1.EVAL_CHANNELS}


def collect_ai_main(runs):
    """Error/alarm metrics of the retrained ensemble estimate (ungated) from cache."""
    rows = []
    for seed in SEEDS:
        split = pur1.make_splits(runs, seed)
        thr = _thresholds(runs, split)
        for rid in split["test"]:
            r = runs[rid]
            for ch in pur1.EVAL_CHANNELS:
                ref = r["channels"][ch]
                ref_state = NZ.reference_alarm(ref, thr[ch])
                for cond in NZ.COND_NAMES:
                    b = np.load(os.path.join(CACHE, f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
                    raw = b["raw"].astype(np.float64); refa = b["ref"].astype(np.float64)
                    est = b["estimate"].astype(np.float64)
                    e = M.error_metrics(est, refa, raw, WARM)
                    a = M.alarm_metrics(est, ref_state, WARM, thr=thr[ch])
                    rows.append({"seed": seed, "run": rid, "channel": ch,
                                 "cond": cond, "method": "AIFilter-ensemble",
                                 "ms_per_step": float(b["ms_per_step"]), **e, **a})
    return pd.DataFrame(rows)


def fmt_ms(v):
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return "—"
    return f"{a.mean():.3f} ± {a.std(ddof=0):.3f}"


def main():
    runs = pur1.load_runs()
    classical = pd.read_csv(os.path.join(RES, "bench_classical_pur1.csv"))
    ai = collect_ai_main(runs)
    shr = pd.concat([pd.read_csv(os.path.join(RES, f"shrink_eval_seed{s}.csv")) for s in SEEDS],
                    ignore_index=True)
    shr["method"] = "AIFilter-v2-shrunk"
    ms_map = ai.set_index(["seed", "run", "channel", "cond"])["ms_per_step"]
    shr["ms_per_step"] = shr.set_index(["seed", "run", "channel", "cond"]).index.map(ms_map)
    extras = []
    for arch in ("tcn", "gru", "dae"):
        for sd in SEEDS:
            fp = os.path.join(RES, f"bench_learn_pur1_{arch}_seed{sd}.csv")
            if not os.path.exists(fp):
                continue
            df = pd.read_csv(fp)
            for sfx, tag in (("shrunk", f"{arch.upper()}-v2-shrunk"), ("ensemble", f"{arch.upper()}-ensemble")):
                d2 = df[["seed", "run", "channel", "cond"]].copy()
                d2["method"] = tag
                d2["rmse"] = df[f"rmse_{sfx}"]; d2["mae"] = df[f"mae_{sfx}"] if f"mae_{sfx}" in df else df["mae_shrunk"]
                d2["snr_gain_db"] = df["snr_gain_db_shrunk"]; d2["oscillation_reduction_pct"] = df["osc_red_pct_shrunk"]
                d2["rmse_active"] = df[f"rmse_{sfx}_active"] if f"rmse_{sfx}_active" in df else df["rmse_shrunk_active"]
                d2["w_mean"] = df["w_mean"]
                for uc in ("u_auroc_sigma", "u_spearman_sigma", "u_risk95cov_sigma", "u_ece_sigma"):
                    d2[uc] = df[uc]
                extras.append(d2)
    kal_files = [os.path.join(RES, f"bench_kalman_shrink_pur1_seed{sd}.csv") for sd in SEEDS]
    if all(os.path.exists(f) for f in kal_files):
        kal = pd.concat([pd.read_csv(f) for f in kal_files], ignore_index=True)
        kal["method"] = "Kalman-CV+shrink"
        extras.append(kal)
    bench = pd.concat([classical, ai, shr] + extras, ignore_index=True)
    bench.to_csv(os.path.join(RES, "bench_all_pur1.csv"), index=False)
    shr.groupby("cond")["w_mean"].mean().reset_index().to_csv(
        os.path.join(TAB, "table2b_shrink_weight.csv"), index=False)

    # ---------------------------------------------------- Table 1 dataset ---
    t1 = []
    for r in runs:
        t1.append({"run": r["run"], "length": r["len"],
                   **{f"{c}_nan": int(r["nan"][c].sum()) for c in pur1.ANALOG}})
    pd.DataFrame(t1).to_csv(os.path.join(TAB, "table1_runs.csv"), index=False)
    with open(os.path.join(TAB, "table1_dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"n_runs": len(runs), "n_samples": int(sum(r["len"] for r in runs)),
                   "run_len_min": int(min(r["len"] for r in runs)),
                   "run_len_median": float(np.median([r["len"] for r in runs])),
                   "run_len_max": int(max(r["len"] for r in runs)),
                   "channels_eval": pur1.EVAL_CHANNELS,
                   "channels_all": pur1.ANALOG,
                   "nan_cells": int(sum(int(r["nan"][c].sum()) for r in runs for c in pur1.ANALOG)),
                   "split_sizes": {str(s): {k: len(v) for k, v in pur1.make_splits(runs, s).items()} for s in SEEDS}}, f, indent=2)

    # ---------------------------------------------------- Table 2 main -----
    order = ["Raw", "MA(13)", "EMA(0.12)", "Butterworth(0.5Hz)", "Median(9)",
             "Savitzky-Golay(11,2)", "Kalman-CV", "Kalman-Huber", "Kalman-Adaptive",
             "Kalman-CV+shrink", "TCN-ensemble", "GRU-ensemble", "DAE-ensemble",
             "TCN-v2-shrunk", "GRU-v2-shrunk", "DAE-v2-shrunk",
             "AIFilter-ensemble", "AIFilter-v2-shrunk"]
    t2 = []
    for cond in NZ.COND_NAMES:
        for m in order:
            d = bench[(bench["cond"] == cond) & (bench["method"] == m)]
            if len(d) == 0:
                continue
            t2.append({"cond": cond, "method": m, "n_blocks": len(d),
                       "rmse_mean": d["rmse"].mean(), "rmse_std": d["rmse"].std(ddof=0),
                       "rmse_median": d["rmse"].median(),
                       "snr_gain_db_mean": d["snr_gain_db"].mean(),
                       "osc_red_pct_mean": d["oscillation_reduction_pct"].mean(),
                       "mae_mean": d["mae"].mean(),
                       "fa_mean": d["false_alarms"].mean(),
                       "missed_mean": d["missed_alarms"].mean(),
                       "fa_total": d["false_alarms"].sum(),
                       "missed_total": d["missed_alarms"].sum(),
                       "ms_per_step_mean": d["ms_per_step"].mean()})
    t2 = pd.DataFrame(t2)
    t2.to_csv(os.path.join(TAB, "table2_main_pur1.csv"), index=False)

    # ---------------------------------------------------- Table 3 stats ----
    base_methods = [m for m in order if m not in ("Raw", "AIFilter-ensemble",
                                                  "AIFilter-v2-shrunk") and m in bench["method"].unique()]
    t3 = []
    for ai_method in ["AIFilter-ensemble", "AIFilter-v2-shrunk"]:
        for cond in NZ.COND_NAMES:
            ai_d = bench[(bench["cond"] == cond) & (bench["method"] == ai_method)].set_index(["seed", "run", "channel"])["rmse"]
            ps = []
            rows_c = []
            for m in base_methods:
                bd = bench[(bench["cond"] == cond) & (bench["method"] == m)].set_index(["seed", "run", "channel"])["rmse"]
                common = ai_d.index.intersection(bd.index)
                a_, b_ = ai_d.loc[common].values, bd.loc[common].values
                w = M.paired_wilcoxon(a_, b_)
                rows_c.append({"ai_method": ai_method, "cond": cond, "baseline": m, "n_pairs": len(common),
                               "median_diff_ai_minus_base": float(np.median(a_ - b_)),
                               "win_rate_ai_lower": float(np.mean(a_ < b_)),
                               "wilcoxon_stat": w["stat"], "p_raw": w["p"]})
                ps.append(w["p"])
            adj = M.holm(ps)
            for i, rc in enumerate(rows_c):
                rc["p_holm"] = float(adj[i])
                rc["significant_05"] = bool(adj[i] < 0.05)
                t3.append(rc)
    t3 = pd.DataFrame(t3)
    t3.to_csv(os.path.join(TAB, "table3_stats_main.csv"), index=False)

    # overall (pooled conditions) stats
    t3b = []
    for ai_method in ["AIFilter-ensemble", "AIFilter-v2-shrunk"]:
        ai_all = bench[bench["method"] == ai_method].set_index(["cond", "seed", "run", "channel"])["rmse"]
        rows_b, ps_b = [], []
        for m in base_methods:
            bd = bench[bench["method"] == m].set_index(["cond", "seed", "run", "channel"])["rmse"]
            common = ai_all.index.intersection(bd.index)
            a_, b_ = ai_all.loc[common].values, bd.loc[common].values
            w = M.paired_wilcoxon(a_, b_)
            rows_b.append({"ai_method": ai_method, "baseline": m, "n_pairs": len(common),
                           "ai_mean_rmse": float(a_.mean()), "base_mean_rmse": float(b_.mean()),
                           "median_diff": float(np.median(a_ - b_)),
                           "win_rate_ai_lower": float(np.mean(a_ < b_)), "p_raw": w["p"]})
            ps_b.append(w["p"])
        adj = M.holm(np.array(ps_b))
        for rc, pv in zip(rows_b, adj):
            rc["p_holm"] = float(pv)
        t3b.extend(rows_b)
    t3b = pd.DataFrame(t3b)
    t3b.to_csv(os.path.join(TAB, "table3b_stats_overall.csv"), index=False)

    # ---------------------------------------------------- Table 4 uncertainty
    u = pd.concat([pd.read_csv(os.path.join(RES, f"uncertainty_eval_seed{s}.csv")) for s in SEEDS],
                  ignore_index=True)
    u.to_csv(os.path.join(RES, "uncertainty_eval_all.csv"), index=False)
    cols = ["auroc", "spearman", "ece", "risk@80cov", "risk@90cov", "risk@95cov",
            "aurc", "eaurc", "eaurc"]
    t4 = []
    for score in ["sigma_v1", "risk_lr", "risk_hgb"]:
        for cond in NZ.COND_NAMES:
            d = u[(u["score"] == score) & (u["cond"] == cond)]
            t4.append({"score": score, "cond": cond, "n_blocks": len(d),
                       "auroc_mean": d["auroc"].mean(), "auroc_std": d["auroc"].std(ddof=0),
                       "spearman_mean": d["spearman"].mean(),
                       "ece_mean": d["ece"].mean(),
                       "risk80_mean": d["risk@80cov"].mean(),
                       "risk90_mean": d["risk@90cov"].mean(),
                       "risk95_mean": d["risk@95cov"].mean(),
                       "aurc_mean": d["aurc"].mean(),
                       "eaurc_mean": d["eaurc"].mean()})
        d = u[u["score"] == score]
        t4.append({"score": score, "cond": "ALL", "n_blocks": len(d),
                   "auroc_mean": d["auroc"].mean(), "auroc_std": d["auroc"].std(ddof=0),
                   "spearman_mean": d["spearman"].mean(), "ece_mean": d["ece"].mean(),
                   "risk80_mean": d["risk@80cov"].mean(), "risk90_mean": d["risk@90cov"].mean(),
                   "risk95_mean": d["risk@95cov"].mean(), "aurc_mean": d["aurc"].mean(),
                   "eaurc_mean": d["eaurc"].mean()})
    t4 = pd.DataFrame(t4)
    t4.to_csv(os.path.join(TAB, "table4_uncertainty.csv"), index=False)

    # per-score paired tests (risk_hgb vs sigma_v1) on auroc / risk@95 / eaurc
    t4b = []
    for metric in ["auroc", "spearman", "risk@95cov", "eaurc"]:
        a_ = u[u["score"] == "risk_hgb"].set_index(["seed", "run", "channel", "cond"])[metric]
        b_ = u[u["score"] == "sigma_v1"].set_index(["seed", "run", "channel", "cond"])[metric]
        common = a_.index.intersection(b_.index)
        w = M.paired_wilcoxon(a_.loc[common].values, b_.loc[common].values)
        t4b.append({"metric": metric, "n_pairs": len(common),
                    "sigma_v1_mean": float(b_.loc[common].mean()),
                    "risk_hgb_mean": float(a_.loc[common].mean()),
                    "median_diff": w["median_diff"], "p_raw": w["p"]})
    pd.DataFrame(t4b).to_csv(os.path.join(TAB, "table4b_uncertainty_tests.csv"), index=False)

    # ---------------------------------------------------- Table 5 decision ---
    d = pd.concat([pd.read_csv(os.path.join(RES, f"decision_eval_seed{s}.csv")) for s in SEEDS],
                  ignore_index=True)
    d.to_csv(os.path.join(RES, "decision_eval_all.csv"), index=False)
    t5 = []
    for rule in ["v1_sigma_quantile", "v2_calibrated_risk", "v2_strict_risk"]:
        for cond in NZ.COND_NAMES + ["ALL"]:
            dd = d[d["rule"] == rule] if cond == "ALL" else d[(d["rule"] == rule) & (d["cond"] == cond)]
            t5.append({"rule": rule, "cond": cond, "n_blocks": len(dd),
                       "accepted_rate": dd["accepted_rate"].mean(),
                       "degraded_rate": dd["degraded_rate"].mean(),
                       "low_conf_rate": dd["low_conf_rate"].mean(),
                       "accepted_risk": dd["accepted_risk"].mean(),
                       "bad_capture_rate": dd["bad_capture_rate"].mean(),
                       "rmse_final": dd["rmse_final"].mean(),
                       "rmse_est": dd["rmse_est"].mean(),
                       "max_held_med": dd["max_held"].median(),
                       "escalate_n_mean": dd["escalate_n"].mean()})
    t5 = pd.DataFrame(t5)
    t5.to_csv(os.path.join(TAB, "table5_decision.csv"), index=False)

    t5b = []
    for v2rule in ["v2_calibrated_risk", "v2_strict_risk"]:
        for metric in ["accepted_risk", "bad_capture_rate", "rmse_final", "accepted_rate"]:
            a_ = d[d["rule"] == v2rule].set_index(["seed", "run", "channel", "cond"])[metric]
            b_ = d[d["rule"] == "v1_sigma_quantile"].set_index(["seed", "run", "channel", "cond"])[metric]
            common = a_.index.intersection(b_.index)
            aa, bb = a_.loc[common].values, b_.loc[common].values
            ok = np.isfinite(aa) & np.isfinite(bb)
            w = M.paired_wilcoxon(aa[ok], bb[ok])
            t5b.append({"v2_rule": v2rule, "metric": metric, "n_pairs": int(ok.sum()),
                        "v1_mean": float(np.nanmean(bb[ok])), "v2_mean": float(np.nanmean(aa[ok])),
                        "median_diff_v2_minus_v1": w["median_diff"], "p_raw": w["p"]})
    pd.DataFrame(t5b).to_csv(os.path.join(TAB, "table5b_decision_tests.csv"), index=False)

    # per-cond decision tests accepted_risk
    t5c = []
    for v2rule in ["v2_calibrated_risk"]:
        for cond in NZ.COND_NAMES:
            a_ = d[(d["rule"] == v2rule) & (d["cond"] == cond)].set_index(["seed", "run", "channel"])["accepted_risk"]
            b_ = d[(d["rule"] == "v1_sigma_quantile") & (d["cond"] == cond)].set_index(["seed", "run", "channel"])["accepted_risk"]
            common = a_.index.intersection(b_.index)
            aa, bb = a_.loc[common].values, b_.loc[common].values
            ok = np.isfinite(aa) & np.isfinite(bb)
            w = M.paired_wilcoxon(aa[ok], bb[ok])
            t5c.append({"cond": cond, "n_pairs": int(ok.sum()), "v1_risk": float(bb[ok].mean()),
                        "v2_risk": float(aa[ok].mean()), "median_diff": w["median_diff"], "p_raw": w["p"]})
    pd.DataFrame(t5c).to_csv(os.path.join(TAB, "table5c_decision_by_cond.csv"), index=False)

    # ---------------------------------------------------- Table 6 conformal --
    c = pd.concat([pd.read_csv(os.path.join(RES, f"conformal_eval_seed{s}.csv")) for s in SEEDS],
                  ignore_index=True)
    c.to_csv(os.path.join(RES, "conformal_eval_all.csv"), index=False)
    t6 = []
    for meth in ["normalized_sigma", "absolute"]:
        for alpha in [0.10, 0.05, 0.01]:
            for cond in NZ.COND_NAMES + ["ALL"]:
                dd = c[(c["method"] == meth) & (np.isclose(c["alpha"], alpha))]
                if cond != "ALL":
                    dd = dd[dd["cond"] == cond]
                t6.append({"method": meth, "alpha": alpha, "nominal": 1 - alpha,
                           "cond": cond, "coverage_mean": dd["coverage"].mean(),
                           "coverage_std": dd["coverage"].std(ddof=0),
                           "width_mean": dd["mean_width"].mean()})
    pd.DataFrame(t6).to_csv(os.path.join(TAB, "table6_conformal.csv"), index=False)

    # ---------------------------------------------------- Table 7 frozen synth
    if os.path.exists(os.path.join(RES, "bench_frozen_synth_multiseed.csv")):
        fs = pd.read_csv(os.path.join(RES, "bench_frozen_synth_multiseed.csv"))
        t7 = []
        _ai_methods = ["AIFilter-full", "AIFilter-single", "AIFilter-no-repair",
                       "AIFilter-no-degradation"]
        methods7 = [m for m in order if m in fs["method"].unique()] + _ai_methods
        for sc in fs["scenario"].unique():
            for m in methods7:
                dd = fs[(fs["scenario"] == sc) & (fs["method"] == m)]
                row = {"scenario": sc, "method": m, "n_rep": len(dd),
                       "rmse_mean": dd["rmse"].mean(), "rmse_std": dd["rmse"].std(ddof=0),
                       "snr_gain_db": dd["snr_gain_db"].mean(),
                       "fa_mean": dd["false_alarms"].mean(),
                       "missed_mean": dd["missed_alarms"].mean(),
                       "osc_red_pct": dd["oscillation_reduction_pct"].mean()}
                for v in ["AIFilter-full", "AIFilter-single", "AIFilter-no-repair", "AIFilter-no-degradation"]:
                    if v not in fs["method"].unique() and m == "AIFilter-full":
                        ddv = fs[(fs["scenario"] == sc) & (fs["method"] == v)]
                        row[v.replace("AIFilter-", "") + "_rmse"] = ddv["rmse"].mean() if len(ddv) else np.nan
                if m == "AIFilter-full":
                    for uc in ["u_auroc", "u_spearman", "u_risk95cov", "u_degrade_rate", "u_escalate_n"]:
                        if uc in dd:
                            row[uc] = dd[uc].mean()
                t7.append(row)
        pd.DataFrame(t7).to_csv(os.path.join(TAB, "table7_frozen_synth.csv"), index=False)

    # ---------------------------------------------------- Table 8 zeroshot --
    if os.path.exists(os.path.join(RES, "zeroshot_frozen_on_pur1.csv")):
        z = pd.read_csv(os.path.join(RES, "zeroshot_frozen_on_pur1.csv"))
        t8 = (z.groupby(["channel", "cond"])
              .agg(n=("rmse", "size"), rmse=("rmse", "mean"), rmse_estimate=("rmse_estimate", "mean"),
                   bias_value=("bias_value", "mean"), sigma_median=("sigma_median", "mean"),
                   degraded_rate=("degraded_rate", "mean"), low_conf_rate=("low_conf_rate", "mean"),
                   escalate_n=("escalate_n", "mean"), u_auroc=("u_auroc", "mean"),
                   u_spearman=("u_spearman", "mean")).reset_index())
        t8.to_csv(os.path.join(TAB, "table8_zeroshot.csv"), index=False)

    # ---------------------------------------------------- Table 9 ablation ---
    if os.path.exists(os.path.join(RES, "ablation_pur1.csv")):
        ab = pd.read_csv(os.path.join(RES, "ablation_pur1.csv"))
        t9 = (ab.groupby(["cond", "variant"])
              .agg(n=("rmse", "size"), rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                   mae=("mae", "mean"), snr_db=("snr_gain_db", "mean"),
                   ms=("ms_per_step", "mean")).reset_index())
        t9.to_csv(os.path.join(TAB, "table9_ablation.csv"), index=False)
        t9b = []
        for cond in ab["cond"].unique():
            full = ab[(ab["cond"] == cond) & (ab["variant"] == "full_ungated")].set_index(["seed", "run", "channel"])["rmse"]
            for v in ["single_member", "no_repair"]:
                o = ab[(ab["cond"] == cond) & (ab["variant"] == v)].set_index(["seed", "run", "channel"])["rmse"]
                common = full.index.intersection(o.index)
                w = M.paired_wilcoxon(full.loc[common].values, o.loc[common].values)
                t9b.append({"cond": cond, "compare": f"full vs {v}", "n": len(common),
                            "full_mean": float(full.loc[common].mean()),
                            "variant_mean": float(o.loc[common].mean()),
                            "median_diff_full_minus_var": w["median_diff"], "p_raw": w["p"]})
        pd.DataFrame(t9b).to_csv(os.path.join(TAB, "table9b_ablation_tests.csv"), index=False)

    # ---------------------------------------------------- Table 10 runtime ----
    t10 = (bench.groupby("method")["ms_per_step"].mean().sort_values().reset_index())
    t10.to_csv(os.path.join(TAB, "table10_runtime.csv"), index=False)

    print("tables written to", TAB)
    for f in sorted(os.listdir(TAB)):
        print("  -", f)


if __name__ == "__main__":
    main()
