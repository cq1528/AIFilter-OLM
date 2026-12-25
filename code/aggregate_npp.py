"""Aggregate NPP simulator results into paper tables (results/tables/npp_*.csv)."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

import metrics as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(RES, "tables")
os.makedirs(TAB, exist_ok=True)


def main():
    shr = pd.concat([pd.read_csv(os.path.join(RES, f"shrink_eval_seed_npp{s}.csv")) for s in (0, 1, 2)], ignore_index=True)
    unc = pd.concat([pd.read_csv(os.path.join(RES, f"uncertainty_eval_seed_npp{s}.csv")) for s in (0, 1, 2)], ignore_index=True)
    dec = pd.concat([pd.read_csv(os.path.join(RES, f"decision_eval_seed_npp{s}.csv")) for s in (0, 1, 2)], ignore_index=True)
    conf = pd.concat([pd.read_csv(os.path.join(RES, f"conformal_eval_seed_npp{s}.csv")) for s in (0, 1, 2)], ignore_index=True)
    cl = pd.read_csv(os.path.join(RES, "bench_classical_npp.csv"))

    # ---------------- main RMSE table ----------------
    rows = []
    for (cond, meth), g in cl.groupby(["cond", "method"], sort=False):
        rows.append({"cond": cond, "method": meth, "n_blocks": len(g),
                     "rmse_mean": g.rmse.mean(), "rmse_std": g.rmse.std(ddof=1),
                     "snr_gain_db_mean": g.snr_gain_db.mean(),
                     "osc_red_pct_mean": g.oscillation_reduction_pct.mean()})
    for cond, g in shr.groupby("cond", sort=False):
        rows.append({"cond": cond, "method": "AIFilter-ensemble", "n_blocks": len(g),
                     "rmse_mean": g.rmse_est.mean(), "rmse_std": g.rmse_est.std(ddof=1),
                     "snr_gain_db_mean": np.nan, "osc_red_pct_mean": np.nan})
        rows.append({"cond": cond, "method": "AIFilter-v2-shrunk", "n_blocks": len(g),
                     "rmse_mean": g.rmse.mean(), "rmse_std": g.rmse.std(ddof=1),
                     "snr_gain_db_mean": g.snr_gain_db.mean(),
                     "osc_red_pct_mean": g.oscillation_reduction_pct.mean()})
    t = pd.DataFrame(rows)
    cond_order = list(dict.fromkeys(cl["cond"]))
    t["cond"] = pd.Categorical(t["cond"], cond_order, ordered=True)
    meth_order = ["Raw", "MA(13)", "EMA(0.12)", "Butterworth(0.5Hz)", "Median(9)", "Savitzky-Golay(11,2)",
                  "Kalman-CV", "Kalman-Huber", "Kalman-Adaptive", "AIFilter-ensemble", "AIFilter-v2-shrunk"]
    t["method"] = pd.Categorical(t["method"], meth_order, ordered=True)
    t = t.sort_values(["cond", "method"])
    t.to_csv(os.path.join(TAB, "npp_table_main.csv"), index=False)

    # ---------------- stats v2 vs classical (block-paired) ----------------
    v2 = shr.set_index(["seed", "run", "channel", "cond"])["rmse"]
    st = []
    for m in ["Raw", "EMA(0.12)", "Butterworth(0.5Hz)", "Kalman-CV", "Kalman-Huber", "Kalman-Adaptive"]:
        base = cl[cl.method == m].set_index(["seed", "run", "channel", "cond"])["rmse"]
        common = v2.index.intersection(base.index)
        a_, b_ = v2.loc[common].values, base.loc[common].values
        w = M.paired_wilcoxon(a_, b_)
        st.append({"baseline": m, "n_pairs": len(common), "ai_mean": a_.mean(), "base_mean": b_.mean(),
                   "median_diff": w["median_diff"], "win_rate": float((a_ < b_).mean()), "p_raw": w["p"]})
    st = pd.DataFrame(st)
    st["p_holm"] = M.holm(st["p_raw"].values)
    st.to_csv(os.path.join(TAB, "npp_table_stats.csv"), index=False)

    # ---------------- uncertainty ----------------
    u = unc.groupby(["score", "cond"]).agg(n_blocks=("auroc", "size"), auroc_mean=("auroc", "mean"),
                                            auroc_std=("auroc", "std"), spearman_mean=("spearman", "mean"),
                                            ece_mean=("ece", "mean"), risk95_mean=("risk@95cov", "mean"),
                                            eaurc_mean=("eaurc", "mean")).reset_index()
    ua = unc.groupby("score").agg(n_blocks=("auroc", "size"), auroc_mean=("auroc", "mean"),
                                   auroc_std=("auroc", "std"), spearman_mean=("spearman", "mean"),
                                   ece_mean=("ece", "mean"), risk95_mean=("risk@95cov", "mean"),
                                   eaurc_mean=("eaurc", "mean")).reset_index()
    ua["cond"] = "ALL"
    u = pd.concat([u, ua], ignore_index=True)
    u.to_csv(os.path.join(TAB, "npp_table_uncertainty.csv"), index=False)

    # ---------------- decision + conformal ----------------
    d = dec.groupby(["rule", "cond"]).agg(n_blocks=("accepted_rate", "size"),
                                          accepted_rate=("accepted_rate", "mean"),
                                          degraded_rate=("degraded_rate", "mean"),
                                          low_conf_rate=("low_conf_rate", "mean"),
                                          accepted_risk=("accepted_risk", "mean"),
                                          bad_capture_rate=("bad_capture_rate", "mean"),
                                          rmse_final=("rmse_final", "mean"),
                                          rmse_est=("rmse_est", "mean"),
                                          escalate_n_mean=("escalate_n", "mean")).reset_index()
    da = dec.groupby("rule").agg(n_blocks=("accepted_rate", "size"),
                                 accepted_rate=("accepted_rate", "mean"),
                                 degraded_rate=("degraded_rate", "mean"),
                                 low_conf_rate=("low_conf_rate", "mean"),
                                 accepted_risk=("accepted_risk", "mean"),
                                 bad_capture_rate=("bad_capture_rate", "mean"),
                                 rmse_final=("rmse_final", "mean"),
                                 rmse_est=("rmse_est", "mean"),
                                 escalate_n_mean=("escalate_n", "mean")).reset_index()
    da["cond"] = "ALL"
    d = pd.concat([d, da], ignore_index=True)
    d.to_csv(os.path.join(TAB, "npp_table_decision.csv"), index=False)
    c = conf.groupby(["method", "alpha", "cond"]).agg(coverage_mean=("coverage", "mean"),
                                                      coverage_std=("coverage", "std"),
                                                      width_mean=("mean_width", "mean")).reset_index()
    ca = conf.groupby(["method", "alpha"]).agg(coverage_mean=("coverage", "mean"),
                                               coverage_std=("coverage", "std"),
                                               width_mean=("mean_width", "mean")).reset_index()
    ca["cond"] = "ALL"
    c = pd.concat([c, ca], ignore_index=True)
    c.to_csv(os.path.join(TAB, "npp_table_conformal.csv"), index=False)

    # ---------------- dataset summary ----------------
    meta = json.load(open(os.path.join(ROOT, "data", "npp_sim", "npp_meta.json"), encoding="utf-8"))
    summ = {"n_runs": len(meta["runs"]), "n_per_type": 5, "n_types": len(meta["types"]),
            "n_samples_per_run": meta["n"], "fs_hz": meta["fs"], "channels": meta["channels"],
            "types": meta["types"]}
    json.dump(summ, open(os.path.join(TAB, "npp_table_dataset.json"), "w", encoding="utf-8"), indent=2)

    # print key views
    print("== NPP RMSE by cond x method ==")
    print(t.pivot_table(index="method", columns="cond", values="rmse_mean", sort=False).round(4).to_string())
    print("\n== stats =="); print(st.round(4).to_string())
    print("\n== uncertainty ALL =="); print(u[u.cond == "ALL"].round(4).to_string())
    print("\n== decision ALL =="); print(d[d.cond == "ALL"].round(3).to_string())
    print("\n== conformal ALL =="); print(c[c.cond == "ALL"].round(3).to_string())


if __name__ == "__main__":
    main()
