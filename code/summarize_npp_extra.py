"""Summarise NPP fault-detection and transient/setpoint results into tables."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(RES, "tables")
os.makedirs(TAB, exist_ok=True)


def fault_tables():
    files = sorted(glob.glob(os.path.join(RES, "npp_fault_cases_seed*.csv")))
    if not files:
        print("no fault cases yet"); return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    rows = []
    for ftype in ["stuck", "drift", "bias_step", "noise_surge", "dropout", "spike_burst"]:
        d = df[df["fault"] == ftype]
        row = {"fault": ftype, "n_cases": len(d)}
        for detname, cols in (("single_deg5", ("single_deg5_det", "single_deg5_delay")),
                              ("single_low10", ("single_low10_det", "single_low10_delay")),
                              ("single_anom3", ("single_anom3_det", "single_anom3_delay")),
                              ("single_risk99_5", ("single_risk99_5_det", "single_risk99_5_delay")),
                              ("redundancy_2oo3", ("red_det", "red_delay"))):
            det_col, dly_col = cols
            if det_col not in d:
                continue
            vdet = d[det_col].astype(float)
            dly = d.loc[vdet > 0, dly_col].astype(float)
            row[f"{detname}_rate"] = float(vdet.mean())
            row[f"{detname}_missed"] = float(1 - vdet.mean())
            row[f"{detname}_delay_med"] = float(dly.median()) if len(dly) else np.nan
            row[f"{detname}_delay_mean"] = float(dly.mean()) if len(dly) else np.nan
            row[f"{detname}_delay_p90"] = float(dly.quantile(0.9)) if len(dly) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "npp_table_fault.csv"), index=False)
    print("== fault detection ==")
    cols = ["fault", "n_cases"] + [c for c in out.columns if c.endswith("_rate") or c.endswith("_delay_med")]
    print(out[cols].round(3).to_string())

    # combined single-channel detectors — computed on the fly
    comb = []
    for ftype in ["stuck", "drift", "bias_step", "noise_surge", "dropout", "spike_burst"]:
        d = df[df["fault"] == ftype]
        row = {"fault": ftype, "n_cases": len(d)}
        for tag, rules in (("any", ("deg5", "low10", "anom3", "risk99_5")),
                           ("lowfa", ("anom3", "risk99_5"))):
            cols_det = [f"single_{r}_det" for r in rules]
            cols_dly = [f"single_{r}_delay" for r in rules]
            any_det = (d[cols_det].max(axis=1) > 0)
            delays = []
            for _, rr in d.iterrows():
                ds = [rr[c] for c, cd in zip(cols_dly, cols_det)
                      if rr[cd] > 0 and np.isfinite(rr[c])]
                if ds:
                    delays.append(min(ds))
            row[f"single_{tag}_rate"] = float(any_det.mean())
            row[f"single_{tag}_missed"] = float(1 - any_det.mean())
            row[f"single_{tag}_delay_med"] = float(np.median(delays)) if delays else np.nan
            row[f"single_{tag}_delay_mean"] = float(np.mean(delays)) if delays else np.nan
            row[f"single_{tag}_delay_p90"] = float(np.percentile(delays, 90)) if delays else np.nan
        comb.append(row)
    pd.DataFrame(comb).to_csv(os.path.join(TAB, "npp_table_fault_combined.csv"), index=False)
    print(pd.DataFrame(comb).round(3).to_string())

    # false alarms
    faf = sorted(glob.glob(os.path.join(RES, "npp_fault_fa_seed*.csv")))
    fa = pd.concat([pd.read_csv(f) for f in faf], ignore_index=True)
    fa.to_csv(os.path.join(RES, "npp_fault_fa_all.csv"), index=False)
    # aggregate single-channel per detector x cond; 2oo3 per cond
    rows = []
    for (fam, det, cond), g in fa.groupby(["family", "detector", "cond"]):
        ep, nb = g["episodes"].sum(), g["blocks"].sum()
        if fam == "single_channel":
            bfa = float(1.0 - np.exp(-ep / nb))
        else:
            bfa = float(g["blocks_with_alarm"].fillna(0).sum() / nb)
        rows.append({"family": fam, "detector": det, "cond": cond, "n_blocks": int(nb),
                     "episodes": int(ep), "episodes_per_block": ep / nb,
                     "episodes_per_hour": ep / (nb * 120.0 / 3600.0),
                     "block_fa_rate": bfa})
    fat = pd.DataFrame(rows)
    fat.to_csv(os.path.join(TAB, "npp_table_fault_fa.csv"), index=False)
    print("== fault-free false alarms (C2 & ALL) ==")
    print(fat[(fat.cond.isin(["C2_white_0.03", "C0_natural", "C7_composite_severe"]))].round(3).to_string())


def transient_tables():
    fp = os.path.join(RES, "npp_transient_metrics.csv")
    if not os.path.exists(fp):
        print("no transient metrics yet"); return
    df = pd.read_csv(fp)
    df = df[df["event_t"].notna()].copy()
    rows = []
    for (cond, m), g in df.groupby(["cond", "method"]):
        lag = g["lag_s"].dropna(); att = g["atten"].dropna()
        rows.append({"cond": cond, "method": m, "n_blocks": len(g),
                     "rmse_full": g["rmse_full"].mean(),
                     "rmse_transient": g["rmse_transient"].mean(),
                     "lag_med_s": lag.median() if len(lag) else np.nan,
                     "lag_mean_s": lag.mean() if len(lag) else np.nan,
                     "lag_p90_s": lag.quantile(0.9) if len(lag) else np.nan,
                     "atten_med_pct": 100 * att.median() if len(att) else np.nan,
                     "atten_mean_pct": 100 * att.mean() if len(att) else np.nan,
                     "n_atten": len(att),
                     "deg_frac_trans": g["deg_frac_transient"].mean() if "deg_frac_transient" in g else np.nan,
                     "hold_max_err_mean": g["hold_max_err_transient"].mean() if "hold_max_err_transient" in g else np.nan,
                     "hold_max_err_p95": g["hold_max_err_transient"].quantile(0.95) if "hold_max_err_transient" in g else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "npp_table_transient.csv"), index=False)
    print("== transient metrics (C2) ==")
    print(out[out.cond == "C2_white_0.03"].round(4).to_string())

    # also transient RMSE by event type for main methods at C2
    sub = df[df.cond == "C2_white_0.03"]
    byt = sub.groupby(["type", "method"])["rmse_transient"].mean().unstack()
    byt.to_csv(os.path.join(TAB, "npp_table_transient_bytype.csv"))

    spf = os.path.join(RES, "npp_setpoint_events.csv")
    if os.path.exists(spf):
        sp = pd.read_csv(spf)
        rows = []
        for (cond, m), g in sp.groupby(["cond", "method"]):
            det = g[g.missed == 0]
            rows.append({"cond": cond, "method": m, "n_events": len(g),
                         "missed_rate": g["missed"].mean(),
                         "delay_med_s": det["delay_s"].median() if len(det) else np.nan,
                         "delay_mean_s": det["delay_s"].mean() if len(det) else np.nan,
                         "delay_p95_s": det["delay_s"].quantile(0.95) if len(det) else np.nan,
                         "abs_delay_p95_s": det["delay_s"].abs().quantile(0.95) if len(det) else np.nan,
                         "premature_rate": g["premature"].mean(),
                         "on_time_rate": float(((g.missed == 0) & (g.delay_s.abs() <= 1.0)).mean())})
        spt = pd.DataFrame(rows)
        spt.to_csv(os.path.join(TAB, "npp_table_setpoint.csv"), index=False)
        print("== setpoint response (C2) ==")
        print(spt[spt.cond == "C2_white_0.03"].round(3).to_string())
        # by setpoint label
        rows = []
        for (lab, m), g in sp[sp.cond == "C2_white_0.03"].groupby(["setpoint", "method"]):
            det = g[g.missed == 0]
            rows.append({"setpoint": lab, "method": m, "n_events": len(g),
                         "missed_rate": g["missed"].mean(),
                         "delay_med_s": det["delay_s"].median() if len(det) else np.nan,
                         "premature_rate": g["premature"].mean()})
        pd.DataFrame(rows).to_csv(os.path.join(TAB, "npp_table_setpoint_bytype.csv"), index=False)


if __name__ == "__main__":
    fault_tables()
    transient_tables()
