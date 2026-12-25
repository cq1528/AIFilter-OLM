# -*- coding: utf-8 -*-
"""Revised SCI-style figures for the v3 revision (figures_v3/fig1..fig6)."""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
RES = os.path.join(ROOT, "results")
TAB = os.path.join(RES, "tables_v3")
OUT = os.path.join(ROOT, "figures_v3")
os.makedirs(OUT, exist_ok=True)

C = {"blue": "#0072B2", "green": "#009E73", "orange": "#E69F00", "vermillion": "#D55E00",
     "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#8C8C8C", "light": "#BFBFBF",
     "black": "#1A1A1A", "yellow": "#F0E442"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9.2, "axes.titlesize": 9.2,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 7.4,
    "axes.linewidth": 0.9, "axes.edgecolor": "#222222",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
    "mathtext.fontset": "dejavusans", "legend.frameon": False,
})
CONDS = ["C0_natural", "C1_white_0.01", "C2_white_0.03", "C3_white_0.06",
         "C4_colored_spike", "C5_impulse_emi", "C6_drift_bias_quant", "C7_composite_severe"]
CSHORT = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]


def softgrid(ax, axis="y"):
    ax.grid(axis=axis, color="#D9D9D9", lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"))
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ fig 1 ---
def fig1():
    import pur1, uncertainty_v2 as U2
    seed, rid, ch, cond = 0, 0, "nfd-1-cps", "C4_colored_spike"
    runs = pur1.load_runs(); split = pur1.make_splits(runs, seed)
    assert rid in split["test"], "run not in test split of seed 0"
    adir = os.path.join(ROOT, "module", f"artifacts_pur1_seed{seed}")
    art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
    models = pickle.load(open(os.path.join(adir, "uncertainty_v2.pkl"), "rb"))
    d = np.load(os.path.join(RES, "cache", f"test_s{seed}_r{rid}_{ch}_{cond}.npz"))
    raw = d["raw"].astype(float); ref = d["ref"].astype(float)
    mu = d["estimate"].astype(float); sig = d["uncertainty"].astype(float)
    pa = d["anomaly_prob"].astype(float); rep = d["repair_applied"].astype(float)
    w, nu, mt = U2.apply_shrinkage(raw, mu, sig, pa, rep, art["shrinkage"])
    X = U2.build_features(raw, mt, sig, pa, rep, nu=nu, w=w, est_net=mu)
    r_lr, r_hgb, eh = U2.score_stack(models, X)
    g = U2.gate_select(r_hgb, mt, mu, art["theta_safe_v2"], art["theta_flag_v2"])
    n = min(1000, len(ref)); t = np.arange(n) / 10.0
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True,
                                 gridspec_kw={"height_ratios": [1.55, 1.0], "hspace": 0.10})
    deg = g["degraded"][:n]
    ts = np.where(deg)[0]
    if len(ts):
        splits = np.split(ts, np.where(np.diff(ts) > 1)[0] + 1)
        for sp in splits:
            a0.axvspan(sp[0] / 10, sp[-1] / 10, color=C["vermillion"], alpha=0.10, lw=0)
    a0.plot(t, raw[:n], color=C["light"], lw=0.8, label="Noisy observation $x_t$", zorder=1)
    a0.plot(t, ref[:n], color=C["black"], lw=1.5, label="Reference $r_t$", zorder=4)
    a0.plot(t, mt[:n], color=C["blue"], lw=1.1, label="Shrunk estimate $\\tilde{\\mu}_t$", zorder=5)
    a0.plot(t, g["value"][:n], color=C["vermillion"], lw=1.0, ls="--", label="Gated output", zorder=6)
    a0.set_ylabel("Signal (fraction FS)")
    a0.legend(loc="upper right", ncol=2, fontsize=6.8, handlelength=1.4)
    a0.set_title(f"PUR-1 run {rid}, {ch}, C4 (coloured noise + spikes); {int(deg.sum())} of {n} samples degraded",
                 loc="left", fontsize=8.5)
    softgrid(a0)
    a1.plot(t, r_hgb[:n], color=C["purple"], lw=0.9, label="Calibrated risk $\\rho_t$")
    a1.axhline(art["theta_safe_v2"], color=C["vermillion"], lw=0.9, ls="--", label="$\\theta_{\\rm safe}$")
    a1.axhline(art["theta_flag_v2"], color=C["grey"], lw=0.8, ls=":", label="$\\theta_{\\rm flag}$")
    a1.set_yscale("log"); a1.set_ylim(2e-3, 3.0)
    a1.set_ylabel("Risk $\\rho_t$"); a1.set_xlabel("Time (s)")
    lg = a1.legend(loc="upper right", ncol=3, fontsize=6.4, handlelength=1.2, frameon=True,
                   facecolor="white", framealpha=0.9, edgecolor="none")
    lg.set_zorder(10)
    softgrid(a1)
    a1.set_xlim(0, t[-1])
    save(fig, "fig1_example")


# ------------------------------------------------------------------ fig 2 ---
def fig2():
    t = pd.read_csv(os.path.join(TAB, "p_main_rmse.csv"))
    mets = [("Raw", C["light"], "Raw"), ("EMA(0.12)", C["sky"], "EMA(0.12)"),
            ("Kalman-CV", C["green"], "Kalman-CV"),
            ("Kalman-CV+shrink", "#8FD3B8", "Kalman-CV+shrink (own $\\theta$)"),
            ("TCN-v2-shrunk", C["orange"], "TCN+shrink"),
            ("AIFilter-ensemble", C["purple"], "AI ensemble"),
            ("AIFilter-v2-shrunk", C["blue"], "Proposed (v2-shrunk)")]
    fig, ax = plt.subplots(figsize=(7.2, 3.25))
    x = np.arange(8); n = len(mets); w = 0.8 / n
    for i, (m, col, lab) in enumerate(mets):
        d = t[t.method == m].set_index("cond")
        v = np.array([float(d.loc[c, "rmse_mean"]) for c in CONDS])
        ax.bar(x + (i - (n - 1) / 2) * w, v, w * 0.92, color=col, label=lab, zorder=2,
               edgecolor="none")
    ax.set_yscale("log"); ax.set_ylim(1.5e-3, 0.12)
    ax.set_xticks(x); ax.set_xticklabels(CSHORT)
    ax.set_ylabel("RMSE (fraction FS)"); ax.set_xlabel("Noise condition")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, columnspacing=0.8,
              handlelength=1.1, handletextpad=0.35, fontsize=6.9, labelspacing=0.25, borderaxespad=0.0)
    softgrid(ax)
    save(fig, "fig2_rmse_conditions")


# ------------------------------------------------------------------ fig 3 ---
def fig3():
    d = np.load(os.path.join(RES, "v3_cache", "test_scores.npz"))
    bad = d["bad"].astype(np.float64)
    scores = [("sigma_iso", d["p_sigma_iso"].astype(np.float64), C["sky"], "$\\sigma$ (isotonic recal.)"),
              ("risk_lr", d["p_lr"].astype(np.float64), C["green"], "Logistic risk"),
              ("risk_hgb", d["p_hgb"].astype(np.float64), C["blue"], "HistGBDT risk")]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.26})
    cov = np.linspace(0.05, 1.0, 40)
    for key, sc, col, lab in scores:
        order = np.argsort(sc, kind="mergesort")
        bs = bad[order]; cum = np.cumsum(bs)
        risks = [cum[max(1, int(round(c * len(bs)))) - 1] / max(1, int(round(c * len(bs)))) for c in cov]
        a0.plot(cov, risks, color=col, lw=1.4, label=lab)
    a0.axhline(0.05, color=C["grey"], lw=0.8, ls="--")
    a0.set_xlabel("Coverage (accepted fraction)"); a0.set_ylabel("Bad-point rate among accepted")
    a0.set_yscale("log"); a0.set_ylim(5e-5, 1.0); a0.set_xlim(0.05, 1.0)
    a0.set_title("(a) Risk–coverage curves", loc="left", fontsize=9)
    a0.legend(loc="lower right", fontsize=6.8, handlelength=1.2)
    softgrid(a0)
    edges = np.linspace(0, 1, 11)
    for key, sc, col, lab in scores:
        xs, ys = [], []
        order = np.argsort(sc, kind="mergesort")
        chunks = np.array_split(order, 10)
        for idx in chunks:
            xs.append(float(sc[idx].mean()))
            ys.append(float(bad[idx].mean()) if bad[idx].mean() > 0 else np.nan)
        a1.plot(xs, ys, "-o", color=col, ms=3.2, lw=1.1, label=lab)
    a1.plot([0, 1], [0, 1], color=C["grey"], lw=0.8, ls="--")
    a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlim(2e-4, 1); a1.set_ylim(1e-3, 1)
    a1.set_xlabel("Predicted bad-point probability"); a1.set_ylabel("Observed bad-point frequency")
    a1.set_title("(b) Reliability diagram (10 quantile bins)", loc="left", fontsize=9)
    a1.annotate("LR bin 1", xy=(0.0003, 0.0098), xytext=(0.00055, 0.030), fontsize=5.8,
                color=C["black"], arrowprops=dict(arrowstyle="-", lw=0.6, color=C["grey"]))
    a1.legend(loc="upper left", fontsize=6.8, handlelength=1.2)
    softgrid(a1, "both")
    save(fig, "fig3_uncertainty")


# ------------------------------------------------------------------ fig 4 ---
def fig4():
    d = pd.read_csv(os.path.join(TAB, "p_decision.csv"))
    da = d[d.cond == "ALL"].set_index("rule")
    rules = [("v1_sigma_hold_on_mu", "v1 $\\sigma$\nhold $\\mu$", C["light"]),
             ("v1_sigma_hold_on_shrunk", "v1 $\\sigma$\nhold $\\tilde{\\mu}$", C["sky"]),
             ("v1_sigma_select", "v1 $\\sigma$\nfallback", C["green"]),
             ("v2_risk_hold_on_shrunk", "v2 $\\rho$\nhold $\\tilde{\\mu}$", C["orange"]),
             ("v2_risk_select", "v2 $\\rho$\nfallback", C["blue"]),
             ("v2_strict_select", "v2 strict\nfallback", C["purple"])]
    x = np.arange(len(rules))
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.2, 2.95), gridspec_kw={"wspace": 0.25})
    rmse = [da.loc[r, "rmse_final"] for r, _, _ in rules]
    ung = da.loc["v2_risk_select", "rmse_est"]
    a0.bar(x, rmse, 0.62, color=[c for _, _, c in rules], zorder=2)
    a0.axhline(ung, color=C["black"], lw=0.9, ls="--")
    a0.text(-0.45, ung * 1.02, "ungated $\\tilde{\\mu}$", ha="left", va="bottom", fontsize=6.4)
    a0.set_yscale("log"); a0.set_ylim(0.015, 0.06)
    a0.set_xticks(x); a0.set_xticklabels([lab for _, lab, _ in rules], fontsize=6.5)
    a0.set_ylabel("Final output RMSE (fraction FS)")
    a0.set_title("(a) Gate output accuracy", loc="left", fontsize=9)
    for xi, v in zip(x, rmse):
        a0.text(xi, v * 1.01, f"{v:.3f}", ha="center", va="bottom", fontsize=6.0)
    softgrid(a0)
    w = 0.38
    cap = [da.loc[r, "bad_capture_rate"] for r, _, _ in rules]
    acc = [da.loc[r, "accepted_risk"] for r, _, _ in rules]
    a1.bar(x - w / 2, cap, w, color=C["blue"], label="Bad-point capture", zorder=2)
    a1.bar(x + w / 2, acc, w, color=C["vermillion"], label="Risk among accepted", zorder=2)
    a1.set_xticks(x); a1.set_xticklabels([lab for _, lab, _ in rules], fontsize=6.5)
    a1.set_ylim(0, 1.0); a1.set_ylabel("Rate")
    a1.set_title("(b) Safety benefit and residual risk", loc="left", fontsize=9)
    a1.legend(loc="upper left", fontsize=6.8, ncol=2, handlelength=1.2)
    softgrid(a1)
    save(fig, "fig4_gate")


# ------------------------------------------------------------------ fig 5 ---
def fig5():
    fp_t = os.path.join(TAB, "n_fault.csv"); fp_s = os.path.join(TAB, "n_drift_sweep.csv")
    if not (os.path.exists(fp_t) and os.path.exists(fp_s)):
        print("fig5 postponed: fault tables not ready"); return
    f = pd.read_csv(fp_t).set_index("fault")
    faults = ["stuck", "drift", "bias_step", "noise_surge", "dropout", "spike_burst"]
    names = ["Stuck", "Drift", "Bias", "Noise", "Dropout", "Pulse"]
    series = [("single_anom3", "anom3", C["orange"]), ("single_low10", "low10", C["sky"]),
              ("single_risk99_5", "risk99_5", C["purple"]), ("red", "2oo3", C["green"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"wspace": 0.34, "width_ratios": [1.35, 1, 1]})
    a0, a1, a2 = axes
    x = np.arange(len(faults)); n = len(series); w = 0.8 / n
    for i, (key, lab, col) in enumerate(series):
        a0.bar(x + (i - (n - 1) / 2) * w, [f.loc[k, f"{key}_rate"] for k in faults], w * 0.92,
               color=col, label=lab, zorder=2)
    a0.set_xticks(x); a0.set_xticklabels(names, fontsize=6.4, rotation=18, ha="right")
    a0.set_ylim(0, 1.08); a0.set_ylabel("Detection rate")
    a0.set_title("(a) Fault detection", loc="left", fontsize=8.8)
    a0.legend(loc="upper left", bbox_to_anchor=(0, 1.02), ncol=4, columnspacing=0.7, handlelength=0.9,
              handletextpad=0.3, fontsize=6.2, borderaxespad=0.0)
    softgrid(a0)
    s = pd.read_csv(fp_s).sort_values("slope_pct_per_s")
    for key, lab, col in series:
        a1.plot(s.slope_pct_per_s, s[f"{key}_rate"], "-o", ms=3, color=col, lw=1.1, label=lab)
        a2.plot(s.slope_pct_per_s, s[f"{key}_delay_med"], "-o", ms=3, color=col, lw=1.1, label=lab)
    a1.set_xscale("log"); a1.set_ylim(-0.03, 1.05)
    a1.set_xlabel("Drift slope (%FS/s)"); a1.set_ylabel("Detection rate")
    a1.set_title("(b) Drift-rate sweep", loc="left", fontsize=8.8); softgrid(a1)
    a2.set_xscale("log"); a2.set_yscale("log"); a2.set_ylim(9, 110)
    a2.set_xlabel("Drift slope (%FS/s)"); a2.set_ylabel("Median delay (s)")
    a2.set_title("(c) Detection delay", loc="left", fontsize=8.8); softgrid(a2)
    save(fig, "fig5_npp_fault")


# ------------------------------------------------------------------ fig 6 ---
def fig6():
    tr = pd.read_csv(os.path.join(TAB, "n_transient.csv"))
    sp_ = pd.read_csv(os.path.join(TAB, "n_setpoint.csv"))
    c2 = "C2_white_0.03"
    order = ["Raw", "EMA(0.12)", "Butterworth(0.5Hz)", "Kalman-CV", "AIFilter-ensemble",
             "AIFilter-v2-shrunk", "AIFilter-v2-gated"]
    short = ["Raw", "EMA(0.12)", "Butterworth(0.5Hz)", "Kalman-CV", "AIFilter-ensemble",
             "AIFilter-v2-shrunk", "AIFilter-v2-gated"]
    cols = [C["light"], C["sky"], C["green"], C["orange"], C["purple"], C["blue"], C["vermillion"]]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.65), gridspec_kw={"wspace": 0.34})
    a0, a1, a2 = axes
    tl = tr[tr.cond == c2].set_index("method")
    x = np.arange(len(order))
    lag = [float(tl.loc[m, "lag_s"]) for m in order]
    lo = [lag[i] - float(tl.loc[m, "lag_ci_low"]) for i, m in enumerate(order)]
    hi = [float(tl.loc[m, "lag_ci_high"]) - lag[i] for i, m in enumerate(order)]
    a0.bar(x, lag, 0.62, color=cols, yerr=[lo, hi], capsize=2, error_kw={"lw": 0.7, "ecolor": "#333333"}, zorder=2)
    a0.set_xticks(x); a0.set_xticklabels(short, fontsize=5.1, rotation=62, ha="right")
    a0.set_ylabel("Lag (s)"); a0.set_ylim(0, 0.85)
    a0.set_title("(a) Pooled lag (C2)", loc="left", fontsize=8.8); softgrid(a0)
    att = [float(tl.loc[m, "atten_med_pct"]) for m in order]
    a1.bar(x, att, 0.62, color=cols, zorder=2)
    a1.set_xticks(x); a1.set_xticklabels(short, fontsize=5.1, rotation=62, ha="right")
    a1.set_ylabel("Median peak attenuation (%)")
    a1.set_title("(b) Peak attenuation (C2)", loc="left", fontsize=8.8); softgrid(a1)
    sl = sp_[sp_.cond == c2].set_index("method")
    on = [100 * float(sl.loc[m, "on_time_rate"]) for m in order]
    pre = [100 * float(sl.loc[m, "premature_rate"]) for m in order]
    miss = [100 * float(sl.loc[m, "missed_rate"]) for m in order]
    w = 0.27
    a2.bar(x - w, on, w, color=C["blue"], label="On time", zorder=2)
    a2.bar(x, pre, w, color=C["vermillion"], label="Premature", zorder=2)
    a2.bar(x + w, miss, w, color=C["grey"], label="Missed", zorder=2)
    a2.set_xticks(x); a2.set_xticklabels(short, fontsize=5.1, rotation=62, ha="right")
    a2.set_ylabel("Share of set-point events (%)"); a2.set_ylim(0, 100)
    a2.set_title("(c) Set-point response (C2)", loc="left", fontsize=8.8)
    a2.legend(loc="upper left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=5.8, columnspacing=0.5,
              handlelength=0.8, handletextpad=0.25, borderaxespad=0.0)
    softgrid(a2)
    save(fig, "fig6_transient")


if __name__ == "__main__":
    names = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6"]
    for nm in names:
        globals()[nm]()
