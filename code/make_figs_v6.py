# -*- coding: utf-8 -*-
"""v6 figures: corrected fig1/fig2/fig4 and new protocol fig S1."""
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
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import make_figs_v3 as F3

RES = os.path.join(ROOT, "results")
TV3 = os.path.join(RES, "tables_v3")
TV6 = os.path.join(RES, "tables_v6")
OUT = os.path.join(ROOT, "figures_v3")
C = F3.C
conds = F3.CONDS
CSHORT = F3.CSHORT
plt.rcParams.update(F3.plt.rcParams)


def fig1():
    import pur1, uncertainty_v2 as U2
    seed, rid, ch, cond = 0, 0, "nfd-1-cps", "C4_colored_spike"
    runs = pur1.load_runs()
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
            a0.axvspan(sp[0] / 10, sp[-1] / 10, color=C["vermillion"], alpha=0.24, lw=0)
    a0.plot(t, raw[:n], color=C["light"], lw=0.8, label="Noisy observation $x_t$", zorder=1)
    a0.plot(t, ref[:n], color=C["black"], lw=1.5, label="Reference $r_t$", zorder=4)
    a0.plot(t, mt[:n], color=C["blue"], lw=1.1, label="Shrunk estimate $\\tilde{\\mu}_t$", zorder=5)
    a0.plot(t, g["value"][:n], color=C["vermillion"], lw=1.0, ls="--", label="Gated output", zorder=6)
    a0.set_ylabel("Signal (fraction FS)")
    a0.legend(loc="upper right", ncol=2, fontsize=6.8, handlelength=1.4)
    a0.set_title(f"PUR-1 run {rid}, {ch}, C4 (colored noise + spikes); {int(deg.sum())} of {n} samples degraded",
                 loc="left", fontsize=8.5)
    F3.softgrid(a0)
    a1.plot(t, r_hgb[:n], color=C["purple"], lw=0.9, label="Calibrated risk $\\rho_t$")
    a1.axhline(art["theta_safe_v2"], color=C["vermillion"], lw=0.9, ls="--", label="$\\theta_{\\rm safe}$")
    a1.axhline(art["theta_flag_v2"], color=C["grey"], lw=0.8, ls=":", label="$\\theta_{\\rm flag}$")
    a1.set_yscale("log"); a1.set_ylim(2e-3, 3.0)
    a1.set_ylabel("Risk $\\rho_t$"); a1.set_xlabel("Time (s)")
    lg = a1.legend(loc="upper right", ncol=3, fontsize=6.4, handlelength=1.2, frameon=True,
                   facecolor="white", framealpha=0.9, edgecolor="none")
    lg.set_zorder(10)
    F3.softgrid(a1)
    a1.set_xlim(0, t[-1])
    F3.save(fig, "fig1_example")


def fig2():
    t = pd.read_csv(os.path.join(TV3, "p_main_rmse.csv"))
    mets = [("Raw", C["grey"], "o", "--", "Raw"),
            ("EMA(0.12)", C["sky"], "s", "-", "EMA(0.12)"),
            ("Kalman-CV", C["green"], "^", "-", "Kalman-CV"),
            ("Kalman-CV+shrink", "#4D9E6A", "v", "-", "Kalman-CV+shrink"),
            ("TCN-v2-shrunk", C["orange"], "D", "-", "TCN-v2-shrunk"),
            ("AIFilter-ensemble", C["purple"], "P", "-", "AIFilter-ensemble"),
            ("AIFilter-v2-shrunk", C["blue"], "*", "-", "AIFilter-v2-shrunk")]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(8)
    for m, col, mk, ls, lab in mets:
        d = t[t.method == m].set_index("cond")
        v = np.array([float(d.loc[c, "rmse_mean"]) for c in conds])
        vv = np.where(v <= 0, np.nan, v)
        ax.plot(x, vv, ls=ls, marker=mk, ms=4.2 if mk != "*" else 7.0, color=col, lw=1.2,
                label=lab, zorder=3)
    ax.annotate("Raw C0 = 0\n(off log scale)", xy=(0.05, 1.55e-3), fontsize=6.2, color=C["grey"])
    ax.set_yscale("log"); ax.set_ylim(1.5e-3, 0.10)
    ax.set_xticks(x); ax.set_xticklabels(CSHORT)
    ax.set_ylabel("RMSE (fraction FS)"); ax.set_xlabel("Noise condition")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, columnspacing=0.8,
              handlelength=1.5, handletextpad=0.4, fontsize=6.9, labelspacing=0.25, borderaxespad=0.0)
    F3.softgrid(ax)
    F3.save(fig, "fig2_rmse_conditions")


def fig4():
    d = pd.read_csv(os.path.join(TV6, "p_decision_v6.csv"))
    da = d[d.cond == "ALL"].set_index("rule")
    rules = [("v1_sigma_hold_on_mu", "v1 $\\sigma$\nhold $\\mu$", C["light"]),
             ("v1_fit_hold_on_mu", "v1-fit $\\sigma$\nhold $\\mu$", "#CFCFCF"),
             ("v1_sigma_select", "v1 $\\sigma$\nfallback", C["sky"]),
             ("v1_fit_select", "v1-fit $\\sigma$\nfallback", "#8FB8D0"),
             ("v2_risk_hold_on_shrunk", "v2 HGB\nhold $\\tilde{\\mu}$", C["orange"]),
             ("v2_risk_select", "v2 HGB\nfallback", C["blue"]),
             ("v2_risk_lr_select", "v2 LR\nfallback", C["purple"]),
             ("v2_strict_select", "strict\nfallback", C["green"])]
    x = np.arange(len(rules))
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"wspace": 0.26})
    rmse = [da.loc[r, "rmse_final"] for r, _, _ in rules]
    ung = float(da.loc["ungated_shrunk", "rmse_final"])
    a0.bar(x, rmse, 0.64, color=[c for _, _, c in rules], zorder=2, edgecolor="none")
    a0.axhline(ung, color=C["black"], lw=0.9, ls="--", zorder=3,
               label=f"ungated $\\tilde{{\\mu}}$ = {ung:.4f}")
    a0.set_ylim(0, 0.060)
    a0.set_xticks(x); a0.set_xticklabels([lab for _, lab, _ in rules], fontsize=5.1)
    a0.legend(loc="upper right", fontsize=5.7, handlelength=1.4, borderaxespad=0.15)
    a0.set_ylabel("Final output RMSE (fraction FS)")
    a0.set_title("(a) Gate output accuracy", loc="left", fontsize=9)
    for xi, v in zip(x, rmse):
        a0.text(xi, v + 0.0012, f"{v:.4f}", ha="center", va="bottom", fontsize=5.6)
    F3.softgrid(a0)
    w = 0.38
    cap = [da.loc[r, "bad_capture_rate"] for r, _, _ in rules]
    acc = [da.loc[r, "accepted_risk"] for r, _, _ in rules]
    a1.bar(x - w / 2, cap, w, color=C["blue"], label="Bad-point capture", zorder=2)
    a1.bar(x + w / 2, acc, w, color=C["vermillion"], label="Residual risk (accepted)", zorder=2)
    a1.set_ylim(0, 0.78)
    a1.set_xticks(x); a1.set_xticklabels([lab for _, lab, _ in rules], fontsize=5.1)
    a1.set_ylabel("Rate")
    a1.set_title("(b) Capture and residual risk", loc="left", fontsize=9)
    a1.legend(loc="upper left", fontsize=6.6, ncol=2, handlelength=1.1)
    F3.softgrid(a1)
    F3.save(fig, "fig4_gate")


def figS1():
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    ax.set_xlim(0, 100); ax.set_ylim(-2, 103); ax.axis("off")

    def box(x0, y0, w, h, title, lines=None, fc="#F2F6FB", ec="#2B5C8A", fs=5.8,
            lh=1.30):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x0 + w / 2, y0 + h - 2.9, title, ha="center", va="top", fontsize=6.4,
                fontweight="bold", color="#17324D")
        if lines:
            span = max(1, len(lines) - 1)
            step = (h - 6.2) / max(1, span + 0.4)
            yy = y0 + h - 6.2
            # centered block: compute total height by fixed line pitch
            pitch = 2.9
            ytop = y0 + h - 6.0
            ax.text(x0 + w / 2, ytop, "\n".join(lines), ha="center", va="top",
                    fontsize=fs, color="#222222", linespacing=lh)

    def arrow(x1, y1, x2, y2, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=7,
                                     lw=0.8, color="#555555", shrinkA=1, shrinkB=1,
                                     linestyle=ls))

    ax.text(50, 101.2, "Evaluation protocol per seed (PUR-1: 39 runs; lumped-parameter PWR simulator: 40 runs)",
            ha="center", va="top", fontsize=8.0, fontweight="bold")
    ax.text(50, 96.4, "Seeds 0, 1 and 2 draw independent length/type-stratified splits; all branches are parallel, not a chain",
            ha="center", va="top", fontsize=6.1, color="#444444")

    # left: full run set
    box(2, 42, 21, 19, "Full run set",
        ["39 PUR-1 runs", "40 simulator runs", "stratified by run", "length / transient type"])
    # three parallel branches
    box(31, 77, 24, 15, "Train", ["23 runs (PUR-1)", "24 runs (sim.)"])
    box(31, 42, 24, 19, "Calibration", ["8 runs per seed", "4 FIT + 4 CONFORMAL"])
    box(31, 9, 24, 16, "Test", ["8 runs per seed", "3 channels x 8 conditions", "= 192 blocks / seed"])
    # fan from Full run set to the three branches (parallel, not serial)
    arrow(23, 52, 30.6, 84)
    arrow(23, 52, 30.6, 52)
    arrow(23, 52, 30.6, 17)
    # calibration splits into FIT and CONFORMAL
    box(63, 66, 36, 27, "FIT (4 of the 8 calibration runs)",
        ["closed-form shrinkage weights $\\theta$", "HistGBDT + logistic risk models",
         "$\\sigma$ isotonic map and all thresholds", "(95%/80% balanced; strict tier)",
         "4 runs x 3 ch x 8 cond = 96 blocks"], fc="#FFF1D6", ec="#B97A1A", fs=5.6)
    box(63, 36, 25.5, 24, "CONFORMAL (the other 4)",
        ["$s_t=|\\tilde{\\mu}_t-r_t|/(\\sigma_t+c_0)$", "only $\\hat{q}_{90},\\ \\hat{q}_{95},\\ \\hat{q}_{99}$",
         "96 calibration blocks,", "109,056 scores; no threshold", "or risk model is fitted here"],
        fc="#E8F1FA", ec="#2B5C8A", fs=5.6)
    arrow(55, 52, 62.6, 79)
    arrow(55, 52, 62.6, 48)
    # evaluation: receives test blocks, frozen models and quantiles
    box(63, 5, 36, 22, "Evaluation on the 576 test blocks",
        ["apply frozen FIT models and CONFORMAL quantiles", "to the test blocks: RMSE, uncertainty, conformal",
         "coverage, gates, fault/transient metrics", "(Tables S1-S13 and Figs. 2-S1)"], fc="#EAF6EC", ec="#2E7D32", fs=5.6)
    arrow(55, 17, 62.6, 15)
    arrow(94, 66, 94, 27.4)                     # FIT -> evaluation (right channel, avoids CONFORMAL)
    arrow(75.75, 36, 75.75, 27.4)
    # statistical-unit note (bottom-left free area)
    ax.text(2, -1.2,
            "Statistical unit: RUN (PUR-1 n=13 distinct runs; simulator n=21), not the 24/24 seed-run slots.\n"
            "Seeds are repeated measures averaged within run; channels averaged within run; Holm correction and\n"
            "4,000x run-cluster bootstrap; four-factor variance decomposition in Table S3b.",
            ha="left", va="bottom", fontsize=5.7, color="#333333", linespacing=1.34)
    fig.savefig(os.path.join(OUT, "figS1_protocol.png"))
    plt.close(fig)
    print("wrote figS1_protocol")


if __name__ == "__main__":
    fig1(); fig2(); fig4(); figS1()
