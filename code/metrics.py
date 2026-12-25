"""Metrics for accuracy, alarm behaviour, uncertainty quality and statistics."""
from __future__ import annotations

import numpy as np
from scipy import stats as sstats
from aifilter.simulator import alarm_state


# ------------------------------------------------------------------ errors ---
def error_metrics(pred, ref, raw, warmup=64, active_thr=0.002):
    p = np.asarray(pred, dtype=np.float64)[warmup:]
    c = np.asarray(ref, dtype=np.float64)[warmup:]
    r = np.asarray(raw, dtype=np.float64)[warmup:]
    e = p - c
    mse_p = float(np.mean(e ** 2))
    mse_r = float(np.mean((r - c) ** 2))
    snr = 0.0 if mse_r < 1e-15 else float(10 * np.log10(mse_r / max(mse_p, 1e-15)))
    # roughness on steady-reference samples (|Delta ref| < active_thr)
    dref = np.abs(np.diff(c, prepend=c[0]))
    steady = dref < active_thr
    dp = np.abs(np.diff(p, prepend=p[0]))
    dr = np.abs(np.diff(r, prepend=r[0]))
    osc_p = float(dp[steady].mean()) if steady.any() else np.nan
    osc_r = float(dr[steady].mean()) if steady.any() else np.nan
    # active segment errors (samples where reproduction is non-trivial)
    e_a = e[~steady]
    out = {
        "rmse": float(np.sqrt(mse_p)),
        "mae": float(np.mean(np.abs(e))),
        "max_abs_err": float(np.max(np.abs(e))),
        "snr_gain_db": snr,
        "oscillation": osc_p,
        "oscillation_reduction_pct": float(100 * (1 - osc_p / max(osc_r, 1e-12)))
        if steady.any() else np.nan,
        "rmse_active": float(np.sqrt(np.mean(e_a ** 2))) if len(e_a) else np.nan,
        "rmse_static": float(np.sqrt(np.mean(e[steady] ** 2))) if steady.any() else np.nan,
        "steady_frac": float(steady.mean()),
        "n_eval": int(len(e)),
    }
    return out


# ------------------------------------------------------------------ alarms ---
def _intervals(state):
    z = np.r_[False, np.asarray(state, dtype=bool), False].astype(np.int8)
    d = np.diff(z)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def alarm_metrics(pred, ref_state, warmup=64, tol=20, thr=None, hyst=0.004,
                  hold=3):
    """False / missed excursion alarms relative to reference-defined state."""
    if thr is None:
        thr = THR
    p = np.asarray(pred, dtype=np.float64)
    ts = np.asarray(ref_state, dtype=bool)
    ps = alarm_state(p, thr, hyst, hold)
    pi, ti = _intervals(ps), _intervals(ts)
    pi = [(a, b) for a, b in pi if b > warmup]
    ti = [(a, b) for a, b in ti if b > warmup]
    covered = [False] * len(ti)
    matched = set()
    for j, (a, b) in enumerate(ti):
        for k, (c, d) in enumerate(pi):
            if max(c, a - tol) < min(d, b + tol):
                covered[j] = True
                matched.add(k)
    return {
        "false_alarms": int(len(pi) - len(matched)),
        "true_alarms_found": int(sum(covered)),
        "true_alarms_total": int(len(ti)),
        "missed_alarms": int(len(ti) - sum(covered)),
        "alarm_on_ratio": float(np.mean(ps[warmup:])),
    }


THR = 0.0
HYST = 0.004
HOLD = 3


def set_alarm_threshold(thr):
    global THR
    THR = float(thr)


# ------------------------------------------------------------ uncertainty ---
def _rankdata(a):
    a = np.asarray(a)
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=np.float64)
    sa = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def auroc(score, binary):
    score = np.asarray(score, dtype=np.float64)
    binary = np.asarray(binary).astype(bool)
    n1 = int(binary.sum())
    n0 = len(binary) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(score)
    return float((r[binary].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def spearman(a, b):
    ra, rb = _rankdata(a), _rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def risk_coverage(score, err, tau, covs=(0.5, 0.8, 0.9, 0.95)):
    """Selective-prediction metrics: higher score = LESS reliable (risk)."""
    score = np.asarray(score, dtype=np.float64)
    err = np.asarray(err, dtype=np.float64)
    bad = (err > tau).astype(np.float64)
    n = len(score)
    order = np.argsort(score, kind="mergesort")     # most reliable first
    bad_s = bad[order]
    cum = np.cumsum(bad_s)
    out = {}
    for cv in covs:
        k = max(1, int(round(cv * n)))
        out[f"risk@{int(cv * 100)}cov"] = float(cum[k - 1] / k)
    ks = np.arange(1, n + 1)
    # AURC: mean risk over coverage grid
    grid = np.linspace(0.05, 1.0, 20)
    aurc = float(np.mean([cum[max(1, int(round(g * n))) - 1] /
                          max(1, int(round(g * n))) for g in grid]))
    out["aurc"] = aurc
    # oracle AURC (sort by true error)
    bad_or = bad[np.argsort(err)]
    cum_o = np.cumsum(bad_or)
    out["aurc_oracle"] = float(np.mean([cum_o[max(1, int(round(g * n))) - 1] /
                                        max(1, int(round(g * n))) for g in grid]))
    out["eaurc"] = out["aurc"] - out["aurc_oracle"]
    return out


def ece_regression(pred_err, actual_err, n_bins=10):
    """Expected |e| vs realised |e| over quantile bins (weighted gap)."""
    pred_err = np.asarray(pred_err, dtype=np.float64)
    actual_err = np.asarray(actual_err, dtype=np.float64)
    edges = np.quantile(pred_err, np.linspace(0, 1, n_bins + 1))
    ece, wsum = 0.0, 0.0
    for k in range(n_bins):
        m = (pred_err >= edges[k]) & (pred_err <= edges[k + 1] if k == n_bins - 1
                                      else pred_err < edges[k + 1])
        if m.sum() < 5:
            continue
        w = float(m.mean())
        ece += w * abs(float(pred_err[m].mean()) - float(actual_err[m].mean()))
        wsum += w
    return float(ece / max(wsum, 1e-12))


def interval_metrics(lo, hi, ref, warmup=64):
    lo = np.asarray(lo, dtype=np.float64)[warmup:]
    hi = np.asarray(hi, dtype=np.float64)[warmup:]
    ref = np.asarray(ref, dtype=np.float64)[warmup:]
    cov = float(np.mean((ref >= lo) & (ref <= hi)))
    return {"coverage": cov, "mean_width": float(np.mean(hi - lo))}


# ------------------------------------------------------------- statistics ---
def bootstrap_ci(x, n_boot=2000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_wilcoxon(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 5 or np.allclose(a, b):
        return {"stat": np.nan, "p": 1.0 if np.allclose(a, b) else np.nan,
                "median_diff": float(np.median(a - b)) if len(a) else np.nan}
    res = sstats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"stat": float(res.statistic), "p": float(res.pvalue),
            "median_diff": float(np.median(a - b))}


def holm(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj
