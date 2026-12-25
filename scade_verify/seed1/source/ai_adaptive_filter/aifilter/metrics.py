"""Evaluation metrics for the simulation: accuracy, oscillation, false alarms,
uncertainty quality and degradation behaviour.
"""
from typing import Dict
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from .config import FS, ALARM_THRESHOLD, ALARM_HYST, ALARM_HOLD, TOL
from .simulator import alarm_state


def rising_edges(state):
    return np.where(np.diff(state.astype(np.int8)) == 1)[0] + 1


def error_metrics(pred, clean, raw, warmup=64):
    p = np.asarray(pred)[warmup:]
    c = np.asarray(clean)[warmup:]
    r = np.asarray(raw)[warmup:]
    e = p - c
    mse_p = float(np.mean(e ** 2))
    mse_r = float(np.mean((r - c) ** 2))
    steady = np.abs(np.diff(c, prepend=c[0])) < 0.002
    osc = float(np.mean(np.abs(np.diff(p, prepend=p[0]))[steady]))
    osc_raw = float(np.mean(np.abs(np.diff(r, prepend=r[0]))[steady]))
    return {
        "rmse": float(np.sqrt(mse_p)),
        "mae": float(np.mean(np.abs(e))),
        "max_abs_err": float(np.max(np.abs(e))),
        "snr_gain_db": float(10 * np.log10(mse_r / max(mse_p, 1e-12))),
        "oscillation": osc,
        "oscillation_reduction_pct": float(100 * (1 - osc / max(osc_raw, 1e-12))),
    }


def _intervals(state):
    z = np.r_[False, np.asarray(state, dtype=bool), False].astype(np.int8)
    d = np.diff(z)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def alarm_metrics(pred, res, warmup=64, tol_s=2.0):
    """Interval-based alarm scoring (robust to alarm-state chatter/merging).

    A predicted alarm interval is a false alarm if it does not overlap any true
    alarm interval (extended by tol_s).  A true alarm is covered if at least one
    predicted interval overlaps it.  Edge matching alone would falsely count a
    genuine event as 'missed' whenever noise had already latched the alarm on.
    """
    ps = alarm_state(pred, ALARM_THRESHOLD, ALARM_HYST, ALARM_HOLD)[warmup:]
    ts = np.asarray(res.true_alarm)[warmup:]
    pi = _intervals(ps)
    ti = _intervals(ts)
    tol = int(tol_s * FS)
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
        "alarm_on_ratio": float(np.mean(ps)),
    }


def uncertainty_metrics(sigma, estimate, clean, cal, accepted, warmup=64):
    s = np.asarray(sigma)[warmup:]
    err = np.abs(np.asarray(estimate)[warmup:] - np.asarray(clean)[warmup:])
    acc = np.asarray(accepted)[warmup:]
    high = s <= cal.theta_safe
    binary = (err > cal.tol).astype(int)
    try:
        auroc = float(roc_auc_score(binary, s)) if 0 < binary.sum() < len(binary) else float("nan")
    except Exception:
        auroc = float("nan")
    rho = float(stats.spearmanr(s, err).statistic)
    expected = cal.a * s + cal.b

    # reliability / expected-calibration error of the confidence model
    edges = np.quantile(s, np.linspace(0, 1, 11))
    ece, wsum = 0.0, 0.0
    bins = []
    for k in range(10):
        m = (s >= edges[k]) & (s <= edges[k + 1] if k == 9 else s < edges[k + 1])
        if m.sum() < 10:
            continue
        obs_err = float(np.mean(err[m]))
        pred_err = float(np.mean(expected[m]))
        w = float(m.mean())
        ece += w * abs(pred_err - obs_err)
        wsum += w
        bins.append({"sigma": float(np.mean(s[m])),
                     "observed_err": obs_err, "predicted_err": pred_err})
    ece = ece / max(wsum, 1e-12)
    return {
        "spearman_sigma_error": rho,
        "auroc_error_gt_tol": auroc,
        "coverage_high_conf": float(np.mean(high)),
        "risk_high_conf": float(np.mean(err[high] > cal.tol)) if high.any() else float("nan"),
        "degradation_rate": float(1 - np.mean(acc)),
        "raw_quarantined_points": int((~acc).sum()),
        "ece_expected_error": float(ece),
        "mean_confidence": float(np.mean(np.exp(-expected / cal.tol))),
        "reliability_bins": bins,
    }


def evaluate_scenario(name, res, ai, others, cal, warmup=64):
    out = {"scenario": name}
    clean, raw = res.clean, res.raw
    for label, y in [("AI adaptive filter", ai["value"])] + list(others.items()):
        m = error_metrics(y, clean, raw, warmup)
        a = alarm_metrics(y, res, warmup)
        out[label] = {**m, **a}
    # ablations on the AI side
    out["AI (no degradation)"] = {**error_metrics(ai["estimate"], clean, raw, warmup),
                                  **alarm_metrics(ai["estimate"], res, warmup)}
    out["_uncertainty"] = uncertainty_metrics(
        ai["uncertainty"], ai["estimate"], clean, cal, ai["accepted"], warmup)
    out["_ai"] = {
        "low_confidence_rate": float(np.mean(ai["low_confidence"][warmup:])),
        "mean_anomaly_prob": float(np.mean(ai["anomaly_prob"][warmup:])),
        "spike_detection_recall": (
            float(np.mean(ai["anomaly_mask"][warmup:][res.spike_mask[warmup:]]))
            if res.spike_mask[warmup:].any() else float("nan")),
        "max_hold": int(np.max(ai["held_steps"][warmup:])),
        "escalated_points": int(np.sum(ai["escalate"][warmup:])),
    }
    return out
