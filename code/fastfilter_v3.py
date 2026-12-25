"""Python streaming mirror of the SCADE v3 model (ensemble + repair + closed-form
8-feature shrinkage + closed-form 14-feature logistic risk risk_lr + risk
fallback gate).

The risk score here is evaluated with the SAME folded float64 constants as the
SCADE dataflow (w_i = coef_i/scale_i and b = intercept - sum coef_i mean_i/scale_i,
rounded to 9 significant digits); it differs from sklearn's float32-rounded
StandardScaler path only at the 1e-6 level (diagnostic reported by
verify_scade_v3).
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import uncertainty_v2 as U2  # noqa: E402
from fastfilter_v2 import FastStreamingFilterV2  # noqa: E402


def risk_features(raw, mt, mu, sigma, p, rep, nu, w, prev_mt, first):
    """14 features in the exact order of uncertainty_v2.build_features,
    evaluated causally (rolling median 128 / mean 64 of sigma padded on the
    left with sigma[0], |Delta mt| with d[0] = 0, nu from 32-tap |Delta x|)."""
    sl = slice(None)
    n = len(mt)
    sigma_med = np.empty(n); sigma_mean = np.empty(n)
    for t in range(n):
        buf = np.empty(128)
        k = min(t + 1, 128)
        buf[128 - k:] = sigma[t - k + 1:t + 1]
        buf[:128 - k] = sigma[0]
        sigma_med[t] = np.median(buf)
        sigma_mean[t] = buf[64:].mean()
    d_est = np.empty(n); d_est[0] = 0.0
    if n > 1:
        d_est[1:] = np.abs(np.diff(mt))
    X = np.column_stack([
        sigma, np.log(sigma + 1e-5), sigma / (sigma_med + 1e-6), sigma_mean,
        p, rep, nu, d_est, np.abs(raw - mt), np.abs(raw - mu),
        sigma * nu, d_est / (nu + 1e-4), w, sigma / (nu + 1e-4)])
    return X


def sigmoid64(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class FastStreamingFilterV3(FastStreamingFilterV2):
    def __init__(self, members, theta_shrink, risk_w, risk_b,
                 theta_risk_safe, theta_risk_flag, **kw):
        super().__init__(members, theta_shrink, **kw)
        self.risk_w = np.asarray(risk_w, dtype=np.float64)
        self.risk_b = float(risk_b)
        self.theta_risk_safe = float(theta_risk_safe)
        self.theta_risk_flag = float(theta_risk_flag)

    def filter_sequence_v3(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        base = self.filter_sequence(raw)
        mu = base["estimate"].astype(np.float64)
        sig = base["uncertainty"].astype(np.float64)
        pa = base["anomaly_prob"].astype(np.float64)
        rp = base["repair_applied"].astype(np.float64)
        w, nu, mt = U2.apply_shrinkage(raw, mu, sig, pa, rp, self.shrink)
        rep = rp.astype(np.float64)
        X = risk_features(raw, mt, mu, sig, pa, rep, nu, w, None, None)
        risk = sigmoid64(self.risk_b + X @ self.risk_w)
        deg = risk > self.theta_risk_safe
        low = risk > self.theta_risk_flag
        value = np.where(deg, mu, mt)
        held = np.zeros(len(risk), dtype=np.int64)
        run = 0
        for t in range(len(risk)):
            run = run + 1 if deg[t] else 0
            held[t] = run
        return {"value": value, "estimate": mt, "ensemble": mu, "weight": w,
                "confidence": base["confidence"], "uncertainty": sig,
                "low_confidence": low, "degraded": deg, "accepted": ~deg,
                "held_steps": held, "escalate": held > 40,
                "anomaly_prob": pa, "repair_applied": base["repair_applied"],
                "risk": risk}
