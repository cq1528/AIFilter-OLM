"""Causal classical baselines for the PUR-1 benchmark.

All filters are causal (no future samples) so that they are comparable with
the online AI adaptive filter.  Parameters follow the values used in the
original module delivery (tuned once on the nominal operating condition) and
are kept frozen for every scenario, channel and split.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


def raw(x):
    return np.asarray(x, dtype=np.float64).copy()


def moving_average(x, w=13):
    x = np.asarray(x, dtype=np.float64)
    c = np.concatenate(([0.0], np.cumsum(x)))
    idx = np.arange(len(x))
    j = np.maximum(0, idx - w + 1)
    return (c[idx + 1] - c[j]) / (idx + 1 - j)


def ema(x, alpha=0.12):
    x = np.asarray(x, dtype=np.float64)
    y = signal.lfilter([alpha], [1.0, -(1.0 - alpha)], x,
                       zi=[(1.0 - alpha) * x[0]])
    return y[0]


def butterworth(x, cutoff=0.5, fs=10.0, order=2):
    x = np.asarray(x, dtype=np.float64)
    sos = signal.butter(order, min(cutoff, 0.98 * fs / 2), btype="low",
                        fs=fs, output="sos")
    return signal.sosfilt(sos, x)


def median_causal(x, w=9):
    x = np.asarray(x, dtype=np.float64)
    xp = np.concatenate([np.full(w - 1, x[0]), x])
    win = np.lib.stride_tricks.sliding_window_view(xp, w)
    return np.median(win, axis=1)


def savgol_causal(x, w=11, poly=2):
    x = np.asarray(x, dtype=np.float64)
    coef = signal.savgol_coeffs(w, poly, pos=w - 1)   # trailing window
    xp = np.concatenate([np.full(w - 1, x[0]), x])
    win = np.lib.stride_tricks.sliding_window_view(xp, w)
    return win @ coef


def _kalman_cv(x, q, r, mode="fixed", huber_c=2.0, lam=0.95,
               rmin=1e-3, rmax=2.0):
    """Constant-velocity Kalman filter (Q from q, R from r).

    mode: 'fixed' | 'huber' (innovation clipping) | 'adaptive' (innovation
    based R adaptation, clamped to [rmin, rmax]).
    """
    x = np.asarray(x, dtype=np.float64)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([1.0, 0.0])
    Q = q * np.array([[0.25, 0.5], [0.5, 1.0]])
    P = np.eye(2)
    s = np.array([x[0], 0.0])
    I = np.eye(2)
    n = len(x)
    out = np.empty(n)
    Rt = r
    for i in range(n):
        s = F @ s
        P = F @ P @ F.T + Q
        innov = x[i] - s[0]
        S = P[0, 0] + Rt
        if mode == "huber":
            lim = huber_c * np.sqrt(S)
            if innov > lim:
                innov = lim
            elif innov < -lim:
                innov = -lim
        if mode == "adaptive":
            Rt = lam * Rt + (1 - lam) * max(innov * innov - P[0, 0], 0.0)
            Rt = min(max(Rt, rmin), rmax)
            S = P[0, 0] + Rt
        K = P[:, 0] / S
        s = s + K * innov
        P = (I - np.outer(K, H)) @ P
        out[i] = s[0]
    return out


def kalman_fixed(x, q=1e-4, r=1e-2):
    return _kalman_cv(x, q, r, "fixed")


def kalman_huber(x, q=1e-4, r=1e-2, c=2.0):
    return _kalman_cv(x, q, r, "huber", huber_c=c)


def kalman_adaptive(x, q=1e-4, r=1e-2, lam=0.95, rmin=1e-3, rmax=2.0):
    return _kalman_cv(x, q, r, "adaptive", lam=lam, rmin=rmin, rmax=rmax)


# name -> callable
BASELINES = {
    "Raw": raw,
    "MA(13)": moving_average,
    "EMA(0.12)": ema,
    "Butterworth(0.5Hz)": butterworth,
    "Median(9)": median_causal,
    "Savitzky-Golay(11,2)": savgol_causal,
    "Kalman-CV": kalman_fixed,
    "Kalman-Huber": kalman_huber,
    "Kalman-Adaptive": kalman_adaptive,
}
