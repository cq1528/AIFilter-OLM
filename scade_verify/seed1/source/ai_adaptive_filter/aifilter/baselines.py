"""Conventional filters used as comparison baselines.

They are tuned ONCE on the nominal scene (that is exactly the manual tuning the
requirement complains about) and then frozen.  Additionally an "oracle retuned"
Kalman filter is provided: its Q/R are re-selected by a grid search on each
scene using the clean truth, i.e. the best a human expert could do with manual
per-scene retuning.
"""
from typing import Dict
import numpy as np
from scipy import signal

from .config import FS


def raw(x):
    return np.asarray(x, dtype=np.float64).copy()


def moving_average(x, w=9):
    x = np.asarray(x, dtype=np.float64)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        j = max(0, i - w + 1)
        out[i] = (c[i + 1] - c[j]) / (i + 1 - j)
    return out


def ema(x, alpha=0.15):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def median_causal(x, w=5):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.median(x[max(0, i - w + 1):i + 1])
    return out


def butterworth(x, cutoff=0.8):
    x = np.asarray(x, dtype=np.float64)
    sos = signal.butter(2, min(cutoff, 0.98 * FS / 2), btype="low",
                        fs=FS, output="sos")
    return signal.sosfilt(sos, x)          # causal, no future leakage


def kalman_cv(x, q=1e-4, r=1e-2):
    """Constant-velocity Kalman filter with fixed Q/R."""
    x = np.asarray(x, dtype=np.float64)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([1.0, 0.0])
    Q = q * np.array([[0.25, 0.5], [0.5, 1.0]])
    P = np.eye(2)
    s = np.array([x[0], 0.0])
    out = np.empty_like(x)
    I = np.eye(2)
    for i, v in enumerate(x):
        s = F @ s
        P = F @ P @ F.T + Q
        innov = v - H @ s
        S = float(H @ P @ H) + r
        K = (P @ H) / S
        s = s + K * innov
        P = (I - np.outer(K, H)) @ P
        out[i] = s[0]
    return out


Q_GRID = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
R_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def tune_kalman(raw_in, clean, warmup=64):
    best = (np.inf, 1e-4, 1e-2)
    for q in Q_GRID:
        for r in R_GRID:
            y = kalman_cv(raw_in, q, r)[warmup:]
            e = float(np.sqrt(np.mean((y - clean[warmup:]) ** 2)))
            if e < best[0]:
                best = (e, q, r)
    return {"q": best[1], "r": best[2], "rmse": best[0]}


def tune_simple(raw_in, clean, warmup=64):
    """One-time manual tuning of EMA / MA / Butterworth on a nominal scene."""
    def score(y):
        return float(np.sqrt(np.mean((y[warmup:] - clean[warmup:]) ** 2)))
    a_grid = [0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5]
    w_grid = [5, 7, 9, 13, 17, 25]
    c_grid = [0.3, 0.5, 0.8, 1.2, 2.0]
    return {
        "ema_alpha": min(a_grid, key=lambda a: score(ema(raw_in, a))),
        "ma_w": min(w_grid, key=lambda w: score(moving_average(raw_in, w))),
        "butter_cutoff": min(c_grid, key=lambda c: score(butterworth(raw_in, c))),
        "median_w": min([3, 5, 7, 9], key=lambda w: score(median_causal(raw_in, w))),
    }


def apply_all(raw_in, params, kalman_params=None):
    """Frozen (nominal-tuned) conventional filters."""
    kp = kalman_params or {"q": 1e-4, "r": 1e-2}
    return {
        "Raw (no filter)": raw(raw_in),
        "Moving average": moving_average(raw_in, params["ma_w"]),
        "EMA low-pass": ema(raw_in, params["ema_alpha"]),
        "Butterworth LPF": butterworth(raw_in, params["butter_cutoff"]),
        "Kalman (fixed Q/R)": kalman_cv(raw_in, kp["q"], kp["r"]),
        "Median filter": median_causal(raw_in, params["median_w"]),
    }
