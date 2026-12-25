"""Qinshan-II-like sensor signal simulator.

The "clean" signal is a *selected high-fidelity label*: slow process dynamics,
quasi-periodic pulse trains (pump/valve switching), smooth maneuver ramps and
real threshold excursions.  The measurement chain then injects white / coloured
noise, impulsive EMI spikes and bursts, drift, bias, dropouts, quantisation and
line interference.  The clean trace is never shown to the filter at inference.
"""
from dataclasses import dataclass, field
from typing import Dict, Tuple
import numpy as np

from .config import FS, WINDOW, X_MEAN, X_STD, ALARM_THRESHOLD, ALARM_HOLD, ALARM_HYST


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class NoiseSpec:
    sigma: float = 0.03            # white noise std (fraction of FS)
    colored: float = 0.0           # AR(1) coloured noise std
    spike_p: float = 0.0           # per-sample impulse probability
    spike_amp: Tuple[float, float] = (0.08, 0.30)
    bursts: int = 0                # number of contiguous EMI bursts
    burst_len: Tuple[int, int] = (6, 22)
    drift: float = 0.0             # slow random-walk drift
    bias: float = 0.0              # abrupt bias step
    emi: float = 0.0               # sinusoidal interference amplitude
    hetero: float = 0.0            # heteroscedastic noise modulation
    dropouts: int = 0              # flat-line / stuck-sensor episodes
    quant: float = 0.0             # quantisation step (0 = off)
    label: str = ""


@dataclass
class SimResult:
    clean: np.ndarray
    raw: np.ndarray
    spike_mask: np.ndarray
    unreliable: np.ndarray
    true_alarm: np.ndarray
    t: np.ndarray
    meta: Dict = field(default_factory=dict)


def make_clean(n: int, seed: int, fs: float = FS,
               maneuvers: bool = True, alarm_event: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Generate the strictly-selected clean label trace."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    ph = rng.uniform(0, 2 * np.pi, 3)
    y = (0.45
         + 0.055 * np.sin(2 * np.pi * t / 85.0 + ph[0])
         + 0.018 * np.sin(2 * np.pi * t / 13.0 + ph[1])
         + 0.008 * np.sin(2 * np.pi * t / 3.1 + ph[2]))

    # quasi-periodic process pulse train (true dynamics, NOT noise)
    period = rng.uniform(2.6, 4.2)
    c = rng.uniform(1.0, 4.0)
    while c < t[-1]:
        width = rng.uniform(0.12, 0.30)
        amp = rng.uniform(0.012, 0.035) * rng.choice([-1.0, 1.0])
        y += amp * np.exp(-0.5 * ((t - c) / width) ** 2)
        c += period * rng.uniform(0.85, 1.15)

    # smooth load-following maneuvers (plateau-shaped ramps)
    if maneuvers:
        for _ in range(int(rng.integers(2, 5))):
            t0 = rng.uniform(8.0, max(9.0, t[-1] - 28.0))
            dur = rng.uniform(4.0, 12.0)
            amp = rng.uniform(-0.10, 0.12)
            y += amp * (_sigmoid((t - t0) / (dur / 6.0))
                        - _sigmoid((t - t0 - dur) / (dur / 6.0)))

    # genuine high-level excursion -> a TRUE alarm that must not be suppressed
    if alarm_event:
        t1 = rng.uniform(0.28 * t[-1], 0.62 * t[-1])
        t2 = t1 + rng.uniform(6.0, 12.0)
        y += 0.24 * (_sigmoid((t - t1) / 0.7) - _sigmoid((t - t2) / 0.7))

    # near-setpoint operation: the process is held just below the alarm limit.
    # Measurement noise then makes the RAW signal chatter across the setpoint,
    # which is exactly the "经常性误触发报警" situation described in the spec.
    # The clean trace itself stays below the setpoint (no true alarm here).
    tp0, tp1 = 0.74 * t[-1], 0.95 * t[-1]
    gate = _sigmoid((t - tp0) / 0.8) - _sigmoid((t - tp1) / 0.8)
    level = 0.585 + 0.003 * np.sin(2 * np.pi * t / 7.0 + ph[0])
    y = y * (1.0 - gate) + level * gate

    return t, np.clip(y, 0.02, 0.98)


def apply_noise(clean: np.ndarray, spec: NoiseSpec, seed: int,
                fs: float = FS) -> SimResult:
    rng = np.random.default_rng(seed)
    n = len(clean)
    t = np.arange(n) / fs
    x = clean.astype(np.float64).copy()

    white = rng.normal(0.0, spec.sigma, n)
    if spec.hetero > 0:
        white *= (1.0 + spec.hetero * np.sin(2 * np.pi * t / 23.0
                                             + rng.uniform(0, 6.28))) ** 2
    x += white

    if spec.colored > 0:
        e = rng.normal(0.0, 1.0, n)
        c = np.empty(n)
        acc = 0.0
        for i in range(n):
            acc = 0.90 * acc + e[i]
            c[i] = acc
        c /= (c.std() + 1e-12)
        x += spec.colored * c

    if spec.emi > 0:
        f = 2.3 + rng.uniform(-0.2, 0.2)
        x += spec.emi * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))

    if spec.drift > 0:
        rw = np.cumsum(rng.normal(0.0, 1.0, n)) / np.sqrt(n)
        x += spec.drift * (rw - rw.mean())

    if spec.bias != 0.0:
        k = int(rng.uniform(0.45, 0.85) * n)
        x[k:] += spec.bias

    spike = np.zeros(n, dtype=bool)
    if spec.spike_p > 0:
        spike |= rng.random(n) < spec.spike_p
    for _ in range(spec.bursts):
        s = int(rng.integers(10, max(11, n - 30)))
        length = int(rng.integers(spec.burst_len[0], spec.burst_len[1]))
        spike[s:s + length] = True
    if spike.any():
        amp = rng.uniform(spec.spike_amp[0], spec.spike_amp[1], n)
        amp *= rng.choice([-1.0, 1.0], n)
        x[spike] += amp[spike]

    unreliable = np.zeros(n, dtype=bool)
    for _ in range(spec.dropouts):
        s = int(rng.integers(20, max(21, n - 30)))
        length = int(rng.integers(5, 25))
        x[s:s + length] = x[s - 1]
        unreliable[s:s + length] = True

    if spec.quant > 0:
        x = np.round(x / spec.quant) * spec.quant

    true_alarm = alarm_state(clean, ALARM_THRESHOLD, ALARM_HYST, ALARM_HOLD)
    return SimResult(clean=clean, raw=x, spike_mask=spike,
                     unreliable=unreliable, true_alarm=true_alarm, t=t,
                     meta={"spec": spec})


def simulate(n: int, seed: int, spec: NoiseSpec, clean_seed: int = None,
             **kw) -> SimResult:
    t, clean = make_clean(n, clean_seed if clean_seed is not None else seed, **kw)
    res = apply_noise(clean, spec, seed + 977)
    res.meta["n"] = n
    res.meta["seed"] = seed
    return res


def alarm_state(x: np.ndarray, thr: float = ALARM_THRESHOLD,
                hyst: float = ALARM_HYST, hold: int = ALARM_HOLD) -> np.ndarray:
    """Schmitt trigger + debounce; returns boolean alarm state per sample."""
    state = False
    counter = 0
    out = np.zeros(len(x), dtype=bool)
    for i, v in enumerate(x):
        cand = (v > thr + hyst) if not state else (v > thr - hyst)
        if cand == state:
            counter = 0
        else:
            counter += 1
            if counter >= hold:
                state = cand
                counter = 0
        out[i] = state
    return out


# ------------------------------------------------------------------ windows ----
def _sliding(a: np.ndarray, L: int) -> np.ndarray:
    return np.lib.stride_tricks.sliding_window_view(a, L)


def inference_windows(raw: np.ndarray, L: int = WINDOW) -> np.ndarray:
    """Causal windows: row t ends at raw[t]; left edge-padding for warm-up."""
    xp = np.pad(np.asarray(raw, dtype=np.float32), (L - 1, 0), mode="edge")
    return np.ascontiguousarray(_sliding(xp, L))


def build_train_windows(results, L: int = WINDOW, stride: int = 8,
                        strict: bool = True):
    """Windowed dataset with STRICT clean-label selection.

    Rejected windows: any unreliable (stuck sensor) segment, non-finite /
    out-of-range labels, or labels violating the physical slew-rate limit.
    Anomaly labels (impulse spikes) are kept so the CNN-LSTM can learn to
    recognise and handle abnormal samples.
    """
    Xs, Ys, As = [], [], []
    kept, rejected = 0, 0
    for r in results:
        x = np.pad(r.raw.astype(np.float32), (L - 1, 0), mode="edge")
        y = np.pad(r.clean.astype(np.float32), (L - 1, 0), mode="edge")
        a = np.pad(r.spike_mask.astype(np.float32), (L - 1, 0), mode="constant")
        u = np.pad(r.unreliable.astype(bool), (L - 1, 0), mode="constant")
        # j is the absolute time index of the window's last sample; start at
        # 2*(L-1) so that no left-padding enters the training history.
        j = np.arange(2 * (L - 1), len(x) - L + 1, stride)
        if len(j) == 0:
            continue
        Xw = _sliding(x, L)[j]
        Yw = _sliding(y, L)[j]
        Aw = _sliding(a, L)[j]
        Uw = _sliding(u, L)[j]
        ok = ((~Uw.any(axis=1))
              & np.isfinite(Yw).all(axis=1)
              & (Yw.min(axis=1) > 0.05) & (Yw.max(axis=1) < 0.95)
              & (np.abs(np.diff(Yw, axis=1)).max(axis=1) < 0.06))
        rejected += int((~ok).sum())
        kept += int(ok.sum())
        if strict:
            Xw, Yw, Aw = Xw[ok], Yw[ok], Aw[ok]
        Xs.append((Xw - X_MEAN) / X_STD)
        Ys.append((Yw - X_MEAN) / X_STD)
        As.append(Aw)
    return (np.concatenate(Xs, 0).astype(np.float32),
            np.concatenate(Ys, 0).astype(np.float32),
            np.concatenate(As, 0).astype(np.float32),
            {"kept": kept, "rejected": rejected})


def calibration_windows(results, L: int = WINDOW):
    """Stride-1 windows for validation/calibration; label = clean last sample."""
    Xs, Ys, Ts = [], [], []
    for r in results:
        # drop the warm-up rows so row k is aligned with clean[L-1+k]
        Xs.append(inference_windows(r.raw, L)[L - 1:])
        Ys.append(((r.clean[L - 1:] - X_MEAN) / X_STD).astype(np.float32))
        Ts.append(r.clean[L - 1:])
    return (np.concatenate(Xs, 0).astype(np.float32),
            np.concatenate(Ys, 0).astype(np.float32),
            np.concatenate(Ts, 0))
