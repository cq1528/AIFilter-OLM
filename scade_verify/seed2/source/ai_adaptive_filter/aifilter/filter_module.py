"""AI adaptive filter: the complete three-stage module.

stage 1  去噪主干      : causal 1DCNN-LSTM + anomaly head, detect -> repair -> denoise
stage 2  不确定度估计  : deep ensemble -> (estimate, confidence) tuple, sigma = dispersion
stage 3  安全降级      : sigma > safety tolerance -> raw estimate is quarantined
                        (never enters downstream safety calculation) and the last
                        high-confidence output is held.

The public API is streaming (step) with an equivalent batched offline mode
(filter_sequence) used for simulation.  No per-scenario parameter tuning.
"""
from dataclasses import dataclass
from typing import Dict, Optional
import json
import os
import numpy as np
from scipy.ndimage import median_filter

from .config import (WINDOW, X_MEAN, X_STD, MAX_HOLD, Calibration,
                     calibration_path, ANOMALY_PROB, ModelConfig)
from .ensemble import DeepEnsemble, confidence_of
from .model import load_models
from .simulator import inference_windows
from . import config as C


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


@dataclass
class FilterOutput:
    """The module's output: NOT a bare float, but (estimate + confidence) + flags."""
    value: float            # what downstream safety logic receives
    estimate: float         # raw ensemble mean (quarantined when not accepted)
    confidence: float       # 0..1, quantified closeness to the truth
    uncertainty: float      # ensemble dispersion (fraction of FS)
    low_confidence: bool    # sigma > theta_flag
    degraded: bool          # sigma > theta_safe
    accepted: bool          # did the raw estimate enter downstream calculation?
    held_steps: int
    anomaly_prob: float
    escalate: bool          # held longer than MAX_HOLD


class AIAdaptiveFilter:
    def __init__(self, ensemble: DeepEnsemble,
                 calibration: Optional[Calibration] = None,
                 bypass_degradation: bool = False,
                 use_anomaly_repair: bool = True):
        self.ensemble = ensemble
        self.cal = calibration
        self.bypass_degradation = bypass_degradation
        self.use_anomaly_repair = use_anomaly_repair
        self.reset()

    # ------------------------------------------------------------- loading ----
    @classmethod
    def from_artifacts(cls, cfg=None, bypass_degradation: bool = False,
                       use_anomaly_repair: bool = True):
        p = C.model_config_path()
        if cfg is None and os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, list):
                cfg = [ModelConfig(**d) for d in raw]
            else:
                cfg = ModelConfig(**raw)
        models = load_models([C.model_path(i) for i in range(C.N_ENSEMBLE)], cfg)
        ensemble = DeepEnsemble(models, anomaly_prob=ANOMALY_PROB)
        cal = Calibration.from_json(calibration_path())
        return cls(ensemble, cal, bypass_degradation=bypass_degradation,
                   use_anomaly_repair=use_anomaly_repair)

    # ------------------------------------------------------------ internals ----
    def _prepare(self, Xw: np.ndarray):
        """Xw: (N,L) RAW causal windows -> mu, sigma, anomaly info, repair mask."""
        Xn = (Xw - X_MEAN) / X_STD
        vals1, logs1 = self.ensemble.forward(Xn)               # (M,N,L)
        p_spike = _sigmoid(logs1.mean(axis=0))                  # (N,L)
        mask = p_spike > self.ensemble.anomaly_prob

        if self.use_anomaly_repair:
            med = median_filter(Xw, size=(1, 5), mode="nearest")
            mu1 = vals1.mean(axis=0) * X_STD + X_MEAN           # (N,L)
            repair = np.where(mask, 0.5 * med + 0.5 * mu1, Xw)
        else:
            repair = Xw                                        # ablation only
        vals2, _ = self.ensemble.forward((repair - X_MEAN) / X_STD)
        mu, sigma = DeepEnsemble.aggregate(vals2)
        return mu, sigma, p_spike[:, -1], mask[:, -1], mask.mean(axis=1)

    def _flags(self, sigma):
        if self.cal is None:
            n = len(sigma)
            return (np.ones(n), np.zeros(n, bool), np.zeros(n, bool))
        conf = confidence_of(sigma, self.cal)
        low = sigma > self.cal.theta_flag
        unsafe = sigma > self.cal.theta_safe
        if self.bypass_degradation:
            unsafe = np.zeros_like(unsafe)
        return conf, low, unsafe

    # -------------------------------------------------------- batched mode ----
    def filter_sequence(self, raw) -> Dict[str, np.ndarray]:
        raw = np.asarray(raw, dtype=np.float64)
        Xw = inference_windows(raw, WINDOW)
        mu, sigma, p_last, mask_last, repair_rate = self._prepare(Xw)
        conf, low, unsafe = self._flags(sigma)

        n = len(mu)
        value = np.empty(n)
        held = np.zeros(n, dtype=int)
        accepted = np.ones(n, dtype=bool)
        last_high = float(mu[0])
        for i in range(n):
            if unsafe[i]:
                value[i] = last_high            # degradation: hold last trusted
                held[i] = held[i - 1] + 1 if i > 0 else 1
                accepted[i] = False            # raw estimate quarantined
            else:
                value[i] = mu[i]
                # only genuinely high-confidence outputs become the fallback
                if not low[i]:
                    last_high = float(mu[i])
                held[i] = 0
        return {
            "value": value,
            "estimate": mu,
            "confidence": conf,
            "uncertainty": sigma,
            "low_confidence": low,
            "degraded": unsafe,
            "accepted": accepted,
            "held_steps": held,
            "escalate": held > MAX_HOLD,
            "anomaly_prob": p_last,
            "anomaly_mask": mask_last,
            "repair_rate": repair_rate,
            "raw": raw,
        }

    # ---------------------------------------------------------- streaming ----
    def reset(self):
        self._hist = []
        self.last_high = None
        self.held = 0

    def step(self, x_new: float) -> FilterOutput:
        self._hist.append(float(x_new))
        L = WINDOW
        if len(self._hist) >= L:
            win = np.asarray(self._hist[-L:], dtype=np.float32)
        else:
            pad = [self._hist[0]] * (L - len(self._hist))
            win = np.asarray(pad + self._hist, dtype=np.float32)
        Xw = win.reshape(1, L)
        mu, sigma, p_last, mask_last, _ = self._prepare(Xw)
        conf, low, unsafe = self._flags(sigma)
        m, s, c = float(mu[0]), float(sigma[0]), float(conf[0])

        degraded = bool(unsafe[0])
        if degraded:
            if self.last_high is None:
                self.last_high = m
            self.held += 1
            value = self.last_high
            accepted = False
        else:
            value = m
            if not low[0]:
                self.last_high = m
            self.held = 0
            accepted = True
        return FilterOutput(
            value=value, estimate=m, confidence=c, uncertainty=s,
            low_confidence=bool(low[0]), degraded=degraded, accepted=accepted,
            held_steps=self.held, anomaly_prob=float(p_last[0]),
            escalate=self.held > MAX_HOLD)

    def downstream_safety_calc(self, out: FilterOutput):
        """Explicit downstream gate: a quarantined estimate never participates.

        Returns the value fed to the safety calculation plus a provenance tag.
        """
        if out.accepted:
            return out.value, "ensemble_mean"
        return out.value, "held_last_high_confidence"
