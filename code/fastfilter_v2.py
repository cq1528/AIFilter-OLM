"""Python reference for the SCADE v2 model (ensemble + repair + closed-form
8-feature shrinkage layer + sigma-select fallback gate).

Mirrors, sample by sample,  code/gen_scade_model_v2.py:

  mu, sigma, p_anom, repair  <- FastStreamingFilter (ensemble passes 1/2)
  w    = clip(phi . theta, 0, 1)   with nu = 32-tap causal mean |Delta x|
  mu_t  = w * raw + (1 - w) * mu
  value = mu  if sigma > theta_safe   else mu_t      (fallback gate)
  held  = consecutive degraded samples; escalate = held > 40
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import uncertainty_v2 as U2  # noqa: E402
from fastfilter import FastStreamingFilter  # noqa: E402


class FastStreamingFilterV2(FastStreamingFilter):
    def __init__(self, members, theta_shrink, **kw):
        super().__init__(members, **kw)
        self.shrink = {"theta": np.asarray(theta_shrink, dtype=np.float64), "lam": 1e-3}

    def filter_sequence_v2(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        base = self.filter_sequence(raw)
        mu = base["estimate"].astype(np.float64)
        sig = base["uncertainty"].astype(np.float64)
        pa = base["anomaly_prob"].astype(np.float64)
        rp = base["repair_applied"].astype(np.float64)
        w, nu, mt = U2.apply_shrinkage(raw, mu, sig, pa, rp, self.shrink)
        g = U2.gate_select(sig, mt, mu, self.theta_safe, self.theta_flag, max_hold=40)
        return {"value": g["value"], "estimate": mt, "ensemble": mu, "weight": w,
                "confidence": base["confidence"], "uncertainty": sig,
                "low_confidence": g["low_confidence"], "degraded": g["degraded"],
                "accepted": g["accepted"], "held_steps": g["held_steps"],
                "escalate": g["escalate"], "anomaly_prob": pa,
                "repair_applied": base["repair_applied"]}
