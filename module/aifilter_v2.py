"""Uncertainty-aware AI adaptive filter, v2 (upgraded module).

Combines
  * the causal streaming 5-member CNN-LSTM deep ensemble (fastfilter.py,
    numerically identical to the delivered SCADE 2020 streaming semantics);
  * the v2 uncertainty stack (uncertainty_v2.py): calibrated risk
    P(|e|>2%FS), expected |e|, split-conformal intervals, and a
    risk-controlled safety gate (isolate -> hold last trusted -> escalate).

Usage:
    from aifilter_v2 import UncertaintyAwareAIFilter
    f = UncertaintyAwareAIFilter.from_domain("module", seed=0)   # PUR-1 domain
    f = UncertaintyAwareAIFilter.source_domain()                 # delivered model
    out = f.filter_sequence(raw)        # raw: 1-D array of sensor samples (FS)
    # out keys: value, estimate, uncertainty, risk, expected_error,
    #           ci_lo, ci_hi, degraded, accepted, low_confidence,
    #           held_steps, escalate, anomaly_prob, repair_applied

The source-domain filter uses the original delivery calibration (fixed
confidence map a*sigma+b and theta thresholds); it has no v2 risk model.
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np

try:
    from .fastfilter import FastStreamingFilter, load_members
    from . import uncertainty_v2 as U2
except Exception:  # standalone import
    from fastfilter import FastStreamingFilter, load_members
    import uncertainty_v2 as U2

WARMUP = 64
TAU = 0.02


class UncertaintyAwareAIFilter:
    def __init__(self, members, cal_art, stack=None, use_v2=None):
        self.base = FastStreamingFilter(members, use_degradation=False)
        self.art = dict(cal_art)
        self.stack = stack
        self.use_v2 = (stack is not None) if use_v2 is None else bool(use_v2)

    # ------------------------------------------------------------ factories
    @classmethod
    def from_domain(cls, module_dir, seed=0):
        members = load_members(os.path.join(module_dir, f"models_pur1_seed{seed}"), 5)
        adir = os.path.join(module_dir, f"artifacts_pur1_seed{seed}")
        with open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8") as f:
            art = json.load(f)
        with open(os.path.join(adir, "uncertainty_v2.pkl"), "rb") as f:
            stack = pickle.load(f)
        return cls(members, art, stack, use_v2=True)

    @classmethod
    def source_domain(cls, module_dir=None):
        module_dir = module_dir or os.path.dirname(os.path.abspath(__file__))
        sd = os.path.join(module_dir, "source_domain")
        members = load_members(os.path.join(sd, "models"), 5)
        with open(os.path.join(sd, "calibration.json"), encoding="utf-8") as f:
            art = json.load(f)
        return cls(members, art, stack=None, use_v2=False)

    # ------------------------------------------------------------- inference
    def _source_decision(self, out):
        sig = out["uncertainty"]; mu = out["estimate"]
        g = U2.gate(sig, mu, self.art["theta_safe"], self.art["theta_flag"])
        out = dict(out)
        out.update({"value": g["value"], "degraded": g["degraded"],
                    "accepted": g["accepted"], "low_confidence": g["low_confidence"],
                    "held_steps": g["held_steps"], "escalate": g["escalate"]})
        conf = np.exp(-(self.art["a"] * sig + self.art["b"]) / max(self.art["tol"], 1e-9))
        out["confidence"] = np.clip(conf, 1e-4, 1.0)
        return out

    def filter_sequence(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        out = self.base.filter_sequence(raw)
        if not self.use_v2:
            return self._source_decision(out)
        mu_net = out["estimate"]
        w, nu, mt = U2.apply_shrinkage(raw, mu_net, out["uncertainty"], out["anomaly_prob"],
                                       out["repair_applied"], self.art["shrinkage"])
        X = U2.build_features(raw, mt, out["uncertainty"], out["anomaly_prob"],
                              out["repair_applied"], nu=nu, w=w, est_net=mu_net)
        r_lr, r_hgb, e_hat = U2.score_stack(self.stack, X)
        g = U2.gate(r_hgb, mt, self.art["theta_safe_v2"], self.art["theta_flag_v2"])
        q = self.art["conformal_q_norm"]["0.05"]
        c0 = self.art["conformal_c0"]
        half = q * (out["uncertainty"] + c0)
        out.update({
            "estimate_net": mu_net,
            "estimate": mt,
            "shrink_weight": w,
            "noise_proxy": nu,
            "risk": r_hgb, "risk_lr": r_lr, "expected_error": e_hat,
            "ci90_lo": mt - self.art["conformal_q_norm"]["0.1"] * (out["uncertainty"] + c0),
            "ci90_hi": mt + self.art["conformal_q_norm"]["0.1"] * (out["uncertainty"] + c0),
            "ci95_lo": mt - half, "ci95_hi": mt + half,
            "value": g["value"], "degraded": g["degraded"], "accepted": g["accepted"],
            "low_confidence": g["low_confidence"], "held_steps": g["held_steps"],
            "escalate": g["escalate"],
            "confidence": 1.0 - r_hgb,
        })
        return out


if __name__ == "__main__":
    # smoke test on one PUR-1 test block
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(os.path.dirname(here), "code"))
    import pur1
    import noise as NZ
    runs = pur1.load_runs()
    split = pur1.make_splits(runs, 0)
    rid = split["test"][0]
    ref = runs[rid]["channels"]["nfd-1-cr"]
    raw, _ = NZ.observe(ref, "C2_white_0.03", rid, "nfd-1-cr", 0, base_seed=1234)
    f = UncertaintyAwareAIFilter.from_domain(here, seed=0)
    out = f.filter_sequence(raw[:800])
    print("v2 ok; rmse(est)=%.4f rmse(value)=%.4f accepted=%.3f degraded=%.3f test_risk=%.3f"
          % (np.sqrt(np.mean((out["estimate"] - ref[:800]) ** 2)),
             np.sqrt(np.mean((out["value"] - ref[:800]) ** 2)),
             out["accepted"].mean(), out["degraded"].mean(),
             float(np.mean(np.abs(out["estimate"][64:] - ref[64:800]) > TAU))))
    fs = UncertaintyAwareAIFilter.source_domain(here)
    o2 = fs.filter_sequence(ref[:800])
    print("source-domain ok; value range", float(o2["value"].min()), float(o2["value"].max()))
