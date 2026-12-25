"""Convenience wrapper: full v2 AIFilter pipeline for the NPP simulator."""
from __future__ import annotations

import json
import os
import pickle

import numpy as np

import uncertainty_v2 as U2
from fastfilter import FastStreamingFilter, load_members

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class V2Filter:
    def __init__(self, seed):
        self.seed = seed
        self.members = load_members(os.path.join(ROOT, "module", f"models_npp_seed{seed}"), 5)
        self.base = FastStreamingFilter(self.members, use_degradation=False)
        adir = os.path.join(ROOT, "module", f"artifacts_npp_seed{seed}")
        self.art = json.load(open(os.path.join(adir, "calibration_v2.json"), encoding="utf-8"))
        self.models = pickle.load(open(os.path.join(adir, "uncertainty_v2.pkl"), "rb"))

    def run(self, raw, base_out=None):
        raw = np.asarray(raw, dtype=np.float64)
        if base_out is None:
            base_out = self.base.filter_sequence(raw)
        est = base_out["estimate"].astype(np.float64)
        sig = base_out["uncertainty"].astype(np.float64)
        pa = base_out["anomaly_prob"].astype(np.float64)
        rep = base_out["repair_applied"].astype(np.float64)
        w, nu, mt = U2.apply_shrinkage(raw, est, sig, pa, rep, self.art["shrinkage"])
        X = U2.build_features(raw, mt, sig, pa, rep, nu=nu, w=w, est_net=est)
        r_lr, r_hgb, eh = U2.score_stack(self.models, X)
        g = U2.gate_select(r_hgb, mt, est, self.art["theta_safe_v2"], self.art["theta_flag_v2"])
        out = {"raw": raw, "estimate": est, "uncertainty": sig,
               "anomaly_prob": pa, "repair_applied": rep,
               "w": w, "mt": mt, "risk": r_hgb, "risk_lr": r_lr, "e_hat": eh}
        out.update({k: v for k, v in g.items() if k != "value"})
        out["value"] = g["value"]
        return out
