# -*- coding: utf-8 -*-
"""Consistency check: PyTorch CNN-LSTM forward vs NumPy fastfilter streaming pipeline.

Compares the original training framework (PyTorch, float32) with the NumPy
float64 reference used for the SCADE verification on one PUR-1 test block.
Writes results/tables_v6/v6_torch_numpy_consistency.json.
"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from aifilter.model import CNNLSTMDenoiser
from aifilter.config import ModelConfig
from fastfilter import FastStreamingFilter, load_members

ROOT = os.path.dirname(HERE)
X_MEAN, X_STD = 0.45, 0.25

def torch_forward(models, raw, thr=0.20):
    raw = np.asarray(raw, np.float64); n = len(raw)
    xn = ((raw - X_MEAN) / X_STD).astype(np.float32)
    x = torch.from_numpy(xn).view(1, 1, -1)
    v1, lg1 = [], []
    with torch.no_grad():
        for m in models:
            v, lg = m(x); v1.append(v); lg1.append(lg)
    v1 = torch.stack(v1, 0); lg1 = torch.stack(lg1, 0)
    p1 = torch.sigmoid(lg1.mean(0))[0].numpy().astype(np.float64)
    mu1 = v1.mean(0)[0].numpy().astype(np.float64) * X_STD + X_MEAN
    rep = raw.copy()
    # causal 5-point median on raw (left padded with edge value as fastfilter)
    rb = np.zeros(5); started = False
    med = np.empty(n)
    for t in range(n):
        xx = raw[t]
        if not started:
            rb[:] = xx; started = True
        else:
            rb[:-1] = rb[1:]; rb[-1] = xx
        med[t] = np.median(rb)
    hi = p1 > thr
    rep[hi] = 0.5 * med[hi] + 0.5 * mu1[hi]
    x2 = torch.from_numpy(((rep - X_MEAN) / X_STD).astype(np.float32)).view(1, 1, -1)
    v2 = []
    with torch.no_grad():
        for m in models:
            v, _ = m(x2); v2.append(v)
    v2 = torch.stack(v2, 0)
    mu = v2.mean(0)[0].numpy().astype(np.float64) * X_STD + X_MEAN
    sig = v2.std(0, unbiased=True)[0].numpy().astype(np.float64) * X_STD
    return mu, sig, p1

def main():
    d = np.load(os.path.join(ROOT, "results", "cache", "test_s0_r0_nfd-1-cps_C4_colored_spike.npz"))
    raw = d["raw"].astype(np.float64)[:1200]
    cfg = ModelConfig()
    models = []
    for i in range(5):
        m = CNNLSTMDenoiser(cfg)
        sd = torch.load(os.path.join(ROOT, "module", "models_pur1_seed0", "denoiser_%d.pt" % i),
                        map_location="cpu", weights_only=True)
        m.load_state_dict(sd); m.eval(); models.append(m)
    mu_t, sig_t, p_t = torch_forward(models, raw)
    ff = FastStreamingFilter(load_members(os.path.join(ROOT, "module", "models_pur1_seed0"), 5),
                             use_repair=True, use_degradation=False)
    out = ff.filter_sequence(raw)
    res = {"n": len(raw),
           "max_abs_estimate": float(np.max(np.abs(mu_t - out["estimate"]))),
           "max_abs_sigma": float(np.max(np.abs(sig_t - out["uncertainty"]))),
           "max_abs_anomaly_prob": float(np.max(np.abs(p_t - out["anomaly_prob"]))),
           "rmse_estimate": float(np.sqrt(np.mean((mu_t - out["estimate"]) ** 2)))}
    os.makedirs(os.path.join(ROOT, "results", "tables_v6"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "results", "tables_v6", "v6_torch_numpy_consistency.json"), "w"), indent=2)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
