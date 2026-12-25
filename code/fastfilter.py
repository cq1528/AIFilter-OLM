"""Batched (members-stacked) causal streaming implementation of the AIFilter
deep ensemble.

Mathematically identical to ``tools/aifilter_ref.py::StreamingFilter`` (the
NumPy semantic mirror of the SCADE 2020 model), but the five ensemble members
of each pass are evaluated with stacked-array BLAS calls so that per-sample
Python overhead is reduced (~3-4x faster).  All arithmetic is float64 and uses
the same weight layout as the SCADE generator.

Usage:
    from fastfilter import FastStreamingFilter, load_members
    members = load_members(models_dir)       # list of 5 OrderedDict[str, ndarray]
    f = FastStreamingFilter(members)
    out = f.filter_sequence(raw)             # dict of arrays
"""
from __future__ import annotations

import collections
import os
import pickle
import zipfile
import io

import numpy as np

CV, CH, K1, K2, LH = 24, 24, 7, 5, 32
EPS = 1e-5
X_MEAN, X_STD = 0.45, 0.25
ANOMALY_PROB = 0.20
MAX_HOLD = 40


# ----------------------------------------------------------------- weights ---
class _StorageRef:
    def __init__(self, key, numel):
        self.key = key
        self.numel = numel


class _TensorRef:
    def __init__(self, storage, offset, size, stride):
        self.storage = storage
        self.offset = offset
        self.size = tuple(int(v) for v in size)
        self.stride = tuple(int(v) for v in stride)


def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False,
                       backward_hooks=None, metadata=None):
    return _TensorRef(storage, offset, size, stride)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch":
            if name.endswith("Storage"):
                return name
            raise ValueError("unexpected torch class: %s" % name)
        if module == "_codecs" and name == "encode":
            return lambda x, *a: x
        return super().find_class(module, name)

    def persistent_load(self, pid):
        _typ, _cls, key, _loc, numel = pid
        return _StorageRef(key, numel)


def load_pt_weights(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        pkl = [n for n in names if n.endswith("/data.pkl")
               or n.endswith("data.pkl")][0]
        prefix = pkl[:-len("data.pkl")]
        obj = _Unpickler(io.BytesIO(z.read(pkl))).load()
        out = collections.OrderedDict()
        raw_cache = {}
        for name, val in obj.items():
            if not isinstance(val, _TensorRef):
                continue
            key = val.storage.key
            if key not in raw_cache:
                raw_cache[key] = np.frombuffer(
                    z.read(prefix + "data/" + key), dtype="<f4"
                ).astype(np.float64)
            buf = raw_cache[key]
            count = int(np.prod(val.size)) if val.size else 1
            out[name] = buf[val.offset:val.offset + count].reshape(val.size).copy()
        return out


def load_members(models_dir, n=5):
    return [load_pt_weights(os.path.join(models_dir, "denoiser_%d.pt" % i))
            for i in range(n)]


def pack_members(members):
    """Stack per-member weight matrices into (M, ...) arrays."""
    def st(name):
        return np.stack([np.asarray(m[name], dtype=np.float64) for m in members])
    w1 = np.stack([m["conv1.weight"].reshape(CV, K1) for m in members])
    w2p = np.stack([np.transpose(m["conv2.weight"], (0, 2, 1)).reshape(CV, K2 * CH)
                    for m in members])
    wih = st("lstm.weight_ih_l0")
    whh = st("lstm.weight_hh_l0")
    return dict(
        M=len(members),
        w1=w1, b1=st("conv1.bias"),
        w2p=w2p, b2=st("conv2.bias"),
        lw=st("ln.weight"), lb=st("ln.bias"),
        wcat=np.concatenate([wih, whh], axis=2),                      # (M,128,56)
        bcat=st("lstm.bias_ih_l0") + st("lstm.bias_hh_l0"),
        wv1=st("value_head.0.weight"), bv1=st("value_head.0.bias"),
        wv2=st("value_head.2.weight").reshape(-1, 32),
        bv2=st("value_head.2.bias").reshape(-1),
        wan=st("anomaly_head.weight").reshape(-1, 32),
        ban=st("anomaly_head.bias").reshape(-1),
    )


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class _Pass:
    """One streaming pass (5 stacked members) with causal conv/LSTM state."""
    __slots__ = ("m", "xbuf", "cbuf", "h", "c")

    def __init__(self, p):
        self.m = p
        M = p["M"]
        self.xbuf = np.zeros(K1)
        self.cbuf = np.zeros((M, K2 * CH))
        self.h = np.zeros((M, LH))
        self.c = np.zeros((M, LH))

    def step(self, xn):
        p = self.m
        xb = np.concatenate((self.xbuf[1:], (xn,)))
        self.xbuf = xb
        conv1 = p["w1"] @ xb + p["b1"]                       # (M,24)
        np.maximum(conv1, 0.0, out=conv1)
        cb = np.concatenate((self.cbuf[:, CH:], conv1), axis=1)  # (M,120)
        self.cbuf = cb
        conv2 = np.einsum("mcj,mj->mc", p["w2p"], cb) + p["b2"]
        np.maximum(conv2, 0.0, out=conv2)
        mean = conv2.mean(axis=1, keepdims=True)
        var = ((conv2 - mean) ** 2).mean(axis=1, keepdims=True)
        z = (conv2 - mean) / np.sqrt(var + EPS) * p["lw"] + p["lb"]
        inp = np.concatenate((z, self.h), axis=1)            # (M,56)
        gates = np.einsum("mgh,mh->mg", p["wcat"], inp) + p["bcat"]
        i = _sigmoid(gates[:, 0:LH])
        f = _sigmoid(gates[:, LH:2 * LH])
        g = np.tanh(gates[:, 2 * LH:3 * LH])
        o = _sigmoid(gates[:, 3 * LH:4 * LH])
        self.c = f * self.c + i * g
        self.h = o * np.tanh(self.c)
        a = p["wv1"] @ self.h[..., None]  # (M,32,1)
        a = np.maximum(a[..., 0] + p["bv1"], 0.0)
        value = np.einsum("mg,mg->m", p["wv2"], a) + p["bv2"]
        logit = np.einsum("mg,mg->m", p["wan"], self.h) + p["ban"]
        return value, logit


class FastStreamingFilter:
    def __init__(self, members, anomaly_prob=ANOMALY_PROB, x_mean=X_MEAN,
                 x_std=X_STD, theta_flag=0.007254121266305447,
                 theta_safe=0.00875995066016912, cal_a=2.4047708610127057,
                 cal_b=0.007437193175006403, tol=0.02,
                 use_repair=True, use_degradation=True):
        self.p = pack_members(members)
        self.anomaly_prob = anomaly_prob
        self.x_mean, self.x_std = x_mean, x_std
        self.theta_flag, self.theta_safe = float(theta_flag), float(theta_safe)
        self.cal_a, self.cal_b, self.tol = float(cal_a), float(cal_b), float(tol)
        self.use_repair = bool(use_repair)
        self.use_degradation = bool(use_degradation)

    def filter_sequence(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        n = len(raw)
        p = self.p
        M = p["M"]
        p1 = _Pass(p)
        p2 = _Pass(p)
        value = np.empty(n); est = np.empty(n); sigma = np.empty(n)
        p_anom = np.empty(n); conf = np.empty(n)
        low = np.zeros(n, dtype=bool); deg = np.zeros(n, dtype=bool)
        acc = np.ones(n, dtype=bool); held = np.zeros(n, dtype=np.int32)
        escalate = np.zeros(n, dtype=bool); repair_flag = np.zeros(n, dtype=bool)
        rawbuf = np.zeros(5)
        started = False
        last_high = None
        held_n = 0
        xn_all = (raw - self.x_mean) / self.x_std
        for t in range(n):
            x = raw[t]
            if not started:
                rawbuf[:] = x
                started = True
            else:
                rawbuf[:-1] = rawbuf[1:]
                rawbuf[-1] = x
            v1, lg1 = p1.step(xn_all[t])
            prob = float(_sigmoid(lg1.mean()))
            mu1 = float(v1.mean() * self.x_std + self.x_mean)
            med = float(np.median(rawbuf))
            repair = 0.5 * med + 0.5 * mu1 if (self.use_repair and prob > self.anomaly_prob) else x
            v2, _ = p2.step((repair - self.x_mean) / self.x_std)
            mu = float(v2.mean() * self.x_std + self.x_mean)
            sig = float(v2.std(ddof=1) * self.x_std) if M > 1 else 0.0
            est[t] = mu; sigma[t] = sig; p_anom[t] = prob
            repair_flag[t] = prob > self.anomaly_prob
            if self.use_degradation and sig > self.theta_safe:
                if last_high is None:
                    last_high = mu
                held_n += 1
                value[t] = last_high
                deg[t] = True; acc[t] = False
            else:
                value[t] = mu
                if not (sig > self.theta_flag):
                    last_high = mu
                held_n = 0
            held[t] = held_n
            escalate[t] = held_n > MAX_HOLD
            conf[t] = float(np.clip(np.exp(-(self.cal_a * sig + self.cal_b) / self.tol), 1e-4, 1.0))
            low[t] = sig > self.theta_flag
        return {"value": value, "estimate": est, "uncertainty": sigma,
                "confidence": conf, "low_confidence": low, "degraded": deg,
                "accepted": acc, "held_steps": held, "escalate": escalate,
                "anomaly_prob": p_anom, "repair_applied": repair_flag,
                "raw": raw}
