"""NumPy reference models for verification of the SCADE implementation.

Two inference semantics are implemented from the SAME trained weights:
  * WindowFilter     - exact mirror of the original Python module: re-run the
                       64-sample window at every step (CNN-LSTM + anomaly repair
                       + deep ensemble + safety degradation).
  * StreamingFilter  - compact causal/streaming formulation used by SCADE:
                       causal conv buffers + LSTM state per member, causal
                       median repair, second-pass streaming ensemble, then the
                       identical degradation/hold logic.

Run:  python tools/aifilter_ref.py compare
"""
from __future__ import annotations
import json
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "source", "ai_adaptive_filter")
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scade_weight_io import load_members  # noqa: E402
from aifilter import config as C  # noqa: E402
from aifilter.simulator import NoiseSpec, simulate, alarm_state  # noqa: E402

ART = os.path.join(ROOT, "source", "ai_adaptive_filter", "artifacts")
MODELS = os.path.join(ART, "models")

CV, CH, K1, K2, LH = 24, 24, 7, 5, 32
OUTC = 4 * LH
EPS = 1e-5


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def confidence_of(sigma):
    with open(os.path.join(ART, "calibration.json"), encoding="utf-8") as f:
        cal = json.load(f)
    e = cal["a"] * np.asarray(sigma) + cal["b"]
    return np.clip(np.exp(-e / max(cal["tol"], 1e-9)), 1e-4, 1.0), cal


def _cal():
    with open(os.path.join(ART, "calibration.json"), encoding="utf-8") as f:
        return json.load(f)


def _member_mats(sd):
    """Pre-pack a member's state dict into convenient matrices."""
    w1 = sd["conv1.weight"].reshape(CV, K1)           # (24,7)
    b1 = sd["conv1.bias"]
    w2 = sd["conv2.weight"]                            # (24,24,5)
    w2p = np.transpose(w2, (0, 2, 1)).reshape(CV, K2 * CH)  # (24,5*24)
    b2 = sd["conv2.bias"]
    lw, lb = sd["ln.weight"], sd["ln.bias"]
    wih, whh = sd["lstm.weight_ih_l0"], sd["lstm.weight_hh_l0"]
    bcat = sd["lstm.bias_ih_l0"] + sd["lstm.bias_hh_l0"]
    wcat = np.concatenate([wih, whh], axis=1)          # (128,56)
    wv1, bv1 = sd["value_head.0.weight"], sd["value_head.0.bias"]
    wv2, bv2 = sd["value_head.2.weight"].reshape(-1), sd["value_head.2.bias"].reshape(-1)
    wan, ban = sd["anomaly_head.weight"].reshape(-1), sd["anomaly_head.bias"].reshape(-1)
    return dict(w1=w1, b1=b1, w2p=w2p, b2=b2, lw=lw, lb=lb, wcat=wcat, bcat=bcat,
                wv1=wv1, bv1=bv1, wv2=wv2, bv2=bv2, wan=wan, ban=ban)


def _layer_norm(u, lw, lb):
    mean = u.mean(axis=-1, keepdims=True)
    var = ((u - mean) ** 2).mean(axis=-1, keepdims=True)
    return (u - mean) / np.sqrt(var + EPS) * lw + lb


def _lstm_sequence(z, m):
    """z: (N,L,24) -> h: (N,L,32), c final."""
    N, L, _ = z.shape
    h = np.zeros((N, LH), dtype=np.float64)
    c = np.zeros((N, LH), dtype=np.float64)
    hs = np.empty((N, L, LH), dtype=np.float64)
    for t in range(L):
        gates = z[:, t, :] @ m["wcat"][:, :CH].T + h @ m["wcat"][:, CH:].T + m["bcat"]
        i = sigmoid(gates[:, 0:LH])
        f = sigmoid(gates[:, LH:2 * LH])
        g = np.tanh(gates[:, 2 * LH:3 * LH])
        o = sigmoid(gates[:, 3 * LH:4 * LH])
        c = f * c + i * g
        h = o * np.tanh(c)
        hs[:, t, :] = h
    return hs


def forward_batch(sd, Xw_norm, want_logit=True):
    """Exact 64-window batch forward.  Xw_norm (N,64) -> value, logit (N,64)."""
    m = _member_mats(sd)
    x = np.asarray(Xw_norm, dtype=np.float64)
    N, L = x.shape
    xp = np.concatenate([np.zeros((N, K1 - 1)), x], axis=1)
    # conv1
    conv1 = np.empty((N, CV, L), dtype=np.float64)
    for k in range(K1):
        conv1 += m["w1"][None, :, k, None] * xp[:, None, k:k + L]
    conv1 += m["b1"][None, :, None]
    np.maximum(conv1, 0.0, out=conv1)
    # conv2 with causal left zero padding
    p2 = np.concatenate([np.zeros((N, CH, K2 - 1)), conv1], axis=2)
    conv2 = np.empty((N, CV, L), dtype=np.float64)
    for k in range(K2):
        conv2 += np.einsum("cj,njt->nct", m["w2p"][:, k * CH:(k + 1) * CH],
                           p2[:, :, k:k + L])
    conv2 += m["b2"][None, :, None]
    np.maximum(conv2, 0.0, out=conv2)
    # layernorm over channels (axis 1)
    mean = conv2.mean(axis=1, keepdims=True)
    var = ((conv2 - mean) ** 2).mean(axis=1, keepdims=True)
    z = (conv2 - mean) / np.sqrt(var + EPS) * m["lw"][None, :, None] + m["lb"][None, :, None]
    hs = _lstm_sequence(np.transpose(z, (0, 2, 1)), m)     # (N,L,32)
    a = np.maximum(hs @ m["wv1"].T + m["bv1"], 0.0)
    value = a @ m["wv2"] + m["bv2"][0]
    logit = hs @ m["wan"] + m["ban"][0] if want_logit else np.zeros_like(value)
    return value, logit


def forward_ensemble(members, Xw_raw, want_logit=True):
    Xn = (np.asarray(Xw_raw, dtype=np.float64) - C.X_MEAN) / C.X_STD
    vals, logs = [], []
    bs = 128
    for m in members:
        v = np.empty_like(Xn)
        l = np.empty_like(Xn)
        for s in range(0, len(Xn), bs):
            vv, ll = forward_batch(m, Xn[s:s + bs], want_logit)
            v[s:s + bs] = vv
            l[s:s + bs] = ll
        vals.append(v)
        logs.append(l)
    return np.stack(vals, 0), np.stack(logs, 0)


def _median5_nearest(Xw):
    p = np.pad(Xw, ((0, 0), (2, 2)), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(p, 5, axis=1), axis=-1)


def _aggregate(vals_norm):
    last = vals_norm[:, :, -1]
    mu = last.mean(axis=0) * C.X_STD + C.X_MEAN
    sigma = last.std(axis=0, ddof=1) * C.X_STD
    return mu, sigma


class WindowFilter:
    """Exact numpy mirror of original AIAdaptiveFilter.filter_sequence."""
    def __init__(self, members, anomaly_prob=C.ANOMALY_PROB):
        self.members = members
        self.anomaly_prob = anomaly_prob
        self.cal = _cal()

    def filter_sequence(self, raw):
        raw = np.asarray(raw, dtype=np.float64)
        L = C.WINDOW
        xp = np.pad(raw, (L - 1, 0), mode="edge")
        Xw = np.lib.stride_tricks.sliding_window_view(xp, L)
        vals1, logs1 = forward_ensemble(self.members, Xw, True)
        p = sigmoid(logs1.mean(axis=0))
        mask = p > self.anomaly_prob
        med = _median5_nearest(Xw)
        mu1 = vals1.mean(axis=0) * C.X_STD + C.X_MEAN
        repair = np.where(mask, 0.5 * med + 0.5 * mu1, Xw)
        vals2, _ = forward_ensemble(self.members, repair, False)
        mu, sigma = _aggregate(vals2)
        conf, cal = confidence_of(sigma)
        low = sigma > cal["theta_flag"]
        unsafe = sigma > cal["theta_safe"]
        n = len(mu)
        value = np.empty(n)
        held = np.zeros(n, dtype=int)
        accepted = np.ones(n, dtype=bool)
        last_high = float(mu[0])
        for i in range(n):
            if unsafe[i]:
                value[i] = last_high
                held[i] = held[i - 1] + 1 if i > 0 else 1
                accepted[i] = False
            else:
                value[i] = mu[i]
                if not low[i]:
                    last_high = float(mu[i])
                held[i] = 0
        return {"value": value, "estimate": mu, "confidence": conf,
                "uncertainty": sigma, "low_confidence": low, "degraded": unsafe,
                "accepted": accepted, "held_steps": held,
                "escalate": held > C.MAX_HOLD, "anomaly_prob": p[:, -1],
                "anomaly_mask": mask[:, -1], "raw": raw}


class StreamingMember:
    def __init__(self, sd):
        self.m = _member_mats(sd)
        self.xbuf = np.zeros(K1)
        self.cbuf = np.zeros(K2 * CH)
        self.h = np.zeros(LH)
        self.c = np.zeros(LH)

    def step(self, xn):
        m = self.m
        self.xbuf = np.concatenate([self.xbuf[1:], [xn]])
        conv1 = np.maximum(m["w1"] @ self.xbuf + m["b1"], 0.0)       # (24,)
        self.cbuf = np.concatenate([self.cbuf[CH:], conv1])
        conv2 = np.maximum(m["w2p"] @ self.cbuf + m["b2"], 0.0)      # (24,)
        z = _layer_norm(conv2, m["lw"], m["lb"])
        gates = m["wcat"] @ np.concatenate([z, self.h]) + m["bcat"]
        i = sigmoid(gates[0:LH])
        f = sigmoid(gates[LH:2 * LH])
        g = np.tanh(gates[2 * LH:3 * LH])
        o = sigmoid(gates[3 * LH:4 * LH])
        self.c = f * self.c + i * g
        self.h = o * np.tanh(self.c)
        a = np.maximum(m["wv1"] @ self.h + m["bv1"], 0.0)
        value = float(m["wv2"] @ a + m["bv2"][0])
        logit = float(m["wan"] @ self.h + m["ban"][0])
        return value, logit


class StreamingFilter:
    """Causal streaming formulation intended for SCADE Suite."""
    def __init__(self, members, anomaly_prob=C.ANOMALY_PROB):
        self.members = members
        self.anomaly_prob = anomaly_prob
        self.cal = _cal()
        self.reset()

    def reset(self):
        self.p1 = [StreamingMember(sd) for sd in self.members]
        self.p2 = [StreamingMember(sd) for sd in self.members]
        self.rawbuf = np.zeros(5)
        self.started = False
        self.last_high = None
        self.held = 0

    def step(self, x):
        x = float(x)
        if not self.started:
            self.rawbuf = np.full(5, x)
            self.started = True
        else:
            self.rawbuf = np.concatenate([self.rawbuf[1:], [x]])
        xn = (x - C.X_MEAN) / C.X_STD
        v1 = np.empty(len(self.p1))
        lg = np.empty(len(self.p1))
        for k, mem in enumerate(self.p1):
            v1[k], lg[k] = mem.step(xn)
        p = float(sigmoid(np.mean(lg)))
        mu1 = float(v1.mean() * C.X_STD + C.X_MEAN)
        med = float(np.median(self.rawbuf))
        repair = 0.5 * med + 0.5 * mu1 if p > self.anomaly_prob else x
        xn2 = (repair - C.X_MEAN) / C.X_STD
        v2 = np.empty(len(self.p2))
        for k, mem in enumerate(self.p2):
            v2[k], _ = mem.step(xn2)
        mu = float(v2.mean() * C.X_STD + C.X_MEAN)
        sigma = float(v2.std(ddof=1) * C.X_STD)
        cal = self.cal
        conf = float(np.clip(np.exp(-(cal["a"] * sigma + cal["b"]) / cal["tol"]), 1e-4, 1.0))
        low = sigma > cal["theta_flag"]
        degraded = sigma > cal["theta_safe"]
        if degraded:
            if self.last_high is None:
                self.last_high = mu
            self.held += 1
            value = self.last_high
            accepted = False
        else:
            value = mu
            if not low:
                self.last_high = mu
            self.held = 0
            accepted = True
        return {"value": value, "estimate": mu, "confidence": conf,
                "uncertainty": sigma, "low_confidence": low, "degraded": degraded,
                "accepted": accepted, "held_steps": self.held,
                "escalate": self.held > C.MAX_HOLD, "anomaly_prob": p,
                "repair_applied": p > self.anomaly_prob, "raw": x}

    def filter_sequence(self, raw):
        self.reset()
        outs = [self.step(x) for x in raw]
        return {k: np.asarray([o[k] for o in outs]) for k in
                ["value", "estimate", "confidence", "uncertainty",
                 "low_confidence", "degraded", "accepted", "held_steps",
                 "escalate", "anomaly_prob", "repair_applied"]}


# ------------------------------------------------------------------ scenes ----
SCENARIOS = [
    ("S1 标称工况", NoiseSpec(sigma=0.030, colored=0.010, spike_p=0.010,
                          bursts=2, label="nominal")),
    ("S2 强噪声", NoiseSpec(sigma=0.090, colored=0.040, spike_p=0.020,
                         bursts=3, drift=0.020, hetero=0.6, label="heavy noise")),
    ("S3 密集脉冲/EMI 突发", NoiseSpec(sigma=0.040, spike_p=0.050, bursts=8,
                                 burst_len=(8, 25), label="impulse bursts")),
    ("S4 漂移/卡涩/量化", NoiseSpec(sigma=0.050, drift=0.040, bias=0.060,
                              dropouts=4, quant=0.020, label="drift+stuck")),
    ("S5 工频类干扰", NoiseSpec(sigma=0.030, emi=0.060, spike_p=0.010,
                          label="line interference")),
    ("S6 未见过的复合极端工况", NoiseSpec(sigma=0.130, colored=0.060,
                                  spike_p=0.060, bursts=10, drift=0.050,
                                  emi=0.050, quant=0.030, dropouts=3,
                                  label="OOD stress")),
]


def make_scenes():
    out = []
    for i, (name, spec) in enumerate(SCENARIOS):
        out.append((name, spec, simulate(1800, seed=21000 + i,
                                         clean_seed=31000 + i, spec=spec)))
    return out


def error_metrics(pred, clean, raw, warmup=64):
    p, c, r = np.asarray(pred)[warmup:], np.asarray(clean)[warmup:], np.asarray(raw)[warmup:]
    e = p - c
    mse_p = float(np.mean(e ** 2))
    mse_r = float(np.mean((r - c) ** 2))
    steady = np.abs(np.diff(c, prepend=c[0])) < 0.002
    osc = float(np.mean(np.abs(np.diff(p, prepend=p[0]))[steady]))
    osc_raw = float(np.mean(np.abs(np.diff(r, prepend=r[0]))[steady]))
    return {"rmse": float(np.sqrt(mse_p)), "mae": float(np.mean(np.abs(e))),
            "max_abs_err": float(np.max(np.abs(e))),
            "snr_gain_db": float(10 * np.log10(mse_r / max(mse_p, 1e-12))),
            "oscillation": osc,
            "oscillation_reduction_pct": float(100 * (1 - osc / max(osc_raw, 1e-12)))}


def _intervals(state):
    z = np.r_[False, np.asarray(state, dtype=bool), False].astype(np.int8)
    d = np.diff(z)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def alarm_metrics(pred, res, warmup=64, tol_s=2.0):
    ps = alarm_state(pred, C.ALARM_THRESHOLD, C.ALARM_HYST, C.ALARM_HOLD)[warmup:]
    ts = np.asarray(res.true_alarm)[warmup:]
    pi, ti = _intervals(ps), _intervals(ts)
    tol = int(tol_s * C.FS)
    covered = [False] * len(ti)
    matched = set()
    for j, (a, b) in enumerate(ti):
        for k, (c, d) in enumerate(pi):
            if max(c, a - tol) < min(d, b + tol):
                covered[j] = True
                matched.add(k)
    return {"false_alarms": int(len(pi) - len(matched)),
            "true_alarms_found": int(sum(covered)),
            "true_alarms_total": int(len(ti)),
            "missed_alarms": int(len(ti) - sum(covered)),
            "alarm_on_ratio": float(np.mean(ps))}


def uncertainty_metrics(sigma, estimate, clean, cal, accepted, warmup=64):
    s = np.asarray(sigma)[warmup:]
    err = np.abs(np.asarray(estimate)[warmup:] - np.asarray(clean)[warmup:])
    acc = np.asarray(accepted)[warmup:]
    high = s <= cal["theta_safe"]
    binary = (err > cal["tol"]).astype(int)
    auroc = float("nan")
    if 0 < binary.sum() < len(binary):
        # rank-based AUROC (no sklearn dependency)
        order = np.argsort(s, kind="mergesort")
        ranks = np.empty(len(s), dtype=np.float64)
        ranks[order] = np.arange(1, len(s) + 1)
        n1 = int(binary.sum())
        n0 = len(binary) - n1
        auroc = float((ranks[binary == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
    # Spearman correlation
    def rankdata(a):
        order = np.argsort(a, kind="mergesort")
        r = np.empty(len(a), dtype=np.float64)
        sa = a[order]
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and sa[j + 1] == sa[i]:
                j += 1
            r[order[i:j + 1]] = 0.5 * (i + j) + 1
            i = j + 1
        return r
    ra, rb = rankdata(s), rankdata(err)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    expected = cal["a"] * s + cal["b"]
    edges = np.quantile(s, np.linspace(0, 1, 11))
    ece, wsum = 0.0, 0.0
    for k in range(10):
        m = (s >= edges[k]) & (s <= edges[k + 1] if k == 9 else s < edges[k + 1])
        if m.sum() < 10:
            continue
        w = float(m.mean())
        ece += w * abs(float(np.mean(expected[m])) - float(np.mean(err[m])))
        wsum += w
    return {"spearman_sigma_error": rho, "auroc_error_gt_tol": auroc,
            "coverage_high_conf": float(np.mean(high)),
            "risk_high_conf": float(np.mean(err[high] > cal["tol"])) if high.any() else float("nan"),
            "degradation_rate": float(1 - np.mean(acc)),
            "raw_quarantined_points": int((~acc).sum()),
            "ece_expected_error": float(ece / max(wsum, 1e-12)),
            "mean_confidence": float(np.mean(np.exp(-expected / cal["tol"])))}


def evaluate(name, res, ai, cal, warmup=64):
    out = {"scenario": name}
    out["AI adaptive filter"] = {**error_metrics(ai["value"], res.clean, res.raw, warmup),
                                  **alarm_metrics(ai["value"], res, warmup)}
    out["Raw (no filter)"] = {**error_metrics(res.raw, res.clean, res.raw, warmup),
                               **alarm_metrics(res.raw, res, warmup)}
    out["_uncertainty"] = uncertainty_metrics(ai["uncertainty"], ai["estimate"],
                                               res.clean, cal, ai["accepted"], warmup)
    out["_ai"] = {"low_confidence_rate": float(np.mean(ai["low_confidence"][warmup:])),
                  "mean_anomaly_prob": float(np.mean(ai["anomaly_prob"][warmup:])),
                  "max_hold": int(np.max(ai["held_steps"][warmup:])),
                  "escalated_points": int(np.sum(ai["escalate"][warmup:] if "escalate" in ai else
                                                 (ai["held_steps"] > C.MAX_HOLD)))}
    return out


def compare():
    t0 = time.time()
    members = load_members(MODELS, C.N_ENSEMBLE)
    cal = _cal()
    scenes = make_scenes()
    wf = WindowFilter(members)
    sf = StreamingFilter(members)
    print("scenes generated in %.1fs" % (time.time() - t0), flush=True)
    rows = []
    for i, (name, spec, res) in enumerate(scenes):
        t1 = time.time()
        ai_w = wf.filter_sequence(res.raw)
        mw = evaluate(name, res, ai_w, cal)
        t2 = time.time()
        ai_s = sf.filter_sequence(res.raw)
        ms = evaluate(name, res, ai_s, cal)
        rows.append((name, mw, ms))
        print("%s\n  window : rmse=%.4f snr=%.2f FA=%d miss=%d degrade=%.1f%% (%.1fs)" % (
            name, mw["AI adaptive filter"]["rmse"], mw["AI adaptive filter"]["snr_gain_db"],
            mw["AI adaptive filter"]["false_alarms"], mw["AI adaptive filter"]["missed_alarms"],
            100 * mw["_uncertainty"]["degradation_rate"], t2 - t1), flush=True)
        print("  stream : rmse=%.4f snr=%.2f FA=%d miss=%d degrade=%.1f%% (%.1fs)" % (
            ms["AI adaptive filter"]["rmse"], ms["AI adaptive filter"]["snr_gain_db"],
            ms["AI adaptive filter"]["false_alarms"], ms["AI adaptive filter"]["missed_alarms"],
            100 * ms["_uncertainty"]["degradation_rate"], time.time() - t2), flush=True)
    print("\nmean over 6 scenes: window rmse=%.4f, stream rmse=%.4f, raw rmse=%.4f" % (
        np.mean([r[1]["AI adaptive filter"]["rmse"] for r in rows]),
        np.mean([r[2]["AI adaptive filter"]["rmse"] for r in rows]),
        np.mean([r[1]["Raw (no filter)"]["rmse"] for r in rows])))
    return rows


if __name__ == "__main__":
    compare()
