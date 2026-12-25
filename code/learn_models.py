"""Fair learning-based backbones for the PUR-1 benchmark (TCN / GRU / DAE).

All three follow the same causal sequence-to-sequence interface as the
CNN-LSTM backbone (input (B,1,L) normalised -> value (B,L), anomaly logit
(B,L)), are trained with the identical loss (MSE + weighted BCE), optimiser,
epochs and 5-member ensemble recipe, and are evaluated through the identical
two-pass detect-repair-denoise inference pipeline and (for the "-shrunk"
variant) the identical closed-form noise-adaptive shrinkage layer.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """Left-padded causal convolution keeping the sequence length unchanged."""
    def __init__(self, in_ch, out_ch, k, dil=1):
        super().__init__()
        self.pad = (k - 1) * dil
        self.conv = nn.Conv1d(in_ch, out_ch, k, dilation=dil)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


def _causal_conv(in_ch, out_ch, k, dil=1):
    return CausalConv1d(in_ch, out_ch, k, dil)


class TCN(nn.Module):
    def __init__(self, ch=16, k=3, n_blocks=4, drop=0.05):
        super().__init__()
        self.inp = _causal_conv(1, ch, 1)
        self.blocks = nn.ModuleList()
        for i in range(n_blocks):
            d = 2 ** i
            self.blocks.append(nn.ModuleDict({
                "c1": _causal_conv(ch, ch, k, d),
                "drop": nn.Dropout(drop),
                "c2": _causal_conv(ch, ch, k, 1),
            }))
        self.value_head = nn.Sequential(nn.Linear(ch, 32), nn.ReLU(), nn.Linear(32, 1))
        self.anomaly_head = nn.Linear(ch, 1)

    def forward(self, x):
        h = F.relu(self.inp(x))
        for blk in self.blocks:
            r = F.relu(blk["c1"](h))
            r = blk["drop"](r)
            r = blk["c2"](r)
            h = F.relu(h + r)
        z = h.transpose(1, 2)
        return self.value_head(z).squeeze(-1), self.anomaly_head(z).squeeze(-1)


class GRU(nn.Module):
    def __init__(self, h=32, drop=0.05):
        super().__init__()
        self.gru = nn.GRU(1, h, batch_first=True)
        self.drop = nn.Dropout(drop)
        self.value_head = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, 1))
        self.anomaly_head = nn.Linear(h, 1)

    def forward(self, x):
        z, _ = self.gru(x.transpose(1, 2))
        z = self.drop(z)
        return self.value_head(z).squeeze(-1), self.anomaly_head(z).squeeze(-1)


class DAE(nn.Module):
    """Causal undercomplete denoising autoencoder (latent dim 8)."""
    def __init__(self, ch=24, latent=8, drop=0.05):
        super().__init__()
        self.enc1 = _causal_conv(1, ch, 5, 1)
        self.enc2 = _causal_conv(ch, ch, 5, 2)
        self.enc3 = _causal_conv(ch, latent, 5, 4)
        self.drop = nn.Dropout(drop)
        self.dec1 = nn.Conv1d(latent, ch, 1)
        self.dec2 = _causal_conv(ch, ch, 5, 4)
        self.dec3 = nn.Conv1d(ch, 1, 1)
        self.anomaly_head = nn.Conv1d(latent, 1, 1)

    def forward(self, x):
        z = F.relu(self.enc1(x))
        z = F.relu(self.enc2(z))
        z = F.relu(self.enc3(z))
        z = self.drop(z)
        h = F.relu(self.dec1(z))
        h = F.relu(self.dec2(h))
        val = self.dec3(h).squeeze(1)
        logit = self.anomaly_head(z).squeeze(1)
        return val, logit


ARCHS = {"tcn": TCN, "gru": GRU, "dae": DAE}


def build(arch):
    return ARCHS[arch]()


def load_models(paths, arch):
    ms = []
    for p in paths:
        m = ARCHS[arch]()
        m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        m.eval()
        ms.append(m)
    return ms


# --------------------------------------------------------- inference ------
X_MEAN, X_STD = 0.45, 0.25
ANOMALY_PROB = 0.20


@torch.no_grad()
def _forward_members(models, x):
    z = torch.from_numpy(((x - X_MEAN) / X_STD).astype(np.float32)).view(1, 1, -1)
    vals, logits = [], []
    for m in models:
        v, lg = m(z)
        vals.append(v.squeeze(0).numpy().astype(np.float64))
        logits.append(lg.squeeze(0).numpy().astype(np.float64))
    return np.stack(vals), np.stack(logits)


def ensemble_pass(models, x):
    v, lg = _forward_members(models, x)
    mu = v.mean(axis=0) * X_STD + X_MEAN
    sigma = v.std(axis=0, ddof=1) * X_STD if len(models) > 1 else np.zeros_like(mu)
    prob = 1.0 / (1.0 + np.exp(-np.clip(lg.mean(axis=0), -30, 30)))
    return mu, sigma, prob


def filter_sequence(models, raw, use_repair=True, anomaly_prob=ANOMALY_PROB):
    """Two-pass detect-repair-denoise inference identical to AIFilter."""
    raw = np.asarray(raw, dtype=np.float64)
    mu1, _, prob = ensemble_pass(models, raw)
    rep = raw.copy()
    if use_repair:
        xp = np.concatenate([np.full(4, raw[0]), raw])
        med = np.median(np.lib.stride_tricks.sliding_window_view(xp, 5), axis=1)
        m = prob > anomaly_prob
        rep[m] = 0.5 * med[m] + 0.5 * mu1[m]
    mu, sigma, _ = ensemble_pass(models, rep)
    return {"estimate": mu, "uncertainty": sigma, "anomaly_prob": prob,
            "repair_applied": (prob > anomaly_prob).astype(np.float64)}
