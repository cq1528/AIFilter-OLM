"""1DCNN-LSTM denoising backbone (stage 1).

Causal 1D convolutions extract local waveform features, an LSTM models the
temporal dependence of the pulse sequence, and two heads produce:
  * a denoised value for every time step (regression head),
  * an impulse/anomaly logit for every time step (abnormal-signal recognition).

The anomaly head is used at inference by the "detect -> repair -> denoise"
cascade, which is the module's handling of abnormal samples.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class CNNLSTMDenoiser(nn.Module):
    def __init__(self, cfg: ModelConfig = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c, k1, k2, h = (self.cfg.conv_ch, self.cfg.k1,
                        self.cfg.k2, self.cfg.lstm_hidden)
        self.conv1 = nn.Conv1d(1, c, k1)
        self.conv2 = nn.Conv1d(c, c, k2)
        self.ln = nn.LayerNorm(c)
        self.drop = nn.Dropout(self.cfg.dropout)
        self.lstm = nn.LSTM(c, h, batch_first=True)
        self.value_head = nn.Sequential(nn.Linear(h, 32), nn.ReLU(),
                                        nn.Linear(32, 1))
        self.anomaly_head = nn.Linear(h, 1)

    def forward(self, x):
        """x: (B, 1, L) normalised -> (value (B,L), anomaly_logit (B,L))."""
        h = F.pad(x, (self.cfg.k1 - 1, 0))     # left padding => causal
        h = F.relu(self.conv1(h))
        h = F.pad(h, (self.cfg.k2 - 1, 0))
        h = F.relu(self.conv2(h))
        z = self.ln(h.transpose(1, 2))
        z = self.drop(z)
        out, _ = self.lstm(z)
        value = self.value_head(out).squeeze(-1)
        logit = self.anomaly_head(out).squeeze(-1)
        return value, logit


def loss_fn(value, logit, target, anomaly, anomaly_pos_weight: float = 6.0):
    mse = F.mse_loss(value, target)
    bce = F.binary_cross_entropy_with_logits(
        logit, anomaly, pos_weight=torch.tensor(anomaly_pos_weight))
    return mse + 0.12 * bce


def _as_config(c):
    if c is None:
        return ModelConfig()
    if isinstance(c, dict):
        return ModelConfig(**c)
    return c


def load_models(paths, cfg=None, map_location="cpu"):
    """cfg: single ModelConfig/dict (shared) or a per-member list."""
    models = []
    many = isinstance(cfg, (list, tuple))
    for i, p in enumerate(paths):
        c = _as_config(cfg[i] if many else cfg)
        m = CNNLSTMDenoiser(c)
        m.load_state_dict(torch.load(p, map_location=map_location,
                                     weights_only=True))
        m.eval()
        models.append(m)
    return models
