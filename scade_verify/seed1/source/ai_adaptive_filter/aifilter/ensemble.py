"""Deep ensemble (stage 2, first half): several independently trained denoisers.

Inference estimate  = mean of member outputs
Uncertainty proxy   = dispersion (sample std) between member outputs
"""
from typing import List
import numpy as np
import torch

from .config import X_MEAN, X_STD, Calibration, TOL, TARGET_RISK


class DeepEnsemble:
    def __init__(self, models, anomaly_prob: float = 0.50, batch_size: int = 256):
        self.models = models
        self.anomaly_prob = anomaly_prob
        self.batch_size = batch_size
        for m in self.models:
            m.eval()

    @property
    def n_members(self):
        return len(self.models)

    @torch.no_grad()
    def forward(self, Xw: np.ndarray):
        """Xw: (N,L) normalised windows -> values, logits, both (M,N,L)."""
        X = torch.from_numpy(np.ascontiguousarray(Xw, dtype=np.float32))
        vals, logs = [], []
        for m in self.models:
            v, l = [], []
            for s in range(0, len(X), self.batch_size):
                xb = X[s:s + self.batch_size].unsqueeze(1)
                yv, lg = m(xb)
                v.append(yv.numpy())
                l.append(lg.numpy())
            vals.append(np.concatenate(v, axis=0))
            logs.append(np.concatenate(l, axis=0))
        return np.stack(vals, 0), np.stack(logs, 0)

    @staticmethod
    def aggregate(values_norm: np.ndarray):
        """(M,N,L) normalised -> (mu, sigma) at the last step, in raw units."""
        last = values_norm[:, :, -1]
        mu = last.mean(axis=0) * X_STD + X_MEAN
        sigma = last.std(axis=0, ddof=1) * X_STD if last.shape[0] > 1 \
            else np.zeros_like(mu)
        return mu, sigma


def fit_calibration(sigma: np.ndarray, mu: np.ndarray, truth: np.ndarray,
                    tol: float = TOL, target_risk: float = TARGET_RISK) -> Calibration:
    """Calibrate confidence + safety tolerance once on held-out validation data.

    * expected absolute error is fitted robustly on quantile bins: E[e] = a*sigma+b
    * confidence = exp(-E[e]/tol) in [0,1] ("how close to the truth")
    * theta_safe is the PRESET safety tolerance = 95th percentile of validation
      dispersion; theta_flag (90th percentile) is an earlier warning level.
    * validation_risk / validation_coverage are recorded as diagnostics; the
      module does not claim a hard risk guarantee on unseen conditions.
    """
    sigma = np.asarray(sigma, dtype=np.float64)
    err = np.abs(np.asarray(mu) - np.asarray(truth))

    # robust isotonic-like linear fit on quantile bins
    order = np.argsort(sigma)
    nb = min(14, max(4, len(order) // 120))
    bins = np.array_split(order, nb)
    sx = np.array([np.median(sigma[b]) for b in bins])
    ey = np.array([np.mean(err[b]) for b in bins])
    A = np.vstack([sx, np.ones_like(sx)]).T
    a, b = np.linalg.lstsq(A, ey, rcond=None)[0]
    a = float(max(0.0, a))
    b = float(max(0.0, min(b, float(np.mean(err)))))

    # "预设安全容限": a fixed high quantile of the validation dispersion.
    # theta_flag (warning / low-confidence label) is set slightly earlier.
    theta_flag = float(np.quantile(sigma, 0.90))
    theta_safe = float(np.quantile(sigma, 0.95))
    theta_flag = min(theta_flag, theta_safe)
    accepted = sigma <= theta_safe
    val_risk = float(np.mean(err[accepted] > tol))
    val_cov = float(np.mean(accepted))
    return Calibration(theta_flag=theta_flag, theta_safe=theta_safe,
                       a=a, b=b, tol=tol, target_risk=target_risk,
                       sigma_median=float(np.median(sigma)),
                       validation_risk=val_risk,
                       validation_coverage=val_cov)


def confidence_of(sigma, cal: Calibration):
    expected_err = cal.a * np.asarray(sigma) + cal.b
    return np.clip(np.exp(-expected_err / max(cal.tol, 1e-9)), 1e-4, 1.0)
