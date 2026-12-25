"""Uncertainty-quality upgrade ("v2 stack") for the AI adaptive filter.

Components
----------
0. Noise-adaptive shrinkage calibration: the deep-ensemble estimate mu_t is
   blended with the raw observation x_t,  mu_tilde_t = w_t x_t + (1-w_t) mu_t,
   with a sample-wise weight w_t = clip(phi_t^T theta, 0, 1) given by a small
   feature map phi_t (local noise proxy nu_t = trailing mean |Delta x|,
   ensemble dispersion sigma_t, anomaly probability, innovation |x-mu|,
   repair flag).  theta is fitted in closed form (ridge least squares) on
   held-out calibration runs so that mu_tilde minimises the squared error
   against the reference; at low noise w_t -> 1 (trust the raw channel), at
   high noise w_t -> 0 (trust the deep ensemble).

1. Learned risk calibration: a gradient-boosted classifier maps per-sample
   features (ensemble dispersion and its local trend, anomaly probability,
   repair flag, local noise proxy, innovation, shrinkage weight, ...) to the
   calibrated probability r_t = P(|estimate_t - reference_t| > tau),
   tau = 2 % FS.  A logistic model on the same features is kept as a simpler
   reference, and a gradient-boosted regressor predicts E|e_t|.

2. Distribution-free conformal intervals: normalised nonconformity scores
   s_t = |e_t| / (sigma_t + c0) give split-conformal intervals
   [mu_t +/- q_{1-alpha} (sigma_t + c0)] with finite-sample marginal coverage
   guarantee on exchangeable calibration/test blocks.

3. Risk-controlled safety gate: theta_safe is the largest acceptance region
   whose Wilson 95 % upper confidence bound of the accepted risk on the
   calibration set does not exceed the target risk (5 %); theta_flag uses a
   stricter 1 % target.  Gate logic (isolate / hold last trusted / escalate
   after MAX_HOLD samples) is unchanged from the delivered module.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

EPS = 1e-6
FEATURES = ["sigma", "log_sigma", "sigma_rel", "sigma_mean64", "p_anom",
            "repair", "nu", "d_est", "abs_innov", "abs_innov_net",
            "sigma_x_nu", "d_est_rel", "w_shrink", "sigma_over_nu"]


# ------------------------------------------------------------- primitives ---
def _rolling(a, w, fn):
    a = np.asarray(a, dtype=np.float64)
    ap = np.concatenate([np.full(w - 1, a[0]), a])
    win = np.lib.stride_tricks.sliding_window_view(ap, w)
    return fn(win, axis=1)


def noise_proxy(raw, w=32):
    raw = np.asarray(raw, dtype=np.float64)
    d = np.abs(np.diff(raw, prepend=raw[0]))
    return _rolling(d, w, np.mean)


# -------------------------------------------------------------- shrinkage ---
SHRINK_FEATURES = ["intercept", "log_nu", "log_sigma", "sigma_over_nu",
                   "p_anom", "repair", "abs_innov_over_nu", "log_abs_innov"]


def shrinkage_features(raw, mu_net, sigma, p_anom, repair):
    """Features for the noise-adaptive shrinkage weight w_t in [0,1]."""
    raw = np.asarray(raw, np.float64); mu_net = np.asarray(mu_net, np.float64)
    sigma = np.asarray(sigma, np.float64); p_anom = np.asarray(p_anom, np.float64)
    rep = np.asarray(repair, np.float64)
    nu = noise_proxy(raw)
    d = np.abs(raw - mu_net)
    F = np.column_stack([
        np.ones_like(nu), np.log(nu + 1e-4), np.log(sigma + 1e-4),
        sigma / (nu + 1e-4), p_anom, rep, d / (nu + 1e-4), np.log(d + 1e-4),
    ])
    return nu, F


def fit_shrinkage(raw, mu_net, sigma, p_anom, repair, ref, lam=1e-3):
    """Closed-form ridge fit of the optimal convex blend
       mu_tilde = w x + (1-w) mu_net,  w = clip(phi^T theta, 0, 1),
    minimising mean (mu_tilde - ref)^2 on held-out calibration data."""
    nu, F = shrinkage_features(raw, mu_net, sigma, p_anom, repair)
    d = (np.asarray(raw, np.float64) - np.asarray(mu_net, np.float64))
    err = np.asarray(mu_net, np.float64) - np.asarray(ref, np.float64)
    FD = F * d[:, None]
    A = FD.T @ FD + lam * np.eye(F.shape[1])
    num = -(FD.T @ err)
    theta = np.linalg.solve(A, num)
    return {"theta": [float(v) for v in theta], "lam": lam,
            "features": SHRINK_FEATURES}


def shrinkage_weight(raw, mu_net, sigma, p_anom, repair, shrink):
    nu, F = shrinkage_features(raw, mu_net, sigma, p_anom, repair)
    w = np.clip(F @ np.asarray(shrink["theta"], np.float64), 0.0, 1.0)
    return nu, F, w


def apply_shrinkage(raw, mu_net, sigma, p_anom, repair, shrink):
    nu, F, w = shrinkage_weight(raw, mu_net, sigma, p_anom, repair, shrink)
    mt = w * np.asarray(raw, np.float64) + (1.0 - w) * np.asarray(mu_net, np.float64)
    return w, nu, mt


# --------------------------------------------------------------- features ---
def build_features(raw, est, sigma, p_anom, repair, nu=None, w=None, est_net=None):
    """est = final point estimate (mu_tilde when shrinkage is used)."""
    raw = np.asarray(raw, np.float64); est = np.asarray(est, np.float64)
    est_net = est if est_net is None else np.asarray(est_net, np.float64)
    sigma = np.asarray(sigma, np.float64); p_anom = np.asarray(p_anom, np.float64)
    rep = np.asarray(repair, np.float64)
    if nu is None:
        nu = noise_proxy(raw)
    if w is None:
        w = np.ones_like(nu)
    d_est = np.abs(np.diff(est, prepend=est[0]))
    sigma_med = _rolling(sigma, 128, np.median)
    sigma_mean = _rolling(sigma, 64, np.mean)
    X = np.column_stack([
        sigma, np.log(sigma + 1e-5), sigma / (sigma_med + EPS), sigma_mean,
        p_anom, rep, nu, d_est, np.abs(raw - est), np.abs(raw - est_net),
        sigma * nu, d_est / (nu + 1e-4), w, sigma / (nu + 1e-4),
    ])
    return X


def fit_stack(X, err_abs, tau=0.02, seed=0):
    X = np.asarray(X, np.float64).astype(np.float32)
    err_abs = np.asarray(err_abs, np.float64)
    y = (err_abs > tau).astype(np.int32)
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(X), y)
    clf = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=80, l2_regularization=1.0, random_state=seed).fit(X, y)
    reg = HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=80, l2_regularization=1.0, random_state=seed).fit(X, err_abs)
    return {"scaler": scaler, "lr": lr, "clf": clf, "reg": reg, "tau": tau}


def score_stack(models, X):
    X = np.asarray(X, np.float64).astype(np.float32)
    r_lr = models["lr"].predict_proba(models["scaler"].transform(X))[:, 1]
    r_hgb = models["clf"].predict_proba(X)[:, 1]
    e_hat = models["reg"].predict(X)
    return r_lr.astype(np.float64), r_hgb.astype(np.float64), e_hat.astype(np.float64)


# -------------------------------------------------------------- statistics ---
def wilson_upper(k, n, z=1.96):
    if n == 0:
        return 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c + h)


def pick_threshold(risk, bad, target):
    """Largest acceptance region (risk <= theta) with Wilson UCB <= target."""
    risk = np.asarray(risk); bad = np.asarray(bad, dtype=float)
    cands = np.unique(np.quantile(risk, np.linspace(0.02, 0.995, 160)))
    best_th, best_cov, best_risk = float(np.min(risk)), 0.0, 1.0
    for th in cands:
        acc = risk <= th
        n = int(acc.sum())
        if n == 0:
            continue
        k = float(bad[acc].sum())
        if wilson_upper(k, n) <= target and (n / len(risk)) > best_cov:
            best_th, best_cov, best_risk = float(th), n / len(risk), k / n
    return best_th, float(best_cov), float(best_risk)


def conformal_quantile(scores, alpha):
    s = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    k = min(max(k, 1), n)
    return float(s[k - 1])


def gate(score, mu, theta_safe, theta_flag, max_hold=40):
    """Safety gate identical in structure to the delivered module.

    score: risk-like quantity (higher = less trustworthy); degraded when
    score > theta_safe; last trusted output is refreshed when score<=theta_flag.
    """
    score = np.asarray(score, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    n = len(mu)
    value = np.empty(n); degraded = np.zeros(n, bool); accepted = np.ones(n, bool)
    low = np.zeros(n, bool); held = np.zeros(n, np.int32)
    last_high, held_n = None, 0
    for t in range(n):
        if score[t] > theta_safe:
            if last_high is None:
                last_high = mu[t]
            held_n += 1
            value[t] = last_high
            degraded[t] = True; accepted[t] = False
        else:
            value[t] = mu[t]
            if score[t] <= theta_flag:
                last_high = mu[t]
            held_n = 0
        held[t] = held_n
        low[t] = score[t] > theta_flag
    return {"value": value, "degraded": degraded, "accepted": accepted,
            "low_confidence": low, "held_steps": held,
            "escalate": held > max_hold}


def gate_select(score, mu_est, mu_fb, theta_safe, theta_flag, max_hold=40):
    """Safety gate with conservative fallback instead of stale hold.

    accepted  (score <= theta_safe): output the shrunk estimate mu_est;
    degraded  (score >  theta_safe): fall back to the base ensemble estimate mu_fb;
    low_confidence (score > theta_flag); escalate after > max_hold consecutive
    degraded samples.  Flags are identical to gate(); only the degraded output
    value changes from "hold last trusted" to "fall back to the base estimate".
    """
    score = np.asarray(score, dtype=np.float64)
    mu_est = np.asarray(mu_est, dtype=np.float64)
    mu_fb = np.asarray(mu_fb, dtype=np.float64)
    n = len(score)
    accepted = score <= theta_safe
    degraded = ~accepted
    low = score > theta_flag
    value = np.where(accepted, mu_est, mu_fb)
    held = np.zeros(n, np.int32)
    run = 0
    for t in range(n):
        run = run + 1 if degraded[t] else 0
        held[t] = run
    return {"value": value, "degraded": degraded, "accepted": accepted,
            "low_confidence": low, "held_steps": held,
            "escalate": held > max_hold}
