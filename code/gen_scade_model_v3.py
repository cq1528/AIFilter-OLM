"""Generate the SCADE 2020 R2 model v3 for one verification stage.

v3 = v2 (ensemble + repair + closed-form 8-feature shrinkage layer + fallback
gate) extended with the closed-form logistic risk score risk_lr of the paper
and the risk-driven accept / fallback / escalate gate:

  risk_lr features (14, same order as uncertainty_v2.FEATURES):
     sigma, ln(sigma+1e-5), sigma/(med128(sigma)+1e-6), mean64(sigma),
     p_anom, repair, nu, |Delta mu_tilde|, |x-mu_tilde|, |x-mu|,
     sigma*nu, |Delta mu_tilde|/(nu+1e-4), w, sigma/(nu+1e-4)
  risk_lr = sigmoid(RISK_B + RISK_W . x14)      (KCG constants, 9 digits)
  degraded  : risk_lr > TH_RISK_SAFE -> value = mu (base ensemble), else mu_tilde
  low_conf  : risk_lr > TH_RISK_FLAG
  escalate  : > MAX_HOLD consecutive degraded samples

The rolling median over 128 sigma samples (sigma_med, used by the sigma_rel
feature) is evaluated exactly by a 128-input Batcher bitonic sorting network
(28 comparator stages, straight-line dataflow); the bottom/top edges of the
sorted array give the median.  Everything stays a pure SCADE dataflow model
(no imported C, no math library).

Usage: python code/gen_scade_model_v3.py <stage_dir>
Output: <stage>/AIFilter_SCADE2020/AIFilter.scade, .etp
"""
from __future__ import annotations
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_scade_model_v2 as V2  # noqa: E402

N = 128


def bitonic_stages(n=N):
    stages = []
    k = 2
    while k <= n:
        j = k // 2
        while j >= 1:
            comps = []
            for i in range(n):
                l = i ^ j
                if l > i:
                    comps.append((i, l, (i & k) == 0))
            stages.append(comps)
            j //= 2
        k *= 2
    return stages


def bitonic_helpers():
    stages = bitonic_stages(N)
    lines = ["  -- =====================================================================",
             "  -- exact median of 128: Batcher bitonic sorting network (28 stages),",
             "  -- straight-line dataflow; median = 0.5*(s[63] + s[64])",
             "  -- ====================================================================="]
    for k, comps in enumerate(stages, start=1):
        lines.append("  function bs%02d (a: float64^128) returns (b: float64^128)" % k)
        lines.append("    b = [")
        expr = [None] * N
        for (i, l, asc) in comps:
            if asc:
                expr[i] = "fmin(a[%d], a[%d])" % (i, l)
                expr[l] = "fmax(a[%d], a[%d])" % (i, l)
            else:
                expr[i] = "fmax(a[%d], a[%d])" % (i, l)
                expr[l] = "fmin(a[%d], a[%d])" % (i, l)
        assert all(e is not None for e in expr)
        for r in range(0, N, 4):
            sep = "," if r + 4 < N else ""
            lines.append("      " + ", ".join(expr[r:r + 4]) + sep)
        lines.append("    ];")
        lines.append("")
    decls = ["s%02d" % k for k in range(1, len(stages) + 1)]
    lines.append("  function median128 (a: float64^128) returns (m: float64)")
    lines.append("    var " + ", ".join(decls) + ": float64^128;")
    lines.append("    let")
    lines.append("      s01 = bs01(a);")
    for k in range(2, len(stages) + 1):
        lines.append("      s%02d = bs%02d(s%02d);" % (k, k, k - 1))
    lines.append("      m = 0.5 * (s%02d[63] + s%02d[64]);" % (len(stages), len(stages)))
    lines.append("    tel")
    lines.append("")
    lines.append("  -- mean of the newest 64 samples in the 128-sample sigma buffer")
    lines.append("  function mean64 (a: float64^128) returns (m: float64)")
    lines.append("    var t: float64^64;")
    lines.append("    let")
    lines.append("      t = a[64..127];")
    lines.append("      m = (sumv <<64>>)(t) / 64.0;")
    lines.append("    tel")
    lines.append("")
    return "\n".join(lines)


ROOT_NODE_V3 = r"""
  -- =====================================================================
  -- Root module v3: AI adaptive filter (non-safety online aid)
  --   1) causal CNN-LSTM ensemble + anomaly head -> repair (pass 1/2)
  --   2) deep ensemble -> (mu, confidence, sigma)
  --   3) closed-form 8-feature shrinkage layer (Eq. 3-4):
  --      w = clamp(theta . phi_t, 0, 1);  mu_tilde = w x + (1-w) mu
  --   4) closed-form logistic risk score risk_lr(sigmoid of 14 features,
  --      eq. (5) linear model) and risk-driven fallback gate:
  --      risk > TH_RISK_SAFE -> output base ensemble mu (fallback), else
  --      mu_tilde; low_confidence when risk > TH_RISK_FLAG; escalate after
  --      MAX_HOLD consecutive degraded samples.
  -- =====================================================================
  node AIFilter (raw_in: float64) returns (
      value: float64;
      estimate: float64;
      confidence: float64;
      uncertainty: float64;
      low_confidence: bool;
      degraded: bool;
      accepted: bool;
      held_steps: int32;
      anomaly_prob: float64;
      repair_applied: bool;
      escalate: bool;
      ensemble: float64;
      weight: float64;
      risk: float64)
    var
      rawbuf: float64^5 last = (0.0)^5;
      started: bool last = false;
      dbuf: float64^32 last = (0.0)^32;
      prev_x: float64 last = 0.0;
      first: bool last = true;
      sbuf: float64^128 last = (0.0)^128;
      s_init: bool last = false;
      prev_mt: float64 last = 0.0;
      prev_held_r: int32 last = 0;

      p_rb: float64^5;
      v5, l5, v2s: float64^5;
      m0v1, m1v1, m2v1, m3v1, m4v1: float64;
      m0l1, m1l1, m2l1, m3l1, m4l1: float64;
      m0v2, m1v2, m2v2, m3v2, m4v2: float64;
      xn, xn2, mu1, p, med, repair_val: float64;
      mu, sigma, conf: float64;
      prev_started, p_first, p_sinit: bool;
      pdb: float64^32;
      px, dx, nu, nu1, didx, w, mt: float64;
      rep_f: float64;
      phi: float64^8;
      p_sbuf: float64^128;
      smed, smean64, logsig, sig_rel: float64;
      pmt, d_est, inn, inn_net, sig_nu, d_rel, sig_rel_nu, logit: float64;
      x14: float64^14;
      risk_v: float64;
      deg_r, low_r: bool;
      held_r: int32;
    let
      xn = (raw_in - X_MEAN) / X_STD;

      -- stage 1a: pass-1 ensemble (denoise prior + anomaly recognition)
      m0v1, m0l1 = M0(xn);
      m1v1, m1l1 = M1(xn);
      m2v1, m2l1 = M2(xn);
      m3v1, m3l1 = M3(xn);
      m4v1, m4l1 = M4(xn);
      v5 = [m0v1, m1v1, m2v1, m3v1, m4v1];
      l5 = [m0l1, m1l1, m2l1, m3l1, m4l1];
      mu1 = ((sumv <<5>>)(v5) / 5.0) * X_STD + X_MEAN;
      p = sigmoid((sumv <<5>>)(l5) / 5.0);
      repair_applied = p > ANOMALY_PROB;

      -- causal 5-sample median of raw
      prev_started = last'started;
      p_rb = last'rawbuf;
      rawbuf = if prev_started then (p_rb[1..4] @ [raw_in]) else (raw_in^5);
      started = true;
      med = median5(rawbuf);
      repair_val = if repair_applied then (0.5 * med + 0.5 * mu1) else raw_in;
      xn2 = (repair_val - X_MEAN) / X_STD;

      -- stage 2: pass-2 ensemble
      m0v2, _ = M0(xn2);
      m1v2, _ = M1(xn2);
      m2v2, _ = M2(xn2);
      m3v2, _ = M3(xn2);
      m4v2, _ = M4(xn2);
      v2s = [m0v2, m1v2, m2v2, m3v2, m4v2];
      mu = ((sumv <<5>>)(v2s) / 5.0) * X_STD + X_MEAN;
      sigma = std5(v2s) * X_STD;
      conf = confidence_fn(sigma);

      -- 128-sample causal sigma buffer (padded on the left with sigma[0])
      p_first = last'first;
      p_sinit = last's_init;
      p_sbuf = last'sbuf;
      sbuf = if p_sinit then (p_sbuf[1..127] @ [sigma]) else (sigma^128);
      s_init = true;
      smed = median128(sbuf);
      smean64 = mean64(sbuf);

      -- noise proxy: 32-tap causal mean of |Delta x|, first sample contributes 0
      px = last'prev_x;
      pdb = last'dbuf;
      dx = if p_first then 0.0 else absf(raw_in - px);
      dbuf = pdb[1..31] @ [dx];
      prev_x = raw_in;
      nu = (sumv <<32>>)(dbuf) / 32.0;
      nu1 = nu + 0.0001;
      didx = absf(raw_in - mu);
      rep_f = if repair_applied then 1.0 else 0.0;
      phi = [1.0,
             ln_pos(nu1),
             ln_pos(sigma + 0.0001),
             sigma / nu1,
             p,
             rep_f,
             didx / nu1,
             ln_pos(didx + 0.0001)];
      w = fmax(0.0, fmin(1.0, (dot <<8>>)(phi, TH_SHRINK)));
      mt = w * raw_in + (1.0 - w) * mu;

      -- stage 4: closed-form logistic risk score risk_lr (14 features)
      pmt = last'prev_mt;
      logsig = ln_pos(sigma + 0.00001);
      sig_rel = sigma / (smed + 0.000001);
      d_est = if p_first then 0.0 else absf(mt - pmt);
      prev_mt = mt;
      inn = absf(raw_in - mt);
      inn_net = absf(raw_in - mu);
      sig_nu = sigma * nu;
      d_rel = d_est / (nu + 0.0001);
      sig_rel_nu = sigma / (nu + 0.0001);
      x14 = [sigma, logsig, sig_rel, smean64, p, rep_f, nu, d_est,
             inn, inn_net, sig_nu, d_rel, w, sig_rel_nu];
      logit = RISK_B + (dot <<14>>)(x14, RISK_W);
      risk_v = sigmoid(logit);

      -- stage 5: risk-driven fallback gate
      deg_r = risk_v > TH_RISK_SAFE;
      low_r = risk_v > TH_RISK_FLAG;
      held_r = if deg_r then (last'prev_held_r + 1) else 0;
      prev_held_r = held_r;
      first = false;
      estimate = mt;
      value = if deg_r then mu else mt;
      accepted = not deg_r;
      degraded = deg_r;
      held_steps = held_r;
      confidence = conf;
      uncertainty = sigma;
      low_confidence = low_r;
      anomaly_prob = p;
      escalate = held_r > MAX_HOLD;
      ensemble = mu;
      weight = w;
      risk = risk_v;
    tel
"""


def build_model(members, cal, cfg):
    parts = []
    parts.append("/* ------------------------------------------------------------------\n"
                 " * AIFilter.scade  -  AI adaptive filter module for SCADE Suite 2020 R2\n"
                 " * Generated by tools/gen_scade_model_v3.py - DO NOT EDIT BY HAND.\n"
                 " *\n"
                 " * Pure SCADE Suite dataflow model (no imported code):\n"
                 " *   stage 1: 5 x causal 1DCNN-LSTM (Conv 7 -> Conv 5 -> LayerNorm ->\n"
                 " *            LSTM 32) with regression and anomaly heads; anomaly\n"
                 " *            repair uses a causal 5-point median blended with the\n"
                 " *            pass-1 ensemble prior;\n"
                 " *   stage 2: deep ensemble -> estimate, sample std sigma, confidence;\n"
                 " *   stage 3: closed-form 8-feature shrinkage layer (Eq. 3-4);\n"
                 " *   stage 4: closed-form logistic risk score risk_lr (14 features,\n"
                 " *            eq. 5 linear model, sigmoid);\n"
                 " *   stage 5: risk > TH_RISK_SAFE -> fall back to base ensemble mu,\n"
                 " *            else output shrunk estimate; escalate after MAX_HOLD.\n"
                 " * ------------------------------------------------------------------ */\n")
    parts.append("package AIFilter\n")
    parts.append("  -- fixed normalisation / alarm-independent module constants")
    parts.append("  const X_MEAN: float64 = %s;" % V2.num(0.45))
    parts.append("  const X_STD: float64 = %s;" % V2.num(0.25))
    parts.append("  const ANOMALY_PROB: float64 = %s;" % V2.num(0.20))
    parts.append("  const MAX_HOLD: int32 = %d;\n" % 40)
    parts.append("  const CAL_A: float64 = %s;" % V2.num(cal["a"]))
    parts.append("  const CAL_B: float64 = %s;" % V2.num(cal["b"]))
    parts.append("  const CAL_TOL: float64 = %s;" % V2.num(cal["tol"]))
    parts.append("  -- shrinkage layer: closed-form theta (8 features, Eq. 3-4)")
    parts.append("  const TH_SHRINK: float64^8 = %s;" % V2.arr(cal["theta_shrink"]))
    parts.append("  -- risk layer: closed-form logistic model risk_lr (14 features)")
    parts.append("  const RISK_W: float64^14 = %s;" % V2.arr(cal["risk_w"]))
    parts.append("  const RISK_B: float64 = %s;" % V2.num(cal["risk_b"]))
    parts.append("  const TH_RISK_SAFE: float64 = %s;" % V2.num(cal["theta_risk_safe"]))
    parts.append("  const TH_RISK_FLAG: float64 = %s;" % V2.num(cal["theta_risk_flag"]))
    parts.append("")
    for i, sd in enumerate(members):
        parts.append(V2.pack_member(sd, i))
    parts.append(V2.build_helpers())
    parts.append(V2.STD_AND_CONF)
    parts.append(bitonic_helpers())
    parts.append(V2.shrink_helpers())
    parts.append(V2.matvec_defs())
    for i in range(len(members)):
        parts.append(V2.member_node_exact(i))
    parts.append(ROOT_NODE_V3)
    parts.append("end;\n")
    return "\n".join(parts)


def main():
    os.makedirs(V2.OUT_DIR, exist_ok=True)
    members = V2.load_members(os.path.join(V2.ART, "models"), 5)
    with open(os.path.join(V2.ART, "calibration.json"), encoding="utf-8") as f:
        cal = json.load(f)
    with open(os.path.join(V2.ART, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model = build_model(members, cal, cfg)
    model_path = os.path.join(V2.OUT_DIR, "AIFilter.scade")
    with open(model_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(model)
    etp = V2.build_etp()
    with open(os.path.join(V2.OUT_DIR, "AIFilter.etp"), "w", encoding="utf-8", newline="\n") as f:
        f.write(etp)
    np_ = sum(v.size for sd in members for v in sd.values())
    print("wrote %s (%.1f KB), parameters=%d" % (model_path, len(model) / 1024.0, np_))
    print("wrote %s (%.1f KB)" % (os.path.join(V2.OUT_DIR, "AIFilter.etp"), len(etp) / 1024.0))


if __name__ == "__main__":
    main()
