"""Generate the SCADE 2020 R2 model v2 (ensemble + repair + closed-form
shrinkage layer + sigma-select gate) for one verification stage.

v2 adds, in pure dataflow, the 8-feature shrinkage layer of Eq. (3)-(4):
  nu_t  = 32-tap causal mean of |Delta x|
  w_t   = clamp(theta . [1, ln nu, ln sigma, sigma/nu, p, repair,
                         |x-mu|/nu, ln|x-mu|], 0, 1)
  mu_tilde = w x + (1 - w) mu
and replaces the hold-last gate by the conservative fallback gate
(sigma > theta_safe_v1 -> output base ensemble mu, else mu_tilde).

Usage:  python code/gen_scade_model_v2.py <stage_dir>
Output: <stage>/AIFilter_SCADE2020/AIFilter.scade, .etp
"""
from __future__ import annotations
import json
import os
import re
import sys
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from fastfilter import load_members  # noqa: E402

ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(_HERE), "scade_verify", "seed0")
SRC = os.path.join(ROOT, "source", "ai_adaptive_filter")
ART = os.path.join(SRC, "artifacts")
OUT_DIR = os.path.join(ROOT, "AIFilter_SCADE2020")
SCADE_EXAMPLE_ETP = r"C:\Program Files\ANSYS Inc\v202\SCADE\examples\ABC_N\ABC_N.etp"

CV, CH, K1, K2, LH = 24, 24, 7, 5, 32
OUTC = 4 * LH
NEWTON_ITERS = 32


def num(v):
    s = format(float(v), ".9g")
    if "e" not in s and "E" not in s and "." not in s:
        s += ".0"
    return s


def arr(v):
    return "[" + ", ".join(num(x) for x in np.asarray(v).ravel()) + "]"


def mat(m):
    rows = ["    " + arr(r) for r in np.asarray(m)]
    return "[\n" + ",\n".join(rows) + "\n  ]"


def pack_member(sd, i):
    """Return SCADE constant declarations for member i."""
    p = "M%d_" % i
    w1 = sd["conv1.weight"].reshape(CV, K1)                 # rows out, cols in
    b1 = sd["conv1.bias"]
    w2p = np.transpose(sd["conv2.weight"], (0, 2, 1)).reshape(CV, K2 * CH)
    b2 = sd["conv2.bias"]
    lw, lb = sd["ln.weight"], sd["ln.bias"]
    wcat = np.concatenate([sd["lstm.weight_ih_l0"], sd["lstm.weight_hh_l0"]], axis=1)
    bcat = sd["lstm.bias_ih_l0"] + sd["lstm.bias_hh_l0"]
    wv1, bv1 = sd["value_head.0.weight"], sd["value_head.0.bias"]
    wv2, bv2 = sd["value_head.2.weight"].reshape(-1), float(sd["value_head.2.bias"][0])
    wan, ban = sd["anomaly_head.weight"].reshape(-1), float(sd["anomaly_head.bias"][0])
    out = []
    out.append("  -- member %d weights (float32 values promoted to SCADE float64)" % i)
    out.append("  const %sW1: float64^%d^%d = %s;" % (p, K1, CV, mat(w1)))
    out.append("  const %sB1: float64^%d = %s;" % (p, CV, arr(b1)))
    out.append("  const %sW2: float64^%d^%d = %s;" % (p, K2 * CH, CV, mat(w2p)))
    out.append("  const %sB2: float64^%d = %s;" % (p, CV, arr(b2)))
    out.append("  const %sLNW: float64^%d = %s;" % (p, CV, arr(lw)))
    out.append("  const %sLNB: float64^%d = %s;" % (p, CV, arr(lb)))
    out.append("  const %sWLSTM: float64^%d^%d = %s;" % (p, CH + LH, OUTC, mat(wcat)))
    out.append("  const %sBLSTM: float64^%d = %s;" % (p, OUTC, arr(bcat)))
    out.append("  const %sWV1: float64^%d^%d = %s;" % (p, LH, LH, mat(wv1)))
    out.append("  const %sBV1: float64^%d = %s;" % (p, LH, arr(bv1)))
    out.append("  const %sWV2: float64^%d = %s;" % (p, LH, arr(wv2)))
    out.append("  const %sBV2: float64 = %s;" % (p, num(bv2)))
    out.append("  const %sWAN: float64^%d = %s;" % (p, LH, arr(wan)))
    out.append("  const %sBAN: float64 = %s;" % (p, num(ban)))
    out.append("")
    return "\n".join(out)


HELPERS = r"""
  -- =====================================================================
  -- Basic scalar helpers (single-assignment dataflow)
  -- =====================================================================
  function add (x, y: float64) returns (z: float64)
    z = x + y;

  function sub (x, y: float64) returns (z: float64)
    z = x - y;

  function mul (x, y: float64) returns (z: float64)
    z = x * y;

  function fmin (x, y: float64) returns (z: float64)
    z = if x < y then x else y;

  function fmax (x, y: float64) returns (z: float64)
    z = if x > y then x else y;

  function relu (x: float64) returns (y: float64)
    y = if x > 0.0 then x else 0.0;

  -- Self-contained exponentials (no external math library / imported C):
  -- range reduction x/64 + degree-12 Taylor + six squarings.
  -- Relative error < 1e-12 on [-30, 30].
  function exp_safe (x: float64) returns (y: float64)
    var t, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13,
        s1, s2, s3, s4, s5, s6: float64;
    let
      t = x / 64.0;
      p1 = 1.0 / 479001600.0;
      p2 = 1.0 / 39916800.0 + t * p1;
      p3 = 1.0 / 3628800.0 + t * p2;
      p4 = 1.0 / 362880.0 + t * p3;
      p5 = 1.0 / 40320.0 + t * p4;
      p6 = 1.0 / 5040.0 + t * p5;
      p7 = 1.0 / 720.0 + t * p6;
      p8 = 1.0 / 120.0 + t * p7;
      p9 = 1.0 / 24.0 + t * p8;
      p10 = 1.0 / 6.0 + t * p9;
      p11 = 0.5 + t * p10;
      p12 = 1.0 + t * p11;
      p13 = 1.0 + t * p12;
      s1 = p13 * p13;
      s2 = s1 * s1;
      s3 = s2 * s2;
      s4 = s3 * s3;
      s5 = s4 * s4;
      s6 = s5 * s5;
      y = s6;
    tel

  function sigmoid (x: float64) returns (y: float64)
    var z, e: float64;
    let
      z = if x > 30.0 then 30.0 else if x < -30.0 then -30.0 else x;
      e = exp_safe(-z);
      y = 1.0 / (1.0 + e);
    tel

  function tanh1 (x: float64) returns (y: float64)
    var z, e: float64;
    let
      z = if x > 10.0 then 10.0 else if x < -10.0 then -10.0 else x;
      e = exp_safe(2.0 * z);
      y = (e - 1.0) / (e + 1.0);
    tel

  -- Self-contained sqrt: 32 Newton iterations from a+1 cover a wide range.
  function sqrt_pos (a: float64) returns (y: float64)
    var y0, __NEWTON_DECL__: float64;
    let
      y0 = a + 1.0;
__NEWTON_BODY__
      y = if a <= 0.0 then 0.0 else y__NEWTON_LAST__;
    tel

  -- =====================================================================
  -- Array helpers (iterators are compiled to C loops by KCG)
  -- =====================================================================
  function dot <<N>> (a, b: float64^N) returns (s: float64)
    s = (fold add <<N>>)(0.0, (map mul <<N>>)(a, b));

  function sumv <<N>> (a: float64^N) returns (s: float64)
    s = (fold add <<N>>)(0.0, a);

  -- LayerNorm over the 24 conv channels (biased variance, eps=1e-5)
  function norm24 (a, lw, lb: float64^24) returns (y: float64^24)
    var m, v, inv: float64;
        d, sq, nrm: float64^24;
    let
      m = (sumv <<24>>)(a) / 24.0;
      d = (map sub <<24>>)(a, m^24);
      sq = (map mul <<24>>)(d, d);
      v = (sumv <<24>>)(sq) / 24.0;
      inv = 1.0 / sqrt_pos(v + 0.00001);
      nrm = (map mul <<24>>)(d, inv^24);
      y = (map add <<24>>)((map mul <<24>>)(nrm, lw), lb);
    tel

  -- Median of 5 via an optimal 9-comparator sorting network; result = order[2]
  function median5 (a: float64^5) returns (m: float64)
    var __MEDIAN_DECL__: float64;
    let
__MEDIAN_BODY__
      m = s9_2;
    tel
"""


def matvec_defs():
    defs = []
    for name, rows, cols in [("matvec_24x7", 24, 7),
                             ("matvec_24x120", 24, 120),
                             ("matvec_128x56", 128, 56),
                             ("matvec_32x32", 32, 32)]:
        terms = ["(dot <<%d>>)(w[%d], x)" % (cols, i) for i in range(rows)]
        # wrap into a readable array literal
        lines = []
        for i in range(0, len(terms), 4):
            lines.append("      " + ", ".join(terms[i:i + 4]))
        body = "[\n" + ",\n".join(lines) + "\n    ]"
        defs.append("  function %s (w: float64^%d^%d; x: float64^%d) returns (y: float64^%d)\n"
                    "    y = %s;\n" % (name, cols, rows, cols, rows, body))
    return "\n".join(defs)


def member_node(i):
    p = "M%d_" % i
    return r"""
  -- =====================================================================
  -- Ensemble member %d: causal 1DCNN(7,5) + LayerNorm(24) + LSTM(32)
  -- + regression head + anomaly head.  One sample in -> (value, logit) out.
  -- Two calls of this node (pass 1 / pass 2) hold independent state.
  -- =====================================================================
  node M%d (xn: float64) returns (v_norm: float64; logit: float64)
    var
      xbuf: float64^7 last = (0.0)^7;
      cbuf: float64^120 last = (0.0)^120;
      lstm_h: float64^32 last = (0.0)^32;
      lstm_c: float64^32 last = (0.0)^32;
      px, pc, ph, pc_prev: float64^120;
      px7, pc120, ph32, pc32: float64^32;
      c1_pre, c1, c2_pre, c2, z, zh, pre: float64^128;
      c1v, c2v, zv, ig, fg, gg, og, ci, cf, cg, co, a_pre, a: float64^32;
    let
      __MEMBER_BODY__
    tel
""" % (i, i)


MEMBER_CASTS = r"""      px7 = last'xbuf;
      pc120 = last'cbuf;
      ph32 = last'lstm_h;
      pc32 = last'lstm_c;"""


def member_body(i):
    p = "M%d_" % i
    # NOTE: variables declared as float64^128 above are merely over-sized
    # containers? No: SCADE is strongly typed.  The member node uses exact
    # widths in the generated definition below (see member_node_exact).
    raise NotImplementedError


def member_node_exact(i):
    p = "M%d_" % i
    return r"""
  -- =====================================================================
  -- Ensemble member %d: causal 1DCNN(7,5) + LayerNorm(24) + LSTM(32)
  -- + regression head + anomaly head.  One sample in -> (value, logit) out.
  -- Calling this node twice (pass 1 / pass 2) gives two independent states.
  -- =====================================================================
  node M%d (xn: float64) returns (v_norm: float64; logit: float64)
    var
      xbuf: float64^7 last = (0.0)^7;
      cbuf: float64^120 last = (0.0)^120;
      lstm_h: float64^32 last = (0.0)^32;
      lstm_c: float64^32 last = (0.0)^32;
      px7: float64^7;
      pc120: float64^120;
      ph32, pc32: float64^32;
      c1_pre, c1, c2_pre, c2: float64^24;
      z: float64^24;
      zh: float64^56;
      gpre: float64^128;
      ig, fg, gg, og, ci, cf: float64^32;
      c_new, h_new, c_tanh, a_pre, a: float64^32;
      v_pre: float64;
    let
      px7 = last'xbuf;
      xbuf = px7[1..6] @ [xn];
      c1_pre = (map add <<24>>)(matvec_24x7(%sW1, xbuf), %sB1);
      c1 = (map relu <<24>>)(c1_pre);
      pc120 = last'cbuf;
      cbuf = pc120[24..119] @ c1;
      c2_pre = (map add <<24>>)(matvec_24x120(%sW2, cbuf), %sB2);
      c2 = (map relu <<24>>)(c2_pre);
      z = norm24(c2, %sLNW, %sLNB);
      ph32 = last'lstm_h;
      zh = z @ ph32;
      gpre = (map add <<128>>)(matvec_128x56(%sWLSTM, zh), %sBLSTM);
      ig = (map sigmoid <<32>>)(gpre[0..31]);
      fg = (map sigmoid <<32>>)(gpre[32..63]);
      gg = (map tanh1 <<32>>)(gpre[64..95]);
      og = (map sigmoid <<32>>)(gpre[96..127]);
      pc32 = last'lstm_c;
      ci = (map mul <<32>>)(ig, gg);
      cf = (map mul <<32>>)(fg, pc32);
      c_new = (map add <<32>>)(cf, ci);
      c_tanh = (map tanh1 <<32>>)(c_new);
      h_new = (map mul <<32>>)(og, c_tanh);
      lstm_c = c_new;
      lstm_h = h_new;
      a_pre = (map add <<32>>)(matvec_32x32(%sWV1, h_new), %sBV1);
      a = (map relu <<32>>)(a_pre);
      v_pre = (dot <<32>>)(%sWV2, a);
      v_norm = v_pre + %sBV2;
      logit = (dot <<32>>)(%sWAN, h_new) + %sBAN;
    tel
""" % (i, i, p, p, p, p, p, p, p, p, p, p, p, p, p, p)


ROOT_NODE = r"""
  -- =====================================================================
  -- Root module: AI adaptive filter, three stages
  --   1) causal CNN-LSTM members + anomaly head -> repair 5-point median
  --   2) deep ensemble -> (estimate, confidence, sigma)
  --   3) safety degradation -> quarantine + hold-last-high + escalation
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
      escalate: bool)
    var
      rawbuf: float64^5 last = (0.0)^5;
      started: bool last = false;
      last_high: float64 last = 0.0;
      held: int32 last = 0;
      high_valid: bool last = false;

      p_rb: float64^5;
      v5, l5, v2s: float64^5;
      m0v1, m1v1, m2v1, m3v1, m4v1: float64;
      m0l1, m1l1, m2l1, m3l1, m4l1: float64;
      m0v2, m1v2, m2v2, m3v2, m4v2: float64;
      xn, xn2, mu1, p, med, repair_val: float64;
      mu, sigma, conf: float64;
      prev_high: float64;
      prev_held: int32;
      low, deg_in, prev_valid, prev_started: bool;
    let
      -- shared fixed normalisation (no per-scenario tuning)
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

      -- causal 5-sample raw buffer and median
      prev_started = last'started;
      p_rb = last'rawbuf;
      rawbuf = if prev_started then (p_rb[1..4] @ [raw_in]) else (raw_in^5);
      started = true;
      med = median5(rawbuf);

      -- detect -> repair -> denoise
      repair_val = if repair_applied then (0.5 * med + 0.5 * mu1) else raw_in;
      xn2 = (repair_val - X_MEAN) / X_STD;

      -- stage 1b / stage 2: pass-2 ensemble on repaired signal
      m0v2, _ = M0(xn2);
      m1v2, _ = M1(xn2);
      m2v2, _ = M2(xn2);
      m3v2, _ = M3(xn2);
      m4v2, _ = M4(xn2);
      v2s = [m0v2, m1v2, m2v2, m3v2, m4v2];
      mu = ((sumv <<5>>)(v2s) / 5.0) * X_STD + X_MEAN;
      sigma = std5(v2s) * X_STD;
      conf = confidence_fn(sigma);

      low = sigma > THETA_FLAG;
      deg_in = sigma > THETA_SAFE;

      -- stage 3: safety degradation (quarantine + hold last high-confidence value)
      prev_high = last'last_high;
      prev_held = last'held;
      prev_valid = last'high_valid;

      value = if deg_in then (if prev_valid then prev_high else mu) else mu;
      last_high = if deg_in then (if prev_valid then prev_high else mu)
                  else (if not low then mu else prev_high);
      high_valid = if deg_in then true else (if not low then true else prev_valid);
      held = if deg_in then (if prev_valid then prev_held + 1 else 1) else 0;

      accepted = not deg_in;
      estimate = mu;
      confidence = conf;
      uncertainty = sigma;
      low_confidence = low;
      degraded = deg_in;
      held_steps = held;
      anomaly_prob = p;
      escalate = held > MAX_HOLD;
    tel
"""


STD_AND_CONF = r"""
  -- Sample standard deviation (n-1) of the 5 member outputs
  function std5 (v: float64^5) returns (s: float64)
    var m: float64; d, sq: float64^5;
    let
      m = (sumv <<5>>)(v) / 5.0;
      d = (map sub <<5>>)(v, m^5);
      sq = (map mul <<5>>)(d, d);
      s = sqrt_pos((sumv <<5>>)(sq) / 4.0);
    tel

  -- confidence = clip(exp(-(a*sigma+b)/tol), 1e-4, 1.0)
  function confidence_fn (sigma: float64) returns (c: float64)
    var q, t, tc, e: float64;
    let
      q = CAL_A * sigma + CAL_B;
      t = q / CAL_TOL;
      tc = if t > 30.0 then 30.0 else if t < 0.0 then 0.0 else t;
      e = exp_safe(-tc);
      c = if e < 0.0001 then 0.0001 else if e > 1.0 then 1.0 else e;
    tel
"""


def build_helpers():
    newton_decl = ", ".join("y%d" % k for k in range(1, NEWTON_ITERS + 1))
    newton_body = "\n".join(
        "      y%d = 0.5 * (y%d + a / y%d);" % (k, k - 1, k - 1)
        for k in range(1, NEWTON_ITERS + 1))
    h = HELPERS.replace("__NEWTON_DECL__", newton_decl)
    h = h.replace("__NEWTON_BODY__", newton_body)
    h = h.replace("__NEWTON_LAST__", str(NEWTON_ITERS))
    # median5 sorting network: (0,1),(3,4),(2,4),(2,3),(1,4),(0,3),(0,2),(1,3),(1,2)
    net = [(0, 1), (3, 4), (2, 4), (2, 3), (1, 4), (0, 3), (0, 2), (1, 3), (1, 2)]
    # backward liveness: only keep the comparator outputs that feed position 2
    need = [set() for _ in range(len(net) + 1)]
    need[len(net)] = {2}
    for k in range(len(net), 0, -1):
        i, j = net[k - 1]
        prev = set()
        for t in need[k]:
            if t in (i, j):
                prev.add(i)
                prev.add(j)
            else:
                prev.add(t)
        need[k - 1] = prev
    decl = ["s%d_%d" % (k, t) for k in range(1, len(net) + 1) for t in sorted(need[k])]
    lines = []
    for k, (i, j) in enumerate(net, start=1):
        prev_names = (["a[%d]" % t for t in range(5)] if k == 1 else
                      ["s%d_%d" % (k - 1, t) for t in range(5)])
        for t in sorted(need[k]):
            name = "s%d_%d" % (k, t)
            if t == i:
                lines.append("      %s = fmin(%s, %s);" % (name, prev_names[i], prev_names[j]))
            elif t == j:
                lines.append("      %s = fmax(%s, %s);" % (name, prev_names[i], prev_names[j]))
            else:
                lines.append("      %s = %s;" % (name, prev_names[t]))
    h = h.replace("__MEDIAN_DECL__", ", ".join(decl))
    h = h.replace("__MEDIAN_BODY__", "\n".join(lines))
    return h



def shrink_helpers():
    """abs, natural log (range-reduced + degree-19 atanh series) and the
    one-dimensional helper nodes used by the shrinkage layer."""
    steps = 14
    lines = ["  -- =====================================================================",
             "  -- v2 shrinkage helper functions (self-contained, no math library)",
             "  -- =====================================================================",
             "  function absf (x: float64) returns (y: float64)",
             "    y = if x >= 0.0 then x else -x;",
             ""]
    decl = ["m0", "k0"] + ["m%d" % i for i in range(1, steps + 1)] + \
           ["k%d" % i for i in range(1, steps + 1)]
    decl += ["z", "z2", "lnm", "kfin", "res"] + ["q%d" % k for k in range(0, 10)]
    lines.append("  function ln_pos (x: float64) returns (y: float64)")
    lines.append("    var " + ", ".join(decl) + ": float64;")
    lines.append("    let")
    lines.append("      m0 = x;")
    lines.append("      k0 = 0.0;")
    for i in range(1, steps + 1):
        lines.append("      m%d = if m%d < 1.0 then m%d * 2.0 else m%d;" % (i, i - 1, i - 1, i - 1))
        lines.append("      k%d = if m%d < 1.0 then k%d - 1.0 else k%d;" % (i, i - 1, i - 1, i - 1))
    # optional halving if m >= 2
    lines.append("      lnm = if m%d >= 2.0 then m%d * 0.5 else m%d;" % (steps, steps, steps))
    lines.append("      kfin = if m%d >= 2.0 then k%d + 1.0 else k%d;" % (steps, steps, steps))
    lines.append("      z = (lnm - 1.0) / (lnm + 1.0);")
    lines.append("      z2 = z * z;")
    # Horner for 1 + z2/3 + ... + z2^9/19 (10 coefficients, highest power first)
    lines.append("      q9 = 1.0 / 19.0;")
    for k in range(8, -1, -1):
        lines.append("      q%d = 1.0 / %d.0 + z2 * q%d;" % (k, 2 * k + 1, k + 1))
    lines.append("      res = 2.0 * z * q0 + kfin * 0.6931471805599453;")
    lines.append("      y = res;")
    lines.append("    tel")
    lines.append("")
    return "\n".join(lines)


def root_node_v2():
    return r"""
  -- =====================================================================
  -- Root module v2: AI adaptive filter (non-safety online aid)
  --   1) causal CNN-LSTM ensemble + anomaly head -> repair (pass 1/2)
  --   2) deep ensemble -> (mu, confidence, sigma)
  --   3) closed-form noise-adaptive shrinkage layer (Eq. 3-4):
  --      w = clamp(theta . phi_t, 0, 1);  mu_tilde = w x + (1-w) mu
  --   4) conservative fallback gate: degraded when sigma > theta_safe,
  --      output then falls back to the base ensemble mu, else mu_tilde;
  --      consecutive degraded samples > MAX_HOLD raise escalate.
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
      weight: float64)
    var
      rawbuf: float64^5 last = (0.0)^5;
      started: bool last = false;
      dbuf: float64^32 last = (0.0)^32;
      prev_x: float64 last = 0.0;
      first: bool last = true;
      prev_held: int32 last = 0;

      p_rb: float64^5;
      v5, l5, v2s: float64^5;
      m0v1, m1v1, m2v1, m3v1, m4v1: float64;
      m0l1, m1l1, m2l1, m3l1, m4l1: float64;
      m0v2, m1v2, m2v2, m3v2, m4v2: float64;
      xn, xn2, mu1, p, med, repair_val: float64;
      mu, sigma, conf: float64;
      prev_started, p_first: bool;
      pdb: float64^32;
      px, dx, nu, nu1, didx, w, mt: float64;
      rep_f: float64;
      phi: float64^8;
      deg_in, low: bool;
      held_c: int32;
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

      -- noise proxy: 32-tap causal mean of |Delta x|, first sample contributes 0
      p_first = last'first;
      px = last'prev_x;
      pdb = last'dbuf;
      dx = if p_first then 0.0 else absf(raw_in - px);
      dbuf = pdb[1..31] @ [dx];
      prev_x = raw_in;
      first = false;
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

      -- stage 4: conservative fallback gate on sigma
      deg_in = sigma > THETA_SAFE;
      low = sigma > THETA_FLAG;
      held_c = if deg_in then (last'prev_held + 1) else 0;
      prev_held = held_c;
      estimate = mt;
      value = if deg_in then mu else mt;
      accepted = not deg_in;
      degraded = deg_in;
      held_steps = held_c;
      confidence = conf;
      uncertainty = sigma;
      low_confidence = low;
      anomaly_prob = p;
      escalate = held_c > MAX_HOLD;
      ensemble = mu;
      weight = w;
    tel
"""


def build_model(members, cal, cfg):
    parts = []
    parts.append("/* ------------------------------------------------------------------\n"
                 " * AIFilter.scade  -  AI adaptive filter module for SCADE Suite 2020 R2\n"
                 " * Generated by tools/gen_scade_model.py - DO NOT EDIT BY HAND.\n"
                 " *\n"
                 " * Pure SCADE Suite dataflow model (no imported code):\n"
                 " *   stage 1: 5 x causal 1DCNN-LSTM (Conv 7 -> Conv 5 -> LayerNorm ->\n"
                 " *            LSTM 32) with regression and anomaly heads; anomaly\n"
                 " *            repair uses a causal 5-point median blended with the\n"
                 " *            pass-1 ensemble prior;\n"
                 " *   stage 2: deep ensemble -> estimate, sample std sigma, confidence;\n"
                 " *   stage 3: sigma > theta_safe -> quarantine + hold last trusted\n"
                 " *            value, escalate after MAX_HOLD samples.\n"
                 " * ------------------------------------------------------------------ */\n")
    parts.append("package AIFilter\n")
    parts.append("  -- fixed normalisation / alarm-independent module constants")
    parts.append("  const X_MEAN: float64 = %s;" % num(0.45))
    parts.append("  const X_STD: float64 = %s;" % num(0.25))
    parts.append("  const ANOMALY_PROB: float64 = %s;" % num(0.20))
    parts.append("  const THETA_FLAG: float64 = %s;" % num(cal["theta_flag"]))
    parts.append("  const THETA_SAFE: float64 = %s;" % num(cal["theta_safe"]))
    parts.append("  const CAL_A: float64 = %s;" % num(cal["a"]))
    parts.append("  const CAL_B: float64 = %s;" % num(cal["b"]))
    parts.append("  const CAL_TOL: float64 = %s;" % num(cal["tol"]))
    parts.append("  const MAX_HOLD: int32 = %d;\n" % 40)
    parts.append("  -- v2 shrinkage layer: closed-form theta (8 features, Eq. 3-4)")
    parts.append("  const TH_SHRINK: float64^8 = %s;" % arr(cal["theta_shrink"]))
    parts.append("")
    for i, sd in enumerate(members):
        parts.append(pack_member(sd, i))
    parts.append(build_helpers())
    parts.append(STD_AND_CONF)
    parts.append(shrink_helpers())
    parts.append(matvec_defs())
    for i in range(len(members)):
        parts.append(member_node_exact(i))
    parts.append(root_node_v2())
    parts.append("end;\n")
    return "\n".join(parts)


def build_etp(root="AIFilter::AIFilter", filename="AIFilter.scade",
              project_name="AIFilter.etp"):
    """Build the project file from the SCADE 2020 ABC_N example project.

    The template keeps the full multi-configuration property set (SCADE
    refuses to resolve a root operator with callees if the configuration
    bookkeeping is stripped), we only rename the model/root references and
    reduce the model-folder roots to the generated .scade file.
    """
    tmpl = open(SCADE_EXAMPLE_ETP, encoding="utf-8").read()
    txt = (tmpl.replace("ABC_N::ABC_N", root)
               .replace("ABC_N.xscade", filename)
               .replace("ABC_N.err", "AIFilter.err")
               .replace("ABC_N.rtf", "AIFilter.rtf")
               .replace("ABC_N.etp", project_name))
    txt = re.sub(r"<roots>.*?</roots>",
                 '<roots>\n'
                 '\t\t<Folder id="13" extensions="scade;xscade" name="Model Files">\n'
                 '\t\t\t<elements>\n'
                 '\t\t\t\t<FileRef id="115" persistAs="%s"/>\n'
                 '\t\t\t</elements>\n'
                 '\t\t</Folder>\n'
                 '\t</roots>' % filename,
                 txt, flags=re.S)
    txt = re.sub(r"<configurations>.*?</configurations>",
                 '<configurations>\n'
                 '\t\t<Configuration id="36" name="Simulation"/>\n'
                 '\t</configurations>',
                 txt, flags=re.S)
    return txt


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    members = load_members(os.path.join(ART, "models"), 5)
    with open(os.path.join(ART, "calibration.json"), encoding="utf-8") as f:
        cal = json.load(f)
    with open(os.path.join(ART, "model_config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    model = build_model(members, cal, cfg)
    model_path = os.path.join(OUT_DIR, "AIFilter.scade")
    with open(model_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(model)
    etp = build_etp()
    with open(os.path.join(OUT_DIR, "AIFilter.etp"), "w", encoding="utf-8", newline="\n") as f:
        f.write(etp)
    np_ = sum(v.size for sd in members for v in sd.values())
    print("wrote %s (%.1f KB), parameters=%d" % (model_path, len(model) / 1024.0, np_))
    print("wrote %s (%.1f KB)" % (os.path.join(OUT_DIR, "AIFilter.etp"), len(etp) / 1024.0))


if __name__ == "__main__":
    main()
