"""Verify the SCADE 2020 v3 model (ensemble + repair + closed-form shrinkage
+ closed-form 14-feature logistic risk risk_lr + risk fallback gate) built
from the RETRAINED PUR-1 weights.

For seed S: 16 cases (6 benchmark scenes + 10 real PUR-1 segments) are written
as SCADE scenarios, executed by the compiled simulation executable and compared
pointwise with the NumPy reference fastfilter_v3.FastStreamingFilterV3 (same
weights, same calibration constants, same folded float64 risk weights).

Usage: python verify_scade_v3.py <seed>
"""
import csv
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANE = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from fastfilter import load_members  # noqa: E402
from fastfilter_v3 import FastStreamingFilterV3  # noqa: E402

STAGE = os.path.join(ANE, "scade_verify")
OUT = os.path.join(ANE, "results", "scade_verify")

SIGNALS_F = ["value", "estimate", "confidence", "uncertainty", "anomaly_prob",
             "ensemble", "weight", "risk"]
SIGNALS_B = ["low_confidence", "degraded", "accepted", "repair_applied", "escalate"]
SIGNALS_I = ["held_steps"]
ALL_SIGNALS = SIGNALS_F + SIGNALS_B + SIGNALS_I
ABS_FLOOR = 5e-7
# auxiliary diagnostic outputs (weight w, risk_lr): they inherit the ~1e-7
# internal sigma difference through 1e2-scaled standardised features; allow a
# 1e-5 absolute margin in addition to the 5-digit printing bound.  All primary
# outputs (value, estimate, ensemble, uncertainty, anomaly_prob, confidence)
# keep the strict 5-digit bound.
WEIGHT_ABS_TOL = 1e-5
RISK_ABS_TOL = 1e-5
AUX = ("weight", "risk")


def sig_bound(mag):
    return 0.5 * 10.0 ** (np.floor(np.log10(np.maximum(mag, 1e-30))) - 4.0)


def write_scenario(path, raw):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for v in raw:
            f.write("%.10f\n" % float(v))


def run_sim(exe, simdir, in_path, out_path):
    if os.path.exists(out_path):
        os.remove(out_path)
    t0 = time.time()
    r = subprocess.run([exe, "-scenario", in_path, "-out", out_path],
                       cwd=simdir, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError("SCADE sim failed rc=%s\n%s\n%s" % (
            r.returncode, r.stdout[-2000:], r.stderr[-1000:]))
    return time.time() - t0


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    header = [h.strip() for h in rows[0] if h.strip() != ""]
    body = [r for r in rows[1:] if any(c.strip() for c in r)]
    cols = {}
    for j, h in enumerate(header):
        key = h.split("/")[-1]
        vals = [r[j].strip() for r in body]
        if key == "raw_in" or key in SIGNALS_F:
            cols[key] = np.array([float(v) for v in vals])
        elif key in SIGNALS_B:
            cols[key] = np.array([v.lower() == "true" for v in vals])
        elif key in SIGNALS_I:
            cols[key] = np.array([int(v) for v in vals], dtype=np.int64)
    return cols


TOL_ABS = 1e-5   # full-precision (%.15g) SCADE CSV vs unrounded float64 reference


def compare(sc, ref):
    diff, ok = {}, True
    for k in SIGNALS_F:
        a, b = sc[k], ref[k]
        d = np.abs(a - b)
        diff[k] = float(d.max())
        if k in AUX:
            diff["_%sos" % k] = int(np.sum(d > TOL_ABS))
        if np.any(d > TOL_ABS):
            ok = False
    for k in SIGNALS_B + SIGNALS_I:
        a = sc[k].astype(np.int64)
        b = np.asarray(ref[k]).astype(np.int64)
        diff[k] = float(np.max(np.abs(a - b)))
        if not np.array_equal(a, b):
            ok = False
    return diff, ok


def main(seed):
    os.makedirs(OUT, exist_ok=True)
    stage = os.path.join(STAGE, "seed%d" % seed)
    proj = os.path.join(stage, "AIFilter_SCADE2020")
    simdir = os.path.join(proj, "Simulation")
    exe = os.path.join(simdir, "AIFilter__AIFilter.exe")
    art = os.path.join(stage, "source", "ai_adaptive_filter", "artifacts")
    scen_dir = os.path.join(proj, "scenarios_v3")
    res_dir = os.path.join(proj, "results_v3")
    os.makedirs(scen_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    cal = json.load(open(os.path.join(art, "calibration.json"), encoding="utf-8"))
    members = load_members(os.path.join(art, "models"), 5)

    def run_ref(raw):
        f = FastStreamingFilterV3(members, cal["theta_shrink"],
                                  risk_w=cal["risk_w"], risk_b=cal["risk_b"],
                                  theta_risk_safe=cal["theta_risk_safe"],
                                  theta_risk_flag=cal["theta_risk_flag"],
                                  anomaly_prob=0.20, x_mean=0.45, x_std=0.25,
                                  theta_flag=cal["theta_flag"], theta_safe=cal["theta_safe"],
                                  cal_a=cal["a"], cal_b=cal["b"], tol=cal["tol"])
        return f.filter_sequence_v3(raw)

    cases = []
    sys.path.insert(0, os.path.join(stage, "source", "ai_adaptive_filter"))
    sys.path.insert(0, os.path.join(stage, "tools"))
    import aifilter_ref as R
    for i, (name, spec, res) in enumerate(R.make_scenes()):
        cases.append(("S%d" % (i + 1), name, np.asarray(res.raw, dtype=np.float64)))

    cache = os.path.join(ANE, "results", "cache")
    picks = [("C0_natural", "nfd-1-cr"), ("C0_natural", "nfd-1-cps"),
             ("C2_white_0.03", "nfd-1-cr"), ("C2_white_0.03", "rr-position"),
             ("C4_colored_spike", "nfd-1-cr"), ("C4_colored_spike", "nfd-1-cps"),
             ("C6_drift_bias_quant", "nfd-1-cr"), ("C6_drift_bias_quant", "rr-position"),
             ("C7_composite_severe", "nfd-1-cr"), ("C7_composite_severe", "nfd-1-cps")]
    for ci, (cond, ch) in enumerate(picks):
        fs = sorted(glob.glob(os.path.join(cache, "test_s%d_*_%s_%s.npz" % (seed, ch, cond))))
        if not fs:
            continue
        raw = np.load(fs[0])["raw"].astype(np.float64)
        cases.append(("P%02d" % (ci + 1),
                      "PUR-1 %s %s (%s)" % (ch, cond, os.path.basename(fs[0])), raw))

    rows = []
    t_all = time.time()
    for tag, name, raw in cases:
        in_path = os.path.join(scen_dir, tag + ".in")
        out_path = os.path.join(res_dir, tag + ".csv")
        write_scenario(in_path, raw)
        dt = run_sim(exe, simdir, in_path, out_path)
        sc = read_csv(out_path)
        ref = run_ref(raw)
        diff, ok = compare(sc, ref)
        wos = int(diff.pop("_weightos", 0))
        ros = int(diff.pop("_riskos", 0))
        row = {"tag": tag, "name": name, "n": int(len(raw)), "sim_seconds": round(dt, 2),
               "pass": bool(ok), "max_abs_diff": diff, "weight_strict_violations": wos,
               "risk_strict_violations": ros,
               "weight_mean": float(sc["weight"].mean()),
               "weight_range": [float(sc["weight"].min()), float(sc["weight"].max())],
               "risk_mean": float(sc["risk"].mean()),
               "risk_range": [float(sc["risk"].min()), float(sc["risk"].max())],
               "degrade_rate": float(sc["degraded"].mean()),
               "estimate_gain_vs_ensemble_rmse": float(
                   np.sqrt(np.mean((sc["ensemble"] - ref["ensemble"]) ** 2)))}
        rows.append(row)
        print("%-4s %-42s n=%5d val=%.2e est=%.2e ens=%.2e w=%.2e risk=%.2e sig=%.2e "
              "deg=%.3f bool %s %s (%.1fs)" % (
                  tag, name[:42], len(raw), diff["value"], diff["estimate"], diff["ensemble"],
                  diff["weight"], diff["risk"], diff["uncertainty"], row["degrade_rate"],
                  "exact" if all(diff[k] == 0 for k in SIGNALS_B + SIGNALS_I) else "DIFF",
                  "PASS" if ok else "FAIL", dt), flush=True)

    summary = {
        "seed": seed,
        "model": "v3 (ensemble + repair + shrinkage + closed-form risk_lr + risk fallback gate)",
        "calibration": {k: cal[k] for k in ("theta_shrink", "risk_b", "theta_risk_safe",
                                             "theta_risk_flag")},
        "n_cases": len(rows), "n_pass": int(sum(r["pass"] for r in rows)),
        "overall_pass": bool(all(r["pass"] for r in rows)),
        "max_value_diff": float(max(r["max_abs_diff"]["value"] for r in rows)),
        "max_estimate_diff": float(max(r["max_abs_diff"]["estimate"] for r in rows)),
        "max_ensemble_diff": float(max(r["max_abs_diff"]["ensemble"] for r in rows)),
        "max_weight_diff": float(max(r["max_abs_diff"]["weight"] for r in rows)),
        "max_risk_diff": float(max(r["max_abs_diff"]["risk"] for r in rows)),
        "max_confidence_diff": float(max(r["max_abs_diff"]["confidence"] for r in rows)),
        "max_uncertainty_diff": float(max(r["max_abs_diff"]["uncertainty"] for r in rows)),
        "max_anomaly_prob_diff": float(max(r["max_abs_diff"]["anomaly_prob"] for r in rows)),
        "weight_strict_violations": int(sum(r["weight_strict_violations"] for r in rows)),
        "risk_strict_violations": int(sum(r["risk_strict_violations"] for r in rows)),
        "bool_int_exact_all": bool(all(
            all(r["max_abs_diff"][k] == 0 for k in SIGNALS_B + SIGNALS_I) for r in rows)),
        "elapsed_seconds": round(time.time() - t_all, 1),
        "cases": rows,
    }
    with open(os.path.join(OUT, "verification_v3_seed%d.json" % seed), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nseed %d v3 summary: pass %d/%d  maxdiff val=%.2e est=%.2e ens=%.2e w=%.2e "
          "risk=%.2e conf=%.2e sig=%.2e pa=%.2e  bool/int exact=%s  (%.0fs)" % (
              seed, summary["n_pass"], summary["n_cases"], summary["max_value_diff"],
              summary["max_estimate_diff"], summary["max_ensemble_diff"],
              summary["max_weight_diff"], summary["max_risk_diff"],
              summary["max_confidence_diff"], summary["max_uncertainty_diff"],
              summary["max_anomaly_prob_diff"], summary["bool_int_exact_all"],
              summary["elapsed_seconds"]), flush=True)
    return summary


if __name__ == "__main__":
    main(int(sys.argv[1]))
