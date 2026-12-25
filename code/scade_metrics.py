"""Measure code size, static memory sections and host-side execution time of
the SCADE-generated model (seed 0, plus code sizes for seeds 1-2)."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STAGE = os.path.join(ROOT, "scade_verify")
OUT = os.path.join(ROOT, "results", "scade_metrics.json")


def pe_sections(path):
    b = open(path, "rb").read()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    nsec = struct.unpack_from("<H", b, pe + 6)[0]
    opt = struct.unpack_from("<H", b, pe + 20)[0]
    sec = pe + 24 + opt
    out = {}
    for i in range(nsec):
        o = sec + i * 40
        name = b[o:o + 8].rstrip(b"\0").decode("latin1")
        vsize, va, rsize, rptr = struct.unpack_from("<IIII", b, o + 8)
        flags = struct.unpack_from("<I", b, o + 36)[0]
        out[name] = {"vsize": int(vsize), "raw": int(rsize), "flags": int(flags)}
    return len(b), out


def c_code_stats(proj):
    sim = os.path.join(proj, "Simulation")
    files = [f for f in os.listdir(sim) if f.endswith((".c", ".h")) and os.path.isfile(os.path.join(sim, f))]
    tot_lines = tot_bytes = 0
    core_files = ("AIFilter_AIFilter.c", "AIFilter_AIFilter.h", "AIFilter_type.c", "AIFilter_type.h",
                  "AIFilter_mapping.c", "AIFilter_mapping.h", "AIFilter_interface.c", "AIFilter_interface.h")
    core_lines = core_bytes = 0
    for f in files:
        p = os.path.join(sim, f)
        b = open(p, "rb").read()
        n = b.count(b"\n")
        tot_lines += n; tot_bytes += len(b)
        if f in core_files or (f.startswith("M") and "_AIFilter." in f):
            core_lines += n; core_bytes += len(b)
    return {"files": len(files), "total_lines": tot_lines, "total_bytes": tot_bytes,
            "core_files": len([f for f in files if f in core_files or (f.startswith("M") and "_AIFilter." in f)]),
            "core_lines": core_lines, "core_bytes": core_bytes}


def measure_time(seed=0, lengths=(300, 900, 1800, 3289), repeats=3):
    proj = os.path.join(STAGE, f"seed{seed}", "AIFilter_SCADE2020")
    sim = os.path.join(proj, "Simulation")
    exe = os.path.join(sim, "AIFilter__AIFilter.exe")
    src = os.path.join(proj, "scenarios", "P01.in")
    lines = open(src).read().strip().splitlines()
    tmp = os.path.join(ROOT, "results", "_scade_timing")
    os.makedirs(tmp, exist_ok=True)
    rows = []
    for n in lengths:
        p_in = os.path.join(tmp, f"in_{n}.in")
        p_out = os.path.join(tmp, f"out_{n}.csv")
        with open(p_in, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines[:n]) + "\n")
        ts = []
        for r in range(repeats):
            if os.path.exists(p_out):
                os.remove(p_out)
            t0 = time.perf_counter()
            rc = subprocess.run([exe, "-scenario", p_in, "-out", p_out], cwd=sim,
                                capture_output=True, timeout=600)
            ts.append(time.perf_counter() - t0)
            if rc.returncode != 0:
                raise RuntimeError("sim failed: %s" % rc.stderr[-500:])
        rows.append({"n": n, "mean_s": float(np.mean(ts)), "std_s": float(np.std(ts, ddof=1)),
                     "repeats": repeats})
        print(f"n={n}: {np.mean(ts):.4f}s ± {np.std(ts, ddof=1):.4f}", flush=True)
    ns = np.array([r["n"] for r in rows], float)
    ys = np.array([r["mean_s"] for r in rows], float)
    b, a = np.polyfit(ns, ys, 1)
    res = ys - (a + b * ns)
    return {"runs": rows, "slope_ms_per_step": float(b * 1000.0),
            "intercept_ms": float(a * 1000.0),
            "fit_r2": float(1 - np.sum(res ** 2) / max(np.sum((ys - ys.mean()) ** 2), 1e-18))}


def main():
    res = {}
    for s in (0, 1, 2):
        proj = os.path.join(STAGE, f"seed{s}", "AIFilter_SCADE2020")
        res[f"seed{s}"] = {
            "c_code": c_code_stats(proj),
            "exe": dict(zip(("size", "sections"), pe_sections(os.path.join(proj, "Simulation", "AIFilter__AIFilter.exe")))),
            "dll": dict(zip(("size", "sections"), pe_sections(os.path.join(proj, "Simulation", "AIFilter__AIFilter.dll")))),
        }
    res["timing_seed0"] = measure_time(0)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    for s in (0, 1, 2):
        r = res[f"seed{s}"]
        print(f"seed{s} C files={r['c_code']['files']} lines={r['c_code']['total_lines']} "
              f"bytes={r['c_code']['total_bytes']} core_lines={r['c_code']['core_lines']} "
              f"exe={r['exe']['size']}B dll={r['dll']['size']}B")
    print("timing:", {k: round(v, 4) if isinstance(v, float) else "" for k, v in res["timing_seed0"].items()})


if __name__ == "__main__":
    main()
