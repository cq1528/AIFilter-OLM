"""Check and build the SCADE 2020 AIFilter project (Simulation configuration).

Steps:
  1. SCADE.exe -check <etp> Simulation
  2. SCADE.exe -code  <etp> -conf Simulation -sim -all  -> Simulation/AIFilter__AIFilter.exe

SCADE executable lookup order:
  env SCADE_EXE -> default install path of SCADE 2020 R2.

Usage: python tools/build_scade.py
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.join(ROOT, "AIFilter_SCADE2020")
ETP = os.path.join(PROJ, "AIFilter.etp")
DEFAULT_SCADE = r"C:\Program Files\ANSYS Inc\v202\SCADE\SCADE\bin\SCADE.exe"


def find_scade():
    cand = [os.environ.get("SCADE_EXE"), DEFAULT_SCADE]
    for c in cand:
        if c and os.path.exists(c):
            return c
    raise SystemExit("SCADE.exe not found. Set env SCADE_EXE to your SCADE 2020 SCADE.exe")


def main():
    scade = find_scade()
    print("SCADE:", scade)
    r = subprocess.run([scade, "-check", ETP, "Simulation"], cwd=PROJ,
                       capture_output=True, text=True, timeout=1800)
    log = (r.stdout or "") + (r.stderr or "")
    tail = [l for l in log.splitlines() if "Checker ends" in l or "error" in l.lower()]
    print("check:", " | ".join(tail[-3:]) if tail else log[-500:])
    err_path = os.path.join(PROJ, "AIFilter.err")
    if os.path.exists(err_path):
        err = open(err_path, encoding="utf-8", errors="replace").read()
        if re.search(r"Error", err):
            print(err[:3000])
            sys.exit(1)
    r = subprocess.run([scade, "-code", ETP, "-conf", "Simulation", "-sim", "-all"],
                       cwd=PROJ, capture_output=True, text=True, timeout=3600)
    blog = os.path.join(PROJ, "build.log")
    with open(blog, "w", encoding="utf-8") as f:
        f.write((r.stdout or "") + (r.stderr or ""))
    exe = os.path.join(PROJ, "Simulation", "AIFilter__AIFilter.exe")
    ok = os.path.exists(exe) and "No error was found" in (r.stdout or "")
    print("code: %s -> %s" % ("OK" if ok else "see build.log", exe))
    if not ok:
        print((r.stdout or "")[-2000:])
        sys.exit(1)


if __name__ == "__main__":
    main()
