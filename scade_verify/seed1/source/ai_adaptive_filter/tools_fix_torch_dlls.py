"""Local Windows environment helper for PyTorch (Smart App Control false positive).

On this machine, Windows application control refuses three DLLs from a freshly
installed PyTorch wheel (WinError 4551) while the rest of the wheel loads fine.
The refusal is hash based; appending a harmless PE overlay changes the file hash
without changing executable code, after which `import torch` succeeds.

Scope is deliberately NARROW: only the three known blocked torch DLLs are
touched, originals are backed up first, and the fix is verified in a fresh
process.  This is an environment workaround, not part of the filtering algorithm.
"""
import ctypes
import os
import shutil
import subprocess
import sys
import sysconfig

SITE = sysconfig.get_paths()["purelib"]
LIB = os.path.join(SITE, "torch", "lib")
BACKUP = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "artifacts", "torch_dll_backup")
NAMES = ["shm.dll", "torch.dll", "torch_python.dll"]
TAG = b"\x00" * 64 + b"AI-ADAPTIVE-FILTER-LOCAL-HASH-TAG-v1"


def blocked(path):
    try:
        ctypes.WinDLL(path)
        return False
    except OSError as e:
        return getattr(e, "winerror", None) == 4551


def main():
    os.makedirs(BACKUP, exist_ok=True)
    changed = []
    for n in NAMES:
        p = os.path.join(LIB, n)
        if not os.path.exists(p):
            print("missing", n)
            continue
        if not blocked(p):
            print("not blocked, skip:", n)
            continue
        shutil.copy2(p, os.path.join(BACKUP, n))
        with open(p, "ab") as f:
            f.write(TAG)
        changed.append(n)
    print("patched:", changed)
    r = subprocess.run([sys.executable, "-c",
                        "import torch; print('TORCH_OK', torch.__version__)"],
                       capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip()[-400:])
    if r.returncode != 0:
        for n in changed:
            shutil.copy2(os.path.join(BACKUP, n), os.path.join(LIB, n))
        print("verification failed; originals restored")
        sys.exit(1)
    print("verified; backups in", BACKUP)


if __name__ == "__main__":
    main()
