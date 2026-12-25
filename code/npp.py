"""Dataset loader and run-level splits for the lumped-parameter PWR simulator."""
from __future__ import annotations
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "npp_sim")
CHANNELS = ["power", "tavg", "pzr_press", "pzr_level", "sg_level", "rcs_flow"]
EVAL_CHANNELS = CHANNELS[:]   # all six instrument channels
TYPE_LABEL = {
    "steady": "S0 稳态", "load_up": "S1 升功率", "load_down": "S2 降功率",
    "trip": "S3 停堆", "loca_small": "S4 小破口 LOCA", "loca_large": "S5 大破口 LOCA",
    "loss_feedwater": "S6 丧失给水", "sgtr": "S7 蒸汽发生器传热管破裂",
}


def load_runs():
    d = np.load(os.path.join(DATA, "npp_transients.npz"))
    t = d["t"].astype(np.float64); phys = d["phys"].astype(np.float64)
    z = d["z"].astype(np.float64)
    meta = json.load(open(os.path.join(DATA, "npp_meta.json"), encoding="utf-8"))
    runs = []
    for m in meta["runs"]:
        i = m["run"]
        runs.append({"run": i, "type": m["type"], "rep": m["rep"], "params": m["params"],
                     "len": int(len(t)), "t": t, "phys": phys[i], "z": z[i],
                     "channels": {c: z[i, :, j].copy() for j, c in enumerate(CHANNELS)}})
    return runs


def make_splits(runs, seed=0):
    """Stratified by transient type: per type 3 train / 1 cal / 1 test."""
    rng = np.random.default_rng(1000 + seed)
    train, cal, test = [], [], []
    types = sorted(set(r["type"] for r in runs))
    for tp in types:
        idx = np.array([r["run"] for r in runs if r["type"] == tp])
        perm = rng.permutation(idx)
        test.append(int(perm[0])); cal.append(int(perm[1])); train.extend(int(v) for v in perm[2:])
    return {"train": sorted(train), "cal": sorted(cal), "test": sorted(test)}


if __name__ == "__main__":
    runs = load_runs()
    print("runs", len(runs), "n", runs[0]["len"], "channels", CHANNELS)
    for s in range(3):
        sp = make_splits(runs, s)
        print("seed", s, {k: len(v) for k, v in sp.items()},
              "test types", [runs[i]["type"] for i in sp["test"]])
