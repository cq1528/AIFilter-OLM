"""PUR-1 public research-reactor dataset loader and run-level split utilities.

Source: Purdue University Reactor Number One (PUR-1) normalized time-series,
published with
  - Z. Dahm et al., "One-Class Anomaly Detection in Nuclear Reactor Time Series"
  - PRIMaL dataset (Zenodo 20496459) and GitHub repository
    https://github.com/zachdahm/Nuclear-data-TS-forecasting
File used: real_dataset_normalized.csv (200,000 samples, 8 signals, 39 runs;
``index`` restarts at every run boundary).

Analog channels used in this study:
  nfd-1-cps, nfd-1-cr, rr-position, ss1-position, ss2-position
(binary rod active-state flags are excluded from filtering).

The archive contains 186 rows with missing cells (sensor drop-out / missing
records); within a run they are forward-filled for the filter input and kept
in ``nan_mask`` for reporting.
"""
from __future__ import annotations

import csv
import os

import numpy as np

RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "data", "raw", "real_dataset_normalized.csv")

ANALOG = ["nfd-1-cps", "nfd-1-cr", "rr-position", "ss1-position", "ss2-position"]
# channels used for the quantitative benchmark (two sensor types:
# nuclear instrumentation neutron-flux channels + control-rod position)
EVAL_CHANNELS = ["nfd-1-cps", "nfd-1-cr", "rr-position"]


def _ffill(x):
    """Forward fill NaNs; leading NaNs are back-filled from the first finite."""
    x = np.asarray(x, dtype=np.float64).copy()
    nan = np.isnan(x)
    if not nan.any():
        return x, nan
    idx = np.where(~nan, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    y = x[idx]
    # leading NaNs: idx==0 points to x[0] which may itself be NaN
    if np.isnan(y[0]):
        first = np.flatnonzero(~nan)
        if len(first) == 0:
            return np.zeros_like(x), nan
        y[:first[0]] = x[first[0]]
    return y, nan


def load_runs(path=RAW):
    """Return list of dicts: {run, idx: int array, len, channels, nan}."""
    with open(path, encoding="utf-8-sig") as f:
        r = csv.reader(f)
        hdr = next(r)
        rows = [row for row in r]
    A = np.array([[float(c) if c.strip() != "" else np.nan for c in row]
                  for row in rows], dtype=np.float64)
    col = {c: hdr.index(c) for c in ANALOG}
    index = A[:, 0]
    breaks = np.flatnonzero(np.diff(index) != 1) + 1
    bounds = np.r_[0, breaks, len(index)]
    runs = []
    for k in range(len(bounds) - 1):
        s, e = bounds[k], bounds[k + 1]
        ch, nan = {}, {}
        for c in ANALOG:
            y, m = _ffill(A[s:e, col[c]])
            ch[c] = y
            nan[c] = m
        runs.append({"run": k, "idx": index[s:e], "len": e - s,
                     "channels": ch, "nan": nan})
    return runs


def run_table(runs):
    import pandas as pd
    rows = []
    for r in runs:
        d = {"run": r["run"], "len": r["len"]}
        for c in ANALOG:
            x = r["channels"][c]
            d[f"{c}_mean"] = float(x.mean())
            d[f"{c}_std"] = float(x.std())
            d[f"{c}_nan"] = int(r["nan"][c].sum())
        rows.append(d)
    return pd.DataFrame(rows)


def make_splits(runs, seed=0, n_test=8, n_cal=8):
    """Length-stratified run-level split (no sample leakage across splits).

    Runs are ordered by length; within each tercile the order is randomly
    permuted, then split systematically into test / calibration / train so
    that every split covers short, medium and long runs.
    """
    rng = np.random.default_rng(seed)
    order = np.argsort([r["len"] for r in runs], kind="mergesort")
    thirds = np.array_split(order, 3)
    perm = np.concatenate([rng.permutation(t) for t in thirds])
    n = len(perm)
    pos = np.floor((np.arange(n) + 0.5) * n_test / n).astype(int)
    test_pos = sorted(set(pos))[:n_test]
    test = set(perm[test_pos].tolist())
    rest = [r["run"] for r in runs if r["run"] not in test]
    pos2 = np.floor((np.arange(len(rest)) + 0.5) * n_cal / len(rest)).astype(int)
    cal_pos = sorted(set(pos2))[:n_cal]
    cal = set(np.array(rest)[cal_pos].tolist())
    train = [r["run"] for r in runs if r["run"] not in test and r["run"] not in cal]
    return {"train": sorted(train), "cal": sorted(cal), "test": sorted(test)}


if __name__ == "__main__":
    runs = load_runs()
    print("runs:", len(runs), "total samples:", sum(r["len"] for r in runs))
    for s in range(3):
        sp = make_splits(runs, s)
        print("seed", s, {k: len(v) for k, v in sp.items()},
              "test_len", sum(runs[i]["len"] for i in sp["test"]))
    print(run_table(runs).head(10).to_string())
