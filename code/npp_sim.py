"""Lumped-parameter PWR transient simulator for instrument-channel studies.

This is a *simplified, non-licensing* lumped-parameter model generating
physically plausible transient trajectories at 10 Hz for six instrument
channels:

    power      nuclear power (fraction of nominal, 0..1.2)
    tavg       primary average coolant temperature (degC)
    pzr_press  pressurizer pressure (MPa)
    pzr_level  pressurizer level (% of span)
    sg_level   steam-generator downcomer level (%)
    rcs_flow   primary coolant flow (fraction of nominal)

Model structure (all states integrated with explicit Euler at dt=0.1 s):
  * prescribed manoeuvre program n(t) (steady, load ramp, trip/scram,
    small/large break, loss of feedwater, SG tube rupture);
  * two-node primary/secondary thermal balance with coolant heat capacity
    C_c and SG/secondary heat capacity C_sg;
  * pressurizer pressure from coolant temperature (compression/expansion)
    minus an inventory-deficit term; pressurizer level from thermal
    expansion minus break/leak flow;
  * SG level from feedwater-minus-steam mass balance, with heat-transfer
    degradation at low level (boiler dry-out);
  * optional faults are NOT included in the reference; they are injected
    on top of the noisy observation by the evaluation code.

The intent is to provide transient *shapes* (ramps, steps, scram, blowdown)
with known noise-free references for control-room-like signal processing
studies, not to replace a full-scope plant simulator.
"""
from __future__ import annotations

import json
import os
import numpy as np

FS = 10.0
DT = 1.0 / FS
T_END = 120.0
N = int(round(T_END * FS))
CHANNELS = ["power", "tavg", "pzr_press", "pzr_level", "sg_level", "rcs_flow"]
# physical span used to normalise each channel to [0,1]
SPAN = {
    "power": (0.0, 1.2),
    "tavg": (280.0, 330.0),
    "pzr_press": (5.0, 17.0),
    "pzr_level": (0.0, 100.0),
    "sg_level": (0.0, 100.0),
    "rcs_flow": (0.0, 1.2),
}
P0_MW = 3000.0
C_C = 1200.0      # MJ/degC primary coolant lumped heat capacity
C_SG = 1500.0     # MJ/degC secondary/SG lumped heat capacity
U_SG = 100.0      # MW/degC nominal primary-to-secondary conductance
K_STEAM = 3000.0 / 230.0   # MW/degC steam heat removal scale (full-load match) (Tsg - Tcond)
T_COND = 50.0
T_INIT = 310.0
# pressurizer: controlled at 15.5 MPa; deviations driven by coolant
# temperature (expansion/contraction) and inventory deficit, with a 20 s
# heater/spray control lag.
P_NOM = 15.5
P_TAU = 20.0
P_K_T = 0.06          # MPa per degC of Tc deviation
P_K_L = 0.012         # MPa per % level above initial (expansion)
P_K_DEF = 0.05        # MPa per % level deficit (inventory loss)
P_LEVEL_SLOPE = 0.7   # % level per degC of coolant temperature


def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _program(kind, t, p):
    """Return (power fraction n, steam-flow fraction, feedwater flow,
    break/leak loss rate in %/s, SGTR leak in %/s)."""
    n = np.ones_like(t)
    f_steam = np.ones_like(t)
    f_fw = np.ones_like(t)
    loss = np.zeros_like(t)      # primary inventory loss, %/s
    sgtr = np.zeros_like(t)      # primary-to-secondary leak, %/s
    if kind == "steady":
        n[:] = p["p0"]
        f_steam[:] = p["p0"]
        f_fw[:] = p["p0"]
    elif kind == "load_up":
        t0, dur, p1 = p["t0"], p["dur"], p["p1"]
        s = _smoothstep((t - t0) / dur)
        n = p["p0"] + (p1 - p["p0"]) * s
        f_steam = 0.5 * (p["p0"] + p1) - 0.5 * (p1 - p["p0"]) * np.cos(np.pi * np.clip((t - (t0 + dur)) / 25.0, 0, 1)) * 0 + (n - p["p0"])  # follows n
        f_steam = n.copy()
        f_fw = n.copy()
    elif kind == "load_down":
        t0, dur, p1 = p["t0"], p["dur"], p["p1"]
        s = _smoothstep((t - t0) / dur)
        n = p["p0"] + (p1 - p["p0"]) * s
        f_steam = n.copy()
        f_fw = n.copy()
    elif kind == "trip":
        t0, tau = p["t0"], p["tau"]
        drop = np.where(t >= t0, 0.065 + (p["p0"] - 0.065) * np.exp(-(t - t0) / tau), p["p0"])
        n = drop
        f_steam = np.where(t >= t0, 0.035, p["p0"])
        f_fw = np.where(t >= t0, 0.03, p["p0"])
    elif kind in ("loca_small", "loca_large"):
        t0 = p["t0"]
        rate = p["break"]           # %/s
        n_pre = p["p0"]
        # reactor trip on low pressurizer pressure (or shortly after break)
        # prescribed here: scram at t0 + p["t_trip"]
        t_trip = t0 + p["t_trip"]
        n = np.where(t >= t_trip, 0.065 + (n_pre - 0.065) * np.exp(-(t - t_trip) / p["tau"]), n_pre)
        f_steam = np.where(t >= t_trip, 0.05, n_pre)
        f_fw = np.where(t >= t_trip, 0.05, n_pre)
        loss = np.where(t >= t0, rate, 0.0)
        # break discharge also removes primary energy (enthalpy loss)
    elif kind == "loss_feedwater":
        t0 = p["t0"]
        f_fw = np.where(t >= t0, 0.0, p["p0"])
        f_steam = np.where(t >= t0, p["p0"], p["p0"])
        # scram when Tavg exceeds high trip setpoint (implemented in loop):
        # store a flag via p; handled below after integration is awkward, so
        # approximate prescribed trip time t_trip
        t_trip = p.get("t_trip", None)
        if t_trip is not None:
            n = np.where(t >= t_trip, 0.065 + (p["p0"] - 0.065) * np.exp(-(t - t_trip) / p["tau"]), p["p0"])
            f_steam = np.where(t >= t_trip, 0.04, p["p0"])
    elif kind == "sgtr":
        t0 = p["t0"]
        sgtr = np.where(t >= t0, p["leak"], 0.0)
        t_trip = t0 + p["t_trip"]
        n = np.where(t >= t_trip, 0.065 + (p["p0"] - 0.065) * np.exp(-(t - t_trip) / p["tau"]), p["p0"])
        f_steam = np.where(t >= t_trip, 0.05, p["p0"])
        f_fw = np.where(t >= t_trip, 0.05, p["p0"])
    return n, f_steam, f_fw, loss, sgtr


def simulate(kind, params, seed=0):
    """Simulate one run, return physical channel array (n_samples, 6)."""
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FS
    p = dict(params)
    n, f_steam, f_fw, loss, sgtr = _program(kind, t, p)
    p0 = p.get("p0", 1.0)
    Tc = 280.0 + 30.0 * p0
    Tsg = 280.0
    Lp = 55.0 + 0.0 * p0
    Lsg = 60.0
    Tc_init, Lp_init = Tc, Lp
    Pp = P_NOM
    out = np.empty((N, len(CHANNELS)))
    # break discharge energy removal: Q_break = c * break_rate * Lp/60
    for i in range(N):
        # primary->secondary heat transfer, degraded at low SG level
        f_lvl = np.clip((Lsg - 5.0) / 25.0, 0.10, 1.0)
        W = 1.0
        q_sg = U_SG * (W ** 0.8) * f_lvl * (Tc - Tsg)
        # steam-side heat removal (safety valves/bypass open if Tsg high)
        q_st = K_STEAM * max(f_steam[i], 0.035) * max(Tsg - T_COND, 0.0)
        # break discharge removes energy (flashing) proportional to break rate
        q_br = 55.0 * loss[i] * max(Lp, 5.0) / 55.0 if loss[i] > 0 else 0.0
        # secondary/steam-generator energy (leak adds energy to SG)
        dTsg = (q_sg + 12.0 * sgtr[i] * (Tc - Tsg) * 0.25 - q_st) / C_SG
        dTc = (P0_MW * n[i] - q_sg - q_br) / C_C
        # SG level: feedwater minus steam (mass) + SGTR leak inflow
        dLsg = 1.4 * (f_fw[i] - max(f_steam[i], 0.02)) + 0.5 * sgtr[i]
        # pressurizer level: expansion tracking Tc + leak/break inventory loss
        dLp = P_LEVEL_SLOPE * dTc - loss[i] - sgtr[i]
        Tsg += DT * dTsg
        Tc += DT * dTc
        Lsg = np.clip(Lsg + DT * dLsg, 0.0, 100.0)
        Lp = np.clip(Lp + DT * dLp, 0.0, 100.0)
        # pressurizer pressure: heater/spray-controlled nominal 15.5 MPa,
        # equilibrium shifts with temperature deviation and level (inventory)
        P_bal = (P_NOM + P_K_T * (Tc - Tc_init)
                 + P_K_L * max(0.0, Lp - Lp_init)
                 - P_K_DEF * max(0.0, Lp_init - Lp))
        dPp = (P_bal - Pp) / P_TAU
        Pp = float(np.clip(Pp + DT * dPp, 4.0, 17.5))
        w0 = 1.0
        if kind == "trip" or kind == "sgtr":
            w0 = 1.0 - 0.25 * min(1.0, max(0.0, (t[i] - p.get("t0", 20.0)) / 40.0))
        elif kind == "loca_large":
            w0 = 1.0 - 0.55 * min(1.0, max(0.0, (t[i] - p.get("t0", 20.0)) / 20.0))
        elif kind == "loss_feedwater":
            tt = p.get("t_trip", 1e9)
            w0 = 1.0 - 0.20 * min(1.0, max(0.0, (t[i] - tt) / 40.0))
        out[i] = [n[i], Tc, Pp, Lp, Lsg, w0]
    return t, out


def normalise(phys):
    z = np.empty_like(phys)
    for j, c in enumerate(CHANNELS):
        lo, hi = SPAN[c]
        z[:, j] = (phys[:, j] - lo) / (hi - lo)
    return z


DEFAULT = {
    "steady": dict(p0=1.0),
    "load_up": dict(p0=0.30, p1=1.0, t0=10.0, dur=40.0),
    "load_down": dict(p0=1.0, p1=0.30, t0=10.0, dur=40.0),
    "trip": dict(p0=1.0, t0=25.0, tau=0.9),
    "loca_small": dict(p0=1.0, t0=20.0, break_=None, break_rate=0.9, t_trip=12.0, tau=1.2),
    "loca_large": dict(p0=1.0, t0=20.0, break_rate=2.4, t_trip=3.0, tau=1.2),
    "loss_feedwater": dict(p0=1.0, t0=15.0, t_trip=48.0, tau=1.2),
    "sgtr": dict(p0=1.0, t0=20.0, leak=0.45, t_trip=25.0, tau=1.2),
}
# fix key typo in loca_small default and map break_rate -> break
DEFAULT["loca_small"].pop("break_", None)
TYPES = list(DEFAULT.keys())


def run_params(kind, rng):
    p = dict(DEFAULT[kind])
    if kind == "steady":
        p["p0"] = float(rng.uniform(0.85, 1.0))
    elif kind == "load_up":
        p["p0"] = float(rng.uniform(0.20, 0.35)); p["t0"] = float(rng.uniform(8, 16)); p["dur"] = float(rng.uniform(35, 50))
    elif kind == "load_down":
        p["p1"] = float(rng.uniform(0.25, 0.40)); p["t0"] = float(rng.uniform(8, 16)); p["dur"] = float(rng.uniform(35, 50))
    elif kind == "trip":
        p["t0"] = float(rng.uniform(20, 35))
    elif kind == "loca_small":
        p["t0"] = float(rng.uniform(15, 25)); p["break_rate"] = float(rng.uniform(0.7, 1.2)); p["t_trip"] = float(rng.uniform(8, 16))
    elif kind == "loca_large":
        p["t0"] = float(rng.uniform(15, 25)); p["break_rate"] = float(rng.uniform(2.0, 3.0)); p["t_trip"] = float(rng.uniform(2, 5))
    elif kind == "loss_feedwater":
        p["t0"] = float(rng.uniform(12, 20)); p["t_trip"] = p["t0"] + float(rng.uniform(28, 38))
    elif kind == "sgtr":
        p["t0"] = float(rng.uniform(15, 25)); p["leak"] = float(rng.uniform(0.35, 0.60)); p["t_trip"] = p["t0"] + float(rng.uniform(18, 28))
    # map break rate key expected by _program
    if "break_rate" in p:
        p["break"] = p.pop("break_rate")
    return p


def build_dataset(n_per_type=5, seed=20261221, out_dir=None):
    rng = np.random.default_rng(seed)
    runs = []
    for kind in TYPES:
        for k in range(n_per_type):
            p = run_params(kind, rng)
            t, phys = simulate(kind, p, seed=int(rng.integers(1e9)))
            z = normalise(phys)
            runs.append({"run": len(runs), "type": kind, "rep": k, "params": p,
                         "t": t.astype(np.float32), "phys": phys.astype(np.float32),
                         "z": z.astype(np.float32)})
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "npp_transients.npz"),
                            t=runs[0]["t"], phys=np.stack([r["phys"] for r in runs]),
                            z=np.stack([r["z"] for r in runs]))
        meta = [{"run": r["run"], "type": r["type"], "rep": r["rep"], "params": r["params"]} for r in runs]
        with open(os.path.join(out_dir, "npp_meta.json"), "w", encoding="utf-8") as f:
            json.dump({"channels": CHANNELS, "span": SPAN, "fs": FS, "n": N,
                       "types": TYPES, "runs": meta}, f, indent=1)
    return runs


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(os.path.dirname(here), "data", "npp_sim")
    runs = build_dataset(out_dir=out)
    import pandas as pd
    rows = []
    for r in runs:
        if r["rep"] == 0:
            for j, c in enumerate(CHANNELS):
                x = r["z"][:, j]
                rows.append({"type": r["type"], "ch": c, "min": x.min(), "max": x.max(),
                             "std": x.std(), "ptp": x.max() - x.min()})
    df = pd.DataFrame(rows)
    print(df.pivot_table(index="type", columns="ch", values="ptp").round(3).to_string())
    print("\nsaved", out)
