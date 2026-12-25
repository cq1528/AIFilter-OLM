"""Noise-injection conditions for the PUR-1 semi-synthetic benchmark.

A public real reactor trace (PUR-1) serves as the reference signal r.  One of
the following deterministic perturbation conditions is applied to r to obtain
the observed raw channel signal; the filter only ever sees the observation.

Each condition re-uses the NoiseSpec / apply_noise generator of the original
delivery (aifilter.simulator) so that the six noise families are identical to
the ones used in the source-domain study (white, AR(1) coloured, impulsive
spikes + EMI bursts, drift/bias/quantisation, mains-type sinusoid, composite).
"""
from __future__ import annotations

import hashlib

import numpy as np

from aifilter.simulator import NoiseSpec, apply_noise, alarm_state

CONDITIONS = {
    "C0_natural": None,
    "C1_white_0.01": NoiseSpec(sigma=0.010, label="white low"),
    "C2_white_0.03": NoiseSpec(sigma=0.030, label="white nominal"),
    "C3_white_0.06": NoiseSpec(sigma=0.060, label="white severe"),
    "C4_colored_spike": NoiseSpec(sigma=0.020, colored=0.030, spike_p=0.010,
                                  label="coloured + sparse spikes"),
    "C5_impulse_emi": NoiseSpec(sigma=0.020, spike_p=0.030, bursts=4,
                                emi=0.030, label="impulse bursts + mains"),
    "C6_drift_bias_quant": NoiseSpec(sigma=0.020, drift=0.040, bias=0.040,
                                     quant=0.010, label="drift+bias+quant"),
    "C7_composite_severe": NoiseSpec(sigma=0.060, colored=0.030, spike_p=0.030,
                                     bursts=6, drift=0.040, emi=0.040,
                                     quant=0.020, label="unseen composite"),
}
COND_NAMES = list(CONDITIONS.keys())


def derive_seed(*keys):
    h = hashlib.md5("|".join(str(k) for k in keys).encode()).hexdigest()
    return int(h[:8], 16) % (2 ** 31 - 1)


def observe(ref, cond, run_id, channel, rep, base_seed=1234):
    """Return (raw, aux) for reference array ``ref`` under condition ``cond``."""
    spec = CONDITIONS[cond]
    if spec is None:
        return np.asarray(ref, dtype=np.float64).copy(), {}
    seed = derive_seed(base_seed, cond, run_id, channel, rep)
    res = apply_noise(np.asarray(ref, dtype=np.float64), spec, seed=seed)
    aux = {"spike_mask": res.spike_mask, "unreliable": res.unreliable}
    return np.asarray(res.raw, dtype=np.float64), aux


def reference_alarm(ref, threshold, hyst=0.004, hold=3):
    return alarm_state(np.asarray(ref, dtype=np.float64), threshold, hyst, hold)
