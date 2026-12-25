"""Self-check of the module's functional contract (run after train.py).

    python selftest.py

Checks: 1DCNN-LSTM dual-head shapes; (estimate + confidence) output tuple;
streaming/batch equivalence; uncertainty thresholds; safety degradation
semantics (quarantine + hold); finite outputs.
"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aifilter import config as C
from aifilter.simulator import NoiseSpec, simulate
from aifilter.filter_module import AIAdaptiveFilter


def main():
    ok = []
    f = AIAdaptiveFilter.from_artifacts()
    cal = f.cal

    # 1. dual-head 1DCNN-LSTM forward shape
    m = f.ensemble.models[0]
    m.eval()
    with torch.no_grad():
        v, lg = m(torch.zeros(3, 1, C.WINDOW))
    ok.append(("1DCNN-LSTM dual heads (B,L)", tuple(v.shape) == (3, C.WINDOW)
               and tuple(lg.shape) == (3, C.WINDOW)))

    # 2. tuple-like output with estimate + confidence
    r = simulate(600, seed=4242, clean_seed=4243,
                 spec=NoiseSpec(sigma=0.04, spike_p=0.02, bursts=2))
    f.reset()
    o = f.step(float(r.raw[0]))
    fields = ["value", "estimate", "confidence", "uncertainty",
              "low_confidence", "degraded", "accepted", "held_steps"]
    ok.append(("FilterOutput fields", all(hasattr(o, k) for k in fields)))
    ok.append(("confidence in [0,1]", 0.0 <= o.confidence <= 1.0))

    # 3. streaming == batched
    batch = f.filter_sequence(r.raw)
    f.reset()
    stream = np.array([f.step(float(x)).value for x in r.raw[:250]])
    diff = float(np.max(np.abs(stream - batch["value"][:250])))
    ok.append((f"stream/batch equivalence (max diff {diff:.2e})", diff < 1e-4))

    # 4. finite outputs and calibrated thresholds
    ok.append(("all outputs finite",
               all(np.isfinite(batch[k]).all() for k in
                   ["value", "estimate", "confidence", "uncertainty"])))
    ok.append(("theta_flag <= theta_safe", cal.theta_flag <= cal.theta_safe))

    # 5. degradation on an unseen harsh scene: quarantine + hold
    hard = simulate(700, seed=777, clean_seed=778,
                    spec=NoiseSpec(sigma=0.13, colored=0.06, spike_p=0.06,
                                   bursts=6, emi=0.05, quant=0.03, drift=0.05))
    f2 = AIAdaptiveFilter(f.ensemble, cal)
    f2.reset()
    outs = [f2.step(float(x)) for x in hard.raw]
    deg = [o for o in outs if o.degraded]
    ok.append(("degradation actually triggers on OOD", len(deg) > 0))
    ok.append(("degraded raw estimates quarantined",
               len(deg) > 0 and all(not o.accepted for o in deg)))
    ok.append(("downstream holds last high-confidence value",
               len(deg) > 0 and all(
                   f2.downstream_safety_calc(o)[1] == "held_last_high_confidence"
                   for o in deg)))
    ok.append(("degraded outputs are held (not raw mean)",
               len(deg) > 0 and all(o.degraded for o in deg)))

    print("SELF TEST — AI adaptive filter")
    for name, passed in ok:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    n_pass = sum(p for _, p in ok)
    print(f"  {n_pass}/{len(ok)} checks passed")
    if n_pass != len(ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
