"""Train the deep ensemble of 1DCNN-LSTM denoisers and calibrate the module.

The ensemble members are independently initialised / subsampled (different
seeds, different bootstrap subsets).  The safety tolerance is PRESET as a
high quantile of the validation dispersion, exactly as the requirement
describes ("预设安全容限").

Usage:  python train.py
Outputs: artifacts/models/denoiser_0..4.pt, artifacts/calibration.json,
         artifacts/model_config.json, artifacts/train_summary.json,
         artifacts/calibration_data.npz, results/training_curve.svg,
         results/validation_curve.svg
"""
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aifilter import config as C
from aifilter.simulator import NoiseSpec, simulate, build_train_windows
from aifilter.model import CNNLSTMDenoiser, loss_fn
from aifilter.ensemble import DeepEnsemble, fit_calibration
from aifilter.filter_module import AIAdaptiveFilter
from aifilter.svgplot import line_chart

MODEL_CONFIGS = [C.ModelConfig() for _ in range(C.N_ENSEMBLE)]


def training_scenarios():
    specs = [
        NoiseSpec(sigma=0.015, spike_p=0.004, label="low noise"),
        NoiseSpec(sigma=0.030, colored=0.010, spike_p=0.010, bursts=2, label="nominal"),
        NoiseSpec(sigma=0.050, colored=0.020, spike_p=0.020, bursts=3, drift=0.010, label="noisy"),
        NoiseSpec(sigma=0.080, spike_p=0.030, bursts=4, drift=0.015, hetero=0.5, label="heavy"),
        NoiseSpec(sigma=0.020, emi=0.015, spike_p=0.010, quant=0.010, label="EMI+quant"),
        NoiseSpec(sigma=0.040, colored=0.030, spike_p=0.020, dropouts=2, bias=0.030, label="stuck+bias"),
        NoiseSpec(sigma=0.060, colored=0.025, spike_p=0.025, bursts=3, drift=0.020, label="mixed"),
        NoiseSpec(sigma=0.025, spike_p=0.015, bursts=2, emi=0.010, label="spiky"),
    ]
    out = []
    for rep in range(2):                     # 16 sequences, 2600 samples each
        for k, s in enumerate(specs):
            out.append(simulate(2600, seed=1000 + rep * 100 + k,
                                clean_seed=7000 + rep * 100 + k, spec=s))
    return out


def validation_scenarios():
    specs = [
        NoiseSpec(sigma=0.030, colored=0.012, spike_p=0.012, bursts=2, label="val-nominal"),
        NoiseSpec(sigma=0.060, spike_p=0.025, bursts=3, drift=0.012, label="val-noisy"),
        NoiseSpec(sigma=0.025, emi=0.018, spike_p=0.010, dropouts=1, label="val-EMI"),
        NoiseSpec(sigma=0.090, colored=0.035, spike_p=0.030, bursts=4,
                  drift=0.020, hetero=0.5, label="val-heavy"),
    ]
    return [simulate(1700, seed=9000 + k, clean_seed=9500 + k, spec=s)
            for k, s in enumerate(specs)]


def build_windows_per_sequence(results, L, stride):
    groups = []
    for r in results:
        X, Y, A, _ = build_train_windows([r], L, stride, strict=True)
        groups.append((X, Y, A))
    return groups


def evaluate_val(model, Xva, Yva, Ava, batch=512):
    model.eval()
    losses, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(Xva), batch):
            xb = torch.from_numpy(Xva[s:s + batch]).unsqueeze(1)
            yb = torch.from_numpy(Yva[s:s + batch])
            ab = torch.from_numpy(Ava[s:s + batch])
            v, lg = model(xb)
            losses += float(loss_fn(v, lg, yb, ab)) * len(xb)
            n += len(xb)
    return losses / max(n, 1)


def train_one(seed, groups, mcfg, Xva, Yva, Ava, epochs, batch_size, lr):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CNNLSTMDenoiser(mcfg)
    X = np.concatenate([g[0] for g in groups], 0)
    Y = np.concatenate([g[1] for g in groups], 0)
    A = np.concatenate([g[2] for g in groups], 0)
    idx = rng.choice(len(X), size=int(0.85 * len(X)), replace=False)
    Xm, Ym, Am = X[idx], Y[idx], A[idx]

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {"train": [], "val": []}
    best_val, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(Xm))
        tot = 0.0
        for s in range(0, len(Xm), batch_size):
            b = perm[s:s + batch_size]
            xb = torch.from_numpy(Xm[b]).unsqueeze(1)
            yb = torch.from_numpy(Ym[b])
            ab = torch.from_numpy(Am[b])
            opt.zero_grad()
            v, lg = model(xb)
            loss = loss_fn(v, lg, yb, ab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.detach().item() * len(b)
        sched.step()
        vl = evaluate_val(model, Xva, Yva, Ava)
        hist["train"].append(tot / len(Xm))
        hist["val"].append(vl)
        if vl < best_val - 1e-5:
            best_val = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        print(f"    epoch {ep + 1:02d}/{epochs} train={hist['train'][-1]:.5f} "
              f"val={vl:.5f} best={best_val:.5f}", flush=True)
        if bad >= 4:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val, hist


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    torch.manual_seed(20261108)
    np.random.seed(20261108)

    print("[1/4] simulating training / validation data ...", flush=True)
    train_res = training_scenarios()
    val_res = validation_scenarios()
    groups = build_windows_per_sequence(train_res, C.WINDOW, C.STRIDE)
    n_strict = sum(len(g[0]) for g in groups)
    Xva, Yva, Ava, _ = build_train_windows(val_res, C.WINDOW, 16, strict=True)
    print(f"    strict-selected training windows={n_strict}, val={len(Xva)}",
          flush=True)

    print(f"[2/4] training {C.N_ENSEMBLE} independent 1DCNN-LSTM denoisers ...",
          flush=True)
    all_hist, val_losses = [], []
    for i in range(C.N_ENSEMBLE):
        print(f"  -- member {i} (seed {20261108 + 137 * i}) --", flush=True)
        model, vl, hist = train_one(20261108 + 137 * i, groups,
                                    MODEL_CONFIGS[i], Xva, Yva, Ava,
                                    C.EPOCHS, C.BATCH_SIZE, C.LR)
        torch.save(model.state_dict(), C.model_path(i))
        all_hist.append(hist)
        val_losses.append(vl)
    with open(C.model_config_path(), "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in MODEL_CONFIGS], f, indent=2)

    print("[3/4] calibrating confidence + preset safety tolerance ...", flush=True)
    models = [CNNLSTMDenoiser(MODEL_CONFIGS[i]) for i in range(C.N_ENSEMBLE)]
    for i, m in enumerate(models):
        m.load_state_dict(torch.load(C.model_path(i), map_location="cpu",
                                     weights_only=True))
        m.eval()
    ens = DeepEnsemble(models, anomaly_prob=C.ANOMALY_PROB)
    filt = AIAdaptiveFilter(ens, calibration=None, bypass_degradation=True)
    sig, mus, tru = [], [], []
    for r in val_res:
        o = filt.filter_sequence(r.raw)
        k = C.WINDOW - 1
        sig.append(o["uncertainty"][k:])
        mus.append(o["estimate"][k:])
        tru.append(r.clean[k:])
    sigma_v = np.concatenate(sig)
    mu_v = np.concatenate(mus)
    truth_v = np.concatenate(tru)
    cal = fit_calibration(sigma_v, mu_v, truth_v, C.TOL, C.TARGET_RISK)
    cal.to_json(C.calibration_path())
    np.savez(os.path.join(C.ARTIFACT_DIR, "calibration_data.npz"),
             sigma=sigma_v, estimate=mu_v, truth=truth_v)
    print("    calibration:", json.dumps(asdict(cal), ensure_ascii=False), flush=True)

    colors = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed"]
    for key, title, fname in [("train", "Training loss (5 ensemble members)",
                               "training_curve.svg"),
                              ("val", "Validation loss (best-state selection)",
                               "validation_curve.svg")]:
        series = [{"x": np.arange(1, len(h[key]) + 1), "y": h[key],
                   "color": colors[i % len(colors)], "label": f"member {i}",
                   "width": 1.8} for i, h in enumerate(all_hist)]
        svg = line_chart(series, (1, max(len(h[key]) for h in all_hist)),
                         (0, max(max(h[key]) for h in all_hist) * 1.1),
                         xlabel="epoch", ylabel="loss (normalised units)",
                         title=title, w=760, h=320)
        with open(os.path.join(C.RESULT_DIR, fname), "w", encoding="utf-8") as f:
            f.write(svg)

    summary = {
        "n_train_sequences": len(train_res),
        "n_val_sequences": len(val_res),
        "strict_selected_train_windows": int(n_strict),
        "model_config": asdict(MODEL_CONFIGS[0]),
        "per_member_val_loss": val_losses,
        "calibration": asdict(cal),
        "torch_version": torch.__version__,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(C.ARTIFACT_DIR, "train_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[4/4] done in {summary['elapsed_s']} s", flush=True)


if __name__ == "__main__":
    main()
