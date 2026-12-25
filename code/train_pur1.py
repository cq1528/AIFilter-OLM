"""Train the 5-member 1DCNN-LSTM deep ensemble on the public PUR-1 dataset.

Protocol (see report/experiment_protocol.md):
  * run-level length-stratified splits, 3 outer seeds (23/8/8 runs)
  * observations = real PUR-1 reference traces + controlled noise injection
    (training pool of 8 perturbation families, 0 = natural trace)
  * identical architecture / loss / optimiser / ensemble recipe as the
    delivered source-domain module (AIFilter_SCADE2020)
  * early stopping on noise-injected calibration runs (disjoint from train)

Outputs per seed:  module/models_pur1_seed{k}/denoiser_{i}.pt  (state_dict)
                   results/train_pur1_seed{k}.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pur1
import noise as NZ
from aifilter.config import ModelConfig
from aifilter.model import CNNLSTMDenoiser, loss_fn
from aifilter.simulator import NoiseSpec, apply_noise

ROOT = os.path.dirname(HERE)
MODEL_ROOT = os.path.join(ROOT, "module")
RES = os.path.join(ROOT, "results")

X_MEAN, X_STD = 0.45, 0.25
L = 64
EPOCHS = 14
BATCH = 256
LR = 2e-3
N_ENS = 5
STRIDE = 12
MCFG = ModelConfig(conv_ch=24, lstm_hidden=32, k1=7, k2=5, dropout=0.05)

# training perturbation pool (covers the test families with different draws)
POOL = [
    NoiseSpec(sigma=0.012, label="low white"),
    NoiseSpec(sigma=0.030, label="nominal white"),
    NoiseSpec(sigma=0.050, colored=0.010, spike_p=0.010, bursts=2, label="noisy"),
    NoiseSpec(sigma=0.070, colored=0.020, spike_p=0.020, bursts=3, drift=0.020),
    NoiseSpec(sigma=0.020, spike_p=0.025, bursts=3, emi=0.030, label="burst+emi"),
    NoiseSpec(sigma=0.025, drift=0.040, bias=0.030, quant=0.010, label="drift"),
    NoiseSpec(sigma=0.040, colored=0.030, spike_p=0.015, label="coloured"),
    NoiseSpec(sigma=0.030, emi=0.025, spike_p=0.015, bursts=2, dropouts=2,
              quant=0.015, label="mixed"),
]


def _windows(x, y, a, stride):
    xp = np.concatenate([np.full(L - 1, x[0]), x])
    yp = np.concatenate([np.full(L - 1, y[0]), y])
    ap = np.concatenate([np.zeros(L - 1, dtype=a.dtype), a])
    Xw = np.lib.stride_tricks.sliding_window_view(xp, L)[L - 1::stride]
    Yw = np.lib.stride_tricks.sliding_window_view(yp, L)[L - 1::stride]
    Aw = np.lib.stride_tricks.sliding_window_view(ap, L)[L - 1::stride]
    return ((Xw - X_MEAN) / X_STD, (Yw - X_MEAN) / X_STD, Aw.astype(np.float32))


def build_train(runs, split, seed):
    rng = np.random.default_rng(10_000 + seed)
    Xs, Ys, As = [], [], []
    for rid in split["train"]:
        r = runs[rid]
        for ch in pur1.EVAL_CHANNELS:
            ref = r["channels"][ch]
            pick = int(rng.integers(0, len(POOL) + 1))   # 0 -> natural trace
            if pick == 0:
                raw, spike = ref.copy(), np.zeros(len(ref), dtype=bool)
            else:
                sd = NZ.derive_seed(777, seed, rid, ch)
                obs = apply_noise(ref, POOL[pick - 1], seed=sd)
                raw, spike = np.asarray(obs.raw, float), obs.spike_mask.astype(np.float32)
            x, y, a = _windows(raw, ref, spike, STRIDE)
            Xs.append(x); Ys.append(y); As.append(a)
    return (np.concatenate(Xs).astype(np.float32), np.concatenate(Ys).astype(np.float32),
            np.concatenate(As).astype(np.float32))


def build_val(runs, split, seed):
    xs, ys, as_ = [], [], []
    for rid in split["cal"]:
        r = runs[rid]
        for ch in pur1.EVAL_CHANNELS:
            ref = r["channels"][ch]
            for cond in ("C2_white_0.03", "C4_colored_spike", "C5_impulse_emi", "C7_composite_severe"):
                raw, aux = NZ.observe(ref, cond, rid, ch, 0, base_seed=4321 + seed)
                n = min(1024, len(ref))
                x, y, a = _windows(raw[:n], ref[:n],
                                   aux["spike_mask"][:n].astype(np.float32), 16)
                xs.append(x); ys.append(y); as_.append(a)
    return (np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32),
            np.concatenate(as_).astype(np.float32))


def eval_val(model, X, Y, A, bs=512):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xb = torch.from_numpy(X[s:s + bs]).unsqueeze(1)
            v, lg = model(xb)
            tot += float(loss_fn(v, lg, torch.from_numpy(Y[s:s + bs]),
                                 torch.from_numpy(A[s:s + bs]))) * len(xb)
            n += len(xb)
    return tot / max(n, 1)


def train_member(seed, X, Y, A, Xv, Yv, Av):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CNNLSTMDenoiser(MCFG)
    idx = rng.choice(len(X), size=int(0.85 * len(X)), replace=False)
    Xm, Ym, Am = X[idx], Y[idx], A[idx]
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best, best_state, bad = np.inf, None, 0
    hist = {"train": [], "val": []}
    for ep in range(EPOCHS):
        model.train()
        perm = rng.permutation(len(Xm))
        tot = 0.0
        for s in range(0, len(Xm), BATCH):
            b = perm[s:s + BATCH]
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
        vl = eval_val(model, Xv, Yv, Av)
        hist["train"].append(tot / len(Xm)); hist["val"].append(vl)
        if vl < best - 1e-5:
            best = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        print(f"      ep {ep + 1:02d}/{EPOCHS} train={hist['train'][-1]:.5f} val={vl:.5f} best={best:.5f}", flush=True)
        if bad >= 4:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, float(best), hist


def main(seeds=(0, 1, 2)):
    runs = pur1.load_runs()
    os.makedirs(MODEL_ROOT, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    for seed in seeds:
        t0 = time.time()
        split = pur1.make_splits(runs, seed)
        outdir = os.path.join(MODEL_ROOT, f"models_pur1_seed{seed}")
        os.makedirs(outdir, exist_ok=True)
        print(f"[seed {seed}] split train={len(split['train'])} cal={len(split['cal'])} test={len(split['test'])}", flush=True)
        X, Y, A = build_train(runs, split, seed)
        Xv, Yv, Av = build_val(runs, split, seed)
        print(f"[seed {seed}] train windows={len(X)} val windows={len(Xv)}", flush=True)
        losses, hists = [], []
        for i in range(N_ENS):
            ms = 20_000 + 1000 * seed + 137 * i
            print(f"    member {i} (seed {ms})", flush=True)
            model, vl, hist = train_member(ms, X, Y, A, Xv, Yv, Av)
            torch.save(model.state_dict(), os.path.join(outdir, f"denoiser_{i}.pt"))
            losses.append(vl); hists.append(hist)
        with open(os.path.join(RES, f"train_pur1_seed{seed}.json"), "w", encoding="utf-8") as f:
            json.dump({"seed": seed, "split": split,
                       "n_train_windows": int(len(X)), "n_val_windows": int(len(Xv)),
                       "member_val_loss": losses,
                       "elapsed_s": round(time.time() - t0, 1),
                       "history": hists}, f, indent=2)
        print(f"[seed {seed}] done in {time.time() - t0:.1f}s val_losses={losses}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    _seeds = tuple(int(a) for a in sys.argv[1:]) or (0, 1, 2)
    main(_seeds)
