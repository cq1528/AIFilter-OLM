"""Train fair learning-based baselines (TCN / GRU / DAE) on PUR-1.

Uses the identical protocol as train_pur1.py: same run-level split, same
training windows and noise pool, same loss (MSE + weighted anomaly BCE),
same 5-member ensemble / early-stopping / optimiser recipe.

Usage: python train_learn_baselines.py <arch> <seed>   (arch in tcn|gru|dae)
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
import train_pur1 as P
import learn_models as LM
from aifilter.model import loss_fn

ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
MODEL_ROOT = os.path.join(ROOT, "module")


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


def train_member(arch, seed, X, Y, A, Xv, Yv, Av):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = LM.build(arch)
    idx = rng.choice(len(X), size=int(0.85 * len(X)), replace=False)
    Xm, Ym, Am = X[idx], Y[idx], A[idx]
    opt = torch.optim.Adam(model.parameters(), lr=P.LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=P.EPOCHS)
    best, best_state, bad = np.inf, None, 0
    for ep in range(P.EPOCHS):
        model.train()
        perm = rng.permutation(len(Xm))
        tot = 0.0
        for s in range(0, len(Xm), P.BATCH):
            b = perm[s:s + P.BATCH]
            xb = torch.from_numpy(Xm[b]).unsqueeze(1)
            opt.zero_grad()
            v, lg = model(xb)
            loss = loss_fn(v, lg, torch.from_numpy(Ym[b]), torch.from_numpy(Am[b]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.detach().item() * len(b)
        sched.step()
        vl = eval_val(model, Xv, Yv, Av)
        if vl < best - 1e-5:
            best = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        print(f"      ep {ep + 1:02d}/{P.EPOCHS} train={tot / len(Xm):.5f} val={vl:.5f} best={best:.5f}", flush=True)
        if bad >= 4:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, float(best)


def main(arch, seed):
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    runs = pur1.load_runs()
    split = pur1.make_splits(runs, seed)
    X, Y, A = P.build_train(runs, split, seed)
    Xv, Yv, Av = P.build_val(runs, split, seed)
    outdir = os.path.join(MODEL_ROOT, f"models_pur1_{arch}_seed{seed}")
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    print(f"[{arch} seed {seed}] train windows={len(X)} val={len(Xv)}", flush=True)
    losses = []
    for i in range(P.N_ENS):
        ms = 40_000 + 1000 * seed + 137 * i
        fpath = os.path.join(outdir, f"denoiser_{i}.pt")
        if os.path.exists(fpath) and os.path.getsize(fpath) > 50_000:
            print(f"    member {i} exists, skipped", flush=True)
            losses.append(None)
            continue
        print(f"    member {i} (seed {ms})", flush=True)
        model, vl = train_member(arch, ms, X, Y, A, Xv, Yv, Av)
        torch.save(model.state_dict(), fpath)
        losses.append(vl)
    with open(os.path.join(RES, f"train_pur1_{arch}_seed{seed}.json"), "w", encoding="utf-8") as f:
        json.dump({"arch": arch, "seed": seed, "split": split, "n_train_windows": int(len(X)),
                   "member_val_loss": losses, "elapsed_s": round(time.time() - t0, 1)}, f, indent=2)
    print(f"[{arch} seed {seed}] done in {time.time() - t0:.1f}s val={losses}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
