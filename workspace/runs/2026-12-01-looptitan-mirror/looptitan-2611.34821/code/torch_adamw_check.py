"""Cross-check the probe's NumPy AdamW against torch.optim.AdamW (CPU, torch 2.x).

Part 1: identical random gradient streams (60 steps, betas 0.9/0.95, eps=1e-8,
decoupled weight decay 0.1) into both optimizers -> parameters must agree to
float64 round-off.

Part 2: the Proposition-1 pair (run R: scale a=0.5; run P: scale 1, a*W0, a*lr,
lam/a) driven by the probe's own gradient rule, with torch.optim.AdamW doing the
updates (eps same on both sides, weight decay lam vs lam/a via weight_decay).
The final relative deviation must reproduce the NumPy probe's value, confirming
the symmetry-break measurement is not a NumPy artifact.

Run:  code/probe-venv/bin/python code/torch_adamw_check.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prop1_boundary import AdamW, grads_at  # noqa: E402

WS = Path(__file__).resolve().parents[4]
LR, LAM, A, STEPS = 1e-2, 0.1, 0.5, 60


def part1():
    rng = np.random.default_rng(11)
    shape = (16, 24)
    grads = [rng.normal(0, 0.1, shape) for _ in range(STEPS)]
    np_opt = AdamW(np.zeros(shape), LR, LAM, shape, eps=1e-8)
    th = torch.zeros(shape, dtype=torch.float64)
    opt = torch.optim.AdamW([th], lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=LAM)
    worst = 0.0
    for g in grads:
        np_opt.step(g)
        th.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        worst = max(worst, float(np.abs(np_opt.th - th.numpy()).max()))
    scale = float(np.abs(np_opt.th).max())
    print(f"part1: max|theta_numpy - theta_torch| after {STEPS} steps = {worst:.3e} "
          f"(scale {scale:.3f}, rel {worst / scale:.3e})")
    return worst / scale


def part2():
    rng_task = np.random.default_rng(7)
    W1 = rng_task.normal(0, 0.2, (24, 16))
    data = [(rng_task.normal(0, 1, (32, 16)), rng_task.normal(0, 1, (32, 16)))
            for _ in range(STEPS)]
    rng = np.random.default_rng(3)
    W2_0 = rng.normal(0, 0.02, (16, 24))

    # NumPy side (probe implementation)
    np_R = AdamW(W2_0, LR, LAM, W2_0.shape, eps=1e-8)
    np_P = AdamW(A * W2_0, LR * A, LAM / A, W2_0.shape, eps=1e-8)
    # torch side (same trajectories, torch.optim.AdamW applies the updates)
    tR = torch.tensor(W2_0, dtype=torch.float64)
    tP = torch.tensor(A * W2_0, dtype=torch.float64)
    oR = torch.optim.AdamW([tR], lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=LAM)
    oP = torch.optim.AdamW([tP], lr=LR * A, betas=(0.9, 0.95), eps=1e-8, weight_decay=LAM / A)

    def dev(np_a, np_b, t_a, t_b):
        return float(np.abs(np_b - np_a).max()), float(np.abs(t_b.numpy() - t_a.numpy()).max())

    final_np = final_t = 0.0
    for x, tgt in data:
        h = np.tanh(W1 @ x.T).T
        gW2_R, _ = grads_at(np_R.th, A, h, tgt, x.shape[0])
        _, gV_P = grads_at(np_P.th, 1.0, h, tgt, x.shape[0])
        np_R.step(gW2_R)
        np_P.step(gV_P)
        tR.grad = torch.tensor(gW2_R, dtype=torch.float64)
        tP.grad = torch.tensor(gV_P, dtype=torch.float64)
        oR.step()
        oP.step()
        d_np = float(np.abs(np_P.th - A * np_R.th).max() / max(np.abs(A * np_R.th).max(), 1e-300))
        d_t = float(np.abs(tP.numpy() - A * tR.numpy()).max() / max(np.abs(A * tR.numpy()).max(), 1e-300))
        final_np, final_t = d_np, d_t
    print(f"part2: final reldev after {STEPS} steps  numpy={final_np:.3e}  torch={final_t:.3e}")
    cross = float(np.abs(np_R.th - tR.numpy()).max())
    print(f"part2: numpy-vs-torch run-R params max diff = {cross:.3e}")
    return final_np, final_t


if __name__ == "__main__":
    torch.manual_seed(0)
    rel1 = part1()
    np2, t2 = part2()
    ok = rel1 < 1e-10 and abs(np2 - t2) < 1e-9
    print("CROSS-CHECK", "PASS" if ok else "FAIL")
