#!/usr/bin/env python3
"""Q3a diagnostic: Born mixer with FROZEN identity Wq/Wk (score already
perfect per Q3a-i) while training only Wv + readout.

If this reaches high accuracy, Born's Q3a-ii failure is optimization of the
projections (not expressivity, not the value path). If it also fails, the
real-linear value path destroys the phase information for every mixer and the
Q3a-ii harness cannot test Born's advantage end-to-end.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q3a_phase_probe import (make_codes, make_batch, rope_freqs, rope_complex,
                             rope_packed, norm_weights, scores_born)


def run(name, freeze_proj, codes, seed, epochs=600, n_train=3000, n_test=1000, L=16):
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = codes.shape[1]
    d_real = 2 * d
    kr_tr, qr_tr, ms_tr, _ = make_batch(n_train, L, codes, True, seed + 1, d)
    kr_te, qr_te, ms_te, _ = make_batch(n_test, L, codes, True, seed + 2, d)
    dv = 32
    if name == "born":
        wq = torch.nn.Parameter(torch.eye(d, dtype=torch.complex64), requires_grad=not freeze_proj)
        wk = torch.nn.Parameter(torch.eye(d, dtype=torch.complex64), requires_grad=not freeze_proj)
    else:
        wq = torch.nn.Parameter(torch.eye(d_real), requires_grad=not freeze_proj)
        wk = torch.nn.Parameter(torch.eye(d_real), requires_grad=not freeze_proj)
    wv = torch.nn.Parameter(torch.randn(d_real, dv) / d_real)
    readout = torch.nn.Parameter(torch.randn(dv, 8) / dv)
    freqs = rope_freqs(d)
    params = [p for p in (wq, wk, wv, readout) if p.requires_grad]
    opt = torch.optim.Adam(params, lr=3e-3)

    def forward(kr, qr):
        n, L_, _ = kr.shape
        posk = torch.arange(L_)[None, :].expand(n, L_)
        posq = torch.full((n, 1), float(L_))
        if name == "born":
            kc = torch.complex(kr[..., :d], kr[..., d:])
            qc = torch.complex(qr[..., :d], qr[..., d:]).unsqueeze(1)
            kc = rope_complex(kc @ wk, posk, freqs)
            qc = rope_complex(qc @ wq, posq, freqs)
            a = norm_weights(scores_born(qc, kc))          # (n,1,L)
        else:
            k = rope_packed(kr @ wk, posk, freqs)
            q = rope_packed(qr.unsqueeze(1) @ wq, posq, freqs)
            s = torch.exp((q @ k.transpose(-1, -2)) / np.sqrt(d_real)) if name == "softmax" \
                else (q @ k.transpose(-1, -2)) ** 2
            a = norm_weights(s)
        v = kr @ wv
        o = a @ v
        return (o @ readout).squeeze(1)

    curve = []
    for ep in range(epochs + 1):
        if ep > 0:
            opt.zero_grad()
            loss = F.cross_entropy(forward(kr_tr, qr_tr), ms_tr)
            loss.backward()
            opt.step()
        if ep % 50 == 0:
            with torch.no_grad():
                acc = (forward(kr_te, qr_te).argmax(-1) == ms_te).float().mean().item()
            curve.append((ep, acc))
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    codes = make_codes(8, 32, seed=123)
    res = {}
    for name in ("born", "realdeg2", "softmax"):
        curves = [run(name, True, codes, seed=300 + s) for s in range(5)]
        res[f"{name}_frozen_proj"] = {
            "final": float(np.mean([c[-1][1] for c in curves])),
            "acc_mean": [float(np.mean([c[i][1] for c in curves])) for i in range(len(curves[0]))],
        }
        print(name, "frozen-proj final:", res[f"{name}_frozen_proj"]["final"], flush=True)
    # born with trainable projections, longer budget (optimization escape check)
    curves = [run("born", False, codes, seed=400 + s, epochs=2000) for s in range(3)]
    res["born_trainable_2000ep"] = {
        "final": float(np.mean([c[-1][1] for c in curves])),
        "acc_mean": [float(np.mean([c[i][1] for c in curves])) for i in range(len(curves[0]))],
    }
    print("born trainable 2000ep final:", res["born_trainable_2000ep"]["final"], flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
