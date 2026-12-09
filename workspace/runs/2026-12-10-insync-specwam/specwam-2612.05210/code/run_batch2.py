#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q3 probe: what does 'one batch-2 teacher call' actually cost?

* wall-clock of teacher forward at batch B in {1..128} -> ratio B2/B1;
* same for hidden width in {64,128,256} (fresh untrained nets -- timing only);
* analytic FLOPs of a forward (linear in B -> ratio exactly 2.0);
* draft-student cost vs one teacher call (the paper's 1.96 vs 23.07 ms);
* tau=0 / tau=inf extremes: teacher-call count must stay 1 (batch-2) per
  request while the executed branch flips -- the 2-row compute is always paid.
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_flow import CFG, CondFeatures, Draft, Teacher, arm_outputs, calibrate_tau, gen, sample_contexts, stream_seed

CK = Path(__file__).resolve().parents[4] / "code" / "specwam-toy-ckpt"
RES = Path(__file__).resolve().parent / "results"


def time_forward(net, x, sig, phi, iters=300, warmup=40):
    with torch.no_grad():
        for _ in range(warmup):
            net(x, sig, phi)
        t0 = time.perf_counter()
        for _ in range(iters):
            net(x, sig, phi)
        return (time.perf_counter() - t0) / iters * 1e3  # ms


def flops_forward(model, B):
    """Analytic multiply-add FLOPs of the teacher MLP at batch B."""
    fl = 0.0
    d_in = CFG["H"] * CFG["dim"] + 1 + CFG["cond_dim"]
    h = CFG["hidden"]
    for lin in [l for l in model.net if isinstance(l, nn.Linear)]:
        fl += 2.0 * B * lin.in_features * lin.out_features
    return fl


def main():
    out = {}
    sd = torch.load(CK / "bimodal_s0.pt", weights_only=True)
    model = Teacher(stream_seed(0, "bimodal"))
    cond = CondFeatures(stream_seed(0, "bimodal"))
    model.load_state_dict(sd["teacher"]); cond.load_state_dict(sd["cond"])
    model.eval()

    n = 256
    alpha = sample_contexts(n, gen(0, "b2"))
    E = torch.randn(n, CFG["H"], CFG["dim"], generator=gen(0, "b2", "E"))
    phi = cond(alpha)

    lat = {}
    for B in [1, 2, 4, 8, 16, 32, 64, 128]:
        x = torch.randn(B, CFG["H"] * CFG["dim"], generator=gen(0, "b2", "x", B))
        sg = torch.rand(B)
        ph = phi[:1].repeat(B, 1) if B <= n else phi[:B]
        ms = time_forward(model, x, sg, ph)
        lat[B] = dict(ms=ms, flops=flops_forward(model, B))
    out["latency_by_batch"] = lat
    out["ratio_b2_b1"] = lat[2]["ms"] / lat[1]["ms"]
    out["flops_ratio_b2_b1"] = lat[2]["flops"] / lat[1]["flops"]
    out["seq_two_calls_vs_batch2"] = (lat[1]["ms"] * 2) / lat[2]["ms"]

    # hidden-width sweep (fresh nets, timing only)
    widths = {}
    for h in [64, 128, 256]:
        CFG["hidden"] = h
        m = Teacher(0).eval()
        x1 = torch.randn(1, CFG["H"] * CFG["dim"]); x2 = torch.randn(2, CFG["H"] * CFG["dim"])
        s1 = torch.rand(1); s2 = torch.rand(2)
        p1 = torch.randn(1, CFG["cond_dim"]); p2 = torch.randn(2, CFG["cond_dim"])
        ms1 = time_forward(m, x1, s1, p1)
        ms2 = time_forward(m, x2, s2, p2)
        widths[h] = dict(ms1=ms1, ms2=ms2, ratio=ms2 / ms1)
    CFG["hidden"] = 128
    out["width_sweep"] = widths

    # draft student vs teacher call
    draft = Draft(); draft.load_state_dict(sd["draft"]); draft.eval()
    with torch.no_grad():
        for _ in range(40):
            draft(phi[:1])
        t0 = time.perf_counter()
        for _ in range(300):
            draft(phi[:1])
        draft_ms = (time.perf_counter() - t0) / 300 * 1e3
    out["draft_ms_b1"] = draft_ms
    out["draft_over_teacher_call"] = draft_ms / lat[1]["ms"]

    # tau extremes: calls identical, branch flips, wall-clock identical
    model_tau = model
    cell = {}
    for name, tau in [("tau0_always_redraw", 0.0), ("tauinf_always_correct", float("inf"))]:
        g = gen(0, "b2", name)
        at = sample_contexts(500, g)
        Et = torch.randn(500, CFG["H"], CFG["dim"], generator=g)
        tp = tau if name.startswith("tau0") else (calibrate_tau(model_tau, cond, draft, "bimodal", 0, 90)[0] * 1e3)
        t0 = time.perf_counter()
        arms = arm_outputs(model_tau, cond, draft, at, Et, tp)
        dt = time.perf_counter() - t0
        cell[name] = dict(ms_per_request=dt / 500 * 1e3,
                          calls=arms["dac"][1].mean().item(),
                          accept=arms["dac"][2].mean().item())
    out["tau_extremes"] = cell
    (RES / "batch2.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
