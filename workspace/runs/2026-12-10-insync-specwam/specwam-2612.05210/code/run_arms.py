#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Main toy run: train teacher+draft per (seed, regime), evaluate all decoding arms,
the m-averaging premise check, and the tau sweep.  Saves JSON per cell under
code/results/ and endpoint arrays (.npy) for the report figures (bimodal, seed 0).
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_flow import (CFG, arm_outputs, calibrate_tau, euler_teacher, gen,
                      m_mean_chunks, sample_chunk, sample_contexts, sliced_w1,
                      stream_seed, success_rate, train_draft, train_teacher)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RES.mkdir(exist_ok=True)
ASSETS = HERE.parents[1] / "assets"


def eval_arms(model, cond, draft, regime, seed, tau):
    g = gen(seed, regime, "eval")
    alpha = sample_contexts(CFG["n_test"], g)
    E = torch.randn(len(alpha), CFG["H"], CFG["dim"], generator=g)
    arms = arm_outputs(model, cond, draft, alpha, E, tau)
    rows = {}
    for name, item in arms.items():
        if name == "_debug":
            continue
        chunks, calls, acc = item
        rows[name] = dict(
            success=success_rate(chunks, alpha, regime),
            w1=sliced_w1(chunks, REF[regime], seed=stream_seed(seed, regime)),
            calls=calls.mean().item(),
            accept=None if acc is None else acc.mean().item())
    # m-averaging premise check (independent noises, m rollouts averaged)
    for m in CFG["m_list"]:
        ch = m_mean_chunks(model, cond, alpha, m, stream_seed(seed, regime, "premise"), regime)
        rows[f"tmean_m{m}"] = dict(
            success=success_rate(ch, alpha, regime),
            w1=sliced_w1(ch, REF[regime], seed=stream_seed(seed, regime, "m", m)),
            calls=m * CFG["teacher_steps"], accept=None)
    # tau sweep for DAC at fixed sigma (paper Fig.4 analog) + the two extremes
    # tau=0 (always redraw) / tau=inf (always correct) -- paper Table 3 analog
    sweep = [(p, None) for p in CFG["tau_percentiles"]] + [(0, 0.0), (100, float("inf"))]
    for p, tp_forced in sweep:
        if tp_forced is None:
            tp, _ = calibrate_tau(model, cond, draft, regime, seed, percentile=p)
        else:
            tp = tp_forced
        dbg = arm_outputs(model, cond, draft, alpha, E, tp)["_debug"]
        Abar, Ared, s = dbg["Abar"], dbg["Ared"], dbg["s"]
        exec_chunk = torch.where((s <= tp).view(-1, 1, 1), Abar, Ared)
        rows[f"dac_tau{p}"] = dict(success=success_rate(exec_chunk, alpha, regime),
                                   accept=(s <= tp).float().mean().item())
    return rows, alpha, arms


def main():
    t0 = time.time()
    for regime in CFG["regimes"]:
        # reference data distribution for W1
        gref = gen(9998, regime, "ref")
        aref = sample_contexts(CFG["n_ref"], gref)
        REF[regime] = torch.stack([sample_chunk(a, gref, regime) for a in aref])
        for seed in CFG["seeds"]:
            model, cond = train_teacher(seed, regime)
            draft = train_draft(model, cond, seed, regime)
            tau75, _ = calibrate_tau(model, cond, draft, regime, seed, 75)
            rows, alpha, arms = eval_arms(model, cond, draft, regime, seed, tau75)
            rows["tau75"] = tau75
            # stash trained modules in the ignored lab bench for run_stest/run_batch2
            ck = Path(__file__).resolve().parents[4] / "code" / "specwam-toy-ckpt"
            ck.mkdir(parents=True, exist_ok=True)
            torch.save(dict(teacher=model.state_dict(), cond=cond.state_dict(),
                            draft=draft.state_dict()),
                       ck / f"{regime}_s{seed}.pt")
            out = RES / f"arms_{regime}_s{seed}.json"
            out.write_text(json.dumps(rows, indent=1))
            print(f"[{time.time()-t0:6.0f}s] {regime} s{seed} tau75={tau75:.4f} "
                  f"teacher10={rows['teacher10']['success']:.3f} "
                  f"dac={rows['dac']['success']:.3f} spec={rows['spec']['success']:.3f} "
                  f"draft={rows['draft']['success']:.3f}")
            if regime == "bimodal" and seed == 0:
                # endpoint arrays for the mechanism figure (.npy; npz/pt are banned)
                import numpy as np
                dbg = arms["_debug"]
                data_ends = torch.stack([sample_chunk(a, gen(seed, regime, "figd", i),
                                                      regime)[-1]
                                         for i, a in enumerate(alpha[:800])])
                for nm, arr in dict(alpha=alpha[:800],
                                    data=data_ends,
                                    teacher10=arms["teacher10"][0][:800, -1, :],
                                    draft=dbg["Ahat"][:800, -1, :],
                                    dac=dbg["Abar"][:800, -1, :],
                                    s=dbg["s"][:800]).items():
                    np.save(RES / f"endpoints_{nm}.npy", arr.detach().numpy())
    print("done", time.time() - t0)


REF = {}

if __name__ == "__main__":
    main()
