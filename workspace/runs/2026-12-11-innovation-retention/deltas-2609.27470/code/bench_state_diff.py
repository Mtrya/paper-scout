#!/usr/bin/env python3
"""Size and cost of the DeltaS drift signal, on the Qwen3.5-9B linear layers.

The state layout is read off transformers' Qwen3.5 GatedDeltaNet:
    recurrent_state_shape = (batch, num_v_heads, k_head_dim, v_head_dim)
with num_v_heads = 32, k/v head dim = 128, and 24 linear layers in the model.
All arithmetic in the recurrence is fp32 (mamba_ssm_dtype = float32), so one
state copy is 48 MiB for the whole model.

This script measures the CPU cost of the per-chunk operation
    ||S_after - S_before||_F ,  ||S_before||_F
for 24 layers, at that exact size, and compares the byte traffic against the
paper's 2.07 ms figure. The CPU is not a GPU; the point is the data volume and
the op-count, not a hardware-matched number.
"""
import json
import time
from pathlib import Path

import numpy as np

L = 24          # linear-attention layers
H = 32          # value heads per layer
K = 128         # key head dim
V = 128         # value head dim
DT = np.float32


def bench(fn, repeats=15):
    fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts)), float(np.min(ts))


def main():
    rng = np.random.default_rng(3)
    before = [rng.standard_normal((H, K, V)).astype(DT) for _ in range(L)]
    after = [rng.standard_normal((H, K, V)).astype(DT) for _ in range(L)]
    state_bytes = H * K * V * 4
    total = L * state_bytes

    def unfused():
        acc = 0.0
        for a, b in zip(before, after):
            d = b - a
            acc += float(np.linalg.norm(d)) + float(np.linalg.norm(a))
        return acc

    def norm_only():
        acc = 0.0
        for a in before:
            acc += float(np.linalg.norm(a))
        return acc

    def stacked():
        a = np.stack(before)
        b = np.stack(after)
        d = b - a
        return float(np.linalg.norm(d)) + float(np.linalg.norm(a))

    t_unfused, _ = bench(unfused)
    t_norm, _ = bench(norm_only)
    t_stacked, _ = bench(stacked)

    # Byte accounting, Mebibytes
    mb = 1024 * 1024
    traffic_unfused = 4 * total / mb      # read a, read b, write d, read d
    traffic_fused = 2 * total / mb        # read both, accumulate squares

    table = {
        "geometry": {"layers": L, "value_heads": H, "k_dim": K, "v_dim": V,
                     "dtype": "float32", "state_per_copy_mib": total / mb,
                     "per_layer_kib": state_bytes / 1024},
        "cpu_ms": {"unfused_loop_24": t_unfused, "norms_only_24": t_norm,
                   "stacked_single": t_stacked},
        "traffic_mib": {"unfused": traffic_unfused, "fused": traffic_fused},
        "gpu_lower_bound_ms": {
            name: {bw: traffic * mb / (bw * 1e9) * 1e3 for bw in (1555, 2039, 3350)}
            for name, traffic in (("unfused", traffic_unfused), ("fused", traffic_fused))
        },
        "paper_ms": 2.07,
    }

    print(f"state per copy: {total/mb:.3f} MiB ({state_bytes/1024:.0f} KiB/layer)")
    print(f"CPU median: unfused loop {t_unfused:.2f} ms | norms only {t_norm:.2f} ms | "
          f"stacked {t_stacked:.2f} ms")
    print(f"traffic: unfused {traffic_unfused:.0f} MiB | fused {traffic_fused:.0f} MiB")
    for name in ("unfused", "fused"):
        print(name, {bw: round(v, 4) for bw, v in table["gpu_lower_bound_ms"][name].items()},
              "ms at 1555/2039/3350 GB/s")
    print(f"paper 2.07 ms -> {2.07 / min(table['gpu_lower_bound_ms']['unfused'].values()):.1f}x "
          f"the unfused bandwidth bound (fastest GPU)")

    out = Path(__file__).parent / "results" / "bench_state_diff.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as fh:
        json.dump(table, fh, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()