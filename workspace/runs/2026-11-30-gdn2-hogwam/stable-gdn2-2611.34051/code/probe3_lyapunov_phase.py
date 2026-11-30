"""Probe 3 (Part 2): GDN-2 4K-Hidden / 64K-Detonation Lyapunov Phase Diagram & Chunkwise Benchmark.

1. Maps the 2D Lyapunov stability phase diagram over (slow-channel decay d_slow,
   subspace alignment coupling w) showing:
   - Unaligned random/AR(1) keys remain stable (lambda_10 < 0) even when ||A_t||_2 > 1.
   - Aligned/anti-persistent post-SiLU slow-channel cycles cross lambda_10 > 0 once d_slow
     enters long-context territory (>= 0.99), producing a wide '4K-hidden, 64K-detonation' regime.
2. Traces 65,536-token state Frobenius norm (log10) and effective rank (erank) trajectories
   across GDN-2, KDA, D-Clip, beta-Guard, Stable GDN-2, and Stable w/o RW.
3. Benchmarks chunkwise forward runtime & peak VRAM of Stable GDN-2 (Eqs. 19-24 dual solve)
   vs GDN-2 (single solve) on RTX 3060 at T in {1024, 4096, 16384}.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import apply_beta_guard, apply_dclip, gdn2_erase_spectral_norm, l2_normalize, recurrent_step

OUT_DIR = Path(__file__).resolve().parent


def build_resonant_and_bg_stream(T: int, d_k: int, signal_w: float, seed: int, d_slow: float):
    """Build deterministic float64 key/gate stream interpolating between anti-persistent
    post-SiLU slow-channel pairs and anisotropic background tokens.
    """
    cpu = torch.device("cpu")
    gen = torch.Generator(device=cpu).manual_seed(seed)

    # Anti-persistent post-SiLU pair on slowest two channels (0, 1):
    # F.silu(-1.28) = -0.2785, F.silu(0.72) = +0.4844 -> 2-step cycle spectral radius = 1.231
    pre_a = torch.full((d_k,), -20.0, dtype=torch.float64)
    pre_b = torch.full((d_k,), -20.0, dtype=torch.float64)
    pre_a[0], pre_a[1] = -1.28, 0.72
    pre_b[0], pre_b[1] = 0.72, -1.28
    kA = l2_normalize(F.silu(pre_a).unsqueeze(0)).squeeze(0)
    kB = l2_normalize(F.silu(pre_b).unsqueeze(0)).squeeze(0)

    bA = torch.full((d_k,), 0.5, dtype=torch.float64)
    bB = torch.full((d_k,), 0.5, dtype=torch.float64)
    bA[0], bA[1] = 0.98, 0.05
    bB[0], bB[1] = 0.05, 0.98

    idx = torch.arange(1, d_k + 1, dtype=torch.float64)
    prof = idx.pow(-0.6)
    prof = prof / prof.norm()

    # Vectorized sampling for speed
    k_rand = torch.randn(T, d_k, generator=gen, dtype=torch.float64) * prof.unsqueeze(0)
    k_rand = l2_normalize(k_rand)
    b_rand = torch.sigmoid(2.0 * torch.randn(T, d_k, generator=gen, dtype=torch.float64))

    even = (torch.arange(T) % 2 == 0).unsqueeze(-1)
    k_res = torch.where(even, kA.unsqueeze(0), kB.unsqueeze(0))
    b_res = torch.where(even, bA.unsqueeze(0), bB.unsqueeze(0))

    k_seq = l2_normalize(signal_w * k_res + (1.0 - signal_w) * k_rand)
    b_seq = signal_w * b_res + (1.0 - signal_w) * b_rand

    taus = torch.logspace(math.log10(4.0), math.log10(max(5.0, -1.0 / math.log(d_slow))), d_k, dtype=torch.float64)
    d_vec = torch.exp(-1.0 / taus)
    d_vec[0] = d_slow
    d_vec[1] = d_slow
    return k_seq, b_seq, d_vec


def compute_lyapunov_grid(d_k: int = 64) -> dict:
    d_grid = [0.95, 0.97, 0.985, 0.992, 0.996, 0.9985, 0.9993, 0.9997]
    w_grid = [0.0, 0.30, 0.50, 0.58, 0.61, 0.625, 0.64, 0.67, 0.72, 0.85]
    T_lyap = 4096

    # Generate background random base once per w so variance across d is clean
    results = []
    for w in w_grid:
        k_seq, b_seq, _ = build_resonant_and_bg_stream(T_lyap, d_k, signal_w=w, seed=42, d_slow=0.999)
        rho_A, _, _ = gdn2_erase_spectral_norm(k_seq, b_seq)
        for d_slow in d_grid:
            taus = torch.logspace(math.log10(4.0), math.log10(max(5.0, -1.0 / math.log(d_slow))), d_k, dtype=torch.float64)
            d_vec = torch.exp(-1.0 / taus)
            d_vec[0] = d_slow
            d_vec[1] = d_slow

            S = torch.eye(d_k, 8, dtype=torch.float64)
            S = S / torch.linalg.matrix_norm(S, ord="fro")
            log10_norm = 0.0
            frac_gt1 = float((rho_A * d_slow > 1.0).float().mean().item())

            for t in range(T_lyap):
                kt = k_seq[t]
                bt = b_seq[t]
                S_dec = d_vec.unsqueeze(-1) * S
                read = torch.mv(S_dec.t(), bt * kt)
                S = S_dec - torch.outer(kt, read)
                nrm = float(torch.linalg.matrix_norm(S, ord="fro").item())
                nrm = max(nrm, 1e-300)
                log10_norm += math.log10(nrm)
                S = S / nrm

            sv = torch.linalg.svdvals(S)
            s2 = sv.square()
            erank = float((s2.sum() / s2[0].clamp_min(1e-30)).item())
            lyap10 = log10_norm / T_lyap
            t_fp32 = 38.0 / lyap10 if lyap10 > 1e-6 else float("inf")
            results.append({
                "signal_w": w,
                "d_slow": d_slow,
                "lyap10": lyap10,
                "pred_4k_log10": lyap10 * 4096,
                "pred_64k_log10": lyap10 * 65536,
                "est_fp32_overflow_tokens": t_fp32,
                "erank_4k": erank,
                "frac_rho_d_gt1": frac_gt1,
            })
    return {"d_grid": d_grid, "w_grid": w_grid, "cells": results}


def run_64k_detonation_trajectories(d_k: int = 64, d_slow: float = 0.999) -> dict:
    """Calibrate signal_w so GDN-2 hits lambda_10 ~ +0.0007..0.0010/tok (4K-hidden, 64K-detonation),
    then trace 65,536-token trajectories across all 6 mechanisms with realistic writes v_t.
    """
    # Quick search for w that produces pred_4k_log10 in [2.5, 4.0] (4K hidden, 64K overflow > 38)
    best_w = 0.59
    best_err = 999.0
    for w_cand in [0.61, 0.615, 0.62, 0.625, 0.63, 0.635, 0.64, 0.65]:
        k_seq, b_seq, d_vec = build_resonant_and_bg_stream(4096, d_k, signal_w=w_cand, seed=101, d_slow=d_slow)
        S = torch.eye(d_k, 8, dtype=torch.float64)
        S = S / torch.linalg.matrix_norm(S, ord="fro")
        log10_norm = 0.0
        for t in range(4096):
            S_dec = d_vec.unsqueeze(-1) * S
            S = S_dec - torch.outer(k_seq[t], torch.mv(S_dec.t(), b_seq[t] * k_seq[t]))
            nrm = max(float(torch.linalg.matrix_norm(S, ord="fro").item()), 1e-300)
            log10_norm += math.log10(nrm)
            S = S / nrm
        lyap = log10_norm / 4096.0
        target = 0.00072  # -> @4K = 2.95 (<10^3), @64K = 47.2 (>10^38 FP32 overflow!)
        if abs(lyap - target) < best_err:
            best_err = abs(lyap - target)
            best_w = w_cand

    T_long = 65536
    k_long, b_long, d_vec = build_resonant_and_bg_stream(T_long, d_k, signal_w=best_w, seed=101, d_slow=d_slow)
    gen_v = torch.Generator().manual_seed(555)
    v_long = torch.randn(T_long, d_k, generator=gen_v, dtype=torch.float64) / math.sqrt(d_k)
    w_long = torch.sigmoid(torch.randn(T_long, d_k, generator=gen_v, dtype=torch.float64))
    d_row = d_vec.unsqueeze(0)
    g_row = torch.log(d_row)

    variants = ["gdn2", "kda", "dclip", "beta_guard", "stable", "stable_no_rw"]
    sample_steps = set([31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 24575, 32767, 40959, 49151, 57343, 65535])

    trajs = {}
    for var in variants:
        S = torch.zeros(1, d_k, d_k, dtype=torch.float64)
        log_scale = 0.0
        checkpoints = []
        d_clip_count = 0
        d_slow_eff_sum = 0.0
        bg_unsafe_count = 0
        bg_eta_sum = 0.0

        for t in range(T_long):
            kt = k_long[t].unsqueeze(0)
            vt = v_long[t].unsqueeze(0)
            bt = b_long[t].unsqueeze(0)
            wt = w_long[t].unsqueeze(0)
            if var == "kda":
                bt_in = (bt * kt * kt).sum(dim=-1, keepdim=True).expand_as(bt)
                wt_in = bt_in
            else:
                bt_in = bt
                wt_in = wt

            if var == "dclip":
                d_eff, clipped = apply_dclip(d_row, kt, bt_in)
                d_clip_count += int(clipped[0, 0].item())
                d_slow_eff_sum += float(d_eff[0, 0].item())
            elif var == "beta_guard":
                _, unsafe, eta = apply_beta_guard(kt, bt_in, g_row, straight_through=False)
                bg_unsafe_count += int(unsafe.item())
                bg_eta_sum += float(eta.item())

            v_scaled = vt * math.exp(-log_scale * math.log(10.0)) if log_scale < 250 else torch.zeros_like(vt)
            S, _, _ = recurrent_step(var, S, kt, kt, v_scaled, d_row, bt_in, wt_in, g=g_row)

            frob = float(torch.linalg.matrix_norm(S, ord="fro").item())
            if frob > 1e50 or (0 < frob < 1e-50):
                log_scale += math.log10(frob)
                S = S / frob

            if t in sample_steps:
                actual_log10 = log_scale + math.log10(max(frob, 1e-300))
                sv = torch.linalg.svdvals(S)
                s2 = sv.square()
                erank = float((s2.sum() / s2[0, 0].clamp_min(1e-30)).item())
                checkpoints.append({"token": t + 1, "log10_norm": actual_log10, "erank": erank})

        trajs[var] = {
            "checkpoints": checkpoints,
            "slow_channel_dclip_frac": d_clip_count / T_long if var == "dclip" else None,
            "slow_channel_mean_d_after_clip": d_slow_eff_sum / T_long if var == "dclip" else None,
            "betaguard_unsafe_frac": bg_unsafe_count / T_long if var == "beta_guard" else None,
            "betaguard_mean_eta": bg_eta_sum / T_long if var == "beta_guard" else None,
        }

    return {"calibrated_signal_w": best_w, "d_slow": d_slow, "trajectories": trajs}


def chunkwise_gdn2_baseline(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GDN-2 single-triangular-solve chunkwise form (same structure as Stable GDN-2 without r_t/J/P_r)."""
    B, H, T, d_k = k.shape
    d_v = v.shape[-1]
    n_chunks = T // chunk_size
    S_in = torch.zeros(B, H, d_k, d_v, device=k.device, dtype=k.dtype)
    a = b * k
    z = w * v
    I_C = torch.eye(chunk_size, device=k.device, dtype=k.dtype)
    outputs = []
    for nc in range(n_chunks):
        s0, s1 = nc * chunk_size, (nc + 1) * chunk_size
        G = torch.cumsum(g[:, :, s0:s1, :], dim=-2)
        gamma = torch.exp(G)
        inv_gamma = 1.0 / gamma
        kc = k[:, :, s0:s1, :]
        ac = a[:, :, s0:s1, :]
        qc = q[:, :, s0:s1, :]
        zc = z[:, :, s0:s1, :]

        E = gamma * ac
        K_bar = kc * inv_gamma
        L = torch.tril(E @ K_bar.transpose(-1, -2), diagonal=-1)
        M_sys = I_C + L
        solve_dtype = torch.float32 if M_sys.dtype in (torch.bfloat16, torch.float16) else M_sys.dtype
        # Single concatenated triangular solve (equivalent to single UT solve in GDN-2)
        rhs = torch.cat([E, zc], dim=-1)
        solved = torch.linalg.solve_triangular(M_sys.to(solve_dtype), rhs.to(solve_dtype), upper=False, unitriangular=True).to(k.dtype)
        W_wy, U_wy = solved[..., :d_k], solved[..., d_k:]

        Delta = U_wy - W_wy @ S_in
        gamma_C = gamma[:, :, -1:, :]
        K_tail = K_bar * gamma_C
        Q_gamma = gamma * qc
        P_k = torch.tril(Q_gamma @ K_bar.transpose(-1, -2), diagonal=0)
        O_c = Q_gamma @ S_in + P_k @ Delta
        S_in = gamma_C.transpose(-1, -2) * S_in + K_tail.transpose(-1, -2) @ Delta
        outputs.append(O_c)
    return torch.cat(outputs, dim=-2), S_in


def benchmark_chunkwise_overhead(device: torch.device) -> list[dict]:
    from common import chunkwise_stable_gdn2

    B, H, d_k, d_v, C = 2, 8, 64, 64, 64
    rows = []
    for dtype_name, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        for T in [1024, 4096, 16384]:
            torch.manual_seed(0)
            q = l2_normalize(torch.randn(B, H, T, d_k, device=device, dtype=dtype))
            k = l2_normalize(torch.randn(B, H, T, d_k, device=device, dtype=dtype))
            v = torch.randn(B, H, T, d_v, device=device, dtype=dtype)
            g = -0.02 * torch.rand(B, H, T, d_k, device=device, dtype=dtype)
            b = torch.sigmoid(torch.randn(B, H, T, d_k, device=device, dtype=dtype))
            w = torch.sigmoid(torch.randn(B, H, T, d_v, device=device, dtype=dtype))

            def time_fn(fn):
                # Warmup
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                iters = 10 if T <= 4096 else 5
                for _ in range(iters):
                    fn()
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                return ms, mb

            ms_gdn2, mb_gdn2 = time_fn(lambda: chunkwise_gdn2_baseline(q, k, v, g, b, w, chunk_size=C))
            ms_stable, mb_stable = time_fn(lambda: chunkwise_stable_gdn2(q, k, v, g, b, w, chunk_size=C))
            rows.append({
                "dtype": dtype_name,
                "T": T,
                "gdn2_ms": ms_gdn2,
                "stable_ms": ms_stable,
                "overhead_ratio": ms_stable / ms_gdn2,
                "gdn2_peak_mb": mb_gdn2,
                "stable_peak_mb": mb_stable,
            })
    return rows


def main():
    t0 = time.time()
    print("1. Computing refined 2D Lyapunov phase diagram...")
    grid = compute_lyapunov_grid(d_k=64)
    print("   Sample row w=0.58:")
    for c in grid["cells"]:
        if abs(c["signal_w"] - 0.58) < 1e-6:
            print(f"     d={c['d_slow']:.4f} -> lyap10={c['lyap10']:+.5f}, 4K={c['pred_4k_log10']:+.2f}, 64K={c['pred_64k_log10']:+.1f}, erank4k={c['erank_4k']:.2f}")

    print("2. Tracing 64K detonation vs stabilization trajectories...")
    traj = run_64k_detonation_trajectories(d_k=64, d_slow=0.999)
    print(f"   Calibrated signal_w={traj['calibrated_signal_w']}")
    for var, info in traj["trajectories"].items():
        c4k = [c for c in info["checkpoints"] if c["token"] == 4096][0]
        c64k = [c for c in info["checkpoints"] if c["token"] == 65536][0]
        extra = ""
        if info["slow_channel_dclip_frac"] is not None:
            extra = f" | dclip_frac={info['slow_channel_dclip_frac']:.3f}, d_slow_eff={info['slow_channel_mean_d_after_clip']:.4f}"
        if info["betaguard_unsafe_frac"] is not None:
            extra = f" | unsafe_frac={info['betaguard_unsafe_frac']:.3f}, mean_eta={info['betaguard_mean_eta']:.4f}"
        print(
            f"   {var:12s}: @4K log10={c4k['log10_norm']:6.2f} erank={c4k['erank']:.2f} | "
            f"@64K log10={c64k['log10_norm']:6.2f} erank={c64k['erank']:.2f}{extra}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bench = []
    if device.type == "cuda":
        print("3. Benchmarking chunkwise speed/memory on RTX 3060...")
        bench = benchmark_chunkwise_overhead(device)
        for row in bench:
            print(
                f"   [{row['dtype']:4s} T={row['T']:5d}] gdn2={row['gdn2_ms']:6.2f}ms stable={row['stable_ms']:6.2f}ms "
                f"(x{row['overhead_ratio']:.2f}) peakMB=({row['gdn2_peak_mb']:.0f}->{row['stable_peak_mb']:.0f})"
            )

    payload = {
        "grid": grid,
        "trajectories_64k": traj,
        "chunkwise_benchmark": bench,
        "elapsed_sec": time.time() - t0,
    }
    (OUT_DIR / "probe3_lyapunov_results.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved probe3_lyapunov_results.json in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
