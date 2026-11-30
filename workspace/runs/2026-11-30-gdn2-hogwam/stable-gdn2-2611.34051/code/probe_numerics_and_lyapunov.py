"""Probe 3: Numerical/gradient singularities, chunkwise division overflow, and 4K->64K Lyapunov phase diagram."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    apply_beta_guard,
    apply_dclip,
    chunkwise_stable_gdn2,
    gdn2_erase_spectral_norm,
    l2_normalize,
    recurrent_step,
)

OUT_DIR = Path("code/sgdn2_probes")


def check_qualifications(device: torch.device) -> dict:
    torch.manual_seed(42)
    B, H, T, d_k, d_v = 2, 3, 128, 16, 16
    C = 32
    q = l2_normalize(torch.randn(B, H, T, d_k, dtype=torch.float64, device=device))
    k = l2_normalize(torch.randn(B, H, T, d_k, dtype=torch.float64, device=device))
    v = torch.randn(B, H, T, d_v, dtype=torch.float64, device=device)
    g = -F.softplus(torch.randn(B, H, T, d_k, dtype=torch.float64, device=device)) * 0.1
    d = torch.exp(g)
    b = torch.sigmoid(torch.randn(B, H, T, d_k, dtype=torch.float64, device=device))
    w = torch.sigmoid(torch.randn(B, H, T, d_v, dtype=torch.float64, device=device))

    O_chunk, S_chunk, _ = chunkwise_stable_gdn2(q, k, v, g, b, w, chunk_size=C)

    S = torch.zeros(B, H, d_k, d_v, dtype=torch.float64, device=device)
    outs = []
    for t in range(T):
        S, o, _ = recurrent_step(
            "stable", S, q[:, :, t], k[:, :, t], v[:, :, t], d[:, :, t], b[:, :, t], w[:, :, t], g=g[:, :, t], eps_sqrt=0.0
        )
        outs.append(o)
    O_rec = torch.stack(outs, dim=-2)
    max_o_err = float((O_chunk - O_rec).abs().max().item())
    max_s_err = float((S_chunk - S).abs().max().item())

    # Check non-expansiveness of D-Clip, beta-Guard, and Stable GDN-2 transition matrices M_t
    n_test = 200
    k_t = l2_normalize(torch.randn(n_test, d_k, dtype=torch.float64))
    b_t = torch.rand(n_test, d_k, dtype=torch.float64)
    g_t = -torch.rand(n_test, d_k, dtype=torch.float64) * 0.2
    d_t = torch.exp(g_t)

    d_dc, _ = apply_dclip(d_t, k_t, b_t)
    b_bg, _, _ = apply_beta_guard(k_t, b_t, g_t, straight_through=False)

    I = torch.eye(d_k, dtype=torch.float64)
    norms_gdn2, norms_dc, norms_bg, norms_sym = [], [], [], []
    for i in range(n_test):
        ki = k_t[i : i + 1].T
        A_gdn2 = I - ki @ (b_t[i : i + 1] * k_t[i : i + 1])
        A_bg = I - ki @ (b_bg[i : i + 1] * k_t[i : i + 1])
        ui = torch.sqrt(b_t[i : i + 1]) * k_t[i : i + 1]
        A_sym = I - ui.T @ ui
        norms_gdn2.append(float(torch.linalg.matrix_norm(A_gdn2 @ torch.diag(d_t[i]), ord=2)))
        norms_dc.append(float(torch.linalg.matrix_norm(A_gdn2 @ torch.diag(d_dc[i]), ord=2)))
        norms_bg.append(float(torch.linalg.matrix_norm(A_bg @ torch.diag(d_t[i]), ord=2)))
        norms_sym.append(float(torch.linalg.matrix_norm(A_sym @ torch.diag(d_t[i]), ord=2)))

    return {
        "chunk_vs_rec_max_output_err_fp64": max_o_err,
        "chunk_vs_rec_max_state_err_fp64": max_s_err,
        "max_M_norm_gdn2": max(norms_gdn2),
        "max_M_norm_dclip": max(norms_dc),
        "max_M_norm_betaguard": max(norms_bg),
        "max_M_norm_stable": max(norms_sym),
    }


def audit_gradient_singularities() -> dict:
    """Audit sqrt(1 - exp(2g)) and sqrt(sigmoid(z)) forward truncation & backward NaNs in BF16/FP32."""
    g_vals = np.logspace(-9, 0.7, 72)  # |g| from 1e-9 to ~5
    g_vals = -g_vals

    res_decay = {}
    for dtype_name, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        rows = []
        for gv in g_vals:
            ref_g = torch.tensor(gv, dtype=torch.float64, requires_grad=True)
            ref_val = torch.sqrt(-torch.expm1(2.0 * ref_g))
            ref_val.backward()
            ref_grad = float(ref_g.grad.item())
            ref_f = float(ref_val.item())

            # Method 1: naive torch.sqrt(1 - exp(g)^2)
            g1 = torch.tensor(gv, dtype=dtype, requires_grad=True)
            y1 = torch.sqrt(1.0 - torch.exp(g1).square())
            y1.backward()
            grad1 = float(g1.grad.item())

            # Method 2: clamped torch.sqrt((1 - exp(g)^2).clamp_min(0))
            g2 = torch.tensor(gv, dtype=dtype, requires_grad=True)
            y2 = torch.sqrt((1.0 - torch.exp(g2).square()).clamp_min(0.0))
            y2.backward()
            grad2 = float(g2.grad.item())

            # Method 3: expm1 in fp32
            g3 = torch.tensor(gv, dtype=dtype, requires_grad=True)
            y3 = torch.sqrt((-torch.expm1(2.0 * g3.float())).clamp_min(0.0)).to(dtype)
            y3.backward()
            grad3 = float(g3.grad.item())

            # Method 4: expm1 with eps=1e-12
            g4 = torch.tensor(gv, dtype=dtype, requires_grad=True)
            y4 = torch.sqrt((-torch.expm1(2.0 * g4.float())).clamp_min(0.0) + 1e-12).to(dtype)
            y4.backward()
            grad4 = float(g4.grad.item())

            rows.append({
                "abs_g": float(-gv),
                "d": float(math.exp(gv)),
                "ref_val": ref_f,
                "ref_grad": ref_grad,
                "naive_val": float(y1.item()),
                "naive_grad": grad1,
                "clamped_val": float(y2.item()),
                "clamped_grad": grad2,
                "expm1_val": float(y3.item()),
                "expm1_grad": grad3,
                "expm1_eps_val": float(y4.item()),
                "expm1_eps_grad": grad4,
            })
        res_decay[dtype_name] = rows

    # Also audit sqrt(sigmoid(z)) naive vs MemT-1.0 exp(0.5*logsigmoid(z))
    z_vals = np.linspace(-30.0, 5.0, 36)
    res_erase = {}
    for dtype_name, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        rows = []
        for zv in z_vals:
            ref_z = torch.tensor(zv, dtype=torch.float64, requires_grad=True)
            ref_y = torch.exp(0.5 * F.logsigmoid(ref_z))
            ref_y.backward()

            z1 = torch.tensor(zv, dtype=dtype, requires_grad=True)
            y1 = torch.sqrt(torch.sigmoid(z1))
            y1.backward()

            z2 = torch.tensor(zv, dtype=dtype, requires_grad=True)
            y2 = torch.exp(0.5 * F.logsigmoid(z2.float())).to(dtype)
            y2.backward()

            rows.append({
                "z": float(zv),
                "ref_val": float(ref_y.item()),
                "ref_grad": float(ref_z.grad.item()),
                "naive_val": float(y1.item()),
                "naive_grad": float(z1.grad.item()),
                "memt_val": float(y2.item()),
                "memt_grad": float(z2.grad.item()),
            })
        res_erase[dtype_name] = rows

    return {"decay_sqrt_1_minus_d2": res_decay, "erase_sqrt_b": res_erase}


def audit_chunkwise_overflow_and_speed(device: torch.device) -> dict:
    """Test Stable GDN-2 Eqs. (19)-(24) prefix-division overflow vs chunk size & decay."""
    torch.manual_seed(0)
    B, H, d_k, d_v = 2, 4, 64, 64
    results = []
    for dtype_name, dtype in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        for C in [32, 64, 128, 256]:
            T = max(256, C * 2)
            for regime, g_scale in [("mild_0.05", 0.05), ("medium_0.5", 0.5), ("fast_1.5", 1.5)]:
                q = l2_normalize(torch.randn(B, H, T, d_k, device=device, dtype=dtype))
                k = l2_normalize(torch.randn(B, H, T, d_k, device=device, dtype=dtype))
                v = torch.randn(B, H, T, d_v, device=device, dtype=dtype)
                # Multi-timescale log decay spanning [1e-4, g_scale] across channels
                rates = torch.logspace(-4, math.log10(g_scale), d_k, device=device, dtype=torch.float32)
                g = -rates.view(1, 1, 1, d_k) * (0.5 + torch.rand(B, H, T, d_k, device=device, dtype=torch.float32))
                g = g.to(dtype)
                b = torch.sigmoid(torch.randn(B, H, T, d_k, device=device, dtype=dtype))
                w = torch.sigmoid(torch.randn(B, H, T, d_v, device=device, dtype=dtype))
                O, S, stats = chunkwise_stable_gdn2(q, k, v, g, b, w, chunk_size=C)
                results.append({
                    "dtype": dtype_name,
                    "chunk_size": C,
                    "regime": regime,
                    "nonfinite_count": int(stats["nonfinite_count"].item()),
                    "output_total_elems": int(O.numel() + S.numel()),
                    "max_inv_gamma": float(stats["max_inv_gamma"].item()),
                })
    return {"chunk_overflow": results}


def run_lyapunov_phase_diagram(device: torch.device) -> dict:
    """Measure top Lyapunov exponent and rank-1 collapse across (decay d, temporal persistence rho_k, erase contrast)."""
    # Small matrix steps (64x8 / 64x64) run much faster on CPU due to zero CUDA launch overhead.
    cpu = torch.device("cpu")
    torch.manual_seed(123)
    d_k = 64
    # Anisotropic post-SiLU-like key channel profile matching Muir's ~6-7/128 participation ratio
    idx = torch.arange(1, d_k + 1, device=cpu, dtype=torch.float64)
    profile = idx.pow(-0.6)
    profile = profile / profile.norm()

    def sample_correlated_keys_and_gates(T: int, batch: int, rho_k: float, sigma_b: float, seed: int):
        gen = torch.Generator(device=cpu).manual_seed(seed)
        raw_k = torch.randn(batch, T, d_k, generator=gen, device=cpu, dtype=torch.float64)
        # Apply AR(1) temporal correlation across tokens (models Conv+SiLU & phrase persistence)
        if rho_k > 0:
            x = torch.zeros_like(raw_k)
            cur = raw_k[:, 0]
            s = math.sqrt(1.0 - rho_k * rho_k)
            for t in range(T):
                cur = rho_k * cur + s * raw_k[:, t]
                x[:, t] = cur
            raw_k = x
        k_act = F.silu(raw_k) * profile.view(1, 1, d_k)
        k_norm = l2_normalize(k_act)

        # Erase gate with controlled logit std sigma_b (centered near 0 -> b ~ 0.5)
        raw_b = torch.randn(batch, T, d_k, generator=gen, device=cpu, dtype=torch.float64)
        if rho_k > 0:
            xb = torch.zeros_like(raw_b)
            curb = raw_b[:, 0]
            s = math.sqrt(1.0 - rho_k * rho_k)
            for t in range(T):
                curb = rho_k * curb + s * raw_b[:, t]
                xb[:, t] = curb
            raw_b = xb
        b = torch.sigmoid(sigma_b * raw_b)
        return k_norm, b

    # Grid over base decay d and temporal correlation rho_k at realistic sigma_b=2.0
    d_grid = [0.95, 0.97, 0.985, 0.992, 0.996, 0.999, 0.9997]
    rho_grid = [0.0, 0.3, 0.5, 0.7, 0.85, 0.93]
    T_lyap = 4096
    batch = 4

    grid_results = []
    for rho_k in rho_grid:
        k_seq, b_seq = sample_correlated_keys_and_gates(T_lyap, batch, rho_k, sigma_b=2.0, seed=7)
        for d_base in d_grid:
            # Channel-wise decay anchored with slowest channel at d_base (power-law timescales)
            taus = torch.logspace(math.log10(4.0), math.log10(max(5.0, -1.0 / math.log(d_base))), d_k, device=cpu, dtype=torch.float64)
            d_vec = torch.exp(-1.0 / taus)
            d_vec[-1] = d_base

            # Track exact top state vector / 8-column state in log-rescaled float64 to estimate Lyapunov exponent & erank
            S = torch.eye(d_k, 8, device=cpu, dtype=torch.float64)
            S = S / torch.linalg.matrix_norm(S, ord="fro")
            log10_norm = torch.zeros(batch, device=cpu, dtype=torch.float64)
            S_b = S.unsqueeze(0).expand(batch, -1, -1).clone()
            frac_gt1 = 0.0

            rho_A_all, _, _ = gdn2_erase_spectral_norm(k_seq, b_seq)
            frac_gt1 = float((rho_A_all * d_base > 1.0).float().mean().item())

            for t in range(T_lyap):
                kt = k_seq[:, t]
                bt = b_seq[:, t]
                S_dec = d_vec.view(1, d_k, 1) * S_b
                a = bt * kt
                read = torch.einsum("bk,bkv->bv", a, S_dec)
                S_b = S_dec - torch.einsum("bk,bv->bkv", kt, read)

                norms = torch.linalg.matrix_norm(S_b, ord="fro").clamp_min(1e-300)
                log10_norm += torch.log10(norms)
                S_b = S_b / norms.view(batch, 1, 1)

            sv = torch.linalg.svdvals(S_b)
            s2 = sv.square()
            erank_vals = (s2.sum(dim=-1) / s2[:, 0].clamp_min(1e-30)).mean().item()
            lyap10 = float((log10_norm / T_lyap).mean().item())
            t_fp32 = 38.0 / lyap10 if lyap10 > 1e-6 else float("inf")
            grid_results.append({
                "rho_k": rho_k,
                "d_slow": d_base,
                "lyap10_per_token": lyap10,
                "pred_4k_log10": lyap10 * 4096,
                "pred_64k_log10": lyap10 * 65536,
                "est_fp32_overflow_tokens": t_fp32,
                "erank_at_4k": float(erank_vals),
                "frac_A_times_dmax_gt1": frac_gt1,
            })

    # Also trace 65,536-token trajectories across stabilization schemes under a detonating regime
    # (rho_k=0.75, d_slow=0.999, sigma_b=2.0) WITH realistic writes v_t ~ N(0, I/d_k)
    T_long = 65536
    k_long, b_long = sample_correlated_keys_and_gates(T_long, 1, rho_k=0.75, sigma_b=2.0, seed=99)
    gen_v = torch.Generator(device=cpu).manual_seed(999)
    v_long = torch.randn(1, T_long, d_k, generator=gen_v, device=cpu, dtype=torch.float64) / math.sqrt(d_k)
    w_long = torch.sigmoid(torch.randn(1, T_long, d_k, generator=gen_v, device=cpu, dtype=torch.float64))
    taus = torch.logspace(math.log10(4.0), math.log10(-1.0 / math.log(0.999)), d_k, device=cpu, dtype=torch.float64)
    d_vec = torch.exp(-1.0 / taus).view(1, d_k)
    d_vec[0, -1] = 0.999
    g_vec = torch.log(d_vec)

    traj_variants = ["gdn2", "kda", "dclip", "beta_guard", "stable", "stable_no_rw"]
    traj_out = {}
    sample_steps = set([63, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 49151, 65535])

    for var in traj_variants:
        S = torch.zeros(1, d_k, d_k, device=cpu, dtype=torch.float64)
        log_scale = 0.0
        checkpoints = []
        d_clip_count = 0
        d_slow_eff_sum = 0.0
        bg_unsafe_count = 0
        bg_eta_sum = 0.0
        for t in range(T_long):
            kt = k_long[:, t]
            vt = v_long[:, t]
            bt = b_long[:, t]
            wt = w_long[:, t]
            if var == "kda":
                bt_in = (bt * kt * kt).sum(dim=-1, keepdim=True).expand_as(bt)
                wt_in = bt_in
            else:
                bt_in = bt
                wt_in = wt

            if var == "dclip":
                d_eff, clipped = apply_dclip(d_vec, kt, bt_in)
                d_clip_count += int(clipped[0, -1].item())
                d_slow_eff_sum += float(d_eff[0, -1].item())
            elif var == "beta_guard":
                _, unsafe, eta = apply_beta_guard(kt, bt_in, g_vec, straight_through=False)
                bg_unsafe_count += int(unsafe.item())
                bg_eta_sum += float(eta.item())

            S, _, _ = recurrent_step(
                var, S, kt, kt, vt * math.exp(-log_scale * math.log(10.0)), d_vec, bt_in, wt_in, g=g_vec
            )
            frob = float(torch.linalg.matrix_norm(S, ord="fro").item())
            if frob > 1e100 or (0 < frob < 1e-100):
                shift = math.log10(frob)
                S = S / frob
                log_scale += shift

            if t in sample_steps:
                actual_log10 = log_scale + math.log10(max(frob, 1e-300))
                sv = torch.linalg.svdvals(S)
                s2 = sv.square()
                erank = float((s2.sum() / s2[0, 0].clamp_min(1e-30)).item())
                checkpoints.append({
                    "token": t + 1,
                    "log10_norm": actual_log10,
                    "erank": erank,
                })

        traj_out[var] = {
            "checkpoints": checkpoints,
            "slow_channel_dclip_frac": d_clip_count / T_long if var == "dclip" else None,
            "slow_channel_mean_d_after_clip": d_slow_eff_sum / T_long if var == "dclip" else None,
            "betaguard_unsafe_frac": bg_unsafe_count / T_long if var == "beta_guard" else None,
            "betaguard_mean_eta": bg_eta_sum / T_long if var == "beta_guard" else None,
        }

    return {"lyapunov_grid": grid_results, "long_trajectories_64k": traj_out}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running Probe 3 on device:", device)
    t0 = time.time()
    qual = check_qualifications(device)
    print("Qualification:", json.dumps(qual, indent=2))

    grad_audit = audit_gradient_singularities()
    # Print concise summary of grad audit
    for dt in ["fp32", "bf16"]:
        rows = grad_audit["decay_sqrt_1_minus_d2"][dt]
        naive_nans = sum(1 for r in rows if not math.isfinite(r["naive_grad"]))
        clamp_nans = sum(1 for r in rows if not math.isfinite(r["clamped_grad"]))
        expm1_nans = sum(1 for r in rows if not math.isfinite(r["expm1_grad"]))
        expm1_eps_nans = sum(1 for r in rows if not math.isfinite(r["expm1_eps_grad"]))
        zero_trunc_g = max([r["abs_g"] for r in rows if r["naive_val"] == 0.0], default=0.0)
        print(f"[sqrt(1-d^2) {dt}] naive_nan={naive_nans}/{len(rows)} clamp_nan={clamp_nans}/{len(rows)} "
              f"expm1_nan={expm1_nans}/{len(rows)} expm1_eps_nan={expm1_eps_nans}/{len(rows)} naive_zero_below_|g|={zero_trunc_g:.2e}")

    chunk_audit = audit_chunkwise_overflow_and_speed(device)
    for row in chunk_audit["chunk_overflow"]:
        if row["nonfinite_count"] > 0 or row["chunk_size"] in (64, 256):
            print(f"[chunk {row['dtype']} C={row['chunk_size']} {row['regime']}] nonfinite={row['nonfinite_count']} max_inv_gamma={row['max_inv_gamma']:.3e}")

    lyap = run_lyapunov_phase_diagram(device)
    print("64K trajectories summary:")
    for var, info in lyap["long_trajectories_64k"].items():
        c4k = [c for c in info["checkpoints"] if c["token"] == 4096][0]
        c64k = [c for c in info["checkpoints"] if c["token"] == 65536][0]
        extra = ""
        if info["slow_channel_dclip_frac"] is not None:
            extra = f" | dclip_frac={info['slow_channel_dclip_frac']:.3f}, d_slow_eff={info['slow_channel_mean_d_after_clip']:.4f} (orig 0.9990)"
        if info["betaguard_unsafe_frac"] is not None:
            extra = f" | unsafe_frac={info['betaguard_unsafe_frac']:.3f}, mean_eta={info['betaguard_mean_eta']:.4f}"
        print(f"  {var:12s}: @4K log10={c4k['log10_norm']:6.2f} erank={c4k['erank']:.2f} | @64K log10={c64k['log10_norm']:6.2f} erank={c64k['erank']:.2f}{extra}")

    payload = {
        "qualification": qual,
        "grad_audit": grad_audit,
        "chunk_audit": chunk_audit,
        "lyapunov": lyap,
        "elapsed_sec": time.time() - t0,
    }
    (OUT_DIR / "probe3_results.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved probe3_results.json in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
