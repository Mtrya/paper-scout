"""Fast parallel chunkwise forward (differentiable via PyTorch autograd) for all 7 variants.

Pre-computes intra-chunk WY factors (W_wy, U_wy, P_u, P_r, U_tail, R_tail) in parallel
across all chunks with a single batched triangular solve, then scans across chunks.
"""

from __future__ import annotations

import torch

from common import apply_beta_guard, apply_dclip


def chunkwise_recurrent(
    variant: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    chunk_size: int = 16,
    eps_sqrt: float = 1e-12,
    collect_telemetry: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Unified differentiable chunkwise forward for all 7 variants.

    Inputs:
        q, k, g, b: [B, T, H, d_k]
        v, w:       [B, T, H, d_v]
    Returns:
        out: [B, T, H, d_v]
        telemetry: dict (populated only if collect_telemetry=True)
    """
    B, T, H, d_k = k.shape
    d_v = v.shape[-1]
    assert T % chunk_size == 0, f"T={T} must be divisible by chunk_size={chunk_size}"
    N = T // chunk_size
    C = chunk_size

    # Transpose to [B, H, T, D]
    qt = q.permute(0, 2, 1, 3).contiguous()
    kt = k.permute(0, 2, 1, 3).contiguous()
    vt = v.permute(0, 2, 1, 3).contiguous()
    gt = g.permute(0, 2, 1, 3).contiguous()
    bt = b.permute(0, 2, 1, 3).contiguous()
    wt = w.permute(0, 2, 1, 3).contiguous()

    z = wt * vt
    g_eff = gt

    extra_clip = None
    extra_unsafe = None
    extra_eta = None
    write_coeff = None

    if variant == "gdn2":
        u = kt
        a = bt * kt
        r = None
        write_coeff = torch.ones_like(kt)
    elif variant == "kda":
        beta = bt[..., :1]
        u = kt
        a = beta * kt
        z = beta * vt
        r = None
        write_coeff = beta.expand_as(kt)
    elif variant == "dclip":
        d_raw = torch.exp(gt)
        d_eff, clipped = apply_dclip(d_raw, kt, bt)
        g_eff = torch.log(d_eff.clamp_min(1e-12))
        u = kt
        a = bt * kt
        r = None
        extra_clip = clipped
        write_coeff = torch.ones_like(kt)
    elif variant == "beta_guard":
        b_eff, unsafe, eta = apply_beta_guard(kt, bt, gt, straight_through=True)
        u = kt
        a = b_eff * kt
        r = None
        extra_unsafe = unsafe
        extra_eta = eta
        write_coeff = torch.ones_like(kt)
    elif variant in ("stable", "stable_no_rw", "stable_no_dr"):
        sqrt_b = torch.sqrt(bt.clamp_min(eps_sqrt))
        u = sqrt_b * kt
        a = u
        if variant == "stable":
            res_scale = torch.sqrt((-torch.expm1(2.0 * gt)).clamp_min(0.0) + eps_sqrt)
            r = res_scale * (kt - u)
            write_coeff = sqrt_b + res_scale * (1.0 - sqrt_b)
        elif variant == "stable_no_rw":
            r = None
            write_coeff = sqrt_b
        else:
            r = kt - u
            write_coeff = torch.ones_like(kt)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    # Reshape into [B, H, N, C, D]
    qc = qt.view(B, H, N, C, d_k)
    uc = u.view(B, H, N, C, d_k)
    ac = a.view(B, H, N, C, d_k)
    zc = z.view(B, H, N, C, d_v)
    gc = g_eff.view(B, H, N, C, d_k)

    G = torch.cumsum(gc, dim=-2)
    # Clamp exponential argument for numerical safety in extreme decay regimes while preserving grads
    gamma = torch.exp(G)
    inv_gamma = torch.exp(-G.clamp_min(-25.0))

    E = gamma * ac
    U_bar = uc * inv_gamma
    L = torch.tril(E @ U_bar.transpose(-1, -2), diagonal=-1)
    I_C = torch.eye(C, device=k.device, dtype=k.dtype).view(1, 1, 1, C, C)
    M_sys = I_C + L

    if r is not None:
        rc = r.view(B, H, N, C, d_k)
        R_bar = rc * inv_gamma
        J = torch.tril(E @ R_bar.transpose(-1, -2), diagonal=-1)
        rhs_z = zc - J @ zc
    else:
        R_bar = None
        rhs_z = zc

    # Single batched triangular solve across [B, H, N, C, d_k + d_v]
    rhs = torch.cat([E, rhs_z], dim=-1)
    solved = torch.linalg.solve_triangular(M_sys, rhs, upper=False, unitriangular=True)
    W_wy = solved[..., :d_k]
    U_wy = solved[..., d_k:]

    gamma_C = gamma[..., -1:, :]  # [B, H, N, 1, d_k]
    U_tail = U_bar * gamma_C
    Q_gamma = gamma * qc
    P_u = torch.tril(Q_gamma @ U_bar.transpose(-1, -2), diagonal=0)

    if R_bar is not None:
        R_tail = R_bar * gamma_C
        P_r = torch.tril(Q_gamma @ R_bar.transpose(-1, -2), diagonal=0)
    else:
        R_tail = None
        P_r = None

    # Scan across N chunks
    S_in = torch.zeros(B, H, d_k, d_v, device=k.device, dtype=k.dtype)
    outs = []
    frob_acc = 0.0
    row_e_acc = torch.zeros(d_k, device=k.device) if collect_telemetry else None
    erank_acc = 0.0

    for nc in range(N):
        W_n = W_wy[:, :, nc]
        U_n = U_wy[:, :, nc]
        Qg_n = Q_gamma[:, :, nc]
        Pu_n = P_u[:, :, nc]
        Ut_n = U_tail[:, :, nc]
        gC_n = gamma_C[:, :, nc].transpose(-1, -2)  # [B, H, d_k, 1]

        Delta = U_n - W_n @ S_in
        if P_r is not None:
            zc_n = zc[:, :, nc]
            O_c = Qg_n @ S_in + Pu_n @ Delta + P_r[:, :, nc] @ zc_n
            S_in = gC_n * S_in + Ut_n.transpose(-1, -2) @ Delta + R_tail[:, :, nc].transpose(-1, -2) @ zc_n
        else:
            O_c = Qg_n @ S_in + Pu_n @ Delta
            S_in = gC_n * S_in + Ut_n.transpose(-1, -2) @ Delta
        outs.append(O_c)

        if collect_telemetry:
            with torch.no_grad():
                fn = torch.linalg.matrix_norm(S_in, ord="fro")
                frob_acc += float(fn.mean().item())
                row_e_acc += S_in.square().sum(dim=-1).mean(dim=(0, 1))
                if nc in (N // 2 - 1, N - 1):
                    sv = torch.linalg.svdvals(S_in)
                    s2 = sv.square()
                    erank_acc += float((s2.sum(dim=-1) / s2[..., 0].clamp_min(1e-12)).mean().item())

    O_all = torch.cat(outs, dim=-2)  # [B, H, T, d_v]
    out = O_all.permute(0, 2, 1, 3).contiguous()  # [B, T, H, d_v]

    telemetry = {}
    if collect_telemetry:
        with torch.no_grad():
            d_eff_t = torch.exp(g_eff)
            telemetry = {
                "b_mean_by_band": [
                    float(bt[..., :5].mean().item()),
                    float(bt[..., 5:11].mean().item()),
                    float(bt[..., 11:].mean().item()),
                ],
                "p_mean_by_band": [
                    float(write_coeff[..., :5].mean().item()),
                    float(write_coeff[..., 5:11].mean().item()),
                    float(write_coeff[..., 11:].mean().item()),
                ],
                "d_mean_by_band": [
                    float(d_eff_t[..., :5].mean().item()),
                    float(d_eff_t[..., 5:11].mean().item()),
                    float(d_eff_t[..., 11:].mean().item()),
                ],
                "row_energy_by_band": [
                    float(row_e_acc[:5].mean().item() / N),
                    float(row_e_acc[5:11].mean().item() / N),
                    float(row_e_acc[11:].mean().item() / N),
                ],
                "w_mean": float(wt.mean().item()),
                "mean_frob": frob_acc / N,
                "mean_erank_mid_end": erank_acc / 2.0,
                "dclip_rate_by_band": (
                    [
                        float(extra_clip[..., :5].float().mean().item()),
                        float(extra_clip[..., 5:11].float().mean().item()),
                        float(extra_clip[..., 11:].float().mean().item()),
                    ]
                    if extra_clip is not None
                    else [0.0, 0.0, 0.0]
                ),
                "betaguard_unsafe_frac": float(extra_unsafe.float().mean().item()) if extra_unsafe is not None else 0.0,
                "betaguard_mean_eta": float(extra_eta.mean().item()) if extra_eta is not None else 1.0,
            }
    return out, telemetry
