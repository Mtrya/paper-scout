"""Exact reference implementations of GDN-2, KDA, D-Clip, beta-Guard, and Stable GDN-2 variants.

Verified against:
- GDN-2 (arXiv:2605.22791) Eq. 10 & NVlabs/GatedDeltaNet-2 chunk_gdn2.py (_gdn2_beta_guard_fwd_kernel)
- KDA (arXiv:2510.26692) Eq. 1
- D-Clip (Su Jianlin, spaces.ac.cn/archives/11945)
- Stable GDN-2 (arXiv:2611.34051) Eqs. 11-14 and Eqs. 19-24
- SGDN-2 w/o RW (MemTensor/MemT-1.0 inference formulation)
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True).clamp_min(eps))


def gdn2_erase_spectral_norm(k: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Theorem 3.1 / Su #11945 spectral norm of A = I - k (b * k)^T.

    Args:
        k: unit-norm keys [..., d_k]
        b: erase gate [..., d_k]
    Returns:
        rho: ||A||_2 [...]
        mu: k^T (b * k) [...]
        gamma: ||b * k - mu * k||_2 [...]
    """
    k2 = k * k
    mu = (b * k2).sum(dim=-1)
    nu = (b * b * k2).sum(dim=-1)
    gamma2 = (nu - mu * mu).clamp_min(0.0)
    gamma = torch.sqrt(gamma2)
    rho = 0.5 * (torch.sqrt(mu * mu + gamma2) + torch.sqrt((2.0 - mu).square() + gamma2))
    return rho, mu, gamma


def apply_dclip(d: torch.Tensor, k: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """D-Clip (Su, spaces.ac.cn/archives/11945): d_clipped = min(d, 1 / ||A||_2).

    Returns clipped d and boolean mask of clipped entries.
    """
    rho, _, _ = gdn2_erase_spectral_norm(k, b)
    cap = (1.0 / rho.clamp_min(1.0)).unsqueeze(-1)
    clipped = d > cap
    return torch.minimum(d, cap), clipped


def apply_beta_guard(
    k: torch.Tensor,
    b: torch.Tensor,
    g: torch.Tensor,
    margin: float = 1.0 / 32.0,
    straight_through: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact NVlabs/GatedDeltaNet-2 Beta-Contrast Guard (_gdn2_beta_guard_fwd_kernel).

    Args:
        k: L2-normalized keys [..., d_k]
        b: erase gate [..., d_k]
        g: log-decay <= 0 [..., d_k]
    Returns:
        b_eff: guarded erase gate
        unsafe: boolean mask of triggered rows [...]
        eta: contrast shrink factor in [0, 1] [...]
    """
    with torch.no_grad():
        k2 = k * k
        n = k2.sum(dim=-1)
        a = (b * k2).sum(dim=-1)
        nu = (b * b * k2).sum(dim=-1)
        r2 = (n * nu - a * a).clamp_min(0.0)

        g_max = g.max(dim=-1).values
        c2 = torch.exp(-2.0 * g_max)
        r2_crit = ((c2 - 1.0) * (1.0 - (1.0 - a).square() / c2)).clamp_min(0.0)

        has_key = n > 1e-20
        unsafe = has_key & (r2 > r2_crit)

        mu = a / n.clamp_min(1e-20)
        eta = torch.sqrt((1.0 - margin) * r2_crit / r2.clamp_min(1e-30)).clamp(0.0, 1.0)
        eta_eff = torch.where(unsafe, eta, torch.ones_like(eta))

        projected = mu.unsqueeze(-1) + eta.unsqueeze(-1) * (b - mu.unsqueeze(-1))
        b_guarded = torch.where(unsafe.unsqueeze(-1), projected, b)

    if straight_through:
        b_eff = b + (b_guarded - b).detach()
    else:
        b_eff = b_guarded
    return b_eff, unsafe, eta_eff


def recurrent_step(
    variant: str,
    S: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    d: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor | None = None,
    eps_sqrt: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Single-step recurrence across batch/head leading dims [..., d_k], state [..., d_k, d_v].

    Supported variants:
      - 'gdn2': (I - k (b*k)^T) D S + k (w*v)^T
      - 'kda': b is scalar or broadcast [..., 1], (I - beta k k^T) D S + beta k v^T
               (if w is passed as beta broadcast, w*v = beta*v)
      - 'dclip': GDN-2 with d <- min(d, 1/||A||_2)
      - 'beta_guard': GDN-2 with beta-contrast guard on b
      - 'stable': (I - u u^T) D S + (u + r) (w*v)^T, u = sqrt(b)*k, r = sqrt(1-d^2)*(k-u)
      - 'stable_no_rw': MemT-1.0 / FG2-GDN+ style, r = 0
      - 'stable_no_dr': r = k - u (total write key = k)
    """
    z = w * v
    info: dict[str, torch.Tensor] = {}

    if variant == "gdn2":
        a = b * k
        write_k = k
        d_eff = d
    elif variant == "kda":
        # b is scalar [..., 1] or averaged; we assume caller passes scalar beta in b[..., :1]
        beta = b[..., :1]
        a = beta * k
        write_k = k
        z = beta * v
        d_eff = d
    elif variant == "dclip":
        d_eff, clipped = apply_dclip(d, k, b)
        a = b * k
        write_k = k
        info["clipped"] = clipped
    elif variant == "beta_guard":
        if g is None:
            g = torch.log(d.clamp_min(1e-12))
        b_eff, unsafe, eta = apply_beta_guard(k, b, g)
        a = b_eff * k
        write_k = k
        d_eff = d
        info["unsafe"] = unsafe
        info["eta"] = eta
    elif variant in ("stable", "stable_no_rw", "stable_no_dr"):
        sqrt_b = torch.sqrt(b.clamp_min(eps_sqrt))
        u = sqrt_b * k
        a = u
        d_eff = d
        if variant == "stable":
            if g is not None:
                res_scale = torch.sqrt((-torch.expm1(2.0 * g)).clamp_min(0.0) + eps_sqrt)
            else:
                res_scale = torch.sqrt((1.0 - d * d).clamp_min(0.0) + eps_sqrt)
            r = res_scale * (k - u)
            write_k = u + r
        elif variant == "stable_no_rw":
            write_k = u
        else:  # stable_no_dr
            write_k = k
        info["write_key_coeff"] = write_k / torch.where(k.abs() > 1e-12, k, torch.ones_like(k))
    else:
        raise ValueError(f"Unknown variant: {variant}")

    # Apply diagonal decay: S_dec = D * S
    S_dec = d_eff.unsqueeze(-1) * S
    if variant in ("stable", "stable_no_rw", "stable_no_dr"):
        # S_next = (I - u u^T) S_dec + write_k z^T
        read_old = torch.einsum("...k,...kv->...v", u, S_dec)
        S_next = S_dec - torch.einsum("...k,...v->...kv", u, read_old) + torch.einsum(
            "...k,...v->...kv", write_k, z
        )
    else:
        # S_next = S_dec - k (a^T S_dec) + k z^T
        read_old = torch.einsum("...k,...kv->...v", a, S_dec)
        S_next = S_dec + torch.einsum("...k,...v->...kv", write_k, z - read_old)

    out = torch.einsum("...k,...kv->...v", q, S_next)
    return S_next, out, info


def chunkwise_stable_gdn2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    chunk_size: int = 64,
    S_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Exact implementation of Stable GDN-2 Section 4.3 Eqs. (19)-(24).

    Shapes:
        q, k: [B, H, T, d_k]
        v, w: [B, H, T, d_v]
        g, b: [B, H, T, d_k] (g <= 0 log-decay)
    Returns:
        O: [B, H, T, d_v]
        S_final: [B, H, d_k, d_v]
        stats: overflow / condition telemetry
    """
    B, H, T, d_k = k.shape
    d_v = v.shape[-1]
    assert T % chunk_size == 0, "T must be a multiple of chunk_size"
    n_chunks = T // chunk_size

    if S_init is None:
        S_in = torch.zeros(B, H, d_k, d_v, device=k.device, dtype=k.dtype)
    else:
        S_in = S_init.clone()

    u = torch.sqrt(b.clamp_min(0.0)) * k
    res_scale = torch.sqrt((-torch.expm1(2.0 * g)).clamp_min(0.0))
    r = res_scale * (k - u)
    z = w * v

    outputs = []
    nonfinite_count = 0
    max_inv_gamma = 0.0
    I_C = torch.eye(chunk_size, device=k.device, dtype=k.dtype)

    for nc in range(n_chunks):
        s0, s1 = nc * chunk_size, (nc + 1) * chunk_size
        gc = g[:, :, s0:s1, :]
        G = torch.cumsum(gc, dim=-2)
        gamma = torch.exp(G)

        uc = u[:, :, s0:s1, :]
        rc = r[:, :, s0:s1, :]
        qc = q[:, :, s0:s1, :]
        zc = z[:, :, s0:s1, :]

        E = gamma * uc
        inv_gamma = 1.0 / gamma
        max_inv_gamma = max(max_inv_gamma, float(torch.nan_to_num(inv_gamma.abs(), posinf=1e38).max()))
        U_bar = uc * inv_gamma
        R_bar = rc * inv_gamma

        L = torch.tril(E @ U_bar.transpose(-1, -2), diagonal=-1)
        J = torch.tril(E @ R_bar.transpose(-1, -2), diagonal=-1)

        rhs_z = zc - J @ zc
        M_sys = I_C + L
        # Solve (I + L) [W_wy, U_wy] = [E, (I - J) Z] (cast to fp32 for solve_triangular if bf16/fp16)
        solve_dtype = torch.float32 if M_sys.dtype in (torch.bfloat16, torch.float16) else M_sys.dtype
        W_wy = torch.linalg.solve_triangular(
            M_sys.to(solve_dtype), E.to(solve_dtype), upper=False, unitriangular=True
        ).to(k.dtype)
        U_wy = torch.linalg.solve_triangular(
            M_sys.to(solve_dtype), rhs_z.to(solve_dtype), upper=False, unitriangular=True
        ).to(k.dtype)

        Delta = U_wy - W_wy @ S_in

        gamma_C = gamma[:, :, -1:, :]
        U_tail = U_bar * gamma_C
        R_tail = R_bar * gamma_C
        Q_gamma = gamma * qc

        P_u = torch.tril(Q_gamma @ U_bar.transpose(-1, -2), diagonal=0)
        P_r = torch.tril(Q_gamma @ R_bar.transpose(-1, -2), diagonal=0)

        O_c = Q_gamma @ S_in + P_u @ Delta + P_r @ zc
        S_in = gamma_C.transpose(-1, -2) * S_in + U_tail.transpose(-1, -2) @ Delta + R_tail.transpose(-1, -2) @ zc

        nonfinite_count += int((~torch.isfinite(O_c)).sum().item() + (~torch.isfinite(S_in)).sum().item())
        outputs.append(O_c)

    return torch.cat(outputs, dim=-2), S_in, {
        "nonfinite_count": torch.tensor(nonfinite_count),
        "max_inv_gamma": torch.tensor(max_inv_gamma),
    }
