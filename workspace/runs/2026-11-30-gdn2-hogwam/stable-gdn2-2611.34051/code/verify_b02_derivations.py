"""CPU float64 exact verification of Q1 (row-energy / write-starvation balance)
and Q2 (b_t in [0, 2] GDN-2 max spectral norm sqrt(2), Stable GDN-2 non-expansiveness,
and exact Theta(T) counterexample at b_t=2 vs O(sqrt(T)) for b_t <= b_max < 2).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import torch

OUT_DIR = Path(__file__).resolve().parent


def verify_q1_stationary_row_energy() -> dict:
    """Verify exact Monte Carlo stationary row energy m*_j vs closed-form prediction
    for diagonal decay d_j and stochastic scalar/diagonal gate b_j, write coeff p_j.
    """
    torch.manual_seed(0)
    T = 20000
    d_k, d_v = 16, 16
    taus = torch.logspace(math.log10(2.0), math.log10(500.0), d_k, dtype=torch.float64)
    d = torch.exp(-1.0 / taus)
    # Use c_j = E[k_j^2] = 1/d_k (isotropic unit keys), iid z_t ~ N(0, I/d_k) => sigma_z^2 = 1/d_k
    c = 1.0 / d_k
    sigma_z2 = 1.0 / d_k

    results = {}
    for b_mean in [0.05, 0.25, 0.70]:
        for mode in ["stable", "stable_no_rw", "stable_no_dr"]:
            S = torch.zeros(d_k, d_v, dtype=torch.float64)
            row_e_acc = torch.zeros(d_k, dtype=torch.float64)
            burn = 4000
            for t in range(T):
                k = torch.randn(d_k, dtype=torch.float64)
                k /= k.norm()
                b = torch.full((d_k,), b_mean, dtype=torch.float64)
                z = torch.randn(d_v, dtype=torch.float64) / math.sqrt(d_k)
                u = torch.sqrt(b) * k
                if mode == "stable":
                    p = torch.sqrt(b) + torch.sqrt(1.0 - d * d) * (1.0 - torch.sqrt(b))
                elif mode == "stable_no_rw":
                    p = torch.sqrt(b)
                else:
                    p = torch.ones_like(b)
                pk = p * k
                Sd = d.unsqueeze(-1) * S
                S = Sd - torch.outer(u, torch.mv(Sd.t(), u)) + torch.outer(pk, z)
                if t >= burn:
                    row_e_acc += S.square().sum(dim=-1)
            mc_row_e = row_e_acc / (T - burn)

            # Exact linear second-moment operator using unit-sphere 4th moments:
            # E_j' = d_j^2 (1 - 2 b_j c) E_j + b^2 sum_l E[k_j^2 k_l^2] d_l^2 E_l + d_v p_j^2 c sigma_z^2
            m4_diag = 3.0 / (d_k * (d_k + 2))
            m4_off = 1.0 / (d_k * (d_k + 2))
            M_cross = torch.full((d_k, d_k), m4_off, dtype=torch.float64)
            M_cross.fill_diagonal_(m4_diag)
            T_mat = torch.diag(d * d * (1.0 - 2.0 * b_mean * c)) + (b_mean ** 2) * (M_cross * (d * d).unsqueeze(0))
            if mode == "stable":
                p_th = torch.sqrt(torch.full_like(d, b_mean)) + torch.sqrt(1.0 - d * d) * (1.0 - math.sqrt(b_mean))
            elif mode == "stable_no_rw":
                p_th = torch.sqrt(torch.full_like(d, b_mean))
            else:
                p_th = torch.ones_like(d)
            rhs = d_v * (p_th ** 2) * c * sigma_z2
            th_row_e = torch.linalg.solve(torch.eye(d_k, dtype=torch.float64) - T_mat, rhs)
            rel_err = ((mc_row_e - th_row_e).abs() / th_row_e.clamp_min(1e-12)).max().item()
            results[f"{mode}_b{b_mean}"] = {
                "mc_fast_j0": float(mc_row_e[0].item()),
                "th_fast_j0": float(th_row_e[0].item()),
                "mc_slow_j15": float(mc_row_e[-1].item()),
                "th_slow_j15": float(th_row_e[-1].item()),
                "max_rel_err": float(rel_err),
            }
    return results


def verify_q2_b02_bounds() -> dict:
    """Verify:
    1) For b in [0, 2]^{d_k}, GDN-2 max ||I - k (b*k)^T||_2 = sqrt(2) (vs 2/sqrt(3) on [0,1])
    2) Stable GDN-2 ||I - u u^T||_2 <= 1 for ALL b in [0, 2]^{d_k}
    3) Counterexample at b=2, d=1 yields exact linear growth ||S_T||_F = sqrt(2) * T
    4) Damped b <= b_max < 2 obeys O(sqrt(T)) with prefactor scaling like 1 / sqrt(2 - b_max)
    """
    torch.manual_seed(123)
    d_k = 32
    max_gdn2_01, max_gdn2_02 = 0.0, 0.0
    max_sym_02 = 0.0
    for _ in range(5000):
        k = torch.randn(d_k, dtype=torch.float64); k /= k.norm()
        # Biased adversarial erase masks
        b01 = (torch.rand(d_k, dtype=torch.float64) > 0.5).double()
        b02 = 2.0 * (torch.rand(d_k, dtype=torch.float64) > 0.5).double()
        A01 = torch.eye(d_k, dtype=torch.float64) - torch.outer(k, b01 * k)
        A02 = torch.eye(d_k, dtype=torch.float64) - torch.outer(k, b02 * k)
        u02 = torch.sqrt(b02) * k
        Asym = torch.eye(d_k, dtype=torch.float64) - torch.outer(u02, u02)
        max_gdn2_01 = max(max_gdn2_01, float(torch.linalg.matrix_norm(A01, 2).item()))
        max_gdn2_02 = max(max_gdn2_02, float(torch.linalg.matrix_norm(A02, 2).item()))
        max_sym_02 = max(max_sym_02, float(torch.linalg.matrix_norm(Asym, 2).item()))

    # Exact counterexample at b=2, d=1, k=e_0, z_t = (-1)^t e_0 -> ||S_T||_F == sqrt(2) * T
    T_ce = 500
    S = torch.zeros(2, 2, dtype=torch.float64)
    k = torch.tensor([1.0, 0.0], dtype=torch.float64)
    u = math.sqrt(2.0) * k
    norms_b2 = []
    for t in range(1, T_ce + 1):
        z = torch.tensor([((-1.0) ** t), 0.0], dtype=torch.float64)
        S = S - torch.outer(u, torch.mv(S.t(), u)) + torch.outer(u, z)
        norms_b2.append(float(torch.linalg.matrix_norm(S, "fro").item()))
    exact_expected = math.sqrt(2.0) * T_ce
    ce_err = abs(norms_b2[-1] - exact_expected)

    # Check 1/sqrt(2 - b_max) scaling on b in {1.6, 1.8, 1.9, 1.95, 1.98} at d=1, T=4000
    bmax_scaling = []
    for b_max in [1.0, 1.6, 1.8, 1.9, 1.95, 1.98]:
        S = torch.zeros(2, 2, dtype=torch.float64)
        u = math.sqrt(b_max) * k
        # Alternating worst-case input z_t = (-1)^t e_0
        for t in range(1, 4001):
            z = torch.tensor([((-1.0) ** t), 0.0], dtype=torch.float64)
            S = S - torch.outer(u, torch.mv(S.t(), u)) + torch.outer(u, z)
        # Steady-state norm under alternating sign: (1 - b_max) S_{t-1} + sqrt(b_max) (-1)^t
        # => |S| -> sqrt(b_max) / (2 - b_max) under deterministic resonance, or sqrt(b_max * T) under noise!
        # Let's ALSO test random i.i.d. sign flips z_t = +-1 e_0 at T=4000!
        S_rnd = torch.zeros(2, 2, dtype=torch.float64)
        gen = torch.Generator().manual_seed(7)
        for t in range(1, 4001):
            sgn = 1.0 if torch.rand(1, generator=gen).item() < 0.5 else -1.0
            z = torch.tensor([sgn, 0.0], dtype=torch.float64)
            S_rnd = S_rnd - torch.outer(u, torch.mv(S_rnd.t(), u)) + torch.outer(u, z)
        bmax_scaling.append({
            "b_max": b_max,
            "margin": 2.0 - b_max,
            "alt_resonance_norm_T4000": float(torch.linalg.matrix_norm(S, "fro").item()),
            "iid_sign_norm_T4000": float(torch.linalg.matrix_norm(S_rnd, "fro").item()),
            "prop42_bound_sqrt_bT": math.sqrt(b_max * 4000),
            "bound_with_margin_sqrt_1_over_delta": math.sqrt(b_max / ((2.0 - b_max) * b_max)) if b_max > 0 else 0.0,
        })

    return {
        "max_gdn2_01_mc": max_gdn2_01,
        "theory_2_over_sqrt3": 2.0 / math.sqrt(3.0),
        "max_gdn2_02_mc": max_gdn2_02,
        "theory_sqrt2": math.sqrt(2.0),
        "max_sym_02_mc": max_sym_02,
        "counterexample_T500_norm": norms_b2[-1],
        "counterexample_expected_sqrt2_T": exact_expected,
        "counterexample_abs_err": ce_err,
        "bmax_scaling": bmax_scaling,
    }


def main():
    q1 = verify_q1_stationary_row_energy()
    q2 = verify_q2_b02_bounds()
    payload = {"q1_row_energy": q1, "q2_b02_bounds": q2}
    (OUT_DIR / "derivations_verify.json").write_text(json.dumps(payload, indent=2))
    print("Q1 stationary row energy verification (max_rel_err across all d_j):")
    for k, v in q1.items():
        print(f"  {k:20s}: fast={v['mc_fast_j0']:.4f} (th={v['th_fast_j0']:.4f}), slow={v['mc_slow_j15']:.4f} (th={v['th_slow_j15']:.4f}), max_rel={v['max_rel_err']:.3f}")
    print("Q2 b_t in [0,2] bounds:")
    print(f"  max||A||_2 on [0,1]: {q2['max_gdn2_01_mc']:.6f} <= 2/sqrt(3)={q2['theory_2_over_sqrt3']:.6f}")
    print(f"  max||A||_2 on [0,2]: {q2['max_gdn2_02_mc']:.6f} <= sqrt(2)={q2['theory_sqrt2']:.6f}")
    print(f"  max||A_sym||_2 on [0,2]: {q2['max_sym_02_mc']:.12f}")
    print(f"  counterexample @T=500 (b=2, d=1): ||S||={q2['counterexample_T500_norm']:.6f} == sqrt(2)*500={q2['counterexample_expected_sqrt2_T']:.6f} (err={q2['counterexample_abs_err']:.2e})")


if __name__ == "__main__":
    main()
