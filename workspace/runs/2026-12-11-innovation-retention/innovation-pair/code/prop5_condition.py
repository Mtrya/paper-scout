"""Proposition 5: recoverability of an evicted set is governed by sigma_min.

Retained keys K (m x d), values V (m x d_v), linear state S = K^T V.
Readback V_hat = G^{-1} K S, G = K K^T, is exact when K has full row rank.
For a state perturbation S -> S + E,
    ||V_hat - V||_F <= ||E||_F / sigma_min(K),
because G^{-1} K = U Sigma^{-1} V^T has operator norm 1/sigma_min(K).
Relative to ||V||, a delta-relative state perturbation gives error ~ delta * kappa.
The bound is attained by an adversarial E.

RetentiveKV stores a decay-weighted key matrix K_eff = D K with
D = diag(h^{n-m_j}); for unit keys sigma_min(K_eff) <= min_j w_j = h^{span},
so the readback amplification 1/sigma_min^2 grows like h^{-2 span} even for
orthonormal keys.  FoldAgent's summary is not linearly invertible at all, but
the branch can be re-executed; the resource is recomputation, not conditioning.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(77)
d, m, dv = 64, 32, 6
delta_rel = 1e-2


def orth(m, n, rng):
    a = rng.standard_normal((m, n))
    q, _ = np.linalg.qr(a)
    return q


U = orth(m, m, rng)
Vt = orth(d, d, rng)
V_true = rng.standard_normal((m, dv))
V_norm = np.linalg.norm(V_true)

print("== sigma_min sweep: empirical error vs the bound, adversarial and random E ==")
print(f"  {'sigma_min':>10s} {'kappa':>10s} {'bound rel':>10s} "
      f"{'adversarial':>12s} {'random':>10s}")
rows = []
for s in np.logspace(-6, -0.05, 22):
    sig = np.array([s ** (i / (m - 1)) for i in range(m)])
    Dmat = np.zeros((m, d))
    Dmat[np.arange(m), np.arange(m)] = sig
    K = U @ Dmat @ Vt
    G = K @ K.T
    S = K.T @ V_true

    # adversarial perturbation: top left singular vector of B = K^T G^{-1}
    B = K.T @ np.linalg.inv(G)
    ub, sb, _ = np.linalg.svd(B, full_matrices=False)
    E_adv = delta_rel * np.linalg.norm(S) * np.outer(ub[:, 0], np.eye(dv)[0])
    Vh_adv = np.linalg.solve(G, K @ (S + E_adv))
    err_adv = np.linalg.norm(Vh_adv - V_true) / V_norm

    E_ran = rng.standard_normal((d, dv))
    E_ran *= delta_rel * np.linalg.norm(S) / np.linalg.norm(E_ran)
    Vh_ran = np.linalg.solve(G, K @ (S + E_ran))
    err_ran = np.linalg.norm(Vh_ran - V_true) / V_norm

    # exact bound: ||E||_F / sigma_min, with ||E||_F = delta_rel * ||S||_F
    bound = delta_rel * np.linalg.norm(S) / sig[-1] / V_norm
    rows.append((sig[-1], err_adv, err_ran, bound))
    if s in (1e-6, 1e-4, 1e-2, 1e-1, 10 ** -0.05):
        print(f"  {sig[-1]:10.2e} {1/sig[-1]:10.2e} {bound:10.3e} "
              f"{err_adv:12.3e} {err_ran:10.3e}")

rows = np.array(rows)
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
ax = axes[0]
ax.loglog(1 / rows[:, 0], rows[:, 3], "--", color="#1a1a1a", lw=1.1, dashes=(5, 3),
          zorder=6, label=r"bound $\delta\,\sigma_{\min}^{-1}$")
ax.loglog(1 / rows[:, 0], rows[:, 1], "o-", color="#c92a2a", lw=1.4, ms=5,
          zorder=5, label="adversarial E (attains bound)")
ax.loglog(1 / rows[:, 0], rows[:, 2], "s", color="#1971c2", ms=4,
          label="random E")
ax.axhline(1.0, color="gray", ls=":", lw=1.0)
ax.set_xlabel(r"condition number $\kappa = \sigma_{\max}/\sigma_{\min}$")
ax.set_ylabel("relative reconstruction error")
ax.set_title(r"(a) readback error vs condition number")
ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#bbbbbb",
          fontsize=8, loc="upper left")
ax.text(0.97, 0.12, "dashed bound lies on the adversarial line (tight)",
        transform=ax.transAxes, fontsize=7.5, color="#333333", ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", lw=0.6))
ax.grid(alpha=0.25, which="both")

print("\n== decay-weighted keys (RetentiveKV Eq. 7): sigma_min <= h^{span} ==")
h = 0.99
spans = np.arange(0, 601, 50)
K0 = np.zeros((m, d))
K0[np.arange(m), np.arange(m)] = 1.0
sigmin, kappa = [], []
for L in spans:
    w = h ** (L * (m - 1 - np.arange(m)) / (m - 1))
    Ke = w[:, None] * K0
    sv = np.linalg.svd(Ke, compute_uv=False)
    sigmin.append(sv[-1])
    kappa.append(sv[0] / sv[-1])
axes[1].semilogy(spans, h ** (-spans), "--", color="#1a1a1a", lw=1.1, dashes=(5, 3),
                 zorder=6, label=r"$h^{-span}$ lower bound")
axes[1].semilogy(spans, kappa, "o-", color="#2b8a3e", lw=1.4, ms=5,
                 zorder=5, label=r"$\kappa_{\mathrm{eff}}$")
axes[1].set_xlabel("oldest-to-newest span (tokens)")
axes[1].set_ylabel("effective condition number", labelpad=6)
axes[1].set_title(r"(b) decay weighting (h=0.99, orthonormal keys)")
axes[1].legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#bbbbbb",
               fontsize=8, loc="upper left")
axes[1].text(0.97, 0.30, r"dashed bound lies on the $\kappa_{\mathrm{eff}}$ line (tight)",
             transform=axes[1].transAxes, fontsize=7.5, color="#333333", ha="right",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", lw=0.6))
axes[1].grid(alpha=0.25, which="both")
fig.tight_layout(w_pad=2.4)
HERE = Path(__file__).resolve().parent
(HERE / "figs").mkdir(exist_ok=True)
fig.savefig(HERE / "figs/conditioning.png", dpi=160)
print(f"  wrote figs/conditioning.png")
for L in (0, 200, 400, 600):
    j = list(spans).index(L)
    print(f"  span={L:4d}: sigma_min={sigmin[j]:.3e}  h^span={h**L:.3e}  kappa={kappa[j]:.2e}")

print("\n== the two systems have different failure modes ==")
print("  RetentiveKV: linear readback rank<=d; error amplified by 1/sigma_min(K_eff),")
print("    and decay alone makes sigma_min <= h^span even for orthonormal keys.")
print("  FoldAgent:   summary is not invertible; the branch content is re-executed,")
print("    so the cost is recomputation O(branch length), not conditioning.")