"""Row-energy law: pin the 11% constant with the D.2 correction and the exact
fourth-moment system (Muir Prop. 3.4 / Appendix D.2, on the E.1 protocol).

Phase A established that the closed-form stationary row-energy law
    m_j* = c_j sigma_v^2 / (1 - lambda_j + 2 lambda_j mu c_j)
matches the measured row energies in shape (Spearman 1.0, log-Pearson 0.99998)
but underestimates them by a near-constant ~11% (median ratio 1.12).

This script re-derives that constant three ways on the same E.1 data:
  1. the exact median ratio empirical/closed-form (recomputed);
  2. the D.2 perturbative correction 1/(1-A),
     A = sum_i bbar_i^2 c_i^2 lambda_i tau_eff,i  (sigma_v^2 -> sigma_v^2/(1-A));
  3. the exact fourth-moment linear system (no c_i c_j closure), using measured
     kappa_ji = E[k_j^2 k_i^2]:
        m_j [1 - lambda_j (1 - 2 mu c_j) - mu^2 kappa_jj lambda_j]
            - mu^2 sum_{i != j} kappa_ji lambda_i m_i  = c_j sigma_v^2.
Residuals of "exact solution" vs "closure-corrected" vs "plain closed form"
against the measured row energies quantify how much of the gap the fourth-moment
closure explains.  Per-channel log-Pearson correlations are reported for all
three predictors.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = 64
SIGMA_V2 = 1.0
MU = 0.60


def make_keys(rng, steps, seeds, d=D):
    """E.1 key stream (same generator as stationary_retrieval.py)."""
    j = np.arange(1, d + 1)
    c_tilde = (d + 1 - j) ** -0.25
    c_tilde /= c_tilde.sum()
    g = rng.standard_normal((steps, seeds, d))
    u = np.sqrt(c_tilde)[None, None, :] * (np.sign(g) * np.abs(g) ** 1.6 + 0.22)
    keys = (u / np.linalg.norm(u, axis=-1, keepdims=True)).astype(np.float32)
    return keys


def retention_profile(d=D):
    tau = np.geomspace(1.2, 600.0, d)
    alpha = np.exp(-1.0 / tau)
    return alpha.astype(np.float64), (alpha ** 2).astype(np.float64)


def main():
    probe = json.loads((HERE / "muir_probe.json").read_text())
    emp = np.array(probe["runs"][5]["row_energy"]["empirical_mean"], dtype=np.float64)
    c_emp = np.array(probe["row_energy_law"]["c_emp"], dtype=np.float64)
    lam = np.array(probe["row_energy_law"]["lambda"], dtype=np.float64)
    m_star = np.array(probe["row_energy_law"]["m_star_mu_0.6"], dtype=np.float64)

    # 1. exact median ratio
    ratio = emp / m_star
    median_ratio = float(np.median(ratio))

    # 2. D.2 perturbative correction
    tau_eff = 1.0 / (1.0 - lam + 2.0 * lam * MU * c_emp)
    A = float(np.sum(MU ** 2 * c_emp ** 2 * lam * tau_eff))
    corr_closed = 1.0 / (1.0 - A)
    m_closed = m_star * corr_closed

    # 3. exact fourth-moment system with measured kappa_ji
    rng = np.random.default_rng(7)
    keys = make_keys(rng, 4000, 32).reshape(-1, D).astype(np.float64)
    k2 = keys ** 2
    kappa = (k2.T @ k2) / k2.shape[0]
    c_fresh = k2.mean(axis=0)
    M = MU ** 2 * kappa * lam[None, :]          # off-diagonal: mu^2 kappa_ji lambda_i
    # diagonal: lambda_j (1 - 2 mu c_j) + mu^2 kappa_jj lambda_j
    M[np.diag_indices(D)] = lam * (1.0 - 2.0 * MU * c_emp) + MU ** 2 * kappa[np.diag_indices(D)] * lam
    m_exact = np.linalg.solve(np.eye(D) - M, c_emp * SIGMA_V2)

    def scores(pred):
        rel = pred / emp - 1.0
        lp = float(np.corrcoef(np.log(pred), np.log(emp))[0, 1])
        ranks = lambda v: np.argsort(np.argsort(v))
        sp = float(np.corrcoef(ranks(pred), ranks(emp))[0, 1])
        return dict(median_abs_rel=float(np.median(np.abs(rel))),
                    max_abs_rel=float(np.abs(rel).max()),
                    bias=float(np.median(rel)), log_pearson=lp, spearman=sp)

    out = dict(
        mu=MU, sigma_v2=SIGMA_V2,
        n_kappa_samples=int(k2.shape[0]),
        c_fresh_max_rel_diff=float(np.abs(c_fresh / c_emp - 1).max()),
        median_ratio_measured=median_ratio,
        mean_ratio_measured=float(ratio.mean()),
        A=A, correction_closed=corr_closed,
        ratio_closed_vs_measured=float(corr_closed / median_ratio),
        predictors={
            "plain_closed_form": dict(pred=m_star.tolist(), **scores(m_star)),
            "closure_corrected": dict(pred=m_closed.tolist(), **scores(m_closed)),
            "exact_fourth_moment": dict(pred=m_exact.tolist(), **scores(m_exact)),
        },
        empirical=emp.tolist(),
        tau_eff=tau_eff.tolist(),
        per_channel_ratio_measured=ratio.tolist(),
    )
    (HERE / "row_energy_correction.json").write_text(json.dumps(out, indent=2))

    print(f"median ratio measured      : {median_ratio:.4f}")
    print(f"A = sum b^2 c^2 lam tau_eff: {A:.4f}  ->  1/(1-A) = {corr_closed:.4f}")
    print(f"c_fresh vs c_emp max rel   : {out['c_fresh_max_rel_diff']:.2e}")
    for name, sc in out["predictors"].items():
        print(f"{name:22s}: median|rel| {sc['median_abs_rel']:.4f} "
              f"bias {sc['bias']:+.4f} max|rel| {sc['max_abs_rel']:.4f} "
              f"logP {sc['log_pearson']:.5f} spear {sc['spearman']:.5f}")

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RUN = HERE.parent.parent
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    marks = {"plain_closed_form": ("#7a7a7a", "closed form $m^\\ast$"),
             "closure_corrected": ("#e9c46a", r"closure-corrected $m^\ast/(1-A)$"),
             "exact_fourth_moment": ("#264653", "exact 4th-moment system")}
    for name, (col, lab) in marks.items():
        pred = np.array(out["predictors"][name]["pred"])
        ax.scatter(pred, emp, s=16, color=col, label=lab)
    lim = [emp.min() * 0.7, emp.max() * 1.4]
    ax.plot(lim, lim, "--", color="#e76f51", linewidth=1, label="y = x")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("predicted row energy")
    ax.set_ylabel("measured row energy")
    ax.set_title("(a) predictors vs measurement ($\\mu=0.6$, E.1)")
    ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    order = np.argsort(tau_eff)
    for name, (col, lab) in marks.items():
        pred = np.array(out["predictors"][name]["pred"])
        ax.plot(np.arange(D), (pred / emp - 1)[order], marker="o", markersize=3,
                linewidth=1.2, color=col, label=lab)
    ax.axhline(0, color="#e76f51", linewidth=1, linestyle="--")
    ax.set_xlabel("channel $j$ (sorted by $\\tau_{\\mathrm{eff}}$)")
    ax.set_ylabel("prediction / measurement $-\\;1$")
    ax.set_title("(b) per-channel residual")
    ax.grid(alpha=0.25); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out_png = RUN / "assets" / "muir-row-energy-correction.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
