"""Reproduce Muir's single-head stationary retrieval probe (Appendix E.1).

The probe follows the paper's synthetic protocol: d_k=d_v=64, power-law channel
key energy with a post-SiLU-like nonlinearity, log-spaced retention timescales,
uniform erase strength mu, and retrieval of a value written ell steps earlier.
It measures four things:

1. the stationary row-energy law m_j* = c_j / (1 - lambda_j + 2 lambda_j mu c_j);
2. retrieval MSE for unit, half-power, full-whitening, and the Corollary 3.8
   horizon filter as mu sweeps over (0, 2);
3. the optimal erase strength for each readout profile (the erase-readout
   substitution);
4. the bimodal lag mixture (ell in {2, 80}) comparing static, analytic
   lag-matched, and lag-conditioned least-squares readout.

Scalar prefactors kappa for analytic profiles are fitted on even evaluation
steps and scored on odd steps, as in the paper.  The least-squares oracles are
fitted on even and scored on odd steps.
"""

import argparse
import json
from pathlib import Path

import numpy as np


D = 64
SIGMA_V2 = 1.0


def make_stream(rng, steps, seeds, d=D):
    j = np.arange(1, d + 1)
    c_tilde = (d + 1 - j) ** -0.25
    c_tilde /= c_tilde.sum()
    g = rng.standard_normal((steps, seeds, d))
    u = np.sqrt(c_tilde)[None, None, :] * (np.sign(g) * np.abs(g) ** 1.6 + 0.22)
    keys = (u / np.linalg.norm(u, axis=-1, keepdims=True)).astype(np.float32)
    values = (rng.standard_normal((steps, seeds, d)) / np.sqrt(d)).astype(np.float32)
    return keys, values


def retention_profile(d=D):
    tau = np.geomspace(1.2, 600.0, d)
    alpha = np.exp(-1.0 / tau)
    return alpha.astype(np.float32), (alpha ** 2).astype(np.float32)


def row_energy_law(c, lam, mu):
    return c * SIGMA_V2 / (1.0 - lam + 2.0 * lam * mu * c)


def corr_filter(c, lam, mu, H):
    m = row_energy_law(c, lam, mu)
    g = np.sqrt(lam) / (1.0 + (H - 1.0) * (1.0 - np.sqrt(lam)))
    return g / m


def lag_filter(c, lam, mu, ell):
    """Proposition 3.6 lag-conditioned matched filter: gamma ~ lambda^(ell/2) / m*."""
    m = row_energy_law(c, lam, mu)
    return (lam ** (ell / 2.0)) / m


def geometric_lags(rng, H, size, max_lag=1024):
    q = 1.0 / (H - 5.0)
    lags = 5 + rng.geometric(q, size=size)
    return np.minimum(lags, max_lag)


class Accum:
    """Sufficient statistics for a shared-gamma linear readout."""

    def __init__(self, d=D):
        self.A = np.zeros((d, d), dtype=np.float64)
        self.b = np.zeros(d, dtype=np.float64)
        self.v_sq = 0.0
        self.num = 0.0
        self.den = 0.0
        self.n = 0

    def add(self, X2, v_flat):
        self.A += X2.T @ X2
        self.b += X2.T @ v_flat
        self.v_sq += float(v_flat @ v_flat)
        self.n += X2.shape[0]

    def add_profile(self, pred, v_flat):
        self.num += float(pred @ v_flat)
        self.den += float(pred @ pred)
        self.v_sq += float(v_flat @ v_flat)
        self.n += pred.shape[0]

    def mse_profile(self, kappa):
        if self.n == 0:
            return float("nan")
        return (kappa * kappa * self.den - 2.0 * kappa * self.num + self.v_sq) / self.n

    def fit_kappa(self):
        return self.num / self.den if self.den > 0 else 0.0

    def mse_ls(self):
        if self.n == 0:
            return float("nan"), None
        gamma = np.linalg.solve(self.A + 1e-8 * np.eye(D), self.b)
        mse = (self.v_sq - float(gamma @ self.b)) / self.n
        return mse, gamma


def run_mu(rng, keys, values, alpha, lam, mu, burnin, Hs, collect_law=False):
    steps, seeds, d = keys.shape
    S = np.zeros((seeds, d, d), dtype=np.float32)
    row_sum = np.zeros((seeds, d), dtype=np.float64)
    n_rows = 0
    profiles = {}
    for H in Hs:
        profiles[H] = {
            name: {"fit": Accum(), "eval": Accum()}
            for name in ("unit", "half", "full", "corr", "ls")
        }
    bimodal = {
        name: {"fit": Accum(), "eval": Accum()}
        for name in ("ls_static", "ls_2", "ls_80", "corr_2", "corr_80", "unit_2", "unit_80")
    }

    # Stationary channel moments and the theory-matched gain profiles.
    c_all = np.mean(keys.astype(np.float64) ** 2, axis=(0, 1))
    m_star = row_energy_law(c_all, lam, mu)
    rho = np.sqrt(m_star)
    gammas = {
        H: {
            "unit": np.ones(d),
            "half": 1.0 / np.sqrt(rho),
            "full": 1.0 / rho,
            "corr": corr_filter(c_all, lam, mu, H),
        }
        for H in Hs
    }
    matched_lag = {ell: lag_filter(c_all, lam, mu, ell) for ell in (2, 80)}

    for t in range(steps):
        k = keys[t]
        v = values[t]
        S_dec = alpha[None, :, None] * S
        kS = np.einsum("sd,sdv->sv", k, S_dec)
        S = S_dec + k[:, :, None] * (v - mu * kS)[:, None, :]
        if t < burnin:
            continue

        if collect_law:
            row_sum += np.sum(S.astype(np.float64) ** 2, axis=-1)
            n_rows += 1

        split = "fit" if (t % 2 == 0) else "eval"
        for H in Hs:
            lags = geometric_lags(rng, H, seeds)
            q = keys[t - lags, np.arange(seeds)]
            v_lag = values[t - lags, np.arange(seeds)]
            X = q[:, :, None] * S
            X2 = X.transpose(0, 2, 1).reshape(seeds * d, d)
            v_flat = v_lag.reshape(-1)
            acc = profiles[H]
            acc["ls"][split].add(X2, v_flat)
            for name, gam in gammas[H].items():
                acc[name][split].add_profile(X2 @ gam, v_flat)

        # Bimodal mixture at the paper's mu=0.60.
        if abs(mu - 0.60) < 1e-9:
            lags = rng.choice(np.array([2, 80]), size=seeds)
            q = keys[t - lags, np.arange(seeds)]
            v_lag = values[t - lags, np.arange(seeds)]
            X = q[:, :, None] * S
            X2 = X.transpose(0, 2, 1).reshape(seeds * d, d)
            v_flat = v_lag.reshape(-1)
            bimodal["ls_static"][split].add(X2, v_flat)
            for ell in (2, 80):
                mask = lags == ell
                if not np.any(mask):
                    continue
                X2l = X[mask].transpose(0, 2, 1).reshape(mask.sum() * d, d)
                v_flat_l = v_lag[mask].reshape(-1)
                bimodal[f"ls_{ell}"][split].add(X2l, v_flat_l)
                unit_l = np.ones(d)
                bimodal[f"corr_{ell}"][split].add_profile(X2l @ matched_lag[ell], v_flat_l)
                bimodal[f"unit_{ell}"][split].add_profile(X2l @ unit_l, v_flat_l)

    out = {"mu": mu, "row_energy": None}
    if collect_law:
        emp = row_sum / max(n_rows, 1)
        out["row_energy"] = {
            "empirical_mean": emp.mean(axis=0).tolist(),
            "empirical_per_seed": emp.tolist(),
        }

    out["profiles"] = {}
    for H in Hs:
        entry = {}
        for name in ("unit", "half", "full", "corr"):
            fit = profiles[H][name]["fit"]
            ev = profiles[H][name]["eval"]
            kappa = fit.fit_kappa()
            entry[name] = {"kappa": kappa, "mse": ev.mse_profile(kappa)}
        mse, gamma = profiles[H]["ls"]["eval"].mse_ls()
        entry["ls"] = {"mse": mse, "gamma": None if gamma is None else gamma.tolist()}
        out["profiles"][str(H)] = entry

    if abs(mu - 0.60) < 1e-9:
        entry = {}
        for name in ("ls_static", "ls_2", "ls_80"):
            mse, gamma = bimodal[name]["eval"].mse_ls()
            entry[name] = {"mse": mse, "gamma": None if gamma is None else gamma.tolist()}
        for name in ("corr_2", "corr_80", "unit_2", "unit_80"):
            fit = bimodal[name]["fit"]
            ev = bimodal[name]["eval"]
            kappa = fit.fit_kappa()
            entry[name] = {"kappa": kappa, "mse": ev.mse_profile(kappa)}
        out["bimodal"] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--burnin", type=int, default=1500)
    ap.add_argument("--mus", type=str, default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9")
    ap.add_argument("--Hs", type=str, default="10,27,81")
    ap.add_argument("--out", type=str, default="muir_probe.json")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    keys, values = make_stream(rng, args.steps, args.seeds)
    alpha, lam = retention_profile()
    mus = [float(x) for x in args.mus.split(",")]
    Hs = [int(x) for x in args.Hs.split(",")]

    results = {"config": vars(args), "runs": []}
    for mu in mus:
        print(f"[muir] mu={mu:.2f}", flush=True)
        run = run_mu(rng, keys, values, alpha, lam, mu, args.burnin, Hs,
                     collect_law=abs(mu - 0.60) < 1e-9)
        results["runs"].append(run)

    # Analytic row-energy law at mu=0.60 for comparison.
    c_emp = np.mean(keys[args.burnin:] ** 2, axis=(0, 1))
    results["row_energy_law"] = {
        "c_emp": c_emp.tolist(),
        "lambda": lam.tolist(),
        "m_star_mu_0.6": row_energy_law(c_emp, lam, 0.60).tolist(),
    }

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"[muir] wrote {args.out}")


if __name__ == "__main__":
    main()
