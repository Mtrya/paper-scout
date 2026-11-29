"""Static-gain power-law exponent p versus retrieval horizon H (Muir Cor. 3.8).

Corollary 3.8 predicts a static readout gamma_j^stat ~ g_H(lambda_j)/m_j* whose
local log-slope against the row RMS is
    p(tau_eff) = 4 tau_eff / (2 tau_eff + H - 1)  in (0, 2),
i.e. an effective global exponent p* in (0,1) that should MOVE WITH the horizon
H.  We test this on the E.1 stationary stream (d=64, tau in [1.2,600], mu=0.6):

- one shared simulation per seed set; for each H and each lag family
  (geometric with mean H, bimodal {2,H} 50/50, power law on [2,4096] with
  exponent solved to match mean H) we accumulate the readout sufficient
  statistics A = sum (q (*) S)^T (q (*) S), b = sum (q (*) S)^T v on even
  (fit) and odd (eval) steps;
- for a grid of exponents p we score gamma = rho^{-p} (rho_j = sqrt(m_j),
  measured row energies) with the least-squares scalar kappa fitted on the even
  split and evaluated on the odd split, and take p* = argmin MSE;
- we also score the Corollary 3.8 filter itself and fit its global log-log
  slope against rho;
- the static-gain failure boundary is the horizon where the best static gain's
  relative MSE advantage over unit gain drops below 2%.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = 64
MU = 0.6


def retention_profile(d=D):
    tau = np.geomspace(1.2, 600.0, d)
    alpha = np.exp(-1.0 / tau)
    return alpha.astype(np.float64), (alpha ** 2).astype(np.float64)


def make_keys_values(rng, steps, seeds, d=D):
    j = np.arange(1, d + 1)
    c_tilde = (d + 1 - j) ** -0.25
    c_tilde /= c_tilde.sum()
    g = rng.standard_normal((steps, seeds, d))
    u = np.sqrt(c_tilde)[None, None, :] * (np.sign(g) * np.abs(g) ** 1.6 + 0.22)
    keys = (u / np.linalg.norm(u, axis=-1, keepdims=True))
    values = rng.standard_normal((steps, seeds, d)) / np.sqrt(d)
    return keys, values


def lag_sampler(family, H, rng, l_max=4096):
    """Return a callable (size) -> integer lags in [1, l_max]."""
    if family == "geometric":
        q = 1.0 / max(H - 5.0, 0.5)
        support = np.arange(6, l_max + 1)
        w = (1.0 - q) ** (support - 6)
        w /= w.sum()
    elif family == "bimodal":
        support = np.array([2, min(H, l_max)])
        w = np.array([0.5, 0.5])
    elif family == "power":
        support = np.arange(2, l_max + 1)
        lo, hi = 0.2, 4.0
        for _ in range(60):                      # solve exponent for mean H
            a = 0.5 * (lo + hi)
            w = support.astype(np.float64) ** (-a)
            mean = float((support * w).sum() / w.sum())
            if mean > H:
                lo = a
            else:
                hi = a
        w /= w.sum()
    else:
        raise ValueError(family)
    cdf = np.cumsum(w)

    def sample(size):
        u = rng.random(size)
        return support[(u[:, None] > cdf[None, :]).sum(axis=1).clip(0, len(support) - 1)]
    realized = float((support * w).sum())
    return sample, realized


def simulate_stats(keys, values, alpha, lag_fn, burnin):
    """Accumulate (A, b, v_sq, n) on even (fit) and odd (eval) steps."""
    steps, seeds, d = keys.shape
    S = np.zeros((seeds, d, d))
    stats = {k: dict(A=np.zeros((d, d)), b=np.zeros(d), v=0.0, n=0)
             for k in ("fit", "eval")}
    for t in range(steps):
        k, v = keys[t], values[t]
        s_dec = alpha[None, :, None] * S
        kS = np.einsum("sd,sdv->sv", k, s_dec)
        S = s_dec + np.einsum("sd,sv->sdv", k, v - MU * kS)
        if t < burnin:
            continue
        lags = lag_fn(seeds)
        if np.any(t - lags < 0):
            continue
        q = keys[t - lags, np.arange(seeds)]             # (seeds, d)
        v_lag = values[t - lags, np.arange(seeds)]
        X = q[:, :, None] * S                            # (seeds, d_k, d_v)
        X2 = X.transpose(0, 2, 1).reshape(seeds * d, d)  # rows (seed, v-dim)
        vv = v_lag.reshape(-1)
        which = "fit" if t % 2 == 0 else "eval"
        st = stats[which]
        st["A"] += X2.T @ X2
        st["b"] += X2.T @ vv
        st["v"] += float(vv @ vv)
        st["n"] += X2.shape[0]
    return stats


def mse_of_gamma(gam, st_fit, st_ev):
    den = float(gam @ st_fit["A"] @ gam)
    num = float(gam @ st_fit["b"])
    kappa = num / den if den > 0 else 0.0
    a = float(gam @ st_ev["A"] @ gam)
    b = float(gam @ st_ev["b"])
    return (kappa * kappa * a - 2.0 * kappa * b + st_ev["v"]) / st_ev["n"]


def main():
    rng = np.random.default_rng(4242)
    steps, burnin, seeds = 12000, 4200, 6
    alpha, lam = retention_profile()
    keys, values = make_keys_values(rng, steps, seeds)
    c_emp = (keys[burnin:] ** 2).mean(axis=(0, 1))

    # measured row energies (time average of the shared simulation)
    S = np.zeros((seeds, D, D))
    row_sum = np.zeros(D)
    n_rows = 0
    for t in range(steps):
        k, v = keys[t], values[t]
        s_dec = alpha[None, :, None] * S
        kS = np.einsum("sd,sdv->sv", k, s_dec)
        S = s_dec + np.einsum("sd,sv->sdv", k, v - MU * kS)
        if t >= burnin:
            row_sum += (S ** 2).sum(-1).sum(0)
            n_rows += seeds
    m_emp = row_sum / n_rows
    rho = np.sqrt(m_emp)
    tau_eff = 1.0 / (1.0 - lam + 2.0 * MU * lam * c_emp)

    Hs = [5, 7, 10, 14, 20, 27, 38, 54, 76, 107, 151, 213, 301, 425, 600, 1000]
    p_grid = np.round(np.arange(0.0, 1.201, 0.02), 3)
    results = []
    for family in ("geometric", "bimodal", "power"):
        for H in Hs:
            if family == "geometric" and H <= 6:
                continue          # geometric support starts at lag 6; H<=6 is degenerate
            lag_fn, realized = lag_sampler(family, H, rng)
            st = simulate_stats(keys, values, alpha, lag_fn, burnin)
            fit, ev = st["fit"], st["eval"]
            mses = {p: mse_of_gamma(rho ** (-p), fit, ev) for p in p_grid}
            p_star = min(mses, key=mses.get)
            mse_unit = mses[0.0]
            # Corollary 3.8 static filter with the realized horizon
            gH = np.sqrt(lam) / (1.0 + (realized - 1.0) * (1.0 - np.sqrt(lam)))
            gam_stat = gH / (c_emp * tau_eff)               # ~ g_H / m*
            mse_stat = mse_of_gamma(gam_stat, fit, ev)
            sl = np.polyfit(np.log(rho), np.log(gam_stat), 1)[0]
            # theory: local p at the energy-weighted mean tau_eff
            w = m_emp / m_emp.sum()
            tau_bar = float((w * tau_eff).sum())
            p_theory = 4.0 * tau_bar / (2.0 * tau_bar + realized - 1.0)
            results.append(dict(
                family=family, H=H, H_realized=realized,
                p_star=float(p_star), mse_p_star=float(mses[p_star]),
                mse_unit=float(mse_unit), mse_stat_filter=float(mse_stat),
                advantage=1.0 - float(mses[p_star]) / float(mse_unit),
                p_fit_stat_filter=float(-sl),
                p_theory_weighted=p_theory, tau_bar=tau_bar,
            ))
            print(f"[{family:9s}] H={H:5d} (real {realized:7.1f})  p*={p_star:.2f}  "
                  f"p_fit(stat)={-sl:.3f}  p_theory={p_theory:.3f}  "
                  f"adv={results[-1]['advantage']*100:5.1f}%", flush=True)

    out = dict(config=dict(steps=steps, burnin=burnin, seeds=seeds, mu=MU,
                           d=D, p_grid=[float(p) for p in p_grid]),
               results=results)
    (HERE / "p_vs_h.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
