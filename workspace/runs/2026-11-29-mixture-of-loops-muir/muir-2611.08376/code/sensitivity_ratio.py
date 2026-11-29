"""Gate sensitivity, measured the way Proposition 3.1 states it.

Prop. 3.1(ii) is an exact identity conditioned on (k, v, Shat):
    E_db ||D_b S[db]||_F^2 = sum_j k_j^2 ||Shat_j||^2      (isotropic db)
    E_dw ||D_w S[dw]||_F^2 = ||v||^2                      (isotropic dw)
so the write/erase ratio on a stationary stream is
    R = E[||v||^2] / E[sum_j k_j^2 ||Shat_j||^2].

Two things are easy to get wrong and both change the answer:
  * db = 1 (a shared bias shift) gives (k^T Shat)^2, not sum_j k_j^2||Shat_j||^2.
    The two differ by cross-row coherence; only the second is isotropic.
  * dropping the cross-row term in the row-energy law (Prop. 3.4) costs ~11%,
    so the closure is solved here as the exact rank-one-plus-diagonal system.

The script sweeps the E.1 key generator (power-law tilt s, SiLU tail sharpness
p, coordinate sparsity) and additionally permutes which retention time each
channel is attached to, holding the key participation ratio fixed.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = 64
SIGMA_V2 = 1.0
MU = 0.6          # scalar erase rate b_bar, constant across channels
STEPS = 3000
BURNIN = 800
SEEDS = 4


def retention_profile(d=D):
    tau = np.geomspace(1.2, 600.0, d)
    alpha = np.exp(-1.0 / tau)
    return alpha.astype(np.float64), (alpha ** 2).astype(np.float64)


def spectrum(s, d=D):
    j = np.arange(1, d + 1)
    c = (d + 1 - j) ** (-s)
    return c / c.sum()


def stationary_rows(c, lam, mu=MU):
    """Exact stationary solution of the Prop. 3.4 row recurrence without
    dropping the shared cross-row term:
        m_j = lam_j (1 - 2 mu c_j) m_j + c_j sum_i mu^2 c_i lam_i m_i + c_j sig^2
    Written m = D m + c (Q + sig^2) with Q = q^T m, giving
        Q = A sig^2 / (1 - A),  A = q^T (I - D)^{-1} c,
        m = (I - D)^{-1} c (sig^2 + Q).
    """
    d = len(c)
    Dg = lam * (1.0 - 2.0 * mu * c)
    q = mu ** 2 * c * lam
    inv = 1.0 / (1.0 - Dg)
    A = float(np.sum(q * inv * c))
    Q = A * SIGMA_V2 / (1.0 - A)
    m = inv * c * (SIGMA_V2 + Q)
    return m, A


def run(assign, s, p_silu=1.6, zero_frac=0.0, rng=None):
    alpha, lam = retention_profile()
    ct = spectrum(s)
    if assign == "descending":
        c = ct
    elif assign == "ascending":
        c = ct[::-1].copy()
    elif assign == "uniform":
        c = np.full(D, 1.0 / D)
    else:
        raise ValueError(assign)
    pr = float(1.0 / np.sum(c ** 2))

    g = rng.standard_normal((STEPS, SEEDS, D))
    u = np.sqrt(c)[None, None, :] * (np.sign(g) * np.abs(g) ** p_silu + 0.22)
    if zero_frac > 0:
        u = np.where(rng.random(u.shape) < zero_frac, 0.0, u)
    keys = (u / np.linalg.norm(u, axis=-1, keepdims=True)).astype(np.float64)
    values = rng.standard_normal((STEPS, SEEDS, D)) / np.sqrt(D)

    S = np.zeros((SEEDS, D, D))
    a_iso = b_ones = w_iso = 0.0
    row_sum = np.zeros(D)
    c_meas = np.zeros(D)
    n = 0
    for t in range(STEPS):
        k, v = keys[t], values[t]
        s_dec = alpha[None, :] * S
        kS = np.einsum("sd,sdv->sv", k, s_dec)          # (seeds, d_v)
        if t >= BURNIN:
            a_iso += float(np.sum(k ** 2 * (s_dec ** 2).sum(axis=-1)))
            b_ones += float((kS ** 2).sum())
            w_iso += float((v ** 2).sum())
            row_sum += (S ** 2).sum(axis=-1).sum(axis=0)
            c_meas += (k ** 2).sum(axis=0)
            n += SEEDS
        S = s_dec + np.einsum("sd,sv->sdv", k, v - MU * kS)

    m_pred, A_cross = stationary_rows(c, lam)
    a_pred = float(np.sum(c * lam * m_pred))
    ratio_meas = w_iso / a_iso
    return dict(assign=assign, s=s, p_silu=p_silu, zero_frac=zero_frac, pr=pr,
                erase_iso=a_iso / n, erase_ones=b_ones / n, write=w_iso / n,
                ratio_iso=ratio_meas,
                ratio_ones=(w_iso / n) / (b_ones / n),
                ratio_pred=float((w_iso / n) / a_pred),
                a_cross=A_cross,
                row_law_resid=float(np.abs(row_sum / n - m_pred).sum()
                                    / m_pred.sum()),
                c_rel_err=float(np.abs(c_meas / n - c).max() / c.max()))


def main():
    rng = np.random.default_rng(20261130)
    cfgs = [dict(assign="uniform", s=0.0),
            dict(assign="descending", s=1.0),
            dict(assign="ascending", s=1.0)]
    cfgs += [dict(assign="descending", s=s) for s in (0.0, 0.25, 0.5)]
    cfgs += [dict(assign="descending", s=0.25, p_silu=p) for p in (0.75, 3.0)]
    cfgs += [dict(assign="descending", s=0.25, zero_frac=z) for z in (0.5, 0.8)]
    rows = []
    for cfg in cfgs:
        r = run(rng=rng, **cfg)
        rows.append(r)
        print(f"{r['assign']:10s} s={r['s']:.2f} p={r['p_silu']:.2f} z={r['zero_frac']:.1f} "
              f"PR={r['pr']:5.1f} iso={r['erase_iso']:.4f} ones={r['erase_ones']:.4f} "
              f"R_iso={r['ratio_iso']:6.3f} R_ones={r['ratio_ones']:6.3f} "
              f"R_pred={r['ratio_pred']:6.3f} lawres={r['row_law_resid']:.3f}", flush=True)
    out = dict(mu=MU, sigma_v2=SIGMA_V2, d=D, steps=STEPS, burnin=BURNIN,
               seeds=SEEDS,
               note="E.1 stationary stream; erase_iso is Prop. 3.1(ii)'s exact "
                    "conditional identity, erase_ones is the shared-bias direction",
               results=rows)
    (HERE / "sensitivity_ratio.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
