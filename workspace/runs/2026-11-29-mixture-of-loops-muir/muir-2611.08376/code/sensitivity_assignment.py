"""Does the write/erase sensitivity ratio track key concentration, or the
coupling between key energy and row retention time?

The paper measures a 13x ratio on trained models and attributes it to keys
concentrating on a sparse channel subset (key participation ratio 6-7.4 out
of 128).  sensitivity_ratio.py tilts the key spectrum but always places the
largest key energy on the *fastest* decaying row, so concentration and
c-tau coupling move together there.  This probe separates them: hold the
spectrum fixed (same participation ratio) and only permute which retention
time each channel gets.

  descending  c_1 >= c_2 >= ... on tau_1 < tau_2 < ...  (fast rows get energy)
  ascending   reversed                                   (slow rows get energy)
  uniform     c_j = 1/d
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = 64
SIGMA_V2 = 1.0
MU = 0.6


def retention_profile(d=D):
    tau = np.geomspace(1.2, 600.0, d)
    alpha = np.exp(-1.0 / tau)
    return alpha.astype(np.float64), (alpha ** 2).astype(np.float64)


def spectrum(s, d=D):
    j = np.arange(1, d + 1)
    c = (d + 1 - j) ** (-s)
    return c / c.sum()


def run(assign, s=1.0, steps=3000, burnin=800, seeds=4, rng=None):
    alpha, lam = retention_profile()
    c_tau = spectrum(s)                     # energy per retention-time slot
    if assign == "descending":
        c = c_tau
    elif assign == "ascending":
        c = c_tau[::-1].copy()
    elif assign == "uniform":
        c = np.full(D, 1.0 / D)
    else:
        raise ValueError(assign)
    pr = float(1.0 / (c ** 2).sum())        # key participation ratio

    u = np.sqrt(c)[None, None, :] * (
        np.sign(rng.standard_normal((steps, seeds, D)))
        * np.abs(rng.standard_normal((steps, seeds, D))) ** 1.6 + 0.22)
    keys = (u / np.linalg.norm(u, axis=-1, keepdims=True)).astype(np.float64)
    values = rng.standard_normal((steps, seeds, D)) / np.sqrt(D)

    S = np.zeros((seeds, D, D))
    erase_sum = write_sum = 0.0
    row_sum = np.zeros(D)
    n = 0
    for t in range(steps):
        k, v = keys[t], values[t]
        s_dec = alpha[None, :] * S
        kS = np.einsum("sd,sdv->sv", k, s_dec)
        if t >= burnin:
            erase_sum += float((np.einsum("sd,sv->sdv", k, kS) ** 2).sum())
            write_sum += float((np.einsum("sd,sv->sdv", k, v) ** 2).sum())
            row_sum += (S ** 2).sum(axis=-1).sum(axis=0)
            n += seeds
        S = s_dec + np.einsum("sd,sv->sdv", k, v - MU * kS)

    m_emp = row_sum / max(n, 1)
    tau_eff = 1.0 / (1.0 - lam + 2.0 * lam * MU * c)
    theory_sum = float(np.sum(c ** 2 * lam * tau_eff))
    emp_sum = float(np.sum(c * lam * m_emp))
    erase, write = erase_sum / n, write_sum / n
    return dict(assign=assign, s=s, pr=pr,
                erase_sens=erase, write_sens=write,
                ratio_measured=write / erase,
                ratio_theory=1.0 / theory_sum,
                ratio_emp=1.0 / emp_sum,
                c_slow=float(c[-1]), c_fast=float(c[0]))


def main():
    rng = np.random.default_rng(20261130)
    rows = [run(a, rng=rng) for a in ("uniform", "ascending", "descending")]
    for r in rows:
        print(f"{r['assign']:11s} PR={r['pr']:5.1f} "
              f"erase={r['erase_sens']:.4f} write={r['write_sens']:.4f} "
              f"ratio_meas={r['ratio_measured']:7.3f} "
              f"ratio_th={r['ratio_theory']:7.3f} ratio_emp={r['ratio_emp']:7.3f}",
              flush=True)
    out = dict(mu=MU, s=1.0,
               note="E.1 stream, d=64, p_silu=1.6, no zeroing; only the "
                    "channel->retention-time assignment changes",
               results=rows)
    (HERE / "sensitivity_assignment.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
