"""Kernel phase diagram: where does the naive chunkwise factorization break?

Extends the single C=256 point of kernel_stability.py to a phase map over
chunk size C, per-step decay magnitude (log alpha ~ -U(lo, hi)), and float
precision.  For each cell we measure the fraction of non-finite entries in the
naive cross-block factorization K / pi_s (pi_s = cumulative decay prefixes)
and the boundary-pivoted factorization, plus the minimum pi_s.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CS = [32, 64, 128, 256, 512, 1024]
RANGES = [(0.1, 0.5), (0.5, 1.0), (0.5, 2.0), (1.0, 3.0), (2.0, 4.0)]
D = 128


def cell(C, lo, hi, dtype, seed=0):
    rng = np.random.default_rng(seed)
    log_alpha = -rng.uniform(lo, hi, size=(C, D)).astype(dtype)
    Lam = np.cumsum(log_alpha, axis=0)
    K = rng.standard_normal((C, D)).astype(dtype)
    K_hat = (K * rng.uniform(0.2, 1.0, size=(C, D))).astype(dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        T_naive = (K_hat @ (K / np.exp(Lam)).T).astype(dtype)
    naive_bad = float(np.mean(~np.isfinite(T_naive)))
    p = C // 2 - 1
    pi_R = np.exp(Lam[p + 1:] - Lam[p]).astype(dtype)
    pi_L = np.exp(Lam[p] - Lam[:p + 1]).astype(dtype)
    T_piv = (K_hat[p + 1:] * pi_R) @ (K[:p + 1] * pi_L).T
    piv_bad = float(np.mean(~np.isfinite(T_piv)))
    return dict(C=C, lo=lo, hi=hi, dtype=str(np.dtype(dtype)),
                min_pi_s=float(np.exp(Lam).min()),
                naive_nonfinite=naive_bad, pivoted_nonfinite=piv_bad)


def main():
    rows = []
    for dtype in (np.float32, np.float64):
        for (lo, hi) in RANGES:
            for C in CS:
                rows.append(cell(C, lo, hi, dtype, seed=1))
                print(f"{np.dtype(dtype).name:8s} lo={lo:.1f} hi={hi:.1f} C={C:5d} "
                      f"naive={rows[-1]['naive_nonfinite']:7.4f} "
                      f"pivoted={rows[-1]['pivoted_nonfinite']:.4f} "
                      f"min_pi_s={rows[-1]['min_pi_s']:.2e}", flush=True)
    out = dict(D=D, note="log alpha ~ -U(lo,hi) per step; naive = K_hat @ (K/pi_s)^T "
               "in the given dtype; pivoted = boundary pivot at C/2",
               cells=rows)
    (HERE / "kernel_phase.json").write_text(json.dumps(out, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, dt in zip(axes, ("float32", "float64")):
        grid = np.zeros((len(RANGES), len(CS)))
        for r in rows:
            if r["dtype"] == dt:
                grid[RANGES.index((r["lo"], r["hi"])), CS.index(r["C"])] = r["naive_nonfinite"]
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap="Reds",
                       vmin=0, vmax=1)
        ax.set_xticks(range(len(CS))); ax.set_xticklabels(CS)
        ax.set_yticks(range(len(RANGES)))
        ax.set_yticklabels([f"{lo}-{hi}" for lo, hi in RANGES])
        ax.set_xlabel("chunk size C")
        ax.set_ylabel("per-step decay range $-\\log\\alpha$")
        ax.set_title(f"naive factorization non-finite fraction ({dt})")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                        fontsize=7, color="black" if grid[i, j] < 0.5 else "white")
        fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    out_png = HERE.parent.parent / "assets" / "muir-kernel-phase.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
