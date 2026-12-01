"""LoopTitan step-size boundary probe (paper Sec. 4, Lemma C.5, Tab. C3, Fig. C1).

Muon's per-unit-learning-rate step on a p x q matrix is
    ||U_t||_2 = rho * ||X_t||_2,   rho = 0.2 * sqrt(max(p, q)),
with ||X_t||_2 in [m_*, M_*] = [0.6818, 1.2024] after 5 Newton-Schulz iterations
(when ||X_0||_F = 1).  So Muon's step size is pinned by the matrix SHAPE alone:
matrices sharing the same max dimension get the same step, whatever the gradient.
AdamW's step depends on the gradient spectrum and spreads across matrices.

This probe measures ||U_t||_2 (update direction per unit lr, after a 300-step
gradient stream) for:
  * the 3 x 3 grid of (shape x gradient type) cells from the phase-A probe, and
  * the LoopTitan MoE-12 output-projection shapes: attention 1280x1280 and expert
    1280x432 / 432x1280, all with max(p,q) = 1280 -> rho = 7.155 (paper's own
    numerical check, Appendix C.5).

Run:  code/probe-venv/bin/python code/stepsize_boundary.py
Outputs: code/stepsize_boundary.json, runs/2026-12-01-looptitan-mirror/assets/looptitan-stepsize.png
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prop1_boundary import AdamW, Muon  # noqa: E402

WS = Path(__file__).resolve().parents[4]
RUN = WS / "runs/2026-12-01-looptitan-mirror"

M_STAR, MMAX_STAR = 0.6818, 1.2024
T = 300

SHAPE_GROUPS = {
    "phase-A trio (unequal max dims 88..256)": [
        ("expert-like 256x88", (256, 88)),
        ("attn-like 256x256", (256, 256)),
        ("tall 88x256", (88, 256)),
    ],
    "LoopTitan MoE-12 output projections (max dim 1280)": [
        ("attention 1280x1280", (1280, 1280)),
        ("expert W2 1280x432", (1280, 432)),
        ("expert W1 432x1280", (432, 1280)),
    ],
}
GRAD_KINDS = ["gauss", "aniso", "rank1"]


def spectral(U):
    return float(np.linalg.svd(U, compute_uv=False)[0])


def adamw_dir(grads, eps=1e-8):
    """Last AdamW update direction U_T per unit lr (lam=0, lr=1)."""
    th = np.zeros_like(grads[0])
    opt = AdamW(th, 1.0, 0.0, th.shape, eps=eps)
    for g in grads[:-1]:
        opt.step(g)
    before = opt.th.copy()
    opt.step(grads[-1])
    return before - opt.th


def muon_dir(grads):
    th = np.zeros_like(grads[0])
    opt = Muon(th, 1.0, 0.0, th.shape)
    for g in grads[:-1]:
        opt.step(g)
    before = opt.th.copy()
    opt.step(grads[-1])
    return before - opt.th


def grad_stream(shape, kind, steps=T, seed=0):
    rng = np.random.default_rng(seed)
    p, q = shape
    out = []
    for _ in range(steps):
        if kind == "gauss":
            g = rng.normal(0, 1, shape)
        elif kind == "rank1":
            u = rng.normal(0, 1, p)
            v = rng.normal(0, 1, q)
            g = np.outer(u, v)
        elif kind == "aniso":
            g = rng.normal(0, 1, shape) * (1.0 / np.arange(1, q + 1))
        else:
            raise ValueError(kind)
        out.append(g)
    return out


def main():
    results = {"setup": {"steps": T, "m_star": M_STAR, "M_star": MMAX_STAR,
                         "rho_rule": "0.2*sqrt(max(p,q))",
                         "metric": "spectral norm ||U_T||_2 of the last update per unit lr"},
                "cells": []}
    for group, shapes in SHAPE_GROUPS.items():
        for sname, shape in shapes:
            p, q = shape
            rho = 0.2 * np.sqrt(max(p, q))
            for kind in GRAD_KINDS:
                gs = grad_stream(shape, kind, seed=hash((sname, kind)) % 2**31)
                ua = spectral(adamw_dir(gs))
                um = spectral(muon_dir(gs))
                results["cells"].append({
                    "group": group, "shape": sname, "grad_type": kind,
                    "p": p, "q": q, "rho": rho,
                    "muon_band": [M_STAR * rho, MMAX_STAR * rho],
                    "adamw_norm2": ua, "muon_norm2": um,
                })
                print(f"{sname:>22s} {kind:>6s} rho={rho:6.3f}  "
                      f"Muon ||U||2={um:8.3f}  AdamW ||U||2={ua:10.3f}")

    mu = [c["muon_norm2"] for c in results["cells"]]
    aw = [c["adamw_norm2"] for c in results["cells"]]
    results["summary"] = {
        "muon_max_over_min_all_cells": max(mu) / min(mu),
        "adamw_max_over_min_all_cells": max(aw) / min(aw),
    }
    for group in SHAPE_GROUPS:
        cells = [c for c in results["cells"] if c["group"] == group]
        mu_g = [c["muon_norm2"] for c in cells]
        aw_g = [c["adamw_norm2"] for c in cells]
        results["summary"][group] = {
            "muon_max_over_min": max(mu_g) / min(mu_g),
            "adamw_max_over_min": max(aw_g) / min(aw_g),
            "muon_band_low": min(c["muon_band"][0] for c in cells),
            "muon_band_high": max(c["muon_band"][1] for c in cells),
        }
    (WS / "code/stepsize_boundary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["summary"], indent=2))

    # ---------------------------- figure ------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), layout="constrained")
    for ax, group in zip(axes, SHAPE_GROUPS):
        cells = [c for c in results["cells"] if c["group"] == group]
        labels = [f"{c['shape']}\n{c['grad_type']}" for c in cells]
        x = np.arange(len(cells))
        w = 0.38
        ax.bar(x - w / 2, [c["muon_norm2"] for c in cells], w,
               label="Muon ||U||$_2$", color="#4477aa", edgecolor="black", linewidth=0.4)
        ax.bar(x + w / 2, [c["adamw_norm2"] for c in cells], w,
               label="AdamW ||U||$_2$", color="#ee6677", edgecolor="black", linewidth=0.4)
        # Muon shape-only band per cell (same rho within a shape here)
        for i, c in enumerate(cells):
            ax.hlines(c["muon_band"], i - w / 2 - 0.05, i - w / 2 + w / 2 + 0.05,
                      color="#4477aa", linestyle=":", linewidth=1.2)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel("||U||$_2$ per unit learning rate (log)")
        ax.set_title(group, fontsize=10)
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_title("phase-A trio: shapes with different max dimensions\n"
                      "(dotted: Muon shape-only band [m$_*$ρ, M$_*$ρ])", fontsize=10)
    axes[1].set_title("LoopTitan MoE-12 output projections: max dim 1280 for all\n"
                      "→ same ρ=7.155 → Muon steps coincide; AdamW spreads", fontsize=10)
    fig.savefig(RUN / "assets/looptitan-stepsize.png", dpi=160)
    print(f"wrote {RUN / 'assets/looptitan-stepsize.png'}")


if __name__ == "__main__":
    main()
