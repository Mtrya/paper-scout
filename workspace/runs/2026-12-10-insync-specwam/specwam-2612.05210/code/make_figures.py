#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Report figures for thread specwam-2612.05210 -> runs/2026-12-10-insync-specwam/assets/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
ASSETS = HERE.parents[1] / "assets"

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                     "legend.fontsize": 9, "figure.dpi": 160})

REGIMES = ["unimodal", "bimodal"]
SEEDS = [0, 1, 2]


def load_cells():
    cells = {}
    for regime in REGIMES:
        for s in SEEDS:
            cells[(regime, s)] = json.loads((RES / f"arms_{regime}_s{s}.json").read_text())
    return cells


def agg(cells, regime, key, sub=None):
    vals = []
    for s in SEEDS:
        v = cells[(regime, s)][key]
        if sub is not None:
            v = v[sub]
        vals.append(v)
    return float(np.mean(vals)), float(np.max(vals) - np.min(vals))


def fig_flow(cells):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    ax = axes[0]
    d = {k: np.load(RES / f"endpoints_{k}.npy") for k in ["data", "teacher10", "draft", "dac"]}
    ax.scatter(d["data"][:, 0], d["data"][:, 1], s=6, c="lightgray", label="data", zorder=1)
    ax.scatter(d["teacher10"][:, 0], d["teacher10"][:, 1], s=9, c="tab:blue", alpha=0.6,
               label="teacher 10-step", zorder=3)
    ax.scatter(d["draft"][:, 0], d["draft"][:, 1], s=9, c="tab:orange", marker="x",
               label="draft (1 pass)", zorder=4)
    ax.scatter(d["dac"][:, 0], d["dac"][:, 1], s=9, c="tab:green", alpha=0.6,
               label="draft-and-correct", zorder=2)
    th = np.linspace(0, 2 * np.pi, 100)
    ax.plot(2 * np.cos(th), 2 * np.sin(th), "--", c="gray", lw=0.8, zorder=0)
    ax.set_title("chunk endpoints, bimodal toy (seed 0)")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(loc="center", framealpha=1.0, edgecolor="#cccccc")
    ax.set_aspect("equal")

    ax = axes[1]
    arms = [("teacher10", "A  teacher 10-step (10 calls)"),
            ("teacher1", "B  teacher 1-step (1)"),
            ("draft", "C  draft only (0)"),
            ("spec", "D  speculative (1+10 on rej.)"),
            ("dac", "E  draft-and-correct (1, batch-2)")]
    xs = np.arange(len(arms))
    for k, (regime, col) in enumerate([("unimodal", "tab:cyan"), ("bimodal", "tab:purple")]):
        mu = [agg(cells, regime, a, "success")[0] for a, _ in arms]
        lo = [agg(cells, regime, a, "success")[1] / 2 for a, _ in arms]
        ax.bar(xs + (k - 0.5) * 0.38, mu, 0.36, yerr=lo, capsize=3,
               color=col, alpha=0.85, label=regime)
    ax.set_xticks(xs); ax.set_xticklabels(["A", "B", "C", "D", "E"])
    ax.set_ylabel("task success rate")
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("decoding arms (mean ± half-range, 3 seeds)")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="none", edgecolor="none", label=lbl) for _, lbl in arms]
    leg_regime = ax.legend(loc="upper right", framealpha=0.9)
    ax.add_artist(leg_regime)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10),
              ncol=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / "specwam-draft-correct-flow.png", bbox_inches="tight")
    plt.close(fig)


def fig_premise(cells):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    ms = [1, 2, 4, 8, 16, 256]
    for ax, regime in zip(axes, REGIMES):
        mu = [agg(cells, regime, f"tmean_m{m}", "success")[0] for m in ms[1:]]
        half = [agg(cells, regime, f"tmean_m{m}", "success")[1] / 2 for m in ms[1:]]
        ax.errorbar(ms[1:], mu, yerr=half, marker="o", c="tab:red",
                    label="teacher m-rollout mean")
        t1 = agg(cells, regime, "teacher1", "success")[0]
        dr = agg(cells, regime, "draft", "success")[0]
        dc = agg(cells, regime, "dac", "success")[0]
        t10 = agg(cells, regime, "teacher10", "success")[0]
        ax.axhline(t1, ls=":", c="tab:purple", label="teacher 1-step")
        ax.axhline(dr, ls=":", c="tab:orange", label="draft only")
        ax.axhline(dc, ls="--", c="tab:green", label="draft-and-correct")
        ax.axhline(t10, ls="-", c="tab:blue", lw=1.5, alpha=0.6, label="teacher 10-step (m=1)")
        ax.set_xscale("log")
        ax.set_xticks(ms); ax.set_xticklabels(["1", "2", "4", "8", "16", "256"])
        ax.set_xlabel("m (rollouts averaged)")
        ax.set_title(regime)
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("task success rate")
    axes[0].legend(loc="lower left")
    fig.suptitle("premise check: is the multi-step teacher an accuracy upper bound?", y=1.02)
    fig.tight_layout()
    fig.savefig(ASSETS / "specwam-premise.png", bbox_inches="tight")
    plt.close(fig)


def fig_s_error():
    st = json.loads((RES / "stest.json").read_text())["unimodal"]
    s = np.load(RES / "stest_unimodal_s.npy")
    err = np.load(RES / "stest_unimodal_errraw.npy")
    kind = np.load(RES / "stest_unimodal_kind.npy")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    colors = {0: ("none", "lightgray"), 1: ("low-freq offset (L)", "tab:red"),
              2: ("high-freq jitter (H)", "tab:blue")}
    for k in [0, 1, 2]:
        m = kind == k
        ax.scatter(s[m], err[m], s=7, alpha=0.4, c=colors[k][1], label=colors[k][0])
    ax.axvline(st["tau75"], c="k", ls="--", lw=1, label="tau75")
    ax.set_xlabel("check score s")
    ax.set_ylabel("endpoint error of raw draft")
    ax.set_title(f"unimodal: s tracks jitter, not offset (Spearman ρ={st['spearman_s_errraw']:.2f})")
    ax.legend()
    ax = axes[1]
    bd = st["breakdown"]
    names = ["none", "L0.1", "L0.2", "L0.4", "H0.1", "H0.2", "H0.4"]
    xs = np.arange(len(names))
    s_rel = [bd[n]["s_mean"] / bd["none"]["s_mean"] for n in names]
    e_rel = [bd[n]["errraw_mean"] / bd["none"]["errraw_mean"] for n in names]
    ax.bar(xs - 0.2, s_rel, 0.38, color="tab:gray", label="s (rel. to none)")
    ax.bar(xs + 0.2, e_rel, 0.38, color="tab:green", label="draft error (rel. to none)")
    ax.axhline(1.0, c="k", lw=0.8, ls=":")
    ax.set_xticks(xs); ax.set_xticklabels(names)
    ax.set_ylabel("relative to unperturbed draft")
    ax.set_title("matched-RMS perturbations: s rises for H, stays flat for L")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "specwam-s-vs-error.png", bbox_inches="tight")
    plt.close(fig)


def fig_sigma_tau(cells):
    st = json.loads((RES / "stest.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    scs = [0.1, 0.2, 0.4]
    srs = [0.6, 0.8, 1.0]
    M = np.zeros((3, 3))
    for regime in ["bimodal"]:
        for i, sc in enumerate(scs):
            for j, sr in enumerate(srs):
                M[i, j] = st[regime]["sigma_grid"][f"{sc}_{sr}"]["success"]
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", c="w", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(srs)
    ax.set_yticks(range(3)); ax.set_yticklabels(scs)
    ax.set_xlabel("redraw level sigma_r"); ax.set_ylabel("check level sigma_chk")
    ax.set_title("draft-and-correct success, bimodal (tau75)")
    fig.colorbar(im, ax=ax)
    ax = axes[1]
    taus = ["dac_tau0", "dac_tau25", "dac_tau50", "dac_tau75", "dac_tau90", "dac_tau100"]
    lbls = ["always\nredraw", "p25", "p50", "p75", "p90", "always\ncorrect"]
    for regime, col in [("unimodal", "tab:cyan"), ("bimodal", "tab:purple")]:
        mu = [agg(cells, regime, t, "success")[0] for t in taus]
        ax.plot(range(len(taus)), mu, marker="o", c=col, label=regime)
    ax.set_xticks(range(len(taus))); ax.set_xticklabels(lbls)
    ax.set_ylabel("draft-and-correct success")
    ax.set_title("threshold sweep at sigma 0.2/0.8")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "specwam-sigma-tau.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cells = load_cells()
    fig_flow(cells)
    fig_premise(cells)
    fig_s_error()
    fig_sigma_tau(cells)
    print("figures written to", ASSETS)
