#!/usr/bin/env python3
"""Report figures for the Born-attention thread (Q1 dilution/decay + Q3a phase task).

Reads q1_out/q1_results.json and q3a_out/q3a_results.json, writes PNGs to the
run assets directory. Every figure states the question it answers in its title
or caption helper below.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = 32
plt.rcParams.update({"font.size": 11, "axes.titlesize": 11.5, "axes.labelsize": 11,
                     "legend.fontsize": 9.5, "figure.dpi": 200})


def fig_dilution(res, out):
    sw = res["sweeps"]
    T = np.array(res["Ts"], dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), constrained_layout=True)

    # (a) needle weight vs T at fixed distance 32
    ax = axes[0]
    ax.plot(T, sw["plain"]["needle"], "o-", color="#c44e52", label="plain Born (p=1)")
    ax.plot(T, sw["p2"]["needle"], "s-", color="#dd8452", label="Born p=2 (sharpening)")
    ax.plot(T, sw["decay_g0.96875"]["needle"], "^-", color="#4c72b0", label="Born + decay ($\\gamma_h=1-2^{-5}$)")
    ax.plot(T, D / T, "--", color="gray", lw=1, label="$d/T$ theory (plain)")
    ax.plot(T, D * (D + 1) / (2 * T), "--", color="k", lw=1, label="$d(d{+}1)/2T$ theory (p=2)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("context length $T$"); ax.set_ylabel("attention weight on needle")
    ax.set_title("(a) needle @ distance 32: dilution vs forgetting")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.25, which="both")

    # (b) denominator vs T
    ax = axes[1]
    ax.plot(T, sw["plain"]["denom"], "o-", color="#c44e52", label="plain: $\\approx T/d$")
    ax.plot(T, sw["p2"]["denom"], "s-", color="#dd8452", label="p=2: $\\approx 2T/(d(d{+}1))$")
    ax.plot(T, sw["decay_g0.96875"]["denom"], "^-", color="#4c72b0",
            label="decay: $\\to 1/(d(1-\\gamma))$")
    for g, c in [(1 - 2**-5, "#4c72b0"), (1 - 2**-8, "#8172b3")]:
        ax.axhline(1 / (D * (1 - g)), color=c, ls=":", lw=1)
    ax.text(130, 1 / (D * (1 - (1 - 2**-5))) * 1.15, "$N_{\\mathrm{eff}}/d$, $\\gamma_h=1-2^{-5}$",
            fontsize=8.5, color="#4c72b0")
    ax.text(130, 1 / (D * (1 - (1 - 2**-8))) * 1.15, "$N_{\\mathrm{eff}}/d$, $\\gamma_h=1-2^{-8}$",
            fontsize=8.5, color="#8172b3")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("context length $T$"); ax.set_ylabel("denominator $Q^\\dagger \\rho_{\\mathrm{ctx}} Q$")
    ax.set_title("(b) normalization denominator vs $T$")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25, which="both")

    # (c) attention entropy vs T
    ax = axes[2]
    ax.plot(T, sw["plain"]["entropy"], "o-", color="#c44e52", label="plain Born")
    ax.plot(T, sw["p2"]["entropy"], "s-", color="#dd8452", label="p=2")
    ax.plot(T, sw["decay_g0.96875"]["entropy"], "^-", color="#4c72b0", label="+ decay")
    ax.plot(T, np.log(T), "--", color="gray", lw=1, label="$\\ln T$ (uniform)")
    ax.set_xscale("log")
    ax.set_xlabel("context length $T$"); ax.set_ylabel("attention entropy (nats)")
    ax.set_title("(c) entropy: dilution = $\\ln T$ growth")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, which="both")

    fig.suptitle("Born attention dilution vs exact decay (d=32 complex, unit keys, 5 seeds)", fontsize=12)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_distance(res, out):
    dist = res["distance"]
    fig, ax = plt.subplots(figsize=(5.4, 3.9), constrained_layout=True)
    dt = np.array(dist["plain"]["dt"], dtype=float)
    ax.plot(dt, dist["plain"]["needle"], "o-", color="#c44e52", label="plain Born (dilution only)")
    ax.plot(dt, dist["p2"]["needle"], "s-", color="#dd8452", label="p=2")
    for key, c, lbl in [("decay_g0.96875", "#4c72b0", "decay $\\gamma_h=1-2^{-5}$ ($N_{\\mathrm{eff}}{=}32$)"),
                        ("decay_g0.99609", "#8172b3", "decay $\\gamma_h=1-2^{-8}$ ($N_{\\mathrm{eff}}{=}256$)")]:
        ax.plot(dt, dist[key]["needle"], "^-", color=c, label=lbl)
        g = 1 - 2 ** -(5 + [0, 1, 2, 3][[f"decay_g{g:.5f}" for g in [1-2**-x for x in range(5,9)]].index(key)])
        w = g ** dt
        ax.plot(dt, w / (w + (g / (1 - g)) / D), "--", color=c, lw=1, alpha=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("needle distance $\\Delta t$ (tokens back)"); ax.set_ylabel("attention weight on needle")
    ax.set_title("Retrieval vs distance at $T=16384$ (dashed: $\\gamma^{\\Delta t}/(\\gamma^{\\Delta t}{+}N_{\\mathrm{eff}}/d)$)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, which="both")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_eigs(res, out):
    eigs = res["eigs"]
    fig, ax = plt.subplots(figsize=(5.4, 3.9), constrained_layout=True)
    n = len(eigs["plain"])
    ax.plot(range(1, n + 1), eigs["plain"], "o-", ms=4, color="#c44e52",
            label="plain $\\rho_{\\mathrm{ctx}}/T$: flat $\\to$ maximally mixed (dilution)")
    for key, c, lbl in [("gamma=0.96875", "#4c72b0", "decayed $\\rho^\\gamma$, $\\gamma_h=1-2^{-5}$ ($N_{\\mathrm{eff}}{=}32$)"),
                        ("gamma=0.98438", "#8172b3", "decayed $\\rho^\\gamma$, $\\gamma_h=1-2^{-6}$ ($N_{\\mathrm{eff}}{=}64$)")]:
        ax.plot(range(1, n + 1), eigs[key], "^-", ms=4, color=c, label=lbl)
    ax.axhline(1 / D, color="gray", ls=":", lw=1)
    ax.text(n * 0.72, 1 / D * 1.25, "$1/d$ (maximally mixed)", fontsize=8.5, color="gray")
    ax.set_yscale("log")
    ax.set_xlabel("eigenvalue rank of the (trace-normalized) context state")
    ax.set_ylabel("eigenvalue")
    ax.set_title("Context state spectrum at $T=16384$: decay keeps $\\rho_{\\mathrm{ctx}}$ anisotropic")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, which="both")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_schematic(out):
    """Self-drawn teaching diagram: the two causal chains (dilution vs decay)."""
    fig, ax = plt.subplots(figsize=(11.5, 4.0), constrained_layout=True)
    ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="k", lw=1.1, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10, zorder=3)

    def arrow(x1, y1, x2, y2, text="", color="k"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6), zorder=1)
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.035, text, ha="center",
                    fontsize=9, color=color, zorder=3)

    # left chain: no decay
    box(0.02, 0.55, 0.20, 0.30, "$\\rho_{\\mathrm{ctx}}=\\sum_{j\\leq k}K_jK_j^\\dagger$\n(unit keys, grows with $T$)", "#eef3fb")
    box(0.27, 0.55, 0.20, 0.30, "keys spread out\n$\\Rightarrow \\rho_{\\mathrm{ctx}}/k\\to I/d$\n(maximally mixed)", "#fdeeee")
    box(0.52, 0.55, 0.20, 0.30, "denominator\n$Q^\\dagger\\rho_{\\mathrm{ctx}}Q \\approx k/d$\n(grows, query-forgets)", "#fdeeee")
    box(0.77, 0.55, 0.21, 0.30, "weights $\\to$ uniform\nneedle weight $\\approx d/T$\nentropy $\\to\\ln T$  (dilution)", "#f7d4d4")
    arrow(0.22, 0.70, 0.27, 0.70); arrow(0.47, 0.70, 0.52, 0.70); arrow(0.72, 0.70, 0.77, 0.70)

    # right chain: with decay
    box(0.02, 0.05, 0.20, 0.30, "$\\rho_k^\\gamma=\\gamma\\rho_{k-1}^\\gamma+K_kK_k^\\dagger$\n(exact in the $d^2$ state)", "#eef7ee")
    box(0.27, 0.05, 0.20, 0.30, "old keys damped by $\\gamma^{\\Delta t}$\n$\\mathrm{tr}\\,\\rho^\\gamma\\to N_{\\mathrm{eff}}=\\frac{1}{1-\\gamma}$", "#eef7ee")
    box(0.52, 0.05, 0.20, 0.30, "denominator $\\to N_{\\mathrm{eff}}/d$\n(bounded, $T$-independent)", "#eef7ee")
    box(0.77, 0.05, 0.21, 0.30, "needle weight\n$\\frac{\\gamma^{\\Delta t}}{\\gamma^{\\Delta t}+N_{\\mathrm{eff}}/d}$\n(localized, forgets far)", "#d7ecd7")
    arrow(0.22, 0.20, 0.27, 0.20); arrow(0.47, 0.20, 0.52, 0.20); arrow(0.72, 0.20, 0.77, 0.20)

    ax.text(0.5, 0.97, "Born attention at long context: dilution (top) vs exact decay (bottom)",
            ha="center", fontsize=12.5, weight="bold")
    ax.text(0.5, 0.47, "RetNet schedule $\\gamma_h=1-2^{-(5+h)}$: $N_{\\mathrm{eff}}=2^{5+h}=32/64/128/256$ tokens per head",
            ha="center", fontsize=10, color="#444444")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_phase(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.9), constrained_layout=True)
    ax = axes[0]
    fixed = res["fixed"]
    conds = [("nuisance=True,rope=False", "phase nuisance"), ("nuisance=False,rope=False", "no nuisance (control)")]
    mixers = [("softmax", "#4c72b0"), ("realdeg2", "#dd8452"), ("born", "#55a868")]
    w = 0.35
    for i, (ck, lbl) in enumerate(conds):
        for j, (m, c) in enumerate(mixers):
            v = fixed[ck]["acc_mean"][m]
            e = fixed[ck]["acc_std"][m]
            x = i + (j - 1) * w
            ax.bar(x, v, w * 0.9, color=c, label=m if i == 0 else None,
                   yerr=e, capsize=3,
                   hatch="" if i == 0 else "//", edgecolor="white", linewidth=0.5)
    ax.axhline(1 / res["L"], color="gray", ls=":", lw=1)
    ax.text(1.62, 1 / res["L"] + 0.02, "chance $1/L$", fontsize=8.5, color="gray")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["random phase\nper token (nuisance)", "no phase (control)"])
    ax.set_ylabel("retrieval accuracy (top-1 weight)")
    ax.set_title("(a) Q3a-i fixed projections, no training")
    ax.legend(frameon=False, loc="center right")
    ax.set_ylim(0, 1.08)

    ax = axes[1]
    xs = None
    for name, c in [("softmax", "#4c72b0"), ("realdeg2", "#dd8452"), ("born", "#55a868")]:
        r = res["learned"][f"nuisance=True/{name}"]
        xs = np.linspace(0, r["epochs"], len(r["acc_mean"]))
        ax.plot(xs, r["acc_mean"], "-", color=c, label=name)
        ax.fill_between(xs, np.array(r["acc_mean"]) - np.array(r["acc_std"]),
                        np.array(r["acc_mean"]) + np.array(r["acc_std"]), color=c, alpha=0.18)
    ax.set_xlabel("training epoch"); ax.set_ylabel("held-out retrieval accuracy")
    ax.set_title("(b) Q3a-ii learned projections + RoPE (5 seeds)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_ylim(0, 1.05)
    fig.suptitle("Phase-coded retrieval: does U(1) invariance carry signal? (M=8 codes, L=16, d=32)", fontsize=12)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q1", required=True)
    ap.add_argument("--q3a", default=None)
    ap.add_argument("--assets", required=True)
    args = ap.parse_args()
    os.makedirs(args.assets, exist_ok=True)
    q1 = json.load(open(args.q1))
    fig_dilution(q1, os.path.join(args.assets, "born-dilution-decay.png"))
    fig_distance(q1, os.path.join(args.assets, "born-needle-distance.png"))
    fig_eigs(q1, os.path.join(args.assets, "born-eigspectrum.png"))
    fig_schematic(os.path.join(args.assets, "born-dilution-schematic.png"))
    if args.q3a and os.path.exists(args.q3a):
        q3a = json.load(open(args.q3a))
        fig_phase(q3a, os.path.join(args.assets, "born-phase-task.png"))
    print("figures written to", args.assets)


if __name__ == "__main__":
    main()
