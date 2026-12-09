#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figures for the DaRo toy referee experiment (thread daro-2612.05783).

Reads results/*.json + scatter_*.npy written by toy_referee.py and writes:
  assets/daro-premise.png          -- headroom: data vs teacher-40 vs 8-step init + per-level divergence
  assets/daro-calibration.png      -- ED estimator validation + collapse-discriminability check
  assets/daro-five-arm-main.png    -- W1 / diversity curves + final bars + gap recovery
  assets/daro-corridor-levels.png  -- per-level sliced-W1 alignment (Fig. 7 analog)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
ASSETS = HERE.parents[1] / "assets"
ASSETS.mkdir(exist_ok=True)

COLOR = dict(daro="#2563eb", daro_rawlatent="#0d9488", dmd="#d97706", dmd_oracle="#b45309",
             sft="#dc2626", terminal_only="#7c3aed", degenerate="#6b7280")
LABEL = dict(daro="DaRo corridor", daro_rawlatent="raw-latent corridor", dmd="DMD (teacher score)",
             dmd_oracle="DMD (oracle score)", sft="SFT", terminal_only="terminal-only",
             degenerate="shuffled targets")
ORDER = ["daro", "daro_rawlatent", "dmd", "dmd_oracle", "sft", "terminal_only", "degenerate"]


def load(name):
    return json.loads((RES / name).read_text())


def seed_scatter(name):
    return np.load(RES / f"scatter_{name}.npy")


def fig_premise(premise):
    p0 = premise[0]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    ax = axes[0]
    data, teach, init = seed_scatter("data_seed0"), seed_scatter("teacher40_seed0"), seed_scatter("init8_seed0")
    ax.scatter(data[::4, 0], data[::4, 1], s=3, c="#9ca3af", alpha=0.35, label="target data", rasterized=True)
    ax.scatter(teach[::4, 0], teach[::4, 1], s=3, c="#059669", alpha=0.45, label="teacher 40-step", rasterized=True)
    ax.scatter(init[::4, 0], init[::4, 1], s=3, c="#111827", alpha=0.45, label="8-step init", rasterized=True)
    ax.set_title("Same initial noises: 40-step vs 8-step sampling")
    ax.set_xlabel("z1"); ax.set_ylabel("z2"); ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.set_aspect("equal")
    ax = axes[1]
    lvl = np.array(p0["per_level_w1_init"])
    sigmas = [1 - k / 40 for k in range(40)] + [0.0]
    ax.plot(range(1, 9), lvl, "o-", c="#111827")
    ax.set_xticks(range(1, 9)); ax.set_xlabel("rollout level k (state at $\\sigma_k$)")
    ax.set_ylabel("sliced W1(rollout states, noised data)")
    ax.set_title("8-step init: where the rollout diverges")
    ax = axes[2]
    x = np.arange(3)
    w = 0.27
    for i, (name, key, c) in enumerate((("teacher 40-step", "teacher40", "#059669"),
                                         ("8-step init", "init8", "#111827"))):
        vals = [premise[s][key]["w1"] if key != "init8" else premise[s]["init8"]["w1"] for s in range(len(premise))]
        ax.bar(x + (i - 0.5) * w, vals, w, label=name, color=c)
        ax.scatter(x + (i - 0.5) * w, vals, c="white", s=12, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([f"seed {s['seed']}" for s in premise])
    ax.set_ylabel("sliced W1 to target data")
    ax.set_title(f"Headroom (noise floor {p0['w1_floor']:.4f})")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "daro-premise.png", dpi=160)
    plt.close(fig)


def fig_calibration(calib):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    cases = calib["ed_cases"]
    x = np.arange(len(cases)); w = 0.35
    hat = [c["ed_hat_mean"] for c in cases]; hat_err = [c["ed_hat_std"] for c in cases]
    pop = [c["ed_pop_mc"] for c in cases]
    ax.bar(x - w / 2, hat, w, yerr=hat_err, capsize=3, color="#2563eb", label="ED estimate (n=64, 200 reps)")
    ax.bar(x + w / 2, pop, w, color="#9ca3af", label="population ED (1e6 MC)")
    ax.set_xticks(x); ax.set_xticklabels([c["case"] for c in cases], fontsize=8)
    ax.set_ylabel("energy distance"); ax.set_title("ED estimator is unbiased (U-statistic)")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    disc = calib["collapse_discriminability"]
    obs = [d["observer"] for d in disc]
    x = np.arange(len(disc)); w = 0.25
    for i, (key, lab) in enumerate((("ed_init", "8-step init"), ("ed_collapsed", "point-mass collapse"),
                                     ("ed_shrunken", "shrunken (0.3x std)"))):
        ax.bar(x + (i - 1) * w, [d[key] for d in disc], w, label=lab,
               color=["#111827", "#dc2626", "#f59e0b"][i])
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(obs, fontsize=8)
    ax.set_ylabel("ED to reference data (log)"); ax.set_title("Collapse/blur discriminability of the loss")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "daro-calibration.png", dpi=160)
    plt.close(fig)


def fig_main(results, premise):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    steps = [cv["step"] for cv in results[0]["curves"]]
    init_w1 = {p["seed"]: p["init8"]["w1"] for p in premise}
    teach_w1 = {p["seed"]: p["teacher40"]["w1"] for p in premise}
    ax = axes[0][0]
    for arm in ORDER:
        rs = [r for r in results if r["arm"] == arm]
        if not rs:
            continue
        ws = np.array([[cv["w1"] for cv in r["curves"]] for r in rs])
        ax.plot(steps, ws.mean(0), c=COLOR[arm], label=LABEL[arm], lw=1.8)
        ax.fill_between(steps, ws.min(0), ws.max(0), color=COLOR[arm], alpha=0.15)
    ax.axhline(np.mean(list(teach_w1.values())), c="#059669", ls=":", lw=1.5, label="teacher 40-step")
    ax.axhline(np.mean(list(init_w1.values())), c="#111827", ls="--", lw=1.2, label="8-step init")
    ax.set_xlabel("training step"); ax.set_ylabel("sliced W1 to target data")
    ax.set_title("Distributional fidelity (mean ± range over 3 seeds)")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax = axes[0][1]
    for arm in ORDER:
        rs = [r for r in results if r["arm"] == arm]
        if not rs:
            continue
        ws = np.array([[cv["std_ratio_mean"] for cv in r["curves"]] for r in rs])
        ax.plot(steps, ws.mean(0), c=COLOR[arm], label=LABEL[arm], lw=1.8)
        ax.fill_between(steps, ws.min(0), ws.max(0), color=COLOR[arm], alpha=0.15)
    ax.axhline(1.0, c="#059669", ls=":", lw=1.5, label="target diversity")
    ax.set_xlabel("training step"); ax.set_ylabel("within-class std ratio (target = 1)")
    ax.set_title("Sample diversity (mode collapse < 1, blow-up > 1)")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax = axes[1][0]
    finals = {}
    for arm in ORDER:
        rs = [r for r in results if r["arm"] == arm]
        if rs:
            finals[arm] = [r["final"]["w1"] for r in rs]
    x = np.arange(len(finals))
    ax.bar(x, [np.mean(v) for v in finals.values()], 0.55,
           color=[COLOR[a] for a in finals], yerr=[np.std(v) for v in finals.values()], capsize=3)
    for i, (arm, vals) in enumerate(finals.items()):
        ax.scatter([i] * len(vals), vals, c="white", s=14, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[a] for a in finals], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("final sliced W1 (lower is better)")
    ax.set_title("Final fidelity per arm (dots = seeds)")
    ax = axes[1][1]
    gaps = {}
    for arm in ORDER:
        rs = [r for r in results if r["arm"] == arm]
        if not rs:
            continue
        rec = []
        for r in rs:
            s = r["seed"]
            denom = init_w1[s] - teach_w1[s]
            rec.append(100.0 * (init_w1[s] - r["final"]["w1"]) / denom)
        gaps[arm] = rec
    x = np.arange(len(gaps))
    ax.bar(x, [np.mean(v) for v in gaps.values()], 0.55,
           color=[COLOR[a] for a in gaps], yerr=[np.std(v) for v in gaps.values()], capsize=3)
    for i, (arm, vals) in enumerate(gaps.items()):
        ax.scatter([i] * len(vals), vals, c="white", s=14, zorder=3)
    ax.axhline(100.0, c="#059669", ls=":", lw=1.5, label="teacher 40-step (=100%)")
    ax.axhline(0.0, c="#111827", ls="--", lw=1.0, label="8-step init (=0%)")
    ax.set_xticks(x); ax.set_xticklabels([LABEL[a] for a in gaps], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("gap recovery (% of init->teacher W1 gap)")
    ax.set_title("Gap recovery (paper Table 3 'Gap' analog)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "daro-five-arm-main.png", dpi=160)
    plt.close(fig)


def fig_levels(results, premise):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    lvl_init = np.mean([p["per_level_w1_init"] for p in premise], axis=0)
    ax.plot(range(1, 9), lvl_init, "o--", c="#111827", label="8-step init", lw=1.8)
    for arm in ORDER:
        rs = [r for r in results if r["arm"] == arm]
        if not rs:
            continue
        ls = np.array([r["per_level_w1"] for r in rs])
        ax.plot(range(1, 9), ls.mean(0), "o-", c=COLOR[arm], label=LABEL[arm], lw=1.8)
        ax.fill_between(range(1, 9), ls.min(0), ls.max(0), color=COLOR[arm], alpha=0.12)
    ax.set_xticks(range(1, 9)); ax.set_xlabel("rollout level k (state at $\\sigma_k$; $\\sigma_8=0$)")
    ax.set_ylabel("sliced W1(rollout states, noised target data)")
    ax.set_title("Distribution corridor alignment along the rollout (Fig. 7 analog, mean ± range, 3 seeds)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "daro-corridor-levels.png", dpi=160)
    plt.close(fig)


def main():
    premise = load("premise.json")
    calib = load("calibration.json")
    results = load("arms_raw.json")
    fig_premise(premise)
    fig_calibration(calib)
    fig_main(results, premise)
    fig_levels(results, premise)
    print("figures written to", ASSETS)


if __name__ == "__main__":
    main()
