"""Report figures for the InSync thread + a whitespace self-check on every saved PNG.

  insync-toy-arms.png        3-arm toy RL: learning curves, final bars, attribution metrics
  insync-judge-ablation.png  judge evidence ablation: precision/recall per condition + per-family matrix
  insync-info-boundary.png   the information-set boundary diagram (planner vs verifier vs deployment)

Run:  uv run --with numpy --with matplotlib python code/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "assets"
ASSETS.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9})
C = {"outcome": "#d62728", "episode": "#ff7f0e", "turn": "#2ca02c"}
LABEL = {"outcome": "outcome-only (GRPO)", "episode": "+ penalty, episode-spread", "turn": "+ turn-level credit (InSync)"}


def save(fig, name):
    p = ASSETS / name
    fig.savefig(p, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    im = Image.open(p).convert("RGB")
    a = np.asarray(im.convert("L"))
    nonwhite = np.where(~(a > 250).all(axis=1))[0], np.where(~(a > 250).all(axis=0))[0]
    pad = 8
    box = (max(0, int(nonwhite[1].min()) - pad), max(0, int(nonwhite[0].min()) - pad),
           min(im.width, int(nonwhite[1].max()) + pad), min(im.height, int(nonwhite[0].max()) + pad))
    im.crop(box).save(p)
    a = np.asarray(Image.open(p).convert("L"))
    white = a > 250
    rows = np.where(~white.all(axis=1))[0]
    cols = np.where(~white.all(axis=0))[0]
    h, w = a.shape
    m = {"top": int(rows.min()), "bottom": int(h - 1 - rows.max()),
         "left": int(cols.min()), "right": int(w - 1 - cols.max())}
    frac = max(m.values()) / max(h, w)
    print(f"{name}: {w}x{h}px, max white margin {max(m.values())}px ({frac:.1%}) -> {'OK' if frac < 0.04 else 'TOO MUCH WHITE'}")


def band(ax, xs, ys, color, label):
    ys = np.asarray(ys, dtype=float)
    m = np.nanmean(ys, axis=0)
    lo, hi = np.nanmin(ys, axis=0), np.nanmax(ys, axis=0)
    ax.fill_between(xs, lo, hi, color=color, alpha=0.18, linewidth=0)
    ax.plot(xs, m, color=color, label=label, linewidth=1.8)


def toy_figure():
    d = json.load((HERE / "results_arms.json").open())
    fig, axs = plt.subplots(2, 2, figsize=(9.6, 6.6), constrained_layout=True)
    ax = axs[0, 0]
    for arm, runs in d.items():
        xs = [c["iter"] for c in runs[0]["curves"]]
        band(ax, xs, [[c["sr"] for c in r["curves"]] for r in runs], C[arm], LABEL[arm])
    ax.set(xlabel="RL step", ylabel="task success (greedy, 4 contexts)", ylim=(0.4, 1.02))
    ax.set_title("(a) Success rate during training")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)

    ax = axs[0, 1]
    for arm, runs in d.items():
        xs = [c["iter"] for c in runs[0]["curves"]]
        band(ax, xs, [[c["inc"] for c in r["curves"]] for r in runs], C[arm], LABEL[arm])
    ax.set(xlabel="RL step", ylabel="planning inconsistency (sampled)", yscale="log", ylim=(0.005, 1))
    ax.set_title("(b) Inconsistency rate during training (log)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25, which="both")

    ax = axs[1, 0]
    arms = list(d)
    sr = [[r["final"]["sr"] for r in d[a]] for a in arms]
    inc = [[r["final"]["inc"] for r in d[a]] for a in arms]
    x = np.arange(3)
    short = {"outcome": "outcome-only\n(GRPO)", "episode": "+ penalty,\nepisode-spread",
             "turn": "+ turn-level credit\n(InSync)"}
    ax.bar(x - 0.2, [np.mean(v) for v in sr], 0.36, yerr=[np.ptp(v) / 2 for v in sr],
           color=[C[a] for a in arms], capsize=3, label="success rate")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, [np.mean(v) for v in inc], 0.36, yerr=[np.ptp(v) / 2 for v in inc],
            color=[C[a] for a in arms], alpha=0.45, capsize=3, label="inconsistency")
    ax.set(xticks=x, xticklabels=[short[a] for a in arms], ylabel="success rate (160 sampled episodes)")
    ax2.set_ylabel("inconsistency rate", color="#555555")
    ax.set_ylim(0, 1.15)
    ax2.set_ylim(0, 0.55)
    ax.set_title("(c) Final metrics (mean over 3 seeds, bar = range)")

    ax = axs[1, 1]
    fid = [np.nanmean([r["fid_mean"] for r in d[a]]) for a in arms]
    cneg = [np.nanmean([r["culprit_neg_mean"] for r in d[a]]) for a in arms]
    ax.bar(x - 0.2, fid, 0.36, color=[C[a] for a in arms], label="attribution fidelity")
    ax.bar(x + 0.2, cneg, 0.36, color=[C[a] for a in arms], alpha=0.45, label="culprit turns penalized")
    ax.set(xticks=x, xticklabels=[short[a] for a in arms], ylim=(0, 1.1), ylabel="share")
    ax.set_title("(d) Where the negative advantage lands")
    ax.legend(loc="upper left")
    for i, (f, n) in enumerate(zip(fid, cneg)):
        ax.text(i - 0.2, f + 0.02, f"{f:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, n + 0.02, f"{n:.2f}", ha="center", fontsize=8)
    save(fig, "insync-toy-arms.png")


def judge_figure():
    d = json.load((HERE / "results_judge_ablation.json").open())
    summary = d["summary"]
    conds = ["full", "no_raw", "no_next", "no_raw_no_next", "no_ee", "no_goal_spec"]
    fams = ["phantom_hold", "missed_drop", "wrong_held", "hand_full", "already_done", "false_completion"]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.4), constrained_layout=True)

    ax = axs[0]
    x = np.arange(len(conds))
    prec = [summary[c]["precision"] for c in conds]
    rec = [summary[c]["recall"] for c in conds]
    ax.bar(x - 0.2, prec, 0.38, color="#2ca02c", label="precision")
    ax.bar(x + 0.2, rec, 0.38, color="#1f77b4", label="recall")
    for i, c in enumerate(conds):
        ax.text(i, max(prec[i], rec[i]) + 0.02, f"P {prec[i]:.2f}\nR {rec[i]:.2f}",
                ha="center", va="bottom", fontsize=7.5, color="#333333", linespacing=1.1)
    ax.set(xticks=x, xticklabels=["A", "B", "C", "D", "E", "F"], ylim=(0, 1.34),
           ylabel="score over 16 synthetic decisions",
           xlabel="A full    B no_raw    C no_next\nD no_raw_no_next    E no_ee    F no_goal_spec")
    ax.set_title("(a) Judge accuracy under evidence ablation")
    ax.legend(loc="upper center", ncol=2, framealpha=1.0, edgecolor="#cccccc")
    ax.grid(alpha=0.25, axis="y")

    ax = axs[1]
    m = np.zeros((len(conds), len(fams)))
    for i, c in enumerate(conds):
        for j, f in enumerate(fams):
            v = summary[c]["per_family"][f]
            m[i, j] = v["tp"] / (v["tp"] + v["fn"]) if v["tp"] + v["fn"] else np.nan
    im = ax.imshow(m, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set(xticks=range(len(fams)), xticklabels=[f.replace("_", "\n") for f in fams],
           yticks=range(len(conds)), yticklabels=conds)
    for i in range(len(conds)):
        for j in range(len(fams)):
            if not np.isnan(m[i, j]):
                v = summary[conds[i]]["per_family"][fams[j]]
                ax.text(j, i, f"{m[i, j]:.0%}\n{v['tp']}/{v['fp']}/{v['fn']}", ha="center", va="center", fontsize=8)
    ax.set_title("(b) Per-family recall (TP/FP/FN annotated)")
    fig.colorbar(im, ax=ax, shrink=0.85)
    save(fig, "insync-judge-ablation.png")


def boundary_figure():
    fig, ax = plt.subplots(figsize=(9.8, 5.9), constrained_layout=True)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc, title, fs=9.5):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor="#333333", linewidth=1.4))
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontsize=fs, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.50, text, ha="center", va="top", fontsize=fs - 1.2)

    def arrow(x0, y0, x1, y1, color, ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.6, linestyle=ls))

    box(0.4, 3.6, 3.5, 2.1,
        "sees: task goal text,\n<=5 history frames + current\nexterior & wrist images", "#dbe9f6",
        "System 2 planner (trained by RL)", fs=10)
    box(0.4, 0.5, 3.5, 1.7, "frozen VLA / WAM /\nsymbolic skills", "#e8e8e8", "System 1 policy", fs=10)
    box(4.7, 2.0, 2.5, 2.4, "true object poses,\ngripper state,\ntask predicates", "#e6f4e6",
        "World state (simulator)", fs=10)
    box(7.9, 3.4, 2.1, 2.5,
        "full state snapshot,\nNEXT decision snapshot\n(co-motion test),\nplanner narration,\ngoal predicates", "#fdf0d5",
        "World-state verifier\n(training only)", fs=10)

    arrow(2.15, 3.6, 2.15, 2.2, "#1f77b4")
    ax.text(1.30, 2.85, "language command", ha="center", va="bottom", fontsize=8.6, color="#1f77b4")
    arrow(3.9, 1.5, 4.7, 2.4, "#555555")
    ax.text(4.15, 1.72, "actions", ha="center", va="bottom", fontsize=8.6, color="#555555")
    arrow(5.0, 3.1, 3.9, 4.2, "#555555")
    ax.text(4.30, 3.32, "images\n(observation)", ha="center", va="top", fontsize=8.6, color="#555555")
    arrow(7.2, 3.9, 7.9, 4.4, "#b8860b")
    ax.text(7.38, 4.26, "privileged\nstate", ha="center", va="bottom", fontsize=8.2, color="#b8860b")
    arrow(7.2, 2.6, 8.5, 3.4, "#777777", ls=":")
    ax.text(9.0, 3.25, "next decision snapshot\n(co-motion test)", ha="center", va="top", fontsize=8.2, color="#777777")
    arrow(7.9, 4.7, 3.9, 5.0, "#c0392b")
    ax.text(5.9, 5.14, "turn-level advantage", ha="center", va="bottom", fontsize=8.6, color="#c0392b")
    ax.plot([5.9, 5.9], [5.13, 4.86], color="#c0392b", linewidth=0.9)

    ax.text(5.0, 6.15, "deployment: the verifier and privileged state are discarded — the planner acts on images alone",
            ha="center", fontsize=9.5, style="italic", color="#444444")
    ax.text(5.0, 0.08, "information asymmetry: the planner's info set is a strict subset of the verifier's info set",
            ha="center", fontsize=9.5, color="#c0392b")
    save(fig, "insync-info-boundary.png")


if __name__ == "__main__":
    toy_figure()
    judge_figure()
    boundary_figure()
