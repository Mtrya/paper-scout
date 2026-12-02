"""Figures for the CALVIN-MAX thread.

fig_protocol.png        the three-arm protocol and what Mid has that Pre does not, item by item
fig_a2_queue_groups.png (a) Pre/flush/Mid levels where the oracle-flush arm exists,
                        (b) perceptual timing by group, replan-every-step vs chunked
fig_a3_h6.png           next-instruction cost, conditional (paper) vs unconditional

All numbers are read from out/*.json, which a1_audit.py / a2_mechanism.py / a3_h6.py write.

    python figures.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

import common as C  # noqa: E402

INK = "#1b1b1b"
GREY = "#8a8a8a"
RED = "#c0392b"
BLUE = "#2c6ca8"
GREEN = "#2e7d52"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8,
                     "font.family": "DejaVu Sans"})


def clean(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
    ax.tick_params(length=2.5, color="#bbbbbb")


def protocol():
    """Three-arm protocol, plus the four things Mid has that Pre does not, each with its verdict."""
    fig = plt.figure(figsize=(11.2, 5.0))
    ax = fig.add_axes([0.02, 0.20, 0.58, 0.70])
    ax.set_xlim(-95, 400)
    ax.set_ylim(-0.55, 3.75)
    ax.axis("off")
    for name, y, col in (("Base", 3.0, GREY), ("Pre", 2.0, RED), ("Mid", 1.0, BLUE)):
        ax.text(-88, y, name, ha="left", va="center", fontsize=12, color=INK)
    ax.text(180, 3.42, "instruction k, 360 steps", fontsize=7.5, color=GREY, ha="center")
    ax.plot([0, 360], [3.0, 3.0], color=GREY, lw=2.4, solid_capstyle="round")
    ax.text(150, 3.13, "no change", fontsize=8, color=GREY)
    ax.plot([0, 360], [2.0, 2.0], color=RED, lw=2.4, solid_capstyle="round")
    ax.plot([0], [2.0], marker="s", ms=8, color=RED, zorder=5)
    ax.text(8, 2.17, "the change is in place when k begins", fontsize=8, color=RED)
    ax.plot([0, 120], [1.0, 1.0], color=GREY, lw=2.4, ls=(0, (2.5, 2.5)))
    ax.plot([120], [1.0], marker="D", ms=7.5, color=BLUE, zorder=5)
    ax.plot([120, 360], [1.0, 1.0], color=BLUE, lw=2.4, solid_capstyle="round")
    ax.text(8, 1.17, "replays Base's actions", fontsize=7.5, color=GREY)
    ax.text(132, 1.17, "the change arrives mid-motion", fontsize=8, color=BLUE)
    ax.plot([120, 120], [0.80, 2.85], color="#cfcfcf", lw=0.8, ls=":")
    ax.text(0, 0.62, "0", fontsize=7.5, color=GREY, ha="center")
    ax.text(120, 0.62, "t_on", fontsize=7.5, color=GREY, ha="center")
    ax.text(360, 0.62, "360", fontsize=7.5, color=GREY, ha="center")
    ax.text(-88, -0.25, "Y(Mid) - Y(Base)", fontsize=8, color=INK)
    ax.text(-8, -0.25, "=", fontsize=8, color=INK)
    ax.text(4, -0.25, "Y(Pre) - Y(Base)", fontsize=8, color=RED)
    ax.text(120, -0.25, "+", fontsize=8, color=INK)
    ax.text(134, -0.25, "Y(Mid) - Y(Pre)", fontsize=8, color=BLUE)
    ax.text(-88, -0.48, "ten policies, 1,377 held-out core cases:", fontsize=7.5, color=GREY)
    ax.text(118, -0.49, "-6.9", fontsize=8.4, color=INK, fontweight="bold")
    ax.text(152, -0.49, "=", fontsize=8.4, color=INK)
    ax.text(164, -0.49, "-9.3", fontsize=8.4, color=RED, fontweight="bold")
    ax.text(198, -0.49, "+", fontsize=8.4, color=INK)
    ax.text(210, -0.49, "+2.4", fontsize=8.4, color=BLUE, fontweight="bold")
    ax.set_title("three arms, one change, identical history until instruction k", fontsize=9.5,
                 color=INK, loc="left", pad=4)

    ax2 = fig.add_axes([0.615, 0.16, 0.375, 0.72])
    ax2.axis("off")
    ax2.text(0, 1.02, "what Mid has that Pre does not", fontsize=9.5, color=INK, va="bottom")
    items = [
        ("queued actions from the clean view", "partly", "queue term +0.1 to +4.8 (pi0.5: -0.3);\nflush leaves +1.9 to +5.0, pooled +3.2", GREEN),
        ("a memory of frames before the change", "not required", "the four H=1 policies gain +5.5;\nonly OFT lacks frame memory", GREEN),
        ("an arm already part-way through", "yes", "Mid > rewind for 10/10;\nonly 3/10 match Pre within +/-3", BLUE),
        ("fewer steps left to be wrong in", "not shown", "bound up with progress; except\nUniVLA, residual <=1.8 pp", GREY),
    ]
    for i, (what, verdict, note, col) in enumerate(items):
        y = 0.80 - i * 0.225
        ax2.add_patch(Rectangle((0, y - 0.045), 1.0, 0.185, facecolor="#f6f6f6", edgecolor="none",
                                transform=ax2.transAxes))
        ax2.text(0.02, y + 0.09, what, fontsize=7.8, color=INK, transform=ax2.transAxes, va="center")
        ax2.text(0.02, y + 0.005, note, fontsize=7.0, color=GREY, transform=ax2.transAxes, va="center",
                 linespacing=1.35)
        ax2.text(0.98, y + 0.09, verdict, fontsize=7.6, color=col, transform=ax2.transAxes,
                 va="center", ha="right", fontweight="bold")
    fig.savefig(C.ASSETS / "calvin-max-protocol.png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def a2():
    d = json.loads((C.OUT / "a2.json").read_text())
    fl = sorted(d["flush"], key=lambda r: -r["pre"])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.0),
                                  gridspec_kw={"width_ratios": [1.25, 0.95], "wspace": 0.42})
    ys = np.arange(len(fl))[::-1]
    for y, r in zip(ys, fl):
        ax.plot([r["pre"], r["mid"]], [y, y], color="#dddddd", lw=6, solid_capstyle="round", zorder=1)
        ax.plot(r["pre"], y, marker="s", ms=6.5, color=RED, zorder=3)
        ax.plot(r["flush"], y, marker="o", ms=5.8, mfc="white", mec=GREEN, mew=1.4, zorder=4)
        ax.plot(r["mid"], y, marker="D", ms=6, color=BLUE, zorder=3)
        ax.text(r["mid"] + 1.4, y, f"{r['queue_term_mid_minus_flush']:+.1f}", fontsize=7,
                color=GREY, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([r["policy"] for r in fl], fontsize=8.5)
    ax.set_xlabel("success on the affected instruction (%)\nrealized perceptual core cases", fontsize=8)
    ax.set_xlim(53, 100)
    ax.set_ylim(-0.7, len(fl) - 0.3)
    ax.set_title("(a) the queue is part of it, not the whole of it", fontsize=9.5, loc="left")
    ax.text(99.5, len(fl) - 0.55, "queue term (pp)", fontsize=7, color=GREY, ha="right")
    clean(ax, keep=("left", "bottom"))

    g = d["groups"]
    labels = sorted(g, key=lambda k: k)  # "H=1 ..." before "H>1 ..."
    for i, lab in enumerate(labels):
        e = g[lab]["perceptual"]
        ax2.plot([e["ci"][0], e["ci"][1]], [i, i], color=INK, lw=1.2)
        ax2.plot(e["pp"], i, marker="o", ms=7, color=BLUE if "H=1" in lab else RED, zorder=3)
        ax2.text(e["pp"], i + 0.17, f"{e['pp']:+.1f}  [{e['ci'][0]:+.1f}, {e['ci'][1]:+.1f}]",
                 fontsize=7.6, ha="center", color=INK)
        ax2.text(e["ci"][1] + 0.15, i - 0.30, f"{e['n']:,} cases", fontsize=6.8, color=GREY, ha="right")
    ax2.axvline(0, color="#cccccc", lw=0.8)
    ax2.set_yticks(range(len(labels)))
    ax2.set_yticklabels(["H = 1\nreplans every step" if "H=1" in lab else "H > 1\nholds a queue"
                         for lab in labels], fontsize=8.3)
    ax2.set_ylim(-0.5, len(labels) - 0.35)
    ax2.set_xlim(0, 9)
    ax2.set_xlabel("perceptual timing effect, Mid - Pre (pp)", fontsize=8)
    ax2.set_title("(b) take the queue away entirely and the benefit stays", fontsize=9.5, loc="left")
    clean(ax2, keep=("left", "bottom"))
    fig.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=RED, label="Pre (change at the start)"),
                        plt.Line2D([], [], marker="o", ls="", mfc="white", mec=GREEN, mew=1.4,
                                   label="Mid with an oracle flush (queue dropped at the event)"),
                        plt.Line2D([], [], marker="D", ls="", color=BLUE, label="Mid (as run)")],
               fontsize=7.4, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.10))
    fig.savefig(C.ASSETS / "calvin-max-a2-queue.png", dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def a3():
    d = json.loads((C.OUT / "a3.json").read_text())
    rs = sorted(d["per_policy"], key=lambda r: r["unconditional_pp"])
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ys = np.arange(len(rs))
    for y, r in zip(ys, rs):
        ax.plot([r["conditional_pp"], r["unconditional_pp"]], [y, y], color="#dddddd", lw=5, zorder=1)
        ax.plot(r["conditional_ci"], [y + 0.13] * 2, color=GREY, lw=1.0, zorder=2)
        ax.plot(r["unconditional_ci"], [y - 0.13] * 2, color=RED, lw=1.0, alpha=0.55, zorder=2)
        ax.plot(r["conditional_pp"], y + 0.13, marker="o", ms=6, color=GREY, zorder=3)
        ax.plot(r["unconditional_pp"], y - 0.13, marker="o", ms=6.5, color=RED, zorder=3)
        ax.text(r["unconditional_pp"] - 1.0, y - 0.30, f"{r['unconditional_pp']:+.1f}", fontsize=7.2,
                color=RED, va="center", ha="right")
    ax.set_yticks(ys)
    ax.set_yticklabels([r["policy"] for r in rs], fontsize=8.5)
    ax.set_xlabel("success on instruction k+1 after the change, Mid - Base (pp)")
    ax.set_xlim(-36, -2)
    ax.axvline(0, color="#dddddd", lw=0.8)
    ax.set_title("the paper's 5.0 to 16.8 points is a floor: it conditions on Mid solving instruction k",
                 fontsize=9, loc="left")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=GREY,
                                  label="conditional (both arms solved k), as published"),
                       plt.Line2D([], [], marker="o", ls="", color=RED,
                                  label="unconditional (a Mid failure on k counts as a failure on k+1)")],
              fontsize=7.2, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 1.0), labelspacing=0.3)
    clean(ax, keep=("left", "bottom"))
    fig.savefig(C.ASSETS / "calvin-max-a3-h6.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    protocol()
    a2()
    a3()
    print("wrote", C.ASSETS / "calvin-max-protocol.png", C.ASSETS / "calvin-max-a2-queue.png",
          C.ASSETS / "calvin-max-a3-h6.png")