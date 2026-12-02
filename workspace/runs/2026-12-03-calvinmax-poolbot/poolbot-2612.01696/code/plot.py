"""Figures for the report from results/leave_sweep.json and results/replay_gap.json.

    uv run --with matplotlib --with numpy python plot.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "assets"
RES = HERE / "results"

CJK = "Noto Sans CJK SC"
if any(f.name == CJK for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = CJK
plt.rcParams["axes.unicode_minus"] = False
GREEN, ORANGE, GREY, RED = "#1f7a5c", "#e07a3f", "#8a8a8a", "#b03a2e"


def budget():
    """The paper's own numbers (Table 4): what ideal launches buy, and what the launch errors do not explain."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.15, 1]))
    labels = ["理想发射\n(无机器人)", "+ 仿真记录发射误差\n(7511 杆回放)", "PoolBot 实际"]
    vals = [93.2, 92.6, 79.1]
    bars = ax.bar(labels, vals, color=[GREY, GREY, GREEN], width=.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + .8, f"{v:.1f}%", ha="center", fontsize=11)
    ax.annotate("", xy=(1, 92.6), xytext=(0, 93.2), arrowprops=dict(arrowstyle="-", color=ORANGE, lw=2))
    ax.text(0.5, 95.6, "−0.6 点：发射误差几乎不吃掉任何一局", ha="center", color=ORANGE, fontsize=9)
    ax.annotate("", xy=(2, 81.0), xytext=(1, 92.6), arrowprops=dict(arrowstyle="<->", color=RED, lw=2))
    ax.text(1.62, 84.0, "−13.5 点：不属于发射分布", ha="left", color=RED, fontsize=9)
    ax.axhline(79.3, color=ORANGE, ls=":", lw=1.2)
    ax.text(-0.42, 76.0, "planner 假定误差 79.3%", ha="left", color=ORANGE, fontsize=8)
    ax.set_ylim(60, 100)
    ax.set_ylabel("清台率 (%, 512 局)")
    ax.set_title("论文自报：误差预算", fontsize=11)
    ax.grid(axis="y", alpha=.3)

    steps = [("512 局", 512, GREY), ("未清台", 107, ORANGE), ("以 scratch 结束", 99, RED),
             ("其中：打向\n<8 cm 近库", 56, "#7b241c"), ("safety shot", 31, "#c0392b"), ("pot", 12, "#d98880")]
    y = range(len(steps))
    ax2.barh(list(y), [s[1] for s in steps], color=[s[2] for s in steps])
    for i, s in enumerate(steps):
        ax2.text(s[1] + 6, i, str(s[1]), va="center", fontsize=9)
    ax2.set_yticks(list(y))
    ax2.set_yticklabels([s[0] for s in steps], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 560)
    ax2.set_title("输在哪：107 局未清的解剖", fontsize=11)
    ax2.grid(axis="x", alpha=.3)
    fig.suptitle("PoolBot 的一局账本（数字为论文自报，非本轮复现）", fontsize=12)
    fig.tight_layout()
    fig.savefig(ASSETS / "poolbot-error-budget.png", dpi=200)
    plt.close(fig)


def sweep():
    d = json.loads((RES / "leave_sweep.json").read_text())
    ks = sorted(d, key=lambda t: d[t]["leave_m"])
    x = [d[k]["leave_m"] * 100 for k in ks]
    clear = [d[k]["heldout"]["clear_rate"]["40"] * 100 for k in ks]
    realized = [d[k]["heldout"]["realized_success"] * 100 for k in ks]
    stuck = [d[k]["heldout"]["stuck"] / d[k]["heldout"]["racks"] * 100 for k in ks]
    code4 = [d[k]["heldout"]["code4_share"] * 100 for k in ks]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax.errorbar(x, clear, yerr=[2.2] * len(x), fmt="o-", color=GREEN, label="清台率 (%)", capsize=3)
    ax.plot(x, stuck, "s--", color=GREY, label="stuck 局占比 (%)")
    ax.axvline(4, color=ORANGE, ls=":", lw=1.5)
    ax.text(4.3, min(clear) - 1.2, "仓库取 4 cm", color=ORANGE, fontsize=9)
    ax.set_ylim(min(clear) - 3, max(clear) + 3)
    ax.set_xlabel("停球余量 leave_cushion_m (cm)")
    ax.set_ylabel("清台率 / stuck (%)")
    ax.set_title("余量扫描：清台率（误差棒 ±2.2 点 = 512 局的二项 SE）与卡死", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(alpha=.3)

    ax2.plot(x, realized, "o-", color=RED, label="叫球进袋率 (%)")
    ax2.set_ylabel("叫球进袋率 (%)", color=RED)
    ax2.set_ylim(60, 80)
    ax2.tick_params(axis="y", labelcolor=RED)
    ax3 = ax2.twinx()
    ax3.plot(x, code4, "s--", color=ORANGE, label="code-4 占 MC 抽样")
    ax3.set_ylabel("code-4 比例 (%)", color=ORANGE)
    ax3.tick_params(axis="y", labelcolor=ORANGE)
    ax2.set_xlabel("停球余量 leave_cushion_m (cm)")
    ax2.set_title("余量扫描：进袋率与规划端的 code-4", fontsize=11)
    ax2.grid(alpha=.3)
    fig.suptitle("CPU planner × 512 held-out 局：相对趋势，不是 79.1% 的复现", fontsize=11)
    fig.tight_layout()
    fig.savefig(ASSETS / "poolbot-leave-sweep.png", dpi=200)
    plt.close(fig)
    return d


def geometry(rep):
    held = rep["paper"]["heldout"]
    st = rep["strata"]
    names = ["<8 cm", "8-20 cm", ">20 cm"]
    counts = [st[n]["scratches"] for n in names]
    rates = [st[n]["scratch_rate"] * 100 for n in names]
    n = [st[n]["shots"] for n in names]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ax.bar(names, counts, color=[RED, ORANGE, GREY], width=.6)
    for i, c in enumerate(counts):
        ax.text(i, c + 1, f"{c} 次 / {n[i]} 杆", ha="center", fontsize=9)
    ax.set_title("scratch 的几何分布（CPU，1 局 1 次即终局）", fontsize=11)
    ax.set_xlabel("决策时母球距最近库边")
    ax.set_ylabel("scratch 杆数")
    ax.grid(axis="y", alpha=.3)
    ax2.bar(names, rates, color=[RED, ORANGE, GREY], width=.6)
    for i, r in enumerate(rates):
        ax2.text(i, r + .3, f"{r:.1f}%", ha="center", fontsize=9)
    ax2.axhline(31, color=RED, ls=":", lw=1.2)
    ax2.text(-0.28, 32.2, "论文近库 31%", ha="left", color=RED, fontsize=8,
             bbox=dict(fc="white", ec="none", alpha=.85))
    ax2.axhline(.6, color=GREY, ls=":", lw=1.2)
    ax2.text(-0.28, 2.4, "论文其余位置 0.6%", ha="left", color=GREY, fontsize=8,
             bbox=dict(fc="white", ec="none", alpha=.85))
    ax2.set_ylim(0, 35)
    ax2.set_title("每杆 scratch 率（竖线为论文仿真对照）", fontsize=11)
    ax2.set_xlabel("决策时母球距最近库边")
    ax2.set_ylabel("%")
    fig.suptitle(f"CPU world 无杆体：近库并不更危险（{held['scratches']} 次 scratch / {held['shots']} 杆）", fontsize=11)
    fig.tight_layout()
    fig.savefig(ASSETS / "poolbot-scratch-geometry.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    budget()
    sweep()
    rep = json.loads((RES / "replay_gap.json").read_text())
    geometry(rep)
    print("wrote", sorted(p.name for p in ASSETS.glob("poolbot-*.png")))