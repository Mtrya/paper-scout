#!/usr/bin/env python3
"""自绘教学图：ReEmbody 抽屉任务 Φ0 契约的终态几何容差与时序窗口（依据论文 §3.1 契约描述与表 S1）。

左栏剖面按 1mm=2 单位等比绘制：水平 2mm=4、下方 4mm=8、上方 3mm=6 单位；方块 20 单位见方。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.8, 5.6), width_ratios=[1.05, 1])

# ---------- 左图：终态剖面（1mm = 2 单位） ----------
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
ax.set_title("终态剖面：方块入腔、抽屉关回", fontsize=12, weight="bold", pad=8)

# 柜体（示意外壳）
ax.add_patch(Rectangle((4, 6), 92, 72, fill=False, edgecolor="#999999",
                       linewidth=1.4, linestyle=(0, (5, 4))))
ax.text(50, 84, "柜体剖面（示意）", fontsize=9.5, color="#777777", ha="center")

# 抽屉本体：前板 + 底板 + 后板
for (x, y, w, h) in [(10, 10, 6, 38), (10, 10, 74, 10), (78, 10, 6, 38)]:
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#d9d2c5", edgecolor="#6b6355", lw=1.6))
ax.text(13, 40, "前板", fontsize=8.5, color="#55503f", ha="center", va="center", rotation=90)
ax.text(47, 15, "底板", fontsize=8.5, color="#55503f", ha="center", va="center")
ax.text(81, 40, "后板", fontsize=8.5, color="#55503f", ha="center", va="center", rotation=90)

# 内腔（顶面为容器口基准线）
ax.add_patch(Rectangle((16, 20), 62, 34, fill=False, edgecolor="#b03a2e",
                       linewidth=1.2, linestyle=(0, (4, 3))))
ax.text(18, 51, "内腔", fontsize=9.5, color="#b03a2e", ha="left", va="center")

# 方块（20 单位见方）与允许位置包络（水平 ±2mm、下方 4mm、上方 3mm → 4/8/6 单位）
ax.add_patch(Rectangle((41, 28), 20, 20, facecolor="#1f5fa8", edgecolor="#123c6b", lw=1.4))
ax.text(51, 38, "方块", fontsize=10, color="white", ha="center", va="center", weight="bold")
# 包络只用左右竖线与四角短标，避免与内腔上下虚线重合
for xx in (37, 65):
    ax.plot([xx, xx], [20, 54], color="#1f5fa8", lw=1.0, linestyle=(0, (2, 2.5)))
for xx, dx in ((37, 6), (65, -6)):
    for yy in (20, 54):
        ax.plot([xx, xx + dx], [yy, yy], color="#1f5fa8", lw=1.0, linestyle=(0, (2, 2.5)))
ax.text(51, 57.5, "允许位置包络", fontsize=8.5, color="#1f5fa8", ha="center")

# 支撑接触（底板顶面上、方块正下方）
ax.plot([41, 61], [20, 20], color="#3a7d44", lw=4, solid_capstyle="butt")
ax.text(66, 14, "支撑接触 ≥80%\n（末 0.2s）", fontsize=9, color="#2d5e35",
        ha="center", va="center", linespacing=1.3)

# 容差标注（箭头两端严格落在方块边与包络边/底板顶面/内腔顶线上）
def darrow(x1, y1, x2, y2, color):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="<|-|>",
                                 mutation_scale=11, color=color, lw=1.5))

darrow(37, 38, 41, 38, "#1f5fa8")
ax.text(26.5, 41.5, "水平 2mm", fontsize=9, color="#1f5fa8", ha="center")
darrow(61, 38, 65, 38, "#1f5fa8")
ax.text(71.5, 41.5, "水平 2mm", fontsize=9, color="#1f5fa8", ha="center")
darrow(51, 20, 51, 28, "#b03a2e")
ax.text(54, 24, "下方 4mm", fontsize=9, color="#b03a2e", ha="left", va="center")
darrow(51, 48, 51, 54, "#b03a2e")
ax.text(54, 51, "上方 3mm", fontsize=9, color="#b03a2e", ha="left", va="center")

# ---------- 右图：开度时序 ----------
bx.set_xlim(0, 100); bx.set_ylim(-0.06, 1.12)
bx.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
bx.set_xticks([])
bx.set_ylabel("归一化开度（全闭 0 → 全开 1）", fontsize=10)
bx.set_xlabel("时间（示意，不等比）", fontsize=10)
bx.set_title("时序窗口：先开够、再插入、关回保持", fontsize=12, weight="bold", pad=8)

bx.axhline(0.8, color="#b03a2e", lw=1.1, linestyle=(0, (5, 4)))
bx.text(99, 0.82, "0.8 阈值", fontsize=8.5, color="#b03a2e", ha="right", va="bottom")
bx.axhline(0.1, color="#777777", lw=1.0, linestyle=(0, (5, 4)))
bx.text(99, 0.115, "0.1", fontsize=8.5, color="#777777", ha="right", va="bottom")

xs = [0, 8, 14, 34, 42, 62, 70, 100]
ys = [0.02, 0.9, 0.9, 0.9, 0.9, 0.06, 0.05, 0.05]
bx.plot(xs, ys, color="#1f5fa8", lw=2.4, solid_joinstyle="round")

bx.fill_between([14, 34], 0.8, 0.9, color="#1f5fa8", alpha=0.12)
bx.text(24, 1.03, "插入期：开度 ≥0.8", fontsize=9, color="#1f5fa8", ha="center", weight="bold")
bx.text(24, 0.85, "（先达 0.8 才允许插入）", fontsize=8, color="#1f5fa8", ha="center")

bx.annotate("关回：末 0.2s 开度 ≤0.1\n且支撑接触 ≥80%", xy=(64, 0.06), xytext=(84, 0.48),
            fontsize=9, color="#3a7d44", ha="center",
            arrowprops=dict(arrowstyle="-|>", color="#3a7d44", lw=1.4))
bx.annotate("末 1s：释放方块\n位置波动 ≤3mm", xy=(90, 0.05), xytext=(88, 0.24),
            fontsize=9, color="#666666", ha="center",
            arrowprops=dict(arrowstyle="-|>", color="#888888", lw=1.3))

for spine in ["top", "right"]:
    bx.spines[spine].set_visible(False)

out = Path(__file__).resolve().parents[2] / "assets" / "reembody-drawer-contract.png"
fig.text(0.995, 0.012,
         "自绘示意图 · 依据 ReEmbody §3.1 与表 S1 契约条目 · 剖面按水平:下方:上方 = 2:4:3mm 等比、时间轴不等比",
         fontsize=8, color="#888888", ha="right")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(out, dpi=170)
print(f"saved: {out}")
