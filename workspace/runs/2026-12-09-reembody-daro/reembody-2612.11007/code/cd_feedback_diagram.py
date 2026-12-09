#!/usr/bin/env python3
"""自绘教学图：ReEmbody 的 C/D 双通道反馈分解（依据 §3.2、§4.4 与 llm_controller_loop/ 源码）。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
fig, ax = plt.subplots(figsize=(11.5, 6.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=10.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.6",
                                facecolor=fc, edgecolor=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight=weight, linespacing=1.45)


def arrow(x1, y1, x2, y2, color, lw=2.2, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


C, D, G = "#1f5fa8", "#b03a2e", "#3a7d44"
# 主干：LLM 控制器 -> 仿真执行 -> 两条反馈 -> 下一轮
box(36, 40, 28, 12, "LLM 代理控制器\n（GPT-6-Luna，输出完整 Python 控制器）", "#eef3fb", "#1f5fa8", 11, "bold")
box(30, 20, 40, 11, "目标本体 MuJoCo 执行\n30 Hz 控制 / 1200 Hz 物理 · 开发布局 $V_{dev}$\n12 轮 × 20 布局（与评测布局不相交）", "#f4f4f0", "#666666", 10)
box(4, 38, 24, 13, "C 通道：关系测量\n\n哪个谓词未满足（open ✓ / inside ✗）\n谓词裕度 · 事件顺序断点时刻", "#eaf1fb", C)
box(72, 38, 24, 13, "D 通道：物理诊断\n\n夹爪接触 · 双臂间隙\n关节限位裕度 · 跟踪误差", "#fbeceb", D)
box(24, 2, 52, 10, "下一轮修订：区分「任务语义未完成」（C 缺口）与「本体机械不可行」（D 违例）\n放行另需：独立回放逐位一致 + learnable 过滤（重复抓取/空闲段/状态-动作冲突）", "#eef7ee", G, 9.5)

arrow(50, 40, 50, 31.6, "#444444")
ax.text(51.2, 35.6, "执行 $g_r$", fontsize=9, color="#444444")
arrow(30, 27.5, 20, 38, C, rad=0.15)
arrow(70, 27.5, 80, 38, D, rad=-0.15)
arrow(20, 51, 36, 48.5, C, rad=-0.12)
arrow(80, 51, 64, 48.5, D, rad=0.12)
arrow(40, 12, 43, 19.4, G, rad=0.1)
ax.text(24.5, 15.2, "修订 $g_{r+1}$", fontsize=9, color=G)

ax.text(50, 56.2, "ReEmbody 反馈分解：C 说「任务还缺哪一步」，D 说「这个本体做不做得到」",
        ha="center", fontsize=12.5, weight="bold")
out = Path(__file__).resolve().parents[2] / "assets" / "reembody-cd-feedback-channels.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)
