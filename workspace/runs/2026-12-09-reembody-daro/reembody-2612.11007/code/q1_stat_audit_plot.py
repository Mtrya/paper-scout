#!/usr/bin/env python3
"""Q1 口径审计结果图：左=RT/Ours 在三种统计口径下的策略均差；右=真机 pooled Wilson 区间。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / "q1_stat_audit.json").read_text())

plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

# ---- 左：三口径策略均值 ----
ax = axes[0]
sens = data["policy_sensitivity"]
labels = ["A 论文口径\n16 格（零产出计 0）", "B 剔 3 零产出格\n13 格", "C 再剔 Franka-Pot\n12 格"]
keys = ["A_paper_16cells", "B_drop3_zero_yield_13cells", "C_drop4_incl_franka_pot_12cells"]
rt = [sens[k]["rt"] for k in keys]
ours = [sens[k]["ours"] for k in keys]
gaps = [sens[k]["gap_pp"] for k in keys]
x = range(3)
ax.bar([i - 0.18 for i in x], rt, width=0.36, label="RT 基线", color="#d9a05b")
ax.bar([i + 0.18 for i in x], ours, width=0.36, label="ReEmbody", color="#1f5fa8")
for i, (r, o, g) in enumerate(zip(rt, ours, gaps)):
    ax.text(i - 0.18, r + 1, f"{r:.1f}", ha="center", fontsize=9)
    ax.text(i + 0.18, o + 1, f"{o:.1f}", ha="center", fontsize=9)
    ax.text(i, max(r, o) + 6.5, f"gap {g:.1f}pp", ha="center", fontsize=9, color="#b03a2e")
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("RoboTwin 2.0 策略成功率均值 (%)")
ax.set_ylim(0, 78); ax.legend(fontsize=9); ax.set_title("同一批数字的三种统计口径", fontsize=11)

# ---- 右：真机 pooled Wilson 区间 ----
ax = axes[1]
rw = data["real_wilson"]
robots = ["Astribot S1", "Franka"]
colors = ["#1f5fa8", "#d9a05b"]
for i, robot in enumerate(robots):
    pw = rw[robot]["pooled"]
    lo, hi, p = pw["wilson95_lo"] * 100, pw["wilson95_hi"] * 100, pw["p"] * 100
    ax.plot([lo, hi], [i, i], color=colors[i], lw=3)
    ax.plot([p], [i], "o", color=colors[i], ms=8)
    ty = i - 0.38 if i == 0 else i + 0.38
    ax.text(p, ty, f"{p:.1f}%  [{lo:.1f}, {hi:.1f}]", ha="center", fontsize=9, color=colors[i])
ax.set_yticks([0, 1]); ax.set_yticklabels(robots, fontsize=10)
ax.set_xlabel("真机 3 任务合并成功率（20 摆放/任务，n=60）")
ax.set_xlim(55, 100); ax.set_ylim(1.75, -0.75)
ax.set_title("n=60 的 95% Wilson 区间大幅重叠", fontsize=11)
fig.suptitle("ReEmbody (2612.11007) 统计口径审计", fontsize=12)
fig.tight_layout()
out = HERE.parent.parent / "assets" / "reembody-q1-stat-audit.png"
fig.savefig(out, dpi=200)
print("saved", out)
