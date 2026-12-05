"""Self-drawn teaching diagram: how token variance propagates through one
pre-norm DiT block in ProbFormer (two tracks: deterministic mean / uncertainty).

Layout: six stage columns; each column has a blue box (deterministic mean rule)
on top and an orange box (variance rule) below, with the approximation that
enters at that stage. Footer: code-level facts and the approximation list.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

BLUE = "#2563eb"
BLUE_BG = "#eff6ff"
ORANGE = "#d97706"
ORANGE_BG = "#fffbeb"
GRAY = "#6b7280"
INK = "#111827"

fig, ax = plt.subplots(figsize=(16.4, 9.0), dpi=100)
ax.set_xlim(0, 164)
ax.set_ylim(0, 90)
ax.axis("off")

Y_BLUE = 62.0
Y_ORANGE = 34.0
BOX_H = 19.0
COLS = [
    ("输入 token",
     ["h ∈ R^(N×D)",
      "确定性特征"],
     ["u：由 b 层 K=4 个",
      "重加噪候选的样本方差",
      "初始化（Eq.9–10）"]),
    ("LayerNorm",
     ["h' = LN(h)"],
     ["u' = diag(J_LN² u)",
      "J_LN 见 Eq.22",
      "一阶 delta + 对角闭式：",
      "丢弃跨通道协方差"]),
    ("Q/K/V 线性投影",
     ["q,k,v = W h'"],
     ["u ← W⊙² u",
      "（Eq.15，精确）"]),
    ("Softmax 注意力",
     ["o = Attn(q,k,v)",
      "（多头同规则）"],
     ["logit 方差 Eq.29 →",
      "权重方差 Eq.31 →",
      "输出方差 Eq.33：",
      "u_o = a²u_v + u_a·v²",
      "q–k 协方差丢弃"]),
    ("输出投影 + 残差",
     ["h'' = h + W_o o"],
     ["u'' = u + u_o",
      "（Eq.35）独立闭式：",
      "丢弃跳连-分支协方差"]),
    ("LN + MLP + 残差",
     ["h''' = h''+FFN(LN h'')"],
     ["u ← W2⊙²(φ'²⊙(W1⊙²u))",
      "（Eq.16/17）GELU 一阶增益",
      "φ' 由代码 _gelu_gain 计算"]),
]

x = 3.0
centers = []
W = 25.0
GAP = 1.6
for title, mean_lines, var_lines in COLS:
    ax.add_patch(FancyBboxPatch((x, Y_BLUE), W, BOX_H, boxstyle="round,pad=0.5,rounding_size=1.4",
                                lw=1.6, edgecolor=BLUE, facecolor=BLUE_BG, zorder=3))
    ax.text(x + W / 2, Y_BLUE + BOX_H - 3.0, title, ha="center", va="center",
            fontsize=11.0, fontweight="bold", color=INK, zorder=4)
    for i, ln in enumerate(mean_lines):
        ax.text(x + W / 2, Y_BLUE + BOX_H - 7.6 - i * 3.6, ln, ha="center", va="center",
                fontsize=8.8, color="#1f2937", zorder=4)
    ax.add_patch(FancyBboxPatch((x, Y_ORANGE), W, BOX_H, boxstyle="round,pad=0.5,rounding_size=1.4",
                                lw=1.6, edgecolor=ORANGE, facecolor=ORANGE_BG, zorder=3))
    for i, ln in enumerate(var_lines):
        ax.text(x + W / 2, Y_ORANGE + BOX_H - 4.6 - i * 3.4, ln, ha="center", va="center",
                fontsize=8.6, color="#7c4a03", zorder=4)
    centers.append(x + W / 2)
    x += W + GAP

# flow arrows between consecutive columns (both rails)
for i in range(len(COLS) - 1):
    x0 = centers[i] + W / 2 + 0.4
    x1 = centers[i + 1] - W / 2 - 0.4
    ax.add_patch(FancyArrowPatch((x0, Y_BLUE + BOX_H / 2), (x1, Y_BLUE + BOX_H / 2),
                                 arrowstyle="-|>", mutation_scale=14, lw=2.0, color=BLUE, zorder=2))
    ax.add_patch(FancyArrowPatch((x0, Y_ORANGE + BOX_H / 2), (x1, Y_ORANGE + BOX_H / 2),
                                 arrowstyle="-|>", mutation_scale=14, lw=2.0, color=ORANGE, zorder=2))

# rail labels
ax.text(1.2, Y_BLUE + BOX_H + 1.2, "均值轨 h（蓝，原样保留）", fontsize=10.5, color=BLUE, fontweight="bold")
ax.text(1.2, Y_ORANGE - 2.6, "方差轨 u（橙，辅助状态）", fontsize=10.5, color=ORANGE, fontweight="bold")

# vertical coupling arrows (mean drives variance rule) on stages 2-5
for i in (1, 2, 3, 4):
    ax.add_patch(FancyArrowPatch((centers[i], Y_BLUE - 0.6), (centers[i], Y_ORANGE + BOX_H + 0.6),
                                 arrowstyle="-|>", mutation_scale=12, lw=1.4,
                                 color=GRAY, ls=(0, (3, 2)), zorder=2))
ax.text(centers[3], Y_ORANGE + BOX_H + 3.4, "均值处的雅可比 J 驱动方差更新", ha="center",
        fontsize=9.0, color=GRAY)

# output arrow
ax.add_patch(FancyArrowPatch((centers[-1] + W / 2 + 0.4, Y_BLUE + BOX_H / 2),
                             (centers[-1] + W / 2 + 4.6, Y_BLUE + BOX_H / 2),
                             arrowstyle="-|>", mutation_scale=14, lw=2.0, color=BLUE, zorder=2))
ax.text(centers[-1] + W / 2 + 2.6, Y_BLUE + BOX_H / 2 + 3.0, "下一块", ha="center", fontsize=9.0, color=INK)

# title
ax.text(82, 86.5, "ProbFormer：不确定性沿一个 pre-norm DiT 块的解析传播（一阶 delta method + 对角协方差闭式）",
        ha="center", va="center", fontsize=14.0, fontweight="bold", color=INK)

# footer facts
ax.text(82, 25.0, "代码级事实（ProbFormer_public）：每个块传播后，均值轨用原生前向输出重新锚定（backbones/sd3.py · propagate_block）——方差是纯旁路，绝不改动主干输出。",
        ha="center", fontsize=10.0, color=INK)
ax.text(82, 20.2, "CFG 双分支（SD3）全程携带 cond/uncond 互协方差（Eq.37–40）；残差/注意力内部用独立/对角闭式控制依赖复杂度（附录 A）。FLUX 为蒸馏引导，单分支。",
        ha="center", fontsize=10.0, color=INK)
ax.text(82, 14.6, "近似清单：① 一阶 Taylor（丢 O(δ²) 项）  ② 全程对角协方差闭式  ③ 残差独立闭式  ④ softmax 处 q–k 协方差丢弃  ⑤ K=4 候选方差初始化自身约 82% 相对标准差",
        ha="center", fontsize=10.0, color=ORANGE)
ax.text(82, 9.0, "传播本身不产生对确定性 token 的修正（Eq.13 的修正项是 masked score-distillation，方差只决定\"改哪里\"）。",
        ha="center", fontsize=10.0, color=GRAY)

fig.savefig("block_diagram_raw.png", bbox_inches="tight", facecolor="white")
print("saved block_diagram_raw.png")
