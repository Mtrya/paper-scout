"""Build the Q1 probe report figures from probe_outputs/probe_results.json.

Outputs (longest side <= 1600 px):
  fig_mc_fidelity.png   4 panels: per-operator ratio / depth / magnitude sweep / K noise
  fig_variance_trace.png  analytic vs MC variance across depth (mean & max)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
OUT = HERE / "probe_outputs"
R = json.loads((OUT / "probe_results.json").read_text())

BLUE, ORANGE, RED, GRAY = "#2563eb", "#d97706", "#dc2626", "#6b7280"

# ---------------------------------------------------------------- fig 1
fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.2), dpi=100)
(ax_a, ax_b), (ax_c, ax_d) = axes

# (a) per-operator total fidelity: official analytic / MC ground truth
ops = [("LayerNorm", R["armC_per_operator_mc"]["layer_norm"]),
       ("GELU", R["armC_per_operator_mc"]["gelu"]),
       ("注意力单元", R["armC_per_operator_mc"]["attention_unit"]),
       ("整块（深度1）", R["armD_stack_mc"]["per_depth"][0])]
xs = np.arange(len(ops))
med = [o[1]["median_ratio"] for o in ops]
p10 = [o[1]["p10_ratio"] for o in ops]
p90 = [o[1]["p90_ratio"] for o in ops]
colors = [GRAY, GRAY, RED, BLUE]
ax_a.axhline(1.0, color="k", lw=1.0, ls="--", alpha=0.6)
ax_a.bar(xs, med, color=colors, alpha=0.85, width=0.55)
ax_a.errorbar(xs, med, yerr=[np.array(med) - np.array(p10), np.array(p90) - np.array(med)],
              fmt="none", ecolor="k", elinewidth=1.2, capsize=4)
ax_a.set_yscale("log")
ax_a.set_xticks(xs, [o[0] for o in ops])
ax_a.set_ylabel("解析方差 / MC 真值（对数轴）")
ax_a.set_title("(a) 逐算子方差保真度：官方解析传播 vs 5×10³ 样本 MC", fontsize=12)
for x, m in zip(xs, med):
    ax_a.text(x, m * 1.15, f"{m:.2f}×", ha="center", fontsize=10, fontweight="bold")
ax_a.text(0.02, 0.96, "注意力单元高估且空间排序失真（Spearman≈0.30）；\n整块层级被残差稀释后接近无偏",
          transform=ax_a.transAxes, va="top", fontsize=9.5, color=GRAY)

# (b) depth profile
dep = R["armD_stack_mc"]["per_depth"]
sp = R["armD_stack_mc"]["score_spearman"]
depths = np.arange(1, len(dep) + 1)
med = [d["median_ratio"] for d in dep]
p10 = [d["p10_ratio"] for d in dep]
p90 = [d["p90_ratio"] for d in dep]
ax_b.axhline(1.0, color="k", lw=1.0, ls="--", alpha=0.6)
ax_b.fill_between(depths, p10, p90, color=BLUE, alpha=0.18, label="p10–p90")
ax_b.plot(depths, med, "o-", color=BLUE, lw=2, label="解析/MC 中位比")
ax_b.set_yscale("log")
ax_b.set_xlabel("传播深度（块）")
ax_b.set_ylabel("解析方差 / MC 真值（对数轴）", color=BLUE)
ax_b.tick_params(axis="y", labelcolor=BLUE)
ax_b2 = ax_b.twinx()
ax_b2.plot(depths, sp, "s--", color=ORANGE, lw=2, label="空间得分 Spearman")
ax_b2.set_ylim(0, 1.05)
ax_b2.set_ylabel("得分 Spearman（解析 vs MC）", color=ORANGE)
ax_b2.tick_params(axis="y", labelcolor=ORANGE)
ax_b.set_title("(b) 沿 6 个块的累计传播：方差比与空间排序保持", fontsize=12)
h1, l1 = ax_b.get_legend_handles_labels()
h2, l2 = ax_b2.get_legend_handles_labels()
ax_b.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=9)

# (c) magnitude sweep
sw = R["armE_magnitude_sweep"]
ss = [p["s"] for p in sw]
med = [p["median_ratio"] for p in sw]
sp = [p["score_spearman"] for p in sw]
ax_c.axhline(1.0, color="k", lw=1.0, ls="--", alpha=0.6)
ax_c.plot(ss, med, "o-", color=RED, lw=2)
ax_c.set_xscale("log")
ax_c.set_yscale("log")
ax_c.set_xlabel("输入扰动相对幅度 s（扰动 std / 激活 std）")
ax_c.set_ylabel("解析方差 / MC 真值（对数轴）", color=RED)
ax_c.tick_params(axis="y", labelcolor=RED)
ax_c2 = ax_c.twinx()
ax_c2.plot(ss, sp, "s--", color=BLUE, lw=2)
ax_c2.set_ylim(0, 1.05)
ax_c2.set_ylabel("得分 Spearman", color=BLUE)
ax_c2.tick_params(axis="y", labelcolor=BLUE)
ax_c.set_title("(c) 一阶 delta 法的失效边界：扰动幅度扫描（块 1，每点 1.5×10³ 样本）", fontsize=12)
ax_c.text(0.02, 0.96, "s 小 → 近精确；s 增大 → 偏差与排序损失上升", transform=ax_c.transAxes, va="top", fontsize=9.5, color=GRAY)

# (d) K=4 initialization noise
kn = R["armF_k_noise"]
ks = [p["K"] for p in kn]
meas = [p["median_rel_err_variance"] for p in kn]
jac_pair = [p["mean_pairwise_mask_jaccard"] for p in kn]
jac_true = [p["mean_mask_jaccard_vs_true"] for p in kn]
# theoretical median |S^2/sigma^2 - 1| for S^2 ~ chi2_{K-1}/(K-1) (numeric)
rng = np.random.default_rng(0)
theory = []
for p in kn:
    k = p["K"] - 1
    chi2 = rng.chisquare(k, size=200_000) / k
    theory.append(float(np.median(np.abs(chi2 - 1.0))))
ax_d.plot(ks, theory, "^--", color="black", lw=1.8, label="理论中位|S²/σ²−1|（χ² 数值）")
ax_d.plot(ks, meas, "o-", color=RED, lw=2, label="实测方差相对误差（中位）")
ax_d.set_xscale("log", base=2)
ax_d.set_yscale("log")
ax_d.set_xlabel("候选数 K")
ax_d.set_ylabel("方差估计相对误差（对数轴）", color=RED)
ax_d.tick_params(axis="y", labelcolor=RED)
ax_d2 = ax_d.twinx()
ax_d2.plot(ks, jac_pair, "s-", color=BLUE, lw=2, label="掩码两两 Jaccard")
ax_d2.plot(ks, jac_true, "d-", color="#059669", lw=2, label="掩码 vs 真值 Jaccard")
ax_d2.set_ylim(0, 1.05)
ax_d2.set_ylabel("top-ρ 掩码 Jaccard", color=BLUE)
ax_d2.tick_params(axis="y", labelcolor=BLUE)
ax_d.set_title("(d) K 候选初始化噪声与 top-ρ 掩码稳定性", fontsize=12)
h1, l1 = ax_d.get_legend_handles_labels()
h2, l2 = ax_d2.get_legend_handles_labels()
ax_d.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.5)

fig.suptitle("ProbFormer 解析不确定度传播的保真度解剖（小型 pre-LN Transformer，D=128、N=64、6 块；官方 diagonal.py 算子）",
             fontsize=13.5, fontweight="bold", y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.965))
fig.savefig(HERE / "fig_mc_fidelity.png", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- fig 2
tr = R["armD_variance_trace"]
depths = np.arange(1, len(tr["analytic_mean_per_depth"]) + 1)
fig2, ax = plt.subplots(figsize=(11.0, 7.0), dpi=100)
ax.plot(depths, tr["mc_mean_per_depth"], "o-", color=RED, lw=2.2, label="MC 真值：方差均值")
ax.plot(depths, tr["analytic_mean_per_depth"], "s--", color=BLUE, lw=2.2, label="解析传播：方差均值")
ax.plot(depths, tr["mc_max_per_depth"], "o-", color=RED, lw=1.6, alpha=0.55, label="MC 真值：方差最大值")
ax.plot(depths, tr["analytic_max_per_depth"], "s--", color=BLUE, lw=1.6, alpha=0.55, label="解析传播：方差最大值")
ax.set_yscale("log")
ax.set_xticks(depths)
ax.set_xlabel("传播深度（块）")
ax.set_ylabel("token 方差（对数轴）")
ax.set_title("解析传播 vs MC 真值：方差量级沿深度的演化（均值轨几乎不变，分支贡献缓慢累加）", fontsize=12.5)
ax.grid(alpha=0.25)
ax.legend(fontsize=10)
fig2.tight_layout()
fig2.savefig(HERE / "fig_variance_trace.png", facecolor="white")
plt.close(fig2)

print("figures written:",
      HERE / "fig_mc_fidelity.png",
      HERE / "fig_variance_trace.png", sep="\n  ")
