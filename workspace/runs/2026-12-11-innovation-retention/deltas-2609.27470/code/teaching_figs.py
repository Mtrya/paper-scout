import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
import numpy as np

for f in fm.fontManager.ttflist:
    if "CJK" in f.name:
        plt.rcParams["font.family"] = "Noto Sans CJK HK"
        break
plt.rcParams["axes.unicode_minus"] = False

out = Path(__file__).resolve().parents[1] / "runs" / "2026-12-11-innovation-retention" / "assets"

# ---------- Figure T1: two channels of ΔS and the cancellation ----------
fig, ax = plt.subplots(figsize=(10.6, 6.0))
ax.set_xlim(0, 10.6)
ax.set_ylim(1.2, 6.6)
ax.axis("off")

# state box
ax.add_patch(plt.Rectangle((0.35, 2.45), 2.1, 1.75, fill=False, lw=1.8, ec="#333333"))
ax.text(1.4, 3.55, "线性注意力状态\n$S_{t-1}$（定长）", ha="center", va="center",
        fontsize=13, linespacing=1.45)
ax.text(1.4, 2.1, "48 MiB，全模型", ha="center", va="center", fontsize=10, color="#666666")

# decay channel: labels above the arrow, arrow lands on the ΔS box left edge
ax.annotate("", xy=(5.0, 4.0), xytext=(2.5, 3.85),
            arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#d62728"))
ax.text(3.75, 5.3, "收缩旧记忆（内容无关）", fontsize=10, color="#d62728", ha="center", va="center")
ax.text(3.75, 4.95, "衰减通道", fontsize=12.5, color="#d62728", ha="center", va="center")
ax.text(3.75, 4.5, r"$(\alpha_t-1)\,S_{t-1}$", fontsize=13, color="#d62728",
        ha="center", va="bottom")

# write channel
ax.annotate("", xy=(5.0, 2.8), xytext=(2.5, 2.95),
            arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#1f77b4"))
ax.text(3.75, 2.5, "写入通道", fontsize=12.5, color="#1f77b4", ha="center", va="top")
ax.text(3.75, 2.12, r"$\beta_t\, e_t\, k_t^{\top}$", fontsize=13, color="#1f77b4",
        ha="center", va="top")
ax.text(3.75, 1.55, r"$e_t = v_t - \alpha_t S_{t-1}k_t$＝新息（检索不出的部分）", fontsize=10,
        color="#1f77b4", ha="center", va="center")

# sum box
ax.add_patch(plt.Rectangle((5.0, 2.3), 2.1, 2.0, fill=False, lw=1.8, ec="#333333"))
ax.text(6.05, 3.9, r"$\Delta S_t$", fontsize=15, ha="center", va="center")
ax.text(6.05, 3.25, r"$=\Gamma_t + W_t$", ha="center", va="center", fontsize=12.5)
ax.text(6.05, 2.75, "矢量相加", ha="center", va="center", fontsize=10, color="#555555")

# cancellation annotation, tied to the ΔS box by a thin leader
ax.text(6.5, 5.15, "实测两通道余弦 −0.38\n（稳态下写回补上衰减，范数部分抵消）", fontsize=10,
        ha="center", va="center", linespacing=1.5,
        bbox=dict(boxstyle="round,pad=0.42", fc="#fff3f3", ec="#d62728", lw=1.0))
ax.annotate("", xy=(6.5, 4.3), xytext=(6.5, 4.79),
            arrowprops=dict(arrowstyle="-", lw=1.0, color="#d62728",
                            shrinkA=0, shrinkB=0))

# division arrow to score
ax.annotate("", xy=(8.45, 3.3), xytext=(7.25, 3.3),
            arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#333333"))
ax.text(7.85, 3.65, r"$\div\ \|S_{\rm before}\|_F$", fontsize=12, ha="center", va="center")
ax.text(7.85, 2.9, "占用度归一化", fontsize=10, color="#666666", ha="center", va="center")

ax.add_patch(plt.Rectangle((8.6, 2.3), 1.75, 2.0, fill=False, lw=1.8, ec="#2ca02c"))
ax.text(9.475, 3.3, "chunk 保留分", ha="center", va="center", fontsize=10.5)

ax.text(5.3, 6.15, "拨动门控、内容固定：decay-only 分数变 2.51×，完整分数变 1.00×（5 种子）",
        fontsize=11.5, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.4", fc="#eef7ee", ec="#2ca02c", lw=1.2))

fig.savefig(out / "t1-decomposition.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- Figure T2: quadrant plane and what each scalar confuses ----------
fig, ax = plt.subplots(figsize=(8.8, 6.6))
ax.set_xlim(-3.4, 3.4)
ax.set_ylim(-3.4, 3.4)
ax.axhline(0, color="#8a8a8a", lw=1.0, zorder=3)
ax.axvline(0, color="#8a8a8a", lw=1.0, zorder=3)
ax.set_xlabel(r"$\log\,\|e\|$   （新息大小）", fontsize=13)
ax.set_ylabel(r"$\log\, k^{\mathsf{T}}\!P k$   （该方向的预测方差）", fontsize=13)

# regions
ax.add_patch(plt.Rectangle((-3.2, -3.2), 3.1, 3.1, fc="#eef2ee", ec="none"))
ax.add_patch(plt.Rectangle((0.1, 0.1), 3.1, 3.1, fc="#e8f0fb", ec="none"))
ax.add_patch(plt.Rectangle((0.1, -3.2), 3.1, 3.1, fc="#fbeeee", ec="none"))
ax.text(-1.65, -1.6, "冗余\n（已记住，别再留）", ha="center", va="center", fontsize=12.5,
        color="#2f5d3a", linespacing=1.6)
ax.text(1.65, 1.7, "真新\n（值得留原件）", ha="center", va="center", fontsize=12.5,
        color="#1c4b8a", linespacing=1.6)
ax.text(1.65, -1.65, "饱和/串扰\n（该扩容，不是多留）", ha="center", va="center", fontsize=12.5,
        color="#a04040", linespacing=1.6)
ax.text(-2.0, 2.3, "不可达\n（高方差却低新息）", ha="center", va="center", fontsize=11,
        color="#9a9a9a", linespacing=1.6)

# arrows: what each scalar confuses
ax.annotate("", xy=(1.7, -0.9), xytext=(1.7, 0.9),
            arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#1f77b4"), zorder=4)
ax.text(1.95, 0.42, "绝对新息与漂移：\n真新与饱和混同", fontsize=10.5, color="#1f77b4",
        ha="left", va="center", linespacing=1.6)

ax.annotate("", xy=(-0.9, 1.7), xytext=(0.9, 1.7),
            arrowprops=dict(arrowstyle="-|>", lw=2.2, color="#d62728"), zorder=4)
ax.text(-1.75, 1.2, "NIS：真新被判「不意外」\n（先验方差大，除数大）", fontsize=10.5,
        color="#d62728", ha="center", va="top", linespacing=1.6)

ax.text(-3.2, 3.28, "只有二元组 $(\\|e\\|,\\ k^{\\mathsf{T}}Pk)$ 把三类分开\n2D 最近质心 97.5%",
        fontsize=10.5, ha="left", va="top", linespacing=1.5,
        bbox=dict(boxstyle="round,pad=0.5", fc="#eef7ee", ec="#2ca02c", lw=1.2), zorder=5)

fig.tight_layout()
fig.savefig(out / "t2-quadrant-teaching.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("done", list(p.name for p in out.glob("t*.png")))