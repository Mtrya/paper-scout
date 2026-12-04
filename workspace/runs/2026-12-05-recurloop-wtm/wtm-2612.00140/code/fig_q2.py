"""Figures for the Q2 probe results (learned micro-WTM sweep).

Input : q2_learned_results.json (combined; see rebuild_json.py)
        q2l_maps_<arm>_<seed>.npz (slot->cell routing maps, seed 0 used)
Output: runs/2026-12-05-recurloop-wtm/assets/
        wtm-probe-arms.png / wtm-probe-slotmap.png / wtm-probe-profile.png
"""
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

OUT = "runs/2026-12-05-recurloop-wtm/assets/"
d = json.load(open("q2_learned_results.json"))
res = d["results"]
arms = []
for r in res:
    if r["arm"] not in arms:
        arms.append(r["arm"])
colors = {a: plt.cm.tab10(i % 10) for i, a in enumerate(arms)}

def agg(arm, key):
    vals = [r["agg"][key] for r in res if r["arm"] == arm]
    return float(np.mean(vals)), float(np.std(vals))

# ---------------- 1. arm bars ----------------
metrics = [("A_all", "区域内预测\n(采集后)"), ("B_ext", "未写入区外推\n(跨区域)"),
           ("A_ret", "区域A保持\n(B巡游后)"), ("B_after", "区域B预测\n(写入后)")]
fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.9), dpi=150, sharey=True)
n = len(arms)
for ax, (key, title) in zip(axes, metrics):
    for i, arm in enumerate(arms):
        m, s = agg(arm, key)
        ax.bar(i, m, width=0.78, yerr=s, capsize=2.5, color=colors[arm],
               label=arm if ax is axes[0] else None)
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(n))
    ax.set_xticklabels([a.replace("-", "\n") for a in arms], fontsize=6.3)
    ax.axhline(0, color="#999", lw=0.6)
    ax.tick_params(axis="y", labelsize=8)
axes[0].set_ylabel("预测余弦（留出世界）", fontsize=9.5)
axes[0].legend(fontsize=7, loc="upper left")
fig.suptitle("微型 WTM（端到端训练，6 训练世界→2 留出世界）：写路由臂对比（2 种子均值±std）",
             fontsize=12, weight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT + "wtm-probe-arms.png", bbox_inches="tight", facecolor="white")

# ---------------- 2. slot->cell maps ----------------
show = ["wtm-routing", "uniform", "hash-by-pose"]
fig, axes = plt.subplots(1, len(show), figsize=(4.4 * len(show), 4.3), dpi=150)
axes = np.atleast_1d(axes)
for ax, arm in zip(axes, show):
    f = f"q2l_maps_{arm}_0.npz"
    z = np.load(f)
    M = z["mapA"]
    g = int(np.sqrt(M.shape[1]))
    owner = M.argmax(axis=0).reshape(g, g)
    im = ax.imshow(owner, cmap="tab20", interpolation="nearest")
    ax.set_title(f"{arm}：每格路由质量最大的槽位", fontsize=9.5)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("槽位→格子 argmax 图（种子0；若涌现空间组织，相邻格子应属同一槽位）",
             fontsize=11.5, weight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.9])
fig.savefig(OUT + "wtm-probe-slotmap.png", bbox_inches="tight", facecolor="white")

# ---------------- 3. fit vs extrapolation scatter ----------------
fig, ax = plt.subplots(figsize=(6.6, 4.6), dpi=150)
for arm in arms:
    a = [r["agg"]["A_all"] for r in res if r["arm"] == arm]
    b = [r["agg"]["B_ext"] for r in res if r["arm"] == arm]
    ax.scatter(np.mean(a), np.mean(b), s=90, color=colors[arm], label=arm, zorder=3)
    ax.errorbar(np.mean(a), np.mean(b), xerr=np.std(a), yerr=np.std(b),
                color=colors[arm], capsize=3, lw=1)
ax.set_xlabel("区域内预测余弦（采集后）", fontsize=10)
ax.set_ylabel("未写入区外推余弦", fontsize=10)
ax.set_title("记忆拟合 vs 空间外推（2 种子均值±std）", fontsize=11.5, weight="bold")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT + "wtm-probe-profile.png", bbox_inches="tight", facecolor="white")
print("figures saved:", arms)
