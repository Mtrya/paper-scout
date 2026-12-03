"""Figures for the Q2 dial-envelope probe. Reads dial_envelope_results.json (same dir),
writes anyh-dial-envelope.png and anyh-dial-tracking.png into the run assets dir."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "assets")
os.makedirs(ASSETS, exist_ok=True)

with open(os.path.join(HERE, "dial_envelope_results.json")) as f:
    R = json.load(f)

MENU = [2, 4, 8, 16, 32]
COLORS = {2: "#9ca3af", 4: "#6b7280", 8: "#2563eb", 16: "#7c3aed", 32: "#dc2626"}

# ------------------------------------------------------------------ envelope figure
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
ax = axes[0]
for h in MENU:
    ax.plot([r["L"] for r in R["A_constant_L"]], [r[f"fixed{h}"] for r in R["A_constant_L"]],
            "o-", ms=3.5, lw=1.2, color=COLORS[h], label=f"固定 h={h}")
ax.plot([r["L"] for r in R["A_constant_L"]], [r["dial"] for r in R["A_constant_L"]],
        "o-", ms=4.5, lw=2.4, color="black", label="拨盘 $\\lceil 2L+2\\rceil$")
ax.axvline(16, color="crimson", ls="--", lw=1, alpha=0.7)
ax.text(16.2, 0.45, "L=16 起\n裕量被 32 截断", fontsize=8, color="crimson")
ax.set_xlabel("常值推理延迟 L（控制步）")
ax.set_ylabel("停摆率")
ax.set_title("(a) 常值延迟下的停摆边界", fontsize=10)
ax.legend(fontsize=7, loc="upper left")
ax.set_ylim(-0.03, 1.05)

ax = axes[1]
for Lbar, mk in ((4, "o"), (8, "s")):
    rows = [r for r in R["B_jitter"] if r["Lbar"] == Lbar]
    ax.plot([r["sigma"] for r in rows], [r["fixed_floor"] for r in rows], mk + "-",
            ms=4, lw=1.2, color="#dc2626", label=f"固定 h=2L̄+2 (L̄={Lbar})")
    ax.plot([r["sigma"] for r in rows], [r["dial"] for r in rows], mk + "-",
            ms=4, lw=2.2, color="black", label=f"拨盘 (L̄={Lbar})")
ax.set_xlabel("延迟抖动 σ（零均值高斯，步）")
ax.set_ylabel("停摆率")
ax.set_title("(b) 拨盘对延迟抖动的吸收", fontsize=10)
ax.legend(fontsize=7)

ax = axes[2]
rows = [r for r in R["C_lag_bias"] if r["profile"] == "square"]
labels, vals = [], []
for r in rows:
    if r["controller"] == "dial_lag_bias":
        if r["lag"] == 0 and r["bias"] == 0:
            labels.append("拨盘\n(零滞后零偏置)")
            vals.append(r["stall_rate"])
        elif r["lag"] == 1 and r["bias"] == 0:
            labels.append("拨盘\n(滞后1步)")
            vals.append(r["stall_rate"])
        elif r["lag"] == 0 and r["bias"] == 4:
            labels.append("拨盘\n(+4 步偏置)")
            vals.append(r["stall_rate"])
    elif r["controller"] == "dial_max10":
        labels.append("拨盘\n(max滤波 W=10)")
        vals.append(r["stall_rate"])
bars = ax.bar(range(len(vals)), vals, color=["#dc2626", "#f97316", "#64748b", "#16a34a"])
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("停摆率")
ax.set_title("(c) 方波延迟 (0↔8) 下的拨盘变体", fontsize=10)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "anyh-dial-envelope.png"), dpi=160)
plt.close(fig)

# ------------------------------------------------------------------ tracking figure
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
ax = axes[0]
cmap = plt.get_cmap("viridis")
Ls = sorted({r["L"] for r in R["D_tracking"]})
for i, L in enumerate(Ls):
    rows = {r["controller"]: r for r in R["D_tracking"] if r["L"] == L}
    ys = [rows[f"fixed{h}"]["rmse"] for h in MENU]
    ax.plot(MENU, ys, "o-", ms=4, lw=1.2, color=cmap(i / max(1, len(Ls) - 1)),
            label=f"L={L}")
    d = rows["dial"]
    ax.plot([d["mean_h"]], [d["rmse"]], "*", ms=13, color=cmap(i / max(1, len(Ls) - 1)),
            markeredgecolor="black", markeredgewidth=0.5)
ax.plot([], [], "*", ms=10, color="gray", label="拨盘(指令 h)")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(MENU)
ax.set_xticklabels([str(h) for h in MENU])
ax.set_xlabel("执行视野 h")
ax.set_ylabel("跟踪 RMSE（越低越好）")
ax.set_title("(a) 固定视野的 U 形权衡与拨盘位置", fontsize=10)
ax.legend(fontsize=7, ncol=2)

ax = axes[1]
for h in MENU:
    rows = [r for r in R["D_tracking"] if r["controller"] == f"fixed{h}"]
    ax.plot([r["L"] for r in rows], [r["rmse"] for r in rows], "o-", ms=4, lw=1.2,
            color=COLORS[h], label=f"固定 h={h}")
rows = [r for r in R["D_tracking"] if r["controller"] == "dial"]
ax.plot([r["L"] for r in rows], [r["rmse"] for r in rows], "o-", ms=5, lw=2.4,
        color="black", label="拨盘")
ax.set_yscale("log")
ax.set_xlabel("常值推理延迟 L（控制步）")
ax.set_ylabel("跟踪 RMSE")
ax.set_title("(b) 随延迟变化的跟踪误差", fontsize=10)
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "anyh-dial-tracking.png"), dpi=160)
plt.close(fig)
print("figures written to", ASSETS)
