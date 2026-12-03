"""Figure: inference-time scaling counterfactual on trained checkpoints."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = "runs/2026-12-04-bornattention-anyh/assets"

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9))
for ax, jf, title in (
    (axes[0], "scale_sensitivity_square.json", "(a) robomimic Square 权重（10 epoch）"),
    (axes[1], "scale_sensitivity_synthetic.json", "(b) 合成任务权重"),
):
    with open(os.path.join(HERE, jf)) as f:
        R = json.load(f)
    hs = [r["h"] for r in R["rows"]]
    ax.plot(hs, [r["dev_1_relative"] for r in R["rows"]], "o-", ms=4, color="#2563eb",
            label="改为 1（即 h/32 → 1）")
    ax.plot(hs, [r["dev_h8_relative"] for r in R["rows"]], "s-", ms=4, color="#f97316",
            label="改为 h/8")
    ax.set_xlabel("查询视野 h")
    ax.set_ylabel("动作偏离 / 动作尺度")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.axhline(0, color="#9ca3af", lw=0.6)
axes[0].annotate("h=32 处 1 ≡ h/32\n（偏差精确为 0）", xy=(32, 0), xytext=(20, 0.12),
                 fontsize=8, arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8))
fig.suptitle("推理期位移缩放反事实：偏离随缩放失配单调增长 —— h/32 几何被编译进学到的表示", fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(ASSETS, "anyh-scale-counterfactual.png"), dpi=160)
print("saved", os.path.join(ASSETS, "anyh-scale-counterfactual.png"))
