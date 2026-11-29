"""Plot the static-gain exponent scan: MSE-optimal p vs horizon, and what the
best static gain is worth relative to the unweighted readout."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "assets" / "muir-p-vs-h.png"

results = json.loads((HERE / "p_vs_h.json").read_text())["results"]
cols = {"geometric": "#264653", "bimodal": "#e76f51", "power": "#2a9d8f"}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
for family, col in cols.items():
    rs = [r for r in results if r["family"] == family]
    ax.plot([r["H_realized"] for r in rs], [r["p_star"] for r in rs],
            marker="o", markersize=4, color=col,
            label=f"{family} (MSE-optimal $p^\\ast$)")
    ax.plot([r["H_realized"] for r in rs], [r["p_fit_stat_filter"] for r in rs],
            marker="x", markersize=4, linestyle="--", color=col, alpha=0.65,
            label=f"{family} (Cor. 3.8 static gain)")
ax.axhline(0, color="#999999", linewidth=0.8)
ax.set_xscale("log")
ax.set_xlabel("horizon H (realized mean lag)")
ax.set_ylabel("exponent in gain proportional to rho^(-p)")
ax.set_title("(a) the MSE-optimal exponent, three lag families")
ax.grid(alpha=0.25)
ax.legend(fontsize=7, frameon=False, loc="lower left")

ax = axes[1]
for family, col in cols.items():
    rs = [r for r in results if r["family"] == family]
    ax.plot([r["H_realized"] for r in rs], [100 * r["advantage"] for r in rs],
            marker="o", markersize=4, color=col, label=family)
ax.axhline(2, color="#7a7a7a", linestyle="--", linewidth=1, label="2% line")
ax.set_xscale("log")
ax.set_xlabel("horizon H (realized mean lag)")
ax.set_ylabel("best static gain advantage over unit (%)")
ax.set_title("(b) what the static gain is worth")
ax.grid(alpha=0.25)
ax.legend(fontsize=8, frameon=False)

fig.tight_layout()
fig.savefig(OUT, dpi=180, bbox_inches="tight")
print("wrote", OUT)
