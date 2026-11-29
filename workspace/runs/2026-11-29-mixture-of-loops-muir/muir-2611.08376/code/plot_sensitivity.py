"""Plot the gate-sensitivity probe: measured ratio vs closed form, and the
three sweeps that either move it or leave it flat."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "assets" / "muir-sensitivity-ratio.png"

d = json.loads((HERE / "sensitivity_ratio.json").read_text())
rs = d["results"]

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

ax = axes[0]
for r in rs:
    perm = r["s"] == 1.0 and r["assign"] != "uniform"
    col = "#c1121f" if perm else "#264653"
    mk = {"uniform": "o", "ascending": "^", "descending": "s"}[r["assign"]]
    ax.scatter(r["ratio_pred"], r["ratio_iso"], s=78 if perm else 44,
               marker=mk, color=col, zorder=3,
               edgecolor="white", linewidth=0.8)
lims = [1.2, 20]
ax.plot(lims, lims, "--", color="#8a8a8a", linewidth=1)
ax.fill_between(lims, [x * 0.85 for x in lims], [x * 1.15 for x in lims],
                color="#8a8a8a", alpha=0.12, linewidth=0)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(*lims); ax.set_ylim(*lims)
ticks = [1.5, 2, 3, 4, 6, 10, 16]
ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks])
ax.minorticks_off()
ax.set_xlabel("closed form: 1 / sum_j c_j^2 lambda_j tau_eff")
ax.set_ylabel("measured  E[||v||^2] / E[sum_j k_j^2 ||Shat_j||^2]")
ax.set_title("(a) the same key spectrum, two retention assignments", fontsize=10)
ax.annotate("energy on slow rows\n(measured 2.60, formula 16.8)",
            xy=(16.8, 2.598), xytext=(4.6, 2.05), fontsize=8, color="#c1121f",
            arrowprops=dict(arrowstyle="->", color="#c1121f", lw=0.9))
ax.annotate("energy on fast rows\n(measured 2.61, formula 1.40)",
            xy=(1.404, 2.614), xytext=(1.25, 3.9), fontsize=8, color="#c1121f",
            arrowprops=dict(arrowstyle="->", color="#c1121f", lw=0.9))
ax.grid(alpha=0.25, which="both")

ax = axes[1]
base = dict(s=0.25, p_silu=1.6, zero_frac=0.0)


def sel(pred):
    xs = [r for r in rs if pred(r)]
    return sorted(xs, key=lambda r: (r["s"], r["p_silu"], r["zero_frac"]))


groups = [
    ("key spectrum s", "#e76f51",
     sel(lambda r: r["assign"] == "descending" and r["p_silu"] == 1.6 and r["zero_frac"] == 0),
     lambda r: f"s={r['s']:g}"),
    ("SiLU tail sharpness p", "#2a9d8f",
     sel(lambda r: r["assign"] == "descending" and abs(r["s"] - 0.25) < 1e-9 and r["zero_frac"] == 0),
     lambda r: f"p={r['p_silu']:g}"),
    ("zeroed coordinates", "#e9c46a",
     sel(lambda r: r["assign"] == "descending" and abs(r["s"] - 0.25) < 1e-9 and abs(r["p_silu"] - 1.6) < 1e-9),
     lambda r: f"z={r['zero_frac']:g}"),
]
xs_all, labels, xpos = [], [], 0.0
for label, col, xs, labelf in groups:
    if label.startswith("zeroed"):
        xs = [r for r in xs if r["zero_frac"] > 0]
    x = np.arange(len(xs)) + xpos
    ax.plot(x, [r["ratio_iso"] for r in xs], "o-", color=col, label=label, markersize=6)
    for xi, r in zip(x, xs):
        ax.annotate(f"{r['ratio_iso']:.2f}", (xi, r["ratio_iso"]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=7, color=col)
        xs_all.append(xi); labels.append(labelf(r))
    xpos = x[-1] + 1.5
ax.axhline(3.31, color="#264653", linestyle=":", linewidth=1)
ax.set_ylabel("measured write/erase sensitivity ratio")
ax.set_xticks(xs_all)
ax.set_xticklabels(labels, fontsize=7.5, rotation=45, ha="right")
ax.set_ylim(2.4, 3.75)
ax.set_title("(b) what moves the ratio and what does not", fontsize=10)
ax.legend(fontsize=7.5, frameon=False, loc="lower left")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(OUT, dpi=180, bbox_inches="tight")
print("wrote", OUT)
