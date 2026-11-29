"""Plot the Muir synthetic-memory probe results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent.parent
DATA = json.loads((HERE / "muir_probe.json").read_text())
runs = DATA["runs"]
colors = {"unit": "#7a7a7a", "half": "#2a9d8f", "full": "#e76f51",
          "corr": "#264653", "ls": "#e9c46a"}
labels = {"unit": "unit gain (p=0)", "half": "half power (p=0.5)",
          "full": "full whitening (p=1)", "corr": "Cor. 3.8 filter", "ls": "static LS oracle"}


def curve(H, name):
    return ([r["mu"] for r in runs],
            [r["profiles"][str(H)][name]["mse"] * 64 for r in runs])


fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

ax = axes[0]
for name in ("unit", "half", "full", "corr", "ls"):
    x, y = curve(27, name)
    ax.plot(x, y, marker="o", markersize=3, linewidth=1.4, color=colors[name],
            label=labels[name])
ax.set_xlabel(r"erase strength $\mu$")
ax.set_ylabel("normalized retrieval MSE")
ax.set_title(r"(a) geometric horizon $H=27$")
ax.grid(alpha=0.25)
ax.legend(fontsize=7.5, frameon=False)

ax = axes[1]
for H, style in ((10, ":"), (27, "-"), (81, "--")):
    for name, color in (("unit", "#7a7a7a"), ("corr", "#264653")):
        x, y = curve(H, name)
        ax.plot(x, y, style, color=color, linewidth=1.4,
                label=f"{'unit' if name == 'unit' else 'Cor. 3.8'}, H={H}")
ax.set_xlabel(r"erase strength $\mu$")
ax.set_ylabel("normalized retrieval MSE")
ax.set_title("(b) the optimal erase strength shrinks as the horizon grows")
ax.grid(alpha=0.25)
ax.legend(fontsize=7.5, frameon=False)

fig.tight_layout()
out = RUN / "assets" / "muir-mse-vs-mu.png"
fig.savefig(out, dpi=180, bbox_inches="tight")

# Bimodal bars.
b = runs[5]["bimodal"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
groups = ["short ($\\ell=2$)", "long ($\\ell=80$)", "mixed (50/50)"]
vals = {
    "unit": [b["unit_2"]["mse"] * 64, b["unit_80"]["mse"] * 64,
             (b["unit_2"]["mse"] + b["unit_80"]["mse"]) * 32],
    "lag filter": [b["corr_2"]["mse"] * 64, b["corr_80"]["mse"] * 64,
                   (b["corr_2"]["mse"] + b["corr_80"]["mse"]) * 32],
    "per-lag LS": [b["ls_2"]["mse"] * 64, b["ls_80"]["mse"] * 64,
                   (b["ls_2"]["mse"] + b["ls_80"]["mse"]) * 32],
    "static LS": [b["ls_static"]["mse"] * 64] * 3,
}
x = np.arange(len(groups))
w = 0.2
cols = ["#7a7a7a", "#264653", "#2a9d8f", "#e9c46a"]
for i, (name, v) in enumerate(vals.items()):
    ax.bar(x + (i - 1.5) * w, v, w, label=name, color=cols[i])
ax.set_xticks(x)
ax.set_xticklabels(groups)
ax.set_ylabel("normalized retrieval MSE")
ax.set_title(r"two-lag mixture at $\mu=0.60$")
ax.legend(fontsize=8, frameon=False)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
out2 = RUN / "assets" / "muir-bimodal.png"
fig.savefig(out2, dpi=180, bbox_inches="tight")

# Row-energy law scatter.
emp = np.array(runs[5]["row_energy"]["empirical_mean"])
pred = np.array(DATA["row_energy_law"]["m_star_mu_0.6"])
ranks = lambda v: np.argsort(np.argsort(v))
spear = np.corrcoef(ranks(emp), ranks(pred))[0, 1]
pear = np.corrcoef(np.log(emp), np.log(pred))[0, 1]
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.scatter(pred, emp, s=18, color="#264653")
lim = [min(pred.min(), emp.min()) * 0.8, max(pred.max(), emp.max()) * 1.2]
ax.plot(lim, lim, "--", color="#e76f51", linewidth=1, label="y = x")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"closed form $m_j^\ast$")
ax.set_ylabel(r"measured row energy $m_j$")
ax.set_title(f"Spearman {spear:.4f}, log-Pearson {pear:.4f}")
ax.legend(fontsize=8, frameon=False)
ax.grid(alpha=0.25, which="both")
fig.tight_layout()
out3 = RUN / "assets" / "muir-row-energy.png"
fig.savefig(out3, dpi=180, bbox_inches="tight")
print(out, out2, out3)
print("spearman", spear, "log-pearson", pear)
