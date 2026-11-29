"""Plot the Q1 constraint-ablation results from ablate_constraints.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent.parent
DATA = json.loads((HERE / "ablate_constraints.json").read_text())
V = DATA["variants"]
T = DATA["meta"]["sequence_length"]

COLORS = {"baseline": "#4f8ef7", "no_depth_bank": "#38a169",
          "residual_feedback": "#e53e3e", "inclusive_mask": "#dd6b20"}
LABELS = {"baseline": "baseline (official U-MoLT)",
          "no_depth_bank": r"no depth bank ($\mathrm{mola\_layers}{=}[\,]$)",
          "residual_feedback": "residual feedback (no embedding restart)",
          "inclusive_mask": r"inclusive mask (unrolled reads $j\leq t$)"}
ORDER = ("baseline", "no_depth_bank", "residual_feedback", "inclusive_mask")

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

ax = axes[0]
for name in ORDER:
    E = np.array(V[name]["error_matrix"])[1:]
    maxerr = E.max(axis=1)
    ax.semilogy(range(1, len(maxerr) + 1), np.maximum(maxerr, 1e-16),
                marker="o", ms=3.5, lw=1.4, color=COLORS[name], label=LABELS[name])
ax.axvline(T + 1, color="gray", ls=":", lw=1)
ax.set_xlabel("unrolled loop count $N$")
ax.set_ylabel(r"$\max_t\,|\mathrm{logit}_N-\mathrm{logit}_{\mathrm{recurrent}}|$")
ax.set_title(f"error vs $N$ (float64, $T={T}$)")
ax.set_ylim(3e-17, 3)
ax.legend(fontsize=7.5, loc="center left", framealpha=0.9)

ax = axes[1]
off = {"baseline": -0.18, "no_depth_bank": 0.18,
       "residual_feedback": -0.18, "inclusive_mask": 0.18}
for name in ORDER:
    sus = np.array(V[name]["sustained_match_loop"], dtype=float)
    xs = np.arange(T) + off[name]
    hit = sus >= 0
    if hit.any():
        ax.plot(xs[hit], sus[hit], marker="o", ms=5, lw=0,
                markerfacecolor="white" if name == "baseline" else COLORS[name],
                markeredgecolor=COLORS[name], color=COLORS[name], label=LABELS[name])
    if (~hit).any():
        ax.plot(xs[~hit], np.full((~hit).sum(), -1.0), marker="x", ms=6, lw=0,
                color=COLORS[name])
ax.plot(range(T), np.arange(1, T + 1), color="gray", ls="--", lw=1, label="$N=t+1$")
ax.set_xlabel("token position $t$")
ax.set_ylabel("sustained-match loop $N$")
ax.set_yticks([-1, 0, 2, 4, 6, 8, 10, 12])
ax.set_yticklabels(["never", "0", "2", "4", "6", "8", "10", "12"])
ax.set_title("from which $N$ on does the unroll equal the recurrence")
ax.set_ylim(-1.8, T + 1.5)
ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)

for ax, name in zip(axes[2:], ("residual_feedback", "inclusive_mask")):
    E = np.array(V[name]["error_matrix"])[1:]
    im = ax.imshow(np.log10(np.maximum(E, 1e-16)), aspect="auto", origin="lower",
                   cmap="magma", vmin=-16, vmax=0)
    ax.plot(np.arange(E.shape[1]), np.arange(E.shape[1]), color="#4fd1c5",
            lw=1.2, ls="--")
    ax.set_xlabel("token position $t$")
    ax.set_ylabel("unrolled loop count $N$")
    ax.set_title(LABELS[name].split(" (")[0])
    fig.colorbar(im, ax=ax, shrink=0.85)

fig.suptitle("Which walls carry the theorem: restart/mask removal breaks it; "
             "depth-bank removal only empties position 0", y=1.02)
fig.tight_layout()
out = RUN / "assets" / "molt-constraints.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=180, bbox_inches="tight")
print(out)
