"""Plot the U-MoLT stabilization staircase from molt_recurrence.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent.parent
DATA = json.loads((HERE / "molt_recurrence.json").read_text())

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, name, title in zip(
    axes,
    ("all_layer", "sparse_0_2"),
    ("all-layer Loop KV", "sparse Loop KV [0, 2]"),
):
    E = np.array(DATA[name]["error_matrix"])[1:]  # drop N=0
    show = np.log10(np.maximum(E, 1e-16))
    im = ax.imshow(show, aspect="auto", origin="lower", cmap="magma",
                   vmin=-16, vmax=0)
    ax.set_xlabel("token position $t$")
    ax.set_ylabel("unrolled loop count $N$")
    ax.set_title(title)
    ax.set_xticks(range(0, E.shape[1], 2))
    ax.set_yticks(range(0, E.shape[0], 2))
    ax.set_yticklabels([str(n + 1) for n in range(0, E.shape[0], 2)])
    # y tick positions are 0-based over N=1..T+2
    ax.plot(np.arange(E.shape[1]), np.arange(E.shape[1]), color="#4fd1c5",
            linewidth=1.2, linestyle="--", label="$N=t+1$")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.0, labelcolor="white")
fig.colorbar(im, ax=axes, shrink=0.85, label=r"$\log_{10}\max|\Delta \mathrm{logit}|$")
fig.suptitle("U-MoLT: position $t$ locks to the recurrent fixed point at $N=t+1$", y=0.98)
fig.tight_layout()
out = RUN / "assets" / "molt-staircase.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=180, bbox_inches="tight")
print(out)
