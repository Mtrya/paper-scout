"""Plot Q2 training-loop-depth results from train_loop_depth.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent.parent
DATA = json.loads((HERE / "train_loop_depth.json").read_text())
RUNS = DATA["runs"]
META = DATA["meta"]
TPS = META["tokens_per_step"]

NCOLOR = {1: "#4f8ef7", 2: "#dd6b20", 4: "#38a169"}


def label(r):
    return f"N={r['N']}" + ("" if r["detach"] else ", mem-grad")


def key(r):
    return (r["N"], r["detach"])


runs = sorted(RUNS, key=key)

fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))

ax = axes[0][0]
for r in runs:
    steps = [p["step"] for p in r["train_loss_curve"]]
    losses = [p["loss"] for p in r["train_loss_curve"]]
    ax.plot([s * TPS / 1e6 for s in steps], losses, lw=1.4,
            color=NCOLOR[r["N"]], ls="-" if r["detach"] else "--", label=label(r))
ax.set_xlabel("training tokens (M)")
ax.set_ylabel("training loss (mean loop CE)")
ax.set_title("training loss at equal token budget")
ax.legend(fontsize=8, loc="upper right")

ax = axes[0][1]
xs = np.arange(len(runs))
w = 0.38
final = [r["eval"]["final_loop_ce"] for r in runs]
rec = [r["eval"]["recurrent_ce"] for r in runs]
ax.bar(xs - w / 2, final, w, color="#4f8ef7", label="final-loop CE (unrolled at $N_{train}$)")
ax.bar(xs + w / 2, rec, w, color="#e53e3e", label="single-pass CE (forward_recurrent)")
for x, v in zip(xs - w / 2, final):
    ax.text(x, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)
for x, v in zip(xs + w / 2, rec):
    ax.text(x, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)
ax.set_xticks(xs)
ax.set_xticklabels([label(r) for r in runs], fontsize=8)
ax.set_ylabel("validation CE")
ax.set_title("does more training depth buy a better fixed point?")
ax.legend(fontsize=8, loc="upper right")

ax = axes[1][0]
for r in runs:
    traj = r["eval"]["unroll_trajectory"]["ce_per_loop"]
    ax.plot(range(1, len(traj) + 1), traj, marker="o", ms=4, lw=1.4,
            color=NCOLOR[r["N"]], ls="-" if r["detach"] else "--", label=label(r))
    ax.axvline(r["N"], color=NCOLOR[r["N"]], ls=":", lw=0.8)
ax.set_xlabel("unrolled loop index $r$ (eval-time)")
ax.set_ylabel("per-loop validation CE")
ax.set_title("loop-loss trajectory of deep unrolls (dotted: trained $N$)")
ax.legend(fontsize=8, loc="upper right")

ax = axes[1][1]
g_deep = [r["greedy"]["recurrent_vs_deep_agree_rate"] * 100 for r in runs]
g_nat = [r["greedy"]["recurrent_vs_native_agree_rate"] * 100 for r in runs]
ax.bar(xs - w / 2, g_deep, w, color="#38a169",
       label="recurrent vs deep unroll (theorem, fp16-trained)")
ax.bar(xs + w / 2, g_nat, w, color="#805ad5",
       label="recurrent vs native $N_{train}$ unroll")
for x, v in zip(xs - w / 2, g_deep):
    ax.text(x, min(v + 0.5, 101.5), f"{v:.1f}", ha="center", fontsize=7.5)
for x, v in zip(xs + w / 2, g_nat):
    ax.text(x, v + 0.5, f"{v:.1f}", ha="center", fontsize=7.5)
ax.set_xticks(xs)
ax.set_xticklabels([label(r) for r in runs], fontsize=8)
ax.set_ylabel("greedy token agreement (%)")
ax.set_ylim(0, 115)
ax.set_title("greedy generation agreement")
ax.legend(fontsize=8, loc="upper right")

fig.suptitle(
    f"U-MoLT loop-depth training — {META['corpus']}, {META['gpu']}, "
    f"budget {META['token_budget'] / 1e6:.0f}M tokens/run, seq {META['seq_len']}, "
    f"batch {META['batch_size']}", y=0.99)
fig.tight_layout()
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=str, default=str(RUN / "assets" / "molt-loop-depth.png"))
out = Path(ap.parse_args().out)
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=170, bbox_inches="tight")
print(out)
