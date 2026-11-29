"""Plot Q3 post-training equivalence boundary from verify_trained.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parent.parent
DATA = json.loads((HERE / "verify_trained.json").read_text())
MODELS = DATA["models"]

MCOLOR = {"ckpt_N2_detachTrue": "#dd6b20", "ckpt_N4_detachTrue": "#38a169",
          "ckpt_N2_detachFalse": "#805ad5", "ckpt_N4_detachFalse": "#4f8ef7"}


def mlabel(name):
    blob = MODELS[name]
    return f"trained $N={blob['N_train']}$" + ("" if blob["detach_loop_memory"] else ", mem-grad")


fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

ax = axes[0]
for name, cfgs in MODELS.items():
    for dtype, ls in (("float64", "-"), ("float32", "--")):
        pts = [c for c in cfgs["configs"] if c["dtype"] == dtype]
        ax.semilogy([c["T"] for c in pts],
                    np.maximum([c["max_err_at_N_eq_T_plus_1"] for c in pts], 1e-17),
                    marker="o", ms=5, lw=1.4, ls=ls,
                    color=MCOLOR.get(name, None), label=f"{mlabel(name)} ({dtype})")
ax.set_xlabel("sequence length $T$")
ax.set_ylabel(r"$\max_t\,|\mathrm{logit}_{T+1}-\mathrm{logit}_{\mathrm{recurrent}}|$")
ax.set_title("unroll($N{=}T{+}1$) vs single pass on trained weights")
ax.set_ylim(1e-17, 1)
ax.legend(fontsize=7.5)

ax = axes[1]
cfgs = list(MODELS.values())[0]["configs"]
ref = None
for c in cfgs:
    if c["dtype"] == "float64":
        ref = c
        break
T = ref["T"]
sus = np.array(ref["sustained_match_loop"], dtype=float)
ax.plot(range(T), np.where(sus < 0, np.nan, sus), marker="o", ms=4, lw=0,
        color="#38a169", label="sustained match (float64)")
ax.plot(range(T), np.arange(1, T + 1), ls="--", lw=1, color="gray", label="$N=t+1$")
ax.set_xlabel("token position $t$")
ax.set_ylabel("sustained-match loop $N$")
ax.set_title(f"staircase survives training ({list(MODELS)[0]}, $T={T}$)")
ax.legend(fontsize=8)

ax = axes[2]
widths = [12, 64, 128]
x = np.arange(len(widths))
w = 0.35
name = list(MODELS)[0]
cfgs = MODELS[name]["configs"]
rec_ms = [next(c["recurrent_ms"] for c in cfgs if c["T"] == t and c["dtype"] == "float64")
          for t in widths]
un_ms = [next(c["unrolled_T_plus_1_ms"] for c in cfgs if c["T"] == t and c["dtype"] == "float64")
         for t in widths]
ax.bar(x - w / 2, rec_ms, w, color="#4f8ef7", label="single pass (recurrent)")
ax.bar(x + w / 2, un_ms, w, color="#e53e3e", label=f"deep unroll ($N=T+1$)")
for xi, v in zip(x - w / 2, rec_ms):
    ax.text(xi, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
for xi, v in zip(x + w / 2, un_ms):
    ax.text(xi, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(widths)
ax.set_xlabel("sequence length $T$")
ax.set_ylabel("wall clock (ms)")
ax.set_title("latency: one pass vs full unroll")
ax.legend(fontsize=8)

fig.suptitle("Post-training equivalence boundary (checkpoints in code/, not in the run packet)", y=1.02)
fig.tight_layout()
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=str,
                default=str(RUN / "assets" / "molt-trained-equivalence.png"))
out = Path(ap.parse_args().out)
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=170, bbox_inches="tight")
print(out)
