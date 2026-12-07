"""Report figures from the probe JSONs. Run on Colab (matplotlib) after run_all.py.

Outputs to /content/figs/:
  nedo_q1c_residual_curves.png   iteration-budget sweep x DAT on/off
  nedo_q1ab_counterfactual.png   gradient-injection & scale-freeze counterfactuals
  nedo_q2_dat_mechanism.png      scale trajectory, DAT clip load, predicted-vs-actual history
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/content/out")
FIG = Path("/content/figs")
FIG.mkdir(parents=True, exist_ok=True)


def load(name):
    return json.loads((OUT / f"{name}.json").read_text())


def curve(name, key="ratio"):
    data = load(name)
    xs = [r["step"] for r in data["per_step"]]
    ys = [r[key] for r in data["per_step"]]
    return xs, ys, data["summary"]


def style(ax):
    ax.set_yscale("log")
    ax.set_xlabel("time step")
    ax.set_ylabel(r"relative residual  $\|\nabla G\| / \|\nabla G_0\|$")
    ax.grid(True, which="both", alpha=0.25)
    ax.set_xlim(0, 160)


def save(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", path, flush=True)


# ---- Fig 1: iteration budget x DAT ------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for arm, label in [("k05", "K=5"), ("k10", "K=10"), ("native", "K=15"),
                   ("k20", "K=20"), ("k30", "K=30"),
                   ("datoff15", "K=15, DAT off"), ("datoff30", "K=30, DAT off")]:
    xs, ys, _ = curve(arm)
    ls = "--" if "datoff" in arm else "-"
    ax.plot(xs, ys, ls, label=label, lw=1.6)
style(ax)
ax.set_title("NeDO on cloth_sphere (5 layers on rotating sphere, official weights):\n"
             "per-step residual for different iteration budgets, with/without DAT")
ax.legend(fontsize=8, ncol=2)
save(fig, "nedo_q1c_residual_curves.png")

# ---- Fig 2: counterfactual arms ---------------------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for arm, label in [("native", "native"), ("grad_zero", "zero gradient in"),
                   ("grad_const", "constant gradient in (same RMS)"),
                   ("grad_shuffle", "vertex-shuffled gradient in"),
                   ("scale_frozen_init", "scale frozen at init 1e-4"),
                   ("scale_fixed_1", "scale frozen at 1.0")]:
    xs, ys, summary = curve(arm)
    lw = 2.4 if arm == "native" else 1.6
    ax.plot(xs, ys, label=label, lw=lw)
style(ax)
ax.set_title("Counterfactual probes on the trained solver (K=15, DAT on):\n"
             "what the network actually needs in its input")
ax.legend(fontsize=8)
save(fig, "nedo_q1ab_counterfactual.png")

# ---- Fig 3: DAT mechanism ----------------------------------------------------
native = load("native")
predicted = load("hist_predicted")

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
fig.subplots_adjust(wspace=0.34)
ax = axes[0]
iters = native["per_iter"][:90]
ax.plot(range(len(iters)), [r["s"] for r in iters], lw=1.4)
ax.set_yscale("log")
ax.set_xlabel("solver iteration (first 6 time steps)")
ax.set_ylabel(r"global scale $s^{(k)}$ (mean of 3 comps)")
ax.set_title("learned scale adapts every iteration")
ax.grid(True, alpha=0.25)

ax = axes[1]
per_step_clip = {}
for r in native["per_iter"]:
    if r.get("clip_n", -1) >= 0:
        per_step_clip.setdefault(r["step"], 0)
        per_step_clip[r["step"]] += r["clip_n"]
steps = sorted(per_step_clip)
ax.plot(steps, [per_step_clip[s] for s in steps], lw=1.2)
ax.set_xlabel("time step")
ax.set_ylabel("DAT-truncated vertex-moves (count/step)")
ax.set_title("DAT clips hard during the impact phase")
ax.grid(True, alpha=0.25)

ax = axes[2]
for data, label, lw in [(native, "history = actual (truncated) displacement [repo default]", 2.2),
                        (predicted, "history = predicted (untruncated) displacement", 1.6)]:
    xs = [r["step"] for r in data["per_step"]]
    ys = [r["ratio"] for r in data["per_step"]]
    ax.plot(xs, ys, label=label, lw=lw)
style(ax)
ax.set_xlabel("time step")
ax.set_title("history: actual vs predicted displacement")
ax.legend(fontsize=8)
save(fig, "nedo_q2_dat_mechanism.png")

# ---- console summary ---------------------------------------------------------
def fmt(v, spec=".4g"):
    return format(v, spec) if isinstance(v, (int, float)) else "n/a"

for arm in ["native", "grad_zero", "grad_const", "grad_shuffle", "scale_frozen_init",
            "scale_fixed_1", "k05", "k10", "k20", "k30", "datoff15", "datoff30", "hist_predicted"]:
    s = load(arm)["summary"]
    print(f"{arm:18s} mean_ratio_late={fmt(s['mean_ratio_late'])} final_ratio={fmt(s['final_ratio'])} "
          f"diverged={s['diverged']} secs={s['seconds']} diag={fmt(s['diag_max_feed_true_rms_rel_diff'], '.2g')}",
          flush=True)
print("PLOTS DONE", flush=True)
