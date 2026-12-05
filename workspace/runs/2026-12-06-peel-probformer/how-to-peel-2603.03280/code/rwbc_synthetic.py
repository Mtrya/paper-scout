# Q3 synthetic demo: what reward-weighted BC (the paper's residual finetuning)
# actually does — re-weighted imitation INSIDE the demo support, not extrapolation.
#
# Uses the REAL reward tables from the released repo
#   code/peel/how-to-peel/residual_policy/residual_policy/utils/reward_utils.py
# and reimplements the weighting of res_policy.py::make_weights_from_reward
# (z-score reward -> exp(beta*r) -> clamp MAX_WEIGHT=20 -> normalize by mean).
#
# Deterministic (seed=0). Outputs: 2 figures + JSON summary.

import json
import math
import sys
import importlib.util
from pathlib import Path

import numpy as np

OUT_JSON = sys.argv[1] if len(sys.argv) > 1 else "rwbc_summary.json"
OUT_FIGS = sys.argv[2] if len(sys.argv) > 2 else "."
REPO_REWARD = sys.argv[3] if len(sys.argv) > 3 else "code/peel/how-to-peel/residual_policy/residual_policy/utils/reward_utils.py"

rng = np.random.default_rng(0)

# ---- real reward table from the repo
spec = importlib.util.spec_from_file_location("reward_utils", REPO_REWARD)
ru = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ru)
APPLE_GLOBAL = ru.APPLE_GLOBAL_REWARD
print("loaded repo reward table:", {k: APPLE_GLOBAL[k] for k in [0, 4, 7, 9]})

# ---- weighting exactly as res_policy.py make_weights_from_reward
MAX_WEIGHT = 20.0

def make_weights(reward, mean, std, beta):
    r = np.nan_to_num(np.asarray(reward, dtype=float))
    r = np.clip((r - mean) / max(std, 1e-6), -5.0, 5.0)
    w = np.exp(beta * r)
    w = np.clip(np.nan_to_num(w, nan=0.0, posinf=MAX_WEIGHT, neginf=0.0), 0, MAX_WEIGHT)
    return w / (w.mean() + 1e-6)

def ess(w):
    return float((w.sum() ** 2) / (np.square(w).sum() * len(w)))

# ================= 1D corpus: actions correlated with human score
N = 4000
a_good = rng.normal(-0.35, 0.15, size=N)   # thin, high-score strokes
a_med = rng.normal(0.25, 0.18, size=N)     # thicker, mediocre strokes
mix = rng.random(N) < 0.35
actions = np.where(mix, a_good, a_med)
actions = np.clip(actions, -1, 1)
# human 0-9 score: thinner -> higher, with noise (single-annotator rubric feel)
score_cont = 9 * (1 - (actions + 1) / 2) + rng.normal(0, 0.7, N)
scores = np.clip(np.round(score_cont), 0, 9).astype(int)
reward = np.array([APPLE_GLOBAL[int(s)] for s in scores], dtype=float)
r_mean, r_std = reward.mean(), reward.std()
base_mean = actions.mean()  # uniform-BC solution (what the base policy imitates)

betas = [0.0, 0.5, 1.0, 2.0, 2.5, 4.0, 8.0, 16.0]
shifts, esss, wmax = [], [], []
for b in betas:
    w = make_weights(reward, r_mean, r_std, b)
    wm = (w * actions).sum() / w.sum()
    shifts.append(wm - base_mean)
    esss.append(ess(w))
    wmax.append(w.max())

# cap effect: deployed residual is clip_by_norm'd, blend lam=0.7
caps = [0.05, 0.1, 0.3, 1.0]
cap_curves = {c: np.sign(shifts) * np.minimum(np.abs(shifts), c) for c in caps}

at = {b: dict(shift=float(s), ess=float(e), wmax=float(m))
      for b, s, e, m in zip(betas, shifts, esss, wmax)}
summary = dict(
    seed=0, n_frames=N, base_mean=float(base_mean),
    good_frac=float(mix.mean()), good_center=-0.35, med_center=0.25,
    reward_mean=float(r_mean), reward_std=float(r_std),
    beta_apple_cfg=2.0, beta_potato_cfg=2.5,
    sweep=at,
    caps={str(c): float(cap_curves[c][betas.index(8.0)]) for c in caps},
    note="1D synthetic; rewards from the repo's APPLE_GLOBAL_REWARD table; weighting "
         "identical to res_policy.make_weights_from_reward (z-score, exp(beta r), clip 20).",
)

# ---- 2D panel data (computed before figures so JSON lands first)
N2 = 2600
c_good, c_med = np.array([-0.45, 0.35]), np.array([0.4, -0.25])
lab2 = rng.random(N2) < 0.35
pts = np.where(lab2[:, None], rng.normal(0, 0.16, (N2, 2)), rng.normal(0, 0.2, (N2, 2)))
pts = pts + np.where(lab2[:, None], c_good, c_med)
pts = np.clip(pts, -1, 1)
d_good = np.linalg.norm(pts - c_good, axis=1)
score2 = np.clip(np.round(9 * np.exp(-d_good / 0.55)), 0, 9).astype(int)
rew2 = np.array([APPLE_GLOBAL[int(s)] for s in score2], dtype=float)
m2, s2 = rew2.mean(), rew2.std()
base2 = pts.mean(axis=0)
arrows = {}
for b in [1.0, 2.0, 4.0, 8.0]:
    w = make_weights(rew2, m2, s2, b)
    wm = (w[:, None] * pts).sum(0) / w.sum()
    d = wm - base2
    arrows[str(b)] = dict(dx=float(d[0]), dy=float(d[1]), ess=float(ess(w)))
summary["arrows_2d"] = arrows
with open(OUT_JSON, "w") as f:
    json.dump(summary, f, indent=1)
print("JSON saved; now figures")

# ================= figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.dpi": 110})

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
ax = axes[0]
ax.hist(actions[~mix], bins=40, alpha=0.5, density=True, color="#f4a582", label="mediocre strokes")
ax.hist(actions[mix], bins=40, alpha=0.6, density=True, color="#92c5de", label="good (thin) strokes")
ax2 = ax.twinx()
grid = np.linspace(-1, 1, 200)
ax2.plot(grid, np.array([APPLE_GLOBAL[int(s)] for s in
         np.clip(np.round(9 * (1 - (grid + 1) / 2)), 0, 9).astype(int)]),
         color="#b2182b", lw=2, label="reward r(a)")
ax2.set_ylabel("reward (repo apple table)", color="#b2182b")
ax.axvline(base_mean, color="k", lw=2, ls="-", label=f"uniform-BC mean {base_mean:.2f}")
for b, mk in [(2.0, "o"), (8.0, "s")]:
    i = betas.index(b)
    ax.axvline(base_mean + shifts[i], color="#4daf4a", lw=2, ls="--" if b == 2 else ":",
               label=f"weighted mean β={b}: {base_mean + shifts[i]:.2f}")
ax.set_xlabel("1D action axis (normalized delta-EEF)"); ax.set_ylabel("demo density")
ax.set_title("Corpus + reward + BC solutions")
ax.legend(fontsize=8, loc="upper left")

ax = axes[1]
ax.plot(betas, shifts, "o-", lw=2, color="#38761d", label="weighted-mean shift")
for c in caps:
    ax.plot(betas, np.sign(shifts) * np.minimum(np.abs(shifts), c), ls="--", lw=1.2,
            label=f"cap ‖δ‖≤{c} (lam=0.7 → {0.7*c:.2f})")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("weight temperature β"); ax.set_ylabel("action shift vs uniform BC")
ax.set_title("β→0: no shift; β↑: toward good demos;\nhard ‖δ‖ cap saturates the correction")
ax.legend(fontsize=8)

ax = axes[2]
ax.plot(betas, np.array(esss) * 100, "o-", lw=2, color="#0b5394")
for bcfg, cc in [(2.0, "#cc0000"), (2.5, "#741b47")]:
    i = betas.index(bcfg)
    ax.axvline(bcfg, ls=":", color=cc, lw=1.5)
    ax.text(bcfg + 0.2, esss[i] * 100 + 1, f"paper cfg β={bcfg}\nESS={esss[i]*100:.0f}%",
            fontsize=8, color=cc)
ax.set_xlabel("β"); ax.set_ylabel("effective sample size (%)")
ax.set_title("How many frames actually drive finetuning")
fig.tight_layout()
fig.savefig(f"{OUT_FIGS}/rwbc_1d_mechanism.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# ---- 2D signature panel
fig, ax = plt.subplots(figsize=(7.6, 6.8))
ax.scatter(pts[~lab2, 0], pts[~lab2, 1], s=6, alpha=0.35, color="#f4a582", label="mediocre demos")
ax.scatter(pts[lab2, 0], pts[lab2, 1], s=6, alpha=0.5, color="#92c5de", label="good demos")
gg = np.linspace(-1, 1, 80)
GX, GY = np.meshgrid(gg, gg)
DG = np.sqrt((GX - c_good[0])**2 + (GY - c_good[1])**2)
RZ = np.array([APPLE_GLOBAL[int(min(9, max(0, round(9 * np.exp(-d / 0.55)))))] for d in DG.ravel()]).reshape(DG.shape)
ax.contour(GX, GY, RZ, levels=[0.3, 0.6, 0.9], colors="#b2182b", linewidths=1, alpha=0.7)
arrows = {}
for b, colr in [(1.0, "#bdd7e7"), (2.0, "#4292c6"), (4.0, "#08519c"), (8.0, "#08306b")]:
    w = make_weights(rew2, m2, s2, b)
    wm = (w[:, None] * pts).sum(0) / w.sum()
    d = wm - base2
    ax.annotate("", xy=base2 + d, xytext=base2 + 0.55 * d,
                arrowprops=dict(arrowstyle="->", color=colr, lw=2.4))
    ax.text(*(base2 + d * 1.06 + 0.02), f"β={b}", fontsize=9, color=colr)
ax.scatter(*base2, color="k", zorder=5, marker="x", s=90, label="uniform-BC mean")
ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
ax.set_xlabel("action dim 1"); ax.set_ylabel("action dim 2")
ax.set_title("Reward-weighted BC = re-weighted imitation:\nall solutions stay inside the demo support")
ax.legend(fontsize=9, loc="lower left")
fig.tight_layout()
fig.savefig(f"{OUT_FIGS}/rwbc_2d_reweight.png", dpi=110, bbox_inches="tight")
plt.close(fig)

print("RWBC FIGS DONE")
