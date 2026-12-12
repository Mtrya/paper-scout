"""Mechanism probe: is KLA's process-noise gating a load-bearing mechanism?

Operates at the raw-op level (kla.ops.kla_step, the official sequential
reference -- proven bit-identical to the parallel scan by calibrate_scan.py),
with hand-set dynamics and no training, so every number is attributable to the
recursion itself.

Arms: (a_bar, p) in {(0.9, 0), (0.9, 1e-3), (0.9, 1e-2), (0.9, 1e-1),
(0.99, 1e-2)} plus, if code/../../.. produced learned dynamics
(learned_dynamics.json from train_retrieval.py), a "learned" arm.

Stream (S=16 state dims, keys are basis vectors, unit value precision):
  t=5    write  (k1=e0, v=+1)          -- first evidence
  t=40   repeat (k1=e0, v=-1)          -- conflicting re-write (plasticity test)
  t=41   novel  (k2=e1, v=+1)          -- fresh coordinate (novelty pass test)
  t=200  late   (k3=e2, v=+0.5)        -- late-sequence plasticity (p=0 freeze test)
  queries at t in {20, 39, 60, 100, 150, 199, 205, 259} along the written keys.

Readouts per arm:
  - lambda trajectories at the k1/k2/k3 coordinates (vs analytic ceiling
    lambda* = (1-a_bar^2)/p for p>0)
  - overwrite fraction of the conflicting re-write
  - novel/late write depth
  - per-event paired quantities (|innovation|, predicted variance k'Pk) --
    the 2026-12-11 quadrant criterion, realized in KLA's own state variables.

Run (workspace root):
  code/kla-env/bin/python \
    runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/probe_gating.py
Outputs: code/results/probe_gating.json (+ figures into the run assets dir).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "code/kalman-linear-attention/src")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from kla.ops.kla_ops import KLAState, kla_step, init_state

ROOT = Path(".")
OUT_DIR = Path("runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/results")
ASSET_DIR = Path("runs/2026-12-12-kla-wm4vla/assets")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ASSET_DIR.mkdir(parents=True, exist_ok=True)

S, M = 16, 4
T = 260
LAM0 = 1.0  # unit prior precision (package default)

E_EVENTS = {5: ("write", 0, 1.0), 40: ("repeat", 0, -1.0), 41: ("novel", 1, 1.0), 200: ("late", 2, 0.5)}
QUERIES = {20: 0, 39: 0, 60: 0, 100: 0, 150: 0, 199: 0, 205: 0, 259: 0}

ARMS = [
    ("p=0 (det.)", 0.9, 0.0),
    ("p=1e-3", 0.9, 1e-3),
    ("p=1e-2", 0.9, 1e-2),
    ("p=1e-1", 0.9, 1e-1),
    ("a=0.99 p=1e-2", 0.99, 1e-2),
]

# optional "learned" arm: dynamics extracted from train_retrieval.py
_dyn_path = Path(__file__).parent / "learned_dynamics.json"
if _dyn_path.exists():
    _dyn = json.loads(_dyn_path.read_text())
    ARMS.append(("learned (trained)", _dyn["a_bar_mean"], _dyn["p_mean"]))
    print(f"learned arm: a_bar={_dyn['a_bar_mean']:.4f} p={_dyn['p_mean']:.4g}")


def run_arm(a_bar: float, p_bar: float):
    """Step kla_step manually; return per-step traces and event diagnostics."""
    a = torch.full((M, S), a_bar, dtype=torch.float64)
    p = torch.full((M, S), max(p_bar, 0.0), dtype=torch.float64)
    state = init_state(1, M, S, dtype=torch.float64)

    lam = np.zeros((T, M, S))
    mu = np.zeros((T, M, S))  # posterior mean eta/lam
    readouts = {}  # t -> {key_idx: mean readout along that key}
    events = []  # paired-quantity records
    prev_mu_prior = None

    for t in range(T):
        lam_prev = state.lam.clone()
        # predicted (prior) mean/variance before this step's evidence
        mu_prev = (state.eta / lam_prev).clone()
        mu_prior = a_bar * mu_prev
        lam_prior = lam_prev / (a_bar**2 + p_bar * lam_prev)

        if t in E_EVENTS:
            kind, s_idx, val = E_EVENTS[t]
            k = torch.zeros(1, S, dtype=torch.float64)
            k[0, s_idx] = 1.0
            v = torch.full((1, M), val, dtype=torch.float64)
            lam_v = torch.ones(1, M, dtype=torch.float64)
            q = torch.zeros(1, S, dtype=torch.float64)
            # paired quantities (2026-12-11 criterion) at the event coordinate
            e = (v[0] - mu_prior[0, :, s_idx]).abs().mean().item()
            kpk = (1.0 / lam_prior[0, :, s_idx]).mean().item()  # k'Pk, unit key
            events.append(
                dict(t=t, kind=kind, key=s_idx, innov=e, kpk=kpk,
                     lam_prior=lam_prior[0, :, s_idx].mean().item())
            )
        elif t in QUERIES:
            s_idx = QUERIES[t]
            # no evidence: pure prediction step with zero input
            k = torch.zeros(1, S, dtype=torch.float64)
            v = torch.zeros(1, M, dtype=torch.float64)
            lam_v = torch.zeros(1, M, dtype=torch.float64)
            q = torch.zeros(1, S, dtype=torch.float64)
            readouts.setdefault(t, {})[s_idx] = mu_prior[:, s_idx].mean().item()
        else:
            k = torch.zeros(1, S, dtype=torch.float64)
            v = torch.zeros(1, M, dtype=torch.float64)
            lam_v = torch.zeros(1, M, dtype=torch.float64)
            q = torch.zeros(1, S, dtype=torch.float64)

        _, _, state = kla_step(v, lam_v, k, q, a, p, state)
        lam[t] = state.lam[0].numpy()
        mu[t] = (state.eta / state.lam)[0].numpy()

    return dict(lam=lam, mu=mu, readouts=readouts, events=events)


def main():
    results = {}
    traces = {}
    for name, a_bar, p_bar in ARMS:
        r = run_arm(a_bar, p_bar)
        traces[name] = r
        lam_star = (1 - a_bar**2) / p_bar if p_bar > 0 else float("inf")
        # overwrite fraction at the repeat event (channel mean over s=0 coord)
        mu_before = r["mu"][39, :, 0].mean()
        mu_after = r["mu"][41, :, 0].mean()
        overwrite = (mu_before - mu_after) / (mu_before - (-1.0))
        # novel write depth: mu at (s=1) right after t=41 vs target +1
        novel_depth = r["mu"][42, :, 1].mean()
        # late write depth at t=200 (target 0.5)
        late_depth = r["mu"][201, :, 2].mean()
        lam_max = r["lam"][:, :, 0].max()
        results[name] = dict(
            a_bar=a_bar, p_bar=p_bar, lam_star=lam_star,
            lam_max_s0=float(lam_max),
            overwrite_fraction=float(overwrite),
            novel_write_depth=float(novel_depth),
            late_write_depth=float(late_depth),
            query_readouts={str(t): v for t, d in r["readouts"].items() for v in d.values()},
            events=r["events"],
        )
        print(
            f"{name:16s} lam*={lam_star:10.3g} lam_max={lam_max:10.3g} "
            f"overwrite={overwrite:7.3f} novel={novel_depth:7.3f} late={late_depth:7.3f}"
        )

    with open(OUT_DIR / "probe_gating.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- figure 1: lambda trajectories vs ceiling ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, a_bar in zip(axes, [0.9, 0.99]):
        for name, a_arms, p_bar in ARMS:
            if a_arms != a_bar:
                continue
            lam_s0 = traces[name]["lam"][:, 0, 0]
            ax.plot(lam_s0, label=name, lw=1.5)
            if p_bar > 0:
                ax.axhline((1 - a_bar**2) / p_bar, ls="--", lw=0.8, alpha=0.6)
        for t in E_EVENTS:
            ax.axvline(t, color="gray", ls=":", lw=0.7)
        ax.set_yscale("log")
        ax.set_xlabel("t")
        ax.set_ylabel("precision λ at key-coordinate s0")
        ax.set_title(f"a_bar={a_bar} (dashed: analytic ceiling (1-a²)/p)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "probe_lambda_trajectory.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: readout of key k1 over time (overwrite visible/frozen) ----
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, _, _ in ARMS:
        mu_s0 = traces[name]["mu"][:, 0, 0]
        ax.plot(mu_s0, label=name, lw=1.5)
    for t, (kind, _, _) in E_EVENTS.items():
        ax.axvline(t, color="gray", ls=":", lw=0.7)
        ax.annotate(kind, (t, ax.get_ylim()[1]), fontsize=8, ha="center")
    ax.axhline(1.0, ls="--", lw=0.7, alpha=0.5)
    ax.axhline(-1.0, ls="--", lw=0.7, alpha=0.5)
    ax.set_xlabel("t")
    ax.set_ylabel("posterior mean μ at key k1 (channel avg)")
    ax.set_title("Conflicting re-write at t=40: does the memory move?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "probe_overwrite_readout.png", dpi=150)
    plt.close(fig)

    # ---- figure 3: paired quantities per event (2026-12-11 quadrant) ----
    fig, ax = plt.subplots(figsize=(6.5, 5))
    colors = {"write": "tab:green", "repeat": "tab:red", "novel": "tab:blue", "late": "tab:purple"}
    markers = {"p=1e-2": "o", "a=0.99 p=1e-2": "^", "learned (trained)": "s"}
    for name, _, _ in ARMS:
        for ev in traces[name]["events"]:
            ax.scatter(ev["innov"], ev["kpk"], color=colors[ev["kind"]],
                       marker=markers.get(name, "x"), s=70, alpha=0.8)
    for kind, c in colors.items():
        ax.scatter([], [], color=c, label=kind)
    for name, m in markers.items():
        ax.scatter([], [], color="k", marker=m, label=name)
    ax.set_xlabel("innovation magnitude |v - k·μ_prior| (channel avg)")
    ax.set_ylabel("predicted variance k'P_prior k at the key coordinate")
    ax.set_yscale("log")
    ax.set_title("Paired criterion realized in KLA state")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "probe_innovation_quadrant.png", dpi=150)
    plt.close(fig)

    print("figures ->", ASSET_DIR)
    print("json ->", OUT_DIR / "probe_gating.json")


if __name__ == "__main__":
    main()
