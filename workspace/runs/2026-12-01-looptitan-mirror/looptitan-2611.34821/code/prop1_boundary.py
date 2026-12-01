"""LoopTitan Proposition 1 boundary probe (extended, 2000 steps).

Proposition 1 (paper Sec. 4 / Prop. C.3): for a>0, training with
  run R: scale a, params W0, lr eta, decay lam
  run P: scale 1, params a*W0, lr a*eta, decay lam/a
gives the same network function after every update -- provided AdamW's eps is also
scaled (eps -> eps/a) and no gradient clipping is applied.  The paper's runs keep
eps=1e-8 unscaled and clip global grad-norm at 1.0, so equivalence holds only
approximately.  This probe measures how large the deviation gets, and which
ingredient breaks it first:

  * AdamW eps in {1e-8, 1e-6, 1e-4, 1e-2} (same eps on both sides),
  * clipping: none / per-matrix partial (max-norm 1.0) / per-matrix always (0.05),
  * Muon: bit-exactness without clipping, clipping with per-matrix factors,
    and the eps_M=1e-7 lower bound when the momentum dies (grad_scale sweep),
  * a realistic global-norm-clip variant that also trains the unscaled W1.

Update rules follow paper eq.(6)-(10):
  both:  Theta_t = (1 - eta_t*lam) * Theta_{t-1} - eta_t * U_t
  AdamW: m=b1*m+(1-b1)g; v=b2*v+(1-b2)g^2; U=(m/(1-b1^t))/(sqrt(v/(1-b2^t))+eps)
  Muon : B=mu*B+(1-mu)g; N=(1-mu)g+mu*B; X0=N/max(||N||_F,eps_M);
         X <- c1 X + (c2 XX^T + c3 (XX^T)^2) X  (J=5); U = rho X, rho=0.2 sqrt(max(p,q))

Tiny net (one scaled output branch, W1 fixed): h = tanh(W1 x), y = a * W2 h.
Run (R): a=0.5, W2_0, lr, lam, gradients scaled by a (chain rule, Lemma C.1).
Run (P): a=1, V0=a*W2_0, lr*a, lam/a.  Identical batch stream (seeded).
Metric: reldev_t = max|V_t - a*W_t| / max|a*W_t|.

Run:  code/probe-venv/bin/python code/prop1_boundary.py
Outputs: code/prop1_boundary.json, runs/2026-12-01-looptitan-mirror/assets/looptitan-prop1.png
"""
import json
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[4]
RUN = WS / "runs/2026-12-01-looptitan-mirror"

B1, B2 = 0.9, 0.95
MU, J, EPS_M = 0.95, 5, 1e-7
C1, C2, C3 = 3.4445, -4.775, 2.0315
A = 0.5
LR, LAM = 1e-2, 0.1
T = 2000
EPS_GRID = [1e-8, 1e-6, 1e-4, 1e-2]
CLIP_STATES = [("none", None), ("partial(1.0)", 1.0), ("always(0.05)", 0.05)]
THR = 1e-4


class AdamW:
    def __init__(self, theta, lr, lam, shape, eps=1e-8):
        self.th = theta.astype(np.float64).copy()
        self.lr, self.lam, self.eps = lr, lam, eps
        self.m = np.zeros_like(self.th)
        self.v = np.zeros_like(self.th)
        self.t = 0

    def step(self, g):
        self.t += 1
        t = self.t
        self.m = B1 * self.m + (1 - B1) * g
        self.v = B2 * self.v + (1 - B2) * g * g
        U = (self.m / (1 - B1 ** t)) / (np.sqrt(self.v / (1 - B2 ** t)) + self.eps)
        self.th = (1 - self.lr * self.lam) * self.th - self.lr * U
        return self.th


class Muon:
    def __init__(self, theta, lr, lam, shape, eps=None):
        self.th = theta.astype(np.float64).copy()
        self.lr, self.lam = lr, lam
        self.B = np.zeros_like(self.th)
        self.rho = 0.2 * np.sqrt(max(shape))

    def step(self, g):
        self.B = MU * self.B + (1 - MU) * g
        N = (1 - MU) * g + MU * self.B
        nrm = np.linalg.norm(N, "fro")
        X = N / max(nrm, EPS_M)
        for _ in range(J):
            XXT = X @ X.T
            X = C1 * X + (C2 * XXT + C3 * (XXT @ XXT)) @ X
        self.th = (1 - self.lr * self.lam) * self.th - self.lr * (self.rho * X)
        return self.th


def make_task(n_in=16, n_hid=24, n_out=16, n_batch=32, steps=T, seed=7):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 0.2, (n_hid, n_in))
    data = [(rng.normal(0, 1, (n_batch, n_in)), rng.normal(0, 1, (n_batch, n_out)))
            for _ in range(steps)]
    return W1, data


def grads_at(W2, a, h, tgt, batch):
    """Gradients for the branch y = a * W2 h, loss = mean squared error.
    Returns (dL/dW2 for residual scale a, dL/dV at scale 1 with V = W2).
    dL/dW2 = a*(a*W2 h - tgt)^T h / B ;  dL/dV = (W2 h - tgt)^T h / B."""
    resid_a = a * (W2 @ h.T).T - tgt
    gW2 = (a * resid_a).T @ h / batch
    gV = ((W2 @ h.T).T - tgt).T @ h / batch
    return gW2, gV


def compare_traj(opt_cls, W1, data, a=A, lr=LR, lam=LAM, W2_0=None,
                 eps_R=1e-8, eps_P=None, clip=None, grad_scale=1.0, seed=3):
    """Interleave run R (scale a) and run P (scale 1) on the same batches;
    return per-step relative deviation between V_P and a*W_R."""
    n_out, n_hid = W2_0.shape
    eps_P = eps_R if eps_P is None else eps_P
    R = opt_cls(W2_0, lr, lam, W2_0.shape, eps=eps_R)
    P = opt_cls(a * W2_0, lr * a, lam / a, W2_0.shape, eps=eps_P)
    devs = np.empty(len(data))
    for i, (x, tgt) in enumerate(data):
        h = np.tanh(W1 @ x.T).T
        gW2, gV_R = grads_at(R.th, a, h, tgt, x.shape[0])
        _, gV_P = grads_at(P.th, 1.0, h, tgt, x.shape[0])
        gW2, gV_P = gW2 * grad_scale, gV_P * grad_scale
        if clip is not None:
            nR = np.linalg.norm(gW2)
            nP = np.linalg.norm(gV_P)
            fR = min(1.0, clip / nR) if nR > 0 else 1.0
            fP = min(1.0, clip / nP) if nP > 0 else 1.0
            gW2, gV_P = gW2 * fR, gV_P * fP
        R.step(gW2)
        P.step(gV_P)
        devs[i] = np.abs(P.th - a * R.th).max() / max(np.abs(a * R.th).max(), 1e-300)
    return devs


def compare_traj_w1(data, a=A, lr=LR, lam=LAM, W1_0=None, W2_0=None, clip=None, seed=3):
    """Realistic variant: W1 is also trained; gradients of R are a-scaled, P's are not,
    and a GLOBAL norm clip over both matrices mixes scaled and unscaled terms."""
    W1R = W1_0.copy()
    W1P = W1_0.copy()
    R = AdamW(W2_0, lr, lam, W2_0.shape)
    P = AdamW(a * W2_0, lr * a, lam / a, W2_0.shape)
    m1R = np.zeros_like(W1R); v1R = np.zeros_like(W1R)
    m1P = np.zeros_like(W1P); v1P = np.zeros_like(W1P)
    devs = np.empty(len(data))
    b1, b2, eps = B1, B2, 1e-8
    for i, (x, tgt) in enumerate(data):
        t = i + 1
        hR = np.tanh(W1R @ x.T).T
        hP = np.tanh(W1P @ x.T).T
        gW2, gV_R = grads_at(R.th, a, hR, tgt, x.shape[0])
        _, gV_P = grads_at(P.th, 1.0, hP, tgt, x.shape[0])
        gW1R = (a * ((a * (R.th @ hR.T).T - tgt) @ R.th) * (1 - hR ** 2)).T @ x / x.shape[0]
        gW1P = (((P.th @ hP.T).T - tgt) @ P.th * (1 - hP ** 2)).T @ x / x.shape[0]
        if clip is not None:
            nR = np.sqrt(np.linalg.norm(gW1R) ** 2 + np.linalg.norm(gW2) ** 2)
            nP = np.sqrt(np.linalg.norm(gW1P) ** 2 + np.linalg.norm(gV_P) ** 2)
            fR = min(1.0, clip / nR) if nR > 0 else 1.0
            fP = min(1.0, clip / nP) if nP > 0 else 1.0
            gW1R, gW2 = gW1R * fR, gW2 * fR
            gW1P, gV_P = gW1P * fP, gV_P * fP
        m1R = b1 * m1R + (1 - b1) * gW1R; v1R = b2 * v1R + (1 - b2) * gW1R ** 2
        m1P = b1 * m1P + (1 - b1) * gW1P; v1P = b2 * v1P + (1 - b2) * gW1P ** 2
        U1R = (m1R / (1 - b1 ** t)) / (np.sqrt(v1R / (1 - b2 ** t)) + eps)
        U1P = (m1P / (1 - b1 ** t)) / (np.sqrt(v1P / (1 - b2 ** t)) + eps)
        W1R = (1 - lr * lam) * W1R - lr * U1R
        W1P = (1 - lr * lam) * W1P - lr * U1P
        R.step(gW2)
        P.step(gV_P)
        num = max(np.abs(P.th - a * R.th).max(), np.abs(W1P - W1R).max())
        den = max(np.abs(a * R.th).max(), np.abs(W1R).max(), 1e-300)
        devs[i] = num / den
    return devs


def first_exceed(devs, thr=THR):
    idx = np.nonzero(devs > thr)[0]
    return int(idx[0]) + 1 if len(idx) else None


def first_sustained(devs, thr=THR):
    """First step after which the deviation stays above thr permanently."""
    above = devs > thr
    if not above.any():
        return None
    # last index NOT above thr; sustained crossing starts right after it
    below = np.nonzero(~above)[0]
    start = (below[-1] + 2) if len(below) else 1
    return int(start) if start <= len(devs) and above[start - 1:].all() else None


def summarize(devs):
    return {
        "final_reldev": float(devs[-1]),
        "max_reldev": float(devs.max()),
        "first_step_over_1e-4": first_exceed(devs),
        "first_sustained_step_over_1e-4": first_sustained(devs),
        "reldev_at": {str(s): float(devs[s - 1]) for s in (1, 10, 100, 500, 1000, 2000)},
    }


def main():
    W1, data = make_task()
    rng = np.random.default_rng(3)
    W2_0 = rng.normal(0, 0.02, (16, 24))
    W1_0 = W1.copy()
    out = {
        "setup": {
            "proposition": "(a; W0, eta, lam) vs (1; a*W0, a*eta, lam/a), a=0.5",
            "steps": T, "lr": LR, "lam": LAM, "adamw_betas": [B1, B2],
            "muon": {"momentum": MU, "newton_schulz_iters": J, "eps_M": EPS_M,
                     "rho": "0.2*sqrt(max(p,q))"},
            "net": "h=tanh(W1 x); y=a*W2 h; W1 fixed except in the global-clip variant",
            "seed": "numpy default_rng(7) for task, rng(3) for W2_0",
            "deviation_metric": "max|V - a*W| / max|a*W| (elementwise max-norm relative deviation)",
        },
        "adamw_eps_x_clip": [],
        "adamw_eps_corrected": None,
        "muon_clip": [],
        "muon_epsm_sweep": [],
        "adamw_w1_global_clip": [],
    }

    # --- AdamW: eps grid x clip states -------------------------------------
    for eps in EPS_GRID:
        for cname, clip in CLIP_STATES:
            devs = compare_traj(AdamW, W1, data, eps_R=eps, clip=clip, W2_0=W2_0)
            entry = {"optimizer": "AdamW", "eps_both_sides": eps, "clip": cname}
            entry.update(summarize(devs))
            out["adamw_eps_x_clip"].append(entry)
            print(f"AdamW eps={eps:g} clip={cname:14s} final={entry['final_reldev']:.3e} "
                  f"first>1e-4 @step {entry['first_step_over_1e-4']}")

    # --- AdamW with the symmetry-corrected eps/a on run P -------------------
    devs = compare_traj(AdamW, W1, data, eps_R=1e-8, eps_P=1e-8 / A, W2_0=W2_0)
    out["adamw_eps_corrected"] = {"eps_R": 1e-8, "eps_P": 1e-8 / A}
    out["adamw_eps_corrected"].update(summarize(devs))
    print("AdamW eps vs eps/a corrected:", out["adamw_eps_corrected"]["final_reldev"])

    # --- Muon: clip states + eps_M floor sweep ------------------------------
    for cname, clip in CLIP_STATES:
        devs = compare_traj(Muon, W1, data, clip=clip, W2_0=W2_0)
        entry = {"optimizer": "Muon", "clip": cname}
        entry.update(summarize(devs))
        out["muon_clip"].append(entry)
        print(f"Muon  clip={cname:14s} final={entry['final_reldev']:.3e}")
    for gs in [1.0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10]:
        devs = compare_traj(Muon, W1, data, grad_scale=gs, W2_0=W2_0)
        entry = {"optimizer": "Muon", "grad_scale": gs, "clip": "none"}
        entry.update(summarize(devs))
        out["muon_epsm_sweep"].append(entry)
        print(f"Muon  grad_scale={gs:g} final={entry['final_reldev']:.3e}")

    # --- realistic global-norm clipping with W1 trained ---------------------
    for cname, clip in [("none", None), ("partial(1.0)", 1.0), ("always(0.05)", 0.05)]:
        devs = compare_traj_w1(data, clip=clip, W1_0=W1_0, W2_0=W2_0)
        entry = {"optimizer": "AdamW", "clip": cname, "variant": "W1 trained, global norm clip"}
        entry.update(summarize(devs))
        out["adamw_w1_global_clip"].append(entry)
        print(f"AdamW+W1 global clip={cname:14s} final={entry['final_reldev']:.3e}")

    (WS / "code/prop1_boundary.json").write_text(json.dumps(out, indent=2))

    # ---------------------------- figure ------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), layout="constrained")
    ax = axes[0]
    colors = {"none": "#4477aa", "partial(1.0)": "#ee6677", "always(0.05)": "#228833"}
    for cname, _ in CLIP_STATES:
        rows = [r for r in out["adamw_eps_x_clip"] if r["clip"] == cname]
        xs = [r["eps_both_sides"] for r in rows]
        ys = [max(r["final_reldev"], 1e-17) for r in rows]
        ax.plot(xs, ys, "o-", label=f"clip: {cname}", color=colors[cname])
        for r, xv, yv in zip(rows, xs, ys):
            step = r["first_sustained_step_over_1e-4"]
            note = f" (>1e-4 from step {step})" if step else ""
            ax.annotate(f"{r['final_reldev']:.1e}{note}", (xv, yv), fontsize=7,
                        textcoords="offset points", xytext=(4, 5))
    ax.annotate("same-eps: deviation ≈ 9·eps", xy=(2e-5, 2e-4), fontsize=8, color="#4477aa")
    ax.axvline(1e-8, color="gray", linestyle=":", linewidth=1)
    ax.text(1e-8, 2e-9, "  paper setting eps=1e-8",
            fontsize=8, color="gray", rotation=90, va="bottom")
    ax.axhline(1e-4, color="black", linestyle="--", linewidth=0.8)
    ax.text(1.3e-8, 1.4e-4, "deviation threshold 1e-4", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("AdamW eps (same on both sides)")
    ax.set_ylabel("final relative deviation  |V - aW|/|aW|")
    ax.set_title(f"Proposition 1 under AdamW, a=0.5, {T} steps\n"
                 "same-eps breaks the symmetry linearly; per-matrix partial clip breaks it hard;\n"
                 "per-matrix always-clip keeps it bit-exact (clipped gradients coincide)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    rows = out["muon_epsm_sweep"]
    xs = [r["grad_scale"] for r in rows]
    ys = [max(r["final_reldev"], 1e-17) for r in rows]
    ax.plot(xs, ys, "s-", color="#4477aa", label="Muon, no clip (eps_M=1e-7 floor)")
    for r in rows:
        if r["final_reldev"] > 1e-8:
            ax.annotate(f"{r['final_reldev']:.1e}", (r["grad_scale"], max(r["final_reldev"], 1e-17)),
                        fontsize=7, textcoords="offset points", xytext=(4, 5))
    mk = {"none": "o", "partial(1.0)": "^", "always(0.05)": "v"}
    for r in out["muon_clip"]:
        ax.plot([3e-11], [max(r["final_reldev"], 1e-17)], mk[r["clip"]],
                color=colors[r["clip"]], label=f"Muon clip: {r['clip']}", clip_on=False)
    ax.axhline(1e-4, color="black", linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(3e-17, 3)
    ax.set_xlabel("global gradient shrink factor (momentum dies as ||N||_F -> eps_M)")
    ax.set_ylabel("final relative deviation")
    ax.set_title(f"Muon side, {T} steps\n"
                 "no/always-clip: bit-exact (scale-invariant update); partial clip breaks it;\n"
                 "eps_M floor kicks in once ||N||_F < 1e-7 (deviation ~0.17)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    fig.savefig(RUN / "assets/looptitan-prop1.png", dpi=160)
    print(f"wrote {RUN / 'assets/looptitan-prop1.png'}")


if __name__ == "__main__":
    main()
