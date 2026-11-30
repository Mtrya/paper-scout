"""Generate publication-quality mechanism & Probe 3 figures into runs/.../assets/."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent.parent / "assets" if (ROOT.parent.parent / "assets").exists() else ROOT.parent.parent / "runs" / "2026-11-30-gdn2-hogwam" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def save_clean(fig: plt.Figure, name: str, dpi: int = 200) -> None:
    out_p = ASSETS / name
    fig.savefig(out_p, dpi=dpi, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    plt.close(fig)
    im = Image.open(out_p)
    w, h = im.size
    if max(w, h) > 1600:
        scale = 1600 / max(w, h)
        im = im.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    im.save(out_p, optimize=True)
    im_check = Image.open(out_p)
    print(f"Saved {out_p.name}: {im_check.size}, {out_p.stat().st_size / 1024:.1f} KB")


def plot_mechanism_write_phase() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.34)

    # Panel (a): Heatmap of effective write strength p(b, d) = sqrt(b) + sqrt(1-d^2)*(1-sqrt(b))
    b_vals = np.linspace(0.0, 1.0, 240)
    one_minus_d = np.logspace(-3.5, math.log10(0.5), 240)  # top=slow (1e-3.5 -> d=0.9997), bottom=fast (0.5 -> d=0.5)
    d_vals = 1.0 - one_minus_d
    B_grid, D_grid = np.meshgrid(b_vals, d_vals)
    sqrt_b = np.sqrt(B_grid)
    res = np.sqrt(np.maximum(1.0 - D_grid ** 2, 0.0))
    P_grid = sqrt_b + res * (1.0 - sqrt_b)

    y_log = -np.log10(one_minus_d)  # 0.30 (fast, d=0.5) at bottom to 3.5 (slow, d=0.9997) at top
    _, Y_log = np.meshgrid(b_vals, y_log)
    im = ax1.contourf(B_grid, Y_log, P_grid, levels=np.linspace(0, 1, 21), cmap="YlGnBu")
    cs = ax1.contour(B_grid, Y_log, P_grid, levels=[0.15, 0.30, 0.50, 0.75], colors="#1a1a1a", linewidths=1.0, linestyles="--")
    ax1.clabel(cs, fmt="p=%.2f", fontsize=8.5, inline=True)
    cbar = fig.colorbar(im, ax=ax1, pad=0.02, fraction=0.046)
    cbar.set_label("Effective write coeff. $p = \\sqrt{b} + \\sqrt{1-d^2}(1-\\sqrt{b})$", fontsize=9)

    yticks = [0.301, 1.0, 2.0, 3.0, 3.5]
    ylabels = ["0.50\n(τ≈1)", "0.90\n(τ≈7)", "0.99\n(τ≈69)", "0.999\n(τ≈693)", "0.9997\n(τ≈2.3k)"]
    ax1.set_yticks(yticks)
    ax1.set_yticklabels(ylabels, fontsize=8.5)
    ax1.set_xlabel("Channel erase gate $b_j \\in [0, 1]$")
    ax1.set_ylabel("Channel decay $d_j$  (half-life $\\tau$ in tokens)")
    ax1.set_title("(a) Residual Write $r_t$ Rescues Fast Channels, Leaves Slow Dilemma")

    # Annotate key regimes
    ax1.text(
        0.04, 3.15,
        "Slow-channel dilemma ($d\\to 1$):\n$b\\to 0$ starves write ($p\\to\\sqrt{1-d^2}$);\nraising $b$ erases old memory",
        fontsize=8.3, color="#7f1d1d", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#dc2626", alpha=0.92),
    )
    ax1.text(
        0.04, 0.52,
        "Fast-channel bypass:\n$r_t = \\sqrt{1-d^2}(k-u)$ writes\nstrongly even at $b\\approx 0$\n(MemT-1.0 / w/o RW = 0 here)",
        fontsize=8.2, color="#0c4a6e", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0f9ff", ec="#0284c7", alpha=0.92),
    )

    # Panel (b): Feasible (contrast Delta_b, slow-channel half-life tau_eff) across stabilizations
    # Fix 2-channel symmetric-key probe: d_slow=0.999 (tau_0 = 692.8), b_slow=0.05, b_fast = 0.05 + db
    d_slow = 0.999
    tau_0 = math.log(2.0) / (-math.log(d_slow))
    db = np.linspace(0.0, 0.95, 400)
    b_s = 0.05
    b_f = b_s + db
    # Evaluate rho_A for k = (sqrt(1/3), sqrt(2/3))? Wait: let's take balanced split k = (1/sqrt(2), 1/sqrt(2))
    # where mu = (b_f + b_s)/2, gamma = (b_f - b_s)/2 = db/2
    mu = 0.5 * (b_f + b_s)
    gamma = 0.5 * db
    rho_A = 0.5 * (np.sqrt(mu**2 + gamma**2) + np.sqrt((2.0 - mu)**2 + gamma**2))

    # D-Clip: d_eff = min(d_slow, 1/rho_A)
    d_dclip = np.minimum(d_slow, 1.0 / rho_A)
    tau_dclip = math.log(2.0) / (-np.log(d_dclip))

    # beta-Guard: c^2 = d_slow^-2; r2_crit = max((c^2 - 1)*(1 - (1-mu)^2 / c^2), 0)
    # Note r2 = n*nu - a^2 with n=1 => r2 = gamma^2; crit db = 2 * sqrt(r2_crit)
    c2 = d_slow ** (-2.0)
    mu_const = 0.5
    gamma_crit_mid = math.sqrt(max((c2 - 1.0) * (1.0 - (1.0 - mu_const) ** 2 / c2), 0.0))
    db_bg_max = 2.0 * gamma_crit_mid  # ~ 0.0774 for d_slow=0.999

    # Plot unstable region above D-Clip curve
    ax2.fill_between(db, tau_dclip, 1200.0, color="#fee2e2", alpha=0.55, label="Unstable GDN-2 zone ($\\rho_A d_{\\mathrm{slow}} > 1$)")
    ax2.plot(db, tau_dclip, color="#ea580c", lw=2.4, label="D-Clip ($d_{\\mathrm{eff}} = \\min(d, 1/\\rho_A)$)")
    ax2.fill_between(db, 1.0, tau_dclip, color="#ffedd5", alpha=0.35)

    # beta-Guard feasible box
    ax2.fill_between([0.0, db_bg_max], 1.0, tau_0, color="#e0e7ff", alpha=0.65)
    ax2.plot([db_bg_max, db_bg_max], [1.0, tau_0], color="#4f46e5", lw=2.4, ls="-.", label=f"$\\beta$-Guard wall ($\\Delta b \\leq {db_bg_max:.3f}$)")

    # Stable GDN-2 frontier (full top line!)
    ax2.plot([0.0, 0.95], [tau_0, tau_0], color="#059669", lw=3.0, label="Stable GDN-2 ($\\|A^{\\mathrm{sym}}\\|_2 \\leq 1$, $\\tau=693$)")
    ax2.scatter([0.95], [tau_0], color="#059669", s=45, zorder=5)
    ax2.scatter([0.95], [tau_dclip[-1]], color="#ea580c", s=45, zorder=5)
    ax2.scatter([db_bg_max], [tau_0], color="#4f46e5", s=45, zorder=5)

    ax2.annotate(
        f"D-Clip collapses $\\tau$:\n693 → {tau_dclip[-1]:.1f} tok",
        xy=(0.95, tau_dclip[-1]), xytext=(0.56, 11.0),
        arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.2),
        fontsize=8.5, color="#9a3412", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ea580c", alpha=0.9),
    )
    ax2.annotate(
        f"$\\beta$-Guard freezes\nhead contrast ($\\eta\\approx 0.08$)",
        xy=(db_bg_max, 180), xytext=(0.20, 130.0),
        arrowprops=dict(arrowstyle="->", color="#4338ca", lw=1.2),
        fontsize=8.5, color="#312e81", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#4f46e5", alpha=0.9),
    )
    ax2.text(0.42, 410, "GDN-2 operates here only\nvia $\\|M_t\\|_2 > 1$ amplification", fontsize=8.3, color="#991b1b", ha="center")

    ax2.set_yscale("log")
    ax2.set_xlim(0.0, 0.98)
    ax2.set_ylim(1.5, 1200.0)
    ax2.set_xlabel("Within-head erase contrast $\\Delta b = b_{\\mathrm{fast}} - b_{\\mathrm{slow}}$")
    ax2.set_ylabel("Slow-channel effective half-life $\\tau_{\\mathrm{eff}}$ (tokens)")
    ax2.set_title("(b) Stabilization Trade-off at $d_{\\mathrm{slow}}=0.999$ ($\\tau_0=693$)")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=7.8, framealpha=0.95)
    ax2.grid(True, which="major", ls=":", alpha=0.45)

    save_clean(fig, "gdn2-mechanism-write-phase.png")


def plot_lyapunov_numerics() -> None:
    p3 = json.loads((ROOT / "probe3_results.json").read_text())
    p3l = json.loads((ROOT / "probe3_lyapunov_results.json").read_text())

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.7))
    fig.subplots_adjust(wspace=0.44)

    # Panel (a): 2D Lyapunov phase diagram across (d_slow, coupling w)
    grid = p3l["grid"]
    d_grid = grid["d_grid"]
    w_grid = grid["w_grid"]
    Z = np.zeros((len(w_grid), len(d_grid)))
    for c in grid["cells"]:
        wi = w_grid.index(c["signal_w"])
        di = d_grid.index(c["d_slow"])
        Z[wi, di] = c["lyap10"]

    x_idx = np.arange(len(d_grid))
    y_vals = np.array(w_grid)
    norm = mcolors.TwoSlopeNorm(vmin=-0.025, vcenter=0.0, vmax=0.035)
    cf = ax1.contourf(x_idx, y_vals, Z, levels=np.linspace(-0.025, 0.035, 25), cmap="RdBu_r", norm=norm, extend="both")
    # Zero boundary & 4K-hidden / 64K-detonation contour (lyap = 38/65536 = 0.00058 to 38/4096 = 0.00928)
    ax1.contour(x_idx, y_vals, Z, levels=[0.0], colors="black", linewidths=2.0)
    ax1.contour(x_idx, y_vals, Z, levels=[0.00058, 0.00928], colors=["#b45309", "#7f1d1d"], linewidths=1.3, linestyles=["--", ":"])
    cbar = fig.colorbar(cf, ax=ax1, pad=0.02, fraction=0.048)
    cbar.set_label("Lyapunov slope $\\lambda_{10}$ (dec/token)", fontsize=8.5)

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"{d:.4g}" for d in d_grid], rotation=35, ha="right", fontsize=8.0)
    ax1.set_xlabel("Slowest channel decay $d_{\\mathrm{slow}}$")
    ax1.set_ylabel("Subspace coupling weight $w$")
    ax1.set_title("(a) GDN-2 Lyapunov Phase Plane")
    ax1.text(3.5, 0.14, "Random / unaligned keys ($w=0$)\nstay $\\lambda_{10} < 0$ everywhere", fontsize=8.2, ha="center",
             color="#1e3a8a", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2563eb", alpha=0.88))
    ax1.annotate("4K-hidden / 64K-detonation\nband ($\\lambda_{10} \\in [0.0006, 0.009]$)",
                 xy=(5.5, 0.625), xytext=(1.2, 0.76),
                 arrowprops=dict(arrowstyle="->", color="#7c2d12", lw=1.2),
                 fontsize=8.0, fontweight="bold", color="#7c2d12",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fffbeb", ec="#d97706", alpha=0.92))

    # Panel (b): 64K Trajectories (log10 ||S||_F) + erank annotations
    trajs = p3l["trajectories_64k"]["trajectories"]
    styles = {
        "gdn2": ("GDN-2 (unstabilized)", "#dc2626", "-", 2.4),
        "beta_guard": ("β-Guard (η̄=0.183)", "#4f46e5", "-.", 1.8),
        "kda": ("KDA (scalar β)", "#0284c7", "--", 1.8),
        "dclip": ("D-Clip (d_eff=0.961)", "#ea580c", ":", 2.0),
        "stable": ("Stable GDN-2 (erank=6.6)", "#059669", "-", 2.4),
        "stable_no_rw": ("Stable w/o RW (MemT)", "#10b981", "--", 1.7),
    }
    for var, (label, col, ls, lw) in styles.items():
        pts = trajs[var]["checkpoints"]
        xs = [p["token"] / 1024.0 for p in pts]
        ys = [p["log10_norm"] for p in pts]
        ax2.plot(xs, ys, label=label, color=col, ls=ls, lw=lw)

    ax2.axhline(38.0, color="#7f1d1d", ls="--", lw=1.2, alpha=0.8)
    ax2.text(2.0, 39.8, "FP32 overflow ($3.4\\times 10^{38}$)", fontsize=8.0, color="#7f1d1d", fontweight="bold")
    ax2.axvline(4.0, color="#6b7280", ls=":", lw=1.1)
    ax2.annotate("4K train horizon:\n$\\|S\\|_F \\sim 10^5$ (hidden)\nyet erank=1.00!",
                 xy=(4.0, 5.03), xytext=(11.0, 14.0),
                 arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1),
                 fontsize=8.0, color="#991b1b", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#dc2626", alpha=0.9))

    ax2.set_xlabel("Sequence length (K tokens, $d_{\\mathrm{slow}}=0.999, w=0.625$)")
    ax2.set_ylabel("$\\log_{10} \\|S_t\\|_F$")
    ax2.set_title("(b) 4K Hidden vs 64K Detonation")
    ax2.set_xlim(0, 65)
    ax2.set_ylim(-2, 80)
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.94)
    ax2.grid(True, ls=":", alpha=0.45)

    # Panel (c): BF16/FP32 sqrt(1 - d^2) gradient singularity audit
    for dt_name, col, mk, label in [
        ("bf16", "#dc2626", "o", "Naive $\\sqrt{1-\\exp(2g)}$ (BF16)"),
        ("fp32", "#ea580c", "s", "Naive $\\sqrt{1-\\exp(2g)}$ (FP32)"),
    ]:
        rows = p3["grad_audit"]["decay_sqrt_1_minus_d2"][dt_name]
        xs = [r["abs_g"] for r in rows]
        # Plot gradient relative error or nan indicator cleanly: finite rel err vs NaN/inf marker
        rel_err = []
        nan_xs = []
        for r in rows:
            if not math.isfinite(r["naive_grad"]) or r["naive_val"] == 0.0:
                rel_err.append(1.5)
                nan_xs.append(r["abs_g"])
            else:
                re = abs(r["naive_grad"] - r["ref_grad"]) / max(abs(r["ref_grad"]), 1e-12)
                rel_err.append(max(min(re, 1.5), 1e-6))
        ax3.plot(xs, rel_err, color=col, marker=mk, markersize=3.5, lw=1.6, label=label)

    # Plot expm1 FP32 (accurate across all |g|)
    rows_fp32 = p3["grad_audit"]["decay_sqrt_1_minus_d2"]["fp32"]
    xs_ex = [r["abs_g"] for r in rows_fp32]
    rel_ex = [
        max(min(abs(r["expm1_grad"] - r["ref_grad"]) / max(abs(r["ref_grad"]), 1e-12), 1.5), 1e-8)
        for r in rows_fp32
    ]
    ax3.plot(xs_ex, rel_ex, color="#059669", marker="^", markersize=3.5, lw=2.0, label="$\\sqrt{-\\mathrm{expm1}(2g)}$ (FP32)")

    ax3.axvspan(1e-9, 1.93e-3, color="#fee2e2", alpha=0.4)
    ax3.axvline(1.93e-3, color="#dc2626", ls="--", lw=1.1)
    ax3.text(1.5e-5, 0.06, "BF16 truncates to 0\n& $\\nabla = -\\infty$ ($\\tau \\geq 359$)", fontsize=7.8,
             ha="center", color="#991b1b", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#fca5a5", alpha=0.92))
    ax3.axhline(1.0, color="#6b7280", ls=":", lw=1.0)
    ax3.text(2e-4, 2.15, "Failure / NaN / 100% error ceiling", fontsize=7.8, color="#4b5563", ha="center")

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.invert_xaxis()
    ax3.set_ylim(1e-8, 4.2)
    ax3.set_xlabel("Log-decay magnitude $|g_t|$ (slower $\\rightarrow$)")
    ax3.set_ylabel("Backward gradient relative error $|\\Delta\\nabla|/|$ref$|$")
    ax3.set_title("(c) $\\sqrt{1-d_t^2}$ Gradient Singularity Audit")
    ax3.legend(loc="lower left", fontsize=7.6, framealpha=0.94)
    ax3.grid(True, which="major", ls=":", alpha=0.45)

    save_clean(fig, "gdn2-lyapunov-numerics.png")


if __name__ == "__main__":
    plot_mechanism_write_phase()
    plot_lyapunov_numerics()
