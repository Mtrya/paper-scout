"""Plot Probe 1 (Multi-Timescale Recall & Telemetry) and Probe 2 (S_3 State Tracking b in [0,2])."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def plot_probe1() -> None:
    p1 = json.loads((ROOT / "probe1_results.json").read_text())
    summ = p1["summary"]
    T_tr = str(p1["config"]["T"])

    order = ["gdn2", "kda", "dclip", "beta_guard", "stable", "stable_no_rw", "stable_no_dr"]
    labels = ["GDN-2", "KDA", "D-Clip", "β-Guard", "Stable\nGDN-2", "Stable\nw/o RW\n(MemT)", "Stable\nw/o DR"]

    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    x = np.arange(len(order))
    w = 0.20

    # Panel (a): Short-lag & Long-lag recall at T_train and T=512
    s_tr = [summ[v][T_tr]["short_mean"] * 100 for v in order]
    l_tr = [summ[v][T_tr]["long_mean"] * 100 for v in order]
    s_512 = [summ[v]["512"]["short_mean"] * 100 for v in order]
    l_512 = [summ[v]["512"]["long_mean"] * 100 for v in order]

    ax1.bar(x - 1.5 * w, s_tr, width=w, color="#60a5fa", edgecolor="#1d4ed8", lw=0.7, label=f"Short-lag @T={T_tr}")
    ax1.bar(x - 0.5 * w, s_512, width=w, color="#2563eb", edgecolor="#1e3a8a", lw=0.7, label="Short-lag @T=512")
    ax1.bar(x + 0.5 * w, l_tr, width=w, color="#34d399", edgecolor="#047857", lw=0.7, label=f"Long-lag @T={T_tr}")
    ax1.bar(x + 1.5 * w, l_512, width=w, color="#059669", edgecolor="#064e3b", lw=0.7, label="Long-lag @T=512")

    # Scatter raw 3-seed points for long-lag @512 and @T_tr
    for xi, v in enumerate(order):
        for yv in summ[v][T_tr]["long_vals"]:
            ax1.scatter(xi + 0.5 * w, yv * 100, color="black", s=11, zorder=5, alpha=0.7)
        for yv in summ[v]["512"]["long_vals"]:
            ax1.scatter(xi + 1.5 * w, yv * 100, color="black", s=11, zorder=5, alpha=0.7)

    ax1.axhline(100.0 / 16.0, color="#9ca3af", ls="--", lw=1.0, label="Chance (6.25%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Associative Recall Accuracy (%)")
    ax1.set_title("(a) Multi-Timescale Recall & Length Extrapolation")
    ax1.legend(loc="upper right", fontsize=7.2, ncol=2, framealpha=0.94)
    ax1.grid(True, axis="y", ls=":", alpha=0.45)

    # Panel (b): Learned slow-channel write weight p_slow vs erase gate b_slow by role
    pers_b = [summ[v]["by_role"]["persistent"]["b_slow"] for v in order]
    pers_p = [summ[v]["by_role"]["persistent"]["p_slow"] for v in order]
    write_b = [summ[v]["by_role"]["write_stream"]["b_slow"] for v in order]

    w2 = 0.26
    ax2.bar(x - w2, pers_b, width=w2, color="#f59e0b", edgecolor="#92400e", lw=0.7, label="$\\bar{b}_{\\mathrm{slow}}$ (SAVE token)")
    ax2.bar(x, pers_p, width=w2, color="#10b981", edgecolor="#065f46", lw=0.7, label="$\\bar{p}_{\\mathrm{slow}}$ write strength")
    ax2.bar(x + w2, write_b, width=w2, color="#ef4444", edgecolor="#991b1b", lw=0.7, label="$\\bar{b}_{\\mathrm{slow}}$ (WRITE stream)")

    # Annotate D-Clip rate & beta-Guard eta cleanly left/below top legend
    dc_rate = summ["dclip"]["dclip_rate_by_band"][2] * 100
    bg_eta = summ["beta_guard"]["betaguard_mean_eta"]
    ax2.text(2.0, 1.03, f"Clipped {dc_rate:.0f}%", ha="center", va="bottom", fontsize=7.0, color="#9a3412", fontweight="bold")
    ax2.text(3.0, 1.11, f"$\\bar{{\\eta}}$={bg_eta:.2f}", ha="center", va="bottom", fontsize=7.0, color="#312e81", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylim(0, 1.38)
    ax2.set_ylabel("Slow-channel gate / write coeff. (0..1)")
    ax2.set_title("(b) Slow-Channel Gate Role Differentiation")
    ax2.legend(loc="upper right", fontsize=7.1, framealpha=0.95)
    ax2.grid(True, axis="y", ls=":", alpha=0.45)

    # Panel (c): Row energy by timescale band (Fast / Mid / Slow) + mean ||S||_F
    e_fast = [summ[v]["row_energy_by_band"][0] for v in order]
    e_mid = [summ[v]["row_energy_by_band"][1] for v in order]
    e_slow = [summ[v]["row_energy_by_band"][2] for v in order]
    frobs = [summ[v]["mean_frob"] for v in order]

    ax3.bar(x - w2, e_fast, width=w2, color="#93c5fd", edgecolor="#1e40af", lw=0.7, label="Fast band row $E$")
    ax3.bar(x, e_mid, width=w2, color="#a78bfa", edgecolor="#5b21b6", lw=0.7, label="Mid band row $E$")
    ax3.bar(x + w2, e_slow, width=w2, color="#fbbf24", edgecolor="#b45309", lw=0.7, label="Slow band row $E$")

    ax3t = ax3.twinx()
    ax3t.spines["top"].set_visible(False)
    ax3t.plot(x, frobs, color="#111827", marker="D", markersize=4.8, lw=1.6, label="Mean $\\|S_t\\|_F$ (right)")
    ax3t.set_ylabel("Mean state norm $\\|S_t\\|_F$", fontsize=9.0)
    ax3t.set_ylim(0, max(frobs) * 1.25)

    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.0)
    ax3.set_ylabel("Mean row energy $\\mathbb{E}[\\|S_{j,:}\\|_2^2]$")
    ax3.set_title("(c) Channel-Band Energy & State Norm")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3t.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.2, framealpha=0.94)
    ax3.grid(True, axis="y", ls=":", alpha=0.45)

    save_clean(fig, "gdn2-timescale-recall-probe.png")


def plot_probe2() -> None:
    p2 = json.loads((ROOT / "probe2_results.json").read_text())
    summ = p2["summary"]
    Ls = [64, 128, 512, 1024, 2048] if "64" in summ["gdn2_01"] else [128, 512, 1024, 2048]
    L_strs = [str(L) for L in Ls]

    arms = [
        ("gdn2_01", "GDN-2, $b_t \\in [0, 1]$", "#f97316", "--", "s"),
        ("gdn2_02", "GDN-2, $b_t \\in [0, 2]$", "#dc2626", "-", "o"),
        ("stable_01", "Stable GDN-2, $b_t \\in [0, 1]$", "#0284c7", "--", "^"),
        ("stable_02", "Stable GDN-2, $b_t \\in [0, 2]$", "#059669", "-", "D"),
        ("stable_no_rw_02", "Stable w/o RW (MemT), $b_t \\in [0, 2]$", "#7c3aed", "-.", "v"),
    ]
    if "stable_no_dr_02" in summ:
        arms.append(("stable_no_dr_02", "Stable w/o DR, $b_t \\in [0, 2]$", "#b45309", ":", "P"))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    fig.subplots_adjust(wspace=0.28)

    x_pos = np.arange(len(Ls))
    for arm_key, label, col, ls, mk in arms:
        means = [summ[arm_key][L]["acc_mean"] * 100 for L in L_strs]
        mins = [min(summ[arm_key][L]["acc_vals"]) * 100 for L in L_strs]
        maxs = [max(summ[arm_key][L]["acc_vals"]) * 100 for L in L_strs]
        ax1.plot(x_pos, means, color=col, ls=ls, marker=mk, markersize=6, lw=2.2, label=label)
        ax1.fill_between(x_pos, mins, maxs, color=col, alpha=0.14)

        def safe_f(val):
            return 1e10 if (val is None or not np.isfinite(val)) else float(val)

        frobs = [np.mean([safe_f(v) for v in summ[arm_key][L]["max_frob_vals"]]) for L in L_strs]
        f_mins = [min(safe_f(v) for v in summ[arm_key][L]["max_frob_vals"]) for L in L_strs]
        f_maxs = [max(safe_f(v) for v in summ[arm_key][L]["max_frob_vals"]) for L in L_strs]
        ax2.plot(x_pos, frobs, color=col, ls=ls, marker=mk, markersize=6, lw=2.2, label=label)
        ax2.fill_between(x_pos, f_mins, f_maxs, color=col, alpha=0.12)

    ax1.axhline(100.0 / 6.0, color="#9ca3af", ls=":", lw=1.2, label="Random chance (16.7%)")
    ax1.axhline(50.0, color="#6b7280", ls="--", lw=1.0, label="Parity ceiling w/o 3-cycles (50%)")
    ax1.axvline(0.45, color="#d1d5db", ls="-", lw=1.0)
    ax1.text(0.05, 6, f"Train\n($L={Ls[0]}$)", fontsize=8.0, color="#4b5563")
    ax1.text(2.1, 6, "Zero-shot length extrapolation $\\rightarrow$", fontsize=8.3, color="#374151")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{L}" for L in Ls])
    ax1.set_ylim(0, 106)
    ax1.set_xlabel("Evaluation sequence length $L$ ($S_3$ composition)")
    ax1.set_ylabel("All-position composition accuracy (%)")
    ax1.set_title("(a) $S_3$ State Tracking: $[0, 1]$ vs $[0, 2]$ Reflection Range")
    ax1.legend(loc="upper right", fontsize=7.5, framealpha=0.95)
    ax1.grid(True, ls=":", alpha=0.45)

    # Panel (b): unclipped max ||S_t||_F across lengths + annotate max ||A||_2 and b_p99 at L=2048
    g02_rho = summ["gdn2_02"]["2048"]["max_rho_A_mean"]
    s02_rho = summ["stable_02"]["2048"]["max_rho_A_mean"]
    s02_bp99 = summ["stable_02"]["2048"]["b_p99_mean"]
    g02_bp99 = summ["gdn2_02"]["2048"]["b_p99_mean"]
    ax2.set_yscale("log")
    ax2.set_ylim(15.0, 2e10)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{L}" for L in Ls])
    ax2.set_xlabel("Evaluation sequence length $L$")
    ax2.set_ylabel("Max state norm $\\max_t \\|S_t\\|_F$ (mean & min–max, log)")
    ax2.set_title("(b) State Norm Explosion vs Symmetric Bound")
    ax2.text(
        0.04, 0.56,
        f"@$L=2048$ (mean across 3 seeds):\n"
        f"• GDN-2 $[0,2]$: $\\max\\|A_t\\|_2={g02_rho:.3f}$, $b_{{99}}={g02_bp99:.2f}$\n"
        f"• Stable $[0,2]$: $\\max\\|A_t^{{\\mathrm{{sym}}}}\\|_2={s02_rho:.3f}$, $b_{{99}}={s02_bp99:.2f}$",
        transform=ax2.transAxes, va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#94a3b8", alpha=0.95),
    )
    ax2.legend(loc="upper left", fontsize=7.5, framealpha=0.95)
    ax2.grid(True, which="major", ls=":", alpha=0.45)

    save_clean(fig, "gdn2-state-tracking-02.png")


if __name__ == "__main__":
    if (ROOT / "probe1_results.json").exists():
        plot_probe1()
    if (ROOT / "probe2_results.json").exists():
        plot_probe2()
