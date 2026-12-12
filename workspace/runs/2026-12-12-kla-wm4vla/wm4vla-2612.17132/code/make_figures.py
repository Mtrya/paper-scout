#!/usr/bin/env python3
"""生成线程包全部报告图表，写入 runs/2026-12-12-kla-wm4vla/assets/。

图件清单：
  1. wm4vla-latency-ledger.png      Table 4 六级加速拆解（条形，标注两大头）
  2. wm4vla-phase-diagram.png       (B,E) 净收益相图 + 临界线 + 锚点
  3. wm4vla-direct-vs-rolling.png   误差曲线族 + 调度可行性
  4. wm4vla-slice-vbar.png          v̄ 切片五臂对比（物理单位）
约束：最长边 <=1600px，PNG optimize。
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ASSETS = HERE.parent.parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def save(fig, name: str):
    out = ASSETS / name
    fig.savefig(out, dpi=150)
    plt.close(fig)
    img = Image.open(out)
    w, h = img.size
    scale = max(w, h) / 1600
    if scale > 1:
        img = img.resize((int(w / scale), int(h / scale)), Image.LANCZOS)
    img.save(out, optimize=True)
    print(f"saved {out} ({img.size[0]}x{img.size[1]})")


# ---------------- 1. 延迟账本 ----------------
def fig_ledger():
    stages = [
        "Base world model",
        "+ No CFG",
        "+ DMD2 distill (1-step)",
        "+ LightVAE",
        "+ Full-graph compile",
        "+ Source-only encode",
        "+ Selective decode",
    ]
    lat = [4178.7, 2259.7, 127.4, 96.2, 42.9, 34.9, 31.3]
    psnr = [34.43, 34.66, 35.13, 37.34, 37.33, 37.33, 37.33]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    colors = ["#9aa5b1"] + ["#4a90d9"] * 6
    bars = ax.bar(range(len(stages)), lat, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("image-to-image latency (ms, log scale)")
    ax.set_title("WM4VLA acceleration ledger (RTX 4090, Table 4): 4178.7 -> 31.3 ms (133.5x), PSNR 34.43 -> 37.33 dB")
    for i, (b, v, p) in enumerate(zip(bars, lat, psnr)):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:g}", ha="center", fontsize=9)
        ax.text(b.get_x() + b.get_width() / 2, 12, f"PSNR\n{p:.2f}", ha="center", fontsize=8, color="#333333")
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(8, 6000)
    ax.axhline(63.7, color="#d9534f", linestyle="--", linewidth=1.2)
    ax.text(6.4, 70, "VLA latency 63.7 ms\n(horizon budget)", color="#d9534f", fontsize=9, ha="right")
    ax.annotate("DMD2: 17.7x", xy=(2, 127.4), xytext=(2.6, 500),
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8), fontsize=9)
    ax.annotate("compile: 2.2x", xy=(4, 42.9), xytext=(4.6, 200),
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8), fontsize=9)
    fig.tight_layout()
    save(fig, "wm4vla-latency-ledger.png")


# ---------------- 2. 相图 ----------------
def fig_phase():
    rows = list(csv.DictReader(open(RESULTS / "probe1_phase_BE.csv")))
    Bs = sorted({float(r["B"]) for r in rows})
    Es = sorted({float(r["E"]) for r in rows})
    Z = np.full((len(Es), len(Bs)), np.nan)
    for r in rows:
        Z[Es.index(float(r["E"])), Bs.index(float(r["B"]))] = float(r["diff_forecast_minus_stale"])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    im = ax.pcolormesh(Bs, Es, Z, cmap="RdBu_r", vmin=-1, vmax=1, shading="nearest")
    cs = ax.contour(Bs, Es, Z, levels=[0.0], colors="black", linewidths=2)
    ax.clabel(cs, fmt={0.0: "F=S critical line"}, fontsize=9)
    cbar = fig.colorbar(im, ax=ax, label="solve rate: forecast - stale")
    # 锚点（玩具单位下的示意位置）
    ax.plot([0], [0.18], marker="*", markersize=16, color="#1a7f37", mec="black")
    ax.annotate("Meta-World Easy d=3\n(B~0, small E: borderline)", xy=(0, 0.18), xytext=(0.7, 0.12),
                fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.plot([10], [0.18], marker="*", markersize=16, color="#1a7f37", mec="black")
    ax.annotate("conveyor / Kinetix\n(B>>1: forecast wins)", xy=(8, 0.18), xytext=(5.4, 0.35),
                fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("B = h·v̄ / r   (staleness bias / task tolerance)")
    ax.set_ylabel("E = ε(h) / r   (forecast noise / task tolerance)")
    ax.set_title("Net-benefit phase diagram (h=5, 200-seed toy): red = forecasting loses to stale frames")
    ax.text(0.15, 1.75, "REVERSAL ZONE\nstale frames beat forecasts\n(Meta-World Easy d=3,4 signature)", fontsize=9,
            color="#7a0b0b", ha="left", va="center")
    ax.text(5.6, 1.75, "FORECAST ZONE\nB > 1: staleness fatal,\nforecasting wins at every E", fontsize=9,
            color="#0b3d7a", ha="left", va="center")
    fig.tight_layout()
    save(fig, "wm4vla-phase-diagram.png")


# ---------------- 3. 直接 vs 滚动 ----------------
def fig_direct_rolling():
    rows = list(csv.DictReader(open(RESULTS / "probe2_error_curves.csv")))
    h = np.array([int(r["h"]) for r in rows])
    direct = np.array([float(r["rms_direct_mc"]) for r in rows])
    rolling = np.array([float(r["rms_rolling_mc"]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    ax.plot(h, direct / P_KAPPA, "o-", label="direct h-step (κ·h^α, α=0.147)")
    ax.plot(h, rolling / P_KAPPA, "s-", label="rolling h×1-step (κ·√h, MC)")
    ax.set_xlabel("forecast horizon h")
    ax.set_ylabel("RMS error (units of κ)")
    ax.set_title("Error growth: direct vs rolling\n(same one-step quality at h=1)")
    ax.legend(fontsize=9)
    ax = axes[1]
    dt, dvla, step = 50.0, 107.0, 31.3
    hh = np.linspace(1, 12, 200)
    ax.plot(hh, hh * dt, "-", color="black", label="budget h·Δt (Δt=50ms)")
    ax.plot(hh, np.full_like(hh, dvla + step), "--", color="#1a7f37",
            label="direct: δ_VLA+δ_WM = 138.3ms (const)")
    ax.plot(hh, dvla + hh * step, "--", color="#d9534f",
            label="rolling: δ_VLA + h·δ_step")
    ax.axvline(3, color="#1a7f37", linestyle=":", linewidth=1)
    ax.axvline(6, color="#d9534f", linestyle=":", linewidth=1)
    ax.text(3.1, 260, "direct h_min=3", color="#1a7f37", fontsize=9)
    ax.text(6.1, 380, "rolling h_min=6", color="#d9534f", fontsize=9)
    ax.set_xlabel("forecast horizon h")
    ax.set_ylabel("latency (ms)")
    ax.set_title("Schedule feasibility (real robot: Δt=50ms, δ_VLA=107ms)\nrolling δ_WM grows with h -> self-reinforcing horizon loop")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "wm4vla-direct-vs-rolling.png")


P_KAPPA = 0.0714  # kappa，用于归一（与 probe1 一致）


# ---------------- 4. v̄ 切片 ----------------
def fig_slice():
    rows = list(csv.DictReader(open(RESULTS / "probe1_slice_vbar.csv")))
    arms = ["oracle", "stale", "forecast", "stale_extrap", "sync_stall"]
    labels = {
        "oracle": "oracle (true o_t)",
        "stale": "stale o_{t-h} (Naive Async)",
        "forecast": "WM4VLA forecast",
        "stale_extrap": "stale + velocity extrap",
        "sync_stall": "sync (fresh obs, stalls)",
    }
    colors = {"oracle": "#333333", "stale": "#d9534f", "forecast": "#1a7f37",
              "stale_extrap": "#8e44ad", "sync_stall": "#f0ad4e"}
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for arm in arms:
        pts = sorted((float(r["vbar"]), float(r["solve_rate"])) for r in rows if r["arm"] == arm)
        v = [p[0] for p in pts]
        s = [p[1] for p in pts]
        ax.plot(v, s, "o-", markersize=4, label=labels[arm], color=colors[arm])
    ax.set_xlabel("scene speed v̄ (units/step)   [h=5, r=0.5, deterministic ball]")
    ax.set_ylabel("solve rate (dwell >= 12 steps within r)")
    ax.set_title("Staleness vs forecasting along scene speed: critical line at h·v̄ = r (v̄≈0.1)")
    ax.legend(fontsize=9, loc="center right")
    ax.set_ylim(-0.05, 1.1)
    fig.tight_layout()
    save(fig, "wm4vla-slice-vbar.png")


if __name__ == "__main__":
    fig_ledger()
    fig_phase()
    fig_direct_rolling()
    fig_slice()
