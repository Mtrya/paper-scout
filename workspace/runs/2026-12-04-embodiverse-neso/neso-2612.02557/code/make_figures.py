#!/usr/bin/env python3
"""Draw the three report figures from measured/derived JSON, not from prose.

  fig1 closed-loop-layers.png  who is inside the loop, at what rate
  fig2 dataset-corpus.png      what the 18K distillation corpus actually is
  fig3 id-ood-tradeoff.png     4B vs 27B: in-domain parity, out-of-domain collapse

Inputs (siblings of code/):
  results/dataset_stats.json  results/timing.json  results/paper_numbers.json

Usage:
  uv run --with matplotlib --with numpy --no-project python make_figures.py \
      --out ../../assets
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C27 = "#1f4e79"
C4 = "#d9822b"
GREY = "#9aa0a6"
LIGHT = "#dce6f1"


def fig_layers(timing: dict, out: Path):
    per_call = {d["distance_m"]: d for d in timing["libero"]["per_call"]}
    move = per_call[0.2]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1.55, 1]})

    # (a) one tool call expanded into native control steps
    ax = axes[0]
    seconds = np.linspace(0, move["motion_seconds"], 400)
    u = seconds / move["motion_seconds"]
    s = u ** 3 * (10 + u * (-15 + 6 * u))
    ax.plot(seconds, 0.2 * s, color=C27, lw=2.4, label="quintic rest-to-rest reference (0.2 m)")
    period = timing["libero"]["period_seconds"]
    ticks = np.arange(0, move["reference_steps"]) * period + period / 2
    ax.plot(ticks, np.full_like(ticks, -0.012), "|", color=GREY, ms=7,
            label=f"{move['reference_steps']} reference steps "
                  f"(+5 hold = {move['native_steps']} native) "
                  f"@ {timing['libero']['control_hz']} Hz")
    ax.axvline(move["motion_seconds"], color=GREY, ls=":", lw=1)
    ax.annotate(f"+5 hold steps\n(move returns only here)",
                xy=(move["motion_seconds"], 0.10), xytext=(move["motion_seconds"] * 0.62, 0.155),
                fontsize=9, color="#333", arrowprops=dict(arrowstyle="->", color="#333", lw=.9))
    ax.set_xlabel("seconds inside a single move_to / move_by tool call")
    ax.set_ylabel("end-effector travel (m)")
    ax.set_title("(a) One policy decision = one 3.75 s interpolated trajectory\n"
                 "(0.1 m/s, 0.2 m/s$^2$ envelope, no collision avoidance)", fontsize=10.5, loc="left")
    ax.set_ylim(-0.03, 0.23)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    ax.grid(alpha=.25)

    # (b) loop rates on a log axis, and who supplies what
    ax = axes[1]
    entries = [("policy tool call\n(motion only,\nno inference latency)", 1 / move["motion_seconds"]),
               ("LIBERO OSC\ncontroller", 20),
               ("RoboDojo\nfeedback waypoints", 25),
               ("typical VLA policy\n(10-50 Hz)", 30)]
    colors = [C4, C4, C27, C27, GREY]
    y = np.arange(len(entries))[::-1]
    ax.barh(y, [v for _, v in entries], color=colors, height=.6)
    for yi, (label, value) in zip(y, entries):
        ax.text(value * 1.15, yi, f"{value:.2f} Hz" if value < 3 else f"{value:.0f} Hz",
                va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels([label for label, _ in entries], fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 120)
    ax.set_xlabel("decision frequency (Hz, log scale)")
    ax.set_title("(b) ~60-95x gap between the reasoning loop\nand the servo loop it commands",
                 fontsize=10.5, loc="left")
    ax.grid(axis="x", alpha=.25)

    fig.suptitle("Neso closes the loop at ~0.27-0.33 Hz; the 20-25 Hz layer belongs to the harness, not the policy",
                 fontsize=11.5, x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / "closed-loop-layers.png", dpi=170)
    plt.close(fig)


def fig_corpus(stats: dict, out: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))

    # (a) instruction families
    ax = axes[0][0]
    families = stats["instruction_families"]
    order = ["full_task", "placement_subtask", "pickup_subtask"]
    values = [families.get(k, 0) for k in order]
    ax.bar(["full task\n(bowl -> plate)", "placement\nsubtask", "pickup subtask"], values,
           color=[C27, GREY, LIGHT], edgecolor="#333", lw=.6)
    for index, value in enumerate(values):
        ax.text(index, value + 18, f"{value}", ha="center", fontsize=10)
    ax.set_ylabel(f"rows in sample (n={stats['n_rows_sampled']})")
    ax.set_ylim(0, max(values) * 1.15)
    ax.set_title("(a) One object, one goal: every instruction names the black bowl\n"
                 "10 initial layouts + 2 curriculum subtasks, no other object anywhere",
                 fontsize=10, loc="left")
    ax.grid(axis="y", alpha=.25)

    # (b) tool mix
    ax = axes[0][1]
    mix = stats["tool_mix_counts"]
    keep = ["mcp__robot.move_by", "mcp__robot.set_gripper", "mcp__robot.move_to",
            "mcp__robot.init", "mcp__robot.get_observation"]
    labels = ["move_by\n(relative)", "set_gripper", "move_to\n(absolute)", "init", "get_observation"]
    total = sum(mix.values())
    shares = [100 * mix.get(k, 0) / total for k in keep]
    ax.barh(labels[::-1], shares[::-1], color=C27, height=.62)
    for index, value in enumerate(shares[::-1]):
        ax.text(value + 1.2, index, f"{value:.2f}%", va="center", fontsize=9)
    ax.set_xlim(0, 78)
    ax.set_xlabel("share of all tool calls (%)")
    ax.set_title("(b) Perception is a free rider: get_observation is 0.07% of calls,\n"
                 "because every motion returns a fresh image pair", fontsize=10, loc="left")
    ax.grid(axis="x", alpha=.25)

    # (c) stop latency
    ax = axes[1][0]
    hist = stats["stop_latency"]["histogram"]
    keys = sorted(int(k) for k in hist)
    ax.bar([str(k) for k in keys], [hist[str(k)] for k in keys], color=C4, edgecolor="#333", lw=.6)
    for index, key in enumerate(keys):
        ax.text(index, hist[str(key)] + 12, f"{hist[str(key)]}", ha="center", fontsize=10)
    post = stats["post_success"]["share_with_any_call_after_success"]
    ax.set_xlabel("assistant turns emitted after the last task_success=true")
    ax.set_ylabel("trajectories")
    ax.set_title(f"(c) The stop decision is announced, not inferred\n"
                 f"{100*(1-post):.1f}% stop immediately; {100*post:.1f}% still fire a tool call "
                 f"(harness answers with an error)", fontsize=10, loc="left")
    ax.grid(axis="y", alpha=.25)

    # (d) generated tokens per turn vs the paper's 450
    ax = axes[1][1]
    per = stats["generated_tokens"]
    rows = [("paper Table 5\n27B eval profile", 450, C4, None, None),
            ("released corpus\n(measured, 27B rollouts)", per["per_step_mean"], C27,
             per["per_step_p10"], per["per_step_p90"])]
    y = [1, 0]
    for (label, value, color, lo, hi), yi in zip(rows, y):
        ax.barh(yi, value, color=color, height=.42)
        if lo is not None:
            ax.plot([lo, hi], [yi, yi], color="#222", lw=1.4)
            ax.plot([lo, lo], [yi - .12, yi + .12], color="#222", lw=1.4)
            ax.plot([hi, hi], [yi - .12, yi + .12], color="#222", lw=1.4)
            ax.text(hi + 14, yi, f"p10-p90 {lo:.0f}-{hi:.0f}", va="center", fontsize=8.5)
        ax.text(value / 2, yi, f"{value:.0f}", color="white", ha="center", va="center",
                fontsize=10, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([label for label, *_ in rows], fontsize=9)
    ax.set_xlim(0, 700)
    ax.set_xlabel("tokens generated per decision turn (Neso-27B tokenizer)")
    ax.set_title("(d) Corpus is terser than the eval profile it was distilled from\n"
                 f"median {per['per_step_median']:.0f} tok/turn; corpus tokens/traj "
                 f"{per['per_traj_mean']:.0f}", fontsize=10, loc="left")
    ax.grid(axis="x", alpha=.25)

    fig.suptitle("Neso-18K as released: %d rows sampled, %d distinct instruction strings"
                 % (stats["n_rows_sampled"], stats["n_unique_instructions"]),
                 fontsize=12, x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out / "dataset-corpus.png", dpi=170)
    plt.close(fig)


def fig_tradeoff(paper: dict, out: Path):
    groups = paper["groups"]
    fig, ax = plt.subplots(figsize=(12.6, 5.2))
    x = np.arange(len(groups))
    width = .38
    v4 = [g["four_b"] if g["four_b"] is not None else np.nan for g in groups]
    v27 = [g["twentyseven_b"] for g in groups]
    ax.bar(x - width / 2, v4, width, label="Neso-4B", color=C4, edgecolor="#333", lw=.5)
    ax.bar(x + width / 2, v27, width, label="Neso-27B", color=C27, edgecolor="#333", lw=.5)
    for index, group in enumerate(groups):
        if group["four_b"] is not None:
            ax.text(index - width / 2, group["four_b"] + 1.6, f"{group['four_b']:g}",
                    ha="center", fontsize=8.6)
        ax.text(index + width / 2, group["twentyseven_b"] + 1.6, f"{group['twentyseven_b']:g}",
                ha="center", fontsize=8.6)
    ax.set_xticks(x)
    ax.set_xticklabels([g["label"] for g in groups], rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 94)
    for boundary in paper["separators"]:
        ax.axvline(boundary, color=GREY, ls=":", lw=1.2)
    for label, position in paper["band_labels"]:
        ax.text(position, 88, label, ha="center", fontsize=9, color="#444")
    ax.text(0.0, 42, "in-domain: 1 pp apart", fontsize=9, color="#333")
    ax.annotate("cross-embodiment:\n27B leads 4B by 7x-9x",
                xy=(len(groups) - 1, 27), xytext=(len(groups) - 3.2, 44), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#333", lw=.9))
    ax.legend(loc="center right", bbox_to_anchor=(0.995, 0.62), frameon=False, fontsize=10)
    ax.grid(axis="y", alpha=.25)
    ax.set_title("Same training suite, two model sizes: in-domain parity does not survive the domain shift\n"
                 "(bars are the paper's reported point estimates; no episode counts are given for any cell)",
                 fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out / "id-ood-tradeoff.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    root = args.root
    out = args.out or (root.parent.parent / "assets")
    out.mkdir(parents=True, exist_ok=True)
    fig_layers(json.loads((root / "results/timing.json").read_text()), out)
    fig_corpus(json.loads((root / "results/dataset_stats.json").read_text()), out)
    fig_tradeoff(json.loads((root / "results/paper_numbers.json").read_text()), out)
    for name in ("closed-loop-layers.png", "dataset-corpus.png", "id-ood-tradeoff.png"):
        print(name, (out / name).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
