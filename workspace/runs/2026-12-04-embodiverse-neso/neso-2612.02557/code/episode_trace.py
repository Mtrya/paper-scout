#!/usr/bin/env python3
"""Plot one real successful trajectory (default sft-000001) from Neso-18K.

Everything plotted is measured: the end-effector z height and the gripper
opening come from the observation JSON inside each tool response, the success
flag is the `task_success` boolean the harness put on the wire, and the action
type comes from the assistant's tool call. Nothing is reconstructed from the
reward code.

Usage:
  uv run --with matplotlib --with numpy --no-project python episode_trace.py \
      --cache ../../../../code/_cache/neso_rows --id sft-000001 \
      --out ../../assets/episode-trace.png --json results/episode_trace.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

C_Z = "#1f4e79"
C_G = "#d9822b"
C_OK = "#2e7d32"
C_BAD = "#b3261e"


def load_row(cache: Path, row_id: str) -> dict:
    for path in sorted(glob.glob(str(cache / "*.json"))):
        for entry in json.loads(Path(path).read_text())["rows"]:
            if entry["row"]["id"] == row_id:
                return entry["row"]
    raise SystemExit(f"{row_id} not in cache")


def parse(row: dict) -> list[dict]:
    messages = json.loads(row["messages"])
    turns, pending = [], None
    for message in messages:
        if message["role"] == "assistant":
            calls = message.get("tool_calls") or []
            pending = calls[0]["function"] if calls else None
        elif message["role"] == "tool" and pending is not None:
            text = "".join(part["text"] for part in message["content"] if part.get("type") == "text")
            payload = json.loads(text.split("Output:\n", 1)[-1])
            state = payload.get("observation", {}).get("state", {})
            arguments = pending.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments) if arguments.strip() else {}
            turns.append({
                "turn": len(turns) + 1,
                "tool": pending["name"].replace("mcp__robot.", ""),
                "arguments": arguments,
                "z": state.get("eef_position", [None, None, None])[2],
                "gripper": state.get("gripper"),
                "task_success": payload.get("task_success"),
                "reasoning": (message.get("reasoning_content") or "").strip(),
                "text": message["content"] if isinstance(message.get("content"), str) else "",
            })
            pending = None
    return turns


def plot(turns: list[dict], out: Path, row_id: str):
    xs = [turn["turn"] for turn in turns]
    z = [turn["z"] for turn in turns]
    # dataset stores a normalized aperture; LIBERO's fully open is 0.079 m
    grip = [None if turn["gripper"] is None else turn["gripper"] * 1000 for turn in turns]

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12.6, 6.4), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(xs, z, color=C_Z, lw=1.8, marker="o", ms=3.4, label="measured EEF height z (m)")
    ax.set_ylabel("end-effector z (m)")
    ax.set_ylim(-0.01, 0.37)
    ax.grid(alpha=.22)

    axg = ax.twinx()
    axg.plot(xs, grip, color=C_G, lw=1.3, ls="--", marker="s", ms=2.6,
             label="measured gripper opening (mm)")
    axg.set_ylabel("gripper opening (mm)", color=C_G)
    axg.tick_params(axis="y", colors=C_G)
    axg.set_ylim(-3, 95)

    for turn in turns:
        if turn["tool"] == "set_gripper":
            closing = (turn["arguments"] or {}).get("gripper") == "close"
            ax.annotate("▲ close" if closing else "▼ open",
                        xy=(turn["turn"], turn["z"]),
                        xytext=(0, 16 if closing else -26), textcoords="offset points",
                        ha="center", fontsize=7.6, color=C_BAD if not closing else C_OK)

    closes = [t["turn"] for t in turns if t["tool"] == "set_gripper" and (t["arguments"] or {}).get("gripper") == "close"]
    opens = [t["turn"] for t in turns if t["tool"] == "set_gripper" and (t["arguments"] or {}).get("gripper") == "open"]
    success_turn = next((t["turn"] for t in turns if t["task_success"]), None)
    last = turns[-1]["turn"]
    bands = []
    if len(closes) >= 1:
        bands.append((1, closes[0], "1 approach → grasp → lift"))
    if len(opens) >= 1 and closes:
        bands.append((closes[0], opens[0], "2 carry to plate"))
        bands.append((opens[0], closes[1] if len(closes) > 1 else last,
                      "3 release #1 (too low)"))
    if len(closes) >= 2 and len(opens) >= 2:
        bands.append((closes[1], opens[1], "4 attempt 2"))
    if len(opens) >= 2:
        bands.append((opens[1], last, "5 attempt 3 → success"))
    for index, (start, stop, label) in enumerate(bands):
        ax.axvspan(start - .5, stop + .5, color="#f2f4f7" if index % 2 == 0 else "#e6ecf6", zorder=0)
        ax.text((start + stop) / 2, 0.352 - 0.018 * (index % 2), label, ha="center",
                fontsize=7.2, color="#444")

    if success_turn:
        for axis in (ax, ax2):
            axis.axvline(success_turn - .5, color=C_OK, lw=1.6, ls=":")
        ax.annotate("task_success flips true\nwhile the gripper is still closed",
                    xy=(success_turn - .5, 0.03), xytext=(success_turn - 11.5, 0.145),
                    fontsize=7.6, color=C_OK,
                    arrowprops=dict(arrowstyle="->", color=C_OK, lw=.8))

    moves = [turn for turn in turns
             if turn["tool"] in ("move_to", "move_by") and turn["z"] is not None
             and isinstance(turn["arguments"], dict) and turn["arguments"].get("eef_position")]
    # only a measured height *above* the commanded one is evidence that contact
    # stopped the descent; a lower reading is a different phenomenon.
    blocked = max((turn for turn in moves
                   if turn["z"] - turn["arguments"]["eef_position"][2] > 0.008),
                  key=lambda turn: turn["z"] - turn["arguments"]["eef_position"][2],
                  default=None)
    if blocked:
        commanded = blocked["arguments"]["eef_position"]
        ax.annotate(f"commanded z={commanded[2]:.3f} m\nmeasured  z={blocked['z']:.3f} m\ncontact stops the descent",
                    xy=(blocked["turn"], blocked["z"]), xytext=(blocked["turn"] - 12, 0.255),
                    fontsize=7.8, color="#333",
                    arrowprops=dict(arrowstyle="->", color="#333", lw=.8))

    ax2.bar(xs, [1 if turn["task_success"] else 0 for turn in turns], width=.7,
            color=[C_OK if turn["task_success"] else "#c9ced6" for turn in turns])
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["false", "true"])
    ax2.set_ylabel("task_success")
    ax2.set_xlabel("tool call (one per assistant turn)")
    ax2.set_ylim(0, 1.4)

    ax.set_title(f"{row_id}: pick up the black bowl on the ramekin and place it on the plate\n"
                 "34 assistant turns, 33 tool calls, 3 grasp closes, 2 failed releases, one judge flip at the end",
                 fontsize=10.6, loc="left")
    handles = ax.get_legend_handles_labels()[0] + axg.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + axg.get_legend_handles_labels()[1]
    ax.legend(handles, labels, loc="lower left", fontsize=8.4, frameon=True, framealpha=.85)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--id", default="sft-000001")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    turns = parse(load_row(args.cache, args.id))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(turns, args.out, args.id)
    if args.json:
        args.json.write_text(json.dumps(turns, indent=1, ensure_ascii=False) + "\n")
    print(f"{args.id}: {len(turns)} turns, closes={sum(1 for t in turns if t['tool']=='set_gripper' and t['arguments'].get('gripper')=='close')}, "
          f"opens={sum(1 for t in turns if t['tool']=='set_gripper' and t['arguments'].get('gripper')=='open')}, "
          f"success_turn={next((t['turn'] for t in turns if t['task_success']), None)} -> {args.out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
