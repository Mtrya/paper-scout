#!/usr/bin/env python3
"""Scan the public Neso-18K dataset through the HF datasets-server rows API.

Answers four questions with countable evidence, without downloading the 45 GB
parquet shards:

  1. instruction diversity  -- how many distinct task sentences does the
     distillation corpus actually contain?
  2. per-trajectory shape    -- turns, tool-call mix, images, generated tokens;
     compared against the paper's Table 5 (27B: 450 tok/step, 42,001 tok/traj,
     42 steps).
  3. stop latency            -- how many turns lie between the last
     `task_success: true` on the wire and the end of the trajectory, i.e. was
     the stop decision made by the model or announced by the judge?
  4. success integrity       -- does every row really contain a
     `task_success: true`, and how often does a success flip back to false?

Usage:
  uv run --with requests --with tokenizers --no-project \
      python dataset_scan.py --n 400 --out stats.json --csv rows.csv

Rows are sampled at a fixed stride over the whole split; the API returns at
most 100 rows per request.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import os
import statistics
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict

DATASET = "molinx-ai/Neso-18K"
ROWS_API = "https://datasets-server.huggingface.co/rows"
TOKENIZER_REPO = "molinx-ai/Neso-27B"

# The corpus mixes several harness phrasings of the same instruction
# ("You are assigned this robot task:", "Objective:", "Goal:", "Task objective:",
# "Your goal is:", "## Task", "The configured `robot` MCP server ...",
# "Connect to the configured MCP server ...").  Rather than keying on any one
# template, pull the sentence that names the black bowl.
TASK_SENTENCE = re.compile(r"(pick up the black bowl[^\n]*|place the black bowl[^\n]*)", re.I)
# A tool message wraps the MCP payload as "Wall time: ...\nOutput:\n{json}".
OUTPUT_MARKER = "Output:\n"


def fetch(url: str, tries: int = 5) -> dict:
    last = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return json.loads(response.read().decode())
        except Exception as exc:  # noqa: BLE001 - transient network failures
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"rows API failed after {tries} tries: {last}")


def fetch_page(offset: int, length: int, cache_dir=None) -> dict:
    """Fetch one window; cache the raw pages so reruns cost nothing."""
    if cache_dir is not None:
        cached = cache_dir / f"{offset:06d}-{length}.json"
        if cached.exists():
            return json.loads(cached.read_text())
    query = urllib.parse.urlencode(
        {"dataset": DATASET, "config": "default", "split": "train",
         "offset": offset, "length": length}
    )
    page = fetch(f"{ROWS_API}?{query}")
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{offset:06d}-{length}.json").write_text(json.dumps(page))
    return page


def tool_payload(message: dict) -> dict | None:
    """Extract the JSON object a tool message carries, if any."""
    for part in content_parts(message):
        if not isinstance(part, dict) or part.get("type") != "text":
            continue
        text = part.get("text") or ""
        if OUTPUT_MARKER in text:
            text = text.split(OUTPUT_MARKER, 1)[1]
        text = text.strip()
        if not text.startswith("{"):
            continue
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None
    return None


def content_parts(message: dict) -> list:
    content = message.get("content")
    return content if isinstance(content, list) else []


def count_images(message: dict) -> int:
    return sum(1 for part in content_parts(message) if isinstance(part, dict) and part.get("type") == "image")


def generated_text(message: dict):
    """All text the policy itself emits in one assistant turn."""
    pieces = [message.get("reasoning_content") or "", message.get("content") or ""]
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        pieces.append(str(fn.get("name") or ""))
        arguments = fn.get("arguments")
        pieces.append(arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False))
    return "\n".join(pieces)


def analyse_row(row: dict, tokenizer=None) -> dict:
    messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
    record = {
        "id": row["id"],
        "n_messages": len(messages),
        "n_images": len(row.get("images") or []),
        "n_images_in_messages": sum(count_images(m) for m in messages),
        "n_assistant": 0,
        "n_tool": 0,
        "n_tool_calls": 0,
        "tool_names": Counter(),
        "n_get_observation": 0,
        "reasoning_chars": [],
        "generated_chars": [],
        "generated_tokens": None,
        "success_sequence": [],
        "task_success_seen": False,
        "success_rises": 0,
        "success_falls": 0,
        "last_true_index": None,
        "stop_latency_turns": None,
        "post_success_tool_calls": 0,
        "instruction": None,
        "final_text": None,
        "gripper_closes": 0,
        "gripper_opens": 0,
        "first_tool": None,
    }
    success_turns = []  # absolute message indices carrying a task_success verdict
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "user" and isinstance(message.get("content"), str):
            match = TASK_SENTENCE.search(message["content"])
            if match:
                sentence = match.group(1).strip().rstrip(".")
                record["instruction"] = sentence
        elif role == "assistant":
            record["n_assistant"] += 1
            calls = message.get("tool_calls") or []
            record["n_tool_calls"] += len(calls)
            for call in calls:
                name = (call.get("function") or {}).get("name") or ""
                record["tool_names"][name] += 1
                if record["first_tool"] is None:
                    record["first_tool"] = name
                arguments = (call.get("function") or {}).get("arguments") or "{}"
                try:
                    parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
                except json.JSONDecodeError:
                    parsed = {}
                command = parsed.get("gripper")
                if name.endswith("set_gripper"):
                    if command == "close":
                        record["gripper_closes"] += 1
                    elif command == "open":
                        record["gripper_opens"] += 1
            text = generated_text(message)
            record["reasoning_chars"].append(len(message.get("reasoning_content") or ""))
            record["generated_chars"].append(len(text))
            if tokenizer is not None:
                record["generated_tokens"] = (record["generated_tokens"] or 0) + len(
                    tokenizer.encode(text, add_special_tokens=False).ids)
            if not calls and (message.get("content") or "").strip():
                record["final_text"] = (message.get("content") or "").strip()[:400]
        elif role == "tool":
            record["n_tool"] += 1
            payload = tool_payload(message)
            if isinstance(payload, dict) and "task_success" in payload:
                success = bool(payload["task_success"])
                record["success_sequence"].append(success)
                record["task_success_seen"] = True
                success_turns.append(index)
                if success:
                    record["last_true_index"] = len(record["success_sequence"]) - 1
                if payload.get("observation", {}).get("images"):
                    pass
                if "feedback" in payload:
                    record["has_pose_feedback"] = True
            elif payload is not None and "observation" in payload:
                record["n_get_observation"] += 1
    # rising / falling edges on the per-action success line
    seq = record["success_sequence"]
    for previous, current in zip(seq, seq[1:]):
        if current and not previous:
            record["success_rises"] += 1
        if previous and not current:
            record["success_falls"] += 1
    if success_turns:
        record["stop_latency_turns"] = len(messages) - 1 - success_turns[-1]
        # absolute index of the last action turn = last message carrying task_success
        record["last_success_message_index"] = success_turns[-1]
    if success_turns:
        after = messages[success_turns[-1] + 1:]
        record["stop_latency_turns"] = sum(1 for m in after if m.get("role") == "assistant")
        record["post_success_tool_calls"] = sum(len(m.get("tool_calls") or [])
                                                for m in after if m.get("role") == "assistant")
    record["tool_names"] = dict(record["tool_names"])
    return record


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarise(records, tokenizer_available: bool) -> dict:
    n = len(records)
    turns = [r["n_assistant"] for r in records]
    actions = [r["n_tool_calls"] for r in records]
    instruction_counts = Counter(r["instruction"] for r in records)
    tool_totals = Counter()
    for record in records:
        tool_totals.update(record["tool_names"])
    total_calls = sum(tool_totals.values()) or 1
    latencies = [r["stop_latency_turns"] for r in records if r["stop_latency_turns"] is not None]
    regrasp = [r["gripper_closes"] for r in records]
    per_step_tokens = []
    per_traj_tokens = []
    for record in records:
        if record["generated_tokens"]:
            per_traj_tokens.append(record["generated_tokens"])
            if record["n_assistant"]:
                per_step_tokens.append(record["generated_tokens"] / record["n_assistant"])
    return {
        "n_rows_sampled": n,
        "n_unique_instructions": len(instruction_counts),
        "instruction_families": dict(Counter(
            "full_task" if "place it on the plate" in (text or "") else
            "placement_subtask" if (text or "").lower().startswith("place the black bowl") else
            "pickup_subtask" for text in (r["instruction"] for r in records))),
        "instruction_counts": dict(instruction_counts.most_common()),
        "turns": {"mean": statistics.fmean(turns) if turns else None,
                  "median": statistics.median(turns) if turns else None,
                  "p10": percentile(turns, .1), "p90": percentile(turns, .9),
                  "min": min(turns) if turns else None, "max": max(turns) if turns else None},
        "action_calls": {"mean": statistics.fmean(actions) if actions else None,
                         "median": statistics.median(actions) if actions else None,
                         "p10": percentile(actions, .1), "p90": percentile(actions, .9)},
        "tool_mix_share": {name: count / total_calls for name, count in tool_totals.most_common()},
        "tool_mix_counts": dict(tool_totals),
        "images_per_trajectory": {"mean": statistics.fmean(r["n_images"] for r in records),
                                  "min": min(r["n_images"] for r in records),
                                  "max": max(r["n_images"] for r in records)},
        "stop_latency": {
            "n_with_success": len(latencies),
            "fraction_with_success": len(latencies) / n,
            "mean_turns_after_last_true": statistics.fmean(latencies) if latencies else None,
            "histogram": dict(sorted(Counter(latencies).items())),
            "fraction_latency_le_1": sum(1 for v in latencies if v <= 1) / len(latencies) if latencies else None,
            "latency_definition": "assistant turns emitted after the last tool result carrying "
                                  "task_success=true",
        },
        "success_integrity": {
            "rows_with_any_true": sum(1 for r in records if r["last_true_index"] is not None),
            "rows_without_any_true": sum(1 for r in records if r["last_true_index"] is None),
            "trajectories_with_success_regression": sum(1 for r in records if r["success_falls"] > 0),
            "total_success_falls": sum(r["success_falls"] for r in records),
            "total_success_rises": sum(r["success_rises"] for r in records),
            "rows_with_pose_feedback": sum(1 for r in records if r.get("has_pose_feedback")),
        },
        "post_success": {
            "mean_tool_calls_after_success": statistics.fmean(
                r.get("post_success_tool_calls", 0) for r in records),
            "rows_with_any_call_after_success": sum(1 for r in records
                                                    if r.get("post_success_tool_calls")),
            "share_with_any_call_after_success": sum(1 for r in records
                                                     if r.get("post_success_tool_calls")) / n,
        },
        "gripper": {
            "mean_closes": statistics.fmean(r["gripper_closes"] for r in records),
            "mean_opens": statistics.fmean(r["gripper_opens"] for r in records),
            "rows_with_ge2_closes": sum(1 for r in records if r["gripper_closes"] >= 2),
            "share_with_ge2_closes": sum(1 for r in records if r["gripper_closes"] >= 2) / n,
            "rows_with_ge3_closes": sum(1 for r in records if r["gripper_closes"] >= 3),
            "share_with_ge3_closes": sum(1 for r in records if r["gripper_closes"] >= 3) / n,
            "rows_with_zero_close": sum(1 for r in records if r["gripper_closes"] == 0),
        },
        "generated_tokens": None if not tokenizer_available else {
            "per_step_mean": statistics.fmean(per_step_tokens) if per_step_tokens else None,
            "per_step_median": statistics.median(per_step_tokens) if per_step_tokens else None,
            "per_traj_mean": statistics.fmean(per_traj_tokens) if per_traj_tokens else None,
            "per_traj_median": statistics.median(per_traj_tokens) if per_traj_tokens else None,
            "per_traj_p90": percentile(per_traj_tokens, .9),
            "per_step_p10": percentile(per_step_tokens, .1),
            "per_step_p90": percentile(per_step_tokens, .9),
            "n_tokenized": len(per_traj_tokens),
            "note": "token counts cover reasoning + visible text + tool name/arguments per "
                    "assistant turn, tokenised with the Neso-27B tokenizer.json; they are "
                    "lower bounds for the paper's number because tool results and prompts "
                    "are excluded, as is the paper's masked non-policy context.",
        },
        "final_message_style": {
            "declares_task_complete": sum(1 for r in records
                                          if (r["final_text"] or "").lower().startswith(("task complete", "task is complete", "the task is complete"))),
            "n_with_final_text": sum(1 for r in records if r["final_text"]),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=30,
                        help="number of contiguous 100-row windows fetched across the split")
    parser.add_argument("--window", type=int, default=40,
                        help="rows per request; the rows API refuses large windows because "
                             "each row references ~66 images (300 MB scan limit)")
    parser.add_argument("--out", type=__import__("pathlib").Path, required=True)
    parser.add_argument("--csv", type=__import__("pathlib").Path, default=None)
    parser.add_argument("--cache-dir", type=__import__("pathlib").Path, default=None,
                        help="keep raw pages outside the run packet; reruns read them back")
    parser.add_argument("--tokenizer", default=None,
                        help="path to a local tokenizer.json; skipped when absent")
    args = parser.parse_args()

    tokenizer = None
    if args.tokenizer and os.path.exists(args.tokenizer):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(args.tokenizer)

    total = fetch_page(0, 1, args.cache_dir)["num_rows_total"]
    starts = []
    span = max(1, (total - args.window) // max(1, args.windows - 1))
    for index in range(args.windows):
        starts.append(min(total - args.window, index * span))
    print(f"dataset rows={total} windows={len(starts)} window={args.window}", flush=True)

    records = []
    for start in starts:
        page = fetch_page(start, args.window, args.cache_dir)["rows"]
        for entry in page:
            records.append(analyse_row(entry["row"], tokenizer))
        print(f"window {start}: collected {len(records)}", flush=True)

    stats = summarise(records, tokenizer is not None)
    stats["sampling"] = {"total_rows": total, "windows": starts, "window_size": args.window}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: stats[k] for k in ("n_rows_sampled", "n_unique_instructions", "turns",
                                           "action_calls", "stop_latency", "success_integrity")},
                     indent=2, ensure_ascii=False))

    if args.csv:
        import csv
        with args.csv.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "instruction", "n_assistant", "n_tool_calls", "n_images",
                             "tool_names", "last_true_index", "stop_latency_turns",
                             "success_rises", "success_falls", "gripper_closes",
                             "generated_tokens", "final_text"])
            for record in records:
                writer.writerow([record["id"], record["instruction"], record["n_assistant"],
                                 record["n_tool_calls"], record["n_images"],
                                 json.dumps(record["tool_names"]), record["last_true_index"],
                                 record["stop_latency_turns"], record["success_rises"],
                                 record["success_falls"], record["gripper_closes"],
                                 record["generated_tokens"], record["final_text"]])


if __name__ == "__main__":
    main()
