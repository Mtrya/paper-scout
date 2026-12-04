#!/usr/bin/env python3
"""Rebuild the first-decision prompt bundle from the cached Neso-18K pages.

Emits probe_first_turn.py: probe_template.py with BUNDLE injected. Each item is
the harness context of one episode *before its first decision*: the Codex
system prompt, the task instruction, the assistant's `init` tool call, and the
`init` tool response (environment_info + observation JSON + two image URLs).

Usage:
  python build_probe_bundle.py --cache ../../../../code/_cache/neso_rows
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

TASK_HINT = "black bowl"


def build(cache: Path, limit: int) -> dict:
    rows = []
    for path in sorted(glob.glob(str(cache / "*.json")))[:3]:
        data = json.loads(Path(path).read_text())
        rows.extend(entry["row"] for entry in data["rows"][:3])

    system, items = None, []
    for row in rows:
        messages = json.loads(row["messages"])
        system = system or messages[0]["content"]
        task = init_call = init_payload = None
        for message in messages[:6]:
            content = message.get("content")
            if message["role"] == "user" and isinstance(content, str) and TASK_HINT in content:
                task = content
            if message["role"] == "assistant" and init_call is None and message.get("tool_calls"):
                init_call = message["tool_calls"][0]["function"]
            if message["role"] == "tool" and init_call and init_payload is None:
                init_payload = "".join(part["text"] for part in content if part.get("type") == "text")
        # The dataset server hands out short-lived signed URLs.  Ship only the
        # object path: credentials do not belong in a tracked run packet.
        images = [urlunsplit(urlsplit(image["src"])._replace(query="", fragment=""))
                  for image in row["images"][:2]]
        if task and init_call and init_payload and len(images) == 2 and len(items) < limit:
            items.append({"id": row["id"], "task": task, "init_call": init_call,
                          "init_payload": init_payload[:4000], "images": images})
    if not items:
        raise SystemExit("no usable rows in cache; run dataset_scan.py with --cache-dir first")
    return {"system": system, "items": items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=7)
    parser.add_argument("--template", type=Path, default=Path(__file__).with_name("probe_template.py"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("probe_first_turn.py"))
    args = parser.parse_args()
    bundle = build(args.cache, args.limit)
    bundle["images_need_refresh"] = True
    template = args.template.read_text()
    args.out.write_text(template.replace("__BUNDLE__", json.dumps(bundle, ensure_ascii=False)))
    print(f"{len(bundle['items'])} items -> {args.out} ({args.out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
