# -*- coding: utf-8 -*-
"""First-decision probe: Neso-4B vs the bare Qwen3.5-4B base, same harness prompt.

Runs on a single Colab GPU. Reconstructs the harness context of one LIBERO
episode from Neso-18K (system prompt + task + the `init` tool call + its tool
response carrying two 256x256 views), then asks each model for its first
decision and scores the raw output for protocol conformance.

BUNDLE is injected at build time from 7 real dataset rows; images are fetched
from the dataset-server signed URLs inside the VM.

Question it answers: when a model emits nothing usable, is it because the
harness protocol was never learned (format failure) or because the motion is
beyond it (control failure)?
"""
import json
import re
import sys
import time

BUNDLE = __BUNDLE__

TOOLS = [
    {"type": "function", "function": {
        "name": "mcp__robot.init", "description": "Initialise the episode; returns environment_info and the first observation.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "mcp__robot.get_observation",
        "description": "Read the current measured state and camera images without moving.",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "mcp__robot.move_by",
        "description": "Relative end-effector pose target from the measured entry pose; returns task_success and an observation.",
        "parameters": {"type": "object", "properties": {
            "eef_position_delta": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "eef_rotation_delta_deg": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "mcp__robot.move_to",
        "description": "Absolute end-effector pose target in the declared frame; returns task_success and an observation.",
        "parameters": {"type": "object", "properties": {
            "eef_position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "eef_rotation_deg": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "mcp__robot.set_gripper", "description": "Open or close the gripper while holding the current pose.",
        "parameters": {"type": "object", "properties": {"gripper": {"type": "string", "enum": ["open", "close"]}},
                       "required": ["gripper"]}}},
]

MODELS = ["molinx-ai/Neso-4B", "Qwen/Qwen3.5-4B"]
ROBOT_TOOLS = {"mcp__robot." + name for name in
               ("init", "get_observation", "get_environment_info", "move_by", "move_to", "set_gripper")}


def fetch_images(item):
    import requests
    from io import BytesIO
    from PIL import Image
    images, session = [], requests.Session()
    for url in item["images"]:
        if "Signature=" not in url:
            raise RuntimeError(
                "image URL carries no signature: rebuild this bundle with a live cache "
                "(dataset_scan.py --cache-dir ... then build_probe_bundle.py); signed URLs "
                "expire and must not be committed")
        for _ in range(4):
            try:
                response = session.get(url, timeout=60)
                response.raise_for_status()
                images.append(Image.open(BytesIO(response.content)).convert("RGB"))
                break
            except Exception:
                time.sleep(2)
    if len(images) != len(item["images"]):
        raise RuntimeError("image download failed for " + item["id"])
    return images


def build_messages(item):
    arguments = item["init_call"]["arguments"]
    if isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments.strip() else {}
    return [
        {"role": "system", "content": BUNDLE["system"]},
        {"role": "user", "content": item["task"]},
        {"role": "assistant", "content": "",
         "tool_calls": [{"type": "function",
                         "function": {"name": item["init_call"]["name"], "arguments": arguments}}]},
        {"role": "tool", "content": [
            {"type": "text", "text": item["init_payload"]},
            {"type": "image", "image": "<img0>"},
            {"type": "text", "text": ""},
            {"type": "image", "image": "<img1>"}]},
    ]


def score(text):
    found = re.search(r"<function=([A-Za-z0-9_.]+)>", text)
    params = re.findall(r"<parameter=([A-Za-z0-9_]+)>\n?(.*?)\n?</parameter>", text, re.S)
    names = {name for name in ROBOT_TOOLS if name in text}
    parsed = {}
    for key, value in params:
        value = value.strip()
        try:
            parsed[key] = json.loads(value)
        except Exception:
            parsed[key] = value
    numeric = any(isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v)
                  for v in parsed.values())
    return {
        "function_tag": found.group(1) if found else None,
        "robot_tool_named": bool(names & ROBOT_TOOLS),
        "names": sorted(names),
        "parameters": {k: (v if not isinstance(v, str) else v[:40]) for k, v in parsed.items()},
        "has_numeric_array": numeric,
        "protocol_ok": bool(found) and found.group(1) in ROBOT_TOOLS,
        "chars": len(text),
        "head": text[:320],
    }


def run_model(name, items, results):
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    print(f"[load] {name}", flush=True)
    processor = AutoProcessor.from_pretrained(name)
    major, _ = torch.cuda.get_device_capability(0)
    # T4 (sm_75) has no native bf16; torch.cuda.is_bf16_supported() reports the
    # emulated path, which is both slow and numerically looser.
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    print(f"[dtype] {dtype}", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        name, dtype=dtype, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    rows = []
    for item in items:
        images = fetch_images(item)
        messages = build_messages(item)
        # bind the two PIL images into the tool response
        content = messages[-1]["content"]
        content[1]["image"] = images[0]
        content[3]["image"] = images[1]
        prompt = processor.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=True,
                                              tokenize=False, enable_thinking=True)
        inputs = processor(text=[prompt], images=images, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=320, do_sample=False)
        generated = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:],
                                           skip_special_tokens=True)[0]
        row = {"id": item["id"], "prompt_tokens": int(inputs["input_ids"].shape[1]), **score(generated)}
        rows.append(row)
        print(f"[{name}] {item['id']} protocol_ok={row['protocol_ok']} tool={row['function_tag']}", flush=True)
    del model
    torch.cuda.empty_cache()
    results[name] = rows
    with open("/content/probe_result.json", "w") as stream:
        json.dump({"partial": True, "results": results}, stream, indent=1)


def main():
    import torch
    print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
          flush=True)
    items = BUNDLE["items"]
    print("items:", len(items), flush=True)
    results = {}
    for name in MODELS:
        run_model(name, items, results)
    summary = {}
    for name, rows in results.items():
        summary[name] = {
            "n": len(rows),
            "protocol_ok_rate": sum(r["protocol_ok"] for r in rows) / len(rows),
            "robot_tool_named_rate": sum(r["robot_tool_named"] for r in rows) / len(rows),
            "numeric_args_rate": sum(r["has_numeric_array"] for r in rows) / len(rows),
            "mean_chars": sum(r["chars"] for r in rows) / len(rows),
            "tool_choice": {tool: sum(1 for r in rows if r["function_tag"] == tool)
                            for tool in sorted(ROBOT_TOOLS)},
            "prompt_tokens": rows[0]["prompt_tokens"],
        }
    with open("/content/probe_result.json", "w") as stream:
        json.dump({"partial": False, "summary": summary, "results": results}, stream, indent=1, ensure_ascii=False)
    print("RESULT_JSON_BEGIN")
    print(json.dumps({"summary": summary, "rows": results}, indent=1, ensure_ascii=False))
    print("RESULT_JSON_END")


if __name__ == "__main__":
    main()
