"""Q3: interface-heterogeneity census over sampled public task shards.

Only the six smallest shards that together span six morphology classes are
downloaded (~0.28 GB). Everything except the 3D assets is plaintext inside the
shard, so each task's channels, budgets, evaluator parameters and admission
records are readable without a simulator.

Run:  python3 q3_shard_census.py            # downloads what is missing
      python3 q3_shard_census.py --no-download   # parse an existing cache only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import urllib.request
from pathlib import Path

import common as C

SHARDS = {  # public id -> (sha-prefix cache key, morphology note)
    "E135-T101": "desktop pin array, 256 position channels",
    "E040-T201": "aisle stacker crane",
    "E037-T203": "multidirectional forklift with a clamp",
    "E008-T103": "three-finger spherical parallel hand",
    "E030-T101": "vertical servo press",
    "E020-T102": "six-legged walker",
}
SIM_LIMIT = re.compile(r"within (\d+) seconds of simulation time")


def shard_root(cache: Path, task_id: str, download: bool) -> Path:
    root = cache / "shards" / task_id
    if (root / "parsed.json").exists():
        return root
    tar = cache / "shards" / f"{task_id}.tar.gz"
    if not tar.exists():
        if not download:
            raise SystemExit(f"missing {tar}; rerun without --no-download")
        tar.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {task_id} ...", flush=True)
        with urllib.request.urlopen(C.TASK_URL.format(task_id), timeout=120) as src, \
                tar.open("xb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        print(f"  {task_id} {tar.stat().st_size / 1e6:.0f} MB", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar) as tf:
        keep = [m for m in tf.getmembers()
                if m.isfile() and "/protected_assets/" not in m.name
                and not m.name.startswith("THIRD_PARTY_NOTICES/")]
        tf.extractall(root, members=keep, filter="data")
    return root


def gadget(root: Path) -> dict:
    """Schema-tolerant parse: the release ships at least two task-contract revisions."""
    task_dirs = sorted(p for p in (root / "tasks").glob("*") if p.is_dir())
    release = next(iter((root / "task_releases").glob("*.json")), None)
    meta = json.loads(release.read_text()) if release else {}
    internal = meta.get("internal_task_id")
    d = root / "tasks" / internal if internal else task_dirs[0]
    assert d.is_dir(), (d, internal, task_dirs)
    task = json.loads((d / "task.json").read_text())
    env = json.loads((d / "env.json").read_text())
    channels = env["action_space"]["channels"]
    kinds = sorted({c["kind"] for c in channels})
    raw_emb = task.get("embodiment")
    emb_meta = raw_emb if isinstance(raw_emb, dict) else {}
    emb = (task.get("embodiment_id") or emb_meta.get("id")
           or (raw_emb if isinstance(raw_emb, str) else None))
    l1 = (d / "configs" / "l1.yaml").read_text()
    def grab(pattern, text, cast=str, default=None):
        m = re.search(pattern, text, re.M)
        return cast(m.group(1)) if m else default

    condition = {
        "model_mode": grab(r"^\s*mode:\s*(\w+)", l1),
        "observation_faults": len(re.findall(r"^\s*-\s+op:", l1, re.M)),
        "execution_faults": len(re.findall(r"^\s+kind:\s+(capacity|power_loss|lock|range|gain|delay|hold|dropout|scale)", l1, re.M)),
        "seed": grab(r"^\s*seed:\s*(\d+)", l1, int),
        "max_requests": grab(r"max_requests:\s*(\d+)", l1, int),
        "run_kind": grab(r"run_kind:\s*(\w+)", l1),
    }
    qual = env.get("qualification")
    qual = qual if isinstance(qual, dict) else {}
    if not qual and isinstance(env.get("qualification"), str):
        text = env["qualification"]
        m = re.search(r"bench_ready\W+(true|false)", text, re.I)
        qual = {"bench_ready": (m.group(1).lower() == "true") if m else None}
    admissions = {}
    user_quotes = 0
    gate_paths = sorted((d / "bench" / "evidence").glob("*.json")) + \
        sorted((d / "bench" / "gates").glob("*.json"))
    for path in gate_paths:
        gate = json.loads(path.read_text())
        if not isinstance(gate, dict) or "status" not in gate:
            continue
        name = gate.get("gate") or path.stem.replace("_admission", "")
        checks = [c for c in gate.get("checks", []) if isinstance(c, dict)]
        for check in checks:
            conf = check.get("confirmation")
            if isinstance(conf, dict) and conf.get("user_quote"):
                user_quotes += 1
        admissions[name] = {
            "status": gate.get("status"),
            "validation_mode": gate.get("validation_mode"),
            "checks": [c.get("name") for c in checks],
            "checks_with_user_quote": sum(
                1 for c in checks
                if isinstance(c.get("confirmation"), dict)
                and c["confirmation"].get("user_quote")),
        }
    # success criteria: new revision keeps tolerances in evaluation_parameters,
    # older ones list success_conditions with a threshold_basis each.
    params = (task.get("evaluation_parameters") or task.get("criteria") or {})
    raw_conditions = task.get("success_conditions") or []
    if isinstance(raw_conditions, dict):
        raw_conditions = list(raw_conditions.values())
    conditions = [c if isinstance(c, dict) else {"text": c} for c in raw_conditions]
    thresholds = [c.get("threshold") for c in conditions if c.get("threshold")]
    instr = task.get("instruction", "")
    sim_limit = SIM_LIMIT.search(instr)
    exp = (d / "experiments.md").read_text() if (d / "experiments.md").exists() else ""
    validation = task.get("validation") or {}
    criteria = {
        "evaluation_parameter_keys": sorted(params),
        "success_condition_ids": [c.get("id") or f"text_{i}"
                                  for i, c in enumerate(conditions)],
        "prose_conditions": sum(1 for c in conditions if "text" in c),
        "threshold_basis": sorted({c.get("threshold_basis") for c in conditions
                                   if c.get("threshold_basis")}),
        "holds_seconds": sorted({c["hold_seconds"] for c in conditions
                                 if c.get("hold_seconds") is not None}),
        "tolerances_public_in_task_json": bool(params or thresholds),
        "evaluator_file": "evaluation.py",
        "evaluator_class": next((ln.split("class ")[1].split("(")[0]
                                 for ln in (d / "evaluation.py").read_text().splitlines()
                                 if ln.startswith("class ")), None),
        "evaluator_declared": task.get("evaluator") if isinstance(task.get("evaluator"), str)
        else (task.get("evaluator") or {}).get("implementation")
        if isinstance(task.get("evaluator"), dict) else None,
    }
    return {
        "task_id": task["id"],
        "public_id": root.name,
        "internal_task_id": task.get("id"),
        "sibling_task_dirs": [p.name for p in task_dirs if p != d],
        "release_meta_domain": meta.get("domain"),
        "release_meta_robot": meta.get("robot"),
        "name": task["name"],
        "schema": task.get("schema_version"),
        "embodiment": emb,
        "embodiment_revision": task.get("embodiment_revision") or emb_meta.get("revision"),
        "embodiment_identity_note": emb_meta.get("identity_note"),
        "scene_id": task.get("scene_id") or (
            task.get("scene", {}).get("id") if isinstance(task.get("scene"), dict)
            else (task.get("scene") if isinstance(task.get("scene"), str) else None)),
        "scene_name": task.get("scene", {}).get("draft_name")
        if isinstance(task.get("scene"), dict) else task.get("scene")
        if isinstance(task.get("scene"), str) else None,
        "instruction_chars": len(instr),
        "sim_limit_s": int(sim_limit.group(1)) if sim_limit else task.get("budgets", {}).get("simulation_seconds"),
        "control_dt": task.get("control_dt") or env.get("action_space", {}).get("control_dt"),
        "max_control_steps": task.get("max_control_steps")
        or (task.get("budgets") or {}).get("max_control_steps")
        or env.get("budgets", {}).get("max_control_steps"),
        "budgets": task.get("budgets") or env.get("budgets"),
        "channels": {
            "count": len(channels),
            "kinds": kinds,
            "units": sorted({c["unit"] for c in channels}),
            "has_effort_limit": all("effort_limit" in c for c in channels),
            "sample_ranges": [[c.get("lower"), c.get("upper")] for c in channels[:3]],
            "names_sample": [c.get("name") for c in channels[:3]],
        },
        "observations": {
            "env_keys": sorted(env.get("observation", {}) if isinstance(env.get("observation"), dict) else []),
            "cameras": len((task.get("observation_spec") or {}).get("cameras", [])
                           or env.get("cameras", [])),
            "camera_models": sorted({c.get("modality", "rgb")
                                     for c in ((task.get("observation_spec") or {}).get("cameras")
                                               or env.get("cameras", []))}),
        },
        "criteria": criteria,
        "success_definition_text": task.get("success_definition"),
        "bench_ready_declared": qual.get("bench_ready"),
        "readiness_json": json.loads((d / "bench" / "readiness.json").read_text())
        if (d / "bench" / "readiness.json").exists() else None,
        "qualification": qual,
        "agent_run_declared": qual.get("agent")
        or (task.get("engineering_validation") or {}).get("mode_results"),
        "license_disclosure": bool(task.get("license_disclosure")),
        "checks_total": sum(len(a["checks"]) for a in admissions.values()),
        "checks_with_user_quote": user_quotes,
        "condition_l1": condition,
        "admissions": admissions,
        "confirmation": task.get("confirmation"),
        "validation_stages": validation,
        "physical_review_mode": (task.get("physical_review") or {}).get("mode"),
        "declared_limitations": task.get("limitations"),
        "simulation_coupling": (task.get("simulation") or {}).get("coupling"),
        "engineering_log_lines": len(exp.splitlines()),
        "engineering_log_says_no_agent_run": bool(re.search(r"no agent run|无模型调用|0积分", exp)),
        "task_json_sha256": hashlib.sha256((d / "task.json").read_bytes()).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    cache = C.DEFAULT_CACHE
    rows = []
    for task_id, note in SHARDS.items():
        root = shard_root(cache, task_id, not args.no_download)
        row = gadget(root)
        row["morphology_note"] = note
        rows.append(row)
        print(f"{task_id}: {row['channels']['count']:4d} channels, kinds={row['channels']['kinds']}, "
              f"dt={row['control_dt']}, steps={row['max_control_steps']}, "
              f"sim={row['sim_limit_s']}s, criteria={len(row['criteria']['success_condition_ids']) or len(row['criteria']['evaluation_parameter_keys'])}")

    # aggregate
    counts = sorted(r["channels"]["count"] for r in rows)
    modes = {}
    for r in rows:
        for gate, meta in r["admissions"].items():
            key = meta["validation_mode"]
            modes[key] = modes.get(key, 0) + 1
    aggregate = {
        "shards": len(rows),
        "channel_counts": counts,
        "channel_count_span": [counts[0], counts[-1]],
        "distinct_kind_sets": sorted({tuple(r["channels"]["kinds"]) for r in rows}),
        "units_seen": sorted({u for r in rows for u in r["channels"]["units"]}),
        "admission_validation_modes": modes,
        "all_task_json_have_tolerances": all(
            r["criteria"]["tolerances_public_in_task_json"] for r in rows),
        "non_oem_identity_notes": [r["embodiment_identity_note"] for r in rows
                                   if r["embodiment_identity_note"]],
        "declared_limitations": {r["public_id"]: r["declared_limitations"] for r in rows
                                 if r["declared_limitations"]},
        "sim_limits": sorted({r["sim_limit_s"] for r in rows}),
        "control_dt": sorted({r["control_dt"] for r in rows if r["control_dt"] is not None}),
        "control_dt_missing_in_shard": sum(r["control_dt"] is None for r in rows),
        "hold_seconds": sorted({h for r in rows for h in r["criteria"]["holds_seconds"]}),
        "max_control_steps": sorted({r["max_control_steps"] for r in rows
                                     if r["max_control_steps"] is not None}),
        "max_requests": sorted({r["condition_l1"]["max_requests"] for r in rows
                                if r["condition_l1"]["max_requests"] is not None}),
        "l1_condition_shapes": sorted({json.dumps(r["condition_l1"], sort_keys=True)
                                       for r in rows}),
        "engineering_logs_without_agent_runs": sum(
            r["engineering_log_says_no_agent_run"] for r in rows),
        "admission_gate_count": sum(len(r["admissions"]) for r in rows),
        "checks_total": sum(r["checks_total"] for r in rows),
        "checks_with_user_quote": sum(r["checks_with_user_quote"] for r in rows),
        "bench_ready_false": [r["public_id"] for r in rows
                              if r["bench_ready_declared"] is False],
        "readiness_flags": {r["public_id"]: (r["readiness_json"] or {}).get("bench_ready")
                            or (r["readiness_json"] or {}).get("status")
                            for r in rows},
        "criteria_not_in_task_json": [r["public_id"] for r in rows
                                      if not r["criteria"]["tolerances_public_in_task_json"]],
    }
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "q3.json").write_text(json.dumps({"rows": rows, "aggregate": aggregate},
                                            indent=1, ensure_ascii=False))
    print(json.dumps(aggregate, indent=1))
    print("wrote", out / "q3.json")


if __name__ == "__main__":
    main()
