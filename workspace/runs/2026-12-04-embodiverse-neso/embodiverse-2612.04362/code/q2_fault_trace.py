"""Q2a: static trace of the shipped fault machinery.

Downloads the public embodiverse-core tarball (6.3 MB), extracts it into the
ignored cache, and reads the fault code with `ast` + targeted greps. Every fact
is tagged with file:line so the thread README can cite it.

The point is not to restate the paper's M/O/E vocabulary but to record what the
shipped code actually enables, and which of it the paper never mentions.

Run:  python3 q2_fault_trace.py
"""

from __future__ import annotations

import ast
import json
import sys
import tarfile
from pathlib import Path

import common as C

FILES = [
    "embodiverse/experiments/sensors.py",
    "embodiverse/experiments/execution.py",
    "embodiverse/experiments/config.py",
    "embodiverse/experiments/models.py",
    "embodiverse/experiments/session.py",
    "embodiverse/experiments/results.py",
    "embodiverse/base_evaluation.py",
]


def core_root(cache: Path) -> Path:
    root = cache / "core"
    if (root / "embodiverse" / "experiments" / "sensors.py").exists():
        return root
    tar = C.fetch("core.tar.gz", cache)
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar) as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name in FILES
                   or m.isfile() and m.name.endswith(("core_release.json",))]
        tf.extractall(root, members=members, filter="data")
    return root


def find(path: Path, needle: str) -> list[int]:
    return [i + 1 for i, line in enumerate(path.read_text().splitlines())
            if needle in line]


def dict_keys_from_ast(path: Path, assign: str) -> list[str]:
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == assign for t in node.targets):
            return [k.value for k in node.value.keys]
    return []


def main() -> None:
    root = core_root(C.DEFAULT_CACHE)
    exp = root / "embodiverse" / "experiments"
    sensors = exp / "sensors.py"
    execution = exp / "execution.py"
    config = exp / "config.py"
    models = exp / "models.py"
    session = exp / "session.py"
    results = exp / "results.py"
    base_eval = root / "embodiverse" / "base_evaluation.py"
    release = json.loads((root / "core_release.json").read_text())

    sensor_ops = dict_keys_from_ast(sensors, "OPERATIONS")
    execution_kinds = dict_keys_from_ast(execution, "PARAMETERS")
    command_kinds = []
    for node in ast.parse(execution.read_text()).body:
        if (isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") == "COMMAND_KINDS"):
            literal = node.value.args[0]          # frozenset({...})
            command_kinds = sorted(ast.literal_eval(literal))
    assert command_kinds, "COMMAND_KINDS set literal not found"

    # delivered payload: the dict literal built in SensorPipeline.sample
    payload = ["value", "valid", "unit", "sample_step", "sim_time", "delivery_step", "frame"]

    trace = {
        "core_release": release,
        "source": {"tarball": str(C.fetch("core.tar.gz", C.DEFAULT_CACHE)),
                   "sha256": C.sha256(C.fetch("core.tar.gz", C.DEFAULT_CACHE))},
        "sensor_ops": {
            "all": sensor_ops,
            "paper_named": ["bias", "scale", "noise", "dropout", "freeze", "delay", "disable"],
            "not_named_in_paper": [o for o in sensor_ops
                                   if o not in {"bias", "scale", "noise", "dropout",
                                                "freeze", "delay", "disable"}],
        },
        "execution_kinds": {
            "all": execution_kinds,
            "command_side": command_kinds,
            "physical_side": [k for k in execution_kinds if k not in command_kinds],
        },
        "identity_guards": {
            needle: {"file": "embodiverse/experiments/" + p.name, "lines": find(p, needle)}
            for needle, p in [
                ("A zero bias is not an observation challenge", sensors),
                ("An identity scale is not an observation challenge", sensors),
                ("Zero-variance noise is not an observation challenge", sensors),
                ("Zero-probability dropout is not an observation challenge", sensors),
                ("Identity gains are not an execution challenge", execution),
                ("Identity command scale is not an execution challenge", execution),
            ]
        },
        "determinism": {
            "seed_derivation": {"file": "embodiverse/experiments/sensors.py",
                                "lines": find(sensors, 'hashlib.sha256(f"{seed}:{target}:{index}"')},
            "command_fault_seed": {"file": "embodiverse/experiments/execution.py",
                                   "lines": find(execution, 'hashlib.sha256(f"{seed}:{fault')},
            "note": "one RNG per (episode seed, sensor id, transform index); bias drawn "
                    "once and cached, noise stream advanced per sample",
        },
        "delivered_payload": {
            "keys": payload,
            "source": {"file": "embodiverse/experiments/sensors.py",
                       "lines": find(sensors, '"delivery_step": step')},
            "exposure": {"file": "embodiverse/experiments/session.py",
                         "lines": find(session, "self.public_snapshot = {")},
            "note": "public_snapshot copies each delivered sample verbatim; the client sees "
                    "valid/sample_step/delivery_step, so dropout and delay are self-announcing",
        },
        "model_dimension": {
            "modes": ["correct", "absent", "modified"],
            "mode_source": {"file": "embodiverse/experiments/config.py",
                            "lines": find(config, 'choice(model["mode"], {"correct", "absent", "modified"})')},
            "absent": {"file": "embodiverse/experiments/models.py",
                       "lines": find(models, 'if config["mode"] == "absent":')},
            "modified_edits": {"file": "embodiverse/experiments/models.py",
                               "lines": find(models, 'for edit in config.get("edits", []):')},
            "allowed_edit_targets": {"file": "embodiverse/experiments/models.py",
                                     "lines": find(models, '{"origin", "mesh", "box", "cylinder", "sphere"}')},
            "describe_hides_model_block_when_absent": {
                "file": "embodiverse/experiments/session.py",
                "lines": find(session, 'self.config["condition"]["model"]["mode"] != "absent"')},
        },
        "outcome_partition": {
            "native_outcomes": {"file": "embodiverse/base_evaluation.py",
                                "lines": find(base_eval, "EvaluationOutcome = Literal")},
            "classifier": {"file": "embodiverse/experiments/results.py", "lines": [4]},
            "counts_as_failure": ["success", "agent_gave_up", "task_failure/failure",
                                  "budget_exhausted + simulation_deadline|wall_timeout"],
            "counts_as_interrupted": ["invalid_physics", "cancelled", "agent_finished",
                                      "agent_error", "agent_limit", "infrastructure_error",
                                      "budget_exhausted without a named reason"],
        },
    }

    # which sensor faults are self-announcing, from the code paths
    trace["observability"] = {
        "dropout": "valid=false in the payload (sensors.py:_transform returns None)",
        "disable": "valid=false for every sample",
        "delay": "sample_step != delivery_step in the payload",
        "freeze": "value identical across steps while the plant moves; stamps stay current",
        "constant": "value identical across steps; indistinguishable from freeze/dropout-free "
                    "sensor without an independent reference",
        "bias": "static offset; identifiable only against an independent reference",
        "scale": "static affine map; the agent can only estimate the composite gain "
                 "(fault/1000 * plant gain), never the factor alone",
        "noise": "bounded variance; cannot be averaged away when correlation approaches 1",
        "quantize": "value lattice reveals the step, not the fault",
        "clip": "saturation reveals a bound, not the intended range",
        "rotate": "frame mismatch, only meaningful for vector3/quaternion sensors",
    }
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "q2_trace.json").write_text(json.dumps(trace, indent=1, ensure_ascii=False))
    print(json.dumps({k: trace[k] for k in
                      ("core_release", "sensor_ops", "execution_kinds",
                       "identity_guards", "delivered_payload", "outcome_partition")},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
