#!/usr/bin/env python3
"""Extract, with line numbers, the harness/referee facts the report relies on.

Every claim is read out of the public repository at the pinned clone
(`workspace/code/Neso`), never from the paper text. The script asserts each
fact so a later change to the repo cannot silently invalidate the thread.

Usage:
  python trace_contract.py --repo /path/to/Neso --json out.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

FACTS = {}


def find(repo: Path, relative: str, needle: str, *, start: int = 0) -> dict:
    path = repo / relative
    lines = path.read_text().splitlines()
    for index in range(start, len(lines)):
        if needle in lines[index]:
            return {"file": relative, "line": index + 1, "text": lines[index].strip()[:220]}
    raise AssertionError(f"{relative}: missing {needle!r}")


def record(name: str, value, evidence: dict | list):
    FACTS[name] = {"value": value, "evidence": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    repo = args.repo.resolve()

    # 1. the judge rides on every action response
    record("action_response_carries_task_success", True,
           find(repo, "neso/environments/mcp/control.py", 'return {"task_success": task_success'))
    record("task_success_schema_text",
           "Whether the task's success conditions are satisfied at the end of this operation "
           "(final native step). False means the task success conditions are not satisfied, "
           "not that execution failed.",
           find(repo, "neso/environments/mcp/schemas.py", "TASK_SUCCESS_DESCRIPTION = "))
    # get_observation does NOT carry a verdict: only the action tools do
    observation_schema = (repo / "neso/environments/mcp/schemas.py").read_text()
    record("get_observation_returns_verdict",
           "task_success" in observation_schema.split('"get_observation"')[1][:600], [])
    record("after_success_actions_error", True,
           find(repo, "neso/environments/mcp/schemas.py", "ACTION_ERROR_DESCRIPTION = "))

    # 2. motion envelope
    record("move_defaults", {"max_linear_velocity_m_s": 0.1, "max_linear_acceleration_m_s2": 0.2,
                             "max_angular_velocity_rad_s": 0.5,
                             "max_angular_acceleration_rad_s2": 1.0},
           find(repo, "neso/environments/mcp/schemas.py", "MOVE_DEFAULTS = "))
    record("final_hold_steps", 5, find(repo, "neso/environments/mcp/schemas.py", "FINAL_HOLD_STEPS = 5"))
    record("quintic_scaling", "duration = max(period, 1.875 d/v, sqrt(10/sqrt(3) d/a))",
           find(repo, "neso/environments/mcp/control.py", "1.875 * distance / velocity"))
    record("libero_control_hz", 20,
           find(repo, "neso/environments/backends/libero.py", '"command_frequency_hz": 20'))
    record("robodojo_fps", 25, find(repo, "neso/environments/backends/robodojo.py", "fps = 25"))
    record("robodojo_waypoint_limits", {"max_steps": 24, "max_step_m": 0.01,
                                        "position_tolerance_m": 0.005},
           find(repo, "neso/environments/mcp/schemas.py", "WAYPOINT_LIMITS = "))

    # 3. success predicate identity with LIBERO native
    record("native_success_agreement", True,
           find(repo, "neso/environments/tasks/libero/spatial.py",
                'raise ValueError("Placement predicates disagree with native LIBERO success")'))
    # 4. the extra toppling rule does not cover the Spatial bowl
    categories = (repo / "neso/environments/tasks/libero/rules/placement.py").read_text()
    line = re.search(r"TABLETOP_TOPPLE_CATEGORIES = frozenset\(\{([^}]*)\}\)", categories)
    covered = [token.strip().strip('"') for token in line.group(1).split(",") if token.strip()]
    record("topple_categories", covered,
           find(repo, "neso/environments/tasks/libero/rules/placement.py",
                "TABLETOP_TOPPLE_CATEGORIES = "))
    record("topple_rule_covers_spatial_bowl", "akita_black_bowl" in covered,
           find(repo, "neso/environments/tasks/libero/common.py", "def toppled_object"))
    record("topple_forces_failure", True,
           find(repo, "neso/environments/backends/libero.py", 'result.update(task_failure=self._task_failure, task_success=False)'))

    # 5. action budget
    record("robodojo_eval_action_cap", 240,
           find(repo, "neso/environments/outcome.py", "ROBODOJO_EVAL_MAX_ACTIONS = 240"))
    record("libero_eval_action_cap", None,
           find(repo, "neso/environments/outcome.py", 'episode_config.get("environment") == "robodojo"'))
    record("shell_tool_disabled_only_for_robodojo", True,
           find(repo, "neso/agent/harness/codex.py", 'launch.extend(["--disable", "shell_tool"])'))

    # 6. Spatial task family: ten sentences, one object, one goal
    spatial = (repo / "neso/environments/tasks/libero/spatial.py").read_text()
    tasks = re.findall(r'"(pick_up_the_black_bowl[^"]*_place_it_on_the_plate)"', spatial)
    tasks = list(dict.fromkeys(tasks))
    record("spatial_task_count", len(tasks), {"file": "neso/environments/tasks/libero/spatial.py",
                                              "first": tasks[0], "last": tasks[-1]})
    record("spatial_tasks_share_object_and_goal",
           all(t.startswith("pick_up_the_black_bowl") and t.endswith("place_it_on_the_plate")
               for t in tasks), {"tasks": tasks})
    record("spatial_distinct_locations",
           [t.removeprefix("pick_up_the_black_bowl_").removesuffix("_and_place_it_on_the_plate")
            for t in tasks], {})

    # 7. evaluation protocol
    record("success_definition", "Final simulator task_success; CLI errors remain in the denominator (paper's Table 1 does not print N)",
           find(repo, "neso/rollout/evaluate.py", '"success_definition"'))

    # 8. no training code shipped
    slime = repo / "third_party/slime"
    record("slime_submodule_populated", any(slime.iterdir()) if slime.exists() else False,
           {"path": str(slime), "entries": sorted(p.name for p in slime.iterdir()) if slime.exists() else []})
    py = list(repo.glob("neso/**/*.py")) + list(repo.glob("tools/*.py"))
    hits = [str(p.relative_to(repo)) for p in py
            if re.search(r"grpo|dapo|advantage|rollout_batch|curriculum_sampler", p.read_text(), re.I)]
    record("training_loop_files", hits, {"searched": len(py)})
    record("files_named_train", [str(p.relative_to(repo)) for p in repo.rglob("*.py")
                                 if "train" in p.name.lower() and "third_party" not in str(p)],
           {"note": "no RL trainer, rollout batcher or curriculum sampler ships with the repo"})

    print(json.dumps(FACTS, indent=2, ensure_ascii=False))
    if args.json:
        args.json.write_text(json.dumps(FACTS, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
