#!/usr/bin/env python3
"""Recompute the control-loop rate implied by the released Neso harness code.

The numbers are read off the source, not guessed:

  neso/environments/mcp/schemas.py:74-84   MOVE_DEFAULTS (0.1 m/s, 0.2 m/s^2),
                                            FINAL_HOLD_STEPS=5, WAYPOINT_LIMITS
  neso/environments/mcp/control.py:52-90    PoseTrajectory five-order rest-to-rest
                                            scaling: duration = max(period,
                                            1.875 d/v, sqrt(10/sqrt(3) d/a))
  neso/environments/mcp/control.py:186-189  reference_steps = ceil(duration/period)
                                            + FINAL_HOLD_STEPS
  neso/environments/backends/libero.py:141  command_frequency_hz = 20 (period 50 ms)
  neso/environments/backends/robodojo.py:278 fps = 25

Output: a table of native control steps and wall-clock motion time per tool
call, for a range of commanded displacements, and the resulting motion-only
upper bound on the tool-call rate.

Usage: python closed_loop_timing.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math

MOVE = {"v": 0.1, "a": 0.2}          # schemas.py:74-79
FINAL_HOLD_STEPS = 5                  # schemas.py:80
LIBERO = {"period": 0.05, "hz": 20}   # libero.py:141
WAYPOINT = {"max_steps": 24, "max_step_m": 0.01}  # schemas.py:81-84


def quintic_duration(distance: float, velocity: float, acceleration: float, period: float) -> float:
    """control.py:76-79 -- max s'(u)=15/8 and max |s''(u)|=10/sqrt(3) for s(u)=10u^3-15u^4+6u^5."""
    return max(period, 1.875 * distance / velocity,
               math.sqrt((10 / math.sqrt(3)) * distance / acceleration))


def per_call(distance: float) -> dict:
    duration = quintic_duration(distance, MOVE["v"], MOVE["a"], LIBERO["period"])
    reference_steps = math.ceil(duration / LIBERO["period"])
    total_steps = reference_steps + FINAL_HOLD_STEPS
    return {"distance_m": distance, "motion_seconds": duration, "reference_steps": reference_steps,
            "native_steps": total_steps, "motion_seconds_including_hold": total_steps * LIBERO["period"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=__import__("pathlib").Path, default=None)
    args = parser.parse_args()

    distances = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4]
    table = [per_call(d) for d in distances]

    # Paper's Table 5 says a 27B episode averages 42 decision turns.  Held at
    # the 0.2 m case, the motion alone occupies the printed seconds; the loop
    # rate that follows ignores any inference latency.
    typical = per_call(0.2)
    motion_only_rate = 1.0 / typical["motion_seconds"]
    episode_steps = 42 * typical["native_steps"]

    result = {
        "source": {
            "move_defaults": "neso/environments/mcp/schemas.py:74-79",
            "final_hold_steps": "neso/environments/mcp/schemas.py:80",
            "waypoint_limits": "neso/environments/mcp/schemas.py:81-84",
            "quintic": "neso/environments/mcp/control.py:52-90",
            "libero_frequency": "neso/environments/backends/libero.py:141",
            "robodojo_fps": "neso/environments/backends/robodojo.py:278",
        },
        "libero": {"period_seconds": LIBERO["period"], "control_hz": LIBERO["hz"],
                   "per_call": table},
        "robodojo_waypoint_path": {
            "control_hz": 25,
            "max_native_steps_per_call": WAYPOINT["max_steps"],
            "max_displacement_m": WAYPOINT["max_steps"] * WAYPOINT["max_step_m"],
            "note": "feedback waypoints: up to 24 IK-checked 1 cm steps per tool call, "
                    "each re-observed; stop reasons are returned to the policy",
        },
        "episode_scale_if_every_call_moved_0p2m": {
            "turns": 42, "native_steps": episode_steps,
            "motion_seconds": episode_steps * LIBERO["period"],
            "motion_only_tool_call_rate_hz": motion_only_rate,
        },
        "note": "motion-only rate is an upper bound on the closed-loop frequency: it "
                "assumes zero inference latency between tool calls, and the real 27B "
                "turn also generates ~450 tokens (paper Table 5).",
    }
    print(json.dumps(result, indent=2))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
