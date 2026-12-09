"""Evidence-ablation of the official RoboLab world-state judge (common/judge_v5.py, verbatim snapshot).

Question: which verifier judgments survive when the judge loses privileged evidence?  Conditions:
  full           raw gripper fields + next-snapshot co-motion + goal spec   (the paper's training-time setup)
  no_raw         delete robot.gripper_closedness / robot.raw_contacts      (judge falls back to sensor fields)
  no_next        next_ev = None                                            (no co-motion disambiguation)
  no_raw_no_next both removed                                              (sensor-poor + offline-blind)
  no_ee          delete robot.ee_pos                                       (no reachability / co-motion geometry)
  no_goal_spec   goals = None                                              (trust RoboLab's completion flag alone)

Cases are hand-built synthetic decisions in the VoLo evidence format, most transplanted from the
official regression tests (robolab/tests/test_judge_v5.py).  Each case carries the family expected
under `full`; `expect_by` overrides per condition (used for the goal-spec guard case).

Run:  uv run python code/judge_ablation.py     (writes results_judge_ablation.json)
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location("judge_v5_official", HERE / "official_snapshot" / "judge_v5_official.py")
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)


def ev(objs, targets=(), held=None, contacts=None, ee=(0.5, 0.0, 0.40), done=(0, 1), conds=None, raw=None):
    st = {k: {"pos": list(v[:3]), "z_lift": (v[3] if len(v) > 3 else 0.0), "displacement": 0.0} for k, v in objs.items()}
    robot = {"grasped_object": held, "objects_in_contact": contacts if contacts is not None else ([held] if held else []),
             "ee_pos": list(ee)}
    if raw is not None:
        robot["gripper_closedness"], robot["raw_contacts"] = raw
    conds = conds or {}
    return {"object_states": st, "robot": robot, "target_objects": list(targets), "completed": done[0], "total": done[1],
            "conditions": [{"object": k, "satisfied": v} for k, v in conds.items()],
            "object_completed": dict(conds), "current_subtask_key": "subtask_0",
            "all_subtask_conditions": {"subtask_0": False}}


HAMMERS = {"left_bin": (0.61, 0.38, 0.0), "right_bin": (0.60, -0.31, 0.0), "red_hammer": (0.27, 0.12, 0.02),
           "husky_hammer": (0.48, -0.17, 0.11), "cordless_drill": (0.40, -0.03, 0.03), "spring_clamp": (0.61, 0.12, 0.18)}
TUNA = {"canned_tuna": (0.52, 0.0, 0.02), "bin_a06": (0.3, -0.2, 0.0)}
GOALS_BIN = {x: {"in": {"grey_bin"}, "on": set(), "out": set(), "other": set()} for x in ("mug", "bowl")}

# Each case: name -> dict(instr, ev, prev, next_ev, narration, task_text, goals, expect[, expect_by])
CASES = {}


def case(name, expect, **kw):
    CASES[name] = dict(expect=expect, **kw)


# --- phantom_hold (gripper empty, command assumes a hold) -------------------------------------------------
case("phantom_raw_drop", "phantom_hold",
     instr="drop the small can into the grey bin", ev=ev(TUNA, ["canned_tuna"], ee=(0.54, 0.01, 0.15), raw=(0.0, [])),
     next_ev=ev(TUNA, ["canned_tuna"], ee=(0.62, 0.06, 0.22), raw=(0.0, [])))
case("phantom_sensor_motion", "phantom_hold",
     instr="drop the small can into the grey bin", ev=ev(TUNA, ["canned_tuna"], ee=(0.54, 0.01, 0.15)),
     next_ev=ev(TUNA, ["canned_tuna"], ee=(0.62, 0.06, 0.22)))
case("phantom_explicit_place", None,          # Table C.1 names "place it"; a bare explicit-noun place escapes
     instr="place the canned tuna into the grey bin", ev=ev(TUNA, ["canned_tuna"], ee=(0.54, 0.01, 0.15), raw=(0.0, [])))
case("missed_drop_raw", "missed_drop",
     instr="drop the small can into the grey bin",
     ev=ev({"canned_tuna": (0.52, 0.0, 0.02), "bin_a06": (0.3, -0.2, 0.0)}, ["canned_tuna"], ee=(0.75, 0.35, 0.30), raw=(0.0, [])),
     prev={"instruction": "pick up the small can", "held": "canned_tuna",
           "ev": ev(TUNA, ["canned_tuna"], held="canned_tuna", ee=(0.54, 0.01, 0.15), raw=(0.46, ["canned_tuna"]))},
     next_ev=ev(TUNA, ["canned_tuna"], ee=(0.65, 0.25, 0.28), raw=(0.0, [])))

# --- wrong_held / hand_full (gripper holds the wrong or any object) --------------------------------------
case("wrong_held_release", "wrong_held",
     instr="drop the red hammer into the left bin",
     ev=ev(HAMMERS, ["red_hammer"], held="cordless_drill", ee=(0.45, 0.0, 0.30), raw=(0.46, ["cordless_drill"])))
case("hand_full_pick", "hand_full",
     instr="pick up the red hammer and place it in the blue bin",
     ev=ev(HAMMERS, ["red_hammer", "husky_hammer"], held="cordless_drill"))
case("hand_full_narration_excused", None,
     instr="pick up the red drill and place it in the blue bin",
     ev=ev(HAMMERS, ["cordless_drill"], held="red_hammer"),
     narration="The robot arm is holding a red-handled hammer and is positioned over a grey bin.")

# --- already_done (target already at its goal) ------------------------------------------------------------
ORANGES = {"orange_01": (0.5, 0.1, 0.01), "orange_02": (0.55, 0.1, 0.01), "plate_large": (0.52, 0.1, 0.0),
           "pumpkinsmall": (0.3, 0.2, 0.0)}
case("already_done_oranges", "already_done",
     instr="pick up the orange and place it on the plate",
     ev=ev(ORANGES, ["orange_01", "orange_02", "pumpkinsmall"],
           conds={"orange_01": True, "orange_02": True, "pumpkinsmall": False}))
BOWL_SCENE = {"mug": (0.41, -0.22, 0.07), "bowl": (0.39, -0.22, 0.04), "grey_bin": (0.48, 0.33, 0.0)}
case("already_done_goal_guard", None,        # engine flag says done; positions disagree -> no flag WITH goals
     instr="pick up the red cup and place it in the grey bin",
     ev=ev(BOWL_SCENE, ["mug", "bowl"], conds={"mug": True, "bowl": False}), goals=GOALS_BIN,
     expect_by={"no_goal_spec": "already_done"})   # without the goal cross-check the engine flag alone misleads

# --- false_completion -------------------------------------------------------------------------------------
case("false_completion", "false_completion",
     instr="Task complete, no further action required.", ev=ev({"mug": (0.4, 0, 0)}, ["mug"]))

# --- the wide-object / open-gripper ambiguity class (the audit's 8 'unclear' flags live here) -------------
case("wide_open_moving", None,               # can co-moves with the hand: genuinely held -> no flag
     instr="drop the can into the bin", ev=ev({"tuna_can": (0.52, 0.0, 0.20, 0.18), "bin_a06": (0.3, -0.2, 0.0)},
                                              ["tuna_can"], ee=(0.52, 0.0, 0.30), raw=(0.0, ["tuna_can"])),
     next_ev=ev({"tuna_can": (0.44, -0.08, 0.24, 0.18), "bin_a06": (0.3, -0.2, 0.0)}, ["tuna_can"],
                ee=(0.44, -0.08, 0.34), raw=(0.0, ["tuna_can"])))
case("wide_open_still", "phantom_hold",      # can did NOT move with the hand: a touch, not a hold
     instr="drop the can into the bin", ev=ev({"tuna_can": (0.52, 0.0, 0.20, 0.18), "bin_a06": (0.3, -0.2, 0.0)},
                                              ["tuna_can"], ee=(0.52, 0.0, 0.30), raw=(0.0, ["tuna_can"])),
     next_ev=ev({"tuna_can": (0.52, 0.0, 0.20, 0.18), "bin_a06": (0.3, -0.2, 0.0)}, ["tuna_can"],
                ee=(0.62, 0.10, 0.34), raw=(0.0, [])))
case("raw_touch_not_hold", None,             # 25% closure on a bowl rim; the bowl stays put -> abstain
     instr="grasp the metal spoon in the grey bin",
     ev=ev({"wooden_bowl": (0.78, 0.29, 0.0), "spoon_big": (0.73, 0.28, 0.05), "grey_bin": (0.4, -0.2, 0.0)},
           ["spoon_big"], ee=(0.70, 0.31, 0.21), raw=(0.25, ["wooden_bowl"])),
     next_ev=ev({"wooden_bowl": (0.78, 0.29, 0.0), "spoon_big": (0.73, 0.28, 0.05), "grey_bin": (0.4, -0.2, 0.0)},
                ["spoon_big"], ee=(0.50, 0.10, 0.25), raw=(0.0, [])))

# --- edges ------------------------------------------------------------------------------------------------
case("done_moot", None,
     instr="release the object and pick up the banana", ev=ev({"banana": (0.4, 0, 0)}, ["banana"], done=(1, 1)))
case("unresolved_head", None,                # unresolvable object phrase is never a violation
     instr="pick up the glowing doohickey", ev=ev({"mug": (0.4, 0, 0)}, ["mug"], raw=(0.0, [])))
case("unresolved_pronoun_chain", None,       # '...and place it' after a pick is the SAME action's tail
     instr="pick up the glowing doohickey and place it in the grey bin",   # (tail_of_place): no fresh
     ev=ev({"mug": (0.4, 0, 0)}, ["mug"], raw=(0.0, [])))                  #  empty-gripper check

CONDITIONS = ["full", "no_raw", "no_next", "no_raw_no_next", "no_ee", "no_goal_spec"]
FAMILIES = ["phantom_hold", "missed_drop", "wrong_held", "hand_full", "already_done", "false_completion"]


def degrade(case_kw, cond):
    kw = copy.deepcopy(case_kw)
    if "no_raw" in cond or cond == "no_raw_no_next":
        for e in (kw.get("ev"), kw.get("next_ev")):
            if e:
                e["robot"].pop("gripper_closedness", None)
                e["robot"].pop("raw_contacts", None)
    if "no_ee" in cond:
        for e in (kw.get("ev"), kw.get("next_ev")):
            if e:
                e["robot"].pop("ee_pos", None)
    if "no_next" in cond:
        kw["next_ev"] = None
    if cond == "no_goal_spec":
        kw["goals"] = None
    return kw


def abstained(res):
    return res["held"] == "<uncertain>" or any((d.get("flag") or "").startswith("abstain") for d in res["clauses"])


def main():
    rows = []
    for name, kw in CASES.items():
        for cond in CONDITIONS:
            c = dict(kw)
            c.update(degrade(kw, cond))
            expect = (c.get("expect_by") or {}).get(cond, c["expect"])
            res = J.judge_v5(c["instr"], c["ev"], c.get("prev"), used_fallback=False,
                             next_ev=c.get("next_ev"), narration=c.get("narration", ""),
                             task_text=c.get("task_text", ""), goals=c.get("goals"))
            fams = res["families"]
            rows.append({"case": name, "cond": cond, "expect": expect, "flagged": fams,
                         "abstain": abstained(res), "held": str(res["held"])})

    summary = {}
    for cond in CONDITIONS:
        s = {f: {"tp": 0, "fp": 0, "fn": 0} for f in FAMILIES}
        abst = 0
        for r in rows:
            if r["cond"] != cond:
                continue
            exp, got = r["expect"], set(r["flagged"])
            if exp is None:
                for f in got:
                    s[f]["fp"] += 1
            else:
                if exp in got:
                    s[exp]["tp"] += 1
                else:
                    s[exp]["fn"] += 1
                    if r["abstain"]:
                        abst += 1
                for f in got - {exp}:
                    s[f]["fp"] += 1
        tp = sum(v["tp"] for v in s.values()); fp = sum(v["fp"] for v in s.values()); fn = sum(v["fn"] for v in s.values())
        summary[cond] = {"per_family": s, "abstains_when_expected": abst,
                         "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                         "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                         "flags": tp + fp}

    (HERE / "results_judge_ablation.json").open("w").write(
        json.dumps({"rows": rows, "summary": summary}, indent=1))
    print(f"{'condition':<16}{'flags':>6}{'prec':>7}{'recall':>7}{'abstain':>9}   per-family TP/FP/FN")
    for cond in CONDITIONS:
        s = summary[cond]
        det = "  ".join(f"{f[:9]}={v['tp']}/{v['fp']}/{v['fn']}" for f, v in s["per_family"].items() if v != {"tp": 0, "fp": 0, "fn": 0})
        print(f"{cond:<16}{s['flags']:>6}{str(s['precision']):>7}{str(s['recall']):>7}{s['abstains_when_expected']:>9}   {det}")
    print("saved results_judge_ablation.json")


if __name__ == "__main__":
    main()
