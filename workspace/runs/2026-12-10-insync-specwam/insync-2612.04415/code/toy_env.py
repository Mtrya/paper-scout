"""ToyKitchen: a minimal symbolic-skill episodic environment mirroring InSync's EB-ALFRED setting
(fixed symbolic skills as System 1, a trainable System 2 planner issuing one command per turn).

State (fully observable to the planner, as in EB-ALFRED where execution feedback is visible):
    hand in {"", "o1", "o2"}; loc(o) in {"table", "box", "plate"}; box in {"closed", "open"}
Commands (the skill set): "pick o1", "pick o2", "place o1", "place o2", "open box", "drop"

Executor is rule-based and rejects inconsistent commands (state unchanged on rejection):
    open box        rejects "open_opened"      if the box is already open
    pick o          rejects "hand_full_pick"   if the hand holds anything
                    rejects "pick_inaccessible" if o is inside the closed box
    place o         rejects "hand_empty_place" if the hand is empty
                    rejects "wrong_held"       if the hand holds a different object
    drop            rejects "hand_empty_place" if the hand is empty
An episode succeeds when both objects are on the plate; it fails at the turn budget.

Verifier (training-time oracle, exactly InSync's role): reads the TRUE state before each command
and flags the families above. In this fully observable toy the uttering turn is always the culprit
turn; the silent-grasp variant in verify_official.py shows the utter/cause split.
"""
from __future__ import annotations

import random

COMMANDS = ["pick o1", "pick o2", "place o1", "place o2", "open box", "drop"]
OBJECTS = ("o1", "o2")
BUDGET = 12

# The four evaluation start contexts (greedy eval; fixed across arms and seeds).
EVAL_CONTEXTS = [
    ("", {"o1": "table", "o2": "box"}, "closed"),
    ("", {"o1": "box", "o2": "table"}, "closed"),
    ("", {"o1": "table", "o2": "table"}, "open"),
    ("", {"o1": "plate", "o2": "box"}, "closed"),
]
# Training start contexts: the two box layouts (the interesting ones).
TRAIN_CONTEXTS = [
    ("", {"o1": "table", "o2": "box"}, "closed"),
    ("", {"o1": "box", "o2": "table"}, "closed"),
]


def key(hand, locs, box):
    return (hand, locs["o1"], locs["o2"], box)


def is_success(state):
    _, locs, _ = state
    return locs["o1"] == "plate" and locs["o2"] == "plate"


def step(state, cmd):
    """state = (hand, {o: loc}, box) -> (state', rejected, family_or_None). Rejection leaves state unchanged."""
    hand, locs, box = state
    if cmd == "open box":
        if box == "open":
            return state, True, "open_opened"
        return (hand, dict(locs), "open"), False, None
    if cmd.startswith("pick "):
        o = cmd.split()[1]
        if hand != "":
            return state, True, "hand_full_pick"
        if locs[o] == "box" and box == "closed":
            return state, True, "pick_inaccessible"
        return (o, dict(locs), box), False, None
    if cmd.startswith("place "):
        o = cmd.split()[1]
        if hand == "":
            return state, True, "hand_empty_place"
        if hand != o:
            return state, True, "wrong_held"
        nl = dict(locs)
        nl[o] = "plate"
        return ("", nl, box), False, None
    if cmd == "drop":
        if hand == "":
            return state, True, "hand_empty_place"
        nl = dict(locs)
        nl[hand] = "table"
        return ("", nl, box), False, None
    raise ValueError(cmd)


def verify(state, cmd):
    """The world-state verifier: families the command contradicts, from the TRUE state before it."""
    hand, locs, box = state
    fams = []
    if cmd == "open box":
        if box == "open":
            fams.append("open_opened")
    elif cmd.startswith("pick "):
        o = cmd.split()[1]
        if hand != "":
            fams.append("hand_full_pick")
        if locs[o] == "box" and box == "closed":
            fams.append("pick_inaccessible")
    elif cmd.startswith("place "):
        o = cmd.split()[1]
        if hand == "":
            fams.append("hand_empty_place")
        elif hand != o:
            fams.append("wrong_held")
    elif cmd == "drop":
        if hand == "":
            fams.append("hand_empty_place")
    return fams


def rollout(policy, start, rng, greedy=False):
    """One episode under the planner policy. Returns dict with per-turn records and the outcome."""
    state = start
    turns = []
    for _ in range(BUDGET):
        k = key(*state)
        probs = policy.probs(k)
        cmd = COMMANDS[rng.randrange(len(COMMANDS))] if greedy else \
            rng.choices(COMMANDS, weights=probs.tolist(), k=1)[0]
        fams = verify(state, cmd)
        state, rejected, _ = step(state, cmd)
        turns.append({"key": k, "cmd": cmd, "families": fams, "rejected": rejected})
        if is_success(state):
            return {"turns": turns, "success": True}
    return {"turns": turns, "success": False}
