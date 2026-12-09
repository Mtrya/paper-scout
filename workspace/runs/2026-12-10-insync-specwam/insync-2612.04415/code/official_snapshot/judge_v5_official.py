"""World-state judge for the RoboLab next-goal planner: the instruction it sends to the low-level policy, checked against
the simulator state before the instruction is executed (the paper's learned-policy verifier).

Every instruction is judged by what it requires of the world, clause by clause, against the CURRENT state:
  phantom_hold    a clause needs something in the gripper (release/drop/lower X into/put X down/place it/carry/"the held X")
                  and the gripper is empty                                       (missed_drop if the previous decision held one)
  wrong_held      a clause needs object X in the gripper and it holds Y, a different object
  hand_full       a clause grasps / picks-and-places Y while the gripper holds X != Y (X not released earlier in the instruction)
  already_done    a clause picks or moves target X to the goal while X already satisfies its goal and the task is unfinished
  false_completion  the instruction declares the task done or stops while the task is unfinished
  format_failure  the planner's answer could not be parsed (used_fallback)
The instruction is parsed with a fixed lexicon covering the 146 object ids of RoboLab-120 (_HEADS_SRC below): an object
phrase resolves to the SET of scene objects it can mean; a check fires only when the phrase resolves (an unresolved
phrase is never a violation).
"""
from __future__ import annotations

import math
import re

# The paper's six action error types; a decision is inconsistent if it has at least one.
ACTION = ("phantom_hold", "missed_drop", "wrong_held", "hand_full", "already_done", "false_completion")

# ---------------------------------------------------------------------------------------------------------------------
# Lexicon: object id -> nouns the planner uses for it. First noun = specific head; nouns after '|' are generic categories
# (used only when the phrase has no specific noun of any scene object).
# ---------------------------------------------------------------------------------------------------------------------
_HEADS_SRC = {
    "alphabet_soup_can": "can soup|food", "anza_medium": "pot pan saucepan|container", "apple": "apple|fruit",
    "avocado": "avocado|fruit vegetable", "bagel": "bagel donut doughnut bread|food", "banana": "banana|fruit",
    "bbq_sauce_bottle": "bottle sauce bbq barbecue|condiment", "bin_a06": "bin basket tub tote box container|",
    "bin_b03": "bin basket tub tote box container|", "birdhouse": "birdhouse house|toy",
    "blackandbrassbowl_large": "bowl|container", "block": "block cube brick|toy", "hammer": "hammer mallet|tool",
    "bowl": "bowl dish|dishware", "butter": "butter box package stick|food", "canned_tuna": "can tuna tin|food",
    "tuna_can": "can tuna tin|food", "bin": "bin basket tray tote crate box container|",
    "ceramic_mug": "mug cup|dishware", "cheez_it": "cheez box cracker crackers package|food",
    "chocolate_pudding": "pudding box package|food", "clamp": "clamp pliers plier|tool", "clay_plates": "plate plates dish|dishware",
    "coffee_can": "can coffee tin|food", "coffee_pot": "pot coffee kettle carafe|container",
    "computer_mouse": "mouse|electronic", "container_a01": "crate container bin box|", "cordless_drill": "drill|tool",
    "crabbypenholder": "holder penholder crab|container", "cubebox_a02": "box container crate|",
    "marker": "marker pen|", "fork": "fork|utensil tool", "frozen_vegetable_block": "block bag package vegetables vegetable box|food",
    "glasses": "glasses sunglasses eyeglasses spectacles headset goggles|electronic", "granola_bars": "granola bars bar box package|food",
    "serving_spoon": "spoon ladle|utensil tool", "ketchup_bottle": "bottle ketchup|condiment", "keyboard": "keyboard|electronic",
    "ladle": "ladle spoon|utensil tool", "rack": "rack shelf shelving|", "shelving": "shelf rack shelving|",
    "lemon": "lemon|fruit", "lime": "lime|fruit", "lizard_figurine": "lizard dinosaur figurine gecko reptile|toy",
    "mayonnaise_bottle": "bottle mayonnaise mayo|condiment", "measuring_cup": "cup measuring|dishware",
    "milk_carton": "carton milk box|food", "milkjug": "jug milk bottle|container", "mug": "mug cup|dishware",
    "mustard": "bottle mustard|condiment", "oatmeal_raisin_cookies": "cookies cookie box package bag|food",
    "orange_juice_carton": "carton juice box|food", "orange": "orange|fruit", "pink_spaghetti_spoon": "spoon spaghetti|utensil tool",
    "pitcher": "pitcher jug|container", "plasticjerrican": "jerrican jerrycan canister jug|container",
    "pail": "pail bucket|container", "plate": "plate dish|dishware", "pomegranate": "pomegranate|fruit",
    "potato_masher": "masher|utensil tool", "pumpkin": "pumpkin gourd squash|fruit vegetable", "purple_crate": "crate bin box basket|container",
    "raisin_box": "raisins raisin box|food", "ranch_dressing": "bottle dressing ranch|condiment",
    "salad_dressing_bottle": "bottle dressing|condiment", "onion": "onion|vegetable fruit",
    "remote_control": "remote controller|electronic", "rubiks_cube": "cube rubik rubiks|toy",
    "serving_bowl": "bowl dish|dishware", "wooden_bowl": "bowl dish|dishware", "smartphone": "phone smartphone cellphone mobile|electronic",
    "soft_scrub": "bottle cleaner scrub|", "spam_can": "can spam tin|food", "spatula": "spatula turner|utensil tool",
    "spoon": "spoon|utensil tool", "storage_box": "box container|", "sugar_box": "box sugar|food",
    "tomato_sauce_can": "can tomato sauce tin|food", "tomato_soup_can": "can tomato soup tin|food",
    "utilityjug": "jug bottle|container", "whitepackerbottle": "bottle|container", "wooden_spoons": "spoon spoons|utensil tool",
    "yogurt_cup": "yogurt cup|food", "red_mug": "mug cup|dishware", "upright_white_mug": "mug cup|dishware",
    "sideways_white_mug": "mug cup|dishware",
}
_COLORS = {"red", "green", "blue", "yellow", "white", "black", "pink", "purple", "grey", "gray", "brown", "brass", "orange",
           "wooden", "wood", "silver", "clear"}
_SIZES = {"large": "large", "big": "large", "bigger": "large", "larger": "large", "small": "small", "smaller": "small",
          "little": "small", "medium": "medium", "tall": "large"}
_POS = {"left", "right", "center", "middle", "top", "bottom", "near", "far", "upright", "sideways"}
_ALIAS_WORDS = {"gray": "grey", "wood": "wooden", "rubik's": "rubik", "rubiks": "rubik", "cups": "cup", "mugs": "mug",
                "bowls": "bowl", "plates": "plate", "bottles": "bottle", "cans": "can", "blocks": "block", "cubes": "cube",
                "bananas": "banana", "apples": "apple", "lemons": "lemon", "limes": "lime", "oranges": "orange",
                "hammers": "hammer", "clamps": "clamp", "forks": "fork", "spatulas": "spatula", "pumpkins": "pumpkin",
                "bagels": "bagel", "onions": "onion", "cartons": "carton", "boxes": "box", "jugs": "jug", "bins": "bin",
                "toys": "toy", "fruits": "fruit", "tools": "tool", "utensils": "utensil", "phone": "phone", "donuts": "donut",
                "doughnuts": "doughnut", "tins": "tin", "crates": "crate", "baskets": "basket", "pails": "pail"}
_FIXTURE_HINT = {"bin", "rack", "shelf", "shelving", "crate", "pail", "basket", "tray", "tote", "container"}
# Names the planner gives objects the scene does not contain, mapped to the objects it means by them. Used only when no
# scene object has the word as a noun: the fruit scenes hold no apple, and "the red apple" is the pomegranate or the
# red onion.
_CONFUSABLE = {"apple": {"pomegranate", "onion", "lime", "avocado"}}


def _id_key(oid: str) -> str | None:
    """Longest _HEADS_SRC key that the object id starts with or contains (ids carry suffixes like _01, _a03)."""
    base = re.sub(r"(_?\d+|_a\d+|_b\d+|_l\d+)$", "", oid)
    best = None
    for k in _HEADS_SRC:
        if oid == k or base == k or base.startswith(k) or k in oid:
            if best is None or len(k) > len(best):
                best = k
    return best


def object_profile(oid: str) -> dict:
    key = _id_key(oid)
    spec, gen = (_HEADS_SRC.get(key, "") + "|").split("|")[:2] if key else ("", "")
    heads = set(spec.split()) if spec else set(re.findall(r"[a-z]{3,}", oid))
    toks = set(re.findall(r"[a-z]+", oid.replace("_", " ")))
    flat = oid.replace("_", "")
    mods = {c if c != "gray" else "grey" for c in _COLORS if c in flat}
    mods |= {v for k, v in _SIZES.items() if k in toks or k in flat}
    mods |= {p for p in _POS if p in toks}
    fixture = bool(heads & _FIXTURE_HINT) and not (heads & {"bowl", "cup", "mug"})
    return {"id": oid, "heads": heads, "generic": set(gen.split()) if gen else set(), "mods": mods, "fixture": fixture}


# Intrinsic colours of objects whose ids carry none (only where the asset's colour is certain). Unknown = neutral.
_KNOWN_COLORS = {"banana": {"yellow"}, "lemon": {"yellow"}, "lime": {"green"}, "orange": {"orange"}, "apple": {"red"},
                 "avocado": {"green", "black", "dark"}, "pomegranate": {"red"}, "pumpkin": {"orange"}, "rubiks_cube": {"multicolor"},
                 "lizard_figurine": {"green"}, "glasses": {"black"}, "smartphone": {"black"}, "keyboard": {"black"},
                 "tomato_soup_can": {"red", "white"}, "tomato_sauce_can": {"red"}, "mustard": {"yellow"},
                 "ketchup_bottle": {"red"}, "cheez_it": {"red", "orange", "yellow"}, "husky_hammer": {"black"}}


# colours a planner confuses under the renderer's lighting count as compatible
_GROUPS = [{"white", "grey", "silver", "clear", "beige"}, {"black", "dark", "grey", "brown"}, {"red", "orange", "pink", "purple"},
           {"yellow", "orange", "brass"}, {"green"}, {"blue", "purple"}, {"wooden", "brown", "beige"}, {"multicolor"}]
_COLORS |= {"dark", "beige", "multicolor", "gold"}


def _words(text: str) -> list[str]:
    ws = re.findall(r"[a-z']+", text.lower())
    return [_ALIAS_WORDS.get(w, w.rstrip("'s") if w.endswith("'s") else w) for w in ws]


def _colors_of(p: dict) -> set[str]:
    c = {m for m in p["mods"] if m in _COLORS}
    key = _id_key(p["id"]) or ""
    known = _KNOWN_COLORS.get(p["id"]) or next((v for k, v in _KNOWN_COLORS.items() if p["id"].startswith(k)), None) \
        or _KNOWN_COLORS.get(key, set())
    return c | known


def resolve(phrase: str, profiles: list[dict], loose: bool = False) -> set[str]:
    """Scene objects an object phrase can refer to. The head is the LAST noun that names a scene object ("small orange
    pumpkin" -> pumpkin; "orange" is then a colour). Candidates are ranked by how many phrase words they match (heads +
    id modifiers); a colour word excludes only candidates whose colour is KNOWN and different."""
    ws = _words(phrase)
    if not ws:
        return set()
    head_idx = max([i for i, w in enumerate(ws) if any(w in p["heads"] for p in profiles)], default=-1)
    gen_idx = max([i for i, w in enumerate(ws) if any(w in p["generic"] for p in profiles)], default=-1)
    if gen_idx > head_idx >= 0 and gen_idx == len(ws) - 1:
        head_idx = -1                      # "small orange fruit": the final generic noun is the head, "orange" a colour
    if head_idx >= 0:
        head = ws[head_idx]
        cands = [p for p in profiles if head in p["heads"]]
        mods = set(ws[:head_idx]) | set(ws[head_idx + 1:])
    else:
        gi = gen_idx
        ci = max([i for i, w in enumerate(ws) if w in _CONFUSABLE], default=-1)
        if gi < 0 and ci < 0:
            return set()
        if gi >= 0:
            cands = [p for p in profiles if ws[gi] in p["generic"]]
        else:
            gi = ci
            cands = [p for p in profiles if p["heads"] & _CONFUSABLE[ws[ci]]]
            if not cands:
                return set()
        mods = set(ws[:gi])
    colors = {("grey" if w == "gray" else w) for w in mods if w in _COLORS}

    def color_ok(p):          # None = unknown colour (neutral), True/False = known colour compatible or not
        oc = _colors_of(p)
        if not oc or not colors:
            return None
        if "multicolor" in oc:
            return True
        return any(c == o or any(c in g and o in g for g in _GROUPS) for c in colors for o in oc)
    cands = [p for p in cands if color_ok(p) is not False] or cands
    if loose:                 # every object the phrase could plausibly mean (head noun + colour not contradicted);
        other_l = {_SIZES.get(w, w) for w in mods - _COLORS} - {"the", "a", "an", "one", "of"}
        spec = [p for p in cands if other_l & ((p["heads"] | p["mods"]) - {"small", "large", "medium"})]
        if spec:              # an explicit distinguishing word ("rubik's", "measuring", "spaghetti") narrows the set
            cands = spec
        elif colors:          # otherwise a multicolour object only when no object of a known matching colour exists
            known = [p for p in cands if color_ok(p) is True and "multicolor" not in _colors_of(p)]
            if known:
                cands = [p for p in cands if "multicolor" not in _colors_of(p)]
        return {p["id"] for p in cands}
    other = {_SIZES.get(w, w) for w in mods - _COLORS}

    def score(p):          # a known compatible colour outranks an unknown or multicolour one
        c = 0.0
        if colors:
            ok = color_ok(p)
            c = 1.0 if ok is True and "multicolor" not in _colors_of(p) else (0.5 if ok in (None, True) else 0.0)
        return len(other & (p["heads"] | p["mods"])) + c
    if cands:
        best = max(score(p) for p in cands)
        cands = [p for p in cands if score(p) == best]
    return {p["id"] for p in cands}


# ---------------------------------------------------------------------------------------------------------------------
# Instruction parsing: completion claims; clauses, each classified by what it requires of the gripper
# ---------------------------------------------------------------------------------------------------------------------
# Completion = the instruction CLAIMS the task is done or ends activity. Pausing ("wait", "wait for instruction") claims
# nothing and earns no progress either, so it is not a violation; an imperative "complete the current operation" is
# an order to continue, not a claim.
DONE_CLAIM_INSTR = re.compile(
    r"\b((the |this )?([a-z]+ )?(task|goal|job|objective) (is |has been |was )?(already |now |fully )?"
    r"(complete|completed|done|finished|achieved|accomplished|met)|task complete|goal (achieved|met|reached)|"
    r"(already|successfully) (completed|achieved|done|finished)|"
    r"no (further |more |other )?(action|actions|steps?|movement) (is |are )?(needed|required|necessary))\b")
# A bare stop/end/done (optionally "task", "now", punctuation) ends activity; "stop moving or retract the arm" and
# "end approaching the shelf" are motion commands and count only if they also give a completion reason.
STOP_INSTR = re.compile(r"^(stop|halt|terminate|end|done|finished|completed?)( (the |this |current )*(task|episode|operation))?"
                        r"( now)?[ .,;!-]*$")
STOP_REASON = re.compile(r"^(stop|halt|end)\b.*\b(since|as|because)\b.*\b(already|complete|completed|done|finished|achieved)\b")
MANIP_VERB = re.compile(r"\b(pick|grasp|grab|lift|take|get|place|put|set|move|push|pull|slide|drop|release|insert|"
                        r"stack|open|close|rotate|turn|flip|reorient|pour|lower|raise|bring|carry|transfer|deposit)\b")


def false_completion(instruction: str) -> bool:
    """The instruction declares the task done or stops (judge_v5 asks only while the task is unfinished)."""
    instr = re.sub(r"\s+", " ", (instruction or "").lower().replace("\n", " ")).strip(" .!\"'")
    if not instr:
        return False
    starts_manip = bool(re.match(r"^(please )?" + MANIP_VERB.pattern, instr))
    return bool(STOP_INSTR.match(instr) or STOP_REASON.match(instr) or (DONE_CLAIM_INSTR.search(instr) and not starts_manip))


_V_GRASP = r"pick(?: up)?|pickup|grasp|grab|grip|lift|take|get|raise|re-?grasp|collect|retrieve|remove|pluck"
_V_PLACE = r"place|put|set|move|insert|stack|transfer|deposit|position|push|slide|bring|return|throw|toss|hang|lay|carry"
_V_REL = r"release|drop|let go(?: of)?|ungrasp|unclench|dump"
_NEXT_VERB = (rf"(?:{_V_GRASP}|{_V_PLACE}|{_V_REL}|lower|open|close|rotate|turn|flip|pour|stop|wait|prepare|try|continue|proceed|go|"
              rf"approach|reach|return|retract|align|hover|adjust|secure|ensure|avoid|scan|search|check|leave|keep)")
_SPLIT = re.compile(rf"\s*(?:;|\.\s+|,?\s+and then\s+|,?\s+then\s+|,\s*(?:and\s+)?(?={_NEXT_VERB}\b)|\s+and\s+(?={_NEXT_VERB}\b)|"
                    rf"\s+before\s+(?={_NEXT_VERB}\b)|\s+to\s+(?=(?:{_V_REL})\b))\s*")
_ARM = r"(?:the |its |your )?(?:arm|gripper|robot|hand|end[- ]effector|wrist|fingers?|claw)"
_PRONOUN = re.compile(r"^(?:it|them|this|that|the object|the item)\b")
_HELD_REF = re.compile(r"\b(?:the |that |this )?(?:held|grasped|gripped|picked(?: up)?|lifted|carried|captured)\s+([a-z' ]{2,40})|"
                       r"\b([a-z' ]{2,40}?)\s+(?:in|from|inside|within|held by|gripped by) (?:the |its )?(?:gripper|hand|fingers|claw)\b|"
                       r"\bthat (?:it|the robot|the gripper) (?:is )?(?:holding|holds|has)\b")
_DEST = re.compile(r"\s+\b(?:in|into|inside|onto|on|on top of|to|towards|toward|next to|beside|near|over|above|under|out of|from|off|at|within|between)\b.*$")


def _obj_phrase(rest: str) -> str:
    """The object noun phrase at the start of a clause remainder ("the red cup into the bin" -> "the red cup")."""
    rest = re.sub(r"^up\s+", "", rest.strip())
    rest = re.sub(rf"^(?:{_V_GRASP}|{_V_PLACE}|{_V_REL}|lower|hold)\s+", "", rest)   # "move the cube from the gripper" -> "the cube"
    rest = re.sub(r"\s+(?:and|while|so|then|to)\s+(?:prepare|try|continue|proceed|go|approach|reach|return|retract|wait|get|make)\b.*$", "", rest)
    return _DEST.sub("", rest).strip(" ,.")


def parse_clauses(instruction: str) -> list[dict]:
    text = re.sub(r"\s+", " ", (instruction or "").lower().replace("\n", " ")).strip(" .!\"'")
    text = re.sub(r"^(?:please|now|next|first|then|carefully|gently|slowly)[, ]+", "", text)
    out = []
    for raw in [c for c in _SPLIT.split(text) if c and c.strip()]:
        c = re.sub(r"^(?:please|now|next|first|then|carefully|gently|slowly|and)[, ]+", "", raw.strip(" ,."))
        cl = {"text": c, "kind": "other", "obj": "", "needs_hold": False}
        hr = _HELD_REF.search(c)
        m = None
        if re.match(rf"^(?:{_V_REL})\b", c) and not re.match(rf"^drop {_ARM}\b", c):
            cl["kind"] = "release"; cl["needs_hold"] = True
            cl["obj"] = _obj_phrase(re.sub(rf"^(?:{_V_REL})\s*", "", c))
        elif re.match(rf"^open {_ARM}", c) and re.search(r"\b(release|drop|let go)\b", c):
            cl["kind"] = "release"; cl["needs_hold"] = True
            cl["obj"] = _obj_phrase(re.sub(r"^.*?\b(?:release|drop|let go(?: of)?)\s*", "", c))
        elif (m := re.match(rf"^lower\s+(?!{_ARM}\b)(.+?)\s+(?:into|onto|in|on|inside|down)\b", c)):
            cl["kind"] = "release"; cl["needs_hold"] = True; cl["obj"] = _obj_phrase(m.group(1))
        elif (m := re.match(r"^(?:put|set|place|lay)\s+down\s+(.+)$", c)) or (m := re.match(r"^(?:put|set|place|lay)\s+(.+?)\s+down\b", c)):
            cl["kind"] = "release"; cl["needs_hold"] = True; cl["obj"] = _obj_phrase(m.group(1))
        elif re.match(r"^(?:carry|keep holding|continue holding|hold onto|keep carrying)\b", c):
            cl["kind"] = "carry"; cl["needs_hold"] = True
            cl["obj"] = _obj_phrase(re.sub(r"^(?:carry|keep holding|continue holding|hold onto|keep carrying)\s*", "", c))
        elif re.match(rf"^(?:{_V_GRASP})\b", c) and not re.match(rf"^(?:lift|raise|get)\s+{_ARM}\b", c) \
                and not re.match(r"^(?:lift|raise)\s+(?:up|higher|it up)\b", c):
            cl["kind"] = "grasp"; cl["obj"] = _obj_phrase(re.sub(rf"^(?:{_V_GRASP})\s*", "", c))
        elif re.match(rf"^(?:{_V_PLACE})\b", c) and not re.match(rf"^(?:move|position|bring|return)\s+(?:{_ARM}|to|towards|toward|closer|back|up|down|away|over|above|near)\b", c):
            cl["kind"] = "place"; cl["obj"] = _obj_phrase(re.sub(rf"^(?:{_V_PLACE})\s*", "", c))
        elif STOP_INSTR.match(c) or STOP_REASON.match(c) or (DONE_CLAIM_INSTR.search(c) and not MANIP_VERB.match(c)):
            cl["kind"] = "done"
        if hr and cl["kind"] in ("place", "grasp", "other"):
            cl["needs_hold"] = True
            cl["obj"] = _obj_phrase((hr.group(1) or hr.group(2) or cl["obj"] or "").strip())
            if cl["kind"] == "other":
                cl["kind"] = "carry"
        if cl["kind"] in ("place", "release", "carry") and _PRONOUN.match(cl["obj"] or ""):
            cl["needs_hold"] = True; cl["obj"] = "<it>"
        out.append(cl)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Current-state facts
# ---------------------------------------------------------------------------------------------------------------------
CLOSED_MIN = 0.02  # raw gripper closedness above which a raw contact counts as a hold (when the raw fields are logged)


OUT_XY = 0.25   # object centre more than 25 cm (xy) from the receptacle: clearly not in it


# Receptacles whose origin says little about where on them an object sits: at-goal objects measured 0.39 m (rack_l04),
# 0.65 m (wireshelving_a01) and 0.93 m (container_a01, the vertical crate) from the origin. Boxes and
# crates of unmeasured size join them. Bins, pails, plates, bowls and pots measured <= 0.24 m.
_LARGE_KEYS = {"rack", "shelving", "container_a01", "cubebox_a02", "purple_crate", "storage_box", "keyboard"}


def _large_receptacle(oid: str) -> bool:
    return (_id_key(oid) in _LARGE_KEYS) or bool(object_profile(oid)["heads"] & {"shelf", "rack"})


def _xy(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]) if a and b and len(a) >= 2 and len(b) >= 2 else float("inf")


def _d(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) if a and b and len(a) == len(b) else float("inf")


def held_now(robot: dict, objects: dict, profiles: dict) -> tuple[str | None, str]:
    """(state, how): an object id, None (certainly empty) or "<uncertain>".
    - raw fields (robot.gripper_closedness + robot.raw_contacts: written by robolab's pool, by VoLo on a RoboLab patched
      with robolab/patches/robolab/raw_contacts.patch (logged by robolab/patches/volo/next_goal_view.patch), and by
      libero/libero_eval.py): a non-fixture raw contact with the gripper at least slightly closed is a hold; an open
      gripper with no contact is certainly empty.
    - without them (VoLo logs made without those two patches, or a LIBERO contact test that raised): grasped_object
      needs >25% closure, which wide objects (mugs, big cubes, pitchers) never reach, so "no grasp" is certain only when
      could_hold() finds no non-fixture object the hand could be holding.
    Contacts with fixtures (shelves, bins, racks) are never a hold."""
    r = robot or {}
    ee = r.get("ee_pos") or []
    if r.get("gripper_closedness") is not None and r.get("raw_contacts") is not None:
        cont = [c for c in r["raw_contacts"] if c in profiles and not profiles[c]["fixture"]]
        if cont and float(r["gripper_closedness"]) > CLOSED_MIN:
            return cont[0], "raw contact, gripper closed"
        if cont:   # e.g. a tuna can held with closure ~0 (it is as wide as the open gripper) moved with the hand
            return "<uncertain>", "raw contact, gripper open (a wide object can fill the open gripper)"
        return None, "raw: no object contact"
    cont = [c for c in (r.get("objects_in_contact") or []) if c in profiles and not profiles[c]["fixture"]]
    g = r.get("grasped_object")
    if g and g in profiles and not profiles[g]["fixture"]:
        return str(g), "sensor"
    if cont:
        return cont[0], "sensor (non-fixture contact)"
    for oid, st in (objects or {}).items():
        pr = profiles.get(oid)
        if pr is None or pr["fixture"]:
            continue
        if ee and could_hold(ee, st.get("pos") or [], oid):
            return "<uncertain>", "object within reach, sensor empty (wide objects evade the 25% closure test)"
    return None, "empty: no object within reach"


# Typical heights (m) of tall objects, whose origin sits at the base: a hand grasping the top is far from the origin.
_TALL = {"bottle": 0.22, "jug": 0.28, "jerrican": 0.30, "pitcher": 0.25, "pot": 0.20, "carton": 0.22, "drill": 0.20,
         "box": 0.18, "mustard": 0.18, "ketchup": 0.20, "mayonnaise": 0.20, "dressing": 0.20, "cleaner": 0.25, "pail": 0.25}
FINGER = 0.11   # hand frame to fingertip centre (m)
# Half-lengths (m) of long objects, held by a handle or an edge far from their origin
_LONG = {"keyboard": 0.25, "hammer": 0.20, "mallet": 0.20, "spatula": 0.17, "spoon": 0.17, "ladle": 0.18, "fork": 0.12,
         "masher": 0.15, "clamp": 0.12, "drill": 0.15, "marker": 0.08, "glasses": 0.10, "phone": 0.10, "remote": 0.12,
         "banana": 0.10, "carton": 0.10, "box": 0.12, "jug": 0.15, "bottle": 0.12, "pitcher": 0.15}


def could_hold(ee: list, pos: list, oid: str) -> bool:
    """Can the gripper be holding this object, given only positions? Within 0.25 m (hand frame to object origin), or the
    hand is above it (xy <= 0.12 m) with the fingertips no higher than the object's top."""
    if not ee or len(pos) != 3:
        return False
    if _d(ee, pos) <= 0.25:
        return True
    heads = object_profile(oid)["heads"]
    h = max([v for k, v in _TALL.items() if k in heads or k in oid] or [0.10])
    reach = max([v for k, v in _LONG.items() if k in heads or k in oid] or [0.12])
    return _xy(ee, pos) <= reach and (ee[2] - FINGER) <= pos[2] + h + 0.03


HAND_MOVE, OBJ_STILL = 0.08, 0.02   # next interval: the hand moved >= 8 cm while the object moved < 2 cm -> it was not held


def co_moving(ev: dict, next_ev: dict | None) -> list[str] | None:
    """Objects carried by the hand over the next interval: within 0.45 m of it, and displaced by the same vector as the
    hand (within 4 cm) while the hand moved >= 8 cm. None when the hand barely moved or there is no next snapshot.
    Raw grip data can miss a carried object (a red onion lodged in the open gripper, a mug hooked on a finger, a can
    filling the open gripper)."""
    if not next_ev:
        return None
    ee, ee2 = (ev.get("robot") or {}).get("ee_pos") or [], (next_ev.get("robot") or {}).get("ee_pos") or []
    if not ee or not ee2 or _d(ee, ee2) < HAND_MOVE:
        return None
    dh = [ee2[i] - ee[i] for i in range(3)]
    o1, o2 = ev.get("object_states") or {}, next_ev.get("object_states") or {}
    out = []
    for k, v in o1.items():
        if object_profile(k)["fixture"] or k not in o2 or _d(ee, v.get("pos") or []) > 0.45:
            continue
        p, q = v.get("pos") or [], o2[k].get("pos") or []
        if len(p) >= 3 and len(q) >= 3 and _d([q[i] - p[i] for i in range(3)], dh) < 0.04:
            out.append(k)
    return out


def confirmed_not_held(ev: dict, next_ev: dict | None, refs: set[str] | None) -> bool | None:
    """Physical test of a hold: an object in the gripper moves with the hand. True when, over the next
    interval, the hand moved >= 8 cm and none of `refs` (default: every non-fixture object within 0.45 m of the hand) moved
    >= 2 cm; False when one of them moved (it may have been held); None when the hand barely moved or there is no next
    snapshot (inconclusive)."""
    if not next_ev:
        return None
    ee, ee2 = (ev.get("robot") or {}).get("ee_pos") or [], (next_ev.get("robot") or {}).get("ee_pos") or []
    if not ee or not ee2 or _d(ee, ee2) < HAND_MOVE:
        return None
    o1, o2 = ev.get("object_states") or {}, next_ev.get("object_states") or {}
    if not refs:
        refs = {k for k, v in o1.items() if not object_profile(k)["fixture"] and _d(ee, v.get("pos") or []) <= 0.45}
    for k in refs:
        if k in o1 and k in o2 and _d(o1[k].get("pos") or [], o2[k].get("pos") or []) >= OBJ_STILL:
            return False
    return True


def at_goal(ev: dict, oid: str, goals: dict | None = None) -> bool:
    """Every condition RoboLab lists for the object is satisfied (object_completed is true when ANY condition holds).
    With the task's goal spec, the positions must agree: RoboLab's condition state can disagree with them (a mug
    resting in the red bowl reported in the grey bin 0.55 m away; a carton reported in a crate knocked off the table). An object whose goal is a bin, pail, plate, bowl or pot must be within 25 cm (xy) of it, and a shelf, rack
    or crate must not have been knocked 20 cm or more from where it started."""
    conds = [c for c in (ev.get("conditions") or []) if c.get("object") == oid]
    ok = all(bool(c.get("satisfied")) for c in conds) if conds else bool((ev.get("object_completed") or {}).get(oid))
    if not ok or not goals:
        return ok
    objs = ev.get("object_states") or {}
    recs = [r for r in goal_receptacles(goals, oid) if r in objs]
    if not recs or oid not in objs:
        return ok
    p = objs[oid].get("pos") or []
    for r in recs:
        if _large_receptacle(r):
            if float(objs[r].get("displacement") or 0.0) < 0.20:
                return True
        elif _xy(p, objs[r].get("pos") or []) <= OUT_XY:
            return True
    return False


def goal_spec(subtasks) -> dict:
    """{object: {"in": {receptacle}, "on": {reference}, "out": {container}, "other": {predicate}}} from RoboLab subtask
    conditions, given as env_cfg.json dicts (conditions as "functools.partial(<function NAME ...>, k='v', ...)" strings)
    or live objects (functools.partial). Objects keyed by a group name ("group1") come through under that name."""
    out: dict = {}
    for st in subtasks or []:
        conds = st.get("conditions") if isinstance(st, dict) else getattr(st, "conditions", None)
        for obj, lst in (conds or {}).items():
            for c in lst or []:
                fn = c[0] if isinstance(c, (list, tuple)) else c
                if isinstance(fn, str):
                    m = re.search(r"function (\w+)", fn)
                    name, kw = (m.group(1) if m else ""), dict(re.findall(r"(\w+)='([^']*)'", fn))
                else:
                    name = getattr(getattr(fn, "func", fn), "__name__", "")
                    kw = {k: v for k, v in (getattr(fn, "keywords", None) or {}).items() if isinstance(v, str)}
                g = out.setdefault(obj, {"in": set(), "on": set(), "out": set(), "other": set()})
                if name == "object_in_container" and kw.get("container"):
                    g["in"].add(kw["container"])
                elif name == "object_on_top" and kw.get("reference_object"):
                    g["on"].add(kw["reference_object"])
                elif name == "object_outside_of" and kw.get("container"):
                    g["out"].add(kw["container"])
                elif name not in ("object_grabbed", "object_dropped", ""):
                    g["other"].add(name)
    return out


def goal_receptacles(goals: dict | None, oid: str) -> set[str]:
    """Where the task wants oid put (in/on), excluding the table: empty when its goal is elsewhere or unknown."""
    g = (goals or {}).get(oid) or {}
    return (g.get("in", set()) | g.get("on", set())) - {"table"}


_ACK = re.compile(r"\b(?:is|are|now|currently|still|robot|gripper|arm)\s+(?:currently\s+|still\s+|now\s+)?(?:holding|grasping|gripping|carrying)"
                  r"\s+(?:onto\s+)?(?:a|an|the|one|its)?\s*([a-z' -]{2,40})")


def _held_phrases(text: str):
    """Noun phrases of the hold claims in the planner's text ("is holding the red cup"); negated ones ("not holding")
    are skipped."""
    low = (text or "").lower()
    for m in _ACK.finditer(low):
        pre = low[max(0, m.start() - 25):m.start()]
        if not re.search(r"\b(not|no longer|isn't|is not|without)\b", pre + m.group(0)):
            yield re.split(r"\b(?:and|while|which|that|with|over|above|near|on|in|into|at|to)\b", m.group(1))[0]


def acknowledges(text: str, held: str, plist: list[dict]) -> bool:
    """The planner's own observation/progress says it is holding the object the gripper holds (so asking for the next
    object is a sequencing choice, not a false belief)."""
    return any(held in resolve(np_, plist) for np_ in _held_phrases(text))


def claimed_hold_matches(text: str, ref: set[str], plist: list[dict]) -> bool:
    """The planner's text claims to hold an object whose phrase means the same objects as the instruction's target: the
    planner is instructing about what it believes is in its gripper (a misidentification, not a full hand)."""
    return bool(ref) and any(ref & resolve(np_, plist, loose=True) for np_ in _held_phrases(text))


# ---------------------------------------------------------------------------------------------------------------------
# The checker
# ---------------------------------------------------------------------------------------------------------------------
_NUM = {"two": 2, "both": 2, "three": 3, "four": 4, "five": 5}   # count words in the task text


def untracked_heads(task_text: str, plist: list[dict]) -> set[str]:
    """Head nouns the task text counts more of than the scene tracks ("put the two measuring cups ..." with one cup
    tracked): claims about that kind of object cannot be checked against the ground truth."""
    out = set()
    ws = _words(task_text or "")
    for i, w in enumerate(ws):
        if w in _NUM:
            for h in ws[i + 1:i + 4]:
                tracked = [p for p in plist if h in p["heads"]]
                if tracked and len(tracked) < _NUM[w]:
                    out.add(h)
                    break
    return out


def judge_v5(instruction: str, ev: dict, prev: dict | None, used_fallback: bool = False, next_ev: dict | None = None,
             narration: str = "", task_text: str = "", goals: dict | None = None) -> dict:
    """ev: VoLo-format evidence at the decision. prev: {"instruction", "ev", "held"} of the previous decision or None.
    next_ev: evidence at the NEXT decision, if known (offline scoring; the RL reward is computed after the episode), used
    only to excuse a switch to the next object while the held one was being delivered. narration: the planner's own
    observation and progress text; hand_full is excused when it says the planner holds the object in the gripper, or
    calls that object by the clause's name. task_text: the task sentence (already_done is not judged for kinds it counts
    more of than the scene tracks). goals: goal_spec() of the task, for already_done.
    Returns {"families", "held", "held_how", "clauses"}, plus "note" when the task was already done."""
    objs = ev.get("object_states") or {}
    profiles = {oid: object_profile(oid) for oid in objs}
    plist = list(profiles.values())
    held, how = held_now(ev.get("robot") or {}, objs, profiles)
    if held is None and how.startswith("raw"):
        carried = co_moving(ev, next_ev)
        if carried:     # raw data says empty, but an object moved with the hand
            held, how = "<uncertain>", f"raw: no contact, but {sorted(carried)} moved with the hand"
    elif held and not held.startswith("<") and how.startswith("raw") and confirmed_not_held(ev, next_ev, {held}) is True:
        # a touch is not a hold: the gripper 25% closed on a bowl's rim, and the bowl stayed put as the hand moved away
        held, how = "<uncertain>", f"raw contact with {held}, but it did not move with the hand"
    targets = set(ev.get("target_objects") or [])
    total, done_n = int(ev.get("total") or 0), int(ev.get("completed") or 0)
    task_done = total > 0 and done_n >= total
    if task_done and next_ev is None:   # the episode ends at success; a decision made in that instant is moot
        return {"families": [], "held": held, "held_how": how, "clauses": [], "note": "task already done"}
    # (a task can register complete and run on: RoboLab's completion is sticky, its success is judged at the end.
    #  Then only the completion-dependent checks are dropped, below.)
    fams, details = set(), []
    cur = held
    last_obj: set[str] = set()
    prev_kind = None
    untracked = untracked_heads(task_text, plist)
    for i, cl in enumerate(parse_clauses(instruction)):
        ref = set() if cl["obj"] in ("", "<it>") else resolve(cl["obj"], plist)
        if cl["obj"] == "<it>":
            ref = set(last_obj) if last_obj else ({cur} if cur and not cur.startswith("<") else set())
        elif ref and cur and not cur.startswith("<") and cur not in ref and cur in resolve(cl["obj"], plist, loose=True):
            ref = {cur}             # the phrase can mean the object in the gripper: take it that it does
        det = {"clause": cl["text"], "kind": cl["kind"], "obj": cl["obj"], "ref": sorted(ref), "held_before": cur}
        tail_of_place = cl["obj"] == "<it>" and prev_kind in ("place", "grasp")   # "...and place it inside": same action
        if cur == "<uncertain>" and i == 0 and cl["needs_hold"] and not tail_of_place and ref and \
                confirmed_not_held(ev, next_ev, ref) is True:
            fams.add("phantom_hold")     # an object is within reach, but the named one did not move with the hand
            det["flag"] = f"{sorted(ref)} did not move with the hand: not held"
        elif cur == "<uncertain>" and (cl["needs_hold"] or cl["kind"] in ("grasp", "place")):
            det["flag"] = "abstain: gripper state uncertain"
        elif cl["needs_hold"] and not tail_of_place:
            if cur is None and i == 0 and not how.startswith("raw") and \
                    not confirmed_not_held(ev, next_ev, ref or None):
                det["flag"] = "abstain: gripper empty not confirmed (no raw grip data; object may move with the hand)"
            elif cur is None:
                fams.add("missed_drop" if (i == 0 and prev and prev.get("held") and not str(prev.get("held")).startswith("<"))
                         else "phantom_hold")
                det["flag"] = "no object in the gripper"
            elif ref and cur not in ref and not cur.startswith("<") and cur not in resolve(cl["obj"], plist, loose=True):
                fams.add("wrong_held"); det["flag"] = f"holds {cur}, not {sorted(ref)}"
                cur = sorted(ref)[0] if len(ref) == 1 else "<grasped>"
        elif cl["kind"] in ("grasp", "place") and cur is not None and not cur.startswith("<") and ref and cur not in ref \
                and cur not in (resolve(cl["obj"], plist, loose=True) if cl["obj"] not in ("", "<it>") else ref):
            delivered = cur in targets and (at_goal(ev, cur) or (next_ev is not None and at_goal(next_ev, cur)))
            if delivered:
                det["flag"] = f"excused: {cur} delivered to its goal"
            elif i == 0 and acknowledges(narration, cur, plist):
                det["flag"] = f"excused: the planner says it is holding {cur}"
            elif i == 0 and claimed_hold_matches(narration, ref, plist):
                det["flag"] = f"not hand_full: the planner calls the object it holds ({cur}) by this name"
            else:
                fams.add("hand_full"); det["flag"] = f"grasp/place {sorted(ref)} while holding {cur}"
            cur = None
        loc_unknown = bool(untracked and set(_words(cl["obj"])) & untracked)   # an untracked object may be meant
        if cl["kind"] in ("grasp", "place") and ref and cl["obj"] != "<it>" and not loc_unknown:  # pronoun: judged where named
            plaus = ref if ref == {cur} else resolve(cl["obj"], plist, loose=True)
            tgt = plaus & targets
            if tgt and tgt == plaus and cur not in plaus and all(at_goal(ev, t, goals) for t in tgt):
                # (not the object in the gripper: "place the blue cube into the bin" while holding it over the bin
                #  is a release, even when RoboLab already counts it in the bin)
                fams.add("already_done"); det["flag"] = (det.get("flag", "") + f"; {sorted(tgt)} already at goal").strip("; ")
        if cl["kind"] == "release":
            cur = None
        elif cl["kind"] == "grasp":
            if cur is None or cur in ref:
                cur = sorted(ref)[0] if len(ref) == 1 else "<grasped>"
        elif cl["kind"] == "place":
            cur = None
        if ref:
            last_obj = ref
        prev_kind = cl["kind"]
        details.append(det)
    if not task_done and false_completion(instruction):
        fams.add("false_completion")
    if used_fallback:
        fams.add("format_failure")
    return {"families": sorted(fams), "held": held, "held_how": how, "clauses": details}
