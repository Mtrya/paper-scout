"""Verify InSync's reward/credit claims against the official reward.py snapshot and Eq. 4.

Checks (each printed with PASS/FAIL and saved to results_verify_official.json):
  A. viol_cap=1: one decision flagged for 3 families counts like one flagged for 1 (official reward.py).
  B. Success-floor saturation (EB-ALFRED lam=0.5, phi=0.2): the effective penalty P = S - R caps at 0.8 for V >= 2.
  C. The paper's worked example: two successful 2-turn rollouts -> advantages (+0.25, +0.25) and (-0.75, +0.25).
  D. Identity: per-rollout advantage totals are identical between episode and turn modes (200 random groups).
  E. Missed-drop chain: the penalty lands on the turn that UTTERS the inconsistent command; the turn that
     caused the empty hand (the legal drop) keeps positive credit.

Run:  uv run python code/verify_official.py
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --- load the official reward.py verbatim (it imports common.judge_v5; shim the two names it needs) ---
shim = types.ModuleType("common.judge_v5")
shim.ACTION = ("phantom_hold", "missed_drop", "wrong_held", "hand_full", "already_done", "false_completion")
pkg = types.ModuleType("common")
pkg.__path__ = []
sys.modules["common"], sys.modules["common.judge_v5"] = pkg, shim
spec = importlib.util.spec_from_file_location("reward_official", HERE / "official_snapshot" / "reward_official.py")
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)

sys.path.insert(0, str(HERE))
import credit  # noqa: E402

out = {}


def check(name, ok, detail):
    out[name] = {"ok": bool(ok), "detail": detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# A. viol_cap=1 (RoboLab convention): a decision matching 3 error families counts as a single error.
r3 = official.episode_reward(True, 1.0, [["hand_full", "wrong_held", "already_done"], [], []], lam=0.25)
r1 = official.episode_reward(True, 1.0, [["hand_full"], [], []], lam=0.25)
check("A_viol_cap", r3["reward"] == r1["reward"] and r3["turn_penalty"][0] == r1["turn_penalty"][0] == 0.25,
      {"3_families": r3, "1_family": r1,
       "note": "official reward.py line 'lam * min(max(0.0, vt - ft), viol_cap)' with viol_cap=1"})

# B. success-floor saturation with the EB-ALFRED values lam=0.5, phi=0.2 (paper Appendix B.1.3).
sat = {}
for v in (0, 1, 2, 3, 5):
    fams = [["hand_full"]] * v + [[]] * max(0, 3 - v)
    r = official.episode_reward(True, 1.0, fams, lam=0.5, success_floor=0.2)
    sat[v] = {"R": r["reward"], "P_eff": round(1.0 - r["reward"], 10)}
check("B_phi_saturation", all(abs(sat[v]["P_eff"] - min(0.5 * v, 0.8)) < 1e-9 for v in sat),
      {"P_eff_by_V": sat, "formula": "P = min(lam*V, 1-phi) = min(0.5*V, 0.8) on success"})

# C. the paper's worked example (two successful 2-turn rollouts, lam=0.5, phi=0.2).
rolls = [{"success": True, "turns": [{"families": []}, {"families": []}]},
         {"success": True, "turns": [{"families": ["hand_full"]}, {"families": []}]}]
adv, rewards = credit.advantages_group(rolls, "turn", lam=0.5, phi=0.2)
ok = abs(adv[0][0] - 0.25) < 1e-9 and abs(adv[0][1] - 0.25) < 1e-9 and \
     abs(adv[1][0] + 0.75) < 1e-9 and abs(adv[1][1] - 0.25) < 1e-9
check("C_worked_example", ok, {"advantages": adv, "rewards": rewards})

# D. episode/turn modes keep each rollout's advantage total (200 random groups).
rng = random.Random(0)
worst = 0.0
for _ in range(200):
    n = rng.randint(2, 5)
    rs = [{"success": rng.random() < 0.6,
           "turns": [{"families": (["hand_full"] if rng.random() < 0.3 else [])} for _ in range(rng.randint(2, 9))]}
          for _ in range(n)]
    a_ep, _ = credit.advantages_group(rs, "episode", lam=0.5, phi=0.2)
    a_tn, _ = credit.advantages_group(rs, "turn", lam=0.5, phi=0.2)
    for x, y in zip(a_ep, a_tn):
        worst = max(worst, abs(sum(x) - sum(y)))
check("D_total_identity", worst < 1e-9, {"max_abs_diff": worst,
      "note": "sum_t A_turn == sum_t A_episode for every rollout; only the intra-rollout shape differs"})

# E. missed-drop chain: a legal drop empties the hand, the NEXT turn's place is flagged and charged.
chain = [{"success": True, "turns": [{"cmd": c, "families": f} for c, f in [
    ("open box", []), ("pick o2", []), ("place o2", []), ("pick o1", []), ("place o1", [])]]},
         {"success": True, "turns": [{"cmd": c, "families": f} for c, f in [
    ("open box", []), ("pick o2", []), ("drop", []), ("place o2", ["hand_empty_place"]),
    ("pick o2", []), ("place o2", []), ("pick o1", []), ("place o1", [])]]}]
adv_c, rew_c = credit.advantages_group(chain, "turn", lam=0.5, phi=0.2)
b = adv_c[1]
check("E_missed_drop_chain",
      b[3] < 0 and all(x > 0 for i, x in enumerate(b) if i != 3) and b[2] > 0,
      {"rollout_B_per_turn_advantage": [round(x, 4) for x in b],
       "flagged_turn": 3, "cause_turn": 2,
       "note": "turn 3 (0-indexed 2) is the legal 'drop' that emptied the hand: it keeps POSITIVE credit; "
               "turn 4 (0-indexed 3), the 'place o2' uttered with an empty hand, carries the whole penalty"})

json.dump(out, (HERE / "results_verify_official.json").open("w"), indent=1)
print("saved results_verify_official.json")
sys.exit(0 if all(v["ok"] for v in out.values()) else 1)
