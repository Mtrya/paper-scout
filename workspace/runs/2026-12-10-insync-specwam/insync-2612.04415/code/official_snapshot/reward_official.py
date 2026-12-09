"""Episode reward of the RoboLab pool (pure functions, no simulator imports).

    S = 1                       on success
      = progress_w * score      on failure (RoboLab's partial-completion score)
    P = lam * sum_t min(h_t, viol_cap) + fmt_weight * #unparseable decisions
        h_t = action families (common/judge_v5.ACTION) the judge flags at decision t
    reward = max(1 - P, success_floor)                         on success
           = clip(progress_w * score - P, *progress_band)      on failure with score > 0
           = -P                                                 on failure without progress

GRPO is lam = 0 (only the format term remains); InSync is lam = 0.25.
"""
from __future__ import annotations

from common.judge_v5 import ACTION


def decision_violations(families) -> int:
    """Action families plus a format failure of one decision (the pool's per-decision count)."""
    return sum(f in ACTION or f == "format_failure" for f in families)


def episode_reward(success: bool, score: float, turn_families: list[list[str]], *, lam: float,
                   progress_w: float = 0.5, viol_cap: int = 1, fmt_weight: float = 0.25, success_floor: float = 0.6,
                   progress_band: tuple[float, float] = (0.05, 0.499)) -> dict:
    """reward, positive (the outcome part S, clipped like the reward), the capped violation count of one episode and
    turn_penalty, each decision's share of P (what INSYNC_CREDIT=turn charges to that decision)."""
    v = [decision_violations(f) for f in turn_families]
    fmt = [int("format_failure" in f) for f in turn_families]
    turn_penalty = [lam * min(max(0.0, vt - ft), viol_cap) + fmt_weight * ft for vt, ft in zip(v, fmt)]
    P = sum(turn_penalty)
    S = 1.0 if success else progress_w * score
    lo, hi = progress_band
    if success:
        reward = max(S - P, success_floor)
    elif score > 0:
        S = min(max(S, lo), hi)
        reward = min(max(progress_w * score - P, lo), hi)
    else:
        reward = S - P
    return {"reward": float(reward), "positive": float(S), "violations": int(sum(min(x, viol_cap) for x in v)),
            "turn_penalty": [float(x) for x in turn_penalty]}
