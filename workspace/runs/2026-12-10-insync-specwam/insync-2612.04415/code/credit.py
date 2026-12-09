"""Reward and turn-level credit for the toy, mirroring the official InSync implementation.

Reward (official robolab/insync_robolab/reward.py, RoboLab convention: each decision with >=1
verified inconsistency counts as a single error, viol_cap=1; success floor phi):
    S = 1 on success, 0 on failure (the toy has no partial-completion score)
    R = max(S - lam * V, phi)  if S == 1      (Eq. 2 of the paper)
      = S - lam * V            otherwise
Turn-level advantage (official patches/verl/advantage_turn_weight.patch, INSYNC_CREDIT=turn):
    A_{i,t} = Kbar * [ (S_i - Sbar)/K_i  -  P_i * w_{i,t}  +  Pbar/K_i ]
    w_{i,t} = p_{i,t} / sum_t p_{i,t}  (1/K_i when the rollout has no penalty), p = per-turn penalty
    P_i = S_i - R_i  (the EFFECTIVE, success-floored penalty)
Episode mode (INSYNC_CREDIT=episode, i.e. "GRPO + penalty spread evenly"):
    A_{i,t} = Kbar * (R_i - Rbar)/K_i
Outcome-only GRPO is the lambda=0 case of episode mode.
Both modes keep each rollout's advantage total identical (verified in verify_official.py).
"""
from __future__ import annotations


def turn_penalties(turn_families, lam, viol_cap=1):
    """Per-turn penalty mass p_t: lam * min(#families, viol_cap) — the toy has no format failures."""
    return [lam * min(len(f), viol_cap) for f in turn_families]


def episode_reward(turn_families, success, lam=0.5, phi=0.2, viol_cap=1):
    """R_i, S_i and the per-turn penalty shares (mirrors reward.py with score=0 on failure)."""
    p = turn_penalties(turn_families, lam, viol_cap)
    s = 1.0 if success else 0.0
    r = max(s - sum(p), phi) if success else s - sum(p)
    return {"reward": r, "success": s, "turn_penalty": p, "p_eff": s - r}


def advantages_group(rollouts, mode, lam=0.5, phi=0.2, viol_cap=1):
    """Advantage per turn for one GRPO group (same start context), mirroring the official patch.

    rollouts: list of dicts with keys "success" (bool) and "turns" (list with "families").
    mode: "outcome" (lambda=0 episode), "episode" (penalty spread evenly), "turn" (Eq. 4).
    Returns list of per-rollout advantage lists, and the group's rewards.
    """
    eps = [episode_reward([t["families"] for t in r["turns"]], r["success"], lam, phi, viol_cap)
           for r in rollouts]
    if mode == "outcome":
        rewards = [e["success"] for e in eps]
    else:
        rewards = [e["reward"] for e in eps]
    g = len(rollouts)
    rbar = sum(rewards) / g
    kbar = sum(len(r["turns"]) for r in rollouts) / g
    out = []
    if mode in ("outcome", "episode"):
        for r, rew in zip(rollouts, rewards):
            a = kbar * (rew - rbar) / len(r["turns"])
            out.append([a] * len(r["turns"]))
    elif mode == "turn":
        sbar = sum(e["success"] for e in eps) / g
        pbar = sum(e["p_eff"] for e in eps) / g
        for r, e in zip(rollouts, eps):
            p = e["turn_penalty"]
            tot = sum(p)
            k = len(p)
            w = [x / tot for x in p] if tot > 0 else [1.0 / k] * k
            a = [kbar * ((e["success"] - sbar) / k - e["p_eff"] * w[t] + pbar / k) for t in range(k)]
            out.append(a)
    else:
        raise ValueError(mode)
    return out, rewards
