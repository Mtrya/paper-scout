"""Three-arm toy RL comparison mirroring InSync's ablation (paper Table 3), with culprit-turn labels.

Arms (identical environment, sampling, init, optimizer; ONLY the advantage allocation differs):
  outcome  : GRPO on the binary task reward (lambda=0)            — paper row "SFT+GRPO"
  episode  : R = S - lam*V with the penalty spread evenly         — paper row "+ inconsistency penalty"
  turn     : R = S - lam*V with Eq. 4 turn-level credit (w_{i,t}) — paper row "+ turn-level credit (INSYNC)"

Protocol mirrored from the paper: group sampling G=8, DAPO dynamic sampling (zero-variance groups
dropped), clipped policy gradient (1 epoch -> ratio 1), KL to the reference (init) policy, entropy
bonus, lam=0.5 / phi=0.2 (EB-ALFRED values).  A "culprit turn" label comes free: the toy verifier
flags exactly the turns whose command contradicts the true state, so
  attribution fidelity = share of negative advantage mass landing on flagged turns,
  culprit negativity   = share of flagged turns that receive negative credit at all
(the outcome-masking failure: in outcome mode, flagged turns inside SUCCESSFUL rollouts get
positive credit).

Run:  uv run --with numpy python code/run_arms.py          (writes results_arms.json)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import toy_env as te  # noqa: E402
from credit import advantages_group  # noqa: E402

ARMS = {"outcome": "outcome", "episode": "episode", "turn": "turn"}
SEEDS = [0, 1, 2]
LAM, PHI = 0.5, 0.2
G = 8                 # rollouts per group
CANDIDATE_GROUPS = 6  # candidate start contexts per step (dynamic sampling keeps the varied ones)
ITERS = 500
LR = 0.05
BETA_KL = 0.03
TAU_ENT = 0.003
EVAL_EVERY = 25
N_CMD = len(te.COMMANDS)
EYE = np.eye(N_CMD)


class Policy:
    """Tabular softmax over symbolic states; logits init to 0 (uniform) = the 'SFT' reference."""

    def __init__(self):
        self.logits = {}

    def z(self, k):
        v = self.logits.get(k)
        if v is None:
            v = self.logits[k] = np.zeros(N_CMD)
        return v

    def probs(self, k):
        z = self.z(k) - self.z(k).max()
        e = np.exp(z)
        return e / e.sum()


def kl_and_ent_grad(probs, ref):
    """d/dz of KL(probs||ref) and of -entropy, for one categorical distribution."""
    r = np.log(probs) - np.log(ref)
    kl = float((probs * r).sum())
    g_kl = probs * (r - kl)
    lp = np.log(probs)
    g_neg_h = probs * (lp - float((probs * lp).sum()))
    return g_kl, g_neg_h


def run_one(arm, seed):
    mode = ARMS[arm]
    rng = random.Random(seed)
    pol = Policy()
    ref = np.ones(N_CMD) / N_CMD
    curves = []
    acc = {"fid": [], "culprit_neg": [], "kept": []}

    for it in range(ITERS):
        rows = []          # (state_key, cmd_idx, advantage, flagged)
        n_kept = 0
        for _ in range(CANDIDATE_GROUPS):
            hand, locs, box = rng.choice(te.TRAIN_CONTEXTS)
            start = (hand, dict(locs), box)
            rolls = [te.rollout(pol, start, rng) for _ in range(G)]
            adv, rewards = advantages_group(rolls, mode, lam=LAM, phi=PHI)
            if max(rewards) == min(rewards):
                continue            # DAPO dynamic sampling: drop zero-variance groups
            n_kept += 1
            for r, a in zip(rolls, adv):
                for t, turn in enumerate(r["turns"]):
                    rows.append((turn["key"], te.COMMANDS.index(turn["cmd"]), a[t], bool(turn["families"])))
        if not rows:
            continue
        # ---- one gradient step: -mean(A log pi) + BETA_KL * KL(pi||ref) - TAU_ENT * H(pi) ----
        per_state = {}
        for k, c, a, _fl in rows:
            per_state.setdefault(k, []).append((c, a))
        for k, ca in per_state.items():
            p = pol.probs(k)
            g = np.zeros(N_CMD)
            for c, a in ca:
                g -= a * (EYE[c] - p)
            g /= len(ca)
            gk, geh = kl_and_ent_grad(p, ref)
            pol.logits[k] = pol.z(k) - LR * (g + BETA_KL * gk + TAU_ENT * geh)

        neg = [abs(a) for _, _, a, _ in rows if a < 0]
        neg_flag = [abs(a) for _, _, a, fl in rows if a < 0 and fl]
        acc["fid"].append(sum(neg_flag) / sum(neg) if neg else float("nan"))
        flagged = [a for _, _, a, fl in rows if fl]
        acc["culprit_neg"].append(sum(1 for a in flagged if a < 0) / len(flagged) if flagged else float("nan"))
        acc["kept"].append(n_kept / CANDIDATE_GROUPS)

        if (it + 1) % EVAL_EVERY == 0 or it == ITERS - 1:
            curves.append({"iter": it + 1, "sr": eval_sr(pol), "inc": eval_inconsistency(pol),
                           "fid": acc["fid"][-1], "culprit_neg": acc["culprit_neg"][-1],
                           "kept": acc["kept"][-1]})
    return {"curves": curves, "final": final_eval(pol),
            "fid_mean": float(np.nanmean(acc["fid"])),
            "culprit_neg_mean": float(np.nanmean(acc["culprit_neg"])),
            "kept_mean": float(np.mean(acc["kept"]))}


def eval_sr(pol):
    ok = 0
    for hand, locs, box in te.EVAL_CONTEXTS:
        st = (hand, dict(locs), box)
        for _ in range(te.BUDGET):
            k = te.key(*st)
            cmd = te.COMMANDS[int(np.argmax(pol.probs(k)))]
            st, _, _ = te.step(st, cmd)
            if te.is_success(st):
                break
        ok += te.is_success(st)
    return ok / len(te.EVAL_CONTEXTS)


def eval_inconsistency(pol, n=40):
    rng = random.Random(777)          # fixed eval draw -> smooth, arm-comparable curves
    flagged = turns = 0
    for i in range(n):
        hand, locs, box = te.EVAL_CONTEXTS[i % len(te.EVAL_CONTEXTS)]
        r = te.rollout(pol, (hand, dict(locs), box), rng)
        turns += len(r["turns"])
        flagged += sum(1 for t in r["turns"] if t["families"])
    return flagged / turns if turns else float("nan")


def final_eval(pol):
    rng = random.Random(1234)
    n = 160
    res = {"sr": 0.0, "families": {}}
    flagged = turns = 0
    for i in range(n):
        hand, locs, box = te.EVAL_CONTEXTS[i % len(te.EVAL_CONTEXTS)]
        r = te.rollout(pol, (hand, dict(locs), box), rng)
        res["sr"] += r["success"]
        turns += len(r["turns"])
        for t in r["turns"]:
            for f in t["families"]:
                res["families"][f] = res["families"].get(f, 0) + 1
            flagged += bool(t["families"])
    res["sr"] /= n
    res["inc"] = flagged / turns if turns else float("nan")
    return res


def main():
    out = {}
    for arm in ARMS:
        out[arm] = []
        for seed in SEEDS:
            r = run_one(arm, seed)
            out[arm].append(r)
            f = r["final"]
            print(f"{arm:8s} seed{seed}: final SR={f['sr']:.3f} inc={f['inc']:.4f} "
                  f"fid={r['fid_mean']:.3f} culprit_neg={r['culprit_neg_mean']:.3f} kept={r['kept_mean']:.3f}",
                  flush=True)
    (HERE / "results_arms.json").open("w").write(json.dumps(out, indent=1))
    print("saved results_arms.json")


if __name__ == "__main__":
    main()
