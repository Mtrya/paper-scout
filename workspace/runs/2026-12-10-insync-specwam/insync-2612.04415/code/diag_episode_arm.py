"""Small diagnostic: why is the toy's episode-spread penalty arm effective at reducing inconsistency
while the paper's EB-ALFRED '+ inconsistency penalty' arm barely moved (72.7->75.7 SR, 7.65->7.85 inc)?

Re-runs the episode and outcome arms for a few iterations with per-group instrumentation
(S, V, K, R per rollout), then decomposes each group's reward variance:
    Var(R) = Var(S) + lambda^2 Var(V) - 2 lambda Cov(S, V)
and reports E[V], P(V=0), P(V>=2 | success), mean K, and the penalty share of reward variance.
Only kept (non-zero-variance) groups produce gradients under DAPO dynamic sampling; both views saved.

Run:  uv run --with numpy python code/diag_episode_arm.py     (writes results_diag.json)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_arms as ra  # noqa: E402
import credit  # noqa: E402

ITERS = 60


def main():
    out = {}
    for arm in ("episode", "outcome"):
        groups = []
        orig = ra.advantages_group

        def wrapped(rollouts, mode, **kw):
            S = [1.0 if r["success"] else 0.0 for r in rollouts]
            V = [sum(1 for t in r["turns"] if t["families"]) for r in rollouts]
            K = [len(r["turns"]) for r in rollouts]
            R = [credit.episode_reward([t["families"] for t in r["turns"]], r["success"],
                                       lam=ra.LAM, phi=ra.PHI)["reward"] for r in rollouts]
            groups.append({"S": S, "V": V, "K": K, "R": R, "kept": max(R) != min(R)})
            return orig(rollouts, mode, **kw)

        ra.advantages_group = wrapped
        ra.ITERS = ITERS
        ra.run_one(arm, 0)
        ra.advantages_group = orig

        def agg(gs):
            vs, vsS, vsV, cov, vsR, ks, p0, pv2 = [], [], [], [], [], [], [], []
            for g in gs:
                S, V, R = np.array(g["S"], float), np.array(g["V"], float), np.array(g["R"], float)
                vsS.append(np.var(S, ddof=1))
                vsV.append(np.var(V, ddof=1))
                cov.append(np.cov(S, V, ddof=1)[0, 1])
                vsR.append(np.var(R, ddof=1))
                ks.extend(g["K"])
                p0.extend(1 for v in V if v == 0)
                pv2.extend(1 for s, v in zip(S, V) if s == 1 and v >= 2)
                vs.extend(V)
            lam = ra.LAM
            n = max(1, len(gs))
            # unfloored linear reward R' = S - lam*V: the decomposition Var(R') = Var(S) + lam^2 Var(V) - 2 lam Cov(S,V)
            # is exact on R'; the actual reward floors successes at phi, which lifts messy successes away from the
            # low mean and can make Var(R) > Var(R').
            shares, shares_u = [], []
            for g in gs:
                S, V, R = np.array(g["S"], float), np.array(g["V"], float), np.array(g["R"], float)
                rp = S - lam * V
                vR, vS = np.var(R, ddof=1), np.var(S, ddof=1)
                vRu = np.var(rp, ddof=1)
                if vR > 1e-9:
                    shares.append((vR - vS) / vR)
                if vRu > 1e-9:
                    shares_u.append((vRu - vS) / vRu)
            return {"groups": len(gs), "mean_V": float(np.mean(vs)), "mean_K": float(np.mean(ks)),
                    "P_V0": len(p0) / max(1, sum(len(g["V"]) for g in gs)),
                    "P_Vge2_given_success": len(pv2) / max(1, sum(sum(g["S"]) for g in gs)),
                    "var_S": float(np.mean(vsS)), "var_V": float(np.mean(vsV)),
                    "cov_SV": float(np.mean(cov)), "var_R": float(np.mean(vsR)),
                    "penalty_share_of_varR": float(np.mean(shares)) if shares else None,
                    "var_R_unfloored": float(np.mean([np.var(np.array(g["S"], float) - lam * np.array(g["V"], float), ddof=1) for g in gs])),
                    "penalty_share_unfloored": float(np.mean(shares_u)) if shares_u else None,
                    "note": f"lambda^2*Var(V)={lam ** 2 * float(np.mean(vsV)):.3f}, "
                            f"-2*lambda*Cov(S,V)={-2 * lam * float(np.mean(cov)):+.3f} (exact on unfloored R'=S-lam*V)"}

        out[arm] = {"kept": agg([g for g in groups if g["kept"]]),
                    "all": agg(groups),
                    "kept_frac": len([g for g in groups if g["kept"]]) / max(1, len(groups))}
    (HERE / "results_diag.json").open("w").write(json.dumps(out, indent=1))
    for arm, d in out.items():
        print(arm, "kept_frac", round(d["kept_frac"], 3))
        for view in ("kept", "all"):
            a = d[view]
            print(f"  {view}: groups={a['groups']} E[V]={a['mean_V']:.2f} meanK={a['mean_K']:.1f} "
                  f"P(V=0)={a['P_V0']:.3f} P(V>=2|succ)={a['P_Vge2_given_success']:.3f}")
            print(f"     Var(S)={a['var_S']:.3f} Var(V)={a['var_V']:.3f} Cov(S,V)={a['cov_SV']:+.3f} "
                  f"Var(R)={a['var_R']:.3f} penalty_share={a['penalty_share_of_varR']}")
            print("    ", a["note"])
    print("saved results_diag.json")


if __name__ == "__main__":
    main()
