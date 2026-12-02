"""A3: the next-instruction cost under two conditioning sets.

The paper's H6 compares success on instruction k+1 among cases where both Base and Mid
completed instruction k (`scripts/report_maxA.py:h6`, Fig. 5). That set drops every case where
the change made instruction k fail — the cases that carry the largest cost. This script puts the
conditional estimate beside an unconditional one over the same realized cases, in which a Mid
failure on k counts as a failure on k+1:

    conditional   P(k+1 | Mid) - P(k+1 | Base)   among {Base solved k} and {Mid solved k}
    unconditional P(k+1 | Mid) - P(k+1 | Base)   among {Base solved k}, Mid failure on k -> 0

Both are reported per policy with chain-cluster bootstrap intervals, one-sided (Mid worse).

    python a3_h6.py        # writes out/a3_h6.csv, out/a3.json
"""

from __future__ import annotations

import csv
import json

import common as C


def rows(policy):
    cond, uncond, chains = [], [], []
    for cid, c in C.cases(policy).items():
        d = C.parse(cid)
        if d["track"] not in ("core", "new") or C.CHANNEL.get(d["change_type"]) is None:
            continue
        if c.get("status") or "mid" not in c or c.get("infra"):
            continue
        k, base_len = d["k"] - 1, c.get("len0")
        if base_len is None or k + 1 >= 5 or base_len < k + 1:
            continue  # Base never completed instruction k
        m = c["mid"]
        mid_ok_k = len(m["subtask_success"]) > k and bool(m["subtask_success"][k])
        mid_next = int(len(m["subtask_success"]) > k + 1 and bool(m["subtask_success"][k + 1]) and mid_ok_k)
        base_next = int(base_len >= k + 2)
        uncond.append((base_next, mid_next))
        if mid_ok_k:
            cond.append((base_next, mid_next))
        chains.append(d["chain"])
    return cond, uncond


def main():
    print("== A3 next-instruction cost: conditional (paper) vs unconditional ==")
    out = []
    for p in C.IDS:
        cond, uncond = rows(p)
        # the conditional set is a subset of the unconditional one; bootstrap on the same chains
        cb = [b for b, _ in cond]
        cm = [m for _, m in cond]
        ub = [b for b, _ in uncond]
        um = [m for _, m in uncond]
        chains_cond, chains_un = [], []
        for cid, c in C.cases(p).items():
            d = C.parse(cid)
            if d["track"] not in ("core", "new") or C.CHANNEL.get(d["change_type"]) is None:
                continue
            if c.get("status") or "mid" not in c or c.get("infra"):
                continue
            k, base_len = d["k"] - 1, c.get("len0")
            if base_len is None or k + 1 >= 5 or base_len < k + 1:
                continue
            chains_un.append(d["chain"])
            m = c["mid"]
            if len(m["subtask_success"]) > k and bool(m["subtask_success"][k]):
                chains_cond.append(d["chain"])
        dc, dc_ci = C.diff_ci(chains_un, ub, um)
        dcnd, dcnd_ci = C.diff_ci(chains_cond, cb, cm)
        out.append({"policy": C.NAME[p], "id": p,
                    "n_conditional": len(cond), "n_unconditional": len(uncond),
                    "conditional_pp": round(dcnd, 1), "conditional_ci": [round(v, 1) for v in dcnd_ci],
                    "unconditional_pp": round(dc, 1), "unconditional_ci": [round(v, 1) for v in dc_ci],
                    "mid_sr_k": round(100 * sum(cm) / len(cm), 1) if cm else None,
                    "base_sr_k1_cond": round(100 * sum(cb) / len(cb), 1),
                    "mid_sr_k1_cond": round(100 * sum(cm) / len(cm), 1)})
        print(f"{C.NAME[p]:16s} n={len(cond):4d}/{len(uncond):4d} | conditional {C.fmt(dcnd, dcnd_ci)} | "
              f"unconditional {C.fmt(dc, dc_ci)} | ratio {dc/dcnd:.2f}")

    cs = [r["conditional_pp"] for r in out]
    us = [r["unconditional_pp"] for r in out]
    print(f"range over policies: conditional [{min(cs):+.1f}, {max(cs):+.1f}]  "
          f"unconditional [{min(us):+.1f}, {max(us):+.1f}]")

    (C.OUT / "a3.json").write_text(json.dumps({"per_policy": out,
                                               "range_conditional": [min(cs), max(cs)],
                                               "range_unconditional": [min(us), max(us)]}, indent=1) + "\n")
    with (C.OUT / "a3_h6.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()