"""A2: what actually carries the mid-motion benefit — the queue, or the progress made.

Three contrasts, all on the released per-case rows:
1. Queue share. For the policies with an oracle-flush arm (`mid_oracle`: drop the stale queue
   exactly at the event, `code/CALVIN-MAX/src/calvin_max/rollout.py:288`), compare Mid - Pre
   with flush - Pre. Whatever survives the flush cannot be queue.
2. Group contrast. The four policies with H = Q = 1 (`mid_oracle` would equal Mid, per
   `docs/PREREGISTRATION.md`) replan from the changed view every step; the six chunked
   policies hold a queue. If the benefit were a queue effect the first group would show ~0.
3. Stability. Leave one policy out, leave one change out, on the pooled interaction.

    python a2_mechanism.py      # writes out/a2_*.csv, out/a2.json
"""

from __future__ import annotations

import collections
import csv
import json

import common as C


def flush_rows(policy):
    """Pre, Mid and flush on realized perceptual core cases that have all three."""
    native = C.cases(policy)
    variants = collections.defaultdict(dict)
    path = C.DATA / f"{policy}_maxA_h3" / "results.jsonl"
    if not path.exists():
        return [], [], [], []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r and r["status"] == "completed" and r["arm"] in ("mid_oracle", "mid_rewind"):
            variants[r["case_id"]][r["arm"]] = r
    pre, mid, fl, chains = [], [], [], []
    for cid, c in native.items():
        d = C.parse(cid)
        v = variants.get(cid, {})
        if C.CHANNEL.get(d["change_type"]) != "perceptual" or d["track"] != "core":
            continue
        if c.get("status") or "pre" not in c or "mid" not in c or "mid_oracle" not in v:
            continue
        pre.append(c["pre"]["event_success"])
        mid.append(c["mid"]["event_success"])
        fl.append(v["mid_oracle"]["event_success"])
        chains.append(d["chain"])
    return pre, mid, fl, chains


def main():
    print("== A2.1 queue share: oracle flush (drop the stale queue at the event) ==")
    rows = []
    pre_all, mid_all, fl_all, ch_all = [], [], [], []
    for p in C.IDS:
        pre, mid, fl, chains = flush_rows(p)
        if len(pre) < 20:
            print(f"{C.NAME[p]:16s} no flush rows in the release mirror")
            continue
        tim, tim_ci = C.diff_ci(chains, pre, mid)
        flt, flt_ci = C.diff_ci(chains, pre, fl)
        que, que_ci = C.diff_ci(chains, fl, mid)
        rows.append({"policy": C.NAME[p], "id": p, "n": len(pre),
                     "pre": round(100 * sum(pre) / len(pre), 1), "flush": round(100 * sum(fl) / len(fl), 1),
                     "mid": round(100 * sum(mid) / len(mid), 1),
                     "d_timing_mid_minus_pre": round(tim, 1), "d_timing_ci": [round(v, 1) for v in tim_ci],
                     "d_timing_flush_minus_pre": round(flt, 1), "d_timing_flush_ci": [round(v, 1) for v in flt_ci],
                     "queue_term_mid_minus_flush": round(que, 1),
                     "queue_term_ci": [round(v, 1) for v in que_ci],
                     "queue_share_pct": round(100 * que / tim, 0) if tim else None})
        print(f"{C.NAME[p]:16s} n={len(pre):4d} Pre {rows[-1]['pre']:5.1f} flush {rows[-1]['flush']:5.1f} "
              f"Mid {rows[-1]['mid']:5.1f} | Mid-Pre {C.fmt(tim, tim_ci)}  flush-Pre {C.fmt(flt, flt_ci)}  "
              f"queue term {C.fmt(que, que_ci)} ({rows[-1]['queue_share_pct']:.0f}% of the benefit)")
        pre_all += pre
        mid_all += mid
        fl_all += fl
        ch_all += chains
    pooled_tim = C.diff_ci(ch_all, pre_all, mid_all)
    pooled_flt = C.diff_ci(ch_all, pre_all, fl_all)
    print(f"{f'pooled ({len(rows)})':16s} n={len(pre_all):4d} | Mid-Pre {C.fmt(*pooled_tim)}  flush-Pre {C.fmt(*pooled_flt)}")

    print("\n== A2.2 group contrast: replan-every-step vs chunked (perceptual, realized) ==")
    P = {p: C.pairs_realized(p) for p in C.IDS}
    groups = {"H=1 (replan every step)": C.REPLAN_EVERY_STEP,
              "H>1 (chunked)": [p for p in C.IDS if p not in C.REPLAN_EVERY_STEP]}
    grp = {}
    for label, pol in groups.items():
        o = C.pooled({p: P[p] for p in pol}, n_boot=5000)
        grp[label] = {"policies": [C.NAME[p] for p in pol], **o}
        print(f"{label:24s} perc {C.fmt(o['perceptual']['pp'], o['perceptual']['ci'])}  "
              f"phys {C.fmt(o['physical']['pp'], o['physical']['ci'])}  "
              f"inter {C.fmt(o['interaction']['pp'], o['interaction']['ci'])}  n_perc={o['perceptual']['n']}")

    print("\n== A2.3 per-policy perceptual timing (for the scatter) ==")
    per = {p: C.per_policy_channels(P[p]) for p in C.IDS}
    for p in C.IDS:
        e = per[p]["perceptual"]
        print(f"{C.NAME[p]:16s} H/Q={C.HQ[p][0]}/{C.HQ[p][1]:<2d} perc {C.fmt(e['pp'], e['ci'])} n={e['n']:4d}")

    print("\n== A2.4 stability of the interaction ==")
    loo_p, loo_c = [], []
    for drop in C.IDS:
        o = C.pooled({p: P[p] for p in C.IDS if p != drop}, n_boot=2000)["interaction"]
        loo_p.append({"dropped": C.NAME[drop], "estimate_pp": round(o["pp"], 2), "ci": [round(v, 2) for v in o["ci"]]})
    types = sorted({p[4] for p in P["flower"]})
    for drop in types:
        o = C.pooled({p: C.quad(P[p], keep={c for c in types if c != drop}) for p in C.IDS}, n_boot=2000)["interaction"]
        loo_c.append({"dropped": drop, "estimate_pp": round(o["pp"], 2), "ci": [round(v, 2) for v in o["ci"]]})
    print("drop policy  : " + ", ".join(f"{r['dropped']} {r['estimate_pp']:+.1f}" for r in loo_p))
    print("drop change  : " + ", ".join(f"{r['dropped']} {r['estimate_pp']:+.1f}" for r in loo_c))
    print(f"ranges: policies [{min(r['estimate_pp'] for r in loo_p):+.1f}, {max(r['estimate_pp'] for r in loo_p):+.1f}]  "
          f"changes [{min(r['estimate_pp'] for r in loo_c):+.1f}, {max(r['estimate_pp'] for r in loo_c):+.1f}]")

    out = {"flush": rows, "flush_pooled": {"mid_minus_pre": {"estimate": round(pooled_tim[0], 2), "ci": [round(x, 2) for x in pooled_tim[1]]},
                                           "flush_minus_pre": {"estimate": round(pooled_flt[0], 2), "ci": [round(x, 2) for x in pooled_flt[1]]}},
           "groups": grp, "per_policy_perceptual": {C.NAME[p]: per[p]["perceptual"] for p in C.IDS},
           "loo_policy": loo_p, "loo_change": loo_c}
    (C.OUT / "a2.json").write_text(json.dumps(out, indent=1) + "\n")
    with (C.OUT / "a2_flush.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (C.OUT / "a2_loo.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "dropped", "interaction_pp", "ci_lo", "ci_hi"])
        for kind, rs in (("policy", loo_p), ("change", loo_c)):
            for r in rs:
                w.writerow([kind, r["dropped"], r["estimate_pp"], r["ci"][0], r["ci"][1]])


if __name__ == "__main__":
    main()