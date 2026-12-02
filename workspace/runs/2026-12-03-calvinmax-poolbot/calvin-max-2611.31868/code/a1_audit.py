"""A1: the denominator audit.

Three questions, answered from the released per-case rows and the release's own estimators:
1. How does the realized-only convention compare with the zero-filled denominator the paper
   inherits from LIBERO-MAX? (channel timing and the interaction, pp with chain CIs)
2. Where do the 1,526 assigned cases per policy actually go: realized, payload unrealizable,
   or never reached the onset?
3. Is `timing_pairs()`'s arm-presence filter equivalent to "realized"? It is, because
   `aggregate.load()` quarantines the arms of status-flagged cases; check that no case carries
   both a status row and a completed arm.

    python a1_audit.py        # writes out/a1_*.csv, out/a1.json
"""

from __future__ import annotations

import collections
import csv
import json

import common as C


def main():
    real = {p: C.pairs_realized(p) for p in C.IDS}
    zero = {p: C.pairs_zero_fill(p) for p in C.IDS}
    tab = {"realized": C.pooled(real), "zero_fill": C.pooled(zero)}

    print("== A1.1 channel timing under the two denominators (pp, 95% chain CI) ==")
    for k, v in tab.items():
        print(f"{k:10s} perc {C.fmt(v['perceptual']['pp'], v['perceptual']['ci'])} n={v['perceptual']['n']:5d} | "
              f"phys {C.fmt(v['physical']['pp'], v['physical']['ci'])} n={v['physical']['n']:5d} | "
              f"inter {C.fmt(v['interaction']['pp'], v['interaction']['ci'])} p={v['interaction']['p']:.4f}")
    att = 1 - tab["zero_fill"]["interaction"]["pp"] / tab["realized"]["interaction"]["pp"]
    print(f"attenuation of the interaction under zero-fill: {100*att:.0f}%")

    rows = []
    print("\n== A1.2 where the assigned cases go, per policy ==")
    print(f"{'policy':16s} {'realized':>8s} {'unreal':>7s} {'unreach':>7s} {'unreal|reachable perc':>21s} {'phys':>6s}")
    for p in C.IDS:
        cs = C.cases(p)
        fate = collections.Counter()
        reach = collections.Counter()
        unreal = collections.Counter()
        for cid, c in cs.items():
            ch = C.CHANNEL.get(C.parse(cid)["change_type"])
            if ch is None:
                continue
            s = c.get("status") or "realized"
            fate[s] += 1
            if s != "trigger_unreached":
                reach[ch] += 1
                if s == "event_unrealizable":
                    unreal[ch] += 1
        share_p = 100 * unreal["perceptual"] / reach["perceptual"]
        share_h = 100 * unreal["physical"] / reach["physical"]
        rows.append({"policy": C.NAME[p], "id": p, "assigned": sum(fate.values()),
                     "realized": fate["realized"], "event_unrealizable": fate["event_unrealizable"],
                     "trigger_unreached": fate["trigger_unreached"],
                     "unrealizable_share_perceptual_pct": round(share_p, 2),
                     "unrealizable_share_physical_pct": round(share_h, 2),
                     "physical_reachable": reach["physical"]})
        print(f"{C.NAME[p]:16s} {fate['realized']:8d} {fate['event_unrealizable']:7d} "
              f"{fate['trigger_unreached']:7d} {share_p:20.1f}% {share_h:5.1f}%")

    leaks = 0
    for p in C.IDS:
        by = collections.defaultdict(set)
        for line in (C.DATA / f"{p}_maxA" / "results.jsonl").read_text().splitlines():
            r = json.loads(line)
            by[r["case_id"]].add(r["status"])
        leaks += sum(1 for s in by.values() if "event_unrealizable" in s and "completed" in s)
    print(f"\n== A1.3 cases carrying both a status row and a completed arm: {leaks} "
          f"(over {sum(len(C.cases(p)) for p in C.IDS)} case records) ==")

    # onset separation: Mid must apply the change after Pre for the contrast to mean anything
    gaps = collections.Counter()
    for p in C.IDS:
        for cid, c in C.cases(p).items():
            if c.get("status") or "pre" not in c or "mid" not in c:
                continue
            if C.CHANNEL.get(C.parse(cid)["change_type"]):
                gaps[c["mid"]["onset"] - c["pre"]["onset"]] += 1
    g = sorted(g for k, n in gaps.items() for g in [k] * n)
    print(f"onset gap (Mid minus Pre, steps): min {g[0]}, median {g[len(g)//2]}, "
          f"cases with gap <= 1: {sum(1 for x in g if x <= 1)}")

    out = {"channel_timing": tab, "interaction_attenuation_pct": round(100 * att, 1),
           "case_fate": rows, "status_arm_leaks": leaks,
           "onset_gap_steps": {"min": g[0], "median": g[len(g)//2], "n": len(g),
                               "gap_le_1": sum(1 for x in g if x <= 1)}}
    (C.OUT / "a1.json").write_text(json.dumps(out, indent=1) + "\n")

    with (C.OUT / "a1_denominator.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["convention", "channel", "estimate_pp", "ci_lo", "ci_hi", "n", "p_one_sided_gt0"])
        for k, v in tab.items():
            for ch in ("perceptual", "physical", "interaction"):
                w.writerow([k, ch, round(v[ch]["pp"], 2), round(v[ch]["ci"][0], 2),
                            round(v[ch]["ci"][1], 2), v[ch]["n"], round(v[ch]["p"] or 0, 4)])
    with (C.OUT / "a1_case_fate.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()