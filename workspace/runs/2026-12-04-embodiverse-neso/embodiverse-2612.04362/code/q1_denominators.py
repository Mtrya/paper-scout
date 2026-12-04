"""Q1: denominator, coverage and resolvability audit for EmbodiVerse.

Reads only public artifacts: the site's task catalog, the HF release manifest,
three leaderboard payloads, and the paper's Table 6 counts (transcribed in
common.py with source line numbers). Writes results/q1.json and prints a report.

Run:  python3 q1_denominators.py
"""

from __future__ import annotations

import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import common as C

OUT = Path(__file__).parent / "results"


def pct(s: int, n: int) -> float:
    return 100.0 * s / n


def round1(x: float) -> float:
    return float(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def feasible_counts(rate: float, n_max: int = 503) -> list[tuple[int, int]]:
    """All (successes, n) with n <= n_max that round to `rate` at one decimal."""
    out = []
    for n in range(1, n_max + 1):
        s = max(0, min(n, round(rate * n / 100)))
        for cand in {s - 1, s, s + 1}:
            if 0 <= cand <= n and round1(pct(cand, n)) == rate:
                out.append((cand, n))
    return out


def wilson(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (centre - half), 100 * (centre + half))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial interval by monotone bisection on the binomial CDF."""
    def cdf(x: int, p: float) -> float:
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(x + 1))

    def bisect(f, lo: float, hi: float) -> float:
        # f is monotone with f(lo) and f(hi) of opposite sign
        for _ in range(120):
            mid = (lo + hi) / 2
            if (f(mid) < 0) == (f(lo) < 0):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else bisect(lambda p: (1 - cdf(k - 1, p)) - alpha / 2, 0.0, 1.0)
    upper = 1.0 if k == n else bisect(lambda p: cdf(k, p) - alpha / 2, 0.0, 1.0)
    return 100 * lower, 100 * upper


def mcnemar_best_case(d: int, b_max: int = 5) -> list[dict]:
    """Two-sided exact McNemar p for gap d, as a function of the losing side b."""
    rows = []
    for b in range(b_max + 1):
        a = b + d
        n = a + b
        tail = sum(math.comb(n, i) for i in range(a, n + 1)) / 2 ** n
        rows.append({"a": a, "b": b, "discordant": n, "p_two_sided": min(1.0, 2 * tail)})
    return rows


def main() -> None:
    cat, man = C.load_catalog(), C.load_manifest()
    lb100, lb500, lbd = (C.load_lb(n) for n in
                         ("leaderboard-100.js", "leaderboard-500.js", "leaderboard-disruptions.js"))
    tasks = {t["id"]: t for t in cat["tasks"]}
    bodies = {e["id"]: e for e in cat["embodiments"]}
    released = set(man["tasks"])
    withdrawn = man.get("withdrawn_tasks", {})
    catalog_only = set(tasks) - released

    # ---------- A. coverage funnel ----------
    per_body = {}
    for t in cat["tasks"]:
        per_body.setdefault(t["bodyId"], []).append(t["id"])
    funnel = {
        "claimed_tasks_paper": 1000,          # paper :14, :22; site index.html "1,000 Physical tasks"
        "claimed_bodies_paper": len(bodies),   # table 1 has 143 rows; catalog has 143 embodiments
        "catalog_tasks": len(tasks),           # site task-gallery.js, asOf 2026-11-18
        "catalog_bodies_with_tasks": len(per_body),
        "catalog_subcategories": len({t["subcategory"] for t in cat["tasks"]}),
        "docs_listed_releases": 100,           # docs/tasks.md table rows
        "manifest_live_releases": man["task_count"],
        "withdrawn": withdrawn,
        "catalog_bodies_without_any_task": len(bodies) - len(per_body),
        "released_bodies": len({man["tasks"][k]["embodiment"] for k in released}),
        "bodies_without_runnable_shard": len(bodies)
        - len({man["tasks"][k]["embodiment"] for k in released}),
        
        "release_overlaps_catalog": len(released - set(tasks)) == 0,
        "tasks_per_body": dict(sorted(
            __import__("collections").Counter(len(v) for v in per_body.values()).items())),
        "unreleased_bodies_by_subcategory": dict(sorted(
            __import__("collections").Counter(
                bodies[b]["subcategory"] for b in bodies if b not in per_body).items())),
    }
    # domain split of the 500 catalog set, from the task-id T prefix
    dom500 = {}
    for t in tasks.values():
        family = C.DOMAIN_BY_PREFIX[C.t_family(t["id"])]
        dom500[family] = dom500.get(family, 0) + 1
    funnel["catalog_domain_split"] = dom500
    dom98 = {}
    for k, v in man["tasks"].items():
        dom98[v["domain"]] = dom98.get(v["domain"], 0) + 1
    funnel["live_domain_split"] = dom98
    funnel["docs_domain_split"] = C.DOCS_DOMAIN_COUNTS

    # ---------- B. 100-set: one episode per task ----------
    board_alias = {"Claude Fable 5.2": "Claude 5.2 Fable"}
    set100 = {
        "reported": C.PAPER_100_RATES,
        "denominator": 100,
        "implied_successes": {k: round(v) for k, v in C.PAPER_100_RATES.items()},
        "leaderboard_models": sorted(lb100["successRates"]),
        "leaderboard_missing_from_baselines": [
            k for k in C.PAPER_100_RATES
            if board_alias.get(k, k) not in
            [b["name"] for b in lb100["baselines"].values()]],
        "rate_matches_leaderboard": {
            b["name"]: {"paper": C.PAPER_100_RATES.get(
                {v: k for k, v in board_alias.items()}.get(b["name"], b["name"])),
                "board": lb100["successRates"][k],
                "equal": C.PAPER_100_RATES.get(
                    {v: k for k, v in board_alias.items()}.get(b["name"], b["name"]))
                == lb100["successRates"][k]}
            for k, b in lb100["baselines"].items()},
    }
    # resource tuple cross-check for the one model the paper names against Sol
    sol = next(r for r in lb100["resourceStats"] if r["system"] == "sol62")
    set100["sol_cost_paper_vs_board"] = {"paper": [144.90, 9.82],
                                        "board": [sol["simulationTime"], sol["apiCost"]]}
    astra = next(r for r in lb100["resourceStats"] if r["system"] == "astra")
    set100["astra_cost_board_only"] = [astra["simulationTime"], astra["apiCost"]]

    # ---------- C. 500-set: two competing denominators ----------
    ev = {e["name"]: e for e in cat["evaluations"]}
    name_alias = {"DeepSeek-V4.1-Flash": "DeepSeek V4.1 Flash",
                  "GLM-5.3-Flash": "GLM-5.3 Flash"}
    set500 = {"reported": C.PAPER_500_RATES, "task_total": cat["evaluationTaskTotal"],
              "per_model": {}, "catalog_evaluations": cat["evaluations"],
              "evaluations_as_of": cat["evaluationsAsOf"]}
    for model, rate in C.PAPER_500_RATES.items():
        row = ev[name_alias.get(model, model)]
        feasible = feasible_counts(rate)
        has_500 = [f for f in feasible if f[1] == 500]
        own = row["success"] + row["failure"]
        at_own = [f for f in feasible if f[1] == own]
        set500["per_model"][model] = {
            "rate": rate,
            "feasible_success_over_n": feasible,
            "feasible_at_n_500": has_500,
            "n_at_reported_denominator_500": has_500[0][0] if has_500 else None,
            "catalog_success": row["success"], "catalog_completed": own,
            "catalog_rate_over_completed": round1(pct(row["success"], own)),
            "feasible_at_own_completed": at_own,
            "n_that_reproduces_with_catalog_success": [
                f[1] for f in feasible if f[0] == row["success"]],
        }

    n500 = {m: row["n_at_reported_denominator_500"] for m, row in set500["per_model"].items()}
    set500["gap_under_n500"] = {"GPT-6 Astra vs Claude Opus 5.5":
                                n500["GPT-6 Astra"] - n500["Claude Opus 5.5"],
                                "DeepSeek vs GLM": n500["DeepSeek-V4.1-Flash"]
                                - n500["GLM-5.3-Flash"],
                                "note": "task-level gaps if every model is scored on the "
                                        "same 500 tasks; undefined if the denominator is each "
                                        "model's own verdict count"}

    # ---------- D. disruption subset ----------
    dis = {"subset_tasks": 12, "conditions_per_task": 7, "combined_per_task": 3,
           "paper_single": C.PAPER_DISRUPTION_SINGLE,
           "board_condition_rates": lbd["conditionRates"],
           "board_overall": lbd["successRates"], "per_model": {}}
    for model, rates in C.TABLE6_RATES.items():
        counts = {}
        for cond, n in C.TABLE6_CONDITIONS:
            r = rates[cond]
            k = round(r * n / 100)
            f = [s for s in range(n + 1) if round1(pct(s, n)) == r]
            counts[cond] = {"n": n, "rate": r, "successes": k,
                            "alternative_counts": [s for s in f if s != k]}
        single_k = sum(counts[c]["successes"] for c in ("M", "O", "E"))
        single_n = sum(counts[c]["n"] for c in ("M", "O", "E"))
        comb_k = sum(counts[c]["successes"] for c in ("M+O", "M+E", "O+E"))
        comb_n = 36
        all_k = single_k + comb_k + counts["N"]["successes"]
        dis["per_model"][model] = {
            "counts": counts,
            "single_pooled": [single_k, single_n],
            "single_pooled_rate": round1(pct(single_k, single_n)),
            "combined_pooled": [comb_k, comb_n],
            "overall_pooled": [all_k, single_n + comb_n + 12],
            "overall_pooled_rate": round1(pct(all_k, single_n + comb_n + 12)),
            "cp95_single_pooled": [round(x, 2) for x in clopper_pearson(single_k, single_n)],
            "per_cell_cp95": {c: [round(x, 2) for x in clopper_pearson(v["successes"], v["n"])]
                              for c, v in counts.items()},
        }
    # is "M+E is lowest for both models" supported?
    dis["m_plus_e_lowest_claim"] = {}
    for m, rates in C.TABLE6_RATES.items():
        others = {k: v for k, v in rates.items() if k not in {"M+E", "N"}}
        lowest_other = min(others.values())
        dis["m_plus_e_lowest_claim"][m] = {
            "M+E": rates["M+E"],
            "next_lowest": lowest_other,
            "M": rates["M"],
            "M+E_equals_M": rates["M+E"] == rates["M"],
            "task_gap_M+E_vs_next": round((lowest_other - rates["M+E"]) * 12 / 100, 2),
        }

    # ---------- E. resolvability ----------
    floor = {"n_100": 100, "single_flip_pp_100": 1.0, "single_flip_pp_12": round(100 / 12, 1)}
    ci100 = {m: {"rate": r, "wilson95": [round(x, 1) for x in wilson(round(r), 100)]}
             for m, r in sorted(C.PAPER_100_RATES.items(), key=lambda kv: -kv[1])}
    order = [m for m, _ in sorted(C.PAPER_100_RATES.items(), key=lambda kv: -kv[1])]
    adj = []
    for hi, lo in zip(order, order[1:]):
        a, b = round(C.PAPER_100_RATES[hi]), round(C.PAPER_100_RATES[lo])
        adj.append({"pair": [hi, lo], "gap_pp": a - b,
                    "overlap_at_95": not (ci100[hi]["wilson95"][0] > ci100[lo]["wilson95"][1]),
                    "mcnemar_best": mcnemar_best_case(a - b, b_max=2)})
    floor["ci100"] = ci100
    floor["adjacent_pairs"] = adj
    floor["mdd_independent_100_at_p50"] = round(2.802 * math.sqrt(2 * 0.25 / 100) * 100, 1)
    floor["disruption_cells"] = {
        f"{k}/{n}": [round(x, 1) for x in clopper_pearson(k, n)]
        for k, n in [(7, 12), (4, 12), (3, 12), (2, 12), (0, 12), (18, 48), (17, 48), (9, 24)]}

    # ---------- F. withdrawn tasks vs the evaluated set ----------
    withdrawn_rows = []
    for tid, meta in withdrawn.items():
        withdrawn_rows.append({
            "task": tid, "title": meta.get("title") or tasks.get(tid, {}).get("name"),
            "reason": meta["reason"], "withdrawn_at": meta["withdrawn_at"],
            "in_catalog_500": tid in tasks, "in_docs_100": True,
            "body": man["tasks"].get(tid, {}).get("embodiment") or tasks.get(tid, {}).get("bodyId"),
        })
    # ---------- G. reconstruct the 12-task disruption subset from the narrative ----------
    named = {
        "titration (URDF withheld, Fig. 11b)": ["dose titrant"],
        "suitcase transfer (Fig. 11c)": ["transport cargo bag", "carry", "suitcase"],
        "forklift with command delay / no URDF + view (C.4)": ["deliver pallet"],
        "apple harvesting (C.4, M+O and M+E)": ["harvest apples"],
        "parallel parking with steering readout fault (C.4)": ["park car parallel"],
        "drawer retrieval with mask + locked joint (C.4)": ["retrieve flashlight"],
        "valve turning with locked gripper (Fig. 11d)": ["turn valve"],
    }
    resolved = {}
    for story, keys in named.items():
        hits = [(t["id"], t["name"]) for t in cat["tasks"]
                if any(k in t["name"].lower() for k in keys)]
        resolved[story] = hits
    # ---------- H. taxonomy hygiene ----------
    body_category_mismatch = sum(
        1 for t in cat["tasks"] if t["category"] != bodies[t["bodyId"]]["category"])
    dupe_names = {}
    for t in cat["tasks"]:
        dupe_names.setdefault(t["name"].lower(), []).append(t["id"])
    dupe_names = {k: v for k, v in dupe_names.items() if len(v) > 1}

    result = {
        "sources": {n: {"sha256": C.sha256(C.fetch(n)), "path": str(C.fetch(n))}
                    for n in ("catalog.js", "manifest.json", "leaderboard-100.js",
                              "leaderboard-500.js", "leaderboard-disruptions.js")},
        "catalog_as_of": cat["asOf"], "evaluations_as_of": cat["evaluationsAsOf"],
        "A_funnel": funnel,
        "B_set100": set100,
        "C_set500": set500,
        "D_disruptions": dis,
        "E_resolvability": floor,
        "F_withdrawn": withdrawn_rows,
        "G_named_task_resolution": resolved,
        "H_hygiene": {
            "task_category_equals_body_category": body_category_mismatch == 0,
            "mismatches": body_category_mismatch,
            "distinct_task_names": len({t["name"].lower() for t in cat["tasks"]}),
            "duplicated_task_names": dupe_names,
            "t_families": len({t["id"].split("-T")[1] for t in cat["tasks"]}),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "q1.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))

    # ---------- stdout ----------
    print("== A. funnel ==")
    for k in ("claimed_tasks_paper", "catalog_tasks", "docs_listed_releases",
              "manifest_live_releases", "catalog_bodies_with_tasks",
              "catalog_bodies_without_any_task", "released_bodies",
              "bodies_without_runnable_shard", "catalog_subcategories"):
        print(f"  {k:32s} {funnel[k]}")
    print("  catalog domain split:", funnel["catalog_domain_split"])
    print("  live 98 domain split :", funnel["live_domain_split"])
    print("\n== B. 100-set ==")
    print("  denominators=100; implied successes:",
          set100["implied_successes"])
    print("  leaderboard models:", set100["leaderboard_models"])
    print("  paper models absent from board:", set100["leaderboard_missing_from_baselines"])
    print("\n== C. 500-set ==")
    for m, row in set500["per_model"].items():
        print(f"  {m:22s} rate {row['rate']:5.1f} | n=500 needs {row['n_at_reported_denominator_500']:>3} "
              f"| catalog {row['catalog_success']}/{row['catalog_completed']}="
              f"{row['catalog_rate_over_completed']:4.1f} | n reproducing catalog success: "
              f"{row['n_that_reproduces_with_catalog_success']}")
    print("\n== D. disruption ==")
    for m, row in dis["per_model"].items():
        print(f"  {m:22s} single {row['single_pooled_rate']:5.1f} ({row['single_pooled']}) "
              f"CP95 {row['cp95_single_pooled']} | combined {row['combined_pooled']} "
              f"| overall {row['overall_pooled_rate']:.1f}")
    print("  M+E lowest claim:", json.dumps(dis["m_plus_e_lowest_claim"])[:300])
    print("\n== E. resolvability ==")
    for pair in adj:
        p = pair["mcnemar_best"][0]["p_two_sided"]
        print(f"  {pair['pair'][0]:16s} vs {pair['pair'][1]:16s} gap {pair['gap_pp']:2d}pp "
              f"95%CI overlap {pair['overlap_at_95']} best-case McNemar p={p:.4f}")
    print("  MDD (independent, n=100, p=0.5):", floor["mdd_independent_100_at_p50"], "pp")
    print("  disruption cell CP95:", floor["disruption_cells"])
    print("\n== F. withdrawn ==")
    for row in withdrawn_rows:
        print("  ", row)
    print("\n== H. hygiene ==", json.dumps(result["H_hygiene"])[:400])
    print("\nwrote", OUT / "q1.json")


if __name__ == "__main__":
    main()
