#!/usr/bin/env python3
"""Which denominators are compatible with the reported success rates?

Table 1 of the paper prints percentages with no episode counts.  A percentage
that is a raw k/N success rate must round to the printed value for some
integer k.  This script answers, for each cell: which N in {50..2000} admit an
integer count, and is the standard LIBERO denominator (10 tasks x 50 initial
states = 500) among them?

Usage: python denominator_recon.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json

TABLE = {
    # column: {model: printed percent}
    "spatial": {"pi05": 98.2, "fastwam": 96.6, "gpt6": 82.6, "dsv41": 6.0,
                "qwen4b": 0.0, "qwen27b": 0.2, "neso4b": 71.6, "neso27b": 70.6},
    "spatial_plus": {"pi05": 89.4, "fastwam": 71.3, "gpt6": 79.4, "dsv41": 10.1,
                     "qwen4b": 0.0, "qwen27b": 1.0, "neso4b": 63.6, "neso27b": 67.8},
    "spatial_pro": {"pi05": 68.0, "fastwam": 46.7, "gpt6": 93.6, "dsv41": 6.0,
                    "qwen4b": 0.0, "qwen27b": 0.2, "neso4b": 59.2, "neso27b": 68.2},
    "goal": {"pi05": 97.8, "fastwam": 94.7, "gpt6": 80.2, "dsv41": 22.0,
             "qwen4b": 0.0, "qwen27b": 3.0, "neso4b": 26.6, "neso27b": 30.4},
    "goal_plus": {"pi05": 77.7, "fastwam": 65.3, "gpt6": 69.6, "dsv41": 14.5,
                  "qwen4b": 0.0, "qwen27b": 4.2, "neso4b": 23.0, "neso27b": 26.5},
    "goal_pro": {"pi05": 53.4, "fastwam": 34.2, "gpt6": 79.2, "dsv41": 10.0,
                 "qwen4b": 0.0, "qwen27b": 3.0, "neso4b": 20.8, "neso27b": 24.4},
}
ROBODOJO = {"solve_equation": {"gpt6": (40.0, 40.0), "dsv41": (0.0, 0.0), "qwen27b": (0.0, 0.0),
                               "qwen4b": (0.0, 0.0), "neso4b": (0.0, 0.0), "neso27b": (11.3, 11.3)},
            "general_pickup": {"gpt6": (84.0, 84.0), "dsv41": (30.0, 30.0), "qwen27b": (26.7, 26.7),
                               "qwen4b": (0.0, 0.0), "neso4b": (8.7, 8.8), "neso27b": (60.0, 60.8)},
            "stack_bowls": {"gpt6": (62.0, 66.5), "dsv41": (0.0, 3.0), "qwen27b": (0.0, 1.1),
                            "qwen4b": (0.0, 0.0), "neso4b": (0.0, 0.0), "neso27b": (4.0, 5.7)}}
REAL = {"bowl_stacking": {"gpt6": (2, 5), "dsv41": (0, 5), "qwen27b": (0, 5), "neso27b": (5, 10)},
        "object_lifting": {"gpt6": (2, 5), "dsv41": (1, 5), "qwen27b": (0, 5), "neso27b": (2, 10)},
        "category_matching": {"gpt6": (3, 5), "dsv41": (0, 5), "qwen27b": (0, 5), "neso27b": (3, 10)},
        "container_selection": {"gpt6": (3, 5), "dsv41": (0, 5), "qwen27b": (0, 5), "neso27b": (2, 10)}}


def admissible(percent: float, lo: int = 50, hi: int = 2000) -> list[int]:
    hits = []
    for n in range(lo, hi + 1):
        k = round(percent * n / 100)
        if 0 <= k <= n and abs(100 * k / n - percent) <= 0.0499:
            hits.append(n)
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=__import__("pathlib").Path, default=None)
    args = parser.parse_args()

    report = {"libero": {}, "robodojo": {}, "real_robot": {}}
    for column, models in TABLE.items():
        report["libero"][column] = {}
        for model, percent in models.items():
            hits = admissible(percent)
            report["libero"][column][model] = {
                "percent": percent,
                "admits_500": 500 in hits,
                "smallest_admissible_N": hits[0] if hits else None,
                "n_admissible_denominators": len(hits),
            }

    for task, models in ROBODOJO.items():
        report["robodojo"][task] = {}
        for model, (success, score) in models.items():
            hits = admissible(success)
            report["robodojo"][task][model] = {
                "success": success, "score": score,
                "admits_20": 20 in hits, "admits_50": 50 in hits,
                "smallest_admissible_N": hits[0] if hits else None,
            }

    for task, models in REAL.items():
        report["real_robot"][task] = {
            model: {"successes": k, "trials": n, "rate": 100 * k / n}
            for model, (k, n) in models.items()}

    # pooled real-robot totals: the paper's headline 30% vs 50%
    # (Clopper-Pearson intervals below are computed, not quoted)
    total_neso = sum(v["neso27b"][0] for v in REAL.values())
    trials_neso = sum(v["neso27b"][1] for v in REAL.values())
    total_gpt = sum(v["gpt6"][0] for v in REAL.values())
    trials_gpt = sum(v["gpt6"][1] for v in REAL.values())
    def clopper_pearson(k, n):
        from scipy.stats import beta
        alpha = 0.05
        low = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
        high = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
        return [round(100 * low, 1), round(100 * high, 1)]

    report["real_robot_pooled"] = {
        "neso27b": [total_neso, trials_neso, 100 * total_neso / trials_neso],
        "gpt6_astra": [total_gpt, trials_gpt, 100 * total_gpt / trials_gpt],
        "clopper_pearson_95": {"neso27b": clopper_pearson(total_neso, trials_neso),
                              "gpt6_astra": clopper_pearson(total_gpt, trials_gpt)},
        "note": "interval computed for 12/40; the GPT-6 rate 10/20 has interval 27.2-72.8, "
                "so the two arms overlap and the '30% vs 50%' ordering is not resolvable "
                "at these sample sizes",
    }
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
