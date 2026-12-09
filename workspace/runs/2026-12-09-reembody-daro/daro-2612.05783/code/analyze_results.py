#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Print the README-ready numbers for the DaRo toy referee (thread daro-2612.05783)."""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
premise = json.loads((RES / "premise.json").read_text())
results = json.loads((RES / "arms_raw.json").read_text())

print("== premise (per seed) ==")
for p in premise:
    print(f"seed {p['seed']}: teacher W1={p['teacher40']['w1']:.4f} cov={p['teacher40']['coverage']} "
          f"std={p['teacher40']['std_ratio']:.3f} | init8 W1={p['init8']['w1']:.4f} "
          f"std={p['init8']['std_ratio_mean']:.3f} cov={p['init8']['coverage']} "
          f"collapse={p['init8']['n_collapse']} | gap={p['gap_w1']:.4f} CI={p['gap_w1_ci']} | "
          f"floor={p['w1_floor']:.4f} | score err mid={p['score_val_rel_err_mid']:.3f} | "
          f"basin_agree={p['displacement']['basin_agree']:.3f}")

arms = sorted({r["arm"] for r in results})
print("\n== final metrics (mean±std over seeds) ==")
for arm in arms:
    rs = [r for r in results if r["arm"] == arm]
    f = {k: [r["final"][k] for r in rs] for k in ("w1", "mmd", "coverage", "tv", "std_ratio_mean",
                                                  "std_ratio_min", "mean_err_mean", "mean_err_max",
                                                  "n_collapse", "div")}
    line = " ".join(f"{k}={np.mean(v):.4f}±{np.std(v):.4f}" for k, v in f.items())
    print(f"{arm:16s} {line}  wall={np.mean([r['wall_seconds'] for r in rs]):.0f}s")

print("\n== gap recovery % of (init8 -> teacher40) W1 gap ==")
for arm in arms:
    rs = [r for r in results if r["arm"] == arm]
    rec = []
    for r in rs:
        p = next(x for x in premise if x["seed"] == r["seed"])
        denom = p["init8"]["w1"] - p["teacher40"]["w1"]
        rec.append(100.0 * (p["init8"]["w1"] - r["final"]["w1"]) / denom)
    print(f"{arm:16s} " + " ".join(f"{v:+7.1f}" for v in rec) + f"  | mean {np.mean(rec):+6.1f}±{np.std(rec):.1f}")

print("\n== paired final-W1 differences (arm - daro, per seed; negative = arm better) ==")
base_arm = "daro"
for arm in arms:
    if arm == base_arm:
        continue
    diffs = []
    for seed in sorted({r["seed"] for r in results}):
        a = next(r["final"]["w1"] for r in results if r["arm"] == arm and r["seed"] == seed)
        b = next(r["final"]["w1"] for r in results if r["arm"] == base_arm and r["seed"] == seed)
        diffs.append(a - b)
    print(f"{arm:16s} " + " ".join(f"{v:+.4f}" for v in diffs) + f"  | mean {np.mean(diffs):+.4f}")

print("\n== per-level W1 (final, per seed) for key arms ==")
for arm in ("daro", "daro_rawlatent", "dmd_oracle", "terminal_only"):
    rs = [r for r in results if r["arm"] == arm]
    ls = np.array([r["per_level_w1"] for r in rs])
    print(f"{arm:16s} " + " ".join(f"{v:.4f}" for v in ls.mean(0)) + "   (levels 1..8, seed-mean)")

print("\n== init per-level W1 (premise) ==")
for p in premise:
    print(f"seed {p['seed']}: " + " ".join(f"{v:.4f}" for v in p["per_level_w1_init"]))
