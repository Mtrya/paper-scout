"""LoopTitan budget audit: re-run the official scripts/compare_recipes.py on the phase-1
recipe pairs that back the paper's matched-budget claims, and assemble a compact JSON
plus a bar-chart figure.

Run:  code/probe-venv/bin/python code/budget_audit.py
Outputs:
  code/budget_audit.json                       (this workspace, ignored lab bench)
  runs/2026-12-01-looptitan-mirror/assets/looptitan-budget.png
Raw full compare_recipes stdout is kept at code/raw_compare/<ref>_vs_<cand>.json.
"""
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WS = Path(__file__).resolve().parents[4]
REPO = WS / "code/LoopTitan"
PY = REPO / ".venv/bin/python"
TOOL = REPO / "scripts/compare_recipes.py"
RUN = WS / "runs/2026-12-01-looptitan-mirror"

PAIRS = [
    ("m3-adamw", "m4-adamw", "looped vs non-revisit control (AdamW)"),
    ("m0-adamw", "m3-adamw", "standard MoE-12 vs looped (AdamW)"),
    ("m0-adamw", "m4-adamw", "standard MoE-12 vs control (AdamW)"),
    ("m3-muon", "m4-muon", "looped vs non-revisit control (Muon)"),
]
METRICS = [
    ("unique_non_embedding_parameters", "stored params"),
    ("training_flops_per_token", "training FLOPs"),
    ("logical_kv_bytes", "KV cache"),
]


def run_pair(ref: str, cand: str, seq_len: int) -> dict:
    cmd = [str(PY), str(TOOL), "compare", f"recipes/phase1/{ref}.json", f"recipes/phase1/{cand}.json",
           "--seq-len", str(seq_len)]
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"compare failed for {ref} vs {cand}:\n{proc.stderr[-2000:]}")
    out_dir = WS / "code/raw_compare"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{ref}_vs_{cand}_seq{seq_len}.json").write_text(proc.stdout)
    return json.loads(proc.stdout)


def compact(d: dict) -> dict:
    arm_c, arm_r = d["arms"]["candidate"], d["arms"]["reference"]
    costs_c, costs_r = d["costs"]["candidate"], d["costs"]["reference"]
    return {
        "candidate_name": arm_c["name"],
        "reference_name": arm_r["name"],
        "matched": {key: d["matched"][key] for key, _ in METRICS},
        "candidate_model": {k: arm_c["model"][k] for k in
                            ("dim", "num_cells", "num_visits", "num_experts", "top_k",
                             "hidden_dim", "core")},
        "reference_model": {k: arm_r["model"][k] for k in
                            ("dim", "num_cells", "num_visits", "num_experts", "top_k",
                             "hidden_dim", "core")},
        "params_by_component": {
            "candidate": costs_c["parameters"]["by_component"],
            "reference": costs_r["parameters"]["by_component"],
        },
        "recipe_differences": d["recipe_differences"],
    }


def main() -> None:
    results = []
    for ref, cand, label in PAIRS:
        # seq_len 4096 is the paper's packed sequence length (Tab. A1); 2048 is the tool default.
        d4096 = run_pair(ref, cand, 4096)
        d2048 = run_pair(ref, cand, 2048)
        results.append({"pair": f"{ref} vs {cand}", "label": label,
                        "seq_len_4096": compact(d4096),
                        "seq_len_2048_tool_default": compact(d2048)})

    audit = {
        "tool": "LoopTitan scripts/compare_recipes.py compare <reference> <candidate> --seq-len S",
        "repo": "github.com/NaturalScale/LoopTitan, cloned 2026-12-01",
        "tolerance": 0.05,
        "sign_convention": "relative_difference = (candidate - reference) / reference; "
                           "positive means the second-listed recipe is heavier",
        "note": "seq_len 4096 reproduces the paper's Tab.1 budget columns; the tool's default "
                "seq_len 2048 is kept as a sensitivity variant",
        "pairs": results,
    }
    (WS / "code/budget_audit.json").write_text(json.dumps(audit, indent=2))

    # Figure: relative deviation (%) per metric for each pair at the paper's seq_len 4096.
    short = ["m3 vs m4\n(AdamW)", "m0 vs m3\n(AdamW)", "m0 vs m4\n(AdamW)", "m3 vs m4\n(Muon)"]
    metrics = [m for _, m in METRICS]
    colors = ["#4477aa", "#ee6677", "#228833"]
    x = range(len(results))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    for i, (key, mname) in enumerate(METRICS):
        vals = [100.0 * r["seq_len_4096"]["matched"][key]["relative_difference"] for r in results]
        bars = ax.bar([xi + (i - 1) * width for xi in x], vals, width,
                      label=metrics[i], color=colors[i], edgecolor="black", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:+.2f}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    for y in (5.0, -5.0):
        ax.axhline(y, color="crimson", linestyle="--", linewidth=1)
    ax.text(len(results) - 0.45, 5.35, "+5% tolerance", color="crimson", fontsize=8, ha="right")
    ax.text(len(results) - 0.45, -5.6, "-5% tolerance", color="crimson", fontsize=8, ha="right")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(short)
    ax.set_ylabel("relative deviation vs reference (%)")
    ax.set_title("LoopTitan phase-1 budget audit at seq_len 4096 (paper setting)\n"
                 "candidate = second recipe, reference = first", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    ax.margins(y=0.18)
    fig.tight_layout()
    out = RUN / "assets/looptitan-budget.png"
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")
    for r in results:
        m = r["seq_len_4096"]["matched"]
        print(f"{r['pair']:22s} params {100*m['unique_non_embedding_parameters']['relative_difference']:+.4f}%  "
              f"flops {100*m['training_flops_per_token']['relative_difference']:+.4f}%  "
              f"kv {100*m['logical_kv_bytes']['relative_difference']:+.4f}%")


if __name__ == "__main__":
    main()
