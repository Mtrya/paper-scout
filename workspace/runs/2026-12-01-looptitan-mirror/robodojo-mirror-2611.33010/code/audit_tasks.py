"""Task-level decomposition of the RoboDojo-Mirror success-rate drops.

Reads the hand-transcribed Table 10-14 numbers (task_tables.json), recomputes
every per-task drop, reconciles the macro averages against Table 1, and writes
task_audit.json plus the contribution figure.

Contribution accounting: SR is a macro average over the eight tasks, so one
task's contribution to the aggregate drop is (its mean drop over the three
mirror conditions) / 8. Summing those contributions over tasks reproduces the
aggregate drop in Table 1.

Run: uv run --with matplotlib python3 audit_tasks.py
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN_DIR = HERE.parents[1]
DEFAULT_ASSETS = RUN_DIR / "assets"

CONDITIONS = ["no_mirror", "single_mirror", "dual_mirror", "mirror_tabletop"]
MIRRORS = CONDITIONS[1:]
COLLAPSE_BASELINE = 50.0   # baseline SR at or above this
COLLAPSE_MIRROR = 20.0     # every mirror condition at or below this
BASELINE_FLOOR = 50.0      # baseline-adjusted view keeps tasks at or above this


def load_tables(path):
    tables = json.loads(path.read_text(encoding="utf-8"))
    tasks = tables["tasks"]
    for policy, meta in tables["policies"].items():
        cells = meta["cells"]
        missing = set(tasks) - set(cells)
        extra = set(cells) - set(tasks)
        if missing or extra:
            raise ValueError(f"{policy}: missing {sorted(missing)}, extra {sorted(extra)}")
        for task in tasks:
            if len(cells[task]) != 4:
                raise ValueError(f"{policy}/{task}: expected 4 condition cells")
            if any(len(cell) != 2 for cell in cells[task]):
                raise ValueError(f"{policy}/{task}: cells must be [score, sr]")
    return tables


def analyse_policy(policy, meta, tasks, labels):
    cells = meta["cells"]
    per_task = {}
    for task in tasks:
        no = cells[task][0][1]
        sr = {cond: cells[task][i][1] for i, cond in enumerate(CONDITIONS)}
        drops = {cond: no - sr[cond] for cond in MIRRORS}
        mean_drop = sum(drops.values()) / len(MIRRORS)
        collapsed = (no >= COLLAPSE_BASELINE
                     and all(sr[cond] <= COLLAPSE_MIRROR for cond in MIRRORS))
        per_task[task] = {
            "label": labels[task],
            "baseline_sr": no,
            "sr": sr,
            "drop_by_condition_pp": drops,
            "mean_drop_pp": mean_drop,
            "contribution_pts": mean_drop / len(tasks),
            "collapsed_cell": collapsed,
            "baseline_ge_floor": no >= BASELINE_FLOOR,
        }

    contributions = {task: per_task[task]["contribution_pts"] for task in tasks}
    total = sum(contributions.values())
    ranked = sorted(tasks, key=lambda t: contributions[t], reverse=True)
    top2 = ranked[:2]
    collapsed = [t for t in tasks if per_task[t]["collapsed_cell"]]
    collapsed_share_pts = sum(contributions[t] for t in collapsed)
    adjusted_tasks = [t for t in tasks if per_task[t]["baseline_ge_floor"]]

    return {
        "label": meta["label"],
        "table": meta["table"],
        "episodes_per_cell": meta["episodes_per_cell"],
        "open_weight": meta["open_weight"],
        "per_task": per_task,
        "aggregate": {
            "recomputed_macro_sr": {
                cond: sum(per_task[t]["sr"][cond] for t in tasks) / len(tasks)
                for cond in CONDITIONS
            },
            "recomputed_macro_score": {
                cond: sum(cells[t][i][0] for t in tasks) / len(tasks)
                for i, cond in enumerate(CONDITIONS)
            },
            "mean_drop_pp": total,
            "total_contribution_pts": total,
            "n_cells": len(tasks),
            "n_collapsed_cells": len(collapsed),
            "collapsed_cells": collapsed,
            "collapsed_contribution_pts": collapsed_share_pts,
            "collapsed_share_of_total": collapsed_share_pts / total if total else None,
            "collapsed_share_of_cells": len(collapsed) / len(tasks),
            "top2": [
                {"task": t, "label": per_task[t]["label"],
                 "contribution_pts": contributions[t],
                 "share_of_total": contributions[t] / total if total else None}
                for t in top2
            ],
            "top2_contribution_pts": sum(contributions[t] for t in top2),
            "top2_share_of_total": (sum(contributions[t] for t in top2) / total
                                    if total else None),
            "baseline_adjusted": {
                "rule": f"only tasks with no-mirror SR >= {BASELINE_FLOOR}%",
                "tasks": adjusted_tasks,
                "n_tasks": len(adjusted_tasks),
                "mean_drop_pp": (sum(per_task[t]["mean_drop_pp"] for t in adjusted_tasks)
                                 / len(adjusted_tasks) if adjusted_tasks else None),
            },
        },
        "ranked_by_contribution": ranked,
    }


def reconcile(analysis, table1, tol=0.15):
    checks = []
    for policy, entry in analysis.items():
        printed = table1[policy]
        agg = entry["aggregate"]
        for cond in CONDITIONS:
            got = agg["recomputed_macro_sr"][cond]
            want = printed[cond][1]
            checks.append({
                "policy": policy, "field": f"macro_sr/{cond}",
                "printed": want, "recomputed": round(got, 2),
                "delta": round(got - want, 1), "ok": abs(got - want) <= tol,
            })
        got = agg["mean_drop_pp"]
        checks.append({
            "policy": policy, "field": "mean_drop_pp",
            "printed": printed["mean_sr_drop_pp"], "recomputed": round(got, 2),
            "delta": round(got - printed["mean_sr_drop_pp"], 1),
            "ok": abs(got - printed["mean_sr_drop_pp"]) <= tol,
        })
    return {
        "tolerance_pp": tol,
        "all_ok": all(check["ok"] for check in checks),
        "checks": checks,
    }


def pooled(analysis):
    open_weight = [p for p, e in analysis.items() if e["open_weight"]]
    cells = sum(analysis[p]["aggregate"]["n_cells"] for p in open_weight)
    collapsed = sum(analysis[p]["aggregate"]["n_collapsed_cells"] for p in open_weight)
    collapsed_pts = sum(analysis[p]["aggregate"]["collapsed_contribution_pts"]
                        for p in open_weight)
    total_pts = sum(analysis[p]["aggregate"]["total_contribution_pts"] for p in open_weight)
    return {
        "policies": open_weight,
        "n_cells": cells,
        "n_collapsed_cells": collapsed,
        "collapsed_contribution_pts": collapsed_pts,
        "total_contribution_pts": total_pts,
        "collapsed_share_of_total": collapsed_pts / total_pts,
        "collapsed_share_of_cells": collapsed / cells,
        "table1_mean_drop_pp": sum(analysis[p]["aggregate"]["mean_drop_pp"]
                                   for p in open_weight),
    }


def make_figure(analysis, pooled_entry, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((name for name in ("Noto Sans CJK SC", "Noto Sans CJK JP",
                                  "Noto Serif CJK SC", "WenQuanYi Zen Hei")
                if name in available), None)
    if cjk:
        plt.rcParams["font.sans-serif"] = [cjk, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    policies = [p for p, e in analysis.items() if e["open_weight"]]
    fig, axes = plt.subplots(2, 2, figsize=(11.9, 9.4))
    accent = "#c0392b"
    faded = "#b8bec6"

    for ax, policy in zip(axes.ravel(), policies):
        entry = analysis[policy]
        ranked = entry["ranked_by_contribution"]
        values = [entry["per_task"][t]["contribution_pts"] for t in ranked]
        colors = [accent if entry["per_task"][t]["collapsed_cell"] else faded
                  for t in ranked]
        ypos = list(range(len(ranked)))[::-1]
        ax.barh(ypos, values, color=colors, height=0.72)
        ticks = []
        for task in ranked:
            cell = entry["per_task"][task]
            name = cell["label"]
            if cell["collapsed_cell"]:
                mirrors = "/".join(f"{cell['sr'][c]:.0f}" for c in MIRRORS)
                name += f"  {cell['baseline_sr']:.0f}→{mirrors}"
            ticks.append(name)
        ax.set_yticks(ypos)
        ax.set_yticklabels(ticks, fontsize=8.8)
        for y, task, value in zip(ypos, ranked, values):
            cell = entry["per_task"][task]
            ax.text(value + 0.3, y, f"{value:.1f}", va="center", fontsize=8.2,
                    color=accent if cell["collapsed_cell"] else "#4a5058")
        ax.set_xlim(0, max(values) * 1.2 + 1.2)
        ax.set_xlabel("该任务对聚合 SR 降幅的贡献（pp，权重 1/8）", fontsize=9)
        agg = entry["aggregate"]
        adjusted = agg["baseline_adjusted"]
        ax.set_title(
            f"{entry['label']}：总降幅 {agg['mean_drop_pp']:.1f} pp，"
            f"塌方 {agg['n_collapsed_cells']} 格 {agg['collapsed_share_of_total'] * 100:.0f}%\n"
            f"baseline-adjusted（no-mirror≥50 的 {adjusted['n_tasks']} 个任务）："
            f"{adjusted['mean_drop_pp']:.1f} pp",
            fontsize=9.8, loc="left")
        ax.grid(axis="x", color="#e5e7eb", lw=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.suptitle(
        f"塌方单元 {pooled_entry['n_collapsed_cells']}/{pooled_entry['n_cells']} 格"
        f"（{pooled_entry['collapsed_share_of_cells'] * 100:.0f}% 的任务单元）"
        f"贡献 {pooled_entry['collapsed_contribution_pts']:.1f}/"
        f"{pooled_entry['total_contribution_pts']:.1f} = "
        f"{pooled_entry['collapsed_share_of_total'] * 100:.1f}% 的聚合降幅",
        fontsize=12.5, y=0.985)
    fig.text(0.5, 0.012,
             "红色 = 塌方单元（baseline SR ≥50% 且 single/dual/tabletop 三种镜面全部 ≤20%）；"
             "灰色 = 其余任务。数字为每格对聚合降幅的贡献（mean drop / 8），"
             "四策略合计即论文 Table 1 的 194.2 pp。",
             ha="center", fontsize=8.6, color="#4a5058")
    fig.tight_layout(rect=(0, 0.03, 1, 0.955), h_pad=2.4, w_pad=2.0)
    fig.savefig(path, dpi=1600 / fig.get_figwidth(), facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=HERE / "task_tables.json")
    parser.add_argument("--out", type=Path, default=HERE / "task_audit.json")
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    tables = load_tables(args.tables)
    tasks, labels = tables["tasks"], tables["task_labels"]
    analysis = {policy: analyse_policy(policy, meta, tasks, labels)
                for policy, meta in tables["policies"].items()}
    pooled_entry = pooled(analysis)
    result = {
        "method": {
            "source": "task_tables.json (hand transcription of Tables 10-14)",
            "per_task_mean_drop": "mean over single_mirror, dual_mirror, mirror_tabletop of (no-mirror SR - condition SR)",
            "contribution_pts": "per-task mean drop divided by the number of tasks (8), i.e. the task's share of the macro-averaged SR drop",
            "collapsed_cell": f"no-mirror SR >= {COLLAPSE_BASELINE}% and every mirror condition SR <= {COLLAPSE_MIRROR}%",
            "baseline_adjusted": f"mean per-task drop restricted to tasks with no-mirror SR >= {BASELINE_FLOOR}%",
            "note": "Astra is reported separately: 5 episodes per cell and an agentic budget make its cells non-comparable at episode granularity",
        },
        "reconciliation": reconcile(analysis, tables["table1"]),
        "policies": analysis,
        "pooled_open_weight": pooled_entry,
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    if not args.no_figure:
        args.assets.mkdir(parents=True, exist_ok=True)
        make_figure(analysis, pooled_entry, args.assets / "mirror-task-contribution.png")
    print(json.dumps({
        "reconciliation_ok": result["reconciliation"]["all_ok"],
        "pooled": {k: v for k, v in pooled_entry.items() if k != "policies"},
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()