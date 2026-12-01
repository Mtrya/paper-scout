"""Exact statistics for the mirror-panel comparison (Tables 2 and 17).

Complements the task-level audit: the paper's headline robustness claim rests on
a small residual subset, so this script prices that residual exactly.

Inputs
- Table 17 subset counts, transcribed below (F, F00, N, N mirror-only/panel-only,
  C, C mirror/panel successes, plus the ALL mirror-only/panel-only counts that
  also appear in Table 2).
- Task-level SR values from task_tables.json, used to recover the number of
  mirror failures per setting and the per-condition SR drop.

Methods
- Clopper-Pearson 95% intervals (Beta quantiles, exact coverage).
- Exact two-sided binomial test against p = 0.5 for the no-contact fraction.
- Exact McNemar test = two-sided binomial test on the discordant counts.
- Monte Carlo permutation test of homogeneity across the four 2x2 tables.

Run: uv run --with scipy python3 audit_stats.py
"""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN_DIR = HERE.parents[1]
DEFAULT_ASSETS = RUN_DIR / "assets"

PAIRS = 120

# Table 17 (supplementary) + Table 2 ALL row.  Each entry:
# (policy, config, |F|, |F00|, |N|, N_m_only, N_p_only, |C|, C_m_success,
#  C_p_success, ALL_m_only, ALL_p_only)
SETTINGS = [
    ("wall_oss", "single_mirror", 8, 7, 41, 11, 1, 36, 0, 0, 9, 4),
    ("wall_oss", "dual_mirror", 22, 11, 35, 7, 2, 17, 3, 8, 25, 2),
    ("awomo", "single_mirror", 13, 9, 47, 9, 5, 20, 0, 2, 16, 7),
    ("awomo", "dual_mirror", 34, 20, 40, 20, 2, 17, 0, 7, 42, 3),
]

LABELS = {
    ("wall_oss", "single_mirror"): "WALL-OSS · single",
    ("wall_oss", "dual_mirror"): "WALL-OSS · dual",
    ("awomo", "single_mirror"): "Awomo-0.5 · single",
    ("awomo", "dual_mirror"): "Awomo-0.5 · dual",
}


def clopper_pearson(k, n, alpha=0.05):
    from scipy.stats import beta
    if n <= 0:
        raise ValueError("n must be positive")
    low = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    high = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return [float(low), float(high)]


def binomial_two_sided(k, n, p=0.5):
    from scipy.stats import binomtest
    return float(binomtest(k, n, p).pvalue)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar on discordant counts (b = mirror-only, c = panel-only)."""
    n = b + c
    if n == 0:
        return 1.0
    return binomial_two_sided(b, n, 0.5)


def homogeneity_permutation(tables, repetitions=50000, seed=20261201):
    """Chi-square statistic permutation test for four 2x2 tables sharing margins.

    tables: list of (f00, f - f00) pairs, i.e. (no-contact, contact) among |F|.
    """
    from scipy.stats import chi2_contingency
    import numpy as np

    observed = [list(row) for row in tables]
    chi2_obs, _, _, _ = chi2_contingency(np.asarray(observed, dtype=float), correction=False)
    rng = np.random.default_rng(seed)
    rows = np.asarray(observed, dtype=int)
    row_totals = rows.sum(axis=1)
    col_totals = rows.sum(axis=0)
    exceed = 0
    for _ in range(repetitions):
        permuted = np.asarray([_allocate(rng, int(total), col_totals)
                               for total in row_totals], dtype=float)
        chi2, _, _, _ = chi2_contingency(permuted, correction=False)
        if chi2 >= chi2_obs - 1e-12:
            exceed += 1
    return {
        "chi2": float(chi2_obs),
        "p_value": (exceed + 1) / (repetitions + 1),
        "repetitions": repetitions,
        "seed": seed,
    }


def _allocate(rng, row_total, col_totals):
    """Random 2-vector with the given row total and fixed column totals (hypergeometric draw)."""
    first = rng.hypergeometric(col_totals[0], col_totals[1], row_total)
    return [int(first), int(row_total - first)]


def episode_counts(tables, policy, condition, episodes_per_cell):
    """Recover integer success counts from printed SR (they are multiples of 1/episodes)."""
    cells = tables["policies"][policy]["cells"]
    success = 0
    for task in tables["tasks"]:
        sr = cells[task][tables["conditions"].index(condition)][1]
        value = round(sr * episodes_per_cell / 100)
        if abs(value * 100 / episodes_per_cell - sr) > 0.05:
            raise ValueError(f"{policy}/{task}/{condition}: SR {sr} is not on the 1/{episodes_per_cell} grid")
        success += value
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=HERE / "task_tables.json")
    parser.add_argument("--out", type=Path, default=HERE / "stats_audit.json")
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--no-figure", action="store_true")
    parser.add_argument("--permutations", type=int, default=50000)
    args = parser.parse_args()

    tables = json.loads(args.tables.read_text(encoding="utf-8"))
    settings = []
    for (policy, cond, f_total, f00, n_total, n_m, n_p, c_total,
         c_m_success, c_p_success, all_m, all_p) in SETTINGS:
        meta = tables["policies"][policy]
        episodes = meta["episodes_per_cell"]
        baseline_success = episode_counts(tables, policy, "no_mirror", episodes)
        mirror_success = episode_counts(tables, policy, cond, episodes)
        mirror_failures = PAIRS - mirror_success
        baseline_sr = 100 * baseline_success / PAIRS
        mirror_sr = 100 * mirror_success / PAIRS
        drop_pp = baseline_sr - mirror_sr
        if not (f00 <= f_total <= PAIRS and f00 <= n_total):
            raise ValueError(f"{policy}/{cond}: subset counts are inconsistent")
        if not (n_m + n_p <= n_total and c_m_success + c_p_success <= c_total):
            raise ValueError(f"{policy}/{cond}: subset counts exceed their denominators")
        cp = clopper_pearson(f00, f_total)
        settings.append({
            "policy": policy,
            "config": cond,
            "label": LABELS[(policy, cond)],
            "pairs": PAIRS,
            "F": f_total,
            "F00": f00,
            "N": n_total,
            "N_mirror_only": n_m,
            "N_panel_only": n_p,
            "C": c_total,
            "C_mirror_success": c_m_success,
            "C_panel_success": c_p_success,
            "ALL_mirror_only": all_m,
            "ALL_panel_only": all_p,
            "no_contact_k": f00,
            "no_contact_n": f_total,
            "no_contact_point": f00 / f_total,
            "no_contact_ci95": cp,
            "no_contact_binom_p_vs_half": binomial_two_sided(f00, f_total, 0.5),
            "F_share_of_pairs": f_total / PAIRS,
            "F00_share_of_F": f00 / f_total,
            "mirror_success": mirror_success,
            "mirror_failures": mirror_failures,
            "baseline_sr": baseline_sr,
            "mirror_sr": mirror_sr,
            "drop_pp": drop_pp,
            "F_share_of_mirror_failures": f_total / mirror_failures,
            "F00_share_of_mirror_failures": f00 / mirror_failures,
            "F_share_of_drop": (f_total / PAIRS) / (drop_pp / 100),
            "mcnemar_all": {
                "mirror_only": all_m, "panel_only": all_p,
                "p_value": mcnemar_exact(all_m, all_p),
            },
            "mcnemar_N": {
                "mirror_only": n_m, "panel_only": n_p,
                "p_value": mcnemar_exact(n_m, n_p),
            },
        })

    pooled_f00 = sum(s["F00"] for s in settings)
    pooled_f = sum(s["F"] for s in settings)
    pooled = {
        "F": pooled_f,
        "F00": pooled_f00,
        "pairs": PAIRS * len(settings),
        "no_contact_point": pooled_f00 / pooled_f,
        "no_contact_ci95": clopper_pearson(pooled_f00, pooled_f),
        "no_contact_binom_p_vs_half": binomial_two_sided(pooled_f00, pooled_f, 0.5),
        "note": "Pooling four settings is this audit's own aggregate; the paper reports per-setting values only.",
    }

    all_m = sum(s["ALL_mirror_only"] for s in settings)
    all_p = sum(s["ALL_panel_only"] for s in settings)
    n_m = sum(s["N_mirror_only"] for s in settings)
    n_p = sum(s["N_panel_only"] for s in settings)
    mcnemar = {
        "ALL": {"mirror_only": all_m, "panel_only": all_p,
                "discordant": all_m + all_p,
                "p_value": mcnemar_exact(all_m, all_p),
                "source": "sum of the four Table 2 ALL cells (9/4, 25/2, 16/7, 42/3)"},
        "N": {"mirror_only": n_m, "panel_only": n_p,
              "discordant": n_m + n_p,
              "p_value": mcnemar_exact(n_m, n_p),
              "source": "sum of the four Table 17 N cells (7/2, 11/1, 9/5, 20/2)"},
    }

    funnel = {
        "stages": [
            {"label": "匹配对（8 任务 × 5 布局 × 3 seed，× 4 设置）", "pairs": pooled["pairs"]},
            {"label": "no-mirror 与 panel 同时成功（论文未报）", "pairs": None,
             "note": "only bounded below by |F| = %d" % pooled_f},
            {"label": "其中 mirror 失败（F）", "pairs": pooled_f},
            {"label": "且两种条件均无接触（F00）", "pairs": pooled_f00},
        ],
        "F_share_of_pairs": pooled_f / pooled["pairs"],
        "F00_share_of_F": pooled_f00 / pooled_f,
        "per_setting": [
            {"label": s["label"], "pairs": s["pairs"], "F": s["F"], "F00": s["F00"],
             "F_share_of_pairs": s["F_share_of_pairs"],
             "F00_share_of_F": s["F00_share_of_F"]}
            for s in settings
        ],
        "per_setting_note": "each setting has 120 matched pairs; the both-success stage is unreported for every setting",
    }

    homogeneity = homogeneity_permutation(
        [(s["F00"], s["F"] - s["F00"]) for s in settings],
        repetitions=args.permutations,
    )

    result = {
        "method": {
            "clopper_pearson": "95% two-sided intervals from Beta quantiles: lower = Beta(k, n-k+1).ppf(0.025), upper = Beta(k+1, n-k).ppf(0.975)",
            "exact_binomial": "two-sided exact binomial test against p = 0.5 (scipy.stats.binomtest)",
            "mcnemar": "exact McNemar = two-sided binomial test on the discordant counts (mirror-only vs panel-only)",
            "homogeneity": "Monte Carlo permutation test on the 2x4 table of no-contact/contact counts within F, chi-square statistic, fixed margins",
            "counts_source": "Table 17 (F, F00, N, N mirror-only/panel-only, C, C successes) and Table 2 ALL row; SR from task_tables.json",
            "denominators": "|F| counts pairs with baseline and panel success and mirror failure; |F00| = |F| ∩ (no contact in either condition)",
        },
        "settings": settings,
        "pooled": pooled,
        "mcnemar": mcnemar,
        "funnel": funnel,
        "homogeneity": homogeneity,
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")

    if not args.no_figure:
        args.assets.mkdir(parents=True, exist_ok=True)
        make_figure(settings, pooled, mcnemar, funnel, homogeneity,
                    args.assets / "mirror-funnel.png")

    print(json.dumps({
        "pooled": {k: v for k, v in pooled.items() if k != "note"},
        "mcnemar": {k: {"discordant": v["discordant"], "p_value": v["p_value"]}
                    for k, v in mcnemar.items()},
        "homogeneity_p": homogeneity["p_value"],
        "per_setting": [
            {k: s[k] for k in ("label", "F", "F00", "no_contact_point",
                               "no_contact_ci95", "no_contact_binom_p_vs_half",
                               "F_share_of_mirror_failures", "F_share_of_drop",
                               "mirror_failures", "drop_pp")}
            for s in settings
        ],
    }, indent=2, ensure_ascii=False))


def make_figure(settings, pooled, mcnemar, funnel, homogeneity, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.gridspec import GridSpec

    available = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((name for name in ("Noto Sans CJK SC", "Noto Sans CJK JP",
                                  "Noto Serif CJK SC", "WenQuanYi Zen Hei")
                if name in available), None)
    if cjk:
        plt.rcParams["font.sans-serif"] = [cjk, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(11.9, 8.1))
    grid = GridSpec(2, 2, width_ratios=(1.0, 1.0), height_ratios=(1.25, 1.0),
                    figure=fig, wspace=0.36, hspace=0.46)

    # --- left: pooled funnel -------------------------------------------------
    ax = fig.add_subplot(grid[:, 0])
    stages = [
        (1.00, "#cfd8e3", "#1f2937", "480 对匹配 episode", "4 设置 × 120 对"),
        (0.70, "#f4f1ea", "#5b5f66", "B 与 P 同时成功", "论文未报，仅知 ≥ 77"),
        (0.54, "#e8a598", "#7b241c", "F = 77", "仅 mirror 失败"),
        (0.50, "#c0392b", "white", "F00 = 47", "两种条件均无接触"),
    ]
    heights = 0.62
    ypos = [3.3, 2.2, 1.1, 0.0]
    for i in range(len(stages) - 1):
        w1, w2 = stages[i][0], stages[i + 1][0]
        y1, y2 = ypos[i], ypos[i + 1]
        ax.add_patch(plt.Polygon(
            [(0.5 - w1 / 2, y1), (0.5 + w1 / 2, y1),
             (0.5 + w2 / 2, y2 + heights), (0.5 - w2 / 2, y2 + heights)],
            closed=True, facecolor="#eef1f5", edgecolor="none", zorder=0))
    for (w, face, ink, name, sub), y in zip(stages, ypos):
        ax.add_patch(plt.Rectangle((0.5 - w / 2, y), w, heights, facecolor=face,
                                   edgecolor="white", lw=1.6, zorder=1))
        ax.text(0.5, y + heights * 0.64, name, ha="center", va="center", fontsize=10.0,
                color=ink, fontweight="bold", zorder=2)
        ax.text(0.5, y + heights * 0.30, sub, ha="center", va="center", fontsize=8.0,
                color=ink, zorder=2)
    ax.text(1.03, ypos[0] + heights / 2, "表 2/17 的\n隐含总体",
            fontsize=8.0, va="center", color="#4a5058")
    ax.text(1.03, ypos[1] + heights / 2, "分母缺失：\n论文不给这个数",
            fontsize=8.0, va="center", color="#8a6d3b")
    ax.text(1.03, ypos[2] + heights / 2, "77/480 = 16.0%\n才够格叫\nmirror-specific",
            fontsize=8.0, va="center", color="#4a5058")
    ax.text(1.03, ypos[3] + heights / 2, "47/77 = 61.0%\n[49.2, 72.0]",
            fontsize=8.0, va="center", color="#4a5058")
    ax.set_xlim(-0.02, 1.68)
    ax.set_ylim(-1.25, 4.35)
    ax.axis("off")
    ax.set_title("子集漏斗：50–88% 覆盖的是残差，不是降幅", fontsize=11, loc="left")
    ax.text(-0.02, 4.25,
            "F 只统计 no-mirror 与 panel 都成功、只有 mirror 失败的配对；",
            fontsize=8.8, color="#4a5058", va="top")
    ax.text(-0.02, -0.32,
            "panel 自身也掉分的那部分配对\n不在任何一张表的分子里，\n所以“无接触”无法换算成\n“反射造成了多少降幅”。",
            fontsize=8.6, color="#4a5058", va="top", linespacing=1.5)

    # --- top right: forest plot ---------------------------------------------
    ax2 = fig.add_subplot(grid[0, 1])
    rows = [(s["label"], s["F00"], s["F"], s["no_contact_ci95"],
             s["no_contact_point"]) for s in settings]
    rows.append(("合并（本轮）", pooled["F00"], pooled["F"],
                 pooled["no_contact_ci95"], pooled["no_contact_point"]))
    ax2.axvspan(0.50, 0.875, color="#f2f4f7", zorder=0)
    ax2.axvline(0.5, color="#8a8f98", lw=1.0, ls=(0, (4, 3)))
    ys = list(range(len(rows)))[::-1]
    for yv, (label, k, n, ci, point) in zip(ys, rows):
        color = "#1f2937" if label.startswith("合并") else "#2c5f8a"
        ax2.plot([ci[0] * 100, ci[1] * 100], [yv, yv], color=color, lw=2.6,
                 solid_capstyle="round")
        ax2.plot([point * 100], [yv], "o", color=color, ms=7)
        ax2.text(ci[1] * 100 + 2.2, yv, f"{k}/{n} = {point * 100:.0f}%  [{ci[0] * 100:.0f}, {ci[1] * 100:.0f}]",
                 va="center", fontsize=8.4, color="#374151")
        p = binomial_two_sided(k, n, 0.5)
        ax2.text(2, yv - 0.34, f"vs 50% 精确二项 p={p:.2f}", fontsize=7.2, color="#8a8f98")
    ax2.set_yticks(ys)
    ax2.set_yticklabels([row[0] for row in rows], fontsize=9)
    ax2.set_xlim(0, 118)
    ax2.set_ylim(-0.7, len(rows) - 0.4)
    ax2.set_xlabel("F 中无接触的比例（%）", fontsize=9)
    ax2.grid(axis="x", color="#e5e7eb", lw=0.8)
    ax2.set_axisbelow(True)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)
    ax2.set_title("四个设置 + 合并：Clopper–Pearson 95% 区间\n（灰带 = 摘要里 50–88% 的点估计极差）",
                  fontsize=10.2, loc="left")
    ax2.text(2, len(rows) - 0.55,
             f"McNemar 精确检验：ALL {mcnemar['ALL']['mirror_only']}:{mcnemar['ALL']['panel_only']}, "
             f"p={mcnemar['ALL']['p_value']:.1e}；"
             f"N {mcnemar['N']['mirror_only']}:{mcnemar['N']['panel_only']}, "
             f"p={mcnemar['N']['p_value']:.1e}",
             fontsize=8.0, color="#4a5058")

    # --- bottom right: F against the mirror-failure denominator --------------
    ax3 = fig.add_subplot(grid[1, 1])
    labels = [s["label"] for s in settings]
    shares = [s["F_share_of_mirror_failures"] * 100 for s in settings]
    xs = list(range(len(settings)))
    bars = ax3.bar(xs, shares, color="#2c5f8a", width=0.62)
    for x, s, bar in zip(xs, settings, bars):
        ax3.text(x, bar.get_height() + 1.2,
                 f"{s['F']}/{s['mirror_failures']} = {s['F_share_of_mirror_failures'] * 100:.0f}%\n"
                 f"（占单条件降幅 {s['F_share_of_drop'] * 100:.0f}%）",
                 ha="center", fontsize=8.2, color="#374151")
    ax3.set_xticks(xs)
    short = [s["label"].replace(" · ", "\n") for s in settings]
    ax3.set_xticklabels(short, fontsize=7.8)
    ax3.set_ylim(0, 62)
    ax3.set_ylabel("F 占该设置全部 mirror 失败的比例（%）", fontsize=8.8)
    ax3.grid(axis="y", color="#e5e7eb", lw=0.8)
    ax3.set_axisbelow(True)
    for spine in ("top", "right"):
        ax3.spines[spine].set_visible(False)
    ax3.set_title("分母错位：F 只是本可归因于反射的那一小块残差\n"
                  "（百分比上方为 F/全部 mirror 失败，括号内为 F 占该条件 SR 降幅的上限）",
                  fontsize=9.8, loc="left")

    fig.suptitle("精确统计：无接触比例、配对不对称与它们各自的分母", fontsize=13, y=0.985)
    fig.text(0.5, 0.012,
             f"无接触比例四设置齐性置换检验 p={homogeneity['p_value']:.2f}（chi2={homogeneity['chi2']:.2f}）"
             "：四个点估计之间的差异落在抽样噪声内，50–88% 是极差而非区间。",
             ha="center", fontsize=8.6, color="#4a5058")
    fig.tight_layout(rect=(0, 0.03, 1, 0.955))
    fig.savefig(path, dpi=1600 / fig.get_figwidth(), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()