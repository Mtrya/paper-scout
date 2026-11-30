"""Architecture compute/memory ledger & complete Table S6/S8/S9 statistical audit for HOG-WAM.

Reproduces:
1. Exact parameter & inference memory breakdown from code/HOG-WAM fixtures + specs.
2. Exact analytic training FLOPs (per-sample and run-total) matching training/train.py:flops_per_sample,
   plus inference per-replan FLOPs (1x RGB DiT prefill + 10x ActionDiT Euler steps).
3. Table S6 (Franka, 4 tasks x 2 conditions x 2 models, 25 trials each) Wilson 95% CIs,
   two-sided Fisher exact p-values, and leave-block-stacking-out sensitivity.
4. Table S8 + S9 (RoboTwin, 50 tasks x 6 conditions x 4 models) full paired task-delta
   distributions, win/tie/loss counts, Wilcoxon signed-rank & exact sign tests, and
   extreme gain/loss task attribution relative to 0002-canonical-seed unpaired variance.

Outputs:
- runs/2026-11-30-gdn2-hogwam/hog-wam-2611.34811/code/results_stats_audit.json
- runs/2026-11-30-gdn2-hogwam/assets/hogwam-robotwin-franka-audit.png
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


WORKSPACE = Path(__file__).resolve().parents[4]
PAPER_MD = WORKSPACE / "papers/wam/hog-wam-2611.34811.md"
OFFICIAL_INV = WORKSPACE / "code/HOG-WAM/tests/fixtures/official_key_inventory.json"
VIDEO_INV = WORKSPACE / "code/HOG-WAM/tests/fixtures/wan22_5b_orbax_inventory.json"
OUT_JSON = Path(__file__).resolve().parent / "results_stats_audit.json"
OUT_FIG = WORKSPACE / "runs/2026-11-30-gdn2-hogwam/assets/hogwam-robotwin-franka-audit.png"


def compute_arch_and_flops() -> dict:
    """Compute exact parameter counts, memory ledger, and FLOPs matching train.py."""
    off = json.loads(OFFICIAL_INV.read_text())
    vid = json.loads(VIDEO_INV.read_text())

    total_deployed_rt = int(off["meta"]["total_params"])  # 6,020,749,518
    video_dit_params = int(vid["meta"]["total_params"])  # 4,999,787,712
    proprio_rt_params = 14 * 4096 + 4096  # 61,440
    mot_total_rt = total_deployed_rt - proprio_rt_params
    action_dit_params_rt = mot_total_rt - video_dit_params  # 1,020,900,366

    # LIBERO adjusts proprio_dim=8, action_dim=7 (tiny diff in input/output linear heads)
    # Using exact Wan2.2/ActionDiT hidden_dim=1024 specs:
    action_dit_delta_libero = (7 - 14) * 1024 + (7 - 14) * 1024 + (7 - 14)  # encoder & proj_out
    proprio_lib_params = 8 * 4096 + 4096  # 36,864
    total_deployed_libero = total_deployed_rt - proprio_rt_params + proprio_lib_params + action_dit_delta_libero

    hog_dit_params = video_dit_params
    train_total_hogwam_rt = total_deployed_rt + hog_dit_params

    # Analytic FLOPs matching training/train.py:351-393
    # (2 FLOPs per MAC, backward = 2x forward -> 3x forward)
    def train_flops_per_sample(
        *,
        s_v: int,
        s_a: int,
        has_hog: bool,
        s_ctx: int = 129,
        num_layers: int = 30,
        v_h: int = 3072,
        v_ffn: int = 14336,
        a_h: int = 1024,
        a_ffn: int = 4096,
        inner: int = 3072,
        text_dim: int = 4096,
    ) -> float:
        def tower(hidden: int, ffn: int, tokens: int) -> float:
            qkv = 3.0 * 2.0 * tokens * hidden * inner
            out = 2.0 * tokens * inner * hidden
            cross_q = 2.0 * tokens * hidden * inner
            cross_kv = 2.0 * 2.0 * s_ctx * text_dim * inner
            cross_scores = 2.0 * 2.0 * tokens * s_ctx * inner
            cross_out = 2.0 * tokens * inner * hidden
            mlp = 2.0 * 2.0 * tokens * hidden * ffn
            return qkv + out + cross_q + cross_kv + cross_scores + cross_out + mlp

        n_vt = 2 if has_hog else 1
        per_layer = n_vt * tower(v_h, v_ffn, s_v) + tower(a_h, a_ffn, s_a)
        joint_tokens = (2 * s_v + s_a) if has_hog else (s_v + s_a)
        per_layer += 2.0 * 2.0 * (joint_tokens ** 2) * inner
        return 3.0 * num_layers * per_layer

    # Inference forward-only FLOPs per replan:
    # 1) RGB DiT prefill on s_v_prefill tokens (cross_kv computed for RGB tower)
    # 2) Action DiT x N_euler steps (default 10) on s_a_infer tokens attending to [s_v_prefill + s_a_infer] keys
    def infer_flops_per_replan(
        *,
        s_v_prefill: int,
        s_a_infer: int = 32,
        n_euler: int = 10,
        s_ctx: int = 129,
        num_layers: int = 30,
        v_h: int = 3072,
        v_ffn: int = 14336,
        a_h: int = 1024,
        a_ffn: int = 4096,
        inner: int = 3072,
        text_dim: int = 4096,
    ) -> dict:
        def tower_fwd(hidden: int, ffn: int, tokens: int) -> float:
            qkv = 3.0 * 2.0 * tokens * hidden * inner
            out = 2.0 * tokens * inner * hidden
            cross_q = 2.0 * tokens * hidden * inner
            cross_kv = 2.0 * 2.0 * s_ctx * text_dim * inner
            cross_scores = 2.0 * 2.0 * tokens * s_ctx * inner
            cross_out = 2.0 * tokens * inner * hidden
            mlp = 2.0 * 2.0 * tokens * hidden * ffn
            return qkv + out + cross_q + cross_kv + cross_scores + cross_out + mlp

        prefill_per_layer = tower_fwd(v_h, v_ffn, s_v_prefill) + 2.0 * 2.0 * (s_v_prefill ** 2) * inner
        prefill_total = num_layers * prefill_per_layer

        # Action step uses cached video K/V for self-attn and cached context K/V (or recomputed; minor diff)
        # Charge tower projections + cross_scores + cross_out + cross_kv once per Euler call
        act_per_layer = (
            tower_fwd(a_h, a_ffn, s_a_infer)
            + 2.0 * 2.0 * s_a_infer * (s_v_prefill + s_a_infer) * inner
        )
        action_total = n_euler * num_layers * act_per_layer
        return {
            "rgb_prefill_tflops": prefill_total / 1e12,
            "action_10step_tflops": action_total / 1e12,
            "total_tflops": (prefill_total + action_total) / 1e12,
            "rgb_prefill_share": prefill_total / (prefill_total + action_total),
        }

    # Verify against repo test_train_step & train_log_completed benchmarks (tau=1, RoboTwin Sv=360, Sa=32)
    rt_tau1_fast = train_flops_per_sample(s_v=360, s_a=32, has_hog=False) / 1e12
    rt_tau1_hog = train_flops_per_sample(s_v=360, s_a=32, has_hog=True) / 1e12

    # Actual paper training configs (Table S2 + configs/training/*.example.yaml: tau_copies=8 -> Sa_train=256)
    rt_tau8_fast = train_flops_per_sample(s_v=360, s_a=256, has_hog=False) / 1e12
    rt_tau8_hog = train_flops_per_sample(s_v=360, s_a=256, has_hog=True) / 1e12
    lib_tau8_fast = train_flops_per_sample(s_v=294, s_a=256, has_hog=False) / 1e12
    lib_tau8_hog = train_flops_per_sample(s_v=294, s_a=256, has_hog=True) / 1e12

    # Total run training compute: steps * global_batch_size * tflops/sample -> PFLOPs (1e15) / EFLOPs (1e18)
    rt_steps, rt_bs = 29365, 1024
    lib_steps, lib_bs = 13200, 256
    rt_total_fast_eflops = rt_steps * rt_bs * rt_tau8_fast / 1e6
    rt_total_hog_eflops = rt_steps * rt_bs * rt_tau8_hog / 1e6
    lib_total_fast_eflops = lib_steps * lib_bs * lib_tau8_fast / 1e6
    lib_total_hog_eflops = lib_steps * lib_bs * lib_tau8_hog / 1e6

    # VideoKVCache bf16 size: [30, 1, Sv_prefill, 3072] for K and V (2 tensors, 2 bytes each)
    kv_rt_bytes = 30 * 120 * 3072 * 2 * 2
    kv_lib_bytes = 30 * 98 * 3072 * 2 * 2

    return {
        "params": {
            "rgb_dit": video_dit_params,
            "hog_dit": hog_dit_params,
            "action_dit_robotwin": action_dit_params_rt,
            "proprio_encoder_robotwin": proprio_rt_params,
            "fastwam_deployed_robotwin": total_deployed_rt,
            "hogwam_train_robotwin": train_total_hogwam_rt,
            "fastwam_deployed_libero": total_deployed_libero,
            "rgb_share_of_deployed": video_dit_params / total_deployed_rt,
            "train_param_ratio_hog_over_fast": train_total_hogwam_rt / total_deployed_rt,
            "deployed_bf16_gb_decimal": total_deployed_rt * 2 / 1e9,
            "train_hogwam_bf16_gb_decimal": train_total_hogwam_rt * 2 / 1e9,
            "kv_cache_robotwin_mb": kv_rt_bytes / 1e6,
            "kv_cache_libero_mb": kv_lib_bytes / 1e6,
        },
        "train_flops": {
            "verify_tau1_fastwam_tflops": rt_tau1_fast,
            "verify_tau1_hogwam_tflops": rt_tau1_hog,
            "robotwin_tau8_fastwam_tflops_per_sample": rt_tau8_fast,
            "robotwin_tau8_hogwam_tflops_per_sample": rt_tau8_hog,
            "robotwin_train_ratio": rt_tau8_hog / rt_tau8_fast,
            "robotwin_run_fastwam_eflops": rt_total_fast_eflops,
            "robotwin_run_hogwam_eflops": rt_total_hog_eflops,
            "libero_tau8_fastwam_tflops_per_sample": lib_tau8_fast,
            "libero_tau8_hogwam_tflops_per_sample": lib_tau8_hog,
            "libero_train_ratio": lib_tau8_hog / lib_tau8_fast,
            "libero_run_fastwam_eflops": lib_total_fast_eflops,
            "libero_run_hogwam_eflops": lib_total_hog_eflops,
        },
        "infer_flops": {
            "robotwin_120tok": infer_flops_per_replan(s_v_prefill=120),
            "libero_98tok": infer_flops_per_replan(s_v_prefill=98),
        },
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def fisher_exact_two_sided(a: int, n1: int, b: int, n2: int) -> float:
    """Exact two-sided Fisher's test using hypergeometric PMF."""
    c = n1 - a
    d = n2 - b
    total = n1 + n2
    row1 = a + b

    def pmf(x: int) -> float:
        return math.comb(row1, x) * math.comb(total - row1, n1 - x) / math.comb(total, n1)

    p_obs = pmf(a)
    lo = max(0, row1 - n2)
    hi = min(row1, n1)
    return min(1.0, sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p_obs + 1e-12))


def analyze_franka_table_s6() -> dict:
    # Exact counts verified from Table S6 (lines 1785-1818 of papers/wam/hog-wam-2611.34811.md), n=25 each
    tasks = [
        {"task": "Bracket reorientation", "clean_f": 10, "clean_h": 12, "noisy_f": 3, "noisy_h": 5},
        {"task": "Produce placement", "clean_f": 15, "clean_h": 17, "noisy_f": 8, "noisy_h": 10},
        {"task": "Block stacking", "clean_f": 8, "clean_h": 20, "noisy_f": 6, "noisy_h": 9},
        {"task": "Cylinder insertion", "clean_f": 7, "clean_h": 10, "noisy_f": 0, "noisy_h": 0},
    ]
    out_tasks = []
    for row in tasks:
        cf_ci = wilson_ci(row["clean_f"], 25)
        ch_ci = wilson_ci(row["clean_h"], 25)
        nf_ci = wilson_ci(row["noisy_f"], 25)
        nh_ci = wilson_ci(row["noisy_h"], 25)
        out_tasks.append(
            {
                **row,
                "n": 25,
                "clean_delta_pp": (row["clean_h"] - row["clean_f"]) * 4.0,
                "clean_fisher_p": fisher_exact_two_sided(row["clean_h"], 25, row["clean_f"], 25),
                "clean_fastwam_ci95_pct": [round(cf_ci[0] * 100, 1), round(cf_ci[1] * 100, 1)],
                "clean_hogwam_ci95_pct": [round(ch_ci[0] * 100, 1), round(ch_ci[1] * 100, 1)],
                "noisy_delta_pp": (row["noisy_h"] - row["noisy_f"]) * 4.0,
                "noisy_fisher_p": fisher_exact_two_sided(row["noisy_h"], 25, row["noisy_f"], 25),
                "noisy_fastwam_ci95_pct": [round(nf_ci[0] * 100, 1), round(nf_ci[1] * 100, 1)],
                "noisy_hogwam_ci95_pct": [round(nh_ci[0] * 100, 1), round(nh_ci[1] * 100, 1)],
            }
        )

    def pool_summary(subset: list[dict], cond: str) -> dict:
        n = 25 * len(subset)
        sf = sum(r[f"{cond}_f"] for r in subset)
        sh = sum(r[f"{cond}_h"] for r in subset)
        return {
            "n_trials": n,
            "fastwam_success": sf,
            "hogwam_success": sh,
            "fastwam_rate_pct": round(100.0 * sf / n, 2),
            "hogwam_rate_pct": round(100.0 * sh / n, 2),
            "delta_pp": round(100.0 * (sh - sf) / n, 2),
            "fastwam_ci95_pct": [round(x * 100, 1) for x in wilson_ci(sf, n)],
            "hogwam_ci95_pct": [round(x * 100, 1) for x in wilson_ci(sh, n)],
            "fisher_p": fisher_exact_two_sided(sh, n, sf, n),
        }

    no_stack = [r for r in tasks if r["task"] != "Block stacking"]
    return {
        "tasks": out_tasks,
        "pooled_all4": {
            "clean": pool_summary(tasks, "clean"),
            "noisy": pool_summary(tasks, "noisy"),
        },
        "leave_block_stacking_out_3tasks": {
            "clean": pool_summary(no_stack, "clean"),
            "noisy": pool_summary(no_stack, "noisy"),
        },
    }


def wilcoxon_signed_rank_two_sided(diffs: np.ndarray) -> float:
    """Zero-dropping Wilcoxon signed-rank normal-approx with tie correction (two-sided)."""
    nz = diffs[diffs != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    abs_nz = np.abs(nz)
    order = np.argsort(abs_nz)
    sorted_abs = abs_nz[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_adj = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_abs[j] == sorted_abs[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        t = j - i
        if t > 1:
            tie_adj += t * (t * t - 1)
        i = j
    w_plus = float(np.sum(ranks[nz > 0]))
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_adj) / 24.0
    if var_w <= 0:
        return 1.0
    z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)  # continuity correction
    z = max(0.0, z)
    return math.erfc(z / math.sqrt(2.0))


def exact_sign_test_two_sided(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def parse_robotwin_tables_s8_s9() -> tuple[list[str], dict]:
    with PAPER_MD.open() as fh:
        lines = [l.strip() for l in fh.readlines()]

    def parse_blk(t_start: int, t_end: int, n_start: int, n_end: int, expected_sums: list[int]):
        tasks = lines[t_start - 1 : t_end]
        assert len(tasks) == 50
        cols, cur = [], []
        for x in lines[n_start - 1 : n_end]:
            if x == "":
                if cur:
                    cols.append(cur)
                    cur = []
            else:
                cur.append(int(x))
        if cur:
            cols.append(cur)
        assert len(cols) == 12
        assert all(len(c) == 50 for c in cols)
        assert [sum(c) for c in cols] == expected_sums, [sum(c) for c in cols]
        return tasks, cols

    tasks_s8, c8 = parse_blk(2021, 2070, 2072, 2682, [2299, 4383, 4604, 4594, 2469, 4288, 4565, 4568, 1830, 3898, 3943, 4143])
    tasks_s9, c9 = parse_blk(2725, 2774, 2776, 3386, [2231, 4314, 4458, 4498, 2402, 4363, 4545, 4574, 2350, 4376, 4457, 4500])
    assert tasks_s8 == tasks_s9

    cond_defs = [
        ("Clean", c8[0:4]),
        ("Randomized", c8[4:8]),
        ("Mixed noise", c8[8:12]),
        ("Warm filter", c9[0:4]),
        ("Underexposure", c9[4:8]),
        ("Reduced contrast", c9[8:12]),
    ]
    data = {}
    for cond_name, (p_col, m_col, f_col, h_col) in cond_defs:
        p = np.asarray(p_col, dtype=int)
        m = np.asarray(m_col, dtype=int)
        f = np.asarray(f_col, dtype=int)
        h = np.asarray(h_col, dtype=int)
        d = h - f
        wins = int(np.sum(d > 0))
        ties = int(np.sum(d == 0))
        losses = int(np.sum(d < 0))
        gt_4pp = int(np.sum(d > 4))
        lt_m4pp = int(np.sum(d < -4))
        within_4pp = int(np.sum(np.abs(d) <= 4))

        order = np.argsort(d)
        worst = [
            {"task": tasks_s8[idx], "fastwam": int(f[idx]), "hogwam": int(h[idx]), "delta": int(d[idx])}
            for idx in order[:5]
        ]
        best = [
            {"task": tasks_s8[idx], "fastwam": int(f[idx]), "hogwam": int(h[idx]), "delta": int(d[idx])}
            for idx in order[-5:][::-1]
        ]
        data[cond_name] = {
            "pi05_mean": float(np.mean(p)),
            "motus_mean": float(np.mean(m)),
            "fastwam_mean": float(np.mean(f)),
            "hogwam_mean": float(np.mean(h)),
            "delta_mean": float(np.mean(d)),
            "delta_median": float(np.median(d)),
            "delta_std": float(np.std(d, ddof=1)),
            "delta_q25": float(np.percentile(d, 25)),
            "delta_q75": float(np.percentile(d, 75)),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "within_plus_minus_4pp_seed_band": within_4pp,
            "strictly_above_plus_4pp": gt_4pp,
            "strictly_below_minus_4pp": lt_m4pp,
            "wilcoxon_two_sided_p": wilcoxon_signed_rank_two_sided(d),
            "sign_test_two_sided_p": exact_sign_test_two_sided(wins, losses),
            "deltas": d.tolist(),
            "fastwam_per_task": f.tolist(),
            "hogwam_per_task": h.tolist(),
            "top_gains": best,
            "top_losses": worst,
        }

    # Aggregate across all 4 RoboTwin-Plus corruptions per task
    plus_deltas = np.mean(
        [np.asarray(data[c]["deltas"], dtype=float) for c in ("Mixed noise", "Warm filter", "Underexposure", "Reduced contrast")],
        axis=0,
    )
    plus_order = np.argsort(plus_deltas)
    data["_RoboTwin_Plus_4cond_mean"] = {
        "fastwam_mean": float(np.mean([data[c]["fastwam_mean"] for c in ("Mixed noise", "Warm filter", "Underexposure", "Reduced contrast")])),
        "hogwam_mean": float(np.mean([data[c]["hogwam_mean"] for c in ("Mixed noise", "Warm filter", "Underexposure", "Reduced contrast")])),
        "delta_mean": float(np.mean(plus_deltas)),
        "wins": int(np.sum(plus_deltas > 0)),
        "ties": int(np.sum(plus_deltas == 0)),
        "losses": int(np.sum(plus_deltas < 0)),
        "wilcoxon_two_sided_p": wilcoxon_signed_rank_two_sided(plus_deltas),
        "top_gains": [
            {"task": tasks_s8[idx], "mean_delta_pp": round(float(plus_deltas[idx]), 2)}
            for idx in plus_order[-5:][::-1]
        ],
        "top_losses": [
            {"task": tasks_s8[idx], "mean_delta_pp": round(float(plus_deltas[idx]), 2)}
            for idx in plus_order[:5]
        ],
    }
    return tasks_s8, data


def make_audit_figure(franka: dict, robotwin: dict) -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans"],
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "figure.dpi": 112,
        }
    )
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.9), gridspec_kw={"width_ratios": [1.34, 1.0]}
    )

    # --- Panel 1: RoboTwin 50-task paired deltas across 6 conditions ---
    conds = ["Clean", "Randomized", "Mixed noise", "Warm filter", "Underexposure", "Reduced contrast"]
    short_labels = ["Clean", "Randomized", "Mixed\nnoise", "Warm\nfilter", "Under-\nexposure", "Reduced\ncontrast"]
    rng = np.random.default_rng(7)

    ax1.axhspan(-4, 4, color="#FFF3CD", alpha=0.85, zorder=0, label="Unpaired seed drift (~91.9% overlap: ±4 pp typical)")
    ax1.axhline(0, color="#444444", lw=1.0, zorder=1)
    ax1.axhline(4, color="#C77D00", lw=0.9, ls="--", zorder=1)
    ax1.axhline(-4, color="#C77D00", lw=0.9, ls="--", zorder=1)

    for i, cond in enumerate(conds):
        st = robotwin[cond]
        d = np.asarray(st["deltas"], dtype=float)
        jitter = rng.uniform(-0.18, 0.18, size=len(d))
        colors = np.where(d > 4, "#1F6FEB", np.where(d < -4, "#D93025", "#7B8794"))
        ax1.scatter(np.full_like(d, i) + jitter, d, c=colors, s=22, alpha=0.76, edgecolors="none", zorder=3)
        q25, q50, q75 = np.percentile(d, [25, 50, 75])
        ax1.plot([i - 0.24, i + 0.24], [q50, q50], color="#111111", lw=2.0, zorder=4)
        ax1.plot([i, i], [q25, q75], color="#111111", lw=3.2, alpha=0.55, zorder=4)
        mean_d = st["delta_mean"]
        ax1.scatter([i], [mean_d], marker="D", s=46, color="#0B3D91", edgecolor="white", linewidth=0.9, zorder=5)

        p_w = st["wilcoxon_two_sided_p"]
        p_str = "p<0.001" if p_w < 0.001 else f"p={p_w:.2f}"
        ax1.text(
            i,
            74.0,
            f"Δ={mean_d:+.2f}\nmed={st['delta_median']:+.1f}\n{st['wins']}W/{st['ties']}T/{st['losses']}L\n{p_str}",
            ha="center",
            va="top",
            fontsize=7.6,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#DDDDDD", alpha=0.94),
        )

    # Annotate salient real task outliers (all visible inside [-44, 78])
    g0, g1, g2 = robotwin["Mixed noise"]["top_gains"][:3]
    ax1.annotate(
        f"{g0['task']} ({g0['fastwam']}→{g0['hogwam']}, +55)\n{g1['task']} ({g1['fastwam']}→{g1['hogwam']}, +54)",
        xy=(2.0, 54.5),
        xytext=(0.15, 43.0),
        fontsize=7.6,
        color="#0F4C81",
        arrowprops=dict(arrowstyle="->", color="#0F4C81", lw=0.9),
    )
    ax1.annotate(
        f"{g2['task']} (+{g2['delta']})",
        xy=(2.0, g2["delta"]),
        xytext=(2.55, 31.0),
        fontsize=7.6,
        color="#0F4C81",
        arrowprops=dict(arrowstyle="->", color="#0F4C81", lw=0.9),
    )
    bot_warm = robotwin["Warm filter"]["top_losses"][0]
    ax1.annotate(
        f"{bot_warm['task']}\n({bot_warm['fastwam']}→{bot_warm['hogwam']}, {bot_warm['delta']})",
        xy=(3, bot_warm["delta"]),
        xytext=(3.35, bot_warm["delta"] - 1.5),
        fontsize=7.6,
        color="#B3261E",
        arrowprops=dict(arrowstyle="->", color="#B3261E", lw=0.9),
    )

    ax1.set_xticks(range(len(conds)))
    ax1.set_xticklabels(short_labels, fontsize=8.8)
    ax1.set_ylim(-44, 77)
    ax1.set_yticks([-40, -20, 0, 20, 40, 60])
    ax1.set_ylabel("Task Success Delta: HOG-WAM − FastWAM (pp)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. RoboTwin 50 Tasks (Tables S8–S9): Paired Deltas vs. Seed Drift", fontsize=10.3, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.94)

    # --- Panel 2: Franka Table S6 with 95% Wilson CIs & Fisher p ---
    rows = []
    for t in franka["tasks"]:
        rows.append((t["task"] + "\n(Clean)", t["clean_f"] * 4, t["clean_fastwam_ci95_pct"], t["clean_h"] * 4, t["clean_hogwam_ci95_pct"], t["clean_fisher_p"], False))
    rows.append((
        "Macro-avg All 4\n(Clean, n=100)",
        franka["pooled_all4"]["clean"]["fastwam_rate_pct"],
        franka["pooled_all4"]["clean"]["fastwam_ci95_pct"],
        franka["pooled_all4"]["clean"]["hogwam_rate_pct"],
        franka["pooled_all4"]["clean"]["hogwam_ci95_pct"],
        franka["pooled_all4"]["clean"]["fisher_p"],
        True,
    ))
    rows.append((
        "Excl. Block stack\n(Clean, n=75)",
        franka["leave_block_stacking_out_3tasks"]["clean"]["fastwam_rate_pct"],
        franka["leave_block_stacking_out_3tasks"]["clean"]["fastwam_ci95_pct"],
        franka["leave_block_stacking_out_3tasks"]["clean"]["hogwam_rate_pct"],
        franka["leave_block_stacking_out_3tasks"]["clean"]["hogwam_ci95_pct"],
        franka["leave_block_stacking_out_3tasks"]["clean"]["fisher_p"],
        True,
    ))
    rows.append((
        "Macro-avg All 4\n(Noisy, n=100)",
        franka["pooled_all4"]["noisy"]["fastwam_rate_pct"],
        franka["pooled_all4"]["noisy"]["fastwam_ci95_pct"],
        franka["pooled_all4"]["noisy"]["hogwam_rate_pct"],
        franka["pooled_all4"]["noisy"]["hogwam_ci95_pct"],
        franka["pooled_all4"]["noisy"]["fisher_p"],
        True,
    ))

    y_pos = np.arange(len(rows))[::-1]
    ax2.axhline(2.5, color="#999999", lw=0.8, ls="--")
    ax2.axvline(100, color="#E2E8F0", lw=0.8, ls="-")
    for idx, (label, vf, cif, vh, cih, p_val, is_summary) in enumerate(rows):
        y = y_pos[idx]
        dy = 0.16
        ax2.errorbar(
            vf, y + dy, xerr=[[vf - cif[0]], [cif[1] - vf]],
            fmt="o", color="#64748B", ecolor="#94A3B8", elinewidth=2.0, capsize=3, ms=6,
            label="FastWAM (95% Wilson CI)" if idx == 0 else None,
        )
        ax2.errorbar(
            vh, y - dy, xerr=[[vh - cih[0]], [cih[1] - vh]],
            fmt="s", color="#1F6FEB", ecolor="#60A5FA", elinewidth=2.0, capsize=3, ms=6,
            label="HOG-WAM (95% Wilson CI)" if idx == 0 else None,
        )
        delta_val = vh - vf
        p_txt = f"p={p_val:.4f}" if p_val < 0.01 else f"p={p_val:.2f}"
        txt_color = "#1F6FEB" if p_val < 0.05 else "#444444"
        weight = "bold" if (p_val < 0.05 or is_summary) else "normal"
        ax2.text(103.0, y, f"{delta_val:+.0f} pp\n{p_txt}", ha="left", va="center", fontsize=8.0, color=txt_color, fontweight=weight)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    ax2.set_xlim(-3, 123)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.7, len(rows) - 0.1)
    ax2.set_xlabel("Success Rate (%) with Pointwise 95% Wilson Interval", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Franka Real Robot (Table S6, n=25/task): Confidence & Leave-1-Out", fontsize=10.3, fontweight="bold", pad=22)
    ax2.grid(axis="x", linestyle=":", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.45, 0.995), ncol=2, fontsize=7.9, frameon=False)

    plt.tight_layout(w_pad=1.8)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=112, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    arch = compute_arch_and_flops()
    franka = analyze_franka_table_s6()
    tasks, robotwin = parse_robotwin_tables_s8_s9()
    make_audit_figure(franka, robotwin)

    payload = {
        "arch_and_flops": arch,
        "franka_table_s6": franka,
        "robotwin_tables_s8_s9": {k: v for k, v in robotwin.items()},
        "robotwin_tasks": tasks,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    p = arch["params"]
    tf = arch["train_flops"]
    inf_rt = arch["infer_flops"]["robotwin_120tok"]
    print("=== ARCH & FLOPs LEDGER ===")
    print(f"Deployed MoT+proprio (RoboTwin): {p['fastwam_deployed_robotwin']:,} params ({p['deployed_bf16_gb_decimal']:.2f} GB bf16)")
    print(f"  RGB DiT: {p['rgb_dit']:,} ({p['rgb_share_of_deployed']*100:.2f}%), Action DiT: {p['action_dit_robotwin']:,}")
    print(f"Training HOG-WAM (RoboTwin): {p['hogwam_train_robotwin']:,} params ({p['train_param_ratio_hog_over_fast']:.3f}x, {p['train_hogwam_bf16_gb_decimal']:.2f} GB bf16)")
    print(f"Verify tau=1 FLOPs/sample: FastWAM={tf['verify_tau1_fastwam_tflops']:.3f} TFLOP, HOG-WAM={tf['verify_tau1_hogwam_tflops']:.3f} TFLOP")
    print(f"RoboTwin tau=8 FLOPs/sample: FastWAM={tf['robotwin_tau8_fastwam_tflops_per_sample']:.3f}, HOG-WAM={tf['robotwin_tau8_hogwam_tflops_per_sample']:.3f} ({tf['robotwin_train_ratio']:.3f}x)")
    print(f"LIBERO tau=8 FLOPs/sample: FastWAM={tf['libero_tau8_fastwam_tflops_per_sample']:.3f}, HOG-WAM={tf['libero_tau8_hogwam_tflops_per_sample']:.3f} ({tf['libero_train_ratio']:.3f}x)")
    print(f"Infer per replan (RoboTwin 120 tok): RGB prefill={inf_rt['rgb_prefill_tflops']:.3f} TFLOP ({inf_rt['rgb_prefill_share']*100:.1f}%), 10x Action={inf_rt['action_10step_tflops']:.3f} TFLOP, KV cache={p['kv_cache_robotwin_mb']:.2f} MB")

    print("\n=== FRANKA TABLE S6 AUDIT ===")
    for t in franka["tasks"]:
        print(f"  {t['task']:22s} Clean {t['clean_f']}/25 -> {t['clean_h']}/25 ({t['clean_delta_pp']:+.0f}pp, p={t['clean_fisher_p']:.4f}) | Noisy {t['noisy_f']}/25 -> {t['noisy_h']}/25 ({t['noisy_delta_pp']:+.0f}pp, p={t['noisy_fisher_p']:.4f})")
    pa, lo = franka["pooled_all4"], franka["leave_block_stacking_out_3tasks"]
    print(f"  All 4 Clean: {pa['clean']['fastwam_success']}/100 -> {pa['clean']['hogwam_success']}/100 ({pa['clean']['delta_pp']:+.1f}pp, p={pa['clean']['fisher_p']:.4f})")
    print(f"  Excl Block Clean: {lo['clean']['fastwam_success']}/75 -> {lo['clean']['hogwam_success']}/75 ({lo['clean']['delta_pp']:+.1f}pp, p={lo['clean']['fisher_p']:.4f})")
    print(f"  All 4 Noisy: {pa['noisy']['fastwam_success']}/100 -> {pa['noisy']['hogwam_success']}/100 ({pa['noisy']['delta_pp']:+.1f}pp, p={pa['noisy']['fisher_p']:.4f})")

    print("\n=== ROBOTWIN TABLES S8-S9 AUDIT ===")
    for cond in ["Clean", "Randomized", "Mixed noise", "Warm filter", "Underexposure", "Reduced contrast"]:
        st = robotwin[cond]
        print(f"  {cond:18s}: F={st['fastwam_mean']:.2f}% H={st['hogwam_mean']:.2f}% d={st['delta_mean']:+.2f}pp (med={st['delta_median']:+.1f}) {st['wins']}W/{st['ties']}T/{st['losses']}L | <=±4pp:{st['within_plus_minus_4pp_seed_band']}/50 | wilcoxon p={st['wilcoxon_two_sided_p']:.4g} | worst={st['top_losses'][0]} | best={st['top_gains'][0]}")
    print(f"Saved JSON -> {OUT_JSON}")
    print(f"Saved FIG  -> {OUT_FIG}")


if __name__ == "__main__":
    main()
