#!/usr/bin/env python3
"""WM4VLA 线程 B1 探针 2：直接 h 步预测 vs h 次单步滚动预测。

回答 Q3：为什么 horizon-conditioned 直接预测（不生成中间帧）是架构必需而非偏好。

三个层次：
1. 误差增长：直接预测一次注入标定噪声 eps(h) = kappa*h^alpha；
   滚动预测每步注入单步噪声 kappa（h=1 处两者同精度），误差随机游走累计
   -> RMS = kappa*sqrt(h)（滚动最优情形；真实 DiT 重编码还有相关漂移，只差不好）。
   用蒙特卡洛验证 sqrt(h) 律。
2. 时延：直接预测 delta = delta_step（常数）；滚动 delta = h*delta_step。
3. 调度可行性（自增强环）：h >= ceil((delta_VLA + delta_WM)/delta_t)。
   滚动的 delta_WM 随 h 线性增长 -> h >= delta_VLA/(delta_t - delta_step)；
   delta_step 逼近 delta_t 时 h_min 发散（滚动在紧调度下不可行）。
   代入真机数（delta_t=50ms, delta_VLA=107ms, delta_step=31.3ms）：
   滚动 h>=6、直接 h>=3。Meta-World 口径（delta_VLA=63.7ms，delta_t=delta_VLA/d）：
   d=1 直接 h=2；d>=2 滚动不可行。

输出 code/results/probe2_error_curves.csv 与 probe2_feasibility.csv。
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

import probe1_staleness_forecast as P1  # 复用 alpha/kappa 标定

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

KAPPA = P1.KAPPA
ALPHA = P1.ALPHA
N_MC = 200_000
H_GRID = list(range(1, 13))
DELTA_STEP = 31.3  # ms，论文 Table 4 加速后世界模型单次 image-to-image 延迟


def main():
    rng = np.random.default_rng(20261212)
    print(f"kappa = {KAPPA:.4f}, alpha = {ALPHA:.4f}")

    # ---------- 1) 误差增长 MC ----------
    rows = []
    for h in H_GRID:
        # 直接：一次注入 h 步标定噪声
        direct = rng.standard_normal(N_MC) * (KAPPA * h ** ALPHA)
        # 滚动：h 次单步预测，每步注入单步噪声（ iid，滚动的最优情形）
        steps = rng.standard_normal((h, N_MC)) * KAPPA
        rolling = steps.sum(axis=0)
        rms_direct = float(np.sqrt(np.mean(direct ** 2)))
        rms_rolling = float(np.sqrt(np.mean(rolling ** 2)))
        rows.append({
            "h": h,
            "rms_direct_analytic": KAPPA * h ** ALPHA,
            "rms_direct_mc": rms_direct,
            "rms_rolling_sqrt_law": KAPPA * math.sqrt(h),
            "rms_rolling_mc": rms_rolling,
            "ratio_rolling_over_direct": rms_rolling / rms_direct,
        })
        print(f"h={h:2d} direct={rms_direct:.4f} rolling={rms_rolling:.4f} ratio={rms_rolling/rms_direct:.2f}")
    with open(RESULTS / "probe2_error_curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---------- 2) 调度可行性 ----------
    settings = [
        # (名称, delta_VLA ms, delta_t ms)
        ("real_robot_20Hz", 107.0, 50.0),
        ("metaworld_d1", 63.7, 63.7),
        ("metaworld_d2", 63.7, 31.85),
        ("metaworld_d3", 63.7, 63.7 / 3),
        ("metaworld_d4", 63.7, 63.7 / 4),
    ]
    rows2 = []
    for name, dvla, dt in settings:
        for h in H_GRID:
            d_direct = DELTA_STEP
            d_rolling = h * DELTA_STEP
            rows2.append({
                "setting": name, "delta_vla_ms": dvla, "delta_t_ms": dt, "h": h,
                "wm_latency_direct_ms": d_direct,
                "wm_latency_rolling_ms": d_rolling,
                "budget_ms": h * dt,
                "feasible_direct": bool(h * dt >= dvla + d_direct),
                "feasible_rolling": bool(h * dt >= dvla + d_rolling),
            })
    with open(RESULTS / "probe2_feasibility.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows2[0]))
        w.writeheader()
        w.writerows(rows2)

    # 汇总打印各设置的最小可行 h
    print("\n最小可行 h（无则 None=不可行）：")
    for name, dvla, dt in settings:
        fd = [r["h"] for r in rows2 if r["setting"] == name and r["feasible_direct"]]
        fr = [r["h"] for r in rows2 if r["setting"] == name and r["feasible_rolling"]]
        print(f"  {name:16s} delta_t={dt:6.2f}ms  direct h_min={fd[0] if fd else None}   rolling h_min={fr[0] if fr else None}")

    # 3) 可行工作点处的误差对比
    print("\n可行工作点误差对比（RMS，kappa 单位）：")
    for name, hv in [("real_robot_20Hz", None), ("metaworld_d1", None)]:
        fd = [r["h"] for r in rows2 if r["setting"] == name and r["feasible_direct"]]
        fr = [r["h"] for r in rows2 if r["setting"] == name and r["feasible_rolling"]]
        if fd and fr:
            ed = KAPPA * fd[0] ** ALPHA
            er = KAPPA * math.sqrt(fr[0])
            print(f"  {name}: direct h={fd[0]} eps={ed:.4f} | rolling h={fr[0]} eps={er:.4f} | rolling/direct={er/ed:.2f}x")


if __name__ == "__main__":
    main()
