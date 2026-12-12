#!/usr/bin/env python3
"""WM4VLA 线程 B1 探针：陈旧观测 vs 观测预测 的闭环权衡（v5，确定性球 + 级联速度控制）。

任务抽象：球以恒速 v̄ 沿 +y 穿过工作区（无过程噪声——把不可预测游走归零，
让"陈旧偏置 vs 预测噪声"成为仅有的两个误差源），机器人（双积分器+阻力）
须**持续跟随**球：存在连续 W 步、距离 ≤ r 的时段才算成功（dwell 判据）。

所有臂共享动力学、规划器与种子，仅改变规划器在重规划时刻拿到的球位置估计 p̂：

  oracle        p̂ = p_b(t_k)                         完美预测上界
  stale         p̂ = p_b(t_k - h)                     Naive Async（零预测）
  forecast      p̂ = p_b(t_k) + N(0, eps(h)^2)        WM4VLA 式预测
  stale_extrap  p̂ = p_b(t_k-h) + v_hat*h             解析速度补偿（速度知识有误差）
  sync_stall    p̂ = p_b(t_k) 新鲜，但每周期先滑行 d=h 步 —— 同步执行（停摆代价）

控制：级联 P——期望速度 v_des = v̄ + clip(Kp·e, ±V_CAP)（e = target − p_r，
target = p̂ + v̄·(t − t_ref) 做块内外推），a = clip(Kv·(v_des − v_r), ±A_MAX)。
块语义：每 s 步刷新 p̂，块内对同一 p̂ 反馈；陈旧性只通过 p̂ 的年龄/噪声进入。
离散稳定性要求位置增益 Kp < 2（e_{t+1} = (1−Kp)·e_t），取 Kp=0.7。

预测误差标定：eps(h) = kappa * h^alpha，
  alpha 由论文 Table 7（multi-horizon teacher）PSNR-h 斜率最小二乘拟合；
  kappa = 0.0119 * D0，0.0119 为论文 h=1 的像素 RMS 误差
  （MSE = 10^(-PSNR/10)，PSNR=38.4753 -> RMS=0.0119），D0 为初始间距。

相图平面取无量纲两组（h=5 固定）：
  B = h * vbar / r   （陈旧偏置 / 任务容差）—— 扫 v̄
  E = eps(h) / r     （预测噪声 / 任务容差）—— 扫 κ
净亏条件（反转区）：B << 1 且 E ~> 1——陈旧无害、预测噪声纯亏损。
验证钩子：Meta-World Easy d=3/d=4 的反转（67.14 vs 73.09；68.57 vs 72.74）
应落在 B≈0、E 中等的反转区；传送带/Kinetix 动态任务应落在 B>>1 的预测胜出区。

标定纪律（calibration.md）：
  1) stale(h=0) 与 oracle 逐位一致（零陈旧 = 完美预测）；
  2) forecast(kappa=0) 与 oracle 逐位一致（零预测误差 = 完美预测）；
  3) forecast 臂实测输入 RMS == 声称的 eps(h)（自诊断量）；
  4) 球轨迹跨臂逐位一致（外生噪声按种子共享；σ=0 时球轨迹完全确定）。
先跑标定，全部通过后才跑扫描网格。所有结果写 code/results/*.csv。
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

# ---------------- 参数 ----------------
SEED = 20261212
N_SEEDS = 200
T = 200                 # episode 步数
S_CHUNK = 8             # 动作块长度（块内对同一 p̂ 反馈）
W_DWELL = 12            # 连续贴近步数阈值（dwell 判据）
H_GRID = [1, 2, 3, 4, 5, 6, 7, 8]
V_GRID = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
SIGMA0 = 0.0            # 球过程噪声=0（确定性球；噪声只从预测误差进入）
RHO = 0.9               # OU 速度均值回归（σ=0 时不生效，保留接口）
A_MAX = 2.0
DRAG = 0.3
R_INT = 0.5             # 跟随容差
D0 = 6.0                # 球初始 x 间距（也是预测误差的长度尺度锚点）
Y0 = 6.0                # 球初始 |y|，沿 +y 运动
K_POS = 0.7             # 位置误差 -> 期望速度（须 <2 保证离散稳定）
V_CAP = 1.6             # 追赶速度帽（相对带速）
K_VEL = 1.0             # 速度跟踪 -> 加速度（软伺服，避免一步饱和 bang-bang）
LAG_COMP = DRAG / (K_VEL * K_POS)  # 前馈超前（步）：抵消速度伺服拖尾造成的稳态跟踪滞后
SIGMA_VHAT = 0.15       # stale_extrap 的速度知识相对误差

H_MAP = 5               # 相图固定 h（对应 Meta-World d=3 的 h=ceil(1.491*3)=5）

ARMS = ["oracle", "stale", "forecast", "stale_extrap", "sync_stall"]

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


# ---------------- 论文标定 ----------------
PSNR_TABLE7 = {1: 38.4753, 2: 37.8439, 3: 37.3862, 4: 36.9518, 5: 36.5775, 6: 36.1238}


def fit_alpha() -> tuple[float, float]:
    """MSE = c * h^(2 alpha) 的最小二乘拟合，返回 (alpha, c)。"""
    hs = np.array(sorted(PSNR_TABLE7), dtype=float)
    mse = np.array([10 ** (-PSNR_TABLE7[int(h)] / 10.0) for h in hs])
    A = np.stack([np.ones_like(hs), np.log(hs)], axis=1)
    coef, *_ = np.linalg.lstsq(A, np.log(mse), rcond=None)
    c = math.exp(coef[0])
    alpha = coef[1] / 2.0
    return alpha, c


ALPHA, C_MSE = fit_alpha()
KAPPA = 0.0119 * D0


def eps(h: float, kappa: float | None = None, alpha: float | None = None) -> float:
    kappa = KAPPA if kappa is None else kappa
    alpha = ALPHA if alpha is None else alpha
    return kappa * h ** alpha


# ---------------- 环境 ----------------
def roll_ball(vbar: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """球轨迹 [T+1, N, 2]；恒速 v̄ 沿 +y（σ=0 时完全确定）。"""
    xi = rng.standard_normal((T, N_SEEDS, 2))
    p = np.empty((T + 1, N_SEEDS, 2))
    v = np.empty((T + 1, N_SEEDS, 2))
    p[0] = np.stack([np.full(N_SEEDS, D0), np.full(N_SEEDS, -Y0)], axis=1)
    v[0] = np.stack([np.zeros(N_SEEDS), np.full(N_SEEDS, vbar)], axis=1)
    vb = np.array([0.0, vbar])
    for t in range(T):
        v[t + 1] = RHO * v[t] + (1 - RHO) * vb + sigma * xi[t]
        p[t + 1] = p[t] + v[t + 1]
    return p


def step_robot(p_r, v_r, a):
    v_r = v_r + (a - DRAG * v_r)
    p_r = p_r + v_r
    return p_r, v_r


def control(p_r, v_r, p_hat, vb, ahead):
    """级联 P：位置误差 -> 期望速度（速度帽）-> 加速度。含前馈超前。"""
    target = p_hat + vb[None, :] * (LAG_COMP + ahead)
    e = target - p_r
    v_des = vb[None, :] + np.clip(K_POS * e, -V_CAP, V_CAP)
    a = K_VEL * (v_des - v_r)
    return np.clip(a, -A_MAX, A_MAX)


def run_arm(arm: str, h: int, vbar: float, sigma: float,
            ball: np.ndarray, rng: np.random.Generator,
            kappa: float | None = None, alpha: float | None = None):
    """跑单臂，返回 (solve[N], best_dwell[N], diag)。球轨迹 ball 由外部共享。"""
    N = N_SEEDS
    vb = np.array([0.0, vbar])

    if arm == "forecast":
        fnoise = rng.standard_normal((N, 2)) * eps(h, kappa, alpha)
    else:
        fnoise = None
    if arm == "stale_extrap":
        vhat = vb + rng.standard_normal((N, 2)) * (SIGMA_VHAT * max(vbar, 0.2) + 0.02)
    else:
        vhat = None

    p_r = np.zeros((N, 2))
    v_r = np.zeros((N, 2))
    near = np.zeros(N, dtype=int)
    best_dwell = np.zeros(N, dtype=int)
    coast_total = 0
    input_err_sq = 0.0
    input_n = 0
    steps_left = 0
    plan_at = 0
    t = 0
    p_hat = ball[0].copy()
    t_ref = 0

    while t < T:
        replan = False
        if arm == "sync_stall":
            if steps_left == 0:
                # 滑行 h 步（推理期间无控制），然后从新鲜观测规划
                for _ in range(h):
                    if t >= T:
                        break
                    p_r, v_r = step_robot(p_r, v_r, np.zeros((N, 2)))
                    d = np.linalg.norm(p_r - ball[min(t + 1, T)], axis=1)
                    near = np.where(d <= R_INT, near + 1, 0)
                    best_dwell = np.maximum(best_dwell, near)
                    t += 1
                    coast_total += 1
                replan = True
        else:
            if t == plan_at:
                replan = True

        if replan:
            if arm == "oracle" or arm == "sync_stall":
                p_hat = ball[t].copy()
            elif arm == "stale":
                p_hat = ball[max(t - h, 0)].copy()
            elif arm == "forecast":
                p_hat = ball[t] + fnoise
            elif arm == "stale_extrap":
                p_hat = ball[max(t - h, 0)] + vhat * h
            if arm == "forecast":
                input_err_sq += float(np.sum((p_hat - ball[t]) ** 2))
                input_n += 2 * N  # 误差平方和按分量数归一（N 种子 × 2 维）
            steps_left = S_CHUNK
            plan_at = t + S_CHUNK
            t_ref = t

        if t >= T:
            break
        # 块内反馈：对同一 p̂ 做外推级联控制
        a = control(p_r, v_r, p_hat, vb, t - t_ref)
        p_r, v_r = step_robot(p_r, v_r, a)
        d = np.linalg.norm(p_r - ball[min(t + 1, T)], axis=1)
        near = np.where(d <= R_INT, near + 1, 0)
        best_dwell = np.maximum(best_dwell, near)
        steps_left -= 1
        t += 1

    solve = (best_dwell >= W_DWELL).astype(float)
    diag = {
        "coast_steps": coast_total,
        "input_rms": math.sqrt(input_err_sq / input_n) if input_n else 0.0,
    }
    return solve, best_dwell.astype(float), diag


def main():
    print(f"alpha = {ALPHA:.4f} (LSQ fit of Table 7 PSNR-h), c = {C_MSE:.3e}")
    print(f"kappa = {KAPPA:.4f} (= 0.0119 * D0), eps(5) = {eps(5):.4f}, eps(8) = {eps(8):.4f}")

    # ---------- 标定臂 ----------
    calib = {}
    ball0 = roll_ball(1.0, SIGMA0, np.random.default_rng(SEED))
    solve_o, dw_o, _ = run_arm("oracle", 0, 1.0, SIGMA0, ball0, np.random.default_rng(1))
    solve_s0, dw_s0, _ = run_arm("stale", 0, 1.0, SIGMA0, ball0, np.random.default_rng(1))
    calib["stale_h0_equals_oracle"] = bool(
        np.array_equal(solve_o, solve_s0) and np.array_equal(dw_o, dw_s0))
    solve_f0, dw_f0, _ = run_arm("forecast", 3, 1.0, SIGMA0, ball0,
                                 np.random.default_rng(2), kappa=0.0)
    calib["forecast_kappa0_equals_oracle"] = bool(
        np.array_equal(solve_o, solve_f0) and np.array_equal(dw_o, dw_f0))
    for hh in [1, 5, 8]:
        _, _, dg = run_arm("forecast", hh, 1.0, SIGMA0, ball0, np.random.default_rng(3))
        calib[f"forecast_input_rms_h{hh}"] = dg["input_rms"]
        calib[f"eps_claimed_h{hh}"] = eps(hh)
    _, _, dg = run_arm("sync_stall", 5, 1.0, SIGMA0, ball0, np.random.default_rng(4))
    calib["sync_stall_coast_steps_h5"] = dg["coast_steps"]

    ok = calib["stale_h0_equals_oracle"] and calib["forecast_kappa0_equals_oracle"]
    for hh in [1, 5, 8]:
        ok &= abs(calib[f"forecast_input_rms_h{hh}"] - calib[f"eps_claimed_h{hh}"]) < 0.05 * calib[f"eps_claimed_h{hh}"]
    calib["all_passed"] = bool(ok)
    print("calibration:", json.dumps(calib))
    (RESULTS / "probe1_calibration.json").write_text(json.dumps(calib, indent=1))
    if not ok:
        raise SystemExit("calibration FAILED — aborting sweep")

    # oracle 天花板自检：各速度下必须接近 1
    for vbar in [0.0, 0.5, 1.0]:
        ball = roll_ball(vbar, SIGMA0, np.random.default_rng(SEED + int(vbar * 1000)))
        solve, _, _ = run_arm("oracle", H_MAP, vbar, SIGMA0, ball, np.random.default_rng(1))
        print(f"oracle ceiling @vbar={vbar}: {float(np.mean(solve)):.3f}")

    # ---------- 主切片：五臂 x vbar，h=H_MAP ----------
    rows = []
    for vbar in V_GRID:
        ball = roll_ball(vbar, SIGMA0, np.random.default_rng(SEED + int(vbar * 1000)))
        for arm in ARMS:
            rng2 = np.random.default_rng(SEED + 7 * (H_MAP + 1) + int(vbar * 1000))
            solve, dwell, dg = run_arm(arm, H_MAP, vbar, SIGMA0, ball, rng2)
            rows.append({
                "arm": arm, "vbar": vbar, "h": H_MAP, "r": R_INT,
                "B": H_MAP * vbar / R_INT, "E": eps(H_MAP) / R_INT,
                "solve_rate": float(np.mean(solve)),
                "mean_best_dwell": float(np.mean(dwell)),
                "input_rms": dg["input_rms"],
            })
        print(f"vbar={vbar} done")
    with open(RESULTS / "probe1_slice_vbar.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---------- (B x E) 无量纲相图，h=H_MAP ----------
    B_GRID = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    E_GRID = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    rows2 = []
    for B in B_GRID:
        for E in E_GRID:
            vbar = B * R_INT / H_MAP
            kappa = E * R_INT / H_MAP ** ALPHA
            ball = roll_ball(vbar, SIGMA0, np.random.default_rng(SEED + int(B * 100) * 10 + int(E * 100)))
            res = {}
            for arm in ["stale", "forecast", "oracle"]:
                rng2 = np.random.default_rng(SEED + 7 * (H_MAP + 1) + int(B * 100) + int(E * 1000))
                solve, dwell, dg = run_arm(arm, H_MAP, vbar, SIGMA0, ball, rng2,
                                           kappa=kappa if arm == "forecast" else None)
                res[arm] = float(np.mean(solve))
            rows2.append({
                "B": B, "E": E, "vbar": vbar, "kappa": kappa, "h": H_MAP, "r": R_INT,
                "solve_stale": res["stale"], "solve_forecast": res["forecast"],
                "solve_oracle": res["oracle"],
                "diff_forecast_minus_stale": res["forecast"] - res["stale"],
            })
        print(f"B={B} done")
    with open(RESULTS / "probe1_phase_BE.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows2[0]))
        w.writeheader()
        w.writerows(rows2)

    # ---------- h 扫描（vbar=0.05 与 vbar=0.5）----------
    rows3 = []
    for vbar in [0.05, 0.5]:
        ball = roll_ball(vbar, SIGMA0, np.random.default_rng(SEED + int(vbar * 1000)))
        for h in H_GRID:
            for arm in ["stale", "forecast", "oracle", "sync_stall"]:
                rng2 = np.random.default_rng(SEED + 7 * (h + 1) + int(vbar * 1000))
                solve, dwell, dg = run_arm(arm, h, vbar, SIGMA0, ball, rng2)
                rows3.append({
                    "arm": arm, "vbar": vbar, "h": h, "r": R_INT,
                    "B": h * vbar / R_INT, "E": eps(h) / R_INT,
                    "solve_rate": float(np.mean(solve)),
                    "mean_best_dwell": float(np.mean(dwell)),
                })
        print(f"h-sweep vbar={vbar} done")
    with open(RESULTS / "probe1_hsweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows3[0]))
        w.writeheader()
        w.writerows(rows3)

    # ---------- kappa 扫描（vbar=0.05 与 vbar=0.5，h=H_MAP）----------
    rows4 = []
    for vbar in [0.05, 0.5]:
        ball = roll_ball(vbar, SIGMA0, np.random.default_rng(SEED + 500 + int(vbar * 1000)))
        for kappa in [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5, 4.0]:
            rng2 = np.random.default_rng(SEED + 7 * (H_MAP + 1) + 500 + int(vbar * 1000))
            solve, dwell, dg = run_arm("forecast", H_MAP, vbar, SIGMA0, ball, rng2, kappa=kappa)
            rows4.append({
                "arm": "forecast", "vbar": vbar, "kappa": kappa, "h": H_MAP,
                "E": kappa * H_MAP ** ALPHA / R_INT,
                "solve_rate": float(np.mean(solve)),
            })
        rng3 = np.random.default_rng(SEED + 7 * (H_MAP + 1) + 500 + int(vbar * 1000))
        solve_s, dwell_s, _ = run_arm("stale", H_MAP, vbar, SIGMA0, ball, rng3)
        rows4.append({
            "arm": "stale", "vbar": vbar, "kappa": 0.0, "h": H_MAP, "E": 0.0,
            "solve_rate": float(np.mean(solve_s)),
        })
        print(f"kappa-sweep vbar={vbar} done")
    with open(RESULTS / "probe1_kappa_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows4[0]))
        w.writeheader()
        w.writerows(rows4)

    print("sweeps done ->", RESULTS)


if __name__ == "__main__":
    main()
