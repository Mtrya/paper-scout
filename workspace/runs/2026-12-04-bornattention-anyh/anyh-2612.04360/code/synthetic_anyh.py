"""Q1b probe: train a tiny AnyHPolicy on a synthetic 1-D tracking task where the
demonstration chunk genuinely depends on the demonstration horizon, then test whether
off-menu h queries reproduce the correct intermediate plans (continuous dial) or snap to
menu neighbours (discrete memory). Also runs the inference-time scaling counterfactual.

Task: cart p_{t+1} = p_t + a_t (velocity command, clip +-0.5); fixed two-sinusoid target.
Per episode draw h_demo ~ {2,4,8,16,32}; expert sets a_t = (tgt(t+h_demo) - p_t)/h_demo
(receding-horizon intercept). The SAME observation history thus maps to DIFFERENT demo
chunks depending on h_demo -- the h-input is required to disambiguate.

Evals:
  A  plan-match: |model chunk(h) - expert chunk(h)| for every integer h; off-menu h
     should match its own expert plan, not the nearest menu plan.
  B  closed-loop tracking with the async queue at L in {0,4,8}: error(h_exec) curve.
  C  inference-time scaling counterfactual: replace (h/32) by 1 and by h/8 in flow_map.

Run:  python3 synthetic_anyh.py <outdir> [assets_dir]
"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "code/anyh")
from anyh.model import AnyHPolicy  # noqa: E402
from anyh.normalizer import FieldNormalizer, Normalizer  # noqa: E402

MENU = [2, 4, 8, 16, 32]
H_MAX = 32
N_OBS = 8
AMAX = 0.5


def tgt(t):
    return 3.0 * math.sin(0.013 * t + 0.7) + 1.0 * math.sin(0.047 * t + 2.1)


def gen_episode(rng, h_demo, length=200):
    """Returns states (length, 2): (p, tgt(t)); actions (length,)."""
    p = rng.uniform(-3, 3)
    states, actions = np.zeros((length, 2), np.float32), np.zeros(length, np.float32)
    for t in range(length):
        states[t] = (p, tgt(t))
        a = float(np.clip((tgt(t + h_demo) - p) / h_demo, -AMAX, AMAX))
        actions[t] = a
        p = p + a
    return states, actions


def build_dataset(n_episodes=300, seed=0):
    rng = np.random.default_rng(seed)
    X, A = [], []  # windows: obs (8,2), actions (32,)
    for _ in range(n_episodes):
        h_demo = int(rng.choice(MENU))
        s, a = gen_episode(rng, h_demo)
        for w in range(0, len(s) - (N_OBS + H_MAX - 1) + 1):
            X.append(s[w:w + N_OBS])
            A.append(a[w:w + N_OBS + H_MAX - 1])  # full window; compute_loss slices [7:39]
    return np.asarray(X), np.asarray(A)


def train(X, A, steps=4000, batch=256, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    policy = AnyHPolicy(cameras=[], state_dim=2, action_dim=1, n_obs_steps=N_OBS, H_max=H_MAX,
                        horizon_menu=MENU, pretrained_vision=False, latent_dim=64,
                        ae_hidden_dim=64, flow_hidden_dim=64)
    norm = Normalizer()
    norm["state"] = FieldNormalizer.fit(X.reshape(-1, 2))
    norm["action"] = FieldNormalizer.fit(A.reshape(-1, 1))
    policy.normalizer = norm
    opt = torch.optim.AdamW(policy.parameters(), lr=lr)
    rng = np.random.default_rng(1)
    policy.train()
    for step in range(steps):
        idx = rng.integers(0, len(X), batch)
        obs = {"state": torch.from_numpy(X[idx])}
        act = torch.from_numpy(A[idx]).unsqueeze(-1)
        out = policy.compute_loss({"obs": obs, "action": act})
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            print(f"  step {step:5d} loss {out['loss'].item():.5f}", flush=True)
    policy.eval()
    return policy


# --------------------------------------------------------------------------- evals
def expert_chunk(p, t, h, length=H_MAX):
    """The executed 32-action record of an h_demo=h expert starting from (p, t)."""
    pp, out = p, []
    for i in range(length):
        a = float(np.clip((tgt(t + i + h) - pp) / h, -AMAX, AMAX))
        out.append(a)
        pp += a
    return np.array(out)


def model_chunk(policy, p, t, h):
    state = np.array([(p, tgt(t + k)) for k in range(N_OBS)], dtype=np.float32)[None]
    state_n = policy.normalizer["state"].normalize(torch.from_numpy(state))
    with torch.no_grad():
        z, c = policy.encode({"state": state_n})
        h_t = torch.full((1,), float(h))
        act = policy.decoder(policy.flow_map(z, c, h_t), h_t)
        act = policy.normalizer["action"].unnormalize(act)
    return act[0, :, 0].numpy()


def eval_plan_match(policy, n_test=200, seed=42):
    rng = np.random.default_rng(seed)
    errs = {h: [] for h in range(2, 33)}
    snap = {h: [] for h in range(2, 33)}
    for _ in range(n_test):
        p, t = rng.uniform(-3, 3), rng.uniform(0, 4000)
        for h in range(2, 33):
            m = model_chunk(policy, p, t, h)[:h]  # only the supervised prefix
            e = expert_chunk(p, t, h)[:h]
            errs[h].append(np.abs(m - e).mean())
            near = min(MENU, key=lambda mh: abs(mh - h))
            e_near = expert_chunk(p, t, near)[:h]
            snap[h].append(np.abs(m - e_near).mean())
    return {h: float(np.mean(v)) for h, v in errs.items()}, {h: float(np.mean(v)) for h, v in snap.items()}


def run_closed_loop(policy, h, L, steps=1500, seed=7, sigma_w=0.008, scale_mode="h/32"):
    """Tracking with the learned policy as chunk generator; same queue semantics as the repo."""
    rng = np.random.default_rng(seed)
    p = tgt(0)
    queue, in_flight, arrival = [], None, 0
    err2, stalls, hs_used = 0.0, 0, []
    for t in range(steps):
        if in_flight is not None and t >= arrival:
            queue, in_flight = in_flight, None
        if in_flight is None and len(queue) <= L:
            state = np.array([(p, tgt(t + k)) for k in range(N_OBS)], dtype=np.float32)[None]
            state_n = policy.normalizer["state"].normalize(torch.from_numpy(state))
            with torch.no_grad():
                z, c = policy.encode({"state": state_n})
                h_t = torch.full((1,), float(h))
                if scale_mode == "h/32":
                    z_h = policy.flow_map(z, c, h_t)
                elif scale_mode == "1":
                    z_h = z + policy.flow_net(z, c, h_t)
                elif scale_mode == "h/8":
                    z_h = z + (h_t / 8.0).unsqueeze(-1) * policy.flow_net(z, c, h_t)
                act = policy.decoder(z_h, h_t)
                act = policy.normalizer["action"].unnormalize(act)
            chunk = act[0, :h, 0].numpy()
            if t == 0 or L == 0:
                queue = list(chunk)
            elif h > L:
                in_flight, arrival = list(chunk[L:]), t + L
            else:
                in_flight, arrival = [], t + L
            hs_used.append(h)
        if queue:
            a = queue.pop(0)
        else:
            stalls += 1
            a = 0.0
        p = p + a + rng.normal(0, sigma_w)
        err2 += (p - tgt(t + 1)) ** 2
    return {"rmse": float(np.sqrt(err2 / steps)), "stall_rate": stalls / steps,
            "mean_h": float(np.mean(hs_used)) if hs_used else float("nan")}


def main():
    outdir = sys.argv[1]
    assets = sys.argv[2] if len(sys.argv) > 2 else outdir
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(assets, exist_ok=True)

    print("building dataset...", flush=True)
    X, A = build_dataset()
    print(f"windows: {len(X)}", flush=True)
    print("training tiny AnyH (CPU)...", flush=True)
    policy = train(X, A)
    torch.save({"model": policy.state_dict(), "ema": policy.state_dict(),
                "config": {"model": {"cameras": [], "state_dim": 2, "action_dim": 1,
                                     "n_obs_steps": N_OBS, "H_max": H_MAX, "horizon_menu": MENU,
                                     "latent_dim": 64, "ae_hidden_dim": 64, "ae_layers": 4,
                                     "flow_hidden_dim": 64, "flow_layers": 4, "flow_mlp_ratio": 4.0,
                                     "crop": [76, 76], "pretrained_vision": False,
                                     "latent_weight": 2.0, "recon_weight": 0.5}}},
               os.path.join(outdir, "synthetic_anyh.pt"))

    print("eval A: plan match", flush=True)
    errs, snap = eval_plan_match(policy)
    print("eval B: closed loop", flush=True)
    cl = {}
    for L in (0, 4, 8):
        for h in range(2, 33):
            cl[f"L{L}_h{h}"] = run_closed_loop(policy, h, L)
    print("eval C: scaling counterfactual", flush=True)
    cf = {}
    for mode in ("h/32", "1", "h/8"):
        for h in (2, 4, 6, 8, 16, 24, 32):
            cf[f"{mode}_h{h}"] = run_closed_loop(policy, h, 4, scale_mode=mode, steps=1200)
    with open(os.path.join(outdir, "synthetic_results.json"), "w") as f:
        json.dump({"plan_match": errs, "snap_to_nearest_menu": snap,
                   "closed_loop": cl, "scaling_counterfactual": cf}, f, indent=1)

    # ------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    hs = list(range(2, 33))
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))
    ax = axes[0]
    ax.plot(hs, [errs[h] for h in hs], "o-", ms=4, color="#2563eb", label="|模型块 − 该视野专家块|")
    ax.plot(hs, [snap[h] for h in hs], "s--", ms=3, color="#dc2626", alpha=0.7, label="|模型块 − 最近菜单专家块|")
    for m in MENU:
        ax.axvline(m, color="#9ca3af", lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("查询视野 h")
    ax.set_ylabel("平均动作误差")
    ax.set_title("(a) off-menu 计划匹配：插值 vs 吸附", fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[1]
    for L, col in ((0, "#16a34a"), (4, "#2563eb"), (8, "#dc2626")):
        ys = [cl[f"L{L}_h{h}"]["rmse"] for h in hs]
        ax.plot(hs, ys, "o-", ms=3.5, color=col, label=f"L={L}")
        ss = [cl[f"L{L}_h{h}"]["stall_rate"] for h in hs]
        ax2 = ax if L == 0 else None
    ax.set_yscale("log")
    ax.set_xlabel("执行视野 $h_{exec}$")
    ax.set_ylabel("跟踪 RMSE")
    ax.set_title("(b) 闭环误差随执行视野（学习到的策略）", fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[2]
    modes = (("h/32", "#2563eb", "训练的 h/32 缩放"), ("1", "#dc2626", "推理期改为 1"), ("h/8", "#f97316", "推理期改为 h/8"))
    for mode, col, lab in modes:
        ys = [cf[f"{mode}_h{h}"]["rmse"] for h in (2, 4, 6, 8, 16, 24, 32)]
        ax.plot((2, 4, 6, 8, 16, 24, 32), ys, "o-", ms=4, color=col, label=lab)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks((2, 4, 8, 16, 32))
    ax.set_xticklabels(("2", "4", "8", "16", "32"))
    ax.set_xlabel("执行视野 h")
    ax.set_ylabel("跟踪 RMSE")
    ax.set_title("(c) 推理期位移缩放反事实（L=4）", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(assets, "anyh-offmenu-trained.png"), dpi=160)
    plt.close(fig)
    print("done ->", os.path.join(assets, "anyh-offmenu-trained.png"), flush=True)


if __name__ == "__main__":
    main()
