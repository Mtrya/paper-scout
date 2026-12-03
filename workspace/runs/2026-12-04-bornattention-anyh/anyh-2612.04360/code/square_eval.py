"""Square closed-loop eval with an inference-time flow-map scale patch (Q3 counterfactual).

Same rollout protocol as the repo's scripts/eval_robomimic.py (AsyncChunkQueue, hold last
gripper command), but the displacement scale in Eq.1 can be changed at inference time:
  h32 : z_h = z + (h/32) * u   (as trained)
  1   : z_h = z + u
  h8  : z_h = z + (h/8)  * u

    python square_eval.py --ckpt outputs/square_cpu/epoch_0040.pt --h 8 --latency 4 \
        --scale_mode 1 --n_episodes 20 --out eval_h8_scale1.json
"""
import argparse
import json
import os
import sys
from collections import deque

import numpy as np
import torch

sys.path.insert(0, "code/anyh")
from anyh.checkpoint import load_policy  # noqa: E402
from anyh.deploy import AsyncChunkQueue, LatencyDial  # noqa: E402
from scripts.eval_robomimic import make_env, to_frame, hold  # noqa: E402


def patch_scale(policy, mode):
    H = policy.H_max

    def flow_map(z, c, h):
        u = policy.flow_net(z, c, h)
        if mode == "h32":
            scale = (h.to(z.dtype) / H).unsqueeze(-1)
        elif mode == "1":
            scale = torch.ones_like(z[:, :1])
        elif mode == "h8":
            scale = (h.to(z.dtype) / 8.0).unsqueeze(-1)
        else:
            raise ValueError(mode)
        return z + scale * u

    policy.flow_map = flow_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--h", type=int, default=8)
    ap.add_argument("--latency", type=int, default=0)
    ap.add_argument("--scale_mode", choices=["h32", "1", "h8"], default="h32")
    ap.add_argument("--n_episodes", type=int, default=20)
    ap.add_argument("--max_steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    policy, cfg = load_policy(args.ckpt, args.device)
    patch_scale(policy, args.scale_mode)
    env = make_env(cfg)
    dial = LatencyDial(H_max=policy.H_max)
    n_obs = policy.n_obs_steps

    results = []
    for ep in range(args.n_episodes):
        np.random.seed(args.seed + ep)
        obs = env.reset()
        frame = to_frame(obs, cfg)
        history = deque([frame] * n_obs, maxlen=n_obs)
        executor = AsyncChunkQueue(args.latency, hold)
        success, stalls = False, 0
        for _ in range(args.max_steps):
            if executor.needs_request():
                batch = {k: torch.from_numpy(np.stack([f[k] for f in history]))[None].to(args.device)
                         for k in frame}
                chunk = policy.predict_action(batch, args.h)[0].cpu().numpy()
                executor.submit(chunk)
            obs, _, done, _ = env.step(executor.pop())
            frame = to_frame(obs, cfg)
            history.append(frame)
            if env.is_success()["task"]:
                success = True
                break
            if done:
                break
        results.append({"episode": ep, "success": int(success), "stalls": executor.stalls})
        print(f"ep {ep:2d} success {int(success)} stalls {executor.stalls}", flush=True)

    sr = float(np.mean([r["success"] for r in results]))
    print(f"SUMMARY h={args.h} L={args.latency} scale={args.scale_mode} "
          f"success={sr:.3f} stalls/ep={np.mean([r['stalls'] for r in results]):.2f}", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"h": args.h, "latency": args.latency, "scale_mode": args.scale_mode,
                       "success_rate": sr, "episodes": results}, f, indent=1)


if __name__ == "__main__":
    main()
