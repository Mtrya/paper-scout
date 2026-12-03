"""Inference-time scaling counterfactual at the action level (no env, no success metric).

For the trained policy, query the chunk at every integer h under three displacement
scales -- as-trained h/32, and the off-manifold patches 1 and h/8 -- and report how far
the decoded actions move relative to the action scale. If the h/32 geometry were a pure
runtime dial, patching it would barely change the decoded chunk; if it is compiled into
the learned representation (decoder expects the h-scaled latent), deviations grow with
the mismatch. Sanity: scale 1 must coincide with h/32 exactly at h = 32.

Run:  python3 scale_sensitivity.py <ckpt> <out_json> [outdir]
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "code/anyh")
from anyh.checkpoint import load_policy  # noqa: E402


def chunks(policy, nobs, h, mode):
    with torch.no_grad():
        z, c = policy.encode(nobs)
        h_t = torch.full((z.shape[0],), float(h))
        u = policy.flow_net(z, c, h_t)
        if mode == "h32":
            z_h = z + (h_t / policy.H_max).unsqueeze(-1) * u
        elif mode == "1":
            z_h = z + u
        elif mode == "h8":
            z_h = z + (h_t / 8.0).unsqueeze(-1) * u
        act = policy.normalizer["action"].unnormalize(policy.decoder(z_h, h_t))
    return act[0, :h].numpy()


def main():
    ckpt_path, out_json = sys.argv[1], sys.argv[2]
    policy, _ = load_policy(ckpt_path, device="cpu")
    rng = np.random.default_rng(0)
    sd = policy.history_encoder.conv[0].in_channels
    obs = {"state": torch.randn(1, 8, sd)}
    for cam in getattr(policy, "cameras", []):
        obs[cam] = torch.rand(1, 8, 3, 84, 84)
    with torch.no_grad():
        nobs = policy.normalizer.normalize(obs)

    rows = []
    for h in range(2, 33):
        a_ref = chunks(policy, nobs, h, "h32")
        scale = float(np.abs(a_ref).mean() + 1e-9)
        row = {"h": h, "action_scale": scale}
        for mode in ("1", "h8"):
            a = chunks(policy, nobs, h, mode)
            row[f"dev_{mode}"] = float(np.abs(a - a_ref).mean())
            row[f"dev_{mode}_relative"] = float(np.abs(a - a_ref).mean() / scale)
        rows.append(row)
    out = {"ckpt": ckpt_path, "rows": rows}
    with open(out_json, "w") as f:
        json.dump(out, f, indent=1)
    print(f"{'h':>4} {'scale':>8} {'dev_1':>8} {'rel_1':>7} {'dev_h8':>8} {'rel_h8':>7}")
    for r in rows:
        print(f"{r['h']:>4} {r['action_scale']:>8.4f} {r['dev_1']:>8.4f} {r['dev_1_relative']:>7.3f} "
              f"{r['dev_h8']:>8.4f} {r['dev_h8_relative']:>7.3f}")


if __name__ == "__main__":
    main()
