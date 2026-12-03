"""Q1a probe: what does the h-dial do between menu points, before any training?

Bypasses predict_action's int cast and queries flow_map/decoder with float h (the
sinusoidal embedding is continuous in h/32 by construction). On a RANDOMLY initialized
policy this isolates the architecture's inductive bias:
  - z_h trajectory across h = 2..32 (PCA path): smooth dial or 5 discrete clusters?
  - shared-prefix action distance D(h, h') (paper Fig. 4a protocol): is near-nesting
    architectural or learned?
  - float-h interpolation: is a(2.5) between a(2) and a(3)?

Run:  python3 probe_offmenu.py <out_json> <out_png> [checkpoint_path]
Without a checkpoint a random tiny policy is probed (architecture baseline).
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "code/anyh")
from anyh.model import AnyHPolicy  # noqa: E402

MENU = [2, 4, 8, 16, 32]


def build_policy(ckpt_path=None):
    torch.manual_seed(0)
    if ckpt_path:
        from anyh.checkpoint import load_policy
        policy, _ = load_policy(ckpt_path, device="cpu")
        return policy.eval()
    p = AnyHPolicy(cameras=[], state_dim=7, action_dim=7, n_obs_steps=8, H_max=32,
                   pretrained_vision=False, latent_dim=64, ae_hidden_dim=64, flow_hidden_dim=64)
    return p.eval()


def query(policy, nobs, h_float):
    """Direct internal query with float h; returns (z_h (512,), actions (32, 7))."""
    with torch.no_grad():
        z, c = policy.encode(nobs)
        h_t = torch.full((z.shape[0],), float(h_float), dtype=z.dtype)
        z_h = policy.flow_map(z, c, h_t)
        act = policy.decoder(z_h, h_t)
    return z_h[0].numpy(), act[0].numpy()


def probe(policy, out_json, out_png, title):
    rng = np.random.default_rng(0)
    sd = policy.history_encoder.conv[0].in_channels
    obs = {"state": torch.randn(1, 8, sd)}  # one random observation history
    for cam in getattr(policy, "cameras", []):
        obs[cam] = torch.rand(1, 8, 3, 84, 84)
    with torch.no_grad():
        nobs = policy.normalizer.normalize(obs) if len(policy.normalizer.fields) else obs
    hs = np.arange(2, 33, 1.0)
    z_hs, acts = {}, {}
    with torch.no_grad():
        z0, _ = policy.encode(nobs)
    z0 = z0[0].numpy()
    for h in hs:
        z_h, a = query(policy, nobs, h)
        z_hs[h], acts[int(h)] = z_h, a

    # ---- latent path: PCA of {z_h}
    Z = np.stack([z_hs[h] for h in hs])
    Zc = Z - Z.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    evr = (S**2 / (S**2).sum())[:4]
    P = Zc @ Vt[:2].T
    # curvature: mean squared second difference along the h-ordered path (per PC, normalized)
    d2 = P[2:] - 2 * P[1:-1] + P[:-2]
    step = np.linalg.norm(P[1:] - P[:-1], axis=1).mean()
    curv = np.linalg.norm(d2, axis=1).mean() / max(step, 1e-9)
    # displacement scale relative to the source latent
    disp = np.linalg.norm(Z - z0[None, :], axis=1)
    z_norm = np.linalg.norm(z0)

    # ---- shared-prefix action distance D(h, h') (Fig. 4a protocol)
    ints = list(range(2, 33))
    D = np.zeros((len(ints), len(ints)))
    for i, hi in enumerate(ints):
        for j, hj in enumerate(ints):
            k = min(hi, hj)
            D[i, j] = np.abs(acts[hi][:k] - acts[hj][:k]).mean()
    # distance vs |log2 ratio|, excluding the diagonal
    ratios, dists = [], []
    for i in range(len(ints)):
        for j in range(len(ints)):
            if i != j:
                ratios.append(abs(np.log2(ints[j] / ints[i])))
                dists.append(D[i, j])
    # action scale: mean |a| over all executed prefixes (random-init outputs are small,
    # so absolute distances are only meaningful relative to the action scale)
    a_scale = float(np.mean([np.abs(acts[h][:h]).mean() for h in ints]))

    # ---- float-h interpolation check around h=2..4
    fine = np.arange(2, 4.01, 0.25)
    a_fine = np.stack([query(policy, nobs, h)[1][:2] for h in fine])  # first 2 actions
    gaps = np.linalg.norm(np.diff(a_fine, axis=0), axis=(1, 2))
    mid_dev = np.linalg.norm(a_fine[2] - 0.5 * (a_fine[1] + a_fine[3]))  # a(2.5) vs mean

    res = {
        "title": title,
        "pca_evr_top4": [float(x) for x in evr],
        "path_curvature_d2_per_step": float(curv),
        "mean_step_length": float(step),
        "latent_displacement_mean_over_h": float(disp.mean()),
        "latent_displacement_h32_over_znorm": float(disp[-1] / max(z_norm, 1e-9)),
        "prefix_dist_mean": float(np.mean(dists)),
        "prefix_dist_max": float(np.max(dists)),
        "action_scale_mean_abs": a_scale,
        "prefix_dist_relative": float(np.mean(dists) / max(a_scale, 1e-9)),
        "prefix_dist_same_h_max": float(np.max([D[i, j] for i in range(len(ints)) for j in range(len(ints)) if abs(ints[i] - ints[j]) == 1])),
        "float_h_step_gaps_2_to_4": [float(g) for g in gaps],
        "float_h_midpoint_deviation": float(mid_dev),
    }
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    ax = axes[0]
    sc = ax.scatter(P[:, 0], P[:, 1], c=hs, cmap="viridis", s=28)
    ax.plot(P[:, 0], P[:, 1], "-", color="#9ca3af", lw=0.8)
    for m in MENU:
        i = int(m) - 2
        ax.annotate(f"h={m}", (P[i, 0], P[i, 1]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"潜向量路径 {{z_h}}\nTop-2 解释方差 {evr[0]:.3f}/{evr[1]:.3f}", fontsize=9)
    plt.colorbar(sc, ax=ax, label="h")

    ax = axes[1]
    im = ax.imshow(D, origin="lower", cmap="magma", vmin=0)
    ax.set_xticks([0, 6, 14, 29])
    ax.set_xticklabels(["2", "8", "16", "32"])
    ax.set_yticks([0, 6, 14, 29])
    ax.set_yticklabels(["2", "8", "16", "32"])
    ax.set_xlabel("h'")
    ax.set_ylabel("h")
    ax.set_title(f"共享前缀动作距离 D(h,h')\n均值 {res['prefix_dist_mean']:.4f}", fontsize=9)
    plt.colorbar(im, ax=ax)

    ax = axes[2]
    ax.plot(ratios, dists, ".", ms=3, alpha=0.5)
    ax.set_xlabel("|log2(h'/h)|")
    ax.set_ylabel("共享前缀距离 D(h,h')")
    ax.set_title("距离 vs 视野比（Fig.4a 协议）", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    out_json, out_png = sys.argv[1], sys.argv[2]
    ckpt = sys.argv[3] if len(sys.argv) > 3 else None
    policy = build_policy(ckpt)
    title = ("AnyH 随机权重（架构基线）" if ckpt is None else f"AnyH 训练权重: {os.path.basename(ckpt)}")
    probe(policy, out_json, out_png, title)
