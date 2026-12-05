"""Minimal-memory finish for Q1 arms D/E/F.

The agent sandbox cgroup (kimi-bridge.service) has memory.high=3GB shared by
all agent processes; the earlier probe's ~2.8GB RSS tipped it over and got
throttled (wchan mem_cgroup_handle_over_high). This version keeps RSS ~<800MB:
threads=1, chunk=100, smaller MC cohorts, and per-chunk RSS self-reporting.
Arms A/B/C are already secured in probe_results.json.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from probe_moments import (N_BLOCKS, N_TOKENS, DIM, HEADS, MLP_MULT, SEED, OUT,
                           diag, TinyBlock, block_forward, make_state,
                           block_analytic, stack_analytic, mc_variance, spearman,
                           ratio_stats, score_spatial)

torch.set_num_threads(1)
T0 = time.time()
S_STACK = 3000
S_SWEEP = 1500
CHUNK = 100


def rss_mb():
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmRSS"):
                return int(ln.split()[1]) / 1024
    return -1.0


def log(*a):
    print(f"[{time.time() - T0:6.1f}s rss={rss_mb():.0f}MB]", *a, flush=True)


def dump(results):
    with open(OUT / "probe_results.json", "w") as f:
        json.dump(results, f, indent=2)


@torch.no_grad()
def main():
    results = json.loads((OUT / "probe_results.json").read_text())
    log("loaded arms:", [k for k in results if k.startswith("arm")])
    torch.manual_seed(SEED)
    blocks = [TinyBlock(DIM, HEADS, MLP_MULT) for _ in range(N_BLOCKS)]
    h0_64 = torch.randn(N_TOKENS, DIM, dtype=torch.float64)
    h0_64[7::8] *= 2.5
    sigma_c = h0_64.std(0, keepdim=True)
    tok_mult = torch.ones(N_TOKENS, 1, dtype=torch.float64)
    tok_mult[torch.randperm(N_TOKENS)[: N_TOKENS // 4]] = 3.0

    def u_of(s):
        return (s * sigma_c * tok_mult).square()

    h0_32 = h0_64.float()
    u0_32 = u_of(0.15).float()

    # ---------------- Arm D ----------------
    log(f"arm D: stack MC, {N_BLOCKS} blocks, {S_STACK} samples")
    st_final, trace = stack_analytic(blocks, make_state(h0_32[None], u0_32[None]))
    g = torch.Generator().manual_seed(SEED + 5)
    sqrtu = u0_32.sqrt()
    mean = [torch.zeros(N_TOKENS, DIM, dtype=torch.float64) for _ in range(N_BLOCKS)]
    m2 = [torch.zeros(N_TOKENS, DIM, dtype=torch.float64) for _ in range(N_BLOCKS)]
    done = 0
    while done < S_STACK:
        s = min(CHUNK, S_STACK - done)
        eps = torch.randn((s, N_TOKENS, DIM), generator=g, dtype=torch.float32)
        xs = h0_32[None] + sqrtu[None] * eps
        for bi, blk in enumerate(blocks):
            xs = block_forward(blk, xs)
            mean[bi].add_(xs.double().sum(0))
            m2[bi].add_(xs.double().square().sum(0))
        done += s
        if done % 1000 == 0:
            log(f"  arm D ... {done}/{S_STACK}")
    emp_vars = []
    armD = {"per_depth": [], "score_spearman": [], "split_half": {}}
    for bi in range(N_BLOCKS):
        mu = mean[bi] / S_STACK
        var = m2[bi] / S_STACK - mu.square()
        emp_vars.append(var)
        rs = ratio_stats(trace[bi], var)
        sp = spearman(score_spatial(trace[bi]), score_spatial(var))
        armD["per_depth"].append(rs)
        armD["score_spearman"].append(sp)
        log(f"  depth {bi+1}: median_ratio={rs['median_ratio']:.4f} rel_mae={rs['rel_mae']:.4f} "
            f"under={rs['frac_underestimate']:.3f} score_spearman={sp:.4f}")
    for bi_target in (0, 2, 5):
        g2 = torch.Generator().manual_seed(SEED + 6)
        am = torch.zeros(N_TOKENS, DIM, dtype=torch.float64)
        am2 = torch.zeros(N_TOKENS, DIM, dtype=torch.float64)
        n_half = S_STACK // 2
        done = 0
        while done < n_half:
            s = min(CHUNK, n_half - done)
            eps = torch.randn((s, N_TOKENS, DIM), generator=g2, dtype=torch.float32)
            xs = h0_32[None] + sqrtu[None] * eps
            for bi, blk in enumerate(blocks):
                xs = block_forward(blk, xs)
                if bi == bi_target:
                    am.add_(xs.double().sum(0))
                    am2.add_(xs.double().square().sum(0))
            done += s
        v_half = am2 / n_half - (am / n_half).square()
        rel = ((v_half - emp_vars[bi_target]).abs() / emp_vars[bi_target].clamp_min(1e-12)).median().item()
        armD["split_half"][f"depth{bi_target+1}"] = rel
        log(f"  split-half depth {bi_target+1}: median rel diff = {rel:.4f}")
    results["armD_stack_mc"] = armD
    results["armD_variance_trace"] = {
        "analytic_mean_per_depth": [float(t.mean()) for t in trace],
        "analytic_max_per_depth": [float(t.max()) for t in trace],
        "mc_mean_per_depth": [float(v.mean()) for v in emp_vars],
        "mc_max_per_depth": [float(v.max()) for v in emp_vars],
    }
    np.save(OUT / "armD_mc_variance.npy", np.stack([v.detach().numpy() for v in emp_vars]))
    np.save(OUT / "armD_analytic_variance.npy", np.stack([t.detach().numpy() for t in trace]))
    np.save(OUT / "armD_mc_mean.npy", np.stack([(m / S_STACK).detach().numpy() for m in mean]))
    dump(results)

    # ---------------- Arm E ----------------
    log("arm E: magnitude sweep (block 1)")
    armE = []
    for s in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        us = u_of(s).float()
        a = block_analytic(b0 := blocks[0], make_state(h0_32[None], us[None])).cond_var.double()[0]
        mc, sh = mc_variance(lambda z: block_forward(blocks[0], z), h0_32, us, S_SWEEP,
                             SEED + 100 + int(s * 100), chunk=CHUNK)
        rs = ratio_stats(a, mc.double())
        sp = spearman(score_spatial(a), score_spatial(mc.double()))
        armE.append({"s": s, **rs, "score_spearman": sp, "split_half": sh})
        log(f"  s={s:<5} median_ratio={rs['median_ratio']:.4f} rel_mae={rs['rel_mae']:.4f} spearman={sp:.4f}")
    results["armE_magnitude_sweep"] = armE
    dump(results)

    # ---------------- Arm F ----------------
    log("arm F: K-candidate variance noise & top-rho mask stability")
    true_u = emp_vars[1].float()
    true_score = score_spatial(true_u)
    true_mask = set(np.argsort(true_score)[-int(math.ceil(0.4 * N_TOKENS)):].tolist())
    armF = []
    g = torch.Generator().manual_seed(SEED + 7)
    for K in (2, 4, 8, 16, 64, 256):
        rel_errs, jac_pair, jac_true, sps, masks = [], [], [], [], []
        for r in range(200):
            cand = true_u[None].sqrt() * torch.randn((K, N_TOKENS, DIM), generator=g) + h0_32[None]
            u_hat = cand.var(0, unbiased=True).double()
            rel_errs.append(((u_hat - true_u.double()).abs() / true_u.double()).median().item())
            sc = score_spatial(u_hat.float())
            sps.append(spearman(sc, true_score))
            m = set(np.argsort(sc)[-int(math.ceil(0.4 * N_TOKENS)):].tolist())
            masks.append(m)
            jac_true.append(len(m & true_mask) / len(m | true_mask))
        for i in range(40):
            for j in range(i + 1, 40):
                jac_pair.append(len(masks[i] & masks[j]) / len(masks[i] | masks[j]))
        theory = math.sqrt(2.0 / (K - 1))
        armF.append({"K": K,
                     "median_rel_err_variance": float(np.median(rel_errs)),
                     "theory_rel_std_variance": theory,
                     "mean_pairwise_mask_jaccard": float(np.mean(jac_pair)),
                     "mean_mask_jaccard_vs_true": float(np.mean(jac_true)),
                     "median_score_spearman_vs_true": float(np.median(sps))})
        log(f"  K={K:<4} var_rel_err={np.median(rel_errs):.3f} (theory {theory:.3f}) "
            f"mask_jaccard_pair={np.mean(jac_pair):.3f} vs_true={np.mean(jac_true):.3f} "
            f"spearman={np.median(sps):.4f}")
    results["armF_k_noise"] = armF
    results["note_memory"] = ("agent sandbox cgroup kimi-bridge.service has memory.high=3GB / "
                              "memory.max=4GB shared by all agent processes; probes must keep "
                              "RSS well under it or get throttled (mem_cgroup_handle_over_high).")
    dump(results)
    log(f"done -> {OUT / 'probe_results.json'}")


if __name__ == "__main__":
    main()
