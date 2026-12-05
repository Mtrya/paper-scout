"""Resume Q1 arms C/D/E/F with a small memory footprint.

The full probe (probe_moments.py) carries a ~2.8GB working set that thrashes
under system memory pressure; arms A/B are already secured in
probe_results.json (incremental dump). This script re-runs only C/D/E/F with
reduced MC sample counts and chunk sizes so the whole process stays <500MB.
Random draws differ from the full run (different sample counts/seeds), but all
quantities are seed-independent statistics.
"""

import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from probe_moments import (N_BLOCKS, N_TOKENS, DIM, HEADS, MLP_MULT, SEED, OUT,
                           diag, TinyBlock, block_forward, attention_unit_forward,
                           make_state, stack_analytic, mc_variance, spearman,
                           ratio_stats, score_spatial)

torch.set_num_threads(2)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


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
    b0 = blocks[0]

    def pre_ln(z):
        return F.layer_norm(z, (DIM,), b0.ln1.weight.to(z.dtype), b0.ln1.bias.to(z.dtype), b0.ln1.eps)

    # ---------------- Arm C: per-operator MC fidelity ----------------
    log("arm C: per-operator MC fidelity (S=5000)")
    armC = {}
    ln_out = diag.layer_norm_paired(b0.ln1, make_state(h0_32[None], u0_32[None]))
    mc_ln, sh = mc_variance(lambda z: F.layer_norm(z, (DIM,), b0.ln1.weight.float(), b0.ln1.bias.float(), b0.ln1.eps),
                            h0_32, u0_32, 5000, SEED + 2, chunk=400)
    armC["layer_norm"] = {**ratio_stats(ln_out.cond_var.double()[0], mc_ln.double()), "split_half_max_rel_diff": sh}
    g_in = 8
    mc_g, sh = mc_variance(F.gelu, h0_32[:g_in], u0_32[:g_in], 5000, SEED + 3, chunk=400)
    g_out = diag.gelu_paired(make_state(h0_32[None, :g_in], u0_32[None, :g_in]), "none").cond_var.double()[0]
    armC["gelu"] = {**ratio_stats(g_out, mc_g.double()), "split_half_max_rel_diff": sh}
    a_attn = attention_unit_analytic_var(b0, h0_32, u0_32)
    mc_at, sh = mc_variance(lambda z: attention_unit_forward(b0, pre_ln(z)), h0_32, u0_32, 5000, SEED + 4, chunk=400)
    armC["attention_unit"] = {**ratio_stats(a_attn, mc_at.double()), "split_half_max_rel_diff": sh}
    pair = {"layer_norm": (ln_out.cond_var.double()[0], mc_ln.double()),
            "gelu": (g_out, mc_g.double()),
            "attention_unit": (a_attn, mc_at.double())}
    for k, v in armC.items():
        v["score_spearman_vs_mc"] = spearman(score_spatial(pair[k][0]), score_spatial(pair[k][1]))
        log(f"  {k:16s} median_ratio={v['median_ratio']:.4f} rel_mae={v['rel_mae']:.4f} "
            f"under={v['frac_underestimate']:.3f} spearman={v['score_spearman_vs_mc']:.4f}")
    results["armC_per_operator_mc"] = armC
    dump(results)

    # ---------------- Arm D: stack MC fidelity ----------------
    S_STACK = 8000
    log(f"arm D: stack MC fidelity, {N_BLOCKS} blocks, {S_STACK} samples")
    st_final, trace = stack_analytic(blocks, make_state(h0_32[None], u0_32[None]))
    g = torch.Generator().manual_seed(SEED + 5)
    sqrtu = u0_32.sqrt()
    mean = [torch.zeros(N_TOKENS, DIM, dtype=torch.float64) for _ in range(N_BLOCKS)]
    m2 = [torch.zeros(N_TOKENS, DIM, dtype=torch.float64) for _ in range(N_BLOCKS)]
    done = 0
    chunk = 400
    while done < S_STACK:
        s = min(chunk, S_STACK - done)
        eps = torch.randn((s, N_TOKENS, DIM), generator=g, dtype=torch.float32)
        xs = h0_32[None] + sqrtu[None] * eps
        for bi, blk in enumerate(blocks):
            xs = block_forward(blk, xs)
            mean[bi].add_(xs.double().sum(0))
            m2[bi].add_(xs.double().square().sum(0))
        done += s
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
    # split-half check at depths 1/3/6 with an independent half-size cohort
    for bi_target in (0, 2, 5):
        g2 = torch.Generator().manual_seed(SEED + 6)
        acc_m = torch.zeros(N_TOKENS, DIM, dtype=torch.float64)
        acc_m2 = torch.zeros(N_TOKENS, DIM, dtype=torch.float64)
        n_half = S_STACK // 2
        done = 0
        while done < n_half:
            s = min(chunk, n_half - done)
            eps = torch.randn((s, N_TOKENS, DIM), generator=g2, dtype=torch.float32)
            xs = h0_32[None] + sqrtu[None] * eps
            for bi, blk in enumerate(blocks):
                xs = block_forward(blk, xs)
                if bi == bi_target:
                    acc_m.add_(xs.double().sum((0, 1)))
                    acc_m2.add_(xs.double().square().sum((0, 1)))
            done += s
        v_half = acc_m2 / n_half - (acc_m / n_half).square()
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

    # ---------------- Arm E: magnitude sweep ----------------
    log("arm E: magnitude sweep (block 1, S=3000)")
    armE = []
    for s in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        us = u_of(s).float()
        a = block_analytic(b0, make_state(h0_32[None], us[None])).cond_var.double()[0]
        mc, sh = mc_variance(lambda z: block_forward(b0, z), h0_32, us, 3000, SEED + 100 + int(s * 100), chunk=400)
        rs = ratio_stats(a, mc.double())
        sp = spearman(score_spatial(a), score_spatial(mc.double()))
        armE.append({"s": s, **rs, "score_spearman": sp, "split_half": sh})
        log(f"  s={s:<5} median_ratio={rs['median_ratio']:.4f} rel_mae={rs['rel_mae']:.4f} spearman={sp:.4f}")
    results["armE_magnitude_sweep"] = armE
    dump(results)

    # ---------------- Arm F: K-candidate noise ----------------
    log("arm F: K-candidate variance noise & top-rho mask stability")
    true_u = emp_vars[1].float()
    true_score = score_spatial(true_u)
    true_mask = set(np.argsort(true_score)[-int(math.ceil(0.4 * N_TOKENS)):].tolist())
    rho = 0.4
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
            m = set(np.argsort(sc)[-int(math.ceil(rho * N_TOKENS)):].tolist())
            masks.append(m)
            jac_true.append(len(m & true_mask) / len(m | true_mask))
        for i in range(40):
            for j in range(i + 1, 40):
                jac_pair.append(len(masks[i] & masks[j]) / len(masks[i] | masks[j]))
        theory = math.sqrt(2.0 / (K - 1))
        armF.append({
            "K": K,
            "median_rel_err_variance": float(np.median(rel_errs)),
            "theory_rel_std_variance": theory,
            "mean_pairwise_mask_jaccard": float(np.mean(jac_pair)),
            "mean_mask_jaccard_vs_true": float(np.mean(jac_true)),
            "median_score_spearman_vs_true": float(np.median(sps)),
        })
        log(f"  K={K:<4} var_rel_err={np.median(rel_errs):.3f} (theory {theory:.3f}) "
            f"mask_jaccard_pair={np.mean(jac_pair):.3f} vs_true={np.mean(jac_true):.3f} spearman={np.median(sps):.4f}")
    results["armF_k_noise"] = armF
    results["runtime_seconds_resume"] = time.time() - T0
    dump(results)
    log(f"done -> {OUT / 'probe_results.json'}")


def attention_unit_analytic_var(blk, h0_32, u0_32):
    from probe_moments import split_heads, merge_heads
    st = make_state(h0_32[None], u0_32[None])
    q = diag.linear_paired(blk.wq, st)
    k = diag.linear_paired(blk.wk, st)
    v = diag.linear_paired(blk.wv, st)
    qh, kh, vh = split_heads(q, blk.heads), split_heads(k, blk.heads), split_heads(v, blk.heads)
    vals = (qh.cond_mean, kh.cond_mean, vh.cond_mean,
            qh.cond_var, kh.cond_var, vh.cond_var,
            qh.uncond_mean, kh.uncond_mean, vh.uncond_mean,
            qh.uncond_var, kh.uncond_var, vh.uncond_var,
            qh.cross_cov, kh.cross_cov, vh.cross_cov)
    mc, ovc, mu, ovu, ocov = diag.attention_moments_eager(vals, max_score_elements=2**63 - 1)
    out = diag.PairedMomentState(mc, ovc, mu, ovu, ocov)
    out = merge_heads(out)
    out = diag.linear_paired(blk.wo, out)
    return out.cond_var.double()[0]


def dump(results):
    with open(OUT / "probe_results.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
