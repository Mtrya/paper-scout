"""Q1 probe: fidelity of ProbFormer's analytic uncertainty propagation.

Measures how faithfully the official first-order diagonal delta-method operators
(imported verbatim from ProbFormer_public/src/probformer/moments/diagonal.py)
track the true token-response variance of a small pre-LN transformer.

Arms
  A. implementation check   official primitive ops (linear / LayerNorm / GELU)
                            vs diag(J Sigma J^T) with autograd-exact J  (float64)
  B. closure bias           official composed attention-unit / full block
                            vs exact first-order diag(J Sigma J^T)
                            -> isolates diagonal-closure + independent-residual error
  C. MC fidelity (primary)  official propagation through an L-block stack
                            vs empirical Monte-Carlo variance of the true network
                            under the same input perturbation, per depth
                            -> total method error (closure + Taylor truncation)
  D. magnitude sweep        input perturbation scale s (relative to activation std)
                            -> where the first-order delta method breaks down
  E. K=4 initialization     sample-variance noise of K candidates (Eq. 10) and
                            top-rho mask stability vs K

Discipline (2026-12-05 calibration lesson): arm A runs first and must pass at
float32 precision before any MC arm is trusted; MC ground truth is validated by
split-half stability; all seeds fixed; raw outputs dumped as JSON.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SEED = 20261206
N_TOKENS = 64
DIM = 128
HEADS = 2
MLP_MULT = 4
N_BLOCKS = 6
S_BASE = 0.15           # input perturbation std relative to per-channel activation std
MC_S_PER_OP = 20_000
MC_S_STACK = 20_000
MC_S_SWEEP = 10_000

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "ProbFormer_public"
OUT = HERE / "probe_outputs"
OUT.mkdir(parents=True, exist_ok=True)


def dump_results(results):
    with open(OUT / "probe_results.json", "w") as f:
        json.dump(results, f, indent=2)


def load_diagonal_module(repo: Path):
    """Load moments/diagonal.py directly, bypassing the diffusers-coupled package init."""
    p = repo / "src" / "probformer" / "moments" / "diagonal.py"
    spec = importlib.util.spec_from_file_location("pf_diagonal", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


diag = load_diagonal_module(REPO)
torch.set_num_threads(torch.get_num_threads())


# --------------------------------------------------------------------------
# tiny pre-LN transformer block built from real nn modules
# --------------------------------------------------------------------------
class TinyBlock:
    def __init__(self, dim: int, heads: int, mlp_mult: int = 4):
        self.dim, self.heads = dim, heads
        self.ln1 = torch.nn.LayerNorm(dim)
        self.wq = torch.nn.Linear(dim, dim, bias=False)
        self.wk = torch.nn.Linear(dim, dim, bias=False)
        self.wv = torch.nn.Linear(dim, dim, bias=False)
        self.wo = torch.nn.Linear(dim, dim, bias=False)
        self.ln2 = torch.nn.LayerNorm(dim)
        self.f1 = torch.nn.Linear(dim, mlp_mult * dim)
        self.f2 = torch.nn.Linear(mlp_mult * dim, dim)


def block_forward(blk: TinyBlock, x: torch.Tensor) -> torch.Tensor:
    """Deterministic pre-LN block forward. x: (..., N, D). Matches the official
    mean path (LN -> qkv linear -> softmax attention -> out linear -> residual ->
    LN -> linear -> gelu -> linear -> residual)."""
    d = x.shape[-1]
    n = F.layer_norm(x, (d,), blk.ln1.weight.to(x.dtype), blk.ln1.bias.to(x.dtype), blk.ln1.eps)
    q = n @ blk.wq.weight.to(x.dtype).T
    k = n @ blk.wk.weight.to(x.dtype).T
    v = n @ blk.wv.weight.to(x.dtype).T
    dh = d // blk.heads
    qh = q.unflatten(-1, (blk.heads, dh)).transpose(-3, -2)   # (..., H, N, dh)
    kh = k.unflatten(-1, (blk.heads, dh)).transpose(-3, -2)
    vh = v.unflatten(-1, (blk.heads, dh)).transpose(-3, -2)
    a = torch.softmax(qh @ kh.transpose(-1, -2) / math.sqrt(dh), dim=-1)
    o = (a @ vh).transpose(-3, -2).flatten(-2, -1)
    y = x + o @ blk.wo.weight.to(x.dtype).T
    n2 = F.layer_norm(y, (d,), blk.ln2.weight.to(x.dtype), blk.ln2.bias.to(x.dtype), blk.ln2.eps)
    ff = F.gelu(n2 @ blk.f1.weight.to(x.dtype).T + blk.f1.bias.to(x.dtype))
    ff = ff @ blk.f2.weight.to(x.dtype).T + blk.f2.bias.to(x.dtype)
    return y + ff


def attention_unit_forward(blk: TinyBlock, x: torch.Tensor) -> torch.Tensor:
    """Deterministic attention sub-unit (LN is applied by the caller): qkv proj ->
    softmax attention -> out proj. x: (..., N, D)."""
    d = x.shape[-1]
    q = x @ blk.wq.weight.to(x.dtype).T
    k = x @ blk.wk.weight.to(x.dtype).T
    v = x @ blk.wv.weight.to(x.dtype).T
    dh = d // blk.heads
    qh = q.unflatten(-1, (blk.heads, dh)).transpose(-3, -2)
    kh = k.unflatten(-1, (blk.heads, dh)).transpose(-3, -2)
    vh = v.unflatten(-1, (blk.heads, dh)).transpose(-3, -2)
    a = torch.softmax(qh @ kh.transpose(-1, -2) / math.sqrt(dh), dim=-1)
    o = (a @ vh).transpose(-3, -2).flatten(-2, -1)
    return o @ blk.wo.weight.to(x.dtype).T


# --------------------------------------------------------------------------
# official analytic operators, composed exactly like sd3.py does
# --------------------------------------------------------------------------
def make_state(mean: torch.Tensor, var: torch.Tensor):
    """PairedMomentState with uncond==cond and cross_cov==var (identical branches
    reduce the paired rules to the paper's single-branch formulas)."""
    return diag.PairedMomentState(mean, var, mean.clone(), var.clone(), var.clone())


def split_heads(st, heads: int):
    def f(t):
        return t.unflatten(-1, (heads, -1)).transpose(1, 2)
    return diag.PairedMomentState(f(st.cond_mean), f(st.cond_var), f(st.uncond_mean), f(st.uncond_var), f(st.cross_cov))


def merge_heads(st):
    def f(t):
        return t.transpose(1, 2).flatten(2, 3)
    return diag.PairedMomentState(f(st.cond_mean), f(st.cond_var), f(st.uncond_mean), f(st.uncond_var), f(st.cross_cov))


def attention_unit_analytic(blk: TinyBlock, st):
    """Official operators: q/k/v linear_paired -> attention_moments_eager -> out linear."""
    q = diag.linear_paired(blk.wq, st)
    k = diag.linear_paired(blk.wk, st)
    v = diag.linear_paired(blk.wv, st)
    qh, kh, vh = split_heads(q, blk.heads), split_heads(k, blk.heads), split_heads(v, blk.heads)
    vals = (
        qh.cond_mean, kh.cond_mean, vh.cond_mean,
        qh.cond_var, kh.cond_var, vh.cond_var,
        qh.uncond_mean, kh.uncond_mean, vh.uncond_mean,
        qh.uncond_var, kh.uncond_var, vh.uncond_var,
        qh.cross_cov, kh.cross_cov, vh.cross_cov,
    )
    mc, ovc, mu, ovu, ocov = diag.attention_moments_eager(vals, max_score_elements=2**63 - 1)
    out = diag.PairedMomentState(mc, ovc, mu, ovu, ocov)
    return diag.linear_paired(blk.wo, merge_heads(out))


def ff_analytic(blk: TinyBlock, st):
    """Official feed_forward_paired structure: linear -> gelu_paired -> linear."""
    st = diag.linear_paired(blk.f1, st)
    st = diag.gelu_paired(st, "none")
    return diag.linear_paired(blk.f2, st)


def block_analytic(blk: TinyBlock, st):
    n = diag.layer_norm_paired(blk.ln1, st)
    attn = attention_unit_analytic(blk, n)
    h = diag.residual_paired(st, attn)
    n2 = diag.layer_norm_paired(blk.ln2, h)
    ff = ff_analytic(blk, n2)
    return diag.residual_paired(h, ff)


def stack_analytic(blocks, st, stop=None):
    trace = []
    for i, blk in enumerate(blocks):
        st = block_analytic(blk, st)
        trace.append(st.cond_var.detach().double()[0])
        if stop is not None and i + 1 >= stop:
            break
    return st, trace


# --------------------------------------------------------------------------
# references
# --------------------------------------------------------------------------
def exact_first_order_var(fn, x64: torch.Tensor, u64: torch.Tensor, batch: int = 1024, h: float = 1e-4):
    """diag(J Sigma J^T) with Sigma diagonal; J via batched central finite
    differences in float64 (vectorized over all input directions).
    fn maps (N,D)->(N,D) and must also accept (S,N,D) batches."""
    n, d = x64.shape
    nd = n * d
    x0 = x64.reshape(-1).double()
    sigma2 = u64.reshape(-1).double()
    u_out = torch.zeros(nd, dtype=torch.float64)
    for s in range(0, nd, batch):
        m = min(batch, nd - s)
        e = torch.zeros((m, nd), dtype=torch.float64)
        e[torch.arange(m), torch.arange(s, s + m)] = h
        fp = fn((x0[None] + e).reshape(-1, n, d)).reshape(-1, nd).double()
        fm = fn((x0[None] - e).reshape(-1, n, d)).reshape(-1, nd).double()
        jcol = (fp - fm) / (2 * h)                     # each row = one column of J
        u_out += (jcol.square() * sigma2[s:s + m][:, None]).sum(0)
    return u_out.reshape(x64.shape)


def mc_variance(fn, x32: torch.Tensor, u32: torch.Tensor, n_samples: int, seed: int, chunk: int = 2000):
    """Empirical variance of fn(x + sqrt(u)*eps) over n_samples Gaussian draws.
    fn maps (S, N, D) -> (S, N, D). Returns (var, split_half_max_rel_diff)."""
    g = torch.Generator().manual_seed(seed)
    shape = x32.shape
    n = x32.numel()
    mean = torch.zeros(n, dtype=torch.float64)
    m2 = torch.zeros(n, dtype=torch.float64)
    halves = []
    sqrtu = u32.sqrt().reshape(-1)
    x0 = x32.reshape(1, -1).float()
    done = 0
    while done < n_samples:
        s = min(chunk, n_samples - done)
        eps = torch.randn((s, n), generator=g, dtype=torch.float32)
        xs = (x0 + sqrtu[None] * eps).reshape(s, *shape)
        ys = fn(xs).double().reshape(s, -1)
        c1 = ys[: s // 2].mean(0)
        c2 = ys[s // 2 :].mean(0)
        v1 = ys[: s // 2].var(0, unbiased=True)
        v2 = ys[s // 2 :].var(0, unbiased=True)
        halves.append((v1, v2))
        mean.add_(ys.sum(0))
        m2.add_(ys.square().sum(0))
        done += s
    mean /= n_samples
    var = (m2 / n_samples - mean.square()).reshape(shape)
    v1, v2 = halves[0]
    rel = ((v1 - v2).abs() / v2.clamp_min(1e-12)).max().item()
    return var, rel


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def ratio_stats(analytic: torch.Tensor, ref: torch.Tensor) -> dict:
    a = analytic.detach().double().flatten()
    r = ref.detach().double().flatten()
    keep = r > 1e-12
    ratio = (a[keep] / r[keep])
    return {
        "median_ratio": float(ratio.median()),
        "p10_ratio": float(ratio.quantile(0.1)),
        "p90_ratio": float(ratio.quantile(0.9)),
        "mean_log_ratio": float(ratio.log().mean()),
        "frac_underestimate": float((ratio < 1).float().mean()),
        "rel_mae": float(((a[keep] - r[keep]).abs() / r[keep]).mean()),
        "max_abs_diff": float((a - r).abs().max()),
    }


def score_spatial(u: torch.Tensor) -> np.ndarray:
    """Eq. 11 without patch pooling: mean over channels of sqrt(variance)."""
    return u.detach().double().sqrt().mean(-1).cpu().numpy()


# --------------------------------------------------------------------------
# setup
# --------------------------------------------------------------------------
@torch.no_grad()
def main():
    t_start = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    meta = {
        "seed": SEED,
        "n_tokens": N_TOKENS,
        "dim": DIM,
        "heads": HEADS,
        "n_blocks": N_BLOCKS,
        "s_base": S_BASE,
        "mc_samples_per_op": MC_S_PER_OP,
        "mc_samples_stack": MC_S_STACK,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    try:
        cpu = [l.split(":")[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in l]
        meta["cpu"] = cpu[0] if cpu else "unknown"
    except OSError:
        meta["cpu"] = "unknown"
    meta["threads"] = torch.get_num_threads()
    print(f"[setup] torch {torch.__version__} | {meta.get('cpu','?')} | {torch.get_num_threads()} threads", flush=True)

    blocks = [TinyBlock(DIM, HEADS, MLP_MULT) for _ in range(N_BLOCKS)]
    # module weights stay float32: the official operators cast means to .float()
    # internally (production runs bf16 weights with float32 moments).

    # deterministic input with token-norm structure
    h0_64 = torch.randn(N_TOKENS, DIM, dtype=torch.float64)
    h0_64[7::8] *= 2.5
    sigma_c = h0_64.std(0, keepdim=True)                      # per-channel std across tokens
    tok_mult = torch.ones(N_TOKENS, 1, dtype=torch.float64)
    tok_mult[torch.randperm(N_TOKENS)[: N_TOKENS // 4]] = 3.0  # 25% high-uncertainty tokens

    def u_of(s):
        return (s * sigma_c * tok_mult).square()             # (N,D) float64

    u0_64 = u_of(S_BASE)
    h0_32, u0_32 = h0_64.float(), u0_64.float()
    st0 = make_state(h0_32[None], u0_32[None])

    results = {"meta": meta}

    # ------------------------------------------------------------------
    # Arm A: implementation check on primitives (official == diag(J S J^T))
    # ------------------------------------------------------------------
    print("[arm A] implementation check: official primitives vs autograd diag(J S J^T)", flush=True)
    armA = {}
    x1 = h0_64[:1]                                            # single token for elementwise ops
    u1 = u0_64[:1]

    lin = torch.nn.Linear(DIM, DIM)
    a_lin = diag.linear_paired(lin, make_state(x1.float()[None], u1.float()[None])).cond_var.double()[0, 0]
    e_lin = exact_first_order_var(lambda z: z @ lin.weight.to(z.dtype).T + lin.bias.to(z.dtype), x1, u1)
    armA["linear"] = ratio_stats(a_lin, e_lin)

    ln = blocks[0].ln1
    a_ln = diag.layer_norm_paired(ln, make_state(x1.float()[None], u1.float()[None])).cond_var.double()[0, 0]
    e_ln = exact_first_order_var(lambda z: F.layer_norm(z, (DIM,), ln.weight.to(z.dtype), ln.bias.to(z.dtype), ln.eps), x1, u1)
    armA["layer_norm"] = ratio_stats(a_ln, e_ln)

    a_gelu = diag.gelu_paired(make_state(x1.float()[None], u1.float()[None]), "none").cond_var.double()[0, 0]
    e_gelu = exact_first_order_var(F.gelu, x1, u1)
    armA["gelu"] = ratio_stats(a_gelu, e_gelu)

    for k, v in armA.items():
        print(f"  {k:12s} median_ratio={v['median_ratio']:.8f} max_abs_diff={v['max_abs_diff']:.2e}", flush=True)
    results["armA_implementation"] = armA
    dump_results(results)

    # ------------------------------------------------------------------
    # Arm B: closure bias at block 1 (official composed vs exact first-order)
    # ------------------------------------------------------------------
    print("[arm B] closure bias: official composed vs exact first-order (block 1)", flush=True)
    armB = {}
    b0 = blocks[0]

    def pre_ln(z):
        return F.layer_norm(z, (DIM,), b0.ln1.weight.to(z.dtype), b0.ln1.bias.to(z.dtype), b0.ln1.eps)

    a_attn = attention_unit_analytic(b0, make_state(h0_32[None], u0_32[None])).cond_var.double()[0]
    e_attn = exact_first_order_var(lambda z: attention_unit_forward(b0, pre_ln(z)), h0_64, u0_64)
    armB["attention_unit"] = ratio_stats(a_attn, e_attn)
    sp_attn = spearman(score_spatial(a_attn), score_spatial(e_attn))
    armB["attention_unit"]["score_spearman_vs_exact"] = sp_attn

    a_blk = block_analytic(b0, make_state(h0_32[None], u0_32[None])).cond_var.double()[0]
    e_blk = exact_first_order_var(lambda z: block_forward(b0, z), h0_64, u0_64)
    armB["full_block"] = ratio_stats(a_blk, e_blk)
    sp_blk = spearman(score_spatial(a_blk), score_spatial(e_blk))
    armB["full_block"]["score_spearman_vs_exact"] = sp_blk

    # higher-order error at block 1: MC vs exact first-order
    mc_blk, sh = mc_variance(lambda z: block_forward(b0, z), h0_32, u0_32, MC_S_PER_OP, SEED + 1)
    armB["full_block_mc_vs_exact"] = ratio_stats(mc_blk.double(), e_blk)
    armB["full_block_mc_vs_exact"]["split_half_max_rel_diff"] = sh

    for k, v in armB.items():
        if "spearman" in v or "split_half" in v:
            print(f"  {k}: {v}", flush=True)
        else:
            print(f"  {k:24s} median_ratio={v['median_ratio']:.4f} rel_mae={v['rel_mae']:.4f} under={v['frac_underestimate']:.3f}", flush=True)
    results["armB_closure_bias_block1"] = armB
    dump_results(results)

    # ------------------------------------------------------------------
    # Arm C: per-operator MC fidelity with heterogeneous input (block-1 sub-ops)
    # ------------------------------------------------------------------
    print("[arm C] per-operator MC fidelity", flush=True)
    armC = {}
    n_state = make_state(h0_32[None], u0_32[None])
    ln_out = diag.layer_norm_paired(b0.ln1, n_state)
    mc_ln, sh = mc_variance(lambda z: F.layer_norm(z, (DIM,), b0.ln1.weight.float(), b0.ln1.bias.float(), b0.ln1.eps), h0_32, u0_32, MC_S_PER_OP, SEED + 2)
    armC["layer_norm"] = {**ratio_stats(ln_out.cond_var.double()[0], mc_ln.double()), "split_half_max_rel_diff": sh}

    mc_g, sh = mc_variance(F.gelu, h0_32[:8], u0_32[:8], MC_S_PER_OP, SEED + 3)
    g_out = diag.gelu_paired(make_state(h0_32[None, :8], u0_32[None, :8]), "none").cond_var.double()[0]
    armC["gelu"] = {**ratio_stats(g_out, mc_g.double()), "split_half_max_rel_diff": sh}

    mc_at, sh = mc_variance(lambda z: attention_unit_forward(b0, pre_ln(z)), h0_32, u0_32, MC_S_PER_OP, SEED + 4)
    armC["attention_unit"] = {**ratio_stats(a_attn, mc_at.double()), "split_half_max_rel_diff": sh}

    pair = {"layer_norm": (ln_out.cond_var.double()[0], mc_ln.double()),
            "gelu": (g_out, mc_g.double()),
            "attention_unit": (a_attn, mc_at.double())}
    for k, v in armC.items():
        sp = spearman(score_spatial(pair[k][0]), score_spatial(pair[k][1]))
        print(f"  {k:16s} median_ratio={v['median_ratio']:.4f} rel_mae={v['rel_mae']:.4f} under={v['frac_underestimate']:.3f} score_spearman={sp:.4f} split_half={v['split_half_max_rel_diff']:.2e}", flush=True)
        v["score_spearman_vs_mc"] = sp
    results["armC_per_operator_mc"] = armC
    dump_results(results)

    # ------------------------------------------------------------------
    # Arm D (primary): stack MC vs analytic per depth
    # ------------------------------------------------------------------
    print(f"[arm D] stack MC fidelity, {N_BLOCKS} blocks, {MC_S_STACK} samples", flush=True)
    st_final, trace = stack_analytic(blocks, st0)
    emp_vars = []
    g = torch.Generator().manual_seed(SEED + 5)
    sqrtu = u0_32.sqrt()
    mean = [torch.zeros(N_TOKENS, DIM, dtype=torch.float64) for _ in range(N_BLOCKS)]
    m2 = [torch.zeros(N_TOKENS, DIM, dtype=torch.float64) for _ in range(N_BLOCKS)]
    done = 0
    chunk = 2000
    while done < MC_S_STACK:
        s = min(chunk, MC_S_STACK - done)
        eps = torch.randn((s, N_TOKENS, DIM), generator=g, dtype=torch.float32)
        xs = h0_32[None] + sqrtu[None] * eps
        for bi, blk in enumerate(blocks):
            xs = block_forward(blk, xs)
            mean[bi].add_(xs.double().sum(0))
            m2[bi].add_(xs.double().square().sum(0))
        done += s
        print(f"  ... {done}/{MC_S_STACK}", flush=True)
    armD = {"per_depth": [], "score_spearman": [], "split_half": {}}
    for bi in range(N_BLOCKS):
        mu = mean[bi] / MC_S_STACK
        var = m2[bi] / MC_S_STACK - mu.square()
        emp_vars.append(var)
        rs = ratio_stats(trace[bi], var)
        sp = spearman(score_spatial(trace[bi]), score_spatial(var))
        armD["per_depth"].append(rs)
        armD["score_spearman"].append(sp)
        print(f"  depth {bi+1}: median_ratio={rs['median_ratio']:.4f} rel_mae={rs['rel_mae']:.4f} under={rs['frac_underestimate']:.3f} score_spearman={sp:.4f}", flush=True)
    # split-half: independent half-size cohort vs full cohort at depths 1/3/6
    for bi_target in (0, 2, 5):
        g2 = torch.Generator().manual_seed(SEED + 6)
        xs_all = []
        for _ in range(MC_S_STACK // 2 // 5000):
            eps = torch.randn((5000, N_TOKENS, DIM), generator=g2, dtype=torch.float32)
            xs = h0_32[None] + sqrtu[None] * eps
            for bi, blk in enumerate(blocks):
                xs = block_forward(blk, xs)
                if bi == bi_target:
                    xs_all.append(xs.double())
        v_half = torch.cat(xs_all).var(0, unbiased=True)
        rel = ((v_half - emp_vars[bi_target]).abs() / emp_vars[bi_target].clamp_min(1e-12)).median().item()
        armD["split_half"][f"depth{bi_target+1}"] = rel
        print(f"  split-half depth {bi_target+1}: median rel diff vs full-cohort = {rel:.4f}", flush=True)
    results["armD_stack_mc"] = armD
    dump_results(results)
    results["armD_variance_trace"] = {
        "analytic_mean_per_depth": [float(t.mean()) for t in trace],
        "analytic_max_per_depth": [float(t.max()) for t in trace],
        "mc_mean_per_depth": [float(v.mean()) for v in emp_vars],
        "mc_max_per_depth": [float(v.max()) for v in emp_vars],
    }
    np.save(OUT / "armD_mc_variance.npy", np.stack([v.detach().numpy() for v in emp_vars]))
    np.save(OUT / "armD_analytic_variance.npy", np.stack([t.detach().numpy() for t in trace]))
    np.save(OUT / "armD_mc_mean.npy", np.stack([(m / MC_S_STACK).numpy() for m in mean]))

    # ------------------------------------------------------------------
    # Arm E: magnitude sweep (block 1)
    # ------------------------------------------------------------------
    print("[arm E] magnitude sweep (block 1)", flush=True)
    armE = []
    for s in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
        us = u_of(s).float()
        a = block_analytic(b0, make_state(h0_32[None], us[None])).cond_var.double()[0]
        mc, sh = mc_variance(lambda z: block_forward(b0, z), h0_32, us, MC_S_SWEEP, SEED + 100 + int(s * 100))
        rs = ratio_stats(a, mc.double())
        sp = spearman(score_spatial(a), score_spatial(mc.double()))
        armE.append({"s": s, **rs, "score_spearman": sp, "split_half": sh})
        print(f"  s={s:<5} median_ratio={rs['median_ratio']:.4f} rel_mae={rs['rel_mae']:.4f} spearman={sp:.4f}", flush=True)
    results["armE_magnitude_sweep"] = armE
    dump_results(results)

    # ------------------------------------------------------------------
    # Arm F: K-candidate initialization noise & mask stability
    # ------------------------------------------------------------------
    print("[arm F] K-candidate variance noise & top-rho mask stability", flush=True)
    true_u = emp_vars[1].float()                              # realistic heterogeneous profile (depth 2)
    true_score = score_spatial(true_u)
    true_mask = set(np.argsort(true_score)[-int(math.ceil(0.4 * N_TOKENS)):].tolist())
    rho = 0.4
    armF = []
    g = torch.Generator().manual_seed(SEED + 7)
    for K in (2, 4, 8, 16, 64, 256):
        rel_errs, jac_pair, jac_true, sps = [], [], [], []
        masks = []
        for r in range(200):
            cand = true_u[None].sqrt() * torch.randn((K, N_TOKENS, DIM), generator=g) + h0_32[None]
            u_hat = cand.var(0, unbiased=True).double()
            rel_errs.append(((u_hat - true_u.double()).abs() / true_u.double()).median().item())
            sc = score_spatial(u_hat.float())
            sps.append(spearman(sc, true_score))
            m = set(np.argsort(sc)[-int(math.ceil(rho * N_TOKENS)):].tolist())
            masks.append(m)
            jac_true.append(len(m & true_mask) / len(m | true_mask))
        for i in range(0, 40):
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
        print(f"  K={K:<4} var_rel_err={np.median(rel_errs):.3f} (theory {theory:.3f}) mask_jaccard_pair={np.mean(jac_pair):.3f} vs_true={np.mean(jac_true):.3f} spearman={np.median(sps):.4f}", flush=True)
    results["armF_k_noise"] = armF
    dump_results(results)

    results["runtime_seconds"] = time.time() - t_start
    dump_results(results)
    print(f"[done] {results['runtime_seconds']:.1f}s -> {OUT/'probe_results.json'}", flush=True)


if __name__ == "__main__":
    main()
