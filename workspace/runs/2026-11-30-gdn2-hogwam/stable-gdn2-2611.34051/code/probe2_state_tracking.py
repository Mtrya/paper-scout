"""Probe 2: S_3 (and S_4) State Tracking & b_t in [0, 2] Stability Boundary (RTX 3060).

Trains 2-layer causal recurrent models at L_train=128 on fresh group-composition
streams (S_3 permutation group, 6 elements) and evaluates length extrapolation
at L in {128, 512, 1024, 2048}:
  - gdn2_01:        GDN-2 with b_t in [0, 1]
  - gdn2_02:        GDN-2 with b_t in [0, 2]
  - stable_01:      Stable GDN-2 with b_t in [0, 1]
  - stable_02:      Stable GDN-2 with b_t in [0, 2]
  - stable_no_rw_02: Stable GDN-2 w/o RW (MemT-1.0) with b_t in [0, 2]

Also logs state Frobenius norm ||S_t||_F, max ||A_t||_2, effective rank, and learned
erase-gate distribution b_t to probe the Householder reflection boundary b_t -> 2.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import gdn2_erase_spectral_norm, l2_normalize, recurrent_step
from fast_chunkwise import chunkwise_recurrent

OUT_DIR = Path(__file__).resolve().parent


def build_group_table(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build multiplication table (left/right composition: g_new = g_cur o x) for S_n."""
    perms = list(itertools.permutations(range(n)))
    idx_map = {p: i for i, p in enumerate(perms)}
    M = len(perms)
    table = torch.zeros(M, M, dtype=torch.long, device=device)
    parity = torch.zeros(M, dtype=torch.long, device=device)
    for i, a in enumerate(perms):
        # Inversion parity
        inv = sum(1 for u in range(n) for v in range(u + 1, n) if a[u] > a[v])
        parity[i] = inv % 2
        for j, b in enumerate(perms):
            # Composition (a o b)[k] = a[b[k]]
            comp = tuple(a[b[k]] for k in range(n))
            table[i, j] = idx_map[comp]
    return table, parity


@torch.no_grad()
def sample_group_batch(
    batch_size: int,
    T: int,
    mul_table: torch.Tensor,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample fresh random token stream x_0..x_{T-1} in S_n and cumulative product via Kogge-Stone scan."""
    M = mul_table.shape[0]
    tokens = torch.randint(0, M, (batch_size, T), generator=rng, device=device)
    acc = tokens.clone()
    off = 1
    while off < T:
        nxt = acc.clone()
        nxt[:, off:] = mul_table[acc[:, :-off], acc[:, off:]]
        acc = nxt
        off *= 2
    return tokens, acc


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


class RecurrentBlock(nn.Module):
    def __init__(self, variant: str, b_scale: float, d_model: int, n_heads: int, d_k: int, d_v: int):
        super().__init__()
        self.variant = variant
        self.b_scale = b_scale
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v

        self.norm1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * d_v, bias=False)
        self.g_proj = nn.Linear(d_model, n_heads * d_k, bias=True)
        self.b_proj = nn.Linear(d_model, n_heads * d_k, bias=True)
        self.w_proj = nn.Linear(d_model, n_heads * d_v, bias=True)
        self.o_proj = nn.Linear(n_heads * d_v, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model, bias=False),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model, bias=False),
        )

        # Initialize slow decay bias so long-horizon group state is preserved across L=64..2048
        taus = torch.logspace(math.log10(64.0), math.log10(4096.0), d_k)
        rates = 1.0 / taus
        raw_bias = torch.log(torch.expm1(rates).clamp_min(1e-5))
        with torch.no_grad():
            self.g_proj.bias.copy_(raw_bias.repeat(n_heads))
            self.b_proj.bias.zero_()
            self.w_proj.bias.zero_()

    def forward(self, x: torch.Tensor, collect_stats: bool = False) -> tuple[torch.Tensor, dict]:
        B, T, _ = x.shape
        H, dk, dv = self.n_heads, self.d_k, self.d_v
        h = self.norm1(x)
        q = l2_normalize(F.silu(self.q_proj(h).view(B, T, H, dk)))
        k = l2_normalize(F.silu(self.k_proj(h).view(B, T, H, dk)))
        v = self.v_proj(h).view(B, T, H, dv)
        g = -F.softplus(self.g_proj(h).view(B, T, H, dk))
        d = torch.exp(g)
        b = self.b_scale * torch.sigmoid(self.b_proj(h).view(B, T, H, dk))
        w = torch.sigmoid(self.w_proj(h).view(B, T, H, dv))

        if not collect_stats:
            out, _ = chunkwise_recurrent(self.variant, q, k, v, g, b, w, chunk_size=16, collect_telemetry=False)
            x = x + self.o_proj(out.reshape(B, T, H * dv))
            x = x + self.mlp(self.norm2(x))
            return x, {}

        S = torch.zeros(B, H, dk, dv, device=x.device, dtype=x.dtype)
        outs = []

        max_frob = 0.0
        mean_frob = 0.0
        max_rho_A = 0.0
        b_gt1_frac = 0.0
        b_p99 = 0.0
        erank_end = 0.0

        if collect_stats:
            with torch.no_grad():
                b_gt1_frac = float((b > 1.0).float().mean().item())
                b_p99 = float(torch.quantile(b.float().reshape(-1)[: min(b.numel(), 200000)], 0.99).item())
                if self.variant == "gdn2":
                    rho, _, _ = gdn2_erase_spectral_norm(k, b)
                    max_rho_A = float(rho.max().item())
                else:
                    # ||I - u u^T||_2 = max(1, |1 - ||u||^2|)
                    u2 = (b * k * k).sum(dim=-1)
                    max_rho_A = float(torch.maximum(torch.ones_like(u2), (1.0 - u2).abs()).max().item())

        for t in range(T):
            S, ot, _ = recurrent_step(self.variant, S, q[:, t], k[:, t], v[:, t], d[:, t], b[:, t], w[:, t], g=g[:, t])
            outs.append(ot)
            if collect_stats:
                with torch.no_grad():
                    fn = torch.linalg.matrix_norm(S, ord="fro")
                    max_frob = max(max_frob, float(fn.max().item()))
                    mean_frob += float(fn.mean().item())

        if collect_stats:
            with torch.no_grad():
                sv = torch.linalg.svdvals(S)
                s2 = sv.square()
                erank_end = float((s2.sum(dim=-1) / s2[..., 0].clamp_min(1e-12)).mean().item())

        out = torch.stack(outs, dim=1).reshape(B, T, H * dv)
        x = x + self.o_proj(out)
        x = x + self.mlp(self.norm2(x))
        stats = {}
        if collect_stats:
            stats = {
                "max_frob": max_frob,
                "mean_frob": mean_frob / T,
                "max_rho_A": max_rho_A,
                "b_gt1_frac": b_gt1_frac,
                "b_p99": b_p99,
                "erank_end": erank_end,
            }
        return x, stats


class GroupTrackingModel(nn.Module):
    def __init__(self, n_states: int, variant: str, b_scale: float, n_layers: int = 2, d_model: int = 64, n_heads: int = 4):
        super().__init__()
        self.tok_emb = nn.Embedding(n_states, d_model)
        dk = d_model // n_heads
        self.layers = nn.ModuleList([RecurrentBlock(variant, b_scale, d_model, n_heads, dk, dk) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_states, bias=False)

    def forward(self, tokens: torch.Tensor, collect_stats: bool = False) -> tuple[torch.Tensor, list[dict]]:
        x = self.tok_emb(tokens)
        layer_stats = []
        for layer in self.layers:
            x, st = layer(x, collect_stats=collect_stats)
            if collect_stats:
                layer_stats.append(st)
        return self.head(self.norm_f(x)), layer_stats


@torch.no_grad()
def evaluate_model(model: GroupTrackingModel, mul_table: torch.Tensor, eval_lengths: List[int], device: torch.device) -> dict:
    model.eval()
    res = {}
    for L in eval_lengths:
        rng = torch.Generator(device=device).manual_seed(9100 + L)
        bs = 64 if L <= 1024 else 32
        n_batches = 4 if L <= 1024 else 2
        accs = []
        tail_accs = []
        max_frobs, mean_frobs, max_rhos, b_gt1s, b_p99s, eranks = [], [], [], [], [], []
        for bi in range(n_batches):
            tok, tgt = sample_group_batch(bs, L, mul_table, rng, device)
            logits, lstats = model(tok, collect_stats=(bi == 0))
            preds = logits.argmax(dim=-1)
            accs.append(float((preds == tgt).float().mean().item()))
            tail_accs.append(float((preds[:, -L // 4 :] == tgt[:, -L // 4 :]).float().mean().item()))
            if lstats:
                # Aggregate across layers (worst max_frob / max_rho, mean for rest)
                max_frobs.append(max(s["max_frob"] for s in lstats))
                mean_frobs.append(sum(s["mean_frob"] for s in lstats) / len(lstats))
                max_rhos.append(max(s["max_rho_A"] for s in lstats))
                b_gt1s.append(sum(s["b_gt1_frac"] for s in lstats) / len(lstats))
                b_p99s.append(max(s["b_p99"] for s in lstats))
                eranks.append(sum(s["erank_end"] for s in lstats) / len(lstats))
        res[str(L)] = {
            "acc": sum(accs) / len(accs),
            "tail_acc": sum(tail_accs) / len(tail_accs),
            "max_frob": max_frobs[0] if max_frobs else None,
            "mean_frob": mean_frobs[0] if mean_frobs else None,
            "max_rho_A": max_rhos[0] if max_rhos else None,
            "b_gt1_frac": b_gt1s[0] if b_gt1s else None,
            "b_p99": b_p99s[0] if b_p99s else None,
            "erank_end": eranks[0] if eranks else None,
        }
    return res


def run_single(
    arm_name: str,
    variant: str,
    b_scale: float,
    group_n: int,
    seed: int,
    steps: int,
    batch_size: int,
    L_train: int,
    lr: float,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    mul_table, _ = build_group_table(group_n, device)
    n_states = mul_table.shape[0]
    model = GroupTrackingModel(n_states, variant=variant, b_scale=b_scale, n_layers=2, d_model=64, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    rng = torch.Generator(device=device).manual_seed(seed * 1000 + 31)

    t0 = time.time()
    losses = []
    model.train()
    for _ in range(steps):
        tok, tgt = sample_group_batch(batch_size, L_train, mul_table, rng, device)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(tok, collect_stats=False)
        loss = F.cross_entropy(logits.view(-1, n_states), tgt.view(-1))
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    train_sec = time.time() - t0
    eval_res = evaluate_model(model, mul_table, [L_train, 128, 512, 1024, 2048] if L_train != 128 else [128, 512, 1024, 2048], device)
    return {
        "arm": arm_name,
        "variant": variant,
        "b_scale": b_scale,
        "group": f"S{group_n}",
        "seed": seed,
        "steps_done": len(losses),
        "final_loss": sum(losses[-20:]) / max(len(losses[-20:]), 1),
        "train_sec": train_sec,
        "eval": eval_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-n", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--L-train", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="probe2_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arms = [
        ("gdn2_01", "gdn2", 1.0),
        ("gdn2_02", "gdn2", 2.0),
        ("stable_01", "stable", 1.0),
        ("stable_02", "stable", 2.0),
        ("stable_no_rw_02", "stable_no_rw", 2.0),
        ("stable_no_dr_02", "stable_no_dr", 2.0),
    ]
    print(f"Running Probe 2 (S{args.group_n}) on {device}, steps={args.steps}, L_train={args.L_train}, seeds={args.seeds}", flush=True)
    all_runs = []
    eval_keys = ["64", "128", "512", "1024", "2048"] if args.L_train == 64 else ["128", "512", "1024", "2048"]
    for arm_name, variant, b_scale in arms:
        for s in args.seeds:
            r = run_single(arm_name, variant, b_scale, args.group_n, s, args.steps, args.batch_size, args.L_train, args.lr, device)
            e_tr = r["eval"][str(args.L_train)]
            e512 = r["eval"]["512"]
            e2k = r["eval"]["2048"]
            print(
                f"  [{arm_name:16s} s={s}] loss={r['final_loss']:.3f} ({r['train_sec']:.1f}s) | "
                f"L={args.L_train} acc={e_tr['acc']:.3f} | L=128 acc={r['eval']['128']['acc']:.3f} | "
                f"L=512 acc={e512['acc']:.3f} | L=2048 acc={e2k['acc']:.3f} "
                f"max||S||={e2k['max_frob']:.2f} max||A||={e2k['max_rho_A']:.3f} b_p99={e2k['b_p99']:.3f}",
                flush=True,
            )
            all_runs.append(r)

    summary = {}
    for arm_name, _, _ in arms:
        sub = [r for r in all_runs if r["arm"] == arm_name]
        summary[arm_name] = {}
        for L in eval_keys:
            summary[arm_name][L] = {
                "acc_mean": sum(r["eval"][L]["acc"] for r in sub) / len(sub),
                "acc_vals": [r["eval"][L]["acc"] for r in sub],
                "tail_acc_mean": sum(r["eval"][L]["tail_acc"] for r in sub) / len(sub),
                "max_frob_mean": sum(r["eval"][L]["max_frob"] for r in sub) / len(sub),
                "max_frob_vals": [r["eval"][L]["max_frob"] for r in sub],
                "mean_frob_mean": sum(r["eval"][L]["mean_frob"] for r in sub) / len(sub),
                "max_rho_A_mean": sum(r["eval"][L]["max_rho_A"] for r in sub) / len(sub),
                "b_gt1_frac_mean": sum(r["eval"][L]["b_gt1_frac"] for r in sub) / len(sub),
                "b_p99_mean": sum(r["eval"][L]["b_p99"] for r in sub) / len(sub),
                "erank_end_mean": sum(r["eval"][L]["erank_end"] for r in sub) / len(sub),
            }

    out_path = OUT_DIR / args.out
    out_path.write_text(json.dumps({"config": vars(args), "runs": all_runs, "summary": summary}, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
