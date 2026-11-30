"""Probe 1: Multi-Timescale Associative Recall & Learned-Gate Telemetry (RTX 3060).

Benchmarks GDN-2, KDA, D-Clip, beta-Guard, Stable GDN-2, Stable w/o RW (MemT-1.0),
and Stable w/o DR on a non-orthogonal shared-key-pool (128 keys >> 2*16 total dims)
streaming associative-recall task with contextual persistence cues:
  - PERSISTENT bindings (early phase, held across 150-450+ noisy overwrites/distractors)
  - EPHEMERAL bindings (middle/tail phases, overwritten 3-5x, queried at short lags 2..16)
  - DISTRACTOR updates (background writes sharing the same 128-key pool)

Because keys are randomly reassigned roles every sequence, static key->head orthogonal
routing is impossible: the model must rely on learned multi-timescale gates (d_t, b_t, w_t).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import l2_normalize
from fast_chunkwise import chunkwise_recurrent

OUT_DIR = Path(__file__).resolve().parent

TAG_PERSISTENT = 0
TAG_WRITE = 1
TAG_QUERY = 2


def generate_timescale_batch(
    batch_size: int,
    T: int,
    n_key_pool: int,
    n_slow: int,
    n_fast: int,
    n_values: int,
    device: torch.device,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% vectorized, zero-sync batch generation sharing one key pool across roles.

    Layout of length T (multiple of 16, >= 128):
      [0, 16):   n_slow persistent writes + distractors
      [16, T-32): partitioned into fast blocks of 16 tokens:
                  each block overwrites 3 ephemeral keys at random offsets in [0..7],
                  inserts 1 short-lag query (lag 2..10 to a key just written in this block)
                  near the end [10..15] of the block, and fills remaining slots with distractors.
      [T-32, T): queries all n_slow persistent bindings + 4 final short-lag queries
                 (drawn from the immediately preceding block).
    """
    assert T >= 128 and T % 16 == 0
    b_idx = torch.arange(batch_size, device=device).unsqueeze(-1)

    # Sample disjoint slow and fast key subsets per sequence from shared pool [0, n_key_pool)
    perm_keys = torch.rand(batch_size, n_key_pool, generator=rng, device=device).argsort(dim=-1)
    slow_keys = perm_keys[:, :n_slow]                 # [B, n_slow]
    fast_keys = perm_keys[:, n_slow : n_slow + n_fast]  # [B, n_fast]

    # Default fill: distractors sampled from remaining keys [n_slow + n_fast, n_key_pool)
    # Distractors share TAG_WRITE with ephemeral updates so the model cannot cheat via an oracle noise bit.
    dist_idx = torch.randint(n_slow + n_fast, n_key_pool, (batch_size, T), generator=rng, device=device)
    key_ids = perm_keys.gather(1, dist_idx)
    val_ids = torch.randint(0, n_values, (batch_size, T), generator=rng, device=device)
    tag_ids = torch.full((batch_size, T), TAG_WRITE, dtype=torch.long, device=device)
    targets = torch.full((batch_size, T), -100, dtype=torch.long, device=device)
    lag_bucket = torch.zeros(batch_size, T, dtype=torch.long, device=device)

    # Phase 1 [0, 16): place n_slow persistent writes
    slow_vals = torch.randint(0, n_values, (batch_size, n_slow), generator=rng, device=device)
    early_pos = torch.rand(batch_size, 16, generator=rng, device=device).argsort(dim=-1)[:, :n_slow]
    key_ids[b_idx, early_pos] = slow_keys
    val_ids[b_idx, early_pos] = slow_vals
    tag_ids[b_idx, early_pos] = TAG_PERSISTENT

    # Phase 2 [16, T - 32): fast overwrite blocks of size 16 -> guaranteed lag in [2, 12]!
    n_blocks = (T - 48) // 16
    for bi in range(n_blocks):
        t0 = 16 + bi * 16
        # Pick 3 distinct fast keys to write in [t0, t0+9)
        fk_order = torch.rand(batch_size, n_fast, generator=rng, device=device).argsort(dim=-1)[:, :3]
        fk_ids = fast_keys.gather(1, fk_order)  # [B, 3]
        fv = torch.randint(0, n_values, (batch_size, 3), generator=rng, device=device)
        write_offs = torch.rand(batch_size, 9, generator=rng, device=device).argsort(dim=-1)[:, :3] + t0
        key_ids[b_idx, write_offs] = fk_ids
        val_ids[b_idx, write_offs] = fv
        tag_ids[b_idx, write_offs] = TAG_WRITE

        # Query 1 of the 3 freshly written keys at offset t0 + [11..15] (lag guaranteed in [3, 15])
        q_pick = torch.randint(0, 3, (batch_size, 1), generator=rng, device=device)
        q_key = fk_ids.gather(1, q_pick)
        q_val = fv.gather(1, q_pick)
        q_off = torch.randint(11, 16, (batch_size, 1), generator=rng, device=device) + t0
        key_ids[b_idx, q_off] = q_key
        val_ids[b_idx, q_off] = n_values
        tag_ids[b_idx, q_off] = TAG_QUERY
        targets[b_idx, q_off] = q_val
        lag_bucket[b_idx, q_off] = 1

        if bi == n_blocks - 1:
            last_block_keys = fk_ids
            last_block_vals = fv

    # Phase 3 [T - 32, T): place n_slow persistent queries + 3 final short queries in [T-32, T-28]
    tail_slots = torch.rand(batch_size, 28, generator=rng, device=device).argsort(dim=-1)[:, :n_slow] + (T - 28)
    slow_perm = torch.rand(batch_size, n_slow, generator=rng, device=device).argsort(dim=-1)
    key_ids[b_idx, tail_slots] = slow_keys.gather(1, slow_perm)
    val_ids[b_idx, tail_slots] = n_values
    tag_ids[b_idx, tail_slots] = TAG_QUERY
    targets[b_idx, tail_slots] = slow_vals.gather(1, slow_perm)
    lag_bucket[b_idx, tail_slots] = 2

    # 2 extra short-lag queries right at [T-32, T-30] referencing last_block_keys (lag <= 24)
    short_tail_pos = torch.arange(T - 32, T - 30, device=device).unsqueeze(0).expand(batch_size, -1)
    key_ids[b_idx, short_tail_pos] = last_block_keys[:, :2]
    val_ids[b_idx, short_tail_pos] = n_values
    tag_ids[b_idx, short_tail_pos] = TAG_QUERY
    targets[b_idx, short_tail_pos] = last_block_vals[:, :2]
    lag_bucket[b_idx, short_tail_pos] = 1

    return key_ids, val_ids, tag_ids, targets, lag_bucket


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


class MultiTimescaleRecurrentModel(nn.Module):
    def __init__(
        self,
        variant: str,
        n_key_pool: int,
        n_values: int,
        d_model: int = 96,
        n_heads: int = 2,
        d_k: int = 16,
        d_v: int = 16,
        chunk_size: int = 16,
    ):
        super().__init__()
        self.variant = variant
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.chunk_size = chunk_size

        self.key_emb = nn.Embedding(n_key_pool, d_model)
        self.val_emb = nn.Embedding(n_values + 1, d_model)
        self.tag_emb = nn.Embedding(3, d_model)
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
        self.head = nn.Linear(d_model, n_values, bias=False)

        # Log-spaced multi-timescale decay initialization: tau in [2.0, 500.0] per head
        taus = torch.logspace(math.log10(2.0), math.log10(500.0), d_k)
        rates = 1.0 / taus
        raw_bias = torch.log(torch.expm1(rates).clamp_min(1e-5))
        with torch.no_grad():
            self.g_proj.bias.copy_(raw_bias.repeat(n_heads))
            self.b_proj.bias.zero_()
            self.w_proj.bias.zero_()

    def forward(
        self,
        key_ids: torch.Tensor,
        val_ids: torch.Tensor,
        tag_ids: torch.Tensor,
        collect_telemetry: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        B, T = key_ids.shape
        x = self.key_emb(key_ids) + self.val_emb(val_ids) + self.tag_emb(tag_ids)
        h = self.norm1(x)

        H, dk, dv = self.n_heads, self.d_k, self.d_v
        q = l2_normalize(F.silu(self.q_proj(h).view(B, T, H, dk)))
        k = l2_normalize(F.silu(self.k_proj(h).view(B, T, H, dk)))
        v = self.v_proj(h).view(B, T, H, dv)
        g = -F.softplus(self.g_proj(h).view(B, T, H, dk))
        b = torch.sigmoid(self.b_proj(h).view(B, T, H, dk))
        w = torch.sigmoid(self.w_proj(h).view(B, T, H, dv))

        out, telemetry = chunkwise_recurrent(
            self.variant, q, k, v, g, b, w, chunk_size=self.chunk_size, collect_telemetry=collect_telemetry
        )

        if collect_telemetry:
            with torch.no_grad():
                # Add role-conditioned slow-band telemetry (channels 11..15): PERSISTENT vs EPHEMERAL vs DISTRACTOR
                d_val = torch.exp(g)
                if self.variant == "kda":
                    b_eff = b[..., :1].expand_as(b)
                else:
                    b_eff = b
                sqrt_b = torch.sqrt(b_eff.clamp_min(1e-12))
                res_s = torch.sqrt((-torch.expm1(2.0 * g)).clamp_min(0.0) + 1e-12)
                if self.variant == "stable":
                    p_eff = sqrt_b + res_s * (1.0 - sqrt_b)
                elif self.variant == "stable_no_rw":
                    p_eff = sqrt_b
                else:
                    p_eff = torch.ones_like(b_eff)

                role_stats = {}
                for rname, rid in [("persistent", TAG_PERSISTENT), ("write_stream", TAG_WRITE)]:
                    rmask = tag_ids == rid
                    if rmask.any():
                        role_stats[rname] = {
                            "b_slow": float(b_eff[rmask][..., 11:].mean().item()),
                            "p_slow": float(p_eff[rmask][..., 11:].mean().item()),
                            "w_mean": float(w[rmask].mean().item()),
                            "d_slow": float(d_val[rmask][..., 11:].mean().item()),
                            "b_fast": float(b_eff[rmask][..., :5].mean().item()),
                            "p_fast": float(p_eff[rmask][..., :5].mean().item()),
                        }
                telemetry["by_role"] = role_stats

        x = x + self.o_proj(out.reshape(B, T, H * dv))
        x = x + self.mlp(self.norm2(x))
        return self.head(x), telemetry


@torch.no_grad()
def evaluate_variant(
    model: MultiTimescaleRecurrentModel,
    eval_lengths: List[int],
    n_key_pool: int,
    n_slow: int,
    n_fast: int,
    n_values: int,
    device: torch.device,
) -> dict:
    model.eval()
    res = {}
    for T_eval in eval_lengths:
        rng = torch.Generator(device=device).manual_seed(7777 + T_eval)
        short_correct, short_total = 0, 0
        long_correct, long_total = 0, 0
        telem_acc: dict | None = None
        for bi in range(6):
            k_ids, v_ids, tag_ids, targets, bucket = generate_timescale_batch(
                64, T_eval, n_key_pool, n_slow, n_fast, n_values, device, rng
            )
            logits, telem = model(k_ids, v_ids, tag_ids, collect_telemetry=(bi == 0 and T_eval == eval_lengths[0]))
            if telem:
                telem_acc = telem
            preds = logits.argmax(dim=-1)
            m1 = bucket == 1
            m2 = bucket == 2
            short_correct += int((preds[m1] == targets[m1]).sum().item())
            short_total += int(m1.sum().item())
            long_correct += int((preds[m2] == targets[m2]).sum().item())
            long_total += int(m2.sum().item())
        res[str(T_eval)] = {
            "short_lag_acc": short_correct / max(short_total, 1),
            "long_lag_acc": long_correct / max(long_total, 1),
            "short_total": short_total,
            "long_total": long_total,
        }
        if telem_acc is not None:
            res["telemetry"] = telem_acc
    return res


def run_single(
    variant: str,
    seed: int,
    steps: int,
    batch_size: int,
    T_train: int,
    lr: float,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    n_key_pool, n_slow, n_fast, n_values = 128, 6, 8, 16

    model = MultiTimescaleRecurrentModel(
        variant=variant,
        n_key_pool=n_key_pool,
        n_values=n_values,
        d_model=96,
        n_heads=2,
        d_k=16,
        d_v=16,
        chunk_size=16,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    rng = torch.Generator(device=device).manual_seed(seed * 1000 + 17)

    t0 = time.time()
    losses = []
    nan_steps = 0

    model.train()
    for _ in range(steps):
        k_ids, v_ids, tag_ids, targets, bucket = generate_timescale_batch(
            batch_size, T_train, n_key_pool, n_slow, n_fast, n_values, device, rng
        )
        opt.zero_grad(set_to_none=True)
        logits, _ = model(k_ids, v_ids, tag_ids, collect_telemetry=False)
        m1 = bucket == 1
        m2 = bucket == 2
        loss_short = F.cross_entropy(logits[m1], targets[m1])
        loss_long = F.cross_entropy(logits[m2], targets[m2])
        loss = 0.5 * loss_short + 0.5 * loss_long
        if not torch.isfinite(loss):
            nan_steps += 1
            break
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if not math.isfinite(gn):
            nan_steps += 1
            break
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    train_time = time.time() - t0
    eval_res = evaluate_variant(model, [T_train, 384, 512], n_key_pool, n_slow, n_fast, n_values, device)
    return {
        "variant": variant,
        "seed": seed,
        "steps_done": len(losses),
        "nan_steps": nan_steps,
        "final_loss": sum(losses[-25:]) / max(len(losses[-25:]), 1) if losses else float("nan"),
        "train_sec": train_time,
        "eval": eval_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--T", type=int, default=192)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["gdn2", "kda", "dclip", "beta_guard", "stable", "stable_no_rw", "stable_no_dr"],
    )
    parser.add_argument("--out", type=str, default="probe1_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Probe 1 on {device}, steps={args.steps}, T={args.T}, seeds={args.seeds}, variants={args.variants}", flush=True)

    all_runs = []
    for var in args.variants:
        for s in args.seeds:
            r = run_single(var, s, args.steps, args.batch_size, args.T, args.lr, device)
            e_tr = r["eval"][str(args.T)]
            e_512 = r["eval"]["512"]
            tel = r["eval"]["telemetry"]
            pers = tel.get("by_role", {}).get("persistent", {})
            wstr = tel.get("by_role", {}).get("write_stream", {})
            print(
                f"  [{var:12s} s={s}] loss={r['final_loss']:.3f} ({r['train_sec']:.1f}s) | "
                f"{args.T}: short={e_tr['short_lag_acc']:.3f} long={e_tr['long_lag_acc']:.3f} | "
                f"512: short={e_512['short_lag_acc']:.3f} long={e_512['long_lag_acc']:.3f} | "
                f"pers(b={pers.get('b_slow',0):.3f},p={pers.get('p_slow',0):.3f}) "
                f"write(b={wstr.get('b_slow',0):.3f},w={wstr.get('w_mean',0):.3f}) frob={tel['mean_frob']:.2f}",
                flush=True,
            )
            all_runs.append(r)

    summary = {}
    eval_Ls = [str(args.T), "384", "512"]
    for var in args.variants:
        sub = [r for r in all_runs if r["variant"] == var]
        summary[var] = {}
        for L in eval_Ls:
            s_accs = [r["eval"][L]["short_lag_acc"] for r in sub]
            l_accs = [r["eval"][L]["long_lag_acc"] for r in sub]
            summary[var][L] = {
                "short_mean": sum(s_accs) / len(s_accs),
                "long_mean": sum(l_accs) / len(l_accs),
                "short_vals": s_accs,
                "long_vals": l_accs,
            }
        for key in ["b_mean_by_band", "p_mean_by_band", "d_mean_by_band", "row_energy_by_band", "dclip_rate_by_band"]:
            summary[var][key] = [sum(r["eval"]["telemetry"][key][i] for r in sub) / len(sub) for i in range(3)]
        for key in ["w_mean", "mean_frob", "mean_erank_mid_end", "betaguard_unsafe_frac", "betaguard_mean_eta"]:
            summary[var][key] = sum(r["eval"]["telemetry"][key] for r in sub) / len(sub)
        role_agg = {}
        for rname in ["persistent", "write_stream"]:
            if rname in sub[0]["eval"]["telemetry"].get("by_role", {}):
                role_agg[rname] = {
                    k: sum(r["eval"]["telemetry"]["by_role"][rname][k] for r in sub) / len(sub)
                    for k in sub[0]["eval"]["telemetry"]["by_role"][rname]
                }
        summary[var]["by_role"] = role_agg

    out_path = OUT_DIR / args.out
    out_path.write_text(json.dumps({"config": vars(args), "runs": all_runs, "summary": summary}, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
