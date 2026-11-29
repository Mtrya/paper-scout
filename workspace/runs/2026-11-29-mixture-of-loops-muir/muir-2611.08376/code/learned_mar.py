"""Learned multi-query associative recall (Muir Appendix E.2).

Reproduces the paper's end-to-end synthetic task: a single-layer, two-head
gated-delta model (N_h=2, d_k=d_v=32, residual width d=128) trained on
streaming multi-query associative recall with overwriting writes, and measures
what the paper's Table 7 does NOT report: the learned parallel erase rate
mu_bar = E[<k_t, b_t (*) k_t>] per readout variant, next to accuracy by lag
bucket, erase-logit token variance, row energy, and the power-law exponent p
of the learned readout gain.

Protocol (Appendix E.2): T=256 write/read events over K=256 keys / V=64
values; K_live=96 active keys with Zipf(1.0) frequencies; P(write)=0.7; values
partitioned into 4 orthogonal 16-dim subspaces of R^128; on write steps the
value activates its subspace while inactive subspaces carry sigma_bg=0.3
background noise; on read steps all four subspaces carry only noise.  Rank-8
decay gate; gates b=2sigmoid(.), w=sigmoid(.), gamma=2sigmoid(.); 1000 Adam
steps at batch 32 (peak LR 4e-3, 100-step linear warmup, cosine decay to 8e-5,
grad-norm clip 1.0); evaluation on 256 held-out sequences split into short
[8,32) / medium [32,128) / long [128,256) event-lag buckets.

All seeds of one variant are trained simultaneously as a leading batch
dimension; per-seed gradient-norm clipping keeps the replicates independent.
The recurrence is applied at every step (write and read alike) and the role
embedding lets the gates learn to suppress writes on read steps; the training
loss is cross-entropy on read steps only.
"""

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL, DK, DV, NH = 128, 32, 32, 2
K_VOCAB, V_VOCAB, KLIVE, T = 256, 64, 96, 256
DSUB, NSUB, SIGMA_BG = 16, 4, 0.3
P_WRITE = 0.7
VARIANTS = ("unit", "static", "dynamic")
VARIANT_SEED_OFFSET = {"unit": 0, "static": 10_000, "dynamic": 20_000}
BUCKETS = (("short", 8, 32), ("medium", 32, 128), ("long", 128, 256))


# ---------------------------------------------------------------------------
# Fixed task geometry: four orthogonal 16-dim subspaces of R^128.
# ---------------------------------------------------------------------------

def build_subspaces(seed=12345):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((NSUB * DSUB, D_MODEL))
    Q, _ = np.linalg.qr(G.T)                      # (128, 64) orthonormal cols
    Q = np.ascontiguousarray(Q.T.reshape(NSUB, DSUB, D_MODEL))
    return torch.tensor(Q, dtype=torch.float32)   # (4, 16, 128)


Q_SUB = build_subspaces()
_QNP = Q_SUB.numpy()


# ---------------------------------------------------------------------------
# Data generation (vectorised over sequences within one seed).
# ---------------------------------------------------------------------------

def gen_sequences(rng, n_seq):
    active = np.empty((n_seq, KLIVE), dtype=np.int64)
    for i in range(n_seq):
        active[i] = rng.choice(K_VOCAB, size=KLIVE, replace=False)
    ranks = np.arange(1, KLIVE + 1)
    probs = 1.0 / ranks
    probs /= probs.sum()

    key_idx = np.zeros((n_seq, T), dtype=np.int64)
    role = np.zeros((n_seq, T), dtype=np.int64)          # 0 write, 1 read
    target = -np.ones((n_seq, T), dtype=np.int64)
    lag = np.zeros((n_seq, T), dtype=np.int32)
    vid = np.zeros((n_seq, T), dtype=np.int64)           # written value id
    mvid = np.zeros((n_seq, T), dtype=np.int64)          # its subspace index
    noise = np.zeros((n_seq, T, D_MODEL), dtype=np.float32)

    binding = -np.ones((n_seq, K_VOCAB), dtype=np.int64)
    last_write = np.zeros((n_seq, K_VOCAB), dtype=np.int64)
    is_write = rng.random((n_seq, T)) < P_WRITE
    noise_scale = SIGMA_BG * math.sqrt(D_MODEL / DSUB)
    z_all = rng.standard_normal((n_seq, T, NSUB, DSUB)).astype(np.float32)
    ar = np.arange(n_seq)

    for t in range(T):
        w = is_write[:, t]
        slot_w = rng.choice(KLIVE, size=n_seq, p=probs)
        key_w = active[ar, slot_w]
        val_w = rng.integers(0, V_VOCAB, size=n_seq)

        # reads: zipf-restricted to already-written keys
        written = binding[ar[:, None], active] >= 0      # (n, 96)
        pw = probs[None, :] * written
        pw_sum = pw.sum(axis=1)
        can_read = pw_sum > 0
        r = w | ~can_read                                # empty history -> write
        pw_safe = pw / np.maximum(pw_sum, 1e-12)[:, None]
        u = rng.random(n_seq)
        cdf = np.cumsum(pw_safe, axis=1)
        slot_r = (u[:, None] > cdf).sum(axis=1).clip(0, KLIVE - 1)
        key_r = active[ar, slot_r]

        key_idx[:, t] = np.where(r, key_w, key_r)
        role[:, t] = (~r).astype(np.int64)
        target[:, t] = np.where(r, -1, binding[ar, key_r])
        lag[:, t] = np.where(r, 0, t - last_write[ar, key_r])
        vid[:, t] = np.where(r, val_w, 0)
        mvid[:, t] = np.where(r, val_w // DSUB, 0)

        binding[ar[r], key_w[r]] = val_w[r]
        last_write[ar[r], key_w[r]] = t

        # background noise: inactive subspaces on writes, all subspaces on reads
        zt = z_all[:, t].copy()
        zt[r, mvid[r, t], :] = 0.0                       # active subspace: no noise
        noise[:, t] = np.einsum("nmj,mih->nh", zt, _QNP) * noise_scale
    return dict(key=key_idx, role=role, target=target, lag=lag,
                vid=vid, mvid=mvid, noise=noise)


def make_data(seed, n_seq):
    rng = np.random.default_rng(1_000_003 * seed + 17)
    return gen_sequences(rng, n_seq)


def stack_data(datas):
    out = {}
    for f in ("key", "role", "target", "vid", "mvid"):
        out[f] = torch.tensor(np.stack([d[f] for d in datas]), dtype=torch.int64)
    out["lag"] = torch.tensor(np.stack([d["lag"] for d in datas]), dtype=torch.int32)
    out["noise"] = torch.tensor(np.stack([d["noise"] for d in datas]), dtype=torch.float32)
    return out


# ---------------------------------------------------------------------------
# Batched model: leading dim of every parameter = seed index.
# ---------------------------------------------------------------------------

class MARModel(nn.Module):
    def __init__(self, n_seeds, variant, r_b=4, r_w=4, r_q=8, r_f=8, base_seed=0):
        super().__init__()
        self.variant, self.n_seeds = variant, n_seeds
        self.r_b, self.r_w, self.r_q, self.r_f = r_b, r_w, r_q, r_f
        S = n_seeds
        off = VARIANT_SEED_OFFSET[variant]

        def randn(shape, std, seed):
            g = torch.Generator().manual_seed(seed)
            return torch.randn(*shape, generator=g) * std

        # embedding tables: E_key/E_role/E_cat ~ N(0,1); E_val_sub ~ N(0, d/d_sub)
        self.E_key = nn.Parameter(randn((S, K_VOCAB, D_MODEL), 1.0, base_seed + off + 1))
        self.E_role = nn.Parameter(randn((S, 2, D_MODEL), 1.0, base_seed + off + 2))
        self.E_cat = nn.Parameter(randn((S, NSUB, D_MODEL), 1.0, base_seed + off + 3))
        self.E_val_sub = nn.Parameter(randn((S, V_VOCAB, DSUB),
                                            math.sqrt(D_MODEL / DSUB), base_seed + off + 4))

        fin = lambda din: 1.0 / math.sqrt(din)
        # fused q/k/v projection
        self.W_qkv = nn.Parameter(randn((S, D_MODEL, NH * DK + NH * DK + NH * DV),
                                        fin(D_MODEL), base_seed + off + 5))
        self.Wout = nn.Parameter(randn((S, NH * DV, V_VOCAB), fin(NH * DV),
                                       base_seed + off + 8))

        # fused gate projection: [f (r_f) | b (r_b) | w (r_w) | q (r_q, dynamic)]
        ranks = [r_f, r_b, r_w] + ([r_q] if variant == "dynamic" else [])
        self.gate_ranks = ranks
        self.gate_out = NH * DK * len(ranks)
        parts_down, parts_up = [], []
        for i, (r, seed_i) in enumerate(zip(ranks, (14, 9, 11, 16))):
            parts_down.append(randn((S, D_MODEL, r), fin(D_MODEL),
                                    base_seed + off + seed_i))
            std_up = math.sqrt(0.01 / r) if r == r_f else fin(r)
            parts_up.append(randn((S, r, NH * DK), std_up, base_seed + off + seed_i + 100))
        self.Wg_down = nn.Parameter(torch.cat(parts_down, dim=2))          # (S,128,R)
        Wg_up = torch.zeros(S, sum(ranks), NH * DK * len(ranks))
        r0 = 0
        for i, pu in enumerate(parts_up):
            Wg_up[:, r0:r0 + pu.shape[1], i * NH * DK:(i + 1) * NH * DK] = pu
            r0 += pu.shape[1]
        self.Wg_up = nn.Parameter(Wg_up)                                   # (S,R,192)
        gs = torch.Generator().manual_seed(base_seed + off + 13)
        self.a_log = nn.Parameter(torch.log(torch.empty(
            S, NH * DK).uniform_(1.0, 16.0, generator=gs)))
        lu = torch.empty(S, NH * DK).uniform_(math.log(1e-3), math.log(1e-1), generator=gs)
        self.cf = nn.Parameter(torch.log(torch.expm1(torch.exp(lu))))
        self.cb = nn.Parameter(torch.zeros(S, NH * DK))
        self.cw = nn.Parameter(torch.zeros(S, NH * DK))
        if variant in ("static", "dynamic"):
            self.cq = nn.Parameter(torch.zeros(S, NH * DK))

    def x_pre(self, data, sl):
        """Composite inputs, transposed to (T, S, B, d)."""
        key, role = data["key"][sl], data["role"][sl]
        S = key.shape[0]
        sv = torch.arange(S)[:, None, None]              # (S,1,1) seed index
        val_code = torch.einsum("svj,mjh->svmh", self.E_val_sub, Q_SUB)  # (S,V,4,128)
        vid, mvid = data["vid"][sl], data["mvid"][sl]
        vp = val_code[sv, vid, mvid] + self.E_cat[sv, mvid]
        vp = vp * (role == 0).unsqueeze(-1)              # reads: no value component
        return (self.E_key[sv, key] + self.E_role[sv, role] + vp
                + data["noise"][sl]).permute(2, 0, 1, 3).contiguous()

    def timestep(self, x, state):
        """One recurrence step for all seeds/batches. x: (S,B,128), state: (S,B,NH,DK,DV)."""
        S, B = x.shape[0], x.shape[1]
        xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        qkv = torch.bmm(xn, self.W_qkv)                                   # (S,B,192)
        q, k, v = qkv.split([NH * DK, NH * DK, NH * DV], dim=2)
        q = F.silu(q).view(S, B, NH, DK)
        k = F.silu(k).view(S, B, NH, DK)
        v = v.view(S, B, NH, DV)
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        g = torch.bmm(torch.bmm(xn, self.Wg_down), self.Wg_up)            # (S,B,64*G)
        gs = g.split([NH * DK] * len(self.gate_ranks), dim=2)
        f = gs[0].view(S, B, NH, DK) + self.cf.view(S, 1, NH, DK)
        alpha = torch.exp(-torch.exp(self.a_log)[:, None].view(S, 1, NH, DK)
                          * F.softplus(f))
        b = (2.0 * torch.sigmoid(gs[1].view(S, B, NH, DK) + self.cb.view(S, 1, NH, DK)))
        w = torch.sigmoid(gs[2].view(S, B, NH, DK) + self.cw.view(S, 1, NH, DK))
        s_dec = alpha.unsqueeze(-1) * state
        u = torch.matmul((b * k).unsqueeze(-2), s_dec)                    # (S,B,NH,1,DV)
        state = s_dec + k.unsqueeze(-1) * (w * v - u.squeeze(-2)).unsqueeze(-2)
        if self.variant == "unit":
            gam = None
        elif self.variant == "static":
            gam = 2.0 * torch.sigmoid(self.cq).view(S, 1, NH, DK)
        else:
            gam = 2.0 * torch.sigmoid(gs[3].view(S, B, NH, DK) + self.cq.view(S, 1, NH, DK))
        qq = q if gam is None else gam * q
        o = torch.matmul(qq.unsqueeze(-2), state).squeeze(-2)             # (S,B,NH,DV)
        logits = torch.bmm(o.reshape(S, B, NH * DV), self.Wout)           # (S,B,V)
        return state, logits, k, b, gam, xn

    def scan(self, data, sl, collect=None, step_fn=None):
        S, B, Tn = data["key"][sl].shape
        xp = self.x_pre(data, sl)
        state = torch.zeros(S, B, NH, DK, DV)
        loss = xp.new_zeros(())
        n_read = 0
        for t in range(Tn):
            state, logits, k, b, gam, xn = step_fn(xp[t], state)
            if collect is not None:
                collect(t, dict(xb=xn, k=k, b=b, gam=gam, S=state, logits=logits))
            rd = data["role"][sl][:, :, t] == 1
            if rd.any():
                loss = loss + F.cross_entropy(logits[rd], data["target"][sl][:, :, t][rd],
                                              reduction="sum")
                n_read += int(rd.sum())
        return loss / max(n_read, 1), n_read


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------

def lr_at(step, args):
    if step < args.warmup:
        return args.peak_lr * (step + 1) / args.warmup
    tt = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.min_lr + 0.5 * (args.peak_lr - args.min_lr) * (1 + math.cos(math.pi * tt))


def clip_grads_per_seed(model, max_norm):
    sq = [p.grad.reshape(p.grad.shape[0], -1).pow(2).sum(dim=1)
          for p in model.parameters() if p.grad is not None]
    if not sq:
        return
    norms = torch.stack(sq, dim=1).pow(2).sum(dim=1).sqrt()
    scale = (max_norm / (norms + 1e-12)).clamp(max=1.0)
    for p in model.parameters():
        if p.grad is not None:
            S = p.grad.shape[0]
            p.grad.mul_(scale.view(S, *([1] * (p.grad.dim() - 1))))


@torch.no_grad()
def evaluate(model, data, n_seq, step_fn, chunk=64):
    """Held-out accuracy by lag bucket + gate/state diagnostics, per seed."""
    S = data["key"].shape[0]
    dev = torch.zeros(S)
    acc = dict(correct=dev.clone(), reads=dev.clone(),
               **{f"{name}_{stat}": dev.clone() for name, _, _ in BUCKETS
                  for stat in ("c", "n")})
    mu_sum, n_write = dev.clone(), dev.clone()
    e_sum, e_term = dev.clone(), dev.clone()
    z_sum = torch.zeros(S, NH * DK)
    z_sumsq = torch.zeros(S, NH * DK)
    m_sum = torch.zeros(S, NH * DK)
    g_sum = torch.zeros(S, NH * DK)
    n_steps = 0

    def collect(t, d):
        nonlocal mu_sum, n_write, e_sum, e_term, z_sum, z_sumsq, m_sum, g_sum, n_steps
        Sb, B = d["k"].shape[0], d["k"].shape[1]
        rd = data["role"][sl][:, :, t] == 1
        wr = ~rd
        if rd.any():
            ok = (d["logits"][rd].argmax(-1) == data["target"][sl][:, :, t][rd])
            okm = torch.zeros(Sb, B, dtype=torch.bool)
            okm[rd] = ok
            lagv = data["lag"][sl][:, :, t]
            acc["correct"] += okm.view(Sb, -1).sum(dim=1).float()
            acc["reads"] += rd.view(Sb, -1).sum(dim=1).float()
            for name, lo, hi in BUCKETS:
                bm = rd & (lagv >= lo) & (lagv < hi)
                acc[f"{name}_c"] += (okm & bm).view(Sb, -1).sum(dim=1).float()
                acc[f"{name}_n"] += bm.view(Sb, -1).sum(dim=1).float()
        if wr.any():
            mu = (d["b"] * d["k"] * d["k"]).sum(-1).mean(-1)              # (S,B)
            mu_sum += (mu * wr).view(Sb, -1).sum(dim=1)
            n_write += wr.view(Sb, -1).sum(dim=1).float()
            # raw erase logits = x @ Wg_b_down @ Wg_b_up (bias removed)
            Wd = model.Wg_down[:, :, model.gate_ranks[0]:
                               model.gate_ranks[0] + model.gate_ranks[1]]
            Wu = model.Wg_up[:, :model.gate_ranks[1],
                             NH * DK:2 * NH * DK]
            zb = torch.bmm(torch.bmm(d["xb"], Wd), Wu)                    # (S,B,64)
            zbw = (zb * wr.unsqueeze(-1)).view(Sb, -1, NH * DK)
            z_sum += zbw.sum(dim=1)
            z_sumsq += zbw.pow(2).sum(dim=1)
        se = d["S"].pow(2).sum(dim=(-2, -1)) / (NH * DK)                  # (S,B)
        e_sum += se.view(Sb, -1).sum(dim=1)
        m_sum += d["S"].pow(2).sum(dim=-1).sum(dim=1).reshape(Sb, NH * DK)
        if d["gam"] is not None:
            g_sum += d["gam"].sum(dim=1).reshape(Sb, NH * DK)
        if t == data["key"][sl].shape[2] - 1:
            e_term += se.view(Sb, -1).sum(dim=1)
        n_steps += B

    for c0 in range(0, n_seq, chunk):
        sl = (slice(None), slice(c0, min(c0 + chunk, n_seq)), slice(None))
        model.scan(data, sl, collect=collect, step_fn=step_fn)

    rows = []
    for s in range(S):
        row = dict(
            overall=100.0 * float(acc["correct"][s]) / max(float(acc["reads"][s]), 1),
            reads=int(acc["reads"][s]),
            bucket={name: dict(acc=100.0 * float(acc[f"{name}_c"][s]) / max(float(acc[f"{name}_n"][s]), 1),
                                n=int(acc[f"{name}_n"][s]))
                    for name, _, _ in BUCKETS},
            mu_bar=float(mu_sum[s] / max(float(n_write[s]), 1)),
            row_energy_terminal=float(e_term[s] / n_seq),
            row_energy_mean=float(e_sum[s] / max(n_steps, 1)),
            m_row=(m_sum[s] / max(n_steps, 1)).tolist(),
        )
        if model.variant != "unit":
            gam = (g_sum[s] / max(n_steps, 1) if model.variant == "dynamic"
                   else 2.0 * torch.sigmoid(model.cq[s]).detach())
            row["gamma"] = gam.tolist()
        zbar = z_sum[s] / max(float(n_write[s]), 1)
        e_z = float(z_sumsq[s].sum()) / max(float(n_write[s]), 1)
        if e_z > 0:
            row["erase_tok_var"] = (e_z - float(zbar.pow(2).sum())) / e_z
        rows.append(row)
    return rows


def fit_power_law(gam, m_row):
    """Fit gamma_j ~ rho_j^-p with rho_j = sqrt(m_j); returns (p, r2)."""
    gam = np.asarray(gam, dtype=np.float64)
    m = np.asarray(m_row, dtype=np.float64)
    ok = (gam > 1e-8) & (m > 1e-12)
    if ok.sum() < 8:
        return float("nan"), float("nan")
    x = np.log(np.sqrt(m[ok]))
    y = np.log(gam[ok])
    b, a = np.polyfit(x, y, 1)
    yhat = a + b * x
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return float(-b), (1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"))


def train_variant(variant, args, data_train, data_eval):
    torch.manual_seed(args.seed_base + VARIANT_SEED_OFFSET[variant])
    model = MARModel(args.n_seeds, variant, base_seed=args.seed_base)
    step_fn = model.timestep
    if args.compile:
        try:
            step_fn = torch.compile(model.timestep, dynamic=False)
        except Exception as e:                                # pragma: no cover
            print(f"[{variant}] torch.compile unavailable ({e}); running eager", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.peak_lr)
    curve, t0 = [], time.time()
    seeds = list(range(args.seed_base, args.seed_base + args.n_seeds))
    for step in range(args.steps):
        if args.fresh_every > 0 and step % args.fresh_every == 0:
            epoch = step // max(args.fresh_every, 1)
            data_train = stack_data([make_data(s + 7919 * epoch, args.batch)
                                     for s in seeds])
        lr = lr_at(step, args)
        for gp in opt.param_groups:
            gp["lr"] = lr
        loss, _ = model.scan(data_train, slice(None), step_fn=step_fn)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip_grads_per_seed(model, args.clip)
        opt.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            curve.append(dict(step=step, lr=lr, loss=float(loss.detach())))
            print(f"[{variant}] step {step:4d} lr {lr:.2e} "
                  f"CE/read {float(loss.detach()):.4f} ({time.time()-t0:.0f}s)",
                  flush=True)
    train_time = time.time() - t0
    # recompile-free eval: reuse the same step function under no_grad
    rows = evaluate(model, data_eval, args.eval_seqs, step_fn)
    for row in rows:
        if "gamma" in row:
            row["p_fit"], row["p_r2"] = fit_power_law(row["gamma"], row["m_row"])
    return dict(curve=curve, train_time_s=train_time, per_seed=rows)


def make_figure(results, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = [v for v in VARIANTS if v in results["variants"]]
    colors = {"unit": "#7a7a7a", "static": "#2a9d8f", "dynamic": "#264653"}
    paper7 = {"unit": dict(overall=89.59, short=95.79, medium=75.10, long=31.50),
              "static": dict(overall=90.40, short=96.40, medium=77.10, long=33.54),
              "dynamic": dict(overall=91.35, short=97.00, medium=79.41, long=35.68)}

    def stat(v, fn):
        vals = [fn(r) for r in results["variants"][v]["per_seed"]]
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, vals

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

    # (a) accuracy by bucket
    ax = axes[0, 0]
    labels = ["overall", "short", "medium", "long"]
    x = np.arange(len(labels))
    w = 0.26
    for i, v in enumerate(variants):
        vals, sds = [], []
        for lab in labels:
            fn = (lambda r: r["overall"]) if lab == "overall" else \
                 (lambda r, l=lab: r["bucket"][l]["acc"])
            mm, ss, _ = stat(v, fn)
            vals.append(mm); sds.append(ss)
        ax.bar(x + (i - 1) * w, vals, w, yerr=sds, capsize=2,
               color=colors[v], label=f"{v} " + (r"$\gamma_t$" if v == "dynamic" else r"$\gamma$"))
        pv = [paper7[v]["overall"], paper7[v]["short"], paper7[v]["medium"], paper7[v]["long"]]
        ax.scatter(x + (i - 1) * w, pv, marker="_", s=120, color="black", zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("read accuracy (%)")
    ax.set_title("(a) accuracy by event-lag bucket (black ticks: paper Table 7)")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8, frameon=False)

    # (b) learned parallel erase rate mu_bar
    ax = axes[0, 1]
    for i, v in enumerate(variants):
        m, sd, vals = stat(v, lambda r: r["mu_bar"])
        ax.bar(i, m, 0.5, yerr=sd, capsize=3, color=colors[v],
               label=f"{v} " + (r"$\gamma_t$" if v == "dynamic" else r"$\gamma$"))
        ax.scatter(np.full(len(vals), i), vals, s=14, color="black", zorder=3)
    ax.set_xticks(range(len(variants))); ax.set_xticklabels(variants)
    ax.set_ylabel(r"$\bar\mu = E[\langle k_t, b_t\odot k_t\rangle]$")
    ax.set_title("(b) learned erase rate vs readout (Prop. 3.10)")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8, frameon=False)

    # (c) row energy
    ax = axes[1, 0]
    for i, v in enumerate(variants):
        mt, sdt, _ = stat(v, lambda r: r["row_energy_terminal"])
        mm, sdm, _ = stat(v, lambda r: r["row_energy_mean"])
        ax.bar(i - 0.18, mt, 0.34, yerr=sdt, capsize=2, color=colors[v], alpha=0.95,
               label="terminal" if i == 0 else None)
        ax.bar(i + 0.18, mm, 0.34, yerr=sdm, capsize=2, color=colors[v], alpha=0.45,
               label="time-mean" if i == 0 else None)
    ax.set_xticks(range(len(variants))); ax.set_xticklabels(variants)
    ax.set_ylabel(r"row energy $\bar m$")
    ax.set_title("(c) state row energy (dark: terminal, light: time-mean)")
    ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8, frameon=False)

    # (d) learned gamma vs row RMS, with fitted power law
    ax = axes[1, 1]
    for v in variants:
        for r in results["variants"][v]["per_seed"]:
            if "gamma" not in r:
                continue
            rho = np.sqrt(np.array(r["m_row"]))
            gam = np.array(r["gamma"])
            ax.scatter(rho, gam, s=10, alpha=0.5, color=colors[v])
    for v in variants:
        ps = [r.get("p_fit", float("nan"))
              for r in results["variants"][v]["per_seed"] if "gamma" in r]
        if ps:
            ax.plot([], [], " ", label=f"{v}: p* = {np.nanmean(ps):.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"row RMS $\rho_j$")
    ax.set_ylabel(r"learned readout gain $\gamma_j$")
    ax.set_title("(d) learned gain vs row energy (slope = $-p^*$)")
    ax.grid(alpha=0.25, which="both"); ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", type=str, default="unit,static,dynamic")
    ap.add_argument("--n-seeds", type=int, default=6)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval-seqs", type=int, default=256)
    ap.add_argument("--peak-lr", type=float, default=4e-3)
    ap.add_argument("--min-lr", type=float, default=8e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed-base", type=int, default=2026)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--fresh-every", type=int, default=5)
    ap.add_argument("--out", type=str, default="learned_mar.json")
    ap.add_argument("--fig", type=str, default="")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    variants = args.variants.split(",")
    seeds = list(range(args.seed_base, args.seed_base + args.n_seeds))

    print(f"[data] train: {args.n_seeds} seeds x {args.batch} seqs", flush=True)
    data_train = stack_data([make_data(s, args.batch) for s in seeds])
    print(f"[data] eval: {args.n_seeds} seeds x {args.eval_seqs} seqs", flush=True)
    data_eval = stack_data([make_data(s + 500_000, args.eval_seqs) for s in seeds])

    results = dict(
        config=dict(vars(args), torch=torch.__version__,
                    python=platform.python_version(),
                    hostname=platform.node(), protocol="Muir Appendix E.2",
                    approximations=[
                        "read keys sampled from the Zipf distribution restricted to already-written keys",
                        "subspace basis Q_m fixed (not re-drawn) across seeds and variants",
                        "read events with empty written-key history are converted to writes",
                    ]),
        variants={})
    for variant in variants:
        results["variants"][variant] = train_variant(variant, args, data_train, data_eval)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"[done] wrote {args.out}", flush=True)
    if args.fig:
        make_figure(results, args.fig)
        print(f"[done] wrote {args.fig}", flush=True)


if __name__ == "__main__":
    main()
