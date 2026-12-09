#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SpecWAM toy lab (thread specwam-2612.05210, run 2026-12-10-insync-specwam).

Faithful 2D reconstruction of the SpecWAM mechanism (arXiv 2612.05210) for
counterfactual probing.  Everything here maps 1:1 onto the paper's equations:

* Data   : action chunks A in R^{H x 2} (H=8 steps), conditioned on a context
           angle alpha.  Two regimes:
             - unimodal : one legal target per context (control; replicates the
               2026-10-08 toy-distillation premise check),
             - bimodal  : TWO legal targets per context (alpha +/- DELTA); their
               mean is NOT a legal action -- the task the 10-08 memory said is
               needed to make the "multi-step teacher = upper bound" premise
               checkable.
* Teacher: conditional flow-matching velocity MLP, Eq.(1) Euler with the
           paper's N=10, shift-5 sigma schedule, sigma in [0,1],
           A^sigma = (1-sigma)A + sigma E, velocity target E - A.
* Draft  : one-pass student reading ONLY the frozen conditioning features
           phi(c) (the toy's stand-in for the cached video KV "M": the draft
           never sees the noise E), distilled with the position-weighted
           SmoothL1 of Eq.(5) (w_i ~ 1 on the executed prefix, lambda=0.1 after).
* Arms   : speculative decoding Eq.(2) (FLASH-style: accept -> raw draft,
           reject -> 10-step teacher from pure noise) and draft-and-correct
           Eq.(3)/(6)/(7)/(8) (in-batch check-and-redraw, one batch-2 call).
* Score  : s = max_{i<R} RMS_J(Abar - Ahat)  (Eq.7; J = all dims here, the toy
           has no gripper channel), tau = percentile of calibration scores.

Abstractions (documented in README): no video backbone -> conditioning cache is
a frozen random-feature embedding phi(c) shared by teacher and draft; the draft
is an MLP rather than the teacher's last DiT block + LoRA; no gripper channel.
"""
import math
import zlib

import torch
import torch.nn.functional as F
from torch import nn

# --------------------------------------------------------------------------------------
# configuration (paper-faithful constants where they exist)
# --------------------------------------------------------------------------------------
CFG = dict(
    H=8, R=4,                    # chunk length / executed prefix
    dim=2,
    R_end=2.0,                   # target ring radius
    sigma_end=0.15,              # endpoint noise std
    sigma_path=0.035,            # smooth path-noise scale
    delta=0.4,                   # bimodal half-separation (radians)
    eps=0.5,                     # success tolerance around a legal target
    cond_dim=32,
    hidden=128,
    teacher_steps=10,            # paper: N = 10
    shift=5.0,                   # paper: shift 5 sigma schedule
    sig_chk=0.2, sig_r=0.8,      # paper: check / redraw noise levels
    lam=0.1,                     # Eq.5 tail weight
    teacher_train_steps=6000, teacher_batch=128, teacher_lr=2e-3,
    draft_epochs=10, draft_batch=16, draft_lr=5e-4,
    n_train_ctx=8000, n_calib=500, n_test=2000, n_ref=2000,
    seeds=[0, 1, 2],
    regimes=["unimodal", "bimodal"],
    m_list=[2, 4, 8, 16, 256],   # m-averaging premise check
    tau_percentiles=[25, 50, 75, 90],
)
RESULTS = None  # set by runners


def stream_seed(base, *parts):
    return zlib.crc32(".".join(map(str, (base, *parts))).encode()) & 0x7FFFFFFF


def gen(base, *parts):
    g = torch.Generator(device="cpu")
    g.manual_seed(stream_seed(base, *parts))
    return g


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------
def legal_targets(alpha, regime):
    """Legal chunk endpoints for context angle alpha. Returns (K,2) tensor."""
    if regime == "bimodal":
        betas = [alpha + CFG["delta"], alpha - CFG["delta"]]
    else:
        betas = [alpha]
    return torch.stack([CFG["R_end"] * torch.tensor([math.cos(b), math.sin(b)]) for b in betas])


def sample_chunk(alpha, g, regime):
    """One data chunk: smooth trajectory from a small start to a legal target."""
    H = CFG["H"]
    if regime == "bimodal":
        beta = alpha + CFG["delta"] * (1.0 if torch.rand((), generator=g) < 0.5 else -1.0)
    else:
        beta = alpha
    end = CFG["R_end"] * torch.stack([torch.cos(beta), torch.sin(beta)]) \
        + CFG["sigma_end"] * torch.randn(2, generator=g)
    start = 0.25 * torch.randn(2, generator=g)
    t = torch.linspace(0, 1, H)
    s = 3 * t**2 - 2 * t**3                                  # smoothstep profile
    pos = start.unsqueeze(0) + (end - start).unsqueeze(0) * s.unsqueeze(1)
    # smooth (integrated) path noise -- chunks are smooth, not jittery
    w = torch.randn(H, 2, generator=g) * CFG["sigma_path"]
    k = torch.tensor([0.25, 0.5, 0.25]).view(1, 1, 3).repeat(2, 1, 1)  # per-dim smooth
    w = F.conv1d(w.T.unsqueeze(0), k, padding=1, groups=2).squeeze(0).T
    w = F.conv1d(w.T.unsqueeze(0), k, padding=1, groups=2).squeeze(0).T
    return pos + w


def sample_contexts(n, g):
    return torch.rand(n, generator=g) * 2 * math.pi


# --------------------------------------------------------------------------------------
# conditioning features: the toy's stand-in for the cached video KV (M)
# --------------------------------------------------------------------------------------
class CondFeatures(nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = gen(seed, "cond")
        self.w1 = nn.Linear(2, 16)
        self.w2 = nn.Linear(16, CFG["cond_dim"])
        with torch.no_grad():
            self.w1.weight.copy_(torch.randn(self.w1.weight.shape, generator=g) * 1.5)
            self.w1.bias.copy_(torch.randn(16, generator=g))
            self.w2.weight.copy_(torch.randn(self.w2.weight.shape, generator=g) * 1.5)
            self.w2.bias.copy_(torch.randn(CFG["cond_dim"], generator=g))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, alpha):
        c = torch.stack([torch.cos(alpha), torch.sin(alpha)], -1)
        return torch.tanh(self.w2(torch.tanh(self.w1(c))))


# --------------------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------------------
class Teacher(nn.Module):
    """Conditional velocity field f(A^sigma, sigma ; M) -> E - A  (Eq.1)."""

    def __init__(self, seed):
        super().__init__()
        d_in = CFG["H"] * CFG["dim"] + 1 + CFG["cond_dim"]
        h = CFG["hidden"]
        self.net = nn.Sequential(
            nn.Linear(d_in, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, CFG["H"] * CFG["dim"]))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, a_flat, sigma, phi):
        x = torch.cat([a_flat, sigma.unsqueeze(-1), phi], -1)
        return self.net(x)


class Draft(nn.Module):
    """Cache-aware draft student: reads phi(c) only (never the noise E)."""

    def __init__(self):
        super().__init__()
        h = CFG["hidden"]
        self.net = nn.Sequential(
            nn.Linear(CFG["cond_dim"], h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, CFG["H"] * CFG["dim"]))

    def forward(self, phi):
        return self.net(phi).view(-1, CFG["H"], CFG["dim"])


def sigma_schedule():
    """Paper: N=10 Euler steps, shift 5.  Returns decreasing sigmas [1=s0 ... 0=sN]."""
    u = torch.arange(CFG["teacher_steps"] + 1, dtype=torch.float32) / CFG["teacher_steps"]
    sig = CFG["shift"] * u / (1.0 + (CFG["shift"] - 1.0) * u)   # 0 -> 1
    sig = torch.flip(sig, [0])                                   # 1 -> 0 (sampling order)
    sig[0] = 1.0
    sig[-1] = 0.0
    return sig


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------
def train_teacher(seed, regime):
    torch.manual_seed(stream_seed(seed, regime, "teacher"))
    g = gen(seed, regime, "teacher")
    cond = CondFeatures(stream_seed(seed, regime))
    model = Teacher(stream_seed(seed, regime))
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["teacher_lr"])
    for step in range(CFG["teacher_train_steps"]):
        alpha = sample_contexts(CFG["teacher_batch"], g)
        A = torch.stack([sample_chunk(a, g, regime) for a in alpha])
        E = torch.randn_like(A)
        sig = torch.rand(CFG["teacher_batch"], generator=g)
        A_sig = (1 - sig.view(-1, 1, 1)) * A + sig.view(-1, 1, 1) * E
        with torch.no_grad():
            phi = cond(alpha)
        v = model(A_sig.view(CFG["teacher_batch"], -1), sig, phi)
        loss = F.mse_loss(v, (E - A).view(CFG["teacher_batch"], -1))
        opt.zero_grad(); loss.backward(); opt.step()
    return model, cond


def euler_teacher(model, cond, alpha, E):
    """Full N-step Euler rollout from sigma=1 to 0 (Eq.1)."""
    sig = sigma_schedule()
    x = E.clone()
    for i in range(CFG["teacher_steps"]):
        s0, s1 = sig[i], sig[i + 1]
        phi = cond(alpha)
        v = model(x.view(len(x), -1), torch.full((len(x),), float(s0)), phi)
        x = x + (s1 - s0) * v.view_as(x)
    return x


def one_teacher_step(model, cond, alpha, X, sig):
    """Psi(X; sig) = X - sig * f(X, sig)  -- single Euler step to sigma=0 (Eq.3)."""
    phi = cond(alpha)
    v = model(X.view(len(X), -1), torch.full((len(X),), float(sig)), phi)
    return X - sig * v.view_as(X)


def train_draft(model, cond, seed, regime):
    """Eq.5: position-weighted SmoothL1 distillation on a FIXED offline label set
    (paper recipe: labels from one offline teacher pass, batch 16, 10 epochs)."""
    torch.manual_seed(stream_seed(seed, regime, "draft"))
    g = gen(seed, regime, "draft")
    draft = Draft()
    opt = torch.optim.AdamW(draft.parameters(), lr=CFG["draft_lr"])
    H, R, B = CFG["H"], CFG["R"], CFG["draft_batch"]
    w = torch.full((H,), CFG["lam"]); w[:R] = 1.0; w = w / w.sum()
    # offline label pass: (phi(c), teacher chunk) pairs, fresh noise per record
    n = CFG["n_train_ctx"]
    alpha_all = sample_contexts(n, g)
    with torch.no_grad():
        phi_all = cond(alpha_all)
        A_all = torch.empty(n, H, CFG["dim"])
        for i0 in range(0, n, 512):
            i1 = min(i0 + 512, n)
            E = torch.randn(i1 - i0, H, CFG["dim"], generator=g)
            A_all[i0:i1] = euler_teacher(model, cond, alpha_all[i0:i1], E)
    for step in range(CFG["draft_epochs"] * (n // B)):
        idx = torch.randint(0, n, (B,), generator=g)
        pred = draft(phi_all[idx])
        per_pos = F.smooth_l1_loss(pred, A_all[idx], reduction="none").mean(-1)
        loss = (per_pos * w.unsqueeze(0)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return draft


# --------------------------------------------------------------------------------------
# inference arms
# --------------------------------------------------------------------------------------
def score_s(Abar, Ahat):
    """Eq.7: s = max_{i<R} RMS_J(Abar - Ahat); J = all dims (no gripper in toy)."""
    diff = (Abar - Ahat)[:, :CFG["R"], :]                       # (n, R, 2)
    rms = diff.pow(2).mean(-1).sqrt()                            # (n, R)
    return rms.max(-1).values


def arm_outputs(model, cond, draft, alpha, E, tau, sig_chk=None, sig_r=None):
    """Evaluate every decoding arm for a batch of (context, noise) pairs.

    Returns dict arm -> (chunk, teacher_calls, accepted_flag).  All arms see the
    SAME (alpha, E) -- common random numbers, as in the paper's protocol.
    """
    sig_chk = CFG["sig_chk"] if sig_chk is None else sig_chk
    sig_r = CFG["sig_r"] if sig_r is None else sig_r
    n = len(alpha)
    phi = cond(alpha)
    Ahat = draft(phi)
    out = {}

    # --- teacher, 10 steps (Eq.1)
    out["teacher10"] = (euler_teacher(model, cond, alpha, E),
                        torch.full((n,), float(CFG["teacher_steps"])), None)
    # --- teacher, 1 step from pure noise
    out["teacher1"] = (one_teacher_step(model, cond, alpha, E, 1.0),
                       torch.ones(n), None)
    # --- draft only
    out["draft"] = (Ahat, torch.zeros(n), None)

    # --- speculative decoding (Eq.2, FLASH-style check by sigma_chk reconstruction)
    Achk = (1 - sig_chk) * Ahat + sig_chk * E
    Abar = one_teacher_step(model, cond, alpha, Achk, sig_chk)   # check call
    s = score_s(Abar, Ahat)
    acc = s <= tau
    fallback = euler_teacher(model, cond, alpha, E)              # rejected: full teacher
    spec_chunk = torch.where(acc.view(-1, 1, 1), Ahat, fallback)
    spec_calls = torch.where(acc, 1, 1 + CFG["teacher_steps"]).float()
    out["spec"] = (spec_chunk, spec_calls, acc.float())

    # --- draft-and-correct (Eq.3/6/7/8): ONE batch-2 teacher call
    Ar = (1 - sig_r) * Ahat + sig_r * E
    batch_in = torch.cat([Achk, Ar], 0).view(2 * n, -1)
    batch_sig = torch.cat([torch.full((n,), sig_chk), torch.full((n,), sig_r)])
    batch_phi = torch.cat([phi, phi], 0)
    v = model(batch_in, batch_sig, batch_phi).view(2 * n, CFG["H"], CFG["dim"])
    U_chk, U_r = v[:n], v[n:]
    Abar = Achk - sig_chk * U_chk                                # Eq.6
    Ared = Ar - sig_r * U_r                                      # redraw (Eq.8)
    s = score_s(Abar, Ahat)                                      # Eq.7
    exec_chunk = torch.where((s <= tau).view(-1, 1, 1), Abar, Ared)
    out["dac"] = (exec_chunk, torch.full((n,), 1.0), (s <= tau).float())
    out["_debug"] = dict(Ahat=Ahat, Abar=Abar, Ared=Ared, s=s,
                         accepted=(s <= tau).float())
    return out


def m_mean_chunks(model, cond, alpha, m, gstream, regime):
    """Mean of m independent teacher rollouts per context (premise check)."""
    acc = torch.zeros(len(alpha), CFG["H"], CFG["dim"])
    for k in range(m):
        Ek = torch.randn(len(alpha), CFG["H"], CFG["dim"],
                         generator=gen(gstream, "m", m, k))
        acc = acc + euler_teacher(model, cond, alpha, Ek)
    return acc / m


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def success_rate(chunks, alpha, regime):
    """Endpoint within eps of a legal target (vectorized)."""
    ends = chunks[:, -1, :]                                      # (n, 2)
    K = 2 if regime == "bimodal" else 1
    tg = torch.stack([legal_targets(float(a), regime) for a in alpha])  # (n, K, 2)
    d = (tg - ends.unsqueeze(1)).norm(dim=-1).min(dim=1).values  # (n,)
    return (d < CFG["eps"]).float().mean().item()


def sliced_w1(X, Y, n_proj=256, seed=0):
    """Sliced Wasserstein-1 between two chunk sets (flattened)."""
    X = X.view(len(X), -1); Y = Y.view(len(Y), -1)
    g = gen(seed, "w1")
    P = torch.randn(n_proj, X.shape[1], generator=g)
    P = P / P.norm(dim=1, keepdim=True)
    Xp = X @ P.T; Yp = Y @ P.T
    qs = torch.linspace(0.0, 1.0, 128)
    Xq = torch.quantile(Xp, qs, dim=0); Yq = torch.quantile(Yp, qs, dim=0)
    return (Xq - Yq).abs().mean().item()


def calibrate_tau(model, cond, draft, regime, seed, percentile=75):
    """tau_p = percentile of s over calibration rollouts executing the raw draft."""
    g = gen(seed, regime, "calib")
    alpha = sample_contexts(CFG["n_calib"], g)
    E = torch.randn(len(alpha), CFG["H"], CFG["dim"], generator=g)
    phi = cond(alpha)
    Ahat = draft(phi)
    Achk = (1 - CFG["sig_chk"]) * Ahat + CFG["sig_chk"] * E
    Abar = one_teacher_step(model, cond, alpha, Achk, CFG["sig_chk"])
    s = score_s(Abar, Ahat)
    return torch.quantile(s, percentile / 100.0).item(), s
