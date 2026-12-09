#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DaRo toy referee experiment (thread daro-2612.05783, run 2026-12-09-reembody-daro).

Question adjudicated on a 2D 8-mode Gaussian mixture with a class-conditional MLP
flow-matching model: can the data-derived "distribution corridor" signal (DaRo)
recover the few-step sampling gap as well as teacher-score distillation (DMD-style
score difference), against SFT / terminal-only / raw-latent / shuffled-target controls?

Setup mirrors the paper:
* base model = converged flow-matching net (the "teacher"); its 40-step Euler sampling
  is the multi-step upper bound;
* student init = the SAME weights sampled with the paper's 8-step schedule
  (sigmas 1, .95, .90, .83, .75, .64, .50, .30, 0 -- Appendix Table 4);
* corridor arm: per level k, energy distance (unbiased U-statistic, Eq. 9) between a
  frozen random-feature "Observer" token bag of N rollout states and M noised target
  samples, normalized by a c_dino-style calibration constant (official code logic),
  each level backpropagated only through its own Euler step (stop-gradient, Eq. 7);
* DMD arm: KL gradient approximated as (fake score - teacher score) on re-noised
  student outputs (paper Fig. 2a), fake score trained by DSM on student samples with
  a 200-step critic-style warmup (paper Appendix A.2 uses the same warmup device).

All arms see IDENTICAL per-step (class, data) draws (common random numbers) and the
same optimizer/lr/steps. Hardware: local CPU (AMD Ryzen 9 8945HS, 16 threads).
"""
import argparse
import copy
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# --------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------
CONFIG = dict(
    modes=8, radius=2.0, mode_std=0.35, dim=2,
    K=8, sigmas=[1.0, 0.95, 0.90, 0.83, 0.75, 0.64, 0.50, 0.30, 0.0],
    teacher_steps=40,
    hidden=128, obs_dim=16,
    n_rollout=64, m_teacher=64,          # paper uses N=M=4 with ~1.4k tokens/image; L=1 here, so
    steps=4000, lr=3e-4, grad_clip=1.0,  # we raise the bag size and lower lr to keep the ED gradient stable
    ema_decay=0.9995,                    # paper's ImageNet recipe (Appendix C)
    base_steps=16000, base_batch=256, base_lr=2e-3,
    dmd_fake_lr=2e-3, dmd_warmup=200, dmd_fake_batch=16,
    calib_reps=16,
    eval_per_class=256, eval_every=500, per_level_n=64,
    seeds=[0, 1, 2],
    arms=["daro", "daro_rawlatent", "dmd", "dmd_oracle", "sft", "terminal_only", "degenerate"],
)
CORRIDOR_ARMS = {"daro", "daro_rawlatent", "terminal_only", "degenerate"}
EVAL_NOISE_SEED, DATA_REF_SEED = 9999, 9998
ARM_LABEL = dict(daro="DaRo corridor", daro_rawlatent="raw-latent corridor", dmd="DMD score diff",
                 dmd_oracle="DMD oracle score", sft="SFT", terminal_only="terminal-only",
                 degenerate="shuffled targets")


def stream_seed(base, *parts):
    key = ".".join(map(str, (base, *parts)))
    return zlib.crc32(key.encode()) & 0x7FFFFFFF


def gen(base, *parts):
    g = torch.Generator(device="cpu")
    g.manual_seed(stream_seed(base, *parts))
    return g


# --------------------------------------------------------------------------------------
# data: 8-mode Gaussian mixture + analytic score
# --------------------------------------------------------------------------------------
class Mixture:
    def __init__(self, cfg):
        ang = torch.arange(cfg["modes"]) * (2 * math.pi / cfg["modes"])
        self.centers = torch.stack([cfg["radius"] * torch.cos(ang), cfg["radius"] * torch.sin(ang)], 1)
        self.s = float(cfg["mode_std"])
        self.modes = cfg["modes"]

    def sample(self, n, classes, g):
        if classes is None:
            classes = torch.randint(0, self.modes, (n,), generator=g)
        mu = self.centers[classes]
        return mu + self.s * torch.randn(n, 2, generator=g), classes

    def score(self, z, sigma, classes):
        """Analytic conditional score of the sigma-noised class distribution."""
        if not torch.is_tensor(sigma):
            sigma = torch.tensor(float(sigma))
        if sigma.dim() == 0:
            sigma = sigma.view(1).expand(z.shape[0])
        a = 1.0 - sigma
        v = (a * a * self.s * self.s + sigma * sigma).unsqueeze(1)
        d = z - (a.unsqueeze(1) * self.centers[classes])
        return -d / v


# --------------------------------------------------------------------------------------
# model: class-conditional velocity MLP
# --------------------------------------------------------------------------------------
class VelocityMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg["modes"]
        self.net = nn.Sequential(
            nn.Linear(3 + m, cfg["hidden"]), nn.SiLU(),
            nn.Linear(cfg["hidden"], cfg["hidden"]), nn.SiLU(),
            nn.Linear(cfg["hidden"], cfg["hidden"]), nn.SiLU(),
            nn.Linear(cfg["hidden"], 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("eye", torch.eye(m))

    def forward(self, z, sigma, classes):
        if not torch.is_tensor(sigma):
            sigma = torch.full((z.shape[0],), float(sigma))
        elif sigma.dim() == 0:
            sigma = sigma.expand(z.shape[0])
        return self.net(torch.cat([z, sigma.unsqueeze(1), self.eye[classes]], 1))


def transition(model, s, classes, s_from, s_to):
    return s + (s_to - s_from) * model(s, s_from, classes)


def rollout(model, z0, classes, sigmas, detach_between=False):
    """Returns [s_0..s_K]; states[k] lives at noise level sigmas[k]."""
    states, s = [z0], z0
    for k in range(len(sigmas) - 1):
        prev = s.detach() if detach_between else s
        s = transition(model, prev, classes, sigmas[k], sigmas[k + 1])
        states.append(s)
    return states


def score_from_v(v, z, sigma):
    """Flow-matching velocity -> score:  score = -((1-sigma)*v + z)/sigma."""
    sig = torch.as_tensor(sigma, dtype=v.dtype, device=v.device)
    if sig.dim() == 0:
        sig = sig.view(1, 1)
    elif sig.dim() == 1:
        sig = sig.unsqueeze(1)
    return -(((1.0 - sig) * v + z) / sig)


# --------------------------------------------------------------------------------------
# energy distance (mirrors code/daro-probe observers.py)
# --------------------------------------------------------------------------------------
def pairwise_distance(x, y, eps=1e-12):
    x32, y32 = x.float(), y.float()
    sq = x32.square().sum(1)[:, None] + y32.square().sum(1)[None, :] - 2.0 * (x32 @ y32.T)
    return (sq.clamp_min(0.0) + eps).sqrt()


def energy_distance(x, y):
    """Unbiased U-statistic: 2E|X-Y| - E|X-X'| - E|Y-Y'| (diagonals excluded)."""
    n, m = x.shape[0], y.shape[0]
    dxy = pairwise_distance(x, y).mean()
    dxx, dyy = pairwise_distance(x, x), pairwise_distance(y, y)
    dxx = (dxx.sum() - dxx.diagonal().sum()) / (n * (n - 1))
    dyy = (dyy.sum() - dyy.diagonal().sum()) / (m * (m - 1))
    return 2.0 * dxy - dxx - dyy


class Observer:
    """Frozen random ReLU features, L2-normalized -- the toy stand-in for DINOv2 block 6."""

    def __init__(self, cfg, seed):
        g = gen(seed, "observer")
        self.W = torch.randn(cfg["obs_dim"], cfg["dim"], generator=g)
        self.b = torch.randn(cfg["obs_dim"], generator=g)

    def __call__(self, z):
        return F.normalize(F.relu(z @ self.W.T + self.b), dim=-1)


def calibrate_c_dino(model, mixer, phi, cfg, seed):
    """Official two-fold half-vs-half calibration at sigma=0 (observers.py calibration_terms/set_normalisers)."""
    g = gen(seed, "calib")
    ds, dh = [], []
    for rep in range(cfg["calib_reps"]):
        c = rep % cfg["modes"]
        z0 = torch.randn(4, 2, generator=g)
        with torch.no_grad():
            stud = rollout(model, z0, torch.full((4,), c), cfg["sigmas"])[-1]
        teach, _ = mixer.sample(4, torch.full((4,), c), g)
        for ref, hold in (((0, 1), (2, 3)), ((2, 3), (0, 1))):
            ds.append(float(energy_distance(phi(stud[list(ref)]), phi(teach[list(ref)]))))
            dh.append(float(energy_distance(phi(teach[list(hold)]), phi(teach[list(ref)]))))
    d_s, d_h = float(np.mean(ds)), float(np.mean(dh))
    return dict(d_s=d_s, d_h=d_h, c_dino=max(d_s - d_h, 0.1 * d_s, 1e-8))


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def sliced_w1(x, y, n_proj=64, seed=0):
    X = x.detach().numpy() if torch.is_tensor(x) else np.asarray(x)
    Y = y.detach().numpy() if torch.is_tensor(y) else np.asarray(y)
    rng = np.random.default_rng(stream_seed(seed, "proj"))
    theta = rng.normal(size=(n_proj, X.shape[1]))
    theta /= np.linalg.norm(theta, axis=1, keepdims=True)
    qs = np.linspace(0.0, 1.0, 256)
    qx = np.quantile(X @ theta.T, qs, axis=0)
    qy = np.quantile(Y @ theta.T, qs, axis=0)
    return float(np.abs(qx - qy).mean())


def mmd_rbf(x, y):
    X = x.detach().numpy() if torch.is_tensor(x) else np.asarray(x)
    Y = y.detach().numpy() if torch.is_tensor(y) else np.asarray(y)
    Z = np.vstack([X, Y])
    sq = (Z ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)
    np.fill_diagonal(d2, 0.0)
    med = np.median(d2[d2 > 1e-12])
    k = np.exp(-d2 / max(med, 1e-12))
    n, m = len(X), len(Y)
    kxx = k[:n, :n].sum() - np.trace(k[:n, :n])
    kyy = k[n:, n:].sum() - np.trace(k[n:, n:])
    kxy = k[:n, n:].sum()
    return float(kxx / (n * (n - 1)) + kyy / (m * (m - 1)) - 2.0 * kxy / (n * m))


def evaluate(model, mixer, cfg, eval_z0, eval_classes, data_ref, step, proj_seed=123):
    with torch.no_grad():
        samples = rollout(model, eval_z0, eval_classes, cfg["sigmas"])[-1]
    centers, s = mixer.centers, mixer.s
    d = ((samples.unsqueeze(1) - centers.unsqueeze(0)) ** 2).sum(-1)  # (n, modes)
    nearest = d.argmin(1)
    counts = torch.bincount(nearest, minlength=cfg["modes"]).float()
    tv = 0.5 * float((counts / counts.sum() - 1.0 / cfg["modes"]).abs().sum())
    std_ratios, mean_errs, divs = [], [], []
    for c in range(cfg["modes"]):
        xc = samples[eval_classes == c]
        std_ratios.append(float(xc.std(0).mean()) / s)
        mean_errs.append(float((xc.mean(0) - centers[c]).norm()))
        sub = xc[:128]
        if len(sub) > 1:
            dd = torch.cdist(sub, sub)
            divs.append(float(dd.sum() / (len(sub) * (len(sub) - 1))))
    return dict(step=step,
                w1=sliced_w1(samples, data_ref, seed=proj_seed),
                mmd=mmd_rbf(samples, data_ref),
                coverage=int(len(set(nearest.tolist()))),
                tv=tv,
                std_ratio_mean=float(np.mean(std_ratios)), std_ratio_min=float(np.min(std_ratios)),
                mean_err_mean=float(np.mean(mean_errs)), mean_err_max=float(np.max(mean_errs)),
                div=float(np.mean(divs)),
                n_collapse=int(sum(r < 0.15 for r in std_ratios)),
                _samples=samples)


def per_level_w1(model, mixer, cfg, seed):
    """Sliced-W1 between rollout states and same-level noised data, per corridor level (Fig. 7 analog)."""
    g = gen(seed, "perlevel")
    n, K = cfg["per_level_n"], cfg["K"]
    acc = np.zeros(K)
    with torch.no_grad():
        for c in range(cfg["modes"]):
            cls = torch.full((n,), c)
            z0 = torch.randn(n, 2, generator=g)
            states = rollout(model, z0, cls, cfg["sigmas"])
            for k in range(1, K + 1):
                y, _ = mixer.sample(n, cls, g)
                yk = (1.0 - cfg["sigmas"][k]) * y + cfg["sigmas"][k] * torch.randn(n, 2, generator=g)
                acc[k - 1] += sliced_w1(states[k], yk, seed=stream_seed(seed, c, k))
    return (acc / cfg["modes"]).tolist()


# --------------------------------------------------------------------------------------
# base model (= multi-step teacher) training
# --------------------------------------------------------------------------------------
def train_base(cfg, seed):
    torch.manual_seed(stream_seed(seed, "base-init"))
    model = VelocityMLP(cfg)
    mixer = Mixture(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["base_lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["base_steps"], eta_min=cfg["base_lr"] * 0.05)
    g = gen(seed, "base-data")
    loss = float("nan")
    for _ in range(cfg["base_steps"]):
        cls = torch.randint(0, cfg["modes"], (cfg["base_batch"],), generator=g)
        z0, _ = mixer.sample(cfg["base_batch"], cls, g)
        sig = torch.rand(cfg["base_batch"], generator=g)
        eps = torch.randn(cfg["base_batch"], 2, generator=g)
        zs = (1.0 - sig).unsqueeze(1) * z0 + sig.unsqueeze(1) * eps
        loss = F.mse_loss(model(zs, sig, cls), eps - z0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model, mixer, float(loss.detach())


# --------------------------------------------------------------------------------------
# stage: premise checks (headroom + teacher sanity)
# --------------------------------------------------------------------------------------
def premise(cfg, out_dir):
    rows = []
    for seed in cfg["seeds"]:
        base, mixer, base_loss = train_base(cfg, seed)
        base.requires_grad_(False)
        g_eval = gen(EVAL_NOISE_SEED)
        n = cfg["eval_per_class"] * cfg["modes"]
        eval_z0 = torch.randn(n, 2, generator=g_eval)
        eval_cls = torch.arange(cfg["modes"]).repeat_interleave(cfg["eval_per_class"])
        g_ref = gen(DATA_REF_SEED)
        data_ref, _ = mixer.sample(n, eval_cls, g_ref)
        teacher_sig = [1.0 - i / cfg["teacher_steps"] for i in range(cfg["teacher_steps"])] + [0.0]
        with torch.no_grad():
            teach = rollout(base, eval_z0, eval_cls, teacher_sig)[-1]
        init_metrics = evaluate(base, mixer, cfg, eval_z0, eval_cls, data_ref, 0)
        # teacher-40 metrics computed against data_ref using teacher samples
        t_samp = teach
        t_w1 = sliced_w1(t_samp, data_ref, seed=123)
        t_mmd = mmd_rbf(t_samp, data_ref)
        d = ((t_samp.unsqueeze(1) - mixer.centers.unsqueeze(0)) ** 2).sum(-1).argmin(1)
        t_counts = torch.bincount(d, minlength=cfg["modes"]).float()
        t_cov, t_tv = int(len(set(d.tolist()))), 0.5 * float((t_counts / n - 1 / cfg["modes"]).abs().sum())
        t_std = float(np.mean([float(t_samp[eval_cls == c].std(0).mean()) / mixer.s for c in range(cfg["modes"])]))
        # paired displacement on identical noises
        disp = (teach - init_metrics["_samples"]).norm(dim=1)
        basin_agree = float((d == ((init_metrics["_samples"].unsqueeze(1) - mixer.centers.unsqueeze(0)) ** 2).sum(-1).argmin(1)).float().mean())
        # bootstrap CI on the W1 gap
        rng = np.random.default_rng(7)
        gaps = []
        x1, x2 = init_metrics["_samples"].numpy(), t_samp.numpy()
        dr = data_ref.numpy()
        for _ in range(500):
            idx = rng.integers(0, n, n)
            gaps.append(sliced_w1(x1[idx], dr[idx], seed=1) - sliced_w1(x2[idx], dr[idx], seed=1))
        # score validation vs analytic (all sigma draws, and restricted to the mid range the DMD arm uses)
        g_s = gen(seed, "scoreval")
        zz = torch.randn(256, 2, generator=g_s) * 2.0
        cc = torch.randint(0, cfg["modes"], (256,), generator=g_s)
        ss = torch.rand(256, generator=g_s).clamp(0.02, 0.98)
        with torch.no_grad():
            s_model = score_from_v(base(zz, ss, cc), zz, ss)
        s_true = mixer.score(zz, ss, cc)
        rel = float((s_model - s_true).norm() / s_true.norm())
        g_s2 = gen(seed, "scoreval-mid")
        zz2 = torch.randn(256, 2, generator=g_s2) * 2.0
        cc2 = torch.randint(0, cfg["modes"], (256,), generator=g_s2)
        ss2 = torch.rand(256, generator=g_s2).clamp(0.2, 0.8)
        with torch.no_grad():
            s_model2 = score_from_v(base(zz2, ss2, cc2), zz2, ss2)
        s_true2 = mixer.score(zz2, ss2, cc2)
        rel_mid = float((s_model2 - s_true2).norm() / s_true2.norm())
        # two-independent-data-draws W1 floor (sampling noise reference for teacher W1)
        data_ref2, _ = mixer.sample(n, eval_cls, gen(DATA_REF_SEED + 1))
        w1_floor = sliced_w1(data_ref, data_ref2, seed=123)
        # per-level alignment of the 8-step init
        lvl = per_level_w1(base, mixer, cfg, seed)
        rows.append(dict(
            seed=seed, base_loss=base_loss,
            teacher40=dict(w1=t_w1, mmd=t_mmd, coverage=t_cov, tv=t_tv, std_ratio=t_std),
            init8={k: v for k, v in init_metrics.items() if not k.startswith("_")},
            gap_w1=init_metrics["w1"] - t_w1,
            gap_w1_ci=[float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))],
            w1_floor=float(w1_floor),
            displacement=dict(mean=float(disp.mean()), median=float(disp.median()), p90=float(disp.quantile(0.9)),
                              basin_agree=basin_agree),
            score_val_rel_err=rel, score_val_rel_err_mid=rel_mid,
            per_level_w1_init=lvl,
        ))
        print(f"[premise] seed {seed}: teacher W1={t_w1:.4f} (floor {float(w1_floor):.4f}) cov={t_cov} | "
              f"init8 W1={init_metrics['w1']:.4f} cov={init_metrics['coverage']} "
              f"std_ratio={init_metrics['std_ratio_mean']:.3f} | disp mean={float(disp.mean()):.3f} "
              f"basin_agree={basin_agree:.3f} | score rel err all={rel:.3f} mid={rel_mid:.3f}", flush=True)
    (out_dir / "premise.json").write_text(json.dumps(rows, indent=2))
    return rows


# --------------------------------------------------------------------------------------
# stage: ED estimator validation + collapse discriminability (Tab. 5 analog)
# --------------------------------------------------------------------------------------
def ed_validation(cfg, out_dir):
    def pop_ed(p_mean, p_std, q_mean, q_std, n=1_000_000):
        g = np.random.default_rng(11)
        dxy = np.linalg.norm(g.normal(p_mean, p_std, (n, 2)) - g.normal(q_mean, q_std, (n, 2)), axis=1).mean()
        dxx = np.linalg.norm(g.normal(p_mean, p_std, (n, 2)) - g.normal(p_mean, p_std, (n, 2)), axis=1).mean()
        dyy = np.linalg.norm(g.normal(q_mean, q_std, (n, 2)) - g.normal(q_mean, q_std, (n, 2)), axis=1).mean()
        return 2 * dxy - dxx - dyy

    specs = (("same N(0,I)", 0.0, 1.0), ("shift N([.5,.5],I)", 0.5, 1.0), ("scale N(0,1.5^2 I)", 0.0, 1.5))
    cases = []
    for name, qm, qs in specs:
        vals = []
        for r in range(200):
            g = gen(r, "edval", name)
            x = torch.randn(64, 2, generator=g)
            y = torch.randn(64, 2, generator=g) * qs + torch.tensor([qm, qm])
            vals.append(float(energy_distance(x, y)))
        pop = 0.0 if qm == 0.0 and qs == 1.0 else pop_ed(0.0, 1.0, qm, qs)
        cases.append(dict(case=name, ed_hat_mean=float(np.mean(vals)), ed_hat_std=float(np.std(vals)),
                          ed_pop_mc=float(pop), bias=float(np.mean(vals) - pop), n_reps=200))
        print(f"[edval] {name}: ED_hat={np.mean(vals):.5f}±{np.std(vals):.5f} pop={pop:.5f} bias={np.mean(vals)-pop:.5f}", flush=True)

    # Tab.5 analog: does raw-latent ED rank a collapsed model closer to the references than the init?
    disc = []
    for seed in [0]:
        base, mixer, _ = train_base(cfg, seed)
        g = gen(EVAL_NOISE_SEED)
        n = cfg["eval_per_class"] * cfg["modes"]
        eval_z0 = torch.randn(n, 2, generator=g)
        eval_cls = torch.arange(cfg["modes"]).repeat_interleave(cfg["eval_per_class"])
        data_ref, _ = mixer.sample(n, eval_cls, gen(DATA_REF_SEED))
        with torch.no_grad():
            init8 = rollout(base, eval_z0, eval_cls, cfg["sigmas"])[-1]
        collapsed = mixer.centers.mean(0).repeat(n, 1) + 0.05 * torch.randn(n, 2, generator=g)
        shrunken = mixer.centers[eval_cls] + 0.3 * mixer.s * torch.randn(n, 2, generator=g)  # blur/washout-like
        for obs_name, phi in (("raw-latent", lambda z: z), ("random-observer", Observer(cfg, seed))):
            e_init = float(energy_distance(phi(init8), phi(data_ref)))
            e_coll = float(energy_distance(phi(collapsed), phi(data_ref)))
            e_shr = float(energy_distance(phi(shrunken), phi(data_ref)))
            disc.append(dict(observer=obs_name, ed_init=e_init, ed_collapsed=e_coll, ed_shrunken=e_shr,
                             ranks_collapsed_closer=bool(e_coll < e_init),
                             ranks_shrunken_closer=bool(e_shr < e_init)))
            print(f"[disc] {obs_name}: ED(init)={e_init:.5f} ED(collapsed)={e_coll:.5f} "
                  f"ED(shrunken)={e_shr:.5f} -> collapsed/shrunken ranked closer: "
                  f"{e_coll < e_init}/{e_shr < e_init}", flush=True)
    (out_dir / "calibration.json").write_text(json.dumps(dict(ed_cases=cases, collapse_discriminability=disc), indent=2))
    return cases, disc


# --------------------------------------------------------------------------------------
# stage: the six arms
# --------------------------------------------------------------------------------------
def train_arm(arm, exp_seed, base, mixer, cfg, eval_z0, eval_cls, data_ref):
    torch.manual_seed(stream_seed(exp_seed, "arm", arm))
    model = copy.deepcopy(base)
    model.requires_grad_(True)
    ema = copy.deepcopy(model)
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    gdata = gen(exp_seed, "data")          # shared (class, data) stream -- paired across arms
    gtarg = gen(exp_seed, "targ")          # corridor target-noise stream -- paired across corridor arms
    groll = gen(exp_seed, "roll")          # rollout initial-noise stream -- paired across rollout arms
    gperm = gen(exp_seed, "permdata")      # degenerate-arm wrong-class targets (intentionally unpaired)
    phi = (lambda z: z) if arm == "daro_rawlatent" else Observer(cfg, exp_seed)
    calib = calibrate_c_dino(model, mixer, phi, cfg, exp_seed) if arm in CORRIDOR_ARMS else None
    c_dino = calib["c_dino"] if calib else 1.0
    fake, opt_fake = None, None
    if arm in ("dmd", "dmd_oracle"):
        torch.manual_seed(stream_seed(exp_seed, "arm", arm, "fake"))
        fake = VelocityMLP(cfg)
        opt_fake = torch.optim.AdamW(fake.parameters(), lr=cfg["dmd_fake_lr"])
    perm_rng = np.random.default_rng(stream_seed(exp_seed, "perm"))
    N, M, K, sig = cfg["n_rollout"], cfg["m_teacher"], cfg["K"], cfg["sigmas"]
    curves, losses = [], []
    t0 = time.time()

    def full_eval(step, net):
        m = evaluate(net, mixer, cfg, eval_z0, eval_cls, data_ref, step)
        return {k: v for k, v in m.items() if k != "_samples"}

    def ema_update():
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.mul_(cfg["ema_decay"]).add_(p.detach(), alpha=1.0 - cfg["ema_decay"])

    curves.append(full_eval(0, ema))
    for step in range(1, cfg["steps"] + 1):
        c = int(torch.randint(0, cfg["modes"], (1,), generator=gdata))
        cls_n = torch.full((N,), c)
        cls_m = torch.full((M,), c)
        z0, _ = mixer.sample(M, cls_m, gdata)   # shared data draw
        opt.zero_grad()
        step_loss = float("nan")

        if arm in CORRIDOR_ARMS:
            tcls = c
            if arm == "degenerate":
                perm = perm_rng.permutation(cfg["modes"])
                tcls = int(perm[c])
            if arm == "degenerate":
                zt, _ = mixer.sample(M, torch.full((M,), tcls), gperm)  # wrong-class targets by design
            else:
                zt = z0                                                  # shared data draw = corridor target
            eps0 = torch.randn(N, 2, generator=groll)
            s = eps0
            if arm == "terminal_only":
                for k in range(K):
                    s = transition(model, s, cls_n, sig[k], sig[k + 1])
                loss = energy_distance(phi(s), phi(z0).detach()) / c_dino
                loss.backward()
                step_loss = float(loss.detach())
            else:
                for k in range(K):
                    s = transition(model, s.detach(), cls_n, sig[k], sig[k + 1])
                    noise_t = torch.randn(M, 2, generator=gtarg)
                    yk = (1.0 - sig[k + 1]) * zt + sig[k + 1] * noise_t
                    loss_k = energy_distance(phi(s), phi(yk).detach()) / c_dino / K
                    loss_k.backward()
                    step_loss = 0.0 if not np.isfinite(step_loss) else step_loss
                    step_loss += float(loss_k.detach())
        elif arm == "sft":
            zr = z0.repeat_interleave(4, 0)
            cr = torch.full((len(zr),), c)
            sig_s = torch.rand(len(zr), generator=gtarg)
            eps = torch.randn(len(zr), 2, generator=gtarg)
            zs = (1.0 - sig_s).unsqueeze(1) * zr + sig_s.unsqueeze(1) * eps
            loss = F.mse_loss(model(zs, sig_s, cr), eps - zr)
            loss.backward()
            step_loss = float(loss)
        elif arm in ("dmd", "dmd_oracle"):
            # fake-score DSM update on student samples (critic-style warmup for the first steps)
            with torch.no_grad():
                xk = rollout(model, torch.randn(cfg["dmd_fake_batch"], 2, generator=groll),
                             torch.full((cfg["dmd_fake_batch"],), c), sig)[-1]
            sig_f = float(torch.rand((), generator=gtarg)) * 0.97 + 0.01
            eps_f = torch.randn(cfg["dmd_fake_batch"], 2, generator=gtarg)
            xf = (1.0 - sig_f) * xk + sig_f * eps_f
            loss_phi = F.mse_loss(fake(xf, sig_f, torch.full((cfg["dmd_fake_batch"],), c)), eps_f - xk)
            opt_fake.zero_grad()
            loss_phi.backward()
            opt_fake.step()
            step_loss = float(loss_phi.detach())
            if step > cfg["dmd_warmup"]:
                s = torch.randn(N, 2, generator=groll)
                for k in range(K):
                    s = transition(model, s, cls_n, sig[k], sig[k + 1])
                sp = float(torch.rand((), generator=gtarg)) * 0.96 + 0.02
                eps_p = torch.randn(N, 2, generator=gtarg)
                xp = (1.0 - sp) * s + sp * eps_p
                cp = torch.full((N,), c)
                s_real = (mixer.score(xp, sp, cp) if arm == "dmd_oracle"
                          else score_from_v(base(xp, sp, cp), xp, sp))
                d = score_from_v(fake(xp, sp, cp), xp, sp) - s_real
                surrogate = (1.0 - sp) * (s * d.detach()).sum() / N
                surrogate.backward()
                step_loss = float(surrogate.detach())
        if arm not in ("dmd", "dmd_oracle") or step > cfg["dmd_warmup"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            ema_update()
        losses.append(step_loss)
        if step % cfg["eval_every"] == 0:
            curves.append(full_eval(step, ema))
            print(f"  [{arm} s{exp_seed}] step {step}: loss={np.nanmean(losses[-cfg['eval_every']:] ):.4f} "
                  f"w1={curves[-1]['w1']:.4f} cov={curves[-1]['coverage']} std_ratio={curves[-1]['std_ratio_mean']:.3f}", flush=True)

    final = full_eval(cfg["steps"], ema)
    final_raw = full_eval(cfg["steps"], model)
    curves.append(final)
    lvl = per_level_w1(ema, mixer, cfg, exp_seed)
    result = dict(arm=arm, seed=exp_seed, config=cfg, calibration=calib,
                  wall_seconds=time.time() - t0,
                  curves=[{k: v for k, v in cv.items()} for cv in curves],
                  final=final, final_raw_weights=final_raw, per_level_w1=lvl,
                  loss_tail=float(np.nanmean(losses[-100:])))
    samples = evaluate(ema, mixer, cfg, eval_z0, eval_cls, data_ref, cfg["steps"])["_samples"]
    return result, samples, model


def run_arms(cfg, out_dir, only_arms=None, only_seeds=None):
    arms = only_arms or cfg["arms"]
    seeds = only_seeds or cfg["seeds"]
    g_eval = gen(EVAL_NOISE_SEED)
    n = cfg["eval_per_class"] * cfg["modes"]
    eval_z0 = torch.randn(n, 2, generator=g_eval)
    eval_cls = torch.arange(cfg["modes"]).repeat_interleave(cfg["eval_per_class"])
    all_results, scatters = [], {}
    for seed in seeds:
        base, mixer, base_loss = train_base(cfg, seed)
        base.requires_grad_(False)
        data_ref, _ = mixer.sample(n, eval_cls, gen(DATA_REF_SEED))
        teacher_sig = [1.0 - i / cfg["teacher_steps"] for i in range(cfg["teacher_steps"])] + [0.0]
        with torch.no_grad():
            teach = rollout(base, eval_z0, eval_cls, teacher_sig)[-1]
        init8 = evaluate(base, mixer, cfg, eval_z0, eval_cls, data_ref, 0)
        scatters[f"data_seed{seed}"] = data_ref.numpy().astype(np.float32)
        scatters[f"teacher40_seed{seed}"] = teach.numpy().astype(np.float32)
        scatters[f"init8_seed{seed}"] = init8["_samples"].numpy().astype(np.float32)
        for arm in arms:
            res, samples, _ = train_arm(arm, seed, base, mixer, cfg, eval_z0, eval_cls, data_ref)
            all_results.append(res)
            if samples is not None:
                scatters[f"{arm}_seed{seed}"] = samples.numpy().astype(np.float32)
            print(f"[arm] {arm} seed {seed}: final W1={res['final']['w1']:.4f} "
                  f"coverage={res['final']['coverage']} std_ratio={res['final']['std_ratio_mean']:.3f} "
                  f"({res['wall_seconds']:.0f}s)", flush=True)
    for name, arr in scatters.items():
        np.save(out_dir / f"scatter_{name}.npy", arr)
    (out_dir / "arms_raw.json").write_text(json.dumps(all_results, indent=2))
    summarize(all_results, out_dir)
    return all_results


def summarize(results, out_dir):
    def agg(rs, key):
        vals = [r["final"][key] for r in rs]
        return dict(mean=float(np.mean(vals)), std=float(np.std(vals)), seeds=[r["seed"] for r in rs],
                    values=vals)
    by_arm = {}
    for arm in sorted({r["arm"] for r in results}):
        rs = [r for r in results if r["arm"] == arm]
        by_arm[arm] = dict(
            w1=agg(rs, "w1"), mmd=agg(rs, "mmd"), coverage=agg(rs, "coverage"), tv=agg(rs, "tv"),
            std_ratio=agg(rs, "std_ratio_mean"), mean_err=agg(rs, "mean_err_mean"),
            n_collapse=agg(rs, "n_collapse"), div=agg(rs, "div"),
            wall_seconds=float(np.mean([r["wall_seconds"] for r in rs])))
    # gap recovery vs (init -> teacher) needs premise numbers; computed in README from premise.json
    (out_dir / "final_summary.json").write_text(json.dumps(by_arm, indent=2))
    for arm, a in by_arm.items():
        print(f"[summary] {ARM_LABEL.get(arm, arm)}: W1={a['w1']['mean']:.4f}±{a['w1']['std']:.4f} "
              f"cov={a['coverage']['mean']:.1f} std_ratio={a['std_ratio']['mean']:.3f} "
              f"collapse={a['n_collapse']['mean']:.1f} ({a['wall_seconds']:.0f}s/arm)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["premise", "calib", "arms", "all"])
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = dict(CONFIG)
    if args.smoke:
        cfg.update(steps=80, eval_every=40, base_steps=1500, seeds=[0], calib_reps=4)
    if args.steps:
        cfg["steps"] = args.steps
    if args.seeds:
        cfg["seeds"] = args.seeds
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(
        dict(cfg=cfg, torch=torch.__version__, numpy=np.__version__,
             cpu=os_cpu(), started=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2))
    print(f"[config] steps={cfg['steps']} seeds={cfg['seeds']} arms={args.arms or cfg['arms']}", flush=True)
    if args.stage in ("premise", "all"):
        premise(cfg, out_dir)
    if args.stage in ("calib", "all"):
        ed_validation(cfg, out_dir)
    if args.stage in ("arms", "all"):
        run_arms(cfg, out_dir, only_arms=args.arms, only_seeds=args.seeds)
    print("[done]", flush=True)


def os_cpu():
    import os
    return dict(model=next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l), "?"),
                nproc=os.cpu_count())


if __name__ == "__main__":
    main()
