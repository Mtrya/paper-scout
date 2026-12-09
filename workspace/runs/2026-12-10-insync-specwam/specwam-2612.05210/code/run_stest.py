#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adversarial stress test of the check score s (Eq.7) and the sigma/tau choices.

Questions (phase-A 立项单 Q2 + mechanism checks):
 1. Does s rank drafts by "needs redraw"?  Construct two adversarial draft
    families at matched per-element RMS: type-L = smooth low-frequency offset
    (coherent velocity response -> large s), type-H = zero-mean step-to-step
    jitter (smooth velocity field barely responds -> small s).  Ground truth =
    which branch (correct Abar vs redraw Atilde) actually succeeds.
 2. Robot-dynamics filter: execute chunks through a 1st-order tracker
    (kappa<1 low-passes commands).  Does kappa<1 rescue type-H more than
    type-L?  (The "low-level dynamics filter high frequencies" defence.)
 3. sigma_chk x sigma_r grid at tau75 on the normal test set (Table-3 analog).
 4. Redraw from the draft itself vs from ANOTHER request's draft (paper: the
    redraw relies on the draft, not the noise level alone).
"""
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_flow import (CFG, CondFeatures, Draft, Teacher, arm_outputs, calibrate_tau,
                      euler_teacher, gen, one_teacher_step, sample_chunk,
                      sample_contexts, score_s, sliced_w1, stream_seed,
                      success_rate)

CK = Path(__file__).resolve().parents[4] / "code" / "specwam-toy-ckpt"
RES = Path(__file__).resolve().parent / "results"
H, D = CFG["H"], CFG["dim"]


def load(regime, seed):
    sd = torch.load(CK / f"{regime}_s{seed}.pt", weights_only=True)
    model = Teacher(stream_seed(seed, regime))
    cond = CondFeatures(stream_seed(seed, regime))
    draft = Draft()
    model.load_state_dict(sd["teacher"])
    cond.load_state_dict(sd["cond"])
    draft.load_state_dict(sd["draft"])
    for net in (model, cond, draft):
        for p in net.parameters():
            p.requires_grad_(False)
        net.eval()
    return model, cond, draft


def spearman(x, y):
    def rank(v):
        idx = v.argsort().argsort().float()
        return idx - idx.mean(), idx.std()
    rx, ry = rank(x), rank(y)
    return (rx[0] * ry[0]).mean().item() / (rx[1] * ry[1]).item()


def endpoint_err(chunks, alpha, regime):
    ends = chunks[:, -1, :]
    K = 2 if regime == "bimodal" else 1
    tg = torch.stack([torch.stack([CFG["R_end"] * torch.tensor([
        math.cos(a + s * CFG["delta"] * (regime == "bimodal")),
        math.sin(a + s * CFG["delta"] * (regime == "bimodal"))]) for s in ([1, -1] if regime == "bimodal" else [0])])
        for a in alpha])
    return (tg - ends.unsqueeze(1)).norm(dim=-1).min(dim=1).values


def tracked_endpoint(chunks, kappa):
    """1st-order joint tracker: x_0 = A[0]; x_{i+1} = x_i + kappa (A[i+1] - x_i)."""
    x = chunks[:, 0, :]
    for i in range(1, chunks.shape[1]):
        x = x + kappa * (chunks[:, i, :] - x)
    return x


def adv_population(model, cond, draft, regime, seed, n=800):
    """Drafts perturbed by low-freq (L) / high-freq (H) profiles at matched RMS."""
    g = gen(seed, regime, "stest")
    alpha = sample_contexts(n, g)
    E = torch.randn(n, H, D, generator=g)
    Ahat = draft(cond(alpha))
    t = torch.linspace(0, 1, H)
    g_low = 1.0 + 0.5 * t                       # constant + drift profile
    g_low = g_low / g_low.pow(2).mean().sqrt()
    trials, kinds = [Ahat], ["none"] * n
    for kind in ["L", "H"]:
        for delta in [0.1, 0.2, 0.4]:
            for sgn in [1.0, -1.0]:
                u = torch.randn(n, 2, generator=g)
                u = u / u.norm(dim=1, keepdim=True)
                if kind == "L":
                    prof = g_low.unsqueeze(0).repeat(n, 1)
                else:
                    prof = torch.where(torch.rand(n, H, generator=g) < 0.5, -1.0, 1.0)
                    prof = prof - prof.mean(1, keepdim=True)
                    prof = prof / (prof.pow(2).mean(1, keepdim=True).sqrt() + 1e-9)
                pert = delta * sgn * u.unsqueeze(1) * prof.unsqueeze(2)
                trials.append(Ahat + pert)
                kinds += [f"{kind}{delta}"] * n
    return alpha, E, torch.cat(trials), kinds


def branch_eval(model, cond, alpha, E, drafts):
    n = len(alpha)
    Achk = (1 - CFG["sig_chk"]) * drafts + CFG["sig_chk"] * E
    Ar = (1 - CFG["sig_r"]) * drafts + CFG["sig_r"] * E
    batch_in = torch.cat([Achk, Ar], 0).view(2 * n, -1)
    batch_sig = torch.cat([torch.full((n,), CFG["sig_chk"]), torch.full((n,), CFG["sig_r"])])
    phi = cond(alpha)
    v = model(batch_in, batch_sig, torch.cat([phi, phi], 0)).view(2 * n, H, D)
    Abar = Achk - CFG["sig_chk"] * v[:n]
    Ared = Ar - CFG["sig_r"] * v[n:]
    s = score_s(Abar, drafts)
    return Abar, Ared, s


def main():
    out = {}
    for regime in ["bimodal", "unimodal"]:
        model, cond, draft = load(regime, 0)
        tau75, _ = calibrate_tau(model, cond, draft, regime, 0, 75)
        alpha0, E0, drafts, kinds = adv_population(model, cond, draft, regime, 0)
        n_g = len(drafts) // len(alpha0)              # trial groups sharing (alpha, E)
        alpha, E = alpha0.repeat(n_g), E0.repeat(n_g, 1, 1)
        Abar, Ared, s = branch_eval(model, cond, alpha, E, drafts)
        kind_t = torch.tensor([0 if k == "none" else 1 if k.startswith("L") else 2 for k in kinds])
        err_bar = endpoint_err(Abar, alpha, regime)
        err_red = endpoint_err(Ared, alpha, regime)
        err_raw = endpoint_err(drafts, alpha, regime)
        redraw_needed = (err_red < err_bar) & (err_bar > CFG["eps"])          # Abar fails & Ared better
        accept_ok = err_bar <= err_red                                        # accepting was right
        dec = s <= tau75
        misaccept = (dec & ~accept_ok).float().mean().item()
        misreject = ((~dec) & accept_ok).float().mean().item()
        res = dict(
            tau75=tau75,
            spearman_s_errraw=spearman(s, err_raw),
            spearman_s_errbar=spearman(s, err_bar),
            misaccept=misaccept, misreject=misreject,
            frac_redraw_needed=redraw_needed.float().mean().item(),
        )
        for nm, mask in [("none", kind_t == 0), ("L", kind_t == 1), ("H", kind_t == 2)]:
            res[f"s_{nm}"] = s[mask].mean().item()
            res[f"errraw_{nm}"] = err_raw[mask].mean().item()
            res[f"errbar_{nm}"] = err_bar[mask].mean().item()
            res[f"succbar_{nm}"] = (err_bar[mask] < CFG["eps"]).float().mean().item()
            res[f"misacc_{nm}"] = (dec[mask] & ~accept_ok[mask]).float().sum().item()
            res[f"n_{nm}"] = int(mask.sum())
        # per (kind, delta) breakdown: s distribution vs true error
        kind_d = torch.tensor([0 if k == "none" else
                               1 + {"0.1": 0, "0.2": 1, "0.4": 2}[k[1:]] + (3 if k[0] == "H" else 0)
                               for k in kinds])
        labels = ["none", "L0.1", "L0.2", "L0.4", "H0.1", "H0.2", "H0.4"]
        breakdown = {}
        for gi, lbl in enumerate(labels):
            m = kind_d == gi
            breakdown[lbl] = dict(
                s_mean=s[m].mean().item(), s_q75=torch.quantile(s[m], 0.75).item(),
                s_max=s[m].max().item(),
                frac_above_tau=(s[m] > tau75).float().mean().item(),
                errraw_mean=err_raw[m].mean().item(),
                errbar_mean=err_bar[m].mean().item())
        res["breakdown"] = breakdown
        # dynamics filter: tracked-endpoint success of the ACCEPTED corrected chunks
        for kap in [1.0, 0.6]:
            tr = tracked_endpoint(Abar, kap)
            ends = tr
            K = 2 if regime == "bimodal" else 1
            tg = torch.stack([torch.stack([CFG["R_end"] * torch.tensor([
                math.cos(a + ss * CFG["delta"] * (regime == "bimodal")),
                math.sin(a + ss * CFG["delta"] * (regime == "bimodal"))])
                for ss in ([1, -1] if regime == "bimodal" else [0])]) for a in alpha])
            d = (tg - ends.unsqueeze(1)).norm(dim=-1).min(dim=1).values
            ok = d < CFG["eps"]
            res[f"track_kappa{kap}_succ_none"] = ok[kind_t == 0].float().mean().item()
            res[f"track_kappa{kap}_succ_L"] = ok[kind_t == 1].float().mean().item()
            res[f"track_kappa{kap}_succ_H"] = ok[kind_t == 2].float().mean().item()
        # scatter material for the s-vs-error figure (both regimes)
        import numpy as np
        np.save(RES / f"stest_{regime}_s.npy", s.numpy())
        np.save(RES / f"stest_{regime}_errraw.npy", err_raw.numpy())
        np.save(RES / f"stest_{regime}_kind.npy", kind_t.numpy())
        # ---- sigma_chk x sigma_r grid at tau75 on the normal test set
        g = gen(0, regime, "eval")
        at = sample_contexts(CFG["n_test"], g)
        Et = torch.randn(len(at), H, D, generator=g)
        grid = {}
        for sc in [0.1, 0.2, 0.4]:
            for sr in [0.6, 0.8, 1.0]:
                CFG["sig_chk"], CFG["sig_r"] = sc, sr
                tp, _ = calibrate_tau(model, cond, draft, regime, 0, 75)
                arms = arm_outputs(model, cond, draft, at, Et, tp)
                grid[f"{sc}_{sr}"] = dict(
                    success=success_rate(arms["dac"][0], at, regime),
                    accept=arms["dac"][2].mean().item())
        CFG["sig_chk"], CFG["sig_r"] = 0.2, 0.8
        res["sigma_grid"] = grid
        # ---- jitter (high-frequency energy) of one-step outputs vs teacher
        def hf(ch):
            return (ch[:, 1:, :] - ch[:, :-1, :]).pow(2).mean().item()
        sc, sr = CFG["sig_chk"], CFG["sig_r"]
        Achk = (1 - sc) * draft(cond(at)) + sc * Et
        Ar = (1 - sr) * draft(cond(at)) + sr * Et
        Ared = one_teacher_step(model, cond, at, Ar, sr)
        Abar_n = one_teacher_step(model, cond, at, Achk, sc)
        Anoise = one_teacher_step(model, cond, at, Et, 1.0)
        Atea = euler_teacher(model, cond, at, Et)
        res["hf_energy"] = dict(redraw_from_draft=hf(Ared), light_correction=hf(Abar_n),
                                one_step_from_noise=hf(Anoise), teacher10=hf(Atea))
        # ---- redraw from a FOREIGN draft (another request's draft, same noise)
        perm = torch.randperm(len(at), generator=gen(0, regime, "perm"))
        Ahat_f = draft(cond(at))[perm]
        Ar_f = (1 - sr) * Ahat_f + sr * Et
        Ared_f = one_teacher_step(model, cond, at, Ar_f, sr)
        s_own = score_s(Abar_n, draft(cond(at)))
        rej = s_own > tau75
        if rej.sum() > 0:
            res["redraw_foreign"] = dict(
                succ_own_rejected=success_rate(Ared[rej], at[rej], regime),
                succ_foreign_rejected=success_rate(Ared_f[rej], at[rej], regime),
                succ_own_all=success_rate(Ared, at, regime),
                succ_foreign_all=success_rate(Ared_f, at, regime),
                n_rejected=int(rej.sum()))
        out[regime] = res
        print(regime, json.dumps(res, default=float)[:600])
    (RES / "stest.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
