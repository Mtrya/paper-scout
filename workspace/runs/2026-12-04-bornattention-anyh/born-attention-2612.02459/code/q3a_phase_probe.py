#!/usr/bin/env python3
"""Q3a probe: does the U(1) phase invariance of Born attention carry
discriminative signal that real-valued scorers lack?

Task (mechanism isolation, tied to arXiv:2612.02459 Remark 3: "|.|^2 is
invariant to a global phase and sensitive to relative phase between channels.
The real squared dot product (q.k)^2 is sign-invariant and has no
interference."):

  - Codebook: M random complex unit vectors u_m in C^d (NOT orthogonalized).
  - Instance: L key tokens; token j carries code m_j and a random global
    phase nuisance K_j = e^{i phi_j} u_{m_j}; one token has the target code
    m*. Query Q = u_{m*}. The model must output which code is the target.
  - Nuisance condition: phi_j ~ U[0,2pi) random per token per instance.
  - Control condition: phi_j = 0 (task solvable by every scorer).

Mixers (same packed-real inputs, same RoPE convention where enabled):
  softmax   a_j ~ exp(<q,k>/sqrt(d_real))          (packed real, linear score)
  realdeg2  a_j ~ (<q,k>)^2                         (packed real, native form)
  born      a_j ~ |<q,k>|^2                         (complex channels)

Q3a-i: fixed identity projections, no training -- pure score-level test.
Q3a-ii: learned Wq/Wk/Wv + linear readout (torch, CPU), RoPE on, tiny model.

Verdict rules (pre-registered):
  - phase carries signal: Q3a-i born >> realdeg2/softmax under nuisance;
    Q3a-ii born reaches ~100% clearly faster / higher than real mixers.
  - no signal: Q3a-ii real mixers match born at similar budget.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

torch.manual_seed(0)


# ---------------------------------------------------------------- data

def make_codes(M, d, seed):
    g = np.random.default_rng(seed)
    z = (g.standard_normal((M, d)) + 1j * g.standard_normal((M, d))) / np.sqrt(2)
    return torch.tensor(z / np.linalg.norm(z, axis=1, keepdims=True), dtype=torch.complex64)


def make_batch(n, L, codes, nuisance, seed, d):
    """Returns packed-real keys (n,L,2d), query (n,2d), target code idx (n,),
    key codes (n,L). Query = target code without phase; keys carry the
    nuisance phase when enabled."""
    M = codes.shape[0]
    rng = np.random.default_rng(seed)
    m_star = rng.integers(0, M, size=n)
    m_keys = rng.integers(0, M, size=(n, L))
    pos = rng.integers(0, L, size=n)  # force the target code into one slot
    m_keys[np.arange(n), pos] = m_star
    phi = rng.uniform(0, 2 * np.pi, size=(n, L)) if nuisance else np.zeros((n, L))
    phase = torch.tensor(np.exp(1j * phi).astype(np.complex64))[..., None]
    cu = codes[m_keys] * phase  # (n,L,d) complex
    qu = codes[m_star]  # (n,d)
    kr = np.concatenate([cu.real, cu.imag], axis=-1)  # packed real
    qr = np.concatenate([qu.real, qu.imag], axis=-1)
    return (torch.tensor(kr, dtype=torch.float32), torch.tensor(qr, dtype=torch.float32),
            torch.tensor(m_star, dtype=torch.long), torch.tensor(m_keys, dtype=torch.long))


# ---------------------------------------------------------------- RoPE

def rope_freqs(d, theta_base=10000.0):
    return theta_base ** (-2.0 * torch.arange(d, dtype=torch.float32) / d)


def rope_packed(x, pos, freqs):
    """RoPE on packed-real rows: pair (c, c+d) rotates by pos*freqs[c]
    (packed-real image of the complex-diagonal R_p = diag(e^{i p theta_c}))."""
    n, L, two_d = x.shape
    d = two_d // 2
    ang = pos[:, :, None].float() * freqs[None, None, :]  # (n,L,d)
    c, s = torch.cos(ang), torch.sin(ang)
    re, im = x[..., :d], x[..., d:]
    return torch.cat([re * c - im * s, re * s + im * c], dim=-1)


def rope_complex(z, pos, freqs):
    """Complex-diagonal RoPE: channel c multiplied by e^{i pos theta_c}."""
    ang = pos[:, :, None].float() * freqs[None, None, :]
    return z * torch.exp(1j * ang).to(z.dtype)


# ---------------------------------------------------------------- mixers

def scores_softmax(q, k, d_real):
    return torch.exp((q @ k.transpose(-1, -2)) / np.sqrt(d_real))


def scores_realdeg2(q, k, d_real=None):
    return (q @ k.transpose(-1, -2)) ** 2


def scores_born(qc, kc, d_real=None):
    # <q,k> = sum_c q_c conj(k_c); |.|^2  (q: (...,1,d), k: (...,L,d))
    return (qc @ kc.conj().transpose(-1, -2)).abs() ** 2


def norm_weights(s):
    return s / s.sum(dim=-1, keepdim=True).clamp_min(1e-30)


# ---------------------------------------------------------------- Q3a-i

def fixed_probe(n, L, codes, nuisance, rope, seed):
    d = codes.shape[1]
    d_real = 2 * d
    kr, qr, m_star, m_keys = make_batch(n, L, codes, nuisance, seed, d)
    freqs = rope_freqs(d)
    out = {}
    weights = {}
    # softmax / realdeg2 on packed real
    q, k = qr.unsqueeze(1), kr
    if rope:
        posk = torch.arange(L)[None, :].expand(n, L)
        posq = torch.full((n, 1), float(L))
        k = rope_packed(k, posk, freqs)
        q = rope_packed(q, posq, freqs)
    for name, fn in [("softmax", scores_softmax), ("realdeg2", scores_realdeg2)]:
        a = norm_weights(fn(q, k, d_real)).squeeze(1)  # (n,L)
        weights[name] = a
        pred = m_keys.gather(1, a.argmax(dim=1, keepdim=True))[:, 0]
        out[name] = (pred == m_star).float().mean().item()
    # born on complex view
    qc = torch.complex(qr[..., :d], qr[..., d:]).unsqueeze(1)
    kc = torch.complex(kr[..., :d], kr[..., d:])
    if rope:
        posk = torch.arange(L)[None, :].expand(n, L)
        posq = torch.full((n, 1), float(L))
        kc = rope_complex(kc, posk, freqs)
        qc = rope_complex(qc, posq, freqs)
    a = norm_weights(scores_born(qc, kc)).squeeze(1)
    weights["born"] = a
    pred = m_keys.gather(1, a.argmax(dim=1, keepdim=True))[:, 0]
    out["born"] = (pred == m_star).float().mean().item()
    # mean normalized weight mass on target-code tokens (secondary metric)
    on_target = (m_keys == m_star[:, None]).float()
    tw = {name: float((a * on_target).sum(-1).mean()) for name, a in weights.items()}
    return out, tw


# ---------------------------------------------------------------- Q3a-ii

class Mixer(torch.nn.Module):
    def __init__(self, name, d, d_real, d_v=32):
        super().__init__()
        self.name = name
        self.d, self.d_real = d, d_real
        if name == "born":
            self.wq = torch.nn.Parameter(torch.randn(d, d, dtype=torch.complex64) / d)
            self.wk = torch.nn.Parameter(torch.randn(d, d, dtype=torch.complex64) / d)
        else:
            self.wq = torch.nn.Parameter(torch.randn(d_real, d_real) / d_real)
            self.wk = torch.nn.Parameter(torch.randn(d_real, d_real) / d_real)
        self.wv = torch.nn.Parameter(torch.randn(d_real, d_v) / d_real)
        self.readout = torch.nn.Parameter(torch.randn(d_v, 8) / d_v)
        self.freqs = rope_freqs(d)

    def forward(self, kr, qr):
        n, L, _ = kr.shape
        posk = torch.arange(L)[None, :].expand(n, L)
        posq = torch.full((n, 1), float(L))
        if self.name == "born":
            kc = torch.complex(kr[..., :self.d], kr[..., self.d:])
            qc = torch.complex(qr[..., :self.d], qr[..., self.d:]).unsqueeze(1)
            kc = rope_complex(kc @ self.wk, posk, self.freqs)
            qc = rope_complex(qc @ self.wq, posq, self.freqs)
            a = norm_weights(scores_born(qc, kc))
        else:
            k = rope_packed(kr @ self.wk, posk, self.freqs)
            q = rope_packed(qr.unsqueeze(1) @ self.wq, posq, self.freqs)
            fn = scores_softmax if self.name == "softmax" else scores_realdeg2
            a = norm_weights(fn(q, k, self.d_real))
        v = kr @ self.wv  # real values from packed input
        o = a @ v  # (n, 1, d_v)
        return (o @ self.readout).squeeze(1)


def learned_probe(name, codes, nuisance, seed, epochs=600, n_train=3000, n_test=1000, L=16):
    torch.manual_seed(seed)
    np.random.seed(seed)
    d = codes.shape[1]
    d_real = 2 * d
    kr_tr, qr_tr, ms_tr, _ = make_batch(n_train, L, codes, nuisance, seed + 1, d)
    kr_te, qr_te, ms_te, _ = make_batch(n_test, L, codes, nuisance, seed + 2, d)
    model = Mixer(name, d, d_real)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    curve = []
    for ep in range(epochs + 1):
        if ep > 0:
            opt.zero_grad()
            loss = F.cross_entropy(model(kr_tr, qr_tr), ms_tr)
            loss.backward()
            opt.step()
        if ep % 50 == 0:
            with torch.no_grad():
                acc = (model(kr_te, qr_te).argmax(-1) == ms_te).float().mean().item()
            curve.append((ep, acc))
    return curve


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--M", type=int, default=8)
    ap.add_argument("--L", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    results = {"d": args.d, "M": args.M, "L": args.L}

    codes = make_codes(args.M, args.d, seed=123)

    # ---- Q3a-i: fixed projections, no training ----
    fixed = {}
    for nuisance in (True, False):
        for rope in (False, True):
            accs, tws = [], []
            for s in range(args.seeds):
                out, tw = fixed_probe(4000, args.L, codes, nuisance, rope, seed=100 + s)
                accs.append(out)
                tws.append(tw)
            key = f"nuisance={nuisance},rope={rope}"
            fixed[key] = {
                "acc_mean": {k: float(np.mean([a[k] for a in accs])) for k in accs[0]},
                "acc_std": {k: float(np.std([a[k] for a in accs])) for k in accs[0]},
                "target_weight": {k: float(np.mean([t[k] for t in tws])) for k in tws[0]},
            }
            print("fixed", key, fixed[key]["acc_mean"], flush=True)
    results["fixed"] = fixed

    # ---- Q3a-ii: learned projections + RoPE ----
    learned = {}
    for nuisance in (True, False):
        for name in ("softmax", "realdeg2", "born"):
            curves = [learned_probe(name, codes, nuisance, seed=200 + s) for s in range(args.seeds)]
            key = f"nuisance={nuisance}/{name}"
            learned[key] = {
                "epochs": curves[0][-1][0],
                "acc_mean": [float(np.mean([c[i][1] for c in curves])) for i in range(len(curves[0]))],
                "acc_std": [float(np.std([c[i][1] for c in curves])) for i in range(len(curves[0]))],
                "final": float(np.mean([c[-1][1] for c in curves])),
            }
            print("learned", key, "final", learned[key]["final"], flush=True)
    results["learned"] = learned

    with open(os.path.join(args.out, "q3a_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("saved", os.path.join(args.out, "q3a_results.json"))


if __name__ == "__main__":
    main()
