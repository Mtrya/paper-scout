"""Diagnose why the GLA-type layer fails on the retrieval task.

Step 1: can the same GLA layer learn a trivial copy task (target = previous
token)? If yes, the layer/gradients are fine and the failure is task-specific;
if no, the layer itself is broken.
Step 2: log per-parameter gradient norms on the retrieval task.
Step 3: ablate the readout normalization (y = Sq/(zq) vs y = Sq).

Run (workspace root):
  code/kla-env/bin/python runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/diag_gla.py
"""

import sys
from pathlib import Path

sys.path.insert(0, "code/kalman-linear-attention/src")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kla.layers.common import CausalConv1d, l2_norm

T = 96
VOCAB = 16
N_KEY = 8
D_MODEL = 64
D_STATE = 16
BATCH = 16
LR = 3e-3
SEED = 0


class GlaLayer(nn.Module):
    def __init__(self, d_model, d_state=16, expand=2.0, normalize=True):
        super().__init__()
        self.normalize = normalize
        self.d_inner = int(expand * d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        self.conv = CausalConv1d(self.d_inner, 4, "silu")
        self.k_proj = nn.Linear(self.d_inner, d_state)
        self.q_proj = nn.Linear(self.d_inner, d_state)
        self.g_proj = nn.Linear(self.d_inner, self.d_inner)
        nn.init.zeros_(self.g_proj.weight)
        nn.init.constant_(self.g_proj.bias, 4.0)
        self.lambda_skip = nn.Parameter(torch.tensor(-1.0))
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x):
        B, L, _ = x.shape
        z, gate = self.in_proj(x).chunk(2, dim=-1)
        z, _ = self.conv(z)
        residual = z
        k = l2_norm(self.k_proj(z)).float()
        q = l2_norm(self.q_proj(z)).float()
        g = torch.sigmoid(self.g_proj(z).float())
        v = z.float()
        S_st = z.new_zeros(B, self.d_inner, k.shape[-1])
        z_st = z.new_zeros(B, self.d_inner, k.shape[-1])
        ys = []
        for t in range(L):
            S_st = g[:, t].unsqueeze(-1) * S_st + v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(1)
            z_st = g[:, t].unsqueeze(-1) * z_st + k[:, t].unsqueeze(1)
            num = torch.einsum("bms,bs->bm", S_st, q[:, t])
            if self.normalize:
                den = torch.einsum("bms,bs->bm", z_st, q[:, t]).clamp_min(1e-6)
                num = num / den
            ys.append(num)
        y = torch.stack(ys, dim=1)
        y = y.to(x.dtype) + self.lambda_skip * residual
        y = y * F.silu(gate)
        return self.out_proj(y)


class TinyModel(nn.Module):
    def __init__(self, mixer="gla", normalize=True, n_out=VOCAB):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.layer = GlaLayer(D_MODEL, D_STATE, normalize=normalize)
        self.head = nn.Linear(D_MODEL, n_out)

    def forward(self, x):
        return self.head(self.layer(self.emb(x)))


def make_copy_batch(bs, gen):
    x = torch.from_numpy(gen.integers(0, VOCAB, size=(bs, T))).long()
    y = torch.full((bs, T), -100, dtype=torch.long)
    y[:, 1:] = x[:, :-1]
    return x, y


def make_retrieval_batch(bs, gen):
    x = torch.zeros(bs, T, dtype=torch.long)
    y = torch.full((bs, T), -100, dtype=torch.long)
    for b in range(bs):
        keys = gen.choice(8, size=6, replace=False)
        vals = gen.integers(0, 8, size=6)
        x[b, 0:12:2] = torch.from_numpy(keys)
        x[b, 1:12:2] = torch.from_numpy(vals)
        x[b, 12:44] = torch.from_numpy(gen.integers(8, 16, size=32))
        rew = gen.choice(6, size=3, replace=False)
        new_vals = (vals[rew] + gen.integers(1, 8, size=3)) % 8
        x[b, 44:50:2] = torch.from_numpy(keys[rew])
        x[b, 45:50:2] = torch.from_numpy(new_vals.astype(np.int64))
        x[b, 50:76] = torch.from_numpy(gen.integers(8, 16, size=26))
        latest = {k: v for k, v in zip(keys, vals)}
        for k, nv in zip(keys[rew], new_vals):
            latest[k] = nv
        qs = gen.choice(6, size=20, replace=True)
        x[b, 76:96] = torch.from_numpy(keys[qs])
        y[b, 76:96] = torch.from_numpy(np.array([latest[k] for k in keys[qs]], dtype=np.int64))
    return x, y


def train(name, model, batch_fn, steps=400):
    torch.manual_seed(SEED)
    gen = np.random.default_rng(SEED)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for it in range(steps):
        x, y = batch_fn(BATCH, gen)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        if it == 0:
            norms = {n: p.grad.norm().item() for n, p in model.named_parameters() if p.grad is not None}
            print(f"  [{name}] initial grad norms: " +
                  ", ".join(f"{k.split('.')[-1]}={v:.2e}" for k, v in list(norms.items())[:8]))
        opt.step()
        if (it + 1) % 100 == 0:
            print(f"  [{name}] step {it+1}: loss {loss.item():.4f}")
    return model


if __name__ == "__main__":
    print("== Step 1: GLA on copy task (target = previous token) ==")
    m = TinyModel(n_out=VOCAB)
    train("gla-copy", m, make_copy_batch, steps=400)
    gen = np.random.default_rng(7)
    x, y = make_copy_batch(64, gen)
    with torch.no_grad():
        acc = (m(x).argmax(-1)[:, 1:] == y[:, 1:]).float().mean().item()
    print(f"  copy-task token accuracy: {acc:.3f}")

    print("== Step 2: GLA on retrieval, without readout normalization ==")
    m2 = TinyModel(normalize=False)
    train("gla-retr-nonorm", m2, make_retrieval_batch, steps=400)

    print("== Step 3: GLA on retrieval, with normalization (reference) ==")
    m3 = TinyModel(normalize=True)
    train("gla-retr-norm", m3, make_retrieval_batch, steps=400)
