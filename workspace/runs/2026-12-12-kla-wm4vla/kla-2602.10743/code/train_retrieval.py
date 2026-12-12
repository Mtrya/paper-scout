"""Three-arm scaled-down training: KLA (learned p) vs KLA (p=0) vs GLA-type.

Task: in-context recall with conflicting re-writes (MQAR-lite + plasticity
probe). The state must bind key->value, OVERWRITE on conflict, and read out at
queries. Sequence layout (T=96, vocab: keys 0-7, values 0-7, noise 8-15):
  [0..11)   6 (key,value) pairs
  [12..44)  noise
  [44..50)  3 conflict re-writes (key repeated with a NEW value)
  [50..76)  noise
  [76..96)  20 query positions: key token; target = LATEST value of that key
Loss: cross-entropy at query positions only.

Arms share seed/data/schedule; only the mixer differs. State sizes matched at
M x S_k = 128 x 16 = 2048 (KLA also carries the same-size precision).

This is a scaled-down mechanistic comparison, NOT the paper's MAD protocol
(paper: d_model=128, effective state 2048, 750 epochs, 5 seeds; we run a
single layer at d_model=64, 1500 steps, 1 seed on CPU). Conclusions are
directional only.

Run (workspace root):
  code/kla-env/bin/python \
    runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/train_retrieval.py [--steps N] [--arms kla,kla_p0,gla]
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "code/kalman-linear-attention/src")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kla.configs import KLAConfig
from kla.layers.kla_layer import KLALayer
from kla.layers.common import CausalConv1d, l2_norm

ROOT = Path(".")
PKG = Path("runs/2026-12-12-kla-wm4vla/kla-2602.10743")
OUT_DIR = PKG / "code/results"
ASSET_DIR = Path("runs/2026-12-12-kla-wm4vla/assets")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ASSET_DIR.mkdir(parents=True, exist_ok=True)

T = 96
VOCAB = 16
N_KEY = 8
D_MODEL = 64
D_STATE = 16
BATCH = 16
LR = 3e-3
SEED = 0


# ---------------------------------------------------------------- data
def make_batch(bs, gen):
    x = torch.zeros(bs, T, dtype=torch.long)
    y = torch.full((bs, T), -100, dtype=torch.long)
    meta = []  # per-query: was the queried key rewritten?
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
        rewritten = set(keys[rew].tolist())
        latest = {k: v for k, v in zip(keys, vals)}
        for k, nv in zip(keys[rew], new_vals):
            latest[k] = nv
        qs = gen.choice(6, size=20, replace=True)
        x[b, 76:96] = torch.from_numpy(keys[qs])
        y[b, 76:96] = torch.from_numpy(np.array([latest[k] for k in keys[qs]], dtype=np.int64))
        meta.extend(bool(keys[q] in rewritten) for q in qs)
    return x, y, meta


# ---------------------------------------------------------------- mixers
class GlaLayer(nn.Module):
    """Minimal GLA-type mixer (KLA paper Eq.(4) + cumulative key-mass
    normalization): S_t = g_t*S_{t-1} + k_t v_t', z_t = g_t*z_{t-1} + k_t,
    y_t = (S_t q_t)/(z_t q_t). Data-dependent per-channel decay gate g_t.
    Same scaffolding as KLALayer (in_proj/conv/gate/lambda-skip/out_proj)."""

    def __init__(self, d_model, d_state=16, expand=2.0):
        super().__init__()
        self.d_inner = int(expand * d_model)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        self.conv = CausalConv1d(self.d_inner, 4, "silu")
        self.k_proj = nn.Linear(self.d_inner, d_state)
        self.q_proj = nn.Linear(self.d_inner, d_state)
        self.g_proj = nn.Linear(self.d_inner, self.d_inner)
        # Fair-start: sigmoid at default init gives g~0.5, which decays a pair
        # written at t=0 to ~1e-20 by the query phase -- the gate can never
        # learn to preserve memory from a dead gradient. Bias-init to g~0.982
        # (comparable to KLA's init a_bar = e^{-Delta}, Delta in [0.001,0.1])
        # and zero the weights so the gate starts input-independent.
        nn.init.zeros_(self.g_proj.weight)
        nn.init.constant_(self.g_proj.bias, 4.0)
        self.lambda_skip = nn.Parameter(torch.tensor(-1.0))
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x):
        B, L, _ = x.shape
        z, gate = self.in_proj(x).chunk(2, dim=-1)
        z, _ = self.conv(z)
        residual = z
        # Canonical normalized linear attention (Katharopoulos et al. 2020):
        # positive feature map phi(x)=elu(x)+1 on keys AND queries, so the
        # normalizer dot-product z.phi(q) is strictly positive. With signed
        # keys the ratio (S.q)/(z.q) crosses zero and explodes (see README).
        k = F.elu(self.k_proj(z).float()) + 1.0
        q = F.elu(self.q_proj(z).float()) + 1.0
        g = torch.sigmoid(self.g_proj(z).float())          # [B,L,M]
        v = z.float()                                       # value = z (conv rank)
        S_st = z.new_zeros(B, self.d_inner, k.shape[-1])
        z_st = z.new_zeros(B, self.d_inner, k.shape[-1])
        ys = []
        for t in range(L):
            S_st = g[:, t].unsqueeze(-1) * S_st + v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(1)
            z_st = g[:, t].unsqueeze(-1) * z_st + k[:, t].unsqueeze(1)
            num = torch.einsum("bms,bs->bm", S_st, q[:, t])
            den = torch.einsum("bms,bs->bm", z_st, q[:, t]).clamp_min(1e-6)
            ys.append(num / den)
        y = torch.stack(ys, dim=1)
        y = y.to(x.dtype) + self.lambda_skip * residual
        y = y * F.silu(gate)
        return self.out_proj(y)


class TinyModel(nn.Module):
    def __init__(self, mixer):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        if mixer == "gla":
            self.layer = GlaLayer(D_MODEL, D_STATE)
        else:
            cfg = KLAConfig(
                d_state=D_STATE,
                expand=2.0,
                backend="torch",
                scan_impl="doubling",
                process_noise_mode="learned" if mixer == "kla" else "zero",
                value_rank="conv",
                var_rank="auto",
                qk_norm=True,
                use_conv=True,
                use_gating=True,
                use_lambda_skip=True,
            )
            self.layer = KLALayer(D_MODEL, cfg)
        self.head = nn.Linear(D_MODEL, N_KEY)

    def forward(self, x):
        return self.head(self.layer(self.emb(x)))


# ---------------------------------------------------------------- train/eval
def evaluate(model, gen, n=256):
    model.eval()
    correct = {"rewritten": [0, 0], "clean": [0, 0]}
    with torch.no_grad():
        for _ in range(n // BATCH):
            x, y, meta = make_batch(BATCH, gen)
            logits = model(x)
            pred = logits[:, 76:96].argmax(-1)
            tgt = y[:, 76:96]
            ok = (pred == tgt).tolist()
            for i, m in enumerate(meta):
                key = "rewritten" if m else "clean"
                correct[key][0] += ok[i // 20][i % 20]
                correct[key][1] += 1
    model.train()
    return {k: c[0] / max(c[1], 1) for k, c in correct.items()}


def get_dynamics(model):
    """Extract learned (a_bar, p) from a KLA layer, averaged over (M,S)."""
    layer = model.layer
    a, p = layer._continuous_params()
    a_bar, p_bar = layer._discretize(F.softplus(layer.delta.float()) + 1e-7, a, p)
    return dict(
        a_bar_mean=a_bar.mean().item(), a_bar_min=a_bar.min().item(), a_bar_max=a_bar.max().item(),
        p_mean=p_bar.mean().item(), p_min=p_bar.min().item(), p_max=p_bar.max().item(),
        lam_star_mean=((1 - a_bar**2) / p_bar.clamp_min(1e-12)).mean().item(),
    )


def lambda_spectrum(model, gen):
    """SVD spectrum of the batch-averaged precision/state matrix (M x S)."""
    model.eval()
    x, _, _ = make_batch(BATCH, gen)
    with torch.no_grad():
        h = model.emb(x)
        layer = model.layer
        z, _ = layer.in_proj(h).chunk(2, dim=-1)
        z, _ = layer.conv(z)
        v, lam_v, k, q = layer._project_sensors(z)
        a_bar, p_bar = layer._compute_aq()
        _, _, st = layer._run_ssm(z, None)
        lam = st.lam.mean(0).double().cpu()      # [M,S] precision
        eta = st.eta.mean(0).double().cpu()
        mu = (st.eta / st.lam).mean(0).double().cpu()  # [M,S] mean state
    spec_lam = torch.linalg.svdvals(lam).numpy()
    spec_mu = torch.linalg.svdvals(mu).numpy()
    model.train()
    return spec_lam.tolist(), spec_mu.tolist()


def update_results_json(name, out):
    """Merge one arm's record into train_results.json incrementally."""
    path = OUT_DIR / "train_results.json"
    data = {}
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except Exception:
            data = {}
    data[name] = out
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def eval_only(name):
    """Load a trained model from results/ and re-run evaluation only."""
    torch.manual_seed(SEED)
    model = TinyModel(name)
    model.load_state_dict(torch.load(OUT_DIR / f"model_{name}.pt", weights_only=True))
    egen = np.random.default_rng(SEED + 1)
    acc = evaluate(model, egen)
    out = dict(arm=name, steps="loaded", train_time_s=0.0, final_loss=None, acc=acc, losses=[])
    if name.startswith("kla"):
        out["dynamics"] = get_dynamics(model)
        out["spec_lam"], out["spec_mu"] = lambda_spectrum(model, egen)
    update_results_json(name, out)
    print(f"RESULT(eval-only) {name}: acc={out['acc']}")
    return out


def run_arm(name, steps):
    torch.manual_seed(SEED)
    gen = np.random.default_rng(SEED)
    model = TinyModel(name)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    t0 = time.time()
    losses = []
    for it in range(steps):
        x, y, _ = make_batch(BATCH, gen)
        logits = model(x)
        loss = F.cross_entropy(logits[:, 76:96].reshape(-1, N_KEY), y[:, 76:96].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if it == 9:
            per_step = (time.time() - t0) / 10
            print(f"[{name}] ~{per_step*1000:.0f} ms/step -> {steps} steps ~ {per_step*steps/60:.1f} min")
        if (it + 1) % 100 == 0:
            print(f"[{name}] step {it+1}: loss {loss.item():.4f}")
    train_time = time.time() - t0
    egen = np.random.default_rng(SEED + 1)
    acc = evaluate(model, egen)
    out = dict(arm=name, steps=steps, train_time_s=train_time, final_loss=losses[-1],
               acc=acc, losses=losses)
    if name.startswith("kla"):
        out["dynamics"] = get_dynamics(model)
        out["spec_lam"], out["spec_mu"] = lambda_spectrum(model, egen)
    else:
        out["spec_lam"], out["spec_mu"] = None, None
    torch.save(model.state_dict(), OUT_DIR / f"model_{name}.pt")
    return model, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--arms", type=str, default="kla,kla_p0,gla")
    ap.add_argument("--eval-only", action="store_true",
                    help="load trained models from results/ and evaluate only")
    args = ap.parse_args()

    all_out = {}
    for name in args.arms.split(","):
        print(f"=== arm {name} ===")
        if args.eval_only:
            out = eval_only(name)
            all_out[name] = out
            continue
        model, out = run_arm(name, args.steps)
        all_out[name] = out
        torch.save(model.state_dict(), OUT_DIR / f"model_{name}.pt")
        update_results_json(name, out)

    with open(OUT_DIR / "train_results.json") as f:
        pass  # incremental updates already maintain this file

    # save learned dynamics for the raw-op probe's "learned" arm
    if "kla" in all_out and "dynamics" in all_out["kla"]:
        dyn = all_out["kla"]["dynamics"]
        with open(PKG / "code" / "learned_dynamics.json", "w") as f:
            json.dump(dyn, f, indent=2)

    # training curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, out in all_out.items():
        ax.plot(out["losses"], label=name, lw=1.2)
    ax.set_xlabel("step"); ax.set_ylabel("query CE loss"); ax.set_yscale("log")
    ax.set_title(f"In-context recall with conflicting re-writes (T={T}, d_model={D_MODEL}, CPU)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "train_curves.png", dpi=150)
    plt.close(fig)

    # accuracy bars
    fig, ax = plt.subplots(figsize=(6.5, 4))
    names = list(all_out)
    clean = [all_out[n]["acc"]["clean"] for n in names]
    rew = [all_out[n]["acc"]["rewritten"] for n in names]
    xp = np.arange(len(names))
    ax.bar(xp - 0.18, clean, 0.36, label="clean keys")
    ax.bar(xp + 0.18, rew, 0.36, label="rewritten keys (needs overwrite)")
    ax.axhline(0.125, ls="--", lw=0.8, color="gray", label="chance 1/8")
    ax.set_xticks(xp, names)
    ax.set_ylabel("query accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Latest-value retrieval after conflict (256 eval sequences)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "train_accuracy.png", dpi=150)
    plt.close(fig)

    # precision/state spectra
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, out in all_out.items():
        if out.get("spec_lam"):
            axes[0].semilogy(out["spec_lam"], marker="o", ms=3, label=name)
            axes[1].semilogy(out["spec_mu"], marker="o", ms=3, label=name)
    axes[0].set_title("SVD spectrum of posterior precision Λ (M×S)")
    axes[1].set_title("SVD spectrum of posterior mean state μ (M×S)")
    for ax in axes:
        ax.set_xlabel("singular value index"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSET_DIR / "train_spectra.png", dpi=150)
    plt.close(fig)

    for name, out in all_out.items():
        dyn = out.get("dynamics")
        extra = f" a_bar~{dyn['a_bar_mean']:.3f} p~{dyn['p_mean']:.4g} lam*~{dyn['lam_star_mean']:.3g}" if dyn else ""
        print(f"RESULT {name}: acc={out['acc']}{extra} ({out['train_time_s']:.0f}s)")


if __name__ == "__main__":
    main()
