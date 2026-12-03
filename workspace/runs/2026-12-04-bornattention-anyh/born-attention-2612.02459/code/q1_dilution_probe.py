#!/usr/bin/env python3
"""Q1 probe: attention dilution vs exact decay in linear Born attention.

Tests the mechanism claimed in arXiv:2612.02459 Sec.1/Sec.6:
  - plain Born (p=1): denominator D_k = Q^H rho_ctx Q grows ~ T/d, attention
    dilutes (needle weight ~ d/T), entropy ~ log T.
  - Born + per-head decay gamma: state rho_k = gamma*rho_{k-1} + K K^H keeps
    D_k -> 1/(d*(1-gamma)) bounded (effective window N_eff = 1/(1-gamma));
    needle weight becomes T-independent and exponentially decays in distance.
  - Born + p=2 (score |<Q,K>|^4): denominator ~ 2T/(d(d+1)), needle weight
    ~ d(d+1)/(2T) -- slower dilution, still T-dependent.

All measurements use NORMALIZED attention weights (never logits), per the
2026-08-10 memory lesson. float64 numpy, CPU only.
"""
import argparse
import json
import os

import numpy as np

D = 32  # complex head dimension (GPT-2 small geometry: 64 real channels)


def unit_complex(rng, n):
    z = (rng.standard_normal((n, D)) + 1j * rng.standard_normal((n, D))) / np.sqrt(2)
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def attention_weights(Q, K, mode, gamma=None):
    """Normalized causal attention weights of the last token over all keys.

    mode: 'plain' (|<Q,K>|^2), 'p2' (|<Q,K>|^4), 'decay' (gamma^(k-j)|<Q,K>|^2)
    Returns (weights, denominator)."""
    s = np.abs(K @ np.conj(Q)) ** 2  # squared overlaps, shape (T,)
    if mode == "p2":
        s = s**2
    elif mode == "decay":
        T = s.shape[0]
        s = s * gamma ** np.arange(T - 1, -1, -1)  # gamma^(k-j), j=0..k
    return s / s.sum(), s.sum()


def entropy(a):
    a = np.clip(a, 1e-300, None)
    return float(-(a * np.log(a)).sum())


def run_sweep(seed, Ts, mode, gamma=None, needle_dt=32):
    """One (mode, gamma) config: metrics vs T. Needle at distance needle_dt."""
    rng = np.random.default_rng(seed)
    out = {"T": [], "denom": [], "entropy": [], "needle": []}
    for T in Ts:
        Q = unit_complex(rng, 1)[0]
        K = unit_complex(rng, T)
        # plant needle aligned with the query at distance needle_dt
        if T > needle_dt:
            K[T - 1 - needle_dt] = Q
        a, denom = attention_weights(Q, K, mode, gamma)
        out["T"].append(T)
        out["denom"].append(float(denom))
        out["entropy"].append(entropy(a))
        out["needle"].append(float(a[T - 1 - needle_dt]) if T > needle_dt else np.nan)
    return out


def run_distance(seed, T, mode, gamma=None, dts=None):
    """Needle weight vs distance at fixed T."""
    rng = np.random.default_rng(seed)
    Q = unit_complex(rng, 1)[0]
    out = {"dt": [], "needle": []}
    for dt in dts:
        K = unit_complex(rng, T)
        K[T - 1 - dt] = Q
        a, _ = attention_weights(Q, K, mode, gamma)
        out["dt"].append(dt)
        out["needle"].append(float(a[T - 1 - dt]))
    return out


def eigen_spectra(seed, T, gammas):
    """Sorted eigenvalues of rho (plain, trace-normalized) vs decayed rho^gamma."""
    rng = np.random.default_rng(seed)
    K = unit_complex(rng, T)
    rho = (K.conj().T @ K) / T  # plain context state, trace 1
    out = {"plain": np.sort(np.linalg.eigvalsh(rho))[::-1].real.tolist()}
    for g in gammas:
        w = g ** np.arange(T - 1, -1, -1)
        rg = (K * w[:, None]).conj().T @ K
        rg = rg / np.trace(rg).real
        out[f"gamma={g:.5f}"] = np.sort(np.linalg.eigvalsh(rg))[::-1].real.tolist()
    return out


def chunk_decay_check(seed, T=1024, C=64, gamma=1 - 2**-5, eps=1e-9):
    """Verify the paper's chunkwise decay algebra equals direct gamma^(k-j)
    quadratic Born. State layout follows CNet's step mode (impl/bornattn.h):
      R[m,n]  = sum_j gamma^.. conj(K_j[m]) K_j[n]
      Ms[m,n,v]= sum_j gamma^.. conj(K_j[m]) K_j[n] V_j[v]
    Chunk scalings per gpu/born_linear_cnet.md: keys pre-scaled gamma^(C-1-j')
    (stored to chunk end), carried state scaled gamma^C per boundary, queries
    read with gamma^(i+1), intra-chunk scores gamma^(i-j)."""
    rng = np.random.default_rng(seed)
    Q = unit_complex(rng, T)
    K = unit_complex(rng, T)
    V = rng.standard_normal((T, 4))
    dv = V.shape[1]

    # --- direct quadratic decayed Born ---
    S = np.abs(K @ np.conj(Q).T) ** 2  # (T,T): S[j,k] = |<Q_k,K_j>|^2 (key-major)
    idx = np.arange(T)
    W = np.tril(gamma ** (idx[:, None] - idx[None, :]))  # W[k,j] = gamma^(k-j), query-major
    M = W * S.T  # M[k,j] = gamma^(k-j) * s_kj
    O_direct = (M @ V) / (M.sum(axis=1)[:, None] + eps)

    # --- chunkwise linear form ---
    O_chunk = np.zeros_like(O_direct)
    R = np.zeros((D, D), dtype=complex)          # carried state, scaled to chunk end
    Ms = np.zeros((D, D, dv), dtype=complex)
    n_chunks = T // C
    for c in range(n_chunks):
        sl = slice(c * C, (c + 1) * C)
        qc, kc, vc = Q[sl], K[sl], V[sl]         # (C,d),(C,d),(C,dv)
        i_idx = np.arange(C)
        # intra-chunk: gamma^(i-j) * |<q_i,K_j'>|^2
        S_in = np.abs(kc @ np.conj(qc).T) ** 2  # S_in[j',i] = |<qc[i],Kc[j']>|^2
        Win = np.tril(gamma ** (i_idx[:, None] - i_idx[None, :]))  # [i,j'] query-major
        Min = Win * S_in.T
        num = Min @ vc
        den = Min.sum(axis=1)
        # inter-chunk: state holds keys of chunks < c scaled to global pos cC-1;
        # query i multiplies by gamma^(i+1) to reach gamma^(k-j)
        Wq = np.einsum("im,in->imn", qc, np.conj(qc))  # (C,d,d): q_i[m] conj(q_i[n])
        qs = gamma ** (i_idx + 1)
        den_inter = qs * np.einsum("imn,mn->i", Wq, R).real
        num_inter = qs[:, None] * np.einsum("imn,mnv->iv", Wq, Ms).real
        num = num + num_inter
        den = den + den_inter
        O_chunk[sl] = num / (den[:, None] + eps)
        # state update: scale to next chunk end, add this chunk's keys
        kw = gamma ** (C - 1 - i_idx)  # gamma^(C-1-j')
        R = gamma**C * R + (np.conj(kc) * kw[:, None]).T @ kc
        Ms = gamma**C * Ms + np.einsum("jm,jn,jv,j->mnv", np.conj(kc), kc, vc, kw)
    err = np.abs(O_direct - O_chunk).max()
    return float(err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory (figures+json)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tmax", type=int, default=65536)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    Ts = [t for t in [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536] if t <= args.tmax]
    gammas = [1 - 2.0 ** -(5 + h) for h in range(4)]  # RetNet schedule, 4 heads
    configs = [("plain", None), ("p2", None)] + [("decay", g) for g in gammas]

    results = {"D": D, "gammas": gammas, "Ts": Ts, "sweeps": {}, "distance": {},
               "eigs": {}, "chunk_check": {}}

    # --- needle weight / denominator / entropy vs T (needle at dt=32) ---
    for mode, g in configs:
        key = mode if g is None else f"decay_g{g:.5f}"
        acc = {"T": Ts, "denom": [], "entropy": [], "needle": []}
        for s in range(args.seeds):
            r = run_sweep(s, Ts, mode, g, needle_dt=32)
            for f in ("denom", "entropy", "needle"):
                acc[f].append(r[f])
        results["sweeps"][key] = {
            f: [float(np.mean([acc[f][s][i] for s in range(args.seeds)])) for i in range(len(Ts))]
            for f in ("denom", "entropy", "needle")
        }
        results["sweeps"][key].update({
            f + "_std": [float(np.std([acc[f][s][i] for s in range(args.seeds)])) for i in range(len(Ts))]
            for f in ("denom", "entropy", "needle")
        })
        print(f"swept {key}", flush=True)

    # --- needle weight vs distance at T=16384 ---
    dts = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
    for mode, g in configs:
        key = mode if g is None else f"decay_g{g:.5f}"
        acc = np.zeros((args.seeds, len(dts)))
        for s in range(args.seeds):
            r = run_distance(s, 16384, mode, g, dts)
            acc[s] = r["needle"]
        results["distance"][key] = {"dt": dts, "needle": acc.mean(axis=0).tolist(),
                                    "needle_std": acc.std(axis=0).tolist()}
        print(f"distance {key}", flush=True)

    # --- eigen-spectra of the context state at T=16384 ---
    results["eigs"] = eigen_spectra(0, 16384, gammas[:2])
    print("eigs done", flush=True)

    # --- chunkwise decay algebra check ---
    for g in gammas[:1] + gammas[-1:]:
        results["chunk_check"][f"{g:.5f}"] = chunk_decay_check(0, gamma=g)
    print("chunk check", results["chunk_check"], flush=True)

    with open(os.path.join(args.out, "q1_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    print("saved", os.path.join(args.out, "q1_results.json"))


if __name__ == "__main__":
    main()
