#!/usr/bin/env python3
"""Phase-A pilot for DeltaS (arXiv 2609.27470), Eq. (1)-(3).

Three claims to test numerically:

1. Algebra: with a=1 the per-token numerator of Eq. (3) equals the gated write norm b*||e||
   exactly (||e k^T||_F = ||e|| for unit keys). With a<1 it also carries the decay channel.
2. The denominator ||S||_F grows with stream length, so on a stream with *no* content
   difference between chunks the global ranking still concentrates on early chunks.
   Measured as the share of a fixed top-k budget landing in the first quarter.
3. Comparing three scores on a redundant stream with novel "event" chunks:
      drift = mean_t ||dS||/||S||,  write = mean_t b||e||,  nis = mean_t ||e||^2/(k'Pk+R)
"""
import numpy as np

rng = np.random.default_rng(11)
d, T, N_CH = 96, 6, 60
A, B, R = 0.995, 0.6, 1e-2
LAM = 1e-2


def unit(v):
    return v / np.linalg.norm(v)


def stream(events, jitter=0.15, pool_size=24, all_fresh=False):
    pool = [(unit(rng.standard_normal(d)), unit(rng.standard_normal(d))) for _ in range(pool_size)]
    out = []
    for c in range(N_CH):
        toks = []
        for _ in range(T):
            if all_fresh or c in events:
                toks.append((unit(rng.standard_normal(d)), unit(rng.standard_normal(d))))
            else:
                idx = rng.choice(pool_size, 3, replace=False)
                k = unit(sum(pool[i][0] for i in idx) + jitter * rng.standard_normal(d))
                v = unit(sum(pool[i][1] for i in idx) + jitter * rng.standard_normal(d))
                toks.append((k, v))
        out.append(toks)
    return out


def score(chunks, aa=None):
    global A
    keep = A
    if aa is not None:
        A = aa
    S = np.zeros((d, d))
    P = np.eye(d) / LAM
    rec = {k: [] for k in ("drift", "write", "nis", "Smas", "enorm", "ratio_identity")}
    for toks in chunks:
        dS_l, wr_l, nis_l, id_l = [], [], [], []
        for j, (k, v) in enumerate(toks):
            e = v - A * S @ k
            S_new = A * S + B * np.outer(e, k)
            num = np.linalg.norm(S_new - S)
            dS_l.append(num / (np.linalg.norm(S) + 1e-9))
            wr_l.append(B * np.linalg.norm(e))
            id_l.append(num)
            nis_l.append(e @ e / (k @ P @ k + R))
            S = S_new
            Pk = P @ k
            P = (P - np.outer(Pk, Pk) / (1.0 + k @ Pk))
            P = 0.5 * (P + P.T)
        rec["drift"].append(np.mean(dS_l))
        rec["write"].append(np.mean(wr_l))
        rec["nis"].append(np.mean(nis_l))
        rec["Smas"].append(np.linalg.norm(S))
        rec["enorm"].append(np.mean(wr_l) / B)
        rec["ratio_identity"].append(np.mean(id_l) / np.mean(wr_l))
    A = keep
    return {k: np.array(v) for k, v in rec.items()}


def topk_share(s, k, frac=0.25):
    top = np.argsort(-s)[:k]
    return (top < frac * N_CH).mean()


def analyse(tag, events, k=8):
    sc = score(stream(set(events)))
    print(f"\n[{tag}] events={sorted(events)}")
    print("  chunk:       " + "  ".join(f"{c:>6d}" for c in (0, 2, 4, 10, 20, 30, 40, 50, 58)))
    for name in ("Smas", "enorm", "drift", "write", "nis"):
        print(f"  {name:6s}  " + "  ".join(f"{sc[name][c]:6.3f}" for c in (0, 2, 4, 10, 20, 30, 40, 50, 58)))
    for name in ("drift", "write", "nis"):
        s = sc[name]
        pct = {e: 100 * (s < s[e] + 1e-12).mean() for e in sorted(events)}
        print(f"  {name:5s}: top{k} early-quarter share {topk_share(s, k):.0%} | "
              f"event pct " + ", ".join(f"c{e}={pct[e]:.0f}" for e in sorted(events)))
    return sc


print("=== 1. identity check: numerator vs gated write (ratio should be 1.0 at a=1) ===")
print("  (ratio of mean||dS|| to mean b*||e||, a=0.995)")
sc = analyse("pure background, no content difference", ())
print(f"  ratio at chunks 2/30/58: {sc['ratio_identity'][2]:.3f} / {sc['ratio_identity'][30]:.3f} / {sc['ratio_identity'][58]:.3f}")

analyse("novel events early/mid/late", (4, 28, 52))
analyse("novel events only late", (48, 52, 56))

print("\n=== 2. pure position artifact: every chunk equally novel, no learning ===")
for tag, kw in (("a=0.995", {}),):
    ch = stream((), all_fresh=True)
    sc = score(ch)
    print(f"  ||S||_F {sc['Smas'][2]:.2f}->{sc['Smas'][-1]:.2f} | ||e|| {sc['enorm'][2]:.3f}->{sc['enorm'][-1]:.3f}")
    for name in ("drift", "write", "nis"):
        r = np.corrcoef(np.arange(N_CH), sc[name])[0, 1]
        print(f"  {name:5s}: corr(position)={r:+.3f} | first-quarter top8 share {topk_share(sc[name],8):.0%}"
              f" | value @2 {sc[name][2]:.3f} -> @58 {sc[name][-1]:.3f}")
print("\n=== 3. how much of the numerator is the decay channel? (identity ratio vs a) ===")
ch = stream((), all_fresh=True)
for aa in (0.999, 0.99, 0.97, 0.95, 0.90):
    sc = score(ch, aa=aa)
    print(f"  a={aa:.3f}: ||dS||/(b||e||) = {sc['ratio_identity'][30]:.3f} "
          f"(numerator exceeds the pure write by {(sc['ratio_identity'][30]-1)*100:.0f}%)")
