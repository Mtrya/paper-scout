"""Proposition 1: drift numerator vs absolute innovation, with the decay channel.

Per token, with unit keys,
    dS_t = (alpha - 1) S_{t-1} + beta e_t k_t^T,
so ||dS_t||^2 = beta^2||e_t||^2 + (1-alpha)^2||S_{t-1}||^2
                - 2(1-alpha) beta <S_{t-1} k_t, e_t>,
and | ||dS_t|| - beta||e_t|| | <= (1-alpha)||S_{t-1}||.

Chunk level, S_T = alpha^T S_0 + U with U = sum_t alpha^{T-t} beta e_t k_t^T;
the numerator is ||(alpha^T-1)S_0 + U||, whose comparator is ||U||, not
sum_t beta||e_t||.  U is a coherent vector sum: random directions give
||U|| ~ sqrt(sum w_t^2), aligned writes give ||U|| = sum w_t.
"""
import numpy as np
from common import unit, rand_unit


def stream(alpha, beta, d, n_tok, seed, aligned=False, chunk=6):
    rng = np.random.default_rng(seed)
    S = np.zeros((d, d))
    rec = {"ratio": [], "bound": [], "cross": [], "S": [], "e": []}
    chunk_stats = []
    S0 = S.copy()
    sum_w = 0.0
    if aligned:
        k0, v0 = rand_unit(rng, d), rand_unit(rng, d)
    for t in range(n_tok):
        if aligned:
            k, v = k0, v0
        else:
            k, v = rand_unit(rng, d), rand_unit(rng, d)
        e = v - alpha * (S @ k)
        dS = (alpha - 1.0) * S + beta * np.outer(e, k)
        num = np.linalg.norm(dS)
        a = beta * np.linalg.norm(e)
        if t > 0:
            rec["ratio"].append(num / a)
            rec["bound"].append((1.0 - alpha) * np.linalg.norm(S) / a)
            rec["cross"].append(float(e @ (S @ k)))
            rec["S"].append(np.linalg.norm(S))
            rec["e"].append(np.linalg.norm(e))
        S = S + dS
        sum_w += a
        if (t + 1) % chunk == 0:
            dS_c = S - S0
            U = S - alpha**chunk * S0
            chunk_stats.append(
                (np.linalg.norm(U), np.linalg.norm(dS_c), sum_w,
                 (1 - alpha**chunk) * np.linalg.norm(S0))
            )
            S0 = S.copy()
            sum_w = 0.0
    return rec, chunk_stats


print("== 1. per-token exact identity: check the quadratic and the bound ==")
rng = np.random.default_rng(0)
d = 96
S = rng.standard_normal((d, d))
k = rand_unit(rng, d)
v = rand_unit(rng, d)
alpha, beta = 0.995, 0.6
e = v - alpha * (S @ k)
dS = (alpha - 1.0) * S + beta * np.outer(e, k)
lhs = np.linalg.norm(dS) ** 2
rhs = (beta**2 * np.linalg.norm(e) ** 2 + (1 - alpha) ** 2 * np.linalg.norm(S) ** 2
       - 2 * (1 - alpha) * beta * float(e @ (S @ k)))
print(f"  identity residual: {abs(lhs - rhs):.3e}  (machine precision check)")
print(f"  ||dS||={np.sqrt(lhs):.6f}  beta||e||={beta*np.linalg.norm(e):.6f}  "
      f"bound={(1-alpha)*np.linalg.norm(S):.6f}  gap={abs(np.sqrt(lhs)-beta*np.linalg.norm(e)):.6f}")

print("\n== 2. i.i.d. stream: deviation from beta||e||, worst-case bound, d-scaling ==")
print("  r = ||dS||/(beta||e||), bnd = (1-a)||S||/(beta||e||) per token")
print(f"  {'alpha':>6s} {'d':>5s} {'mean|r-1|':>10s} {'p99|r-1|':>10s} {'max|r-1|':>10s} "
      f"{'max bnd':>9s} {'sqrt((1-a)/(1+a))':>18s}")
for alpha in (0.999, 0.995, 0.99, 0.97, 0.95, 0.90):
    d = 96
    rec, _ = stream(alpha, 0.6, d, 600, seed=3)
    dev = np.abs(np.array(rec["ratio"]) - 1.0)
    bnd = np.array(rec["bound"])
    print(f"  {alpha:6.3f} {d:5d} {dev.mean():10.4f} {np.percentile(dev, 99):10.4f} "
          f"{dev.max():10.4f} {bnd.max():9.4f} {np.sqrt((1-alpha)/(1+alpha)):18.4f}")

for d in (16, 64, 256, 1024):
    alpha = 0.90
    n_tok = 600 if d <= 256 else 300
    rec, _ = stream(alpha, 0.6, d, n_tok, seed=4)
    dev = np.abs(np.array(rec["ratio"]) - 1.0)
    bnd = np.array(rec["bound"])
    print(f"  {alpha:6.3f} {d:5d} {dev.mean():10.4f} {np.percentile(dev, 99):10.4f} "
          f"{dev.max():10.4f} {bnd.max():9.4f} {np.sqrt((1-alpha)/(1+alpha)):18.4f}")

print("\n== 3. chunk level: numerator is a coherent sum, bound by (1-a^T)||S_0|| ==")
print(f"  {'alpha':>6s} {'T':>3s} {'||U||/sum beta||e||':>20s} "
      f"{'mean |dSc-U|/U':>16s} {'max':>8s} {'max bound/U':>12s}")
for alpha in (0.995, 0.97, 0.90):
    rec, cs = stream(alpha, 0.6, 96, 600, seed=5, chunk=6)
    U = np.array([c[0] for c in cs])
    dSc = np.array([c[1] for c in cs])
    sw = np.array([c[2] for c in cs])
    bd = np.array([c[3] for c in cs])
    rel = np.abs(dSc - U) / U
    print(f"  {alpha:6.3f} {6:3d} {np.mean(U/sw):20.4f} "
          f"{rel.mean():16.4f} {rel.max():8.4f} {np.max(bd/U):12.4f}")

print("\n== 4. coherence: aligned writes vs random writes ==")
for tag, aligned in (("random i.i.d.", False), ("aligned (same k,v)", True)):
    rec, cs = stream(0.995, 0.6, 96, 600, seed=6, aligned=aligned, chunk=6)
    U = np.array([c[0] for c in cs])
    sw = np.array([c[2] for c in cs])
    print(f"  {tag:20s} ||U||/sum(beta||e||) = {np.mean(U/sw):.4f}  "
          f"(1/sqrt(T) = {1/np.sqrt(6):.4f})")