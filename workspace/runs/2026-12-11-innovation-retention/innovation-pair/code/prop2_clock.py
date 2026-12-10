"""Proposition 2: the embedded clock.

Part A (exact): a stream whose content is constant, x_t = (k,v) for all t,
drives the state to a rank-one matrix M_t = m_t k^T with closed form
    m_t = beta v (1 - rho^t) / (1 - rho),   rho = alpha (1 - beta),
    e_t = v - alpha m_{t-1},
    D_t = ||dS_t|| / ||S_{t-1}|| = (1-rho) rho^{t-1} / (1 - rho^{t-1}),
    A_t = beta ||e_t|| -> beta (1-alpha)||v|| / (1-alpha+alpha beta),
    N_t = ||e_t||^2 / (k^T P_t k + R) -> ||e*||^2 / R.
So identical content gets three different fates: D -> 0, A -> const > 0,
N -> large.  Every criterion that depends on the state only through
(||e||, ||M||) is a deterministic function of t, so the ranking of the n
identical copies is exactly the ranking of arrival times.

Part B (empirical): a stream of distinct items and its reverse.  The same
item is scored by where it arrives, not by what it is.

Part C: time bucketing moves the clock into the structure: a fixed budget
per bucket makes the cross-bucket clock harmless, at the price of an
explicit prior on how much to keep per unit time.
"""
import numpy as np
from common import unit, rand_unit, delta_step, gram_step, spearman

d = 96
alpha, beta, R, lam = 0.995, 0.6, 1e-2, 1e-2
n = 400

print("== A. constant-content stream: closed form vs recursion ==")
rng = np.random.default_rng(7)
k, v = rand_unit(rng, d), rand_unit(rng, d)
S = np.zeros((d, d))
P = np.eye(d) / lam
rho = alpha * (1 - beta)
m_star = beta * v / (1 - alpha + alpha * beta)
e_star = v * (1 - alpha) / (1 - alpha + alpha * beta)
rec = []
for t in range(1, n + 1):
    e = v - alpha * (S @ k)
    S_new, _ = delta_step(S, k, v, alpha, beta)
    num = np.linalg.norm(S_new - S)
    den = np.linalg.norm(S)
    ani = e @ e / (k @ P @ k + R)
    a = beta * np.linalg.norm(e)
    rec.append((t, num / den if den > 0 else np.nan, a, ani,
                np.linalg.norm(S), np.linalg.norm(e), np.linalg.norm(S_new)))
    S = S_new
    P = gram_step(P, k)

m_coef = beta * (1 - rho ** np.arange(1, n + 1)) / (1 - rho)
m_num = np.array([r[6] for r in rec])
print(f"  max | ||M_t|| - |m_t^cf| | = {np.max(np.abs(m_num - np.abs(m_coef))):.3e}")
print(f"  m* = {m_star[0]:.4f} (first coord), e* = {e_star[0]:.4f}")
for t in (1, 2, 5, 20, 80, 200, 400):
    D_cf = (1 - rho) * rho ** (t - 1) / (1 - rho ** (t - 1)) if t > 1 else np.nan
    t_, D, a, ni, Sm, en, Sn = rec[t - 1]
    print(f"  t={t:3d}  D={D:.5f} (cf {D_cf:.5f})  A={a:.6f}  N={ni:.6f}  ||S_after||={Sn:.4f}")
print(f"  limits: A -> {beta*np.linalg.norm(e_star):.5f}, "
      f"N -> {np.linalg.norm(e_star)**2/R:.2f}, D -> 0")
print(f"  monotone: D nonincreasing after t=2: "
      f"{all(rec[i][1] >= rec[i+1][1] - 1e-15 for i in range(2, n-1))}")

print("\n== A'. top-8 budget on n identical copies: which arrival times win? ==")
D_vals = np.array([r[1] for r in rec])
D_vals[0] = -np.inf
A_vals = np.array([r[2] for r in rec])
N_vals = np.array([r[3] for r in rec])
for name, s in (("D (drift)", D_vals), ("A (beta||e||)", A_vals), ("N (NIS)", N_vals)):
    top = np.argsort(-s)[:8] + 1
    print(f"  {name:14s} top-8 arrival indices: {sorted(top.tolist())}")
print("  -> same content in all 400 slots; every top-8 set is a set of arrival times.")

print("\n== B. content multiset fixed, only arrival order changes ==")
n_items, d2 = 60, 64
rng = np.random.default_rng(21)
items = [(rand_unit(rng, d2), rand_unit(rng, d2)) for _ in range(n_items)]
orderA = np.arange(n_items)
orderB = orderA[::-1]


def run_order(order):
    S = np.zeros((d2, d2))
    P = np.eye(d2) / lam
    out = {}
    for pos, idx in enumerate(order):
        kk, vv = items[idx]
        e = vv - alpha * (S @ kk)
        S_new, _ = delta_step(S, kk, vv, alpha, beta)
        if pos > 0:
            drift = np.linalg.norm(S_new - S) / np.linalg.norm(S)
            write = beta * np.linalg.norm(e)
            nis = e @ e / (kk @ P @ kk + R)
            out[idx] = (pos, drift, write, nis)
        S = S_new
        P = gram_step(P, kk)
    return out


A = run_order(orderA)
B = run_order(orderB)
print(f"  {'score':>12s} {'rho(score,pos) A':>18s} {'rho(score,pos) B':>18s} "
      f"{'rho(pctA,pctB)':>16s}")
for j, name in enumerate(("drift", "write", "nis")):
    scoresA = {i: A[i][j + 1] for i in A}
    scoresB = {i: B[i][j + 1] for i in B}
    posA = {i: A[i][0] for i in A}
    posB = {i: B[i][0] for i in B}
    common = sorted(set(scoresA) & set(scoresB))
    sac = np.array([scoresA[i] for i in common])
    sbc = np.array([scoresB[i] for i in common])
    pa = np.array([posA[i] for i in common], float)
    pb = np.array([posB[i] for i in common], float)
    pctA = np.argsort(np.argsort(sac)) / (len(common) - 1)
    pctB = np.argsort(np.argsort(sbc)) / (len(common) - 1)
    r1 = spearman(sac, pa)
    r2 = spearman(sbc, pb)
    r3 = np.corrcoef(pctA, pctB)[0, 1]
    print(f"  {name:>12s} {r1:18.3f} {r2:18.3f} {r3:16.3f}")
print("  -> high |rho(score,pos)| and pctA-vs-pctB near -1: the same item is")
print("     'important' when early and 'unimportant' when late.")

print("\n== C. bucketing relocates the clock (late events, 4 buckets of 15) ==")
d3, T, n_ch = 96, 6, 60
rng = np.random.default_rng(31)
pool = [(rand_unit(rng, d3), rand_unit(rng, d3)) for _ in range(24)]
events = {48, 52, 56}
chunks = []
for c in range(n_ch):
    toks = []
    for _ in range(T):
        if c in events:
            toks.append((rand_unit(rng, d3), rand_unit(rng, d3)))
        else:
            idx = rng.choice(24, 3, replace=False)
            kk = unit(sum(pool[i][0] for i in idx) + 0.15 * rng.standard_normal(d3))
            vv = unit(sum(pool[i][1] for i in idx) + 0.15 * rng.standard_normal(d3))
            toks.append((kk, vv))
    chunks.append(toks)

S = np.zeros((d3, d3))
drift = []
for toks in chunks:
    vals = []
    for kk, vv in toks:
        S_new, _ = delta_step(S, kk, vv, alpha, beta)
        vals.append(np.linalg.norm(S_new - S) / (np.linalg.norm(S) + 1e-12))
        S = S_new
    drift.append(np.mean(vals))
drift = np.array(drift)
budget = 8
glob = set(np.argsort(-drift)[:budget].tolist())
bucketed = set()
for b in range(4):
    idx = np.arange(b * 15, (b + 1) * 15)
    bucketed |= set(idx[np.argsort(-drift[idx])[:2]].tolist())
print(f"  drift global top-8: events caught {sorted(glob & events)}; "
      f"first-quarter share {np.mean(np.array(sorted(glob)) < 15):.0%}")
print(f"  bucketed (4x15, 2/bucket): events caught {sorted(bucketed & events)}; "
      f"first-quarter share {np.mean(np.array(sorted(bucketed)) < 15):.0%}")
print(f"  late-bucket scores (48/52/56): "
      f"{drift[48]:.4f} / {drift[52]:.4f} / {drift[56]:.4f}")
print("  -> global ranking is pinned to the startup transient; per-bucket ranking")
print("     sees the events because the clock is now the bucket boundary.")