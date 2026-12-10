"""Proposition 4: quadrant separation of redundant / novel / saturated events.

Controlled stream: a 6-dimensional subspace U is written densely with
conflicting values (the state saturates there); 30 random keys in the
orthogonal complement form a sparse, consistently written pool.  Three
probe classes are then drawn from the state copy:

  redundant : a pool key with its stored value        (small e, small k^T P k)
  novel     : a key orthogonal to U and the pool      (large e, large k^T P k)
  saturated : a key in U with a conflicting value     (large e, small k^T P k)

The plane (log||e||, log k^T P k) separates the three; each single scalar
collapses one pair.  D is a rescaling of A at a fixed state (alpha ~ 1), so
it cannot beat A; N inverts the novel/saturated order because a small
k^T P k amplifies the residual.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import unit, rand_unit, auc

rng = np.random.default_rng(2026)
d, mU, n_pool = 64, 6, 30
alpha, beta, lam, R = 0.999, 0.6, 1e-2, 1e-2
T, n_ch = 6, 50

U = np.zeros((mU, d))
U[np.arange(mU), np.arange(mU)] = 1.0

pool = []
for _ in range(n_pool):
    x = rng.standard_normal(d)
    x -= U.T @ (U @ x)
    pool.append(unit(x))
pool_v = [rand_unit(rng, d) for _ in range(n_pool)]
Bpool = np.linalg.qr(np.array(pool).T)[0]  # d x n_pool orthonormal basis

S = np.zeros((d, d))
P = np.eye(d) / lam
for c in range(n_ch):
    for _ in range(T):
        if rng.random() < 0.65:
            coeff = rng.standard_normal(mU)
            k = unit(U.T @ coeff)
            v = rand_unit(rng, d)
        else:
            j = rng.integers(n_pool)
            k, v = pool[j], pool_v[j]
        e = v - alpha * (S @ k)
        S = alpha * S + beta * np.outer(e, k)
        P = P - np.outer(P @ k, P @ k) / (1 + k @ P @ k)

# orthogonal complement of span(U, pool)
Q = np.eye(d) - U.T @ U - Bpool @ Bpool.T
w, Vc = np.linalg.eigh(Q)
Vc = Vc[:, w > 0.5]


def probe(k, v):
    e = v - alpha * (S @ k)
    kPk = k @ P @ k
    A = beta * np.linalg.norm(e)
    D = np.linalg.norm((alpha - 1) * S + beta * np.outer(e, k)) / np.linalg.norm(S)
    N = (e @ e) / (kPk + R)
    return np.linalg.norm(e), kPk, A, D, N


classes = {"redundant": [], "novel": [], "saturated": []}
for _ in range(40):
    j = rng.integers(n_pool)
    classes["redundant"].append(probe(pool[j], pool_v[j]))
    k = unit(Vc @ rng.standard_normal(Vc.shape[1]))
    classes["novel"].append(probe(k, rand_unit(rng, d)))
    k = unit(U.T @ rng.standard_normal(mU))
    classes["saturated"].append(probe(k, rand_unit(rng, d)))

print("== per-class medians ==")
print(f"  {'class':>10s} {'log10|e|':>10s} {'log10 kPk':>10s} {'A':>8s} {'D':>8s} {'N':>10s}")
for name, rows in classes.items():
    arr = np.array(rows)
    print(f"  {name:>10s} {np.median(np.log10(arr[:,0])):10.3f} "
          f"{np.median(np.log10(arr[:,1])):10.3f} {np.median(arr[:,2]):8.4f} "
          f"{np.median(arr[:,3]):8.4f} {np.median(arr[:,4]):10.4f}")

print("\n== pairwise separability (AUC: 1 = first class always higher) ==")
pairs = [("novel", "saturated"), ("redundant", "novel"), ("redundant", "saturated")]
print(f"  {'pair':>22s} {'A':>6s} {'D':>6s} {'N':>6s}")
for a, b in pairs:
    ra, rb = np.array(classes[a]), np.array(classes[b])
    print(f"  {a+'>'+b:>22s} {auc(ra[:,2], rb[:,2]):6.3f} "
          f"{auc(ra[:,3], rb[:,3]):6.3f} {auc(ra[:,4], rb[:,4]):6.3f}")
print("  (novel vs saturated: A and D overlap; N is inverted, saturated > novel)")

# 2-D nearest-centroid separability
pts = np.concatenate([np.array(c)[:, :2] for c in classes.values()])
pts[:, 0] = np.log10(pts[:, 0])
pts[:, 1] = np.log10(pts[:, 1])
mu, sd = pts.mean(0), pts.std(0)
zs = (pts - mu) / sd
labels = np.concatenate([[name] * len(c) for name, c in classes.items()])
cent = {name: zs[labels == name].mean(0) for name in classes}
pred = []
for z in zs:
    pred.append(min(cent, key=lambda nm: np.linalg.norm(z - cent[nm])))
acc = np.mean(np.array(pred) == labels)
print(f"\n  2-D nearest-centroid accuracy (3 classes): {acc:.1%}")

fig, ax = plt.subplots(figsize=(7.2, 5.6))
colors = {"redundant": "#2b8a3e", "novel": "#1971c2", "saturated": "#c92a2a"}
# display-only jitter: the novel class collapses to a single point (k^T P k = 1/lam,
# ||e|| = 1), so spread the markers without touching any statistic
jit = np.random.default_rng(7)
for name, rows in classes.items():
    arr = np.array(rows)
    px = np.log10(arr[:, 1]) + jit.normal(0.0, 0.014, len(arr))
    py = np.log10(arr[:, 0]) + jit.normal(0.0, 0.014, len(arr))
    ax.scatter(px, py, s=26, alpha=0.75, color=colors[name], label=name,
               edgecolors="white", linewidths=0.4, zorder=6)
    ax.scatter(*np.median(np.log10(arr[:, [1, 0]]), axis=0), marker="X", s=300,
               facecolors="none", edgecolors="#333333", linewidths=1.0, zorder=5)
ax.set_xlabel(r"$\log_{10} k^\top P k$  (prior predictive variance)")
ax.set_ylabel(r"$\log_{10}\|e\|$  (innovation magnitude)")
ax.set_title("Three event classes in the (innovation, variance) plane")
ax.set_xlim(-1.72, 2.10)
handles, labels = ax.get_legend_handles_labels()
handles.append(Line2D([], [], marker="X", linestyle="none", markersize=9,
                      markerfacecolor="none", markeredgecolor="#333333",
                      markeredgewidth=1.0, label="class median"))
ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.9,
          facecolor="white", edgecolor="#cccccc")
ax.grid(alpha=0.25)
fig.tight_layout()
HERE = Path(__file__).resolve().parent
(HERE / "figs").mkdir(exist_ok=True)
fig.savefig(HERE / "figs/quadrant.png", dpi=160)
print("  wrote figs/quadrant.png")

print("\n== clock check: the same novel event inserted early vs late ==")


def stream_with_event(pos):
    Sr = np.zeros((d, d))
    Pr = np.eye(d) / lam
    ev = None
    for c in range(60):
        if c == pos:
            k = unit(Vc @ rng2.standard_normal(Vc.shape[1]))
            v = rand_unit(rng2, d)
            ev = probe_state(Sr, Pr, k, v)
            Sr = alpha * Sr + beta * np.outer(v - alpha * (Sr @ k), k)
            Pr = Pr - np.outer(Pr @ k, Pr @ k) / (1 + k @ Pr @ k)
            continue
        for _ in range(T):
            if rng2.random() < 0.65:
                k = unit(U.T @ rng2.standard_normal(mU))
                v = rand_unit(rng2, d)
            else:
                j = rng2.integers(n_pool)
                k, v = pool[j], pool_v[j]
            Sr = alpha * Sr + beta * np.outer(v - alpha * (Sr @ k), k)
            Pr = Pr - np.outer(Pr @ k, Pr @ k) / (1 + k @ Pr @ k)
    return ev


def probe_state(St, Pt, k, v):
    e = v - alpha * (St @ k)
    kPk = k @ Pt @ k
    return (beta * np.linalg.norm(e),
            np.linalg.norm((alpha - 1) * St + beta * np.outer(e, k)) / np.linalg.norm(St),
            (e @ e) / (kPk + R), np.linalg.norm(St))


early, late = None, None
for seed in range(1):
    rng2 = np.random.default_rng(900 + seed)
    early = stream_with_event(5)
    rng2 = np.random.default_rng(900 + seed)
    late = stream_with_event(55)
print(f"  {'':>6s} {'A':>9s} {'D':>9s} {'N':>9s} {'||S||':>9s}")
for name, ev in (("early", early), ("late", late)):
    print(f"  {name:>6s} {ev[0]:9.5f} {ev[1]:9.5f} {ev[2]:9.5f} {ev[3]:9.4f}")
print(f"  late/early: A {late[0]/early[0]:.4f}  D {late[1]/early[1]:.4f}  "
      f"N {late[2]/early[2]:.4f}")