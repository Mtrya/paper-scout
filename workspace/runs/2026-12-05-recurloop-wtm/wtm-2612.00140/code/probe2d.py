"""WTM Q2 probe v2: 2D synthetic world, six arms, ignition-capable regime.

Phase-A v4 lesson + first 2D run lesson (recorded in README):
  - N=1: Route degenerates to identity (no slot-wise direction selection).
  - no per-patch query structure: Route degenerates to the patch mean.
  - cold-start trap: with near-uniform routing r_l ~ N/L and alpha =
    clip(0.03 r,0,1), writes are ~0.002 -> the routing/address/content loop
    never ignites. The real model escapes because pose encoder / queries /
    key projections are TRAINED, which concentrates routing (large r_l for
    owned slots -> alpha saturates to 1). A fixed-random-projection probe
    must operate in a regime-matched setting: sharper routing temperature
    and enough write events for content to accumulate.

Design:
  World: 16x16 grid, 10% interior walls; camera on a cell, 4 directions;
  observation = N=16 patches marching along the ray, truncated by walls.
  Features: random unit vectors per cell (d_y=32), noise 0.05.
  Pose embedding: fixed random 2-layer ReLU net (smooth across poses).
  Per-patch query: pose code + fixed random grid code per patch index.
  Memory: L=64 slots, d_A=64; Address init orthogonal at radius sqrt(d_A).
  Routing temperature tau=0.25 (regime match for trained concentration;
  ablated in q2_sweep.py). Write scale 0.03 (paper), alpha=clip(0.03 r,0,1).
  Tours: EPOCHS passes over region A (x<8), then EPOCHS passes over region
  B (x>=8); cross-region patches masked for writing in both phases.

Arms: wtm-routing / uniform / patch-shuffle / slot-shuffle / hash-by-pose
  (oracle-geometry per-patch one-hot, cell mod L) / no-r-adaptive.

Metrics per arm (mean over 3 seeds):
  A_all   : mean cosine on A patches after A tours (acquisition)
  B_ext   : mean cosine on never-written B patches after A tours (extrapolation)
  A_ret   : mean cosine on A patches after B tours (retention/interference)
  B_after : near-patch cosine on B after B tours
  purity  : slot spatial purity (max-cell mass share, vs null)
  spread  : mean Chebyshev distance of a slot's mass from its centroid
  conc    : routing concentration max_l r_l / (N/L) at end of tours
Outputs: q2_results.json, q2_maps npz, PNG figures.
"""
import json
import time
import numpy as np

CFG = dict(
    grid=16, n_patch=16, d_y=32, d_A=64, L=64, eps=1e-6,
    write_scale=0.03, obs_noise=0.05, wall_frac=0.10, n_seeds=3,
    tau=0.25, epochs=8,
)
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
ARMS = ["wtm-routing", "uniform", "patch-shuffle", "slot-shuffle",
        "hash-by-pose", "no-r-adaptive"]


def build_world(seed):
    rng = np.random.default_rng(seed)
    g = CFG["grid"]
    cell_feat = rng.normal(size=(g * g, CFG["d_y"]))
    cell_feat /= np.linalg.norm(cell_feat, axis=1, keepdims=True)
    walls = np.zeros((g, g), dtype=bool)
    interior = [(x, y) for x in range(1, g - 1) for y in range(1, g - 1)]
    for (x, y) in rng.permutation(interior)[: int(CFG["wall_frac"] * len(interior))]:
        walls[x, y] = True
    return cell_feat, walls


def cast_ray(x, y, d, walls):
    g = CFG["grid"]
    dx, dy = DIRS[d]
    cells = []
    for i in range(1, CFG["n_patch"] + 1):
        cx, cy = x + dx * i, y + dy * i
        if not (0 <= cx < g and 0 <= cy < g) or walls[cx, cy]:
            break
        cells.append(cy * g + cx)
    return cells


def make_pose_encoder(seed, d_out=128):
    rng = np.random.default_rng(1000 + seed)
    W1 = rng.normal(size=(6, 128)) / np.sqrt(6)
    b1 = rng.normal(size=128) * 0.1
    W2 = rng.normal(size=(128, d_out)) / np.sqrt(128)

    def encode(x, y, d):
        inp = np.zeros(6)
        inp[0], inp[1] = x / CFG["grid"], y / CFG["grid"]
        inp[2 + d] = 1.0
        return np.tanh(np.maximum(inp @ W1 + b1, 0.0) @ W2)
    return encode


class Modules:
    def __init__(self, seed):
        rng = np.random.default_rng(2000 + seed)
        self.P_A = rng.normal(size=(128, CFG["d_A"])) / np.sqrt(128)
        self.P_C = rng.normal(size=(128, CFG["d_y"])) / np.sqrt(128)
        self.G_A = rng.normal(size=(CFG["d_A"], CFG["n_patch"])) * 0.5
        self.G_C = rng.normal(size=(CFG["d_y"], CFG["n_patch"])) * 0.5
        self.Wg1 = rng.normal(size=(CFG["d_y"], CFG["d_y"])) / np.sqrt(CFG["d_y"])
        self.Wg2 = rng.normal(size=(CFG["d_y"], CFG["d_y"])) / np.sqrt(CFG["d_y"])
        self.WA = rng.normal(size=(CFG["d_A"], CFG["d_A"])) * (0.3 / np.sqrt(CFG["d_A"]))

    def queries(self, pose_code):
        QA = (pose_code @ self.P_A)[:, None] + self.G_A
        QC = (pose_code @ self.P_C)[:, None] + self.G_C
        return QA, QC


def read(A, C, QA, QC, tau):
    logits = (A @ QA + C @ QC) / (np.sqrt(CFG["d_A"]) * tau)
    logits -= logits.max(axis=0, keepdims=True)
    R = np.exp(logits)
    R /= R.sum(axis=0, keepdims=True)
    return R.T  # (N, L)


def route(R, E):
    r = R.sum(axis=0)
    return (R.T @ E) / (r[:, None] + CFG["eps"]), r


def init_memory(rng):
    A = np.linalg.qr(rng.normal(size=(CFG["L"], CFG["d_A"])))[0] * np.sqrt(CFG["d_A"])
    return A, np.zeros((CFG["L"], CFG["d_y"]))


def run_arm(arm, seed, collect_maps=False):
    cell_feat, walls = build_world(seed)
    g = CFG["grid"]
    rng_tour = np.random.default_rng(3000 + seed)
    rng_eval = np.random.default_rng(5000 + seed)
    mod = Modules(seed)
    A, C = init_memory(np.random.default_rng(4000 + seed))
    enc = make_pose_encoder(seed)
    conc_trace = []

    def observe(x, y, d):
        ray = cast_ray(x, y, d, walls)
        E = np.zeros((CFG["n_patch"], CFG["d_y"]))
        valid = np.zeros(CFG["n_patch"], dtype=bool)
        for i, c in enumerate(ray):
            E[i] = cell_feat[c] + CFG["obs_noise"] * rng_tour.normal(size=CFG["d_y"])
            valid[i] = True
        return E, valid, ray

    def region(c):
        return 0 if (c % g) < 8 else 1

    def R_for(R, ray):
        if arm == "uniform":
            return np.full((R.shape[0], CFG["L"]), 1.0 / CFG["L"])
        if arm == "patch-shuffle":
            return rng_tour.permutation(R, axis=0)
        if arm == "slot-shuffle":
            return R[:, rng_tour.permutation(CFG["L"])]
        if arm == "hash-by-pose":
            Rh = np.zeros_like(R)
            for i, c in enumerate(ray):
                Rh[i, c % CFG["L"]] = 1.0
            return Rh
        return R

    def tour(region_id):
        nonlocal A, C
        cells = [c for c in range(g * g) if region(c) == region_id]
        for _ in range(CFG["epochs"]):
            for c in rng_tour.permutation(cells):
                x, y = c % g, c // g
                d = int(rng_tour.integers(0, 4))
                pose_code = enc(x, y, d)
                QA, QC = mod.queries(pose_code)
                R = read(A, C, QA, QC, CFG["tau"])
                E, valid, ray = observe(x, y, d)
                for i, cc in enumerate(ray):
                    if region(cc) != region_id:
                        valid[i] = False
                Rw = R_for(R, ray)
                yhat = Rw @ C
                resid = np.where(valid[:, None], E - yhat, 0.0)
                Z_C, r = route(Rw, resid)
                gate = 1.0 / (1.0 + np.exp(-(C @ mod.Wg1 + Z_C @ mod.Wg2)))
                if arm == "no-r-adaptive":
                    alpha = np.full(CFG["L"], min(CFG["write_scale"] * CFG["n_patch"] / CFG["L"], 1.0))
                else:
                    alpha = np.clip(CFG["write_scale"] * r, 0, 1)
                C = C + alpha[:, None] * gate * Z_C
                ev = QA.T
                Z_A, _ = route(Rw, ev)
                dA = Z_A @ mod.WA
                Ahat = A / np.linalg.norm(A, axis=1, keepdims=True)
                dA_perp = dA - (dA * Ahat).sum(1, keepdims=True) * Ahat
                beta = alpha
                target = Ahat + beta[:, None] * dA_perp / np.sqrt(CFG["d_A"])
                A = target / np.linalg.norm(target, axis=1, keepdims=True) * np.sqrt(CFG["d_A"])
            conc_trace.append(float(R.max() * 0 + (lambda r_: r_.max() / (r_.mean() + 1e-9))(
                np.clip(CFG["write_scale"] * 0 + R.sum(axis=0), 1e-9, None))))

    def eval_region(region_id, max_poses=48):
        cells = [c for c in range(g * g) if region(c) == region_id]
        sel = rng_eval.choice(cells, size=min(max_poses, len(cells)), replace=False)
        per_idx = [[] for _ in range(CFG["n_patch"])]
        for c in sel:
            x, y = c % g, c // g
            for d in range(4):
                pose_code = enc(x, y, d)
                QA, QC = mod.queries(pose_code)
                if arm == "hash-by-pose":
                    R = np.zeros((CFG["n_patch"], CFG["L"]))
                    for i, cc in enumerate(cast_ray(x, y, d, walls)):
                        R[i, cc % CFG["L"]] = 1.0
                else:
                    R = read(A, C, QA, QC, CFG["tau"])
                yhat = R @ C
                E, valid, ray = observe(x, y, d)
                for i, cc in enumerate(ray):
                    if valid[i] and region(cc) == region_id:
                        t, p = cell_feat[cc], yhat[i]
                        per_idx[i].append(float(np.dot(p, t) /
                                          (np.linalg.norm(p) * np.linalg.norm(t) + 1e-9)))
        return [float(np.mean(v)) if v else None for v in per_idx]

    def routing_map():
        M = np.zeros((CFG["L"], g * g))
        for c in range(g * g):
            x, y = c % g, c // g
            for d in range(4):
                QA, QC = mod.queries(enc(x, y, d))
                R = read(A, C, QA, QC, CFG["tau"])
                for i, cc in enumerate(cast_ray(x, y, d, walls)):
                    M[:, cc] += R[i]
        return M

    tour(0)
    A_cos = eval_region(0)
    B_cos = eval_region(1)
    mapA = routing_map() if collect_maps else None
    tour(1)
    A_ret = eval_region(0)
    B_after = eval_region(1)
    mapB = routing_map() if collect_maps else None

    def mv(v):
        return float(np.mean([x for x in v if x is not None]))

    # slot spatial purity from mapA (post-acquisition routing mass over cells)
    purity = spread = None
    if mapA is not None:
        M = mapA / (mapA.sum(axis=1, keepdims=True) + 1e-9)
        pur, spr = [], []
        for l in range(CFG["L"]):
            m = M[l]
            if m.sum() < 1e-9:
                continue
            pur.append(float(m.max()))
            cx = float((m * (np.arange(g * g) % g)).sum())
            cy = float((m * (np.arange(g * g) // g)).sum())
            dist = np.abs(np.arange(g * g) % g - cx) + np.abs(np.arange(g * g) // g - cy)
            spr.append(float((m * dist).sum()))
        purity, spread = float(np.mean(pur)), float(np.mean(spr))

    res = dict(arm=arm, seed=seed,
               A_near=float(np.mean([x for x in A_cos[:4] if x is not None])),
               A_all=mv(A_cos), B_ext=mv(B_cos), A_ret=mv(A_ret),
               B_after=float(np.mean([x for x in B_after[:4] if x is not None])),
               purity=purity, spread=spread,
               conc_final=conc_trace[-1] if conc_trace else None,
               per_idx=dict(A=A_cos, B=B_cos, A_ret=A_ret, B_after=B_after))
    if collect_maps:
        res["mapA"], res["mapB"] = mapA, mapB
    return res


if __name__ == "__main__":
    t0 = time.time()
    all_res = []
    for arm in ARMS:
        for seed in range(CFG["n_seeds"]):
            res = run_arm(arm, seed, collect_maps=(arm == "wtm-routing" and seed == 0))
            all_res.append(res)
            print(f"{arm:13s} seed{seed}  A={res['A_all']:.3f}  B_ext={res['B_ext']:.3f}  "
                  f"A_ret={res['A_ret']:.3f}  B_after={res['B_after']:.3f}  "
                  f"purity={res['purity'] if res['purity'] is None else round(res['purity'],3)}", flush=True)
    print(f"total {time.time()-t0:.1f}s")
    maps = [(r.pop("mapA"), r.pop("mapB")) for r in all_res if "mapA" in r]
    with open("q2_results.json", "w") as f:
        json.dump(dict(cfg=CFG, arms=ARMS, results=all_res), f, indent=1)
    for i, (ma, mb) in enumerate(maps):
        np.savez_compressed(f"q2_maps_{i}.npz", mapA=ma, mapB=mb)
    print("saved q2_results.json + maps")
