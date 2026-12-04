"""WTM Q2 decisive probe: tiny end-to-end TRAINED read-write memory across
multiple synthetic worlds (the paper's actual claim in miniature).

Why this design (approved charter + phase-A lessons):
  - Fixed-random-projection probes (probe2d.py) showed the write rule alone
    does NOT self-organize from a cold start: all soft arms ~0.1 cosine,
    routing concentration only ~3x, no spatial purity. The paper's system
    trains ALL query/key projections end-to-end, so the honest test of
    "learning read-write memory" is a (tiny) learned version.
  - Multiple worlds are required: with a single world, features are a
    deterministic function of pose and a pose->feature regressor needs no
    memory at all. Cross-world training + held-out worlds force scene-
    specific memory, mirroring the paper (train ScanNet, test held-out).
  - Cell features = a·smooth random Fourier field + b·idiosyncratic part
    (normalized): the idio part makes memory necessary (pose regression
    cannot recover it for unseen cells), the smooth part makes extrapolation
    to never-written cells possible (upper bound a/sqrt(a^2+b^2)).

Architecture (paper-faithful, minimal):
  Reader routing  R[i,l] = softmax_l( (A_l.QA_i + C_l.QC_i) * s )
                  QA_i = P_A e(pose) + G_A[:,i];  QC_i = P_C e(pose) + G_C[:,i]
                  e(pose) = learned MLP(x/16, y/16, dir one-hot); s learnable.
  Writer (paper Eq.8-14): Z_C = diag(r+eps)^-1 Rw^T (Y - R C);
                  gate = sigmoid(C Wg1 + Z_C Wg2);
                  alpha = clip(0.03 r, 0, 1);
                  C' = C + alpha*gate*Z_C;
                  Z_A = diag(r+eps)^-1 Rw^T QA^T; dA = Z_A WA;
                  tangent projection + spherical interp with beta=alpha.
  Memory per world: A init fixed orthogonal (radius sqrt(d_A)), C = 0.
  Memory detached between steps (paper App 6.2: no BPTT).

Training task: for step t of a trajectory in world w, write obs p_t, then
  predict features at 2 neighbor poses (nbr), 2 past written poses (rep),
  2 future not-yet-written poses (unv); loss = MSE + 0.1*||dC||^2
  (weights 1.0 / 0.5 / 0.2 as in the paper).

Arms: wtm-routing / uniform / patch-shuffle / slot-shuffle / no-r-adaptive
  (all trained) + hash-by-pose (non-parametric, oracle geometry, untrained).

Eval on held-out worlds: tour region A (writes on) -> A_cos, B_ext (never-
  written region); tour region B -> A_ret (retention), B_after; routing map
  -> purity/spread; also slot-cell argmax map for the report figure.
"""
import json
import time
import numpy as np
import torch

torch.set_num_threads(3)

CFG = dict(
    grid=16, n_patch=16, d_y=32, d_A=64, L=64, eps=1e-6,
    write_scale=0.03, obs_noise=0.05, wall_frac=0.10,
    d_code=128, steps=12000, lr=3e-3,
    lam_d=0.1, w_rep=0.5, w_unv=0.2,
    feat_smooth=0.7, feat_idio=0.7,
    n_train_worlds=6, n_test_worlds=2,
    traj_len=400, eval_seeds=3,
)
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
ARMS = ["wtm-routing", "uniform", "patch-shuffle", "slot-shuffle",
        "no-r-adaptive"]


# ----------------------------- world --------------------------------------
def build_world(seed):
    rng = np.random.default_rng(seed)
    g = CFG["grid"]
    xy = np.stack(np.meshgrid(np.arange(g), np.arange(g), indexing="ij"), -1).reshape(-1, 2) / g
    # smooth random Fourier field
    K = 12
    W = rng.normal(size=(2, K)) * rng.choice([1, 2, 3, 4], size=K)
    b = rng.uniform(0, 2 * np.pi, size=K)
    smooth = np.concatenate([np.sin(xy @ W + b), np.cos(xy @ W + b)], axis=1)  # (256, 24)
    smooth = np.pad(smooth, ((0, 0), (0, CFG["d_y"] - smooth.shape[1])))
    idio = rng.normal(size=(g * g, CFG["d_y"]))
    feat = CFG["feat_smooth"] * smooth + CFG["feat_idio"] * idio
    feat /= np.linalg.norm(feat, axis=1, keepdims=True)
    walls = np.zeros((g, g), dtype=bool)
    interior = [(x, y) for x in range(1, g - 1) for y in range(1, g - 1)]
    for (x, y) in rng.permutation(interior)[: int(CFG["wall_frac"] * len(interior))]:
        walls[x, y] = True
    return feat, walls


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


# ----------------------------- model --------------------------------------
class TinyWTM(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        rng = np.random.default_rng(2000 + seed)
        def lin(i, o, s):
            return torch.nn.Parameter(torch.tensor(rng.normal(size=(i, o)) * s, dtype=torch.float64))
        self.W1 = lin(6, 128, 1 / np.sqrt(6));  self.b1 = lin(1, 128, 0.1)
        self.W2 = lin(128, CFG["d_code"], 1 / np.sqrt(128)); self.b2 = lin(1, CFG["d_code"], 0.1)
        self.P_A = lin(CFG["d_code"], CFG["d_A"], 1 / np.sqrt(CFG["d_code"]))
        self.P_C = lin(CFG["d_code"], CFG["d_y"], 1 / np.sqrt(CFG["d_code"]))
        self.G_A = lin(CFG["d_A"], CFG["n_patch"], 0.5)
        self.G_C = lin(CFG["d_y"], CFG["n_patch"], 0.5)
        self.Wg1 = lin(CFG["d_y"], CFG["d_y"], 1 / np.sqrt(CFG["d_y"]))
        self.Wg2 = lin(CFG["d_y"], CFG["d_y"], 1 / np.sqrt(CFG["d_y"]))
        self.WA = lin(CFG["d_A"], CFG["d_A"], 0.3 / np.sqrt(CFG["d_A"]))
        self.logit_scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
        A0 = np.linalg.qr(np.random.default_rng(4000 + seed).normal(size=(CFG["L"], CFG["d_A"])))[0]
        self.register_buffer("A0", torch.tensor(A0 * np.sqrt(CFG["d_A"]), dtype=torch.float64))

    def pose_code(self, x, y, d):
        inp = torch.zeros(6, dtype=torch.float64)
        inp[0], inp[1] = x / CFG["grid"], y / CFG["grid"]
        inp[2 + d] = 1.0
        h = torch.relu(inp @ self.W1 + self.b1[0])
        return torch.tanh(h @ self.W2 + self.b2[0])

    def queries(self, pc):
        QA = (pc @ self.P_A).unsqueeze(1) + self.G_A  # (d_A, N)
        QC = (pc @ self.P_C).unsqueeze(1) + self.G_C  # (d_y, N)
        return QA, QC

    def read(self, A, C, QA, QC):
        logits = (A @ QA + C @ QC) * self.logit_scale  # (L, N)
        logits = logits - logits.max(dim=0, keepdim=True).values
        R = torch.softmax(logits, dim=0)
        return R.T  # (N, L)

    def route(self, R, E):
        r = R.sum(dim=0)
        return (R.T @ E) / (r.unsqueeze(1) + CFG["eps"]), r

    def write(self, A, C, R, Rw, QA, E, valid, arm):
        N = R.shape[0]
        yhat = Rw @ C
        resid = torch.where(valid.unsqueeze(1), E - yhat, torch.zeros_like(E))
        Z_C, r = self.route(Rw, resid)
        gate = torch.sigmoid(C @ self.Wg1 + Z_C @ self.Wg2)
        if arm == "no-r-adaptive":
            alpha = torch.full((CFG["L"],), min(CFG["write_scale"] * N / CFG["L"], 1.0), dtype=torch.float64)
        else:
            alpha = torch.clamp(CFG["write_scale"] * r, 0, 1)
        dC = alpha.unsqueeze(1) * gate * Z_C
        C_new = C + dC
        Z_A, _ = self.route(Rw, QA.T)
        dA = Z_A @ self.WA
        Ahat = A / A.norm(dim=1, keepdim=True)
        dA_perp = dA - (dA * Ahat).sum(1, keepdim=True) * Ahat
        target = Ahat + alpha.unsqueeze(1) * dA_perp / np.sqrt(CFG["d_A"])
        A_new = target / target.norm(dim=1, keepdim=True) * np.sqrt(CFG["d_A"])
        return A_new, C_new, dC


def init_mem(model):
    return model.A0.clone(), torch.zeros(CFG["L"], CFG["d_y"], dtype=torch.float64)


# --------------------------- task plumbing --------------------------------
def make_traj(rng, walls, length):
    """Random walk over free cells; returns list of (x, y, d)."""
    g = CFG["grid"]
    free = [(x, y) for x in range(g) for y in range(g) if not walls[x, y]]
    x, y = free[rng.integers(len(free))]
    out = []
    for _ in range(length):
        d = int(rng.integers(0, 4))
        out.append((x, y, d))
        dx, dy = DIRS[d]
        nx, ny = x + dx, y + dy
        if 0 <= nx < g and 0 <= ny < g and not walls[nx, ny]:
            x, y = nx, ny
    return out


def obs_tensors(feat, walls, x, y, d, noise_rng=None):
    ray = cast_ray(x, y, d, walls)
    E = np.zeros((CFG["n_patch"], CFG["d_y"]))
    valid = np.zeros(CFG["n_patch"], dtype=bool)
    for i, c in enumerate(ray):
        e = feat[c]
        if noise_rng is not None:
            e = e + CFG["obs_noise"] * noise_rng.normal(size=CFG["d_y"])
        E[i] = e
        valid[i] = True
    return (torch.tensor(E, dtype=torch.float64), torch.tensor(valid),
            ray)


def query_loss(model, A, C, feat, walls, pose, target_region=None):
    x, y, d = pose
    pc = model.pose_code(x, y, d)
    QA, QC = model.queries(pc)
    R = model.read(A, C, QA, QC)
    yhat = R @ C
    E, valid, ray = obs_tensors(feat, walls, x, y, d)
    mask = valid.clone()
    t = np.zeros((CFG["n_patch"], CFG["d_y"]))
    for i, c in enumerate(ray):
        t[i] = feat[c]
    t = torch.tensor(t, dtype=torch.float64)
    if target_region is not None:
        for i, c in enumerate(ray):
            if (c % CFG["grid"]) // 8 != target_region:
                mask[i] = False
    if mask.sum() == 0:
        return None, None
    se = ((yhat - t) ** 2).sum(dim=1)
    return se[mask].mean(), (R, QA)


# ------------------------------ training ----------------------------------
def train_arm(arm, seed):
    torch.manual_seed(100 + seed)
    np.random.seed(100 + seed)
    model = TinyWTM(seed)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    worlds = [build_world(s) for s in list(np.random.default_rng(900 + seed).integers(0, 10_000, CFG["n_train_worlds"]))]
    rng = np.random.default_rng(700 + seed)
    A, C = init_mem(model)
    w_idx = 0
    traj = make_traj(rng, worlds[0][1], CFG["traj_len"])
    t_in_traj = 0
    written_poses = []
    losses = []
    for t in range(CFG["steps"]):
        if t_in_traj >= len(traj) - 8:  # new episode: new world segment, reset memory
            w_idx = (w_idx + 1) % len(worlds)
            traj = make_traj(rng, worlds[w_idx][1], CFG["traj_len"])
            t_in_traj = 0
            A, C = init_mem(model)
            written_poses = []
        feat, walls = worlds[w_idx]
        x, y, d = traj[t_in_traj]
        pc = model.pose_code(x, y, d)
        QA, QC = model.queries(pc)
        R = model.read(A, C, QA, QC)
        Rw = R
        if arm == "uniform":
            Rw = torch.full_like(R, 1.0 / CFG["L"])
        elif arm == "patch-shuffle":
            Rw = R[torch.randperm(N_P, generator=torch.Generator().manual_seed(int(rng.integers(1e9)))), :]
        elif arm == "slot-shuffle":
            Rw = R[:, torch.randperm(CFG["L"], generator=torch.Generator().manual_seed(int(rng.integers(1e9))))]
        E, valid, ray = obs_tensors(feat, walls, x, y, d, noise_rng=rng)
        A2, C2, dC = model.write(A, C, R, Rw, QA, E, valid, arm)
        # objectives from post-write memory
        losses_t = []
        q_specs = []
        for k in range(2):  # neighbors: adjacent cells along the two perpendicular directions
            px, py = DIRS[(d + 1) % 4] if k == 0 else DIRS[(d + 3) % 4]
            nx, ny = x + px, y + py
            if 0 <= nx < CFG["grid"] and 0 <= ny < CFG["grid"] and not walls[nx, ny]:
                q_specs.append((nx, ny, d))
        if t_in_traj >= 2:
            j = int(rng.integers(0, t_in_traj))
            q_specs.append(traj[j]); q_specs.append(traj[max(0, j - 1)])
        if t_in_traj < len(traj) - 4:
            j = t_in_traj + 2 + int(rng.integers(0, 3))
            q_specs.append(traj[j]); q_specs.append(traj[j + 1])
        got = 0
        for qi, q in enumerate(q_specs):
            l, _ = query_loss(model, A2, C2, feat, walls, q)
            if l is None:
                continue
            w = 1.0 if qi < 2 else (CFG["w_rep"] if qi < 4 else CFG["w_unv"])
            losses_t.append(w * l)
            got += 1
        if got:
            loss = torch.stack(losses_t).sum() + CFG["lam_d"] * (dC ** 2).sum() / dC.numel()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
        A, C = A2.detach(), C2.detach()
        written_poses.append((x, y, d))
        t_in_traj += 1
    return model, float(np.mean(losses[-500:]))


# ------------------------------ evaluation --------------------------------
def evaluate(model, arm, seed):
    rng = np.random.default_rng(5000 + seed)
    out = []
    for w_seed in np.random.default_rng(8000 + seed).integers(0, 10_000, CFG["n_test_worlds"]):
        feat, walls = build_world(int(w_seed))
        A, C = init_mem(model)
        g = CFG["grid"]

        def region(c):
            return 0 if (c % g) < 8 else 1

        def tour(rid):
            nonlocal A, C
            cells = [c for c in range(g * g) if region(c) == rid]
            for _ in range(4):
                for c in rng.permutation(cells):
                    x, y = c % g, c // g
                    d = int(rng.integers(0, 4))
                    pc = model.pose_code(x, y, d)
                    QA, QC = model.queries(pc)
                    R = model.read(A, C, QA, QC)
                    if arm == "hash-by-pose":
                        Rw = np.zeros_like(R.detach().numpy())
                        for i, cc in enumerate(cast_ray(x, y, d, walls)):
                            Rw[i, cc % CFG["L"]] = 1.0
                        Rw = torch.tensor(Rw, dtype=torch.float64)
                    else:
                        Rw = R
                    E, valid, ray = obs_tensors(feat, walls, x, y, d)
                    v = valid.clone()
                    for i, cc in enumerate(ray):
                        if region(cc) != rid:
                            v[i] = False
                    A, C, _ = model.write(A, C, R, Rw, QA, torch.tensor(E), torch.tensor(v), arm)

        def ev(rid):
            cells = [c for c in range(g * g) if region(c) == rid]
            sel = rng.choice(cells, size=min(32, len(cells)), replace=False)
            per = [[] for _ in range(CFG["n_patch"])]
            with torch.no_grad():
                for c in sel:
                    x, y = c % g, c // g
                    for d in range(4):
                        pc = model.pose_code(x, y, d)
                        QA, QC = model.queries(pc)
                        ray = cast_ray(x, y, d, walls)
                        if arm == "hash-by-pose":
                            R = np.zeros((CFG["n_patch"], CFG["L"]))
                            for i, cc in enumerate(ray):
                                R[i, cc % CFG["L"]] = 1.0
                            yhat = (R @ C.detach().numpy())
                        else:
                            R = model.read(A, C, QA, QC)
                            yhat = (R @ C).numpy()
                        for i, cc in enumerate(ray):
                            if region(cc) == rid:
                                t = feat[cc]
                                p = yhat[i]
                                per[i].append(float(np.dot(p, t) / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-9)))
            return [float(np.mean(v)) if v else None for v in per]

        def rmap():
            M = np.zeros((CFG["L"], g * g))
            with torch.no_grad():
                for c in range(g * g):
                    x, y = c % g, c // g
                    for d in range(4):
                        ray = cast_ray(x, y, d, walls)
                        if arm == "hash-by-pose":
                            R = np.zeros((CFG["n_patch"], CFG["L"]))
                            for i, cc in enumerate(ray):
                                R[i, cc % CFG["L"]] = 1.0
                        else:
                            pc = model.pose_code(x, y, d)
                            QA, QC = model.queries(pc)
                            R = model.read(A, C, QA, QC).detach().numpy()
                        for i, cc in enumerate(ray):
                            M[:, cc] += R[i]
            return M

        tour(0)
        A_cos, B_cos = ev(0), ev(1)
        mapA = rmap()
        tour(1)
        A_ret, B_after = ev(0), ev(1)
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
        out.append(dict(A_near=float(np.mean([v for v in A_cos[:4] if v is not None])),
                        A_all=float(np.mean([v for v in A_cos if v is not None])),
                        B_ext=float(np.mean([v for v in B_cos if v is not None])),
                        A_ret=float(np.mean([v for v in A_ret if v is not None])),
                        B_after=float(np.mean([v for v in B_after[:4] if v is not None])),
                        purity=float(np.mean(pur)), spread=float(np.mean(spr)),
                        mapA=mapA, world=int(w_seed)))
    return out


N_P = CFG["n_patch"]

if __name__ == "__main__":
    import sys
    arms = sys.argv[1].split(",") if len(sys.argv) > 1 else ARMS
    seeds = [int(s) for s in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0", "1"])]
    all_res = []
    for arm in arms:
        for seed in seeds:
            t0 = time.time()
            if arm == "hash-by-pose":
                model, tl = TinyWTM(seed), None
            else:
                model, tl = train_arm(arm, seed)
            evs = evaluate(model, arm, seed)
            agg = {k: float(np.mean([e[k] for e in evs])) for k in
                   ["A_near", "A_all", "B_ext", "A_ret", "B_after", "purity", "spread"]}
            all_res.append(dict(arm=arm, seed=seed, train_loss_tail=tl, worlds=evs, agg=agg))
            print(f"{arm:13s} seed{seed} ({time.time()-t0:.0f}s) trainloss={tl} "
                  f"A={agg['A_all']:.3f} B_ext={agg['B_ext']:.3f} A_ret={agg['A_ret']:.3f} "
                  f"B_after={agg['B_after']:.3f} purity={agg['purity']:.3f} spread={agg['spread']:.2f}",
                  flush=True)
            np.savez_compressed(f"q2l_maps_{arm}_{seed}.npz",
                                mapA=evs[0]["mapA"], world=evs[0]["world"])
    with open("q2_learned_results.json", "w") as f:
        json.dump(dict(cfg=CFG, results=[{k: v for k, v in r.items() if k != "worlds"} | 
                   dict(worlds=[{kk: vv for kk, vv in w.items() if kk != "mapA"} for w in r["worlds"]])
                   for r in all_res]), f, indent=1)
    print("saved q2_learned_results.json")
