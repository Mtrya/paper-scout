"""CPU instrument for PoolBot's planner (planner_v1.run_config) with per-shot capture.

Why this exists: the published repo's planner is the post-paper rack8 r16 revision (bank/legal/push/defer,
pot speeds .2-.8 m/s) and its CPU world has no sliding phase and no follow spin, so nothing here can reproduce
the paper's 79.1%. These runs are for relative comparisons and for the geometry of where shots are lost.

Captured per shot: the cue ball's pose and commanded launch at the decision, the launch error actually drawn,
the cue ball's rest, the planner's own rescore code histogram (code 4 = "cue ball stops inside the leave
margin while other balls are left"), and the geometry the decision was made in.
"""
import json
import sys
from pathlib import Path

import numpy as np

THREAD = Path(__file__).resolve().parent
REPO = THREAD.parents[3] / "code" / "PoolBot"
sys.path.insert(0, str(REPO / "poolbot"))

import planner_v1 as PL  # noqa: E402

CONFIG = RECONFIG = REPO / "poolbot" / "config_rack8.json"


def load_world(params=None):
    cfg = json.loads(CONFIG.read_text())
    P = dict(params if params is not None else cfg["planner"]["params"])
    W = PL.load(params=P)
    return W, cfg


def make_racks(W, n=1024, seed=8101):
    return PL.make_racks(W, n, seed)


def _cushion_side(W, q):
    """0 if the x cushion is nearest, 1 for y; q (2,)."""
    return 0 if (W.X - abs(q[0])) <= (W.Y - abs(q[1])) else 1


def _stroke_angle_deg(W, q, d):
    """Angle (deg) between the launch direction d and the nearest cushion's tangent line (Fig. 4a's theta)."""
    if _cushion_side(W, q) == 0:
        return float(np.degrees(np.arctan2(abs(d[0]), abs(d[1]))))
    return float(np.degrees(np.arctan2(abs(d[1]), abs(d[0]))))


def _away_from_cushion(W, q, d):
    """True if the launch direction points away from the nearest cushion (the Fig. 4a regime)."""
    if _cushion_side(W, q) == 0:
        return bool(d[0] * np.sign(q[0]) < 0)
    return bool(d[1] * np.sign(q[1]) < 0)


def run(params=None, cfg=None, execution_ideal=False, n_racks=1024, seed=8101, capture_racks=None):
    """One planner run on racks 0..n_racks-1 (rack r from rng([seed, r])). Returns (summary, shots, racks)."""
    W, full = load_world(params)
    cfg = dict(cfg if cfg is not None else full["planner"]["cfg"])
    racks = make_racks(W, n_racks, seed)
    cap = {"sim": [], "mc": []}
    orig_sim, orig_mc, orig_draw = W.simulate, W.mc_choose, PL.draw_errors

    def sim(pos, vel, alive, **kw):
        res = orig_sim(pos, vel, alive, **kw)
        cap["sim"].append(dict(cue=pos[:, 0].copy(), vel=vel[:, 0].copy(),
                               rest=res["pos"][:, 0].copy(), potted=np.asarray(res["potted"])[:, 0] >= 0))
        return res

    def mc(c, jobs, rngs):
        out = orig_mc(c, jobs, rngs)
        cap["mc"].append([dict(p_select=o["p_select"], p_rescore=o["p_rescore"],
                               codes=o["rescore_codes"]) for o in out])
        return out

    def ideal_draw(rng, n, c, P):
        d = orig_draw(rng, n, c, P)
        if n == 1:
            return np.zeros(1), np.zeros(1), np.zeros(1, bool)
        return d

    W.simulate, W.mc_choose = sim, mc
    if execution_ideal:
        PL.draw_errors = ideal_draw
    try:
        r = PL.run_config(W, cfg, racks, seed)
    finally:
        W.simulate, W.mc_choose, PL.draw_errors = orig_sim, orig_mc, orig_draw

    log = r["shots"]
    flat_sim = [dict(rack=j, **{k: group[k][j] for k in ("cue", "vel", "rest", "potted")})
                for group in cap["sim"] for j in range(len(group["cue"]))]
    flat_mc = [dict(rack=j, **m) for group in cap["mc"] for j, m in enumerate(group)]
    assert len(flat_sim) == len(log) == len(flat_mc), (len(flat_sim), len(log), len(flat_mc))

    keep = capture_racks
    rows = []
    for s, a, m in zip(log, flat_sim, flat_mc):
        q, d = a["cue"], a["vel"] / max(float(np.hypot(*a["vel"])), 1e-12)
        row = dict(rack=s["rack"], shot=s["shot"], success=bool(s["success"]), scratch=bool(s["scratch"]),
                   called_potted=bool(s["called_potted"]), reposition=bool(s["reposition"]), nudge=bool(s["nudge"]),
                   speed=float(s["speed"]), daz_deg=float(s["launch_err_deg"]), edge=bool(s["edge"]),
                   p_select=float(s["p_select"]), p_rescore=float(s["p_rescore"]),
                   code0=m["codes"][0], code1=m["codes"][1], code2=m["codes"][2],
                   code3=m["codes"][3], code4=m["codes"][4], n_draws=sum(m["codes"]),
                   d_cushion=float(W.leave(q[None])[0]), d_cushion_rest=float(W.leave(a["rest"][None])[0]),
                   theta_deg=_stroke_angle_deg(W, q, d), away=_away_from_cushion(W, q, d),
                   e_min_deg=float(W.min_elevation_deg(np.asarray(PL.exit_distance(q[None], -d[None], W.a, W.b)))[0]),
                   cut_deg=float(s["cut_deg"]), D_cg=float(s["D_cg"]))
        if keep is None or row["rack"] in keep:
            rows.append(row)
    return r["summary"], rows, r["racks"]


def aggregate(summary, rows, racks, tag, mask=None, max_shots=40):
    """Counts for a subset of racks: rows are that subset's shots, racks the run's per-rack arrays, mask its indices."""
    import numpy as np
    clear_at, stuck = np.array(racks["clear_at"]), np.array(racks["stuck"])
    shots_per_rack, scratches_r = np.array(racks["shots"]), np.array(racks["scratches"])
    mask = np.ones(len(clear_at), bool) if mask is None else np.asarray(mask, bool)
    cleared = clear_at > 0
    K = int(mask.sum())
    pots = [x for x in rows if not x["nudge"] and not x["reposition"]]
    scratch = [x for x in rows if x["scratch"]]
    near = [x for x in rows if x["d_cushion"] < 0.08]
    draws = sum(x["n_draws"] for x in pots)
    return dict(tag=tag, racks=K, cleared=int((cleared & mask).sum()),
                clear_rate={str(n): float(np.mean((cleared & (clear_at <= n))[mask])) for n in (16, 24, 40)},
                scratches=int(scratches_r[mask].sum()),
                scratch_rate=float(scratches_r[mask].sum() / max(shots_per_rack[mask].sum(), 1)),
                ended_by_scratch=int((~cleared & ~stuck & (shots_per_rack < max_shots))[mask].sum()),
                stuck=int(stuck[mask].sum()), shots=len(rows), pots=len(pots),
                realized_success=sum(x["success"] for x in pots) / max(len(pots), 1),
                mean_shots=float(shots_per_rack[mask].mean()),
                mean_potted=float(np.mean(np.array(racks["potted"])[mask])),
                code4_share=sum(x["code4"] for x in pots) / max(draws, 1),
                code3_share=sum(x["code3"] for x in pots) / max(draws, 1),
                leave_violations=sum(1 for x in pots if x["d_cushion_rest"] < 0.04),
                scratch_near8=sum(1 for x in scratch if x["d_cushion"] < 0.08),
                scratch_8_20=sum(1 for x in scratch if 0.08 <= x["d_cushion"] < 0.20),
                scratch_far20=sum(1 for x in scratch if x["d_cushion"] >= 0.20),
                scratch_rate_near8=sum(1 for x in scratch if x["d_cushion"] < 0.08) / max(len(near), 1),
                scratch_rate_far8=sum(1 for x in scratch if x["d_cushion"] >= 0.08) / max(len(rows) - len(near), 1),
                near8_share=len(near) / max(len(rows), 1))
