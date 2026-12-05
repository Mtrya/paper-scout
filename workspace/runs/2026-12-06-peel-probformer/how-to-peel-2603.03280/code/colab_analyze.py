# Colab audit stage 2: walk extracted apple dataset, compute label/force statistics.
import os, json, glob, pickle, time
from pathlib import Path
import numpy as np

WORK = Path("/content/peel_audit")
os.chdir(WORK)
t0 = time.time()

SEG_LEN = 15  # frames per segment (repo: segment_len=15 at 10 Hz)

def read_labels_csv(p):
    import csv
    labels = []
    with open(p) as f:
        for row in csv.DictReader(f):
            if "label" in row:
                labels.append(int(row["label"]))
            elif "final" in row:
                labels.append(int(row["final"]))
    return labels

trajs = []
for score_dir in sorted(Path("apple").iterdir()):
    if not score_dir.is_dir():
        continue
    try:
        score = int(score_dir.name)
    except ValueError:
        continue
    for ts in sorted(score_dir.iterdir()):
        if ts.is_dir():
            trajs.append((score, ts))
print(f"[an] trajectories found: {len(trajs)}", flush=True)

import re
def last_idx(p):
    m = re.search(r"(\d+)(?!.*\d)", Path(p).name)
    return int(m.group(1)) if m else -1

rows = []  # per-frame records, grouped per traj
per_traj = []
for ti, (score, ts) in enumerate(trajs):
    csvs = list(ts.glob("label*.csv"))
    if not csvs:
        continue
    seg_labels = read_labels_csv(csvs[0])
    pkls = sorted(ts.glob("data_*.pkl"), key=last_idx)
    if not pkls:
        continue
    F = np.zeros((len(pkls), 3), dtype=np.float32)
    TQ = np.zeros((len(pkls), 3), dtype=np.float32)
    A = np.zeros((len(pkls), 6), dtype=np.float32)
    ok = 0
    for i, p in enumerate(pkls):
        try:
            with open(p, "rb") as f:
                d = pickle.load(f)
            fo = np.asarray(d["observation"]["force"], dtype=np.float32)
            F[i] = fo[:3]; TQ[i] = fo[3:6]
            A[i, :3] = d["action"]["eef_delta_pos"]; A[i, 3:] = d["action"]["eef_delta_rot"]
            ok += 1
        except Exception:
            pass
    if ok < len(pkls) * 0.5:
        continue
    fm = np.linalg.norm(F, axis=1)
    tm = np.linalg.norm(TQ, axis=1)
    seg_of_frame = np.minimum(np.arange(len(pkls)) // SEG_LEN, len(seg_labels) - 1)
    lab = np.array([seg_labels[k] if k < len(seg_labels) else 5 for k in seg_of_frame])
    rows.append(dict(score=score, F=fm, TQ=tm, lab=lab, A=A, ok=ok))
    per_traj.append(dict(score=score, n_frames=int(ok), n_seg=len(seg_labels),
                         dur_s=ok / 10.0, ts=str(ts)))
    if (ti + 1) % 25 == 0:
        print(f"[an] {ti+1}/{len(trajs)} trajs, t={time.time()-t0:.0f}s", flush=True)

print(f"[an] usable trajectories: {len(rows)}", flush=True)

by_score_traj = {}
for r in rows:
    by_score_traj.setdefault(r["score"], []).append(r)
score_hist = {int(k): len(v) for k, v in sorted(by_score_traj.items())}

allF = np.concatenate([r["F"] for r in rows])
allTQ = np.concatenate([r["TQ"] for r in rows])
allL = np.concatenate([r["lab"] for r in rows])

def stats_by_label(vals, labs, max_lab=5):
    out = {}
    for L in range(max_lab + 1):
        v = vals[labs == L]
        if len(v):
            out[int(L)] = dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)),
                               p25=float(np.percentile(v, 25)), p75=float(np.percentile(v, 75)),
                               p95=float(np.percentile(v, 95)))
    return out

from scipy import stats as st
force_by_label = stats_by_label(allF, allL)
tq_by_label = stats_by_label(allTQ, allL)

labs_u = sorted(set(allL.tolist()) & {0, 1, 2, 3, 4})
groups = [allF[allL == L] for L in labs_u]
if len(groups) >= 2:
    H, p_kw = st.kruskal(*groups)
else:
    H, p_kw = float("nan"), float("nan")

def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(st.mannwhitneyu(a, b).statistic) / (len(a) * len(b))

pair_auc = {f"{a}_vs_{b}": auc(allF[allL == a], allF[allL == b])
            for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)] if (allL == a).any() and (allL == b).any()}

# failure morphology: global score <=2 vs >=7
def morph(scores_cmp):
    sel = np.concatenate([r["F"] for r in rows if r["score"] in scores_cmp])
    sels = np.concatenate([np.full(len(r["F"]), r["score"]) for r in rows if r["score"] in scores_cmp])
    hi = np.percentile(allF, 95)
    return dict(n=int(len(sel)), mean=float(sel.mean()), median=float(np.median(sel)),
                p95=float(np.percentile(sel, 95)), spike_rate=float((sel > hi).mean()))
morph_fail = morph({0, 1, 2})
morph_good = morph({7, 8, 9})

# force jump at segment-label transitions vs within-segment jitter
jumps, within = [], []
for r in rows:
    F = r["F"]; lab = r["lab"]
    dF = np.abs(np.diff(F))
    ch = np.where(np.diff(lab) != 0)[0]
    jumps += dF[ch].tolist()
    mask = np.ones(len(dF), dtype=bool); mask[ch] = False
    within += dF[mask].tolist()
trans = dict(n_jumps=len(jumps), jump_median=float(np.median(jumps)), jump_p95=float(np.percentile(jumps, 95)),
             within_median=float(np.median(within)), within_p95=float(np.percentile(within, 95)))

# action saturation check (normalized by +/-0.005 in repo pipeline -> |a|<=1)
Aall = np.concatenate([np.abs(r["A"]).reshape(-1) for r in rows])
act = dict(mean=float(Aall.mean()), p95=float(np.percentile(Aall, 95)), frac_gt_0p9=float((Aall > 0.9).mean()),
           frac_gt_1p01=float((Aall > 1.01).mean()))

total_frames = int(sum(r["ok"] for r in rows))
total_seg = int(sum(len(r["lab"]) // 1 for r in rows) and sum(p["n_seg"] for p in per_traj))
audit = dict(
    produce="apple", n_traj=len(rows), n_frames=total_frames, n_segments=int(total_seg),
    score_hist=score_hist,
    annotation=dict(total_frames=total_frames, teleop_minutes=total_frames / 10 / 60,
                    seg_labels=int(total_seg), global_labels=len(rows),
                    median_traj_minutes=float(np.median([p["dur_s"] for p in per_traj]) / 60)),
    force_by_label=force_by_label, torque_by_label=tq_by_label,
    kruskal_H=float(H), kruskal_p=float(p_kw), pair_auc=pair_auc,
    morph_fail=morph_fail, morph_good=morph_good, transitions=trans, action=act,
    per_traj=per_traj,
)
(WORK / "audit_results.json").write_text(json.dumps(audit, indent=1))
print("[an] json saved", flush=True)

# figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(9, 5))
names = {0: "below\nnominal", 1: "nominal", 2: "slightly\nabove", 3: "above", 4: "excessive", 5: "N/A"}
data = [allF[allL == L] for L in range(6)]
bp = ax.boxplot(data, tick_labels=[names.get(L, str(L)) for L in range(6)], showfliers=False, patch_artist=True)
for b in bp["boxes"]:
    b.set_facecolor("#9ecae1")
for i, L in enumerate(range(6)):
    v = allF[allL == L]
    if len(v):
        ax.text(i + 1, np.median(v) + 0.05, f"med={np.median(v):.2f}\nn={len(v)}", ha="center", fontsize=8)
ax.set_ylabel("|F| (N, sensor norm of 3 force axes)")
ax.set_title(f"Apple: wrist force magnitude by annotated thickness category (n_traj={len(rows)})")
fig.tight_layout(); fig.savefig("fig_force_by_label.png", dpi=160); plt.close(fig)

fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharey=False)
picks = []
for want, tag in [(9, "high score"), (5, "mid score"), (1, "fail score")]:
    cands = [r for r in rows if r["score"] == want and len(r["F"]) > 60]
    if not cands:
        cands = [r for r in rows if (r["score"] <= 2 if want == 1 else r["score"] >= 5) and len(r["F"]) > 60]
    if cands:
        picks.append((tag, cands[0]))
cmap = {0: "#2166ac", 1: "#67a9cf", 2: "#f4a582", 3: "#ef8a62", 4: "#b2182b", 5: "#bbbbbb"}
for axi, (tag, r) in zip(axes, picks):
    t = np.arange(len(r["F"])) / 10.0
    for L in range(6):
        m = r["lab"] == L
        if m.any():
            axi.scatter(t[m], r["F"][m], s=3, color=cmap[L], label=names.get(L, str(L)).replace("\n", " "))
    axi.set_title(f"global score {r['score']} ({tag})  |F| trace, colored by segment thickness label")
    axi.set_xlabel("time (s) at 10 Hz"); axi.set_ylabel("|F| (N)")
axes[0].legend(fontsize=7, loc="upper right", markerscale=4)
fig.tight_layout(); fig.savefig("fig_force_traces.png", dpi=160); plt.close(fig)
print(f"[an] figures saved, elapsed={time.time()-t0:.0f}s", flush=True)
