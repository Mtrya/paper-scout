"""Q2: replay the paper's ideal-launch experiment and stratify the CPU world's losses by cue-ball geometry.

(a) ideal launch  : the planner still scores under the paper's error model, but each commanded launch is set on the
                    cue ball exactly (run_config's one execution draw is zeroed; planning draws untouched).
(b) paper errors  : sigma_az 0.6 deg, 9% edge hits, 0.02 m/s speed noise - the configuration the paper reports.
(c') the CPU world has no cue body, so it cannot produce the paper's pinch (the cue wiping the ball down the
    cushion). What it can do is say whether geometry alone makes near-cushion strokes dangerous. We stratify the
    (b) run by the cue ball's distance to the nearest cushion at the decision and compute the scratch hazard of each
    stratum, plus one arithmetic what-if that applies the paper's own measured contrast (31% vs 0.6%) to this run's
    near-cushion shot frequency.

    uv run --with numpy --with torch --with gymnasium python replay_gap.py
"""
import json
from pathlib import Path

import harness as H

OUT = Path(__file__).resolve().parent / "results"
BINS = [(0.0, 0.08, "<8 cm"), (0.08, 0.20, "8-20 cm"), (0.20, 9.0, ">20 cm")]


def strata(rows, label):
    out = {}
    for lo, hi, name in BINS:
        sel = [r for r in rows if lo <= r["d_cushion"] < hi]
        pots = [r for r in sel if not r["nudge"] and not r["reposition"]]
        out[name] = dict(shots=len(sel), pots=len(pots), scratches=sum(r["scratch"] for r in sel),
                         scratch_rate=sum(r["scratch"] for r in sel) / max(len(sel), 1),
                         success=sum(r["success"] for r in sel) / max(len(sel), 1),
                         away=sum(1 for r in sel if r["away"]) / max(len(sel), 1),
                         away_near_cone=sum(1 for r in sel if r["away"] and r["theta_deg"] > 2.5),
                         mean_e_min=sum(r["e_min_deg"] for r in sel) / max(len(sel), 1))
    out["all"] = dict(shots=len(rows), pots=sum(1 for r in rows if not r["nudge"]), label=label)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    params = json.loads(H.CONFIG.read_text())["planner"]["params"]

    s_a, rows_a, r_a = H.run(params=params, n_racks=1024, execution_ideal=True)
    a = dict(dev=H.aggregate(s_a, [r for r in rows_a if r["rack"] < 512], r_a, "ideal/dev", mask=[i < 512 for i in range(1024)]),
             heldout=H.aggregate(s_a, [r for r in rows_a if r["rack"] >= 512], r_a, "ideal/heldout", mask=[i >= 512 for i in range(1024)]))
    print("ideal launch:", a["heldout"]["clear_rate"], a["heldout"]["scratches"], a["heldout"]["cleared"], flush=True)

    s_b, rows_b, r_b = H.run(params=params, n_racks=1024)
    b = dict(dev=H.aggregate(s_b, [r for r in rows_b if r["rack"] < 512], r_b, "paper/dev", mask=[i < 512 for i in range(1024)]),
             heldout=H.aggregate(s_b, [r for r in rows_b if r["rack"] >= 512], r_b, "paper/heldout", mask=[i >= 512 for i in range(1024)]))
    print("paper errors:", b["heldout"]["clear_rate"], b["heldout"]["scratches"], b["heldout"]["cleared"], flush=True)

    held = [r for r in rows_b if r["rack"] >= 512]
    st = strata(held, "paper errors, held-out")
    near = [r for r in held if r["d_cushion"] < 0.08]
    far = [r for r in held if r["d_cushion"] >= 0.08]
    s_near = sum(r["scratch"] for r in near) / max(len(near), 1)
    s_far = sum(r["scratch"] for r in far) / max(len(far), 1)
    shots_per_rack = len(held) / 512
    exp_cpu = shots_per_rack * (len(near) / len(held) * s_near + len(far) / len(held) * s_far)
    # what-if: near-cushion strokes scratch at the paper's measured 31% instead of the CPU world's rate
    exp_paper = shots_per_rack * ((len(near) / len(held) * 0.31) + (len(far) / len(held) * s_far))
    whatif = dict(near_shots=len(near), near_share=len(near) / len(held), scratch_near_cpu=s_near,
                  scratch_far_cpu=s_far, scratch_per_rack_cpu=exp_cpu, scratch_per_rack_if_near_31pct=exp_paper,
                  paper_scratch_per_game=99 / 512)

    res = dict(ideal=a, paper=b, strata=st, whatif=whatif)
    (OUT / "replay_gap.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(whatif, indent=1))


if __name__ == "__main__":
    main()