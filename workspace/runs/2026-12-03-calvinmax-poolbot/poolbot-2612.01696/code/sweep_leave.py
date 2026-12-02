"""Q1: sweep the planner's leave margin (leave_cushion_m) on all 1024 seeded racks.

Racks 0-511 are the paper's development layouts, 512-1023 the held-out ones; both come from
planner_v1.make_racks(seed=8101), so the layouts are the paper's own and every configuration sees the same ones.
Only leave_cushion_m changes: it is a condition of success inside the planner's Monte Carlo scoring
(planner_v1.py:1256, code 4 = the cue ball stops inside the margin while other balls are left), not a reward.

    uv run --with numpy --with torch --with gymnasium python sweep_leave.py
"""
import csv
import json
from pathlib import Path

import harness as H

LEAVES = [0.0, 0.02, 0.04, 0.06, 0.08, 0.12]
OUT = Path(__file__).resolve().parent / "results"
COLS = ["rack", "shot", "success", "scratch", "called_potted", "speed", "daz_deg", "p_select", "p_rescore",
        "code3", "code4", "d_cushion", "d_cushion_rest", "theta_deg", "away", "e_min_deg", "cut_deg", "D_cg"]


def main():
    OUT.mkdir(exist_ok=True)
    rows_all, summary = {}, {}
    for leave in LEAVES:
        params = dict(json.loads(H.CONFIG.read_text())["planner"]["params"], leave_cushion_m=leave)
        s, rows, racks = H.run(params=params, n_racks=1024)
        tag = f"leave{leave:.2f}"
        summary[tag] = dict(
            leave_m=leave,
            dev=H.aggregate(s, [r for r in rows if r["rack"] < 512], racks, tag + "/dev", mask=[i < 512 for i in range(1024)]),
            heldout=H.aggregate(s, [r for r in rows if r["rack"] >= 512], racks, tag + "/heldout", mask=[i >= 512 for i in range(1024)]),
        )
        rows_all[tag] = rows
        h = summary[tag]["heldout"]
        print(f"{tag}: held-out clear {h['clear_rate']['40']:.3f}  scratch {h['scratches']}  stuck {h['stuck']}  "
              f"code4 {h['code4_share']:.3f}  realized {h['realized_success']:.3f}", flush=True)

    (OUT / "leave_sweep.json").write_text(json.dumps(summary, indent=1))
    with (OUT / "pershot_leave040_heldout.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows_all["leave0.04"]:
            if r["rack"] >= 512:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    with (OUT / "pershot_leave000_heldout.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows_all["leave0.00"]:
            if r["rack"] >= 512:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()