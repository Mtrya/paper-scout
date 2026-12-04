"""Rebuild the combined q2_learned_results.json from per-arm logs.

The parallel per-arm processes each wrote the shared JSON path (last writer
wins), so the surviving file holds only one arm. The authoritative raw record
is the per-arm log lines (3-decimal metrics) plus the per-arm map npz files.
This script parses all q2_learned_*.log files into one combined JSON with the
same schema the figures expect.
"""
import json
import re
import glob

rows = []
for path in sorted(glob.glob("q2_learned_*.log")):
    arm = path[len("q2_learned_"):-len(".log")]
    for line in open(path):
        m = re.match(rf"{arm}\s+seed(\d+)\s+\((\d+)s\)\s+trainloss=(\S+)\s+"
                     r"A=([\d.]+)\s+B_ext=([\d.]+)\s+A_ret=([\d.]+)\s+B_after=([\d.]+)\s+"
                     r"purity=([\d.]+)\s+spread=([\d.]+)", line.strip())
        if not m:
            continue
        seed, secs, tl = int(m.group(1)), int(m.group(2)), m.group(3)
        a, b, r_, ba, pu, sp = map(float, m.groups()[3:])
        rows.append(dict(arm=arm, seed=seed, secs=secs, train_loss_tail=tl,
                         agg=dict(A_near=None, A_all=a, B_ext=b, A_ret=r_,
                                  B_after=ba, purity=pu, spread=sp)))
rows.sort(key=lambda r: (r["arm"], r["seed"]))
out = dict(cfg=dict(note="parsed from per-arm logs after a JSON path clobbering "
                         "between parallel per-arm processes; metrics at 3 decimals; "
                         "see probe2d_learned.py for full config"),
           results=rows)
with open("q2_learned_results.json", "w") as f:
    json.dump(out, f, indent=1)
for r in rows:
    a = r["agg"]
    print(f"{r['arm']:13s} seed{r['seed']}  A={a['A_all']:.3f} B_ext={a['B_ext']:.3f} "
          f"A_ret={a['A_ret']:.3f} B_after={a['B_after']:.3f} pur={a['purity']:.3f} spr={a['spread']:.2f}")
print(f"{len(rows)} rows written")
