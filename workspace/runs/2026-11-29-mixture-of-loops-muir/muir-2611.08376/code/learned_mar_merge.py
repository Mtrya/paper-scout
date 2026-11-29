"""Merge the per-variant learned-MAR runs into one packet JSON and draw the
Phase-B figure (accuracy by bucket, learned erase rate, row energy, gain vs
row RMS with fitted power-law exponent)."""

import json
from pathlib import Path

import learned_mar as lm

HERE = Path(__file__).resolve().parent
RUN = HERE.parent.parent

variants = {}
config = None
for v in ("unit", "static", "dynamic"):
    p = HERE / f"learned_mar_{v}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text())
    variants[v] = d["variants"][v]
    config = config or d["config"]

combined = dict(config=config or {}, variants=variants)
(HERE / "learned_mar.json").write_text(json.dumps(combined, indent=2))
print(f"wrote {HERE / 'learned_mar.json'}")
if config is not None:
    lm.make_figure(combined, RUN / "assets" / "muir-learned-mar.png")
    print(f"wrote {RUN / 'assets' / 'muir-learned-mar.png'}")
