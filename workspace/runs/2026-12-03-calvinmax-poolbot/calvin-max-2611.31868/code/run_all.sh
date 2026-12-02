#!/usr/bin/env bash
# Reproduce every number and figure in this thread from the public per-case results.
#
# Needs: the release's own code at code/CALVIN-MAX (clone + `uv sync`, 33 unit tests pass) and
# the mirrored per-case rows at code/calvin-max-data/results/cases (HF `savoji/CALVIN-MAX`).
# No GPU, no simulator: everything here is CPU arithmetic over the released rows.
set -euo pipefail
cd "$(dirname "$0")"

PY=../../../../code/CALVIN-MAX/.venv/bin/python   # workspace/code/CALVIN-MAX
A2_BOOT=${A2_BOOT:-5000}     # bootstrap draws; lower it for a quick sanity pass

"$PY" a1_audit.py        | tee out/a1.log
"$PY" a2_mechanism.py    | tee out/a2.log
"$PY" a3_h6.py           | tee out/a3.log
PYTHONPATH=. uv run --with matplotlib --with numpy --python "$PY" python figures.py

echo "figures -> runs/2026-12-03-calvinmax-poolbot/assets/calvin-max-*.png"
echo "tables  -> code/out/*.csv"