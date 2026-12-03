#!/bin/bash
# Post-training probes for the Square checkpoint (Q1c / Q3).
# Usage: bash square_probes.sh <ckpt-path> <results-dir> <assets-dir>
set -e
CKPT="$1"
RES="$2"
ASSETS="$3"
V=code/anyh-venv/bin/python
HERE="$(cd "$(dirname "$0")" && pwd)"
ANYH=code/anyh

echo "== 1) off-menu / near-nesting probe on the Square checkpoint =="
cd "$HERE"
$V probe_offmenu.py offmenu_square_results.json "$ASSETS/anyh-offmenu-square.png" "$CKPT"

echo "== 2) closed-loop scaling counterfactual (L=4) =="
cd "$ANYH"
for H in 8 16 32; do
  $V "$HERE/square_eval.py" --ckpt "$CKPT" --h $H --latency 4 --scale_mode h32 --n_episodes 12 \
      --out "$RES/square_L4_h${H}_h32.json" | tail -1
done
for H in 8 16 32; do
  $V "$HERE/square_eval.py" --ckpt "$CKPT" --h $H --latency 4 --scale_mode 1 --n_episodes 12 \
      --out "$RES/square_L4_h${H}_scale1.json" | tail -1
done
$V "$HERE/square_eval.py" --ckpt "$CKPT" --h 32 --latency 4 --scale_mode h8 --n_episodes 12 \
    --out "$RES/square_L4_h32_h8.json" | tail -1

echo "== 3) off-menu closed-loop sanity (native h=11 vs 8/16, L=0) =="
for H in 8 11 16; do
  $V "$HERE/square_eval.py" --ckpt "$CKPT" --h $H --latency 0 --scale_mode h32 --n_episodes 12 \
      --out "$RES/square_L0_h${H}.json" | tail -1
done
echo "ALL DONE"
