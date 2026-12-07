"""Run the full stage-B probe battery in ONE process (warp kernels compile once).

  colab exec -s <session> -f run_all.py

Order: calibration first (blocks everything if it fails), then all counterfactual
arms. Each arm is dumped to /content/out/<arm>.json immediately and skipped on
re-run, so a dropped link only costs the unfinished arms.
"""
import sys

sys.path.insert(0, "/content")
import nedo_probe as P  # noqa: E402

shared = P.build_shared()
P.stage_calib(shared)
P.stage_arms(shared, [
    "native", "grad_zero", "grad_const", "grad_shuffle",
    "scale_frozen_init", "scale_fixed_1",
    "k05", "k10", "k20", "k30",
    "datoff15", "datoff30",
    "hist_predicted",
])
print("ALL ARMS DONE", flush=True)
