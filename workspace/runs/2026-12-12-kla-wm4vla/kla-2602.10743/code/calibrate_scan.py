"""Calibration arm: official KLA torch scan vs sequential reference.

Calibration discipline (2026-12-05 lesson): before any probe that closes or
replaces components, the default arm must be proven equivalent to the native
path. Here we verify, in float64 on CPU:

  1. kla_scan_torch(scan_impl="doubling")  == kla_scan_reference (kla_step loop)
  2. kla_scan_torch(scan_impl="associative") == kla_scan_reference
  3. prefill + single-step decode (kla_step) continues the scan exactly
  4. the p->0 limit still matches between scan and reference

Run (workspace root): code/kla-env/bin/python \
  runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/calibrate_scan.py
"""

import sys

sys.path.insert(0, "code/kalman-linear-attention/src")

import torch

from kla.ops.kla_ops import (
    kla_scan_reference,
    kla_scan_torch,
    kla_step,
    init_state,
)

torch.manual_seed(0)

B, L, M, S = 3, 32, 8, 4
v = torch.randn(B, L, M, dtype=torch.float64)
lambda_v = (torch.rand(B, L, M, dtype=torch.float64) * 3 + 0.2)
k = torch.randn(B, L, S, dtype=torch.float64)
q = torch.randn(B, L, S, dtype=torch.float64)
a = (torch.rand(M, S, dtype=torch.float64) * 0.25 + 0.7)   # decay in (0.7, 0.95)
p = (torch.rand(M, S, dtype=torch.float64) * 0.05 + 1e-3)  # process noise > 0

print("== calibration: torch scan vs sequential reference (float64) ==")
for impl in ("doubling", "associative"):
    y_scan, yvar_scan, st_scan = kla_scan_torch(
        v, lambda_v, k, q, a, p, scan_impl=impl
    )
    y_ref, yvar_ref, st_ref = kla_scan_reference(v, lambda_v, k, q, a, p)
    diffs = [
        (y_scan - y_ref).abs().max().item(),
        (yvar_scan - yvar_ref).abs().max().item(),
        (st_scan.lam - st_ref.lam).abs().max().item(),
        (st_scan.eta - st_ref.eta).abs().max().item(),
    ]
    print(f"scan_impl={impl:12s} max|diff| over y/y_var/lam/eta = {max(diffs):.3e}")
    assert max(diffs) < 1e-12, "scan and reference disagree!"

# p -> 0 limit: scan must still match the reference loop. NOTE: with p=0 the
# precision grows like a^-2t (unbounded), so absolute tolerances break down via
# fp64 cancellation in y = eta/lambda at large lambda. Use milder decay and a
# relative-tolerance check, and report the lambda magnitude as evidence.
a_mild = (torch.rand(M, S, dtype=torch.float64) * 0.09 + 0.9)  # (0.9, 0.99)
p_zero = torch.zeros(M, S, dtype=torch.float64)
y_scan0, yvar_scan0, st_scan0 = kla_scan_torch(
    v, lambda_v, k, q, a_mild, p_zero, scan_impl="doubling"
)
y_ref0, yvar_ref0, st_ref0 = kla_scan_reference(v, lambda_v, k, q, a_mild, p_zero)
lam_max = st_scan0.lam.abs().max().item()
rel0 = max(
    ((y_scan0 - y_ref0).abs().max() / y_ref0.abs().max()).item(),
    ((yvar_scan0 - yvar_ref0).abs().max() / yvar_ref0.abs().max()).item(),
    ((st_scan0.lam - st_ref0.lam).abs().max() / st_ref0.lam.abs().max()).item(),
)
print(f"p=0 limit     max lam = {lam_max:.3e}, relative |diff| = {rel0:.3e}")
assert rel0 < 1e-10

# stateful decode: prefill 24 steps with the scan, then 8 single kla_step calls
y_pre, _, st_pre = kla_scan_torch(
    v[:, :24], lambda_v[:, :24], k[:, :24], q[:, :24], a, p, scan_impl="doubling"
)
y_ref_pre, _, st_ref_pre = kla_scan_reference(
    v[:, :24], lambda_v[:, :24], k[:, :24], q[:, :24], a, p
)
assert (st_pre.lam - st_ref_pre.lam).abs().max().item() < 1e-12

state = st_pre
ys = []
for t in range(24, 32):
    y_t, _, state = kla_step(v[:, t], lambda_v[:, t], k[:, t], q[:, t], a, p, state)
    ys.append(y_t)
y_dec = torch.stack(ys, dim=1)
_, _, st_full = kla_scan_torch(v, lambda_v, k, q, a, p, scan_impl="doubling")
y_full, _, _ = kla_scan_torch(v, lambda_v, k, q, a, p, scan_impl="doubling")
d_dec = (y_dec - y_full[:, 24:]).abs().max().item()
d_state = (state.lam - st_full.lam).abs().max().item()
print(f"prefill+decode vs full scan: max|dy| = {d_dec:.3e}, max|dlam| = {d_state:.3e}")
assert d_dec < 1e-12 and d_state < 1e-12

print("CALIBRATION OK: doubling scan == associative scan == sequential reference")
print("(all future probes may use either path; recorded diffs are exact to fp64)")
