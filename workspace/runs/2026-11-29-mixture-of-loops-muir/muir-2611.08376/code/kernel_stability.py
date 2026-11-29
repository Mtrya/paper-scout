"""Check the numerical motivation for Muir's boundary-pivoted chunkwise kernel.

At chunk size C=256, the naive factorization pi_{t,s} = pi_t / pi_s divides
keys by the cumulative prefix decay.  On fast-decaying channels pi_s underflows
float32 (min normal ~1.18e-38), so K / pi_s overflows even though every
relative decay pi_{t,s} is in (0, 1].  The boundary pivot splits the decay at
the last index of the left half, keeping both factors in (0, 1].
"""

import json
from pathlib import Path

import numpy as np

C, D = 256, 128
rng = np.random.default_rng(0)
# Fast channel-wise decay: log alpha in [-2, -0.5] per step.
log_alpha = -rng.uniform(0.5, 2.0, size=(C, D))
Lambda = np.cumsum(log_alpha, axis=0)
K = rng.standard_normal((C, D)).astype(np.float32)
K_hat = (K * rng.uniform(0.2, 1.0, size=(C, D))).astype(np.float32)

# Naive factorization, float32.
with np.errstate(over="ignore", invalid="ignore"):
    K_over_pi = (K / np.exp(Lambda)).astype(np.float32)
    T_naive = K_hat @ K_over_pi.T
naive_bad = float(np.mean(~np.isfinite(T_naive)))

# Boundary-pivoted factorization, float32.
p = C // 2 - 1
pi_R = np.exp(Lambda[p + 1:] - Lambda[p]).astype(np.float32)   # rows p+1..C-1
pi_L = np.exp(Lambda[p] - Lambda[:p + 1]).astype(np.float32)   # rows 0..p
T_cross = (K_hat[p + 1:] * pi_R) @ (K[:p + 1] * pi_L).T
pivot_bad = float(np.mean(~np.isfinite(T_cross)))

# Float64 reference on the cross block.
pi_R64 = np.exp(Lambda[p + 1:] - Lambda[p])
pi_L64 = np.exp(Lambda[p] - Lambda[:p + 1])
T_ref = (K_hat[p + 1:].astype(np.float64) * pi_R64) @ (K[:p + 1].astype(np.float64) * pi_L64).T
finite = np.isfinite(T_cross)
rel = float(np.abs(T_cross[finite] - T_ref[finite]).max() / np.abs(T_ref).max())

out = {
    "C": C,
    "D": D,
    "min_pi_s_float32": float(np.exp(Lambda).min()),
    "log10_min_pi_s": float(np.log10(np.exp(Lambda).min())),
    "naive_nonfinite_fraction": naive_bad,
    "pivoted_nonfinite_fraction": pivot_bad,
    "pivoted_max_rel_error_vs_float64": rel,
}
Path("kernel_stability.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
