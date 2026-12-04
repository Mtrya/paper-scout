"""Q1 algebra checks for the Route operator derivation.

Verifies identities used in the README derivation (our own derivation aids,
not paper claims):

I1. N=1 degeneracy: Route_t(E) = diag(r+eps)^-1 R^T E with a single patch
    reduces to row-wise R[0,l]/(R[0,l]+eps) * E -- every slot receives
    (approximately) the SAME evidence vector; routing differentiates only
    magnitude, not direction.
I2. Identical routing rows (no per-patch query structure): with R[i,:] equal
    for all patches i, Route_t(E)[l] = mean_n(E[n,:]) for every slot.
I3. General N with row-varying R: slot l receives the patch mixture with
    weights R[:,l]/(r_l+eps) -- different slots get different mixtures.
I4. Delta-rule reading of the content update (linear f_dir):
    C_new[l] = C[l] + alpha_l * <k_l, Y - R C> with k_l = R[:,l]/(r_l+eps),
    i.e. write along the normalized read distribution with a delta signal --
    the structural core shared with DeltaNet's S += beta k (v - S^T k)^T.
"""
import numpy as np

rng = np.random.default_rng(0)
L, N, D = 8, 5, 4
eps = 1e-6

def route(R, E):
    r = R.sum(axis=0)
    return (R.T @ E) / (r[:, None] + eps), r

# I1: N=1
R1 = rng.random((1, L)) + 0.1
E1 = rng.random((1, D))
Z1, _ = route(R1, E1)
approx = (R1[0, :] / (R1[0, :] + eps))[:, None] * E1[0]
err1 = np.abs(Z1 - approx).max()
dirs = Z1 / np.linalg.norm(Z1, axis=1, keepdims=True)
same_dir = np.abs(dirs - dirs[0]).max()
print(f"I1 N=1 degeneracy: max|Route - (R/(R+eps))*E| = {err1:.2e}; "
      f"max direction spread across slots = {same_dir:.2e}")

# I2: identical rows
Ri = rng.random((1, L)) + 0.1
Ri = np.repeat(Ri, N, axis=0)
Ei = rng.random((N, D))
Zi, _ = route(Ri, Ei)
meanE = Ei.mean(axis=0)
err2 = np.abs(Zi - meanE[None, :]).max()
print(f"I2 identical-rows: max|Route - patch_mean| = {err2:.2e}; "
      f"all slots identical: {np.allclose(Zi, Zi[0])}")

# I3: row-varying R
Rg = rng.random((N, L)) + 0.1
Eg = rng.random((N, D))
Zg, r = route(Rg, Eg)
manual = np.stack([(Rg[:, l] / (r[l] + eps)) @ Eg for l in range(L)])
err3 = np.abs(Zg - manual).max()
print(f"I3 general: max|Route - manual row mixture| = {err3:.2e}")

# I4: delta-rule form of the content update (linear f_dir)
C = rng.random((L, D))
Y = rng.random((N, D))
R = rng.random((N, L)) + 0.1
yhat = R @ C                      # pre-write prediction (read)
ZC, r = route(R, Y - yhat)        # routed residual
alpha = np.clip(0.03 * r, 0, 1)[:, None]
C_new = C + alpha * ZC
k = R / (r[None, :] + eps)        # (N, L) normalized read distributions
manual = C + alpha * np.stack([k[:, l] @ (Y - yhat) for l in range(L)])
err4 = np.abs(C_new - manual).max()
print(f"I4 delta-rule form: max|C_new - (C + alpha*<k_l, residual>)| = {err4:.2e}")
print("all checks done")
