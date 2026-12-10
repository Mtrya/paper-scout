"""Proposition 3: the delta rule as a covariance-free Kalman filter, exact version.

Row-wise, each output coordinate of M is a scalar filter
    w_t = w_{t-1} + g_t (z_t - k_t^T w_{t-1}) k_t.
The delta rule fixes g_t = beta.  A Kalman filter uses
    K_t = P_{t-1} k_t / (k_t^T P_{t-1} k_t + R),  P_t = P_{t-1} - P k k^T P/(...) + Q.
Exact bridge: with an isotropic prior P = p I, R = p(1-beta)/beta, Q = 0,
the first gain is exactly beta k.  If the prior is reset to pI before every
step (a fictitious constant-gain filter), the two recursions coincide for all t.
The true KF propagates P, so its gain shrinks and rotates; the delta gain does not.
"""
import numpy as np
from common import unit, rand_unit

rng = np.random.default_rng(11)


def kf_step(w, P, k, z, R, Q):
    Pk = P @ k
    s = k @ Pk + R
    K = Pk / s
    w_new = w + K * (z - k @ w)
    P_new = P - np.outer(Pk, Pk) / s + Q
    return w_new, P_new, K


d = 8
beta, p = 0.5, 1.0
R_eq = p * (1 - beta) / beta
k = rand_unit(rng, d)
z = rand_unit(rng, d)

print("== 1. one-step exact bridge: isotropic prior, R = p(1-beta)/beta ==")
w_d = beta * z * (k @ k) * k  # w0=0, delta gain beta k: w1 = beta (z.k) k
w_k, _, K1 = kf_step(np.zeros(d), p * np.eye(d), k, z, R_eq, 0.0)
print(f"  R = {R_eq:.3f}; ||w_delta - w_kf|| = {np.linalg.norm(w_d - w_k):.3e}")
print(f"  KF gain = {K1[:3]} ...  (beta k = {(beta*k)[:3]} ...)")

print("\n== 2. reset-P each step => exact constant-gain filter ==")
w_d = np.zeros(d)
w_r = np.zeros(d)
for _ in range(50):
    kk, zz = rand_unit(rng, d), rand_unit(rng, d)
    P = p * np.eye(d)
    w_r, _, Kr = kf_step(w_r, P, kk, zz, R_eq, 0.0)
    e = zz - kk @ w_d
    w_d = w_d + beta * e * kk
print(f"  max ||w_delta - w_reset|| over 50 steps = {np.linalg.norm(w_d - w_r):.3e}")

print("\n== 3. true KF propagates P: gain shrinks, delta gain stays beta ==")
w_d = np.zeros(d)
w_k = np.zeros(d)
P = p * np.eye(d)
print(f"  {'t':>3s} {'||K_KF||':>10s} {'||beta k||':>10s} {'||w_d-w_k||':>12s}")
for t in range(1, 51):
    kk, zz = rand_unit(rng, d), rand_unit(rng, d)
    w_k, P, K = kf_step(w_k, P, kk, zz, R_eq, 0.0)
    e = zz - kk @ w_d
    w_d = w_d + beta * e * kk
    if t in (1, 2, 5, 10, 20, 50):
        print(f"  {t:3d} {np.linalg.norm(K):10.4f} {beta:10.4f} "
              f"{np.linalg.norm(w_d-w_k):12.4f}")

print("\n== 4. anisotropic prior: KF gain rotates toward high-variance directions ==")
P_an = np.diag([100.0, 0.01] + [1.0] * (d - 2))
k45 = np.zeros(d)
k45[:2] = 1 / np.sqrt(2)
K_an = P_an @ k45 / (k45 @ P_an @ k45 + 1.0)
g_delta = beta * k45
cos = float(K_an @ g_delta / (np.linalg.norm(K_an) * np.linalg.norm(g_delta)))
print(f"  k = (1,1,0..)/sqrt2, P = diag(100, 0.01, 1..), R = 1")
print(f"  KF gain (coords 1,2) = {K_an[:2]}, magnitude {np.linalg.norm(K_an):.4f}")
print(f"  delta gain (coords 1,2) = {g_delta[:2]}, magnitude {np.linalg.norm(g_delta):.4f}")
print(f"  cosine(K_KF, beta k) = {cos:.4f}  (1.0 means delta cannot rotate)")

print("\n== 5. no Q: forgetting is invisible to the gain, so a repeat looks new ==")
d2 = 16
k_r = np.zeros(d2)
k_r[0] = 1.0
v_r = np.zeros(d2)
v_r[1:] = rng.standard_normal(d2 - 1)
v_r = unit(v_r)
lam, R = 1e-2, 1e-2
print(f"  {'alpha':>6s} {'gap':>4s} {'e_rel':>8s} {'NIS no-Q':>10s} {'NIS with-Q':>11s}")
for alpha in (0.99, 0.90):
    for gap in (0, 5, 20, 50):
        S = np.zeros((d2, d2))
        P_no = np.eye(d2) / lam
        P_q = np.eye(d2) / lam
        S = S + (alpha - 1) * S + 1.0 * np.outer(v_r, k_r)  # beta=1 write
        P_no = P_no - np.outer(P_no @ k_r, P_no @ k_r) / (1 + k_r @ P_no @ k_r)
        P_q = P_q - np.outer(P_q @ k_r, P_q @ k_r) / (1 + k_r @ P_q @ k_r)
        for _ in range(gap):
            kk = np.zeros(d2)
            kk[2:] = rng.standard_normal(d2 - 2)
            kk = unit(kk)
            vv = rand_unit(rng, d2)
            S = S + (alpha - 1) * S + 1.0 * np.outer(vv, kk)
            P_no = P_no - np.outer(P_no @ kk, P_no @ kk) / (1 + kk @ P_no @ kk)
            P_q = P_q / alpha**2
            P_q = P_q - np.outer(P_q @ kk, P_q @ kk) / (1 + kk @ P_q @ kk)
        e = v_r - alpha * (S @ k_r)
        e_rel = np.linalg.norm(e) / np.linalg.norm(v_r)
        n_no = e @ e / (k_r @ P_no @ k_r + R)
        n_q = e @ e / (k_r @ P_q @ k_r + R)
        print(f"  {alpha:6.3f} {gap:4d} {e_rel:8.4f} {n_no:10.4f} {n_q:11.4f}")
print("  e_rel = 1 - alpha^(gap+1): the same content is re-identified as new as the")
print("  gap grows; NIS without a Q term rises, NIS with P/alpha^2 inflation does not.")

print("\n== 6. gain does not shrink => saturated direction keeps being written ==")
d3 = 4
k_s = np.zeros(d3)
k_s[0] = 1.0
v_true = np.array([1.0, 0.5, -0.3, 0.2])
sigma = 0.1
w_d = np.zeros(d3)
w_k = np.zeros(d3)
P = np.eye(d3)
print(f"  {'t':>4s} {'delta update':>13s} {'KF update':>11s} {'delta |e|':>10s} {'KF |e|':>8s}")
for t in range(1, 201):
    z = v_true[0] + sigma * rng.standard_normal()
    e_d = z - k_s @ w_d
    w_d = w_d + beta * e_d * k_s
    e_k = z - k_s @ w_k
    w_k, P, K = kf_step(w_k, P, k_s, z, sigma**2, 0.0)
    if t in (1, 2, 5, 10, 20, 50, 100, 200):
        print(f"  {t:4d} {abs(beta*e_d):13.4f} {abs(K[0]*e_k):11.4f} "
              f"{abs(e_d):10.4f} {abs(e_k):8.4f}")