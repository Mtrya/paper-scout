# Peel mechanics toy model — "peel vs tear vs cut" operating map for knife peeling.
#
# Derivation track (numbered steps in README):
#   (1) Kendall energy balance, peeling an elastic film at angle theta, per unit width:
#         Gamma_i = p*(1-cos th) + p^2/(2*E_s*h_s)          [p = F/b = flap tension]
#       (both terms positive; elastic term REDUCES the required force)
#       -> p(th) = E*h*[ sqrt(x^2 + 2*Gamma/(E*h)) - x ],  x = 1-cos(th)
#       Limits: p(90 deg) -> Gamma ; p(0) -> sqrt(2*Gamma*E*h)  (finite wall)
#   (2) Bending-boundary-layer correction (linearized beam-column transition):
#         + th^2*sqrt(B*p)/4      [coefficient verified in check armA;
#                                  negligible for thin fruit skin: <0.2% of geom term]
#   (3) Shallow-angle wall is SKIN TEARING: required flap tension b*p(th) exceeds
#       the tear load T_tear = sigma_tear * b * h_s  ->  theta < theta_tear
#         p(th) = sigma_tear*h_s  =>  x_tear = (xc^2 - q^2)/(2q), q = sigma_tear*h_s/(E h),
#         xc^2 = 2*Gamma/(E h)      [exists when sigma_tear*h_s < sqrt(2*Gamma*E*h)]
#   (4) Blade normal-force floor:  N_peel(th) = b*p(th)*(sin th + mu*cos th)
#   (5) Flesh-cut ceiling (Griffith wedge split, chi = 2/pi):
#         N_cut = b_eff*sqrt(R_f*E_f/chi)
#   (6) Thickness control: excess normal force digs deeper,
#         delta(N,th) = sqrt(2*tan(alpha_w)*(N-N_peel)/(k*b))
#
# Deterministic. Outputs: JSON summary + 3 figures.

import json
import math
import sys

import numpy as np

OUT_JSON = sys.argv[1] if len(sys.argv) > 1 else "peel_model_summary.json"
OUT_FIGS = sys.argv[2] if len(sys.argv) > 2 else "."

P = dict(
    b=0.015,           # m, peel-front width (strip width taken by the knife)
    h_s=0.5e-3,        # m, skin thickness
    E_s=20e6,          # Pa, skin modulus
    sigma_tear=1.0e6,  # Pa, skin tear strength (illustrative)
    Gamma_i=50.0,      # J/m^2, skin-flesh interface toughness
    R_f=500.0,         # J/m^2, flesh fracture toughness
    E_f=0.5e6,         # Pa, flesh modulus
    mu=0.2,            # blade-face friction coefficient
    alpha_w=15.0,      # deg, effective wedge half-angle of the edge
    k=1e9,             # N/m^3, Winkler foundation modulus (confined flesh)
    b_eff=2e-3,        # m, effective fracture-process width at the edge
    chi=2 / math.pi,   # wedge-split geometry constant
)

def bend_stiffness(p):
    return p["E_s"] * p["h_s"] ** 3 / 12.0

# ----------------------------- checks (calibration arms first)
def check_armA_bend_coefficient():
    """U_tz = theta^2*sqrt(B*T)/4 and M0 = theta*sqrt(B*T) from the exact
    transition solution u(s)=theta*lf*exp(-s/lf); quadrature verifies the 1/4."""
    B = bend_stiffness(P)
    T = 900.0
    th = 0.35
    lf = math.sqrt(B / T)
    s = np.linspace(0, 25 * lf, 120001)
    u = th * lf * np.exp(-s / lf)
    u2 = np.gradient(u, s)
    u22 = np.gradient(u2, s)
    U_num = np.trapezoid(0.5 * B * u22**2, s)
    U_ana = th**2 * math.sqrt(B * T) / 4.0
    return dict(U_num=U_num, U_ana=U_ana, rel_err=abs(U_num - U_ana) / U_ana,
                M0_rel_err=abs(B * th / lf - th * math.sqrt(B * T)) / (th * math.sqrt(B * T)))

def p_peel(th_rad, Gamma, Eh):
    """Kendall flap tension per unit width (correct + sign; always solvable)."""
    x = 1.0 - math.cos(th_rad)
    return Eh * (math.sqrt(x * x + 2.0 * Gamma / Eh) - x)

def theta_tear(Gamma, Eh, sigma_tear, h_s):
    """Peel angle below which the required flap tension exceeds the skin tear load."""
    q = sigma_tear * h_s / Eh
    xc2 = 2.0 * Gamma / Eh
    if q * q >= xc2:
        return 0.0  # tear load above the tension wall: tearing never binds
    x = (xc2 - q * q) / (2.0 * q)
    return math.degrees(math.acos(1.0 - x))

def n_peel(th_deg, p, b, mu):
    th = math.radians(th_deg)
    return b * p * (math.sin(th) + mu * math.cos(th))

checks = {}
checks["armA_bend"] = check_armA_bend_coefficient()

B = bend_stiffness(P)
Eh = P["E_s"] * P["h_s"]
p_wall = math.sqrt(2 * P["Gamma_i"] * Eh)
p90 = p_peel(math.radians(90), P["Gamma_i"], Eh)
p0 = p_peel(math.radians(1e-9), P["Gamma_i"], Eh)
checks["armB_limits"] = dict(
    p90=p90, p90_rel_dev_vs_Gamma=abs(p90 - P["Gamma_i"]) / P["Gamma_i"],
    p0=p0, p_wall=p_wall, p0_rel_err=abs(p0 - p_wall) / p_wall)
# armB2: solver vs closed form at 45 deg (independent bisection path)
th = 45.0
x = 1 - math.cos(math.radians(th))
p_closed = Eh * (math.sqrt(x * x + 2 * P["Gamma_i"] / Eh) - x)
lo, hi = 1e-6, 1e7
for _ in range(200):
    mid = 0.5 * (lo + hi)
    if mid * x + mid * mid / (2 * Eh) > P["Gamma_i"]:
        hi = mid
    else:
        lo = mid
checks["armB2_solver_vs_closed"] = dict(p_closed=p_closed, p_bisect=0.5 * (lo + hi),
                                         rel_err=abs(0.5 * (lo + hi) - p_closed) / p_closed)
# armC: bending term / geometric term across angles (justifies omitting it)
ratio = {}
for t in [22, 30, 45, 60, 80]:
    pp = p_peel(math.radians(t), P["Gamma_i"], Eh)
    geom = pp * (1 - math.cos(math.radians(t)))
    bend = (math.radians(t) ** 2 / 4) * math.sqrt(B * pp)
    ratio[str(t)] = bend / geom
checks["armC_bend_over_geom"] = ratio

th_tear = theta_tear(P["Gamma_i"], Eh, P["sigma_tear"], P["h_s"])
N_cut = P["b_eff"] * math.sqrt(P["R_f"] * P["E_f"] / P["chi"])
T_tear = P["sigma_tear"] * P["b"] * P["h_s"]

# ----------------------------- curves
ths = np.linspace(2, 90, 881)
p_curve = np.array([p_peel(math.radians(t), P["Gamma_i"], Eh) for t in ths])
T_curve = P["b"] * p_curve
np_curve = np.array([n_peel(t, p, P["b"], P["mu"]) for t, p in zip(ths, p_curve)])
np_mu0 = np.array([n_peel(t, p, P["b"], 0.0) for t, p in zip(ths, p_curve)])
np_mu50 = np.array([n_peel(t, p, P["b"], 0.5) for t, p in zip(ths, p_curve)])

band_delta = [0.15e-3, 0.4e-3, 0.8e-3, 1.3e-3]
band_names = ["below-nominal/nominal", "slightly above", "above", "excessive"]
band_extra = [P["k"] * P["b"] * d**2 / (2 * math.tan(math.radians(P["alpha_w"]))) for d in band_delta]

delta_cut = np.sqrt(2 * math.tan(math.radians(P["alpha_w"])) * np.maximum(N_cut - np_curve, 0) / (P["k"] * P["b"]))

summary = dict(
    params=P, B=B, Eh=Eh,
    theta_tear_deg=th_tear, p_wall=p_wall, T_wall_N=P["b"] * p_wall,
    T_tear_N=T_tear, N_cut=N_cut,
    checks=checks,
    band_delta_m=band_delta, band_extra_N=band_extra,
    N_peel_at={str(t): n_peel(t, p_peel(math.radians(t), P["Gamma_i"], Eh), P["b"], P["mu"])
               for t in [5, 10, 22, 30, 45, 60, 90]},
    T_flap_at={str(t): P["b"] * p_peel(math.radians(t), P["Gamma_i"], Eh)
               for t in [5, 10, 22, 30, 45, 90]},
    delta_cut_m_at={str(t): float(delta_cut[i]) for i, t in enumerate(ths) if int(t) in (22, 30, 45, 60, 85)},
    note="All parameter values are illustrative orders of magnitude, not calibrated material data; "
         "the claimed result is the phase STRUCTURE and the scaling laws, not the absolute numbers.",
)

with open(OUT_JSON, "w") as f:
    json.dump(summary, f, indent=1)
print("JSON saved; now figures")

# ----------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "figure.dpi": 110})

# fig 1: operating map in (theta, N)
fig, ax = plt.subplots(figsize=(9.5, 6.2))
ax.axvspan(2, th_tear, color="#f6b26b", alpha=0.45, lw=0)
ax.axhspan(N_cut, 60, color="#e06666", alpha=0.45, lw=0)
ax.fill_between(ths, np_curve, np.full_like(ths, N_cut), color="#b6d7a8", alpha=0.45, lw=0)
prev = np_curve.copy()
for d, extra in zip(band_delta, band_extra):
    nxt = np.minimum(np_curve + extra, N_cut)
    ax.plot(ths, nxt, lw=0.9, ls=":", color="#38761d")
    prev = nxt
ax.plot(ths, np_curve, color="#38761d", lw=2.2, label=r"$N_{peel}(\theta)$ peel floor ($\mu$=0.2)")
ax.plot(ths, np_mu0, lw=1.2, ls="--", color="#134f5c", label=r"$\mu$=0")
ax.plot(ths, np_mu50, lw=1.2, ls="--", color="#741b47", label=r"$\mu$=0.5")
ax.axhline(N_cut, color="#cc0000", lw=2.0, label=r"$N_{cut}$ flesh-cut ceiling")
ax.axvline(th_tear, color="#b45f06", lw=2.0, label=rf"$\theta_{{tear}}$={th_tear:.0f}$^\circ$ (skin tears first)")
ax.text(4.5, 33, "skin tears before peeling\n(shallow angle wall)\n-> ragged peel, low score", fontsize=9, color="#7f3f00")
ax.text(47, 41.5, "flesh crack runaway -> score 1 'too low'", fontsize=9, color="#7f1010")
ax.text(50, 12, "controlled peel window\n(dotted: thickness bands)\nnominal -> excessive", fontsize=9, color="#274e13")
ax.set_xlim(2, 90); ax.set_ylim(0, 46)
ax.set_xlabel(r"peel angle $\theta$ (deg)")
ax.set_ylabel("normal force N (N)")
ax.set_title("Knife peeling operating map: peel floor vs tear wall vs flesh-cut ceiling\n"
             r"($\Gamma_i$=50 J/m$^2$, $R_f$=500 J/m$^2$, $h_s$=0.5 mm, $\sigma_{tear}$=1 MPa, $\mu$=0.2 — illustrative)")
ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
fig.tight_layout()
fig.savefig(f"{OUT_FIGS}/peel_phase_map.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# fig 2: mechanism curves
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
a1.plot(ths, T_curve, lw=2, color="#0b5394", label=r"flap tension $T=b\,p(\theta)$")
a1.axhline(T_tear, color="#cc0000", ls="--", lw=1.8, label=rf"skin tear load {T_tear:.1f} N")
a1.axvline(th_tear, color="#b45f06", ls="--", lw=1.5, label=rf"$\theta_{{tear}}$={th_tear:.0f}$^\circ$")
a1.set_xlabel(r"$\theta$ (deg)"); a1.set_ylabel("flap tension T (N)")
a1.set_title("Shallow-angle wall: tension saturates at $\\sqrt{2\\Gamma Eh}$, skin tears")
a1.legend(fontsize=9)
a2.plot(ths, delta_cut * 1e3, lw=2, color="#38761d")
a2.set_xlabel(r"$\theta$ (deg)"); a2.set_ylabel(r"max controlled depth $\delta_{cut}$ (mm)")
a2.set_title("Thickness headroom before flesh-cut runaway")
fig.tight_layout()
fig.savefig(f"{OUT_FIGS}/peel_mechanism_curves.png", dpi=110, bbox_inches="tight")
plt.close(fig)

# fig 3: checks panel
fig, (c1, c2) = plt.subplots(1, 2, figsize=(11, 4.4))
Bv = np.linspace(1e-5, 8e-3, 60)
Tv = 900.0
c1.plot(Bv, [0.35**2 * math.sqrt(b * Tv) / 4 for b in Bv], lw=2, label=r"analytic $\theta^2\sqrt{BT}/4$")
num = []
for b in Bv[::2]:
    lf = math.sqrt(b / Tv)
    s = np.linspace(0, 25 * lf, 6001)
    u = 0.35 * lf * np.exp(-s / lf)
    u2 = np.gradient(u, s); u22 = np.gradient(u2, s)
    num.append(np.trapezoid(0.5 * b * u22**2, s))
c1.plot(Bv[::2], num, ls="--", lw=2, label="numeric quadrature")
c1.set_xlabel("bending stiffness B (N m)"); c1.set_ylabel("transition energy U (J/m)")
c1.set_title(f"arm A: bend-layer coefficient (rel err {checks['armA_bend']['rel_err']:.1e})")
c1.legend(fontsize=9)
ts = np.linspace(2, 90, 300)
pv = np.array([p_peel(math.radians(t), P["Gamma_i"], Eh) for t in ts])
c2.semilogy(ts, pv, lw=2, label=r"$p(\theta)$ closed form")
c2.axhline(p_wall, ls=":", color="#cc0000", label=r"$\sqrt{2\Gamma E h}$ wall")
c2.axhline(P["Gamma_i"], ls="--", color="#38761d", label=r"$\Gamma_i$ (90$^\circ$ limit)")
c2.set_xlabel(r"$\theta$ (deg)"); c2.set_ylabel("p (N/m)")
c2.set_title(f"arm B/D: limits (p0 err {checks['armB_limits']['p0_rel_err']:.1e})")
c2.legend(fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT_FIGS}/peel_model_checks.png", dpi=110, bbox_inches="tight")
plt.close(fig)

print("FIGS DONE")
