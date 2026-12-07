"""Q3 deliverable: teaching schematic comparing the two discretizations.

  colab exec -s <session> -f nedo_mpm_diagram.py
  -> /content/figs/nedo_mpm_comparison.png

Left column : mesh-FEM incremental-potential lineage (VBD -> NeDO).
Right column: MLS-MPM particle-grid hybrid (Hu et al. SIGGRAPH 2018).
Middle      : what transfers between them (gradient-in/update-out interface)
              and what does not (DAT truncation needs mesh primitives).
Bottom      : where each side holds the structural advantage for cloth.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_PATH = sys.argv[1] if len(sys.argv) > 1 else "/content/figs/nedo_mpm_comparison.png"
Path(FIG_PATH).parent.mkdir(parents=True, exist_ok=True)

BLUE = "#dbe9f6"; BLUE_E = "#2b6cb0"
ORANGE = "#fde8d7"; ORANGE_E = "#c05621"
GREEN = "#e2f0e2"; GREEN_E = "#276749"
GRAY = "#f3f4f6"; GRAY_E = "#6b7280"
PURPLE = "#ede9f8"; PURPLE_E = "#6b46c1"

LEFT = [
    ("Triangle / tet mesh  M = (V, E, T)", BLUE, BLUE_E),
    ("DOFs: vertex positions  X \u2208 R\u00b3\u1d3a", BLUE, BLUE_E),
    ("Incremental potential\nG(X) = \u00bd\u2016X\u2212Y\u2016\u00b2\u2098 + E_elastic(X) + E_contact(X)", BLUE, BLUE_E),
    ("Per-vertex gradient  g\u1d62 = \u2207\u2093\u1d62 G\n(Hessian support = 1-ring of vertex i)", BLUE, BLUE_E),
    ("NeDO learned update  \u0394X = s\u00b7d\nd, s from GNN(gradient history)   [VBD: hand-derived vertex block]", PURPLE, PURPLE_E),
    ("DAT truncation  X \u2190 X + T(\u0394X)\nplanes from vertex\u2013triangle / edge\u2013edge pairs", PURPLE, PURPLE_E),
]
RIGHT = [
    ("Lagrangian particles (m\u209a, x\u209a, v\u209a, F\u209a, C\u209a)\n+ Eulerian background grid", ORANGE, ORANGE_E),
    ("P2G: B-spline scatter\nAPIC/MLS affine stress folded into C\u209a", ORANGE, ORANGE_E),
    ("DOFs: grid nodal velocities v\u1d62 (implicit view)\nstencil MOVES as particles cross cells", ORANGE, ORANGE_E),
    ("Grid force  f\u1d62 = \u2212\u2207\u1d62 G\n(3\u00d73\u00d73 B-spline stencil per particle)", ORANGE, ORANGE_E),
    ("Grid update  v\u1d62 \u2190 v\u1d62 + \u0394t f\u1d62/m\u1d62\n(explicit, semi-implicit, or full implicit solve)", ORANGE, ORANGE_E),
    ("G2P: gather v\u209a, C\u209a;  advect x\u209a;  update F\u209a", ORANGE, ORANGE_E),
]

fig, ax = plt.subplots(figsize=(14.5, 9.0))
ax.set_xlim(0, 14.6)
ax.set_ylim(0, 10.6)
ax.axis("off")

def column(x0, width, items, title, face, edge):
    ax.text(x0 + width/2, 10.15, title, ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=edge)
    y = 9.35
    h = 1.02
    gap = 0.28
    centers = []
    for text, fc, ec in items:
        box = FancyBboxPatch((x0, y - h), width, h,
                             boxstyle="round,pad=0.06,rounding_size=0.12",
                             linewidth=1.4, facecolor=face if fc == face else fc,
                             edgecolor=ec)
        # per-box colors: use the item's own colors
        box.set_facecolor(fc); box.set_edgecolor(ec)
        ax.add_patch(box)
        ax.text(x0 + width/2, y - h/2, text, ha="center", va="center", fontsize=9.3)
        centers.append(y - h/2)
        y -= h + gap
    for a, b in zip(centers[:-1], centers[1:]):
        ax.add_patch(FancyArrowPatch((x0 + width/2, a - 0.51 - 0.06),
                                     (x0 + width/2, b + 0.51 + 0.02),
                                     arrowstyle="-|>", mutation_scale=14,
                                     linewidth=1.3, color=edge))
    return centers

lc = column(0.4, 5.6, LEFT, "Mesh FEM: incremental potential lineage (VBD \u2192 NeDO)", BLUE, BLUE_E)
rc = column(8.6, 5.6, RIGHT, "MLS-MPM: particle\u2013grid hybrid (Hu et al. 2018)", ORANGE, ORANGE_E)

# ---- middle annotations ------------------------------------------------------
def mid_note(y, text, color=GRAY_E, face=GRAY):
    box = FancyBboxPatch((6.25, y - 0.42), 2.1, 0.84,
                         boxstyle="round,pad=0.06,rounding_size=0.1",
                         linewidth=1.2, facecolor=face, edgecolor=color)
    ax.add_patch(box)
    ax.text(7.3, y, text, ha="center", va="center", fontsize=8.6, color="#111827")

mid_note(6.15, "gradient in \u2192 update out:\nthe INTERFACE shape is the same\n\u2192 learned-updater is portable\n(gradients live on either DOF set)", PURPLE_E, PURPLE)
mid_note(3.75, "DAT truncation needs\ntriangle/edge primitives:\nNO MPM analogue\n\u2192 hard penetration-free\nguarantee does NOT transfer", "#b91c1c", "#fde8e8")

ax.add_patch(FancyArrowPatch((6.05, 6.15), (5.0, 5.0), arrowstyle="-|>",
                             mutation_scale=13, linewidth=1.2, color=PURPLE_E,
                             connectionstyle="arc3,rad=0.25"))
ax.add_patch(FancyArrowPatch((8.55, 6.15), (9.6, 5.0), arrowstyle="-|>",
                             mutation_scale=13, linewidth=1.2, color=PURPLE_E,
                             connectionstyle="arc3,rad=-0.25"))
ax.add_patch(FancyArrowPatch((6.05, 3.75), (5.0, 3.0), arrowstyle="-|>",
                             mutation_scale=13, linewidth=1.2, color="#b91c1c",
                             connectionstyle="arc3,rad=0.25"))
ax.add_patch(FancyArrowPatch((8.55, 3.75), (9.6, 3.0), arrowstyle="-|>",
                             mutation_scale=13, linewidth=1.2, color="#b91c1c",
                             connectionstyle="arc3,rad=-0.25"))

# ---- bottom verdicts ---------------------------------------------------------
vx = FancyBboxPatch((0.4, 0.35), 5.6, 1.5, boxstyle="round,pad=0.06,rounding_size=0.12",
                    linewidth=1.5, facecolor=GREEN, edgecolor=GREEN_E)
ax.add_patch(vx)
ax.text(3.2, 1.1, "Cloth self-contact + HARD non-penetration:\nmesh-FEM + DAT side wins structurally\n"
                  "(thin shell = VT/EE primitive pairs, truncation every iteration)",
        ha="center", va="center", fontsize=9.6, color="#14532d")

vx2 = FancyBboxPatch((8.6, 0.35), 5.6, 1.5, boxstyle="round,pad=0.06,rounding_size=0.12",
                     linewidth=1.5, facecolor=GREEN, edgecolor=GREEN_E)
ax.add_patch(vx2)
ax.text(11.4, 1.1, "Topology change (cut / fracture), granular &\nmulti-material volume coupling: MPM side wins\n"
                   "(no connectivity; displacement discontinuity is native)",
        ha="center", va="center", fontsize=9.6, color="#14532d")

ax.text(7.3, 0.0, "Both columns minimize an incremental potential of implicit Euler; they differ in where the DOFs live, "
                  "how contact becomes geometry, and which guarantees survive.",
        ha="center", va="bottom", fontsize=9, style="italic", color="#374151")

fig.savefig(FIG_PATH, dpi=150, bbox_inches="tight")
print("saved", FIG_PATH, flush=True)
