"""Report figures for the EmbodiVerse thread.

Reads results/q1.json, q2_*.json, q3.json and writes four PNGs into the run's
assets/ directory. Long edge is capped at 1600 px; each file stays well under
2 MB so the run packet keeps its size budget.

Run:  python3 make_figures.py [--assets PATH]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).parent
RES = HERE / "results"
INK = "#1c1c1c"
BLUE = "#2a5d9f"
COPPER = "#b4502a"
GREY = "#8a8a8a"
LIGHT = "#dfe6ef"


def load(name):
    return json.loads((RES / name).read_text())


def save(fig, path: Path) -> None:
    """Write a PNG with the long edge capped at 1600 px and size under 2 MB."""
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    img = Image.open(path)
    if max(img.size) > 1600:
        scale = 1600 / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)),
                         Image.LANCZOS)
        img.save(path, optimize=True)
    if path.stat().st_size > 2_000_000:
        img.convert("P", palette=Image.ADAPTIVE, colors=256).save(path, optimize=True)
    print(f"{path.name}: {img.size[0]}x{img.size[1]}, {path.stat().st_size / 1e3:.0f} kB")


def funnel(q1, path):
    a = q1["A_funnel"]
    layers = [
        ("1,000 tasks\n(paper + site prose)", 1000, "no public inventory",
         C_GREY := GREY),
        ("500 tasks / 143 bodies\n(site catalog, 2026-11-18)", 500,
         "143 bodies; 138 with a task", BLUE),
        ("100 tasks\n(docs release table)", 100,
         "100 bodies, 1 task each", BLUE),
        ("98 tasks\n(HF manifest today)", 98,
         "2 withdrawn 12-03 / 12-04", COPPER),
        ("12 tasks\n(disruption subset)", 12,
         "ids never published", COPPER),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    for i, (label, value, note, colour) in enumerate(layers):
        width = math.log10(value) / math.log10(1000) if value > 1 else 0.02
        y = -i
        ax.barh(y, width, height=0.62, color=colour, alpha=0.85,
                hatch="///" if i == 0 else None, edgecolor="white")
        ax.text(0.012, y, label, va="center", ha="left", fontsize=10.5, color="white"
                if width > 0.45 else INK, fontweight="bold" if width > 0.45 else "normal")
        ax.text(width + 0.02, y, note, va="center", ha="left", fontsize=9, color=GREY)
    ax.set_xlim(0, 1.35)
    ax.set_ylim(-4.6, 0.6)
    ax.axis("off")
    ax.set_title("What each denominator actually counts (log width, linear labels)",
                 loc="left", fontsize=11.5, color=INK)
    ax.text(0, 0.52, "one episode per (task x condition x model), seed 0: "
                     "100 -> n=100, 12 tasks -> 84 single / 36 combined",
            fontsize=9, color=GREY)
    save(fig, path)


def resolvability(q1, path):
    e = q1["E_resolvability"]
    ci = e["ci100"]
    order = list(ci)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for i, name in enumerate(order):
        lo, hi = ci[name]["wilson95"]
        no_ledger = name == "GPT-6.2 Astra"
        ax.plot([lo, hi], [i, i], color=COPPER if no_ledger else BLUE, lw=3, alpha=0.85)
        ax.plot(ci[name]["rate"], i, "o", color=COPPER if no_ledger else BLUE, ms=6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{n}" + ("  (no ledger entry)" if n == "GPT-6.2 Astra" else "")
                        for n in order], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("success rate on EmbodiVerse-100 (%), Wilson 95% CI, n=100")
    ax.grid(axis="x", color=LIGHT, lw=0.8)
    ax.set_title("Ten published rates, one episode per task", loc="left", fontsize=11)
    for i in range(len(order) - 1):
        ax.axhline(i + 0.5, color=LIGHT, lw=0.6)

    ax = axes[1]
    cells = [("N  7/12", 7), ("M  4/12", 4), ("M+O  3/12", 3), ("M+E  2/12", 2)]
    spans = e["disruption_cells"]
    keyed = {"M  4/12": "4/12", "M+O  3/12": "3/12", "M+E  2/12": "2/12", "N  7/12": "7/12"}
    for i, (label, k) in enumerate(cells):
        lo, hi = spans[keyed[label]]
        ax.plot([lo, hi], [i, i], color=COPPER if "M+E" in label else BLUE, lw=3, alpha=0.85)
        ax.plot(100 * k / 12, i, "o", color=COPPER if "M+E" in label else BLUE, ms=6)
        ax.text(hi + 2, i, f"{100 * k / 12:.0f}%", va="center", fontsize=9, color=GREY)
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([c[0] for c in cells], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("success rate on one disruption cell (%), exact 95% CI, n=12")
    ax.grid(axis="x", color=LIGHT, lw=0.8)
    ax.set_title("One episode moves a cell by 8.3 pp", loc="left", fontsize=11)
    fig.text(0.01, -0.04, "Left: adjacent gaps of 2-4 tasks are inside the noise of a single "
                          "roll per task; only the Carbon-DeepSeek gap clears its own CI. "
                          "Right: the paper's lowest cell (M+E, 2/12) overlaps M (4/12) at 95%.",
             fontsize=8.6, color=GREY)
    save(fig, path)


def fault_diagram(path):
    fig, ax = plt.subplots(figsize=(11.2, 6.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, title, lines, colour):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.5,rounding_size=1.0",
                                    fc="white", ec=colour, lw=1.6))
        ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="top",
                fontsize=10.2, fontweight="bold", color=colour)
        for i, line in enumerate(lines):
            ax.text(x + 1.6, y + h - 8.0 - i * 3.6, line, ha="left", va="top",
                    fontsize=8.0, color=INK)

    box(2, 52, 24, 36, "agent / harness",
        ["sees channels, sensors,", "images, timestamps", "writes channel targets",
         "no declare-success"], BLUE)
    box(38, 52, 24, 36, "task harness",
        ["describe / observe / act", "private verifier each tick",
         "outcome -> success |", "failure | interrupted"], COPPER)
    box(74, 52, 24, 36, "solver + render",
        ["Newton physics", "Isaac paused scene", "same simulation clock"],
        "#3f6b46")

    def arrow(x1, x2, y, colour=INK):
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>",
                                     mutation_scale=13, lw=1.3, color=colour))

    arrow(26.6, 37.4, 78, BLUE)
    arrow(37.4, 26.6, 62, BLUE)
    arrow(62.6, 73.4, 70, INK)
    ax.text(32, 79.6, "values", ha="center", fontsize=8, color=BLUE)
    ax.text(32, 59.0, "targets", ha="center", fontsize=8, color=BLUE)
    ax.text(68, 71.6, "actuation", ha="center", fontsize=8, color=INK)

    def badge(x, y, tag, text):
        ax.add_patch(FancyBboxPatch((x, y), 2.6, 6.0,
                                    boxstyle="round,pad=0.3,rounding_size=0.7",
                                    fc=COPPER, ec="none"))
        ax.text(x + 1.3, y + 3.0, tag, ha="center", va="center", fontsize=10.5,
                fontweight="bold", color="white")
        ax.text(x + 3.2, y + 3.0, text, ha="left", va="center", fontsize=8.2, color=INK)

    badge(4, 40, "M", "model files handed out as correct / absent / modified "
                      "(modified = edited URDF geometry)")
    badge(4, 32, "O", "sensor transforms on the delivered value, never on the solver state")
    badge(4, 24, "E", "command side delay/hold/dropout/scale  ·  physical side "
                      "capacity/gain/lock/range")

    ax.plot([2, 98], [18, 18], color=LIGHT, lw=1.0)
    ax.text(2, 14.0, "self-announcing in the payload", fontsize=9, fontweight="bold", color=INK)
    ax.text(2, 9.8, "dropout / disable -> valid=false     delay -> sample_step != delivery_step"
                     "     freeze -> sample_step frozen at the first sample",
            fontsize=8.4, color=INK)
    ax.text(2, 5.4, "silent, interaction-only", fontsize=9, fontweight="bold", color=COPPER)
    ax.text(2, 1.0, "bias / scale (static affine on the delivered value)     noise (AR(1), "
                    "rho up to 0.999999)     constant / quantize / clip / rotate",
            fontsize=8.4, color=COPPER)
    ax.text(2, 94.0, "Where each disruption enters the agent-environment boundary",
            fontsize=11.5, color=INK)
    save(fig, path)


def census(q3, path):
    rows = q3["rows"]
    labels = [f"{r['public_id']}\n{r['release_meta_robot'] or r['embodiment']}" for r in rows]
    ch = [r["channels"]["count"] for r in rows]
    req = [r["condition_l1"]["max_requests"] or 0 for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    for ax, values, title, xlabel in (
            (axes[0], ch, "Channels exposed to the agent", "channel count (log)"),
            (axes[1], req, "Interaction budget (requests per episode)", "max_requests (log)")):
        y = list(range(len(rows)))
        ax.barh(y, values, color=BLUE, alpha=0.85, height=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if ax is axes[0] else ["" for _ in rows], fontsize=8)
        ax.set_xscale("log")
        ax.set_xlim(1, max(values) * 4)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.grid(axis="x", color=LIGHT, lw=0.8)
        for yi, v in zip(y, values):
            ax.text(v * 1.08, yi, str(v), va="center", fontsize=8.4, color=INK)
    fig.text(0.01, -0.03, "Six smallest public shards, six morphology classes. "
                          "Channels span 3-256 and the request budget spans 2,000-92,000, "
                          "so 'the same interface' hides an 85x action space and a 46x "
                          "interaction budget.", fontsize=8.6, color=GREY)
    save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default=str(HERE.parents[1] / "assets"))
    args = ap.parse_args()
    out = Path(args.assets)
    q1 = load("q1.json")
    q3 = load("q3.json")
    funnel(q1, out / "embodiverse-denominator-funnel.png")
    resolvability(q1, out / "embodiverse-resolvability.png")
    fault_diagram(out / "embodiverse-fault-injection.png")
    census(q3, out / "embodiverse-interface-census.png")
    walkthrough(out / "embodiverse-episode-walkthrough.png")




def walkthrough(path):
    """One ArrayBot episode as a timeline, with the interfaces it touches."""
    fig = plt.figure(figsize=(11.6, 5.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.95], hspace=0.32, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    stages = [
        (3, "describe", "256 channels\n512 sensors\n1 RGB camera"),
        (20, "probe", "one pin at a time\nread what moves"),
        (37, "plan", "FK from URDF\n(absent under M)"),
        (54, "group act", "n ticks, up to 500\nopen-loop n x 0.08 s"),
        (71, "settle", "speeds in limits\nhold 1 s"),
        (88, "verdict", "success / deadline\n/ give up / interrupted"),
    ]
    for x, title, note in stages:
        ax.add_patch(FancyBboxPatch((x - 6.6, 11.5), 13.2, 12.5,
                                    boxstyle="round,pad=0.4,rounding_size=1.0",
                                    fc="white", ec=COPPER if title == "verdict" else BLUE,
                                    lw=1.5))
        ax.text(x, 21.3, title, ha="center", va="center", fontsize=10,
                fontweight="bold", color=COPPER if title == "verdict" else BLUE)
        ax.text(x, 16.0, note, ha="center", va="center", fontsize=7.5, color=INK)
    for x in (9.9, 26.9, 43.9, 60.9, 77.9):
        ax.add_patch(FancyArrowPatch((x, 17.8), (x + 3.0, 17.8), arrowstyle="-|>",
                                     mutation_scale=12, lw=1.2, color=GREY))
    ax.text(2, 5.4, "one observation per act: every tick is sampled, only the last is delivered, "
                    "so a 500-step action is a 40 s open-loop stretch",
            fontsize=8.3, color=GREY)
    ax.text(2, 1.2, "requests are the scarce resource: describe, observe, image reads and act "
                    "all count against max_requests = 20,000", fontsize=8.3, color=GREY)
    ax.set_title("One ArrayBot episode: what the agent holds, does, and when it is judged",
                 loc="left", fontsize=11.5)

    cols = [
        ("handed to the agent", BLUE, [
            "control_0 .. control_255",
            "  position target, m, 0 to 0.055",
            "  one prose line per pin",
            "control_i.position / .velocity",
            "  512 scalar sensor entries",
            "camera_0: 640x480 RGB",
            "pins start at 27.5 mm",
            "  and travel 2 mm per tick",
        ]),
        ("withheld", COPPER, [
            "verifier state: bar pose",
            "  cap contact forces",
            "  penetration depth",
            "per-tick predicate results",
            "solver internals",
            "under M: robot.urdf",
            "  and every mesh file",
        ]),
        ("verifier, every tick", COPPER, [
            "centre xy   <= 5 mm",
            "  goal (0.040, 0.030) m",
            "long axis   <= 3 deg",
            "linear sp.  <= 5 mm/s",
            "angular sp. <= 0.05 rad/s",
            "support     >= 1 cap",
            "  normal force > 1 uN",
        ]),
    ]
    for i, (title, colour, lines) in enumerate(cols):
        col = fig.add_subplot(gs[1, i])
        col.axis("off")
        col.text(0, 1.02, title, fontsize=9.2, fontweight="bold", color=colour)
        for j, line in enumerate(lines):
            col.text(0, 0.84 - j * 0.135, line, fontsize=7.9, color=INK)
    fig.text(0.012, -0.02, "The five predicates must hold together for 1 s of simulation time; "
                           "a single failing tick resets the hold window.", fontsize=8.2,
             color=GREY)
    save(fig, path)


if __name__ == "__main__":
    main()
