"""Asset prep: crop/optimize paper figures + draw the teaching schematic.

- Figure 2 (img-14) and Figure 10 (img-08) are copied from the MinerU dump,
  white borders cropped, longest side capped at 1600 px, PNG-optimized.
- A self-drawn schematic shows the Moebius precision recursion as the causal
  hub that couples the confidence track (lambda) to the mean track (eta).

Run (workspace root):
  code/kla-env/bin/python \
    runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/prep_assets.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageChops

SRC = Path("drafts/images/kalman-linear-attention-2602.10743")
ASSET_DIR = Path("runs/2026-12-12-kla-wm4vla/assets")
ASSET_DIR.mkdir(parents=True, exist_ok=True)


def crop_and_save(src: Path, dst: Path, max_side: int = 1600):
    img = Image.open(src).convert("RGB")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    bbox = ImageChops.difference(img, bg).getbbox()
    if bbox:
        img = img.crop(bbox)
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img.save(dst, optimize=True)
    print(f"{dst} -> {img.size}")


def box(ax, x, y, w, h, text, fc="#eef3fb", ec="#3b5b8c", fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x0, y0, x1, y1, text="", fs=8.5, color="#333333", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=14, color=color, lw=1.3,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.015, text, ha="center",
                va="bottom", fontsize=fs, color=color)


def schematic():
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # inputs
    box(ax, 0.02, 0.42, 0.17, 0.16, "token evidence\n$k_t,\\ v_t,\\ \\Lambda_t^v$", fc="#fdf3e3", ec="#b07a2a")
    ax.text(0.105, 0.36, "$\\phi_t=k_t^2\\Lambda_t^v$ (precision in)\n$r_t=k_t\\Lambda_t^v v_t$ (info in)",
            ha="center", fontsize=9)

    # precision track
    box(ax, 0.24, 0.62, 0.24, 0.14, "Moebius predict\n$\\lambda^{prior}=\\lambda_{t-1}/(\\bar a^2+\\bar p\\,\\lambda_{t-1})$", fc="#e8f0fb")
    box(ax, 0.53, 0.62, 0.20, 0.14, "update\n$\\lambda_t=\\lambda^{prior}+\\phi_t$", fc="#e8f0fb")
    ax.text(0.65, 0.80, "confidence ceiling $\\lambda^\\ast=(1-\\bar a^2)/\\bar p$\n(p caps how sure memory gets)",
            ha="center", fontsize=9, color="#1a4d8f")
    arrow(ax, 0.41, 0.69, 0.53, 0.69)
    arrow(ax, 0.19, 0.52, 0.30, 0.62, "$\\phi_t$")
    arrow(ax, 0.19, 0.50, 0.585, 0.63, "", rad=-0.15)

    # mean track
    box(ax, 0.24, 0.18, 0.24, 0.14, "forget gate\n$f_t=\\rho_t\\bar a,\\ \\ \\rho_t=1/(\\bar a^2+\\bar p\\,\\lambda_{t-1})$", fc="#eaf6ec", ec="#2e7031")
    box(ax, 0.53, 0.18, 0.20, 0.14, "write\n$\\eta_t=f_t\\,\\eta_{t-1}+r_t$", fc="#eaf6ec", ec="#2e7031")
    arrow(ax, 0.41, 0.25, 0.53, 0.25)
    arrow(ax, 0.19, 0.42, 0.30, 0.32, "$r_t$")
    arrow(ax, 0.36, 0.62, 0.36, 0.32,
          "same $\\rho_t$: confident state\nforgets faster & writes less", fs=8.5, color="#2e7031", rad=0.25)

    # readout
    box(ax, 0.78, 0.40, 0.20, 0.16, "readout\n$y_t=q_t\\odot(\\eta_t/\\lambda_t)$\n= confidence-normalized\nretrieval", fc="#f3eafa", ec="#6a3d9a")
    arrow(ax, 0.73, 0.69, 0.83, 0.56, "$\\lambda_t$")
    arrow(ax, 0.73, 0.25, 0.83, 0.42, "$\\eta_t$")

    ax.text(0.5, 0.955, "KLA step: one Moebius precision recursion gates both tracks",
            ha="center", fontsize=13)
    ax.text(0.5, 0.015, "repeat a key -> λ already high at its coordinates -> write gain φ/λ small (suppress);\n"
                        "fresh key / decayed gap -> λ low -> write passes. p>0 keeps λ finite: memory stays overwritable.",
            ha="center", fontsize=9.5, color="#444444")
    fig.savefig(ASSET_DIR / "schematic_mobius_gate.png", dpi=150, bbox_inches="tight")
    print("schematic saved")


if __name__ == "__main__":
    crop_and_save(SRC / "img-14.png", ASSET_DIR / "paper_fig2_ou_to_mobius.png")
    crop_and_save(SRC / "img-08.png", ASSET_DIR / "paper_fig10_attention_view.png")
    crop_and_save(SRC / "img-10.png", ASSET_DIR / "paper_fig1a_a5_tracking.png")
    crop_and_save(SRC / "img-03.png", ASSET_DIR / "paper_fig6b_process_noise_ablation.png")
    schematic()
