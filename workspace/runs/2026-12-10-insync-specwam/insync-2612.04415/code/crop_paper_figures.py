"""Crop Figure 2 (method) and Figure 4 (qualitative RoboLab) from the InSync paper PDF.

The PDF is the workspace blob cache of arXiv 2612.04415v1 (MinerU doc 43efb07).  Crop boxes are in
150-dpi page pixels, measured on rendered pages; they are scaled to the render dpi used here (200).

Run:  uv run --with pymupdf --with pillow --with numpy python code/crop_paper_figures.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "assets"
PDF = HERE.parents[3] / "blobs" / "43" / "efb07a0eb64f3f78b21c9de71d9a08ebba191b37eb69d6ff0d822ea1184cdc"

# (page0, x0, y0, x1, y1) in 150-dpi pixels of the rendered page
CROPS = {
    "insync-fig2-method.png": (1, 100, 140, 1185, 830),   # failure example + turn-level reward diagram
    "insync-fig4-qualitative.png": (6, 100, 118, 1185, 500),  # GRPO vs InSync on RoboLab
}


def check(p: Path):
    a = np.asarray(Image.open(p).convert("L"))
    white = a > 250
    rows = np.where(~white.all(axis=1))[0]
    cols = np.where(~white.all(axis=0))[0]
    h, w = a.shape
    m = max(int(rows.min()), int(h - 1 - rows.max()), int(cols.min()), int(w - 1 - cols.max()))
    print(f"{p.name}: {w}x{h}px, max white margin {m}px ({m / max(h, w):.1%}) -> {'OK' if m / max(h, w) < 0.04 else 'CROP TIGHTER'}")


def main():
    import pymupdf

    doc = pymupdf.open(PDF)
    for name, (page0, x0, y0, x1, y1) in CROPS.items():
        page = doc[page0]
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        s = 200 / 150
        crop = img.crop((int(x0 * s), int(y0 * s), int(x1 * s), int(y1 * s)))
        out = ASSETS / name
        crop.save(out)
        check(out)


if __name__ == "__main__":
    main()
