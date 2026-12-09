#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Crop SpecWAM Fig.2 (page 2) and Fig.3 (page 5) from the rendered PDF pages,
auto-trim white margins, and save into the run's assets/ directory."""
from pathlib import Path
from PIL import Image, ImageChops

RUN = Path(__file__).resolve().parents[2]          # .../2026-12-10-insync-specwam (run dir)
ASSETS = RUN / "assets"
TMP = Path("/tmp")

def trim_white(img, tol=245):
    """Auto-crop near-white borders."""
    gray = img.convert("L")
    mask = gray.point(lambda p: 0 if p >= tol else 255)
    bbox = mask.getbbox()
    return img.crop(bbox) if bbox else img

JOBS = [
    # (page png, crop box (l,t,r,b) in original 1020x1320 coords, out name)
    ("specwam_p2-02.png", (520, 95, 1020, 552), "specwam-fig2-mechanism.png"),
    ("specwam_p5-05.png", (40, 95, 1010, 340), "specwam-fig3-pipeline.png"),
]

for src, box, out in JOBS:
    im = Image.open(TMP / src).convert("RGB")
    fig = trim_white(im.crop(box))
    # second pass: trim residual margins after first crop
    fig = trim_white(fig)
    dst = ASSETS / out
    fig.save(dst)
    print(f"{src} -> {dst}  size={fig.size}")
