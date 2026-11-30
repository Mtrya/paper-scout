"""First-principles physics & triplet-space probe of HOG-WAM's deterministic HOG raster.

Faithfully mirrors in pure NumPy:
- models/hog.py:23-113 (grayscale -> [-1,0,1] finite diff -> 9-bin unsigned soft voting
  on 8x8 cells -> 2x2 L2-Hys -> 3-ch raster [2e/scale - 1, cos2theta/scale, sin2theta/scale]
  with per-frame global scale = max(energy, eps)).
- tools/rgb_perturbation.py:70-114 (PAPER_PROFILES: mixed, warm, underexposure, contrast).

Evaluates on:
1. Synthetic RoboTwin-Plus corruptions (PAPER_PROFILES) applied to real Franka 640x480
   observations (drafts/images/hog-wam-2611.34811/fig4_raw-{000,002,004,006}.png) and
   clean LIBERO 200x200 tiles (n=9) -> stage-by-stage cosine similarity & SNR (dB).
2. Cached real LIBERO <-> LIBERO-Plus 99 pairs & 36 cross_task controls from
   runs/2026-08-07-worldcycle-wamspace/wam-future-space/code/{montages,pairs.json,triplet_results.json}:
   - Measures pixel/HOG-raster space S_same & S_cross alongside cached DINOv3 & Wan-VAE.
   - Quantifies global max(energy) squashing on background texture & shadow shifts.
   - Note scope: pixel & HOG-raster spaces are measured directly (no Wan2.2 VAE weights).

Outputs:
- runs/2026-11-30-gdn2-hogwam/hog-wam-2611.34811/code/results_hog_probe.json
- runs/2026-11-30-gdn2-hogwam/assets/hogwam-hog-raster-teaching.png
- runs/2026-11-30-gdn2-hogwam/assets/hogwam-snr-and-space-probe.png
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


WORKSPACE = Path(__file__).resolve().parents[4]
CACHE_DIR = WORKSPACE / "runs/2026-08-07-worldcycle-wamspace/wam-future-space/code"
PAIRS_JSON = CACHE_DIR / "pairs.json"
TRIPLET_RESULTS = CACHE_DIR / "triplet_results.json"
MONTAGES_DIR = CACHE_DIR / "montages"
FRANKA_DIR = WORKSPACE / "drafts/images/hog-wam-2611.34811"

OUT_JSON = Path(__file__).resolve().parent / "results_hog_probe.json"
OUT_TEACH = WORKSPACE / "runs/2026-11-30-gdn2-hogwam/assets/hogwam-hog-raster-teaching.png"
OUT_PROBE = WORKSPACE / "runs/2026-11-30-gdn2-hogwam/assets/hogwam-snr-and-space-probe.png"

# Deterministically verified from montages/T1..T9.jpg label strips:
MONTAGE_TILES = {
    "T1": ["pi_0", "pi_18", "pi_22", "lp_0", "lp_35", "lp_101", "lp_102", "lp_175", "lp_185", "lp_211", "lp_223", "lp_273", "lp_323", "lp_349"],
    "T2": ["pi_1", "pi_4", "pi_5", "lp_41", "lp_52", "lp_163", "lp_227", "lp_248", "lp_309", "lp_321", "lp_341"],
    "T3": ["pi_6", "pi_38", "pi_40", "lp_16", "lp_33", "lp_44", "lp_50", "lp_57", "lp_81", "lp_126", "lp_136", "lp_176", "lp_244", "lp_259", "lp_278", "lp_311"],
    "T4": ["pi_7", "pi_9", "pi_25", "lp_22", "lp_26", "lp_37", "lp_87", "lp_92", "lp_141", "lp_199", "lp_268", "lp_312", "lp_317"],
    "T5": ["pi_379", "pi_422", "pi_426", "lp_9", "lp_15", "lp_34", "lp_70", "lp_89", "lp_116", "lp_166", "lp_179", "lp_213", "lp_267", "lp_313", "lp_347"],
    "T6": ["pi_399", "pi_405", "pi_410", "lp_7", "lp_55", "lp_79", "lp_105", "lp_151", "lp_169", "lp_234", "lp_237", "lp_336"],
    "T7": ["pi_814", "pi_817", "pi_842", "lp_8", "lp_46", "lp_58", "lp_61", "lp_66", "lp_95", "lp_109", "lp_153", "lp_188", "lp_208", "lp_254", "lp_304"],
    "T8": ["pi_1262", "pi_1263", "pi_1268", "lp_2", "lp_10", "lp_20", "lp_47", "lp_76", "lp_100", "lp_171", "lp_191", "lp_222", "lp_252", "lp_275", "lp_300", "lp_354"],
    "T9": ["pi_1264", "pi_1265", "pi_1266", "lp_36", "lp_40", "lp_68", "lp_78", "lp_85", "lp_162", "lp_167", "lp_239", "lp_245", "lp_246", "lp_270", "lp_335", "lp_345", "lp_355"],
}


def _l2_hys_np(hist: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """2x2-cell L2-Hys matching models/hog.py:23-48."""
    blocks = np.stack(
        (hist[:-1, :-1], hist[1:, :-1], hist[:-1, 1:], hist[1:, 1:]),
        axis=-2,
    )
    norm = np.sqrt(np.sum(blocks * blocks, axis=(-2, -1), keepdims=True) + eps)
    blocks = np.minimum(blocks / norm, 0.2)
    blocks = blocks / np.sqrt(np.sum(blocks * blocks, axis=(-2, -1), keepdims=True) + eps)

    out = np.zeros_like(hist)
    count = np.zeros(hist.shape[:-1] + (1,), dtype=np.float32)
    out[:-1, :-1] += blocks[:, :, 0, :]
    out[1:, :-1] += blocks[:, :, 1, :]
    out[:-1, 1:] += blocks[:, :, 2, :]
    out[1:, 1:] += blocks[:, :, 3, :]
    count[:-1, :-1] += 1.0
    count[1:, :-1] += 1.0
    count[:-1, 1:] += 1.0
    count[1:, 1:] += 1.0
    return out / np.maximum(count, 1.0)


def hog_stages_uint8(img_uint8: np.ndarray, *, cell_size: int = 8, num_bins: int = 9, eps: float = 1e-6) -> dict:
    """Run exact models/hog.py pipeline on uint8 [H,W,3] image and return intermediate stages."""
    h, w, c = img_uint8.shape
    assert c == 3 and h % cell_size == 0 and w % cell_size == 0, (h, w, c)
    rgb01 = img_uint8.astype(np.float32) / 255.0
    rgb_m11 = 2.0 * rgb01 - 1.0
    # Reconstruct [0,1] via the same affine path as hog.py:77
    rgb = (rgb_m11 + 1.0) * 0.5
    gray = 0.2989 * rgb[..., 0] + 0.5870 * rgb[..., 1] + 0.1140 * rgb[..., 2]

    padded_x = np.pad(gray, ((0, 0), (1, 1)), mode="edge")
    padded_y = np.pad(gray, ((1, 1), (0, 0)), mode="edge")
    gx = padded_x[:, 2:] - padded_x[:, :-2]
    gy = padded_y[2:, :] - padded_y[:-2, :]
    magnitude = np.sqrt(np.maximum(gx * gx + gy * gy, 0.0))
    angle = np.mod(np.arctan2(gy, gx), np.pi)

    bin_pos = angle * (num_bins / np.pi)
    lower = np.floor(bin_pos).astype(np.int32) % num_bins
    frac = (bin_pos - np.floor(bin_pos)).astype(np.float32)
    upper = (lower + 1) % num_bins

    eye = np.eye(num_bins, dtype=np.float32)
    votes = magnitude[..., None] * (
        eye[lower] * (1.0 - frac[..., None]) + eye[upper] * frac[..., None]
    )

    hc, wc = h // cell_size, w // cell_size
    hist_raw = np.sum(votes.reshape(hc, cell_size, wc, cell_size, num_bins), axis=(1, 3))
    hist_l2hys = _l2_hys_np(hist_raw, eps=eps)

    centres = (np.arange(num_bins, dtype=np.float32) + 0.5) * (np.pi / num_bins)
    energy = np.sum(hist_l2hys, axis=-1)
    cos2 = np.sum(hist_l2hys * np.cos(2.0 * centres), axis=-1)
    sin2 = np.sum(hist_l2hys * np.sin(2.0 * centres), axis=-1)
    scale = float(max(float(np.max(energy)), eps))

    cells_3ch = np.stack((2.0 * energy / scale - 1.0, cos2 / scale, sin2 / scale), axis=0)
    cells_0orig = np.stack((energy / scale, cos2 / scale, sin2 / scale), axis=0)
    cells_orient2 = np.stack((cos2 / scale, sin2 / scale), axis=0)

    raster_3ch = np.clip(np.repeat(np.repeat(cells_3ch, cell_size, axis=1), cell_size, axis=2), -1.0, 1.0)
    raster_0orig = np.clip(np.repeat(np.repeat(cells_0orig, cell_size, axis=1), cell_size, axis=2), -1.0, 1.0)
    raster_orient2 = np.clip(np.repeat(np.repeat(cells_orient2, cell_size, axis=1), cell_size, axis=2), -1.0, 1.0)

    # 8x8 mean-pooled RGB (control for spatial pooling without gradient/L2-Hys)
    rgb_pool8 = rgb_m11.reshape(hc, cell_size, wc, cell_size, 3).mean(axis=(1, 3))

    return {
        "rgb_m11": np.transpose(rgb_m11, (2, 0, 1)),
        "rgb_pool8": rgb_pool8,
        "raw_grad_xy": np.stack((gx, gy), axis=0),
        "raw_grad_mag": magnitude,
        "cell8_hist": hist_raw,
        "l2hys_hist": hist_l2hys,
        "energy_cells": energy,
        "scale_max_energy": scale,
        "hog_raster_3ch": raster_3ch,
        "hog_raster_0orig": raster_0orig,
        "hog_orient_2ch": raster_orient2,
    }


def verify_hog_unit_tests() -> None:
    """Assert numpy port satisfies tests/test_hog_tower.py invariants."""
    flat = np.full((32, 24, 3), 127, dtype=np.uint8)
    s_flat = hog_stages_uint8(flat)["hog_raster_3ch"]
    assert np.allclose(s_flat[0], -1.0, atol=1e-5)
    assert np.allclose(s_flat[1:], 0.0, atol=1e-5)

    horiz = np.zeros((32, 24, 3), dtype=np.uint8)
    horiz[16:, :, :] = 255
    vert = np.zeros((32, 24, 3), dtype=np.uint8)
    vert[:, 12:, :] = 255
    sh = hog_stages_uint8(horiz)["hog_raster_3ch"]
    sv = hog_stages_uint8(vert)["hog_raster_3ch"]
    assert np.sign(sh[1].mean()) != np.sign(sv[1].mean())


def apply_paper_profile(img_uint8: np.ndarray, profile: str, seed: int = 42) -> np.ndarray:
    """Exact replica of tools/rgb_perturbation.py:70-114 PAPER_PROFILES."""
    rng = np.random.default_rng(seed)
    work = img_uint8.astype(np.float32, copy=True)
    if profile == "mixed":
        work += rng.normal(0.0, 10.0, size=work.shape).astype(np.float32)
        work *= 1.0 + rng.normal(0.0, 0.05, size=work.shape).astype(np.float32)
    elif profile == "warm":
        tint = np.asarray((1.20, 0.82, 0.68), dtype=np.float32).reshape(1, 1, 3)
        work *= (1.0 - 0.25) + 0.25 * tint
    elif profile == "underexposure":
        work *= float(2.0 ** (-0.5))
    elif profile == "contrast":
        work = (work - 127.5) * 0.80 + 127.5
    else:
        raise ValueError(profile)
    return np.clip(np.rint(work), 0.0, 255.0).astype(np.uint8)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    na = np.linalg.norm(fa)
    nb = np.linalg.norm(fb)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(fa, fb) / (na * nb))


def snr_db(clean: np.ndarray, corr: np.ndarray) -> float:
    c = clean.reshape(-1).astype(np.float64)
    n = corr.reshape(-1).astype(np.float64) - c
    sig = float(np.dot(c, c))
    err = float(np.dot(n, n))
    if err <= 1e-18:
        return 60.0
    if sig <= 1e-18:
        return -60.0
    return float(10.0 * np.log10(sig / err))


def load_montage_tiles() -> dict[tuple[str, str], np.ndarray]:
    """Slice all 200x200 tiles from T1..T9.jpg using verified label order."""
    tiles: dict[tuple[str, str], np.ndarray] = {}
    for task, labels in MONTAGE_TILES.items():
        im = Image.open(MONTAGES_DIR / f"{task}.jpg").convert("RGB")
        arr = np.asarray(im, dtype=np.uint8)
        for idx, label in enumerate(labels):
            r, c = divmod(idx, 6)
            tile = arr[r * 218 : r * 218 + 200, c * 200 : (c + 1) * 200]
            assert tile.shape == (200, 200, 3)
            tiles[(task, label)] = tile
    return tiles


def run_corruption_stage_probe(tiles: dict[tuple[str, str], np.ndarray]) -> dict:
    """Measure stage-by-stage cos and SNR under RoboTwin-Plus PAPER_PROFILES."""
    clean_imgs: list[tuple[str, np.ndarray]] = []
    franka_names = [
        ("Franka_bracket", "fig4_raw-000.png"),
        ("Franka_produce", "fig4_raw-002.png"),
        ("Franka_stacking", "fig4_raw-004.png"),
        ("Franka_cylinder", "fig4_raw-006.png"),
    ]
    franka_loaded = 0
    for tag, fname in franka_names:
        p = FRANKA_DIR / fname
        if p.exists():
            clean_imgs.append((tag, np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)))
            franka_loaded += 1

    # Add the 9 primary clean LIBERO tiles (anchor per suite task)
    for t in sorted(MONTAGE_TILES.keys()):
        anchor = MONTAGE_TILES[t][0]  # pi_*
        clean_imgs.append((f"LIBERO_{t}_{anchor}", tiles[(t, anchor)]))

    stages = ["rgb_m11", "rgb_pool8", "raw_grad_xy", "cell8_hist", "l2hys_hist", "hog_raster_3ch", "hog_raster_0orig", "hog_orient_2ch"]
    profiles = ["mixed", "warm", "underexposure", "contrast"]

    results: dict = {
        "n_total": len(clean_imgs),
        "n_franka_640x480": franka_loaded,
        "n_libero_200x200": len(clean_imgs) - franka_loaded,
        "profiles": {},
    }
    clean_feats = {name: hog_stages_uint8(img) for name, img in clean_imgs}

    for prof in profiles:
        stage_stats = {}
        for st in stages:
            all_cos, all_snr = [], []
            fr_cos, lb_cos = [], []
            for idx, (name, img) in enumerate(clean_imgs):
                corr = apply_paper_profile(img, prof, seed=100 + idx)
                cf = clean_feats[name][st]
                pf = hog_stages_uint8(corr)[st]
                cval = cos_sim(cf, pf)
                sval = snr_db(cf, pf)
                all_cos.append(cval)
                all_snr.append(sval)
                if name.startswith("Franka_"):
                    fr_cos.append(cval)
                else:
                    lb_cos.append(cval)
            stage_stats[st] = {
                "mean_cos": float(np.mean(all_cos)),
                "std_cos": float(np.std(all_cos)),
                "mean_snr_db": float(np.mean(all_snr)),
                "franka_mean_cos": float(np.mean(fr_cos)) if fr_cos else None,
                "libero_mean_cos": float(np.mean(lb_cos)),
            }
        results["profiles"][prof] = stage_stats

    # Detailed Block stacking background vs foreground energy analysis under Mixed noise
    if (FRANKA_DIR / "fig4_raw-004.png").exists():
        blk_clean = np.asarray(Image.open(FRANKA_DIR / "fig4_raw-004.png").convert("RGB"), dtype=np.uint8)
        blk_mixed = apply_paper_profile(blk_clean, "mixed", seed=42)
        fc = hog_stages_uint8(blk_clean)
        fm = hog_stages_uint8(blk_mixed)
        # Green-screen smooth backdrop region (upper-left & upper-right corners, away from arm)
        e_c = fc["energy_cells"]  # [60, 80] for 480x640
        e_m = fm["energy_cells"]
        # Upper-right green curtain region: rows 4..28, cols 56..78 (away from arm/wire check)
        # Actually use left green curtain rows 2..20, cols 4..24 which is pure smooth green screen
        curtain_c = e_c[2:20, 4:24]
        curtain_m = e_m[2:20, 4:24]
        # Table/cubes ROI: rows 36..58, cols 20..65
        fg_c = e_c[36:58, 20:65]
        fg_m = e_m[36:58, 20:65]
        results["franka_block_stacking_mixed_audit"] = {
            "clean_max_energy": fc["scale_max_energy"],
            "mixed_max_energy": fm["scale_max_energy"],
            "clean_curtain_mean_norm_energy": float(curtain_c.mean() / fc["scale_max_energy"]),
            "mixed_curtain_mean_norm_energy": float(curtain_m.mean() / fm["scale_max_energy"]),
            "curtain_energy_inflation_ratio": float((curtain_m.mean() / fm["scale_max_energy"]) / max(curtain_c.mean() / fc["scale_max_energy"], 1e-8)),
            "clean_fg_to_curtain_ratio": float(fg_c.mean() / max(curtain_c.mean(), 1e-8)),
            "mixed_fg_to_curtain_ratio": float(fg_m.mean() / max(curtain_m.mean(), 1e-8)),
            "clean_median_over_max": float(np.median(e_c) / fc["scale_max_energy"]),
            "mixed_median_over_max": float(np.median(e_m) / fm["scale_max_energy"]),
            "raster_3ch_cos": cos_sim(fc["hog_raster_3ch"], fm["hog_raster_3ch"]),
            "raster_3ch_snr_db": snr_db(fc["hog_raster_3ch"], fm["hog_raster_3ch"]),
            "raster_0orig_cos": cos_sim(fc["hog_raster_0orig"], fm["hog_raster_0orig"]),
        }

    return results


def run_libero_triplet_probe(tiles: dict[tuple[str, str], np.ndarray]) -> dict:
    """Place pixel & HOG-raster spaces on the 2026-08-07 LIBERO-Plus 99-pair benchmark."""
    pj = json.loads(PAIRS_JSON.read_text())
    pairs = pj["pairs"]
    cross_controls = [c for c in pj["controls"] if c["kind"] == "cross_task"]
    assert len(pairs) == 99 and len(cross_controls) == 36

    # Map filename 'pi_00000_init.jpg' / 'lp_00035_init.jpg' to (task, label)
    fname_to_tile: dict[str, np.ndarray] = {}
    for t, labels in MONTAGE_TILES.items():
        for lbl in labels:
            kind, ep = lbl.split("_")
            fname = f"{kind}_{int(ep):05d}_init.jpg"
            fname_to_tile[fname] = tiles[(t, lbl)]

    spaces = ["rgb_m11", "l2hys_hist", "hog_raster_3ch", "hog_raster_0orig", "hog_orient_2ch"]
    feats: dict[str, dict[str, np.ndarray]] = {sp: {} for sp in spaces}
    energy_stats: dict[str, dict[str, float]] = {}

    needed = sorted({p["clean_init"] for p in pairs} | {p["shifted_init"] for p in pairs} | {c["a"] for c in cross_controls} | {c["b"] for c in cross_controls})
    for fname in needed:
        st = hog_stages_uint8(fname_to_tile[fname])
        for sp in spaces:
            feats[sp][fname] = st[sp]
        e = st["energy_cells"]
        s = st["scale_max_energy"]
        norm_e = e / s
        energy_stats[fname] = {
            "scale_max_energy": s,
            "median_over_max": float(np.median(norm_e)),
            "mean_over_max": float(np.mean(norm_e)),
            "frac_below_10pct_max": float(np.mean(norm_e < 0.10)),
        }

    # Same-task clean controls (3 pi episodes per task -> 3 pairs/task = 27 pairs)
    same_task_clean_pairs = []
    for t, labels in sorted(MONTAGE_TILES.items()):
        pis = [lbl for lbl in labels if lbl.startswith("pi_")]
        for i in range(len(pis)):
            for j in range(i + 1, len(pis)):
                same_task_clean_pairs.append((t, tiles[(t, pis[i])], tiles[(t, pis[j])]))

    summary: dict = {"scope_note": "Pixel & HOG-raster spaces measured directly (no Wan2.2 VAE encoding); DINOv3 & Wan-VAE reference numbers loaded from 2026-08-07/triplet_results.json."}

    # Compute cross_task cosine first so we can test s_same > cross_task_mean
    cross_means = {}
    for sp in spaces:
        vals = [cos_sim(feats[sp][c["a"]], feats[sp][c["b"]]) for c in cross_controls]
        cross_means[sp] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}

    summary["cross_task_36"] = cross_means

    # Same-task different clean init episodes (27 pairs)
    same_clean_summary = {}
    for sp in spaces:
        vals = [cos_sim(hog_stages_uint8(a)[sp], hog_stages_uint8(b)[sp]) for _, a, b in same_task_clean_pairs]
        same_clean_summary[sp] = {"mean": float(np.mean(vals)), "n": len(vals)}
    summary["same_task_clean_ep_27"] = same_clean_summary

    for sp in spaces:
        rows = []
        for p in pairs:
            s_same = cos_sim(feats[sp][p["clean_init"]], feats[sp][p["shifted_init"]])
            rows.append({
                "task": p["task"],
                "lp_ep": p["lp_ep"],
                "shift": p["shift"],
                "s_same": s_same,
                "above_cross_mean": s_same > cross_means[sp]["mean"],
                "squash_ratio": energy_stats[p["shifted_init"]]["median_over_max"] / max(energy_stats[p["clean_init"]]["median_over_max"], 1e-8),
                "clean_med_over_max": energy_stats[p["clean_init"]]["median_over_max"],
                "shift_med_over_max": energy_stats[p["shifted_init"]]["median_over_max"],
                "shift_frac_lt10pct": energy_stats[p["shifted_init"]]["frac_below_10pct_max"],
            })

        def agg(rs: list[dict]) -> dict:
            ms = float(np.mean([r["s_same"] for r in rs]))
            return {
                "mean_s_same": ms,
                "margin_over_cross": ms - cross_means[sp]["mean"],
                "above_cross_mean_rate": float(np.mean([r["above_cross_mean"] for r in rs])),
                "mean_shift_med_over_max": float(np.mean([r["shift_med_over_max"] for r in rs])),
                "mean_shift_frac_lt10pct": float(np.mean([r["shift_frac_lt10pct"] for r in rs])),
                "n": len(rs),
            }

        by_shift = {}
        for r in rows:
            by_shift.setdefault(r["shift"], []).append(r)

        summary[sp] = {
            "overall": agg(rows),
            "clean_only": agg([r for r in rows if r["shift"] == "clean"]),
            "perturbed_only": agg([r for r in rows if r["shift"] != "clean"]),
            "by_shift": {k: agg(v) for k, v in sorted(by_shift.items())},
        }

    # Include cached DINOv3 & Wan-VAE reference values from 2026-08-07
    ref = json.loads(TRIPLET_RESULTS.read_text())
    summary["cached_2026_08_07_ref"] = {
        "dino": {
            "overall_s_same": ref["summary"]["dino"]["overall"]["mean_s_same"],
            "clean_s_same": ref["summary"]["dino"]["clean_only"]["mean_s_same"],
            "perturbed_s_same": ref["summary"]["dino"]["perturbed_only"]["mean_s_same"],
            "cross_task": ref["controls"]["cross_task"]["dino"],
            "same_task_init_final": ref["controls"]["same_task_init_final"]["dino"],
            "by_shift_s_same": {k: v["mean_s_same"] for k, v in ref["summary"]["dino"]["by_shift"].items()},
        },
        "vae": {
            "overall_s_same": ref["summary"]["vae"]["overall"]["mean_s_same"],
            "clean_s_same": ref["summary"]["vae"]["clean_only"]["mean_s_same"],
            "perturbed_s_same": ref["summary"]["vae"]["perturbed_only"]["mean_s_same"],
            "cross_task": ref["controls"]["cross_task"]["vae"],
            "same_task_init_final": ref["controls"]["same_task_init_final"]["vae"],
            "by_shift_s_same": {k: v["mean_s_same"] for k, v in ref["summary"]["vae"]["by_shift"].items()},
        },
    }
    return summary


def make_teaching_figure(tiles: dict[tuple[str, str], np.ndarray], corr_stats: dict) -> None:
    """Create 4-row x 4-col physical teaching diagram comparing RGB vs real 3-ch HOG raster."""
    rows_data = []

    # Row 1 & 2: Franka Block stacking Clean vs Mixed noise
    if (FRANKA_DIR / "fig4_raw-004.png").exists():
        blk_clean = np.asarray(Image.open(FRANKA_DIR / "fig4_raw-004.png").convert("RGB"), dtype=np.uint8)
        blk_mixed = apply_paper_profile(blk_clean, "mixed", seed=42)
        sc = hog_stages_uint8(blk_clean)
        sm = hog_stages_uint8(blk_mixed)
        rows_data.append(("Franka Clean\n(Block stacking)\n(640×480)", blk_clean, sc, f"max(E)={sc['scale_max_energy']:.2f}\nmed/max={np.median(sc['energy_cells'])/sc['scale_max_energy']:.3f}\nClean baseline"))
        rows_data.append(("Franka Mixed Noise\n(σ=10, speckle=5%)\n(640×480)", blk_mixed, sm, f"max(E)={sm['scale_max_energy']:.2f}\nmed/max={np.median(sm['energy_cells'])/sm['scale_max_energy']:.3f}\n3-ch cos={cos_sim(sc['hog_raster_3ch'], sm['hog_raster_3ch']):.3f}\n0-orig cos={cos_sim(sc['hog_raster_0orig'], sm['hog_raster_0orig']):.3f}"))

    # Row 3 & 4: Real LIBERO T5 Clean vs Texture (lp_313) & Shadow (lp_166)
    t5_clean = tiles[("T5", "pi_379")]
    t5_tex = tiles[("T5", "lp_313")]
    t5_dark = tiles[("T5", "lp_166")]
    st_c = hog_stages_uint8(t5_clean)
    st_t = hog_stages_uint8(t5_tex)
    st_d = hog_stages_uint8(t5_dark)

    rows_data.append(("LIBERO T5 Clean\n(pi_379, 200×200)", t5_clean, st_c, f"max(E)={st_c['scale_max_energy']:.2f}\nmed/max={np.median(st_c['energy_cells'])/st_c['scale_max_energy']:.3f}\nClean anchor"))
    rows_data.append(("LIBERO-Plus Texture\n(T5 lp_313 cobble)", t5_tex, st_t, f"max(E)={st_t['scale_max_energy']:.2f}\nmed/max={np.median(st_t['energy_cells'])/st_t['scale_max_energy']:.3f}\n3-ch cos={cos_sim(st_c['hog_raster_3ch'], st_t['hog_raster_3ch']):.3f}\n0-orig cos={cos_sim(st_c['hog_raster_0orig'], st_t['hog_raster_0orig']):.3f}"))
    rows_data.append(("LIBERO-Plus Shadow\n(T5 lp_166 light-dark)", t5_dark, st_d, f"max(E)={st_d['scale_max_energy']:.2f}\nmed/max={np.median(st_d['energy_cells'])/st_d['scale_max_energy']:.3f}\n3-ch cos={cos_sim(st_c['hog_raster_3ch'], st_d['hog_raster_3ch']):.3f}\n0-orig cos={cos_sim(st_c['hog_raster_0orig'], st_d['hog_raster_0orig']):.3f}"))

    nrows = len(rows_data)
    fig, axes = plt.subplots(nrows, 4, figsize=(12.6, 2.55 * nrows), dpi=118)
    if nrows == 1:
        axes = axes[None, :]

    col_titles = [
        "1. Input RGB Observation",
        "2. True 3-ch HOG Raster\n[(2e/s-1, cos2θ/s, sin2θ/s) → [0,1]]",
        "3. Ch0: Normalized Energy\ne / max(e) ∈ [0, 1]",
        "4. Ch1–2: Orientation Vector\n(cos 2θ, sin 2θ) / max(e)",
    ]

    for r_idx, (row_label, rgb_img, st, note) in enumerate(rows_data):
        ax_rgb, ax_r3, ax_e, ax_ori = axes[r_idx]
        # 1. RGB
        ax_rgb.imshow(rgb_img)
        ax_rgb.set_ylabel(row_label, fontsize=8.8, fontweight="bold", labelpad=8)

        # 2. 3-ch HOG Raster mapped [-1,1] -> [0,1] (what Wan-VAE sees!)
        r3_vis = np.transpose((st["hog_raster_3ch"] + 1.0) * 0.5, (1, 2, 0))
        ax_r3.imshow(np.clip(r3_vis, 0.0, 1.0))

        # 3. Energy e / max(e) heatmap
        e_norm = st["energy_cells"] / st["scale_max_energy"]
        ax_e.imshow(e_norm, cmap="magma", vmin=0.0, vmax=1.0, interpolation="nearest")
        ax_e.text(
            0.03, 0.96, note, transform=ax_e.transAxes,
            ha="left", va="top", fontsize=7.2, color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc="black", ec="none", alpha=0.68),
        )

        # 4. Orientation RGB encoding: R=0.5*(cos2+1), G=0.5*(sin2+1), B=e/scale (zero-edge appears dark/neutral, horizontal vs vertical colored!)
        c2 = (st["hog_orient_2ch"][0] + 1.0) * 0.5
        s2 = (st["hog_orient_2ch"][1] + 1.0) * 0.5
        mag = np.clip(np.sqrt(st["hog_orient_2ch"][0] ** 2 + st["hog_orient_2ch"][1] ** 2) * 1.6, 0.0, 1.0)
        # Render in HSV-like RGB: encode angle with magnitude saturation
        ang_img = np.stack((c2 * mag + 0.15 * (1 - mag), s2 * mag + 0.15 * (1 - mag), (1.0 - c2) * mag + 0.15 * (1 - mag)), axis=-1)
        ax_ori.imshow(np.clip(ang_img, 0.0, 1.0))

        for col_idx, ax in enumerate(axes[r_idx]):
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=9.2, fontweight="bold", pad=8)

    fig.suptitle(
        "True 8×8-Cell 3-Channel HOG Raster (models/hog.py, pre-Wan-VAE): Noise Haze vs. Clutter & Shadow",
        fontsize=10.4, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975], h_pad=0.7, w_pad=0.6)
    OUT_TEACH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_TEACH, dpi=115, bbox_inches="tight")
    plt.close(fig)


def make_probe_figure(corr_stats: dict, triplet_stats: dict) -> None:
    """Create 2-panel quantitative probe figure: stage cosine under corruptions + LIBERO-Plus space."""
    plt.rcParams.update({"font.sans-serif": ["DejaVu Sans"], "figure.dpi": 110})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.7), gridspec_kw={"width_ratios": [1.02, 1.22]})

    # --- Panel A: Stage-by-stage cosine across RoboTwin-Plus corruptions ---
    stages = ["rgb_m11", "raw_grad_xy", "cell8_hist", "l2hys_hist", "hog_raster_0orig", "hog_raster_3ch"]
    stage_labels = ["RGB\n[-1,1]", "Raw Diff\nGrad (gx,gy)", "8×8 Cell\nHist", "2×2 L2-Hys\nHist", "HOG Raster\n(0-origin)", "HOG 3-ch\nRaster"]
    x = np.arange(len(stages))
    prof_cfg = [
        ("mixed", "Mixed noise (σ=10, sp=5%)", "#D93025", "o", "-"),
        ("warm", "Warm filter (tint 25%)", "#E67C00", "s", "-"),
        ("underexposure", "Underexposure (-0.5 EV)", "#1F6FEB", "^", "--"),
        ("contrast", "Reduced contrast (0.80×)", "#0D9488", "D", "-."),
    ]
    for prof, lbl, col, mk, ls in prof_cfg:
        ys = [corr_stats["profiles"][prof][st]["mean_cos"] for st in stages]
        ax1.plot(x, ys, marker=mk, ls=ls, lw=2.1, ms=6, color=col, label=lbl)

    mn_raw = corr_stats["profiles"]["mixed"]["raw_grad_xy"]["mean_cos"]
    mn_cell = corr_stats["profiles"]["mixed"]["cell8_hist"]["mean_cos"]
    mn_r3 = corr_stats["profiles"]["mixed"]["hog_raster_3ch"]["mean_cos"]
    ax1.annotate(
        f"RGB-to-HOG noise trap:\nRaw diff={mn_raw:.2f} → 8×8={mn_cell:.2f}\n[-1,1] raster drops to {mn_r3:.2f}\n(-1.4 dB SNR vs clean)",
        xy=(5, mn_r3),
        xytext=(2.15, 0.34),
        fontsize=7.6,
        color="#B3261E",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF5F5", ec="#F5C2C7"),
        arrowprops=dict(arrowstyle="->", color="#B3261E", lw=1.0),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(stage_labels, fontsize=8.2)
    ax1.set_ylim(0.05, 1.07)
    ax1.set_ylabel("Cosine Fidelity to Clean Reference", fontsize=9.4, fontweight="bold")
    ax1.set_title(f"A. Stage-by-Stage Corruption Resilience (n={corr_stats['n_total']} real obs)", fontsize=10.1, fontweight="bold", pad=10)
    ax1.grid(axis="y", ls=":", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white", framealpha=0.94)

    # --- Panel B: LIBERO-Plus 99-pair Invariance Scale across Representations ---
    cats = ["cross_task", "clean", "light-dark", "light-warm", "texture", "camera", "fog"]
    cat_labels = ["Cross-Task\n(n=36 ctrl)", "Clean\n(n=16)", "Light-Dark\n(n=26)", "Light-Warm\n(n=5)", "Texture\n(n=16)", "Camera\n(n=9)", "Fog\n(n=10)"]

    ref_dino = triplet_stats["cached_2026_08_07_ref"]["dino"]
    ref_vae = triplet_stats["cached_2026_08_07_ref"]["vae"]

    def get_vals(space_key: str, is_ref: dict | None = None) -> list[float]:
        if is_ref is not None:
            out = [is_ref["cross_task"]]
            for c in cats[1:]:
                out.append(is_ref["by_shift_s_same"][c])
            return out
        out = [triplet_stats["cross_task_36"][space_key]["mean"]]
        for c in cats[1:]:
            out.append(triplet_stats[space_key]["by_shift"][c]["mean_s_same"])
        return out

    series = [
        ("DINOv3 (08-07 latent ref)", get_vals("", ref_dino), "#7C3AED", "o", "--"),
        ("Wan2.2 VAE (08-07 latent ref)", get_vals("", ref_vae), "#0D9488", "s", "-"),
        ("RGB [-1,1] (pixel)", get_vals("rgb_m11"), "#64748B", "^", ":"),
        ("HOG 3-ch Raster (pre-VAE)", get_vals("hog_raster_3ch"), "#1F6FEB", "D", "-"),
        ("HOG 0-origin (pre-VAE, no -1 DC)", get_vals("hog_raster_0orig"), "#EA580C", "v", "-."),
    ]
    xp = np.arange(len(cats))
    for lbl, ys, col, mk, ls in series:
        ax2.plot(xp, ys, marker=mk, ls=ls, lw=2.0, ms=5.8, color=col, label=lbl)

    ax2.annotate(
        "DINOv3 cross-task = 0.862\n(semantic over-invariance)",
        xy=(0, ref_dino["cross_task"]),
        xytext=(0.15, 1.02),
        fontsize=7.6,
        color="#5B21B6",
        bbox=dict(boxstyle="round,pad=0.2", fc="#F5F3FF", ec="#DDD6FE"),
        arrowprops=dict(arrowstyle="->", color="#5B21B6", lw=0.9),
    )
    hog3_tex = triplet_stats["hog_raster_3ch"]["by_shift"]["texture"]["mean_s_same"]
    hog3_cam = triplet_stats["hog_raster_3ch"]["by_shift"]["camera"]["mean_s_same"]
    ax2.annotate(
        f"HOG 3-ch drops under\nTexture ({hog3_tex:.2f}) & Camera ({hog3_cam:.2f})",
        xy=(4, hog3_tex),
        xytext=(1.55, 0.14),
        fontsize=7.6,
        color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#BFDBFE"),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9),
    )

    ax2.set_xticks(xp)
    ax2.set_xticklabels(cat_labels, fontsize=7.9)
    ax2.set_ylim(0.02, 1.13)
    ax2.set_ylabel("Mean Pairwise Cosine Similarity", fontsize=9.4, fontweight="bold")
    ax2.set_title("B. LIBERO-Plus Space Scale (99 Pairs + 36 Controls, Pre-VAE for HOG/RGB)", fontsize=9.9, fontweight="bold", pad=10)
    ax2.grid(axis="y", ls=":", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout(w_pad=1.6)
    OUT_PROBE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PROBE, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    verify_hog_unit_tests()
    tiles = load_montage_tiles()
    corr_stats = run_corruption_stage_probe(tiles)
    triplet_stats = run_libero_triplet_probe(tiles)
    make_teaching_figure(tiles, corr_stats)
    make_probe_figure(corr_stats, triplet_stats)

    out = {"corruption_stage_probe": corr_stats, "libero_plus_triplet_probe": triplet_stats}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    print(f"=== CORRUPTION STAGE PROBE (n={corr_stats['n_total']}: {corr_stats['n_franka_640x480']} Franka + {corr_stats['n_libero_200x200']} LIBERO) ===")
    for prof in ["mixed", "warm", "underexposure", "contrast"]:
        st = corr_stats["profiles"][prof]
        print(
            f"  {prof:14s} | RGB cos={st['rgb_m11']['mean_cos']:.3f} ({st['rgb_m11']['mean_snr_db']:+.1f}dB)"
            f" -> RawGrad cos={st['raw_grad_xy']['mean_cos']:.3f} ({st['raw_grad_xy']['mean_snr_db']:+.1f}dB)"
            f" -> 8x8Hist cos={st['cell8_hist']['mean_cos']:.3f}"
            f" -> L2Hys cos={st['l2hys_hist']['mean_cos']:.3f} ({st['l2hys_hist']['mean_snr_db']:+.1f}dB)"
            f" -> HOG3ch cos={st['hog_raster_3ch']['mean_cos']:.3f} ({st['hog_raster_3ch']['mean_snr_db']:+.1f}dB)"
            f" | 0orig cos={st['hog_raster_0orig']['mean_cos']:.3f}"
        )
    if "franka_block_stacking_mixed_audit" in corr_stats:
        ba = corr_stats["franka_block_stacking_mixed_audit"]
        print("  Franka Block stacking Mixed noise energy shift:", json.dumps(ba))

    print("\n=== LIBERO-PLUS 99-PAIR + 36-CROSS SPACE SCALE (PIXEL/HOG-RASTER vs 08-07 LATENT REF) ===")
    for sp in ["rgb_m11", "l2hys_hist", "hog_raster_3ch", "hog_raster_0orig", "hog_orient_2ch"]:
        ov = triplet_stats[sp]["overall"]
        cr = triplet_stats["cross_task_36"][sp]["mean"]
        bs = triplet_stats[sp]["by_shift"]
        print(
            f"  {sp:16s} | cross={cr:.3f} clean={bs['clean']['mean_s_same']:.3f}"
            f" same_all={ov['mean_s_same']:.3f} (margin={ov['margin_over_cross']:+.3f}, >cross={ov['above_cross_mean_rate']*100:.1f}%)"
            f" | light-dark={bs['light-dark']['mean_s_same']:.3f} texture={bs['texture']['mean_s_same']:.3f}"
            f" camera={bs['camera']['mean_s_same']:.3f} fog={bs['fog']['mean_s_same']:.3f}"
        )
    # Energy squashing comparison
    bs_3 = triplet_stats["hog_raster_3ch"]["by_shift"]
    print("  HOG max(energy) squashing (median/max, frac<10% max):",
          {k: (round(bs_3[k]["mean_shift_med_over_max"], 3), round(bs_3[k]["mean_shift_frac_lt10pct"], 3))
           for k in ("clean", "light-dark", "light-warm", "texture", "fog")})
    print(f"Saved JSON  -> {OUT_JSON}")
    print(f"Saved TEACH -> {OUT_TEACH}")
    print(f"Saved PROBE -> {OUT_PROBE}")


if __name__ == "__main__":
    main()
