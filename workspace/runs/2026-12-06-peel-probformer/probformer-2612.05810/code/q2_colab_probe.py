"""Q2: random-mask counterfactual + per-block variance trace on SD3-Medium.

Runs on a Colab T4 (session mode). For each prompt, three arms:
  base         native SD3 sampling
  uncertainty  official ProbFormer refinement (mask = top-rho propagated uncertainty)
  random       same Eq.13 masked correction, mask = random subset of equal size rho*N

Captured evidence per (arm, prompt):
  - output image PNG
  - per-refinement-step per-block propagated-variance trace (mean/max, spatial
    concentration = top-10% score mass share, Spearman vs boundary-layer score)
    -> answers "does propagation preserve spatial localization or smear variance"
  - uncertainty-arm raw score maps per step (patch grid)
  - CLIP text-image cosine as a lightweight adherence metric

Incremental saves to /content/out so a hard stop still leaves partial evidence.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def sh(cmd):
    log(">>", cmd)
    subprocess.run(cmd, shell=True, check=True)


OUT = "/content/out"
os.makedirs(OUT, exist_ok=True)


def main():
    log("installing deps")
    sh("pip install -q diffusers==0.35.2 transformers==4.57.3 accelerate sentencepiece protobuf hf_transfer")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    if not os.path.isdir("/content/ProbFormer_public"):
        sh("git clone --depth 1 https://github.com/Hleephilip/ProbFormer_public /content/ProbFormer_public")
    sys.path.insert(0, "/content/ProbFormer_public/src")

    import numpy as np
    import torch
    from PIL import Image
    from diffusers import StableDiffusion3Pipeline
    from probformer import ProbFormer
    from probformer.applications import img_refine
    from probformer.moments.noise import auxiliary_seed
    import probformer.backbones.sd3 as sd3mod

    # ---------------- instrumentation ----------------
    MODE = {"arm": "uncertainty", "seed": 0, "pi": 0, "step": 0}
    TRACE = []          # one list per propagate_suffix call (per refinement step)
    BOUNDARY = {"score": None}
    CAPTURED = {"scores": []}

    orig_top_mask = img_refine.top_mask

    def patched_top_mask(score, fraction):
        if MODE["arm"] == "random":
            g = torch.Generator().manual_seed(
                auxiliary_seed(MODE["seed"], MODE["step"], MODE["pi"], "random-mask"))
            flat = score.flatten(1)
            k = math.ceil(fraction * flat.shape[1])
            idx = torch.randperm(flat.shape[1], generator=g)[:k]
            sel = torch.zeros_like(flat, dtype=torch.bool)
            sel.scatter_(1, idx[:, None], True)
            return sel.reshape_as(score)
        CAPTURED["scores"].append(score.detach().float().cpu())
        return orig_top_mask(score, fraction)

    img_refine.top_mask = patched_top_mask

    orig_pb = sd3mod.propagate_block

    def wrapped_pb(block, image, text, temb_c, temb_u, query_chunk):
        out = orig_pb(block, image, text, temb_c, temb_u, query_chunk)
        v = out[0].cond_var.detach().float()[0]            # (N, D)
        score = v.sqrt().mean(-1)                          # (N,)
        n = score.numel()
        top10 = float(score.topk(max(1, n // 10)).values.sum() / score.sum().clamp_min(1e-12))
        e = {
            "var_mean": float(v.mean()),
            "var_max": float(v.max()),
            "score_top10_share": top10,
            "score_std": float(score.std()),
        }
        if BOUNDARY["score"] is not None:
            a = score.cpu().numpy()
            b = BOUNDARY["score"]
            ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
            e["spearman_vs_boundary"] = float(np.corrcoef(ra, rb)[0, 1])
        TRACE[-1].append(e)
        return out

    sd3mod.propagate_block = wrapped_pb

    orig_call = img_refine.ImageRefinement.__call__

    def wrapped_call(self, pipe, step, timestep, tensors):
        MODE["step"] = step
        return orig_call(self, pipe, step, timestep, tensors)

    img_refine.ImageRefinement.__call__ = wrapped_call

    # ---------------- model ----------------
    CKPT = "stabilityai/stable-diffusion-3-medium-diffusers"
    log("loading SD3-Medium (bf16)")
    try:
        pipe = StableDiffusion3Pipeline.from_pretrained(CKPT, torch_dtype=torch.bfloat16, variant="bf16")
        log("loaded bf16 variant")
    except Exception as e:                                 # noqa: BLE001
        log("bf16 variant failed:", repr(e)[:300])
        pipe = StableDiffusion3Pipeline.from_pretrained(CKPT, torch_dtype=torch.bfloat16)
        log("loaded default weights")
    pipe.enable_model_cpu_offload()
    model = ProbFormer(pipe, "img-refine")
    log("model ready")

    PROMPTS = [
        "Octagon-shaped Jupiter",
        "Heart-shaped Mercury",
        "Pyramids of Giza made of lava",
        "Machu Picchu made of clay",
        "Angkor Wat made of jelly",
        "Big Ben made of lava",
    ]
    ARMS = ["base", "uncertainty", "random"]

    summary = []
    paths = []
    for pi, prompt in enumerate(PROMPTS):
        for arm in ARMS:
            MODE.update(arm=arm, seed=0, pi=pi, step=0)
            TRACE.clear()
            CAPTURED["scores"].clear()
            t = time.time()
            imgs = model.generate(prompt, seed=0, method=("base" if arm == "base" else "probformer"))
            img = imgs[0]
            slug = prompt.lower().replace(" ", "-")[:40]
            p = f"{OUT}/{arm}_{pi:02d}_{slug}.png"
            img.save(p)
            paths.append((arm, pi, prompt, p))
            np.savez(f"{OUT}/scores_{arm}_{pi:02d}.npz",
                     **{f"step{i}": s.numpy() for i, s in enumerate(CAPTURED["scores"])})
            with open(f"{OUT}/trace_{arm}_{pi:02d}.json", "w") as f:
                json.dump({"prompt": prompt, "arm": arm, "seed": 0, "trace": TRACE}, f)
            rec = {"prompt": prompt, "arm": arm, "pi": pi, "seconds": time.time() - t, "path": p}
            summary.append(rec)
            with open(f"{OUT}/summary.json", "w") as f:
                json.dump(summary, f, indent=2)
            log(f"done [{arm}] '{prompt}' in {rec['seconds']:.0f}s")

    # ---------------- CLIP adherence ----------------
    log("CLIP scoring")
    from transformers import CLIPModel, CLIPProcessor
    cm = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval().to("cuda")
    cp = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def clip_cos(img, prompt):
        with torch.no_grad():
            inp = cp(text=[prompt], images=img, return_tensors="pt", padding=True)
            inp = {k: v.to("cuda") for k, v in inp.items()}
            out = cm(**inp)
        return float(out.logits_per_image[0] / 100.0)      # = cosine similarity

    for rec in summary:
        img = Image.open(rec["path"]).convert("RGB")
        rec["clip_cos"] = clip_cos(img, rec["prompt"])
        log(f"  clip {rec['arm']:11s} {rec['prompt'][:30]:32s} cos={rec['clip_cos']:.4f}")
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    agg = {}
    for arm in ARMS:
        vals = [r["clip_cos"] for r in summary if r["arm"] == arm]
        agg[arm] = {"mean_clip_cos": sum(vals) / len(vals), "n": len(vals)}
    log("arm means:", json.dumps(agg))
    with open(f"{OUT}/arm_means.json", "w") as f:
        json.dump(agg, f, indent=2)

    shutil.make_archive("/content/out_all", "zip", OUT)
    log("ALL DONE ->", "/content/out_all.zip")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        with open(f"{OUT}/error.txt", "w") as f:
            f.write(err)
        raise
