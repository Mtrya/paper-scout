"""Q2: random-mask counterfactual + per-block variance trace on SD3-Medium.

Runs on a Colab GPU session in PHASES (the CLI<->kernel link can drop, so each
phase is a short, independently retryable exec; Python globals persist across
execs on the same kernel):

  PHASE=setup  download weights + build the pipeline + load to GPU.
  PHASE=run    6 prompts x 3 arms (base / uncertainty / random-mask), saving
               images, per-step score maps and per-block variance traces.
  PHASE=eval   CLIP scoring + arm means + zip of /content/out.

Arms: base = native SD3 sampling; uncertainty = official ProbFormer refinement
(mask = top-rho propagated uncertainty); random = same Eq.13 masked correction
with a random mask of equal size (isolates the value of the uncertainty signal).

Weights note: SD3-Medium is gated on HF and no HF token is available. The
official diffusers-format repo is mirrored file-for-file in the ungated repos
ckpt/stable-diffusion-3-medium-diffusers and v2ray/stable-diffusion-3-medium-diffusers;
we snapshot-download the needed subset (transformer/vae/text encoders/
tokenizers/scheduler, ~15.5 GB) straight from the HF CDN via hf_transfer.
(The ModelScope single-file route was tried first and rate-limited to death:
every range worker timed out on the modelscope.cn API.)
"""

import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

T0 = time.time()
PHASE = os.environ.get("PHASE", "all")
OUT = "/content/out"
os.makedirs(OUT, exist_ok=True)

# Cross-exec state lives at module level: patched closures below resolve these
# names through the kernel globals at call time, so re-executing this file on
# a retry always swaps in fresh objects for them.
MODE = {"arm": "base", "seed": 0, "pi": 0}
STEP = {"n": 0}
TRACE = []
CAPTURED = {"scores": []}
BOUNDARY = {"score": None}


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def sh(cmd, tries=1):
    for attempt in range(tries):
        log(">>", cmd)
        r = subprocess.run(cmd, shell=True)
        if r.returncode == 0:
            return
        log(f"command failed (attempt {attempt}): {cmd}")
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"command failed after {tries} tries: {cmd}")


def free_previous():
    """The kernel persists between execs: drop models a previous phase left."""
    import gc

    for n in ("model", "pipe", "transformer", "te1", "te2", "te3", "vae",
              "scheduler", "tok1", "tok2", "tok3"):
        if n in globals():
            del globals()[n]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def setup():
    global model
    free_previous()
    log("installing deps")
    sh("pip install -q diffusers==0.35.2 transformers==4.57.3 accelerate "
       "sentencepiece protobuf hf_transfer requests", tries=3)
    # keep sentencepiece's protobuf gencode and the protobuf runtime in sync
    # (mismatch otherwise kills T5TokenizerFast: "gencode 7.36.1 runtime 6.33.6")
    sh("pip install -q -U protobuf sentencepiece", tries=3)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    if not os.path.isdir("/content/ProbFormer_public"):
        sh("git clone --depth 1 https://github.com/Hleephilip/ProbFormer_public "
           "/content/ProbFormer_public", tries=3)
    sys.path.insert(0, "/content/ProbFormer_public/src")

    from diffusers import (AutoencoderKL, FlowMatchEulerDiscreteScheduler,
                           SD3Transformer2DModel, StableDiffusion3Pipeline)
    from probformer import ProbFormer
    from transformers import (CLIPTextModelWithProjection, CLIPTokenizer,
                              T5EncoderModel, T5TokenizerFast)
    from huggingface_hub import snapshot_download

    PATTERNS = ["transformer/*", "vae/*", "text_encoder/*", "text_encoder_2/*",
                "text_encoder_3/*", "tokenizer/*", "tokenizer_2/*",
                "tokenizer_3/*", "scheduler/*", "model_index.json"]
    local = None
    for repo in ("ckpt/stable-diffusion-3-medium-diffusers",
                 "v2ray/stable-diffusion-3-medium-diffusers"):
        try:
            log(f"snapshot_download {repo} (subset, ~15.5 GB, hf_transfer)")
            local = snapshot_download(repo_id=repo, allow_patterns=PATTERNS,
                                      local_dir="/content/sd3m", max_workers=8)
            break
        except Exception as e:  # noqa: BLE001
            log(f"snapshot failed for {repo}: {type(e).__name__}: {repr(e)[:200]}")
    if local is None:
        raise RuntimeError("all SD3-Medium diffusers mirrors failed")
    log("weights at", local)

    # CLIP-base for the eval-phase scoring, so eval needs no network
    snapshot_download("openai/clip-vit-base-patch32",
                      allow_patterns=["config.json", "model.safetensors",
                                      "preprocessor_config.json",
                                      "tokenizer_config.json", "vocab.json",
                                      "merges.txt"],
                      local_dir="/content/clip_score")

    log("loading transformer")
    transformer = SD3Transformer2DModel.from_pretrained(
        f"{local}/transformer", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True).to("cuda")
    log("transformer config:", {k: transformer.config.get(k) for k in
                                ("num_layers", "num_attention_heads", "attention_head_dim",
                                 "qk_norm", "dual_attention_layers", "sample_size")})
    log("loading vae / encoders / tokenizers")
    vae = AutoencoderKL.from_pretrained(f"{local}/vae", torch_dtype=torch.bfloat16,
                                        low_cpu_mem_usage=True).to("cuda")
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        json.load(open(f"{local}/scheduler/scheduler_config.json")))
    te1 = CLIPTextModelWithProjection.from_pretrained(
        f"{local}/text_encoder", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True).to("cuda")
    te2 = CLIPTextModelWithProjection.from_pretrained(
        f"{local}/text_encoder_2", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True).to("cuda")
    te3 = T5EncoderModel.from_pretrained(
        f"{local}/text_encoder_3", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True).to("cuda")
    tok1 = CLIPTokenizer.from_pretrained(f"{local}/tokenizer")
    tok2 = CLIPTokenizer.from_pretrained(f"{local}/tokenizer_2")
    tok3 = T5TokenizerFast.from_pretrained(f"{local}/tokenizer_3")

    log("assembling pipeline")
    pipe = StableDiffusion3Pipeline(transformer=transformer, text_encoder=te1,
                                    text_encoder_2=te2, text_encoder_3=te3,
                                    tokenizer=tok1, tokenizer_2=tok2,
                                    tokenizer_3=tok3, vae=vae, scheduler=scheduler)
    model = ProbFormer(pipe, "img-refine")
    log("model ready")


def run_arms():
    if "model" not in globals():
        raise RuntimeError("model not loaded in this kernel; run PHASE=setup first")
    from probformer.applications import img_refine
    from probformer.moments.noise import auxiliary_seed
    import probformer.backbones.sd3 as sd3mod

    if not getattr(img_refine, "_q2_patched_v2", False):
        orig_top_mask = img_refine.top_mask

        def patched_top_mask(score, fraction):
            step = STEP["n"]
            STEP["n"] += 1
            if MODE["arm"] == "random":
                g = torch.Generator().manual_seed(
                    auxiliary_seed(MODE["seed"], step, MODE["pi"], "random-mask"))
                flat = score.flatten(1)
                k = math.ceil(fraction * flat.shape[1])
                idx = torch.randperm(flat.shape[1], generator=g)[:k].to(flat.device)
                idx = idx.unsqueeze(0).expand(flat.shape[0], -1)
                sel = torch.zeros_like(flat, dtype=torch.bool)
                sel.scatter_(1, idx, True)
                return sel.reshape_as(score)
            CAPTURED["scores"].append(score.detach().float().cpu())
            return orig_top_mask(score, fraction)

        img_refine.top_mask = patched_top_mask

        orig_pb = sd3mod.propagate_block

        def wrapped_pb(block, image, text, temb_c, temb_u, query_chunk):
            out = orig_pb(block, image, text, temb_c, temb_u, query_chunk)
            v = out[0].cond_var.detach().float()[0]
            score = v.sqrt().mean(-1)
            n = score.numel()
            top10 = float(score.topk(max(1, n // 10)).values.sum() / score.sum().clamp_min(1e-12))
            e = {"block": len(TRACE[-1]) if TRACE else 0,
                 "var_mean": float(v.mean()), "var_max": float(v.max()),
                 "score_top10_share": top10, "score_std": float(score.std())}
            if BOUNDARY["score"] is not None:
                a = score.cpu().numpy()
                ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(BOUNDARY["score"]))
                e["spearman_vs_boundary"] = float(np.corrcoef(ra, rb)[0, 1])
            else:
                BOUNDARY["score"] = score.cpu().numpy()
            if TRACE:
                TRACE[-1].append(e)
            return out

        sd3mod.propagate_block = wrapped_pb

        orig_ps = img_refine.propagate_suffix

        def wrapped_ps(*a, **k):
            TRACE.append([])
            BOUNDARY["score"] = None
            return orig_ps(*a, **k)

        img_refine.propagate_suffix = wrapped_ps
        img_refine._q2_patched = True
        img_refine._q2_patched_v2 = True
        log("instrumentation installed")

    PROMPTS = [
        "Octagon-shaped Jupiter",
        "Heart-shaped Mercury",
        "Pyramids of Giza made of lava",
        "Machu Picchu made of clay",
        "Angkor Wat made of jelly",
        "Big Ben made of lava",
    ]
    ARMS = ["base", "uncertainty", "random"]

    summary_path = f"{OUT}/summary.json"
    summary = json.loads(open(summary_path).read()) if os.path.isfile(summary_path) else []
    done_keys = {(r["arm"], r["pi"]) for r in summary}
    for pi, prompt in enumerate(PROMPTS):
        for arm in ARMS:
            if (arm, pi) in done_keys:
                log(f"skip finished [{arm}] {prompt}")
                continue
            MODE.update(arm=arm, seed=0, pi=pi)
            STEP["n"] = 0
            TRACE.clear()
            CAPTURED["scores"].clear()
            BOUNDARY["score"] = None
            t = time.time()
            imgs = model.generate(prompt, seed=0, method=("base" if arm == "base" else "probformer"))
            img = imgs[0]
            slug = prompt.lower().replace(" ", "-")[:40]
            p = f"{OUT}/{arm}_{pi:02d}_{slug}.png"
            img.save(p)
            if CAPTURED["scores"]:
                np.savez(f"{OUT}/scores_{arm}_{pi:02d}.npz",
                         **{f"step{i}": s.numpy() for i, s in enumerate(CAPTURED["scores"])})
            with open(f"{OUT}/trace_{arm}_{pi:02d}.json", "w") as f:
                json.dump({"prompt": prompt, "arm": arm, "seed": 0, "trace": TRACE}, f)
            rec = {"prompt": prompt, "arm": arm, "pi": pi,
                   "seconds": time.time() - t, "path": p}
            summary.append(rec)
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            log(f"done [{arm}] '{prompt}' in {rec['seconds']:.0f}s")


def eval_clip():
    summary_path = f"{OUT}/summary.json"
    summary = json.loads(open(summary_path).read())
    log("CLIP scoring")
    import torch as th
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    src = "/content/clip_score"
    cm = CLIPModel.from_pretrained(src).eval().to("cuda")
    cp = CLIPProcessor.from_pretrained(src)

    def clip_cos(img, prompt):
        with th.no_grad():
            inp = cp(text=[prompt], images=img, return_tensors="pt", padding=True)
            inp = {k: v.to("cuda") for k, v in inp.items()}
            out = cm(**inp)
        return float(out.logits_per_image[0] / 100.0)

    for rec in summary:
        if "clip_cos" in rec:
            continue
        img = Image.open(rec["path"]).convert("RGB")
        rec["clip_cos"] = clip_cos(img, rec["prompt"])
        log(f"  clip {rec['arm']:11s} {rec['prompt'][:30]:32s} cos={rec['clip_cos']:.4f}")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

    agg = {}
    for arm in ("base", "uncertainty", "random"):
        vals = [r["clip_cos"] for r in summary if r["arm"] == arm and "clip_cos" in r]
        agg[arm] = {"mean_clip_cos": sum(vals) / len(vals) if vals else None, "n": len(vals)}
    log("arm means:", json.dumps(agg))
    with open(f"{OUT}/arm_means.json", "w") as f:
        json.dump(agg, f, indent=2)

    shutil.make_archive("/content/out_all", "zip", OUT)
    log("ALL DONE ->", "/content/out_all.zip")


if __name__ == "__main__":
    try:
        if PHASE in ("setup", "all"):
            setup()
        if PHASE in ("run", "all"):
            run_arms()
        if PHASE in ("eval", "all"):
            eval_clip()
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        with open(f"{OUT}/error_{PHASE}.txt", "w") as f:
            f.write(err)
        raise
