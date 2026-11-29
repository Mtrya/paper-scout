"""Q2: does buying more training loops buy a better fixed point?

Trains the released minimal U-MoLT (hustvl/MoLT @ 1313b83, bla_gpt.u_molt) at
N_train in {1, 2, 4} loops (plus an optional detach_loop_memory on/off cell)
on one small corpus with an identical token budget and seed, then evaluates:

  * final-loop CE (unrolled at the trained N),
  * single-pass CE via forward_recurrent (the MoL decoding schedule),
  * the deep-unroll loop_losses trajectory (does inference-time looping help?),
  * greedy agreement rates between the schedules.

Self-contained for a fresh Colab VM: clones the repo, checks out the commit,
installs coqpit, imports bla_gpt.u_molt.  Locally, set MOLT_ROOT to an
existing checkout to skip the clone.  Everything that matters for
reproduction (seeds, steps, batch, sequence length, hardware, corpus) is
recorded in the results JSON.

Usage (Colab):  colab exec -f train_loop_depth.py
Usage (local):  MOLT_ROOT=/path/to/MoLT RESULTS_DIR=/tmp python3 train_loop_depth.py --device cpu --budget 16384 --runs 1T,2T,2F
"""

import argparse
import io
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.request
import zipfile
from dataclasses import asdict
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_URL = "https://github.com/hustvl/MoLT.git"
REPO_COMMIT = "1313b83"
SEED = 1234
VOCAB_SIZE = 4096
SEQ_LEN = 256
BATCH_SIZE = 16
TOKEN_BUDGET = 20_000_000
LR = 3e-4
WARMUP_STEPS = 60
EVAL_CROPS = 512
RECURRENT_CROPS = 128
TRAJECTORY_LOOPS = 12
GREEDY_PROMPTS = 4
GREEDY_PREFIX = 64
GREEDY_NEW_TOKENS = 24
GREEDY_DEEP_LOOPS = 32


def bootstrap_repo():
    root = Path(os.environ.get("MOLT_ROOT", "/content/MoLT"))
    if not root.exists():
        subprocess.run(["git", "clone", REPO_URL, str(root)], check=True)
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()
    if not head.startswith(REPO_COMMIT):
        subprocess.run(["git", "-C", str(root), "checkout", REPO_COMMIT], check=True)
    try:
        import coqpit  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "coqpit==0.0.17"], check=True)
    bla_gpt = root / "language_tasks" / "BlaGPT"
    sys.path.insert(0, str(bla_gpt))
    from bla_gpt.u_molt import UMoLT, UMoLTConfig  # noqa: F401
    return root, UMoLT, UMoLTConfig


ROOT, UMoLT, UMoLTConfig = bootstrap_repo()


# --------------------------------------------------------------------------
# Corpus: WikiText-2 word level, with a synthetic induction fallback.
# --------------------------------------------------------------------------

WIKITEXT_URL = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-v1.zip"


def _read_wikitext_cache():
    cache = Path(os.environ.get("WIKITEXT_CACHE", "/tmp/wikitext2_tokens.json"))
    if cache.exists():
        data = json.loads(cache.read_text())
        return data["train"], data["valid"], str(cache)
    return None


def _download_wikitext():
    cache = Path(os.environ.get("WIKITEXT_CACHE", "/tmp/wikitext2_tokens.json"))
    if cache.exists():
        data = json.loads(cache.read_text())
        return data["train"], data["valid"]
    print(f"[data] downloading {WIKITEXT_URL}", flush=True)
    buf = io.BytesIO()
    with urllib.request.urlopen(WIKITEXT_URL, timeout=120) as resp:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            buf.write(chunk)
    buf.seek(0)
    out = {}
    with zipfile.ZipFile(buf) as zf:
        for name in zf.namelist():
            for split in ("train", "valid"):
                if name.endswith(f"wiki.{split}.tokens"):
                    text = zf.read(name).decode("utf-8")
                    out[split] = text.split()
    if "train" not in out or "valid" not in out:
        raise RuntimeError(f"wikitext archive missing splits: {list(out)}")
    cache.write_text(json.dumps(out))
    return out["train"], out["valid"]


def _synthetic_tokens(n_tokens, seed):
    """Induction/copy task: with prob 0.35 token[i] repeats token[i-gap]."""
    rng = random.Random(seed)
    toks = []
    for i in range(n_tokens):
        if i >= 16 and rng.random() < 0.35:
            gap = rng.randint(16, min(200, i))
            toks.append(toks[i - gap])
        else:
            toks.append(rng.randrange(VOCAB_SIZE))
    return toks


def _hf_wikitext():
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    train = "\n".join(ds["train"]["text"]).split()
    valid = "\n".join(ds["validation"]["text"]).split()
    if len(train) < 1_000_000 or len(valid) < 50_000:
        raise RuntimeError(f"wikitext too small: {len(train)}/{len(valid)}")
    return train, valid


def build_corpus():
    cached = _read_wikitext_cache()
    if cached is not None:
        return cached[0], cached[1], "wikitext-2 (cache)"
    for name, loader in (("wikitext-2 (hf)", _hf_wikitext),
                         ("wikitext-2 (s3)", _download_wikitext)):
        try:
            train, valid = loader()
            cache = Path(os.environ.get("WIKITEXT_CACHE", "/tmp/wikitext2_tokens.json"))
            cache.write_text(json.dumps({"train": train, "valid": valid}))
            return train, valid, name
        except Exception as exc:  # noqa: BLE001
            print(f"[data] {name} failed: {exc!r}", flush=True)
    print("[data] falling back to synthetic induction corpus", flush=True)
    n = max(TOKEN_BUDGET // 4, 2_000_000)
    train = _synthetic_tokens(n, SEED)
    valid = _synthetic_tokens(300_000, SEED + 1)
    return train, valid, "synthetic-induction"


def build_vocab(train_tokens):
    from collections import Counter
    counts = Counter(train_tokens)
    vocab = [w for w, _ in counts.most_common(VOCAB_SIZE - 1)]
    stoi = {w: i + 1 for i, w in enumerate(vocab)}  # 0 reserved for <unk>
    return stoi, vocab


def encode(tokens, stoi):
    unk = 0
    return torch.tensor([stoi.get(t, unk) for t in tokens], dtype=torch.long)


# --------------------------------------------------------------------------
# Model / training
# --------------------------------------------------------------------------

def build_model(UMoLTConfig, num_loops, detach):
    cfg = UMoLTConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=256,
        num_heads=8,
        num_kv_heads=2,
        num_encoder_layers=6,
        num_decoder_layers=6,
        block_size=1024,
        sequence_length=SEQ_LEN,
        device_batch_size=BATCH_SIZE,
        num_loops=num_loops,
        num_eval_loops=num_loops,
        detach_loop_memory=detach,
        loop_loss_weights=[1.0] * num_loops,  # uniform: mean CE over loops
        loop_kv_layers=None,
        mola_layers=None,
        depth_sources="full",
        mola_backend="eager",  # reference path; no Triton dependency on T4
        qk_norm=True,
        norm_placement="pre",
        tie_word_embeddings=True,
    )
    torch.manual_seed(SEED)
    model = UMoLT(cfg)
    return model


def crops_from(tokens_tensor, start, n_crops, crop_len):
    out = []
    for i in range(n_crops):
        s = start + i * (crop_len + 1)
        out.append(tokens_tensor[s:s + crop_len + 1])
    return torch.stack(out)


@torch.no_grad()
def evaluate(model, val_tokens, num_loops, device):
    model.eval()
    crop = SEQ_LEN + 1
    max_crops = min(EVAL_CROPS, (len(val_tokens) - 1) // crop)
    val = crops_from(val_tokens, 0, max_crops, SEQ_LEN).to(device)
    x, y = val[:, :-1], val[:, 1:]

    final_ce, n_tok = 0.0, 0
    for i in range(0, x.shape[0], 64):
        xb, yb = x[i:i + 64], y[i:i + 64]
        out = model.forward_unrolled(xb, yb, num_loops=num_loops)
        final_ce += out.loss.item() * xb.numel()
        n_tok += xb.numel()
    final_ce /= n_tok

    rec_x = x[:min(RECURRENT_CROPS, x.shape[0])]
    rec_y = y[:rec_x.shape[0]]
    rec_logits, _ = model.forward_recurrent(rec_x)
    rec_ce = torch.nn.functional.cross_entropy(
        rec_logits.reshape(-1, rec_logits.shape[-1]), rec_y.reshape(-1)).item()

    traj = torch.zeros(TRAJECTORY_LOOPS)
    for i in range(0, x.shape[0], 64):
        out = model.forward_unrolled(x[i:i + 64], y[i:i + 64],
                                     num_loops=TRAJECTORY_LOOPS)
        traj += torch.tensor([l.item() for l in out.loop_losses])
    traj /= math.ceil(x.shape[0] / 64)

    return {"final_loop_ce": final_ce, "recurrent_ce": rec_ce,
            "unroll_trajectory": {"loops": TRAJECTORY_LOOPS,
                                  "ce_per_loop": traj.tolist()}}


@torch.no_grad()
def greedy_eval(model, val_tokens, num_loops, device):
    model.eval()
    crop = SEQ_LEN + 1
    n = min(GREEDY_PROMPTS, (len(val_tokens) - 1) // crop)
    starts = [i * crop for i in range(n)]
    prompts = torch.stack([val_tokens[s:s + GREEDY_PREFIX] for s in starts]).to(device)

    def gen(schedule, loops=None):
        old = model.config.num_eval_loops
        if loops is not None:
            model.config.num_eval_loops = loops
        try:
            out = model.generate(prompts.clone(), max_new_tokens=GREEDY_NEW_TOKENS,
                                 temperature=0, schedule=schedule)
        finally:
            model.config.num_eval_loops = old
        return out

    g_native = gen("unrolled", num_loops)
    g_deep = gen("unrolled", GREEDY_DEEP_LOOPS)
    g_rec = gen("recurrent")

    def agree(a, b):
        tokens = (a[:, GREEDY_PREFIX:] != b[:, GREEDY_PREFIX:]).sum().item()
        return 1.0 - tokens / a[:, GREEDY_PREFIX:].numel(), tokens == 0

    r_vs_deep, r_vs_deep_exact = agree(g_rec, g_deep)
    r_vs_nat, r_vs_nat_exact = agree(g_rec, g_native)
    return {"prompts": n, "new_tokens": GREEDY_NEW_TOKENS, "deep_loops": GREEDY_DEEP_LOOPS,
            "recurrent_vs_deep_agree_rate": r_vs_deep,
            "recurrent_vs_deep_exact_match": r_vs_deep_exact,
            "recurrent_vs_native_agree_rate": r_vs_nat,
            "recurrent_vs_native_exact_match": r_vs_nat_exact,
            "native_tokens": g_native[:, GREEDY_PREFIX:].tolist(),
            "recurrent_tokens": g_rec[:, GREEDY_PREFIX:].tolist()}


def lr_at(step, total):
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    t = (step - WARMUP_STEPS) / max(1, total - WARMUP_STEPS)
    return LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))


def train_one(model, train_tokens, device, steps, use_amp):
    model.train()
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95),
                            eps=1e-8, weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    g = torch.Generator().manual_seed(SEED)
    n = len(train_tokens)
    curve, t0 = [], time.time()
    for step in range(steps):
        lr = lr_at(step, steps)
        for group in opt.param_groups:
            group["lr"] = lr
        starts = torch.randint(0, n - SEQ_LEN - 1, (BATCH_SIZE,), generator=g)
        batch = torch.stack([train_tokens[s:s + SEQ_LEN + 1] for s in starts.tolist()])
        x, y = batch[:, :-1].to(device), batch[:, 1:].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 25 == 0 or step == steps - 1:
            curve.append({"step": step, "loss": round(loss.item(), 5), "lr": round(lr, 8)})
            print(f"[train N={model.config.num_loops} d={model.config.detach_loop_memory}] "
                  f"step {step + 1}/{steps} loss {loss.item():.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return curve, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=str, default="1T,2T,4T,2F,4F",
                    help="comma list like 1T,2T,4T,2F,4F (N + detach flag)")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--budget", type=int, default=TOKEN_BUDGET)
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--seq", type=int, default=SEQ_LEN)
    ap.add_argument("--results", type=str, default=None)
    args = ap.parse_args()

    globals()["BATCH_SIZE"], globals()["SEQ_LEN"], globals()["TOKEN_BUDGET"] = \
        args.batch, args.seq, args.budget

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.startswith("cuda")
    torch.backends.cudnn.benchmark = True
    results_dir = Path(args.results or os.environ.get("RESULTS_DIR")
                       or ("/content/results" if Path("/content").exists() else "results"))
    results_dir.mkdir(parents=True, exist_ok=True)

    train_toks, val_toks, corpus_name = build_corpus()
    stoi, vocab = build_vocab(train_toks)
    train_ids = encode(train_toks, stoi)
    val_ids = encode(val_toks, stoi)
    print(f"[data] corpus={corpus_name} train_tokens={len(train_toks)} "
          f"valid_tokens={len(val_toks)} vocab_used={len(vocab) + 1}", flush=True)

    gpu_name = (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    meta = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "repo": REPO_URL, "commit": REPO_COMMIT,
        "u_molt": "language_tasks/BlaGPT/bla_gpt/u_molt.py",
        "gpu": gpu_name,
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "mola_backend": "eager",
        "train_dtype": "fp16-amp" if use_amp else "fp32",
        "corpus": corpus_name,
        "vocab_size": VOCAB_SIZE,
        "seq_len": SEQ_LEN, "batch_size": BATCH_SIZE,
        "tokens_per_step": BATCH_SIZE * SEQ_LEN,
        "token_budget": TOKEN_BUDGET,
        "steps_per_run": TOKEN_BUDGET // (BATCH_SIZE * SEQ_LEN),
        "optimizer": f"AdamW lr={LR} betas=(0.9,0.95) wd=0.1, cosine to 5%, warmup {WARMUP_STEPS}",
        "loop_loss_weights": "uniform (mean CE over loops)",
        "seed": SEED,
        "note": "loop_loss_weights uniform, not the paper's [1,2]; same seed/budget/data order across runs",
    }

    out_path = results_dir / "train_loop_depth.json"
    payload = {"meta": meta, "runs": []}
    if out_path.exists():
        payload = json.loads(out_path.read_text())
        payload["meta"] = meta

    for spec in args.runs.split(","):
        spec = spec.strip()
        num_loops, detach = int(spec[:-1]), spec[-1] == "T"
        if any(r["N"] == num_loops and r["detach"] == detach for r in payload["runs"]):
            print(f"[skip] N={num_loops} detach={detach} already done", flush=True)
            continue
        print(f"=== run N={num_loops} detach={detach} ===", flush=True)
        model = build_model(UMoLTConfig, num_loops, detach)
        n_params = sum(p.numel() for p in model.parameters())
        steps = TOKEN_BUDGET // (BATCH_SIZE * SEQ_LEN)
        curve, t_sec = train_one(model, train_ids, device, steps, use_amp)
        ckpt_name = f"ckpt_N{num_loops}_detach{int(detach)}.pt"
        torch.save({"config": asdict(model.config),
                    "state": model.state_dict()},
                   results_dir / ckpt_name)
        ev = evaluate(model, val_ids, num_loops, device)
        gr = greedy_eval(model, val_ids, num_loops, device)
        entry = {"N": num_loops, "detach": detach, "seed": SEED, "steps": steps,
                 "params": n_params, "train_time_sec": round(t_sec, 1),
                 "ckpt": ckpt_name, "train_loss_curve": curve,
                 "eval": ev, "greedy": gr}
        payload["runs"].append(entry)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"[done] N={num_loops} detach={detach} "
              f"final_ce={ev['final_loop_ce']:.4f} recurrent_ce={ev['recurrent_ce']:.4f} "
              f"({t_sec:.0f}s)", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[all] results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
