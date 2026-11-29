"""Q3: post-training equivalence boundary of U-MoLT.

Loads a trained U-MoLT checkpoint (from train_loop_depth.py), then for each
(T, dtype) in a grid measures how far the token-ordered single-pass recurrence
(forward_recurrent) and the deep unroll (forward_unrolled with N = T + 1)
agree on the trained weights:

  * max logit error at N = T+1,
  * per-position sustained-match ladder (smallest N from which the unroll
    stays equal to the recurrence),
  * wall clock of one recurrent pass vs one deep unroll,
  * KV bytes held by the recurrent state (per token),
  * greedy-generation agreement between the two schedules.

Usage (Colab):  colab exec -f verify_trained.py   (after uploading; checkpoints
                 expected under /content/results)
Usage (local):  MOLT_ROOT=/path/to/MoLT python3 verify_trained.py \
                  --ckpt /path/to/ckpt_N2_detachTrue.pt --device cpu
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_loop_depth import UMoLT, UMoLTConfig  # noqa: E402  (bootstraps the repo import)


def load_model(ckpt_path, device):
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = UMoLTConfig(**blob["config"])
    model = UMoLT(cfg)
    model.load_state_dict(blob["state"])
    return model.to(device).eval()


def state_bytes(state):
    total = 0
    for cache in list(state["encoder"]) + list(state["decoder"]):
        if cache is None:
            continue
        for t in cache:
            total += t.numel() * t.element_size()
    return total


@torch.no_grad()
def sustained_match(errors, tol):
    out = []
    for t in range(errors.shape[1]):
        sus = -1
        for n in range(1, errors.shape[0]):
            if bool((errors[n:, t] < tol).all()):
                sus = n
                break
        out.append(sus)
    return out


@torch.no_grad()
def run_config(model, T, dtype, tol, device, seed=7, ladder=True):
    torch.manual_seed(seed)
    ids = torch.randint(0, model.config.vocab_size, (1, T), device=device)
    model_d = model.to(getattr(torch, dtype) if isinstance(dtype, str) else dtype)

    t0 = time.time()
    rec, state = model_d.forward_recurrent(ids)
    torch.cuda.synchronize() if device.startswith("cuda") else None
    rec_ms = (time.time() - t0) * 1000

    t0 = time.time()
    deep = model_d.forward_unrolled(ids, num_loops=T + 1, last_token_only=False).logits
    torch.cuda.synchronize() if device.startswith("cuda") else None
    unroll_ms = (time.time() - t0) * 1000

    max_err = float((deep[0] - rec[0]).abs().max())

    match_loop = None
    if ladder:
        errors = torch.full((T + 2, T), float("nan"), dtype=torch.float64)
        for n in range(1, T + 2):
            logits = model_d.forward_unrolled(ids, num_loops=n, last_token_only=False).logits
            errors[n] = (logits[0].double() - rec[0].double()).abs().amax(dim=-1).cpu()
        match_loop = sustained_match(errors, tol)
    prompt_len, new_tokens = min(32, T // 2), min(16, max(4, T // 4))
    prompt = ids[:, :prompt_len]
    old = model_d.config.num_eval_loops
    model_d.config.num_eval_loops = T + 1
    try:
        g_u = model_d.generate(prompt.clone(), max_new_tokens=new_tokens, temperature=0)
        g_r = model_d.generate(prompt.clone(), max_new_tokens=new_tokens,
                               temperature=0, schedule="recurrent")
    finally:
        model_d.config.num_eval_loops = old
    agree = float((g_u[:, prompt_len:] == g_r[:, prompt_len:]).float().mean())

    return {
        "T": T, "dtype": dtype, "tol": tol,
        "max_err_at_N_eq_T_plus_1": max_err,
        "sustained_match_loop": match_loop,
        "recurrent_ms": round(rec_ms, 2),
        "unrolled_T_plus_1_ms": round(unroll_ms, 2),
        "kv_total_bytes": state_bytes(state),
        "kv_bytes_per_token": round(state_bytes(state) / T, 1),
        "greedy": {"prompt_len": prompt_len, "new_tokens": new_tokens,
                   "deep_loops": T + 1, "agree_rate": agree,
                   "exact_match": bool(torch.equal(g_u, g_r))},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--out", type=str, default="verify_trained.json")
    ap.add_argument("--grid", type=str,
                    default="12:float64,64:float64,128:float64,12:float32,64:float32,128:float32",
                    help="comma list of T:dtype; each config runs the per-position ladder")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    tol_for = {"float64": 1e-8, "float32": 1e-2}
    grid = []
    for spec in args.grid.split(","):
        t_str, dt = spec.strip().split(":")
        grid.append((int(t_str), dt, True))
    grid = [(t, d, True) for t, d, _ in grid]

    payload = {"meta": {"gpu": gpu, "device": device,
                        "torch": torch.__version__,
                        "grid": [f"T={t},{d}" for t, d, _ in grid]}, "models": {}}
    out_path = Path(args.out)
    if out_path.exists():
        payload = json.loads(out_path.read_text())
        payload["meta"] = {"gpu": gpu, "device": device,
                           "torch": torch.__version__,
                           "grid": [f"T={t},{d}" for t, d, _ in grid]}

    for ckpt in args.ckpt:
        name = Path(ckpt).stem
        if name in payload["models"]:
            print(f"[skip] {name} already measured", flush=True)
            continue
        model = load_model(ckpt, device)
        cfg = model.config
        payload["models"][name] = {
            "N_train": cfg.num_loops, "detach_loop_memory": cfg.detach_loop_memory,
            "hidden_size": cfg.hidden_size,
            "configs": []}
        for T, dtype, ladder in grid:
            entry = run_config(model, T, dtype, tol_for[dtype], device, ladder=ladder)
            payload["models"][name]["configs"].append(entry)
            print(f"[{name}] T={T} {dtype}: max_err@N=T+1={entry['max_err_at_N_eq_T_plus_1']:.3e} "
                  f"rec={entry['recurrent_ms']}ms unroll={entry['unrolled_T_plus_1_ms']}ms "
                  f"kv/tok={entry['kv_bytes_per_token']}B greedy={entry['greedy']['agree_rate']:.2f}",
                  flush=True)
            out_path.write_text(json.dumps(payload, indent=2))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[done] {out_path}", flush=True)


if __name__ == "__main__":
    main()
