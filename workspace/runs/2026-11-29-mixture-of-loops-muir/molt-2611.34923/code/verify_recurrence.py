"""Verify the finite-prefix stabilization claim of U-MoLT on the released code.

The released minimal implementation (hustvl/MoLT, language_tasks/BlaGPT) exposes
both schedules:
  * forward_unrolled(..., num_loops=N): N parallel encoder loops, decoder at the
    final loop;
  * forward_recurrent(...): one encoder/decoder traversal per token in token
    order, with per-layer caches.

Proposition 1 / Corollary 1 claim that for every position t the unrolled output
at loop r >= t + 2 equals the token-ordered recurrent output.  This script
measures that staircase directly on random weights, in float64, for both
all-layer and sparse feedback placement.  It also checks Proposition 2 (decoder
omission) and greedy generation under the two schedules.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

BLA_GPT = Path(__file__).resolve().parents[4] / "code" / "MoLT" / "language_tasks" / "BlaGPT"
sys.path.insert(0, str(BLA_GPT))

from bla_gpt.u_molt import UMoLT, UMoLTConfig  # noqa: E402


def build_model(sparse: bool, seed: int = 0) -> UMoLT:
    cfg = UMoLTConfig(
        vocab_size=64,
        hidden_size=64,
        num_heads=4,
        num_kv_heads=2,
        num_encoder_layers=3,
        num_decoder_layers=2,
        intermediate_size=128,
        block_size=64,
        sequence_length=64,
        num_loops=2,
        num_eval_loops=2,
        detach_loop_memory=False,
        loop_loss_weights=[1.0, 1.0],
        loop_kv_layers=[0, 2] if sparse else None,
        mola_layers=[0, 2] if sparse else None,
        depth_sources="full",
        mola_backend="eager",
        qk_norm=True,
        norm_placement="pre",
    )
    torch.manual_seed(seed)
    model = UMoLT(cfg).double().eval()
    return model


@torch.no_grad()
def stabilization_staircase(model, ids, max_loops):
    """err[N, t] = max_vocab |logits_unrolled(N)[t] - logits_recurrent[t]|."""
    recurrent, _ = model.forward_recurrent(ids)
    errors = torch.full((max_loops + 1, ids.shape[1]), float("nan"), dtype=torch.float64)
    for n in range(1, max_loops + 1):
        out = model.forward_unrolled(ids, num_loops=n, last_token_only=False)
        errors[n] = (out.logits[0] - recurrent[0]).abs().amax(dim=-1)
    return errors, recurrent


@torch.no_grad()
def first_match_loop(errors, tol):
    """Smallest N at which each position first matches the recurrent output."""
    first = []
    for t in range(errors.shape[1]):
        hits = (errors[1:, t] < tol).nonzero(as_tuple=False)
        first.append(int(hits[0].item()) + 1 if hits.numel() else -1)
    return first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=12)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--out", type=str, default="molt_recurrence.json")
    args = ap.parse_args()

    results = {}
    ids = torch.randint(0, 64, (1, args.length), dtype=torch.long)
    for name, sparse in (("all_layer", False), ("sparse_0_2", True)):
        model = build_model(sparse=sparse)
        errors, recurrent = stabilization_staircase(model, ids, args.length + 2)
        first = first_match_loop(errors, args.tol)
        last_unrolled = model.forward_unrolled(
            ids, num_loops=args.length + 1, last_token_only=False
        ).logits
        final_err = (last_unrolled[0] - recurrent[0]).abs().max().item()

        # Proposition 2: decoder omission at the final loop.
        full = model.forward_unrolled(
            ids, num_loops=args.length + 1, last_token_only=False
        ).logits[:, -1]
        omitted = model.forward_unrolled(
            ids, num_loops=args.length + 1, last_token_only=True
        ).logits[:, -1]
        decoder_gap = (full - omitted).abs().max().item()

        results[name] = {
            "first_match_loop": first,
            "expected_t_plus_2": [t + 2 for t in range(args.length)],
            "max_error_at_T_plus_1": final_err,
            "decoder_omission_gap": decoder_gap,
            "error_matrix": errors.tolist(),
        }

    # Greedy generation: unrolled with a deep horizon vs cached recurrence.
    model = build_model(sparse=False)
    prompt = torch.randint(0, 64, (1, 8), dtype=torch.long)
    model.config.num_eval_loops = 16
    gen_unrolled = model.generate(prompt.clone(), max_new_tokens=8, temperature=0)
    gen_recurrent = model.generate(
        prompt.clone(), max_new_tokens=8, temperature=0, schedule="recurrent"
    )
    results["greedy_generation"] = {
        "match": bool(torch.equal(gen_unrolled, gen_recurrent)),
        "unrolled": gen_unrolled.tolist(),
        "recurrent": gen_recurrent.tolist(),
    }

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
