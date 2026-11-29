"""Q1: which U-MoLT design walls actually carry the single-pass theorem?

On the released minimal U-MoLT (hustvl/MoLT @ 1313b83, bla_gpt.u_molt), float64
random weights, T=12, this script compares the official model against three
counterfactual variants:

  baseline          official U-MoLT (embedding restart, strict-prefix memory
                    mask j<t, depth bank of current-loop local KVs)
  residual_feedback variant (a): each unrolled loop starts from the previous
                    loop's residual stream instead of the embeddings
  inclusive_mask    variant (b): unrolled feedback layers read the previous
                    loop's memory at j<=t instead of j<t; the recurrent/cache
                    side is untouched (its cache naturally holds only j<t)
  no_depth_bank     variant (c): mola_layers=[] -- no layer reads the depth
                    bank; strict prefix mask and embedding restart stay

For each variant: per-position sustained-match loop (smallest N from which the
deep unroll stays equal to forward_recurrent), max error at N=T+1, the full
error matrix err[N, t], greedy-generation agreement between the schedules,
and the position-0 attention-output norm at loop 1 (what the depth bank buys
at the first position).

The official file is not modified; variants are subclasses that swap in an
encoder with a one-line semantic change (weights are copied over).

Usage: python3 ablate_constraints.py --length 12 --tol 1e-8 --out ablate_constraints.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

BLA_GPT = Path(__file__).resolve().parents[4] / "code" / "MoLT" / "language_tasks" / "BlaGPT"
sys.path.insert(0, str(BLA_GPT))

from bla_gpt.u_molt import (  # noqa: E402
    UMoLT,
    UMoLTConfig,
    UMoLTOutput,
    MoLTEncoder,
    _append_kv,
)


class ResidualFeedbackEncoder(MoLTEncoder):
    """Variant (a): loop r starts from loop r-1's residual stream, not embeddings."""

    def forward(self, embeddings, positions, memory=None, cache=None, *, aligned=False,
                x_init=None):
        x = self.embedding_norm(embeddings) if x_init is None else x_init
        bank = []
        for i, block in enumerate(self.layers):
            attn = block.attn
            attn_input = block.attention_input(x)
            q, own = attn.query(attn_input, positions), attn.project_kv(attn_input, positions)
            if cache is not None:
                if attn.feedback:
                    sequence = cache[i] if cache[i] is not None else tuple(a[:, :0] for a in own)
                else:
                    sequence = cache[i] = _append_kv(cache[i], own)
            elif attn.feedback and memory is not None:
                sequence = attn.project_memory(memory, positions)
            else:
                sequence = own
            depth = []
            if i in self.config.reader_ids:
                if self.config.depth_sources == "first":
                    depth = [bank[0] if bank else own]
                else:
                    depth = bank + [own] if attn.feedback else list(bank)
            x = block.finish(x, attn.output(q, sequence, positions,
                                            strict=attn.feedback, depth=depth,
                                            aligned=aligned and cache is None))
            bank.append(own)
        return x, self.boundary_norm(x)


class ResidualFeedbackUMoLT(UMoLT):
    """Variant (a) model: swap encoder; unrolled loops feed the residual back."""

    def __init__(self, config):
        super().__init__(config)
        encoder = ResidualFeedbackEncoder(config)
        encoder.load_state_dict(self.encoder.state_dict())
        self.encoder = encoder

    def forward_unrolled(self, input_ids, targets=None, num_loops=None, last_token_only=False):
        if targets is not None:
            raise ValueError("probe variant supports targets=None only")
        self._check_input(input_ids)
        cfg = self.config
        loops = num_loops if num_loops is not None else (
            cfg.num_loops if self.training else cfg.num_eval_loops)
        embeddings = self.embed_tokens(input_ids)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        memory, residual, logits = None, None, None
        for r in range(loops):
            residual, source = self.encoder(embeddings, positions, memory=memory,
                                            aligned=True, x_init=residual)
            if r == loops - 1:
                hidden = self.decoder(residual, source, positions,
                                      last_token_only=last_token_only)
                logits = self.lm_head(self.output_norm(hidden)).float()
            memory = source.detach() if cfg.detach_loop_memory else source
        return UMoLTOutput(logits, None, [])


class InclusiveMaskEncoder(MoLTEncoder):
    """Variant (b): unrolled feedback layers read memory at j<=t (strict=False).

    The cache path (recurrent schedule) is untouched: it can only hold j<t.
    """

    def forward(self, embeddings, positions, memory=None, cache=None, *, aligned=False):
        x, bank = self.embedding_norm(embeddings), []
        for i, block in enumerate(self.layers):
            attn = block.attn
            attn_input = block.attention_input(x)
            q, own = attn.query(attn_input, positions), attn.project_kv(attn_input, positions)
            from_memory = False
            if cache is not None:
                if attn.feedback:
                    sequence = cache[i] if cache[i] is not None else tuple(a[:, :0] for a in own)
                else:
                    sequence = cache[i] = _append_kv(cache[i], own)
            elif attn.feedback and memory is not None:
                sequence = attn.project_memory(memory, positions)
                from_memory = True
            else:
                sequence = own
            depth = []
            if i in self.config.reader_ids:
                if self.config.depth_sources == "first":
                    depth = [bank[0] if bank else own]
                else:
                    depth = bank + [own] if attn.feedback else list(bank)
            # The one changed line: memory reads on the unrolled side allow j<=t.
            # Loop 1 reads no memory (sequence=own) and the cache path only ever
            # holds j<t, so both keep the official strict behavior.
            strict = attn.feedback and not from_memory
            x = block.finish(x, attn.output(q, sequence, positions,
                                            strict=strict, depth=depth,
                                            aligned=aligned and cache is None))
            bank.append(own)
        return x, self.boundary_norm(x)


class InclusiveMaskUMoLT(UMoLT):
    """Variant (b) model: swap encoder only; schedules stay official."""

    def __init__(self, config):
        super().__init__(config)
        encoder = InclusiveMaskEncoder(config)
        encoder.load_state_dict(self.encoder.state_dict())
        self.encoder = encoder


VARIANTS = ("baseline", "residual_feedback", "inclusive_mask", "no_depth_bank")


def build(variant, seed=0):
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
        loop_kv_layers=None,
        mola_layers=[] if variant == "no_depth_bank" else None,
        depth_sources="full",
        mola_backend="eager",
        qk_norm=True,
        norm_placement="pre",
    )
    torch.manual_seed(seed)
    cls = {"residual_feedback": ResidualFeedbackUMoLT,
           "inclusive_mask": InclusiveMaskUMoLT}.get(variant, UMoLT)
    return cls(cfg).double().eval()


@torch.no_grad()
def unrolled_logits(model, ids, n):
    out = model.forward_unrolled(ids, num_loops=n, last_token_only=False)
    return out.logits if isinstance(out, UMoLTOutput) else out


@torch.no_grad()
def staircase(model, ids, max_loops):
    recurrent, _ = model.forward_recurrent(ids)
    errors = torch.full((max_loops + 1, ids.shape[1]), float("nan"), dtype=torch.float64)
    for n in range(1, max_loops + 1):
        logits = unrolled_logits(model, ids, n)
        errors[n] = (logits[0] - recurrent[0]).abs().amax(dim=-1)
    return errors, recurrent


@torch.no_grad()
def match_loops(errors, tol):
    """first: smallest N with err<tol; sustained: smallest N with err<tol for all m>=N."""
    first, sustained = [], []
    for t in range(errors.shape[1]):
        hits = (errors[1:, t] < tol).nonzero(as_tuple=False)
        first.append(int(hits[0].item()) + 1 if hits.numel() else -1)
        sus = -1
        for n in range(1, errors.shape[0]):
            if bool((errors[n:, t] < tol).all()):
                sus = n
                break
        sustained.append(sus)
    return first, sustained


@torch.no_grad()
def greedy_check(model, seed=0):
    prompt = torch.randint(0, 64, (1, 8), dtype=torch.long, generator=None)
    model.config.num_eval_loops = 16
    try:
        gen_unrolled = model.generate(prompt.clone(), max_new_tokens=8, temperature=0)
        gen_recurrent = model.generate(prompt.clone(), max_new_tokens=8,
                                       temperature=0, schedule="recurrent")
    finally:
        model.config.num_eval_loops = 2
    new_u, new_r = gen_unrolled[:, 8:], gen_recurrent[:, 8:]
    agree = (new_u == new_r).float().mean().item()
    return {"exact_match": bool(torch.equal(gen_unrolled, gen_recurrent)),
            "token_agree_rate": agree,
            "unrolled": gen_unrolled.tolist(),
            "recurrent": gen_recurrent.tolist()}


@torch.no_grad()
def pos0_attention_norm(model, ids):
    """L2 norm of the first feedback layer's attention output at position 0, loop 1."""
    captured = {}

    def hook(_module, inputs):
        captured["norms"] = inputs[0][0].norm(dim=-1)

    handle = model.encoder.layers[0].attn.o_proj.register_forward_pre_hook(hook)
    try:
        unrolled_logits(model, ids, 1)
    finally:
        handle.remove()
    norms = captured["norms"]
    return {"position0": norms[0].item(), "mean_all_positions": norms.mean().item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, default=12)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="ablate_constraints.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    ids = torch.randint(0, 64, (1, args.length), dtype=torch.long)
    results = {"meta": {
        "commit": "1313b83",
        "dtype": "float64",
        "sequence_length": args.length,
        "match_tol": args.tol,
        "seed": args.seed,
        "max_loops": args.length + 2,
        "input_ids": ids.tolist(),
    }, "variants": {}}

    baseline_logits = None
    for variant in VARIANTS:
        model = build(variant, seed=args.seed)
        errors, _ = staircase(model, ids, args.length + 2)
        first, sustained = match_loops(errors, args.tol)
        deep = unrolled_logits(model, ids, args.length + 1)
        entry = {
            "first_match_loop": first,
            "sustained_match_loop": sustained,
            "expected_t_plus_1": [t + 1 for t in range(args.length)],
            "max_error_at_T_plus_1": float(errors[args.length + 1].max()),
            "converged_at_T_plus_1": bool(errors[args.length + 1].max() < args.tol),
            "error_matrix": errors.tolist(),
            "greedy": greedy_check(model),
            "pos0_attention_norm_loop1": pos0_attention_norm(model, ids),
        }
        final_logits = deep
        if variant == "baseline":
            baseline_logits = final_logits
            entry["logit_divergence_from_baseline"] = 0.0
        else:
            entry["logit_divergence_from_baseline"] = float(
                (final_logits - baseline_logits).abs().max())
        results["variants"][variant] = entry
        print(f"[{variant}] sustained={sustained} "
              f"max_err@N=T+1={entry['max_error_at_T_plus_1']:.3e} "
              f"greedy_match={entry['greedy']['exact_match']} "
              f"pos0_norm={entry['pos0_attention_norm_loop1']['position0']:.3e}", flush=True)

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
