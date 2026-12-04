"""Q1(b) inference-time feedback counterfactual on Recurloop-113M (CPU).

Question: does the TRAINED model actually consume the carried state h_{t-1}
through inject_feedback at runtime, or is the horizontal feedback path merely a
training-time scaffold?  The paper only ablates the feedback DURING training
(Table D.1: Val CE 2.080 @ alpha=0.3 vs 2.103 @ alpha=0); here we freeze the
released checkpoint and disable/alter the feedback path at INFERENCE time.

Arms (all teacher-forced, greedy-free, identical batches, paired):
  default    passes=2, released inject_feedback (alpha=0.3, gated)
  alpha0     passes=2, inject_feedback disabled  -> both streams [e, e]
  alpha01    passes=2, alpha=0.1
  constgate  passes=2, gate replaced by constant 0.5 (keeps U/RMSNorm/scale/alpha)
  scramble   passes=2, h_{t-1} permuted across the batch (wrong carried content)
  pass1      passes=1 (single pass, no feedback possible; unsupervised-pass readout)

Metrics: next-token CE on wikitext-2-raw test (per-batch series kept for paired
bootstrap), plus a SciQ answer-NLL-per-byte (QA BPB proxy), plus runtime
feedback-magnitude stats (mean gate, ||0.3*f*scale|| / ||e|| on non-boundary
positions).
"""
import argparse
import json
import math
import sys
import time
import types

import torch
import torch.nn.functional as F

REPO = "code/recurloop/Recurloop"
sys.path.insert(0, REPO)
from recurloop.runtime import load_model  # noqa: E402

SEQ = 1024
BSZ = 4


def make_inject(kind, stats):
    """Return an inject_feedback replacement for the given arm."""

    def measure(self, e, previous, boundary, gate, f, alpha):
        pert = alpha * (f * ((e.float().square().mean(-1, keepdim=True) + self.config.norm_eps).sqrt().to(f.dtype)))
        if stats["on"]:
            ratio = (pert.norm(dim=-1) / e.float().norm(dim=-1).to(pert.dtype))[~boundary]
            stats["ratio"].append(ratio.mean().item())
            stats["gate"].append(gate.mean().item())
        return e + pert

    def orig(self, e, previous, boundary):
        eps = self.config.norm_eps
        gate = self.G(F.rms_norm(e, (e.size(-1),), eps=eps)).sigmoid()
        f = F.rms_norm(self.U(previous) * gate, (e.size(-1),), eps=eps)
        return measure(self, e, previous, boundary, gate, f, 0.3)

    def alpha0(self, e, previous, boundary):
        if stats["on"]:
            stats["ratio"].append(0.0)
            stats["gate"].append(0.0)
        return e

    def alpha01(self, e, previous, boundary):
        eps = self.config.norm_eps
        gate = self.G(F.rms_norm(e, (e.size(-1),), eps=eps)).sigmoid()
        f = F.rms_norm(self.U(previous) * gate, (e.size(-1),), eps=eps)
        return measure(self, e, previous, boundary, gate, f, 0.1)

    def constgate(self, e, previous, boundary):
        eps = self.config.norm_eps
        gate = torch.full((e.size(0), e.size(1), e.size(2)), 0.5)
        f = F.rms_norm(self.U(previous) * gate, (e.size(-1),), eps=eps)
        return measure(self, e, previous, boundary, gate, f, 0.3)

    def scramble(self, e, previous, boundary):
        eps = self.config.norm_eps
        previous = previous.roll(shifts=1, dims=0)  # wrong carried content
        gate = self.G(F.rms_norm(e, (e.size(-1),), eps=eps)).sigmoid()
        f = F.rms_norm(self.U(previous) * gate, (e.size(-1),), eps=eps)
        return measure(self, e, previous, boundary, gate, f, 0.3)

    return {"default": orig, "alpha0": alpha0, "alpha01": alpha01,
            "constgate": constgate, "scramble": scramble, "pass1": orig}[kind]


def set_arm(model, kind, stats):
    fn = make_inject(kind, stats)
    model.inject_feedback = types.MethodType(fn, model)


@torch.inference_mode()
def ce_batches(model, batches, passes):
    """Mean next-token CE per batch on wikitext chunks."""
    out = []
    for chunk in batches:
        ids = torch.tensor([[0] + c[:SEQ - 1] for c in chunk], dtype=torch.long)
        logits = model(ids, passes=passes).logits
        tgt = ids[:, 1:]
        ce = F.cross_entropy(logits[:, :-1].flatten(0, 1), tgt.flatten(), reduction="sum") / tgt.numel()
        out.append(ce.item())
    return out


@torch.inference_mode()
def sciq_bpb(model, rows, passes):
    """Answer NLL per byte on SciQ test (QA BPB proxy; pooled sum-NLL / sum-bytes)."""
    tot_nll, tot_bytes, n = 0.0, 0, 0
    for i in range(0, len(rows), 24):
        chunk = rows[i:i + 24]
        seqs, spans = [], []
        for r in chunk:
            p = [0] + tok.encode("Question: %s\nAnswer:" % r["question"], add_special_tokens=False).ids
            a = tok.encode(" " + r["correct_answer"], add_special_tokens=False).ids
            seqs.append(p + a)
            spans.append((len(p), len(p) + len(a)))
            tot_bytes += len((" " + r["correct_answer"]).encode("utf-8"))
        L = max(len(s) for s in seqs)
        ids = torch.tensor([s + [2] * (L - len(s)) for s in seqs], dtype=torch.long)
        logits = model(ids, passes=passes).logits.float()
        logp = F.log_softmax(logits, dim=-1)
        for j, (s, (a0, a1)) in enumerate(zip(seqs, spans)):
            tgt = torch.tensor(s[a0:a1])
            nll = -logp[j, torch.arange(a0 - 1, a1 - 1), tgt].sum().item()
            tot_nll += nll
        n += len(chunk)
    return tot_nll / (tot_bytes * math.log(2)), n, tot_bytes


ap = argparse.ArgumentParser()
ap.add_argument("--max-batches", type=int, default=10, help="wikitext batches per arm (4x1024 tokens each)")
ap.add_argument("--sciq-rows", type=int, default=150)
ap.add_argument("--sciq-arms", default="default,alpha0,pass1,alpha01")
ap.add_argument("--arms", default="default,alpha0,pass1,constgate,scramble,alpha01")
ap.add_argument("--out", required=True)
args = ap.parse_args()

torch.set_num_threads(16)
model, tok, meta = load_model("code/recurloop/Recurloop-113M", device="cpu")
model.eval()
print("model loaded; sha ok:", meta["model_sha256"][:12], flush=True)

from datasets import load_dataset  # noqa: E402
ds = load_dataset("wikitext", "wikitext-2-raw-v1")
raw = "\n\n".join(t for t in (ds["test"]["text"] + ds["validation"]["text"]) if t.strip())
ids = tok.encode(raw, add_special_tokens=False).ids
chunks = [ids[i:i + SEQ] for i in range(0, len(ids) - SEQ + 1, SEQ)]
batches = [chunks[i:i + BSZ] for i in range(0, len(chunks) - BSZ + 1, BSZ)]
if args.max_batches:
    batches = batches[:args.max_batches]
print("text tokens: %d -> %d batches of %dx%d" % (len(ids), len(batches), BSZ, SEQ), flush=True)

sciq = list(load_dataset("sciq", split="test"))[:args.sciq_rows]
sciq_arms = args.sciq_arms.split(",")
print("sciq rows:", len(sciq), "arms:", sciq_arms, flush=True)

ARMS = [("default", 2), ("alpha0", 2), ("pass1", 1), ("constgate", 2), ("scramble", 2), ("alpha01", 2)]
ARMS = [a for a in ARMS if a[0] in args.arms.split(",")]
results = {}
for kind, passes in ARMS:
    stats = {"ratio": [], "gate": [], "on": True}
    set_arm(model, kind, stats)
    t0 = time.time()
    per_batch = ce_batches(model, batches, passes)
    dt = time.time() - t0
    stats["on"] = False  # gate/ratio stats are wikitext-CE-batch scoped only
    bpb = sciq_bpb(model, sciq, passes)[0] if kind in sciq_arms else None
    ntok = len(batches) * BSZ * (SEQ - 1)
    results[kind] = dict(passes=passes, mean_ce=sum(per_batch) / len(per_batch),
                         per_batch_ce=per_batch, n_tokens=ntok,
                         gate_mean=sum(stats["gate"]) / len(stats["gate"]) if stats["gate"] else None,
                         ratio_mean=sum(stats["ratio"]) / len(stats["ratio"]) if stats["ratio"] else None,
                         sciq_bpb=bpb, time_s=round(dt, 1))
    print("%-9s passes=%d  CE=%.4f  QA-BPB~%s  gate=%s  ratio=%s  %.0fs"
          % (kind, passes, results[kind]["mean_ce"],
             ("%.4f" % bpb) if bpb is not None else "-",
             ("%.3f" % results[kind]["gate_mean"]) if results[kind]["gate_mean"] is not None else "-",
             ("%.3f" % results[kind]["ratio_mean"]) if results[kind]["ratio_mean"] is not None else "-",
             dt), flush=True)
    with open(args.out, "w") as f:
        json.dump(dict(model="Recurloop-113M", model_sha256=meta["model_sha256"],
                       text="wikitext-2-raw test+validation", seq=SEQ, bsz=BSZ,
                       torch_threads=16, device="cpu", results=results), f, indent=2)
print("saved", args.out, flush=True)
