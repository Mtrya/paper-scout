"""Q3 on Colab T4: Recurloop-1.3B entity tracking (Boxes) and CRUXEval-O Direct,
Standard vs Full-prefix(2) decoding — does the Table-3 advantage survive without
train-aligned (2-pass) decoding?  Official data + official scorers where possible.

- Boxes: sebschu/entity-tracking-lms, few_shot_boxes_nso_exp2_max3/test-subsample-states-t5.jsonl,
  2-shot prompt_incontext.txt, max 110 new tokens, stop at newline; stratified seeded
  subsample; comparison logic mirrors src/evaluation/compute_metrics.py (modifier
  attachment + exact match), re-implemented without the TSV pipeline.
- CRUXEval-O Direct: facebookresearch/cruxeval data/cruxeval.jsonl, official
  make_direct_output_prompt_phind prompt, max 64 new tokens, stop at newline/# done,
  official evaluate_score execution checker.
"""
import json
import os
import random
import re
import re
import subprocess
import sys
import time

WORK = "/content/work"
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)


def sh(cmd):
    subprocess.run(cmd, shell=True, check=True)


def log(*a):
    print(*a, flush=True)


import torch  # noqa: E402

log("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
log("== setup ==")
sh("pip install -q 'transformers>=4.50,<5' 'huggingface-hub<1' tokenizers safetensors numpy datasets pandas > /dev/null 2>&1")
sh("test -d Recurloop || git clone --depth 1 https://github.com/zgcagi/Recurloop.git")
sh("test -d cruxeval || git clone --depth 1 https://github.com/facebookresearch/cruxeval.git")
sh("test -d entity-tracking-lms || git clone --depth 1 https://github.com/sebschu/entity-tracking-lms.git")
sys.path.insert(0, WORK + "/Recurloop")
sys.path.insert(0, WORK + "/cruxeval/evaluation")
import torch.nn.functional as F  # noqa: E402
from recurloop.runtime import load_model, complete  # noqa: E402
from recurloop.reference import ParallelKV, attention as ref_attention  # noqa: E402


class CachedKV:
    """Paper Algorithm 1 'Cached' mode on the reference (SDPA) backend (see colab_q2.py)."""

    def __init__(self, model, prefill_passes=1, depth=8, feedback=True):
        self.model, self.depth = model, depth
        self.k = prefill_passes
        self.fb = feedback
        self.context = model.config.max_position_embeddings
        self.cache = []

    def attend(self, q, kv, v):
        index = self.slot
        self.slot += 1
        if self.prefilling:
            if not self.caching:
                return ref_attention(q, kv, v)
            if index == len(self.cache):
                shape = (1, self.capacity, *kv.shape[2:])
                self.cache.append((kv.new_empty(shape), v.new_empty(shape)))
            keys, values = self.cache[index]
            keys[0, :kv.size(1)].copy_(kv[0])
            values[0, :v.size(1)].copy_(v[0])
            return ref_attention(q, kv, v)
        keys, values = self.cache[index]
        p = self.position
        keys[:, p:p + 1].copy_(kv)
        values[:, p:p + 1].copy_(v)
        return F.scaled_dot_product_attention(q.transpose(1, 2), keys[:, :p + 1].transpose(1, 2),
                                              values[:, :p + 1].transpose(1, 2), is_causal=False).transpose(1, 2)

    def run(self, z, init, freq):
        self.slot = 0
        return self.model.trunk(z, init, freq, self.depth, self.attend)

    @torch.inference_mode()
    def prefill(self, ids, max_new, update_base=0):
        if len(ids) + max_new > self.context:
            raise ValueError("prompt+output exceed context")
        self.capacity = min(self.context, 1 << (len(ids) + max_new - 1).bit_length())
        m = self.model
        dev = m.get_input_embeddings().weight.device
        tokens = torch.tensor([ids], device=dev)
        self.position = len(ids)
        self.cache = []
        self.prefilling, self.caching = True, False
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            template = torch.empty(1, self.context, m.config.hidden_size, dtype=torch.float32, device=dev)
            e = m.get_input_embeddings()(tokens)
            boundary = torch.nn.functional.pad(tokens[:, :-1].eq(1), (1, 0), value=True)
            second = e
            h = None
            for k in range(self.k):
                bank = m.initial(template, update_base, k)
                last = (k == self.k - 1)
                self.caching = last
                h = self.run(torch.stack((e, second), -2), bank[:, :len(ids)], m.base.freqs_cis[:, :len(ids)])
                if not last:
                    second = m.inject_feedback(e, torch.nn.functional.pad(h[:, :-1], (0, 0, 1, 0)), boundary)
            self.h_prev = h[:, -1:]
            self.prev_token = tokens[:, -1:]
            seed_pi = 1 if self.fb else 0
            self.noise = m.initial(template, update_base + 1, seed_pi)
        return (self.h_prev[0] @ m.base.lm_head.weight.T).float()

    @torch.inference_mode()
    def step(self, token):
        p = self.position
        if p >= self.capacity:
            raise ValueError("decode exceeds reserved KV capacity")
        self.prefilling, self.caching = False, True
        m = self.model
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            e = m.get_input_embeddings()(token.reshape(1, 1))
            boundary = self.prev_token.eq(1)
            second = m.inject_feedback(e, self.h_prev, boundary) if self.fb else e
            init = self.noise[:, p:p + 1]
            h = self.run(torch.stack((e, second), -2), init, m.base.freqs_cis[:, p:p + 1])
            self.h_prev = h[:, -1:]
            self.prev_token = token.reshape(1, 1)
            self.position += 1
            return (h[:, -1] @ m.base.lm_head.weight.T).float()


def make_engine(model, name):
    if name == "Standard":
        return CachedKV(model, prefill_passes=1, feedback=False)
    if name == "StdFB":
        return CachedKV(model, prefill_passes=1, feedback=True)
    if name == "Cached (2)":
        return CachedKV(model, prefill_passes=2, feedback=True)
    if name == "FP(2)":
        return ParallelKV(model, passes=2)
    raise ValueError(name)

log("torch", torch.__version__, "| gpu:", torch.cuda.get_device_name(0))

# ---------------------------------------------------------------- Boxes data
log("== boxes data ==")
BOXDIR = WORK + "/entity-tracking-lms/data"
sh("unzip -o -P iamnotaLM %s/boxes-dataset-v1.zip -d %s/extracted 'boxes-dataset-v1/few_shot_boxes_nso_exp2_max3/*' > /dev/null"
   % (BOXDIR, BOXDIR))
FEW = BOXDIR + "/extracted/boxes-dataset-v1/few_shot_boxes_nso_exp2_max3"
template = open(FEW + "/prompt_incontext.txt", encoding="utf-8").read()
template_prefix = template.rsplit("Statement:", 1)[0] + "Statement:"
rows = []
with open(FEW + "/test-subsample-states-t5.jsonl", encoding="utf-8") as f:
    for line in f:
        rows.append(json.loads(line))
log("boxes rows:", len(rows), "| fields:", sorted(rows[0].keys()))

MODIFIERS = ["big", "small", "blue", "green", "red", "yellow"]


def norm_box_text(t):
    t = t.replace("Container", "Box").strip().strip(".").strip()
    for m in MODIFIERS:
        t = t.replace(m + " ", m + "_")
    return " ".join(t.split())


def box_query_context(sentence):
    """Row sentence minus the final 'Box X contains ...' clause."""
    i = sentence.rfind("Box ")
    return sentence[:i].strip()


def box_gold(sentence):
    clause = sentence[sentence.rfind("Box "):]
    return clause.split("contains", 1)[1].strip().rstrip(".").strip()


random.seed(0)
SUB_N = 500
if len(rows) > SUB_N:
    by_ops = {}
    for r in rows:
        by_ops.setdefault(r["numops"], []).append(r)
    take = []
    per = {k: max(1, round(SUB_N * len(v) / len(rows))) for k, v in by_ops.items()}
    for k, v in sorted(by_ops.items()):
        random.shuffle(v)
        take.extend(v[:per[k]])
    rows_sub = take
else:
    rows_sub = rows
log("boxes subsample:", len(rows_sub), "| by numops:",
    {k: sum(1 for r in rows_sub if r["numops"] == k) for k in sorted({r["numops"] for r in rows_sub})})


def run_boxes(model, tok, arm, max_new=110):
    eng = make_engine(model, arm)
    logs = []
    for i, r in enumerate(rows_sub):
        prompt = template_prefix + " " + box_query_context(r["sentence"]) + " "
        ids = [0] + tok.encode(prompt, add_special_tokens=False).ids
        if len(ids) + max_new > 2048:
            logs.append(dict(i=i, numops=r["numops"], correct=False, gen_tokens=0, over=True))
            continue
        res = complete(eng, tok, ids, max_new, 0, stops=("\n",))
        pred_raw = res["completion"]
        first_seg = re.split(r",\s*Box\s+\d+\s+contains", pred_raw.split("\n")[0])[0]
        pred = norm_box_text(re.sub(r"^Box\s+\d+\s+contains\s+", "", first_seg))
        gold = norm_box_text(box_gold(r["sentence"]))
        logs.append(dict(i=i, numops=r["numops"], correct=(pred == gold),
                         gen_tokens=res["completion_tokens"]))
        if (i + 1) % 100 == 0:
            acc = sum(l["correct"] for l in logs) / len(logs)
            log("boxes %s %d/%d acc=%.3f" % (arm, i + 1, len(rows_sub), acc))
    del eng
    torch.cuda.empty_cache()
    return logs


# ------------------------------------------------------------- CRUXEval data
log("== cruxeval data ==")
crows = []
with open(WORK + "/cruxeval/data/cruxeval.jsonl", encoding="utf-8") as f:
    for line in f:
        crows.append(json.loads(line))
log("cruxeval rows:", len(crows))
random.seed(0)
crux_sub = random.sample(crows, 400)

sys.path.insert(0, WORK + "/cruxeval/evaluation")
sys.path.insert(0, WORK + "/cruxeval")
from utils_general import evaluate_score  # noqa: E402
from prompts import make_direct_output_prompt_phind  # noqa: E402  (cruxeval/prompts.py)


def run_crux(model, tok, arm, max_new=64):
    eng = make_engine(model, arm)
    logs = []
    for i, r in enumerate(crux_sub):
        prompt = make_direct_output_prompt_phind((r["code"], r["input"]))
        ids = [0] + tok.encode(prompt, add_special_tokens=False).ids
        if len(ids) + max_new > 2048:
            logs.append(dict(i=i, correct=False, gen_tokens=0, over=True))
            continue
        res = complete(eng, tok, ids, max_new, 0, stops=("\n", "# done"))
        g = res["completion"]
        try:
            verdict = evaluate_score(([g], (r["code"], r["input"], r["output"]), "output"))[0]
        except Exception:
            verdict = False
        logs.append(dict(i=i, correct=bool(verdict), gen_tokens=res["completion_tokens"]))
        if (i + 1) % 50 == 0:
            acc = sum(l["correct"] for l in logs) / len(logs)
            log("crux %s %d/%d acc=%.3f" % (arm, i + 1, len(crux_sub), acc))
    del eng
    torch.cuda.empty_cache()
    return logs


def summarize_boxes(logs):
    tot = len(logs)
    acc = sum(l["correct"] for l in logs) / tot
    by = {}
    for l in logs:
        k = l["numops"]
        by.setdefault(k, []).append(l["correct"])
    per_ops = {k: round(sum(v) / len(v) * 100, 2) for k, v in sorted(by.items())}
    ge1 = [l["correct"] for l in logs if l["numops"] >= 1]
    return dict(n=tot, acc=round(acc * 100, 2), per_numops=per_ops,
                acc_ge1=round(sum(ge1) / len(ge1) * 100, 2) if ge1 else None,
                mean_gen_tokens=round(sum(l["gen_tokens"] for l in logs) / tot, 1))


def summarize_crux(logs):
    tot = len(logs)
    return dict(n=tot, acc=round(sum(l["correct"] for l in logs) / tot * 100, 2),
                mean_gen_tokens=round(sum(l["gen_tokens"] for l in logs) / tot, 1))


def main():
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    log("== 1.3B load ==")
    model, tok, _ = load_model("zgcagi/Recurloop-1.3B")
    for arm in ["Standard", "FP(2)"]:
        log("== boxes %s ==" % arm)
        out.setdefault("boxes", {})[arm] = summarize_boxes(run_boxes(model, tok, arm))
        log("boxes summary", arm, out["boxes"][arm])
        log("== crux %s ==" % arm)
        out.setdefault("crux", {})[arm] = summarize_crux(run_crux(model, tok, arm))
        log("crux summary", arm, out["crux"][arm])
        with open("/content/work/q3_partial.json", "w") as f:
            json.dump(out, f, indent=1)
    del model
    torch.cuda.empty_cache()
    log("== Q3 RESULTS ==")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
