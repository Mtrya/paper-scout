"""Q3 time-boxed: Recurloop-1.3B Boxes + CRUXEval-O Direct, Standard vs FP(2).

Same protocol as colab_q3.py but every arm has a wall-clock budget; coverage is
recorded per arm and paired comparisons use the common covered prefix.
"""
import json
import os
import random
import re
import subprocess
import sys
import time

WORK = "/content/work"
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)
T0 = time.monotonic()


def sh(cmd):
    subprocess.run(cmd, shell=True, check=True)


def log(*a, **k):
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
sys.path.insert(0, WORK + "/cruxeval")
import torch.nn.functional as F  # noqa: E402
from recurloop.runtime import load_model, complete  # noqa: E402
from recurloop.reference import ParallelKV, attention as ref_attention  # noqa: E402


class CachedKV:
    """Paper Algorithm 1 'Cached' mode on the reference (SDPA) backend."""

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
    if name == "FP(2)":
        return ParallelKV(model, passes=2)
    raise ValueError(name)


# ---------------------------------------------------------------- data
log("== boxes data ==")
BOXDIR = WORK + "/entity-tracking-lms/data"
sh("unzip -o -P iamnotaLM %s/boxes-dataset-v1.zip -d %s/extracted 'boxes-dataset-v1/few_shot_boxes_nso_exp2_max3/*' > /dev/null"
   % (BOXDIR, BOXDIR))
FEW = BOXDIR + "/extracted/boxes-dataset-v1/few_shot_boxes_nso_exp2_max3"
template = open(FEW + "/prompt_incontext.txt", encoding="utf-8").read()
template_head = template.rsplit("Description: {desc}", 1)[0]
rows = []
with open(FEW + "/test-subsample-states-t5.jsonl", encoding="utf-8") as f:
    for line in f:
        rows.append(json.loads(line))
log("boxes rows:", len(rows))

MODIFIERS = ["big", "small", "blue", "green", "red", "yellow"]


def norm_box_text(t):
    t = t.replace("Container", "Box").strip().strip(".").strip()
    for m in MODIFIERS:
        t = t.replace(m + " ", m + "_")
    return " ".join(t.split())


def box_query_context(sentence):
    i = sentence.rfind("Box ")
    return sentence[:i].strip()


def box_gold(sentence):
    clause = sentence[sentence.rfind("Box "):]
    return clause.split("contains", 1)[1].strip().rstrip(".").strip()


random.seed(0)
SUB_N = 501
by_ops = {}
for r in rows:
    by_ops.setdefault(r["numops"], []).append(r)
per = {k: max(1, round(SUB_N * len(v) / len(rows))) for k, v in by_ops.items()}
rows_sub = []
for k in sorted(by_ops):
    v = by_ops[k][:]
    random.shuffle(v)
    rows_sub.extend(v[:per[k]])
log("boxes subsample:", len(rows_sub), "| by numops:",
    {k: sum(1 for r in rows_sub if r["numops"] == k) for k in sorted({r["numops"] for r in rows_sub})})

crows = []
with open(WORK + "/cruxeval/data/cruxeval.jsonl", encoding="utf-8") as f:
    for line in f:
        crows.append(json.loads(line))
random.seed(0)
crux_sub = random.sample(crows, 200)
log("cruxeval subsample:", len(crux_sub))

from utils_general import evaluate_score  # noqa: E402
from prompts import make_direct_output_prompt_phind  # noqa: E402


def run_boxes(model, tok, arm, deadline):
    eng = make_engine(model, arm)
    logs = []
    for i, r in enumerate(rows_sub):
        if time.monotonic() > deadline:
            log("boxes %s: time budget hit at %d/%d" % (arm, i, len(rows_sub)), flush=True)
            break
        row_ctx = box_query_context(r["sentence"])
        clause = r["sentence"][r["sentence"].rfind("Box "):]
        clause_start = clause.split(" contains", 1)[0] + " contains"
        prompt = template_head + "Description: " + row_ctx + "\nStatement: " + clause_start
        ids = [0] + tok.encode(prompt, add_special_tokens=False).ids
        if len(ids) + 110 > 2048:
            logs.append(dict(i=i, numops=r["numops"], correct=False, gen_tokens=0, over=True))
            continue
        res = complete(eng, tok, ids, 110, 0, stops=("\n",))
        first_line = res["completion"].split("\n")[0]
        first_seg = re.split(r",\s*Box\s+\d+\s+contains", first_line)[0]
        pred = norm_box_text(re.sub(r"^Box\s+\d+\s+contains\s+", "", first_seg))
        gold = norm_box_text(box_gold(r["sentence"]))
        logs.append(dict(i=i, numops=r["numops"], correct=(pred == gold), gen_tokens=res["completion_tokens"]))
        if (i + 1) % 10 == 0:
            acc = sum(l["correct"] for l in logs) / len(logs)
            log("boxes %s %d/%d acc=%.3f (%.0fs)" % (arm, i + 1, len(rows_sub), acc, time.monotonic() - T0),
                flush=True)
    del eng
    torch.cuda.empty_cache()
    return logs


def run_crux(model, tok, arm, deadline):
    eng = make_engine(model, arm)
    logs = []
    for i, r in enumerate(crux_sub):
        if time.monotonic() > deadline:
            log("crux %s: time budget hit at %d/%d" % (arm, i, len(crux_sub)), flush=True)
            break
        prompt = make_direct_output_prompt_phind((r["code"], r["input"]))
        ids = [0] + tok.encode(prompt, add_special_tokens=False).ids
        if len(ids) + 64 > 2048:
            logs.append(dict(i=i, correct=False, gen_tokens=0, over=True))
            continue
        res = complete(eng, tok, ids, 64, 0, stops=("\n", "# done"))
        g = res["completion"]
        try:
            verdict = evaluate_score(([g], (r["code"], r["input"], r["output"]), "output"))[0]
        except Exception:
            verdict = False
        logs.append(dict(i=i, correct=bool(verdict), gen_tokens=res["completion_tokens"]))
        if (i + 1) % 10 == 0:
            acc = sum(l["correct"] for l in logs) / len(logs)
            log("crux %s %d/%d acc=%.3f (%.0fs)" % (arm, i + 1, len(crux_sub), acc, time.monotonic() - T0),
                flush=True)
    del eng
    torch.cuda.empty_cache()
    return logs


def summarize_boxes(logs):
    if not logs:
        return dict(n=0)
    by = {}
    for l in logs:
        by.setdefault(l["numops"], []).append(l["correct"])
    ge1 = [l["correct"] for l in logs if l["numops"] >= 1]
    return dict(n=len(logs), acc=round(sum(l["correct"] for l in logs) / len(logs) * 100, 2),
                per_numops={k: round(sum(v) / len(v) * 100, 2) for k, v in sorted(by.items())},
                acc_ge1=round(sum(ge1) / len(ge1) * 100, 2) if ge1 else None,
                mean_gen_tokens=round(sum(l["gen_tokens"] for l in logs) / len(logs), 1))


def summarize_crux(logs):
    if not logs:
        return dict(n=0)
    return dict(n=len(logs), acc=round(sum(l["correct"] for l in logs) / len(logs) * 100, 2),
                mean_gen_tokens=round(sum(l["gen_tokens"] for l in logs) / len(logs), 1))


def main():
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    log("== 1.3B load ==")
    model, tok, _ = load_model("zgcagi/Recurloop-1.3B")
    for arm in ["Standard", "FP(2)"]:
        log("== boxes %s ==" % arm)
        t_arm = time.monotonic()
        lg = run_boxes(model, tok, arm, t_arm + 8 * 60)
        out.setdefault("boxes", {})[arm] = summarize_boxes(lg)
        out["boxes"][arm]["per_item"] = [1 if l["correct"] else 0 for l in lg]
        out["boxes"][arm]["numops"] = [l["numops"] for l in lg]
        log("boxes summary", arm, {k: v for k, v in out["boxes"][arm].items() if k not in ("per_item", "numops")},
            flush=True)
        log("== crux %s ==" % arm)
        t_arm = time.monotonic()
        lg = run_crux(model, tok, arm, t_arm + 3 * 60)
        out.setdefault("crux", {})[arm] = summarize_crux(lg)
        out["crux"][arm]["per_item"] = [1 if l["correct"] else 0 for l in lg]
        log("crux summary", arm, {k: v for k, v in out["crux"][arm].items() if k != "per_item"}, flush=True)
        with open("/content/work/q3_partial.json", "w") as f:
            json.dump(out, f, indent=1)
    del model
    torch.cuda.empty_cache()
    log("== Q3 RESULTS (elapsed %.0fs) ==" % (time.monotonic() - T0))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
