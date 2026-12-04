"""Q2(a)+Q2(b) on Colab T4: Recurloop decoding-mode decomposition, reference backend.

Arms (all greedy, batch-1, T=8, released weights):
  Standard    prefill 1 pass, decode 1 pass/token, NO feedback   (= official latency.py "Standard": (1,1,False))
  StdFB       prefill 1 pass, decode 1 pass/token, rolling h_prev feedback (paper §4.2 text semantics)
  Cached(2)   prefill 2 passes, decode 1 pass/token, rolling h_prev feedback (= official "Cached (2)")
  FP(2)       Parallel KV full-prefix, 2 passes/token, train-aligned (= official "Full prefix (2)")

Stages: latency microbenchmark (official protocol: 4 built-in prompts, 128 forced
decode steps, 1 warmup + 3 timed runs, median) at 113M and 1.3B; then GSM8K
subset (8-shot, greedy, 512 max new tokens) across arms with per-problem logs.
"""
import json
import math
import os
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
sh("pip install -q 'transformers>=4.50,<5' 'huggingface-hub<1' tokenizers safetensors numpy datasets > /dev/null 2>&1")
sh("test -d Recurloop || git clone --depth 1 https://github.com/zgcagi/Recurloop.git")
sys.path.insert(0, WORK + "/Recurloop")
import torch.nn.functional as F  # noqa: E402
from recurloop.runtime import load_model, complete  # noqa: E402
from recurloop.reference import ParallelKV, attention as ref_attention  # noqa: E402

log("torch", torch.__version__, "| gpu:", torch.cuda.get_device_name(0))

SEEDS = [
    "Question: A bookstore sold 245 hardcover books and 189 paperbacks on Monday. On Tuesday it sold twice as many paperbacks and 40 fewer hardcovers. How many books were sold in total?\nAnswer: Let's solve this step by step.\n",
    "def merge_intervals(intervals):\n    \"\"\"Merge all overlapping intervals and return a sorted list of non-overlapping intervals.\"\"\"\n",
    "In autoregressive language modeling, reusing shared transformer blocks across depth iterations and passing continuous hidden states across token positions allows computation to compound without growing parameter count.",
    "Problem: Find the sum of all positive integers n such that n^2 + 12n - 2007 is a perfect square.\nSolution:",
]


class CachedKV:
    """Paper Algorithm 1 'Cached' mode on the reference (SDPA) backend:
    K_p right-shifted prefill passes keep only the FINAL pass's KV bank; each
    generated token runs ONE pass conditioned on h_prev (rolling feedback;
    feedback can be disabled to model the official Standard (1,1,False) arm).
    Init-state noise follows the reference engine convention: one full-context
    bank per pass index, sliced at the current position."""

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


def latency(model, tok, tag):
    from statistics import median
    forced = torch.arange(1223, 1223 + 128, device="cuda", dtype=torch.int64)
    examples = []
    for text in SEEDS:
        eids = tok.encode(text, add_special_tokens=False).ids
        rep = (eids * ((512 // max(len(eids), 1)) + 2))[:511]
        examples.append([0] + rep)
    out = {}
    for name in ["Standard", "StdFB", "Cached (2)", "FP(2)"]:
        eng = make_engine(model, name)
        eng.prefill(examples[0], 136, 1234)
        for t in forced[:4].split(1):
            eng.step(t)
        torch.cuda.synchronize()
        ttfts, tpss = [], []
        for ex in examples:
            eng.prefill(ex, 136, 1234).argmax(-1)
            for t in forced.split(1):
                eng.step(t)
            torch.cuda.synchronize()
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                eng.prefill(ex, 136, 136).argmax(-1)
                torch.cuda.synchronize()
                ttft = (time.perf_counter() - t0) * 1000.0
                t0 = time.perf_counter()
                for t in forced.split(1):
                    eng.step(t)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                ttfts.append(ttft)
                tpss.append(128.0 / dt)
        med = dict(ttft_ms=round(median(ttfts), 1), decode_tps=round(median(tpss), 2))
        out[name] = med
        log(tag, name, med)
        del eng
        torch.cuda.empty_cache()
    std = out["Standard"]["decode_tps"]
    for name in out:
        out[name]["ratio_vs_std"] = round(out[name]["decode_tps"] / std, 4)
    return out


GSM8K_SHOT = """Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?
Answer: Natalia sold 48/2 = <<48/2=24>>24 clips in May. Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May. #### 72

Question: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?
Answer: Weng earns 12/60 = <<12/60=0.2>>$0.2 per minute. For 50 minutes, she earned 0.2 x 50 = <<0.2*50=10>>$10. #### 10

Question: A deep-sea monster rises from the waters once every hundred years to feast on ships between 300 and 400 years old. Over a thousand-year period, how many ships will it eat, if between 300 and 400 years old ships are sunk?
Answer: The monster eats 1000/100 = <<1000/100=10>>10 ships every hundred years. Over a thousand years, it eats 10 x 10 = <<10*10=100>>100 ships. #### 100

Question: Every hour Joanne has to collect the cards out of the machine. She collects 15 cards every hour. How many cards does she collect in 24 hours?
Answer: Joanne collects 15 x 24 = <<15*24=360>>360 cards in 24 hours. #### 360

Question: Mr. Sanchez found 150 cans in the park. He gave 42 cans to Zoe and put the rest in bags of 12 cans each. How many bags of cans did Mr. Sanchez fill?
Answer: Mr. Sanchez had 150 - 42 = <<150-42=108>>108 cans left. He filled 108/12 = <<108/12=9>>9 bags. #### 9

Question: There are 25 different layers of rock in the Grand Canyon. It took 6 million years for 5 layers to form. At this rate, how long did all 25 layers take to form?
Answer: It took 6 million years for 5 layers to form, so 1 layer takes 6/5 = <<6/5=1.2>>1.2 million years. 25 layers take 1.2 x 25 = <<1.2*25=30>>30 million years. #### 30

Question: James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?
Answer: He runs 3 sprints 3 times a week, so he runs 3*3 = <<3*3=9>>9 sprints. Each sprint is 60 meters, so he runs 9*60 = <<9*60=540>>540 meters a week. #### 540

Question: Mickey and Johnny are having a snowball fight. They each make 10 snowballs. Mickey hits Johnny with 4 snowballs. Johnny hits Mickey with 6 snowballs. How many snowballs miss?
Answer: Mickey and Johnny made 10 x 2 = <<10*2=20>>20 snowballs. They hit each other with 4 + 6 = <<4+6=10>>10 snowballs. So 20 - 10 = <<20-10=10>>10 snowballs miss. #### 10

"""


def extract_answer(text):
    if "####" in text:
        digits = "".join(c for c in text.split("####")[-1] if c.isdigit() or c in ".-")
        if digits:
            return digits.strip(".")
    nums = "".join(c if c.isdigit() or c in ".-" else " " for c in text).split()
    return nums[-1] if nums else ""


def norm_num(s):
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return None


def gsm8k_run(model, tok, arms, n_problems=150, max_new=512):
    from datasets import load_dataset
    rows_all = list(load_dataset("gsm8k", "main", split="test"))[:n_problems]
    rows, skipped = [], 0
    for r in rows_all:
        ids = [0] + tok.encode(GSM8K_SHOT + "Question: " + r["question"] + "\nAnswer:",
                               add_special_tokens=False).ids
        if len(ids) + max_new > 2040:
            skipped += 1
            continue
        rows.append((r, ids))
    log("gsm8k: %d problems (%d skipped as over-context)" % (len(rows), skipped))
    logs = []
    for arm in arms:
        eng = make_engine(model, arm)
        ok = 0
        for i, (r, ids) in enumerate(rows):
            gold = norm_num(r["answer"].split("####")[-1])
            res = complete(eng, tok, ids, max_new, 0)
            pred = norm_num(extract_answer(res["completion"]))
            hit = pred is not None and gold is not None and abs(pred - gold) < 1e-6
            ok += hit
            logs.append(dict(arm=arm, i=i, correct=bool(hit), gen_tokens=res["completion_tokens"],
                             prompt_tokens=len(ids)))
            if (i + 1) % 25 == 0:
                log("gsm8k %s %d/%d acc=%.3f" % (arm, i + 1, len(rows), ok / (i + 1)))
        log("gsm8k %s FINAL %d/%d = %.4f" % (arm, ok, len(rows), ok / len(rows)))
        del eng
        torch.cuda.empty_cache()
    return logs


def main():
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    log("== 113M load ==")
    m113, tok113, _ = load_model("zgcagi/Recurloop-113M")
    log("== 113M latency ==")
    out["latency_113M"] = latency(m113, tok113, "113M")
    log("== GSM8K 113M ==")
    out["gsm8k_113M"] = gsm8k_run(m113, tok113, ["Standard", "StdFB", "FP(2)"], n_problems=150)
    with open("/content/work/results_partial.json", "w") as f:
        json.dump(out, f)
    del m113
    torch.cuda.empty_cache()
    log("== 1.3B load ==")
    m13, tok13, _ = load_model("zgcagi/Recurloop-1.3B")
    log("== 1.3B latency ==")
    out["latency_1.3B"] = latency(m13, tok13, "1.3B")
    with open("/content/work/results.json", "w") as f:
        json.dump(out, f)
    log("== LATENCY RESULTS ==")
    print(json.dumps({k: v for k, v in out.items() if k.startswith("latency")}, indent=1))
    log("== GSM8K LOGS ==")
    print(json.dumps(out["gsm8k_113M"]))


if __name__ == "__main__":
    main()
