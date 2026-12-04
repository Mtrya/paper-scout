"""GSM8K diagnostic: print raw completions for a few problems under Standard and FP(2)."""
import json
import os
import subprocess
import sys

WORK = "/content/work"
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)


def sh(cmd):
    subprocess.run(cmd, shell=True, check=True)


def log(*a):
    print(*a, flush=True)


import torch  # noqa: E402

sh("pip install -q 'transformers>=4.50,<5' 'huggingface-hub<1' tokenizers safetensors numpy datasets > /dev/null 2>&1")
sh("test -d Recurloop || git clone --depth 1 https://github.com/zgcagi/Recurloop.git")
sys.path.insert(0, WORK + "/Recurloop")
from recurloop.runtime import load_model, complete  # noqa: E402

exec(open(WORK + "/../colab_q2.py").read().split("def latency(")[0].split('log("torch"')[1].join(["def log(*a):\n    print(*a, flush=True)\nimport torch\n", ""]) ) if False else None
# Rebuild the shot prompt + engines by importing from colab_q2 source without running setup:
src = open(WORK + "/colab_q2_src.py").read() if os.path.exists(WORK + "/colab_q2_src.py") else None

# simplest: duplicate the needed pieces here
GSM8K_SHOT = open(WORK + "/gsm8k_shot.txt").read() if os.path.exists(WORK + "/gsm8k_shot.txt") else ""

from recurloop.reference import ParallelKV  # noqa: E402
import torch.nn.functional as F  # noqa: E402


class CachedKV:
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
                return self._ref_att(q, kv, v)
            if index == len(self.cache):
                shape = (1, self.capacity, *kv.shape[2:])
                self.cache.append((kv.new_empty(shape), v.new_empty(shape)))
            keys, values = self.cache[index]
            keys[0, :kv.size(1)].copy_(kv[0])
            values[0, :v.size(1)].copy_(v[0])
            return self._ref_att(q, kv, v)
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
            self.noise = m.initial(template, update_base + 1, 1 if self.fb else 0)
        return (self.h_prev[0] @ m.base.lm_head.weight.T).float()

    @torch.inference_mode()
    def step(self, token):
        p = self.position
        self.prefilling, self.caching = False, True
        m = self.model
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            e = m.get_input_embeddings()(token.reshape(1, 1))
            boundary = self.prev_token.eq(1)
            second = m.inject_feedback(e, self.h_prev, boundary) if self.fb else e
            h = self.run(torch.stack((e, second), -2), self.noise[:, p:p + 1], m.base.freqs_cis[:, p:p + 1])
            self.h_prev = h[:, -1:]
            self.prev_token = token.reshape(1, 1)
            self.position += 1
            return (h[:, -1] @ m.base.lm_head.weight.T).float()


def main():
    from datasets import load_dataset
    model, tok, _ = load_model("zgcagi/Recurloop-113M")
    rows = list(load_dataset("gsm8k", "main", split="test"))[:5]
    for arm, eng in [("Standard", CachedKV(model, 1, feedback=False)),
                     ("FP(2)", ParallelKV(model, passes=2))]:
        for i, r in enumerate(rows[:3]):
            ids = [0] + tok.encode(GSM8K_SHOT + "Question: " + r["question"] + "\nAnswer:",
                                   add_special_tokens=False).ids
            res = complete(eng, tok, ids, 256, 0)
            log("=== arm=%s problem=%d gold=%s" % (arm, i, r["answer"].split("####")[-1].strip()))
            log(res["completion"][:600])
            log("---")


if __name__ == "__main__":
    main()
