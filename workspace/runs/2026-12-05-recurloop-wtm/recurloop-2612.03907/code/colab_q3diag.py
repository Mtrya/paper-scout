"""5-query Boxes diagnostic: print prompt tail, raw completion, pred, gold."""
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
sh("test -d entity-tracking-lms || git clone --depth 1 https://github.com/sebschu/entity-tracking-lms.git")
sys.path.insert(0, WORK + "/Recurloop")
from recurloop.runtime import load_model, complete  # noqa: E402

BOXDIR = WORK + "/entity-tracking-lms/data"
sh("unzip -o -P iamnotaLM %s/boxes-dataset-v1.zip -d %s/extracted 'boxes-dataset-v1/few_shot_boxes_nso_exp2_max3/*' > /dev/null"
   % (BOXDIR, BOXDIR))
FEW = BOXDIR + "/extracted/boxes-dataset-v1/few_shot_boxes_nso_exp2_max3"
template = open(FEW + "/prompt_incontext.txt", encoding="utf-8").read()
template_head = template.rsplit("Description: {desc}", 1)[0]
rows = [json.loads(l) for l in open(FEW + "/test-subsample-states-t5.jsonl", encoding="utf-8")]
log("rows:", len(rows))


def box_query_context(sentence):
    i = sentence.rfind("Box ")
    return sentence[:i].strip()


def box_gold(sentence):
    clause = sentence[sentence.rfind("Box "):]
    return clause.split(" contains", 1)[1].strip().rstrip(".").strip()


model, tok, _ = load_model("zgcagi/Recurloop-1.3B")
eng = None
from recurloop.reference import ParallelKV  # noqa: E402
eng = ParallelKV(model, passes=2)  # FP(2) — the default mode

for i, r in enumerate(rows[:5]):
    row_ctx = box_query_context(r["sentence"])
    clause = r["sentence"][r["sentence"].rfind("Box "):]
    clause_start = clause.split(" contains", 1)[0] + " contains"
    prompt = template_head + "Description: " + row_ctx + "\nStatement: " + clause_start
    ids = [0] + tok.encode(prompt, add_special_tokens=False).ids
    res = complete(eng, tok, ids, 110, 0, stops=("\n",))
    log("=== problem %d numops=%d gold=%r" % (i, r["numops"], box_gold(r["sentence"])))
    log("PROMPT TAIL: ...%r" % prompt[-160:])
    log("RAW COMPLETION: %r" % res["completion"][:220])
    log("---")
log("diag done")
