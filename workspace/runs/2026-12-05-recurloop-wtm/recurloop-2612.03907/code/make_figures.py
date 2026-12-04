"""Generate report figures from Q1(b)/Q2/Q3 results. Run after probes finish."""
import json
import math
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = "code/recurloop"
ASSETS = "runs/2026-12-05-recurloop-wtm/assets"
LABELS = {"default": "default\n(α=0.3, gated)", "alpha01": "α=0.1", "constgate": "const gate\n(0.5)",
          "scramble": "scrambled h", "alpha0": "α=0\n(feedback off)", "pass1": "1 pass\n(no 2nd pass)"}
COLORS = {"default": "#2b6cb0", "alpha01": "#4c8fd6", "constgate": "#7fb3e3", "scramble": "#b08bd6",
          "alpha0": "#c0392b", "pass1": "#7f8c8d"}


def paired_bootstrap_delta(a, b, n=10000, seed=0):
    """Bootstrap CI for mean(a-b) over paired per-batch series."""
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    m = len(d)
    deltas = []
    for _ in range(n):
        s = sum(d[rng.randrange(m)] for _ in range(m)) / m
        deltas.append(s)
    deltas.sort()
    return d and (sum(d) / m, deltas[int(0.025 * n)], deltas[int(0.975 * n)])


def fig_counterfactual():
    d = json.load(open(HERE + "/probe_results_v2.json"))["results"]
    arms = [k for k in ["default", "alpha01", "constgate", "scramble", "alpha0", "pass1"] if k in d]
    base = d["default"]["per_batch_ce"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    xs = range(len(arms))
    vals = [d[k]["mean_ce"] for k in arms]
    bars = ax.bar(xs, vals, color=[COLORS[k] for k in arms], width=0.62)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([LABELS[k] for k in arms], fontsize=8.5)
    ax.set_ylabel("next-token CE (wikitext-2 test+val)")
    ax.set_title("Recurloop-113M: inference-time feedback ablation\n(teacher-forced, paired batches, CPU FP32)", fontsize=10)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.012, "%.4f" % v, ha="center", fontsize=8)
    ax2 = axes[1]
    names, deltas, los, his = [], [], [], []
    for k in arms[1:]:
        if "per_batch_ce" in d[k] and len(d[k]["per_batch_ce"]) == len(base):
            mu, lo, hi = paired_bootstrap_delta(d[k]["per_batch_ce"], base)
            names.append(LABELS[k].replace("\n", " "))
            deltas.append(mu)
            los.append(mu - lo)
            his.append(hi - mu)
    ys = range(len(names))
    ax2.barh(list(ys), deltas, xerr=[los, his], color=[COLORS[k] for k in arms[1:]], height=0.55,
             error_kw=dict(capsize=3, lw=1))
    ax2.set_yticks(list(ys))
    ax2.set_yticklabels(names, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.axvline(0, color="k", lw=0.8)
    ax2.set_xlabel("ΔCE vs default (paired bootstrap 95% CI, nats/token)")
    ax2.set_title("Runtime cost of cutting/altering the feedback path", fontsize=10)
    fig.tight_layout()
    fig.savefig(ASSETS + "/recurloop-probe-inference-counterfactual.png", dpi=150)
    print("saved counterfactual figure")


def fig_latency():
    d = json.load(open(HERE + "/colab_q2_results.json"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for ax, scale in zip(axes, ["113M", "1.3B"]):
        if "latency_" + scale not in d:
            continue
        res = d["latency_" + scale]
        names = list(res.keys())
        tps = [res[n]["decode_tps"] for n in names]
        rat = [res[n]["ratio_vs_std"] for n in names]
        xs = range(len(names))
        ax.bar(xs, tps, color=["#c0392b", "#e08a3c", "#7fb3e3", "#2b6cb0"][:len(names)], width=0.6)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylabel("decode tok/s (T4, batch-1, BF16 autocast)")
        ax.set_title("%s: decoding throughput by mode (T4)" % scale, fontsize=10)
        for x, (v, r) in enumerate(zip(tps, rat)):
            ax.text(x, v + max(tps) * 0.01, "%.0f\n%.0f%%" % (v, r * 100), ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS + "/recurloop-latency-t4.png", dpi=150)
    print("saved latency figure")


def fig_gsm8k():
    d = json.load(open(HERE + "/colab_q2_results.json"))
    logs = d["gsm8k_113M"]
    arms = []
    for l in logs:
        if l["arm"] not in arms:
            arms.append(l["arm"])
    acc = {a: 100 * sum(x["correct"] for x in logs if x["arm"] == a) / sum(1 for x in logs if x["arm"] == a)
           for a in arms}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    ax = axes[0]
    ax.bar(range(len(arms)), [acc[a] for a in arms], color=["#c0392b", "#e08a3c", "#2b6cb0"][:len(arms)], width=0.55)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms, fontsize=9)
    ax.set_ylabel("GSM8K exact-match accuracy (%)")
    ax.set_title("Recurloop-113M, 8-shot, greedy, 150 problems (T4)", fontsize=10)
    for i, a in enumerate(arms):
        ax.text(i, acc[a] + 0.15, "%.2f%%" % acc[a], ha="center", fontsize=9)
    ax = axes[1]
    bins = [(0, 128), (128, 256), (256, 384), (384, 513)]
    width = 0.8 / len(arms)
    import numpy as np
    for j, a in enumerate(arms):
        xs, ys = [], []
        for bi, (lo, hi) in enumerate(bins):
            sel = [x["correct"] for x in logs if x["arm"] == a and lo <= x["gen_tokens"] < hi]
            xs.append(bi + (j - len(arms) / 2 + 0.5) * width)
            ys.append(100 * sum(sel) / len(sel) if sel else 0)
        ax.bar(xs, ys, width=width, label=a, color=["#c0392b", "#e08a3c", "#2b6cb0"][j])
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(["%d-%d" % (lo, min(hi, 512) - 1) for lo, hi in bins], fontsize=8.5)
    ax.set_xlabel("generated tokens")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("accuracy by generation length", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS + "/recurloop-gsm8k-decode-arms.png", dpi=150)
    print("saved gsm8k figure")


def fig_q3():
    d = json.load(open(HERE + "/colab_q3_results.json"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    arms = list(d["boxes"].keys())
    ax = axes[0]
    vals = [d["boxes"][a]["acc"] for a in arms]
    ax.bar(range(len(arms)), vals, color=["#c0392b", "#2b6cb0"][:len(arms)], width=0.5)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms, fontsize=9)
    ax.set_ylabel("Boxes overall accuracy (%)")
    ax.set_title("Entity tracking (Boxes), 1.3B, subsample", fontsize=10)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.3, "%.1f%%" % v, ha="center", fontsize=9)
    ax = axes[1]
    per = d["boxes"][arms[0]]["per_numops"]
    per2 = d["boxes"][arms[1]]["per_numops"]
    ks = sorted(set(list(per.keys()) + list(per2.keys())), key=int)
    w = 0.38
    ax.bar([int(k) - w / 2 for k in ks], [per[k] for k in ks], width=w, label=arms[0], color="#c0392b")
    ax.bar([int(k) + w / 2 for k in ks], [per2[k] for k in ks], width=w, label=arms[1], color="#2b6cb0")
    ax.set_xticks([int(k) for k in ks])
    ax.set_xlabel("local operations on the queried box")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Boxes accuracy by #ops", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[2]
    vals = [d["crux"][a]["acc"] for a in arms]
    ax.bar(range(len(arms)), vals, color=["#c0392b", "#2b6cb0"][:len(arms)], width=0.5)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(arms, fontsize=9)
    ax.set_ylabel("CRUXEval-O Direct accuracy (%)")
    ax.set_title("Scratchpad-free code execution, 1.3B", fontsize=10)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.3, "%.1f%%" % v, ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS + "/recurloop-q3-decode-modes.png", dpi=150)
    print("saved q3 figure")


if __name__ == "__main__":
    os.makedirs(ASSETS, exist_ok=True)
    fig_counterfactual()
    try:
        fig_latency()
        fig_gsm8k()
    except FileNotFoundError:
        print("colab q2 results not present yet")
    try:
        fig_q3()
    except FileNotFoundError:
        print("colab q3 results not present yet")
