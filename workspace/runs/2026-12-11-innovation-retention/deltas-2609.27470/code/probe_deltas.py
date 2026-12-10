#!/usr/bin/env python3
"""Phase-B decomposition probe for DeltaS (arXiv 2609.27470), Eq. (3).

The question is not whether DeltaS works on a real benchmark. It is what its
chunk score *is* as a mathematical object, and how that object behaves when the
three ingredients it mixes are pulled apart:

    drift = ||S_after - S_before||_F / ||S_before||_F        (paper, Eq. 3)
          = ||decay_vec + write_vec|| / ||S_before||
          = (content-independent decay floor) + (occupancy-normalized innovation)

The toy is a two-memory system. A multi-layer, multi-head gated-delta state
(layer 6 x head 4, d_k = d_v = 32) is the compressed memory. A bounded exact KV
cache (M chunks) is the precise memory. Items arrive in chunks, each item is
(key, value), and some items are queried at a delay. Retention is decided
online from a per-chunk scalar, exactly as in the paper: all items of a chunk
share one fate.

Six retention signals are compared at the same budget:
    recency      FIFO, last M chunks
    uniform      reservoir sample of M chunks
    write        mean beta*||e||                  (HOLA-style pure innovation)
    inn_norm     mean beta*||e|| / ||S_before||   (innovation, same denominator)
    drift        mean_l ||dS_l||/||S_l||          (paper Eq. 3)
    nis          mean e^2/(k'Pk+R), P = shadow Gram inverse (uncertainty-scaled)

Three adversarial streams:
    (a) novel, high-texture distractor chunks that are never queried
    (b) deferred importance: low-novelty chunks that are always queried late
    (c) identical content, only the per-head decay distribution changes

Gates in a real gated-delta layer are input-dependent. The toy makes that
explicit with a "texture" channel tau that drives alpha but is statistically
independent of key novelty. That is the modeling assumption behind stream (a);
it is not a claim about Qwen3.5's learned gates.

Outputs go to results/ next to this file.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- toy geometry
D = 32          # key and value dimension
L = 6           # linear layers
H = 4           # heads per layer (value heads; keys are shared within a layer)
CHUNK = 12      # tokens per chunk
N_CH = 150      # evaluated chunks per stream
PRE_ROLL = 10   # warm-up chunks that set a non-degenerate ||S_before||
M_CACHE = 16    # retained chunks (~11% of the stream)
KAPPA = 2.0     # strength of gate response to the texture channel
EPS_DEN = 1e-6
R_OBS = 0.05
LAM_P = 0.1
N_BUCKETS = 4

# per-head beta is a write strength in (0,1); fixed rather than learned
BETA_H = np.array([0.70, 0.65, 0.60, 0.75])

# per-head retention horizon, expressed as the fraction of a head's state that
# survives one 12-token chunk at tau=0.  0.988 -> 1.2% floor, 0.71 -> 29% floor.
HORIZON_MENU = np.array([0.995, 0.988, 0.96, 0.93, 0.85, 0.71])
HORIZON_PROB = np.array([0.20, 0.30, 0.20, 0.15, 0.10, 0.05])

CRITERIA = ["recency", "uniform", "write", "inn_norm", "drift", "nis"]
BUCKET_CRITERIA = {"write": "write_b4", "inn_norm": "inn_norm_b4",
                   "drift": "drift_b4", "nis": "nis_b4"}
TIERS = ["short", "med", "long"]
TIER_EDGES = (5, 40)  # short <=5, med 6..40, long >40


# ------------------------------------------------------------------ utilities
def unit(x, axis=-1):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def rankdata(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def topm_overlap(x, y, M):
    ax = set(np.argsort(-np.asarray(x))[:M].tolist())
    ay = set(np.argsort(-np.asarray(y))[:M].tolist())
    return len(ax & ay) / len(ax | ay)


def spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    rx, ry = rankdata(x), rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = math.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / den) if den > 0 else float("nan")


# -------------------------------------------------------------- stream builder
def assign_horizons(rng):
    horizons = np.zeros((L, H))
    for l in range(L):
        horizons[l] = rng.choice(HORIZON_MENU, size=H, p=HORIZON_PROB)
    return horizons


def make_world(rng):
    basis = rng.normal(size=(3, D))
    basis = basis / np.linalg.norm(basis, axis=1, keepdims=True)
    wv = rng.normal(size=(D, D)) / math.sqrt(D)
    return basis, wv


def key_from_z(rng, basis, z, jitter):
    k = z @ basis + jitter * rng.normal(size=D)
    return unit(k)


def value_from_k(rng, wv, k, noise=0.05):
    v = np.tanh(wv @ k + 0.35)
    v = v + noise * rng.normal(size=D)
    return unit(v)


def texture(cls, rng):
    if cls == "background":
        return float(rng.uniform(0.0, 0.15))
    if cls == "event":
        return float(rng.uniform(0.35, 0.75))
    if cls == "distractor":
        return float(rng.uniform(0.85, 1.0))
    if cls == "deferred":
        return float(rng.uniform(0.0, 0.10))
    raise ValueError(cls)


def sample_delay(cls, rng, arrival, n_total):
    """Return a valid query delay in chunks, or None. Long delays are clamped to
    the remaining stream so every sampled query is actually answerable."""
    if cls == "distractor":
        return None
    last = n_total - 2 - arrival

    def pick(lo, hi):
        hi = min(hi, last)
        return int(rng.integers(lo, hi + 1)) if hi >= lo else None

    if cls == "deferred":
        return pick(60, 140)
    if cls == "event":
        return pick(10, 40) if rng.random() < 0.30 else pick(60, 140)
    u = rng.random()
    if u < 0.30:
        return pick(1, 5)
    if u < 0.60:
        return pick(10, 40)
    return pick(60, 140)


def build_stream(seed, kind):
    """Return (list_of_chunks, queries_by_chunk, chunk_class, chunk_query_count).

    kind in {'base', 'a', 'b'}.
    """
    rng = np.random.default_rng(10_000 + 97 * seed + {"base": 0, "a": 1, "b": 2}[kind])
    basis, wv = make_world(rng)

    topics = rng.normal(size=(14, 3)) * 1.0
    topic_used_at = {i: -10_000 for i in range(len(topics))}

    n_total = PRE_ROLL + N_CH
    chunks = []
    chunk_class = []
    current_topic = 0

    event_pos = [PRE_ROLL + p for p in (18, 52, 86, 120)]
    if kind == "a":
        distractor_pos = [PRE_ROLL + p for p in (28, 40, 63, 74, 96, 108, 132, 143)]
    else:
        distractor_pos = []
    if kind == "b":
        deferred_pos = [PRE_ROLL + p for p in (22, 38, 55, 70, 82, 96)]
    else:
        deferred_pos = []

    special = {}
    for p in event_pos:
        special[p] = "event"
    for p in distractor_pos:
        special[p] = "distractor"
    for p in deferred_pos:
        special[p] = "deferred"

    for ci in range(n_total):
        cls = special.get(ci, "background")
        items = []
        if cls == "background":
            if rng.random() < 0.30:
                current_topic = int(rng.integers(0, len(topics)))
            anchor = topics[current_topic]
            topic_used_at[current_topic] = ci
            for _ in range(CHUNK):
                z = anchor + 0.11 * rng.normal(size=3)
                k = key_from_z(rng, basis, z, 0.02)
                items.append((k, value_from_k(rng, wv, k), texture(cls, rng)))
        elif cls == "event":
            anchor = rng.normal(size=3) * 1.3
            for _ in range(CHUNK):
                z = anchor + 0.35 * rng.normal(size=3)
                k = key_from_z(rng, basis, z, 0.04)
                items.append((k, value_from_k(rng, wv, k), texture(cls, rng)))
        elif cls == "distractor":
            for _ in range(CHUNK):
                z = rng.normal(size=3) * 1.4
                k = key_from_z(rng, basis, z, 0.06)
                items.append((k, value_from_k(rng, wv, k, noise=0.10), texture(cls, rng)))
        elif cls == "deferred":
            # a topic that was on screen 20-40 chunks ago, revisited with a
            # small off-manifold offset: similar keys, distinct identity
            cands = [t for t, at in topic_used_at.items()
                     if 15 <= ci - at <= 60 and t != current_topic]
            if not cands:
                cands = [current_topic]
            anchor = topics[int(rng.choice(cands))]
            direction = rng.normal(size=3)
            direction -= anchor * (anchor @ direction) / (anchor @ anchor)
            direction = direction / np.linalg.norm(direction)
            for _ in range(CHUNK):
                z = anchor + 0.42 * direction + 0.06 * rng.normal(size=3)
                k = key_from_z(rng, basis, z, 0.02)
                items.append((k, value_from_k(rng, wv, k), texture(cls, rng)))
        chunks.append(items)
        chunk_class.append(cls)

    queries_by_chunk = [[] for _ in range(n_total)]
    chunk_qcount = np.zeros(n_total)
    for ci in range(PRE_ROLL, n_total):
        cls = chunk_class[ci]
        for j, (k, v, tau) in enumerate(chunks[ci]):
            u = rng.random()
            if cls == "background":
                ask = u < 0.15
            elif cls == "event":
                ask = u < 0.80
            elif cls == "deferred":
                ask = True
            else:
                ask = False
            if not ask:
                continue
            delay = sample_delay(cls, rng, ci, n_total)
            if delay is None:
                continue
            qt = ci + delay
            if qt >= n_total - 1:
                continue
            queries_by_chunk[qt].append((ci, j, delay))
            chunk_qcount[ci] += 1

    return chunks, queries_by_chunk, np.array(chunk_class), chunk_qcount


# ------------------------------------------------------------ state simulation
def simulate(chunks, horizons, seed):
    """Run the gated-delta state; return per-chunk scores and diagnostics."""
    rng = np.random.default_rng(50_000 + 31 * seed)
    n_total = len(chunks)
    S = np.zeros((L, H, D, D))
    P = np.tile(np.eye(D) / LAM_P, (L, H, 1, 1))

    # per-token alpha = horizon^(1 + kappa*tau) per chunk token; horizon is the
    # per-chunk survival fraction at tau=0.
    alpha0 = horizons ** (1.0 / CHUNK)

    keys = ["recency", "uniform", "write", "inn_norm", "drift", "nis",
            "drift_headmean", "decay_only"]
    scores = {k: np.zeros(n_total) for k in keys}
    diag = {"identity_err": 0.0, "den": np.zeros(n_total), "decay_share": np.zeros(n_total),
            "write_share": np.zeros(n_total), "cos_dw": np.zeros(n_total),
            "drift_headmean_headmax": np.zeros(n_total),
            "log_chunk_gamma": np.zeros((L, H))}

    for ci in range(n_total):
        S_before = S.copy()
        diag["den"][ci] = float(np.mean([np.linalg.norm(S_before[l]) for l in range(L)]))
        dec = np.zeros((L, H, D, D))
        wr = np.zeros((L, H, D, D))
        per_head_drift = np.zeros((L, H))
        write_per_token = np.zeros(L)
        nis_per_token = np.zeros(L)
        inn_per_token = np.zeros(L)
        cos_num = 0.0
        dec_tot = 0.0
        wr_tot = 0.0

        for (k, v, tau) in chunks[ci]:
            a = alpha0 ** (1.0 + KAPPA * tau)  # shape L,H
            # one key shared by all heads of a layer, as in grouped value heads
            for l in range(L):
                Sk = np.einsum("hij,j->hi", S[l], k)          # (H, D)
                e = v[None, :] - a[l][:, None] * Sk            # (H, D)
                en = np.linalg.norm(e, axis=1)                 # (H,)
                pk = np.einsum("hij,j->hi", P[l], k)           # (H, D)
                kpk = np.einsum("hi,i->h", pk, k)              # (H,)
                nis = (en ** 2) / (np.maximum(kpk, 0.0) + R_OBS)

                dec[l] += (a[l][:, None, None] - 1.0) * S[l]
                wr[l] += BETA_H[:, None, None] * e[:, :, None] * k[None, None, :]
                S[l] = a[l][:, None, None] * S[l] + BETA_H[:, None, None] * e[:, :, None] * k[None, None, :]

                # shadow Gram P <- (gamma*G + kk')^{-1}, gamma = a
                denom = a[l] + kpk
                P[l] = (P[l] - (pk[:, :, None] * pk[:, None, :]) / denom[:, None, None]) / a[l][:, None, None]
                P[l] = 0.5 * (P[l] + P[l].transpose(0, 2, 1))

                per_head_drift[l] += np.linalg.norm(
                    (a[l][:, None, None] - 1.0) * Sk[:, :, None]
                    + BETA_H[:, None, None] * e[:, :, None] * k[None, None, :], axis=(1, 2)
                ) / (np.linalg.norm(Sk, axis=1) + EPS_DEN)

                write_per_token[l] += float(BETA_H @ en)
                inn_per_token[l] += float(BETA_H @ en)
                nis_per_token[l] += float(np.mean(nis))

        for l in range(L):
            pooled = np.linalg.norm((dec[l] + wr[l]).reshape(H * D, D))
            den = np.linalg.norm(S_before[l]) + EPS_DEN
            ideal = np.linalg.norm(
                (S[l] - S_before[l]).reshape(H * D, D))
            diag["identity_err"] = max(diag["identity_err"],
                                       abs(pooled - ideal) / (ideal + EPS_DEN))
            dec_n = np.linalg.norm(dec[l].reshape(H * D, D))
            wr_n = np.linalg.norm(wr[l].reshape(H * D, D))
            dec_tot += dec_n / den
            wr_tot += wr_n / den
            cos_num += float(np.sum(dec[l] * wr[l])) / (dec_n * wr_n + 1e-30)
            scores["drift"][ci] += (pooled / den) / L
            scores["inn_norm"][ci] += (inn_per_token[l] / CHUNK / den) / L
            scores["write"][ci] += (write_per_token[l] / CHUNK) / L
            scores["nis"][ci] += (nis_per_token[l] / CHUNK) / L
            scores["decay_only"][ci] += (dec_n / den) / L
            diag["decay_share"][ci] += dec_n / (dec_n + wr_n + 1e-30) / L
            diag["write_share"][ci] += wr_n / (dec_n + wr_n + 1e-30) / L

        scores["drift_headmean"][ci] = float(np.mean(per_head_drift))
        diag["drift_headmean_headmax"][ci] = float(np.max(per_head_drift))
        diag["cos_dw"][ci] = cos_num / L

    # per-head log chunk gamma, for the record
    for l in range(L):
        for h in range(H):
            diag["log_chunk_gamma"][l, h] = math.log(max(horizons[l, h], 1e-9))

    return scores, diag


# ------------------------------------------------------------- cache policies
def retain_global(scores, n, M, seed):
    rng = np.random.default_rng(seed + 7)
    if scores.name == "recency":
        cache = []
        hist = np.zeros((n, n), dtype=bool)
        for ci in range(n):
            cache.append(ci)
            if len(cache) > M:
                cache.pop(0)
            hist[ci, cache] = True
        return hist
    if scores.name == "uniform":
        hist = np.zeros((n, n), dtype=bool)
        cache = []
        for ci in range(n):
            if len(cache) < M:
                cache.append(ci)
            else:
                j = int(rng.integers(0, ci + 1))
                if j < M:
                    cache[j] = ci
            hist[ci, cache] = True
        return hist

    sc = scores.values
    cache = []
    hist = np.zeros((n, n), dtype=bool)
    for ci in range(n):
        cache.append(ci)
        if len(cache) > M:
            if scores.bucket is not None:
                cache = bucket_select(cache, sc, M, scores.bucket, ci)
            else:
                victim = min(cache, key=lambda c: (sc[c], c))
                cache.remove(victim)
        hist[ci, cache] = True
    return hist


def bucket_select(cache, sc, M, n_buckets, now):
    """Paper Alg. 1: N equal *temporal* spans of the stream so far, each with a
    quota, top score inside the span. Not equal-count over the cache."""
    span = (now + 1) / n_buckets
    bins = [[] for _ in range(n_buckets)]
    for c in cache:
        bins[min(int(c // span), n_buckets - 1)].append(c)
    quotas = [M // n_buckets + (1 if i < M % n_buckets else 0) for i in range(n_buckets)]
    keep = []
    for g, q in zip(bins, quotas):
        ranked = sorted((int(c) for c in g), key=lambda c: (-sc[c], c))
        keep.extend(ranked[:q])
    if len(keep) < M:
        chosen = set(keep)
        rest = sorted((c for c in cache if c not in chosen), key=lambda c: (-sc[c], c))
        keep.extend(rest[: M - len(keep)])
    return keep


class Scores:
    def __init__(self, name, values, bucket=None):
        self.name = name
        self.values = values
        self.bucket = bucket


def retain_belady(queries_by_chunk, n, M):
    """Offline-optimal eviction: evict the chunk whose next query is farthest."""
    import bisect
    use = [[] for _ in range(n)]
    for qt in range(n):
        for (arrival, j, delay) in queries_by_chunk.get(qt, []):
            use[arrival].append(qt)
    for c in range(n):
        use[c].sort()

    def next_use(c, t):
        lst = use[c]
        i = bisect.bisect_right(lst, t)
        return lst[i] if i < len(lst) else float("inf")

    cache = []
    hist = np.zeros((n, n), dtype=bool)
    for ci in range(n):
        cache.append(ci)
        if len(cache) > M:
            victim = max(cache, key=lambda c: (next_use(c, ci), c))
            cache.remove(victim)
        hist[ci, cache] = True
    return hist


def recall_from_hist(hist, queries_by_chunk, n):
    """Per-item hits with realized delay tiers."""
    out = {t: [0, 0] for t in TIERS}
    all_hits = [0, 0]
    for qt in range(n):
        for (arrival, j, delay) in queries_by_chunk[qt]:
            tier = "short" if delay <= TIER_EDGES[0] else ("med" if delay <= TIER_EDGES[1] else "long")
            hit = bool(hist[qt, arrival])
            out[tier][0] += int(hit)
            out[tier][1] += 1
            all_hits[0] += int(hit)
            all_hits[1] += 1
    rec = {t: (out[t][0] / out[t][1] if out[t][1] else float("nan")) for t in TIERS}
    rec["all"] = all_hits[0] / all_hits[1] if all_hits[1] else float("nan")
    return rec


def retention_quarters(hist, n):
    kept = np.where(hist[n - 1])[0]
    if len(kept) == 0:
        return np.zeros(4)
    q = np.minimum((kept * 4 // n).astype(int), 3)
    return np.bincount(q, minlength=4) / len(kept)


def cumulative_budget(hist, n):
    kept = np.sort(np.where(hist[n - 1])[0])
    if len(kept) == 0:
        return np.zeros(n + 1)
    xs = np.arange(n + 1) / n
    ys = np.searchsorted(kept, np.arange(n + 1), side="right") / len(kept)
    return xs, ys


# ------------------------------------------------------------- microscopes
def microscope(seed, horizons):
    """A score-level control that separates the decay channel from content,
    with no retention in the loop.

    Same content distribution, only the texture channel (hence alpha) toggles
    0.05 / 0.95 by chunk parity. Any score movement between the two groups is
    attributable to the gate, not to the input.
    """
    out = {}
    chunks, _, _, _ = build_stream(seed, "base")
    tex = []
    tau_by_chunk = []
    for ci, ch in enumerate(chunks):
        if ci < PRE_ROLL:
            t = 0.10
        else:
            t = 0.05 if (ci - PRE_ROLL) % 2 == 0 else 0.95
            tau_by_chunk.append(t)
        tex.append([(k, v, t) for (k, v, _) in ch])
    sct, _ = simulate(tex, horizons, seed)

    for name in ("drift", "inn_norm", "write", "nis", "decay_only"):
        vt = sct[name][PRE_ROLL:]
        low = np.mean([vt[i] for i in range(0, len(vt), 2)])
        high = np.mean([vt[i] for i in range(1, len(vt), 2)])
        out[name] = {
            "low_tau": float(low), "high_tau": float(high),
            "ratio": float(high / (low + 1e-30)),
            "rho_tau": spearman(vt, np.array(tau_by_chunk)),
        }
    return out


# ------------------------------------------------------------------- one seed
def evaluate_seed(seed):
    result = {"seed": seed, "streams": {}}
    alpha_mixed = assign_horizons(np.random.default_rng(seed + 404))
    gammas = {"mixed": alpha_mixed,
              "long": np.full((L, H), 0.988),
              "short": np.full((L, H), 0.85)}

    base = {}
    for kind in ("base", "a", "b"):
        chunks, queries, cls, qcount = build_stream(seed, kind)
        sc, diag = simulate(chunks, alpha_mixed, seed)
        qslice = queries_by_chunk_slice(queries, PRE_ROLL)
        fut = qcount[PRE_ROLL:]
        fq = (fut > 0).astype(float)
        tau_mean = np.array([np.mean([it[2] for it in ch]) for ch in chunks])[PRE_ROLL:]
        stream = {"query_count": int(qcount[PRE_ROLL:].sum()),
                  "n_chunks": N_CH, "criteria": {}}

        runs = []
        for name in ("recency", "uniform"):
            runs.append((name, Scores(name, np.full(N_CH, np.nan))))
        for name in ("write", "inn_norm", "drift", "nis"):
            runs.append((name, Scores(name, sc[name][PRE_ROLL:])))
            runs.append((BUCKET_CRITERIA[name],
                         Scores(BUCKET_CRITERIA[name], sc[name][PRE_ROLL:], bucket=N_BUCKETS)))
        runs.append(("drift_headmean", Scores("drift_headmean", sc["drift_headmean"][PRE_ROLL:])))

        for name, s in runs:
            hist = retain_global(s, N_CH, M_CACHE, seed)
            rec = recall_from_hist(hist, qslice, N_CH)
            quarters = retention_quarters(hist, N_CH)
            valid = not np.all(np.isnan(s.values))
            entry = {
                "recall": rec,
                "quarters": quarters.tolist(),
                "early_share": float(quarters[0]),
                "rho_future": spearman(s.values, fq) if valid else float("nan"),
                "rho_future_count": spearman(s.values, fut) if valid else float("nan"),
                "rho_position": spearman(s.values, np.arange(N_CH)) if valid else float("nan"),
                "cum_budget": cumulative_budget(hist, N_CH)[1].tolist(),
            }
            entry["kept_classes"] = {c: int((cls[PRE_ROLL:][np.where(hist[N_CH - 1])[0]] == c).sum())
                                     for c in ("background", "event", "deferred", "distractor")}
            stream["criteria"][name] = entry

        bel = retain_belady(qslice, N_CH, M_CACHE)
        grec = recall_from_hist(bel, qslice, N_CH)
        stream["criteria"]["belady"] = {
            "recall": grec,
            "quarters": retention_quarters(bel, N_CH).tolist(),
            "early_share": float(retention_quarters(bel, N_CH)[0]),
            "rho_future": float("nan"), "rho_position": float("nan"),
            "rho_future_count": float("nan"),
            "cum_budget": cumulative_budget(bel, N_CH)[1].tolist(),
            "kept_classes": {c: int((cls[PRE_ROLL:][np.where(bel[N_CH - 1])[0]] == c).sum())
                             for c in ("background", "event", "deferred", "distractor")},
        }

        stream["diagnostics"] = {
            "identity_err": float(diag["identity_err"]),
            "decay_share_mean": float(np.mean(diag["decay_share"][PRE_ROLL:])),
            "write_share_mean": float(np.mean(diag["write_share"][PRE_ROLL:])),
            "cos_decay_write_mean": float(np.mean(diag["cos_dw"][PRE_ROLL:])),
            "rho_drift_decayonly": spearman(sc["drift"][PRE_ROLL:], sc["decay_only"][PRE_ROLL:]),
            "rho_drift_write": spearman(sc["drift"][PRE_ROLL:], sc["write"][PRE_ROLL:]),
            "rho_drift_innorm": spearman(sc["drift"][PRE_ROLL:], sc["inn_norm"][PRE_ROLL:]),
            "rho_headmean_pooled": spearman(sc["drift"][PRE_ROLL:], sc["drift_headmean"][PRE_ROLL:]),
            "rho_future_decayonly": spearman(sc["decay_only"][PRE_ROLL:], fq),
            "rho_future_write": spearman(sc["write"][PRE_ROLL:], fq),
            "rho_tau_drift": spearman(tau_mean, sc["drift"][PRE_ROLL:]),
            "rho_tau_write": spearman(tau_mean, sc["write"][PRE_ROLL:]),
            "rho_tau_innorm": spearman(tau_mean, sc["inn_norm"][PRE_ROLL:]),
            "rho_tau_future": spearman(tau_mean, fq),
            "rho_den_drift": spearman(diag["den"][PRE_ROLL:], sc["drift"][PRE_ROLL:]),
            "rho_den_innorm": spearman(diag["den"][PRE_ROLL:], sc["inn_norm"][PRE_ROLL:]),
            "rho_den_write": spearman(diag["den"][PRE_ROLL:], sc["write"][PRE_ROLL:]),
            "den_first10": float(np.mean(diag["den"][PRE_ROLL:PRE_ROLL + 10])),
            "den_last10": float(np.mean(diag["den"][-10:])),
            "class_counts": {c: int((cls[PRE_ROLL:] == c).sum()) for c in set(cls[PRE_ROLL:])},
            "horizons": alpha_mixed.tolist(),
        }

        stream["oracle_recall"] = grec["all"]
        result["streams"][kind] = stream
        if kind == "base":
            base = {"chunks": chunks, "sc": sc, "qslice": qslice, "fq": fq, "queries": queries}

    result["microscope"] = microscope(seed, alpha_mixed)

    # stream (c): identical content, alpha distribution swapped out. Scores are
    # recomputed on the new state trajectory; the query pattern is unchanged.
    scs = {"mixed": base["sc"]}
    for gname in ("long", "short"):
        scs[gname], _ = simulate(base["chunks"], gammas[gname], seed)
    sens = {}
    for name in ("write", "inn_norm", "drift", "nis", "drift_headmean", "decay_only"):
        vals = {gname: scs[gname][name][PRE_ROLL:] for gname in gammas}
        sens[name] = {
            "rho_mixed_long": spearman(vals["mixed"], vals["long"]),
            "rho_mixed_short": spearman(vals["mixed"], vals["short"]),
            "topm_mixed_long": topm_overlap(vals["mixed"], vals["long"], M_CACHE),
            "topm_mixed_short": topm_overlap(vals["mixed"], vals["short"], M_CACHE),
        }
    result["alpha_sensitivity"] = sens
    result["alpha_recall"] = {}
    for gname in gammas:
        rec = {}
        for name in ("drift", "inn_norm", "write", "nis"):
            hist = retain_global(Scores(name, scs[gname][name][PRE_ROLL:]), N_CH, M_CACHE, seed)
            rec[name] = recall_from_hist(hist, base["qslice"], N_CH)["all"]
        result["alpha_recall"][gname] = rec
    return result


def queries_by_chunk_slice(queries, offset):
    """Shift query times so that evaluated chunk 0 is the first post-roll chunk."""
    out = {}
    for qt, lst in enumerate(queries):
        if qt < offset:
            if lst:
                raise AssertionError("queries inside pre-roll")
            continue
        out[qt - offset] = [(a - offset, j, d) for (a, j, d) in lst]
    return out


# ------------------------------------------------------------------ aggregate
def agg(values):
    v = np.array([x for x in values if not (isinstance(x, float) and math.isnan(x))])
    if len(v) == 0:
        return {"mean": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=str, default="results")
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw figures from the existing results.json, no recomputation")
    args = ap.parse_args()

    outdir = Path(__file__).parent / args.out
    outdir.mkdir(exist_ok=True)
    if args.plot_only:
        with open(outdir / "results.json") as fh:
            summary = json.load(fh)
        make_figures(summary, outdir)
        print(f"redrew figures from {outdir / 'results.json'}")
        return

    t0 = time.time()
    seeds = list(range(1, args.seeds + 1))
    results = [evaluate_seed(s) for s in seeds]
    print(f"simulated {len(seeds)} seeds in {time.time() - t0:.1f}s")

    crit_names = (["recency", "uniform", "write", "inn_norm", "drift", "nis"]
                  + list(BUCKET_CRITERIA.values()) + ["drift_headmean", "belady"])
    streams = ["a", "b", "base"]

    table = {}
    for kind in streams:
        table[kind] = {}
        for name in crit_names:
            rec = {"all": agg([r["streams"][kind]["criteria"][name]["recall"]["all"] for r in results])}
            for t in TIERS:
                rec[t] = agg([r["streams"][kind]["criteria"][name]["recall"][t] for r in results])
            table[kind][name] = {
                "recall": rec,
                "rho_future": agg([r["streams"][kind]["criteria"][name]["rho_future"] for r in results]),
                "rho_position": agg([r["streams"][kind]["criteria"][name]["rho_position"] for r in results]),
                "early_share": agg([r["streams"][kind]["criteria"][name]["early_share"] for r in results]),
                "quarters": np.mean([r["streams"][kind]["criteria"][name]["quarters"] for r in results], axis=0).tolist(),
                "kept_classes": {c: agg([r["streams"][kind]["criteria"][name]["kept_classes"].get(c, 0)
                                         for r in results]) for c in
                                 ("background", "event", "deferred", "distractor")},
                "cum_budget": np.mean([r["streams"][kind]["criteria"][name]["cum_budget"] for r in results], axis=0).tolist(),
            }

    summary = {
        "config": {"D": D, "L": L, "H": H, "chunk": CHUNK, "n_chunks": N_CH,
                   "pre_roll": PRE_ROLL, "M_cache": M_CACHE, "kappa": KAPPA,
                   "beta_h": BETA_H.tolist(), "seeds": seeds,
                   "horizon_menu": HORIZON_MENU.tolist(), "horizon_prob": HORIZON_PROB.tolist()},
        "table": table,
        "oracle": {kind: agg([r["streams"][kind]["oracle_recall"] for r in results]) for kind in streams},
        "diagnostics": {kind: {
            "identity_err": agg([r["streams"][kind]["diagnostics"]["identity_err"] for r in results]),
            "decay_share_mean": agg([r["streams"][kind]["diagnostics"]["decay_share_mean"] for r in results]),
            "cos_decay_write_mean": agg([r["streams"][kind]["diagnostics"]["cos_decay_write_mean"] for r in results]),
            "rho_drift_decayonly": agg([r["streams"][kind]["diagnostics"]["rho_drift_decayonly"] for r in results]),
            "rho_drift_write": agg([r["streams"][kind]["diagnostics"]["rho_drift_write"] for r in results]),
            "rho_drift_innorm": agg([r["streams"][kind]["diagnostics"]["rho_drift_innorm"] for r in results]),
            "rho_headmean_pooled": agg([r["streams"][kind]["diagnostics"]["rho_headmean_pooled"] for r in results]),
            "rho_future_decayonly": agg([r["streams"][kind]["diagnostics"]["rho_future_decayonly"] for r in results]),
            "rho_future_write": agg([r["streams"][kind]["diagnostics"]["rho_future_write"] for r in results]),
            "rho_tau_drift": agg([r["streams"][kind]["diagnostics"]["rho_tau_drift"] for r in results]),
            "rho_tau_write": agg([r["streams"][kind]["diagnostics"]["rho_tau_write"] for r in results]),
            "rho_tau_innorm": agg([r["streams"][kind]["diagnostics"]["rho_tau_innorm"] for r in results]),
            "rho_tau_future": agg([r["streams"][kind]["diagnostics"]["rho_tau_future"] for r in results]),
            "rho_den_drift": agg([r["streams"][kind]["diagnostics"]["rho_den_drift"] for r in results]),
            "rho_den_innorm": agg([r["streams"][kind]["diagnostics"]["rho_den_innorm"] for r in results]),
            "rho_den_write": agg([r["streams"][kind]["diagnostics"]["rho_den_write"] for r in results]),
            "den_first10": agg([r["streams"][kind]["diagnostics"]["den_first10"] for r in results]),
            "den_last10": agg([r["streams"][kind]["diagnostics"]["den_last10"] for r in results]),
        } for kind in streams},
        "alpha_sensitivity": {
            name: {k: agg([r["alpha_sensitivity"][name][k] for r in results])
                   for k in ("rho_mixed_long", "rho_mixed_short",
                             "topm_mixed_long", "topm_mixed_short")}
            for name in ("write", "inn_norm", "drift", "nis", "drift_headmean", "decay_only")},
        "alpha_recall": {g: {name: agg([r["alpha_recall"][g][name] for r in results])
                             for name in ("drift", "inn_norm", "write", "nis")}
                         for g in ("mixed", "long", "short")},
        "microscope": {key: {stat: agg([r["microscope"][key][stat] for r in results])
                             for stat in results[0]["microscope"][key]}
                       for key in results[0]["microscope"]},
        "seeds": results,
    }

    with open(outdir / "results.json", "w") as fh:
        json.dump(summary, fh, indent=1)

    # flat CSV for the report
    with open(outdir / "recall_table.csv", "w") as fh:
        fh.write("criterion,stream,recall_all,recall_short,recall_med,recall_long,"
                 "rho_future,rho_position,early_share\n")
        for kind in streams:
            for name in crit_names:
                e = table[kind][name]
                fh.write(f"{name},{kind},"
                         f"{e['recall']['all']['mean']:.4f},"
                         f"{e['recall']['short']['mean']:.4f},"
                         f"{e['recall']['med']['mean']:.4f},"
                         f"{e['recall']['long']['mean']:.4f},"
                         f"{e['rho_future']['mean']:+.4f},"
                         f"{e['rho_position']['mean']:+.4f},"
                         f"{e['early_share']['mean']:.4f}\n")

    with open(outdir / "alpha_sensitivity.csv", "w") as fh:
        fh.write("criterion,rho_mixed_long,rho_mixed_short\n")
        for name, e in summary["alpha_sensitivity"].items():
            fh.write(f"{name},{e['rho_mixed_long']['mean']:.4f},{e['rho_mixed_short']['mean']:.4f}\n")

    make_figures(summary, outdir)
    print_table(summary)
    print(f"wrote {outdir}")


def make_figures(summary, outdir):
    table = summary["table"]
    crit_main = ["recency", "uniform", "write_b4", "inn_norm_b4", "drift_b4", "nis_b4"]
    crit_glob = ["write", "inn_norm", "drift", "nis"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), constrained_layout=True)
    panels = (("as deployed: 4 time buckets", crit_main),
              ("no bucketing (global top-M)", crit_glob))
    mats = []
    for label, crits in panels:
        mat = np.array([[table[k][c]["recall"]["all"]["mean"] for k in ("a", "b", "base")]
                        for c in crits])
        longmat = np.array([[table[k][c]["recall"]["long"]["mean"] for k in ("a", "b", "base")]
                            for c in crits])
        mats.append((mat, longmat))
    vmin = min(m.min() for m, _ in mats)
    vmax = max(m.max() for m, _ in mats)
    for ax, (label, crits), (mat, longmat) in zip(axes, panels, mats):
        im = ax.imshow(mat, cmap="YlGnBu", vmin=vmin, vmax=vmax)
        for i in range(len(crits)):
            for j in range(3):
                frac = (mat[i, j] - vmin) / (vmax - vmin)
                ax.text(j, i, f"{mat[i, j]:.2f}\n({longmat[i, j]:.2f})",
                        ha="center", va="center", fontsize=8,
                        color="white" if frac > 0.55 else "black")
        ax.set_xticks(range(3), ["(a)", "(b)", "clean"])
        ax.set_yticks(range(len(crits)), crits)
        ax.set_title(label, fontsize=10)
    fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.45, pad=0.08,
                 label="overall recall (all tiers)")
    fig.suptitle("Overall recall, all tiers (long-delay tier in parentheses), mean of seeds\n"
                 "right panel: a bucketed deployment form exists only for state-based criteria "
                 "(recency and uniform have none)", fontsize=9.5, linespacing=1.5)
    fig.savefig(outdir / "fig1_recall_heatmap.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), constrained_layout=True)
    x = np.arange(3)
    w = 0.19
    crits = ["write", "inn_norm", "drift", "nis"]
    for i, c in enumerate(crits):
        vals = [table[k][c]["rho_future"]["mean"] for k in ("a", "b", "base")]
        axes[0].bar(x + (i - 1.5) * w, vals, w, label=c)
        vals = [table[k][c]["rho_position"]["mean"] for k in ("a", "b", "base")]
        axes[1].bar(x + (i - 1.5) * w, vals, w, label=c)
    for i, (c, key) in enumerate((("drift", "rho_den_drift"),
                                  ("inn_norm", "rho_den_innorm"),
                                  ("write", "rho_den_write"))):
        vals = [summary["diagnostics"][k][key]["mean"] for k in ("a", "b", "base")]
        axes[2].bar(x + (i - 1) * 0.24, vals, 0.24, label=c)
    for ax, title in zip(axes, ("rho(score, chunk has a future query)",
                               "rho(score, arrival index)",
                               "rho(score, ||S_before||)")):
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(x, ["(a)", "(b)", "clean"])
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Rank agreement with future use, positional bias, and occupancy bias (global top-M)",
                 fontsize=11)
    fig.savefig(outdir / "fig2_spearman.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), constrained_layout=True)
    ax = axes[0]
    for c in ("recency", "uniform", "drift", "drift_b4"):
        ax.plot(np.linspace(0, 1, len(table["base"][c]["cum_budget"])),
                table["base"][c]["cum_budget"], label=c, lw=1.8)
    ax.plot([0, 1], [0, 1], "k--", lw=0.7, label="proportional")
    ax.set_title("budget vs arrival time (clean)", fontsize=9)
    ax.set_xlabel("arrival time (fraction of stream)")
    ax.set_ylabel("share of retained budget")
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3)

    classes = ["background", "event", "deferred", "distractor"]
    colors = {"background": "#bdbdbd", "event": "#4daf4a",
              "deferred": "#ff7f00", "distractor": "#e41a1c"}
    bars = ["recency", "uniform", "write", "inn_norm", "drift", "nis", "drift_b4"]
    for ax, kind in zip(axes[1:], ("a", "b")):
        bottom = np.zeros(len(bars))
        for cls in classes:
            vals = np.array([table[kind][b]["kept_classes"][cls]["mean"] for b in bars])
            if vals.max() == 0:
                continue
            ax.bar(range(len(bars)), vals, bottom=bottom, color=colors[cls], label=cls)
            bottom += vals
        ax.set_xticks(range(len(bars)), bars, rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("retained slots (of 16)")
        ax.set_title(f"({'a' if kind == 'a' else 'b'}) kept-slot composition", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.suptitle("Budget placement and what it is spent on (mean of seeds)", fontsize=11)
    fig.savefig(outdir / "fig3_budget_time.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    names = ["write", "inn_norm", "drift", "nis", "decay_only"]
    x = np.arange(len(names))
    for i, (key, lab) in enumerate((("rho_mixed_long", "mixed → all-long alpha"),
                                    ("rho_mixed_short", "mixed → all-short alpha"))):
        e = [summary["alpha_sensitivity"][n][key] for n in names]
        vals = np.array([v["mean"] for v in e])
        yerr = np.array([[v["mean"] - v["min"] for v in e],
                         [v["max"] - v["mean"] for v in e]])
        axes[0].bar(x + (i - 0.5) * 0.36, vals, 0.36, yerr=yerr, capsize=3, label=lab)
    axes[0].axhline(1.0, color="k", lw=0.6, ls="--")
    axes[0].set_xticks(x, names)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("rank correlation of chunk scores")
    axes[0].set_title("Same content, alpha distribution swapped", fontsize=10)
    axes[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.09),
                   ncol=2, frameon=False)
    axes[0].grid(axis="y", alpha=0.3)

    vals = [summary["microscope"][n]["ratio"]["mean"] for n in names]
    err_lo = [summary["microscope"][n]["ratio"]["mean"] - summary["microscope"][n]["ratio"]["min"] for n in names]
    err_hi = [summary["microscope"][n]["ratio"]["max"] - summary["microscope"][n]["ratio"]["mean"] for n in names]
    axes[1].bar(x, vals, 0.5, yerr=[err_lo, err_hi], capsize=4)
    axes[1].axhline(1.0, color="k", lw=0.6, ls="--")
    axes[1].set_xticks(x, names)
    axes[1].set_ylabel("score ratio: tau=0.95 / tau=0.05")
    axes[1].set_title("Texture toggled, content held fixed", fontsize=10)
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("What the gate does to each score (mean and seed range)", fontsize=11)
    fig.savefig(outdir / "fig4_gate_controls.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def print_table(summary):
    table = summary["table"]
    print("\nrecall (mean / min..max over seeds), percent")
    for kind in ("a", "b", "base"):
        print(f"\n[{kind}]")
        for name in (["recency", "uniform", "write", "inn_norm", "drift", "nis"]
                     + list(BUCKET_CRITERIA.values()) + ["drift_headmean"]):
            e = table[kind][name]["recall"]["all"]
            print(f"  {name:14s} all {100*e['mean']:5.1f}  "
                  f"[s {100*table[kind][name]['recall']['short']['mean']:4.1f} "
                  f"m {100*table[kind][name]['recall']['med']['mean']:4.1f} "
                  f"l {100*table[kind][name]['recall']['long']['mean']:4.1f}]"
                  f"  rho_fut {table[kind][name]['rho_future']['mean']:+.3f}"
                  f"  pos {table[kind][name]['rho_position']['mean']:+.3f}"
                  f"  kept { {c: round(v['mean'],1) for c,v in table[kind][name]['kept_classes'].items()} }")
        print(f"  belady ceiling {100*summary['oracle'][kind]['mean']:5.1f}")
    print("\nmicroscope: texture toggle (ratio high/low tau)")
    for n, e in summary["microscope"].items():
        print(f"  {n:12s} low {e['low_tau']['mean']:.3f} high {e['high_tau']['mean']:.3f}"
              f" ratio {e['ratio']['mean']:.3f} rho {e['rho_tau']['mean']:+.3f}")
    print("\nalpha sensitivity rho")
    for n, e in summary["alpha_sensitivity"].items():
        print(f"  {n:14s} rho {e['rho_mixed_long']['mean']:+.3f}/{e['rho_mixed_short']['mean']:+.3f}"
              f"  topM {e['topm_mixed_long']['mean']:.3f}/{e['topm_mixed_short']['mean']:.3f}")


if __name__ == "__main__":
    main()