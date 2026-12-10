"""Shared numpy helpers for the phase-B innovation probes."""
import numpy as np


def unit(x):
    return x / np.linalg.norm(x)


def rand_unit(rng, d):
    return unit(rng.standard_normal(d))


def delta_step(S, k, v, alpha, beta):
    """One token of the gated delta rule, Eq. (2) of DeltaS."""
    e = v - alpha * (S @ k)
    return alpha * S + beta * np.outer(e, k), e


def gram_step(P, k):
    """P <- (P^{-1} + k k^T)^{-1}, i.e. inverse of the running Gram."""
    Pk = P @ k
    return P - np.outer(Pk, Pk) / (1.0 + k @ Pk)


def spearman(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))


def auc(pos, neg):
    """P(score of a random positive > score of a random negative), no ties model."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    m, n = len(pos), len(neg)
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(m + n)
    ranks[order] = np.arange(1, m + n + 1)
    rpos = ranks[:m].sum()
    return float((rpos - m * (m + 1) / 2) / (m * n))