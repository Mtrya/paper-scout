"""Shared numpy byte-n-gram counter for the mincount-scalinglaw thread probes.

D(N, m) = number of distinct byte n-grams whose occurrence count >= m.
A single counting pass yields the full count histogram, so any m can be
evaluated afterwards for free.
"""
import numpy as np


def ngram_count_histogram(data: bytes, n: int = 6, sep: int | None = None):
    """Return (keys, counts) over distinct byte n-grams.

    sep: if given, windows containing this byte value are dropped
    (used on synthetic corpora to exclude cross-fragment boundary windows).
    """
    a = np.frombuffer(data, dtype=np.uint8)
    if len(a) < n:
        return np.empty(0, np.uint64), np.empty(0, np.int64)
    w = np.lib.stride_tricks.sliding_window_view(a, n)
    if sep is not None:
        w = w[~(w == sep).any(axis=1)]
    packed = np.zeros(len(w), dtype=np.uint64)
    for i in range(n):
        packed = (packed << 8) | w[:, i].astype(np.uint64)
    return np.unique(packed, return_counts=True)


def D_of_m(counts, m_grid):
    """D(m) for each m in m_grid from a count histogram."""
    counts = np.asarray(counts)
    return np.array([(counts >= m).sum() for m in m_grid], dtype=np.int64)


def loglog_slope(x, y):
    """Least-squares slope of log(y) vs log(x)."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    return float(np.polyfit(lx, ly, 1)[0])
