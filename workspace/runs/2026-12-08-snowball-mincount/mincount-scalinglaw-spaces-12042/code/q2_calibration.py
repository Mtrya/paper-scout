"""Q2 calibration arm: strict Zipf s=1 synthetic corpus, independent counter
vs analytic ground truth D(m) = #{r: c_r >= m}, c_r = round(C/r) ~ N/r.

Pass criteria:
  1. counter D(m) matches analytic D(m) EXACTLY at every probe m;
  2. fitted b over the mid band ~ 1 (log D vs log m);
  3. fitted a (log D vs log N at fixed m, corpus fractions) ~ 1.
Seed fixed to 42; every number reproducible.
"""
import json
import numpy as np
import sys
sys.path.insert(0, 'code/mincount-probe')
from count_utils import ngram_count_histogram, D_of_m, loglog_slope

rng = np.random.default_rng(42)
V, C = 20_000, 250_000
frag = rng.integers(0x30, 0x7B, size=(V, 6), dtype=np.uint8)
assert len(np.unique(frag, axis=0)) == V, 'fragment collision'
frag_bytes = [f.tobytes() for f in frag]
c_r = np.maximum(1, np.round(C / np.arange(1, V + 1))).astype(np.int64)
units = np.repeat(np.arange(V), c_r)
rng.shuffle(units)
data = b'\n'.join(frag_bytes[i] for i in units) + b'\n'
N = len(data)
print(f'synthetic corpus: {N} bytes, T={len(units)} units, V={V}')

keys, counts = ngram_count_histogram(data, n=6, sep=0x0A)
print(f'distinct 6-grams (sep-filtered): {len(keys)}')

# --- 1. exact pointwise check against analytic D(m) ---
m_grid = sorted(set(int(m) for m in np.unique(np.logspace(0.7, 4.6, 24).astype(int)) if m >= 2))
D_meas = D_of_m(counts, m_grid)
D_theory = np.array([(c_r >= m).sum() for m in m_grid])
exact = np.array_equal(D_meas, D_theory)
print('exact pointwise match:', exact)
bad = [(m, int(a), int(b)) for m, a, b in zip(m_grid, D_meas, D_theory) if a != b][:5]
if bad:
    print('mismatches (m, measured, theory):', bad)

# --- 2. b over mid band ---
mid = [m for m in m_grid if 50 <= m <= 5000]
b_counter = loglog_slope(mid, D_of_m(counts, mid))
b_theory = loglog_slope(mid, [(c_r >= m).sum() for m in mid])
print(f'b fitted on counter D(m): {b_counter:.4f}; on analytic D(m): {b_theory:.4f}')

# --- 3. a over corpus fractions at fixed m ---
fracs = [1/8, 1/4, 1/2, 1]
m_a_grid = [10, 30, 100, 300, 1000]
a_fits = {}
for m in m_a_grid:
    Ds = []
    for f in fracs:
        sub = b'\n'.join(frag_bytes[i] for i in units[:int(len(units) * f)]) + b'\n'
        _, cnt = ngram_count_histogram(sub, n=6, sep=0x0A)
        Ds.append((cnt >= m).sum())
    a_fits[m] = loglog_slope([N * f for f in fracs], Ds)
    print(f'  m={m:>5}: a = {a_fits[m]:.4f}  (D: {Ds})')
a_mean = float(np.mean(list(a_fits.values())))

res = dict(seed=42, V=V, C=C, corpus_bytes=N, exact_match=bool(exact),
           b_counter=round(b_counter, 4), b_theory=round(b_theory, 4),
           a_per_m={str(k): round(v, 4) for k, v in a_fits.items()},
           a_mean=round(a_mean, 4),
           verdict=dict(exact=exact, b_ok=abs(b_counter - 1) < 0.03, a_ok=abs(a_mean - 1) < 0.03))
print('VERDICT:', res['verdict'])
json.dump(res, open('code/mincount-probe/results_q2_calibration.json', 'w'), indent=1)
