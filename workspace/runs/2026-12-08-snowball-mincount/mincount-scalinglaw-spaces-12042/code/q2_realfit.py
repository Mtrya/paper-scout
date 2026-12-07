"""Q2 real-fit arm v2.

Fixes vs v1:
- a is fitted on INDEPENDENT random article-block samples (not nested
  prefixes), matching the 'collect more data' reading of the scaling law;
- synthetic fragments are 6 bytes so that n=6 windows exist inside fragments;
- slope signs handled once: loglog_slope returns d log D / d log x, so
  b = -slope(m) and a = +slope(N).
"""
import json, sys
import numpy as np
sys.path.insert(0, 'code/mincount-probe')
from count_utils import ngram_count_histogram, D_of_m, loglog_slope

train = open('code/mincount-data/train.txt', 'rb').read()
N_total = len(train)
m_grid = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]

# --- independent samples: split into 128 blocks, draw {8,16,32,64,128} ---
rng = np.random.default_rng(42)
n_blocks = 128
bounds = np.linspace(0, N_total, n_blocks + 1, dtype=int)
draws = [8, 16, 32, 64, 128]
rows = []
for k in draws:
    sel = rng.choice(n_blocks, size=k, replace=False)
    data = b''.join(train[bounds[i]:bounds[i + 1]] for i in sorted(sel))
    keys, counts = ngram_count_histogram(data, n=6)
    D = D_of_m(counts, m_grid)
    fit_m = [m for m, d in zip(m_grid, D) if 16 <= m <= 1024 and d >= 50]
    b = -loglog_slope(fit_m, [D[m_grid.index(m)] for m in fit_m])
    rows.append(dict(nblocks=k, N=len(data),
                     D=dict(zip(map(str, m_grid), map(int, D))),
                     b_fit=round(b, 4), fit_band=[min(fit_m), max(fit_m)]))
    print(f'k={k:>3} blocks, N={len(data):>10}: b = {b:.4f} (band {min(fit_m)}-{max(fit_m)}), '
          f'D(16)={D[m_grid.index(16)]}, D(256)={D[m_grid.index(256)]}, D(1024)={D[m_grid.index(1024)]}')

a_fits = {}
for m in [16, 64, 256, 1024]:
    Ds = [float(r['D'][str(m)]) for r in rows]
    a_fits[str(m)] = round(loglog_slope([r['N'] for r in rows], Ds), 4)
    print(f'a at fixed m={m}: {a_fits[str(m)]}')

# --- synthetic token-level Zipf, fragments 6 bytes, s in {0.8,1.0,1.2} ---
synth = {}
for s in [0.8, 1.0, 1.2]:
    rng2 = np.random.default_rng(42)
    Vp, T = 50_000, 2_000_000
    frag = rng2.integers(0x30, 0x7B, size=(Vp, 6), dtype=np.uint8)
    fb = [f.tobytes() for f in frag]
    p = np.arange(1, Vp + 1, dtype=float) ** (-s)
    p /= p.sum()
    idx = np.searchsorted(np.cumsum(p), rng2.random(T))
    data = b' '.join(fb[i] for i in idx)
    _, cnt = ngram_count_histogram(data, n=6, sep=0x20)
    ms = [2, 4, 8, 16, 32, 64, 128, 256]
    D = D_of_m(cnt, ms)
    fit_m = [m for m, d in zip(ms, D) if 4 <= m <= 128 and d >= 30]
    b = -loglog_slope(fit_m, [D[ms.index(m)] for m in fit_m])
    synth[str(s)] = dict(b_fit=round(b, 4), fit_band=[min(fit_m), max(fit_m)],
                         D=dict(zip(map(str, ms), map(int, D))))
    print(f'synthetic s={s}: b = {b:.4f} (band {min(fit_m)}-{max(fit_m)}), D(4)={D[ms.index(4)]}, D(64)={D[ms.index(64)]}')

res = dict(n=6, seed=42, sampling='independent 128-block draws',
           real=dict(N_sizes=[r['N'] for r in rows],
                     b_per_N={str(r['N']): r['b_fit'] for r in rows},
                     a_per_m=a_fits,
                     D_curves={str(r['N']): r['D'] for r in rows}),
           synthetic=synth,
           reference=dict(algorithm_md_N_exp='0.49-0.51 (direct BPB fit of m*)',
                          algorithm_md_K_exp='-0.44..-0.65',
                          blog_claim='b~1 from Zipf s=1; a usually >1/2 but set to 1/2'))
json.dump(res, open('code/mincount-probe/results_q2_realfit.json', 'w'), indent=1)
print('saved results_q2_realfit.json')
