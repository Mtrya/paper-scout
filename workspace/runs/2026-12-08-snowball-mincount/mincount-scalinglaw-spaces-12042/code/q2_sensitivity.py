"""Q2 sensitivity arm: replace the (a,b,c) exponent triple in the blog's
inverted formula m* ~ N^(a/b) K^(-1/(bc)) and compare against the baseline
(1/2, 1, 2) that yields sqrt(N/K). Constant prefactors are unknown and
cancel in the ratio only if assumed equal -- stated as a caveat.

Also: read the Q1 flatness curve at each ratio to see which exponent errors
the sweet spot absorbs and which move the optimum for real.
"""
import json, math

res_q1 = json.load(open('code/mincount-probe/results_q1_sweep.json'))
res_q2 = json.load(open('code/mincount-probe/results_q2_realfit.json'))
N = res_q1['N']
K = 50000
a_fit = sum(res_q2['real']['a_per_m'].values()) / 4
b_fit = res_q2['real']['b_per_N'][str(N)]

def ratio(a, b, c):
    """m*(a,b,c) / m*(1/2,1,2), equal-prefactor assumption."""
    return N**(a / b - 0.5) * K**(-1 / (b * c) + 0.5)

cases = [
    ('基准（文章取值）', 0.5, 1, 2),
    ('纯 Zipf a=1', 1.0, 1, 2),
    ('实测 a,b（c=2）', a_fit, b_fit, 2),
    ('Heaps 型 c=1', 0.5, 1, 1),
    ('c=3', 0.5, 1, 3),
    ('自洽重构 D=mK（a=1,b=1）', 1.0, 1, 1),  # m ~ N^(a/(b+1)) K^(-1/(b+1)) = sqrt(N/K)
]
# self-consistent reconstruction has a DIFFERENT formula: m ~ N^(a/(b+1)) K^(-1/(b+1))
rows = []
for name, a, b, c in cases:
    if name.startswith('自洽'):
        r = N**(a / (b + 1) - 0.5) * K**(-1 / (b + 1) + 0.5)
    else:
        r = ratio(a, b, c)
    rows.append((name, a, b, c, r))
    print(f'{name:<22} (a={a:.3f}, b={b:.3f}, c={c}): m/m*_base = {r:,.1f}')

# read BPB penalty from the K=50000 sweep at the recommended deviation
k50 = [r for r in res_q1['results'] if r['K'] == 50000]
bpb_star = [r['eval_bpb'] for r in k50 if r['m'] == 34][0]
def bpb_at_ratio(r):
    m = 34 * r
    pts = sorted(k50, key=lambda x: abs(x['m'] - m))
    p = pts[0]
    return p['eval_bpb'], p['m'], 100 * (p['eval_bpb'] - bpb_star) / bpb_star

print('\nQ1 flatness readout (K=50000, m*=34, best BPB=%.5f):' % bpb_star)
for r in [0.25, 0.5, 1, 2, 4, 8]:
    bpb, m, pct = bpb_at_ratio(r)
    print(f'  m/m*={r:>4}: nearest probed m={m:>4}  BPB={bpb:.5f}  penalty={pct:+.2f}%')
json.dump(dict(a_fit=round(a_fit, 4), b_fit=round(b_fit, 4),
               cases=[dict(name=n, a=a, b=b, c=c, ratio=r) for n, a, b, c, r in rows]),
          open('code/mincount-probe/results_q2_sensitivity.json', 'w'), indent=1)
print('saved results_q2_sensitivity.json')
