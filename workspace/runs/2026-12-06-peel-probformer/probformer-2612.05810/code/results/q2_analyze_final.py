"""Aggregate Q2 traces + arm means, emit figures + summary JSON."""
import json, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else 'code/probformer/q2_colab/out'
ASSETS = sys.argv[2] if len(sys.argv) > 2 else 'runs/2026-12-06-peel-probformer/assets'
SUMMARY_OUT = sys.argv[3] if len(sys.argv) > 3 else 'code/probformer/q2_colab/q2_summary.json'

calls = []
for f in sorted(glob.glob(f'{OUT_DIR}/trace_uncertainty_*.json')):
    d = json.load(open(f))
    for si, t in enumerate(d['trace']):
        if len(t) >= 2:
            var = np.array([e['var_mean'] for e in t])
            top10 = np.array([e['score_top10_share'] for e in t])
            sp = [e.get('spearman_vs_boundary') for e in t]
            sp = np.array([x for x in sp if x is not None])
            calls.append({
                'prompt': d['prompt'], 'pi': int(f.split('_')[-1].split('.')[0]), 'step': si,
                'n_blocks': len(t),
                'var_first': float(var[0]), 'var_last': float(var[-1]),
                'var_growth': float(var[-1] / max(var[0], 1e-12)),
                'top10_first': float(top10[0]), 'top10_last': float(top10[-1]),
                'spear_first': float(sp[0]) if len(sp) else None,
                'spear_last': float(sp[-1]) if len(sp) else None,
            })

growth = np.array([c['var_growth'] for c in calls])
sp_f = np.array([c['spear_first'] for c in calls if c['spear_first'] is not None])
sp_l = np.array([c['spear_last'] for c in calls if c['spear_last'] is not None])
t10_f = np.array([c['top10_first'] for c in calls])
t10_l = np.array([c['top10_last'] for c in calls])

agg = {
    'n_suffix_calls': len(calls),
    'var_growth': {'median': float(np.median(growth)),
                   'p10': float(np.percentile(growth, 10)),
                   'p90': float(np.percentile(growth, 90))},
    'spearman_vs_boundary': {'first_median': float(np.median(sp_f)),
                             'last_median': float(np.median(sp_l)),
                             'first_p10_p90': [float(np.percentile(sp_f, 10)), float(np.percentile(sp_f, 90))],
                             'last_p10_p90': [float(np.percentile(sp_l, 10)), float(np.percentile(sp_l, 90))]},
    'top10_share': {'first_median': float(np.median(t10_f)), 'last_median': float(np.median(t10_l))},
}
am = json.load(open(f'{OUT_DIR}/arm_means.json'))
summary = json.load(open(f'{OUT_DIR}/summary.json'))
per_prompt = {}
for r in summary:
    if 'clip_cos' in r:
        per_prompt.setdefault(r['pi'], {})[r['arm']] = r['clip_cos']
diffs = [v['uncertainty'] - v['random'] for v in per_prompt.values()]
agg['clip'] = {
    'arm_means': am,
    'per_prompt': {str(k): v for k, v in per_prompt.items()},
    'uncertainty_minus_random_per_prompt': [float(x) for x in diffs],
    'uncertainty_minus_random_mean': float(np.mean(diffs)),
    'uncertainty_minus_base_mean': float(np.mean([v['uncertainty'] - v['base'] for v in per_prompt.values()])),
    'random_minus_base_mean': float(np.mean([v['random'] - v['base'] for v in per_prompt.values()])),
}
json.dump({'agg': agg, 'calls': calls}, open(SUMMARY_OUT, 'w'), indent=1)

# figure 1: trace panel (use the prompt-0 step-0 trace as the exemplar + aggregate curves)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
ex = calls[0]
t = json.load(open(f'{OUT_DIR}/trace_uncertainty_{ex["pi"]:02d}.json'))['trace'][ex['step']]
blk = np.arange(len(t))
axes[0].semilogy(blk, [e['var_mean'] for e in t], 'o-', ms=3, color='#1f77b4')
axes[0].set_xlabel('block (from init block b)'); axes[0].set_ylabel('mean variance')
axes[0].set_title('variance grows ~10$^7$× through the suffix')
axes[1].plot(blk, [e.get('spearman_vs_boundary', np.nan) for e in t], 'o-', ms=3, color='#d62728')
axes[1].set_xlabel('block (from init block b)'); axes[1].set_ylabel('Spearman vs init-block ranking')
axes[1].set_ylim(0, 1)
axes[1].set_title('token ranking decorrelates from init')
axes[2].plot(blk, [e['score_top10_share'] for e in t], 'o-', ms=3, color='#2ca02c')
axes[2].axhline(0.1, ls='--', c='gray', lw=1)
axes[2].set_xlabel('block (from init block b)'); axes[2].set_ylabel('top-10% variance share')
axes[2].set_title('concentration doubles (uniform=0.1)')
for a in axes:
    a.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(f'{ASSETS}/probformer_q2_trace.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# figure 2: arm comparison
arms = ['base', 'random', 'uncertainty']
means = [am[a]['mean_clip_cos'] for a in arms]
fig, ax = plt.subplots(figsize=(5.6, 4.0))
bars = ax.bar(arms, means, color=['#7f7f7f', '#ff9896', '#1f77b4'], width=0.55)
for b, v in zip(bars, means):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f'{v:.3f}', ha='center', fontsize=10)
ax.set_ylabel('CLIP text-image cos (mean of 6 prompts)')
ax.set_ylim(0.28, 0.36)
ax.set_title('both refinement arms score below base;\nuncertainty ≈ random mask')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout()
fig.savefig(f'{ASSETS}/probformer_q2_arms.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print('agg:', json.dumps(agg, indent=1)[:1200])
