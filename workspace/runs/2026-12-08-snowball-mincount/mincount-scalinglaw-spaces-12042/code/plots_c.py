"""Fig C: measured sweet-spot flatness -- held-out BPB vs log2(m/m*)."""
import json, math, sys
sys.path.insert(0, 'code/mincount-probe')
from plot_font import plt

res = json.load(open('code/mincount-probe/results_q1_sweep.json'))
A_DIR = 'runs/2026-12-08-snowball-mincount/assets'

fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
styles = {50000: dict(color='#b5442d', marker='o', label='K=50 000（主扫，10 点）'),
          10000: dict(color='#2b8a4a', marker='s', label='K=10 000（3 点）'),
          200000: dict(color='#2b4a77', marker='^', label='K=200 000（3 点）')}
for K, st in styles.items():
    pts = [r for r in res['results'] if r['K'] == K]
    xs = [math.log2(r['m'] / r['m_over_mstar'] / (1 / r['m_over_mstar'])) for r in pts]  # = log2(m/m*)
    xs = [math.log2(r['m_over_mstar']) for r in pts]
    ys = [r['eval_bpb'] for r in pts]
    collapsed = [r['vocab'] < K for r in pts]
    ax.plot([x for x, c in zip(xs, collapsed) if not c], [y for y, c in zip(ys, collapsed) if not c],
            st['marker'] + '-', color=st['color'], lw=2.0, ms=7, label=st['label'])
    ax.plot([x for x, c in zip(xs, collapsed) if c], [y for y, c in zip(ys, collapsed) if c],
            'x', color=st['color'], ms=11, mew=2.5)

ax.axvline(0, color='#444444', lw=1.6, ls='--')
ax.axvspan(-1, 1, color='#f2c94c', alpha=0.25)
ax.text(0, ax.get_ylim()[0], ' ', fontsize=1)
ax.annotate('auto 公式 $m^{*}=\\sqrt{N/K}$\n三个 K 全部命中最低 BPB',
            xy=(0, 2.107), xytext=(-4.6, 2.045), fontsize=11,
            arrowprops=dict(arrowstyle='->', lw=1.4),
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', alpha=0.9))
ax.text(0.06, 2.24, '±2× 内 BPB 恶化 ≤1.3%\n±4× 内 ≤3.1%', fontsize=10.5, color='#7a5b00',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#fdf6dd', alpha=0.9))
ax.annotate('m=256：词表塌到 38 208\n（K=50 000 已不可达）', xy=(2.91, 2.259), xytext=(3.0, 2.19),
            fontsize=10, arrowprops=dict(arrowstyle='->', lw=1.2))
ax.annotate('m=68：词表塌到 118 647\n（K=200 000 已不可达）', xy=(2, 2.098), xytext=(2.35, 2.135),
            fontsize=10, arrowprops=dict(arrowstyle='->', lw=1.2))
ax.set_xlabel(r'$\log_2\,(m/m^{*})$（min_count 相对 auto 公式的偏移，2 的幂次）', fontsize=12)
ax.set_ylabel('留出集 BPB（越低越好）', fontsize=12)
ax.set_title('甜点平坦性实测（中文维基 56.7 MB 训练 / 6.3 MB 留出，BytePiece 0.9.2，order=6，校准开）',
             fontsize=12.5)
ax.grid(alpha=0.3)
ax.legend(fontsize=10.5, loc='upper left')
fig.tight_layout()
fig.savefig(f'{A_DIR}/mincount-figC-sweet-spot.png', bbox_inches='tight', facecolor='white')
print('fig C saved')
