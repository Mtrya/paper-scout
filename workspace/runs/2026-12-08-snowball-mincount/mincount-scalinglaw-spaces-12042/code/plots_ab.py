"""Fig A: causal-chain diagram N -> D -> K -> m*.
Fig B: Zipf truncation geometry (theory) + measured D(m) (real wiki + synthetic s=1).
"""
import json, sys
sys.path.insert(0, 'code/mincount-probe')
from plot_font import plt
import numpy as np

A_DIR = 'runs/2026-12-08-snowball-mincount/assets'

# ---------------- Fig A: causal chain ----------------
fig, ax = plt.subplots(figsize=(12.5, 4.6), dpi=200)
ax.set_xlim(0, 12.5); ax.set_ylim(0, 4.6); ax.axis('off')

boxes = [
    (0.4, 2.5, 2.3, 1.15, '语料\n$N$（UTF-8 字节）'),
    (3.1, 2.5, 2.7, 1.15, 'n-gram 计数 (BNLM)\n阈值 $m$ 截断（单字豁免）'),
    (6.2, 2.5, 2.2, 1.15, '存活 n-gram 数 $D$'),
    (8.8, 2.5, 3.3, 1.15, '预切分 + 候选组合 + 剪枝\n→ 目标词表 $K$'),
]
for x, y, w, h, label in boxes:
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=True, facecolor='#eef3fb',
                               edgecolor='#2b4a77', lw=1.6, zorder=2))
    ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=11.5, zorder=3)
for x0, x1 in [(2.7, 3.1), (5.8, 6.2), (8.4, 8.8)]:
    ax.annotate('', xy=(x1, 3.075), xytext=(x0, 3.075),
                arrowprops=dict(arrowstyle='-|>', lw=2.2, color='#b5442d'), zorder=1)

ax.text(4.45, 4.05, r'假设 1（截断存活律）：$D \propto N^{a} m^{-b}$',
        ha='center', fontsize=12, color='#2b4a77')
ax.text(10.45, 4.05, r'假设 2（词表律）：$K \propto D^{c}$',
        ha='center', fontsize=12, color='#2b4a77')
ax.text(6.25, 1.85, r'联立反解：$m^{*} \propto N^{a/b} K^{-1/(bc)}$；'
        r'取 $a=\frac{1}{2},\ b=1,\ c=2\ \Rightarrow\ m^{*} \approx \sqrt{N/K}$',
        ha='center', fontsize=13, color='#b5442d')
ax.text(6.25, 0.95, r'BytePiece 0.9.2 实现（_core.cpp:2497）：'
        r'$m^{*} = \mathrm{round}\,(\,\max\,(2,\ \sqrt{N/K})\,)$'
        '\n' r'$N$ = 语料字节总数；$K$ = 扣除保留 token 后的目标词表（多阶段取最大）',
        ha='center', fontsize=11, color='#333333',
        bbox=dict(boxstyle='round,pad=0.45', facecolor='#f7f4ec', edgecolor='#999999'))
fig.tight_layout()
fig.savefig(f'{A_DIR}/mincount-figA-causal-chain.png', bbox_inches='tight', facecolor='white')
plt.close(fig)

# ---------------- Fig B: Zipf truncation geometry + measured D(m) ----------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.5, 4.9), dpi=200)

# left: pure theory
A0 = 1e6
r = np.logspace(0, 5, 200)
cr = A0 / r
m_th = 300
axL.loglog(r, cr, lw=2.4, color='#2b4a77', label=r'Zipf 律：$c_r = A/r$（$s=1$）')
axL.axhline(m_th, color='#b5442d', lw=2.0, ls='--', label=r'截断阈值 $m$')
r_star = A0 / m_th
axL.axvspan(1, r_star, color='#f2c94c', alpha=0.30)
axL.annotate('存活区：$D(m) = A/m$\n（$N$ 增大 → 直线上移 → $D\\propto N$；\n'
             '$m$ 增大 → 阈值上移 → $D\\propto 1/m$）',
             xy=(2.2, 2.2e4), fontsize=10.5, ha='left',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='white', alpha=0.85))
axL.set_xlabel('秩 $r$（按计数从大到小）', fontsize=11.5)
axL.set_ylabel('n-gram 出现次数 $c_r$', fontsize=11.5)
axL.set_title('Zipf 截断几何（理论）：$b=1$ 的来源', fontsize=12.5)
axL.legend(fontsize=10, loc='upper right')
axL.set_ylim(1, 3e6)

# right: measured D(m)
res = json.load(open('code/mincount-probe/results_q2_realfit.json'))
curve = res['real']['D_curves']['56681098']
ms = np.array([float(k) for k in curve]); Ds = np.array([float(v) for v in curve.values()])
axR.loglog(ms, Ds, 'o-', lw=2.0, ms=5, color='#b5442d', label='真实语料（中文维基 56.7 MB，6-gram）')
syn = res['synthetic']['1.0']['D']
ms2 = np.array([float(k) for k in syn]); Ds2 = np.array([float(v) for v in syn.values()])
axR.loglog(ms2, Ds2, 's--', lw=1.8, ms=5, color='#2b8a4a', label='合成 Zipf $s=1$（词级采样）')
ref = Ds[3] * (ms[3] / ms) ** 1.0
axR.loglog(ms, ref, ':', lw=1.8, color='#888888', label=r'斜率 $-1$ 参考线（$b=1$）')
axR.set_xlabel('截断阈值 $m$（出现次数下限）', fontsize=11.5)
axR.set_ylabel('存活 n-gram 数 $D(m)$', fontsize=11.5)
axR.set_title(r'实测 $D(m)$：斜率 $\approx -1$（$b\approx 1$）', fontsize=12.5)
axR.legend(fontsize=10, loc='lower left')
axR.grid(alpha=0.25, which='both')

fig.tight_layout()
fig.savefig(f'{A_DIR}/mincount-figB-zipf-truncation.png', bbox_inches='tight', facecolor='white')
plt.close(fig)
print('figs A/B saved')
