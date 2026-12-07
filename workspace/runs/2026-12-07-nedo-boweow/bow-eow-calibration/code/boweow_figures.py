#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BOW/EOW 线程绘图：3 张结果图 + 3 张讲解示意图（中文标注，Noto Sans CJK）。

运行: code/boweow/.venv/bin/python boweow_figures.py
输入: 同目录 boweow_results.json（由 boweow_probe.py 生成）
输出: runs/2026-12-07-nedo-boweow/assets/boweow_fig_*.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

plt.rcParams['font.sans-serif'] = ['Noto Sans CJK SC']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Noto Sans CJK SC'
plt.rcParams['mathtext.it'] = 'Noto Sans CJK SC'
plt.rcParams['mathtext.bf'] = 'Noto Sans CJK SC'

BASE = 'runs/2026-12-07-nedo-boweow'
CODE = os.path.join(BASE, 'bow-eow-calibration', 'code')
ASSETS = os.path.join(BASE, 'assets')
os.makedirs(ASSETS, exist_ok=True)

with open(os.path.join(CODE, 'boweow_results.json'), encoding='utf-8') as f:
    R = json.load(f)

BLUE, ORANGE, GRAY, GREEN, RED = '#4C78A8', '#F58518', '#B8B8B8', '#54A24B', '#E45756'


def save(fig, name):
    fig.savefig(os.path.join(ASSETS, name), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('saved', name)


# ---------- 图 1: 消融对比 ----------
def fig_ablation():
    arms = ['classic', 'bow_only', 'eow_only', 'full', 'polluted_V0', 'upper_true_vocab']
    labels = ['经典 BNLM\n(无校准)', '仅 BOW', '仅 EOW', 'BOW+EOW\n(完整校准)', '污染 V0\n(错误块×3)', '真词表校准\n(上限)']
    colors = [GRAY, '#A8C7E8', '#F7C08A', BLUE, '#D4A5C9', GREEN]
    bf = [R['arms'][a]['boundary']['f1'] for a in arms]
    wf = [R['arms'][a]['word']['f1'] for a in arms]
    ml = [R['arms'][a]['mean_word_len'] for a in arms]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = range(len(arms))
    b1 = ax1.bar([i - 0.2 for i in x], bf, 0.38, color=colors, label='边界 F1')
    b2 = ax1.bar([i + 0.2 for i in x], wf, 0.38, color=colors, alpha=0.55, hatch='//', label='词级 F1')
    for b in list(b1) + list(b2):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                 f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel('F1')
    ax1.set_title('校准消融：边界 / 词级 F1（合成语料, n=3）')
    ax1.legend(fontsize=9, loc='upper left')
    ax2.bar(x, ml, 0.55, color=colors)
    ax2.axhline(R['corpus']['true_mean_word_len'], color=RED, ls='--', lw=1.2,
                label=f"真值平均词长 {R['corpus']['true_mean_word_len']:.2f}")
    for i, v in enumerate(ml):
        ax2.text(i, v + 0.06, f'{v:.2f}', ha='center', fontsize=9)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel('平均词长（字）')
    ax2.set_title('平均词长：越接近真值越好')
    ax2.legend(fontsize=9)
    save(fig, 'boweow_fig_ablation.png')


# ---------- 图 2: λ 温度插值 ----------
def fig_lambda():
    lams = [0, 0.25, 0.5, 1, 2]
    keys = ['0', '0.25', '0.5', '1', '2']
    bf = [R['lambda_sweep'][k]['boundary']['f1'] for k in keys]
    wf = [R['lambda_sweep'][k]['word']['f1'] for k in keys]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(lams, bf, 'o-', color=BLUE, label='边界 F1')
    ax.plot(lams, wf, 's-', color=ORANGE, label='词级 F1')
    ax.axhline(R['arms']['classic']['boundary']['f1'], color=GRAY, ls=':', lw=1.2,
               label='经典 BNLM 边界 F1')
    ax.axvline(1.0, color=GREEN, ls='--', lw=1.0)
    ax.annotate('λ=0：q≡0.5（EOW 因子失效\n= 仅 BOW 臂）', xy=(0, bf[0]), xytext=(0.08, 0.60),
                fontsize=8.5, color='#444444')
    ax.annotate('λ=1：完整校准', xy=(1, bf[3]), xytext=(1.08, 0.64), fontsize=8.5, color=GREEN)
    for xx, yy in zip(lams, bf):
        ax.text(xx, yy + 0.012, f'{yy:.3f}', ha='center', fontsize=8, color=BLUE)
    ax.set_xlabel('λ（q 的温度插值：q_λ = σ(λ·logit q)；λ=1 为学到的 q）')
    ax.set_ylabel('F1')
    ax.set_title('EOW 强度扫描：边界 F1 随 λ 单调上升；词级 F1 在小 λ 即回落（q 被粘连 V0 稀释）')
    ax.legend(fontsize=9)
    save(fig, 'boweow_fig_lambda.png')


# ---------- 图 3: 先粗后精迭代 ----------
def fig_iteration():
    rounds = [m['round'] for m in R['iteration']]
    bf = [m['boundary']['f1'] for m in R['iteration']]
    qde = [m['q_de'] for m in R['iteration']]
    qhen = [m['q_hen'] for m in R['iteration']]
    qbj = [m['q_beijing'] for m in R['iteration']]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax2 = ax.twinx()
    l1, = ax.plot(rounds, bf, 'o-', color=BLUE, lw=2, label='边界 F1（左轴）')
    l2, = ax2.plot(rounds, qde, '^-', color=RED, label='q((的,))（右轴）')
    l3, = ax2.plot(rounds, qhen, 's--', color=ORANGE, label='q((很,))（右轴）')
    l4, = ax2.plot(rounds, qbj, 'v--', color=GREEN, label='q((北京,))（右轴）')
    ax.axhline(R['arms']['classic']['boundary']['f1'], color=GRAY, ls=':', lw=1.2)
    ax.axhline(R['arms']['upper_true_vocab']['boundary']['f1'], color=GREEN, ls=':', lw=1.2)
    ax.text(rounds[0], R['arms']['upper_true_vocab']['boundary']['f1'] + 0.004,
            '真词表校准上限 0.995', fontsize=8.5, color=GREEN)
    ax.text(rounds[0], R['arms']['classic']['boundary']['f1'] + 0.004,
            '经典 BNLM 0.516', fontsize=8.5, color='#666666')
    ax.set_xlabel('先粗后精迭代轮次（第 1 轮 = 完整校准臂）')
    ax.set_ylabel('边界 F1')
    ax2.set_ylabel('EOW 概率 q（真值：的≈1.0, 很≈1.0, 北京≈0.64）')
    ax.set_ylim(0.45, 1.02)
    ax2.set_ylim(0, 1.0)
    ax.set_title('迭代校准：总体 F1 微升后平台化，但高频功能字的 q 被粘连自增强压低')
    lines = [l1, l2, l3, l4]
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.5, loc='center right')
    save(fig, 'boweow_fig_iteration.png')


# ---------- 图 4: 2n 组合标签折叠进 n×n 转移矩阵 ----------
def fig_matrix_fold():
    n = 4
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.set_xlim(-0.6, n + 1.1)
    ax.set_ylim(-1.35, n + 0.6)
    for u in range(n):
        for v in range(n):
            cont = (v == min(u + 1, n - 1))
            cut = (v == 0)
            xx, yy = v, n - 1 - u
            if cont:
                ax.add_patch(Rectangle((xx - 0.5, yy - 0.5), 1, 1, facecolor=BLUE, alpha=0.85))
                ax.text(xx, yy, f'1−q\n(h_u)', ha='center', va='center', color='white', fontsize=11)
            elif cut:
                ax.add_patch(Rectangle((xx - 0.5, yy - 0.5), 1, 1, facecolor=ORANGE, alpha=0.9))
                ax.text(xx, yy, 'q\n(h_u)', ha='center', va='center', color='white', fontsize=11)
            else:
                ax.add_patch(Rectangle((xx - 0.5, yy - 0.5), 1, 1, facecolor='#EFEFEF'))
                ax.text(xx, yy, '−∞', ha='center', va='center', color='#999999', fontsize=11)
    for u in range(n):
        ax.text(-0.75, n - 1 - u, f'u={u}', ha='right', va='center', fontsize=10)
        tag = '词内第 %d 字' % (u + 1) if u < n - 1 else '第 ≥%d 字' % n
        ax.text(n + 0.15, n - 1 - u, tag, ha='left', va='center', fontsize=9, color='#555555')
    for v in range(n):
        ax.text(v, n - 0.35, f'v={v}', ha='center', va='bottom', fontsize=10)
    ax.text(0, -1.15, 'v=0 列：结束当前词、开新词（切刀，EOW 概率 q）', ha='center', fontsize=9, color=ORANGE)
    ax.text(n - 0.5, n + 0.42, '对角/自环：延续当前词（1−q）', ha='center', fontsize=9, color=BLUE)
    ax.set_title('2n 个组合标签（词内位置 × 是否词尾）恰好折叠进 n×n 转移矩阵的 2n 个非零格\n'
                 '经典 BNLM 该 2n 格恒为 1（0/1 矩阵）；边界校准后变为上下文相关的 q / 1−q（Viterbi 框架不变）',
                 fontsize=10.5)
    ax.set_aspect('equal')
    ax.axis('off')
    save(fig, 'boweow_fig_matrix_fold.png')


# ---------- 图 5: 空位标注 ↔ BMES ----------
def fig_bmes():
    chars = '北京大学'
    d = [1, 0, 0, 0, 1]
    pairs = [(d[i], d[i + 1]) for i in range(len(chars))]
    bmes = {(1, 0): 'B', (0, 0): 'M', (0, 1): 'E', (1, 1): 'S'}
    names = {'B': 'Begin 词首', 'M': 'Middle 词中', 'E': 'End 词尾', 'S': 'Single 单字词'}
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    ax.set_xlim(-0.8, len(chars) + 0.9)
    ax.set_ylim(-1.15, 2.6)
    for i, ch in enumerate(chars):
        ax.add_patch(Rectangle((i - 0.42, 1.15), 0.84, 0.84, facecolor='#EAF1F8', edgecolor=BLUE, lw=1.5))
        ax.text(i, 1.57, ch, ha='center', va='center', fontsize=20)
        ax.text(i, 0.82, f'c{i+1}', ha='center', va='center', fontsize=9, color='#666666')
    for i, dv in enumerate(d):
        x = i - 0.5
        ax.plot([x, x], [0.35, 0.75], color='#999999', lw=1)
        ax.add_patch(Rectangle((x - 0.19, -0.12), 0.38, 0.44, facecolor='white',
                               edgecolor=RED if dv else GRAY, lw=1.4))
        ax.text(x, 0.1, str(dv), ha='center', va='center', fontsize=12,
                color=RED if dv else '#777777')
        ax.text(x, 0.42, f'd{i}', ha='center', va='bottom', fontsize=8.5, color='#666666')
    for i, pr in enumerate(pairs):
        code = bmes[pr]
        ax.add_patch(Rectangle((i - 0.42, -0.98), 0.84, 0.6,
                               facecolor='#FDF2E4' if code in 'BE' else '#F5F5F5',
                               edgecolor=ORANGE if code in 'BE' else '#AAAAAA', lw=1.4))
        ax.text(i, -0.68, f'{code} {pr}', ha='center', va='center', fontsize=11)
        ax.text(i, -1.12, names[code], ha='center', va='top', fontsize=8, color='#555555')
        ax.plot([i, i], [-0.38, -0.3], color='#CCCCCC', lw=1)
    ax.text(-0.75, 1.9, r'空位标注 $(d_0,\ldots,d_k)=(1,0,\ldots,0,1)$ ⇔ 独立成词；逐对标签即经典 BMES 字标注', fontsize=10)
    ax.set_title(r'“子串 $c_1\cdots c_k$ 独立成词”的边界事件 = BMES 标注序列（例：北京大学）', fontsize=12)
    ax.axis('off')
    save(fig, 'boweow_fig_bmes.png')


# ---------- 图 6: 切/不切双因子天平 ----------
def fig_balance():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, mode in zip(axes, ['old', 'new']):
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-1.7, 2.5)
        tilt = 0.16 if mode == 'old' else -0.13
        # 支点
        ax.add_patch(Polygon([(-0.28, -0.55), (0.28, -0.55), (0, 0.0)], facecolor='#888888'))
        # 横梁
        ax.plot([-2.4, 2.4], [tilt * 2.4, -tilt * 2.4], color='#555555', lw=5, solid_capstyle='round')
        # 左盘：切开
        ax.plot([-2.4, -2.4], [tilt * 2.4 - 0.06, tilt * 2.4 - 0.42], color='#555555', lw=2)
        ax.add_patch(Rectangle((-3.05, tilt * 2.4 - 0.98), 1.3, 0.56,
                               facecolor='#FDEBDD' if mode == 'new' else '#F5F5F5',
                               edgecolor=ORANGE if mode == 'new' else '#999999', lw=1.6))
        # 右盘：不切
        ax.plot([2.4, 2.4], [-tilt * 2.4 - 0.06, -tilt * 2.4 - 0.42], color='#555555', lw=2)
        ax.add_patch(Rectangle((1.75, -tilt * 2.4 - 0.98), 1.3, 0.56,
                               facecolor='#EAF1F8', edgecolor=BLUE, lw=1.6))
        ax.text(-2.4, tilt * 2.4 - 0.7, '切开', ha='center', va='center', fontsize=12)
        ax.text(2.4, -tilt * 2.4 - 0.7, '不切', ha='center', va='center', fontsize=12)
        if mode == 'old':
            ax.text(0, 1.62, '无校准：', ha='center', fontsize=12)
            ax.text(0, 1.18, r'$S_切/S_不切 = P(c_{k+1})\,/\,P(c_{k+1}|c_1..c_k)$', ha='center', fontsize=12)
            ax.text(0, 0.62, '语言上下文少有无关联 → 比值通常 <1 → 系统性粘连，\n只能靠 min_count 硬剪枝断开',
                    ha='center', fontsize=9.5, color='#8A4B08')
            ax.text(-2.4, tilt * 2.4 - 1.35, '$P(c_{k+1})$', ha='center', fontsize=10)
            ax.text(2.4, -tilt * 2.4 - 1.35, '$P(c_{k+1}|h)$', ha='center', fontsize=10)
        else:
            ax.text(0, 1.62, '边界校准后：', ha='center', fontsize=12)
            ax.text(0, 1.14, r'$S_切/S_不切 = [\,P(c_{k+1}|bow)/P(c_{k+1}|h)\,] \times [\,q(h)/(1-q(h))\,]$',
                    ha='center', fontsize=11.5)
            ax.text(-1.45, 0.86, '词首因子', ha='center', fontsize=9.5, color=ORANGE)
            ax.text(1.45, 0.86, '词尾因子', ha='center', fontsize=9.5, color=ORANGE)
            ax.text(0, 0.5, '两个因子都 >1 时切分倾向被抬高：\nc_{k+1} 有多像词首 × c_k 处有多像词尾',
                    ha='center', fontsize=9.5, color='#8A4B08')
            ax.text(-2.4, tilt * 2.4 - 1.35, '$p_{bow}(c_{k+1})\\cdot q(h)$', ha='center', fontsize=10)
            ax.text(2.4, -tilt * 2.4 - 1.35, '$p(c_{k+1}|h)\\cdot(1-q(h))$', ha='center', fontsize=10)
        ax.set_title('倾向于粘连' if mode == 'old' else '倾向被纠回', fontsize=11)
        ax.axis('off')
    fig.suptitle(r'切/不切的局部得分天平（$h=c_1\cdots c_k$ 为当前词；$q(h)=P(\mathrm{EOW}\,|\,h)$）', fontsize=12.5, y=1.02)
    save(fig, 'boweow_fig_balance.png')


if __name__ == '__main__':
    fig_ablation()
    fig_lambda()
    fig_iteration()
    fig_matrix_fold()
    fig_bmes()
    fig_balance()
    print('all figures done ->', ASSETS)
