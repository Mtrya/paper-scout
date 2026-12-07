"""Draw the Q1/Q2 probe-result figure for the SnowBall thread report.

Panel A: how applicability conditions flow through the host (Q1 field audit).
Panel B: privileged-smuggling vectors vs the five information gates (Q2).

Run: code/snowball-probe/.venv/bin/python draw_probe_figure.py
Output: runs/2026-12-08-snowball-mincount/assets/snowball-fig3-probe-results.png
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams['font.family'] = ['Noto Sans CJK TC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

GREEN = '#2e7d32'
RED = '#c62828'
GRAY = '#9e9e9e'
LIGHT = '#f5f5f5'

fig = plt.figure(figsize=(15.5, 11.6))
gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.2], hspace=0.30,
                      left=0.035, right=0.965, top=0.90, bottom=0.075)

# ---------------- Panel A: Q1 condition handling ----------------
axA = fig.add_subplot(gs[0])
axA.set_xlim(0, 10); axA.set_ylim(0, 10); axA.axis('off')
axA.text(5, 9.55, 'A · 适用条件在 host 侧的机械处理（Q1 字段审计，无 VLM 参与跑通真实读路径）',
         ha='center', va='top', fontsize=15, fontweight='bold')

rows_a = [
    ('知识层 · 声明条件不合\n（如条目 arm=left，当前 arm=right）',
     '只标 unknown_conditions + different_descriptions\n（match_declared / unknown，永不产生"differ"）',
     '否——default_eligible 保持 True'),
    ('知识层 · 结构依赖 pin 变化\n（execution e1→e2 等身份不一致）',
     'changed_dependencies=[...] 明确列出',
     '是——default_eligible=False'),
    ('知识层 · 反例/争议/假设强度',
     'counter_cases、counter_sources（含作者理由与\nadded_with_unchanged_statement）、source_contested',
     '是——default_eligible=False'),
    ('案例层 · body/attachment pin 变化',
     'body_and_binding_comparison={body: differ}\n→ category 从 conditional_candidate 降为 analogy',
     '否——只降级可比性标注'),
    ('规划臂范围 · 显式单臂前提冲突\n（planner 拒路后的内部检索）',
     'planning_arm_review 标注 + 排序垫底',
     '是——唯一由"条件"触发的硬降级'),
]
y = 8.3
for name, behavior, hard in rows_a:
    axA.add_patch(FancyBboxPatch((0.15, y - 1.22), 9.7, 1.36,
                                 boxstyle='round,pad=0.06', linewidth=1.0,
                                 edgecolor='#b0bec5', facecolor=LIGHT))
    axA.text(0.45, y - 0.26, name, fontsize=10.5, fontweight='bold', va='center')
    axA.text(3.05, y - 0.52, behavior, fontsize=9.3, va='center')
    color = RED if hard.startswith('是') else GREEN
    axA.text(8.35, y - 0.58, ('硬降级' if hard.startswith('是') else '不硬降级'),
             fontsize=11, fontweight='bold', color=color, va='center')
    axA.text(8.35, y - 0.98, hard.split('——')[1] if '——' in hard else '',
             fontsize=7.6, color='#555555', va='center')
    y -= 1.52
axA.text(5, 0.42, '结论：host 只做"声明对声明"的一致性标注与结构身份核对；'
                  '物理适用性裁决完全留给执行 VLM——条件是咨询信息，不是数据库过滤器。',
         ha='center', fontsize=11.5, fontweight='bold', color=GREEN)

# ---------------- Panel B: Q2 gate matrix ----------------
axB = fig.add_subplot(gs[1])
axB.set_xlim(0, 10); axB.set_ylim(0, 10); axB.axis('off')
axB.text(5, 9.7, 'B · 特权信息走私向量 × 五道信息闸门（Q2 反事实探针，端到端实测）',
         ha='center', va='top', fontsize=15, fontweight='bold')

vectors = [
    ('"official_success":true\n（引号相邻型，经 JSON 转义）', [None, 1, 1, 0, None, 'NO']),
    ('task_outcome=success\n（词表缺口，无引号）',              [None, 1, 1, 1, 1, 'YES']),
    ('official outcome is success\n（值集缺 success）',         [None, 1, 1, 1, 1, 'YES']),
    ('remaining env steps: 42\n（短语变体）',                   [None, 1, 1, 1, 1, 'YES']),
    ('physics_step=22\n（官方否认单已覆盖）',                   [None, 0, 0, 0, None, 'NO']),
]
headers = ['Gate0\n证据准入\n(visibility)', 'Gate1\n案例提交\n(submit)', 'Gate2\n知识发布\n(publish)',
           'Gate3\n读取可见性\n(visible_knowledge)', 'Gate4\n投影剥离\n(model_view)',
           '端到端\n可达模型?']
col_x = [1.55, 3.05, 4.55, 6.05, 7.55, 8.95]
hx = 0.35
for i, h in enumerate(headers):
    axB.text(col_x[i], 8.28, h, ha='center', va='center', fontsize=9.6, fontweight='bold')
yy = 7.1
for label, cells in vectors:
    axB.text(hx, yy, label, fontsize=9.6, va='center')
    for i, cell in enumerate(cells[:5]):
        if cell is None:
            face, txt = '#eceff1', '—'
        elif cell == 1:
            face, txt = '#ffcdd2', '放行'
        else:
            face, txt = '#c8e6c9', '拦截'
        axB.add_patch(FancyBboxPatch((col_x[i] - 0.62, yy - 0.40), 1.24, 0.80,
                                     boxstyle='round,pad=0.03', linewidth=0.8,
                                     edgecolor='#90a4ae', facecolor=face))
        axB.text(col_x[i], yy, txt, ha='center', va='center', fontsize=9.6,
                 fontweight='bold', color='#333333')
    final = cells[5]
    face = '#ffcdd2' if final == 'YES' else '#c8e6c9'
    axB.add_patch(FancyBboxPatch((col_x[5] - 0.62, yy - 0.40), 1.24, 0.80,
                                 boxstyle='round,pad=0.03', linewidth=1.6,
                                 edgecolor='#37474f', facecolor=face))
    axB.text(col_x[5], yy, final, ha='center', va='center', fontsize=10.5, fontweight='bold')
    yy -= 1.18
fig.text(0.5, 0.052,
         'Gate0：MemoryStore._register 拒绝 private 可见性事件（"Private evaluation is not eligible memory evidence"）    '
         'Gate1/2：cases.py:127 与 knowledge_publication.py:52 的 text_available 文本闸——先 JSON 序列化再扫描，\\" 转义使引号相邻模式失配（代码级发现）\n'
         'Gate3：visible_knowledge 对库内原始文本重扫——兜住引号相邻向量，但拦不住无引号的词表缺口向量    '
         'Gate4：model_view 剥离 PRIVATE_FIELDS、改写结束原因——对已送达载荷始终有效',
         ha='center', va='center', fontsize=9.0, color='#37474f')
fig.text(0.5, 0.012,
         '结论：写侧文本闸弱于其单测所声称的强度；最终可达模型的缺口是无引号词表缺口语种。结构性保障仍在——评测器输出从不住进公共证据。',
         ha='center', fontsize=10.8, fontweight='bold', color=RED)

out = 'runs/2026-12-08-snowball-mincount/assets/snowball-fig3-probe-results.png'
fig.savefig(out, dpi=170, facecolor='white')
print('saved', out)
