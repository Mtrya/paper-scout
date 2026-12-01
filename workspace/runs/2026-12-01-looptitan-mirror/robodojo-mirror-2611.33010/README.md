# RoboDojo-Mirror 线程（arXiv:2611.33010）

本线程审计《Embodied AI Fails the Mirror Test: How a Simple Mirror Breaks Robot Policies》。阶段 A 完成了精读、前作/邻里阅读与任务级重算；这里把重算做成三条可复跑的证据链：任务级贡献分解、精确统计与分母拆解、几何与渲染审计。全部在 CPU 上完成，不依赖 Isaac Sim。

一句话结论：**“反射而非碰撞”这个方向被数据支持，但它的证据只在很小的一块残差里，而报告头条的降幅主要由少数几个整段塌方的任务格决定；发布代码又把“镜子 vs 面板”变成了三处同时变化的对照（反射率、渲染路径、材质外观），所以论文的因果强度比摘要读起来要窄。**

本文件同时区分**论文自报**与**本轮独立重算/审计**，两者从不混写。所有数字都能由包内脚本复现，脚本只读论文表格的转写值与官方仓库的纯 Python 函数。

## 1. 白板底稿

### 前人卡在哪

LIBERO-Plus 那类鲁棒性基准改变的是**观测与初始条件**：视角、初始位姿、语言、光照、背景、传感器噪声，以及物体布局；任务定义与成功判据不动。因此“掉分”可以直接归因于表征与泛化——任务还是同一个任务，物理规则没有变。

镜子不是单通道扰动。它同时做两件事：

1. 在图像里**复制任务相关内容**。反射目标与真实目标同框，且反射出现在与真实目标有确定几何关系的位置上（phantom target），模型看到的是一个“多出来的可操作物”。
2. 在物理里**插入一个实体**。面板占据动作空间，机器人可以撞上它，也可以被它挡住视线、挡住接近路径。

这两件事在同一个 episode 里同时发生，于是“掉分”有两个都无法排除的解释：视觉欺骗，或者单纯多了一堵墙。照搬 LIBERO-Plus 的归因框架，这里会直接失效。这就是本作必须补一整套物理对照的原因。

### 本作动了哪一刀

用**几何一致、无反射的面板**替换镜面，布局、seed、checkpoint、指令、预算全部不动，只换材质。对 WALL-OSS 与 Awomo-0.5，在 single 与 dual 两个条件上各跑 8 任务 × 5 布局 × 3 seed = 120 对匹配 episode，定义

- `F = {y_NoMirror = y_Panel = 1, y_mirror = 0}`：只有镜子失败的配对，即“镜像专属失败”；
- `N = {y_NoMirror = 1, h_mirror = h_panel = 0}`：两种条件下都没有记录到机器人—面板接触的配对。

这一步是整篇论文最漂亮的设计：它把“反射”和“障碍”从同一个场景里拆成两个可比较的分支。代价是这种拆分只在 `F` 里成立——`F` 要求面板也成功，所以面板也失败的配对根本进不了分子。

### 核心判断与代价

**方向成立。** 同几何、同布局、同 seed 下，镜子与面板的配对结果存在系统性不对称：在每个设置的 120 对里，只有镜子失败 vs 只有面板失败的计数是 9:4、25:2、16:7、42:3；合并 92:16，McNemar 精确检验 p=3.8e-14（dual 两格各自 p=5.6e-6、8.7e-10；single 两格 p=0.27、0.093）。镜子比同几何的墙更伤，且双镜比单镜更明显。这是本作最硬的一块证据——它只依赖配对方向，不依赖任何百分比。

**强度不可识别。** 摘要里的“50–88%”是 `F` 内部的比例，而 `F` 本身只是镜子失败的一小块：8/94、22/102、13/101、34/112，即 8.5%–30.4%。其余部分由面板也失败、或基线本就失败的配对构成，论文没有报 both-fail 计数，也没有报面板的聚合 SR，所以“反射占多少、障碍占多少”在公开数字上算不出来。`F` 对单条件降幅的上限贡献是 14.5%（WALL single）到 52.3%（Awomo dual）——这是目前能说的最强的话，而不是“大部分降幅与反射无关”。

**总降幅是少数格子拖出来的。** 四个开权重策略的 32 个 task-policy 单元里，10 个“塌方格”（baseline ≥50%，三种镜面条件全部 ≤20%）贡献了 107.8/194.2 = 55.5% 的聚合降幅。这些格子集中在 cover blocks、swap T、press by number 这类“场景里多出实体就整段归零”的任务上。它们是否也在面板条件下塌方，论文没有给逐任务的 panel 数据（panel 只在 single/dual 有，tabletop 完全没有对照），所以 100→0 同时兼容“被反射骗”和“该任务在镜子在场时对任何策略都不可解”。

**代价。** 一套物理对照要额外跑 480 对 episode 与每 4 ms 物理子步的接触记录；换来的因果强度仍被三处混淆限制：镜子像素走 128 spp 路径追踪 + 羽化合成，面板像素不走；镜子是 metallic=1/roughness=0，面板是 0.85 灰、roughness=0.65 的平材质（论文说的是“matte granite”，代码里没有贴图）；而 mirror 与 panel 的几何只在 XY 落位上一致，z 高度在两个入口处分别是 0.8 m 与 1.3 m。

## 2. 关键原文（英文原文 + 位置 + 读法）

**① 摘要（p.1–2）**
> “Because a mirror is also a physical obstacle, we compare it against geometrically matched non-reflective panels; 50–88% of mirror-specific failures occur without recorded robot–panel contact, so direct collisions alone do not explain the degradation.”

读法：这是一个**充分性**判断（碰撞不足以解释），不是一个**幅度**判断。“50–88%”的论域是 `F`，而 `F` 已经排除了面板也失败的配对；把它读成“总掉分里有 50–88% 与碰撞无关”是误读。

**② §3.2（p.3–4）**
> “For the single-mirror and dual-mirror conditions, we shift the panels by 5 cm away from the robot relative to their initial construction positions, providing additional clearance while retaining visible reflections. … This placement does not guarantee collision-free execution; contact with the panels is therefore recorded separately from task success.”

读法：“相对初始建造位置平移 5 cm”与代码里的“离最近顶点恰好 5 cm 的最小间隙”是两种不同的量；后者的基准位置在发布代码里根本不出现（见 §6）。后半句是整篇控制实验的成立前提：正因为不保证无碰撞，才需要 `N` 与 `F`。

**③ §4.2（p.5，式 4 与正文）**
> “F : y_NoMirror = y_Panel = 1, y_mirror = 0 … 50.0–87.5% of mirror-specific failures in F occur without recorded robot–panel contact in either condition.”

读法：`F` 的定义里带着 `y_Panel = 1`。这一条决定了所有百分比的分母，也是本线程要拆的第一个分母。

**④ §4.1（p.5）**
> “Since execution budgets differ across policies, these aggregates should not be interpreted as a controlled cross-policy ranking.”

读法：作者自己封掉了“五策略横向排名”的读法。所以 Astra 的 10.8 pp 只能作为“该策略在此预算下的变化”，不能与 WALL-OSS 的 46.9 pp 直接比强弱。

**⑤ §A.1（p.11）**
> “Our main dual-mirror evaluation uses perpendicular mirrors (90°).”

读法：只有 90° 被评测，60°/45° 只是虚像几何示意。但“垂直”描述的是两面镜之间的夹角，不是它们相对桌面的朝向：发布代码把这对 90° 镜面摆成与桌面轴线成 45° 的对角 Λ，这一点正文没有交代。

**⑥ §C.2（p.15）**
> “The panels use a light-colored, matte granite texture. The black seam in the dual-panel condition is a visual feature. We apply no condition-specific physics material, friction, or restitution overrides.”

读法：这句话只承诺了物理材质不做覆盖，没有承诺渲染管线一致；发布代码里面板既不是 granite 贴图，也不经过镜面像素的第二遍渲染（§6 差异表）。

## 3. 坐标：直接前作与横向邻里

**RoboDojo（2607.04434，直接前作）**：本作的宿主评测环境。42 个仿真任务、5 个能力维度、18 个真机任务；ARX X5 双臂，Isaac Sim + Isaac Lab。镜像包保留任务资产、布局与成功判据，只替换场景——这是本作能做面板对照的前提（同一个 task evaluator、同一个 checkpoint，差异只来自场景）。代价是：所有结论都继承 RoboDojo 的任务分布与成功判据，8 个任务是从它的 leaderboard 强项里挑的，不是按“镜子最容易暴露什么”设计的。

**LIBERO-Plus（2510.13626，直接前作）**：七个单维扰动（物体布局、相机视角、机器人初始状态、语言指令、光照、背景纹理、传感器噪声），改的是观测与初始条件，任务与成功判据不动；阶段 A 的阅读结论是视角与初始位姿最致命、语言几乎无影响。它给了本作立论的参照系（单通道扰动可以干净归因），也给了本作必须付出的成本：要得到同等因果强度，就得补一整套物理对照。本作只补了一半——面板对照只有 2/5 策略、2/3 镜面条件。

**SWEEP-Bench（2611.30637，横向邻里）**：传送带速度 0.10–0.40 m/s、80 任务、13 档速度，同场景跨速度复用；关键设计是**专家可解性检查**（阶段 A 记录的收录门槛：每任务在 4 个速度上专家 ≥80%）加静态对照。它先钉死“任务在该条件下仍然可解”，再把退化归给策略。本作没有这一步：`cover_blocks` 在 WALL-OSS 下 100%→0%，既可能是反射欺骗，也可能是面板把唯一可行路径封死。SWEEP-Bench 的做法说明这个缺口是可以补的，而且应该补在跑策略之前。

## 4. 证据一：任务级贡献分解（`audit_tasks.py`）

把 Table 10–14 的 Score/SR 逐格手工转写为 `task_tables.json`（4 个开权重策略各 8 任务；Astra 每格 5 episode，单独列出），然后

- 每任务降幅 = 三种镜面条件（single/dual/tabletop）的 SR 差取平均；
- 每任务对**聚合**降幅的贡献 = 该降幅 / 8（SR 是 8 任务的宏平均，所以四项贡献相加正好等于 Table 1 的 mean drop）；
- 对账：32 个宏平均 SR 与 4 个 mean drop 全部在 0.05 pp 内复现 Table 1（`reconciliation.all_ok = true`）。

| 策略 | 总降幅 (pp) | 塌方格 | 塌方贡献占比 | 前两大任务占比 | baseline-adjusted |
|---|---|---|---|---|---|
| WALL-OSS | 46.9 | 3/8 | 69% | 53.3%（cover+swap） | 58.1 pp（6 任务） |
| VPP2 | 40.6 | 1/8 | 27% | 53.4%（insert+stack） | 53.7 pp（6 任务） |
| Rex-M1 | 56.7 | 3/8 | 59% | 44.2%（cover+press） | 77.8 pp（5 任务） |
| Awomo-0.5 | 50.0 | 3/8 | 62% | 45.6%（cover+fold） | 62.2 pp（6 任务） |
| **四策略合计** | **194.2** | **10/32** | **55.5%（107.8/194.2）** | — | — |
| Astra（单独） | 10.8 | 0/8 | 0% | 61.6%（fold+cover） | 14.7 pp（5 任务） |

塌方格清单（baseline ≥50% 且 single/dual/tabletop 全部 ≤20%）：WALL `cover_blocks 100→0/0/0`、`swap_T 100→0/0/0`、`stack_blocks 60→0/0/7`；VPP2 `insert_tubes 93→0/0/13`；Rex `cover_blocks 100→0/0/0`、`press_by_number 100→0/0/0`、`insert_tubes 67→0/0/0`；Awomo `cover_blocks 100→0/0/13`、`fold_clothes 87→0/0/0`、`stack_blocks 67→0/0/0`。

三点读法：

1. **两个数字方向相反地重要。** 10 个格子只占 32 个单元的 31%，却贡献 55.5% 的降幅；而每个策略的前两个格子就占 44–53%。报告若按“四个开权重策略平均掉 40–57 pp”来讲，会把“少数任务全灭 + 多数任务中等退化”讲成“普遍退化”。
2. **地板任务在低估，不在制造 headline。** `press_by_number`（WALL 6.7%、VPP2 93.3%、Rex 100%、Awomo 26.7%）与 `swap_T`（Awomo 0%）这类任务 baseline 差异极大；把它们与强项任务等权平均，会同时稀释 WALL-OSS 的塌方和 VPP2 的强项。所以“baseline-adjusted”这一列才是策略真实敏感度：只看 no-mirror ≥50% 的任务，WALL 46.9→58.1、VPP2 40.6→53.7、Awomo 50.0→62.2、Rex 56.7→77.8。
3. **阶段 A 的“40 个单元”是笔误。** 四个开权重策略 × 8 任务 = 32 格；若把 Astra 的 8 格也算进去是 40 格，但 Astra 没有任何塌方格，107.8/194.2 的分母仍是四策略。55.5% 不受影响，README 与图里改用 10/32。

Astra 单独说一句：它的 single 条件 65.0→62.5（净 −2.5 pp）不是“agentic 更抗镜”的证据。逐任务看是 `cover_blocks` −40 pp（5 个 episode 掉 2 个）与 `press_by_number` +20 pp（多成功 1 个）相抵，净差等于 40 个 episode 里的 1 个（−1/40 = −2.5 pp）。5 episode/格的粒度下，这个数字只能当地板噪声看。

## 5. 证据二：精确统计与分母（`audit_stats.py`）

计数全部来自 Table 17（与 Table 2 的 ALL 行交叉核对：9+25+16+42 = 92、4+2+7+3 = 16）。方法写在脚本里：Clopper–Pearson 用 Beta 分位数，McNemar 用不一致对上的精确二项检验，齐性用固定边际的置换检验。

| 设置 | F00/F | 无接触比例 | Clopper–Pearson 95% | vs 50% 精确 p | McNemar ALL | F/全部 mirror 失败 | F/该条件降幅（上限） |
|---|---|---|---|---|---|---|---|
| WALL · single | 7/8 | 87.5% | [47.3, 99.7] | 0.070 | 9:4, p=0.27 | 8/94 = 8.5% | 14.5% |
| WALL · dual | 11/22 | 50.0% | [28.2, 71.8] | 1.000 | 25:2, p=5.6e-6 | 22/102 = 21.6% | 34.9% |
| Awomo · single | 9/13 | 69.2% | [38.6, 90.9] | 0.267 | 16:7, p=0.093 | 13/101 = 12.9% | 24.1% |
| Awomo · dual | 20/34 | 58.8% | [40.7, 75.4] | 0.392 | 42:3, p=8.7e-10 | 34/112 = 30.4% | 52.3% |
| 合并（本轮） | 47/77 | 61.0% | [49.2, 72.0] | 0.068 | — | — | — |

McNemar 合并：ALL 层 92:16（108 个不一致对），p=3.8e-14；N 层 47:10，p=7.5e-7。四个设置的无接触比例齐性置换检验 p=0.17（chi²=3.92, 50000 次），即四个点估计之间的差异落在抽样噪声内——**50–88% 是四个点估计的极差，不是任何意义上的区间**。

分母错位可以拆成三层，每一层都让这句话变窄：

1. **F 是残差，不是主体。** `F` 要求 no-mirror 与 panel 都成功。镜子失败总数是 94/102/101/112，`F` 只占 8.5%–30.4%。基线失败、面板失败、以及 mirror 与 panel 同时失败的配对，在任何一张表的分子里都不出现；论文只报了 `F` 与两条“只有……”的计数，没报 both-fail。
2. **F 内部再筛“无接触”。** 47/77 无接触，合并区间 [49.2, 72.0]；最差的一格 11/22 的点估计恰好是一半，区间 [28.2, 71.8] 把 50% 包在正中；最好的一格 7/8 的区间下界也只有 47.3%。所以正确的说法是“合并后略多于一半的镜像专属失败没有接触记录”，这比摘要读起来弱得多。
3. **漏斗中间那一级根本没有报。** 480 对匹配 episode → `{y_B=1, y_P=1}`（论文未报，只知道 ≥77）→ 77 个 `F`（占全部配对 16.0%）→ 47 个 `F00`。缺的那一级正是“面板也成功的配对有多少”，没有它，`F` 无法换算成总降幅中的份额。本线程用 `F/120` 除以单条件降幅给出上限（14.5%–52.3%），这是能从公开数字得到的最强陈述。

## 6. 证据三：几何与渲染审计（`geometry_audit.py`）

加载官方仓库的纯 Python 几何（`paper_repro/scenes.py`、`src/robodojo_mirror/scenes/geometry.py`、`config.py`），在合成桌子/物体顶点上复算，不启动仿真器。仓库 revision `8bc8a0c`。

**Λ 形几何律。** 两面垂直镜不是沿桌边摆的，而是沿两条对角线：

```text
left : y − x = max(y−x over robot+object vertices) + √2·5cm
right: y + x = max(y+x over robot+object vertices) + √2·5cm
```

两平面在桌面上方的 seam 相交，各自从 seam 沿臂延伸到桌子的左右边缘（`x = ±width/2`），臂长 = `√2·|x_edge − seam_x|`；板厚 4 mm 从反射面往后长。示例（桌面 2.0×1.0×0.1，中心 (0,0,0.40)，5 个 robot 顶点 + 3 个 object 顶点）：left 线 0.5207、right 线 0.7107、seam (0.095, 0.616)、两臂 1.549 m 与 1.280 m、法线方位（从 +x 起算）135°/45°、**最小 clearance 恰好 5.000 cm**（左板由 (−0.40,0.05) 约束，右板由 (0.42,0.22) 约束）。

关键读法：**5 cm 是“离最近顶点”的下界，不是整体的平移量。** 同一块左板，远端顶点的距离是 51.0 cm，右板远端是 110.4 cm。所以真实的障碍几何是一个斜着切进工作区的角墙，而不是两堵贴着桌边的平行墙；论文的“shift by 5 cm”描述不了这个形状。另外一个未文档化的硬约束：seam 的 x 必须落在桌宽内，桌宽 0.16 m 时函数直接抛 `Mirror seam falls outside the tabletop side lines`——小桌面 + 大机械臂的场景根本无法用这套几何构建。

**single 镜的 far-edge 夹取。** `rear = min(max_y + 5cm, 桌子远边)`，`clearance = rear − max_y`。示例：物体 y=2.30 → 5.0 cm；y=2.45 → 请求恰等于远边 2.50，仍 5.0 cm；y=2.48 → 请求 2.53 被夹到 2.50，**实际 2.0 cm**（`clamped_to_far_edge=True`）。板高还会随最高顶点增长：顶点 z=2.0 时板高从 1.3 m 长到 1.6 m。所以“5 cm”是请求值，靠边的布局会比它更紧。

**虚像几何。** 竖镜：物体在镜前 d 处，一阶虚像在镜后 d 处，二者横向相差 2d（示意 d=0.20 m → 2d=0.40 m）。dual 的二阶像等于绕 seam 竖直轴旋转 180°：数值反射两次的结果与解析旋转相差 5.6e-17 m。台面镜：关于台面对称，物体中心高 h/2 → 虚像中心在台面下 h/2（示例 h=10 cm → 下沉 5 cm），与真实中心相距 h。失败签名由此分成两种：竖镜对应“朝镜后伸手 → 抓空 + 撞镜”，台面镜对应“把台面上的镜像足印当目标 → 参考点低 h/2，压向桌面”。

### 论文正文 vs 发布代码

| 议题 | 论文正文 | 发布代码 | 后果 |
|---|---|---|---|
| dual 偏移语义 | §3.2“shift the panels by 5 cm … relative to their initial construction positions” | `geometry.py:25-26` 把平面锚在 `max(y∓x)+√2·5cm`，是离最近顶点的最小法向间隙 | 初始建造位置未发布，无法从 5 cm 反推论文几何 |
| 历史 dual 几何 | Table 1/2 全部标 `paper` revision | 唯一的 dual 实现叫 `corrected_dual_specs`，docstring 明写 “revised dual-panel placement”；`paper` 标签不带任何几何 | 产生 Table 1/2 的那套双镜落位在仓库里不存在，不可复算 |
| 三个 revision 字符串 | 一套协议 | `independent_normal_5cm_v1`（`config.py`）与 `independent_robot_object_normal_5cm_v2`（`corrected_dual.json`）调用同一个函数（AST 指纹相同），差别只是板高 0.8 m vs 1.3 m；`paper` 只做标签 | 同一个实现被打上三个标签，版本号是记账不是几何 |
| `--corrected-dual` 的作用 | — | `paper_repro.evaluate` 同一 case 加不加此参数，输出只差 `placement_revision` 一个字段，`geometry` 字段始终是 `dual_mirror` | 这个开关在 case 计划里不改变任何几何参数；真正算规格的是运行时包 |
| 主表准入 | — | `metrics.py:53` 拒绝非 `paper` 标签 | 用 corrected 几何跑出的结果永远进不了主表，主表也无法用发布几何复现 |
| single 的 5 cm | §3.2“shift by 5 cm” | `geometry.py:82-94` 夹到桌子远边，实测可低到 2 cm | 请求值是上界；靠边布局更紧，正文未提 |
| 面板材质 | §C.2“light-colored, matte granite texture” | `usd.py:28-37` 平铺 UsdPreviewSurface：0.85 灰、metallic 0、roughness 0.65，无贴图 | 发布的对照面板是灰板，不是花岗岩贴图 |
| mirror vs panel 的渲染路径 | 只说“geometry-matched non-reflective” | `rendering.py` 只对 `/ReflectingSurface` 像素做 128 spp 路径追踪 + 羽化合成；`PanelSurface` 掩膜为空，第二遍直接跳过 | 对照里同时变了反射率、渲染器（噪声/降噪/镜面模型）与材质外观，论文未排除渲染器这一项 |

渲染这一条值得单独强调：镜面帧是每帧重新求解的 128 spp 路径追踪（`resetPtAccumOnAnimTimeChange=True`，降噪 blendFactor 0），面板帧是实时光栅。策略看到的时间稳定性、噪声纹理、镜面高光都不同；这不是“物理材质不覆盖”能覆盖掉的差异。

## 7. 三张图各回答什么问题

`assets/mirror-task-contribution.png`（`audit_tasks.py` 生成）——**总降幅是均匀摊在八个任务上，还是少数任务拖着？** 每个策略一组横向条，红色是塌方格并标注 `baseline→single/dual/tabletop` 的实际 SR，灰色是其余任务；标题给出该策略总降幅、塌方格数与占比、baseline-adjusted 降幅；总标题给出 10/32 与 107.8/194.2 = 55.5%。

`assets/mirror-funnel.png`（`audit_stats.py` 生成）——**“50–88%”的分母到底是什么？** 左侧漏斗把 480 对 → 未报告的“B 与 P 同时成功” → 77 个 `F` → 47 个 `F00` 串起来，中间一级用斜纹表示缺失；右上森林图是四个设置 + 合并的 Clopper–Pearson 区间，灰带标出摘要的 50–88% 极差；右下条形把 `F` 放回“该设置全部 mirror 失败”的分母上，并给出它对单条件降幅的上限贡献。

`assets/mirror-geometry.png`（`geometry_audit.py` 生成）——**5 cm 到底是什么量、镜子放在哪、虚像落在哪？** 左侧顶视画出 Λ 形足印、seam、法线与约束顶点的 5 cm 最短距离；右上竖镜的 2d 横向位移与“朝虚像伸手”的失败签名；右下台面镜的 h/2 下沉与“压向桌面”的失败签名。

## 8. 重跑

依赖只有 matplotlib / scipy / numpy（用 `uv run --with` 临时装，不落盘）。几何脚本需要把官方仓库 clone 到工作区被忽略的 `code/robodojo-mirror`（`git clone https://github.com/iPPLab/robodojo-mirror`），或显式给 `--repo`。

```bash
cd runs/2026-12-01-looptitan-mirror/robodojo-mirror-2611.33010/code
uv run --with matplotlib python3 audit_tasks.py
uv run --with scipy --with matplotlib python3 audit_stats.py
uv run --with matplotlib python3 geometry_audit.py            # 默认按脚本位置定位 <workspace>/code/robodojo-mirror
(cd <repo> && python3 -m unittest discover -s tests -v)       # 仓库自带的 7 个 CPU 测试（本机通过）
```

产出：`task_audit.json`、`stats_audit.json`、`geometry_audit.json` 写回本目录，三张 PNG 写到运行包 `assets/`。脚本不写仓库文件；几何脚本会把仓库当只读依赖执行 `paper_repro.evaluate` 打印 case 计划，最多留下 `__pycache__`。

已实际跑过的命令与结果：`audit_tasks.py` 对账 `all_ok=true`，四策略合计降幅 194.19 pp、塌方贡献 107.79 pp（55.51%）；`audit_stats.py` 输出上表的全部区间与 p 值；`geometry_audit.py` 9 项几何 checks 全 true（seam 共享、法线正交、闭式解一致、端点落在桌边、最小间隙=5 cm、输入不被改写），v1/v2 `same_function=true`，`--corrected-dual` 的 diff 只有一个字段。

## 9. 边界、blocker、开放问题

**本轮没做、也不该做的**：重画 Fig 1/Fig 8/Table 1；顺序复述五个策略；用 Astra 的 10.8 pp 论证“agentic 更抗镜”；装 Isaac Sim 跑一集冒充复现。

**Blocker（如实记录）**：本机没有 Isaac Sim、Isaac Lab、RoboDojo 检查点与任何策略权重，rollout 不可行。因此三件事只能停在“可复算的算术/几何”层面：Table 1/2 的逐 episode 数据未公开，`F`/`N` 无法从原始记录重算，只能从 Table 17 的聚合计数出发；几何审计验证的是**发布代码**的落位律，无法验证产生论文数字的那套几何；渲染结论来自静态读码（掩膜、spp、合成、材质），没有实拍帧对比。

**开放问题**：

1. 塌方格在 dual 镜下是否仍然“存在任何可行解”？照 SWEEP-Bench 的做法，先用专家/脚本策略在 mirror 场景做可解性检查；若专家也归零，`100→0` 就不能算策略的反射失败。
2. 把非反射面板也送进同一遍 128 spp 路径追踪（只把材质换成灰板），落差还剩多少？这能直接量出“渲染器 + 材质”这一项在 mirror-panel 差异里的份额。
3. 用发布的 corrected 几何（1.3 m 板、5 cm 最小间隙）重跑 WALL-OSS/Awomo 的 120 对，能复现 Table 2 的 25:2 与 42:3 吗？不能复现就说明论文几何与发布几何在因果上不等价。
4. `{y_B=1, y_P=1}` 的配对总数、both-fail 计数、以及 panel 的聚合 SR 是多少？没有这三个数，`F` 永远换算不成“反射占总降幅的份额”。
5. N 层 47:10 的强不对称（p=7.5e-7）在单条件层面并不都成立（WALL dual 7:2, p=0.18；Awomo single 9:5, p=0.42），是 dual 的角反射在起作用，还是 dual 才把面板放到真正挡路的位置？这需要逐任务的 `F` 分解，而论文只给到配置级。

## 10. 文件清单与来源划分

```text
runs/2026-12-01-looptitan-mirror/
├── assets/                                 # 运行包级资产
│   ├── mirror-task-contribution.png
│   ├── mirror-funnel.png
│   └── mirror-geometry.png
└── robodojo-mirror-2611.33010/
    ├── README.md                           # 本文件
    └── code/
        ├── task_tables.json                # Table 10-14 手工转写（[Score, SR]），Table 1 汇总
        ├── audit_tasks.py                  # 任务级贡献、对账、baseline-adjusted、贡献图
        ├── task_audit.json
        ├── audit_stats.py                  # CP 区间、精确二项、McNemar、漏斗、齐性检验
        ├── stats_audit.json
        ├── geometry_audit.py               # Λ 几何、single 夹取、虚像、revision 追踪、渲染审计
        └── geometry_audit.json
```

| 数字/结论 | 来源 |
|---|---|
| Table 1/2/10–14/17 的原始数值 | 论文自报（本包手工转写，逐格对账通过） |
| 每任务降幅、塌方格、55.5%、baseline-adjusted | 本轮独立重算（`audit_tasks.py`） |
| Clopper–Pearson 区间、McNemar p 值、漏斗、齐性 p | 本轮独立计算（`audit_stats.py`，计数来自 Table 2/17） |
| `F` 占 mirror 失败的比例、`F` 占降幅的上限 | 本轮独立推导（Table 1 的 episode 计数 × Table 17 的 `F`） |
| Λ 几何律、5 cm 的真实含义、far-edge 夹取、虚像位移、三个 revision 的实际路径 | 本轮独立审计（`geometry_audit.py` 读发布代码，仓库 `8bc8a0c`） |
| 渲染路径差异、面板材质与论文描述不符 | 本轮静态读码（`rendering.py`、`usd.py`） |
| “40 个单元” | 阶段 A 笔误，本轮更正为 32 个（4 策略 × 8 任务） |