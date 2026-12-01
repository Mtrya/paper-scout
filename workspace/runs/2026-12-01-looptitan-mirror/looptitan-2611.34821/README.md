# LoopTitan 线程包：参数重访到底买到了什么

论文：**LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?**（arXiv 2611.34821v1，2026-11-25，上海人工智能实验室 + SMU，Zichen Tian 等）。官方代码 `github.com/datamllab/LoopTitan`（本轮克隆 @ `a9f526a`），权重在 HF `NaturalScale/`。

本包是 2026-12-01 巡航深度线程的持久证据：阶段 A 完成精读、前作/邻里阅读与两个 NumPy 探针；阶段 B（本包）把全部数字做成**可复跑脚本 + 预算审计 + 三张图 + 自足说明**。所有数字来自实跑或论文原文，脚本确定性、带 seed。

## 一段话结论

论文主张"参数重访本身几乎买不到 loss"：在 matched 三预算（stored params / training FLOPs / KV cache）下，非重访控制组保留全部增益。本轮用**官方预算工具**逐对复核了四组配额——全部落在 ±5% 内，控制组反而重 1.10% 参数（偏向控制组，保守方向）——并把命题 1 的两个破口（AdamW 的 ε、梯度裁剪）与 Muon 步长拉平的边界做成 2000 步数值实验：**同 ε 稳态偏差 ≈ 9·ε**（论文实际 ε=1e-8 → ~9e-8；第 1 步瞬态最大 3.2e-6，随后回落，无碍）；**真正的大破坏口是梯度裁剪**——逐矩阵"总是裁剪"反而位级无损，但"部分裁剪"窗口与论文实际使用的全局范数裁剪把偏差推到 ~5e-2 与 ~1.4；Muon 对标量缩放不变，唯一软肋是 ε_M=1e-7 归一化下界（动量濒死时偏差 ~0.2–0.65）。

## 白板底稿（前人卡在哪 → 本作哪一刀 → 判定与代价）

**前人卡在哪。** SMELT（2609.01343）确立了 matched 三预算范式，并给出 SOTA looped MoE recipe：3+6×2+3 布局、每层 88 个细专家、残差缩放 1/2（来自 Loop-µP 的 N 访问 1/N 缩放）。但 SMELT 只训 AdamW，而且把"变深 + 残差缩放"的收益记在"重访"头上——它的假说是共享层收到多次访问的梯度、可能比同等深度的独立层栈更好优化。Foil（2609.35751）是同题直接竞争者，却**自述没有等参数等算力的非重访控制组**——这正是该领域此前的共同缺口：大家都拿 looped 跟"加专家"或"加宽"比，没人跟"把同样的参数摊成更深的独立层"比。

**本作哪一刀。** 两刀。其一，**补上那个缺失的控制组**：与 looped MoE 同 stored params、同 FLOPs、同 KV 的"12 层独立参数、中层每层 44 专家"标准 MoE，并把 SOTA recipe 的收益拆成细专家→深窄栈→专家布局→残差缩放→重访五步，重访放最后——控制组保留全部增益。其二，**加算力实验**（+31% FLOPs、+50% KV、参数不变）：多访一次优于专家翻倍，但 90.2% 的增益（10.4/11.5 mBPB）被更深的非重访控制组拿走，重访本身只剩 1.1 mBPB（约十分之一，三 seed 下均超出噪声）。再配**命题 1**：残差缩放 (a; W0, η, λ) ⟺ (1; aW0, aη, λ/a) 是优化器设置的等价变换——所以残差缩放的收益与重访无关，它只在 AdamW 下有用（AdamW 各矩阵步长不均，缩放层等效更低学习率恰好补位），在 Muon 下消失（Muon 步长只由形状决定，本来就均）。

**核心判断与代价。** 判断：重访只是"MoE 本来就有的自由"——稀疏性早已解耦参数与算力，拿专家换深度不需要参数共享。代价与边界有三：(1) 控制组比 looped 重 1.10% 参数（6 个额外注意力块），方向偏向控制组，对"重访无收益"是保守的；但存在未配平的**稀疏率混淆**——控制组中层 top-8/44（18.2% 激活）vs looped top-8/88（9.1%），方向不显然，只能作为 caveat 呈现。(2) 命题 1 的等价在论文真实训练里是**近似的**：ε 未按 ε/a 缩放、全局范数裁剪都在破坏等价——本轮把两口子的量级测了出来（见下）。(3) Muon 步长拉平**不是普适性质**：只有当所有矩阵最大维相同（MoE-12 里都是 1280）时才成立，若专家宽度超过模型宽度，步长差 √比值。

## 关键原文（5 条）

1. 摘要（md l.19）：**"Using matched non-revisit controls, we find that parameter revisit itself buys almost nothing."** —— 全文主结论一句话；成色取决于"matched non-revisit control"怎么造。
2. §2.2（l.111）：**"Six extra attention blocks give the non-revisit control 1.1% more parameters, favoring it."** —— 预算不对称的主动交代：控制组更重，结论偏保守。
3. §4 命题 1（l.176–182）：**"(a; W0, ηt, λ) ⟺ (1; aW0, aηt, λ/a)"**，条件是 "on the same batches, with all other settings equal and **no gradient-norm clipping**. Under Muon, it holds while the lower bound in Muon's normalization is not reached. Under AdamW, it holds when the optimizer setting **replaces ε with ε/a**." —— 残差缩放=优化器设置；三个例外条款（ε/a、无裁剪、ε_M 下界）正是本轮探针逐一量化的对象。
4. §4（l.186）：**"Our runs do not replace AdamW's ε with ε/a. … Our gradient-norm clipping also breaks exact equivalence (Appendix C.3)."** —— 作者自己承认实验设置不满足命题 1 的理想条件；本轮测得：同 ε 稳态偏差 ~9e-8（ε=1e-8；第 1 步瞬态 3.2e-6）、全局裁剪偏差 ~1.4。
5. §5（l.59）：**"Yet without revisit, a deeper control at equal parameters and compute obtains 90.2% of that gain"**；§9（l.306）补边界：**"the two routes differ by at most 1.3 mBPB"** —— 加算力实验的核心数字与上限。

另备一条（§4，l.208）："Under Muon, every output projection takes nearly the same step per unit learning rate (**the 90th percentile is at most 1.06 times the 10th**). Under AdamW, the step differs by up to a factor of two…" —— 步长探针与论文 Tab C3 的直接对应。

## 前作与邻里坐标

- **SMELT（2609.01343，直接承重前作）**：matched 三预算范式与 recipe 的来源；AdamW-only；假说原文 "the shared layers receive gradient contributions from multiple visits … may make additional serial computation easier to optimize than an equally deep stack of independently parameterized layers"（smelt-2609.01343.md l.132）。LoopTitan 全盘继承其 recipe，但补上它缺的控制组，并引入优化器（Muon）作为新的判别轴；其 App D.4 曲率测量（AdamW 下 top Hessian 特征值随训练上升、Muon 下平稳）对 SMELT 假说保持中性："whether shared layers are easier to optimize … remains an open question"。
- **Foil（2609.35751，直接竞争前作）**：同题 looped MoE 缩放研究，自述缺等参等算力非循环控制；LoopTitan 补上后结论反转。正面交锋：Foil 的设计（double-expert core visited twice, 2+4×2+2）在 Muon 下比 LoopTitan-Base 差 **+3.38 mBPB**（seed 42；论文 l.798 表，本轮已对原文核验）。
- **MoLT（2611.34923，横向邻里，上一轮巡航线程）**：dense looped transformer，价值在"推理算力换有效深度"。与 LoopTitan 互为镜像：一个证明训练预算匹配下重访不买 loss，一个证明推理侧循环能省算力。化学反应：LoopTitan App D.2 显示训好的 looped MoE **确实使用第二次访问**（只读第一次访问的损失 +98~274 mBPB）——重访机制上被用、预算上不占优。

## 本轮独立核验证据

### 预算审计（官方工具，seq_len=4096=论文打包序列长度）

命令：`code/LoopTitan/.venv/bin/python scripts/compare_recipes.py compare <ref> <cand> --seq-len 4096`。relative_difference = (candidate−reference)/reference。

| 对比（reference → candidate） | stored params（非嵌入） | training FLOPs/token | KV cache |
|---|---|---|---|
| m3 looped → m4 控制（AdamW） | **+1.10%**（1.315B→1.329B） | −0.10% | 0.00% |
| m0 MoE-12 → m3 looped | −0.27% | +2.44% | +3.12% |
| m0 MoE-12 → m4 控制 | +0.83% | +2.33% | +3.12% |
| m3-muon → m4-muon | +1.10% | −0.10% | 0.00% |

- 全部在 ±5% 容差内；后两行与论文 Tab.1 第 4、5 行逐字吻合（+0.83/+2.33/+3.12 与 −0.27/+2.44/+3.12）。
- 对阶段 A 笔记的一处校正：m0 vs m3 的 FLOPs 在工具**默认 seq_len=2048** 下是 −0.47%，在论文的 **4096** 下才是 +2.44%——注意力项随序列长度平方增长，预算对比必须对齐论文的序列长度；阶段 A 的 +2.44% 在正确设置下成立。
- KV +3.125% 的来历：looped 18 个计算层 × head_dim 88 = 1584，MoE-12 12 层 × 128 = 1536，比值 1.03125。
- 稀疏率 caveat：控制组中层 44 专家（top-8 → 18.2% 激活率）vs looped 88（9.1%）。这是两组设计间**未配平**的运行时差异，方向不显然，作为 caveat 呈现、不写成决定性偏置。

### 命题 1 边界（2000 步，a=0.5，NumPy 忠实实现论文 eq.6–10，torch 交叉验证）

玩具分支 h=tanh(W1·x)、y=a·W2·h（W1 固定）；run R=(a, W0, η, λ)、run P=(1, aW0, aη, λ/a)，同批次流；指标 max|V−aW|/max|aW|；任务 seed rng(7)、初始化 rng(3)。"持续超过 1e-4 的首步"= 从该步起偏差永久高于 1e-4。

| 配置 | 最终相对偏差 | 持续 >1e-4 首步 |
|---|---|---|
| AdamW 同 ε，无裁剪：ε=1e-8 / 1e-6 / 1e-4 / 1e-2 | 8.9e-8 / 8.9e-6 / 8.9e-4 / 7.1e-2 | 从不 / 从不 / 1 / 1 |
| AdamW，ε 按命题 1 修正为 ε/a | **0.0（位级一致）** | 从不 |
| AdamW，逐矩阵部分裁剪（max-norm 1.0） | ~5.1e-2 | 第 2 步 |
| AdamW，逐矩阵总是裁剪（max-norm 0.05） | **0.0（位级一致）** | 从不 |
| Muon，无裁剪 | **0.0（位级一致）** | 从不 |
| Muon，逐矩阵部分裁剪（1.0） | 6.4e-2 | 第 2 步 |
| Muon，逐矩阵总是裁剪（0.05） | **0.0（位级一致）** | 从不 |
| Muon，梯度整体缩放 1e-6 / 1e-8 / 1e-10（动量濒死） | 2.8e-5 / 2.0e-1 / 6.5e-1 | — |
| AdamW+W1 联训 + **全局范数裁剪**（贴近论文真实设置）：无 / 1.0 / 0.05 | 7.1e-4 / **1.38** / **1.59** | — |

读法与机制：

- **同 ε 的破坏是线性的**：偏差 ≈ 9·ε（四个点 8.9/8.9/8.9/7.1 ×ε，最大 ε 处轻微饱和）。论文实际 ε=1e-8 → ~9e-8（第 1 步瞬态 3.2e-6），稳态远低于 1e-4——ε 条款在论文设置下不构成实质威胁。
- **逐矩阵"总是裁剪"位级无损**（反直觉的干净结果）：两边裁剪后的梯度是同一个向量 clip·ĝ，优化器输入完全相同，V=aW 逐位保持——AdamW 与 Muon 都成立。
- **部分裁剪的破坏来自不对称窗口**：‖g_R‖=a·‖g_P‖，阈值 1.0 落在 ‖g_P‖∈(1,2) 时 P 被裁、R 不裁，等价从第 2 步起永久破坏（~5e-2）。
- **全局范数裁剪是最大破坏口**（~1.4）：真实训练把 a 缩放过的 W2 梯度与未缩放的 W1 梯度混进一个范数，两边裁剪系数天然不同。论文实际训练正是全局裁剪，所以命题 1 在论文中本来就是近似成立——但这只削弱"残差缩放=优化器设置"的理论等价的精确性，不推翻"重访无收益"的实证（两臂在同样裁剪下对比）。
- **Muon 的唯一软肋是 ε_M=1e-7 下界**：‖N‖_F 跌破 1e-7 时归一化分母被下界接管，偏差放大到 0.2~0.65；梯度正常时 Muon 的归一化吸收一切标量缩放，比 AdamW 更稳。
- **torch 交叉验证**（torch 2.15.0+cpu）：同一梯度流 60 步，NumPy AdamW vs `torch.optim.AdamW` 参数最大差 1.1e-16（相对 4.3e-16，含 decoupled weight decay 0.1）；R/P 对偏差两者完全一致（9.405e-7 @60 步）。探针的 AdamW 路径不是 NumPy 伪影。

### 步长边界（300 步梯度流，‖U‖₂ 每单位学习率）

| 形状组 | ρ=0.2·√max(p,q) | Muon ‖U‖₂ | Muon 极差 | AdamW 极差 |
|---|---|---|---|---|
| 阶段 A 三形状（max dim 均 256） | 3.200 | [3.63, 3.85] | **1.06×** | 4.6×（5.7→26.1） |
| LoopTitan MoE-12 输出投影（max dim 均 1280） | 7.155 | [8.12, 8.60] | **1.06×** | 9.4×（12.7→119.6） |

- **Muon 步长 ∝ 0.2·√max(p,q)**：两组均值比 8.49/3.79 ≈ 2.24 = √(1280/256)，与 ρ 之比一致；组内极差仅 1.06×（梯度类型的残余影响，落在形状带 [m\*ρ, M\*ρ]=[0.68ρ, 1.20ρ] 内）。
- **LoopTitan 恰好拉平的边界**：注意力输出投影 1280×1280、专家输出投影 1280×432、专家升维 432×1280——所有 Muon 作用矩阵的最大维都等于模型宽度（MoE-12 为 1280；looped 1.3B 为 1056），ρ 全同 → 步长全同。**若某矩阵 max 维不同（如专家宽度 >d_model），步长差 √比值——拉平是构型巧合，不是 Muon 的普适性质。**
- 与论文实测对上：论文 App C.5 给 ρ≈7.155、训练中实测 Muon 步长 8.14–8.61（Tab C3，P90/P10 ≤ 1.06）；本轮合成梯度流给 8.12–8.60。AdamW 侧论文实测中位数 29–95、P90/P10 至 2.03；本轮合成流跨梯度类型 4.6×~9.4×（合成谱比真实训练谱更宽，方向一致）。

### 公开记录核验

- **HF checkpoint config vs recipes（本轮实跑 `hf_config_check.py`）**：`NaturalScale/LoopTitan-Looped-1.3B-A0.2B-Muon` 的 `model_config` 与 `recipes/phase1/m3-muon.json` 逐字段一致（dim 1056、6 cell × 2 visits、88 专家、core 残差缩放 0.5、prefix/suffix 3+3）；`...-Unrolled-...` 与 `m4-muon.json` 一致（12 cell × 1 visit、88→core 44 专家）。config 原件缓存在线程包 `code/hf_configs/`。
- **（阶段 A 完成，本轮引用）** HF 上 17/17 个模型在位、命名与论文 Tab E1 对应；预注册记录 2026-11-03 10:28 UTC，5 个残差缩放预测 3 成立、1 部分、1 失败（失败预测公开保留）——预注册纪律加分。

## 每张图回答什么问题、看哪条线

- **`assets/looptitan-budget.png`**：三组对比真的在同一预算上吗？看各柱与 ±5% 虚线的距离；最该看 m3 vs m4 的 params +1.10% 柱——控制组更重、偏向控制组，"重访无收益"因此偏保守；KV 0.00% 与 FLOPs −0.10% 说明算力/缓存配平干净。
- **`assets/looptitan-prop1.png`**：命题 1 在哪里破、破多大？左图看三条线：蓝（无裁剪）斜率 ≈9·ε 的线性律、红（部分裁剪）平坦在 ~5e-2、绿（总是裁剪）位级 0；灰点线是论文实际 ε=1e-8。右图看 Muon 的 ε_M 拐点：梯度缩放 ≥1e-4 时位级一致，1e-6 以下偏差爬升。
- **`assets/looptitan-stepsize.png`**：为什么残差缩放只在 AdamW 下有用？两幅同构：组内蓝柱（Muon）几乎平齐（1.06×）、红柱（AdamW）炸开（4.6×~9.4×）；左右两幅之间蓝柱高度比 ≈ √(1280/256)≈2.24——步长只随 max(p,q) 走。

## 重跑命令

```bash
cd <repo>/workspace
# 探针环境：uv venv code/probe-venv
# uv pip install --python code/probe-venv/bin/python numpy matplotlib
# uv pip install --python code/probe-venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu  # 仅交叉验证需要
code/probe-venv/bin/python code/budget_audit.py        # 需 code/LoopTitan 克隆（含其 .venv）
code/probe-venv/bin/python code/prop1_boundary.py      # ~5 s
code/probe-venv/bin/python code/stepsize_boundary.py   # ~9 min（1280x1280 Newton-Schulz，多线程 BLAS）
code/probe-venv/bin/python code/torch_adamw_check.py   # ~13 s
code/probe-venv/bin/python code/hf_config_check.py     # 需网络；config 缓存于 code/hf_configs/
```

确定性：NumPy 探针 seed 固定（任务 rng(7)、初始化 rng(3)、梯度流 seed 按形状×类型散列）；预算审计调用官方解析工具，无随机性。原始 compare 输出保留在工作区 `code/raw_compare/`；三份结果 JSON 同时存于线程包 `code/`（快照）与工作区 `code/`（工作副本）。

## 论文自报 vs 本轮独立核验

| 断言 | 来源 | 本轮核验 |
|---|---|---|
| 三资源匹配 ±5%，控制组 +1.1% 参数 | 论文 Tab.1 / §2.2 | ✅ 官方工具复算 +1.1036% / −0.1040% / 0.0000%（AdamW 与 Muon 同） |
| recipe 拆解预算（m0 vs m3：−0.27/+2.44/+3.12） | 论文 Tab.1 第 5 行 | ✅ 逐字吻合（seq_len=4096；工具默认 2048 会得 −0.47%，序列长度须对齐） |
| 命题 1 等价及 ε/裁剪例外 | Prop.1 / Cor. C.4 / App C.3 | ✅ 数值边界：同 ε 线性 ≈9·ε；部分裁剪 ~5e-2；全局裁剪 ~1.4；逐矩阵总是裁剪位级无损 |
| Muon 步长形状钉住（P90/P10 ≤1.06） | §4 / Tab C3 / App C.5 | ✅ 合成流 1.06×，跨形状 ∝√max(p,q)；[8.12,8.60] vs 论文 [8.14,8.61] |
| AdamW 步长不均（至 2 倍） | §4 / Tab C3 | ✅ 合成流跨梯度类型 4.6×~9.4×（方向一致，合成谱更宽） |
| Foil 设计比 LoopTitan-Base 差 +3.38 mBPB（Muon） | 论文 l.798 表 | ✅ 已对论文原文核验（未复跑训练） |
| HF 权重/配置公开、与 recipe 一致 | App E | ✅ 两个 1.3B Muon checkpoint config 与 m3/m4 逐字段一致（权重未加载） |
| 加算力实验 90.2%、差距 ≤1.3 mBPB | §5 / §9 | ⛔ 未复跑（大规模训练，按纪律排除）；仅文本核验 |

## 开放问题（未做/受限于什么）

1. **Muon 路径未对官方实现交叉验证**：仓库 Muon 走 TorchTitan 分布式，CPU 单跑不便；本轮 NumPy 严格按论文超参（Nesterov 0.95、5 次 Newton-Schulz、ρ=0.2√max(p,q)、ε_M=1e-7），AdamW 侧已获 torch 验证。受限：官方 Muon 依赖分布式环境。
2. **玩具分支规模**：探针是单矩阵（及 W1 联训双矩阵）分支，非完整 1.3B 模型；W1 联训显示无裁剪时偏差经反馈放大 ~1000×（7.1e-4 @2000 步 vs 单分支 8.9e-8），仍是小量，但完整模型的命题 1 近似误差未测。受限：完整训练超出巡航算力纪律。
3. **路由统计未做**（阶段 A 可选项）：Looped/Unrolled checkpoint 的专家利用率/熵未测量——只核对 config 与参数计数，未加载权重。受限：时间与"不做大评测"纪律。
4. **稀疏率混淆未配平**：控制组中层 18.2% vs looped 9.1% 激活率，论文与本轮都无法回答更稀的专家是亏是赚——这是"重访无收益"结论残留的最大替代解释。
5. **rank-1 用例与论文不同**：论文 App C.5 的**常数** rank-1 梯度给 f⁵(1)·ρ≈4.98；本探针 rank1 是每步新鲜随机秩一（动量平均后趋近一般梯度），给 ~8.6。两者都在形状带内；若要复现 4.98 需改固定 rank-1 流。

## 资产清单

- 线程包 `runs/2026-12-01-looptitan-mirror/looptitan-2611.34821/code/`：`budget_audit.py`、`prop1_boundary.py`、`stepsize_boundary.py`、`torch_adamw_check.py`、`hf_config_check.py` + 三份结果 JSON（`budget_audit.json`、`prop1_boundary.json`、`stepsize_boundary.json`）+ `hf_configs/`（两份 checkpoint config 原件）。
- 运行包 `runs/2026-12-01-looptitan-mirror/assets/`：`looptitan-budget.png`、`looptitan-prop1.png`、`looptitan-stepsize.png`（本轮生成）；`mirror-task-contribution.png` 属同运行包 robodojo 线程，非本线程产物。
- 工作区忽略区：`code/LoopTitan`（官方克隆 @a9f526a）、`code/probe-venv`、`code/raw_compare/`（8 份完整 compare 输出）、`code/budget_audit.json` 等工作副本、`drafts/looptitan-probe/`（阶段 A 原始探针与 SMELT/Foil 文本）。
- 论文原图（报告选用）：`drafts/images/looptitan-2611.34821-2611.34821/`（Fig.1=img-07、Fig.5a=img-01、Fig.5b=img-02、Fig.B2=img-05、Fig.B3=img-06）。
