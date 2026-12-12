# kla-2602.10743 — Kalman Linear Attention：并行贝叶斯滤波作为序列混合器

论文：Kalman Linear Attention: Parallel Bayesian Filtering For Efficient Language Modelling and State Tracking（arXiv 2602.10743v2，2026-02-11 提交 / 2026-06-10 v2，ICML 2026 接收；Edinburgh，Shaj / Barker / Scannell / Szecsenyi / Crowley / Storkey）。
代码：https://github.com/vaisakh-shaj/kalman-linear-attention（本线程克隆于 `code/kalman-linear-attention/`，2026-12-12 核实）。

本文件自足：不依赖原论文或任何外部上下文即可复核全部推理与数字。

## 0. 结论速览

1. **KLA 是"不确定度感知线性注意力"主线的第一个成文实现**：把对角线性高斯滤波改写为信息形式，精度递推成为 2×2 Möbius（分式线性）映射、均值递推成为仿射映射，二者都可结合律并行扫描——精确贝叶斯滤波与 O(log T) 并行深度在语言模型里兼容。用户的独立推导（信息形式 KF ≅ 线性注意力）被论文逐条兑现（§6 对照表）。
2. **机制探针证实 p（过程噪声）是承重机制而非参数化外衣**：精度天花板 λ*=(1-ā²)/p̄ 被数值精确命中（p=1e-3→190、p=1e-2→19/20）；p=0 时精度无界增长（实测 1.9e11）导致写入全冻结（改写分数 0.001、新键写入 0.000、晚期写入 0.000），p>0 保持可塑性（p=0.1 时改写分数 0.312）。
3. **"新键放行、重复抑制"在 KLA 中真实存在，但它是内嵌时钟**：新键与重复键的写入对比度以 ā^(2Δt) 衰减（ā=0.99、gap=35 时 novel 0.413 > repeat 0.332；ā=0.9 时对比度耗尽）——2026-12-11 记忆的"单标量判据内嵌时钟"担忧在 KLA 内部实锤，KLA 的回答是拥抱它（fading memory）而非逃避它。
4. **三臂缩配训练**（带冲突改写的 in-context recall，单层 d_model=64，1000 步，CPU）：learned-p 66.8%/74.7%（改写/干净键）> p=0 60.3%/68.9%（末值 loss 0.675 vs 0.945；精度谱相差 7 个数量级）——过程噪声承重；公平实现的规范 GLA 型 74.8%/74.2% 在此尺度最强且无冲突罚差，KLA 的冲突罚差（-7.9pp）恰被 §4 探针的"高精度坐标写入受抑"预言。缩配结论，限方向性（§5）。
5. **与 KDN（Kalman Delta Networks，2609.07816）构成对偶赌注**：KLA 把信念按（通道×状态槽）对角因子化——精确但无跨维相关；KDN 保留键空间稠密协方差信息——必须做变分近似才可扫描。两篇独立工作都把 delta-rule 家族追认为"无协方差近似的卡尔曼联想记忆"。

## 1. 白板底稿：动机 → 洞见 → 方案

**前人卡在什么具体矛盾上。** Mamba/GLA 一族为拿到线性复杂度，把状态更新做成线性/仿射递推（H_t = G_t⊙H_{t-1} + k_tᵀv_t）。这带来两个具体代价：(a) 表达力受限——线性递推的状态追踪能力被钉在 TC⁰ 一类高度并行的电路复杂度上，A₅ 置换合成这类 NC¹ 完全问题需要深度随长度增长（Merrill et al. 2024）；(b) 状态是点估计——没有"我对记忆有多确信"的量，写入强度只能靠输入侧门控启发式决定。而经典卡尔曼滤波侧刚好相反：有原则性的不确定度传播（Riccati 递推），却被视为天然串行、无法并行训练。

**本作动了哪一处最小关键改动。** 把对角线性高斯滤波改到**信息形式**（用精度 λ=1/P 与自然参数 η=μ/P 表示信念），此时：
- 预测步（不确定性增长）与更新步（证据注入）合并成一步后，精度递推是 **Möbius 映射** λ_t = [(1+p̄φ)λ_{t-1} + ā²φ]/[p̄λ_{t-1} + ā²]，其中 φ=k²Λ^v 是本 token 在该坐标注入的证据精度；
- 2×2 Möbius 矩阵按矩阵乘法复合——**结合律扫描（associative scan）直接适用**，O(T) 功、O(log T) 深度，与 Mamba 的训练并行性同档。

**为什么这么做有效、代价是什么。** 有效：非线性不再来自输入依赖的 Δ_t（Mamba 的做法），而来自精度递推本身的分式结构——门 ρ_t=1/(ā²+p̄λ_{t-1}) 是**历史依赖**的：积累证据越多（λ 高），对新证据越挑剔。代价：信念被因子化到对角（每 (m,s) 一个标量滤波器），放弃全部跨维协方差；动力学取时不变（ā、p̄ 是静态参数），选择自由度比 Mamba 少；数值上需要 trace 归一化维持稳定（§3.4）。

**读者最容易忽略的一点**：KLA 的"精确"是对**它自己的对角因子化模型**精确，不是对一般稠密协方差卡尔曼滤波精确——论文脚注 2 明说 "KLA's covariance/precision remains diagonal throughout"（论文 p.7）。报告引用时必须带上这个限定。

## 2. 源码追踪（官方仓逐行锚点）

仓库状态（2026-12-12 核实）：`src/kla` 包 + `tests/`（73 个测试）+ `docs/` 齐全；PyPI 可装（`uv pip install kla`）；torch/triton/cuda/mps 四后端；**`experiments/` 训练复现代码与 `main.py` 标注 "Coming Soon"，无任何预训练权重**——论文全部训练数字当前不可直接复验。

核心机制的全部承载文件（相对仓库根）：

| 位置 | 内容 |
|---|---|
| `src/kla/ops/kla_ops.py:9-14` | 扫描方程总纲（predict/update/gain/info vec/readout 五行） |
| `src/kla/ops/kla_ops.py:47-61` | `KLAState(λ,η)`、`init_state`（单位先验：精度 1、均值 0） |
| `src/kla/ops/kla_ops.py:145-178` | `_sufficient_stats`：φ=Λ^v⊗k²、r=(v·Λ^v)⊗k；**注意** CUDA 核对 φ 做 `fmaxf(raw_phi, 1e-12)` 且反向用 mask——在 k≈0 处静默杀掉流入 Λ^v 与 k 的梯度；torch 路径默认不 floor（linear Möbius 下 φ=0 恰是"无证据纯预测"，数学上正确） |
| `src/kla/ops/kla_ops.py:188-290` | `kla_scan_torch`：Möbius 精度扫描 + 仿射均值扫描；`mobius_impl="linear"`（默认，trace 归一化 2×2 复合）与 `"log"`（logaddexp，参考实现）；`decode_from_prior` 输出一步 ahead 预测 |
| `src/kla/ops/kla_ops.py:293-331` | `kla_step`：单步递推（自回归解码路径；φ 恒 clamp_min(1e-12)） |
| `src/kla/ops/kla_ops.py:64-116` | `_mobius_combine_log` / `_mobius_combine_tracenorm`：2×2 复合的两种表示；trace 归一化正确性论证见 docstring（本线程在 §3.4 复述并独立核对） |
| `src/kla/layers/kla_layer.py:105-143` | 参数化：Δ（静态可学习 [M,S]）、λ_log（连续衰减 a=-exp(λ_log)）、p_log（过程噪声 exp）或 buffer（fixed/zero 模式）、obs_noise_bias |
| `src/kla/layers/kla_layer.py:161-209` | 初始化：p₀=3\|a\|Δ 启发式；观测方差初值 1/d_state；λ_skip 初值 -1 |
| `src/kla/layers/kla_layer.py:232-264` | `_continuous_params`/`_discretize`：OU 离散 ā=e^{Δa}、p̄=p/(2\|a\|)·(1-e^{-2\|a\|Δ})；ZOH 备选 |
| `src/kla/layers/kla_layer.py:268-307` | `_project_sensors`：sensor_proj 产生 v/logσ²_v/k/q；σ²_v=softplus+floor(1e-4)，Λ^v=1/σ²_v；qk_norm 对 k、q 做 L2 归一 |
| `src/kla/layers/kla_layer.py:371-425` | `forward`：in_proj→conv→scan→λ_skip→SiLU 门控→out_proj；`return_variance=False` 默认（方差不出层） |
| `src/kla/configs.py:44-240` | 全部消融旋钮（discretization ou/zoh、process_noise_mode learned/fixed/zero、value_rank conv/full/auto、var_rank、mobius_impl、scan_impl 等） |

读码要点（写报告可直接用）：
- **R（观测噪声）是逐通道、逐 token、输入依赖的**：σ²_v 由 z 经低秩投影（auto=⌈d_model/8⌉）产生——这是 KLA 的"选择性"来源之一；**Q（过程噪声）与衰减 a 是静态可学习参数**（Δ 也不随输入变）——与 Mamba 用输入依赖 Δ 做选择正交。
- **不确定度进前向的两条路**：后验均值读出 η/λ（按置信度归一化检索）与状态依赖遗忘门 f_t=ā/(ā²+p̄λ_{t-1})。**方差本身默认不出层**（`return_variance=False`；论文 §5.5：层间只传均值，完整后验传播留作未来工作）——"P 是否被下游使用"在默认 LM 配置下的答案是：只在本层门控与归一化里用，不向下游传播。

## 3. 推导重证与辨析（Q2，零算力主力）

### 3.1 Theorem 1 / Theorem 2 / Corollary 2.2 重证（展开全部跳步）

对角线性高斯模型（论文 Eq. 7-9 的标量情形；多变量对角情形逐坐标相同）：

- 先验动力学：z_t = ā·z_{t-1} + ε_t，ε~N(0, p̄)
- 观测（token 证据）：v_t = k_t·z_t + ν_t，ν~N(0, (Λ^v)⁻¹)

**矩形式一步**（Kalman）：
- 预测：μ^prior = ā·μ_{t-1}；P^prior = ā²P_{t-1} + p̄
- 更新：K = P^prior·k/(k²P^prior + (Λ^v)⁻¹)；μ = μ^prior + K(v−k·μ^prior)；P = (1−Kk)P^prior

**信息形式**（λ=1/P，η=μ/P）：
- 预测步（论文证明 Step 1 的展开）：λ^prior = 1/P^prior = 1/(ā²P_{t-1}+p̄)。分子分母同乘 λ_{t-1}：**λ^prior = λ_{t-1}/(ā² + p̄·λ_{t-1})**——这就是用户推导里的"广义遗忘门" (AΛ⁻¹Aᵀ+Q)⁻¹ 的标量对角版。
- 更新步：**λ_t = λ^prior + k²Λ^v**（精度加法累积），**η_t = η^prior + k·Λ^v·v**，其中 η^prior = λ^prior·μ^prior = λ^prior·ā·λ_{t-1}⁻¹·η_{t-1}。
- 消元得 Möbius 形式：λ_t = λ_{t-1}/(ā²+p̄λ_{t-1}) + φ，φ:=k²Λ^v。通分：λ_t = [(1+p̄φ)λ_{t-1} + ā²φ]/[p̄λ_{t-1} + ā²]。
  **与代码的一致性**：代码（kla_ops.py:242-248）用 A=(1+p̄φ)/ā²、B=φ、C=p̄/ā²、D=1——是把论文 M_t=[[1+p̄φ, ā²φ],[p̄, ā²]] 整体除以 ā²。Möbius 映射 (aλ+b)/(cλ+d) 对 (a,b,c,d) 的整体缩放不变（射影等价），故两式同一映射。
- Theorem 2（均值仿射）：f_t := λ^prior·ā·λ_{t-1}⁻¹ = **ā/(ā²+p̄λ_{t-1})**（历史依赖遗忘门），η_t = f_t·η_{t-1} + k·Λ^v·v。系数 f_t 由已扫描出的精度路径决定——两个扫描解耦：先扫精度（2×2 Möbius 复合），再扫均值（仿射复合 (f,b)⊕(f',b')=(ff', fb'+b')）。
- Corollary 2.2（矩形式门控 RNN）：μ_t = η_t/λ_t，代入 η_{t-1}=λ_{t-1}μ_{t-1} 与 λ^prior=λ_t−φ_t：
  **μ_t = ā·(1 − φ_t/λ_t)·μ_{t-1} + (k·Λ^v/λ_t)·v_t**。
  这正是"按不确定度归一的写入"：写入对新值 v 的权重是 k·Λ^v/λ_t，旧值的保留份额是 1−φ/λ——**φ/λ 就是写入增益，λ 是该坐标的累积证据（置信度）**。
- 在线学习解读（论文 §4.3）：上述 μ_t 是精度加权最小二乘
  L_t(μ) = Λ^v·(kμ−v)² + ρ_t·λ_{t-1}·(μ−āμ_{t-1})²，ρ_t:=1/(ā²+p̄λ_{t-1})
  的闭式解（对 μ 求导为零即得；λ^prior=ρ_t·λ_{t-1}）。即**滤波一步 = 一步以置信度为权重的岭回归**——Longhorn/Mesa 一脉的 online-learning 视角在 KLA 里以"精度加权"的形式出现，这是 Table 3 中唯一带精度权重的目标函数。

### 3.2 对偶结构：真正把"精确"与"可并行"兼容的是对角因子化，不是信息形式本身

论文摘要把并行性归因于信息形式重参数化。更准确的说法是：

- **对角情形下，协方差（矩）形式的递推同样是 Möbius 映射**。预测 P^prior=ā²P+p̄ 是仿射；更新 P=P^prior·r/(k²P^prior+r)（r=(Λ^v)⁻¹）是 P^prior 的 Möbius 映射；仿射∘Möbius 仍是 Möbius。KDN 的对角/各向同性近似的"不确定度递推是 Möbius"用的正是这一侧。
- **稠密（一般线性高斯）情形**，Riccati 递推也仍是矩阵分式线性（Möbius）映射——Särkkä & García-Fernández (2020) 的时域并行滤波正是靠把每步提升为增广矩阵元组（线性情形 5 元组）来实现结合律扫描。
- 因此 KLA 相对 Särkkä 的真实增量不是"发现 Möbius"，而是：**对角因子化后，增广坍缩为逐坐标的标量 2×2 矩阵**——无需任何增广表示，GPU 友好（论文 Related Work "no such augmentation is needed" 的精确含义）。
- 代价即边界：因子化丢掉一切跨坐标相关。KDN 赌另一边（保留键空间稠密协方差信息，用 mean-field 变分投影 + 信息尺度修正换可扫描性）。两个赌注不可同取，这是本领域当前真实的结构分叉。

### 3.3 p=0 究竟坍缩了什么（论文表述的精确化）

论文说"p=0 把 Möbius 精度递推坍缩为固定门线性递推"。精确地说：

- **信息形式均值门**：f_t = ā/(ā²+p̄λ_{t-1}) → p̄=0 时 f_t=1/ā 为常数——η 递推变成固定系数仿射扫描（若再取 k 时不变，Theorem 3 给出 FFT 卷积形式）。
- **但矩形式写入门仍历史依赖**：Cor 2.2 的写入门 k·Λ^v/λ_t 里，λ_t = ā⁻²λ_{t-1}+φ_t 依旧累积历史——p=0 并没有让"按累积证据归一的写入"消失。
- **p=0 真正移除的是精度上界**：λ_t = ā^{-2t}λ₀ + Σ_s ā^{-2(t-s)}φ_s 无界增长 ⇒ 晚期写入增益 φ/λ_t→0，记忆冻结（"overconfident"的机制含义）。实测：p=0 臂 t=260 时 λ≈1.9e11，改写/新键/晚期写入深度全部 ≤0.001（§4）。
- **数值后果**：float32 下 λ≈ā^{-2T} 溢出（ā=0.99 时 T≳3800 即触 3.4e38）；论文报告 p=0 在预训练尺度" frequently destabilises training and diverges to NaNs"——与该机制一致。

### 3.4 trace 归一化的数值稳定性（独立核对）

torch 默认 `mobius_impl="linear"` 把每个 2×2 Möbius 叶子表示为 (A,B,C,D) 并在每次复合后除以迹 (A+D)。正确性论证（kla_ops.py:76-108 docstring 给出，本线程独立重推核对）：

1. 叶子全部逐元素为正：A=(1+p̄φ)/ā²>0、B=φ≥0、C=p̄/ā²>0、D=1>0；正矩阵对乘法封闭 ⇒ 扫描树每个节点为正。
2. 归一化后 A+D=1 且均正 ⇒ A,D∈(0,1)，对角永不爆。
3. 行列式可乘：叶 det=(1+p̄φ)/ā²−φp̄/ā²=1/ā²>0；归一化除以 (A+D)²>0 ⇒ det 恒正。
4. B·C = AD−det < AD ≤ 1/4——B、C 单个可超 1 但不能同时大，乘积被钉住。
5. λ 对 (A,B,C,D) 的整体缩放不变，归一化只买数值范围、不改映射值。
6. 长序列极限：det→0（滤波器遗忘初始条件），复合映射收敛到秩 1 投影——稳定不动点而非漂移。

标定实测（§4.1）：fp64 下 doubling 扫描、associative 扫描、顺序参考三方最大绝对差 5.7e-14。

### 3.5 KLA / Särkkä 时域并行 / KDN 三方结构对照

| | KLA (2602.10743) | Särkkä & G-F 2020 | KDN (2609.07816) |
|---|---|---|---|
| 信念状态 | 对角精度 λ + 信息均值 η，每 (通道 m×状态槽 s) 一对标量 | 全协方差（一般线性高斯） | 键空间协方差：精确为 d_k×d_k 稠密，近似为对角/各向同性 |
| 精确性 | 对其因子化模型**精确** | 精确 | **近似**（对角预测先验条件下均值精确，协方差 reverse-KL 投影 + 信息尺度 μ 修正） |
| 扫描对象 | 逐坐标 2×2 Möbius（精度）+ 仿射（均值） | 增广矩阵元组的结合律扫描 | 逐通道 2×2 Möbius（对角）/标量（各向同性） |
| 需要增广? | **否**（因子化使增广坍缩） | 是（线性情形 5 元组提升） | 否（近似后） |
| 动力学 | OU，ā/p̄/Δ 时不变静态参数 | 一般线性高斯 | 学习的转移 D_t（delta-rule 血统，GDN 式） |
| 写入形态 | 信息形式证据累积（无显式残差） | — | 显式残差/delta 写 + 卡尔曼增益（DeltaNet=其静态定噪极限） |
| 规模 | 45M/180M，1.8B/10.9B tokens | — | 750M/1.3B |
| 观测模型 | 逐 (m,s) 标量观测（完全因子化似然） | 向量观测 | 键条件向量观测（一次量测约束整个键方向→稠密后验相关） |

## 4. 机制探针（Q1 之机制层，raw-op 级）

**方法**：直接驱动官方 `kla.ops.kla_step`（顺序参考实现），手设动力学，无训练。所有臂同输入流、同 fp64 精度。事件流（S=16，键取基向量 e0/e1/e2，单位值精度）：

- t=5 写入 (k1, v=+1)；t=40 **重复冲突** (k1, v=−1)；t=41 **新键** (k2, v=+1)；t=200 **晚期新键** (k3, v=+0.5)；查询于 t∈{20,39,60,100,150,199,205,259}。

**标定臂（先行，校准纪律）**：fp64 下 `kla_scan_torch(doubling)`、`kla_scan_torch(associative)`、`kla_scan_reference`（kla_step 循环）三方最大差 5.7e-14；prefill+逐步解码 vs 全扫描差 1e-15；p→0 极限相对差 1.3e-15。**附带的数值发现**：p=0 时 λ 增至 4.9e3（ā∈0.9-0.99、L=32），y=η/λ 的绝对误差被大数相消放大到 1e-6 级——p=0 臂的数值病态是机制性的（精度无界），不是实现缺陷。

**结果总表**（channel 均值；完整数字在 `code/results/probe_gating.json`）：

| 臂 | λ* 理论 | λ_max 实测 | 改写分数↑ | 新键写入深度↑ | 晚期写入深度↑ |
|---|---|---|---|---|---|
| p=0（确定性） | ∞ | 1.9e11 | 0.001 | 0.000 | 0.000 |
| p=1e-3 | 190 | 190 | 0.006 | 0.005 | 0.002 |
| p=1e-2 | 19 | 20 | 0.046 | 0.045 | 0.022 |
| p=1e-1 | 1.9 | 2.9 | 0.312 | 0.310 | 0.155 |
| ā=0.99, p=1e-2 | 1.99 | 3.02 | 0.332 | **0.413** | 0.167 |
| learned（训后均值 ā=0.976, p̄=0.00267，λ*≈17.8） | 17.8 | 17.8 | 0.115 | 0.148 | 0.026 |

learned 臂解读：训练把动力学落点放在"有界且可塑"的区间——天花板与 p=1e-2 臂相近（17.8 vs 19），但改写/新键写入深度约为其 2.5 倍（0.115/0.148 vs 0.046/0.045），且保持新键>改写的放行次序。这与 §5 中 learned-p 训练臂优于 p=0 训练臂互相印证。

判定：

1. **精度天花板精确成立**：p>0 时实测 λ_max 与 (1-ā²)/p̄ 三位有效数字吻合（190/190、19/20）；轨迹图见 `assets/probe_lambda_trajectory.png`（p=0 线性飙升 vs p>0 贴住虚线天花板）。
2. **p=0 = 冻结的记忆**：三个写入指标全零。论文"without injected process noise the posterior precision accumulates unbounded, making the filter overconfident"的机制版：置信度无上界 ⇒ 写入增益 φ/λ→0 ⇒ 既是"忘不掉旧值"也是"学不进新值"。
3. **p 控制可塑性窗口**：改写分数从 p=1e-3 的 0.006 单调升到 p=1e-1 的 0.312（约 50 倍）。写入深度 ≈ φ/(λ*+φ)——与解析预测一致。
4. **"新键放行"存在但内嵌时钟**：ā=0.99 时新键写入 0.413 > 重复键改写 0.332（重复键坐标的 λ 仍高于从未写入坐标）；ā=0.9 时 35 步 gap 后对比度衰减殆尽（0.045 vs 0.046）。对比度以 ā^(2Δt) 衰减——**KLA 的新异判据是一台内嵌时钟**，与 2026-12-11 记忆对单标量判据的批评同构；KLA 的立场是接受衰减（fading memory）。
5. **成对判据在 KLA 状态中可实现，但分辨力依赖参数化**：事件时刻的 (新息模长 |v−k·μ^prior|, 预测方差 kᵀP^priork=1/λ^prior) 已从状态轨迹提取（`assets/probe_innovation_quadrant.png`，六臂全入图）。快衰减臂（ā=0.9）中改写与新键的坐标几乎重合（先验方差都被精度天花板拉平）；慢衰减臂（ā=0.99：改写 0.494 对首写 0.943）与 learned 臂（0.125 对 0.761）中三类事件在平面上分离。结论：成对判据的可用区间由参数化的置信度轨迹速度决定——2026-12-11 象限判据假设得到实现级支持并附带该边界。

## 5. 三臂缩配训练（Q1 learned-p + Q3 归因）

**任务**：带冲突改写的 in-context recall（T=96，词表：键 0-7/值 0-7/噪声 8-15）。序列：6 个 (键,值) 对 → 32 噪声 → 3 个冲突改写（同键新值，迫使覆写）→ 26 噪声 → 20 个查询位（给键，要求给**最新**值）。损失只在查询位。该任务把"覆写可塑性"变成可测指标：改写键的查询准确率。

**配置**：单层，d_model=64，d_state=16，expand=2（M=128，状态 M×S=2048 与论文 MAD 单块同量级），batch=16，Adam lr=3e-3，1000 步，种子 0，CPU（AMD Ryzen 9 PRO 8945HS，16 核）。三臂仅换混合器：KLA（learned p，官方默认配置）/ KLA p=0（process_noise_mode="zero"）/ GLA 型（同脚手架的 S_t=g_t⊙S_{t-1}+k_t v_tᵀ、z_t=g_t⊙z_{t-1}+k_t、y=Sq/zq，g_t 为输入依赖逐通道门——KLA 论文 Eq.(4)+键质量归一化的最小实现）。

**尺度声明**：这是缩配方向性实验（d_model 64 vs 论文 128/496/1360；单层 vs 12/24 层；1 种子 vs 5 种子），**不是论文实验的复现**；官方训练代码未发布（experiments/ Coming Soon），论文数字无法对拍。

**结果**（256 条评估序列的查询准确率；完整记录 `code/results/train_results.json`）：

| 臂 | 改写键 acc↑ | 干净键 acc↑ | 末值 loss | 学到的动力学 |
|---|---|---|---|---|
| KLA（learned p） | 66.8% | 74.7% | 0.675 | ā≈0.976（0.477–0.9996），p̄≈0.00267（1.2e-6–0.035），逐坐标 λ* 均值≈168.5 |
| KLA（p=0） | 60.3% | 68.9% | 0.945 | λ*→4.3e10（无界，数值即病态） |
| GLA 型（规范正特征） | **74.8%** | 74.2% | 0.607 | 无精度状态；g 初始 0.982 可学 |

判定与解读：

1. **过程噪声是承重的**：learned-p 对 p=0 在两类查询上都赢（+6.5pp/+5.8pp；末值 loss 0.675 vs 0.945），方向与论文 p 消融一致。学到的 p̄≈0.0027 对应**松而有限**的置信度天花板（逐坐标 λ* 均值≈168；按标量均值折算 17.8）——模型要的是"有界可塑"，不是"冻结的高置信"。
2. **KLA 的冲突罚差被机制探针预言**：learned-p 臂改写键比干净键低 7.9pp，而 GLA 型无此罚差（74.8 vs 74.2）。这正是 §4 探针的预测——KLA 在高精度坐标上写入增益 φ/λ 被抑制，覆写旧关联更难；GLA 型的衰减记忆不累积"自信"，覆写无阻力。**不确定度积累是双刃剑**：换来选择性，付出覆写阻力。
3. **缩配尺度上 GLA 型总体最强**（74.8/74.2）——这与论文自己的数据一致而非矛盾：论文承认 MQAR 低维区 delta-rule 最强、KLA 在 d=256/2 块才反超，且 KLA 在干净复写类任务（LAMBADA）上自认偏弱。本任务（单层、小维度、含冲突改写）恰在 delta-rule/线性基线的优势区。
4. **实现层教训（对报告有用）**：极简 GLA 若用带符号键的 `(S·q)/(z·q)` 点积比读出，分母是随机游走会穿零，读出爆炸到 ±1e6、训练完全失败（copy 任务都学不动，初始梯度范数 1e4–1e5）；换 canonical 正特征映射 φ=elu+1（键与查询两侧）后立即正常。**KLA 没有这个病**：它的归一化是逐坐标的 η/λ，λ=k²Λ^v 累积恒正，不在求和之后做点积比——这与它用 k² 累积精度是同一个稳定性选择。
5. **精度谱直接可视化"过度自信"**：训练后对 batch 平均的 M×S 精度矩阵做 SVD——p=0 臂的奇异值停在 1e11–1e12，learned-p 臂停在 ~1e4（过程噪声把精度压回天花板），两者相差 7 个数量级（`assets/train_spectra.png`）。这同时是 MEMORY.md 支线"对状态/精度做 SVD 看谱"判据的一次实操：谱的绝对水平诊断滤波器是否过信，谱的形状诊断记忆是否低秩固化（本例两臂谱形都接近平坦，说明 1000 步内没有形成低秩技能固化）。
6. **速度对照**（CPU，同 batch/长度）：GLA 型 45 ms/step vs KLA torch 后端 646 ms/step（约 14×）。KLA 的 torch 参考实现物化全部扫描中间量；CUDA 核（论文的 350× 叙述对象）才免掉这一开销。报告引用加速数字时应注明后端。

（附注：第一轮 GLA 训练因上述读出 bug 与 sigmoid 门控 0.5 初始化失败，loss 恒在 ln8≈2.08；诊断与修复过程见 `code/diag_gla.py`。两 KLA 臂的 loss 曲线取自原运行日志，逐 100 步记录于 `code/results/train_results.json`。）

## 6. 前作与横向邻里坐标

**承重前作**：
- **GLA（Yang et al. 2023, 2312.06635）**：KLA 继承其"线性注意力=门控 RNN"框架、扫描训练范式与脚手架。一个可写进报告的精确差别：GLA 在两次写入之间读出**恒定**（S 与 z 同率衰减，比值不变），KLA 的读出按 ā^Δt **衰减**（OU 先验均值回归，fading memory）——KLA 的记忆天生会忘，GLA 的记忆天生驻留。
- **Mamba（Gu & Dao 2023）**：选择性来自输入依赖 Δ_t；KLA 的 ā/p̄/Δ 静态，选择性改由（输入依赖的观测精度 Λ^v）+（历史依赖的精度门 ρ_t）承担。
- **Särkkä & García-Fernández 2020**：贝叶斯滤波时域并行的先行者（增广元组前缀和）；KLA 证明对角因子化使增广不必要（§3.2）。
- **MesaNet（2506.05233，ICLR 2026）/ Gated KalmaNet（Peng et al., CVPR 2026）**：同走"每 token 闭式解回归"，但无转移动力学/过程噪声，且需迭代求解器（共轭梯度/Chebyshev）；KLA 闭式扫描、无内层求解器。

**横向邻里**：
- **KDN（2609.07816，已缓存全文精读）**——最锋利的对照，见 §3.5 表。补充两点 KDN 自己的证据：其 overwrite 分析说明对角投影在"已观测联合键方向"上过度自信（故引入信息尺度 μ）；其定位原文（line 425）："Kalman Linear Attention also tracks uncertainty with a scan-parallel information-form filter, but factorizes its belief over feature/state-expansion coordinates under time-invariant OU dynamics. KDN instead observes an associative matrix through vector-valued, key-conditioned measurements." **开源状态对照**（2026-12-12 核实）：KDN 仓（ngocbh/kalman-delta-networks）发布了 Triton 生产核 + PyTorch 参考递推 + 1.3B 配置 + 分布式训练驱动（基于 GDN-2/LitGPT/FlashLinearAttention，需 CUDA/H200）；KLA 仓只有层包+测试，训练代码 "Coming Soon"。就"可复现其论文训练"而言 KDN 走得更远；就"读懂并复用机制"而言 KLA 的 torch 参考实现已足够（本线程全部实验即基于它）。
- **Born Attention（2612.02459，已缓存）**：量子测量视角的精确线性注意力；其"长上下文的主变量是遗忘/稀释"的结论与 KLA"过程噪声=受控遗忘"互为旁证（次级邻里）。
- **TTT/快权重线**（MEMORY.md 支线）：KLA 的 Cor 2.2 把滤波写成每 token 一步回归——与"线性注意力=快权重在线学习"（Longhorn 等）无缝对接；KLA 的贡献是给这步回归配上了**由不确定度自动调节的学习率**（φ/λ）。

## 7. 命中的记忆条目：验证 / 推翻 / 细化

| 记忆 | 状态 | 说明 |
|---|---|---|
| MEMORY.md"不确定度感知的线性注意力"同构（Λ=归一化项、H=键、白化量测=值、更新=秩-r 外积、预测步=广义遗忘门） | **验证** | 论文逐条兑现；精确化：值以自然参数 v·Λ^v=v/σ² 进入（精度加权，非严格白化 v/σ） |
| MEMORY.md 开放问题"非线性写入核（EKF/UKF）取舍" | **保持开放** | KLA 不做 EKF：非线性全部放在精度递推，观测模型保持线性高斯 |
| 2026-12-11"保留判据=成对量（新息模长，键方向先验方差）" | **验证+细化** | KLA 状态实现该成对量（§4 判定 5）；但新异-冗余对比度是内嵌时钟（ā^(2Δt) 衰减）——KLA 拥抱时钟（fading memory），未逃离它 |
| 2026-12-11"delta rule=常增益 KF；缺的是把新息除以预测方差的能力" | **验证+文献化** | KDN 证明 DeltaNet/GDN/KDA=无协方差近似的卡尔曼联想记忆；KLA 是精确对角滤波；KLA 的 φ/λ 正是"新息/预测方差"型门控 |
| 2026-12-11"单标量判据内嵌时钟" | **在 KLA 内实锤** | §4 判定 4 |
| 2026-11-30 Stable GDN-2 线（状态稳定性） | **呼应** | KLA 用 OU 均值回归先验+精度天花板做稳定性，另一条路；论文报告无 OU 时深栈训练不稳 |

## 8. 证据来源分级

- **独立核验（本线程动手）**：标定（三方 5.7e-14）、机制探针全部数字（probe_gating.json）、三臂训练全部数字（train_results.json）、源码行级锚点（§2）、trace 归一化稳定性重推（§3.4）、λ*=(1-ā²)/p̄ 解析-数值对照。
- **论文自报（未复验）**：MAD/MQAR/A5/常识基准分数、350× 加速、billion-token 训练稳定性、p 消融的任务级数字（-14.9/-12.1）。本线程缩配训练与论文 p 消融方向一致（ selection 类任务对 p 敏感），但规模不可比。
- **第三方论文自报**：KDN 的 750M/1.3B 提升与其 overwrite 分析；MesaNet 的 billion 级结果。

## 9. 开放问题（含具体卡点）

1. **非线性写入核（EKF/UKF）在并行扫描下的取舍**——卡点：需要非线性观测模型的可并行信息滤波实现；论文与官方仓均未提供（experiments/ "Coming Soon"）。这是 KLA 家族明示的方向（论文 Limitations：目前刻意取线性高斯最简假设）。
2. **论文尺度复现**——卡点：官方无训练脚本与权重。本线程全部训练为缩配（d_model=64、单层、1 种子），结论限方向性。
3. **层间方差传播**——卡点：同上（训练管线未发布）；论文 §5.5 明说当前只传均值，"single posterior sample performs comparably"，完整后验传播留作未来。
4. **KLA 的时钟问题能否解**——探针显示新异对比度以 ā^(2Δt) 衰减；若要"不随到达顺序褪色的保留判据"，可能需要携带"键身份"的额外状态（2026-12-11 的分桶/成对量方向）——本线程未测试，属下一轮可做的小实验。

## 10. 重跑命令与资产清单

环境（一次性）：`uv venv code/kla-env --python 3.11 && uv pip install --python code/kla-env/bin/python torch --index-url https://download.pytorch.org/whl/cpu && uv pip install --python code/kla-env/bin/python numpy matplotlib pillow`

全部命令以工作区根为 cwd（相对路径）：

```bash
# 标定臂（必须先于一切探针）
code/kla-env/bin/python runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/calibrate_scan.py
# 机制探针（读 learned_dynamics.json 时自动追加 learned 臂）
code/kla-env/bin/python runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/probe_gating.py
# 三臂缩配训练（KLA learned-p / KLA p=0 / GLA 型；~11 min/臂 CPU）
code/kla-env/bin/python runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/train_retrieval.py --steps 1000 --arms kla,kla_p0,gla
# 仅评估已存模型
code/kla-env/bin/python runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/train_retrieval.py --eval-only --arms kla,kla_p0
# GLA 诊断（copy 任务 + 梯度范数 + 归一化消融）
code/kla-env/bin/python runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/diag_gla.py
# 重画训练图（注入原日志的 kla/kla_p0 loss 曲线）
code/kla-env/bin/python runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/finalize_figs.py
# 资产加工（裁边/缩放/示意图）
code/kla-env/bin/python runs/2026-12-12-kla-wm4vla/kla-2602.10743/code/prep_assets.py
```

**本包资产**：`code/calibrate_scan.py`、`code/probe_gating.py`、`code/train_retrieval.py`、`code/diag_gla.py`、`code/finalize_figs.py`、`code/prep_assets.py`、`code/results/{probe_gating.json, train_results.json}`、`code/learned_dynamics.json`。训练出的模型权重（每个 ~160KB）不留在包内（校验器禁权重），存于被忽略的 `code/kla-probes/`，可用脚本以种子 0 重训复现。
**运行级 assets/**：`paper_fig2_ou_to_mobius.png`（论文 Figure 2：OU→离散 SSM→Möbius 扫描，机制主图）、`paper_fig10_attention_view.png`（论文 Figure 10：等价注意力矩阵+块架构，红=遗忘门/蓝=KLA 独有不确定度项/黑=与 SSM/GLA 共享）、`paper_fig1a_a5_tracking.png`（A5 恒定深度证据）、`paper_fig6b_process_noise_ablation.png`（论文 p 消融）、`schematic_mobius_gate.png`（自绘：Möbius 精度递推如何同时门控置信度轨与均值轨）、`probe_lambda_trajectory.png`、`probe_overwrite_readout.png`、`probe_innovation_quadrant.png`、`train_curves.png`、`train_accuracy.png`、`train_spectra.png`。

论文全文缓存：`papers/architectures/kalman-linear-attention-2602.10743.md`；原始图片抽取：`drafts/images/kalman-linear-attention-2602.10743/`（img-14=Fig2、img-08=Fig10、img-10=Fig1a、img-03=Fig6b）。
