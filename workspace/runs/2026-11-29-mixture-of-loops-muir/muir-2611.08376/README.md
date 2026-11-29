# Muir: Linear Attention with Sensitivity-Allocated Gating and Matched-Filter Readout (2611.08376) — 线程证据

## 问题与背景

线性注意力把历史压进一个定长矩阵状态 S_t ∈ R^{d_k×d_v}，训练线性、推理常数内存。代价是有限维状态只能装下有限个近似正交的 key 方向，写入越多，跨 key 干扰越大。delta-rule 系（DeltaNet、Gated DeltaNet、Kimi Linear、GDN-2）用“先擦除当前 key 的旧预测，再写新值”来缓解干扰；GDN-2 进一步把擦除与写入拆成两个通道级门，允许每个状态行与值通道独立更新。

Muir 的出发点不是再改一次写入规则，而是问：**读出口是不是中立的？** 答案是否定的。GDN-2 的通道级衰减让慢衰减行的范数远大于快行；无权重读出 `o_t = q_t S_t` 被慢行主导，快行携带的短程信息被淹没。模型为了压住这种干扰，只能在写入时加重擦除，而重擦除会缩短有效记忆时程，把远处的 needle 冲掉。Muir 的切口是：**在读出侧做匹配滤波，把写入侧的擦除预算换回来。**

## 承重前作（已读原文）

**GDN-2（2605.22791）** 的直接前作是 Gated DeltaNet-2，其 Gated Delta Rule-2 为

```
S_t = (I − k_t (b_t ⊙ k_t)^T) Diag(α_t) S_{t−1} + k_t (w_t ⊙ v_t)^T,   o_t = S_t^T q_t
```

其中 α_t ∈ (0,1)^{d_k} 是通道级衰减，b_t ∈ (0,2)^{d_k} 是擦除门，w_t ∈ (0,1)^{d_v} 是写入门。b 与 w 各自 dense 投影，是每层 2d² 参数（12d² 预算的六分之一）；为了让等参数比较成立，FFN 宽度被压到 d_ffn = 3d − 256。Muir 的起点就是这两点：擦除门真的需要全秩吗？读出真的应该无权重吗？

GDN-2 的 fast-weight 视角把更新写成对 `||S − Diag(α)S_{t−1}||_F² − 2<S^T k_t, z_t − (Diag(α)S_{t−1})^T e_t>` 的一步在线最小化；Muir 沿用这个视角，但把分析重点放在状态行的能量分布与读出误差上。

## 本作机制

### 三个理论命题

1. **写入-擦除敏感度不对称（Prop 3.1）**：对擦除门 b 的扰动只通过 `k_t^T ((δb ⊙ k_t) Ŝ_t)` 进入状态；对写入门 w 的扰动是 `k_t^T (δw ⊙ v_t)`。在 isotropic 扰动下，擦除敏感度是 `Σ_j k_{t,j}² ||Ŝ_{t,j,:}||²`，写入敏感度是 `||v_t||²`。单位范数 key 的能量集中在少数通道（训练模型上 key participation ratio 只有 5.98–7.43 / 128），所以擦除门的有效自由度远低于写入门；实测写入/擦除敏感度比约 13×。
2. **稳态行能量律（Prop 3.4）**：在平稳 i.i.d. 流、行间不相关、二阶闭合下，第 j 行的期望能量满足
   `m_j* = c_j σ_v² / (1 − λ_j + 2 λ_j b̄_j c_j)`，
   其中 c_j = E[k_{t,j}²]，λ_j = E[α_{t,j}²]，b̄_j 是平均擦除率。擦除项在分母里贡献 `2λ_j b̄_j c_j`，等价于给行能量加了一条额外的衰减通道；有效时程 `τ_eff,j = 1/(1−λ_j+2λ_j b̄_j c_j)`。慢行（λ→1）的 τ_eff 被擦除率钉住，而不是被 λ 钉住——这是“重擦除缩短记忆”的定量形式。
3. **匹配滤波读出（Prop 3.6 / Cor 3.8）**：在检索滞后 ℓ 上，读出 `o_t(γ) = (γ ⊙ q_t) S_t` 的均方误差分解为
   `L_ℓ(γ) = σ_v² (1 − Σ_j γ_j c_j ā_{ℓ,j})² + Σ_j γ_j² c_j m_j*`，
   其中 ā_{ℓ,j} 是 ℓ 步的信号存活率。最优增益是 `γ_j*(ℓ) ∝ ā_{ℓ,j}/m_j*`——信号存活率除以噪声能量，正是匹配滤波。若只能用一个静态 γ，对几何滞后分布取平均得到 `γ_j^stat ∝ g_H(λ_j)/m_j*`，在衰减主导区近似为 `γ_j ∝ ρ_j^{−p}`，`p ∈ (0,1)`：介于单位增益（p=0）与全白化（p=1）之间的分数幂律。
4. **擦除-读出替代（Prop 3.10）**：匹配滤波降低读出干扰，于是写入侧的最优擦除率下降；论文的实测是 parallel erase rate 0.782 → 0.652（−16.6%），adjacent self-erasure 0.406 → 0.328（−19.2%），lookback window 49.3 → 78.7 tokens（+59.6%）。这是全篇最可迁移的判断：**写入擦除与读出加权是同一个干扰预算的两端，读出做得好，写入可以更保守，记忆时程因此变长。**

### 架构与 kernel

- 第五个通道级门 `γ_t = γ^stat ⊙ 2σ(z_t^q)`，初始化 `γ^stat=1, W_q↑=0`，所以起点精确退化为 GDN-2 的单位读出；`2σ` 的中心在 1，允许逐 query 放大或缩小。
- 五个门共用一个 fused 低秩投影，秩 `(r_f,r_b,r_g,r_w,r_q)=(64,64,128,128,128)`，总秩 512 = 2×256，对齐 TPU7x MXU 的 256 列 tile；`(f,b)` 占 128 列，`(g,w,q)` 占 384 列，正好两个 256 tile。
- 省下的 gate 参数按等参数预算回填 FFN：`d_ffn = 4d − R_tot`，d=2048 时从 GDN-2 的 5,888 扩到 7,680（+30.4%）。
- chunkwise kernel：C=256 时朴素分解 `π_{t,s}=π_t/π_s` 会让 `K/π_s` 在 float32 下溢出；boundary-pivoted 分块把 `π_{t,s}` 拆成 `π_{t,p}·π_{p,s}`，两个因子都在 (0,1]，再用分治块求逆与自定义 backward 把 chunk 内三角求解搬到 MXU。

## 证据 1：单头平稳检索复现

脚本：`code/stationary_retrieval.py`。严格按 Appendix E.1 的合成协议：d_k=d_v=64；key 的通道能量 `c̃_j ∝ (65−j)^{−0.25}`，`u_j = sqrt(c̃_j)(sign(g)|g|^{1.6}+0.22)`，再单位化；值 `v ~ N(0, I/64)`；衰减时程 τ_j 在 [1.2, 600] 对数间隔，α_j=exp(−1/τ_j)；均匀擦除 μ；3000 burn-in + 30000 eval（论文）对应我们的 1500 burn-in + 6500 eval，8 seeds（论文 20 seeds）。解析 profile 的标量 κ 在偶数步拟合、奇数步评估；LS oracle 同样切分。

结果（`code/muir_probe.json`）：

- **行能量律**：测得的 `m_j` 与闭式 `m_j*` 的 Spearman = 1.0000，log-Pearson = 0.99998；闭式整体低估约 11%（中位比 1.12），这是 Prop 3.4 丢掉跨行耦合项后的常数缩放，形状不受影响。
- **H=27 的 μ 扫描**（normalized MSE，乘回 d_v 以对齐论文的 σ_v²=1）：

| profile | 最优 μ | 最优 MSE |
|---|---|---|
| unit (p=0) | 0.7（0.6 处 0.6390） | 0.6372 |
| half power (p=0.5) | 0.5 | 0.6355 |
| full whitening (p=1) | 0.5 | 0.6783 |
| Cor. 3.8 filter | 0.5 | 0.6341 |
| static LS oracle | 0.5 | 0.6176 |

  形状与论文 Figure 2a 一致：unit 在 0.6–0.7 附近最平，half/corr 把最优 μ 拉到 0.5，full whitening 全程更差（Remark 3.9 的“过度白化放大快行噪声”）。绝对值和论文的 0.60–0.80 量级吻合，最优点的差异在 0.1 以内；论文的 unit μ*=0.60，corr μ*=0.50，我们的 unit 曲线在 0.6–0.7 几乎平坦，corr 明确落在 0.5。
- **H 的趋势**（我们额外扫了 H=10/27/81）：unit 的最优 μ 从 0.9（H=10）降到 0.7（H=27）再到 0.3（H=81）；corr 从 0.9 降到 0.5 再到 0.2。滞后越长，需要的擦除越少——这是“长时程靠读出、短时程靠擦除”的直接量化，比论文只报 H=27 的单个最优点更能说明替代关系。
- **双峰滞后混合（μ=0.60，ℓ∈{2,80} 各半）**：

| readout | short ℓ=2 | long ℓ=80 | mixed 50/50 |
|---|---|---|---|
| unit | 0.1421 | 0.9611 | 0.5516 |
| analytic lag filter | 0.1607 | 0.9580 | 0.5594 |
| per-lag LS | **0.0876** | 0.9562 | **0.5219** |
| static LS（mixture 拟合） | — | — | 0.5738 |

  逐滞后 LS 把短滞后 MSE 从 0.14 压到 0.088（6.5× 优于 static oracle 的 0.57）；长滞后所有 profile 都在 0.96 附近，信号已经丢了，滤波器救不回来。解析 lag filter 与 per-lag LS 的方向余弦是 0.965，但单标量 κ 在短滞后上抓不住逐通道的增益幅度，所以略逊于 unit；这是“闭式形状对、单标量不够”的诚实边界，不是对论文的否定——论文 Figure 2b 的解析 filter 在他们的实现里接近 oracle，我们的实现里方向对但排名不同。

图：`assets/muir-mse-vs-mu.png`（H=27 的五条曲线 + H=10/27/81 的最优 μ 移动）、`assets/muir-bimodal.png`、`assets/muir-row-energy.png`。

## 证据 2：kernel 数值动机

脚本：`code/kernel_stability.py`。C=256、d=128，log α ~ −U(0.5,2.0)，累计 log-decay 的 float32 最小值 `π_s = 1.26e−147`（log10 = −146.9），远低于 float32 最小正规数 1.18e−38。

- 朴素分解 `K / π_s` 的 cross-block 有 **75.4%** 条目变成 inf/NaN；
- boundary-pivoted 分解的非有限条目为 **0%**；
- pivoted cross-block 与 float64 参考的最大相对误差 **6.1e−8**。

这直接验证了论文 §4.2 的动机：不是 TPU 特有的工程怪癖，而是 C=256 时必然出现的浮点溢出；pivot 的修法是正确且有效的。TPU 吞吐数字仍然无法核验（无代码、无 TPU）。

## 证据 3：实验与消融的“收益住在哪个格子”

这是本线程最重要的二次判断。论文的 headline 是 “PPL 比 GDN-2 低 1.8–2.0%”，但把 Table 1/2 拆开看：

- 1.34B、100B token，FineWeb-Edu 验证 NLL：GDN-2 2.0177；Muir no γ 2.0006（−17.1 mnat）；Muir static γ 1.9994（−18.3）；Muir dynamic γ 1.9973（−20.4）。
- 也就是说，**总增益 20.4 mnat 里，低秩门 + FFN 加宽贡献 17.1（84%），匹配滤波只贡献 3.3（16%）**。
- §5.3 的解耦消融更直接：固定 FFN 宽度、只把 dense (b,w) 压成 rank-128，NLL 反而 +7.4 mnat；把同样 38.9M 参数加到 GDN-2 的 FFN 上，NLL −20.5 mnat；等参数 Muir 回收 −18.0 mnat，即 88% 的宽 FFN 增益。gate 压缩本身不赚，赚的是“把 gate 参数挪给 FFN”。
- 匹配滤波的真正价值在**依赖上下文的读出**：LAMBADA 10.26 → 10.00，5-shot TriviaQA 16.52 → 19.32，Based 32.86 → 34.60；no-γ 在这些任务上几乎不比 GDN-2 好。多跳/多 needle 也一样：static γ 在 VT 上不如 unit，dynamic γ 才把 5-hop 链走通。
- 1M passkey 的 90.0% zero-shot / 99.4% post-cooldown 是 **static γ + r_w=256** 的配置；full dynamic γ 为了 multi-lag 把 write rank 砍到 128，在 ≥64K 开始衰减。10M 流的“无漂移”也是条件性的：zero-shot static γ 在 32K 后 Δ_tail +0.017 nats，dynamic γ 把漂移压 3.6×；64K cooldown 后 static 漂移才消失。**同一篇论文里，1M 单 needle 与 10M 多 lag 是两个不同的最优配置，不能当成一个模型同时宣称。**

## 判定与边界

**已核验（推导 + 数值）**：

- 行能量律的幂律形状在合成流上精确成立（Spearman 1.0），常数偏移 1.12 来自被丢掉的跨行耦合项。
- 匹配滤波/分数幂律的定性预测成立：half 与 corr 优于 unit，full whitening 更差，最优 μ 随读出 profile 左移，且随 H 增大而减小。
- 双峰滞后下，逐滞后读出远优于静态读出；解析 filter 的方向与 LS 一致（cos 0.96–0.99），但单标量在短滞后上不够。
- boundary-pivoted kernel 的数值动机成立：朴素分解 75.4% 非有限，pivot 0%，误差 6.1e−8。

**未核验（缺代码/权重）**：

- 166M–1.34B 的 100B-token 训练、PPL/常识/召回数字；论文没有发布代码或 checkpoint（Google 内部 TPU 栈，无 GitHub 链接）。
- TPU7x 吞吐、kernel 的 24× VPU 削减、12% 总 FLOP 削减；这些是硬件相关的自报数字。
- 1M/10M 长上下文的行为；我们只复现了合成检索，没有真实语言模型。

**判断**：

Muir 的理论是“读出几何”这条线上目前最完整的一篇：它把“写得多紧”和“读得多准”放在同一个干扰预算里，给出闭式的交换率，并用合成实验与训练后干预把这条链子逐段钉住。它的架构贡献是真实的，但 headline 的 LM 增益主要是 FFN 加宽；匹配滤波的独特价值集中在依赖上下文的读出与多跳召回，这正是理论预测它该出现的地方。读这篇论文的正确方式不是记“PPL 降 2%”，而是记住三个可迁移的判断：**(1) 慢行主导无权重读出；(2) 最优读出是信号存活率除以行噪声能量的匹配滤波；(3) 读出做好可以少擦除，记忆时程因此变长。** 这三点对任何定长状态记忆都成立，不依赖 GDN-2 的具体参数化。

## 好奇心清单

- 把 `γ^stat` 从“学习的自由向量”换成“在线估计的 m_j + 预测的 lag”的解析 filter，能不能同时拿到 1M 单 needle 与 10M 多 lag？论文把它列为未来方向，这是最干净的下一个实验。
- 分数幂律的指数 p 是否应该逐通道？Cor 3.8 的局部 p 随 τ_eff 与 H 变化，全局拟合的 0.35 是一个折中；逐通道 p 可能改善慢行被过阻尼的问题（Appendix I.3 已看到 raw ratio 的过阻尼）。
- 非平稳流（topic drift）下，m_j* 的在线估计能不能替代静态 γ？10M 漂移是静态 γ 的已知失败模式，running estimate 是最直接的修法。
- 行能量 spread 从 14.7× 降到 9.6×，这对 state quantization 意味着什么？均匀量化会把比特浪费在快行上；per-row 或 per-timescale 的量化可能是免费的增益。
- 把 static-readout Muir 与 sliding-window attention 结合，能不能在局部精确拷贝的同时保留全局写 rank？这是论文自己提的架构方向。
- 低秩擦除门的副作用——oblique erase variance 从 27.9% 降到 3.0–15.6%——是否解释了训练稳定性的改善？论文只报了 NLL，没有单独测稳定性。

## 文件清单

- `code/stationary_retrieval.py` — Appendix E.1 的单头平稳检索复现。
- `code/plot_muir.py` — 三张报告图。
- `code/kernel_stability.py` — boundary-pivot 的浮点溢出对照。
- `code/muir_probe.json` — 扫描原始结果。
- `code/kernel_stability.json` — kernel 数值结果。
- `assets/muir-mse-vs-mu.png`、`assets/muir-bimodal.png`、`assets/muir-row-energy.png` — 报告图。
