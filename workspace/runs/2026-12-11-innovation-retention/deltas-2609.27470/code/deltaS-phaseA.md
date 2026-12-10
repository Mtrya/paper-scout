# DeltaS 阶段 A 调查报告

**对象**：DeltaS — *Reading the Gated Linear Attention State for KV Cache Eviction in Streaming Video*（arXiv 2609.27470v1）
**调查日期**：2026-12-11　**阶段**：A（只读、只提案；未做探针）
**缓存**：`papers/agents/deltas-2609.27470.md`、`gated-deltanet-2412.06464.md`、`hola-2607.02303.md`、`retentivekv-2605.04075.md`

> 归属说明：按本轮指令缓存到了 `papers/agents/`（与其他几篇记忆类论文同目录）。按 `papers/README.md` 的分类约定，这四篇更贴近 `architectures/`（序列模型、线性注意力、SSM、记忆机制）。移动与否留给主代理定夺，本轮不擅自改目录。

---

## 0. 三个先行事实（会改变后续提案的可行性）

1. **DeltaS 官方仓是空仓**。`git clone https://github.com/MaumAI-Company/DeltaS` 得到 `warning: You appear to have cloned an empty repository`；`gh repo view` 返回 `isEmpty: true`，`createdAt` 2026-09-23，`pushedAt` 2026-09-23，零提交。摘要与正文都写 “Code is available at …”，**在当前 commit 上这句话不成立**。→ 任何「逐行追踪 DeltaS 实现」的提案都必须先降级为「按公式重建 + 追踪骨干网络的 GDN 实现」。
2. **RetentiveKV 的仓也是壳**。`github.com/illyasvia/RetentiveKV` 只有 `README.md / LICENSE / assets/` 和一个空的 `requirements.txt`，README 明写 “The official code is currently being organized and will be released here soon”。该 README 还把论文号写成 arXiv 2511.11106——那是另一篇（AccKV）。正确的是 2605.04075。→ 邻里对拍只能靠论文文本重建。
3. **前作编号更正要记一笔**：任务给的 Gated DeltaNet “2412.07752” 实际是 FlashRNN；Gated DeltaNet 是 **2412.06464**（ICLR 2025）。已按正确编号取全文并缓存。

另外核过：骨干 `Qwen/Qwen3.5-9B` 在 HF 上存在（下载量 4.7M），论文引 [24] 是 Qwen 官方博客而非 arXiv，权重可获取但 9B 在本机 CPU 上跑长视频不现实。

---

## 1. 本体精读：机制主线

### 1.1 场景约束（决定了整个方法的形状）

混合骨干 3:1：每三个 Gated DeltaNet 线性层配一个全注意力层，Qwen3.5-9B 共 24 线性 + 8 全注意力（层号 3,7,11,15,19,23,27,31）。线性层的递推状态定长（全模型合计 48 MiB），全注意力层 KV 每 token 32 KiB、一小时视频超 10 GiB。于是记忆增长被**完全隔离到全注意力层**，淘汰只在那里发生。

关键约束是问题晚到：淘汰必须在问题到达前做，所以判据必须 query-agnostic。这排除了 SnapKV/H2O 这类需要观测注意力、或需要 proxy query 的路线。

### 1.2 状态漂移的精确定义

先给出 GDN 的单 token 递推（论文 Eq. 1，与 GDN 原文 Table 1 的 Gated DeltaNet 行一致；$k_t$ 已 L2 归一化，$\alpha_t\in(0,1)$ 为衰减门，$\beta_t$ 为写入强度）：

$$S_{t}=S_{t-1}\bigl(\alpha_{t}(I-\beta_{t}k_{t}k_{t}^{\top})\bigr)+\beta_{t}v_{t}k_{t}^{\top}. \tag{1}$$

整理成「预测—写残差」形式（Eq. 2）：

$$S_{t}=\alpha_{t}S_{t-1}+\beta_{t}\bigl(v_{t}-\alpha_{t}S_{t-1}k_{t}\bigr)k_{t}^{\top}. \tag{2}$$

括号里就是残差 $e_t = v_t - \alpha_t S_{t-1}k_t$：当前值减去「从已衰减状态里能检索出的部分」。写入的是**残差**而非原值，所以重复内容几乎不写入。

漂移定义（Eq. 3）：

$$\Delta S=\frac{1}{L}\sum_{i=1}^{L}\frac{\left\lVert S^{i}_{\text{after}}-S^{i}_{\text{before}}\right\rVert_{F}}{\left\lVert S^{i}_{\text{before}}\right\rVert_{F}}. \tag{3}$$

逐个要素拆开：

| 要素 | 具体取值 | 后果 |
|---|---|---|
| 范数 | 每层状态的 **Frobenius 范数**（含该层全部 head，不分 head 平均） | 大 head 与小 head 等权；层内 head 混在一起 |
| 归一化分母 | **本层 chunk 前状态自身的** $\lVert S_{\text{before}}\rVert_F$（不是 chunk 后、不是跨层均值、不是常数） | 相对变化；分母随状态占用度变化 → 得分依赖「记忆有多满」 |
| 聚合 | 对 $L=24$ 个线性层取**算术平均**，层间等权 | 状态范数小的层与大的层同票 |
| 粒度 | **chunk 级标量**，一个 chunk = 2 帧 = 1 秒 ≈ 98–112 视觉 token + 20 时间戳 token | 同一 chunk 内所有 token 共享一个分 |

### 1.3 漂移到底等于什么（本报告的解析核心）

用 Eq. 1 直接展开（已数值验证恒等式，误差 3e-16）：

$$S_t-S_{t-1}=\underbrace{(\alpha_t-1)S_{t-1}}_{\text{纯遗忘}}+\underbrace{\beta_t\bigl(v_t-\alpha_t S_{t-1}k_t\bigr)k_t^{\top}}_{\text{秩一写入}}=(\alpha_t-1)S_{t-1}+\beta_t e_t k_t^{\top}.$$

代进 Eq. 3 的分子，单 token 的相对漂移是两项的**矢量和**：一项是衰减导致的整体收缩，另一项是新息写入。推广到一个 chunk（$n$ 个 token，记 $\gamma=\prod_{t\in\text{chunk}}\alpha_t$）：若这一段只有衰减、没有写入，状态范数正好缩为 $\gamma$ 倍，相对变化恰为 $1-\gamma$；写入项的量级仍是 $\beta\lVert e\rVert/\lVert S\rVert$。于是

$$\text{drift} \;\approx\; \underbrace{(1-\gamma)}_{\text{内容无关的衰减地板}} \;+\; \underbrace{\frac{\beta\lVert e\rVert}{\lVert S\rVert}}_{\text{归一化新息}}\quad(\text{量级意义；两项同向相加，反向时相互抵消}).$$

把图 2 的视野分布代进去看量级（一个 chunk ≈ 118 token，以下 $\alpha$ 由「保留半衰期」反推，是示意值不是实测值）：视野一分钟级的 head，$\gamma\approx0.988$，衰减地板约 **1.2%**；视野两秒级的 head，$\gamma\approx0.71$，衰减地板约 **29%**——每过一秒就自动记一笔，与画面内容毫无关系。Fig. 2 说这两类 head 同时存在，而 Eq. 3 对 24 层**等权平均**。

两个后果，都是可检验的：

- **衰减地板**：短视野 head 每步都贡献一个大的、与内容无关的相对变化，在层间等权平均下被抬成基线偏置。若 $\alpha_t$ 数据相关（GDN 确实如此），这个偏置还随输入波动——「这一段画面让模型快速遗忘」会被记成「这一段画面信息量大」。这是 §1.3 标题里「漂移 ≠ 新息」的最具体来源。
- **分母是占用度**：同一笔新息，在 $\lVert S\rVert$ 小的时刻得分高、大的时刻得分低。用我的小数值实验：同一个 $e$，$\lVert S\rVert$ 缩放 0.3/1/3，写入项占比为 0.944 / 0.283 / 0.094——**同一个信息量，得分差一个数量级**。这不是纯粹的「信息量」，而是「信息量相对于当前记忆占用」。

这个分解解释了论文里两个本来奇怪的地方：

1. **为什么开头得分偏高**（§3.3 自己承认 “State drift scores tend to be higher near the beginning of the stream”）。开头 $\lVert S_{\text{before}}\rVert$ 小，分母小，分数被系统性抬高。论文的补丁是**时间分桶**（$N=4$ 等时长时间片各分一份预算），也就是把位置重新请回来当中介。方法与它自己的立论（「不用位置」）之间因此有一道缝：位置没有消失，只是从「保留谁」退到了「每段时间保留多少」。
2. **为什么去掉衰减的 $\beta\lVert e\rVert$ 反而更差**（Table 2：DeltaS 领先 0.6/1.2/1.1）。若判据真的是「新息」，只测新息的 HOLA 式打分应该更强。实测相反，说明真正起作用的那部分**不是**新息本身，而是新息叠加衰减地板后的混合量——它更接近「状态正在被冲掉/容量吃紧」的信号。这是本轮最值得追的一条线：**DeltaS 可能不是「按新息保留」，而是「按压缩记忆的失效程度保留」**。

### 1.4 淘汰策略与预算控制

- 预算：每全注意力层最多 $M$ 个 token（$M=8192$ 或 $16384$，对应约 256/512 MiB；8 层 × 8192 × 32 KiB = 256 MiB，算术自洽）。
- 永久保留区：$n_s=4$ 个 attention sink + 最近 $n_w=1024$ token 的局部窗口（占 $M$ 的 12.5%）。剩下 $M-n_s-n_w$ 才由漂移分竞争。**最近约 10 秒永远保留，与漂移无关**——位置上又一处制度性让步。
- 分桶：候选 token 按原始到达时间切成 $N=4$ 个等长时间片，每片配额 $(M-n_s-n_w)/N$，片内按 $\Delta S$ 取 top；某片候选不足时用全局高分补齐。每次淘汰重算片界，不需要预知视频总长。用到达时间而非缓存下标，是为了反复淘汰后仍按「流逝时间」而非「剩余条数」分片。
- 分数生命周期：chunk 的分在写入时冻结，后续淘汰复用，不随幸存者重算。一个 chunk 的 KV 可以凭一次「当年很高」的分活过很多轮。
- 位置处理：保留原始位置下标，不重排，因此无需重转 RoPE。
- 问题隔离：回答问题前保存状态与缓存，答完回滚（含问题/回答产生的 KV 与分数），保证问答不污染后续流式状态——这一点做得很干净，是 query-agnostic 属性的真正落实处。

### 1.5 同一协议下的比较

三层比较，别混着看：

**(a) 系统级（Table 1，6 个基准 × 2 预算）**：对手是 InfiniPot-V / StreamMem / HERMES 三个 query-agnostic 有界方法 + random/recency/uniform 三个控制。各家保留自己的 chunk 大小（2/8/16 帧）、保留区、预算单位、head 选择方式，只改「架构上无法直接套用」的部件（附录 A.1 逐条说明）。$M=8192$ 时六个基准全胜，均值 58.7 vs StreamMem 56.6（+2.1）；LVBench 46.0 vs 40.4（+5.6）。$M=16384$ 时五胜一负，均值 +1.7，LVBench +4.3。算术全部复核通过（见 §5）。

**(b) 信号级（Table 2，$M=8192$ 固定、保留区固定、时间分桶固定）**：position(uniform) 58.7/59.4/37.9 → 缓存内信号 SnapKV 62.0/66.4/40.3、L2-norm 60.8/63.6/36.2、KeyDiff 61.2/67.1/39.8、TaR 62.4/68.7/40.1、VaN 63.4/68.9/44.0 → 状态类 $\beta\lVert e\rVert$ 63.6/69.4/44.9、DeltaS 64.2/70.6/46.0（LongVideoBench / MLVU / LVBench）。按表中舍入值算，DeltaS 比最强缓存内信号 VaN 高 0.8/1.7/2.0，比同粒度状态基线 $\beta\lVert e\rVert$ 高 0.6/1.2/1.1（论文正文写 0.7–2.1 与 0.5–1.2，说明其内部用的是未舍入值——与「averages computed before rounding」一致，但读者照表复算会差 0.1）。

**(c) 粒度不对等（这是 (b) 的硬伤）**：附录 A.2 明说 “We do not equalize scoring granularity, since averaging a token-level score into chunk-level values would itself modify the signal's original behavior.” 于是 token 级信号（SnapKV/KeyDiff/TaR/VaN）与 chunk 级信号（两个状态类）在同一张表里比。chunk 级打分等于「整秒整块保留」，天然保住帧内空间连续性；token 级淘汰会打碎它。RetentiveKV 全篇论证的正是「离散剪枝破坏空间连续性」这件事。所以 (b) 的差距里，**有多少来自信号质量、有多少来自保留粒度带来的连续性红利，论文没有拆开**。这是我认为最容易被忽略的一处混淆。

### 1.6 关键原句（逐字，带定位）

> “In gated-delta linear attention, the recurrent state is updated by the residual between each input and what can already be retrieved from the state, so its change over a chunk of frames reflects how much new information the chunk brings.” — Abstract

> “The update therefore depends on the residual between the incoming value $v_{t}$ and the value retrieved from the decayed state, $\alpha_{t}S_{t-1}k_{t}$. This residual is scaled by the write gate $\beta_{t}$ before being written to the state, so the write magnitude depends on both the prediction error and the write strength. **The net change after processing a chunk reflects the combined effect of these writes and state decay over the chunk.**” — §3.2（这句是作者自己承认漂移 = 写入 + 衰减的混合；论文并未把两项分开。）

> “Normalizing by the pre-chunk state magnitude makes the change comparable across layers, and averaging yields a single score for each video chunk.” — §3.2

> “The state combines heads with different retention horizons, so this reference spans multiple temporal scales.” — §3.2

> “State drift scores tend to be higher near the beginning of the stream, so selecting tokens by a global ranking can concentrate retention in early portions of the video. To mitigate this bias, we divide candidate tokens into $N$ equal temporal spans …” — §3.3

> “Because this score aggregates recurrent-state changes across linear-attention layers, all full-attention layers use the same retention ranking.” — §3.3

> “This signal measures the magnitude of the gated-delta write, whereas DeltaS measures the normalized net change in the state before and after processing a chunk. Both signals assign a single score to each chunk, so the two are compared at the same scoring granularity.” — §4.3（$\beta\lVert e\rVert$ 的定位：与 DeltaS 只差「净变化 vs 逐 token 幅度」与「是否归一化」）

> “We do not equalize scoring granularity, since averaging a token-level score into chunk-level values would itself modify the signal's original behavior.” — Appendix A.2

> “Computing the state drift signal takes 2.07 ms, corresponding to 1.9% of the reference chunk forward time of 107 ms.” — §4.5

> “all tokens in a chunk share a single score, so DeltaS cannot distinguish more informative regions within a chunk through its scoring mechanism.” — §6 Limitations

### 1.7 原图清单

| 图 | 内容 |
|---|---|
| Fig. 1 | 混合骨干与稠密模型的 KV 增长曲线对比：混合骨干慢得多，但仍在增长，故必须淘汰 |
| Fig. 2 | 线性注意力各 head 的「状态保留视野」分布：60 秒后仍有 14.1% 的 head 保留至少一半的初始贡献；head 间差异极大（跨基准排序 $\rho\approx0.998$） |
| Fig. 3 | 概念图：相邻相似 chunk → 小 $\Delta S$、淘汰；画面突变 chunk → 大 $\Delta S$、保留 |
| Fig. 4 | 方法总览：每个 chunk 更新线性层状态，归一化变化给出跨全注意力层共享的 $\Delta S$；KV 块与源 chunk 垂直对齐；$t_{170}$ 与前一 chunk 相似（低漂移，灰=淘汰），$t_{172}$ 不同（高漂移，橙=保留） |
| Fig. 5 | 相对最强有界基线的精度优势 vs KV 保留率（保留率 1.8% LVBench 至 36.4% EgoSchema）：保留率越低优势越大；Video-MME v2 例外 |
| Fig. 6 | 分桶对保留 token 时间分布的影响（累计份额曲线 vs 对角线）：分桶把早期集中拉平 |
| Fig. 7 | 桶数 $N$ 对精度的影响：$N=0$→1/2/4/8，均值增益在 $N=4$ 峰值 |
| Fig. 8 | 每次淘汰事件的运行时开销分解：信号计算 / 选择与淘汰 / 缓存重索引；灰段为 107 ms 参考前向；$\beta\lVert e\rVert$ 的 206.1 ms 被截断省略 |

---

## 2. 直接承重前作：GDN 与 HOLA，DeltaS 在哪一步动了什么

### 2.1 Gated DeltaNet（2412.06464）：提供递推规则，DeltaS 不动它

GDN 的核心贡献是**规则 + 训练算法**：把 Mamba2 的衰减门与 DeltaNet 的 delta 规则合成 $S_t=S_{t-1}(\alpha_t(I-\beta_t k_tk_t^\top))+\beta_t v_tk_t^\top$，并给出 chunkwise 并行训练（WY/UT 变换）。它同时给出一个漂亮的在线学习解读：状态是快权重，更新是回归损失 $\mathcal{L}(S_t)=\tfrac12\lVert S_tk_t-v_t\rVert^2$ 上的一步带权重衰减的 SGD，$\beta_t$ 是学习率，$\alpha_t$ 是权重衰减。Table 1 里 GDN 那一行的目标函数正是把「衰减」写进正则项。

**DeltaS 在 GDN 的哪一步做了什么**：什么都没改。它取一个**冻结**的、已经用 GDN 层预训练好的骨干，把 GDN 每层 `chunk 前状态 / chunk 后状态` 这两个本来就会算出来的张量读出来做差。GDN 的状态在这里从「记忆」变成了「测量仪」。这是 DeltaS 最省力也最聪明的一步：信号零参数、零训练、零额外前向。

一个值得记住的细节：GDN 的 chunkwise 形式里，$S_{[t]}$ 定义为上一 chunk 末状态，骨干内部本来就按 chunk 物化状态。DeltaS 的「chunk」是 2 帧（1 秒），与骨干内部的训练 chunk 尺寸（通常 64）不是一回事；它读的是「处理完这 2 帧之后」的边界状态，两者可以对上，但需要确认骨干推理时确实在 chunk 边界写出了状态（而不是只在内部 chunk 粒度上物化）。这个确认在没有官方代码的情况下要落到骨干实现上。

### 2.2 HOLA（2607.02303）：机制最接近的前作，DeltaS 与它只差两点

HOLA 的立论几乎是 DeltaS 的母版：线性状态是「新皮层」（有损、定长），需要一个「海马体」式的精确 KV 记忆来存状态记不住的东西；**存什么**由 delta 规则的写入幅度决定：

$$m_t=\lVert\Delta_t\rVert_F=\lVert\beta_t k_t e_t^\top\rVert_F=\beta_t\lVert e_t\rVert \quad(\lVert k_t\rVert=1). \tag{HOLA Eq.6}$$

HOLA 还明确把 $e_t$ 命名为卡尔曼意义下的新息——这是本轮核心命题的原文依据（逐字）：

> “A large change means the token brought information $S$ could not predict (large residual $e_{t}$, i.e. the innovation in the Kalman (Kalman, 1960) sense; the delta rule is the Widrow–Hoff/LMS rule (Widrow & Hoff, 1960), where $e$ is its error term) and that the model actually wrote it in (large $\beta_{t}$).” — HOLA §3.3

HOLA 与 DeltaS 的差别，精确到两个算子：

| | HOLA | DeltaS |
|---|---|---|
| 打分对象 | token 的秩一写入幅度 $\beta\lVert e\rVert$ | chunk 的**净**状态变化 $\lVert S_{\text{after}}-S_{\text{before}}\rVert_F$ |
| 归一化 | 无（绝对幅度） | 除以 $\lVert S_{\text{before}}\rVert_F$（相对） |
| 记忆归属 | 新开一个精确 KV 模块（海马体），并在其上训练读出门（RMSNorm-γ 锐化） | 复用**已有**全注意力层的 KV，不新增模块、不训练 |
| 读出 | 锐化 softmax，与状态读出混合 $o=q^\top S+\lambda g(q)$ | 原模型不变，只是保留哪些 KV 不同 |
| 训练 | 需训练（cache 路径 Q/K 的 RMSNorm 尺度、sink、cache gate，约 12k 标量） | 完全 training-free |

于是 DeltaS 相对 HOLA 的改动可以一句话说清：**把「逐 token 写入幅度」换成「逐 chunk 的净状态变化再做相对归一化」，并把精确记忆从新模块搬回现成的全注意力 KV**。论文自己在 §4.3 也这么定位。这条改动链里，只有「归一化」和「净 vs 逐 token」两处是实质的机制变化，而这正是 §1.3 分析的对象；Table 2 显示换掉这两处后分数上升 0.6–1.2（论文写 0.5–1.2）。

值得注意的一个反向证据：HOLA 的消融说「残差单独（$\lVert e\rVert$）或写强度单独（$\beta\lVert v\rVert$）都不如乘积」，即 $\beta$ 与新息都携带信息。DeltaS 的 chunk 净变化里，$\beta$ 被折进了状态差，衰减也被折了进去——多了一个没人要求它带的项。

补一句第三处思想来源（未单独实读，仅在 DeltaS 正文里见其一句话引用）：DLA（Dynamic Linear Attention，[29]）已经用「归一化状态差」来划定线性注意力的记忆边界并对状态做合并。也就是说 **「用归一化状态差分片」这个操作本身不是 DeltaS 首创**，DeltaS 的新意在于把同一把尺子拿去给另一个记忆（全注意力 KV）分配预算。这一点影响本轮对「原创性」的定位，写报告时不能把归一化算作它的贡献。

---

## 3. 横向邻里：RetentiveKV（2605.04075）

### 3.1 它做什么

把「离散 KV 剪枝」改写成「连续记忆演化」。三件套：

1. **熵引导保留估计**：跨模态注意力熵 $H_t^{l,i}=-p_v(\alpha_t^{l,i})\log p_v(\alpha_t^{l,i})$，保留分 $R_t^{l,i}=\lambda\alpha_t^{l,i}+(1-\lambda)H_t^{l,i}$。高熵 = 文本 token 在视觉 token 上注意力分散 = 「模型不知道该看哪」= 潜在价值未定。
2. **熵引导状态转移**：$S_t=\mathbf H_t\odot S_{t-1}+\mathbf A_t\odot(k_t^\top v_t)$，其中 $\mathbf H_t[n,m]=\sigma(H_t)^{n-m}$、$\mathbf A_t[n,m]=\alpha_t^{n-m}$（下三角 Toeplitz 衰减），即**熵本身当衰减系数**。视觉态按空间二维拓扑拆成横/竖两个扫描方向，以最大累计注意力的根 patch 为原点；文本态配一个长度 $W$ 的滑窗「高精度锚」，窗外的高熵 token 进状态。
3. **查询条件状态检索**：$O_S^{(t)}=\mathrm{Norm}(q_tS_V^{(t-1)}+\gamma_t q_tS_T^{(t-1)})$，$\gamma_t=\sigma(W_rH_t+b_r)$——**$W_r,b_r$ 是可学习参数**。

其核心主张是两条现象：「延迟重要性」（视觉 token 早期低显著、后期关键）与「视觉连续性崩塌」（离散剪枝打碎空间连续性）。

### 3.2 机制坐标系：三个正交轴，两者几乎处处相反

| 轴 | DeltaS | RetentiveKV |
|---|---|---|
| **状态的角色** | **信号**：状态是被读取的测量仪，用完即弃，不存任何被淘汰内容 | **仓库**：状态是回收站兼压缩记忆，被淘汰的 KV 被吸收进去，日后可再激活 |
| **被淘汰内容的命运** | 真删除（仅剩线性层自身那份有损压缩，且不在同一批 token 上） | 转入连续状态，保留可检索性 |
| **判据的语义** | **新息/惊讶**：这一段比状态已有的多了什么 | **不确定性/歧义**：模型当前对视觉上下文有多拿不准 |
| **判据的数学对象** | 状态在两时刻的差的范数（时间导数型） | 注意力分布的香农熵（分布弥散度型） |
| **判据是否依赖问题** | 完全不依赖（且问答后回滚状态） | 依赖：熵取自「文本→视觉」的注意力，必须先有文本/问题 token 才算得出，因此不满足 query-agnostic 的前提；$\gamma_t$ 也按当前 $H_t$ 调 |
| **是否需训练** | 不需要 | 需要（读出门参数可学习；论文未交代训练细节） |
| **时间结构** | 无显式时间先验，靠 4 个时间桶补 | 无时间轴概念（图像/多图 QA 设定），靠空间拓扑与滑窗 |
| **连续性处理** | 整 chunk（整秒）保留，天然保帧内连续 | 显式建模：二维空间态 + 根 patch 位移调制 |
| **场景** | 流式长视频 + 延迟问题 | 多图/长视觉上下文 MLLM 的 prefill+decode 压缩 |

两条坐标轴合起来看，本轮命题的位置很清楚了：

- **「按信息量保留」有两种互不相同的实现**：一种问「这段内容相对记忆有多新」（DeltaS），一种问「当前后验有多不确定」（RetentiveKV）。前者本质是**预测误差**，后者本质是**后验熵**。在卡尔曼语言里，这是新息 $e$ 与协方差 $P$ 的区别——两者都叫「信息」，但一个是「观测带来的新东西」，一个是「当前还不敢确定的东西」。把它们混为一谈是本轮最容易犯的错。
- **状态的两种用法可以同时成立**：DeltaS 用状态当传感器（决定谁进 KV），RetentiveKV 用状态当仓库（接收被 KV 赶出来的内容）。理想系统两者都要：用新息决定「该不该留原件」，用不确定性决定「状态里要不要留一份副本」。这条「传感器 + 仓库」的分解，是我在本次调查里看到的最干净的机制坐标。

### 3.3 证据质量备注（影响能不能拿它对拍）

- **内部数字不自洽**：Table 1 里 Qwen3-VL-8B 的 MMCoQA：Full Cache 38.00、RetentiveKV 33.10；而 Table 3 消融的 MMCoQA 分别是 64.22 / 60.91。同一模型同一基准，量级差近一倍，疑似不同评测口径混排。§4.4 正文说「去掉状态保留与 QR 掉 4.6%–5.4%」，与表里 58.70/60.91 的差距也对不上。这类不一致在没有代码的情况下无法澄清。
- **摘要数字与主表对得上**：5.0× 压缩 / 1.5× 加速对应 Table 2 的 20% 预算行（2.24→0.46 GiB ≈ 4.87×，32.15→21.42 ms ≈ 1.5×）。这点是自洽的，但注意它对应的是**中档**预算，不是 5% 那一行（那行是 1.75×、9.7×）。
- **多处弱于 Full Cache**：LLaVA 上 MMMU 42.45 vs 43.34、BLINK 63.12 vs 64.04、TextVQA 61.20 vs 62.30。它的卖点是「掉得少」而不是「更好」，这与「压缩」定位一致，但摘要的措辞容易读成净提升。
- **无可复现物**：无代码、$\tau$/$\lambda$ 取值与训练流程在正文中缺失。→ 对拍只能建玩具设定，不能复现它的数字。

---

## 4. 读者问题与阶段 B 行动提案

先列读者会皱眉的五个问题，再收敛成三个提案（其余标为「暂不做」）。

**Q1（最尖锐）**：你说的「新息」在实现里混着遗忘项和占用度归一化，那你测的到底是「这段画面新」还是「状态正在被冲掉」？→ P1
**Q2**：既然去掉污染的 $\beta\lVert e\rVert$ 更差，为什么不干脆承认判据是「压缩记忆失效度」？这两种解释在什么输入上会给出相反决策？→ P1
**Q3**：同一笔信息在不同时点进流，得分差十倍；你又必须靠时间分桶来救。那这算不算「位置以另一种形式回来了」？→ P1 的一个臂
**Q4**：全注意力层的 KV 凭什么该由线性层的状态打分？两种记忆的键空间、位置编码、容量都不同。→ 需要真骨干，CPU 不可行，暂不做
**Q5**：你 1 秒 118 token 一个分，token 级基线一个 token 一个分；赢的是信号还是「整块保留」的连续性红利？→ 需真骨干 + 消融，暂列 full 流候选

### P1（首选）构造性反例：把漂移拆成「衰减」与「新息」，看哪一项在做功

**做什么**：在纯 CPU 上搭一个玩具「双记忆」系统：一个 GDN 式定长线性状态（$d_k=d_v=32$，4 head，可按需设 $\alpha$ 分布）+ 一个有界精确 KV 缓存（容量 $M$），输入是人工生成的 key-value 流，查询按可设计的分布**延迟**到达（例如 20% 的 item 在 500 步后才被查询）。在同一个流上比较五种保留判据：uniform 时间采样、recency、$\beta\lVert e\rVert$（HOLA 式）、完整 $\Delta S$（Eq. 3）、**纯新息版** $\lVert\beta e k^\top\rVert/\lVert S\rVert$（去掉衰减项）。再叠三组对抗流：(a) 高漂移但永不被查询的干扰 item（独特纹理、从不提问）；(b) 低漂移但后期必查的 item（与已有内容相似但键不同）；(c) 内容完全相同、只改 $\alpha$（让衰减项单独变化）的流。指标是「延迟查询的精确召回」与「被保留 item 的查询命中率」。

**信息量**：高。这是唯一能把 DeltaS 的因果链（新息 → 保留 → 未来可用）与替代解释（失效度 → 保留）分开的实验，且能直接检验 Q1/Q2/Q3。若纯新息版在 (c) 上明显更稳而完整 $\Delta S$ 在 (a) 上更差，就得到「判据名不副实」的硬证据；反之若完整 $\Delta S$ 全面更好，则说明衰减项是有用的「容量压力」代理——这本身就是一个值得写进报告的正向发现，还能解释 Table 2 里 $\beta\lVert e\rVert$ 落后的原因。

**预期产物**：`code/deltas-probe/` 下一个 numpy 脚本 + 一张 5×3 的召回表 + 一张「漂移分与未来可用性的秩相关」曲线；线程 README 讲清玩具设定与它不能外推到真 VLM 的边界。

**风险**：玩具的「新息」与真骨干的语义新息不同构，结论只能落在「判据的数学性质」层面，不能落在「基准分数」层面。这一点必须写进线程结论。

### P2（次选）把「1.9% 开销」和「归一化分母」落到可核的代码/量纲上

**做什么**：官方仓是空的，所以分两步。(i) **骨干侧追踪**：读 Transformers 里 Qwen3.5 的 GDN 实现（`Qwen3_5` 相关 modeling 文件 / fla 库），确认 $\alpha,\beta$ 是 per-head 还是 per-token、推理时状态在什么粒度物化、`S_before` 到底取自哪一步；把逐行出处记进 README。(ii) **量纲核算**：按 24 层 × 4 head × 256×256 的 fp32 状态，状态差 + 两个范数应搬运约 75 MB，A100/H100 带宽下量级为 0.04–0.05 ms；论文实测 2.07 ms 约高出 40 倍，说明这 1.9% 是 kernel 启动/框架开销主导，而非算法下限。在 CPU 上用同一套张量复算一次，给出可比的量级。

**信息量**：中高。它能回答「1.9% 是真实成本还是实现浪费」，并给「归一化分母在代码里究竟是什么」一个确定答案；同时把「chunk 边界与骨干状态物化粒度是否一致」这个隐含假设落实。**注意这不是源码追踪**（没有源码可追），写报告时必须如实标注。

**预期产物**：线程 README（逐行引用的代码路径 + $\alpha$ 分布统计若有权重）+ 一张「理论带宽成本 vs 论文实测」的小表；若权重可下载，附 $\alpha_t$ 的经验分布（这会直接支撑或推翻 §1.3 的衰减地板论断）。

### P3（并行，成本低）与 RetentiveKV 在同一玩具设定上对拍

**做什么**：把 P1 的玩具扩成两臂：一臂用 DeltaS 式「按漂移保留原件、淘汰即丢」；另一臂用 RetentiveKV 式「按熵/不确定性把被淘汰项吸收进状态、查询时再激活」。查询分布设成两段：80% 的查询在 item 到达后 10 步内（近期可用），20% 在 500 步后（延迟重要）。比较两臂在总预算相同下的召回，并测「状态饱和」（写入量超过容量时旧 item 的可恢复率）。

**信息量**：中高。能给出「传感器 vs 仓库」两种用法的失效边界：DeltaS 在延迟查询上必然吃亏（原件已删），RetentiveKV 在状态饱和时吃亏（吸收进来的东西被覆盖）。若两者失效模式如预期正交，就为「混合系统」这一结论提供第一份数据，而不只是概念图。

**预期产物**：两臂召回表 + 一张「延迟查询召回 vs 状态饱和度」的双曲线图；线程 README 给出正交性结论与它对真实系统的含义。

### 明确枪毙

- 复算 Table 1/2 的分数（需要 9B 模型 + 六个基准 + H100；且数字本身已自洽，复算无新信息）。
- 做一个「读漂移分」的演示脚本（无对照、无失败条件、只是把公式跑一遍）。
- 用 mineru 重新解析 PDF（指令已排除，且 HTML 转换已足够干净）。

---

## 5. 可复算 vs 自报不可核验

### 5.1 可复算（我已复核，全部通过）

| 声明 | 复核结果 |
|---|---|
| $M=8192$ 对应 256 MiB | 8192 token × 8 层 × 4 KiB/token/层 = 256 MiB ✓（32 KiB/token 跨 8 层 = 4 KiB/层/token；4 head × 256 × 2 数组 × 2 bytes = 4 KiB ✓）|
| $M=8192$ 均值领先 2.1 | 58.7 − 56.6 = 2.1 ✓ |
| LVBench +5.6 / +4.3 | 46.0 − 40.4 = 5.6；48.4 − 44.1 = 4.3 ✓ |
| $M=16384$ 均值 +1.7 | 60.5 − 58.8 = 1.7 ✓ |
| 「半预算追平对手双预算」 | DeltaS 58.7 vs StreamMem@16384 58.8 ✓（差 0.1，措辞 “nearly matching” 准确）|
| 1.9% 开销 | 2.07 / 107 = 1.93% ✓（算术成立，但分母自测，见 5.2）|
| Table 2 的 DeltaS 行 = Table 1 的 DeltaS 行 | MLVU 70.6、LongVideoBench 64.2、LVBench 46.0 完全一致 ✓（同一批运行，可信）|
| 分桶配额 | $(M-n_s-n_w)/N=(8192-4-1024)/4=1791$ ✓，与 Alg. 1 第 10 行一致 |
| 漂移分解恒等式 | $S_t-S_{t-1}=(\alpha_t-1)S_{t-1}+\beta_t e_tk_t^\top$，数值验证误差 3e-16 ✓ |
| 保留率区间 | 1.8%（LVBench）–36.4%（EgoSchema）与「8192 略超一分钟」自洽 ✓ |

### 5.2 自报、外部不可核验

- **全部六个基准的绝对分数与排名**（Table 1）：需 Qwen3.5-9B + 六个基准全量 + H100；无代码可复现管线。
- **Table 2 各信号的分数**：SnapKV / KeyDiff / TaR / VaN 都是在混合骨干上由作者自己改写的实现（附录只报告了两处「逐字节一致」的检查：HERMES 位置重索引、InfiniPot-V TaR）。改写是否忠实，外部无法判定。
- **延迟数字**：107 ms 前向、2.07 ms 信号、6.4 ms 总开销、$\beta\lVert e\rVert$ 的 206.1 ms——A100 单卡、私有 harness、三次重复取中位数。可以用量纲估算质疑（见 P2），但无法复现。
- **Fig. 2 的保留视野统计**（14.1%、$\rho\approx0.998$）与 Fig. 5/6/7 的全部曲线：需权重与逐 head 状态轨迹。
- **「1.9% 是信号成本」这一归因**：算术对，但 25 MB 量级的状态差本应 ~0.05 ms，2.07 ms 更像框架开销。归因是否成立取决于实现，无代码则不可判。
- **「所有保留区/预算由同一套设置」**：附录给出了逐方法配置，但只有作者能保证实际运行与表格一致。

### 5.3 一个未闭合的小账

线性状态「全模型 48 MiB」与 4 head × 256×256 × 24 层 × 4 bytes ≈ 24 MiB 对不上（差 2 倍，疑似含 `S_before` 副本或更大 head 维）。不影响任何结论，但若阶段 B 要按内存预算做核算，需要先钉住这个数。

---

## 6. 给主线的一句话

DeltaS 把「保留判据」从位置/注意力搬到了**线性记忆的新息**上——方向对，实现里掺了两样东西：衰减地板与占用度归一化。它真正的机制可能是「按压缩记忆的失效程度分配精确记忆」，而不是摘要说的「按新信息量」。这条区别不是措辞问题：它决定了判据在「高漂移但无用」与「低漂移但必需」两种输入上会怎么错。P1 就是为这两个反例设计的。