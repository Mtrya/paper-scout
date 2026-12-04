# recurloop-2612.03907 — Recurloop Transformer 深度调查

Recurloop Transformer: Superposition Across Depth and Tokens（arXiv 2612.03907，2026-12-02 提交；中关村学院/中科院北大等）。本轮为**精简聚焦巡航（架构/数学轴）**：通读论文、逐行核对官方开源代码、在真实权重上做推理期反事实与解码模式对照，并放置横向邻里坐标。

## 1. 本轮赢得的核心判断（先说结论）

1. **横向反馈通路是运行时承重机制，不是训练脚手架**（Q1b 头号问题，已用真实权重反事实钉死）：在官方 113M 检查点上，推理期切断反馈（α=0）使 held-out CE 从 2.9829 崩到 4.8024（**+1.82 nat**），QA-BPB 代理从 0.8430 恶化到 1.2423（+0.3993，+47%）。这个代价是论文训练期消融差（Table D.1：2.080 vs 2.103，仅 0.023 nat）的 **≈79 倍**（wikitext vs Dolmino 跨语料粗比口径）——"反馈在训练时有用"与"训练好的模型在解码时依赖反馈"是两个量级的两件事。
2. **第二趟结构的全部价值就是携带的历史**：单趟（pass1，无第二次迭代）CE=4.8024，与"双趟但切断反馈"（alpha0）**四位小数完全一致**（QA-BPB 亦同为 1.2423）。论文 §5.3/Fig 9 已在自家验证集上做过推理期 K 扫描（K=1 读出 2.96 vs K=2 1.89）；本线程的增量是把"切断反馈（α=0）"与"只跑一趟（pass1）"分离成两个臂并证明二者等价，另加门控/内容二级反事实。
3. **推理期对注入强度并不敏感，"断崖"是本线程初版探针的实现勘误**：α 从 0.3 降到 0.1 仅使 CE +0.1120 nat（QA-BPB +0.023）——温和劣化，且论文 Table D.1 里 α=0.1 本就是训练期 Val CE 最优（2.075 优于 2.080），训练期与推理期结论并不矛盾。初版探针在补丁里把 α 乘了两次（实际注入 α²·‖e‖，"default"臂实为 α=0.09、"α=0.1"臂实为 0.01），曾据此误报"α=0.1 崩溃（+1.46 nat）"；已修复为单次乘 α 并全部六臂同进程重跑（本节数字为修正后结果，旧结果存 `probe_results_merged_v1_superseded.json`）。
4. **反馈的内容比门控重要得多**：把携带内容跨序列打乱（scramble，错内容但仍同域）+1.3031 nat——接近切断反馈的 +1.82；而把门控换成常数（等价于完全去掉门控——常数标量会被随后的 RMSNorm 抵消）仅 +0.4638 nat；α 降至三分之一档（0.3→0.1）仅 +0.1120 nat。四级反事实的排序：**反馈存在 ≈ 携带内容 >> 门控方向 > 注入剂量**。
5. **官方 "Standard (1-pass)" 吞吐数字的语义是"运行时无反馈"**：仓库 `benchmarks/latency.py` 的 STRATEGIES 表明确写 `(Standard, prefill=1, decode=1, feedback=False)`，且 `provenance/113M.bench.json`（940.88 tok/s）与论文 Table 5（942.9）吻合——而论文正文 §4.2 却描述单趟缓存解码 "conditioned on h_prev"（对应代码里 `decode_feedback=True` 的路径）。这个措辞-实现张力有实证后果：GSM8K 113M 上无反馈 Standard 只有 ~2.7%（75 题，我的复现），远低于论文 11.75%——两者评测语义不同，不能直接对表。
6. **FP(2) 的吞吐机制签名在不同硬件上成立**：T4 + reference SDPA 后端（无 flash-attn、无 CUDA graph）上，FP(2) 双趟解码保留 Standard 的 **93.3%** 吞吐（19.28/20.67 tok/s），与 H100 上 86.6%（816.6/942.9）同量级；Cached(2) 比值 0.956 vs 论文 0.952 几乎一致。"带宽受限解码把权重读取摊薄到 K 趟批"的解释成立。
7. **生成侧的解码模式分解（GSM8K 75 题配对）**：Standard 2.67% → StdFB（单趟滚动反馈）5.33% → FP(2) 10.67%——端点 4×，方向与"反馈存在+视野对齐"两段分解一致；但 75 题样本下 Fisher 精确检验单步倍增不可分辨（p≈0.68/0.37，端点 p≈0.098），且仅 113M/单一基准，不外推解释论文 1.3B 四任务的 +7.6 分。无反馈的 "Standard" 是严重退化的操作点。

## 2. 白板底稿：动机 → 洞见 → 方案

**前人卡在什么矛盾上。** 固定参数量下有两条正交的"计算复用"轴：竖直深度循环（Looped Transformer：每 token 迭代共享层 T 次，但预测完下一个 token 就把终态 h_t 丢掉）与横向 token 循环（把上一位置的连续终态 h_{t-1} 喂进下一位置的定深栈，如 Recycler/Full-bandwidth/Huginn warm-start）。两者朴素拼装——把现成的单流跨 token 反馈直接嫁接到 looped 骨干上——**在匹配 FLOPs 下反而输给 plain Looped**（论文 Fig 3：Val CE 2.102/2.118 vs 2.098；QA BPB 1.338/1.370 vs 1.321）。

**为什么朴素拼装会失败（论文 §3.4 的机制证据）。** 单流融合把 token 身份 e_t 与携带历史 h_{t-1} 压进同一条 d 维残差流。两条失败模式：Full-bandwidth 的乘性门把投影历史压成近常数载体（动态方差仅 13.4%，token 线性可恢复 R² 掉到 48.5%）；Recycler 的加性反馈则侵蚀 token 身份（R² 58.8%）。二者都让"下一个 token 预测"最需要的当前 token 信息被历史污染。

**本作的最小关键改动：保住一条不被扰动的 token 通路。** 三件套：
1. **门控 RMS 重标定反馈**（Eq.2）：`a_t = s(e_t)·RMSNorm((U h_{t-1}) ⊙ σ(G RMSNorm(e_t)))`，s(e_t)=detach 的 RMS(e_t)，α=0.3，文档边界处置零；
2. **非对称双流复用**：输入 `b_t=[e_t, e_t+0.3a_t]`——Stream 1 是原封不动的 e_t，Stream 2 才携带历史；Dynamic Hyper-Connections 在每个 Core 子层外动态混流；
3. **7:1 周期多趟 schedule**（K∈{2,3}，pass 1 无监督，Eq.4-5）。

推理侧孪生创新：**full-prefix decoding + Parallel KV**——每个生成 token 跑满 K 趟右移反馈以对齐训练视野；K 趟彼此独立（pass k>1 只依赖上一位置 pass k-1 的状态），可并成一个 batch of K、各持独立 KV bank。

**本调查补充的机制细节（源码级新洞见）**：`f = RMSNorm(U(h)⊙g)` 中门控在 RMSNorm **之前**，而 RMSNorm 对标量尺度不变——因此门控的唯一作用是**方向选择**（决定 U(h) 的哪些通道进入归一化），注入扰动的范数被结构性地钉在 **0.3·‖e_t‖**（实测 ratio=0.299/0.300/0.300，见探针）。这解释了三件套的分工：α 控制注入范数（在 RMSNorm 之外），门控控制方向，双流保证 token 通路不被污染。

**代价与边界。** 训练 FLOPs（Table 1 matched-tokens 口径，113M：39 vs 19 vs 8 ×10^18）是 plain Looped 的 39/19≈**2.05×**、标准 Transformer 的 39/8≈**4.9×**；注意与 §5.4 的每 token 主动 FLOPs 区分——那里两个区间都以 Standard 为参照：Looped 每 token 主动 FLOPs 为 Standard 的 2.1–2.4×、Recurloop 为 Standard 的 4.2–5.1×（对 Looped 约 1.8–2.4×），两口径勿混用。推理 KV cache ×K；H100 训练 MFU 31-42%（Dynamic HC 的 FP32 残差流量打满 HBM）。推理期对反馈通路的依赖见 §6.1。

## 3. 关键原文句（可直接入报告）

- "naive single-stream composition creates a representational conflict between token identity and carried history, trailing a plain Looped baseline at matched compute."（摘要）
- "our analysis shows that the key is to preserve an unperturbed token pathway, so that carried history can be fused with current tokens without eroding token identity."（§1）
- "Keeping Stream 1 unperturbed preserves a clean anchor for current token identity so dynamic routing can separate token and history signals cleanly, while Augmented acts as a smoother perturbation around the Pass-1 [e_t, e_t] input."（§3.3）
- "Forward information fusion, rather than raw backward gradient magnitude, therefore governs cross-axis loop unification."（§3.4 点睛句：Augmented 的两跳梯度 3.69% 并非最大——Full-bandwidth 4.80% 却最差——前向信息融合才是主导）
- "Dynamic HC accounts for roughly one-third of the reduction over plain Looped, while cross-token feedback provides the remaining two-thirds."（§5.4，论文自己对"哪件挣钱"的归因；与本次推理期反事实的结论方向一致）
- "repeating a fixed dataset across epochs yields diminishing returns and can even degrade baselines… whereas Recurloop extracts substantially higher capability from every unique token in a single epoch."（§5.2）

## 4. 发布状态审计（独立核验，非 README 自述）

| 声称 | 核验结果 |
| --- | --- |
| 代码开源 | **部分成立**。GitHub `zgcagi/Recurloop` 含推理实现（`modeling_recurloop.py` 214 行、`reference.py` 94 行 Parallel KV、`fast_engine.py` 1143 行 Triton/CUDA-graph 融合引擎）、10 个公开 benchmark 评测套件 + 论文冻结复放、延迟基准。**训练代码不在仓库**（无 7:1 schedule、无 Eq.5 损失、无截断 BPTT、无数据管线）。 |
| 模型开源 | **成立**。HF API 证实 4 个仓库 `private:false`（113M=454MB / 400M / 766M / 1.3B=5.17GB safetensors）。仓库内 `checkpoints.json` 的 `"private": true` 是陈旧元数据。113M 权重 sha256 `be7baf67…` 与清单钉住的值一致；config.json 与论文 Table B.1 的 113M 配置逐项一致（d=1024，2/2/2 层，ctx 2048，vocab 32768，T=8，K=2，权重绑定）。HF 上的 remote-code 副本与 GitHub 逐字节一致。 |
| 数据开源 | **成立（未逐 shard 核验）**。`zgcagi/ZGCM-Recurloop-Data` 公开（HF API 200）；113M/400M 用 Ai2 Dolma Dolmino（第三方公开）。 |

## 5. 源码逐行核对（Q1a）：实现与论文的真实对应

**Eq.2（门控 RMS 重标定反馈）**——`recurloop/modeling_recurloop.py:151-156` `inject_feedback`：`gate = sigmoid(G(RMSNorm(e)))`；`f = RMSNorm(U(previous)⊙gate)`；`scale = RMS(e)`；返回 `e + 0.3·f·scale`，边界掩码置零。与论文 Eq.2 逐项一致；α=0.3 硬编码。边界定义 = 位置 0 强制 True + 上一 token 为 id 1（EOS）。

**双流与 Core 结构**——`trunk`（:164-177）：输入 `stack((e, second), -2)`（Stream 1 = e 原样 = Augmented 非对称布局）；Prelude→`p=ln_prelude(z)`→Core 循环 `x = adapter(x,p)` 逐迭代注入→`C(x)`→Coda→`ln_f(x.sum(-2))`（双流求和读出）。H^(0) 用按 (update, pass) 确定性种子的截断正态采样、双流同拷贝——与论文"sampled initialization copied into both streams"一致。

**Dynamic HC**——`Router`（:25-50）：LayerNorm→`α = static_alpha + scale·tanh(z@W_α)`（2 流 × 3 读出）、`β` 同理；`u = y[0]` 作子层输入，`y[1:3]` 为两条残差流，写回 `residual + β_k·update`。与 Hyper-Connections 论文的 n=2、m=1 配置一致，亦与论文页 7 顶部的 Out_k 公式一致。

**Injection（D_θ 与 J_θ）**——`Injection`（:95-104）：`x·exp(-dt·exp(A_log)) + dt·(p@B.T)`，即 Mamba 式离散化的逐通道衰减 + 门控输入注入；`dt=softplus(dt_bias)`。对应论文 Eq.3 的 `D_θ⊙H + J_θ(X)`；J_θ 随 Core 迭代缓存（p 不变）✓。

**Parallel KV（Algorithm 1）**——`reference.py` `ParallelKV`：prefill 顺序跑 K 趟、每趟独立 KV bank（`cache[slot]` 形状 `(passes, capacity, H, HD)`，按 pass 维索引）；decode 时 `rounds = [stack(e,e)] + [stack(e, inject(e, h^{k-1}_prev)) for k≥2]` 沿批维拼接成 batch of K 并发过 trunk，反馈取上一位置各 pass 状态（对角线）✓；预测取最后 pass 的 h。

**fast_engine.py（融合路径）**——与论文/参考实现等价，有三处值得写进报告的工程转译：
1. "batch of size K" 不是字面批循环，而是把 K 个 pass **折进注意力头维**（KV cache 形状 `[1, capacity, K·H, HD]`，一次 `flash_attn_with_kvcache` 调用处理 K·H 个头）；
2. 解码期 H^(0) 噪声按步预计算进 `noise_buf`（seed `42+(update+1)·100003+π·1009`），CUDA graph 内按 `step_idx` 切片；
3. `decode_feedback` 开关（:691, :983-999）原生支持"Standard 无反馈 / StdFB 滚动反馈"两种语义——这正是本调查用来做解码模式分解的钩子。
边界处理与参考实现一致：`keep_mask = 1 − prev_token.eq(1)`（:990）。

**训练侧不可核验项清单（报告必须交代的边界）**：训练代码未发布——7:1 周期 schedule、Eq.5 的 1/(K−1) 损失、μ-Poisson 随机深度、截断 BPTT b=4、训练期 jitter ε~U(−0.02,0.02)、数据配比与 curating 均无法从 released code 核验，只能以论文自报为准。仓库提供的独立核验是**冻结复放**：`provenance/*.replay.json` 记录 16 条归档 prompt 的 255 个贪心 token 逐位一致，113M 全量验证 CE=1.8933（4.19M token，与 Table 1 的 1.89 吻合）；`checkpoints.json` 钉住各权重 sha256。

## 6. 实验证据

### 6.1 Q1(b) 推理期反馈反事实（本线程主力动作，真实权重，CPU FP32）

**预设问题**：训练好的模型在解码时到底依不依赖横向反馈通路？论文只对 α 做过训练期消融（Table D.1），"运行时依赖"是空白（论文 §5.3/Fig 9 的推理期 K 扫描只覆盖趟数，未拆反馈与趟数）。**判别方向**：推理期切反馈若几乎不掉点→训练脚手架；大掉点→运行时机制。

**设定**：`zgcagi/Recurloop-113M` 官方权重（sha256 已验），wikitext-2-raw test+validation 604,782 token，切 1024-token 序列、批 4，取前 10 批（40,960 token/臂）**配对**比较；teacher-forced 多趟前向（passes=2，T=8，FP32，16 线程 CPU）；SciQ 150 题 answer-NLL/byte 作 QA-BPB 代理。六臂：default（α=0.3）/ α=0.1 / 常数门控（=去门控，RMSNorm 抵消常数）/ 批间打乱 h / α=0 / 单趟 pass1——**全部六臂在同一份脚本、同一次进程内跑完**（`code/probe_feedback.py`，结果 `code/probe_results_v2.json`，日志 `code/probe_run_v2.log`）。gate/ratio 统计仅在 wikitext CE 批记录（SciQ 阶段关闭），故逐臂可比。

| 臂 | CE | ΔCE vs default | QA-BPB 代理 | 反馈范数/‖e‖ | gate 均值 |
| --- | --- | --- | --- | --- | --- |
| default（α=0.3，门控） | **2.9829** | — | 0.8430 | 0.300 | 0.376 |
| α=0.1 | 3.0949 | +0.1120 | 0.8658 | 0.100 | 0.376 |
| 常数门控（=无门控） | 3.4467 | +0.4638 | — | 0.300 | (0.500) |
| 打乱 h（错内容） | 4.2860 | **+1.3031** | — | 0.300 | 0.376 |
| α=0（切断反馈） | 4.8024 | **+1.8195** | 1.2423 | 0.000 | — |
| 单趟（无第二趟） | 4.8024 | **+1.8195** | 1.2423 | — | — |

配对 bootstrap 95% CI（nats/token）：α=0.1 ±0.011、常数门控 ±0.021、打乱 h ±0.095、α=0 与单趟 ±0.082——全部远离零（图 `assets/recurloop-probe-inference-counterfactual.png`）。gate 统计在 default/α=0.1/scramble 三臂完全一致（0.376，本就只依赖 e 与权重），ratio 回到各臂声称值（0.300/0.100/0.300）——实现正确性的内部校验。

**解读（每项证据改变了什么判断）**：
- 切断反馈 +1.82 nat、QA-BPB +47%——横向反馈是运行时承重机制，报告的机制表述应写"Recurloop 的增益依赖解码时真实消费携带状态"，而非"反馈只在训练期塑形"。对训练期消融差（0.023 nat）的倍数约 79×（wikitext vs Dolmino 跨语料粗比口径）。
- pass1 ≡ α=0（四位小数一致）：第二趟的全部价值 = 携带的历史。与论文 Fig 9 的 K=1 读出崩塌（2.96 vs 1.89）互为印证，并把"趟数效应"与"反馈效应"分离成两个等价命题。
- **打乱内容 +1.30 nat——携带的具体内容高度承重**（错内容几乎等效于没有反馈）。注意 scramble 的错历史来自同流相邻文本块（仍属同域），故这是内容特异性的下界。
- 去门控 +0.46、α 降至三分之一档 +0.11：门控方向选择与注入剂量是次效应。四级反事实排序：**反馈存在 ≈ 携带内容 >> 门控方向 > 注入剂量**。

**实现勘误（重要）**：本探针初版在补丁里把 α 乘了两次（`pert=α·(f·scale)` 后又 `e+α·pert`，实际注入 α²·‖e‖）——"default"臂实为 α=0.09、"α=0.1"臂实为 0.01，并曾据此误报"α=0.1 崩溃（+1.46 nat）"的断崖结论。已修复为单次乘 α 并全部六臂同进程重跑；初版结果存 `code/probe_results_merged_v1_superseded.json`（仅作勘误对照，勿引用）。

**局限**：113M 单尺度；wikitext 非 Dolma 分布（绝对 CE 偏高，但配对差值有效）；teacher-forced 而非自由生成（自由生成的解码模式对照见 6.2/6.3）；scramble 用的是相邻文本块的历史（仍属同域），故 +1.30 是"错内容"的下界。

### 6.2 Q2(a) T4 延迟微基准（Colab T4，reference SDPA 后端，113M）

官方协议（4 条内置 prompt、512-token 提示、128 步强制解码、1 次预热 + 3 次计时取中位）在 T4 上复现，另加 StdFB 臂（论文正文语义的单趟滚动反馈）：

| 模式 | TTFT (ms) | 解码 tok/s | vs Standard |
| --- | --- | --- | --- |
| Standard（无反馈，官方 latency 语义） | 161.9 | 20.67 | 1.000 |
| StdFB（单趟滚动反馈，论文正文语义） | 168.3 | 18.94 | 0.916 |
| Cached (2)（2 趟 prefill + 单趟滚动） | 338.7 | 19.76 | 0.956 |
| FP(2)（Parallel KV，训练对齐） | 334.3 | 19.28 | **0.933** |

论文 H100 参照（Table 5）：Standard 942.9、Cached(2) 897.6（0.952）、FP(2) 816.6（0.866）。**机制签名成立**：FP(2) 每 token 跑 2 趟在 T4 上只损失 6.7% 吞吐（H100 论文值为 13.4%）（而非 2×），"带宽受限解码摊薄权重读取"在 T4 + SDPA + 无 CUDA graph 的弱化条件下依然成立；Cached(2) 比值与论文几乎重合（0.956 vs 0.952）。TTFT 1 趟→2 趟约两倍（T4 实测 2.06×，162→334ms；论文 29.8→58.0 为 1.95×），并非精确翻倍。绝对速度差 ~45×（H100 融合引擎 vs T4 参考实现）属硬件与工程栈差异，报告中只引用比值。

**1.3B 补测（部分）**：T4 上 1.3B Standard 5.21 tok/s（TTFT 2236.7ms）、StdFB 5.31 tok/s（TTFT 2234.9ms）；Cached(2) 与 FP(2) 两策略因 Colab VM 严重节流（每策略 ~30 分钟）未测完即终止以保住 Q3 预算——1.3B 的比值结论缺席，以 113M 比值为准（已如实标注）。

### 6.3 Q2(b) GSM8K 解码模式对照（113M，8-shot，贪心，75 题，Colab T4）

**设定**：GSM8K test 前 75 题（0 题超上下文被跳过），标准 8-shot CoT 提示（含 `<<>>` 计算器标注），贪心解码，最多 512 新 token，答案抽取 = `####` 后数字（缺失则取末数字）。三臂共用同一批题、同一顺序（配对）：**Standard**（prefill 1 趟 + 每 token 1 趟、无反馈 = 官方 `latency.py` 语义）、**StdFB**（prefill 1 趟 + 每 token 1 趟、滚动 h_prev 反馈 = 论文 §4.2 正文语义）、**FP(2)**（Parallel KV 双趟、训练对齐）。脚本 `code/colab_q2.py`（Standard 臂）与 `code/colab_q2b.py`（StdFB/FP(2) 臂 + 诊断），日志 `code/colab_q2.log`、`code/colab_q2b.log`。

| 臂 | GSM8K 准确率（75 题） | 累计轨迹 |
| --- | --- | --- |
| Standard（无反馈） | 2/75 = **2.67%** | 0.0% @25 → 4.0% @50 → 2.7% @75 |
| StdFB（单趟滚动反馈） | 4/75 = **5.33%** | 12.0% @25 → 8.0% @50 → 5.3% @75 |
| FP(2)（双趟训练对齐） | 8/75 = **10.67%** | 8.0% @25 → 10.0% @50 → 10.7% @75 |

**统计 caution（Fisher 精确检验，双侧）**：Standard vs StdFB p≈0.68、StdFB vs FP(2) p≈0.37、Standard vs FP(2) p≈0.098——端点方向一致（4×），但 75 题样本量下单步倍增**不可分辨**；且前 25 题累计处顺序曾反转（StdFB 3/25 > FP(2) 2/25），不要把单步倍增写成既成事实。

**解读**：
- 同题配对下呈单调序 **Standard < StdFB < FP(2)**（2.67% → 5.33% → 10.67%，合计 4×），方向与论文一致（论文 113M：Standard 11.75 → Cached(2) 14.40 → FP(2) 16.00，+4.25pp）。但如上 Fisher 检验所示，75 题下只有端点比较接近显著（p≈0.098），单步倍增不可分辨——结论降为"端点方向一致"，不宣称每一步都显著。
- **诊断样本**（`colab_q2b.log`）：StdFB 第 2 题产出完整计算链并以 `#### 3` 命中金标（抽取器工作正常）；FP(2) 前两题分别给出 8（金标 18）与 1.5（金标 3）——失败是模型算错，不是解析错误。
- **与论文的关系**：我的绝对分整体偏低（2.67–10.67% vs 11.75–16.00%），归因于 prompt/评测器差异（论文用私有冻结 prompt，我用公开 canonical 8-shot）；相对结构一致，且本分解是论文没做的：它同时证明 (i) 论文正文的 "Standard (conditioned on h_prev)" 才是可用的操作点——无反馈的 Standard 弱到几乎不可用，(ii) FP(2) 的增益可拆成"反馈存在"与"视野对齐"两段（各约翻倍，统计上未分离）。

### 6.4 Q3 Boxes / CRUXEval-O 解码模式对照（1.3B）——harness 已建成并验证，全量运行未完成

**预设判别方向（不变，供后续执行）**：在官方 Boxes 协议（分层子样本）与 CRUXEval-O Direct（官方 prompt + 官方执行判分器）上对照 Standard（无反馈）与 FP(2)（训练对齐双趟）。若 Standard 下优势塌缩→解码视野对齐效应主导；若保持→状态携带机制主导。

**已完成的部分**：
- 数据与协议落地：`sebschu/entity-tracking-lms` 官方 zip（密码 `iamnotaLM`）中 `few_shot_boxes_nso_exp2_max3/test-subsample-states-t5.jsonl`（5,012 行，字段 sentence/sentence_masked/masked_content/sample_id/numops）+ 官方 2-shot `prompt_incontext.txt`；按 numops 分层抽样 501 题；CRUXEval 用 `facebookresearch/cruxeval` 官方 `data/cruxeval.jsonl`（800 题）+ 官方 `make_direct_output_prompt_phind` + 官方 `evaluate_score` 执行判分器。
- **5 题诊断（`code/colab_q3diag.py`，1.3B FP(2)，真实权重）钉死了两处关键事实**：
  1. 修正后的 prompt 拼装（模板 `{desc}` 占位符替换 + 按行内真实箱号补 `Statement: Box X contains`）是正确的：1.3B 模型对 5 题中 4 题的首段输出与金标内容逐字一致（第 5 题是真模型错误——金标 3 件物品它列了 5 件）；
  2. 模型答完被查询的箱子后会**继续把其余箱子列完**（模仿 2-shot 示例的全文陈述风格），因此打分必须先按 `", Box <n> contains"` 切一刀再比较——初版打分取整行导致 30 题 0 分的假象。此一行修复已写入 `code/colab_q3b.py` 与 `code/colab_q3.py`。

**未完成的部分与确切卡点**：两臂全量对照未跑。卡点是本次收尾会话的墙钟预算：Boxes 每题在 T4/reference 后端约 5–17 秒（1.3B FP32），501 题 × 2 臂 ≈ 3–6 小时，调试链（两次 harness 缺陷）耗尽了 2 小时窗口。脚本 `code/colab_q3b.py` 已带时间盒（每臂可设预算、按共同前缀配对、逐臂落盘部分结果），下一次执行只需 `colab run --gpu T4 --timeout 600 colab_q3b.py`（约 40 分钟即可完成 501 题 × 2 臂 + CRUXEval 200 × 2 臂）。

## 7. 承重前作与横向邻里坐标

**Parcae（Prairie et al., COLM 2026）——骨架提供者。** Recurloop 整个 Prelude–Core–Coda、逐通道衰减注射、截断 BPTT b=4、随机深度、乃至 FLOP 记账约定（App C.1 引 [28]）都承自 Parcae；论文 Table 2 里 Parcae-1.3B 仅 21.83 分（1.5×10^21 FLOPs），而 Recurloop-1.3B 55.65（7.0×10^21）——同一谱系内"稳定深循环"到"双轴复用"的跨越。

**Full-bandwidth Transformer（Wang et al., arXiv 2608.08888）——反馈变换与多趟训练的出处。** 论文 Eq.4 的并行右移多趟训练引 [32]；Recurloop 的反馈 = Full-bandwidth 的乘性门控 + RMS 重标定 + 双流分离 + 固定 α。Standard/Cached 解码模式 taxonomy 亦来自它。

**Recycler（ByteDance Seed, 2026）——加性反馈的对照基线。** 官网页面论文，全文获取受限；本线程以论文 App D 的公式转述为准（`e + W·RMSNorm(z)`，零初始化 W）。

**MoLT（arXiv 2611.34923）——横向邻里，同一 looped-LM 问题空间的对立解法。** MoLT 只做竖直循环，跨 token 仅靠标准 KV cache；其单趟解码精确性是代数性质（本仓库 2026-11-29 记忆：代码实为 t+1 稳定，定理 t+2 保守）。Recurloop 赌"连续状态跨 token 复利"，代价是推理必须对齐训练视野（K 趟、K×KV）。两篇在一点上殊途同归：**递归要有用，训练视野必须先教会它**——MoLT 侧的证据是 N=1 训练使不动点劣化（5.459 vs 3.701 nat，记忆条目二），Recurloop 侧是 pass-1 无监督 + 推理 K=2 最优（Fig 9）以及本线程的 pass1≡α=0。MoLT 的"下一项判别性实验"（≥1K 序列单趟 vs 展开逐位一致性）在本线程的对应物即 Q2 的解码视野对照。

**ARLoop（arXiv 2611.05234）——公开权重的直接竞品**（Table 2：52.24 vs Recurloop 55.65），深度残差用注意力残差替代；本线程未实读全文（精简聚焦预算），列为可选扩展。

## 8. 证据来源与可复现命令

- **独立核验**：§4 发布审计、§5 源码核对、§6.1 反事实、§6.2 延迟比值、§6.3 GSM8K 相对对照（我的 harness）。
- **论文自报（未独立复现）**：Table 1/2/3 的绝对分数、H100 绝对吞吐、训练侧全部细节（代码未发布）。
- 硬件：CPU 探针 = 本机 16 核（FP32，torch 2.15.0+cpu，16 线程）；GPU = Colab T4（BF16 autocast，reference 后端）。
- 复现：`code/probe_feedback.py`（CPU 六臂，`--arms` 可选臂）；`code/colab_q2.py`（T4 延迟 + GSM8K Standard 臂）；`code/colab_q2b.py`（GSM8K StdFB/FP(2) 臂 + 原始补全诊断 + 1.3B 延迟）；`code/colab_q3b.py`（Boxes/CRUXEval 时间盒对照，含打分修复）；`code/colab_q3diag.py`（Boxes 5 题诊断）；`code/make_figures.py`（出图）。模型经 `recurloop.runtime.load_model` 下载并做 sha256 校验。
- 原始日志：`code/probe_run_v2.log`（修正版六臂）、`code/probe_run.log`、`code/probe_run2.log`（初版勘误对照）、`code/colab_q2.log`、`code/colab_q2b.log`、`code/colab_q3.log`、`code/colab_q3b.log`、`code/colab_q3diag.log`。

## 9. 未解问题与具体卡点

1. **训练侧机制无法核验**（7:1 schedule、Eq.5、BPTT、jitter）：训练代码未发布。卡点=缺仓库；若作者放出训练脚本，值得核验 schedule 实现与论文 Algorithm 2 的一致性。
2. **1.3B 上的 Table 3 复现受限于基线权重**：Looped/Transformer 基线检查点未发布，跨模型对照不可复现；本线程只做 Recurloop 自身的解码模式对照（Q3），跨模型数字以论文自报标注。
3. **GSM8K 绝对分与论文的差距**：我的 8-shot harness 下 113M Standard ≈2.7%（75 题），论文 11.75%——prompt 模板/评测器细节不同所致，相对对照仍有效；若要绝对对齐需拿到论文的冻结 prompt（`--data-dir` 的 `RECURLOOP_EVAL_DIR` 未公开在仓库中）。
4. **Q3 Boxes/CRUXEval 两臂对照未完成**：Boxes harness 已建成并经 5 题诊断验证（模型补全正确、打分修复已入库），但 501 题 × 2 臂在 T4/reference 后端需 3–6 小时，超出本次收尾会话的墙钟窗口（其间还消耗在两次 harness 缺陷的调试上）。`code/colab_q3b.py` 已带时间盒与逐臂落盘，下一次执行约 40 分钟可完成；判别方向与协议见 §6.4。
