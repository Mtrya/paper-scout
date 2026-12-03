# born-attention-2612.02459 — 深度线程调查包

目标论文：**Born Attention is Linear: Exact Sub-Quadratic Attention and Constant-State Inference from Quantum Measurement**（arXiv:2612.02459v1，单作者 Marcel Crasmaru，2026-12-03）。本地缓存：`papers/architectures/born-attention-2612.02459.md`。

本包自足：不读原论文也能重建问题、方法、证据与判断。调查形态 = 精读 + 前作/邻里实读 + 源码核查（CNet 公开仓）+ 本机 CPU 推导与探针（无 GPU）。

---

## 1. 白板底稿：动机 → 洞见 → 方案

**前人卡在什么具体矛盾上。** softmax 注意力的 exp 核没有有限维特征映射，精确算子无法低于 O(T²)（Alman–Song 2023 在 SETH 下进一步证明有界条目时不可 (1+ε) 近似，见 PolySketchFormer §1 转述）。线性注意力换有限特征映射 φ 后可精确线性化，但低维特征掉点：**实数度-2 核 (q·k)² 在规模上退化**——PolySketchFormer 附录 E Table 2（PG-19，GPT-2 small，12 层）：softmax 8k 困惑度 11.65，deg=2 为 12.72（512 处仅差 0.27，8k 处差 1.07，**随上下文拉大**），deg=4 才基本追平（11.85），deg=8 持平（11.64）。而 deg≥4 的精确特征数爆炸，只能靠 sketch 近似。

**本作动了哪一处最小关键改动。** 不升次数，而是**复数化 + 平方模**：s_kj = |⟨Q_k,K_j⟩|²（复数 query/key）。这个改动一石三鸟：

1. **精确线性化**：|⟨Q,K⟩|² = tr(ρ_Q ρ_K)，ρ_x = xx†（秩一密度矩阵）——Born 分数就是 d² 维实空间（Hermitian 矩阵 + Frobenius 内积）里的线性内积，于是前缀和 Z_k = Σc(K_j)、M_k = Σc(K_j)V_j^⊤ 给出精确的 O(Td²) 因果递推与常数状态解码（Prop. 1 / Corollary 1），无任何核近似。
2. **U(1) 相位不变性压缩状态**：|⟨e^{iθ}Q, e^{iθ}K⟩|² = |⟨Q,K⟩|²，GPT-2 的 64 实通道头（配成 d=32 复数）只需 **1024** 个精确特征，而实数度-2 核要 2080 个——相位商掉一半状态。
3. **精确保 RoPE**：φ(R_k x) = R_k φ(x) R_k†，分数只依赖相对位置 j−k，且**在线性递推内部严格成立**（Remark 3）——非线性随机特征映射做不到。

**为什么这么做有效、代价与判定边界。** 论文自己的实验给出清晰的分层结论：

- **"exact" 精确的是 Born 算子本身，不是 softmax**。线性/二次 Born 代数等价（数值 1e-6 验证）；它是否匹配 softmax 是另一个（建模）问题，证据全在小规模自报实验里。
- 实数流（setting R，复数打分塞进实数网络）：p=1 Born 落后 softmax 0.12 nats@1k、0.77@16k——**注意力稀释**（多项式分数在求和归一化下随窗口摊平，exp 保持尖锐）。
- 两个修复：**衰减** γ_h^{k−j}（RetNet 调度）把 16k 差距收回 0.12（84%），且衰减可以**精确携带在 d² 状态里**（ρ_k = γρ_{k−1} + K_kK_k†），不破坏线性形式；**p=2 锐化**（|⟨Q,K⟩|⁴）在 1k 收回 74%，但它是度-4 核，精确状态要 ρ^⊗2 即 d⁴≈10⁶ 特征——**锐化与 d² 精确状态不可兼得，衰减是唯一两全的**。
- 复数流（setting C，相位跨层传播）：1k 持平 softmax、4k 只留 1/4 差距——复数表征是复数流平价的原因之一（另一解释：mirror 未调好，论文诚实列出两种读法）。
- **GLA（门控线性注意力）在同预算下质量与速度双优**（Table 7：1k/4k 均领先；Table 3：4.4× 快、16× 少特征）——论文不回避。Born 的剩余卖点是：精确核（无近似）、精确 RoPE、U(1) 减半状态、以及常数状态解码的系统级数字（A100 上 0.12 ms/token、6.4 MB/层，1M 上下文对 FlashAttention-2 11×）。

**命中记忆条目的验证情况。**

- **2026-11-26 支线边界③**（softmax 无有限维充分统计量、线性注意力有 (S,z)）：**被细化**。本作 Remark 2 正面重述了 softmax 侧（"no exact Z_k, M_k of finite size exist"），并给出线性侧的一个度-2 构造性实例——状态 (Z,M) = (Σc(K), Σc(K)V^⊤) 正是"有限维充分统计量"结构；且 MM2/Loom 的"读出层决定接口存活"教训在此对应"实数流 vs 复数流"之差：同一算子，表征不带相位则被卡，表征带相位则平价。
- **2026-08-10 RoPE (i,i+P) 半劈配对**：**被遵守**。本线程所有旋转代码使用论文 Remark 3 的复数对角约定（通道 c 乘 e^{ipθ_c}，打包实数形式为 (c,c+d) 对旋转），并在 README 明确标注它与 HF/Qwen 的 (i,i+P) 共享频率约定不同——后者是复现 HF checkpoint 时的坑，本线程自建探针不受影响。"测归一化后读出权重、不测 logit"的教训在 Q1 探针中执行。
- **2026-10-19 读出层/口径**：**被应用**。复现 Table 5 时同时核对论文与仓库文档两个口径（逐位一致）；所有注意力探针测归一化权重并写明统计口径。

---

## 2. 关键推导重证（每步可独立核对）

### 2.1 密度矩阵恒等式与精确线性形式（论文 Prop. 1 / Corollary 1）

对复向量 x ∈ C^d，ρ_x = xx† 是 d×d Hermitian 半正定矩阵。则

s_kj = |⟨Q_k,K_j⟩|² = |Q_k†K_j|² = (Q_k†K_j)(K_j†Q_k) = tr(Q_kQ_k†K_jK_j†) = tr(ρ_{Q_k}ρ_{K_j}) = ⟨ρ_{Q_k}, ρ_{K_j}⟩_F

第三步用 (Q†K)(K†Q) = tr((Q†K)(K†Q)) = tr(QK†KQ†) = tr(QQ†KK†)（循环）。取任意实正交基 {H_a}（a=1..d²）展开 Hermitian 空间，c(x)_a = tr(H_a xx†) = x†H_a x ∈ R，则 s = ⟨c(Q),c(K)⟩。于是因果前缀状态

Z_k = Σ_{j≤k} c(K_j) ∈ R^{d²}，M_k = Σ_{j≤k} c(K_j)V_j^⊤ ∈ R^{d²×d_v}

给出 O_k = c(Q_k)^⊤M_k / (c(Q_k)^⊤Z_k + ε)，递推 Z_k = Z_{k−1}+c(K_k)，M_k = M_{k−1}+c(K_k)V_k^⊤。**每步只加一项**，状态与 T 无关：解码状态 d²(d_v+1) 实数/头。GPT-2 small 几何（d=32, d_v=64）：3.2 MB/层（fp32）。

**归一化分母的物理读法**（Remark 1）：单位键下 ρ_k/k 是上下文的混合态密度算子，分母 Q†ρ_kQ = tr(ρ_Q ρ_k) 是纯态查询与混合态上下文的保真度——注意力 = 测量。

### 2.2 精确 RoPE（Remark 3）

RoPE 是复对角酉 R_k = diag(e^{ikθ_1},…,e^{ikθ_d})。因为 φ 二次：φ(R_kx) = R_k φ(x) R_k†。于是

⟨φ(R_kQ), φ(R_jK)⟩_F = tr(R_kφ(Q)R_k†R_jφ(K)R_j†) = tr(φ(Q)R_{j−k}φ(K)R_{−(j−k)}) = |⟨Q, R_{j−k}K⟩|²

只依赖 j−k，且前缀状态累积的是 φ(R_jK_j)、查询收缩 φ(R_kQ_k)——恒等式在线性递推内严格保持。实数度-2 核同样享有多项式映射的这一性质；非线性随机特征映射（Performer 等）没有。

### 2.3 稀释与衰减的定量机制（Q1 推导 + 探针，本线程主推导）

**无衰减（plain，p=1）**：各向同性随机单位键下 E|⟨Q,K⟩|² = 1/d（复数情形；由 E|Q_c|² = 1/d 与独立性可得）。因此

- 分母 D_k = Q†ρ_ctxQ = Σ_j s_kj ≈ k/d，随 T 线性增长；
- 对齐 needle（K* = Q，s* = 1）的归一化权重 w* = s*/(s* + (T−1)/d) ≈ **d/T**——与距离 Δt 无关：**只有稀释、没有定位**；
- 注意力熵 H → ln T；
- 谱上：ρ_ctx/k → I/d（最大混合态），特征值全谱压平到 1/d。

**p=2 锐化**：s = |⟨Q,K⟩|⁴。复单位向量 |⟨q,k⟩|² ~ Beta(1, d−1)，故 E|⟨q,k⟩|⁴ = 2/(d(d+1))。于是 w* ≈ 1/(1 + 2(T−1)/(d(d+1))) ≈ **d(d+1)/(2T)**——仍是 1/T 稀释，但在 d=32 时比 plain 慢 16 倍；距离曲线上依然无定位。

**衰减（γ_h，RetNet 调度 γ_h = 1 − 2^{−(5+h)}）**：衰减分数 γ^{k−j}s_kj 等价于衰减状态 ρ_k^γ = γρ_{k−1}^γ + K_kK_k†（两边同乘即证）。于是

- 分母 D_k = (1/d)(1−γ^k)/(1−γ) → **N_eff/d**，N_eff := 1/(1−γ) = 2^{5+h}（h=0..3 → 32/64/128/256），有界；
- needle 权重 w*(Δt) ≈ γ^{Δt}/(γ^{Δt} + N_eff/d)——**与 T 无关、随距离指数衰减**；半衰期 ≈ 0.69·N_eff（CNet 仓库注释同样写明）；
- 熵有界（探针测得 ≈3.5 nats）；
- 权衡：窗口小 → 近处锐（γ=1−2^−5 在 Δt=32 仍有 0.27）但远处全忘（Δt=256 → 0.0003）；窗口大 → 远处可达（γ=1−2^−8 在 Δt=512 仍 0.017）但处处权重低。**衰减治稀释的代价是构造性遗忘**——与论文 Table 6 的 repeat-copy 结果（衰减后 512 外检索消失）一致。

**chunkwise γ 代数（与 CNet `gpu/born_linear_cnet.md`、`gpu/reduce.cpp` 逐条对照）**：键在 chunk 内预乘 γ^{C−1−j'}（存到 chunk 末端的标度），状态每跨界乘 γ^C，查询读出乘 γ^{i+1}，chunk 内分数 γ^{i−j}。合成指数：γ^{(c−c')C}·γ^{C−1−j'}·γ^{i+1} = γ^{(c−c')C+i−j'} = γ^{k−j}，与全局衰减定义一致。**探针数值校验：chunkwise 线性形式 vs 直接二次衰减 Born，最大偏差 1.2e-15（fp64，机器精度）**——论文声称的 "kept exactly in the d² state"（2e-4 口径为 fp32）在 fp64 下严格成立。

### 2.4 相位不变性的结构性优势（Q3a 的"算穿"论证）

论文 Remark 3 只说了一句："|·|² is invariant to a global phase… The real squared dot product (q·k)² is sign-invariant and has no interference." 这句话背后有一个可证的结构性事实：

**命题**：在打包实表示（[Re; Im] ∈ R^{2d}）上，任何单一双线性形式的平方分数 (x^⊤Ay)²，在键的全局相位旋转 x → R(φ)x 下是 φ 的纯正弦组合 cosφ·(x^⊤Ay) + sinφ·(x^⊤AJy)（J 为逐通道 90° 旋转），**必过零**；而 Born 分数 |⟨q,k⟩|² = (x^⊤Ay)² + (x^⊤AJy)² 恰是这个正弦的复振幅平方，**相位不变**。

推论：存在一类"相位编码检索"任务（键携带随机全局相位 nuisance），单头实数 (q·k)² / softmax 在原理上无法完美解决（目标分数会周期性归零），而 Born 结构性地免疫。这正是 Q3a 探针的设计依据。

---

## 3. 探针与实验（配置、种子、原始结果）

全部本机 CPU（numpy/torch fp64/fp32，无 GPU）。脚本与本 JSON 同目录；图在 `runs/2026-12-04-bornattention-anyh/assets/`。

### 3.1 Q1：稀释—衰减耦合探针（`q1_dilution_probe.py`）

配置：d=32 复数头，单位随机复键 + 对齐 needle（植入 Δt=32 处），T ∈ {128…65536}，5 seeds（0–4），fp64。三种算子：plain / p=2 / decay（γ_h = 1−2^{−(5+h)}，h=0..3）。所有指标测**归一化注意力权重**（2026-08-10 教训：不测 logit）。

结果（均值；JSON 含 std）：

| 指标 | plain | p=2 | decay(γ=1−2⁻⁵) | 理论 |
|---|---|---|---|---|
| needle 权重 @Δt=32, T=1024 | 0.0305 | 0.3459 | 0.2787 | plain 1/(1+1023/32)=0.0303；p2 1/(1+2·1023/1056)=0.340；decay γ³²/(γ³²+N_eff/d)=0.266 |
| 同上 @T=16384 | 0.00195 | 0.0312 | 0.2766 | plain 32/16384=0.00195；p2 渐近 0.0322 |
| 同上 @T=65536 | 0.00049 | 0.0080 | 0.2837 | — |
| 分母 @T=16384 | 513.8 | 32.1 | 1.31 | T/d=512；2(T−1)/(d(d+1))=31.0；N_eff/d=1.0（+needle 项 γ³²≈0.36 → 1.36） |
| 熵 @T=65536 (nats) | 10.68 | 9.97 | 3.51 | ln T = 11.09；衰减有界 |
| needle 权重 @Δt=256, T=16384 | 0.00195 | 0.0316 | 0.00031 (γ=1−2⁻⁵) / 0.0022 (γ=1−2⁻⁸) | 衰减指数遗忘 |

三个判定全部兑现：**plain 的距离曲线在所有 Δt 完全平坦**（0.00194–0.00197，纯稀释无定位）；**p=2 同为 1/T 律但慢 ~16×**；**decay 的 needle 权重与分母、熵全部 T 无关**，随 Δt 指数衰减。特征谱（T=16384，迹归一）：plain 全谱压在 [0.0288, 0.0339]（1/d=0.03125，最大混合态——稀释的量子表述实测）；衰减谱各向异性（top 0.0857）。

**chunkwise 校验**：1.2e-15（γ=1−2⁻⁵）/ 1.0e-15（γ=1−2⁻⁸ = 0.99609），见 3.3 节说明。

图：`assets/born-dilution-decay.png`（三面板：needle 权重/分母/熵 vs T）、`assets/born-needle-distance.png`（权重 vs Δt，含理论虚线）、`assets/born-eigspectrum.png`（上下文态谱：平坦 vs 各向异性）、`assets/born-dilution-schematic.png`(自绘机制示意图：两条因果链)。

**这些数字改变了什么判断**：论文只给了"decay 收回 16k 差距"两个工作点；本探针给出可外推的机制律——稀释 = d/T（可由 1/d 均值直接推出），衰减 = 有效窗口 N_eff=2^{5+h} 的指数定位。报告可以直接引用"head h 的有效窗口 ≈ 2^{5+h} tokens"这一可验证预测，而不是复述表格。

### 3.2 Q3a：相位判别合成任务（`q3a_phase_probe.py`）

任务：M=8 个随机复数码本向量 u_m（C^32，非正交），L=16 个键 token，每个 token 码 m_j + 随机全局相位 nuisance K_j = e^{iφ_j}u_{m_j}（φ_j ~ U[0,2π)），其中一个 token 的码 = 目标码 m*；查询 Q = u_{m*}。模型/打分器须指出目标码。**对照臂**：φ=0（无 nuisance，任务对所有打分器可解）。判据（事先写明）：nuisance 下 Born ≈100% 且实数核显著落后 → 相位有判别力；学习后实数核追平 → 相位优势仅限固定表征。

**Q3a-i 固定投影（无训练，4000 instances × 5 seeds）**：nuisance 下 **born 100.0%**、realdeg2 96.8%、softmax 75.5%（加 RoPE：100% / 95.6% / 73.8%）；无 nuisance 对照三者全 100%。目标权重质量：born 0.856、realdeg2 0.815、softmax 0.180。**判定：相位判别力在分数层面真实存在，且 Born 结构性完美**——与 §2.4 的正弦过零论证定量吻合（softmax 的线性分数被 exp 放大负半周损失 ~25%；realdeg2 的 cos²φ 只在过零附近失利）。

**Q3a-ii 学习投影 + RoPE（torch CPU，5 seeds，3000 训练/1000 测试，600 epochs 全批 Adam 3e-3；实数 mixers 参数翻倍的保守口径）**：

| mixer（nuisance） | 最终测试准确率 | 学习曲线（epoch 0/100/300/600） |
|---|---|---|
| softmax | **93.7%** | 0.125 → 0.66 → 0.933 → 0.937 |
| realdeg2 | 28.0% | 0.127 → 0.295 → 0.291 → 0.280 |
| born | 26.8% | 0.117 → 0.27 → 0.274 → 0.268 |
| softmax（无 nuisance 对照） | 100% | — |
| realdeg2（对照） | 98.8% | — |
| born（对照） | 97.8% | — |

**诊断实验（`q3a_diag.py`，分辨失败层级）**：冻结 Wq/Wk 为恒等（born 的注意力此时**精确 one-hot 命中目标**）、只训 Wv+readout——born 仅 **45.2%**、realdeg2 40.6%、softmax 15.2%（chance 12.5%）；born 可训练投影延至 2000 epochs 仍停于 28.6%。

**判定（按事先写明判据）**：
1. **分数层**：相位判别力真实存在，Born 结构性完美（100% vs 96.8%/75.5%）——"phase is the plausible reason" 在机制层面成立。
2. **端到端层**：优势**没有**转化为 Born 的学习胜利。两个卡点被诊断实验分离：(a) 实线性 value/readout 通路对相位旋转不不变——即使注意力完美，码信息在读出层也只剩 45% 可恢复（2026-10-19"读出层"教训的又一次兑现）；(b) |·|² 分数的梯度 ∝ 分数本身，初始化附近自抑制，Born 的 (Wq,Wk) 600/2000 epochs 均未逃出（恒等解在假设类内，属优化失败而非表达力缺失）。
3. softmax 端到端 93.7% 表明联合优化能找到模块化分解（完美注意力 + 学读出）找不到的解。
4. **与论文的关系**：这为论文自己的发现提供了机制侧注脚——p=1 Born 在实数流落后、需衰减/锐化/复数流修复（Table 4/7）；"相位结构优势 ≠ 端到端训练优势"，论文的谨慎措辞（"phase is the plausible reason"）是恰当的。

图：`assets/born-phase-task.png`（面板 a：固定投影准确率；面板 b：学习曲线）。

### 3.3 Q2：CNet 源码落地（`code/cnet/`，公开仓 github.com/crasmarum/CNet）

- **克隆与构建**：`git clone --depth 1` 于 2026-12-04；上游 Makefile 的 g++ 分支残留 clang 专属 `-Xclang -fopenmp` 标志（公开仓小 bug），以 `make CXXFLAGS="-std=c++11 -fopenmp -O2 -MMD -MP" LDFLAGS="-lgomp" test_bornattn_mh` 覆盖后 **CPU 构建成功**（无 CUDA）。
- **测试全过**：`~/test_bornattn_mh -gpu 0`（跳过 GPU parity）输出——Wirtinger 有限差分检查（Born 因果/全 attention、带/不带 decay、RoPE、慢衰减调度 base7/step2）worst ≈7.4e-6 全 ok；**head-slicing oracle 精确为 0**；**step 模式（常数状态流式）vs 二次全窗 max|dO| = 1.8e-7 ~ 4.2e-7（含 decay）**——Corollary 1 在本机 CPU 数值复现；序列化往返 ok。**PASS**。
- **源码-论文对照**（确切位置）：
  - `impl/bornattn.h:151-188` 二次 CPU 前向：c_h[k,m] = Σ Q conj(K)，s=|c|²，`s *= pow(gammaOf(h), abs(k-m))`（line 168，衰减），A = s/(Sk+eps)——即论文式 (2)+衰减。
  - `impl/bornattn.h:109-149` `forwardStep`：状态 R[m][n] = Σ_j conj(K_j[m])K_j[n]（dh×dh）与 Ms[m][n][v]（dh×dh×dh），衰减时每 token R,M ×= γ（line 115-119）；读出 den = Σ q_m conj(q_n) R[m,n]、num_v = Σ q_m conj(q_n) Ms[m,n,v]——即 Corollary 1 的 d²(d_v+1) 实数状态（此处 d_h²+d_h³ 复数 = 同一规模）。
  - `impl/bornattn.h:83-87`：γ_h = 1 − 2^{−(base+h)}，base=5、step=1，注释"Half-life of head h ~ 0.69·2^(base+step·h) tokens"——与 Q1 推导的 N_eff = 2^{5+h} 一致。
  - `gpu/born_linear_cnet.md`：线性模式（branch born-mh-linear，2026-10-16）GPU-only，CPU 保二次作 oracle；文档内 A100 基准表（108/222/692/2147/11325 ms 二次 vs 19.6/39/78/155/310 ms 线性）与论文 Table 5 **逐位一致**；常数状态生成 `-check`（STEPCHECK max|dp| 1e-5 PASS，300 字符 2.55s vs 101s，40×）与论文 §6 一致。
  - `gpu/reduce.cpp:755-800`：`gpu_born_rowscale__`（keys γ^{C−1−t} / queries γ^{t+1}）、`gpu_born_scale_bh__`（state ×γ^C）、`gpu_born_chunk_forward__`（intra γ^{kc−m}）——Q1 的 chunk 代数逐条对上。
  - `impl/linear.h` 是全连接层（重名，勿混淆）；线性注意力实现在 `bornattn.h` 的 linear 模式 + `gpu/reduce.cpp`。
- **不可复现部分（如实标注）**：论文 PyTorch 侧脚本（train_wt103.py、bench_linear.py、fused/born_triton.py、cnet_torch.py、eval_ctx.py 等）在作者全部 4 个公开仓（CNet/HadamardNets/TinyServer/TokenGame）中均不存在——**setting R/C 的全部训练质量数字（Table 4/6/7/8）与 fused kernel 时间只有自报**。CNet 侧（Table 5、Appendix A 框架部分、流式解码）可复现。

---

## 4. 前作与邻里坐标（实读依据）

| 作品 | 关系 | 实读依据与坐标差异 |
|---|---|---|
| **CNet [3]**（arXiv 2610.08592，同作者） | 直接承重：Born 注意力出生地 | 缓存 `papers/architectures/cnet-complex-dl-framework-2610.08592.md`。继承：算子定义、复值全栈（Wirtinger/TokenNorm/RoPE）、1.52 nats/char 平价。新论文补：密度矩阵刻画、精确线性递推/解码、T*=d²、实数流基准、机制消融。CNet 已有"复 sesquilinear 是实多项式核表亲 + 相位不变配 RoPE"的直觉，新论文将其定理化、基准化。 |
| **PolySketchFormer [8]**（arXiv 2310.01655，ICML 2024） | 直接承重：多项式核谱系 + "deg-2 退化"证据 | 缓存 `papers/architectures/polysketchformer-2310.01655.md`。附录 E Table 2/3：deg-2 随上下文退化（8k 差 1.07 困惑度）、deg≥4 持平——本作动机的实据。差异：本作不 sketch、不升度，用复数化把特征减半并保精确 RoPE。 |
| **HLA [22]**（arXiv 2510.27258） | 直接承重：二阶常数状态递推模板 | 缓存 `papers/architectures/hla-higher-order-2510.27258.md`。二阶前缀统计（S^K=Σkk^⊤ 等）+ associative-scan 分块训练 + 严格因果掩码变体。本作 §3 的 (Z,M) 是其度-2 多项式核特例的复 Hermitian 压缩版；因归一化分母与分子同核，Born 不需要 HLA 的 (G,h) 交叉修正项——结构更简。 |
| **Performer/RFA + Alman–Song** | 邻里：为何必须换核 | 经 PSF §1 核验：Performer 特征维数随 R² 指数增长；SETH 下有界条目不可近似——Remark 2 的理论靠山。 |
| **TPA**（arXiv 2501.06425） | 邻里：张量积注意力 | 张量分解压缩 Q/K/V 与 KV cache（作者与 HLA 重叠）；目标不同（cache 压缩而非核线性化）。**briefing 中的 "T2B" 未能定位**（arXiv/GitHub/仓库记忆均无此名注意力论文），以 TPA 代替坐标；若 T2B 另有所指请补充出处。 |
| **2-simplicial attention**（2507.02754 等） | 邻里：升阶方向 | 三线性/高阶收缩分数——与本作"同维度相位化度-2"相对照的不同路线。 |
| **Zenodo 市场监控笔记**（2026-10-28，同作者） | 旁证 | 已演示 CNet Born attention 的精确有限状态递推流式推理——线性递推思想先于本论文出现于应用笔记。 |

---

## 5. 证据分层（报告引用时就地注明）

**独立核验（本线程可直接复核）**：
- 密度矩阵恒等式与线性形式（代数 + 探针 chunk 校验 1e-15）；
- Corollary 1 常数状态（CNet CPU 测试 step-vs-full 4e-7，含衰减）；
- 衰减的 chunk γ 代数（与 GPU 核逐条对照 + 数值校验）；
- 稀释/衰减机制律（Q1：d/T、N_eff=2^{5+h}、熵界、谱平坦化）；
- CNet 仓 Table 5 与论文逐位一致；PSF deg-2 退化数字；HLA 结构同构。

**论文自报（无放出代码，本线程未复现）**：
- setting R/C 全部训练质量数字（Table 4/6/7/8：0.12/0.77/0.32 nats、74% 收回、1.66/1.70 bits/byte 等）；
- fused Triton kernel 时间与 FlashAttention-2/3 对比（Table 3/14）；
- "phase is the plausible reason" 的因果解释（本线程 Q3a 提供了机制侧支持，见下）。

**论文自己的边界声明（§8）**：不构成"一般性替代 softmax"的证据（size S、3–5k steps、1–3 seeds、128k 仅 2 blocks）；GLA 同预算质量速度双优是论文自报且本线程无法复核——报告不得回避。

---

## 6. 好奇心清单结局与未解之问

- **已解决**：衰减为何有效且代价是什么（N_eff 机制 + 指数遗忘代价，Q1）；线性形式是否真的"exact"（chunk 校验 1e-15 + CNet 测试）；相位不变性是否只是叙事（Q3a 给出结构论证 + 实测，见下）。
- **未解 1（卡点：无放出训练代码）**：setting R 的 0.12 nats 差距与 Table 4 消融无法外部复现；若要复核需按论文附录 C 重写训练脚本（尺寸 S 43M、WikiText-103，超出本线程 CPU 预算，Colab 单卡亦非一次会话可完成）。
- **未解 2（卡点：任务构造）**：复数流（setting C）的"跨层干涉供锐度"解释未被论文分离（mirror 绝对水平未调）；本线程 Q3a 只在单层机制层面支持相位判别力，端到端复数流 vs 实数流的因果检验需要训练级实验。
- **未解 3**：d=64/128 头几何下 T* 与 crossover 外推（论文 Table 14 自报 d=64 时交叉点移到 128k、d=128 无交叉）——本机无 GPU，未复核。
- **未解 4（Q3a 留下）**：|·|² 分数的训练动力学——本探针显示其梯度 ∝ 分数本身导致初始化附近自抑制（Born 在 2000 epochs 内未逃出，而恒等解在假设类内）。下一个判别性实验：给 Born 分数加可学习温度/对数域训练或更好的初始化（如 Wq/Wk 初始化为近恒等），检验停滞是否消失；这直接关系"复数 Born 在真实训练装置中是否可用"。
- **Q3b（Colab tiny LM）按门槛跳过**：审定条件是"Q3a 出现清晰分离"——实际 Q3a-ii 中 born（26.8%）与 realdeg2（28.0%）无分离、softmax 反超至 93.7%，训练级验证的预期信息增益已低，故未动用 Colab（余额未消耗）。

---

## 7. 复跑指南

```bash
# 环境（本机 CPU）
uv venv code/born-venv --python 3.12
uv pip install --python code/born-venv/bin/python numpy matplotlib torch \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu

# Q1 探针（~15 s）→ q1_out/q1_results.json
MPLBACKEND=Agg code/born-venv/bin/python \
  runs/2026-12-04-bornattention-anyh/born-attention-2612.02459/code/q1_dilution_probe.py \
  --out runs/2026-12-04-bornattention-anyh/born-attention-2612.02459/code/q1_out

# Q3a 探针（~8 min）→ q3a_out/q3a_results.json
MPLBACKEND=Agg code/born-venv/bin/python \
  runs/2026-12-04-bornattention-anyh/born-attention-2612.02459/code/q3a_phase_probe.py \
  --out runs/2026-12-04-bornattention-anyh/born-attention-2612.02459/code/q3a_out

# Q3a 诊断（冻结恒等投影臂 + born 2000ep，~6 min）→ q3a_out/q3a_diag.json
MPLBACKEND=Agg code/born-venv/bin/python \
  runs/2026-12-04-bornattention-anyh/born-attention-2612.02459/code/q3a_diag.py \
  --out runs/2026-12-04-bornattention-anyh/born-attention-2612.02459/code/q3a_out/q3a_diag.json

# 图（6 张 = 5 张生成 + 论文 Figure 1 转存，写入 ../assets，born- 前缀）
MPLBACKEND=Agg code/born-venv/bin/python \
  runs/2026-12-04-bornattention-anyh/born-attention-2612.02459/code/make_figures.py \
  --q1 .../code/q1_out/q1_results.json --q3a .../code/q3a_out/q3a_results.json \
  --assets runs/2026-12-04-bornattention-anyh/assets

# Q2：CNet CPU 测试（上游 Makefile g++ 分支有 -Xclang 残留，需覆盖标志）
cd code/cnet && make CXXFLAGS="-std=c++11 -fopenmp -O2 -MMD -MP" LDFLAGS="-lgomp" test_bornattn_mh
~/test_bornattn_mh -gpu 0
```
