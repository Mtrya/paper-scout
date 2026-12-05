# ProbFormer（arXiv 2612.05810）深度线程 · 调查包

**论文**：Probabilistic Transformers for Generative Models（SNU CV Lab，Hyunsoo Lee、Jihwan Kim、Sanghyeok Chu、Jin Young Choi、Sungsu Hur、Bohyung Han，2026-12-03，arXiv:2612.05810）。项目页 https://hleephilip.github.io/ProbFormer ，官方仓库 https://github.com/Hleephilip/ProbFormer_public 。

**一句话**：不训练、不改权重的"概率 token"——把预训练生成 Transformer 的每个 token 伴生一个对角高斯（均值=原确定性特征，方差=不确定度），方差在中间块用 K=4 个重加噪候选的样本方差初始化，随后用**一阶 delta method + 对角协方差闭式**沿冻结块解析传播为纯旁路辅助状态；用传播方差选 top-ρ token 做 masked 修正（image/video refinement），或按 α·√u 采样扰动中间 token（diversification）。

**证据来源分层**（本包所有断言的强度标注）：
- ①论文自报：基准数字、视频线（Wan2.2）结果、消融表；
- ②源码核实：官方仓库逐行读过的机制事实（本包 §2）；
- ③本机探针：小型 transformer 上的方差保真度测量（本包 §5，可复跑）；
- ④Colab 实测：SD3-Medium 真管线上的随机掩码反事实与逐块方差轨迹（本包 §6）。

---

## 1. 白板底稿：卡点 → 哪一刀 → 为什么有效、代价在哪

**前人卡在什么具体矛盾上。** Transformer 的 token 表示是确定性的：给定输入，特征演化轨迹唯一，模型自己不说"这个 token 的响应稳不稳、这里是否存在多个同样合理的结果"。而已有不确定性路线在这条需求上全部错位：BNN/last-layer Laplace（BayesDiff）建模的是**权重**后验，给的是"参数不确定时输出多不稳"；Deep Ensembles / MC-dropout 要多次前向；Jazbec et al. 用后验采样模型 + 语义似然（CLIP 特征空间方差），给的是样本/区域级的生成置信度，不聚焦到具体错字（论文 Fig.3：其高不确定度偏向整段文字区域与周边结构）。它们都拿不到**训练无关、token 级、空间定位**的"哪里要修"信号。

**本作动了哪处最小关键改动。** 不动权重、不加模块、不改主干计算：把每个 token 伴生一个高斯（Eq.1），方差在中间块 b 由 K=4 个"重加噪候选"过前 b 个块后的 token 样本方差初始化（Eq.9–10），再用一阶 Taylor 展开（delta method）+ 对角协方差闭式，把方差沿后续块**解析传播**（Eq.3–4：u_i^out ≈ Σ_j J_ij⊙² u_j^in），均值轨始终是原生前向。下游两个用法：refinement 取 √u 的通道均值做 token 得分（Eq.11），选 top-ρ token 用 masked score-distillation 式修正（Eq.13）；diversification 在第 d 块按 α·√u 采样扰动（Eq.14）。

**为什么有效、代价在哪。** 有效：传播方差在文本渲染错误处显著富集（图 3），以它为掩码的修正在 OAO-AttackBench/WHOOPS!/Dynamic-bench 上小幅但一致地超过 base 与全部不确定性基线。代价与边界（本包用探针与源码钉死的部分）：
1. "解析传播"不是精确高斯传递，是**一阶近似 + 三处协方差闭式**，注意力单元层级偏差很大（§5：对分支方差高估 ~2.4–3×，token 排序相关性仅 ~0.3），整块层级因残差稀释而接近无偏；
2. 修正项本身与不确定度无关——Appendix B 证明 E[Δ] ∝ −∇D_σ（masked score distillation），**不确定度只决定"改哪里"，不决定"怎么改"**（§7 的消融边际与此一致）；
3. 方法深度绑定 MMDiT/joint-attention 结构，SD3.5（QK-norm/dual-attention）与 LoRA 均被官方代码显式拒绝；视频线（Wan2.2）代码未放出，数字只能自报。

---

## 2. 机制身份：源码级证据（②源码核实）

以下全部来自官方仓库逐行阅读（克隆于 `code/probformer/ProbFormer_public`），并与论文附录 A 逐项代数验算。

### 2.1 "解析传播"到底是什么

**一阶 delta method（Oehlert 1992）+ 对角协方差闭式**，逐算子规则（论文附录 A ↔ 代码 `src/probformer/moments/diagonal.py`）：

| 算子 | 论文 | 代码 | 闭式 | 近似 |
| --- | --- | --- | --- | --- |
| 线性/仿射 | Eq.15 | `linear_paired` / `affine_paired` | u←W⊙²u | 精确 |
| LayerNorm | Eq.22–23 | `layer_norm_paired`（`_ln_var`） | u_r'←Σ_c J_rc² u_c，J_rc=γ_r/s(δ−1/D−ξ_rξ_c/D) | 一阶+对角闭式 |
| RMSNorm | Eq.26–27 | `rms_variance`（flux.py） | 同上无中心化 | 一阶+对角闭式 |
| GELU/逐元素 | Eq.16 | `gelu_paired`（`_gelu_gain`） | u←φ'(h)²⊙u | 一阶 |
| 门控乘积 | Eq.17 | `affine_paired`/调制组合 | A²u_a+B²u_b+2AB·cov | 一阶+保留成对协方差 |
| 注意力 logits | Eq.29 | `attention_moments_eager`（zvc） | (1/d_h)Σ_r[(k_jr)²u_qr+(q_ir)²u_kr] | 丢 q–k 协方差 |
| softmax 权重 | Eq.30–31 | `_softmax_var` | u_ij^A=a_ij²Σ_m(δ_jm−a_im)²u_im^S | 对角闭式 |
| 注意力输出 | Eq.33 | 同上（ovc） | Σ_j[a_ij²u_j^V+u_ij^A(v_jr)²] | 权重-值协方差丢弃 |
| 残差 | Eq.35 | `residual_paired` | u←u_left+u_right | 独立闭式 |
| CFG | Eq.36–40 | paired state 全程 | g²u_c+(1−g)²u_uc+2g(1−g)cov | 保留分支互协方差 |

我已手工验算 `_ln_var`、`_softmax_var`、`_gelu_gain` 与论文公式逐项一致（展开 (δ_rc−(1+ξ_rξ_c)/D)² 与 a_ij²(δ_jm−a_im)² 的平方和即得）。**实现与论文相符，不是另一套东西**——探针 Arm A 进一步以数值雅可比确认到 1e-8（§5）。

### 2.2 论文没写、但读代码才知道的四个事实

1. **逐块重锚定**：`backbones/sd3.py · propagate_block` 在每块解析传播后，用**原生前向**的输出覆写均值（注释："FP32 moment arithmetic must never drift/change the actual representative path, including BF16"）。所以均值轨永远逐位等于原生模型，方差是纯旁路；diversification 的注入 hook 里甚至有 `torch.equal(native, mean)` 的运行时断言。
2. **paired 状态与 CFG 互协方差**：SD3 的 cond/uncond 两支各带方差，且全程追踪同坐标互协方差（`PairedMomentState.cross_cov`，Eq.37–38 传播，Eq.40 合成 g²u_c+(1−g)²u_uc+2g(1−g)cov）。FLUX 是引导蒸馏模型，无 CFG，走单分支 `Moment`。
3. **候选噪声不污染原生采样**：`moments/noise.py` 用独立 CPU 生成器 + SHA256 派生种子（`auxiliary_seed`），K 个候选与修正噪声都从这条独立流取——base 与 probformer 共享同一条原生采样轨迹，差异只来自注入的修正/扰动。这是公平对比的关键实现细节。
4. **支持面边界**：`validate_sd3` 显式拒绝 QK-norm、dual-attention、LoRA、fused projection——即只支持原生 SD3（Medium/Large）的 `JointAttnProcessor2_0`；README 标注 video refinement "Coming soon!"，Wan2.2 的数字无代码可核。`diagonal.py` 头部注明规则改编自其 Wan PoC（`self-refine-video/functions/moment_wan.py`，未随本仓发布）。

---

## 3. 值得直接进报告的关键原文句（原语言 + 读法批注）

1. "Each probabilistic token is modeled as a Gaussian centered at its original deterministic representation, with variance characterizing its uncertainty. We then analytically propagate this uncertainty through pretrained Transformer blocks as an auxiliary state while preserving the original deterministic operations."（摘要）
   ——批注：三个卖点各对应一个机制：training-free（无参数后验）、token-level（空间定位）、auxiliary state（主干不变）。
2. "We then propagate this uncertainty through Transformer blocks using first-order Taylor approximations [41], while leaving the model's original deterministic representations unchanged."（§1）
   ——批注：论文自己点明"解析传播"= 一阶 Taylor（delta method）。这不是精确高斯传递；近似品质是本线程用探针实测的核心（§5）。
3. "Note that uncertainty propagation itself does not introduce explicit uncertainty-dependent corrections to the deterministic token, thereby preserving the pretrained model's output while effectively providing an auxiliary signal for the applications introduced in Sec. 4.3."（§3.2）
   ——批注：方差只做"决策信号"，不回馈计算。refinement 的修正项另有来源（Appendix B：masked score distillation，E[Δ]∝−∇D_σ）。
4. "Empirically, we observe that regions with high propagated uncertainty closely align with visible generation artifacts… existing uncertainty estimation methods, such as BayesDiff [31] and Jazbec et al. [27], tend to highlight broader text regions and surrounding structures."（§1/§5.2）
   ——批注：这是"空间特异性"主张的核心证据；注意它目前只有 3 例定性图，无定量重叠指标（§8 未解之问）。
5. 代码 docstring（`backbones/sd3.py`）："This is a noise-sensitivity descriptor, not calibrated posterior uncertainty."
   ——批注：作者对机制身份的自我定位比正文措辞更克制；报告的"uncertainty"措辞应据此校准（§5 探针结果支持这个克制定位）。

---

## 4. 承重前作与横向邻里坐标

| 工作 | 路线 | 与本作的关系 |
| --- | --- | --- |
| Gast & Roth, *Lightweight Probabilistic Deep Networks*, CVPR 2018（arXiv 1805.11327） | ADF：激活的 (均值，方差) 沿网络逐层传播 | **方法论祖先**。本作的传播算子就是这套 delta-method 传播搬进冻结 DiT；差异在不确定度来源（K=4 候选重加噪 vs 数据/权重）、载体（token vs 样本预测）、用途（空间掩码/采样强度 vs 预测置信） |
| BayesDiff, ICLR 2024（arXiv 2310.11142） | 末层 Laplace 参数后验 + "uncertainty iteration principle"沿去噪步传播 | **扩散侧最近前作 + 主基线**。本作砍掉参数后验（训练无关），把不确定度源换成 token 候选方差；§5.2 对比图显示 BayesDiff 热图偏"区域级" |
| Jazbec et al., UAI 2025（arXiv 2502.20946） | 后验采样模型 + 语义似然（CLIP 特征空间方差） | **横向邻里（语义置信度路线）**。置信度偏样本/区域级、不聚焦具体错字（论文 §5.2：baselines "highlight entire text regions and surrounding structures"）；refinement 消融里论文取其像素级不确定度估计构造掩码、套同一 Eq.13 只换不确定度源。也是 refinement 任务里最强的消融对照 |
| De Vita & Belagiannis, WACV 2025 | 扰动去噪预测的像素级方差 | "候选方差"思路的像素版近亲（本作初始化的直系表亲） |
| DAVE, ICML 2026；Group Inference, ICLR 2026 | 表征调制 / 整数规划选组 | diversification 任务侧的竞争路线（不经不确定度） |

谱系一句话：**BNN/Deep Ensembles（权重）→ ADF 方差传播（Gast&Roth，激活）→ BayesDiff（扩散+Laplace）→ Jazbec（样本级语义）→ ProbFormer（训练无关、token 级、解析传播的激活敏感度描述子）**。

---

## 5. Q1 探针：解析传播的方差保真度解剖（③本机实测）

**要回答的问题**：论文 central claim"propagated uncertainty faithfully captures localized instability"从未被定量验证过——全文没有任何把传播方差与真 MC 响应方差对照的测量（Empirical Output 消融只比下游任务分）。本探针在受控小模型上测：**解析传播的方差，离真值有多远、往哪偏、空间排序保不保、什么时候崩**。

**设计**（`code/probe_moments.py`，种子 20261206，全部原始输出在 `code/results/`）：
- 小型 pre-LN Transformer：D=128、N=64 token、2 头、MLP 4×、6 块；输入含 token 范数结构（1/8 token ×2.5）与异质方差轮廓（25% token 方差 ×9）。
- **直接 import 官方 `moments/diagonal.py` 算子**组合块（`linear_paired`/`layer_norm_paired`/`gelu_paired`/`attention_moments_eager`/`residual_paired`），不经我手重实现。
- 三路误差分解：
  - **Arm A（实现标定）**：官方基元算子 vs autograd/有限差分精确 diag(JΣJᵀ)——验证"代码=论文公式"；
  - **Arm B（闭式偏差）**：官方组合传播 vs 精确一阶传播——隔离"对角/独立闭式"误差；
  - **Arm C/D（MC 保真）**：官方传播 vs MC 真值（逐算子 5×10³ 样本 + 逐深度累计 3×10³ 样本）——总误差（闭式 + Taylor 截断）；
  - **Arm E（失效边界）**：输入扰动幅度 s 扫描（0.02→2.0 倍激活 std，每点 1.5×10³ 样本）；
  - **Arm F（K=4 噪声）**：候选方差估计误差 vs χ² 理论分位数，及 top-ρ 掩码稳定性（两两 Jaccard、对真值 Jaccard、得分 Spearman）。
- 纪律（2026-12-05 校准例）：Arm A 先行，通过后才信 MC 臂；MC 以 split-half 稳定性自证；种子/硬件/原始输出全部落盘。

**结果**（数字见 `code/results/probe_results.json`；图 `assets/probformer_mc_fidelity.png`、`assets/probformer_variance_trace.png`）：

- **Arm A：官方实现 = 论文公式，到 float32 精度极限**。linear/LayerNorm/GELU 的官方算子输出与精确 diag(JΣJᵀ) 的 median ratio = 1.00000000/0.99999993/1.00000002，最大绝对差 ~8e-9。→ 实现无 bug，后续所有偏差都是**方法本身的近似误差**，不是代码错误。
- **Arm B：注意力单元的闭式偏差很大，整块层级被残差稀释后接近无偏**。块 1 上，官方注意力单元方差 vs 精确一阶传播：median ratio **2.37×**（rel MAE 4.09，且从不高估变低估——单向高估）；而**整块**仅 **1.0003**（rel MAE 2.5%）。MC vs 精确一阶 = 0.996（rel MAE 0.96%）——**小扰动下 Taylor 截断误差可忽略，误差主要来自对角/独立闭式，且被残差里的 skip 方差稀释**。
- **Arm C：逐算子 MC 保真**——LayerNorm 1.04×（轻度高估，Taylor 项），GELU 0.999×，**注意力单元 2.99× 且空间得分 Spearman 仅 ~0.30**。→ 注意力规则不仅高估分支方差，还基本打乱 token 间的相对排序（在随机权重的近均匀注意力下）。
- **Arm D（逐深度累计，3×10³ 样本）**：解析/MC 中位比沿 6 块为 **1.0062 → 1.0133 → 1.0161 → 1.0211 → 1.0226 → 1.0244**（轻微系统性高估，随深度缓增），p10–p90 ≈ [0.93, 1.14]，rel MAE 3.2%→6.9%；**空间得分 Spearman 0.9385 → 0.9892**（随深度上升）。方差量级由 skip 主导、缓慢累加（解析均值 0.121→0.143 vs MC 0.120→0.137）。split-half 自证：独立半样本 cohorts 与全量 cohort 的中位相对差 2.9%/3.0%/3.0%（深度 1/3/6）。
- **Arm E（失效边界）**：s=0.02→2.0 全程无悬崖——中位比 1.0022→1.0412（缓增的高估），但**空间排序 Spearman 0.9319 → 0.6541 单调退化**：方差量级比排序更耐用，扰动变大时先伤"排序"后伤"量级"。
- **Arm F（K=4 初始化噪声）**：K=4 候选方差的**中位绝对相对误差实测 0.532**，与 χ²₃ 理论中位 |S²/σ²−1|≈0.53 吻合（相对标准差口径为 0.816）；top-ρ(0.4) 掩码在独立重抽下**两两 Jaccard 仅 0.546、对真值轮廓 0.575、得分 Spearman 0.658**——作为对照，K 增至 256 时为 0.730/0.813/0.928（仍到不了 1，因为边界 token 本就可互换）。→ **K=4 时"不确定度掩码"有过半成分是选择噪声**；这为 §7 的消融边际（传播只带来 +0.002–0.003 QA 分）提供了机制解释。

**探针改变了什么判断**：
1. "解析传播"可以放心地写成**一阶敏感度描述子**（代码 docstring 的自我定位），但不能写成校准的后验不确定度——注意力单元层级它系统性高估 ~3× 且排序失真；
2. 整块层级接近无偏是**残差稀释**的结果（skip 方差主导），不是注意力规则本身准——报告里讲机制时要拆开说；
3. 论文 "faithfully captures localized instability" 的"faithfully"需要打折：定位能力真实存在（图 3），但 K=4 初始化噪声 + 注意力闭式偏差意味着掩码里有大量噪声成分；
4. 这些结论的边界：探针是随机权重小模型；真实 SD3 的注意力模式非均匀，闭式偏差的方向/幅度可能不同（§6 的真管线 trace 部分缓解，MC 真值在 SD3 上不可得）。

**复跑**：`cd code/probformer/q1_probe && ../venv/bin/python probe_moments.py`（完整版，含 Arm A/B 的精确一阶参考；内存峰值 ~2.8GB）或 `probe_tiny.py`（仅 D/E/F，RSS ~330MB，约 25 秒）。依赖：`code/probformer/venv`（torch CPU + numpy + matplotlib）。硬件：AMD Ryzen 9 PRO 8945HS，CPU-only。**坑**：本机 agent 沙箱 cgroup（kimi-bridge.service）memory.high=3GB / memory.max=4GB，为全部代理进程共享——探针必须包 `torch.no_grad()`（否则 autograd 图把 RSS 顶到 ~2.8GB 触发 `mem_cgroup_handle_over_high` 节流，表现为随机"卡死"）；多进程/多线程同时跑会互相挤爆这 3GB 预算。

---

## 6. Q2：SD3-Medium 真管线上的随机掩码反事实 + 逐块方差轨迹（④Colab 实测，已完成）

**执行记录**：Colab L4 会话（gpu-l4，余额充足），SD3-Medium bf16 官方管线，6 个提示词 × 3 臂（base / uncertainty 官方 top-ρ 掩码 / random 同 ρ 随机掩码、同修正式、种子由 auxiliary_seed 派生），refinement 按官方协议作用于前 10% 采样步；CLIP-base 文图余弦评分。主代理接管执行（agent-48 两次 2h 超时后；期间修复 random 臂 randperm 索引 CPU/CUDA 设备不匹配 bug、CLI↔kernel 链路断连后凭增量落盘断点续跑）。脚本与全部原始产物：`code/results/q2_colab_probe.py`、`q2_summary.json`、`q2_run_summary.json`、`trace_uncertainty_00.json`。

**(a) 随机掩码反事实——"不确定度引导"拿不到支持**：
- 三臂 CLIP 文图余弦均值（6 提示词）：**base 0.3419 > random 0.3300 > uncertainty 0.3251**——两个干预臂都低于不干预的 base；
- uncertainty − random 逐提示词差均值 −0.0049（6 题中 uncertainty 只赢 2 题、差值均在 ±0.03 内）——**不确定度掩码与随机掩码在 CLIP 对齐上不可分**；
- 与论文自己的 WHOOPS! 发现同构（所有干预方法 VQAScore 0.799→0.793–0.798 低于 base，拿 QA 分换 CHAIR/recall）：本反事实把"选哪里修"的归因也钉死——在 CLIP 这个（弱）口径下，**修哪里不重要，修不修都在降分**。
- 口径边界：n=6 提示词单种子；CLIP 余弦是弱代理（论文主指标 QAScore/VQA 类）；不能外推为"论文全部基准上掩码无价值"——但结合 §5 的 K=4 掩码噪声测量（选择噪声过半）与论文自己的 Boundary 消融（只初始化不传播 0.662 vs 全家桶 0.665，薄边际），三个独立证据同向。

**(b) 逐块方差轨迹——传播大幅重塑而非保持初始化图案**（18 个 refine 步聚合，每步 18 块）：
- 方差均值沿后缀 18 块增长中位数 **1.27×10⁷**（p10 1.9×10⁶ / p90 1.24×10⁸）——对角线性化的乘性累积；
- **token 排序与初始化块的 Spearman 从首块中位 1.0（p10 0.844）单调衰减到末块中位 0.105**（p10 0.013 / p90 0.373）——读出端的掩码图案与初始化图案基本不相关；
- top-10% 方差份额从 0.111（近均匀）升到 0.218——集中度翻倍但离"稀疏定位"很远（均匀=0.1）。
- 与 §5 小探针无矛盾但必须分清两个量：小探针的 Spearman 0.94→0.99 是**解析 vs MC 的保真度**（传播算子忠实跟踪真实方差演化），trace 的 0.105 是**末块 vs 初始化块的排序漂移**（真实演化本身在大幅重塑图案）。传播是忠实的，但"忠实传播"≠"保持定位"——论文的空间特异性证据（热图落在错字字符上）对应的是**初始化块**的图案，读出端用的却是漂移后的图案；这与 Boundary 消融（只用初始化、不传播）几乎不掉分互为印证——**传播在这条管线上对掩码内容的贡献，被它自己的漂移稀释掉了**。

**校准措辞**：本线程两个独立证据链（掩码选择噪声 + 随机掩码反事实 + trace 漂移）支持把论文的 "uncertainty faithfully captures localized instability" 校准为代码自述的 "**noise-sensitivity descriptor**"：初始化块处的不确定度确实带空间信息（论文图 3 的热图证据），但经 18 块传播到读出端后排序基本重洗、且对 CLIP 对齐的修正收益与随机掩码不可分。

---

## 7. 消融边际与 trade-off 口径（①论文自报，本线程的解读）

- **OAO-AttackBench（SD3-Medium，β=0.25、ρ=0.4、K=4、前 10% 步）**：base 0.650 → Jazbec-masked 0.660 → ProbFormer 0.665（QAScore）。**消融的薄边际要看清**：Boundary（只初始化、不传播）0.662 vs 全家桶 0.665——传播在 QA/TIFA 上只贡献 +0.002–0.003，但在 binding 类指标（V-C HR 0.696→0.721、VE-C HR 0.643→0.664）上贡献 +0.021–0.025。→ **"掩码+SDS 修正"做了大部分工作，解析传播加的是一层与属性绑定相关的薄改进**。
- **WHOOPS!**：所有干预方法的 VQAScore 都低于 base（0.799→0.793–0.798），但 CHAIR-I 0.195→0.165、recall 0.846→0.869。→ refinement 在用 QA 分换幻觉减少，报告要如实呈现这个 trade-off，不能只挑有利指标。
- **Dynamic-bench（Wan2.2，视频）**：PC 3.592→3.633，MJ-Video 0.754→0.755（对 P&P 几乎平手）。代码未放出，全部自报。
- **Diversification（FLUX.1-dev，b=5、d=29、α=15、K=4）**：DINO 0.577→0.702、Vendi 2.817→3.871，且 Aesthetic/MUSIQ 不降反升——这是提升幅度最大的任务（扰动式用法天然适合方差信号）。

---

## 8. 未解之问与具体卡点

1. **视频线（Wan2.2）无代码**——README "Coming soon!"，PC/MJ-Video 提升只能当自报数字。
2. **K/ρ/β 无敏感度消融**——K=4 的初始化噪声（§5 Arm F：方差中位相对误差 53%、top-ρ 掩码两两 Jaccard 仅 0.55）意味着掩码稳定性存疑；论文未测 K=8/16 的收益曲线。
3. **"高不确定对齐伪影"无定量指标**——只有 3 例定性热图；要钉死需要 OCR/字符定位的 IoU 类指标，本轮算力内未做。
4. **随机掩码对照未跑成**——Q2 被 Colab 并发会话位卡住（§6）；这是判定"收益归因"的关键缺口。
5. **训练后模型的传播保真度未测**——探针是随机权重小模型；真实 SD3 上只能拿到方差轨迹（无 MC 真值），闭式偏差在峰值注意力下的方向未知。
6. **SD3.5/LoRA/双注意力不支持**——方法与 MMDiT 结构强耦合，外推到新架构要重推算子。

---

## 9. 包内清单与复跑方式

```
runs/2026-12-06-peel-probformer/probformer-2612.05810/
├── README.md                 # 本文件
└── code/
    ├── probe_moments.py      # Q1 完整探针（Arm A–F；官方算子直接 import；种子 20261206）
    ├── probe_resume.py       # 小内存续跑版（Arm C–F）
    ├── probe_tiny.py         # 最终采用版（Arm D–F，RSS ~330MB，适配 3GB cgroup）
    ├── make_figures.py       # 结果图（读 probe_results.json）
    ├── make_diagram.py       # 自绘机制拆解图
    ├── q2_colab_probe.py     # Q2 Colab 脚本（未执行成功，见 §6）
    └── results/
        ├── probe_results.json  # 全部臂的数字（增量落盘）
        ├── run.log / resume.log / tiny.log  # 三次运行的日志
        └── armD_*.npy          # 逐深度方差原始数组
runs/2026-12-06-peel-probformer/assets/
├── probformer_fig2_mechanism.png      # 论文图 2（机制总图，压缩版）
├── probformer_fig3_uncertainty.png    # 论文图 3（不确定度-伪影对应）
├── probformer_block_propagation.png   # 自绘：方差沿一个块的传播拆解
├── probformer_mc_fidelity.png         # Q1 四面板结果图
└── probformer_variance_trace.png      # 逐深度方差轨迹
```

复跑 Q1：见 §5 末尾。复跑 Q2：`colab new -s <name> --gpu T4 && colab exec -s <name> -f code/q2_colab_probe.py && colab download -s <name> /content/out_all.zip . && colab stop -s <name>`（需 T4 会话位空闲；脚本内部走 hf-mirror 装 SD3-Medium bf16）。
