# daro-2612.05783 — DaRo：数据即教师（玩具裁决 + 走廊审计）

**论文**：The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions（arXiv 2612.05783，Jiang et al.，CityU HK × Tencent Video × Magic Light，2026-12-04）。缓存：`papers/architectures/daro-2612.05783.md`；官方仓：`code/daro-probe`（HunyuanImage-3.0 训练代码 + Qwen/HY 推理代码；HF 权重 Qwen-Image-DaRo、HY-3.0-Distil-DaRo 与数据集 DaRo-MD 已发布）。

**一句话结论**：DaRo 把少步扩散后训练的监督信号从"教师分数"换成"目标数据本身"——在每个 rollout 噪声级上，用冻结 Observer 特征上的 energy distance 把学生状态分布拉向同噪级的前向加噪数据分布。本线程用 2D 八模态高斯混合上的七臂玩具裁决实验测得：**数据派生的分布匹配信号不仅追平而且明显胜过教师分数蒸馏（含解析真分数的 oracle 教师），直接微调（SFT）完全无效，打乱目标的对照爆炸**——支持工作区"监督信号清晰度光谱"上「数据派生 × 分布保持」这一格。同时得到一个诚实的尺度边界发现：**玩具里"仅末层匹配"与全走廊打平**——8 步 init 的中间层边缘本来就贴着走廊，全部赤字集中在 σ=0 末层；论文中走廊相对终端损失的增益（Table 3：Gap 62.7% vs 32.8%）应依赖高维图像才有的层级化误差结构与深网络全反传的病态条件，玩具不具备。

---

## 1. 白板底稿（三要素）

**前人卡在哪（两难）**。少步扩散后训练的监督信号只有两族，各有一堵墙：

- **教师派生**：分布匹配蒸馏（DMD/DMD2）用教师分数与伪分数之差当 KL 梯度；在线策略蒸馏（OPD/pi-flow/Dance-OPD）在学生 rollout 状态上回归教师速度；对抗蒸馏用教师判别目标。它们都要求**白盒教师内部状态**——GPT-Image、Midjourney 这类黑盒生成器只给最终图像，给不出分数/中间状态；而且即使教师可得，学生分布被钉死在教师分布之内（教师本身是真实数据的有损近似）。
- **数据派生（直接微调/SFT）**：信号来自数据，但只在**前向加噪的数据点**上做回归——模型自己的采样状态无人监督（exposure bias）。对少步模型做 SFT 会塌：论文 Table 1 里 HY-3.0-SFT FID 28.25→42.58，ImageNet 上 4 步 init +SFT 反而 95.03→100.46。

论文引言把前一种范式的结构说破：**"the base model learns from real data, and the student learns from its own base model"**——学生向自己的基座学习，天花板被嵌套死。

**本作动了哪刀（三刀）**：

1. **换信号源**：目标数据（真实图像或黑盒生成器产出）直接当教师，不要任何教师内部状态；
2. **挪匹配位置**：不在最终输出上匹配，而是在 rollout 的**每一层** k（噪声级 σ_k）上，把学生状态的经验分布对齐"教师图像前向加噪到同一 σ_k"的分布——论文称之为 **Distribution Corridor**（分布走廊）；
3. **换散度**：不用 KL/分数差（需要密度估计），用**冻结视觉编码器（DINOv2 第 6 块）patch-token 袋上的 energy distance**——第一项把学生 token 拉向教师 token（吸引），第二项把学生 token 彼此推开（斥力=模式覆盖），第三项与 θ 无关。每层损失只反传到产生该状态的那一步（stop-gradient，Eq. 7），不穿整条 rollout。

**判定与代价**。论文证据：三个骨干（Qwen-Image / Qwen-2.1 / Z-Image / HY-3.0）上 FID/CMMD/HPSv3/DPG 全面优于 DMD2、FD-loss、OPSD、SFT；8 步即追平或超过多步基座的 FID（Qwen-2.1-DaRo 17.04 vs 40 步基座 17.59）；多样性保持显著更好（Table 2：DINO-Div/CLIP-Div 变化 <5%，Base 覆盖率 85.75/86.50 vs DMD2 64.25/53.67）；人类盲测 arena 前三全是 DaRo 变体。代价（论文自认，附录 G）：对细粒度几何结构（文字渲染、建筑线条）约束弱——黑盒设定下只有有限个无配对目标样本可用；监督质量受冻结 Observer 的表征上界限制（Eq. 11 的 ε 项）；每层都要 VAE 解码 + Observer 前向，训练开销高于纯 latent 目标（Table 1 训练效率 0.04–0.25× SFT）。

## 2. 关键原句（保留原文，供报告直接引用）

- 摘要（问题陈述）："Diffusion post-training typically relies on teacher scores or intermediate predictions, which are inaccessible for black box generators and constrain the student to the teacher's distribution. Direct fine-tuning supervises forward-noised data, leaving the model's sampling states unsupervised."
- 引言（范式批判，原文加粗）："the base model learns from real data, and the student learns from its own base model"
- §3.2（走廊定义）："we call q¹, …, q^K a Distribution Corridor and train each rollout-state marginal p_θ^k(·|c) instead of individual trajectories to match q^k"
- §3.2（逐层 stop-gradient）："Each ℓ_k updates only the step producing s_k."（Eq. 7：ŝ_k = sg(s_{k−1}) + (σ_k−σ_{k−1})·v_θ(sg(s_{k−1}), σ_{k−1}, c)）
- §3.3（ED 三项分工）："The first term draws generated tokens toward teacher tokens, the second spreads them out to cover the teacher distribution (Fig. 3(c)), and the third is constant in θ."
- §5.1（对 DMD2 的机制批评）："We believe the cause is that DMD2's distribution matching signal comes from the base model itself, whose frozen score serves as the 'real' distribution. The additional GAN loss on reference images is too weak to pull the student toward a specific teacher."
- Fig. 7 图注（与本项目玩具 per-level 发现直接对应）："DaRo improves marginal alignment, most visibly at low noise."
- 附录 G（边界自认）："DaRo provides weaker constraints on fine-grained geometric structure, such as text rendering or intricate architectural lines."

## 3. 承重前作与横向邻里坐标

| 工作 | 信号 | 与 DaRo 的关系 |
|---|---|---|
| **DMD/DMD2**（2311.18828 CVPR'24 / NeurIPS'24） | KL 梯度 ≈ 教师分数 − 伪分数（作用在重加噪的生成输出上）+ GAN 项 | 直接前作与主基线。继承"分布级匹配优于逐点回归"；改：信号源换数据、匹配挪到逐层 rollout 边缘、散度换冻结特征 ED。论文 Fig.5b 实证 DMD2 换教师集（Midjourney vs GPT-Image-2.5）漂移轨迹几乎重合——信号来自 base 自身 |
| **SFT / 直接微调**（Flow-Matching 回归） | 前向加噪数据点上的速度回归 | 对照组。不涉及模型自身采样状态；论文与本项目玩具都显示它救不了少步采样差距 |
| **OPD / Dance-OPD / pi-flow** | 教师在学生状态处的速度 | 白盒专属（黑盒给不出中间状态）；Dance-OPD 只能拿 base 当教师，产出缩回 base 分布（Fig. 9/10） |
| **Flow-GRPO 等 reward 后训练** | 奖励模型/偏好 | Table 2：+RL 臂多样性掉 53–60%，典型 reward 塌缩——DaRo 免 reward 且保覆盖 |
| **DiffusionNFT**（2509.16117，ICLR'26 Oral，NVIDIA）——横向邻里 | 同样免教师分数，但走 RL：在前向过程上做监督式 flow-matching，按 reward 对比正/负生成样本加权回归，免策略梯度、兼容黑盒求解器 | 关键对照：两者都绕开教师分数，但 DiffusionNFT 的信号仍是**逐点速度回归**（点估计、reward 门控）；DaRo 是**免 reward 的分布级匹配**。放在清晰度光谱上：DiffusionNFT 占"奖励门控 × 点估计回归"，DaRo 占"数据派生 × 分布保持" |
| FD-loss / RDM / VarFlow（特征分布匹配家族） | 冻结特征上的 Fréchet/MMD/能量类散度 | 同工具族；DaRo 的差异在逐层走廊 + token 袋（无位置配对）。附录 Tab.5：raw VAE latent 上做 ED 分不清塌缩 checkpoint——Observer 选择是承重件 |

## 4. Q2：走廊统计量审计（论文 Eq.(9) 到底在优化什么）

**ED = 状态级 MMD（重推，对应论文 A.4）**。Observer 把每个状态 u 映为 L 个 L2 归一化 patch token f_j(u) ∈ S^{d−1}。单位球面上 κ(ξ,ξ′) = 2 − ‖ξ−ξ′‖₂ 是正定核（Székely & Rizzo 2013，论文引 [63]），故 energy distance

ED(μ,ν) = 2E‖X−Y‖ − E‖X−X′‖ − E‖Y−Y′‖ = ‖E[ψ(X)] − E[ψ(Y)]‖²_H = MMD²_κ(μ,ν)，

即 ED 是 token 边缘分布 μ^k_θ、ν^k 在特征空间 H 里的 MMD²，且 κ 是 characteristic 核 → ED=0 ⟺ token 边缘相同。定义状态级特征 Φ(u) = (1/L)Σ_j ψ(f_j(u))，则 E_{p^k}[Φ(s_k)] = E_{ξ∼μ^k}[ψ(ξ)]，于是

**ED(μ^k_θ, ν^k) = MMD²_K(p^k_θ, q^k)**，集合核 K(u,u′) = 2 − (1/L²)Σ_{j,j′}‖f_j(u) − f_j′(u′)‖₂ （论文 Eq.10）。

**W1 链（Eq.11–13）**：若存在 γ-Lipschitz 的 token→图像特征解码 ρ，则 W1(p^k_{θ,g}, q^k_g) ≤ γ·W1(μ^k_θ, ν^k) + ε_k(p^k_θ) + ε_k(q^k)；自注意力 token 使 ε 小。每步 Euler 的传输范围 W1(p^k, p^{k−1}) ≤ τ_k·E‖v_θ‖（τ_k = σ_{k−1}−σ_k）——终端损失必须在一步 τ_K 内修正漂移的 p^{K−1}，走廊则把它拆成逐层的 τ_k 尺度局部修正。终点处加 VAE 重建误差 ε_VAE 得 Eq.13。

**一阶梯度结构**：∂ℓ/∂X_a = (2/AB)Σ_b (X_a−Y_b)/‖X_a−Y_b‖ − (2/(A(A−1)))Σ_{a′≠a}(X_a−X_{a′})/‖X_a−X_{a′}‖——每个学生 token 被**拉向教师 token 质心**、被**其他学生 token 推开**。斥力项是模式覆盖的直接来源（对照：DMD 的"斥力"隐含在伪分数密度里，SDS/score distillation 则是纯吸引、已知过饱和/模糊）。

**三刀结构差异表**：

| 维度 | DMD/DMD2 | OPD | SFT | **DaRo** |
|---|---|---|---|---|
| 信号源 | 教师分数（=base） | 教师速度 | 数据点 | **目标数据（可黑盒/真数据）** |
| 匹配位置 | 最终输出（重加噪） | 学生 rollout 状态 | 前向加噪数据点（非模型状态） | **逐层 rollout 边缘 vs 同噪级数据** |
| 散度 | KL≈分数差 (+GAN) | 速度 MSE | FM 回归 | **冻结特征 energy distance** |
| 需要教师内部 | 是 | 是 | 否 | **否** |
| 模式覆盖机制 | 伪分数隐式 + GAN | 继承教师 | 点估计平均（塌） | **斥力项显式** |
| 梯度路径 | 穿整个少步生成 | 逐步（需教师目标） | 不涉及 rollout | **每层只穿本步** |

**三处论文↔代码出入与影响评估**（官方仓 `code/daro-probe/train/train_daro_hy/`，逐行核对）：

1. **c_dino 归一（代码有、论文无）**：代码把每层 ED 除以预训练期标定的 c_dino = max(d_s − d_h, 0.1·d_s, 1e-8)（d_s = σ=0 初始学生-教师 ED，d_h = 教师对半 holdout 的 ED 地板；只在末层标定、用于全部 8 层，`observers.py set_normalisers`）。影响：统一各层量纲；但本项目玩具实测 d_s 与 d_h 同量级时标定退化（3 种子里 1 种触发 1e-8 绝对地板，种子间 c_dino 极差约 6 个数量级（1.6e-2 / 1e-8 / 1.2e-2）），**而最终 W1 完全不受影响**（0.0279/0.0282/0.0289，三种子逐值）——AdamW 逐坐标归一化吸收了全局损失尺度，c_dino 实际不承重。论文不带此归一的 Eq.(6)（层权重全 1）与代码在 Adam 下等价。
2. **"full-parameter updates"（论文）vs MoE 路由专家冻结（代码）**：`hy_model.py:32-33` 实际只训 self_attn + shared_mlp + 双 layernorm + image 模块，`mlp.experts./mlp.gate.` 冻结。影响：论文口径偏松；复现显存/速度要按代码口径算，机制结论（注意力+共享 MLP 承载风格/细节迁移）不受影响。
3. **N=M=4（论文）vs 代码默认 1x1**：`arguments.py` 默认 `1x1`，论文主实验 N=4、M=4 对应 `ROLLOUT_MODE=4x4`（教师按 j mod M 槽位复用）。影响：直接跑默认配置会得到与论文不同的有效批统计；复现论文须显式设 4x4。

另两处一致性确认：Eq.(4) 教师噪声"每层/每图/每次迭代独立抽取" = 代码 `trajectory_noise(..., "teacher", visit, level)` ✓；Eq.(7) 逐层 stop-gradient = 代码层间 `states.detach()` + 每层单独 backward（`train_daro_hy.py train_window`）✓；Table 4 的 8 步调度 σ=[1,.95,.90,.83,.75,.64,.50,.30,0] = 代码 `official_sigmas`（flow shift 3）✓。

## 5. 玩具裁决实验（本项目核心证据）

### 5.1 设置（为何这样设）

2D 八模态高斯混合（半径 2.0、模态 std 0.35、均匀权重），**类条件** MLP 速度场（11→128×3→2，SiLU；每个类 = 一个"prompt"，忠实于论文的 per-prompt 无配对目标分布与 ImageNet 实验）。base = 收敛 FM 模型（16k 步、cosine 退火、batch 256）即"多步教师"；学生 init = **同一组权重按论文 8 步调度采样**（对应论文从 base/Lightning 出发的设定）。评估：固定初始噪声 2048 样本（8 类×256，跨臂/跨步配对）、64 投影 sliced-W1、RBF-MMD（median heuristic）、类覆盖/TV、类内 std 比（目标=1）、类中心误差、成对多样性、塌缩类计数。

七臂（同 lr 3e-4、同 4000 步、AdamW clip 1.0、**相同 (类,数据) 随机流配对**、EMA 0.9995 评估——论文 ImageNet 配方）：

1. `daro`：走廊臂——每层 k，N=M=64 袋上做 ED（冻结随机 ReLU 特征 Observer，L2 归一化，模拟 DINOv2；论文 N=M=4 但每图 ~1.4k token，玩具 L=1 故放大袋大小补偿），除以 c_dino（镜像官方标定逻辑），逐层 backward 只穿本步；
2. `daro_rawlatent`：同上但 Observer=恒等（ED 直接做在 2D 状态上）——检验论文 Tab.5"裸 latent 失效"；
3. `dmd`：DMD 式分数差——(fake score − 教师分数) 作用在重加噪的学生输出上，fake score 以 DSM 在学生样本上同步训练（lr 2e-3，TTUR），200 步 critic 式 warmup（对应论文附录 A.2 的对抗基线 warmup 协议），全 rollout 反传；
4. `dmd_oracle`：同 3，但"真实分数"用**解析真分数**（混合高斯条件分数闭式解）——教师路线的最强形态；
5. `sft`：标准 FM 回归（同批数据点 ×4 组 (σ,ε)）；
6. `terminal_only`：仅 σ=0 层 ED + 穿全部 8 步反传（复现论文"去掉走廊"消融）；
7. `degenerate`：走廊目标换成**随机换类的数据**（打乱目标）——检验信号是否真在读数据内容。

### 5.2 先验检查（全部通过后才跑主实验）

- **教师是合格上界**：40 步教师采样 W1 = 0.0353/0.0282/0.0267（3 种子），贴近"两次独立抽样的噪声地板" 0.0264（1.0–1.34×），覆盖 8/8，std_ratio 0.944–0.963；
- **8 步 init 确有 headroom**：W1 0.0776/0.0717/0.0733（缺口 0.042–0.047，bootstrap 95% CI 均不含 0）；失败模式是**色散收缩**（std_ratio ≈ 0.58，即 8 步 Euler 把类内 std 压掉 42%）而非模态分配错误（basin 一致率 0.975–0.978、覆盖 8/8）——与论文"构图保住、细节丢失"同构；
- **m-平均检验的确定性版本**：同一初始噪声下 8 步 vs 40 步端点位移 mean=0.162（系统性、非采样噪声——扩散采样器给定 s₀ 后是确定性映射，故用配对位移+bootstrap CI 替代 RealtimeWAM 的 m-平均判据）；
- **教师分数可靠性**（DMD 臂公平性前提）：教师速度换算分数（score = −((1−σ)v + z)/σ，已数值验证）对照解析真分数，σ∈[0.2,0.8] 相对误差仅 0.074–0.096（全 σ 域 1.5–2.2 是低 σ 分数量级爆炸所致，不影响 DMD 的 σ′∈[0.02,0.98] 抽样区）；
- **ED 估计量无偏**（标定臂）：三案例（同分布 / 均值偏移 / 方差失配）200 次重复，ED̂ 与 1e6-MC 总体 ED 的偏差 ≤0.005，均小于 1 个估计 std——U 统计量无偏性成立，且这是 c_dino 标定逻辑的前提。

### 5.3 主结果（4000 步 × 3 种子，均值±样本标准差）

| 臂 | final W1↓ | gap recovery↑ | 类内 std_ratio（目标 1） | 类中心误差 | 训练用时 |
|---|---|---|---|---|---|
| **DaRo 走廊** | **0.0284±0.0004** | **+104±10%** | 0.919±0.004 | 0.0224±0.0008 | 35s |
| raw-latent 走廊 | 0.0284±0.0003 | +104±10% | 0.923±0.001 | 0.0229±0.0007 | 30s |
| terminal-only | 0.0275±0.0002 | +106±9% | 0.940±0.002 | 0.0243±0.0003 | 18s |
| DMD（教师分数） | 0.0413±0.0029 | +75±3% | 0.979±0.018 | 0.0579±0.0062 | 21s |
| DMD（oracle 真分数） | 0.0388±0.0013 | +80±5% | 0.975±0.011 | 0.0545±0.0038 | 20s |
| SFT | 0.0739±0.0002 | +1±6% | 0.584±0.001 | 0.0138±0.0009 | 9s |
| 打乱目标（对照） | 0.3237±0.0174 | −566±43% | 3.988±0.121 | 1.5560±0.0401 | 32s |
| （参照：40 步教师） | 0.0301±0.0038 | 100% | 0.954 | — | — |
| （参照：8 步 init） | 0.0742±0.0025 | 0% | 0.587 | — | — |

（gap recovery = (init−arm)/(init−教师) × 100%，论文 Table 3 "Gap" 的 analog；W1 = sliced-W1，噪声地板 0.0264。）

**核心判断（按预设的判读规则）**：

1. **数据派生走廊 > 教师分数蒸馏，3/3 种子一致**。配对终值差（臂−daro）：dmd +0.0173/+0.0101/+0.0115，dmd_oracle +0.0126/+0.0102/+0.0086——逐种子算占总缺口的 41%/23%/25%（均值 29%），远超种子内波动（±0.0004）。**换 oracle 真分数也救不了 DMD**（+80% vs +104%），说明差距不是教师分数误差，而是 DMD 型信号（重加噪输出上的分数差、每次只打一个 σ′）的收敛极限：DMD 臂把色散修到 0.975–0.979（比走廊臂的 0.92 更接近 1）却留下 2.4 倍的类中心残差（0.055 vs 0.022）——**色散修复了、类中心放不准**。
2. **SFT 完全无效（gap recovery +1±6%）**，且机制分解干净：SFT 的类中心误差全场最小（0.0138——它就是继续训 base，模态位置本来就该对）但色散纹丝不动（0.584）——**"模态位置对、采样展开度错"**，数据回归根本触碰不到采样状态缺陷。这是论文摘要第二句（"Direct fine-tuning … leaving the model's sampling states unsupervised"）与 ImageNet +SFT 失败（95.03→100.46）的最小可复现证明。
3. **打乱目标对照爆炸**（W1 0.32、std_ratio→4.0、类中心误差 1.56）：把走廊目标换成随机换类数据后，每个类被逐层拉向随机模态，类内方差爆炸而全局覆盖仍是 8/8——**走廊信号确实在读"哪条数据属于哪个 prompt"，不是任何分布性压力都行**。
4. **尺度边界发现（走廊 vs 终端）**：terminal-only 与走廊臂统计上打平（配对差 −0.0009，terminal 3/3 略优但仅 ~0.001）。per-level 解剖给出原因：8 步 init 的中间层边缘本来就贴着走廊（init 逐层 W1 与训练后几乎重合，唯一大改善在 σ=0 末层：0.122→0.072）——**玩具里全部少步赤字集中在末层，走廊不提供额外信息**。这与论文 Fig.7"高噪层本就接近、DaRo 改善最见于低噪层"一致；论文中走廊显著优于终端消融（Gap 62.7% vs 32.8%）的部分，玩具不具备其前提——高维图像的层级化误差（构图→细节）与深网络 8 步全反传的病态优化。**这精化而非推翻论文主张：走廊的价值是"信息在哪层缺"与"梯度路径是否良态"的函数，不是无条件优势。**
5. **raw-latent = observer（玩具尺度）**：两者终值差 +0.0001（3 种子 ±0.0002）——论文 Tab.5"裸 latent 分不清塌缩"在 2D 玩具未复现（2D 原生空间本身判别力足够；塌缩/收缩构造点均被正确排远）。阴性结果，如实报告：Observer 的必要性是高维现象。
6. **c_dino 标定在 Adam 下不承重**：3 种子的 c_dino 为 1.6e-2 / 1e-8（触绝对地板）/ 1.2e-2，极差约 6 个数量级，最终 W1 却一致——AdamW 的逐坐标归一吸收了全局损失尺度。对复现者的含义：不必迷信该归一常数（但 batch 统计量本身要够大，见 5.1 的袋大小说明）。

**对监督信号清晰度光谱的裁决**：本实验在"教师可得且近乎完美"的玩具里，**数据派生×分布保持（DaRo 走廊）仍胜过教师分数代理（DMD）与解析真分数 KL 梯度**——光谱上"信号离真值派生越远、学习组件越平庸"的排序在分布保持一侧得到加强：点估计回归（SFT）< 分布匹配（DMD）< 数据分布匹配（DaRo）；且当误差结构退化成单一全局赤字时，逐层走廊与终端匹配等价（走廊的价值是条件性的）。

## 6. Q3 blocker（真权重路径）

**卡点**：Qwen-Image-DaRo 发布权重 20B（bf16 ≈ 40GB）、HY-3.0-Distil-DaRo 80B，本机无 GPU、Colab T4 仅 15GB 显存，装不下任一真权重；配套 40GB 级下载与 8 步全模型推理也超单卡/时长预算。SiT-XL/2(675M)+ImageNet 复现超出精简流预算。**解锁条件**：A100/H100 级单卡（或多卡分片）+ DaRo-MD/HY 权重下载配额。本线程不做真权重对比，不影响玩具裁决的内部效度。

## 7. 开放问题（下一步最值得做的判别实验）

1. **走廊必要性的边界刻画**：在玩具中人为制造"中间层离廊"的 init（例如用更大 Euler 步长/更粗调度破坏中噪层边缘），检验走廊是否随即显著优于终端匹配——若成立，即把"走廊价值 = 中间层误差结构"从假说变成受控结论。
2. **DMD 类中心残差的来源**：DMD（含 oracle 分数）收敛后类中心误差停在 0.055——是分数差梯度在有限样本下的系统偏差，还是 KL 几何本身在多模态上的模式拉扯？可用增大 N、多 σ′ 平均或 DMD2 的 GAN 项拆解。
3. **Observer 消融的高维版**：在 ≥32 维玩具（或小图像 VAE latent）上重做 daro vs rawlatent，检验 Tab.5 的"裸 latent 判别失效"是否随维度出现。

## 8. 复跑方式

```bash
# 环境（已被 workspace .gitignore 忽略）
uv venv code/venv-daro-toy --python 3.13
uv pip install --python code/venv-daro-toy/bin/python torch \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
uv pip install --python code/venv-daro-toy/bin/python numpy matplotlib

# 全量（约 11 分钟，16 线程 CPU）：先验检查 -> ED 标定 -> 7 臂 x 3 种子
cd runs/2026-12-09-reembody-daro/daro-2612.05783/code
uv run --with torch --with numpy --with matplotlib python toy_referee.py
# 分阶段：--stage premise|calib|arms；快速冒烟：--smoke；筛臂/种子：--arms daro dmd --seeds 0

# 分析与图
uv run --with numpy python analyze_results.py
uv run --with numpy --with matplotlib python make_figures.py   # 图入 ../../assets/daro-*.png
```

- 硬件：AMD Ryzen 9 PRO 8945HS（16 线程）纯 CPU；torch 2.15.0+cu132（仅 CPU 用途）、numpy 2.5.5、matplotlib 3.11.2、Python 3.13.15。
- 关键配置：`results/config.json`；逐臂完整曲线/标定：`results/arms_raw.json`；汇总：`results/final_summary.json`；先验检查：`results/premise.json`；ED 校验与塌缩判别：`results/calibration.json`；末态散点（.npy）：`results/scatter_*.npy`。
- 确定性：全部噪声流由 CRC32 派生种子（base=seed 派生；数据流跨臂配对；评估噪声固定 9999）；同机重跑应逐位复现。
- 中途修正记录：第一版（lr 1e-3、N=M=16、无 EMA）走廊臂/终端臂不收敛（损失无趋势震荡）——修正为 lr 3e-4、分布臂 N=M=64（补偿 L=1 的小袋）、4000 步、EMA 0.9995（论文 ImageNet 配方）后全部稳定收敛。此修正只涉优化稳定性，不改方法语义。

## 9. 证据来源标注

- 论文机制/数字/引句：`papers/architectures/daro-2612.05783.md`（MinerU 全文解析，24 页含附录；引句均标注章节/图注）。
- 代码审计：`code/daro-probe/train/train_daro_hy/{train_daro_hy,observers,hy_rollout,hy_model,arguments}.py`（逐行；三处出入见 §4）。
- DMD 机制：arXiv 2311.18828 摘要页（2026-12-09 抓取）+ 论文 §2/§5.1 转述；DiffusionNFT：arXiv 2509.16117 摘要页与 NVIDIA 项目页（2026-12-09 抓取）。
- 玩具实验：本目录 `toy_referee.py`（实现）、`results/*.json`（原始数字）、`analyze_results.py`（汇总）、`../../assets/daro-*.png`（图）。所有结论数字可直接对回 JSON。
