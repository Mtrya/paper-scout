# Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability (`2611.34051`) — 线程证据

> 本线程处于 `lite` 流尺度：以原论文与承重前作精读、外部源码一手审计、横向邻里三角验证、第一性原理推导与反例构造为主轴，辅以 RTX 3060 上的多时间尺度联想召回探针、$S_3$ 状态追踪探针与数值/Lyapunov 相图审计。正文严格区分**论文自报结果**、**外部源码实测/核对**与**本轮独立实测/推导**。

## 1. 问题本质与论文核心改动

**问题本质**：Gated DeltaNet-2（GDN-2, `2605.22791`）用通道级擦除门 $\mathbf{b}_t \in (0,1)^{d_k}$ 取代标量 $\beta_t$，导致读出/擦除方向 $\mathbf{b}_t \odot \mathbf{k}_t$ 与写入方向 $\mathbf{k}_t$ 脱耦。由此产生的非正规（non-normal）擦除算子 $\mathbf{A}_t = \mathbf{I} - \mathbf{k}_t(\mathbf{b}_t \odot \mathbf{k}_t)^\top$ 只要存在跨通道门控差异（$\mathbf{b}_t \odot \mathbf{k}_t \neq \mu \mathbf{k}_t$）就必然获得大于 $1$ 的最大奇异值（Theorem 3.1）。一旦连续 token 将放大后的输出奇异方向接力送回下一步的放大输入方向，即便停止一切新写入，循环状态范数仍可在长上下文中呈指数级爆破（Corollary 3.2）：论文在 4K 训练中往往被 FP32 范围掩盖（如某次全程完成的 Pure Linear Run 最大状态分量达 $3.157 \times 10^{36}$），却在 64K 预训练时于约 52.7K token 处击穿 FP32 上限并引发 3/8 预训练与 4/8 后训练任务 NaN 崩塌（Table 1, Fig. 2）。

**最小关键改动**：Stable GDN-2 通过两刀重构递推算子（Eqs. 11–14）：
1. **对称擦除（Symmetric Erasure）**：把 $\mathbf{b}_t$ 拆半平方根吸收进键向量 $\mathbf{u}_t = \sqrt{\mathbf{b}_t} \odot \mathbf{k}_t$，令 $\mathbf{A}_t^{\text{sym}} = \mathbf{I} - \mathbf{u}_t \mathbf{u}_t^\top$，在保留对角衰减分量 $(\mathbf{A}_t^{\text{sym}})_{ii} = 1 - b_{t,i} k_{t,i}^2$ 的同时强制 $0 \preceq \mathbf{A}_t^{\text{sym}} \preceq \mathbf{I}$（Prop. 4.1）。
2. **衰减调节残差写入（Decay-Regulated Residual Write）**：由于对称化后当 $b_{t,i} \to 0$ 时 $\mathbf{u}_t \to 0$ 会把“少擦除”和“写不进”死绑在一起，论文补回残差写入路径 $\mathbf{r}_t = \sqrt{1 - \mathbf{d}_t^2} \odot (\mathbf{k}_t - \mathbf{u}_t)$，使完整更新成为 $\mathbf{S}_t = \mathbf{A}_t^{\text{sym}} \mathbf{D}_t \mathbf{S}_{t-1} + (\mathbf{u}_t + \mathbf{r}_t)\mathbf{z}_t^\top$，进而证明在 $\mathbf{S}_0=\mathbf{0}, \|\mathbf{v}_t\|_2 \le V$ 下总状态能量受 $O(\sqrt{T})$ 控制：$\|\mathbf{S}_T\|_F \le \sqrt{3T/2}\,V$（Prop. 4.2, Eq. 17）。

### 值得保留的原论文核心引语与架构原图

> "The asymmetric coupling between the erase gate and the key in GDN-2 can yield a non-normal erase operator with expanding directions, breaking the non-expansiveness of symmetric erasure in GDN and KDA. When amplified output directions align with expanding input directions at subsequent tokens, the gains can accumulate, allowing sustained growth in recurrent state energy without further writes and creating a risk of numerical overflow in finite precision arithmetic." (Section 3.1, p. 4)

> "As $b_{t,i}$ approaches zero, both erasure and the base write in channel $i$ vanish. This tightly couples erasing stored content with injecting new information, restricting the ability to write while suppressing erasure." (Section 4.1, p. 5–6)

> "Extreme recurrent state magnitudes also occur during runs that eventually complete training. Table 4 in Appendix B.3 shows that the Pure Linear model with Seed 2 completes pretraining even though the largest recorded absolute recurrent state entry during training reaches $3.157 \times 10^{36}$." (Section 3.2, p. 5)

已升格至共享资产目录 [assets/](../assets/) 的论文原图与说明：
- [gdn2-fig1-geometry.png](../assets/gdn2-fig1-geometry.png)（对应原论文 Fig. 1）：对比 GDN-2 非正规擦除算子存在放大方向（$\mathbf{A}_t$ 将单位球拉出半径 $1$）与 Stable GDN-2 对称压缩加上 $\mathbf{r}_t$ 写入路径后的几何形态；看图要点在于区分“状态转移方向对齐”和“写入向量与擦除向量分离”。
- [gdn2-fig3-arch.png](../assets/gdn2-fig3-arch.png)（对应原论文 Fig. 3）：展示 Stable GDN-2 的整体网络块与状态更新管线，清晰拆出 $\mathbf{u}_t = \sqrt{\mathbf{b}_t} \odot \mathbf{k}_t$ 与 $\mathbf{r}_t = \sqrt{1 - \mathbf{d}_t^2} \odot (\mathbf{k}_t - \mathbf{u}_t)$ 两条写通路；注意所有可学习线性投影与门控参数量与 GDN-2 完全一致，额外复杂度来自 $\sqrt{1-\mathbf{d}_t^2}$、$\mathbf{r}_t$ 构造及分块训练的双路径三角求解。

### 论文自报关键实验基准（作为对照参考，非本轮实测）

1.5B（64K ProLong 预训练）下，**论文自报**（Table 2 & Table 3 & Section 4.4）：
- **常识推理均分 & 语言建模**：Recurrent 设置下 Stable GDN-2 达 `50.39%`（持平 GDN-2 `50.39%`，高于 D-Clip `49.10%`、$\beta$-Guard `48.89%`、KDA `49.02%`），WikiText-2 8K–64K PPL 为 `7.801 / 7.788 / 7.776 / 7.759`（优于 GDN-2 `7.849 / 7.838 / 7.825 / 7.804`，低于 KDA `7.697..7.677`）；Hybrid 设置均分 `50.53%`（GDN-2 `49.91%`）。
- **RULER 长上下文检索（32K / 64K / 128K）**：Recurrent 平均分 Stable GDN-2 为 `17.35 / 16.34 / 11.62`，明显高于 GDN-2（`15.85 / 12.95 / 4.82`）与 D-Clip（`17.34 / 11.94 / 7.02`），略胜 $\beta$-Guard（`16.29 / 15.27 / 10.82`）和 KDA（`16.51 / 14.55 / 9.96`）；Hybrid 下 Stable GDN-2 在 32K/64K/128K 均分为 `31.72 / 18.69 / 8.78`，其中 Variable Tracking（VT）在 32K/64K 达 `31.88 / 17.80`。
- **论文消融（Fig. 4）**：移除 $\mathbf{r}_t$（`w/o RW`）令短任务均分自 `50.39%` 降至 `49.43%`、RULER 均分自 `25.43` 降至 `22.22`；移除衰减调节因子 $\sqrt{1-\mathbf{d}_t^2}$（`w/o DR`）令 RULER 骤降至 `13.53`、短任务降至 `49.18%`。

---

## 2. 直接承重前作、外部一手源码核验与横向邻里坐标

### 直接承重前作与竞争稳定化方案的精确公式对比

本轮对公开代码与一手博客进行了直接核验，核实了全部公式与代码实现边界：

| 方案 | 一手来源核验 | 状态转移算子 $\mathbf{M}_t$ | 写入键 $\mathbf{p}_t$ | 谱范数 / 稳定代偿机制 |
|---|---|---|---|---|
| **KDA** (`2510.26692`) | 论文 Eq. (1) | $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{D}_t$ | $\beta_t \mathbf{k}_t$ | 标量 $\beta_t \in [0,1]$ 天然对称，牺牲通道级选择性擦除 |
| **GDN-2** (`2605.22791`) | 论文 Eq. (10) & `NVlabs/GatedDeltaNet-2` | $(\mathbf{I} - \mathbf{k}_t (\mathbf{b}_t \odot \mathbf{k}_t)^\top)\mathbf{D}_t$ | $\mathbf{k}_t$ | 原式无保护：$\|\mathbf{A}_t\|_2 \le 2/\sqrt{3}\approx 1.1547$（$b\in[0,1]$） |
| **$\beta$-Guard** (`NVlabs/GatedDeltaNet-2`) | `lit_gpt/gdn2_ops/chunk_gdn2.py` commit `78b4db1` / `de8476d` | 同 GDN-2，但把 $\mathbf{b}_t$ 投影向均值 $\mu_t$ 收缩 $\eta$ | $\mathbf{k}_t$ | 由 head 内最大（最慢）衰减 $g_{\max}$ 定 $c^2 = e^{-2 g_{\max}}$，把全部门控对比度压缩 $\eta$ 倍，整头同死 |
| **D-Clip** (苏剑林 `#11945`) | 科学空间 `#11945` 一手公式 | $\mathbf{A}_t \min(\mathbf{D}_t, \mathbf{I}/\rho_t)$，$\rho_t=\|\mathbf{A}_t\|_2$ | $\mathbf{k}_t$ | 保留非对称擦除，但直接削低所有大于 $1/\rho_t$ 的慢衰减通道 |
| **MemT-1.0 (`SGDN-2`)** (`MemTensor/MemT-1.0`) | commit `4b08b5d` 源码 + `tech_report.pdf` App. C | $(\mathbf{I} - \mathbf{u}_t \mathbf{u}_t^\top)\mathbf{D}_t$，$\mathbf{u}_t = \sqrt{\mathbf{b}_t}\odot\mathbf{k}_t$ | $\mathbf{u}_t$（**无 $\mathbf{r}_t$**） | 实质是 `Stable GDN-2 w/o RW` / `FG^2-GDN+` 对称结构 |
| **Stable GDN-2** (`2611.34051`) | 论文 Eqs. (11)–(14), (19)–(24) | $(\mathbf{I} - \mathbf{u}_t \mathbf{u}_t^\top)\mathbf{D}_t$ | $\mathbf{u}_t + \sqrt{1-\mathbf{d}_t^2}(\mathbf{k}_t-\mathbf{u}_t)$ | $\|\mathbf{A}_t^{\text{sym}}\|_2 \le 1$ 严格保真，并用 $\mathbf{r}_t$ 补写 |

**三项外部源码关键发现（一手审计实锤）**：
1. **`MemTensor/MemT-1.0` 与 Stable GDN-2 存在实质性算子断层**：审计 `code/MemT-1.0`（commit `4b08b5d`）下 `inference/memt_sglang/models/{qwen,deepseek,nemotron}` 及 `tech_report.pdf`（66 页，Appendix C Eq. 22）证实，`MemT-1.0` 把自己标注为 `"SGDN-2"`，且利用 `torch.exp(0.5 * F.logsigmoid(write_gates[0].float()))` 与 `_symmetric_inputs` 把 `key_scaled = erase_sqrt * key_normalized`、`erase = ones` 直接喂进标准 GDN-2 SGLang 推理核。**`MemT-1.0` 完全没有实现 $\mathbf{r}_t = \sqrt{1 - \mathbf{d}_t^2}(\mathbf{k}_t - \mathbf{u}_t)$ 残差写路径，也没有公开训练期的分块反传 Triton kernel**。这意味着工程社区截至本轮尚无 Stable GDN-2（含 $\mathbf{r}_t$）的公开训练实现。
2. **`NVlabs/GatedDeltaNet-2` commit `de8476d` 核实**：`de8476d` 相对 `78b4db1` 仅删除了 `lit_gpt/gdn2_ops/chunk_gdn2.py` 中 `_gdn2_beta_guard_fwd_kernel` 上方的 20 行注释说明；真正定义 `beta_guard=True` 默认开启的是 `78b4db1` 的内联实现：`GUARD_MARGIN = 1.0 / 32`、$c^2 = \exp(-2 g_{\max})$、$r_{\text{crit}}^2 = \max((c^2 - 1)(1 - (1-a)^2/c^2), 0)$、$\eta = \text{clamp}(\sqrt{(1 - 1/32)\, r_{\text{crit}}^2 / r^2}, 0, 1)$，并通过不在计算图内注册反向图实现对 $\mathbf{b}_t$ 的 straight-through 梯度回传。
3. **科学空间 `#11945` D-Clip 精确公式核实**：对任意 $\mathbf{A} = \mathbf{I} - \eta \mathbf{k}\mathbf{j}^\top$（单位向量 $\mathbf{k}, \mathbf{j}$），苏剑林通过正交基 $2\times 2$ 块求得解析谱范数 $\rho = \frac{\eta + \sqrt{\eta^2 - 4\eta \mathbf{k}^\top \mathbf{j} + 4}}{2}$，证明只要 $\eta > 0$ 且 $\mathbf{k} \neq \mathbf{j}$ 则必有 $\rho > 1$，并建议采用 token-wise 衰减裁剪 $\mathbf{D} \leftarrow \min(\mathbf{D}, 1/\rho)$。这也解释了为什么原论文及 GDN-2 Appendix G.1 的先验对“非对称性破坏”各有取舍，而本轮实测进一步量化了各自对慢通道的代价。

### 横向邻里坐标

- **与 `Muir (2611.08376)` 的横向三角验证**：本工作区刚调查的 `Muir` 从**读出侧**切入同一对矛盾：其 Prop 3.4 给出逐行稳态能量律 $m_j^* \propto c_j \sigma_v^2 / (1 - \lambda_j + 2\lambda_j \bar{b}_j c_j)$，指出“写作更轻（降低 $\bar{b}_j$）可以拉长慢通道记忆时程，只需把干扰抑制度交给读出匹配滤波来补”。Stable GDN-2 则在**写入—转移侧**回答了对称的另一半问题：在 GDN-2 把 $\bar{b}_j$ 按通道拉低的同时，若擦除算子不对称则状态在跨 token 传播中会产生非正规放大；改成 $\mathbf{A}_t^{\text{sym}}$ 后，写入与擦除在 $b_{t,j} \to 0$ 时再次被耦合锁死——因此两者一个改“读出信噪比分配”，一个改“状态传播能量守恒 + 残差补写”，天然正交且在理论上可叠加。此外 `Muir` Appendix I.3 测得把 $\mathbf{b}_t$ 强行各向同性化（$\mathbf{b}_t \leftarrow \mu_t \mathbf{1}$）会使 GDN-2 损失恶化 `+0.084` nats，再次说明通道级擦除对比度不可轻言放弃。
- **与 `cmHC (2611.27193)` 的深层数学同构**：`cmHC` 研究残差流跨**网络层数 $l$** 传播时无约束超连接矩阵 $\mathbf{H}_l^{\text{res}}$ 引发信号与梯度爆炸问题——`mHC-lite` 虽将其投影回双随机 Birkhoff 多面体，却在实践中诱发“近恒等欠混合（under-mixing）”或高收缩“过混合（over-mixing）”，于是 `cmHC` 引入到恒等阵的几何收缩（Theorem 3.1 将 Dobrushin 系数累乘控制在 $\prod \lambda'_l$）。时间轴上的 GDN-2 $\mathbf{M}_t = \mathbf{A}_t \mathbf{D}_t$ 正是超连接混合在**序列长度维 $t$** 的对偶：非正规 $\mathbf{A}_t$ 是“跨通道无约束混合引发步间爆炸”；`β-Guard` 把 $\mathbf{b}_t$ 往均值收缩相当于硬逼向弱耦合而陷入“欠擦除”；Stable GDN-2 把 $\mathbf{A}_t$ 对称正交化并辅以 $\mathbf{r}_t$ 则是时间轴上保持“通道可独立演化的几何受控算子”。
- **具身 VLA 工业场景映射（`memories/2026-08-24-memory.md`）**：工作区记忆显示，工业级具身模型 $\tau_0$-VLA 的 2B 骨干（`Qwen3.5-2B`）24 层中有 18 层采用 `GatedDeltaNet` 做长程时序压缩、每 4 层配 1 层全注意力。机器人在连续长视界滚动执行中面对的是高度自相关的视觉—动作流，恰好最容易触发非正规转移矩阵的跨步方向对齐与有效秩塌缩——把此类混合骨干升级到稳定的多时间尺度擦除机制时，必须在“对称安全”、“快慢通道写出能力”与“$b_t \in [0,2]$ 几何追踪能力”之间明确取舍。

---

## 3. 三个高信息量问题的独立推导与实测

### 问题 1：对称擦除 + $\mathbf{r}_t$ 究竟解决“慢通道写饿死”还是只救了“快通道”？

#### 机理推导与数值验证（`code/verify_b02_derivations.py`）
设单位范数键 $\mathbf{k}_t \in \mathbb{S}^{d_k-1}$ 满足 $c_j = \mathbb{E}[k_{t,j}^2]$、价值流 $\mathbf{z}_t$ 独立零均值且 $\mathbb{E}[z_{t,r}^2] = \sigma_z^2$。在 Stable GDN-2（Eq. 14）中，第 $j$ 行同时受擦除参数 $b_{t,j}$ 与有效写入权重
$$p_{t,j} = \sqrt{b_{t,j}} + \sqrt{1 - d_{t,j}^2}\bigl(1 - \sqrt{b_{t,j}}\bigr)$$
支配。由于 $\mathbf{A}_t^{\text{sym}} \mathbf{D}_t$ 在二阶闭合下将第 $j$ 行能量向其他通道交叉耦合，精确的稳态行能量线性方程为（各向同性键四阶矩 $m_4^{\text{diag}} = \frac{3}{d_k(d_k+2)}, m_4^{\text{off}} = \frac{1}{d_k(d_k+2)}$）：
$$E_j = d_j^2 (1 - 2 b_j c_j) E_j + \sum_{l=1}^{d_k} b_j b_l \mathbb{E}[k_j^2 k_l^2]\, d_l^2 E_l + d_v \mathbb{E}[p_j^2]\, c_j \sigma_z^2$$
从中可立即读出两重物理限制（见自绘相图 [gdn2-mechanism-write-phase.png](../assets/gdn2-mechanism-write-phase.png)）：
1. **稳态幅度看似 $O(1)$，但单步写入幅度在慢通道仍塌缩**：在极慢通道 $d_j = 1 - \epsilon_j/2 \to 1$ 且 $b_j \to 0$ 时，分母 $1 - d_j^2 \approx \epsilon_j$ 恰好与分子里 $\mathbf{r}_t$ 的系数平方 $(1 - d_j^2) \approx \epsilon_j$ 抵消，令稳态能量保持 $O(1)$；**但单步注入振幅 $p_j = \sqrt{1 - d_j^2} \approx \sqrt{\epsilon_j}$ 依然趋零**（例如 $d=0.999$ 时单步仅能写入全幅的 $4.47\%$），必须通过缓慢积累多步或临时抬高写入瞬间的 $b_{t,j}$ 来完成一次性关键记忆绑定。因此 $\mathbf{r}_t$ 的主要增量红利实际上落在**快/中速通道**（$d_j \le 0.95$），而在慢通道上仍存在“不抬 $b_j$ 写入慢，抬 $b_j$ 擦前账”的残余矛盾。
2. **D-Clip 与 $\beta$-Guard 对慢通道的结构性伤害**：`verify_b02_derivations.py` 在 float64、20,000 步 Monte Carlo 上验证上述精确线性转移算子与实测行能量的最大相对误差仅 `2.2%–8.0%`；同时证实当 $b=0.05$ 时：
   - `Stable` 快/慢行能量保持均衡（`fast=0.0685`, `slow=0.4678`）；
   - `w/o RW`（`MemT-1.0` 结构）快通道行能量暴跌 $14\times$（`fast=0.0049`, `slow=0.3321`）；
   - `w/o DR` 慢通道能量暴涨 $12.9\times$（`fast=0.0982`, `slow=6.0476`），印证 $\sqrt{1-d_t^2}$ 对阻止慢通道低擦除区无界累加的必要性。

#### 多时间尺度联想召回实验（`code/probe1_timescale_recall.py`, RTX 3060）
为消除固定小词表正交分配多头的作弊空间，本轮构造了**共享 128-key 池（远大于 $2\times 16=32$ 键维）、去干扰 oracle 标签（普通快写入与干扰写入共用同一 `TAG_WRITE`）**的多时间尺度流式联想召回基准：每条序列前 16 token 写入 6 个带 `TAG_PERSISTENT` 的慢记忆，中间以步长 16 分块高频覆写快键并混合干扰写与短程查询，末尾 32 token 考核全量长程记忆并验证从训练长度 $T=192$ 向 $T=384, 512$ 的零样本外推（7 变体 $\times$ 3 seeds $\times$ 900 steps，等权平衡短程与长程交叉熵损失，结果见 [gdn2-timescale-recall-probe.png](../assets/gdn2-timescale-recall-probe.png)）：

| 变体 | Short @192 | Long @192 | Short @512 | Long @512 | 慢通道 Row $E$ | 快通道 Row $E$ | 均值 $\|S_t\|_F$ | 关键机制诊断 |
|---|---|---|---|---|---|---|---|---|
| **GDN-2** | 0.829 | 0.423 | 0.731 | 0.382 | 153.45 | 55.58 | 40.35 | 最高状态膨胀，`512` 短程退化 `-9.8` 点 |
| **KDA** (标量 $\beta$) | 0.503 | 0.709 | 0.495 | 0.648 | 23.24 | 7.00 | 16.73 | 保长程就必失快通道擦除，短程落后 ~34 点 |
| **D-Clip** | **0.921** | 0.124 | 0.835 | 0.086 | 119.06 | 60.84 | 36.86 | 慢通道 **`59.1%`** 步被裁剪，2/3 种子长程跌至随机水平（`~6%`） |
| **$\beta$-Guard** | 0.788 | 0.421 | 0.787 | 0.390 | 119.13 | 43.46 | 34.43 | `98%+` 步触发（3 种子均值 $\bar{\eta}=0.074$），整头对比度锁死限制长程 |
| **Stable GDN-2** | 0.847 | 0.611 | **0.835** | 0.593 | 80.97 | 67.54 | 28.15 | **短/长程均衡最优梯队**，`512` 外推几乎零退化，范数低 30% |
| **Stable w/o RW (`MemT`)** | 0.789 | 0.619 | 0.804 | 0.609 | 44.91 | **19.96** | 20.69 | 快通道行能量暴跌 **`3.4×`**，短程降 `-5.8` 点；与“写流无区分标签时靠 $b_{\text{slow}}$ 勉强写慢通道、却丢快通道余量”的推论完全吻合 |
| **Stable w/o DR** | 0.830 | **0.757** | 0.854 | **0.720** | 80.06 | **101.46** | 35.89 | 取消 $\sqrt{1-d^2}$ 释放了慢通道小 $b$ 写入，在此洁净检索任务上获最高长程分，但快通道行能量飙升至 `101.46`（$5.1\times$ 于 `w/o RW`）且状态范数大幅反弹，正对应真实噪声 LM/RULER 中因无序写入累加导致的退化（论文 Table 4 报告 RULER 掉到 `13.53`） |

> 补充对照观察：在早先另设独立干扰标签（允许门控识别背景写入并把其 $w_t$ 压至 `0.03–0.14`）的 1-seed 对照探索中，`Stable` 长程召回达 `0.940` 而 `MemT (w/o RW)` 仅 `0.722`（`-21.8` 点）。两次实验合起来精确画清了 $\mathbf{r}_t$ 的边界：**当门控能识别高价值稀疏写入并保持低擦除时，$\mathbf{r}_t$ 对长程绑定也有明显贡献；而当所有中间 token 均以中等 $w_t$ 密集写入时，慢通道稳态写入最终仍由瞬时 $b_t$ 承担，$\mathbf{r}_t$ 的主要红利集中在恢复快/中速通道的写入带宽**。

---

### 问题 2：开放 $b_t \in [0, 2]$（Householder 反射）会撞破 Stable GDN-2 的稳定性与表达力边界吗？

#### 解析边界与反例构造（`code/verify_b02_derivations.py`）
将擦除门上限从 $1$ 放宽至 $2$（为支持奇偶反转/非交换群状态追踪所需，GDN-2 Appendix I Table S.4）后：
1. **GDN-2 与 Stable GDN-2 的单步谱范数上界分叉**：
   对 GDN-2，$\mu = \sum b_j k_j^2, \nu = \sum b_j^2 k_j^2$。当 $b_j \in [0,1]$ 时 $\nu \le \mu$，由 $\rho = \frac{1}{2}(\sqrt{\nu} + \sqrt{4 - 4\mu + \nu}) \le \frac{1}{2}(\sqrt{\mu} + \sqrt{4 - 3\mu})$ 在 $\mu = 1/3$ 处取到精确全局上界 **$2/\sqrt{3} \approx 1.154701$**；当 $b_j \in [0, 2]$ 时只剩 $\nu \le 2\mu$，上界由 Cauchy-Schwarz 扩至 $\frac{1}{2}(\sqrt{2\mu} + \sqrt{4-2\mu}) \le \mathbf{\sqrt{2} \approx 1.414214}$（在 $b=(2,0), k=(1/\sqrt{2}, 1/\sqrt{2})$ 处取等）。相反，在 Stable GDN-2 中 $\|\mathbf{u}_t\|_2^2 = \sum b_{t,j} k_{t,j}^2 \in [0, 2]$，于是 $\mathbf{A}_t^{\text{sym}} = \mathbf{I} - \mathbf{u}_t \mathbf{u}_t^\top$ 的全部特征值落在 $[-1, +1]$，**Prop. 4.1（$\|\mathbf{A}_t^{\text{sym}}\|_2 \le 1$）在整个 $[0, 2]^{d_k}$ 上依然精确成立**。
2. **Prop. 4.2 的 $O(\sqrt{T})$ 能量界在 $b_t = 2$ 精确失效**：
   关键机制在于 $\mathbf{I} - (\mathbf{A}_t^{\text{sym}})^2 = (2 - \|\mathbf{u}_t\|_2^2)\mathbf{u}_t \mathbf{u}_t^\top$。当 $b_t \to 2$ 时反射不再耗散能量；取极限反例 $k_t = e_0, b_t = 2, d_t = 1, \mathbf{z}_t = (-1)^t V e_0$，则 $\mathbf{u}_t = \sqrt{2} e_0, \mathbf{r}_t = 0$，每步对状态执行精准变号 $-\mathbf{S}_{t-1} + (-1)^t \sqrt{2} V e_0 e_0^\top$，诱导精确线性爆炸 **$\|\mathbf{S}_T\|_F = \sqrt{2}\, T V = \Theta(T)$**（float64 在 $T=500$ 实测 `707.106781`，误差 `6.16e-11`）。若将门控一致留出裕度 $b_t \le b_{\max} < 2$（或 $d_t < 1$），能量消耗项仍为正，可恢复 $O(\sqrt{T})$ 上界但前因子按 $1/\sqrt{2 - b_{\max}}$ 放大。

#### $S_3$ 置换群组合追踪与长度外推实验（`code/probe2_state_tracking.py`, RTX 3060）
训练 2 层因果模型（`d_model=64, n_heads=4`, 慢衰减初始化 $\tau \in [64, 4096]$）在 $L_{\text{train}}=64$ 上预测随机 $S_3$ 序列（6 阶非交换群）每步累计乘积，并零样本外推至 $L \in \{128, 512, 1024, 2048\}$（6 臂 $\times$ 3 seeds $\times$ 1,400 steps，见 [gdn2-state-tracking-02.png](../assets/gdn2-state-tracking-02.png)）：

| 模型变体 | $b_t$ 上界 | $L=64$ 精度 | $L=128$ | $L=512$ | $L=2048$ | $\max \|S_t\|_F$（3 种子 @2048） | $\max \|\mathbf{A}_t\|_2$ | $b_{p99}$ |
|---|---|---|---|---|---|---|---|---|
| **GDN-2 `[0, 1]`** | 1.0 | 0.270 | 0.215 | 0.179 | 0.170 | `[9.9e3, 3.10e6, 5.59e6]` | 1.149 ($\le 1.155$) | 1.000 |
| **Stable `[0, 1]`** | 1.0 | 0.265 | 0.216 | 0.179 | 0.169 | `[214.5, 200.3, 128.2]` | **1.000** | 1.000 |
| **GDN-2 `[0, 2]`** | 2.0 | **0.828** (s1=`1.000`) | **0.733** (s1=`1.000`) | **0.488** | 0.254 | `[51.8, 7.87e4, 4.18e9]` | **1.392** ($\le 1.414$) | **2.000** |
| **Stable `[0, 2]`** | 2.0 | 0.686 (s2=`0.989`) | 0.606 (s2=`0.958`) | 0.401 | 0.243 | **`[39.7, 142.0, 184.9]`** | **1.000** | **2.000** |
| **Stable w/o RW `[0, 2]`** | 2.0 | 0.677 | 0.516 | 0.317 | 0.236 | `[50.9, 64.2, 124.3]` | **1.000** | **2.000** |
| **Stable w/o DR `[0, 2]`** | 2.0 | 0.557 | 0.441 | 0.248 | 0.188 | `[2357.9, 241.5, 39.8]` | **1.000** | **2.000** |

**三点关键实验结论**：
1. **$[0, 2]$ 反射对 $S_3$ 是刚需，模型会主动顶到 $b_{p99}=2.000$**：全部 $[0, 1]$ 组被锁死在 $27\% \to 17\%$（接近 $1/6=16.7\%$ 随机猜测）；所有 $[0, 2]$ 组无一例外把学习到的 $b_t$ 99 分位数推至精确上限 `2.000`。
2. **GDN-2 `[0, 2]` 以爆炸性失稳换取优化便利**：`gdn2_02` 三个种子里有 2 个轻松拟合 $S_3$（`L=64: 0.951 / 1.000`），但 $\max\|\mathbf{A}_t\|_2$ 逼近理论峰值 $\sqrt{2}$（实测最高 `1.407`），外推至 $L=2048$ 时状态范数在 `s=1,2` 分别飙升至 **`7.87e4`** 与 **`4.18e9`**（在早先 $L_{\text{train}}=128$、更快衰减初始化的 1-seed 试跑中甚至直接溢出为 `inf`）。
3. **对称化把“单步有向剪切”代价暴露为优化双峰与长程衰减，而非不可解**：`stable_02` 将 $\max\|\mathbf{A}_t^{\text{sym}}\|_2$ 严格钉在 `1.000`、$\max\|S_t\|_F$ 压在 `184.9` 以内（比 `gdn2_02` 低 7 个数量级以上），**且 `s=2` 同样学会了精确 $S_3$ 追踪（`L=64: 0.989`, `L=128: 0.958`）**；但其余 2 个种子停在 `0.584 / 0.485`（接近只学懂 $\mathbb{Z}_2$ 奇偶的 50% 平台），`stable_no_dr_02` 补回全幅写入不仅未追上 GDN-2（反而降至 `0.557`），还因 $b \to 2$ 耗散消失导致 $\max\|S_t\|_F$ 反弹至 `2357.9`。这是因为非对称 $\mathbf{I} - \mathbf{k}(\mathbf{b}\odot\mathbf{k})^\top$ 允许构造诸如 $\begin{pmatrix} 0 & 0 \\ -1 & 1 \end{pmatrix}$ 的**单向跨通道复制/剪切门**（$\|\mathbf{A}\|_2=\sqrt{2}$），而对称 $\mathbf{I} - \mathbf{u}\mathbf{u}^\top$ 迫使通道间耦合必须双向对称，提高了用两层递推逼近非交换群转置的优化门槛。

---

### 问题 3：为什么 4K 预训练隐藏得了爆炸而 64K 必炸？$\sqrt{1-\mathbf{d}_t^2}$ 奇点与分块算子工程代价几何？

#### 1. 4K 隐身 / 64K 爆破的 Lyapunov 相图（`code/probe3_lyapunov_phase.py` & `probe_numerics_and_lyapunov.py`）
独立探索首先定位了一个关键机制边界：**单纯 $\max_t \|\mathbf{M}_t\|_2 > 1$ 并不足以导致爆炸**——在 i.i.d. 或 AR(1) 各向同性/后接 SiLU 随机键流下，即便超过 `99%` 步满足 $\|\mathbf{A}_t\|_2 d_{\max} > 1$（实测最高 `1.14`），随机旋转会持续打散增长方向，Lyapunov 指数 $\lambda_{10}$ 全程为负（`@64K` 状态仍在 $10^{0.25}$）。**真正的爆破触发器是“亚空间持续对齐”**：例如在两个最慢通道上仅用后接 SiLU 键（$\text{SiLU}(-1.28)=-0.2785, \text{SiLU}(0.72)=+0.4844$）形成交替反持续键对，其两步循环谱半径就达 **`1.231`**。

通过连续插值亚空间对齐权重 $w \in [0, 0.85]$ 与最慢通道衰减 $d_{\text{slow}} \in [0.95, 0.9997]$，我们在 float64 64K 追踪中得到了清晰的相变面（见 [gdn2-lyapunov-numerics.png](../assets/gdn2-lyapunov-numerics.png) 左、中两图）：
- 当 $d_{\text{slow}} \le 0.97$（传统短程窗口）时，需极高对齐（$w \ge 0.72$）才会跨过 $\lambda_{10}=0$；一旦进入 64K 所需的慢衰减区（$d_{\text{slow}} \ge 0.999$），临界耦合度骤降并在 $\lambda_{10} \in [0.00058, 0.00928]$ 之间撑出一条宽阔的 **“4K 隐身 / 64K 爆破”相带**。
- 在校准点（$w=0.625, d_{\text{slow}}=0.999$）65,536 token 演化中：
  - **GDN-2**：4K 时 $\log_{10}\|S_t\|_F = \mathbf{5.03}$（仍在常规激活范围内，但**`erank` 在 4K 前就已提前塌缩到 `1.00`**），随后以每 token 约 `+0.0011` dec 线性攀升，约 32K token 处击穿 FP32 上限 $3.4\times 10^{38}$，64K 达到 $10^{\mathbf{76.11}}$（这与原论文 Fig. 2b/d 52,736 token 溢出和 `erank -> 1` 轨迹完全同构）；
  - **Stable GDN-2**：64K 终值仅 $\log_{10}\|S_t\|_F = \mathbf{0.05}$，且保留全部 6 方案中**最高有效秩 `erank = 6.63`**；
  - **D-Clip / $\beta$-Guard**：虽同样压稳范数（`0.05 / 0.23`），但 D-Clip 以 `100%` 步数触发把 $d_{\text{slow}}=0.999$（半衰期 693 tok）强行砍成 `0.9614`（半衰期缩至 **17.6 tok**，`erank` 跌至 `2.26`）；$\beta$-Guard 以 `100%` 步数触发把整头门控对比度压至 $\bar{\eta} = \mathbf{0.1829}$（`erank=3.99`）。

#### 2. BF16/FP32 数值奇点与分块并行隐性代价（`code/probe_numerics_and_lyapunov.py` & `probe3_lyapunov_phase.py`）
原论文正文中完全略过了 $\sqrt{1 - d_t^2}$ 与分块逆前缀除法的实现数值细节。我们在 PyTorch RTX 3060 / float64 基准上审计出三项硬性工程边界（见 [gdn2-lyapunov-numerics.png](../assets/gdn2-lyapunov-numerics.png) 右图）：
1. **$\sqrt{1 - d_t^2}$ 的 BF16 截断与梯度 `-inf` 奇点**：直接编写 `torch.sqrt(1 - torch.exp(g).square())` 在 $|g| \le 1.925 \times 10^{-3}$（对应半衰期 $\tau \ge 359$ token，覆盖几乎全部长程慢通道！）时在 **BF16 下前向直接下溢截断为 `0.0`（47/72 样本），反向 $\partial r/\partial g$ 立刻变成 `-inf` 炸毁训练**；即便在 FP32 下，$|g| \le 2.324 \times 10^{-8}$（11/72 样本）也会出现同等 `-inf` 崩溃。若简单改用 `.clamp_min(eps)` 截断则把慢通道反向梯度全部杀死成 `0.0`。**工程必需解法**：在 FP32 精度内改算 `torch.sqrt(-torch.expm1(2.0 * g))`——实测在极慢处 $|g|=10^{-9}$ 仍可精确得出数值与梯度（float64 参考 `(4.472e-5, -22360.68)` vs FP32 `expm1` `(4.472e-5, -22360.68)`、BF16 `(4.458e-5, -22400.0)`）。同时对比 `MemT-1.0` 对 $\sqrt{b_t}$ 使用的 `exp(0.5 * F.logsigmoid(z))`，即使在 $z=-30$ 的极端负 logit 下 BF16 梯度依然完全光滑精确。
2. **分块 WY 前缀除法 $1/\gamma$ 溢出边界**：复现论文 Eqs. (19)–(24)（已通过与逐步递推 `5.55e-16` / `7.77e-16` FP64 资格对齐），当块大小 $C \ge 128$ 且存在中等以上快衰减率（`fast_1.5`，$\tau \approx 0.67$）或 $C=256$、中等衰减（`medium_0.5`）时，分块内逆前缀因子 $1/\gamma_c = \exp(-G_c)$ 均在 FP32 与 BF16 下飙至 `~3.39e38` / `2.72e38` 溢出（单次前向即产生 196,608–327,680 个非有限元素）。因此分块尺寸必须保守限制在 **$C \le 64$（对应安全快速通道 $|g| \lesssim 1.3$），或改用 `Muir` 的 boundary-pivoted 对数差分格式避开 $1/\gamma$ 显式除法**。
3. **RTX 3060 实测分块额外计算与显存开销**：在 $B=2, H=8, d_k=d_v=64, C=64$ 下，未融合的 PyTorch 分块前向（忠实按论文 Eqs. 19–24 分别执行两次 `solve_triangular` 与 $\mathbf{J}, \mathbf{P}_r$ 矩阵乘）相比单求解 GDN-2 耗时长 **`2.63×–2.87×`**（例如 BF16 $T=4096$: `21.54 ms -> 56.91 ms`；$T=16384$: `85.84 ms -> 226.69 ms`），峰值显存增加约 **`13%–20%`**（FP32 $T=16384$: `644 MB -> 773 MB`）。若后续工程实现融合 Triton kernel，可把两次三角求解合并为单次拼接求解以缩减发射开销，但由 $\mathbf{r}_t$ 带来的额外 $\mathbf{E}\bar{\mathbf{R}}^\top, \mathbf{Q}_\gamma \bar{\mathbf{R}}^\top$ 矩阵乘与反向传播激活保留仍是固有增量。

---

## 4. 线程产物与可复现说明

- **共享图资产（[runs/2026-11-30-gdn2-hogwam/assets/](../assets/)）**：
  - 论文原图：`gdn2-fig1-geometry.png`、`gdn2-fig3-arch.png`
  - 自绘机制与实验结果图：`gdn2-mechanism-write-phase.png`、`gdn2-timescale-recall-probe.png`、`gdn2-state-tracking-02.png`、`gdn2-lyapunov-numerics.png`
- **保留代码与数据（[code/](code/)）**：
  - [common.py](code/common.py) & [fast_chunkwise.py](code/fast_chunkwise.py)：全部 7 变体参考单步实现与统一可微分分块加速实现（已通过逐步参考对齐，前向误差 $\le 4.77\times 10^{-7}$、梯度误差 $\le 5.72\times 10^{-6}$）
  - [verify_b02_derivations.py](code/verify_b02_derivations.py) → [derivations_verify.json](code/derivations_verify.json)：Q1 稳态行能量与 Q2 $[0,2]$ 上界及线性增长反例验证
  - [probe1_timescale_recall.py](code/probe1_timescale_recall.py) → [probe1_results.json](code/probe1_results.json)：Probe 1 多时间尺度联想召回与门控遥测（3 seeds $\times$ 7 变体）
  - [probe2_state_tracking.py](code/probe2_state_tracking.py) → [probe2_results.json](code/probe2_results.json)：Probe 2 $S_3$ 状态追踪与 $[0,1]/[0,2]$ 稳定性探针（3 seeds $\times$ 6 臂）
  - [probe_numerics_and_lyapunov.py](code/probe_numerics_and_lyapunov.py) → [probe3_results.json](code/probe3_results.json) & [probe3_lyapunov_phase.py](code/probe3_lyapunov_phase.py) → [probe3_lyapunov_results.json](code/probe3_lyapunov_results.json)：Q3 数值奇点、分块溢出、4K/64K Lyapunov 相图与 RTX 3060 延迟/显存基准
  - [plot_q1_q3_figures.py](code/plot_q1_q3_figures.py) & [plot_probe1_and_probe2.py](code/plot_probe1_and_probe2.py)：四张自绘图表复现脚本

### 本地复现命令（`workspace/` 目录下执行）

```bash
# 1. 验证 Q1/Q2 解析推导与反例（CPU, <5s）
uv run --offline --with torch python3 runs/2026-11-30-gdn2-hogwam/stable-gdn2-2611.34051/code/verify_b02_derivations.py

# 2. 复现 Probe 1 多时间尺度联想召回（RTX 3060, ~6 min）
uv run --offline --with torch python3 runs/2026-11-30-gdn2-hogwam/stable-gdn2-2611.34051/code/probe1_timescale_recall.py --steps 900 --seeds 0 1 2

# 3. 复现 Probe 2 S_3 状态追踪（RTX 3060, ~7 min）
uv run --offline --with torch python3 runs/2026-11-30-gdn2-hogwam/stable-gdn2-2611.34051/code/probe2_state_tracking.py --group-n 3 --steps 1400 --L-train 64 --seeds 0 1 2

# 4. 复现 Probe 3 梯度奇点、分块溢出、Lyapunov 相图与 RTX 3060 基准（~1.5 min）
uv run --offline --with torch python3 runs/2026-11-30-gdn2-hogwam/stable-gdn2-2611.34051/code/probe_numerics_and_lyapunov.py
uv run --offline --with torch python3 runs/2026-11-30-gdn2-hogwam/stable-gdn2-2611.34051/code/probe3_lyapunov_phase.py

# 5. 重绘全部四张自绘图表
MPLCONFIGDIR=/tmp/mplconfig uv run --offline --with matplotlib --with numpy --with pillow python3 runs/2026-11-30-gdn2-hogwam/stable-gdn2-2611.34051/code/plot_q1_q3_figures.py
MPLCONFIGDIR=/tmp/mplconfig uv run --offline --with matplotlib --with numpy --with pillow python3 runs/2026-11-30-gdn2-hogwam/stable-gdn2-2611.34051/code/plot_probe1_and_probe2.py
```
