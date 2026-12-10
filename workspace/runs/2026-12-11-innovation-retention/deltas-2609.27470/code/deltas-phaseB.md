# DeltaS 阶段 B：判据拆解探针 + 骨干源码核算

**对象**：DeltaS — *Reading the Gated Linear Attention State for KV Cache Eviction in Streaming Video*（arXiv 2609.27470v1）
**日期**：2026-12-11　**阶段**：B（构造性探针 + 骨干源码追踪）
**产出**：`code/deltas-probe/`（脚本、结果、图）

> 一句话结论：**Eq. 3 在数学上更接近「占用度归一化的净状态变化」，而不是「新息 + 衰减地板」。衰减通道确实存在（约占分子矢量模长的 25–26%），但在写回与衰减的相互抵消、以及逐层 Frobenius 池化的稀释下，它几乎不改变最终分数。** 把内容固定、只拨动门控，decay-only 分数变化 2.51×，而完整 ΔS 变化 1.00×（种子范围 0.89–1.13）。这是对阶段 A「衰减地板」判断的修正，不是对论文基准结果的判断。

---

## 0. 先给结论与证据强度

| # | 结论 | 证据 | 种子数 |
|---|---|---|---|
| 1 | 完整 ΔS ≈ 归一化净新息；衰减项在分数层面被抵消/稀释 | 内容固定、τ 拨动 0.05↔0.95：decay-only 高/低 = **2.511** [2.449, 2.584]，完整 ΔS = **1.000** [0.890, 1.133]，`β‖e‖` = 0.995；衰减向量与写入向量余弦 **−0.38** | 5 |
| 2 | 去掉衰减项（`β‖e‖/‖S‖`）在干净流上稳定提升长延迟召回 | 长延迟档：27.2% vs 19.6%，**5/5 种子为正**，配对差 +3.1…+11.6 点 | 5 |
| 3 | 归一化本身只带来很小的正收益 | clean 长延迟：`inn_norm` 27.2% vs `β‖e‖` 25.7%，5 个种子全部 ≥0，均值 +1.6 点 | 5 |
| 4 | 三类对抗流上，所有新息型判据都按预期方式失效 | (a) 8 个干扰块占掉 4.6–8/16 个槽；(b) 6 个延迟重要块只保住 0.8–1.4 个；(c) α 单独变化只重排中段、不动 top-16 | 5 |
| 5 | 在忠实的等时长时间分桶下，判据仍是主要变量 | 分桶前后全体召回变化 ≤2.3 点；保留类别构成几乎不变 | 5 |

**不能外推的部分**：玩具的「重要性」是人为的查询到达过程；32 维键、6 层 4 head、值 = 键的确定性函数 + 噪声，都不是真 VLM 的视觉语义。下面所有结论只落在**判据的数学性质**上，不能读成「DeltaS 在 Video-MME 上会怎样」。真基准上的问题相关性是否与状态新息同构，本探针没有回答。

---

## 1. 玩具双记忆系统

文件：`code/deltas-probe/probe_deltas.py`。

**压缩记忆（GDN 式）**：$d_k=d_v=32$，$L=6$ 个「层」、每层 $H=4$ 个 value head；同一层内所有 head 共享一个键（比真实实现更粗：Qwen3.5 是每 2 个 value head 共享 1 个 key head，32 个 value head 对 16 个 key head）。状态 $S^{l,h}\in\mathbb{R}^{32\times32}$，逐 token 递推

$$e_{t,h}=v_t-\alpha_{t,h}S_{t-1,h}k_t,\qquad S_{t,h}=\alpha_{t,h}S_{t-1,h}+\beta_h\,e_{t,h}k_t^\top .$$

$\beta_h$ 固定（0.60–0.75）；$\alpha_{t,h}=\gamma_h^{\,(1+\kappa\tau_t)/C}$，其中 $\gamma_h$ 是「一个 chunk 内存活的比例」（$\tau=0$ 时），$C=12$ 是每 chunk 的 token 数，$\kappa=2$，$\tau_t\in[0,1]$ 是一个**与键新息统计独立的「纹理」通道**。$\gamma_h$ 从 $\{0.995,0.988,0.96,0.93,0.85,0.71\}$ 按 20/30/20/15/10/5% 抽取，对应 Fig. 2 的视野分布（0.988 ≈ 60 秒视野、每 chunk 1.2% 衰减；0.71 ≈ 2 秒视野、29% 衰减）。最后 10 个 chunk 是 pre-roll，不计分、不可查询，用来给 $\|S_{\rm before}\|$ 一个非零起点。

**精确记忆（KV 缓存）**：容量 $M=16$ 个 chunk（流长 150，保留率 10.7%）。每个 chunk 12 个 item，每个 item 是 (key, value)；chunk 内所有 item 共享一个分数、同存同亡，与论文的 chunk 级粒度一致。查询按 item 到达后的延迟到达，命中要求该 item 所属 chunk 在查询时刻仍在缓存里（键精确匹配，无噪声检索）。

**键值流**：键取在三维流形上（$k=\mathrm{norm}(Az+\epsilon)$，$A\in\mathbb{R}^{32\times3}$），值 $v=\mathrm{norm}(\tanh(Wk+0.35)+\epsilon_v)$。背景块围绕一个主题（30% 概率切换）、抖动 0.11；事件块是全新主题、抖动 0.35。查询率：背景 15%，事件 80%，deferred 100%，distractor 0%。背景的延迟分档为短 1–5 chunk（30%）、中 10–40（30%）、长 60–140（40%，按剩余流长截断，保证可答）；事件为 30% 中 / 70% 长；deferred 全为长延迟。

**三条对抗流**：
- **(a) 干扰**：8 个高漂移、高纹理、**从不被查询**的 chunk（每 token 都是新方向，$\tau\in[0.85,1]$）。
- **(b) 延迟重要**：6 个与 20–60 chunk 前的主题相似但键有 0.42 偏置的 chunk（因此新息低），**每个 item 都在 60–140 chunk 后被查**。
- **(c) 只改 α**：内容与查询完全不变，把 $\gamma$ 分布换成全 0.988（全长视野）或全 0.85（全短视野），比较分数的秩稳定性。

**局限（务必写进报告）**：$32\times32$ 的状态、6×4 的规模、$\tau$ 通道是显式建模假设；玩具省略了 conv1d 短卷积、Q/K 的投影与 RMSNorm，这些不改变判据的范数结构，但会改变真实状态的时间相关性。真实 Qwen3.5 的门控是学出来的，$\tau$ 与视觉语义的关系未知。玩具里「分桶」是按绝对时间等分的忠实实现（论文 Alg. 1），但流是平稳的，所以分桶能修的「早期集中」比真实长视频弱。

---

## 2. 六个判据的精确定义（逐层聚合与论文一致）

记第 $l$ 层状态为 $S^l\in\mathbb{R}^{H\times32\times32}$（head 堆叠），$\|\cdot\|$ 为整个堆叠的 Frobenius 范数。一个 chunk 的 $n=C$ 个 token 处理完后：

| 判据 | 定义 | 备注 |
|---|---|---|
| `recency` | 保留最近 $M$ 个 chunk | 对应论文的局部窗口，但这里不给 sink/窗口保留区 |
| `uniform` | 水库采样，等概率保留 $M$ 个 | 时间上的均匀对照 |
| `write`（HOLA 式） | $\frac1L\sum_l\frac1n\sum_t\sum_h \beta_h\|e_{t,h}\|$ | 纯新息幅度，无归一化 |
| `inn_norm` | $\frac1L\sum_l \frac{(1/n)\sum_t\sum_h \beta_h\|e_{t,h}\|}{\|S^l_{\rm before}\|_F}$ | 只去衰减、保留同一分母与逐层平均 |
| `drift`（Eq. 3） | $\frac1L\sum_l\frac{\|S^l_{\rm after}-S^l_{\rm before}\|_F}{\|S^l_{\rm before}\|_F}$ | 论文原式；分子 = $\|\Delta_{\rm decay}+\Delta_{\rm write}\|$ |
| `nis` | $\frac1L\sum_l\frac1n\sum_t\frac1H\sum_h \frac{\|e_{t,h}\|^2}{k_t^\top P_{t-1,h}k_t+R}$ | 影子 Gram $G\leftarrow\gamma G+kk^\top$，$P=G^{-1}$，$R=0.05$ |

`decay_only` = $\frac1L\sum_l \|\Delta_{\rm decay}^l\|/\|S^l_{\rm before}\|$ 只作诊断，不参与保留。`drift_headmean` = 逐 head 相对漂移再平均（24 个 (层,head) 等权），用来对照论文的逐层池化。

分桶版（`*_b4`）：论文 Alg. 1 的 $N=4$ 等时长时间片，每片配额 $M/4$，片内按分数取 top，缺额全局补齐。每个 chunk 的分数在写入时冻结，后续淘汰复用。

**数值校验**：$\|S_{\rm after}-S_{\rm before}-(\Delta_{\rm decay}+\Delta_{\rm write})\|$ 的相对误差最大 **3.24e-16**（24 个 (层,head) × 全部 chunk）。

---

## 3. 主结果（5 个种子，均值；括号内为长延迟档）

全体召回 / 长延迟召回，%：

| 判据 | (a) 干扰流 | (b) 延迟重要 | clean |
|---|---|---|---|
| recency | 40.0 / 0.0 | 32.1 / 0.0 | 40.9 / 0.0 |
| uniform | 25.0 / 12.5 | 19.9 / 13.6 | 22.0 / 10.3 |
| `β‖e‖` | 21.5 / 16.4 | 24.3 / 18.6 | 28.4 / 25.7 |
| `inn_norm` | 21.1 / 17.0 | 24.7 / 21.1 | 28.1 / 27.2 |
| ΔS（Eq. 3） | 21.4 / 15.2 | 24.8 / 22.6 | 27.0 / **19.6** |
| NIS | 19.3 / 7.0 | 27.8 / 23.9 | 26.7 / 18.1 |
| Belady（全体离线最优） | 57.1 | 45.9 | 55.0 |

分桶版（论文的部署形态）：

| 判据 | (a) | (b) | clean |
|---|---|---|---|
| `write_b4` | 23.0 / 17.0 | 23.5 / 16.8 | 30.3 / 25.4 |
| `inn_norm_b4` | 23.3 / 19.5 | 25.6 / 20.1 | 29.2 / 25.7 |
| `drift_b4` | 23.4 / 17.9 | 25.5 / 22.0 | 28.9 / 23.8 |
| `nis_b4` | 19.2 / 6.8 | 26.0 / 22.8 | 26.2 / 16.1 |

**Belady 的读法**：它是整个查询流（含大量短延迟查询）的离线最优，所以全体召回是上限；它的长延迟档只有 14.8–18.9%，**不是长延迟档的上限**。长延迟档的对照应看 uniform 与 recency，而不是 Belady。

**配对结论（长延迟档，5 个种子）**：
- `inn_norm − β‖e‖`：clean **+1.6**（5/5 非负：+3.1, +2.2, +1.1, +1.4, 0.0）；b +2.6；a +0.6。归一化是小幅正收益。
- `drift − inn_norm`：clean **−7.6**（5/5 为负：−3.1, −10.0, −4.3, −11.6, −9.2）；b +1.5（3/5 为正）；a −1.8。**衰减项在干净流上稳定伤害长延迟召回，在延迟重要流上只有不稳定的微弱收益。**

保留槽位构成（16 槽，global top-M，均值）：

| 流 | 关注类 | recency | uniform | write | inn_norm | drift | nis |
|---|---|---|---|---|---|---|---|
| (a) | distractor（共 8 块） | 1.0 | 0.6 | **8.0** | **8.0** | **4.6** | 7.6 |
| (b) | deferred（共 6 块） | 0.0 | 0.8 | 0.8 | 1.4 | 1.4 | 2.0 |
| clean | event（共 4 块） | 0.0 | 0.4 | 2.6 | 2.6 | 1.6 | 1.0 |

drift 在 (a) 少留 3.4 个干扰块，但腾出的槽没有换成可查询内容，而是落到早期背景块（`rho_position` −0.08，`early_share` 0.29）：**它把「干扰浪费」换成了「早期浪费」，长延迟召回反而更低（15.2 vs 16.4）。**

秩相关（global top-M）：

| 流 | 指标 | write | inn_norm | drift | nis |
|---|---|---|---|---|---|
| a | ρ(分数, 未来有查询) | −0.169 | −0.158 | −0.121 | −0.194 |
| b | 同上 | +0.037 | +0.048 | +0.035 | −0.102 |
| clean | 同上 | +0.025 | +0.046 | +0.031 | −0.085 |
| clean | ρ(分数, 到达位置) | −0.034 | −0.132 | −0.078 | +0.208 |
| clean | ρ(分数, ‖S_before‖) | +0.218 | −0.298 | **−0.043** | — |

最后一行是理解归一化的关键：**纯归一化新息（`inn_norm`）确实被状态占用度压出早期偏置（ρ = −0.298），而完整 ΔS 几乎与占用度正交（ρ = −0.043）**。衰减项的净作用是给 1/‖S‖ 分母配了一个反向配重，而不是加了一个正的「地板」。代价是：这个配重也把一部分真实新息抵消掉了，clean 长延迟因此少 7.6 点。

---

## 4. 三组对抗流的失效判定

### (a) 高漂移、从不被查询的干扰块

- **失效方式**：`β‖e‖` 与 `inn_norm` 把 8 个干扰块全部留在 16 个槽里（50% 预算）；NIS 7.6 个；drift 4.6 个。全体召回 19.3–21.5%，**低于 uniform 的 25.0%**。
- **为什么**：判据只能测「状态变了多少」，测不到「以后有没有人问」。干扰块的新息最大，必然排在最前。
- **drift 的特殊之处**：占用度归一化把中后段干扰块的分数压低，所以少留 3.4 个；但腾出的槽被早期背景块占据，长延迟召回没有改善（15.2% vs 16.4%）。
- **分桶没有救**：`*_b4` 仍保留 4.4–8.0 个干扰块，长延迟 6.8–19.5%。
- **判定**：这一类输入上，「按新息保留」整体失效；不存在「哪个判据对」的差别，只有浪费 29% 还是 50% 预算的差别。

### (b) 低漂移、后期必查的 deferred 项

- **失效方式**：6 个 deferred 块中只保住 0.8（write）、1.4（inn/drift）、2.0（NIS）；长延迟召回 18.6–23.9%，而全体离线最优是 45.9%。
- **为什么**：deferred 项的键与旧主题相似、$\tau$ 低，$e$ 小、α 衰减少，所有状态型判据都给低分。recency 完全错过（长延迟 0%）；uniform 靠随机采样拿到 13.6%。
- **drift 的特殊之处**：比 `β‖e‖` 高 4.0 点（22.6 vs 18.6），但 5 个种子里 3 正 2 负（+5.9, +4.3, +0.7, −1.7, −9.3），不能当成机制性优势。
- **判定**：这一类输入上，所有 query-agnostic 的状态判据都失效；差别在噪声量级。若要救，只能引入「与当前内容不相似但结构上重要的线索」——这已超出状态新息能提供的范围。

### (c) 内容不变、只改 α 分布

- **秩稳定性**（内容相同，mixed→全长/全短）：drift **0.976 / 0.943**，`inn_norm` 0.987 / 0.949，`β‖e‖` 0.993 / 0.971；`decay_only` 只有 0.728 / 0.826。
- **top-16 选择重合（Jaccard）**：drift **0.953 / 0.874**，`β‖e‖` 0.908 / 0.782，`inn_norm` 0.885 / 0.750，NIS 0.953 / 0.602。
- **纹理拨动**（内容分布不变，τ 按 chunk 交替 0.05/0.95）：`decay_only` 高/低 = **2.511**（ρ(score, τ)=0.866），完整 ΔS = **1.000**（ρ=0.153），`inn_norm` = 0.985，`β‖e‖` = 0.995，NIS = 1.095。
- **判定**：α 单独变化确实会重排分数中段（drift 的 ρ 最低），但**不会明显改变保留集合**（top-16 重合反而最高），也不会在内容固定的对照里改变完整分数。阶段 A 预期的「29%/chunk 衰减地板把分数抬成内容无关的基线」在论文的逐层 Frobenius 聚合下没有出现；它只在「纯衰减、无写入」的瞬时步骤里成立。drift 的 ρ 在三个新息判据里最低，但 top-16 重合最高（或并列最高），说明变化集中在分数中段，没有改变保留集合。

**为什么地板会被抵消**（这是本阶段最重要的机制解释）：
1. **写回补上了衰减**。稳态下，一个 chunk 写入的量与它衰减掉的量同阶；$\Delta_{\rm decay}$ 与 $\Delta_{\rm write}$ 的余弦是 **−0.37 ~ −0.39**（a/b/clean），两者在范数里部分抵消。$\|\Delta S\|$ 测的是**净变化**，不是总周转。阶段 A 的 $(1-\gamma)$ 是「只有衰减、没有写入」的瞬时相对变化，把它当作每 chunk 的加性地板会高估。
2. **逐层 Frobenius 池化按绝对范数加权**。短视野 head 的状态范数小（稳态 $\|S\|\propto 1/\sqrt{1-\gamma}$），在整层范数里被长视野 head（范数约大 4–5 倍）稀释。`decay_only` 的**相对**幅度仍有 2.5×变化，但它在整层分子里的绝对贡献只有约 25–26%（`decay_share`），再叠加上面的抵消，最终对分数几乎没有影响。
3. **`drift_headmean` 对照**：把逐 head 相对漂移等权平均（阶段 A 的隐含算法），clean 长延迟回到 26.6%（vs 池化 drift 19.6%），但 (a) 保留 8/8 干扰块、(b) 只保 0.2/6 deferred，退化成 `β‖e‖` 的行为。**池化方式本身是论文的一个实质设计选择，不是无关的归一化细节。**

---

## 5. 对阶段 A 的修正

| 阶段 A 的判断 | 阶段 B 的修正 |
|---|---|
| 「drift ≈ (1−γ) + β‖e‖/‖S‖，衰减地板是内容无关的加性偏置」 | 只对「纯衰减、无写入」的瞬时步骤成立。稳态流里写回与衰减部分抵消（cos −0.38），完整 ΔS 与 τ 几乎无关（比值 1.000），衰减通道只占分子模长的 25–26%。 |
| 「分母是占用度 → 开头分数高」 | 纯归一化新息确实如此（ρ(score,‖S‖)=−0.298），但完整 ΔS 几乎与占用度正交（−0.043）；衰减项是分母的反向配重。 |
| 「Table 2 中 ΔS 比 β‖e‖ 高 0.5–1.2，优势来自归一化」 | 玩具支持「归一化有小幅正收益」（clean 长延迟 +1.6，5/5 非负），但**衰减项本身在 clean 上稳定为负**（−7.6，5/5 为负）。若论文的优势真实存在，本玩具指向归一化，而不是衰减。单位不同，不能把 1.6 与 0.5–1.2 直接对齐。 |
| 「开头得分偏高，时间分桶是位置以另一种形式回来」 | 在等时长时间分桶的忠实实现下，分桶对分数排序与保留构成的影响 ≤2.3 点；它修的是位置偏置，而本玩具的 drift 位置偏置只有 ρ=−0.08。真实长视频里偏置更强，这条仍成立但本探针没有放大它。 |

---

## 6. 块 2：骨干侧源码追踪（逐行出处）

本机 `uv run --with transformers` 拉到 **transformers 5.27.0**，`Qwen3_5GatedDeltaNet` 的推理实现可直接读。以下行号对应该版本文件：

`<uv 缓存目录>/archive-v0/<hash>/lib/python3.13/site-packages/transformers/models/qwen3_5/modeling_qwen3_5.py`

| 事实 | 位置 | 原文/行为 |
|---|---|---|
| chunk 扫描的默认块大小 = 64 token | `modeling_qwen3_5.py:333-339` | `def torch_chunk_gated_delta_rule(..., chunk_size: int = 64)`；模块调用处（:682）**不传** `chunk_size`，所以内部固定 64 |
| 状态形状 = (batch, num_v_heads, k_head_dim, v_head_dim) | `:351-365` | docstring 与 `recurrent_state_shape`；`g`/`beta` 的形状是 `[B, T, num_v_heads]` |
| key head 16、value head 32，按 2:1 分组 | `:369-372` | `query/key.repeat_interleave(num_v_heads // num_k_heads, dim=2)`；配置见 `configuration_qwen3_5.py:98-101` |
| chunk 内的 UT 变换与三角求解 | `:432-441` | `new_values`、`k_cumdecay` 由 `solve_triangular` 得到，注释明说「only the correction is written」 |
| chunk 级状态更新 | `:452-462` | `chunk_decay = exp(cum_decay[..., -1])`；`last_recurrent_state = last_recurrent_state * chunk_decay + key^T @ v_new` |
| 单 token 递推（decode） | `:526-533` | `state *= exp(g)`；`delta = (v - state·k) * beta`；`state += k ⊗ delta`；输出 `state·q` |
| 激活：`β = sigmoid(b)`，`g = -exp(A_log) * softplus(a + dt_bias)` | `:649-651` | `b = in_proj_b(hidden)`、`a = in_proj_a(hidden)` 都是 `[B,T,num_v_heads]` → **α、β 是 per-token、per-value-head**；`A_log`/`dt_bias` 是 per-head 静态参数（`:581,:585`） |
| 每层状态从 cache 取、算完写回 | `:612,:729` | `cache.get_recurrent_state(layer_idx)` / `cache.update_recurrent_state(...)` |
| 中间状态（逐 token）路径 | `:668-724` | 当 `record_past` 时，最后 N 个 token 逐 token 走 `torch_recurrent_gated_delta_rule`，返回 `intermediate_recurrent_states` |
| 状态历史与回滚 | `cache_utils.py:1349-1395` | `activate_past_recording(recurrent_states_to_keep=N)` 打开 `record_past`，`crop(tokens_to_remove)` 从 `recurrent_states_history` 回滚 |
| 缓存更新保留历史 | `cache_utils.py:1498-1535` | `record_past` 时 `history = [current.clone()] + history`，再 `copy_(last_state)` |

**对你关心的三个问题的回答**：
1. **α、β 的粒度**：per-token、per-value-head，且由当前 token 的 hidden 投影得到（`in_proj_a/b`）；不是 per-head 常数。`A_log`、`dt_bias` 才是 per-head。
2. **推理时状态在什么粒度物化**：模型级每层只有**一个** `(32,128,128)` 状态，在每次 forward 结束时写回 cache；chunked 函数内部每 64 token 更新一次 `last_recurrent_state`，但那只是局部变量，不对外暴露。打开 `record_past` 后，最后 N 个 token 的逐 token 状态会以列表形式保留，用于回滚。
3. **chunk 边界语义**：DeltaS 的一个 2 帧 chunk（约 98–112 视觉 token + 20 时间戳 ≈ 118–132 token）是一次 forward 调用。它读的 `S_before/S_after` 是 cache 在调用前后的状态，**边界就是 DeltaS 的 chunk 边界**，与内部 64 token 的扫描块无关（chunked 算法是精确的）。这一点阶段 A 的隐含假设成立，不需要额外对齐。

**没有源码可追的部分**：DeltaS 官方仓 `github.com/MaumAI-Company/DeltaS` 仍是空仓。2026-12-11 复核：`gh repo view` 返回 `isEmpty: true`，`createdAt`/`pushedAt` 都是 2026-09-23，`git ls-remote` 无任何 ref。因此「DeltaS 如何取 S_before/S_after、如何冻结分数、如何回滚」只能按论文文本重建；上面的源码只能确认**骨干提供了这些能力**，不能确认 DeltaS 实际用了哪个 API。

---

## 7. 1.9% 量纲核算

**48 MiB 的账（阶段 A 的未闭合项，已闭合）**：Qwen3.5-9B 的 `text_config` 给出 32 层、`full_attention_interval=4`（24 线性 + 8 全注意力）、`linear_num_value_heads=32`、`linear_key_head_dim=linear_value_head_dim=128`、`mamba_ssm_dtype=float32`。于是

$$24 \times 32 \times 128 \times 128 \times 4\,\text{B} = 50{,}331{,}648\,\text{B} = 48\,\text{MiB}.$$

阶段 A 的 24 MiB 来自「4 head × 256×256」的猜测；实际是**32 个 value head × 128×128**，正好 2 倍。状态里不含 `S_before` 副本（`S_before` 是读取方自己持有的临时张量）。顺带核对全注意力 KV：8 层 × 4 个 KV head × 256 维 × 2 (K,V) × 2 B = **32 KiB/token**，与论文一致。

**信号成本**（`code/deltas-probe/bench_state_diff.py`，结果 `results/bench_state_diff.json`）：

| 量 | 数值 |
|---|---|
| 一份状态 | 48 MiB（每层 2 MiB） |
| 朴素实现的数据搬运 | 读 before + 读 after + 写 diff + 读 diff = **192 MiB** |
| 融合实现（不物化 diff） | **96 MiB** |
| GPU 带宽下限（192 MiB，1.555/2.039/3.35 TB/s） | **0.129 / 0.099 / 0.060 ms** |
| 融合下限（96 MiB） | 0.065 / 0.049 / 0.030 ms |
| CPU 实测（numpy，24 层循环，同尺寸） | **5.43 ms**（只算 24 个范数：1.21 ms；整体 stack 后算：31.5 ms） |
| 论文实测 | **2.07 ms**（= 107 ms 前向的 1.9%） |

**结论**：2.07 ms 是**未融合带宽下限的 16–34 倍**。即使把 24 层的两个范数都算上，纯搬运也只值 0.06–0.13 ms；CPU 上的 24 次范数循环是 1.2 ms，已经和论文的 2.07 ms 同量级。这说明 1.9% 主要由**逐层 Python/框架调度与多次小 kernel 启动**构成，而不是算法本身的数据量。论文把它报成「信号成本」没有错，但读者不应把它当成该方法的下限；真实成本可以低一个数量级。

---

## 8. 复现与产物

```bash
cd code/deltas-probe
uv run --with numpy --with matplotlib --no-project python probe_deltas.py --seeds 5
uv run --with numpy --no-project python bench_state_diff.py
```

产物（`code/deltas-probe/results/`，均为 5 种子）：
- `results.json`：逐种子的全部指标、分数轨迹、horizons、kept classes
- `recall_table.csv`、`alpha_sensitivity.csv`
- `fig1_recall_heatmap.png`：6 判据 × 3 流，全体召回（括号内长延迟）；左「部署形态 b4」右「global」
- `fig2_spearman.png`：ρ(分数, 未来查询) / ρ(分数, 位置) / ρ(分数, ‖S‖)
- `fig3_budget_time.png`：预算随到达时间的累计分布 + (a)/(b) 的保留槽位类别构成
- `fig4_gate_controls.png`：α 分布替换的秩稳定性 + 纹理拨动的分数比值
- `bench_state_diff.json`：量纲核算

**验证**：恒等式误差 3.24e-16；每流查询数 206–310，其中长延迟档每种子 65–143 条（b 流最多），5 种子合计 382–679 条，比例的标准误约 1.7–2.5 点。本报告只对方向一致的配对差异作机制性判断（如 clean 上 drift−inn = −7.6，5/5 种子为负），单点大小的差异按噪声处理。

---

## 9. 留给写作的两个数字

1. **2.511 vs 1.000**：内容固定、只拨动门控时，decay-only 分数变化 2.51×，完整 ΔS 变化 1.00×（种子范围 0.89–1.13）。这是「衰减地板在最终分数里不成立」的最干净证据。
2. **−7.6 点（5/5 种子）**：同样 16 个槽位，clean 流长延迟召回 `inn_norm` 27.2% vs 完整 ΔS 19.6%；归一化本身对 `β‖e‖` 只有 +1.6 点。换句话说，**论文 Table 2 里 ΔS 相对 β‖e‖ 的优势，在本玩具里只能由归一化解释，衰减项是负贡献。**

## 10. 仍然开放 / 需要真权重才能钉的

- 真 Qwen3.5 的 `A_log`、`dt_bias`、`in_proj_a` 分布是否真的产生 Fig. 2 的视野分布；玩具的 $\gamma$ 菜单是示意值。权重可下载（9B），但本机 CPU 跑不动长视频；只读 `A_log` 需要拉整个 shard，本轮未做。
- 真视频里「问题相关性」与「状态新息」的相关性。本玩具的查询到达过程是人为设定的；(a)/(b) 的失效是「判据无法知道查询意图」的必然结果，不是对真实基准的预测。
- DeltaS 实际如何取 `S_before`（cache 读取 vs hook）、分数冻结的粒度、回滚实现。官方仓空，无源码可追。
- 论文 2.07 ms 的真实分解（per-layer 循环？多次 `.norm()` + host sync？）。本机无 GPU，只能给带宽下限，不能复现其 kernel 级开销。