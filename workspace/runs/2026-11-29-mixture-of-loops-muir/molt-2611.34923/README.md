# Mixture-of-Loops Transformer (2611.34923) — 线程证据

## 问题与背景

循环 Transformer 复用同一组层做多次 loop，用参数效率换表达力，但代价是推理：每个 token 的 loop r 依赖它自己在 loop r−1 的输出，所以一个 token 必须顺序跑完 N 个 loop 才能出结果。更根本的是“相邻 loop 之间传什么”：标准做法只传 residual stream，所有中间计算被压进一条固定宽度的残差通道，层与 loop 越多，信息稀释越严重。

本作的问题就是这句：**What should be passed as a Transformer loops?** 它的回答是把 K/V 当 memory，在深度轴与 loop 轴之间做选择性复用。核心变体是 MoLT-KV：每个 loop 从 embedding 重新开始，读前一个 loop 在严格前缀位置 j<t 的 memory KV，加上当前 loop 在 j≤t 的 local KV。这个接口把“同一 token 跨 loop 的依赖”切断，只留下跨 token 的三角依赖，从而允许单趟解码。

## 承重前作（已读原文）

- **LCKV（2405.10637）**：把除顶层外的 KV 缓存全部省掉，顶层 KV 作为所有层的共享 KV；为了打断循环依赖，注意力矩阵对角被 mask 掉。它的 Theorem 1 用“第 i 个 token 从第 i 次迭代起正确”的归纳证明并行训练图与顺序训练图等价；§2.2.3 报告 KV 在几十次迭代内收敛，训练时只用 m=7 次近似。MoLT 的 Proposition 1 是同一归纳在“逐层 memory KV 投影 + 第一 loop 特殊初始化 + cross-only decoder”上的推广。
- **MoDA（2603.15619）**：把序列 KV 与同 token 的历史 depth KV 放进同一个 softmax 联合归一化；MoLT 的 MoLA 直接沿用这个联合注意力形式，并在 depth 源里加入前一个 loop 的 local KV。

这两篇是“为什么 MoLA 可以这样写”的地基；报告里只需要讲到联合 softmax 与三角归纳，不需要展开 MoDA 的硬件 kernel。

## 本作机制

- **MoLT-R**：保留 loop residual，MoLA 额外读当前 loop 的早层 local KV 与前一个 loop 的全部 local KV（同 token 位置 j=t）。表达力优先，但仍需 N 趟解码。
- **MoLT-KV**：每个 loop 从 embedding 重启；序列源是前一个 loop 的 normalized output 经本层 memory 投影得到的 KV，严格 j<t；depth 源是当前 loop 的 local KV，j≤t（含 own）。同 token 跨 loop 依赖被移除。
- **U-MoLT**：把 loop KV 栈当 encoder，另加一个 cross-only decoder；decoder 从 raw encoder output 出发，逐层用自己的 KV 投影读 normalized encoder output 的 j≤t 前缀。decoder 不在 feedback 路径上，所以中间 loop 与非最终 prompt 位置的 decoder 计算可以整段跳过而不改变预测（Proposition 2）。
- **loop forcing**：对每个 loop 都施加 next-token loss；每个 feedback loop 用前一个 loop 的严格前缀 memory KV 并行训练，而不是用顺序解码出来的前缀。这把训练从 T 个顺序步变成 N 个并行 pass。
- **MoL decoding**：每个新 token 只跑一趟共享栈，读缓存的 prefix memory KV，追加自己的 memory KV。MoL-Hybrid 用 1/2-loop 并行 prefill 初始化 prompt memory，再用单趟解码。

## 形式化主张与我们收紧的一格

论文的 Proposition 1：对固定输入与共享确定性映射，存在唯一稳定解 z_t* = F_t(x_t, z_{<t}*)，且从任意第一 loop 状态 z^1 出发，位置 t 在 r ≥ t+2 时等于 z_t*。证明是严格三角依赖上的归纳：t=0 时 F_0 没有 memory 参数；假设 j<t 已稳定，则 r≥t+2 时 r−1≥j+2，前一个 loop 的 z_{<t}^{r−1} 已经等于 z_{<t}*。

**我们的收紧**：在官方实现里，第一 loop 在 t=0 使用的映射与后续 loop 完全相同——strict-prefix 为空，depth 只有 own KV，embedding 也相同。因此 z_0^1 = F_0(x_0) = z_0*，不需要等到 r=2。归纳随之变成：若 z_j^j = z_j*（j<t），则 z_t^{t+1} = F_t(x_t, z_{<t}^{t}) = F_t(x_t, z_{<t}*) = z_t*。所以实际界是 **r ≥ t+1**，论文的 t+2 保守了一格。这不是论文的错误，而是它的证明把 z_0^1 当成了任意初值；代码里的第一 loop 并不是任意初值。

这个收紧有一个可观测的后果：单趟解码在位置 t 需要的“有效 loop 深度”是 t+1，而不是 t+2。对长度 T 的序列，深 unroll 只需 T+1 个 loop 就能在全序列上复现单趟解码；论文的 T+1 界（Corollary 1）仍然成立，但逐位置的界可以更紧。

## 证据 1：官方代码审计

仓库：`https://github.com/hustvl/MoLT`，commit `1313b83adf05f666726bf009014f5f50ae345b23`。发布状态必须如实记录：

- 已发布：论文 PDF；BlaGPT 上的最小 U-MoLT 实现（`language_tasks/BlaGPT/bla_gpt/u_molt.py`）；MoLA 的 Triton kernel（`libs/mola_triton/__init__.py`）；论文 Table 2 (26) 的 S-size 配置（`configs/umolt_s.json`）；CUDA kernel 单测。
- **未发布**（README TODO 未勾）：MoLT-R、MoLT-KV、MoL-Hybrid decoding 实现；700M/1.5B/3B MoE 的大规模预训练 recipe；Qwen3.5-0.8B-Base continued pretraining 代码；没有模型 checkpoint。

因此本线程能核验的是 **U-MoLT 的计算图与单趟解码等价性**，不能核验 400B token 的质量数字或 H20 延迟数字。报告必须把这两类证据分开。

代码与论文的对应关系（行号基于上述 commit）：

- `MoLTEncoder.forward`（`u_molt.py:274`）每个 loop 都从 `embeddings` 重建 `x` 与空 `bank`；`bank.append(own)` 只存当前 loop 的 local input KV，从不存 memory KV 或 block output（`:313`）。
- feedback 层的序列源：第一 loop 用 `own`，后续 loop 用 `project_memory(memory, positions)`；两者都以 `strict=True` 传给 `_joint_attention`，即 j<t（`:311`）。
- depth 源：feedback 层是 `bank + [own]`，非 feedback 层是 `bank`；own 不会在序列对角上被重复计入（`:307-310`）。
- `MoLTDecoder`（`:317`）是 cross-only：`kv = block.attn.project_kv(source, positions)`，query 来自 decoder hidden，没有 decoder self-attention，也没有 decoder→encoder feedback。
- `forward_unrolled`（`:371`）在训练时对每个 loop 都跑 decoder 并计 loss；在 `targets=None` 时只在最后一个 loop 跑 decoder，这正是 Proposition 2 的 omission。
- `recurrent_step`（`:415`）每个 token 一趟 encoder/decoder，encoder 结束后才把当前 token 的 memory KV 追加进 cache；docstring 明确写 “This evaluates the token-ordered stabilized recurrence, not a fixed-N unroll.”

## 证据 2：浮点 64 的等价性复现

脚本：`code/verify_recurrence.py`。它直接 import 官方 `u_molt.py`，在 CPU 上用 float64、随机初始化（未训练）跑两种 schedule，比较逐位置 logits。

配置：vocab 64，hidden 64，4 heads / 2 KV heads，3 个 encoder 层 + 2 个 decoder 层，序列长度 12，`mola_backend="eager"`，`depth_sources="full"`，`detach_loop_memory=False`。随机权重足以检验计算图；定理不依赖训练。

结果（`code/molt_recurrence.json`）：

| 设置 | 逐位置首次匹配的 loop | 论文界 t+2 | N=T+1 时最大误差 | decoder omission 误差 | greedy 生成一致 |
|---|---|---|---|---|---|
| all-layer Loop KV | `[1,2,3,...,12]` | `[2,3,...,13]` | 0.0 | 0.0 | True |
| sparse Loop KV `[0,2]` | `[1,2,3,...,12]` | `[2,3,...,13]` | 0.0 | 0.0 | True |

最大 logit 误差随 N 的收敛（all-layer / sparse）：N=2 时 0.297 / 0.485，N=4 时 0.098 / 0.092，N=8 时 9.8e-4 / 1.9e-4，N=13 时 0.0 / 0.0。逐位置误差矩阵画成 `assets/molt-staircase.png`：对角线 N=t+1 以下全部落到 float64 的数值地板（~1e-16），以上是一个收敛锥。

复跑：

```bash
cd runs/2026-11-29-mixture-of-loops-muir/molt-2611.34923/code
python3 verify_recurrence.py --length 12 --tol 1e-8
python3 plot_staircase.py
```

需要 numpy；绘图另需 matplotlib。任一本地 Python 环境均可运行，探针不依赖官方仓库的权重或 GPU。

## 判定与边界

**已核验（代码 + 数值）**：

- U-MoLT 的单趟 token-ordered 递推与深 unroll 在 float64 下逐位一致；逐位置稳定界是 t+1，不是论文写的 t+2。
- cross-only decoder 的 omission 精确成立；greedy 生成在 unrolled（深 horizon）与 recurrent 两种 schedule 下给出相同 token。
- 三角依赖的载体是三个具体的实现选择：embedding restart、strict-prefix memory mask、depth bank 只装 current-loop local KV。缺一个，定理就不成立。这是“靠构造”的不变性，不是靠训练学出来的近似。

**未核验（缺发布物）**：

- 400B token 预训练的 CE/PPL/下游准确率；论文的 1.7× token efficiency、3B MoE +2.1 分。
- H20 上的 MoL-Hybrid 延迟；MoLT-KV 与 MoLT-R 的实现根本未发布。
- fixed 2-loop 与 MoL 的 CE 差 +0.0002：这是论文自报的经验近似，不是定理的推论。定理保证的是“单趟 = 深 unroll”，不是“单趟 = 2-loop”。对 t≥2 的位置，2-loop 比固定点浅，二者不必相等。

**判断**：

MoLT 的核心贡献是一个**计算图层面的构造**：把 loop 从“同一 token 的顺序深度”改写成“跨 token 的严格三角递推”，于是单趟解码可以精确地算出深 unroll 的固定点。它买到的是“训练 N=2、推理有效深度随 t 增长”的套利；代价是 prefix memory KV 必须承载这份深度，且每个 token 的 memory 投影与 depth attention 仍在。这个构造的漂亮之处在于它不需要收缩假设、不需要迭代求根；三角依赖本身就保证有限步稳定。它的边界也很清楚：定理只保证固定点的可达性与唯一性，不保证固定点的质量；质量来自 loop forcing 的对齐与训练分布，论文用 +0.0002 的 CE 差来支撑，但这份支撑是经验而非形式化。

## 好奇心清单

- 训练 N>2 是否会让固定点更好，还是模型会利用截断？论文只训 N=2，然后外推到 t+1 的有效深度；长续写是否漂移，值得用 released U-MoLT 在小规模上测。
- 把 memory mask 从 j<t 放宽到 j≤t，定理立刻失效；这个 mask 是承重墙。有没有可能在 j=t 上只放开一个低秩通道，既保留部分同位置反馈又不破坏三角性？
- 论文自己的未来方向是把 static-readout Muir 与 sliding-window attention 结合；对 MoLT 同理，局部精确拷贝 + 全局三角 memory 可能是比纯 recurrent 更稳的组合。
- 有效路径深度 (t−j+1)L 随距离线性增长；这与“更深的非循环模型”在什么任务上等价、在什么任务上不等价？
- KV cache 量化对 memory KV 的影响是全局的（一份历史被所有 loop 读）；per-row 或 per-loop 的量化误差如何传播，尚无数据。

## 文件清单

- `code/verify_recurrence.py` — 官方 U-MoLT 的两种 schedule 等价性探针。
- `code/plot_staircase.py` — 误差阶梯图。
- `code/molt_recurrence.json` — 探针原始结果。
- `assets/molt-staircase.png` — 报告图。
