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

配置：vocab 64，hidden 64，4 heads / 2 KV heads，3 个 encoder 层 + 2 个 decoder 层，序列长度 12，eager 注意力后端，`depth_sources="full"`，memory 不做梯度截断。随机权重足以检验计算图；定理不依赖训练。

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

## 证据 3：约束消融——两堵承重墙与一个质量部件（阶段 B，本机 float64）

Phase A 把等价性挂在三个具体实现选择上：每个 loop 从 embedding 重新出发、memory 读取的严格前缀 mask（j<t）、depth 库。它们各自承重多少？`code/ablate_constraints.py` 在与证据 2 完全相同的设置下（同一 float64 随机权重、同一输入序列、T=12、最多 14 个 loop）逐个拆墙：三个变体分别把“loop 起点改成上一 loop 的残差流”、“memory 读取放宽到 j≤t（仅对真正的 memory 读取生效；第一 loop 无 memory 可读、逐 token 缓存侧天然只有 j<t，两者都保持原样）”、“关闭 depth 库”，然后与单趟递推逐位置比较。官方文件未被修改——变体以子类替换 encoder/调度实现，权重原样拷贝。

结果（`code/ablate_constraints.json`，图 `assets/molt-constraints.png`）：

| 变体 | 持续匹配 loop（逐位置） | N=T+1 最大误差 | greedy 一致率 | 与 baseline 的最大 logit 偏离 | 首位置注意力输出范数 |
|---|---|---|---|---|---|
| baseline（官方） | [1,2,…,12] | 0.0（精确） | 100% | 0（自身） | 1.6273 |
| 残差回喂（去 embedding 重启） | 全部 −1 | 0.9348 | 0% | 0.9348 | 1.6273 |
| inclusive memory mask（读 j≤t） | 全部 −1 | 0.3726 | 100% | 0.3726 | 1.6273 |
| 关闭 depth 库 | [1,2,…,12] | 0.0（精确） | 100% | 0.6008 | **0.0000** |

两个破碎变体的首次匹配形态也值得记录：位置 0 在 loop 1 仍与单趟结果一致（第一 loop 的计算与 baseline 相同），从 loop 2 起所有位置再也不匹配——阶梯的“左下角”还在，其余平面全部偏离。

三个判断：

1. **embedding 重启是承重墙。** 一旦 loop r 从 loop r−1 的残差流出发，同 token 的跨 loop 依赖就不再只走“embedding 常量 + loop 内 depth”，而是走残差通道；单趟递推在算 token t 时拿不到 z_t^{r−1}，除非每个 token 顺序跑满 N 个 loop——那正是 MoLT 用三角递推换掉的 N 倍代价。数值上误差不收敛反而随 N 增长（0.61→0.96），greedy 生成 0% 一致。
2. **严格前缀 mask 是承重墙，失效方式很“温和”。** 只把 unrolled 侧的 memory 读取放宽到 j≤t，递推就变成带同位自环的 z_t^r = F(x_t, z_{≤t}^{r−1})；unrolled 收敛到**另一个**不动点，误差停在 ~0.37 平台不再下降。值得警惕的是：此时 greedy 一致率仍是 100%——logits 已整体偏离 baseline 0.37，但随机初始化下 argmax 极少被翻转。**greedy 一致率不是等价性的充分证据**，判断必须落在逐位置误差上。
3. **depth 库不承重定理，只承重首位置（进而质量）。** 关闭 depth 库后等价性精确成立（N=T+1 误差恰为 0，阶梯与 baseline 同形），但 t=0 处 feedback 层的注意力行全部被 mask（严格前缀为空且无 depth 兜底），注意力输出**精确为零**（首位置输出范数 1.6273 → 0.0000），首位置计算退化。这与形式化分析一致：depth 是 loop 内、同 token、层间因果的量，单趟内就能算全，不产生跨 loop 依赖——它是质量部件，不是定理部件。

复跑：

```bash
cd runs/2026-11-29-mixture-of-loops-muir/molt-2611.34923/code
python3 ablate_constraints.py --length 12 --tol 1e-8
python3 plot_constraints.py
```

图怎么看（`assets/molt-constraints.png`）：左图 max 误差随 N 的曲线——蓝（baseline）/绿（无 depth 库）掉到 1e-16 数值地板（定理成立），红（残差回喂）高位缓增、橙（inclusive mask）平台不降（定理死）；中图逐位置“从哪个 N 起持续等于单趟结果”——蓝圈/绿点贴着 N=t+1 虚线，红叉/橙叉落在 never 线；右图残差回喂变体的误差矩阵热图（除左下角阶梯三角外整个平面都是错的）。

## 证据 4：训练 loop 深度——N=1 与 N=2 同预算对照（阶段 B，Colab T4）

Phase A 留下的头号疑问：训练侧的 loop 数到底影响什么？`code/train_loop_depth.py` 用官方 `u_molt.py` 加自写训练循环（绕开官方 train.py 的 CUDA/NCCL 硬路径），在 Colab T4 上训练 tiny U-MoLT：6+6 层、hidden 256、10.3M 参数、WikiText-2 词级语料、vocab 4096、seq 256、batch 16、每格 20M tokens（4882 步）、AdamW 3e-4、单一 seed 1234、均匀 loop 损失权重（**偏离论文的 [1,2]**，为的是跨 N 可比）。脚本自包含：在 Colab 上自动 clone 官方仓库、checkout 1313b83、安装 coqpit、导入 `bla_gpt.u_molt`；所有超参、种子、步数、硬件写入 `code/train_loop_depth.json`。

完成的两个格子（`code/train_loop_depth.json`，图 `assets/molt-loop-depth.png`）：

| 配置 | final-loop CE | 单趟递推 CE | 深展开逐 loop 轨迹 | greedy vs native | greedy vs 深 unroll |
|---|---|---|---|---|---|
| N=1（无跨 loop 对齐） | 3.7011 | 5.4589 | 3.701 → 5.001 → 5.605 → 5.638 → … → 5.498 | 41.7% | 100% |
| N=2（论文设置） | 3.6541 | **3.5441** | 3.658 全程平坦 | 47.9% | 100% |

两个判断：

1. **跨 loop 对齐（loop forcing）是单趟解码可用的前提，不是锦上添花。** 训练侧的 loop 数把前向输出只移动了 0.047 nat（3.7011 → 3.6541），却把单趟固定点移动了 1.91 nat（5.4589 → 3.5441），约 41 倍。N=1 模型的深展开轨迹从 3.70 一路恶化到 ~5.5 平台——没有跨 loop 对齐时，固定点本身是坏的；N=2 之后单趟递推 CE（3.5441）反而**优于** native final-loop CE（3.6541）：在这个尺度上，单趟解码不是近似妥协，而是更好的解码器（它读的是已稳定的真 memory KV）。
2. **N=2 的深展开轨迹从 loop 1 起就平坦**——loop forcing 把每个 loop 都对齐到同一点，推理时继续加深 loop 不再改变 CE。训练侧的截断没有被模型利用来“偷懒”，但更深训练能否进一步改善固定点，本轮没有数据（见判定与边界的未运行清单）。

合同性说明：两个完成的格子都是“memory KV 无梯度写入”的设置（论文默认）；开放梯度对照与 N=4 没有跑完（见判定与边界）。

复跑（脚本自带环境 bootstrap：clone 仓库、checkout 1313b83、安装 coqpit；结果按 cell 增量写入，重跑自动跳过已完成 cell）：

```bash
cd runs/2026-11-29-mixture-of-loops-muir/molt-2611.34923/code
colab new -s 2026-11-29-molt-loopdepth --gpu T4
colab exec -s 2026-11-29-molt-loopdepth -f train_loop_depth.py --timeout 600
colab download /content/results/train_loop_depth.json train_loop_depth.json -s 2026-11-29-molt-loopdepth
colab stop -s 2026-11-29-molt-loopdepth
```

图怎么看（`assets/molt-loop-depth.png`）：左上训练损失曲线（同预算下 N=1/N=2 重叠，说明差异不在优化难度）；右上 final-loop 与单趟 CE 柱状（N=1 的单趟柱崩到 5.46，N=2 的单趟柱反而低于 final 柱）；左下逐 loop CE 轨迹（N=1 爬升到 5.5 平台，N=2 平坦；竖虚线标训练 N）；右下 greedy 一致率（绿柱=单趟 vs 深 unroll 恒 100%，紫柱=单趟 vs native）。

## 证据 5：训练后等价性边界（阶段 B，训练权重 + CPU）

定理不依赖训练，但训练会改变权重分布——等价性在训练后的权重上是否仍然成立，需要单独测。`code/verify_trained.py` 在**训练后的 N=1 权重**（10.3M 参数，来自证据 4 的 Colab 训练）上，于 CPU（torch 2.15）比较单趟递推与 N=T+1 深展开，并跑逐位置阶梯。结果（`code/verify_trained_N1.json`）：

| T | dtype | N=T+1 最大 logit 误差 | 逐位置阶梯 | 单趟耗时 | 深展开耗时 |
|---|---|---|---|---|---|
| 12 | float64 | 0.0（精确） | 1..12 完整 | 2026 ms | 8164 ms |
| 64 | float64 | 0.0（精确） | — | 25014 ms | 72998 ms |
| 128 | float32 | 1.12e-5 | — | 14715 ms | 33530 ms |

greedy 生成在三种配置下全部 100% 一致。递推状态的 KV 大小为 12288 B/token（float64）、6144 B/token（float32）——12 个层缓存（6 个 memory 层 + 6 个解码层）× 每层 2 个 64 维张量，随 T 线性增长。

判断：**代数恒等式在训练后的权重上原样成立**——float64 下精确到 0.0，float32 下 129 个顺序 loop 的累积误差也只有 1e-5 量级；而单趟递推的墙钟成本始终低于全深展开（T=128 时约 2.3 倍差距）。定理承诺的“单趟换深展开”在训练后的模型上既是精确的，也是省时间的。

## 判定与边界

**成立（代码 + 数值，阶段 A+B）**：

- 单趟 token-ordered 递推与深 unroll 逐位一致，逐位置稳定界是 t+1（论文的 t+2 保守一格）；cross-only decoder 的 omission 精确成立。随机权重（float64）与训练后权重（float64 到 0.0，float32 到 1e-5）上都成立。
- 承重墙归属已由消融实验证实：embedding 重启与严格前缀 mask 承重三角性，拆掉任一个，深展开就不再收敛到单趟结果；depth 库不参与跨位置三角性，只供应当前位置的局部内容——拆掉后定理仍在，首位置计算退化。这是“靠构造”的不变性，现在有实验支撑，不只是代码读断。
- 跨 loop 对齐（loop forcing）是固定点质量的前提：N=1 → N=2，前向仅动 0.047 nat，固定点动 1.91 nat（约 41 倍）；N=2 后单趟解码优于训练输出本身，且深展开轨迹全程平坦。

**未核验（缺发布物）**：

- 400B token 预训练的 CE/PPL/下游准确率；论文的 1.7× token efficiency、3B MoE +2.1 分。
- H20 上的 MoL-Hybrid 延迟；MoLT-KV 与 MoLT-R 的实现根本未发布。
- fixed 2-loop 与 MoL 的 CE 差 +0.0002：这是论文自报的经验近似，不是定理的推论。定理保证的是“单趟 = 深 unroll”，不是“单趟 = 2-loop”。

**未运行（如实记录为边界）**：

- N=4 训练、开放梯度（memory KV 带梯度写入）对照、更大模型。第一个 Colab 会话在 N=4 训练中途被平台回收，checkpoint 未及保存；第二轮会话完成 N=4 之前实验被冻结。因此“训练 loop 数超过 2 是否进一步改善固定点”在本线程内没有数据，固定点质量的证据只覆盖 N=1 与 N=2 两个格子。

**判断**：

MoLT 的核心贡献是一个**计算图层面的构造**：把 loop 从“同一 token 的顺序深度”改写成“跨 token 的严格三角递推”，于是单趟解码可以精确地算出深 unroll 的固定点。它换来的是“训练 N=2、推理有效深度随 t 增长”的套利；代价是 prefix memory KV 必须承载这份深度，且每个 token 的 memory 投影与 depth attention 仍在。这个构造的漂亮之处在于它不需要收缩假设、不需要迭代求根；三角依赖本身就保证有限步稳定。它的边界也很清楚：定理只保证固定点的可达性与唯一性，不保证固定点的质量；质量来自 loop forcing 的对齐与训练分布，论文用 +0.0002 的 CE 差来支撑，但这份支撑是经验而非形式化。本轮的小规模对照把这份经验支撑往前推了一格：在没有跨 loop 对齐时固定点确实塌掉（+1.91 nat），对齐之后单趟解码反而是更好的解码器——构造的价值不在“近似省事”，而在它把解码质量与训练目标对齐到了同一个不动点上。

## 好奇心清单

- 训练 N>2 是否会让固定点更好？本轮只完成 N=1 与 N=2：对齐的收益巨大（约 41 倍于前向变化），但 N=4 因 Colab 会话被回收未完成。论文只训 N=2 然后外推到 t+1 的有效深度；长续写是否漂移，同样未测。
- 把 memory mask 从 j<t 放宽到 j≤t 会立刻破坏等价性——本轮消融已证实。开放问题：有没有可能在 j=t 上只放开一个不进入 softmax 主环路的低秩通道，既保留部分同位置反馈又不破坏三角性？
- 论文自己的未来方向是把 static-readout Muir 与 sliding-window attention 结合；对 MoLT 同理，局部精确拷贝 + 全局三角 memory 可能是比纯 recurrent 更稳的组合。
- 有效路径深度 (t−j+1)L 随距离线性增长；这与“更深的非循环模型”在什么任务上等价、在什么任务上不等价？
- KV cache 量化对 memory KV 的影响是全局的（一份历史被所有 loop 读）；per-row 或 per-loop 的量化误差如何传播，尚无数据。

## 文件清单

- `code/verify_recurrence.py` — 官方 U-MoLT 的两种 schedule 等价性探针（阶段 A）。
- `code/plot_staircase.py` — 误差阶梯图。
- `code/molt_recurrence.json` — 阶段 A 探针原始结果。
- `assets/molt-staircase.png` — 阶段 A 报告图。
- `code/ablate_constraints.py` / `code/ablate_constraints.json` — 约束消融探针与结果（阶段 B）。
- `code/plot_constraints.py`、`assets/molt-constraints.png` — 消融图。
- `code/train_loop_depth.py` / `code/train_loop_depth.json` — 训练 loop 深度对照（Colab 自包含脚本与结果，阶段 B）。
- `code/plot_loop_depth.py`、`assets/molt-loop-depth.png` — 训练对照图。
- `code/verify_trained.py` / `code/verify_trained_N1.json` — 训练后等价性边界探针与结果（阶段 B）。
- `code/plot_trained_equivalence.py` — 等价性边界绘图脚本（图未生成，数字以 `code/verify_trained_N1.json` 为准）。
- 训练 checkpoint 不入运行包（单文件 41 MB，超过运行包上限），重跑 `code/train_loop_depth.py` 即可再生；本轮的两档权重未长期保留。
