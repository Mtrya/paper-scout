# Neso（arXiv:2612.02557）— 线程证据包

MolinX Team，2026-12-03。本地全文 `workspace/papers/robotics/neso-2612.02557.md`；官方仓库 `workspace/code/Neso`（浅克隆，26 MB）。

**一句话结论。** 这篇论文的真实贡献不是"27B 学会了操作"，而是**用 1,000 H100 小时的 agentic RL，把一个只会写代码的通用 LLM 变成会调机器人 MCP 工具的操作员**；而它的 70.6% 是"模型 + harness + 裁判"三者的联合产物——harness 每步回传仿真器的 `task_success` 布尔真值、把位姿指令展开成 20–25 Hz 的平滑轨迹与 IK 重试，模型只以约 0.27 Hz 的节奏做"去哪、抓不抓、什么时候停"。把这三层分开算账，是本线程的全部工作。

---

## 1. 白板底稿

### 1.1 前人卡在哪（读原文，不是读 Related Work）

同基座、同范式、同仿真器的直接前作 **PEAR**（arXiv:2611.18562）把两个痛点写在了明处：

> "370 of the final model's 540 episodes (68.5%) end in failure because this window is exhausted. We believe that a stronger foundation model with a longer context window, trained with RURL, or **a harness that manages the context** could reach higher success rates."

以及稀疏奖励的死结：

> "At the start of training, almost every episode fails: the base model succeeds in about 2% of episodes on LIBERO's Spatial, Object and Goal suites, in 0.4% on its long-horizon suite LIBERO-Long."

PEAR 的解法是"先训能给信号的 suite，再扩"，代价是 **≈50,000 H100-equivalent GPU-hours**（其 Appendix A 原文："Training took about 50,000 H100-equivalent GPU-hours in total"）。

### 1.2 本作动了哪一刀

三刀，全部落在"训练信号与 rollout 成本"，不在模型结构上：

| 刀 | 做法 | 代码/论文对应 |
| --- | --- | --- |
| 进度奖励 | 用仿真器特权状态算四段几何信用（approach 0.2 / grasp 0.2 / lift 0.2 / place 0.4），`p=1` 仅在成功时置位 | 论文 §2.1 式(1)(2)；代码 `neso/environments/tasks/libero/common.py` 各 `add(..., .2*budget)` / `.4*budget` |
| 树课程 | 每个任务递归分解为前置子任务树，子任务在"不同初始态上成功率达 τ"后才解锁父节点 | 论文 §2.2；`τ=0.25`、`c_unlock=2`、`c_complete=5`（Table 9） |
| 分阶段退火 | 上下文 long→short、turn-level 优势→只留轨迹级、final progress→peak progress、20 轮无新最大进度即早停 | 论文 Table 10；Stage 1/2/3 = 30/20/82 步 |

**为什么这么做有效**（机制层）：密集信号把"整组全失败"的零梯度组变成有对比的组；早停掐掉停滞 rollout（作者称省约 50% 训练效率）；退火在后期把代理奖励的缝撤掉，靠纯结果奖励重新洗行为。

**代价**（本线程核到的，不是作者自陈）：几何阈值全是手调（5 cm 抬升、3 cm 放置水平容差、15° 朝向容差、3:1:1 的接近-可见-朝向配比）；训练任务只有一族；策略的"闭环"频率被动作抽象钉死在 0.27 Hz。

### 1.3 直接进报告的原文（英文原句 + 读法锚点）

1. §2.1：
> "because positive gains are canceled out by subsequent losses, turn-level progress differences sum strictly to the net progress change across the episode, preventing the policy from exploiting the reward through repetitive motions, such as repeatedly approaching and backing away or grasping and releasing an object."

读法：它证的是**总账守恒**（一集 Δp 之和 = 净进度变化），不是"单步不可刷"。真正压住刷分空间的是 `p ∈ [0,1]` 且只在成功时等于 1。

2. §2.3 Stage 3：
> "Although dense supervision facilitates early learning, retaining it at this stage can encourage the policy to exploit imperfections in the proxy reward and converge to narrow reward-seeking behaviors."

读法：作者承认代理奖励有缝，处理方式是**撤掉**，不是修好。

3. 附录 B.2：
> "Depending on the backend, end-effector motion is realized through smooth trajectory interpolation, without built-in collision avoidance—so choosing collision-free intermediate waypoints remains the policy's responsibility."

读法：策略与 harness 的切面。轨迹、限速、IK、重试在 harness；避障、选路、选臂、何时停在模型。

4. 附录 C.3：
> "Loss supervision covers only policy-generated reasoning and tool-call tokens (masking prompts, observations, tool responses, and compaction outputs), averaged per trajectory and weighted equally across trajectories."

读法：观测（图像）不进损失，模型学的是"说什么、调哪个工具、填什么参数"。这也解释了 4B 为什么能靠蒸馏拿走大部分能力。

5. §3.3：
> "On bowl stacking, it achieves 50% success and 60% progress, compared with 40% and 40% for GPT-6 Astra, although its overall success rate remains lower (30% versus 50%)."

读法：这句话里是两个分母（Neso 10 trials/任务，GPT-6 5 trials/任务），见 §5.4。

论文原图（best two for the report）：
- **Figure 3** `https://arxiv.org/html/2612.02557v1/training-pipeline.png` — 五阶段 + 课程树 + 进度账（+0.15/+0.30/−0.25/+0.30）。看图要点：panel B 的 −0.25，即"掉一次要真扣分"。
- **Figure 2** `https://arxiv.org/html/2612.02557v1/robot-policy-comparison.png` — 四种机器人控制范式对照，(d) 是 Neso 的直接控制路径。
- **Figure 7** `https://arxiv.org/html/2612.02557v1/robodojo_reasoning_abcd.png` — memory/reflection/risk/obstacle 四类"高级模式"的定性证据（注意：这些片段的触发条件是 harness 回传的 `task_success` 与位姿误差，见 §3.3）。

---

## 2. 谁在闭环里（动作 B：源码归因）

证据文件：`code/results/contract_trace.json`（脚本 `code/trace_contract.py`，逐条断言 + 行号）、`code/results/timing.json`（脚本 `code/closed_loop_timing.py`）、图 `assets/closed-loop-layers.png`。

### 2.1 五层分工与频率

| 层 | 频率 | 谁负责 | 代码证据 |
| --- | --- | --- | --- |
| LLM 决策 | **≈0.27 Hz**（一次 `move_to` 展开 3.75 s 的 0.2 m 平滑轨迹，42 次调用/集） | 模型 | `neso/environments/mcp/control.py:52-90`（quintic）、`:186-189`（reference_steps + 5 hold） |
| MCP 动作接口 | 每次调用 1 条位姿指令，0.1 m/s、0.2 m/s² 包络，**无避障** | harness | `neso/environments/mcp/schemas.py:74-79`（MOVE_DEFAULTS）、论文附录 B.2 |
| LIBERO 控制器 | 20 Hz OSC，指令被逐分量 clip | harness | `neso/environments/backends/libero.py:141`、`:526-550` |
| RoboDojo 控制器 | 25 Hz 反馈路点 + IK，**目标不可达时拒绝并重试**（`IKPlanningRejected`） | harness | `neso/environments/backends/robodojo.py:268-278`、`schemas.py:81-84`（24 步 × 1 cm） |
| 仿真器物理 | 原生 timestep | 仿真器 | — |

单次工具调用的实际步数（`timing.json`）：0.02 m→21 步、0.1 m→43 步、0.2 m→**80 步（75 参考 + 5 hold）**、0.4 m→155 步。也就是说一次"决策"在物理层是 1–8 秒的连续运动，**推理层的 0.27 Hz 与伺服层的 20–25 Hz 差近 100 倍**——这正是作者在 Limitations 里承认"多轮推理延迟限制快速/接触密集交互"的量化形态。

### 2.2 裁判就挂在动作回包上（本线程最硬的一条）

- `neso/environments/mcp/control.py:574-583`：
  ```python
  task_success = result["task_success"]
  return {"task_success": task_success, "observation": observation,
          **({"feedback": result["feedback"]} if "feedback" in result else {})}
  ```
- 工具 schema 明写（`schemas.py:54-57`）：`"Whether the task's success conditions are satisfied at the end of this operation (final native step). False means the task success conditions are not satisfied, not that execution failed."`
- `get_observation` **不**带判定（`contract_trace.json` 中的 `get_observation_returns_verdict = false`）——要看裁判，必须动一次。
- 成功后再动会报错（`schemas.py` ACTION_ERROR_DESCRIPTION），所以"何时停"有一部分是 harness 替你锁死的。
- RoboDojo 路径额外回传 `pose_reached` / `stop_reason`（`pose_reached|max_steps|stalled|diverging|unsafe_motion|planning_rejected`）/ 以米与度为单位的位姿误差（`feedback_waypoints`）。**越 OOD 的场景，裁判给的信息越多**——这条不对称直接给"跨本体泛化"打折。
- 数据集侧独立复核：1,200 条轨迹里 `rows_with_pose_feedback = 0`，说明 LIBERO 训练回包确实只有 `{task_success, observation}`，与代码一致。

这与论文 §C.3 的"keeping reward-evaluation simulator states hidden"并不矛盾——被藏起来的是**进度值**，而**成败布尔值与位姿误差是公开的**。报告里必须区分这两件事。

### 2.3 其余可核实/可反驳的代码事实

| 事实 | 结论 | 证据 |
| --- | --- | --- |
| Codex 的 coding-agent 系统提示原样进入机器人任务 | 是。数据集每行第 0 条消息即 `"You are a coding agent running in the Codex CLI…"`，正文讲 shell、补丁、AGENTS.md | 数据集 messages（`dataset_scan.py` 抽样的 1,200 行） |
| 成功判据与 LIBERO native 一致 | 是，代码里有强制断言 | `neso/environments/tasks/libero/spatial.py:266` `raise ValueError("Placement predicates disagree with native LIBERO success")` |
| 额外的"碰倒即判负"规则 | 有的，但类别集是 `{wine_bottle, white_yellow_mug, porcelain_mug, moka_pot}`，**不含 Spatial 的黑碗**，因此不构成本文 ID 数字的额外折扣 | `rules/placement.py:16`、`common.py:501`、`backends/libero.py:508-509` |
| 论文的"LIBERO 200 robot actions" | 公开代码里**没有**这个上限；只有 RoboDojo 有 `max_actions = 240` | `outcome.py:15,84,162`、`worker.py:181` |
| 训练代码 | **未开源**。`third_party/slime` 是空 submodule，仓库里没有任何 `train*.py`、GRPO/DAPO 实现、课程采样器、1,500 初始状态生成器 | `contract_trace.json` 的 `files_named_train=[]`、`training_loop_files=[]`、`slime_submodule_populated=false` |
| 10 个 Spatial 任务同族 | 是。10 条指令全部形如 "pick up the black bowl … and place it on the plate"，只差碗的初始位置（between/next to/on/between drawer…） | `trace_contract.py` 抽取的 `spatial_distinct_locations` |
| 评测的失败口径 | 跑挂的 episode 仍进分母 | `rollout/evaluate.py:166` `"success_definition": "Final simulator task_success; CLI errors remain in the denominator"` |

**"1,000 H100-h"只能自报。** 能做的是算术一致性：H20/H100 理论峰值比约 0.1496 → 1,000 H100-h ≈ 6,684 H20-h ≈ 32 卡跑 209 小时（8.7 天），与论文报告的 132 个训练步（30+20+82）量级相符。这是**一致性检查，不是核验**。

---

## 3. 18K 蒸馏语料到底是什么（动作 A）

证据文件：`code/results/dataset_stats.json`、`code/results/dataset_rows.csv`、图 `assets/dataset-corpus.png`；脚本 `code/dataset_scan.py`（走 datasets-server rows API，抽样 1,200 行 / 18,249 行，不下载 45 GB parquet）。

### 3.1 一个物体、一个目标、十种初始摆放

| 项目 | 实测（n=1,200） |
| --- | --- |
| 指令串种类 | 21 条，但**全部**以 "pick up the black bowl…"/"Place the black bowl…" 开头 |
| 任务族构成 | 全任务 1,124（93.7%）／放置子任务 38／抓取子任务 38 |
| 物体 | 只有黑碗（akita_black_bowl）；目标只出现盘子 |
| 场景不均衡 | "top drawer" 场景占全任务样本 3.7%，最多的场景 12.9%（≈3.5 倍差）——与论文"对欠代表场景放宽质量过滤"的说明一致 |
| 提示模板 | 至少 8 种措辞（"You are assigned this robot task:" / "Objective:" / "Goal:" / "Task objective:" / "Your goal is:" / "## Task" / "The configured `robot` MCP server…" / "Connect to the configured MCP server…"） |

**含义**：4B 的 OOD 崩塌不是"蒸馏没学好"，而是**蒸馏语料里根本没有第二种任务**。作者自己也把原因写成了 "future distillation pipelines should incorporate trajectories covering a broader range of domains"，本线程把这句话量化了。

### 3.2 形状与成本

| 指标 | 实测 | 论文自报（Table 5, 27B 评测） |
| --- | --- | --- |
| 每集 assistant 轮数 | 均值 21.1，中位 18，p10–p90 = 11–38 | 42 步（论文未定义 "step"；若它其实是消息数 ≈ 2×决策轮，两者吻合——本线程无法裁决） |
| 每集工具调用 | 均值 20.1，中位 17 | — |
| 每集图像 | 均值 39.4（≈2×工具回包 + init） | — |
| 每轮生成 token | 均值 **262**，中位 215，p10–p90 = 123–430 | 450 |
| 每集生成 token | 均值 **5,928**，中位 3,817，p90 12,909 | 42,001 |

两条必须分清：
1. 我们的 token 数只覆盖**模型自己生成的**（reasoning + 正文 + 工具名/参数），用 Neso-27B 自己的 `tokenizer.json` 精确切词，不含 prompt、图像 token 与工具回包。所以它是下界，不能直接和 42,001 对撞。
2. Table 5 的 "Tokens/traj" 自相矛盾：450 × 42 = 18,900 ≠ 42,001。**该列只能是"逐轮重复处理的累计上下文"**，不是生成长度。这一点论文没解释。

可比的只有"每轮生成"：语料均值 262 vs 评测 450，**蒸馏语料的每轮生成量比论文给出的评测画像低约四成**——与语料筛选规则（"favor trajectories with steady progress"、"discard … excessive regressions"）方向一致，但也意味着 4B 学到的是"过滤后的成功行为分布"，不是 RL 时的真实分布。

### 3.3 停止与回退：模型自己判断，还是裁判通知？

| 指标 | 实测 |
| --- | --- |
| 含 `task_success: true` 的轨迹 | 1,200 / 1,200（100%） |
| 最后一次 true 之后还剩几轮 | 1 轮：754（62.8%）；2 轮：444（37.0%）；3 轮：2 |
| 成功之后还发工具调用 | 446 条（37.2%），均值 0.37 次/条 → 被 harness 以 MCP 错误挡回 |
| 成功从 true 掉回 false | **0**（结构上不可能：成功后再动即报错） |
| 至少合爪一次 | 全任务样本 1,124/1,124；均值 1.97 次合爪 |
| 合爪 ≥2 次（抓-掉-重抓） | 569 条（47.4%）；≥3 次 281 条（23.4%） |
| 全任务样本零合爪 | **0**（16 条零合爪全是"已持碗"的放置子任务） |

三条判断：
1. **停止不是学出来的判断，而是被宣布的**：1,200 条里有 1,198 条（99.8%）在 `task_success=true` 之后 1–2 轮内结束；37.2% 还想再动一次，被 harness 挡回。所以 Figure 7(b) 的"self-reflection"叙事有相当部分是"读到裁判的翻转再解释"。
2. **"掉一次真扣分"在数据里看不到**：语料只有成功轨迹，而成功后 harness 禁止继续动作，因此 `true→false` 的样本结构性为 0。机制有效性只能靠图 3B 的示意与 Stage 3 的收益数字，本线程无法独立证实。
3. **抓取是真的**：全任务成功率样本里没有一条是"零合爪推过去"，47.4% 还经历过至少一次重抓。这一条**反驳**了"只学会推碗"的怀疑。

---

## 4. 坐标：直接前作与横向邻里

### 4.1 PEAR（arXiv:2611.18562，`papers/robotics/pear-2611.18562.md`）— 直接前作

| | PEAR | Neso |
| --- | --- | --- |
| 接口 | 无 harness：系统提示写死 JSON 位姿增量，模型直接输出 | Codex CLI + 6 个 MCP 工具，模型输出工具调用 |
| 训练 suite | LIBERO Goal+Spatial+Object → 四套件 → 两个 RoboDojo 任务 | **只有** LIBERO-Spatial（1,500 实例） |
| LIBERO 成绩 | 2,000 集（40 任务×50）**74.4%** | 10 任务 **70.6%**（分母未印，见 §5.1） |
| 零样本 RoboDojo general_pickup | 39.9%（163–200 集/任务） | 60.0%（分母未印） |
| 真机 | 18/30（YAM 双臂） | 12/40（OpenArm） |
| 算力 | **≈50,000 H100-h** | **≈1,000 H100-h** |

结论：Neso 在**同族 10 个任务**上的成绩没有超过前作在 40 个任务上的成绩；它真正推进的是**算力下降约 50 倍 + 单 suite 训练却跨到双机械臂**。PEAR 缺的正是"管上下文的 harness"，Neso 补的正是这个。

### 4.2 ProCredit（arXiv:2609.27532）— 奖励机制的直系前作

- 建模：数字 agent（AppWorld），把任务验收检查每步重跑，"通过比例"当进度，ΔΦ 当步奖励，两级优势（跨轨迹 + 轨迹内）。
- Neso 继承：式(2)(3)(4) 与其式(4)(5)(9) 同构——`A_{i,t} = A_i^traj + λ·A_turn`，turn 优势用 pooled return 归一化。
- Neso 改动：把"二分检查通过率"换成**连续几何信用**（接近距离、接触、抬升高度、放置偏移），因此引入了可调权重与容差；再加课程与退火。
- **立场相反之处**：ProCredit 的消融说"只把最终进度加进轨迹分没有增益，增益来自把进度记在发生的那一步"；Neso 的 Stage 3 恰恰删掉步级项、只留轨迹级 + 峰值进度。两篇对"步级信用该不该留到最后"结论相反，而 Neso **没有做这个消融**——这是可以直接指出的空白。

### 4.3 KARD（arXiv:2612.01893，`papers/robotics/kard-2612.01893.md`）— 横向邻里

冻结 VLM + 写 Python 程序调工具 + active wrist view + 双视图三角化 + 步数预算 + 跨集 skill 自进化，**不做任何权重更新**：RoboDojo 上 GPT-6 Astra 拿 87.60/100（270 集，5 集/任务变体），Qwen3.8-Flash-Next 从 31.4 → 36.8 分。

对照价值有两层：
1. Neso 自己的表 4 就是同一件事的内部证据：**同一个 checkpoint 挂上深度/标定插件，RoboDojo 平均成功率 11.7% → 31.7%（+20.0 pp）**，而 RL 后训练带来的 OOD 增益是 8.9% → 25.1%（+16.2 pp）。**在 OOD 轴上，harness 几何比权重更新更值钱。**
2. KARD 说明"不更新权重也能跨本体/跨仿真器"，所以 Neso 的跨本体成绩不能全部记在 RL 账上。

### 4.4 π0.5 一行的出处（不单独读，但必须标注）

表 1 的 π0.5 没有一条是作者自己跑的：Spatial 98.2 来自 openpi 仓库，Plus 来自 Yan et al.，PRO 是 Zhou et al. 四套件均值再拆回单套件（这条链路 PEAR 写得更清楚）。GPT-6 Astra 一行带 †，来自 PEAR。**所以表 1 是异源拼接，不是同协议复跑。**

---

## 5. 数字审计

证据文件：`code/results/paper_numbers.json`、`code/results/denominators.json`（脚本 `code/denominator_recon.py`）、图 `assets/id-ood-tradeoff.png`。

### 5.1 表 1 的分母

论文一处都没印 episode 数。用"百分数必须是 k/N"反推（N ∈ [50,2000]）：

- **Neso 自己的格子**：12 个格子里 11 个与 N=500（10 任务 × 50 初始态）相容；唯一例外是 **LIBERO-Goal-Plus 26.5%**（500 上无法取整，最小可行 N=68）。
- **借来的基线格子**：Fast-WAM 的 71.3 / 46.7 / 94.7、π0.5 的 77.7、DeepSeek 的 10.1 / 14.5 都与 N=500 不相容——**这是"异源拼接"的算术证据**，不是我们的猜测。

### 5.2 RoboDojo 的 25.1% 不是官方口径

RoboDojo 官方（arXiv:2607.04434 §5）是"42 任务 / 5 个能力维度 / 每任务 50 集 / **总体 = 五维均值**"。Neso 报的是三个手挑任务的算术均值：`(11.3 + 60.0 + 4.0)/3 = 25.1`。而 `general_pickup` 属于 **Open** 维度——官方排行榜在该维度最好的 π0.5 只有 1.67%。三个格子都没有分母。

### 5.3 效率数字

1,000 H100-h vs PEAR 的 50,000 H100-h：两者训练范围不同（Neso 一个 suite/132 步、medium effort、42 轮/集；PEAR 四套件+RoboDojo/340 步、xhigh effort、19.7 轮/集、94k token/集）。**50 倍差是真实的量级差，但不是同一工作量下的效率比。** 论文自己做的 GRPO/DAPO 对比（图 8）才是同预算对比，而那条曲线只能自报。

### 5.4 真机：30% 不能叫"零样本真机泛化成功"

| 任务 | Neso-27B | GPT-6 Astra | Qwen3.8-27B |
| --- | --- | --- | --- |
| bowl stacking | 5/10 | 2/5 | 0/5 |
| object lifting | 2/10 | 2/5 | 0/5 |
| category matching | 3/10 | 3/5 | 0/5 |
| container selection | 2/10 | 3/5 | 0/5 |
| 合计 | **12/40 = 30%**（95% CI 16.6–46.5） | **10/20 = 50%**（95% CI 27.2–72.8） | 0/20 |

三条必须在报告里写明：**trial 数不同（10 vs 5）**；**四个任务由作者选定**；**没有盲评、没有多站点**（progress 只报到 5% 的整数刻度）。两个区间的重叠意味着"整体低于 GPT-6"这个判断在统计上不成立；能说的只有"在 40 次试验里完成了 12 次，基座 0/20"。

### 5.5 4B 与 27B：ID 平价、OOD 崩塌（图 `assets/id-ood-tradeoff.png`）

- **ID**：71.6 vs 70.6，差 1 pp；若 N=500，就是 358 vs 353 集。**这不是"匹配"，是"打平"**，且无误差棒。
- **同族扰动**：Plus 63.6 vs 67.8（4B 低 4.2）、PRO 59.2 vs 68.2（低 9.0）——4B 从"稳健"变成"掉 12.4 pp"（论文 README 自己给了 PRO drop 12.4 pp vs 27B 的 2.4 pp）。
- **OOD**：Goal 26.6 vs 30.4；Enhance L3 20 vs 36；**RoboDojo pickup 8.7 vs 60.0**、三任务均值 2.9 vs 25.1。跨本体上 27B 领先 4B 约 7–9 倍。

所以"4B even reaches 71.6%"隐去的是：9 个格子里它只有 1 个反超（Enhance L2，68 vs 64）、1 个打平（ID），其余 7 个落后；而它省下的推理开销是真的（21,564 vs 42,001 token/集、25 vs 42 步）。

---

## 6. 4B 首轮探针（动作 C）

**问题**：基座 Qwen 的 0.2% 是"工具格式没学会"还是"控制做不了"？

**已做**：从 Neso-18K 取 7 条真实首轮（system + 任务 + `init` 工具调用 + 带两张 256×256 视图的工具回包），用各自 tokenizer 的 chat template（含 tools schema）喂 `molinx-ai/Neso-4B` 与裸 `Qwen/Qwen3.5-4B`，贪婪解码 320 token，统计"是否产出合法的机器人工具调用"。

**结果：不可用，记 blocker。** 具体卡点：
1. Colab 控制面本次不稳定：`--gpu L4`/`A100` 的 assign 接口返回 503，最终只拿到 T4；T4 无原生 bf16，只能 fp16 跑混合线性注意力模型，数值保真度存疑。
2. 探针在 T4 上跑到第 5/7 条时，`colab exec` 的 runtime 代理反复 `SSL: UNEXPECTED_EOF`，`/content/probe_result.json` 既未写出也无法下载。
3. 已捕获的 5 条 **`Neso-4B` 全部 protocol_ok=False**，但**不能当作结论**：我重建的 tools schema 是从代码里手工精简的（缺 `robot://environment` 资源、缺自动生成的详细描述），与训练时的 schema 不同分布；在这个前提下，"格式失败"与"我的重建失真"无法区分。**按"宁可记 blocker 也不交假证据"的原则，这条结果不作为证据使用。**

**怎么才算做完**：用仓库自带的 MCP server 生成真实 schema（`neso/environments/mcp/schemas.py` 的 `action_input_schemas` + `observations` 定义），在 bf16 可用的卡（A100/L4）上重跑，并且先验证"同一 prompt 下 Neso-4B 能给出与数据集中相邻轮次同量级的动作"，再比较两个模型。脚本已就位（`code/probe_first_turn.py`，bundle 由 `code/build_probe_bundle.py` 从数据集重建）。

**一个不需要 GPU 的旁证**：论文自己报的基座 Qwen3.8-27B 是 **0.2% 而不是 0.0%**（若分母为推断的 500，就是 1 次成功）。若工具格式整体不可解析，成功数不可能非零；所以"0.2% 完全等于格式失败"这个假设本身与数据不符，更可能是"工具调用能用，但动作几乎从不成功"。这条推理不依赖我们的探针。

---

## 7. 证据边界

| 结论 | 来源 | 强度 |
| --- | --- | --- |
| 动作回包携带 `task_success` 真值；RoboDojo 另带位姿误差 | 公开代码 + 公开数据 | **独立核验** |
| 成功判据 = LIBERO native（含代码断言） | 公开代码 | **独立核验** |
| 一次决策 = 75+5 个 20 Hz 控制步；闭环 ≈0.27 Hz | 公开代码 + 算术 | **独立核验** |
| 10 个 Spatial 任务同族、只有初始位置不同 | 公开代码 + 论文 | **独立核验** |
| 蒸馏语料单物体单目标（1,124/1,200 全任务，全部黑碗） | 公开数据集抽样 | **独立核验（抽样）** |
| 停止延迟 1–2 轮、37.2% 成功后仍发调用 | 公开数据集抽样 | **独立核验（抽样）** |
| 全任务成功样本 100% 至少合爪一次 | 公开数据集抽样 | **独立核验（抽样）** |
| 所有成功率与分母 | 论文 | **只能自报**（表 1 无 N；RoboDojo 三格无 N） |
| π0.5 / GPT-6 基线行 | 二次引用 | **只能自报（异源）** |
| 1,000 H100-h、"比 GRPO/DAPO 省一半" | 论文 | **只能自报**（训练代码未开源） |
| 真机 12/40 | 论文 | **只能自报**（无协议、无盲评、分母不等） |
| 进度奖励是否被刷、"掉一次扣分"是否真的发生 | — | **结构性不可观测**（语料只有成功轨迹，成功后禁止动作） |

**硬 blocker**：仓库不含 RL 训练代码（`third_party/slime` 空 submodule、无 `train*.py`），因此训练配方、课程采样、1,500 初始状态、GRPO/DAPO 对照曲线都无法复跑；本机 GPU 不可用（NVML 620.70 驱动/库不匹配）。

---

## 8. 重跑

```bash
# 一次性准备（缓存放被忽略的 workspace/code/，不进运行包）
mkdir -p workspace/code/_cache
curl -sL -o workspace/code/_cache/tokenizer.json \
  https://huggingface.co/molinx-ai/Neso-27B/resolve/main/tokenizer.json

cd runs/2026-12-04-embodiverse-neso/neso-2612.02557/code

# 动作 A：数据集解剖（首次约 5 分钟，之后走本地缓存）
uv run --with requests --with tokenizers --no-project python dataset_scan.py \
  --windows 30 --window 40 \
  --cache-dir ../../../../code/_cache/neso_rows \
  --tokenizer ../../../../code/_cache/tokenizer.json \
  --out results/dataset_stats.json --csv results/dataset_rows.csv

# 动作 B：源码事实抽取 + 闭环时序 + 表格重算
python trace_contract.py --repo ../../../../code/Neso --json results/contract_trace.json
python closed_loop_timing.py --json results/timing.json
uv run --with scipy --no-project python denominator_recon.py --json results/denominators.json

# 图（需要 matplotlib）
uv run --with matplotlib --with numpy --no-project python make_figures.py
uv run --with matplotlib --with numpy --no-project python episode_trace.py \
  --cache ../../../../code/_cache/neso_rows --id sft-000001 \
  --out ../../assets/episode-trace.png --json results/episode_trace.json

# 动作 C（可选，需要单卡 GPU，结果为 blocker 见 §6）
python build_probe_bundle.py            # 从数据集缓存重建 bundle（必须在跑探针前现做：签名 URL 会过期，且不入库）
colab new -s neso-probe --gpu A100 && colab install -s neso-probe "transformers>=5.26" pillow requests
colab exec -s neso-probe -f probe_first_turn.py --timeout 0
```

数据来源与版本：论文 arXiv 2612.02557（2026-12-03）；仓库 `github.com/molinx-ai/Neso`（浅克隆 2026-12-04）；数据集 `molinx-ai/Neso-18K`（sha `68c367810eb45a50b61722440dd9f293f9b1e8f2`，18,249 行 / 45.2 GB / 191 shard）；权重 `molinx-ai/Neso-4B`、`molinx-ai/Neso-27B`（tokenizer 与 config 用于本线程的切词与结构核对）。

---

## 九、机制走查：一个 episode 长什么样

选中的是数据集第一条 `sft-000001`（"pick up the black bowl on the ramekin and place it on the plate"）：34 个 assistant 轮、33 次工具调用、3 次合爪、2 次失败的释放，最后在第 33 次调用上成功。它把"一轮的形状""失败的代价""裁判的位置"三件事一次性演完了。原始逐轮记录在 `code/results/episode_trace.json`，图在 `runs/2026-12-04-embodiverse-neso/assets/episode-trace.png`。

### 9.1 一轮长什么样

一条轨迹的骨架只有五种消息：`system`（19,275 字符，就是 Codex 的 coding-agent 提示，讲 shell、补丁、AGENTS.md，一个字没改）→ `user`（`"You are assigned this robot task:\npick up the black bowl on the ramekin and place it on the plate\n\nUse the tools provided by the configured MCP server robot…"`）→ `assistant` 发 `init{}` → `tool` 回 `{environment_info, observation}`（两张 256×256 图 + `eef_position`/`eef_rotation_deg`/`gripper`）→ 之后每一轮都是 `assistant`（reasoning + 一条工具调用）换 `tool`（新图 + 新位姿 + `task_success`）。第一轮观测给的是 `eef_position=[0.433, -0.007, 0.286]`、`gripper=0.077`（张开）。

关键几轮（引号里是模型的原话，不是我的转述）：

1. **第 2 轮**：`move_to {"eef_position":[0.45,0.15,0.25]}`，理由 "I need to identify the objects in the scene. From the main camera: there's a black bowl on top of a ramekin…"。回包 `task_success=false`，位姿精确落在 `[0.45,0.15,0.25]`。
2. **第 6、10 轮**：逐级下探到 z=0.08、再命令 z=0.030。第 10 轮回包的**实测**是 z=0.042——差 12 mm。模型的 reasoning 读出来了："The movement stopped at z=0.042 (probably because it hit the bowl or the table)."
3. **第 11 轮**：`set_gripper{"gripper":"close"}`，回包 `gripper=0.013`（合爪到位）。下一轮把 z 提到 0.22，`gripper=0.004`——夹持保持。
4. **第 19 轮**：`set_gripper{"gripper":"open"}`，在 z=0.024 处松手。第 20 轮抬起后模型自己看出问题："Now I can see clearly: in the wrist view, the plate is in the center, and the black bowl is below it"，正文写 "The bowl landed on the table beside the plate, not on it. Picking it up again."
5. **第 21–23 轮**：重抓（命令 z=0.010，实测 0.023，又被碗挡住）→ 合爪。**这是第一次"抓-掉-重抓"闭环**。
6. **第 24–27 轮**：搬运、第二次松手，仍然没进盘子；第二次重抓。
7. **第 30–32 轮**：再次下放；第 33 轮回包 `task_success=true`。
8. **第 34 轮**（无工具调用）："task_success is now true. The bowl is on the plate… I could open the gripper to release the bowl, but since the success condition has already been met, any further action would result in an error."

注意两件事：整个过程模型**从没拿到进度值**，只拿到 `task_success` 布尔与自己的位姿反馈；而它**最后没有松手**——判据是"碗在盘子上"，不是"放好并释放"，所以这次成功是在夹持状态下宣布的。

![一条成功轨迹的实测状态](../../assets/episode-trace.png)
*图：`sft-000001` 的逐轮实测。实线是回包里的 `eef_position[2]`，虚线是 `gripper`（0.079 m 全开 → 0.004 m 夹紧）；底部条带是每个回包的 `task_success`。五段阴影把两次搬运与三次尝试分开，可见两次"松手即失败"与最后"未松手即成功"。*

### 9.2 progress reward 在这条轨迹上怎么走

四段权重 0.2/0.2/0.2/0.4 不是四个独立计分器，而是一张有依赖的图（`tasks/libero/common.py`）：reach 的信用一旦被下游证据认证就**直接按满分计入**（`credit_if=Any(Ref(grasp,"eligible"), …)`，认证时用 `certified_progress` 默认 1.0，而不是当时的接近度）；lift 一旦"抬升 5 cm 且脱离非机器人支撑"就把 `lift_earned` 记在账上（`adjust_credit=lambda s,_,c: s.facts.get(lift_earned, c)`）；grasp 是**二值**的（接触/不接触）。三者的差别决定了失误的代价落在哪里：二值的会整块掉，认证的会因为证据中断而退回，显式记下的不会掉。

于是这条轨迹的进度账是：接近段 0→0.2 缓慢爬升 → 合爪：grasp 由 0 变 1（+0.2），reach 同时被认证为满分 → 抬升 +0.2 → 搬运时放置接近度往上走 → **第 19 轮松手（第 27 轮再犯一次）**：grasp 立刻归零（−0.2），reach 的认证条件（承载证据）随之中断、退回原始接近度（钳口停在盘子上方、离碗沿很远，≈0，最多再 −0.2），place 的 0.4 也随距离回退——**所以掉一次的真实账面损失在 −0.2 到 −0.8 之间，取决于松手瞬间的几何**；唯一不回退的是 lift（`lift_earned` 被显式写进状态，是这段代码里唯一的里程碑）。接下来重抓：grasp +0.2、reach 立刻重新认证，最终 `p=1`。**总账守恒**的意思是：这一串加减最后必须回到 1.0，机制不允许"只涨不跌"。密集信号之所以有用，就在于这两次松手造成的回退都在**发生的那一轮**被记账，而不是等到最后才知道整集失败；它的缝在于：grasp 是接触二值、placement 是 3 cm/15 cm 的解析形状函数，模型学到的是"贴着这套几何阈值做动作"，阈值之外的真实失败（比如碗斜着卡在盘沿）不一定被扣分。另外必须点明：论文图 3B 给的 +0.15/+0.30/−0.25/+0.30 是**示意图**，在这套认证规则下逐项还原不出来（掉一次通常会比 −0.25 更疼）；能核对的是结构——grasp 二值、reach 随承载证据认证与失效、lift 显式保留、place 平滑，四者的权重 0.2/0.2/0.2/0.4 与代码一致。

Stage 3 对同一条轨迹的改动有两点。其一，去掉 turn-level 优势后，34 轮里的"漂亮重抓"和"草率松手"共享同一个轨迹优势，信用变粗。其二，轨迹奖励从"最终进度"换成"峰值进度"：这条轨迹本来 p=1、两者相同；但对一条**曾经到过 0.9 又掉下去**的失败轨迹，峰值口径会给它记功，最终口径不会。这就是"后期只留结果、但允许记住曾经多近"的含义。

### 9.3 一次 move_to 怎么变成物理运动

第 2 轮那条 `move_to [0.45,0.15,0.25]` 起点是 init 观测的 `[0.433,-0.007,0.286]`，位移 0.162 m，按 `control.py:52-90` 的 quintic 公式（0.1 m/s、0.2 m/s²）算得时长 3.04 s，在 20 Hz 上展开成 **61 个参考步 + 5 步保持 = 66 个控制步**。整条轨迹的单次调用在 20–87 步之间，最长的是第 7 轮那次 0.217 m 的横移（4.07 s、87 步）。这些步里没有避障：第 10 轮命令 z=0.030 而实测停在 0.042、第 22 轮命令 z=0.010 而实测 0.023，都是**直线插值撞上物体后由物理挡住**，harness 不重试、不绕行——绕行是模型自己的责任（论文附录 B.2 那句 "choosing collision-free intermediate waypoints remains the policy's responsibility" 在这里落地）。IK 拒绝重试只发生在 RoboDojo 的 `feedback_waypoints` 路径，LIBERO 这条轨迹上一次都没有。

### 9.4 4B 蒸馏学的是什么

SFT 的损失只覆盖 assistant 自己产出的 token（reasoning、正文、工具名与参数），观测不进损失——所以 4B 学的不是"怎么看图"，而是"在这套 prompt 与工具接口下，一个成功 episode 长什么样"：先看哪、往哪移、什么时候合爪、看到 `task_success` 翻真就停。这条轨迹正是那个模板的一个样本，而抽样的 1,200 条语料全部是同一个碗、同一个盘子、十种摆放。于是 4B 的 ID 能力（71.6%）是"把这套形状学得更短更快"（200 token/步、25 步/集，对比 27B 的 450/42），OOD 崩塌则是模板里根本没有第二种物体可供迁移——它没有可外推的东西，不是外推失败。这也解释了为什么给同一 checkpoint 挂几何插件能把 RoboDojo 从 11.7% 抬到 31.7%：补的是"看"的那一半，而蒸馏从来没教过那一半。
