# ReEmbody（arXiv 2612.11007）深度线程调查记录

线程：`runs/2026-12-09-reembody-daro/reembody-2612.11007/` · 精简聚焦流 · 调查员阶段 B 产出
论文：ReEmbody: Cross-Embodiment Robot Learning via Zero-Shot Data Transfer（PKU DAGroup，2026-12-07）
官方仓：`code/reembody-probe`（DAGroup-PKU/ReEmbody，约 6.2 万行 Python，四阶段管线 + 4 个端到端示例）

## 1. 白板底稿

### 1.1 前人卡在什么具体矛盾

新本体上线时，同任务在其他机器人上的录制数据用不了：动作绑定源机器人的力学与控制接口，观测绑定它的几何与相机。三条旧路各有死穴：

1. **EEF 姿态复制 / 重定向**（MimicGen 一系）：把源末端轨迹按物体坐标系变换后由目标本体 IK 复现。跨构型时接触会断——源机器人抓杯壁的方式在肩距 30cm、六连杆夹爪的 Astribot S1 上未必可行。论文实测 MimicGen-style 迁移在 RoboTwin 2.0 上控制器成功率仅 15.1%（Figure 4）。
2. **真机重放 / 遥操作补采**：在目标机器人上重放或重新采集。需要目标机器人到场，成本随数据量线性增长（论文 Figure 1 称 "Limited by real-robot hours"）。
3. **人类视频路线**（X-Sim 等）：源没有动作标签，需要 RL+物体轨迹 reward 或成对数据，且外观与动作的保真度互相牵制。

### 1.2 本作动了哪一刀

**不迁移动作，迁移「任务关系 + 交互证据」，在目标本体上重新求解执行。** 四个关键件（对应仓库四阶段 `stages/01..04`）：

1. **冻结任务契约**（Real1→Sim1）：任务家族模板 Φ₀ 在控制器生成前固定对象角色、谓词、阈值、事件顺序与终端保持窗口；场景绑定得 Φⱼ=Bind(Φ₀,Sⱼ)。源码 `stages/01_real1_to_sim1/rssr_reconstruct/rssr_task_contracts.py` 模块注释自述 "Frozen task predicates ... independent of the LLM ... a repair cannot redefine its own success"；`evaluate()` 开头用 digest 校验契约与场景未被改（"No rendering, learned thresholds, or optimistic handling of missing state"）。
2. **源回放证据 Eⱼ**（Real1→Sim1）：用源机器人运动学在重建场景里重放源动作，提取抓取/接触/相对时序。证据是提示不是标签："replay evidence Eⱼ does not define the requirements"（§3.1）。
3. **LLM 代理控制器 + 双通道反馈**（Sim1→Sim2）：GPT-6-Luna 按执行 API 契约写出完整 Python 控制器；每轮在 MuJoCo 目标仿真里跑开发布局，回传 C（关系测量：哪个谓词未满足、裕度、事件顺序断点）与 D（物理诊断：接触/臂间隙/限位裕度/跟踪误差）两路反馈，迭代至多 12 轮 × 20 布局。宿主不得替换 LLM 决策（`llm_controller_loop/call_luna.py`："the host must not replace your choices with hand-authored motion logic"）。
4. **独立回放放行 + 目标工作区渲染**（Sim2→Refine→Real2）：放行要求契约满足 + 物理硬约束 + **逐位一致的 logged-command 回放**（`franka_dual_v1/servo.py` `replay()` 对 qpos/qvel/state/objects/接触 trace 做 SHA256，`duo_run.py:878` "replay differs" 即拒）+ learnable 过滤（从未抓取/重复抓取/空闲段/状态-动作冲突，`duo_run.measure()`）。放行轨迹用 Blender Cycles 在从真机照片拟合的工作区渲染成 3 视角 224×224@30fps 观测，配目标动作标签打包 LeRobot v2.1，供 π0.5 微调。

### 1.3 核心判断与代价

- **zero-shot 语义边界**（Q2，详见 §4）：目标本体上不收集任务演示、不做真机试错；LLM 的全部试错发生在与评测布局不相交的仿真开发布局上。"zero-shot" 指目标本体零任务演示，不指无源知识注入——源知识经基线控制器代码、源场景几何、回放证据三条链路进入开发过程。
- **反馈信号是主要增益来源**：Section D 公平对照（共享诊断/预览/过滤器后，Franka Pot）admission 28%→63%、策略 0%→46%，说明差距主要来自 C/D 反馈而非数据量。
- **渲染对齐有余量也有缺口**：对齐靠实测拟合（D455 位姿实测、桌角拟合朝向、轮廓拟合安装点 4.0px rms、颜色校准到真机 sRGB 均值误差 1/255 级，`04_sim2_to_real2/fr3_site_render/make_config_v2.py` 注释），但 Table S2 自报的拟合后 LPIPS 仍达 0.379（Franka）/0.428（S1）——像素级差距不小，78–85% 的真机成功率含有 π0.5 对外观差距的鲁棒性余量。
- **统计口径决定话术强度**（Q1，详见 §3）：论文口径下策略 gap 18.6pp；剔除 RT 零产出格后 15.9pp，再剔 Franka-Pot 后 11.4pp。真机两机器人 pooled 95% Wilson 区间大幅重叠——「Franka 85.0% 优于 S1 78.3%」的机器人间差异在 n=60 下不显著。

## 2. 关键原句（保留原文，带出处）

- "We study this problem as zero-shot data transfer: constructing target-specific training data from source demonstrations without collecting task demonstrations on the target robot."（§1，p.1）
- "ReEmbody binds predefined task-family relation contracts to reconstructed source objects and extracts contact and timing evidence through source replay. These cues guide an LLM agent to develop controllers with target-specific grasps and motions and refine them through measured task and physical feedback."（Abstract）
- "The supplied task-family template Φ₀ fixes object roles, predicates, thresholds, event order, and terminal holding windows before controller generation. Scene binding gives Φⱼ = Bind(Φ₀, Sⱼ) ...; replay evidence Eⱼ does not define the requirements."（§3.1，p.3）
- "Each candidate runs in physics and returns two complementary forms of feedback. Relation measurements identify unmet predicates, their margins, and the time at which the required order breaks. Physical diagnostics report gripper contacts, inter-arm clearance, joint-limit margins, and tracking errors."（§3.2，p.4）
- "Independent replay re-executes logged commands from reset under the same simulator, assets, and evaluator; independence refers to the execution state, not a second physics model."（§3.2，p.5）
- "No task-specific target demonstrations are collected."（§4.1 Evaluation，p.8）
- "The controller acts on measured simulator state, while the policy predicts actions from target observations. We therefore evaluate both stages rather than using controller admission as a proxy for policy performance."（§4.3，p.9）
- "C specifies what relations must hold and when, while D measures whether the target body can realize the attempted interaction within its physical bounds."（§4.4，p.10）
- 源码侧（`llm_controller_loop/build_contexts.py` 真实提示词）："Do not replace data, sample easier layouts, change the robot, move virtual cameras independently, change camera mounts, loosen validators, edit source data, retime a video, or claim predicted success as measured success."

## 3. 核心证据一：Q1 统计口径审计（独立核验）

脚本 `code/q1_stat_audit.py`（纯 Python），结果 `code/q1_stat_audit.json`，图 `../assets/reembody-q1-stat-audit.png`。输入数字逐格抄自论文 Table 1（p.8）、Table 2（p.9）、Figure 4（p.7，从 img-07 放大读出并按四面 Mean 复核通过：Ours 67.7 / RT 50.9 / Expert 32.3 / MimicGen-style 15.1）、附录 B（p.14–15）。区间为 Wilson score 95%（z=1.96；center=(p+z²/2n)/(1+z²/n)，half=z·√(p(1−p)/n+z²/4n²)/(1+z²/n)）。

### 3.1 RT 基线敏感性（RoboTwin 策略成功率均值）

| 口径 | 格数 | RT (%) | ReEmbody (%) | gap (pp) |
| --- | --- | --- | --- | --- |
| A 论文口径（零产出格计 0） | 16 | 33.2 | 51.8 | 18.6 |
| B 剔 3 个 RT 零产出格（ARX-Bin、Piper-Pot、Piper-Bin） | 13 | 40.9 | 56.9 | 15.9 |
| C 再剔 Franka-Pot（RT 有 174 条数据但策略 0 分的真实失败格） | 12 | 44.3 | 55.8 | 11.4 |

依据：附录 B 明确 "the configured RT pipeline supplies 250/250/250/0 usable training episodes on ARX-X5 and 250/250/1/0 on Piper"；"Zeros denote tasks for which this RT pipeline produced no usable training episodes"。控制器层面同口径：A 50.9 vs 67.7（16.8pp）→ B 62.6 vs 75.0（12.4pp）。**解读**：即使最宽松口径 gap 仍有 11.4pp，方向结论稳；但引用 "18.6pp" 时应注明这是 workflow 级口径、含 3 个 RT 管线零产出格。

### 3.2 真机数字的置信区间

| 指标 | 点估计 | 95% Wilson CI |
| --- | --- | --- |
| S1 真机 pooled（47/60） | 78.3% | [66.4%, 86.9%] |
| Franka 真机 pooled（51/60） | 85.0% | [73.9%, 91.9%] |
| S1 单任务（如 Cups 14/20） | 70.0% | [48.1%, 85.4%] |
| Franka Drawer（19/20） | 95.0% | [76.4%, 99.1%] |

两机器人 pooled 区间大幅重叠：**「85.0% vs 78.3%」的机器人间差异在 n=60 下不具统计显著性**；报告应表述为「两台异构真机均达 78–85%」，而非排序。MuJoCo pooled：S1 126/150=84.0%、Franka 135/150=90.0%（区间 [77.3%,89.0%] / [84.2%,93.9%]，仅轻微分离）。

### 3.3 控制器成功率 vs 策略成功率的错位

两级指标不可互替（论文 §4.3 自己声明）。显著错位格（Ours，控制器→策略，|差|≥30pp）：Franka/handover_block 98→22（−76pp）、UR5-WSG/turn_switch 95→53（−42pp）、UR5-WSG/handover_block 99→68（−31pp）、Piper/handover_block 78→41（−37pp）、Franka/turn_switch 96→65（−31pp）、ARX-X5/lift_pot 53→87（+34pp，策略反超）。另注意 ARX-X5 Bin 的 RT 控制器成功率 0%（Figure 4）与 RT 策略 0 分一致，而 Franka Bin RT 控制器 10% 仍有 17% 策略分——控制器放行率低不必然对应策略为零。

### 3.4 Table S2 口径差异

Franka 用 "robot-masked workspace" 打分（掩掉机器人只看工作区），Astribot S1 用 "full frame"（含机器人）——两行 LPIPS/SSIM 不可横向比较；且均为自报 before/after，无第三方基线。LPIPS 0.38–0.43 仍属明显可感知差异。

## 4. 核心证据二：Q2 zero-shot 语义边界审计（代码级核验）

**结论：LLM 仿真内试错 ≠ 目标本体在线试错。** 证据链（文件:行号均可复查）：

1. **试错全部发生在仿真开发布局**：`llm_controller_loop/native_batch.py` 头注释 "Run all 100 exact sources in separate native processes ... failures are retained, never replaced by newly sampled scenes"；论文 §4.1 "12 rounds with 20 development layouts per round ... Development layouts are disjoint from evaluation"。真机上只做 20 摆放/任务的终评，无训练、无在线适应。
2. **审计防线**（`llm_controller_loop/native_trial.py`）：所有输入 SHA256 pin（场景 XML、episode、控制器代码、API request/response）；初始状态与源 episode 逐位比对（qpos/qvel/time，`initial_state_receipt.json`）；禁 retry/禁换源/禁渲染上传（"no_retry=True, no_resampling=True"）；时钟门禁 motion≤18s、full physics≤20s（外加原 2s settle 不计入）；GAZE_PATCHES 静态字面量校验。
3. **放行门禁**（`franka_dual_v1/duo_run.py` `measure()`/`run_one()`）：契约谓词 + 硬约束（关节速度≤2.0rad/s、跟踪误差≤0.3rad、臂间隙、支撑间隙、FR3 v2 位置速度限、V1 裕度 0.05rad）+ learnable 过滤 + **回放逐位一致**（`servo.py` `replay()` SHA256 比对）。S1 侧另有 `03_sim2_refine/s1_refine/` 独立验证门。
4. **源知识注入三链路**（`build_contexts.py` 实证）：(a) 基线控制器代码 `baseline_controller`（从源演示蒸馏的程序）；(b) `actual_rigid_geometry_and_initial_conditions` 源场景几何与初始条件；(c) `source_cases`（100 个源摆放的 variation/options/duration）与回放证据。**没有一条是目标本体上的任务演示或交互**。
5. **成功判据独立于 LLM**：`rssr_task_contracts.py` "a repair cannot redefine its own success"；evaluate() digest 冻结校验。
6. **模型命名差异（如实记录）**：`llm_controller_loop/luna_api.py:20` `MODEL = os.environ.get("REEMBODY_LLM_MODEL", "gpt-5")`，profile 字符串为 "gpt6luna"；论文与提示词称 "GPT-6-Luna"。判断：Luna 是品牌化代理名，实际 provider model 由环境变量决定，公开仓默认值是 gpt-5。报告引用模型名时建议写「论文称 GPT-6-Luna；公开代码默认模型可经环境变量配置」。
7. **人工终审层**：`examples/stack_cups_fr3_ep000/03_sim2_target/admission_receipt.json` 显示 reviewer="root independent physics and actual video review"，checks 含 initial_wrist_aim_before_approach / overhead_then_topdown_grasp / rendered_wrist_visibility，findings 含 1200Hz 几何审查与 30Hz 逐帧可见像素统计——放行不止于自动门禁，还有人工 contact sheet 审查记录。

**代价与边界**：仿真内 240 次 rollout 的开发预算是一次性离线成本；契约只覆盖三个任务家族的谓词结构，新任务类型需要新模板；回放逐位一致依赖 MuJoCo 确定性，这一验证方式不可迁移到非确定性执行环境。

## 5. 核心证据三：Q3 RoboTwin 复现可行性 → 卡点

按 `remote-compute` 评估（浅克隆 `code/robotwin-probe`，官方主仓 robotwin-Platform/RoboTwin，17MB）：

- 依赖重：torch==2.4.1、sapien==3.0.0b1、mplib、open3d==0.18、numpy==1.26.4（ABI 钉死）等，官方自述安装约 20 分钟，另有 XPolicyLab submodule 与 RoboTwin-OD 资产库需另行下载（GB 级）。
- 本机无 GPU/无显示，SAPIEN 渲染评测不可行；Colab T4 虽可安装，但**能验证的只有官方 benchmark 自身行为**。
- 决定性卡点：**ReEmbody 的 RoboTwin 侧工作流未开源**（公开仓只含 real-source 管线）——67.7%（ReEmbody）与 50.9%（RT 基线）都依赖其私有代码生成流程与 GPT-6-Luna API 预算，无法在本线程复现；跑官方专家数据/checker 与 Q1/Q2 的审计问题关系弱。
- **处理**：记卡点，不硬凑。零成本替代已做：实读官方 checker 判分逻辑（如 `envs/lift_pot.py::check_success`：锅高>0.82m、双 TCP 距预设接触点<3cm、朝向与 z 轴点积>0.8）——确认为**终态几何判据**，不含事件顺序与保持窗口；这与 ReEmbody 自家契约（中间事件顺序 + 终端 1s 稳定窗）口径不同，解释了论文在 RoboTwin 侧用官方 checker 作「契约替身」时丢弃了时序维度。

## 6. 直接前作与横向邻里坐标

| 工作 | 与本作关系 | 继承什么 | 改哪一刀 | 依据 |
| --- | --- | --- | --- | --- |
| RoboTwin 2.0（2506.18088） | 直接基线 + 评测床 | LLM 写控制器 + 仿真在环修订 | 任务规格从自然语言换成冻结关系契约；反馈从「执行日志+VLM 诊断」换成逐谓词关系测量+物理诊断；源输入从任务描述换成源演示回放证据 | 已缓存笔记 `papers/robotics/robotwin-2.0-2506.18088.md` + 本作 §4.1 |
| MimicGen（2310.17596） | 被对撞范式 | 数据扩增思想 | 同本体 object-relative 姿态变换 → 跨本体时改为「关系+证据，目标上重新求解」；实测该范式跨本体仅 15.1% | arXiv 摘要核读 + Figure 1/4 |
| X-Sim（2505.07096） | 同属 real2sim2real | 重建→仿真→渲染→真机的骨架 | 源从人类视频换成机器人演示；动作获取从 RL+reward 换成 LLM 控制器；外观从渲染+在线域适应换成校准 Blender 渲染 | 已缓存笔记 `papers/robotics/x-sim-2505.07096.md` |
| PyRUA-DataFarm（2611.05320） | 横向邻里（同团队姊妹线，早一个月） | 认证-生产分离、独立判官、证据 pin 的审计文化 | 源=1 个校准 episode+文字请求（不复用动作），外观=真图条件视频生成模型，主打 $0.80/episode；ReEmbody 源=150 条真机演示的关系结构，外观=实测校准的物理渲染 | 已解析精读 `papers/robotics/datafarm-2611.05320.md` |

DataFarm 对照读出的团队路线分工：外观真实感靠生成模型（DataFarm）vs 靠物理渲染+实测校准（ReEmbody）；任务知识靠文字规格 vs 靠源演示交互结构。两者都把「谁验证数据」当作一等问题。

## 7. 与仓库记忆连线

- **相机外参自标定 × 相机中心动作表示**（`memories/MEMORY.md` 第三战线）：本作的目标工作区渲染=把「相机系与本体构造性解耦」推到数据生产端——头/腕相机全部按目标运动学链渲染，动作保持本体关节系；腕相机注视（gaze patch 绑定物体局部坐标）是「渲染坐标对齐」的具体化。
- **RoboTwin 2.0 数据引擎**（2026-06-25 深挖）：本作直接在其 benchmark 上做对照，RT 基线即其代码生成范式的实现。
- **SnowBall**（2026-12-08 记忆：LLM agent 生成控制器/技能、条件化经验复用）：ReEmbody 的「LLM 代理控制器 + 可复用任务模板」同属该模式；差异在 ReEmbody 把经验固定为「关系契约+回放证据」而非自由文本技能库。
- **B2b 相机系跨本体构造性解耦**（2026-08-21/24）与 `runs/2026-08-21-camvla-calibration/` 的标定判据：可作为报告里讨论「渲染-真机对齐还差什么」的对照背景。

## 8. 资产与重跑

- 图：`../assets/reembody-fig2-pipeline.png`（论文 Figure 2，管线总览，首选）、`../assets/reembody-fig1-one-source-for-all.png`（Figure 1，定位+结果）、`../assets/reembody-q1-stat-audit.png`（Q1 审计图）、`../assets/reembody-cd-feedback-channels.png`（自绘 C/D 双通道教学图）、`../assets/reembody-drawer-contract.png`（自绘抽屉契约几何与时序图）。论文 PDF 页内图（img-01..08）可从论文原文复取。
- 重跑：`python3 code/q1_stat_audit.py`（纯标准库）；`uv run --with matplotlib python code/q1_stat_audit_plot.py`；`uv run --with matplotlib python code/cd_feedback_diagram.py`；`uv run --with matplotlib python code/drawer_contract_diagram.py`。论文全文 `papers/robotics/reembody-2612.11007.md`；官方仓 github.com/DAGroup-PKU/ReEmbody（阶段 B 已克隆逐行核对，克隆随暂存清理，可重新克隆复核）。

## 9. 开放问题与卡点

1. **渲染质量→策略成功的敏感性未知**（卡点：需训练策略，超出本线程算力）：π0.5 在 LPIPS≈0.4 的渲染观测上训练仍达 78–85%，鲁棒性余量有多大、哪些外观因素（材质/光照/机器人外观）贡献最大，论文未测。
2. **RoboTwin 数字无法方法级复现**（卡点：ReEmbody 的 RoboTwin 侧工作流与 RT 基线未开源；环境重且本机无 GPU）：已用官方 checker 判分逻辑阅读 + 统计口径审计部分覆盖。
3. **契约模板的泛化边界**：三个任务家族（套杯/叠块/抽屉）共享「放置-包含-铰接」谓词结构；对更强接触动力学任务（如 DataFarm 覆盖的变形物/带屏物）模板是否够表达，论文未讨论——这是与 DataFarm 对照后最值得追踪的差异。
4. **真机 n=20/任务的小样本**：任务级结论（尤其 14/20 vs 16/20 这类差距）应始终带区间引用（见 §3.2）。
