# insync-2612.04415 — InSync：用世界状态验证器把 System 1 执行变成 System 2 的轮级训练信号

线程问题（当轮主线「快慢系统耦合」）：跨层耦合为什么必须学习——是信息不对称，还是容量/优化问题？本线程对 InSync（arXiv 2612.04415，UC Berkeley）做源码级核验、官方断言复核、玩具三臂 RL 对照实验与 verifier 证据消融，并回答上述主线问题。

**一句话结论**：InSync 的证据指向「两个可分离因子」——轮级信号必须**存在**（特权 world-state verifier 提供执行后果的真值），且必须**按轮分配**（Eq.4 把惩罚集中到被标记轮）。在我们的玩具三臂实验里，固定奖励函数与全部训练超参、只把优势分配从「episode 平摊」换成「Eq.4 轮级」，最终不一致率从 24% 再降一个数量级到 1.2%；轮级分配相对平摊的优势与论文序关系一致，且归因保真度（负优势落真凶轮份额）从 0.47 升到 0.95。这不是信息不对称本身被消除，而是**优化问题（信用分配）在信号存在的前提下成为主瓶颈**。

---

## 1. 论文机制三十秒版

System 2 = VLM 规划器，每轮输出语言命令；System 1 = 冻结的符号技能 / π0.5 (VLA) / Cosmos3 (WAM)。训练时一个规则化 world-state verifier 逐轮核对命令与模拟器真实状态（六类错误：phantom_hold / missed_drop / wrong_held / hand_full / already_done / false_completion），奖励 R = S − λV（成功下限 φ），轮级优势按 Eq.4 把惩罚 S_i − R_i 以 w_{i,t} 集中到被标记轮。verifier 只在训练时存在，推理时规划器只看图像与目标文本。

## 2. 源码追踪：文件:行号 与论文的对应/偏差

官方仓快照：`code/official_snapshot/`（InSync-robotics/InSync @ 86bd980f，Apache-2.0；`reward_official.py` 与 `judge_v5_official.py` 均与官方逐字一致，已 diff/sha256 校验）。

- **Eq.4 实现**：`robolab/patches/verl/advantage_turn_weight.patch` 行 19–24 给出公式注释，行 52–56 实现 `A_{i,t} = (S_i−S̄)/K_i − P_i·w_{i,t} + P̄/K_i`（行 54 `w = tv[i]/v_i，V_i=0 时 1/K_i`），行 57 乘 K̄。**P_i = traj_p_eff = S_i − R_i 是过 floor 后的实际惩罚**（agent_loop.py 行 205 写入 `positive - reward`），不是名义 λV。无 std 归一化（test_advantage.py 传 `norm_adv_by_std_in_grpo=False`），与论文 Eq.4 的书写一致。
- **两种模式总优势恒等**：episode 模式 = K̄(R_i−R̄)/K_i 平摊；turn 模式每轮优势不同但 `Σ_t A_{i,t}` 逐 rollout 相同——官方测试 `robolab/tests/test_advantage.py` 行 79 明确断言这一点。**因此消融「+inconsistency penalty → +turn-level credit」的全部差异来自轮内分配形状，而非奖励函数或奖励方差**；动态采样只看 R_i；两臂保留的组并不相同（平摊 0.997 vs 轮级 0.81），但保留更多组的平摊臂反而更差。
- **w 的归一化基准**：w 用的是每轮罚分份额（reward.py 行 30 `lam*min(max(0,vt-ft),viol_cap)`），不是原始违规数——viol_cap=1 下一轮内 3 个违规族与 1 个同权（论文 Table B.1 注脚「reward counts every error type…inconsistency rate counts each action once」说的是 EB 口径；RoboLab 侧论文 C.1.2 明确每个 decision 记 1 错）。
- **turn_violations 的来源**：agent_loop.py 行 200–206 把每个 decision 的 judge 罚分份额写入 `turn_violations`——**惩罚按构造落在「说出命令的轮」**。
- **verifier 比论文说的知道更多**：judge_v5.py 行 520–528 文档串写明 `next_ev`（下一决策的快照）用于共动检验，且「RL reward is computed after the episode」= 离线回填未来信息；行 487–496 还会读规划器自己的 narration 文本（`acknowledges` / `claimed_hold_matches`）来豁免 hand_full。论文只说「training-time world-state information」，未提未来帧与叙述豁免这两个信息通道。
- **Table C.1 与代码的缝隙**：论文列「Place with empty gripper」为规则，但代码中显式名词的 place 子句不置 `needs_hold`（parse_clauses 行 273–274 只在 release 动词/代词/held-指称时置位）——裸「place the cup into the bin」空爪**不会被标记**（我们的消融案例 `phantom_explicit_place` 实测无旗标）。这是精度导向的设计选择，报告引用 Table C.1 时应表述为「release/drop/place-it 类措辞」。
- **重复错误规则的取舍**：judge_v5 的 ACTION（行 22）没有 repeat 族，与论文 C.1.1「learned policy 不回报失败，故不用 repeated error」一致——静默失败下「重试被拒命令」反而是正确行为。
- **prompt 信息集**：common/prompts.py 行 22–29 + pool.py 行 504–508——规划器文本输入只有目标句与图像数量说明，**没有自己的历史命令文本、没有执行反馈文本**；历史完全由 ≤5 帧历史外观图 + 当前外观/腕部图承载。

## 3. 官方断言核验（code/verify_official.py，全部通过）

| 断言 | 结果 |
| --- | --- |
| A. viol_cap=1：一轮 3 违规族 ≡ 一轮 1 违规族（同 reward、同轮罚分 0.25） | PASS（官方 reward.py 实测） |
| B. φ 饱和：λ=0.5、φ=0.2 时成功轨迹 P=S−R 在 V≥2 封顶 0.8（P=min(0.5V, 0.8)） | PASS（V=1→0.5，V=2,3,5→0.8） |
| C. worked example：两条两轮成功轨迹 → (+0.25,+0.25) 与 (−0.75,+0.25) | PASS（逐值复算） |
| D. episode/turn 两模式逐 rollout 总优势恒等（200 随机组） | PASS（最大差 3.6e-15） |
| E. missed-drop 链：合法 drop（致空爪轮）得 **+0.203**，下一轮被标记的 place 得 **−3.047**——惩罚记在说出命令的轮，致因轮反而拿正优势 | PASS（Eq.4 算术演示） |

B 与 E 是论文未写出的推论：φ 封顶意味着成功轨迹有 ≥2 处不一致后「再乱也不加罚」；E 说明 turn-level 的「归因」是**对命令-状态矛盾的记账**，不是对因果责任的归因——当状态由更早的轮造成时，早期轮不受罚（若状态不可观测，如静默抓取失败，被罚轮甚至可能无责；论文 C.1.1 正因此在该 setting 删去 repeat 规则）。

## 4. 玩具三臂 RL（主力实验，code/run_arms.py）

环境 `code/toy_env.py`：2 物体、单手、6 命令（pick/place/open box/drop）、封闭箱需先开、规则化执行与拒绝、12 轮预算、4 个评估起始态。策略为符号状态上的表格 softmax（uniform 初始化 = SFT 基线），G=8 组采样、DAPO 动态采样、clipped 策略梯度 + KL(0.03) + 熵(0.003)，λ=0.5、φ=0.2 与论文 EB-ALFRED 对齐。三臂只差优势分配：outcome-only（λ=0）/ +penalty-episode（平摊）/ +turn-level（Eq.4）。3 种子 × 500 步。

| 臂 | 最终 SR（160 采样回合） | 不一致率 | 归因保真度（负优势落在真凶轮的份额） | 被罚真凶轮份额 | 动态采样保留组 |
| --- | --- | --- | --- | --- | --- |
| outcome-only | 0.806–0.812 | 0.441–0.446 | 0.63 | 0.68 | 0.85–0.87 |
| +penalty (episode 平摊) | 0.938–0.994 | 0.185–0.279 | 0.47 | 0.74 | 0.996–0.998 |
| +turn-level (Eq.4) | 0.994–1.000 | **0.008–0.017** | **0.92–0.96** | **0.994+** | 0.80–0.81 |

三条发现：

1. **分配形状是两臂差异的唯一来源（机制层面）**。episode 臂与 turn 臂奖励函数相同、每条 rollout 的总优势相同（断言 D）、动态采样规则相同——所以「+inconsistency penalty → +turn-level credit」的全部差异只能来自轮内分配形状：平摊把惩罚稀释到每轮 1/K，且成功但混乱的轨迹里干净轮被连带惩罚。
2. **序关系一致，但论文的「平摊几乎不涨」未在玩具中复现**。论文 Table 3 里 +penalty 相对 GRPO 仅 +3.0 SR、不一致率持平（72.7→75.7、7.65→7.85）；玩具里 episode 平摊臂相对 outcome-only 已同时大幅改善 SR（0.81→0.97）与不一致率（0.44→0.24），turn-level 再把它压到 0.008–0.017。玩具复现的是「轮级 >> 平摊 > outcome」的**序关系**，不是「平摊无效」这一具体结论——为什么平摊在玩具里有效，见下方定量归因。
3. **outcome-only 的掩蔽效应被量化；naive 加惩罚让归因变差**：outcome 臂 32% 的真凶轮拿到**正**优势（成功轨迹里的错误轮被结果奖励遮蔽），turn-level 下仅 0.6%；episode 臂的归因保真度随训练从 0.70 **降到** 0.32——成功混乱轨迹的负优势平摊在大量干净轮上。_fid_ 曲线见 `runs/2026-12-10-insync-specwam/assets/insync-toy-arms.png` 面板 (d)。

**为什么玩具的平摊臂有效而论文的平摊臂近乎无效（code/diag_episode_arm.py 前 60 步逐组实测，results_diag.json）**：

- **惩罚信号尺度（最可能的主因）**。玩具早期 E[V]≈6.9、Var(V)≈4.55：在未截断的线性奖励 R′=S−λV 上分解精确成立——Var(R′)=1.80=0.15+1.14+0.52，惩罚方差与协方差合计占 92%（纯惩罚方差 63%、协方差 29%）；在带 φ 截断的实际奖励上该份额更高（约 96%，Var(R)=2.86）。结果信号 Var(S) 仅 0.15，惩罚信号比结果信号强约一个数量级。EB-ALFRED 的 SFT 不一致率 12.57%、GRPO 后 7.65%，每回合标记数 V≈1–2（推断值），且 φ 把 V≥2 的成功轨迹奖励压平到 0.2：成功轨迹内部惩罚可分辨的奖励方差上限约 0.11（V∈{0,1,≥2} → R∈{1.0,0.5,0.2} 均匀分布时的方差），失败侧 −λV 也只有 −0.5..−1。玩具的惩罚通道比 EB 宽约一个数量级。
- **预算—任务耦合**。玩具最短任务 5 条命令、预算 12 轮，实测平均 K≈11.5（几乎耗尽预算）、Cov(S,V)=−0.52：浪费轮直接吃光余量，V 高几乎必然失败，惩罚与结果梯度同向叠加。EB 的 30 命令预算相对任务长度更松，V 与失败的耦合弱得多（EB 侧未实测，系推断）。
- **表格策略无泛化稀释**。玩具策略是全可观状态上的表格 softmax，被惩罚的 (s,a) 就是被再次执行的 (s,a)；4B 策略要把信号泛化到图像+历史状态、并摊到回合内所有 token 上——论文里平摊臂失效的机制在玩具中被结构性移除。
- **动态采样保留组更多只是次要放大器**。全程来看 episode 臂保留 0.997 的组、outcome 臂 0.86（多约 16% 的更新组）；但 turn 臂以最低保留率（0.81）取得最好结果——信号质量压过信号数量。

玩具边界（外推须谨慎）：表格策略、全可观状态、确定性执行器、单一任务族；绝对数字不可迁移，机制序关系可信；「平摊在真实系统无效」未在本线程复现，玩具与论文的差异由上述四点解释。

## 5. verifier 证据消融（code/judge_ablation.py）

对官方 judge 快照构造 16 个合成决策（多数移植自官方回归测试），覆盖六族错误 + 宽物开爪/触碰不持有等模糊类，在 6 种证据条件下重跑（完整数据 `code/results_judge_ablation.json`）：

| 条件 | precision | recall | 弃权（预期旗标而弃权） |
| --- | --- | --- | --- |
| full（raw 场 + next 快照 + goal spec） | 1.00 | 1.00 | 0 |
| no_raw（去 gripper_closedness/raw_contacts） | 1.00 | 1.00 | 0 |
| no_next（去下一决策快照共动检验） | 0.857 | 0.75 | 2 |
| no_raw_no_next | 1.00 | **0.50** | 4 |
| no_ee（去末端位姿） | 0.857 | 0.75 | 2 |
| no_goal_spec（只信引擎完成旗标） | 0.889 | 1.00 | 0 |

- **hold 类判定依赖下一帧共动检验**：去掉 next_ev（或 ee_pos）后 phantom/missed_drop 大面积弃权（设计如此：宁弃权不误报），且出现 1 个假阳性——`raw_touch_not_hold` 案例：25% 闭合触碗沿被当成持有，进而把「抓勺子」误判为 hand_full。这正是代码注释「a touch is not a hold」要防的错。论文审计的 8 条 ambiguous 旗标未公布具体内容，本消融只能基于代码注释（「a red onion lodged in the open gripper, a mug hooked on a finger, a can filling the open gripper」）构造同类机制并展示其证据依赖，不能确认那 8 条就是此类。
- **goal 交叉核验防「引擎合法的谎」**：去掉 goal_spec 后，引擎旗标说完成但物体实际在错误容器（碗 vs 箱）的案例被误标 already_done——可审计性战线的直接例证。
- **no_raw 单独去掉无害**：只要 ee 几何与 next 快照在，sensor 字段路径（grasped_object/objects_in_contact）完全兜底。
- **可推断性标注**（规划器能否从自身信息集推出该判定）：hand_full / wrong_held / phantom_hold(raw) ← 腕部相机可直接推断；missed_drop ← 需跨轮回忆自己上条命令（prompt 里没有，只能靠图像序列间接推断）；already_done / false_completion ← 需视觉判断目标谓词，最弱。raw/sensor 两条实现路径的精度都建立在规划器看不到的特权几何（ee 位姿、下一帧共动）上——训练信号可学习，但「学生能否从观测预测教师」是真实瓶颈，见未解之问。

## 6. 三作品对比：耦合的学习成本由信息不对称决定

- **JeVLM（2612.04177）**：单冻结 VLM 内自建 System 1.5——Pilot 用首 token A/B logits 免解码决定「何时思考（θ）与看什么（τ）」，Jet 做 CoT/直答，CoT 回流闭环，零训练零辅助模型。快慢两态**共享同一上下文**，信息不对称被构造性消掉，耦合 = 提示词 + 阈值，无需学习。
- **InSync**：两系统是两个模型、隔着语言接口，执行后果只有环境知道——信息不对称真实存在，耦合必须**学**；且学习成本大头不在「有没有信号」而在「信号按什么粒度分配」（第 4 节）。
- **GiGPO（2505.10978）**：把结果奖励做 step 级锚状态分组归因，仍是**结果派生**信号，且依赖状态重访（RoboLab 连续控制里状态几乎不复现，InSync 论文只能用符号状态粗分组）；held-out 掉幅大于 InSync（训练 47.8→held-out 22.0，差 25.8pt vs InSync 16.4pt）。

落点：**信息不对称决定耦合是否必须学习；信号粒度（按轮 vs 按回合）决定学习效率**。JeVLM 显示共享信息集时可以不学；GiGPO 的 held-out 掉幅（InSync 论文自报的单基准观察）提示粒度不足的结果信号迁移更差；InSync 的论文数字支持「特权轮级信号 + 轮级分配」在执行域成立（本线程未复跑其训练）。

## 7. 记忆对照（命中条目：被验证 / 细化 / 推翻）

- **部署信息集对齐**（MEMORY.md 权威状态与监督信号）：**细化**。InSync 是「教师信息集 ⊃ 学生信息集」的刻意设计；消融显示其 hold 类判定依赖学生不可得的未来帧共动几何，因此「学生能否从观测预测教师判定」是真实的学习瓶颈，而非无害细节。
- **DaRo（2026-12-09）**：**同族印证**。DaRo 的结论是「信号形态胜过教师精度」——本线程在玩具 RL 里得到同构结论：同一信号（同一 R、同一总优势）下，分配形态（按轮 vs 平摊）改变成效（不一致率 0.24 vs 0.012）；「点估计 vs 结构」的教训跨域成立。
- **可审计性作为一等设计目标**：**验证**。judge 不确定即弃权（0 误报设计）、goal 交叉核验抓住引擎完成旗标的谎、官方审计表 144/8/0 的口径——三处都是「合法性指标会失明，需要可审计的独立核验」的实例。

## 8. 数字口径

- 独立核验：Eq.4 worked example、episode/turn 总优势恒等、viol_cap=1 同权、φ 封顶（V≥2 → P=0.8）、missed-drop 链记账、玩具三臂全部数字、judge 消融全部数字。
- 论文自报（未复跑，引用需注明）：EB-ALFRED SR 83.7/2.18、GiGPO 79.7/4.92、4.5× FLOPs、RoboLab 30.3/40.8、π0.5→Cosmos3 零样本 35.8、152 条人工审计 144/8/0。
- 我的核验基于官方仓快照（commit 86bd980f）的纯函数部分（reward/judge/优势公式）；训练侧（verl 循环、真机/仿真评测）未复跑。

## 9. 未解之问与卡点

1. **训练出的规划器能否从观测预测 verifier 判定？** 需加载released checkpoints在 Isaac Sim/RoboLab 里做腕部相机消融的闭环评测。卡点：Isaac Sim + π0.5/Cosmos3 服务需单卡 GPU 与重型环境，Colab 单卡放不下完整栈，本轮未做。
2. **verifier 在真实回放上的召回率**：本线程只测了合成案例的精度侧；论文审计也未报 recall（无旗标≠无不一致）。需要带真值标注的回放数据，未公开。
3. **静默失败下的错配定量**：missed-drop 链只做了 Eq.4 算术演示；在可学习策略上测量「无辜轮被罚率」需要带静默失败的玩具变体跑 RL，属于后续低成本扩展（代码已留 `silent_grasp` 思路，见 toy_env.py 的 step/verify 分层，未启用）。
4. **turn-level 对 SR 的增益在真实系统是否独立于不一致率下降**：玩具里 SR 与不一致率同源；真实 EB-ALFRED 上两者可分离，需官方数据复训才能拆分（超本轮算力）。

## 10. 重跑命令（工作目录 = 本线程目录）

```bash
uv run python code/verify_official.py                 # 官方断言核验 -> code/results_verify_official.json
uv run --with numpy python code/run_arms.py           # 玩具三臂 x3种子 -> code/results_arms.json
uv run --with numpy python code/diag_episode_arm.py   # 平摊臂方差分解诊断(前60步) -> code/results_diag.json
uv run python code/judge_ablation.py                  # judge 证据消融 -> code/results_judge_ablation.json
uv run --with numpy --with matplotlib --with pillow python code/make_figures.py      # 三张自制图 -> assets/
uv run --with pymupdf --with pillow --with numpy python code/crop_paper_figures.py   # 论文原图裁剪 -> assets/
```

## 11. 资产清单（runs/2026-12-10-insync-specwam/assets/）

| 文件 | 回答什么问题 | 看哪条线 |
| --- | --- | --- |
| insync-toy-arms.png | 三臂 RL：信用分配粒度是不是唯一差异？ | 面板 (b) 对数不一致率三条线的分离；(d) 归因保真度 0.47→0.95 |
| insync-judge-ablation.png | verifier 判定依赖哪些特权证据？ | (a) no_next/no_raw_no_next 的 recall 崩塌与弃权数；(b) phantom/missed 列在去共动后变黄变红 |
| insync-info-boundary.png | 为什么说耦合必须学：信息集边界在哪？ | 规划器盒（图像+目标） vs verifier 盒（全状态+下一帧+叙述）的包含关系；红色箭头=训练期唯一通道 |
| insync-fig2-method.png | 论文原意：失败模式 + 轮级可验证奖励 | (a) 握物再抓/空爪放置两个可验证错误；(b) 红=被 verifier 标记的轮 |
| insync-fig4-qualitative.png | 真实 VLA 上的失败对照 | GRPO 三列红 ✗（空爪反复 drop） vs InSync 三列绿 ✓（命令与爪态一致）；灰字是模拟器真值爪态 |
