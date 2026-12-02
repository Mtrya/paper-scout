# CALVIN-MAX（2611.31868）：被改变的从来不是"承诺"，而是"进度"

**白板底稿。** 机器人在执行中被世界打断，这件事已经被 LIBERO-MAX 立住了：十四种策略全部掉点。但它没说清掉的是什么——一次打断同时给了机器人两样东西：一副**已经过期的世界**（场景变了，策略还在按旧观测动），和一段**已经走过的路**（手臂在位、指令走了三分之一、剩下的步数少了）。LIBERO-MAX 只有"无改动"和"改动"两臂，这两样混在一个 Δ 里；它唯一一次"reset 时改 vs 执行中改"的对比，两边的轨迹从一开始就不同（reset 会改变整条路径），所以那不是净对比。

**这一刀。** CALVIN-MAX 加了一条 Pre 臂：指令 k 开始的那一刻，把**与 Mid 完全相同的**改动放进去——同一个最终位姿、同一个参数、同一段此前动作。于是三臂只差一个自由度：改动是"一开始就在"还是"动到一半才来"。等式在这套设计里精确成立：总损失 = 改变世界的代价（Pre−Base）+ 时机的净效应（Mid−Pre）。论文自己点破了后一项的性质：它同时包含"走过的进度"和"剩下的步数"（`papers/robotics/calvin-max-2611.31868.md:230`）。

**为什么有效，代价是什么。** 有效是因为 CALVIN 给的是五连指令链：改动会留在世界里，代价可以跨指令结算；也因为仿真器有特权状态，onset 由几何条件算出，不看结果。代价是同一个设计带来的：能不能施加改动，取决于策略自己走过的 Base 轨迹——物理改动在可达案例里有 19–26% 因为"payload 构造不出来"（目标已被夹住等）而被排除，弱策略（3D Diffuser Actor）有一半案例根本没走到 onset。所以 CALVIN-MAX 的对比天生是**条件对比**，论文在局限性里承认了这一点，但读者容易漏。

**本轮的两条判断**（都不推翻论文，而是把它自己的数据再推一步）：

1. **收益的主载体是"进度"，不是"承诺"。** 丢掉队列（oracle flush）后，六条有队列的策略里收益仍然留下 +3.2（原 +5.1）；四个每步重规划、没有任何队列的策略（其中一条连帧记忆也没有），收益 +5.5，与六条 chunked 策略的 +5.2 无法区分。abstract 里"actions are queued, the arm is moving, and its memory holds a scene that no longer exists"三项中，队列与记忆都不是必要条件。
2. **代价被条件化估计低估了一倍。** 论文的 5.0–16.8 点只在"指令 k 在 Base 与 Mid 都成功"的案例上算——恰好把"改动让 k 直接失败"这一群剔掉。同一批案例上不条件化（k 失败即记为 k+1 失败），代价是 11.6–30.0 点，逐策略比值 1.7–3.3。5.0–16.8 是**下界**。

---

## 1. 三臂协议与基准构造

一个案例冻结：链、指令位置 k∈{1..5}、改动类型与固定参数、onset 规则、随机种子。**具体改什么不预先冻结**，而是从每个策略自己的 Base 轨迹在 onset 处解出（`src/calvin_max/cases.py:147` `plan_case`），Pre 与 Mid 拿**同一个 payload**。

- **Base**：不改，跑完链。每条链一次 Base rollout 服务该链上所有案例。
- **Pre**：重放 Base 动作到指令 k 的起点，在那里施加改动，策略照常 reset 后开始。
- **Mid**：重放 Base 动作到 onset（预抓取半径 6 cm，`cases.py:19` 校准值），施加同一改动，然后**把控制权交回策略并保留其内部状态**（队列、记忆）。

三臂共享指令、初始状态、策略种子、k−1 之前的每一步动作，Pre 与 Mid 还共享改动本身。`Y(M)−Y(B) = [Y(P)−Y(B)] + [Y(M)−Y(P)]`。

八个核心改动保持 LIBERO-MAX 的名字：五个 perceptual（相机位移、传感器噪声、光照切换、视觉主题切换、干扰物爆发）、三个 physical（目标/容器重定位、插入障碍物）；再加大类 embodiment（推手臂、夹爪失块）与 intent（改写指令），另有 null 与 transient control。Max 共 7,828 案例 / 999 条链；Max-A 是事前按链序切的第一批三分之一，**每策略 1,526 案例 / 385 条链**，核心 1,377，感知核心 887（用于 H3 的 rewind/flush）。

## 2. 关键原文与读法

> "Pre leaves the trajectory before the affected instruction untouched, so these two arms differ only in whether the change was present when the policy began instruction k or arrived after it had started to act."（`:267`）

全篇承重句。它买到的是"历史一致"，代价是把"进度"与"剩余步数"压进同一个变量——下一句作者自己承认了。任何关于机制的推断都要从这里出发，而不是从 abstract 的"commitment"出发。

> "The split is exact on any common set of cases, but ∆timing is a net contrast: it includes both the progress made before the change and the shorter time that remains after it."（`:230`）

这句话把 +5.4 定性为**净**效应，不是"承诺的成本"。它也预告了 4.4 节为什么必须做 rewind 与 flush：只有把两样东西拆开，"进度"这个解释才站得住。

> "If nothing else separates Mid from Pre, a rewound run should then succeed as often as Pre." / "Rewinding removes the benefit for every policy."（`:394`, `:399`）

两句强弱完全不同。10/10 成立的是"Mid 好于 rewind"（必要条件）；真正判决 H3 的"rewind ≈ Pre"只有 3/10（MoDE、X-VLA、Seer）。把这句读成"回卷完全抹平"是误读；作者的 ±3 点等价检验才是判决口，而回卷后剩余差距主要来自步数预算（把 Pre 也限制到同样步数，除 UniVLA 外全部落在 1.8 点内）。

> "The comparison is conditional on that success and is not a causal estimate over all cases."（`:508`，Fig. 5 图注）

配合正文的"5.0 到 16.8 点"。这是全文最该被追问的一句：条件化的分母是什么、被剔掉的案例长什么样、代价因此低了多少。第 5 节给出答案。

> "as in LIBERO-MAX, such a case keeps its Base outcome in Pre and Mid and counts in every success rate. We call all other cases realized."（`:286`）

口径的原句。它解释了为什么 realized-only 的通道对比必然比全分母数字更大，也解释了为什么"物理改动无时机效应"是在一个更薄的样本上读出来的。

## 3. 口径审计：预注册、代码与数据（A1）

**结论：预注册 "a case enters a contrast only if it is realized for both arms"（`docs/PREREGISTRATION.md:12`）与代码一致；unrealizable 案例不进时机对比，只以 Base 结果留在 ∆total/∆config 的分母里，即计零差、稀释。**

机制上有一处值得写下来：`timing_pairs()`（`scripts/compare_policies.py:38`）只检查 `pre`/`mid` 两臂是否存在，**并不检查 realized**；等价性由 `aggregate.load()`（`scripts/aggregate.py:65`）保证——它把 status 标记案例的所有臂从 case 字典里删掉。两处独立机制合起来才等于预注册的规则。本线程提交了一个保持行为不变的守卫补丁（`patches/0001-timing-pairs-realized-guard.patch`），把隐式等价变显式：打补丁前后 `timing_pairs` 在全部 10 策略上产出**完全相同**的 10,005 个配对（集合哈希一致）。

在 15,260 条 Max-A 案例记录上核过：**没有任何案例同时带 status 行与 completed 臂**，且每策略 Pre 与 Mid 的计数严格相等——realization 与臂无关，是设计使然（改动从 Base 轨迹离线解出）。

| 口径 | perceptual | physical | 交互（H1） |
|---|---|---|---|
| realized（论文通道对比用） | +5.4 [+4.3, +6.4]，n=6,532 | −0.6 [−2.2, +0.9]，n=3,473 | **+6.0 [+4.1, +7.9]**，p<0.0001 |
| 全分母 zero-fill | +3.9 [+3.1, +4.7] | −0.2 [−1.1, +0.6] | +4.1 [+3.0, +5.2] |

**符号不受口径影响，量级衰减 32%。** 这不是错误，是 LIBERO-MAX 继承下来并写明的约定（`code/LIBERO-MAX/docs/BENCHMARK_SPEC.md:101` "All headline rates use the full frozen denominator"）；代价是读者若把 Table 2 的 ∆config 当作"世界的代价"会系统性低估。

案例去向（每策略 1,526）：

| 策略 | realized | unrealizable | trigger_unreached | 可达案例中不可实：感知 / 物理 |
|---|---|---|---|---|
| FLOWER | 1,220 | 118 | 188 | 0.3% / 21.3% |
| X-VLA | 1,138 | 131 | 257 | 0.7% / 24.0% |
| π0.5 | 1,059 | 100 | 367 | 0.1% / 20.9% |
| UniVLA | 1,029 | 100 | 397 | 0.7% / 21.6% |
| OpenVLA-OFT | 845 | 101 | 580 | 0.9% / 24.9% |
| MoDE | 1,117 | 126 | 283 | 0.7% / 23.4% |
| 3D Diffuser Actor | 680 | 84 | 762 | 1.3% / 26.1% |
| GR-1 | 900 | 106 | 520 | 0.7% / 24.8% |
| Seer-Large | 1,180 | 108 | 238 | 1.3% / 19.1% |
| RoboFlamingo | 837 | 74 | 615 | 0.6% / 19.4% |

两条可直接写进报告的推论。**其一，物理通道的可核样本天生薄**：物理改动在可达案例里被砍掉 19–26%，感知改动只被砍 0.1–1.3%，所以"物理改动无时机效应"是在一个既条件于策略能力、又条件于 payload 可构造性的样本上读的，它的不确定性主要不是抽样噪声，而是选择性。**其二，`trigger_unreached` 才是大头**：3D Diffuser Actor 有一半案例（762/1,526）根本没走到 onset，它 45% 的 realized 率与 +7.8 的感知收益同时出现——弱策略的收益读数建立在最强的选择之上。

另核一项容易被忽略的边界：每条 realized 案例 Mid 都比 Pre 晚至少 7 步、中位 31 步施加改动，**没有零分离案例**（gap ≤ 1 的为 0），所以 realized 集里不存在"Pre 与 Mid 实际上同时施加"的稀释。

## 4. 机制：队列是其中一部分，进度是主体（A2）

**(a) 丢掉队列还剩多少。** `mid_oracle` 臂在事件发生的那一刻清空策略的待执行队列（`src/calvin_max/rollout.py:288`），即"必须从被污染的画面重新规划"。六条有队列的策略全部有这一臂：

| 策略 | Pre | Mid+flush | Mid | Mid−Pre | flush−Pre | 队列项 | 队列占收益 |
|---|---|---|---|---|---|---|---|
| FLOWER | 88.0 | 91.5 | 93.0 | +5.1 [+3.3,+6.9] | +3.5 [+1.7,+5.5] | +1.5 [+0.4,+2.7] | 30% |
| X-VLA | 80.0 | 82.3 | 86.7 | +6.8 [+4.4,+9.2] | +2.3 [+0.4,+4.3] | +4.5 [+2.4,+6.6] | 66% |
| π0.5 | 84.8 | 86.7 | 86.4 | +1.6 [−0.6,+3.9] | +1.9 [−0.8,+4.5] | −0.3 [−2.7,+2.0] | ~0 |
| UniVLA | 72.8 | 76.0 | 77.8 | +5.0 [+1.8,+8.3] | +3.2 [+0.3,+6.3] | +1.8 [−1.1,+4.6] | 35% |
| MoDE | 81.4 | 86.4 | 86.5 | +5.1 [+2.8,+7.6] | +5.0 [+2.8,+7.3] | +0.1 [−1.6,+1.8] | 3% |
| 3D Diffuser Actor | 56.4 | 59.5 | 64.3 | +7.8 [+2.9,+13.0] | +3.1 [−1.8,+8.0] | +4.8 [+0.2,+9.4] | 61% |
| 六条合并（n=4,078） | | | | +5.1 [+3.8,+6.4] | +3.2 [+2.0,+4.5] | | |

（realized 感知核心案例；链簇 bootstrap；flushing 后 π0.5 略升，说明它的 −0.3 是噪声而非负效应。）

**队列是一个真实但极不均匀的分项**：MoDE 只占 3%，X-VLA 与 3D Diffuser Actor 占六成以上。这与论文 4.4 节的分项一致（X-VLA 的 +6.2 里有 +4.7 在队列里），但把"队列只要存在就重要"这个直觉否决了。

**(b) 没有队列的策略照样拿到全部收益。** 四个 H=Q=1、每步从当前画面重新规划的策略（OpenVLA-OFT、GR-1、Seer-Large、RoboFlamingo，其中 OFT 连帧记忆也没有），感知时机效应 +5.5 [+4.0, +7.2]（n=2,454）；六条 chunked 策略 +5.2 [+3.8, +6.7]（n=4,078）。两组无法区分；干预（感知−物理）同样 +5.8 vs +6.1。逐策略：OFT +5.6、GR-1 +6.6、Seer +4.4、RoboFlamingo +5.5，与 FLOWER +5.1、X-VLA +6.8、MoDE +5.1 同量级。

**判断**：abstract 的三项（队列、手臂在动、记忆里是旧场景）里，前两项不是必要条件；真正在起作用的是"手臂已经走过一段"——这与 rewind 的 10/10 结果互相印证，也是唯一能同时解释"无队列无记忆策略仍有收益"的机制。**"承诺"是修辞，进度是变量。**

**(c) 稳健性。** leave-one-policy-out：交互 +5.2…+6.5（去掉 3D Diffuser Actor 最低）；leave-one-change-out：+5.0…+6.6（去掉 sensor-noise onset 最低），十个留一全部 CI 不含零。头号结论不依赖任何单一策略或单一改动。

## 5. 代价量级：5.0–16.8 是下界（A3）

论文的 H6 在"指令 k 在 Base 与 Mid 都成功"的案例上比较 k+1——这个条件把"改动让 k 直接失败"的案例整块剔除，而那正是代价最大的一群。同一批 realized 案例上不条件化（Mid 在 k 失败即记为 k+1 失败）：

| 策略 | 条件化 n | 条件化 | 不条件化 n | 不条件化 | 比值 |
|---|---|---|---|---|---|
| FLOWER | 915 | −6.7 [−8.6,−4.7] | 973 | −11.6 [−13.9,−9.4] | 1.7 |
| X-VLA | 760 | −8.8 [−11.4,−6.2] | 865 | −18.4 [−21.5,−15.3] | 2.1 |
| π0.5 | 743 | −6.3 [−9.0,−3.5] | 822 | −13.9 [−17.0,−10.7] | 2.2 |
| UniVLA | 648 | −16.8 [−20.3,−13.4] | 793 | −28.6 [−32.5,−24.8] | 1.7 |
| OpenVLA-OFT | 481 | −12.7 [−17.8,−7.6] | 641 | −30.0 [−35.2,−24.6] | 2.4 |
| MoDE | 753 | −7.0 [−9.8,−4.5] | 851 | −15.7 [−18.9,−12.7] | 2.2 |
| 3D Diffuser Actor | 336 | −6.8 [−13.2,+0.0] | 468 | −22.6 [−28.6,−16.3] | 3.3 |
| GR-1 | 565 | −10.8 [−14.1,−7.4] | 703 | −24.3 [−28.2,−20.5] | 2.3 |
| Seer-Large | 816 | −5.0 [−7.2,−2.8] | 899 | −12.8 [−15.4,−10.2] | 2.6 |
| RoboFlamingo | 501 | −7.2 [−11.4,−2.8] | 609 | −17.9 [−22.6,−13.2] | 2.5 |

条件化列与论文 Table S18 逐项吻合（范围 −16.8…−5.0），说明估计器一致；差别只在分母。**这不是"论文算错"**：它明确写了非因果、也写了条件化的理由（三臂结束时机器人处于不同状态，不条件化会把"状态差异"混进指令 k+1 的评分）。但读者需要两个数字并列，才知道"一条链上改动值多少"。附带一点：3D Diffuser Actor 的条件化区间刚好触零，不条件化后变成 −22.6——条件化不仅改量级，也改单个策略的显著性判断。

## 6. 与论文自报的分界

**本轮独立复现（用发布仓库自己的 `compare_policies`/`aggregate`，跑 HF 逐例数据）**：+5.4 / −0.6 / +6.0 三个头条数、Table 2 逐策略值、realized 结构与 onset 分离、六个策略的 flush 分项、H6 条件化列。发布仓库的 `results/analysis/maxA_report.json` 给出 5.976 [4.11, 7.86] 与 −0.623 [−2.21, +0.93]，与本线程重算一致（两套独立路径）。

**无法从公开产物核验（本线程不引用其任何具体数字）**：Base 轨迹本身——镜像行里没有 Base 行、`tick_log` 为空。因此论文的"response coverage 差 ≤4 点"、"27/150 次失败经过旧位姿"、"rewind 后步数差的逐例归因"都无法独立检查；onset 相位（phase track）只有 Base 与 Mid，没有 Pre。

**人类可行性审计**：仓库公开了 `results/analysis/audit.json`——398 例 feasible、0 例 infeasible、2 例 unclear（可行率 100%，95% 区间 99.0–100%），按改动类型分解齐全。它覆盖单一策略（FLOWER）、覆盖的是已被自动检查接受的案例，且标注者看双相机而 UniVLA／OpenVLA-OFT 只看静态相机——这三条限制都写在论文里，也是这条证据的边界。

**公开状态**：代码与预注册公开（`docs/PREREGISTRATION.md` 冻结于 2026-11-04，含 33 项单元测试、manifests、chains、runner、分析脚本与 `results/analysis/*.json`）；逐例结果在 HF `savoji/CALVIN-MAX`；**无权重的自有发布**——它评测的是十个模型各自发布的 checkpoint，因此没有"本作权重"这一项。

## 7. 复跑

```bash
cd code
./run_all.sh          # a1_audit.py → a2_mechanism.py → a3_h6.py → figures.py
```

依赖：`code/CALVIN-MAX`（克隆 + `uv sync`）与 `code/calvin-max-data/results/cases`（HF 镜像，已被 gitignore）。全部 CPU，单次约 2 分钟；绘图走 `uv run --with matplotlib`，不需要改动仓库环境。汇总表落在 `code/out/*.csv`，图落在 `runs/2026-12-03-calvinmax-poolbot/assets/`。

## 8. 图

- `assets/calvin-max-protocol.png`（自绘）：三臂时间轴 + "Mid 比 Pre 多了什么"四项裁决。论文没有这张图。图注草稿：*三臂协议：Base 全程不改；Pre 在指令开始处施加改动；Mid 在 t_on 施加同一改动并保留队列与记忆。右栏四项分别为队列（部分，flush 后仍留 +3.2/+5.1）、帧记忆（否，四个每步重规划策略收益 +5.5）、已走进度（是，回卷后 10/10 收益消失）、剩余步数（未分离）。数据：HF 逐例结果，realized 感知核心案例，链簇 bootstrap。*
- `assets/calvin-max-a2-queue.png`（自绘）：(a) 六条有队列策略的 Pre／flush／Mid 水平与队列项；(b) H=1 与 H>1 两组的感知时机效应。
- `assets/calvin-max-a3-h6.png`（自绘）：十策略的条件化与不条件化代价并列，附 95% 链簇区间。
- `assets/calvin-max-fig3-per-change.png`（论文 Fig. 3 原件裁切，300 dpi）：八个改动的 ∆config 与 ∆timing，每列十个点。看图要点：sensor-noise onset 与 distractor burst 的 ∆timing 十策略全正；三个物理改动的中位数贴零但两侧都有点，"无效应"是分布性的。

## 9. 开放问题

**phase track 没有 Pre 臂**（`:823` "phase cases run only Base and Mid"），所以"物体真的移动时，进度是否仍然帮忙"在已发布数据里答不了——现有相位分析只能看 Mid−Base 的损失随 onset 的变化，看不到净时机效应。补跑需要 CALVIN 仿真器与三个策略的 600 例 Pre 臂（约原文三分之一的算力，Colab L4 量级），本轮不做而留作基准改进项。

第二个未解项：**剩余步数**与**已走进度**在现有三臂里不可分。rewind 的等预算检查（把 Pre 也限制到 Mid 剩余步数）给出 ≤1.8 点的残差，但那是事后分析、只覆盖三个策略，且不改变任何判决。要真正分离，需要一个"进度对齐但步数不等"或"步数对齐但进度不等"的第四臂。