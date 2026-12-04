# EmbodiVerse：分母、扰动注入与接口异质性

论文：EmbodiVerse: Benchmarking General Physical Intelligence for Open-World Embodiments（arXiv:2612.04362，2026-12-03）。缓存 `papers/robotics/embodiverse-2612.04362.md`（行号均指此文件）。官方仓库 `code/EmbodiVerse`（HEAD 0eff261，blobless）。本线程只做 CPU 解析、源码追踪与合成数值探针：官方 runtime 需要 Isaac Sim 5.1 + Newton + RTX，本机没有，任何"跑一个 episode""复算 47.0%""复现某一格掉分"的动作都没做，也不该做。

## 白板底稿

**前人卡在哪。** 现有操作基准把泛化压在物体、场景、指令三条轴上，本体钉死在一到三种平台（LIBERO 系、RoboDojo），或者反过来把一千个活动压在一具身体上（BEHAVIOR-1K）。跨本体那条线把本体差异交给训练期联合数据。于是"一个没有该本体训练数据的 agent，能不能现场把一个陌生控制接口用起来"这件事，没有基准在测。

**本作动了哪一刀。** 把本体轴改成评测轴：不给训练数据，只给匿名通道表加按需公开的 URDF，让 harness 好的通用 agent 在 143 具身体上现读接口、现探映射；再叠一层本体—agent 通道故障（撤/改模型文件、改读数、改指令落地），声称故障对 agent 隐藏而任务判据不变。

**判定边界。** 这一刀成立要三条同时成立：接口信息够 agent 学会映射、故障下任务仍可解、成败能被 step-level 私有验证器判定。论文对三条都只有自报。本线程把第一条和第三条推到可查，第二条仍然只有作者自报——这是报告必须诚实划出的线。

## 关键原文

1. `:18` "Existing benchmarks for physical AI remain concentrated on a narrow range of robotic platforms and activities" —— 批评的是平台窄，不是任务窄；举证义务因此压在覆盖度上。
2. `:59` "Each control channel has a generic identifier and specifies its function, control type, unit, and range." —— 被测能力是"读符号化通道表并闭环"，不是像素到动作。
3. `:65` "Disruption configurations remain fixed and hidden throughout each task attempt ... task goals and evaluation criteria remain unchanged." —— 同时承诺隐藏性与不变性。
4. `:823` "Disruption conditions target information or components involved in the operation while preserving a feasible solution to the original task." —— 全篇最硬、也唯一能被反例击穿的一句。
5. `:839` "EmbodiVerse-100 is nested within EmbodiVerse-500 and contains one representative task per selected embodiment." —— 把"100 任务"和"100 个接口"绑成同一个数。
6. `:217` "evaluated exclusively in simulation without real-world experiments" —— real-world grounding 只能读成资产真实感。

## 一、分母与可辨性（q1_denominators.py）

### 覆盖漏斗：四层各有各的分母

| 层 | 数量 | 来源 | 本体覆盖 |
| --- | --- | --- | --- |
| 声称 | 1,000 任务 / 143 本体 | 论文 `:14,:22`；站点首页散文 | — |
| 公开最大 | 500 任务 / 143 本体 / 29 配置组 | 站点 `assets/data/task-gallery.js` 内嵌 `benchmarkCatalog`，`asOf 2026-11-18` | 138 具本体至少有 1 个任务；5 具一个都没有 |
| 发布 | 100 任务 | 仓库 `docs/tasks.md` 表格 100 行 | 100 具本体，1 任务/本体 |
| 现存 | 98 任务 | HF `manifest.json` 今日 | 98 具本体 |
| 扰动子集 | 12 任务 | 论文 `:119`、`:819` | 身份从未公布 |

三条由此而来、报告里可直接用的事实：

- **1,000 任务在任何公开产物里都没有对应清单。** 公开可核的最大一套是 500，而 500 恰好就是论文的 EmbodiVerse-500（同一批 4 个模型、同一个 `evaluationTaskTotal: 503`）。这不是指控 1,000 造假，而是说它不可核。
- **143 具本体里，98 具有一个可跑任务（1 任务/本体），45 具一个可跑任务都没有**，且集中在论文卖点所在的类别：行星表面 6/9、水下 5/6、土方 4/11、基建维护 4/7、非常规运动 4/7。对外可验证接口的覆盖率是 98/143。
- **500 的域构成按任务号 T 前缀重算是 234/87/130/28/21（工程/运输/服务/农业/科学）**；现存 98 是 39/28/24/6/1。科学域在发布集里只有 1 个任务（Apollo 着陆），"横跨五域"在发布集上等于 1%。
- 任务粒度：53 具本体各 5 个任务、38 具各 2 个、24 具各 3 个、18 具各 4 个、3 具各 1 个、2 具各 6 个；500 个任务名去重后 489 个，只有 22 个实例是"同名任务换身体"（如 `Load Dishwasher` 在 RBY1A 与 G1 Dex3 上各一次）。
- 数据卫生：站点 catalog 里 500 个 task 的 `category` 字段逐个等于其本体的行业类目（500/500），与 `docs/tasks.md` 逐任务的域标注 **95/100 不一致**。同一任务的域归属在两份官方产物里不同。

### 100 集：一任务一次，榜面缺头名

核心包 `benchmark/v2/cohort_flow.py` 写明 "One detached row per Task × condition × baseline, never per attempt"，发布链路的配置名约定是 `<condition> / seed 0 / one episode`（该约定被 `benchmark/test_task_conditions.py:133` 钉住），`embodiverse/experiments/__main__.py` 首行 "Validate or execute one episode"。所以每个模型在 100 集上的分母就是 100，每格一个 Bernoulli 抽样。

- 论文 10 个成功率全是整数，与 n=100 一致；榜面 `leaderboard-100.js` 的 9 个模型与论文**逐个相等**（Sol 40.0、Astra 32.0、Opus 29.0、Fable 34.0、Neon 36.0、Carbon 20.0、Grok 3.0、DeepSeek 5.0、GLM 5.0），Sol 的 144.90 s / $9.82 也对上。
- **榜面没有论文的头名 GPT-6.2 Astra（47.0%）**。榜面 `baselines` 只有 9 条，论文 10 个模型里唯一缺席的就是它；反过来榜面给 GPT-6 Astra 的 243.23 s / $49.10 在论文正文里没有对应数字。论文的最高分不在任何公开台账上，直接含义是：第三方无法在榜面复核 47.0%，而下游工作若引用这个数，引的是一个没有台账支撑的数。
- 噪声地板：47.0 与 40.0 差 7 个任务，n=100 的二项 SEM 约 5 pp，独立两样本最小可辨差 19.8 pp；相邻十对里只有 **Carbon(20) 与 DeepSeek(5)** 这一对的 95% 区间不相交，其余九对全部重叠。即使给最有利的配对假设（7 个不一致任务全倒向同一侧），精确 McNemar p 也只有 0.0156；4 个任务的差距 p=0.125。结论：100 集榜面的中段排序不可分辨，能说的只有"分成三档"。

### 500 集：两种口径都成立，没有文档说用了哪个

论文/榜面 29.2 / 28.6 / 6.8 / 4.0 可以被 146/500、143/500、34/500、20/500 **精确复现**（一位小数）。同一批数字也能被"各自的有效判定数"复现：catalog 自带的 `evaluations` 块（`asOf 2026-11-02`）给出 Astra 91 成功 / 302 判定、Opus 84/287、DeepSeek 13/289、GLM 4/284；按核心包 `benchmark/v2/dashboard.py:491` 的公式 `success_rate = success / (success + failure)` 得到 **30.1 / 29.3 / 4.5 / 1.4**，与论文不同，GLM 差近 3 倍。

整数解搜索给出：拿 catalog 的成功数去反解，Astra 的分母唯一是 312、Opus 唯一是 294，DeepSeek 落在 {190,191,192}、GLM 落在 {99,100,101}——都大于各自当时的判定数，符合"判定随后继续增长"。所以两种读法都自洽：

- 读法 A：每个模型都在同一批 500 个任务上算成功率，未完成按未成功计。此时 Astra 领先 Opus 3 个任务。
- 读法 B：分母是各模型自己拿到确定结论的 episode 数（284–302 / 503，即当时只有 56–60% 有结论）。此时两个模型的 29.2% 与 28.6% **不在同一批任务上**，差距无定义。

哪个进了论文，论文、榜面、HF README 都没交代。能确证的只有一件事：catalog 的 `evaluations` 块与论文/榜面不是同一口径。报告应保留两种读法，不要选边。

### 扰动子集：84 与 36 的分母，以及"一票 8.3 点"

- 单维分母 = 12 × (1 M + 4 O + 2 E) = **84**；组合 = 12 × 3 = **36**；总 132。用表 6 的计数验证：(4+18+7)/84 = 34.5%、(4+17+9)/84 = 35.7%，与论文一字不差；132 格合并得 34.1/34.1/3.8/0.0，与榜面 `Overall` 一字不差。分母模型因此是可信的。
- 单格 n=12，一次翻转 8.3 pp。M+E 的 2/12 = 16.7% 的精确 95% 区间是 [2.1, 48.4]，M 的 4/12 = 33.3% 是 [9.9, 65.1]，M+O 的 3/12 = 25.0% 是 [5.5, 57.2]。论文"C4: M+E 对两个模型都最低"在数值上成立，但**只比次低格少一个 episode**。
- 12 个任务的身份从未公布。从叙述点名可反查到的至少 7 个：滴定 E003-T501、运输袋 E106-T203、托盘交付 E031-T204、苹果采收 E083-T401、平行泊车 E133-T203、抽屉取物 E091-T302、阀门 E017-T101/E007-T101。滴定故事所在的本体 E003 属于"45 具无可跑任务"之一，它唯一被发布的 shard 是另一个任务 E003-T302，且已撤回。

### 撤稿与评测集重叠

HF manifest 今日 `task_count = 98`，`withdrawn_tasks` 两条：E003-T302（2026-12-03 撤，"Temporarily withdrawn pending local physics tuning"）、E092-T302（2026-12-04 撤）。两条都在 `docs/tasks.md` 的 100 行里，也都在 500 的 catalog 里，而且**正是论文表 1 给 Marvin Sharpa 与 Wall E 举的示例任务**（Sweep glass fragments / Sort litter）。两次撤回都发生在论文上线之后；今天重跑 100 集只能得到 98 分母。

### 一个不改变结论但要注意的机制事实

成败不是二值：`embodiverse/base_evaluation.py:8` 的 `EvaluationOutcome` 有四种（success / task_failure / invalid_physics / budget_exhausted），`embodiverse/experiments/results.py:4` 的 `classify` 再把它分成 success / failure / interrupted 三类。`budget_exhausted` 带 `simulation_deadline` 或 `wall_timeout` 记作 failure；而 **agent 自己停下未给结论（`agent_finished`）、agent 报错、agent 触资源上限、物理发散（`invalid_physics`）、基础设施错误、未注明原因的预算耗尽，全部归 interrupted，不进分母**。论文 `§3.2` 的失败定义只写了"触发失败条件 / 超时 / 主动放弃"三种，没有交代这一类。若读法 B 成立，这直接决定分母大小；若读法 A 成立，这些 episode 也被算作未成功。两种读法下它对结论的影响不同，报告应把它写成"口径未交代"的具体内容。

## 二、扰动注入路径（q2_fault_trace.py + q2_probe_identifiability.py）

核心包（`embodiverse-core.tar.gz`，6.3 MB，公共可下，`release_id: embodiverse-100-l1-v4`）里故障引擎是完整可读的，**只有 L2/L3 的每任务配置是私有的**。

### 引擎比论文写的大

- 观测维（`embodiverse/experiments/sensors.py`）：11 种 op。论文点名 7 种（bias/scale/noise/dropout/freeze/delay/disable），代码另有 `constant / quantize / clip / rotate` 四种——`rotate` 只对 vector3/quaternion 有意义，等于"给你一个坐标系偏了的读数"。
- 执行维（`embodiverse/experiments/execution.py`）：9 种。**命令侧 4 种**（delay / hold / dropout / scale，作用在投递到控制器的目标上），**物理侧 5 种**（capacity / gain / lock / range / power_loss，需要物理适配器，逐步回读 `verified: true` 才算施加成功）。论文只写"延迟、锁关节、限行程"，这三种恰好横跨两侧：延迟在命令侧，锁与限行程在物理侧。
- 模型维（`embodiverse/experiments/models.py`）：**三种模式**——correct（原样拷贝并校验）、absent（空目录，`describe` 不再返回 model 段，`model_files` 返回空表）、modified（拷贝后**改掉声明过的几何参数**：origin 的 xyz/rpy、mesh 的 scale、box 的 size、cylinder 的 radius/length，从不碰 inertial）。论文只说"withholds"，没提"改成错的"。absent 是自我暴露的（接口形状变了），modified 才是真正静默的那一种。
- 平凡扰动被接口级拒绝：`sensors.py:120,122,128,130` 分别拒绝零偏、单位缩放、零方差噪声、零概率丢包；`execution.py:48,63` 拒绝单位增益与单位命令缩放。这句话的意思是"配置层不允许把故障配成空操作"，不是"论文用到的强度非平凡"。

### 可复现性与可观测性（用真引擎在合成通道上跑）

- **种子确定性**：每个 (episode seed, sensor id, transform index) 派生一个 RNG（`sensors.py:239`），bias 只抽一次后缓存，噪声流逐步推进。探针：同 seed 逐位相同、异 seed 不同（bias / AR(1) noise / dropout 三种都成立）；delay 无随机源，因此与 seed 无关。
- **哪些故障自报**：投递载荷含 `valid / sample_step / sim_time / delivery_step`（`sensors.py:401-408`，`session.py` 的 `public_snapshot` 原样透传）。于是 dropout/disable 表现为 `valid=false`（延迟故障开头几拍还会连续 `valid=false`），delay 表现为 `sample_step` 落后 `delivery_step` 恰好设定的拍数，freeze 表现为 `sample_step` 冻在第一次采样。**这三种故障，agent 只要读元数据就能确诊，不需要交互。**剩下的 bias / scale / noise / constant / quantize / clip / rotate 才是只能靠交互推断的。
- **标定成本**：设本体增益未知、故障为 scale 0.8，agent 用"命令值 → 读数"做过原点回归，估的是复合增益。要在 64 次试验里 90% 落在 1% 内：iid 噪声 σ=0.02 只需 **40 个样本**；AR(1) ρ=0.9 需 **1280** 个；ρ=0.99 到 2560 个仍只有 70%。同一批数据上，OLS 的名义标准误把真实离散度低估 **4.0 倍**（ρ=0.9）与 **12.6 倍**（ρ=0.99）——一个用独立同分布公式自报"已标定到 1%"的 agent，在相关噪声下可能实际差一个量级。这正好解释论文 4.2 节"主动探测标定"的叙事为什么只在短程有效，也给出"C4 里 M 条件 +11.2%/+29.1% 仿真时间"之外的另一维成本。
- 结论：O 维不是同质的。三个"自报"故障考的是读接口元数据，五个"静默"故障考的是交互统计——论文把它们压成一格成功率，等于把两种能力混在一起算。

## 三、接口异质性抽样（q3_shard_census.py）

抽了 6 个最小的公开 shard（约 0.28 GB），跨桌面针阵列、门架堆垛机、多向叉车、三指球面手、伺服压机、六足六个形态。除 3D 资产（`.fernet`）外，shard 里的 `task.json / env.json / evaluation.py / configs/l1.yaml / experiments.md / bench/**` 全明文。

- **通道数 3 / 3 / 11 / 13 / 20 / 256**。kinds 只有两种组合（纯 position，或 position+velocity），单位只有 m / rad / rad/s。ArrayBot 的 256 个通道是 16×16 根的竖直位置目标，动作空间比伺服压机大 85 倍。
- **交互预算差 46 倍**：`max_requests` 为 2,000 / 3,000 / 20,000 / 92,000（1 个 shard 未声明），`max_control_steps` 为 22,500 / 90,000 / 108,000（2 个未声明），`control_dt` 只有 1 个 shard 声明（0.08 s，其余 5 个在旧契约里没写），仿真时限一律 1,800 s。所谓"统一接口"统一的是形状，不是预算；跨任务的"每 episode API 成本"因此不可直接比。
- 判据可读性：4/6 的 `task.json` 直接写着数值容差（例：ArrayBot 中心误差 5 mm、长轴 3°、保持 1 s、线速度 0.005 m/s），2/6 把判据放成散文化条件。也就是说 `distribution.md` 说的"verifier 容差私有"只在**对 agent 的运行时**成立；本地拿到 shard 的人能读全部阈值，这对"本地自评"与"官方榜"的等价性是个现实问题。
- 版本碎片：至少三种任务契约形态并存（扁平 `evaluation_parameters`；嵌套 `success_conditions` 且 `threshold_basis: design_estimate_pending_user`；散文化 `success_conditions` 中文字符串）。E020 的 shard 里还并排放着另一个任务目录（E5402-T1000），发布元数据把公开 id 映射到 `internal_task_id`。
- **人类/技术审查的痕迹是真的，但薄**：6 个 shard 共 72 个 gate、159 个 check，其中 **19 个 check 带用户原话确认**（每 shard 3–4 条，主要是相机视图与判据确认）。不是"作者自检"式的空口，但也谈不上独立复核：每任务 3–4 个确认点，覆盖指令、相机、判据三件事。
- 作者自己写下的限制直接挂在 shard 上：Mecalux 的 `identity_note` 是 "photo-informed research approximation, not OEM CAD"；E040 的 `limitations` 写 "no agent run; physical evidence reviewed from original successful r8 engineering episode"；E008 写 "No agent rollout or Bench-ready validation is implied" 与 "Physical run is a single representative engineering solution"。E030 更有一处自相矛盾：`env.json` 的 `qualification` 写 `bench_ready: false` / `agent: not_run_this_rework`，同一 tar 里的 `bench/readiness.json` 写 `bench_ready: true` / 可评估。我倾向认为这是字段陈旧而非造假（readiness 的 revision 更新），但两个字段没有权威标注，报告只陈述"同一发布包内两个字段互相矛盾"。

## 四、坐标（实读，不只读 Related Work）

| 作品 | 它怎么建模 | 本作继承 | 本作改了 | 差异（可写进报告的一句） |
| --- | --- | --- | --- | --- |
| LIBERO-Plus `papers/robotics/libero-plus-2510.13626.md` | 固定本体 + 7 维受控扰动（布局/视角/机器人初始态/指令/光照/背景/噪声），10,030 个扰动实例，21 子维度，L1–L5 难度分层 | 受控单因素、单因素+组合的对照结构 | 扰动对象从世界/观测分布换成本体—agent 通道；被测对象从训练好的策略换成通才 agent | 它明写"Total 是 10,030 个扰动任务上的合并成功率，不是七列均值"并做难度分层；EmbodiVerse 扰动侧两者都没有 |
| RoboDojo `papers/robotics/robodojo-2607.04434.md` | 42 仿真 + 18 真机任务，5 个能力维度，Isaac Sim 异构并行，30 个策略，真机可复现评测 | Isaac Sim 底座、统一策略接口、公开榜 | 能力维度换成"本体轴+故障轴"，策略换成 agent harness | 它有真机环节，本作 `:217` 明确没有；它的任务为能力维度设计，本作的失败归因天然更散 |
| BEHAVIOR-1K `papers/robotics/behavior-1k-2403.09227.md` | 1,000 条 BDDL 活动定义 × 1 具移动操作平台 × 50 场景 × 9,000 物体，OmniGibson，做了 sim-to-real 标定 | real-to-sim 全流程、多物理、step-level 判定 | 1,000 活动 × 1 身体 → 500 实例 × 143 身体 | 同样是"1,000"：BEHAVIOR 的 1,000 在语义空间里是 1,000 条互不相同的定义，EmbodiVerse 的 500 在实例空间里是 (本体, 任务) 对，语义家族只有 24 个 T 码 |

## 五、这个线程教了什么（给写作的立场）

1. **这篇的贡献是真的一刀，但它测的能力和它宣传的规模不是一回事。** 真贡献：把"读取并闭环一个陌生控制接口"变成可评测量，而且扰动引擎写得很克制（平凡扰动被拒、物理故障要逐步回读、种子可复现）。宣传的规模：1,000 任务不可核，143 具本体里 98 具有可跑任务，45 具集中在最炫的类别上。
2. **榜面排序不该被当结论。** 一任务一次抽样下，100 集里只有最低那一段（Carbon→DeepSeek→Grok）能分开；头名 47.0% 甚至不在公开台账上。写报告时该给的是"三档"，不是名次表。
3. **扰动侧的价值在机制，不在数字。** 12 任务 × 一格一次，单格 12 个样本，M+E 与 M 差一个 episode。能说的硬话是：三个故障自报（读元数据即可确诊），五个静默（只能靠交互统计），相关噪声让"标定"在有限交互内不可达；不能说的是"M+E 最难"。
4. **"real-world grounding"是资产层的。** 无真机、液体/水下/颗粒走代理、部分本体自认非 OEM CAD、部分任务自认"单次代表解、无 agent rollout"。这不否定基准，但把"物理保真"这句话的适用范围钉在场景与几何上。

## 六、图（`../assets/`）

1. `embodiverse-denominator-funnel.png` —— 四层分母与各自的计数口径（1,000 不可核 / 500 公开最大 / 100 发布 / 98 现存 / 12 扰动），横条按对数宽度，右侧标注每层证据来源与人-任务关系。建议图注：**同一句"任务数"在四个官方产物里指四件不同的事，而每一层的分母都由别的产物决定。**
2. `embodiverse-resolvability.png` —— 左：100 集十个成功率与 Wilson 95% 区间（头名标出"无台账"）；右：扰动单格 7/12、4/12、3/12、2/12 的精确区间。建议图注：**一任务一次抽样时，相邻 2–4 个任务的差距落在噪声里；单格 12 个样本时，一次翻转就是 8.3 点。**
3. `embodiverse-fault-injection.png` —— agent / harness / solver 三层与 M、O、E 的注入位置，下半部按"载荷自报"与"只能靠交互"两类列故障。建议图注：**故障被切在 agent 与本体的边界上，而不是环境上；其中三个在载荷里自报，五个只能靠交互统计。**
4. `embodiverse-interface-census.png` —— 6 个抽样 shard 的通道数与交互预算（对数轴）。建议图注：**"统一接口"统一的是形状：通道从 3 到 256，请求预算从 2,000 到 92,000。**

## 七、重跑

```bash
cd runs/2026-12-04-embodiverse-neso/embodiverse-2612.04362/code
python3 -m venv /tmp/evenv && /tmp/evenv/bin/pip install numpy matplotlib pyyaml pillow
python3 q1_denominators.py                     # 只读站点/HF JSON，秒级
python3 q2_fault_trace.py                      # 下载 6.3 MB 核心包并抽取故障代码
/tmp/evenv/bin/python q2_probe_identifiability.py   # 需要 numpy + pyyaml（导入真引擎）
python3 q3_shard_census.py                     # 首次下载 6 个 shard 约 0.28 GB
/tmp/evenv/bin/python make_figures.py          # 写 ../assets/ 四张图
```

缓存默认落在被忽略的 `code/embodiverse-probe/cache/`（`common.py` 的 `DEFAULT_CACHE`），删掉即重下。`results/*.json` 是脚本的完整输出，README 里每个数字都能在其中查到对应字段。

## 八、证据边界

- **只能来自论文自报**：1,000 任务的存在性与构成；500 集的评测本身（HF README 明写需申请官方评测）；12 个扰动任务的身份与 L2/L3 强度；"扰动后仍可解"的验证过程；液体/水下/颗粒代理的物理可信度；人类审查的规模与一致性（shard 里只留每任务 3–4 条用户确认）。
- **本线程独立核验**：四层覆盖漏斗与域构成；100 集 n=100、榜面缺头名、排名可辨性；500 集两种口径与 catalog `evaluations` 的口径冲突；扰动分母 84/36 与表 6 的一致性；故障引擎的 op 表、平凡扰动拒绝、种子确定性、载荷自报性、标定样本成本；抽样 shard 的通道/预算/判据/审查痕迹；撤稿任务与评测集重叠。
- **未解障碍**：无 Isaac Sim/Newton 与 RTX，无法验证任何一个 episode 的真实动力学；`modified` 模型文件模式是否被实际用于 12 任务不可知；45 具无可跑任务的本体的接口是否存在（catalog 只有预览视频与本体重建模型）。

## 九、机制走查：一个 episode 长什么样

用 E135-T101（ArrayBot，Align Bar）走一局。它是这批任务里最能体现"读陌生接口"的：256 个控制通道、512 个标量反馈、一张固定视角图，而目标是让一根 150 × 25.4 × 6.35 mm 的铝条中心落到 (40, 30) mm、长轴对准世界 +x，误差 5 mm / 3°，并静止保持 1 秒。素材全部在 shard 明文里（`tasks/E5420-T2000/`）。

**它看到什么。** `describe()` 给三块。动作是 256 行通道表（16 × 16 根针），每行只有序号化的名字 `control_0 … control_255`、`kind: position`、`unit: m`、`lower 0 / upper 0.055`，加一句散文（"Vertical position target for pin in row 3, column 7, in metres"）；另有 `control_dt = 0.08 s`、单次最多 500 tick（40 秒仿真）、`omitted_channels: retain_current_reference`、`empty_targets: advance_with_current_references`。观测是 512 个标量（每根针一个 position、一个 velocity）加一路 640×480 RGB；相机内参在"不给"的那一侧（论文表 2），外参只藏在 URDF 的帧里。协议段写明 `give_up` 必须给理由且不推进物理、`max_requests = 20,000`、describe/observe/读图/act 各记一次请求。M 条件抹掉的正是那张 URDF：`describe()` 的 model 段直接消失、`model_files` 返回空表，于是"第 3 行第 7 列那根针在世界哪个位置、行程零点在哪、相机与桌面什么关系"全部得从图里估。

**它怎么动。** `act({"targets": {"control_i": v}}, steps=n)` 把绝对值写进参考，缺省通道保持上一帧，n 个 tick 后返回一次观测。语义是命令端点而非实测位置；`control_state.reference_targets` 标着 `before_execution_conditions`，所以被 E 维故障改过的指令在回读里看不见。物理侧 0.08 s = 48 × dt(1/600)，针按 25 mm/s 走即每 tick 2 mm——5 mm 的容差只有 2.5 个 tick 的余量，这一条比什么都能解释"走到位容易、停住难"。裁决每 tick 一次，读私有状态：条的中心（用四元数把厚度 6.35 mm 的中点抬上去）、中心到 (0.040, 0.030) 的 xy 距离、长轴与世界 +x 的夹角、线速度与角速度、以及"至少一个真实针帽接触（法向力 > 1 µN）"。五条同时成立并连续 1 秒才算成功，任何一拍失败就把保持窗口清零。这个任务**没有别的失败判据**：条掉地上不算失败，只有 1800 秒仿真到点记 `task_failure`（墙钟另有 21,600 秒上限，超了同样记失败）；`give_up` 记 agent 失败；agent 自己收尾、报错、触请求上限、物理发散都归 interrupted。

**为什么必须探。** 有 URDF 时 agent 也只拿到几何：关节轴、连杆、mesh，没有增益、阻尼、摩擦、接触刚度，也没有"条在针上怎么滑"的任何信息；没有 URDF 时连几何都没有，通道只剩"第几行第几列"。所以论文 4.2 的 ArrayBot 故事在机制上只有一种可行顺序：先给一根针一个 2–5 mm 台阶，看图像哪块动了、条是否跟着倾，用这一步钉住"列 ↔ 图像横坐标、行 ↔ 纵深"；再把八根目标针抬成一组斜面让条滑过去；最后是 5 mm/3° 的微调，只能靠 512 个标量与图像闭环。每次探测花一次请求，每个动作带一段盲窗（每 tick 都采样，只交付最后一条），这就是"探测—标定—执行"在这套接口上的真实成本结构。

**从参考到仿真。** ArrayBot 是重建件（`THIRD_PARTY_NOTICES/…OriginalReconstructionNotice.txt`），本体修订 `physical-candidate-6-damping30`，场景没有独立 ID（`scene_id: null`，背景 S1608，"task-owned alignment derivative"）。12 个 gate 里 6 个 `static_reuse`、3 个 `live`（相机契约、环境契约、公开边界）、2 个 `approximate_reuse`（`physical_validation` 与 `evaluator`），另有一条 `publication` 记录没有 validation_mode；`physical_validation` 的说明是 "Static approximate-reuse review supported by actual native comparison, same-evaluator historical positive/negative replay and original full physical/video evidence"。工程日志把话说得更直白："**agent、harness、model与thinking不适用，无模型调用**"，判据的确认方式是"历史 r34/r33 实际原生状态和承载事件送入当前 BarEvaluation，成功/未成功与原始记录一致"，GPU 上只跑过 193 秒的一次生命周期与一个中性动作，结论写作"**非新完整任务成功**"、"阶段5/6可选未运行，7/agent/E10/E11未运行"。人能查的痕迹是每任务 3 条用户原话确认（指令、成功判据、相机），`confirmation` 段同时留着 `technical_admission: pending`。

这对可复现性意味着：**这个任务的判据可以独立复算，任务本身不能**。复算只需要 pose、接触力、速度三个量；但"这个任务可解"的证据是一次历史工程解的重放加一次生命周期自检，不是一次新解，也不是任何 agent rollout。读它对 47% 的贡献时，这两层要分开。

图：`../assets/embodiverse-episode-walkthrough.png` —— 一局的时间线（describe → 探测 → 规划 → 分组驱动 → 稳定保持 → 裁决），下方三栏列出"给了什么 / 扣了什么 / 每 tick 判什么"。建议图注：**一个 episode 的可观测面与裁决面：256 个通道、512 个标量、一张图，判据是五个必须连续 1 秒同时成立的谓词。**
