# SnowBall（arXiv 2612.05284）深度线程：让冻结 VLM"吃老本"的三层经验库

调查日期：2026-12-08（精简聚焦巡航，阶段 B 执行记录）。目标论文：**Robots Should Not Start Over**（SnowBall）。官方仓库已克隆于 `code/snowball-probe`（robbyant-research/Agentic-SnowBall，`SOURCE_SHA256SUMS` 全部 316 个文件校验通过）。论文全文缓存 `papers/agents/snowball-2612.05284.md`。

本包内容：`README.md`（本文件）+ `code/`（两个可复跑探针、一份绘图脚本、两份原始结果 JSON）。面向报告的图在 `runs/2026-12-08-snowball-mincount/assets/`（`snowball-fig1-overview.png`、`snowball-fig2-execution-memory.png`、`snowball-fig3-probe-results.png`）。

---

## 1. 白板底稿：前人的矛盾 → 本作的一刀 → 判断与代价

**前人卡在什么具体矛盾上。** 冻结 VLM 直接控机器人（GPT-6 Astra + PyRUA-Lean 一系 harness）把每个 episode 当新题从零做：模型每步重新从观测推断一切。已有"机器人经验记忆"工作（Reflexion / ExpeL / RoboMemory / PhysMem / RoboHarn-Evo / LEXP）前进了一步，但共同短板是：**积累了经验 ≠ 知道经验的适用边界**。论文引言把矛盾点得很准（p.2 原文）：

> "accumulating interaction experience does not by itself establish which parts of that experience apply under new conditions. A previously successful action may produce a different outcome when grasp configuration, contact geometry, or task context changes. Without accounting for these dependencies, memory reuse can introduce inappropriate actions into subsequent tasks."

**本作动了哪处最小关键改动。** 给冻结执行 VLM 配一个三层经验库 L=(E,C,K)：**E** 原始证据（执行记录+公共配置，不可变）、**C** 条件案例（"当时什么条件、做了什么、结果如何、还有什么没搞清"，链回 E 的精确版本）、**K** 可复用知识（回答反复出现的控制问题，带显式适用条件与证据链接）。记忆代理负责把执行记录整理成 C、蒸馏成 K；执行 VLM 不仅能检索 K，还能**亲自翻开 C 背后的原始观测与执行回执**；每次执行的结果回流给记忆代理修订条目（保留反例），形成"经验指导执行、执行反哺经验"的递归闭环。洞见句（p.2）：

> "Our insight is to couple experience reuse and refinement through explicit applicability conditions."

**为什么有效、代价是什么（我们的判定，见第 3 节证据）。** 有效性的机制核心不是"多了记忆"，而是**分工**：host 只做机械的一致性标注与结构身份核对，物理适用性裁决留给执行 VLM，事后再用结果修订条目。代价有三：递归修订需要额外 manager 调用与"修订前重读旧版本证据"的开销（比 append-only 多 8.6% token）；检索返回的是候选而非判定（模型必须自己核对条件）；以及本报告发现的一个真实弱点——写侧信息闸存在可绕过的缺口（第 3.2 节）。

---

## 2. 关键原文与机制重证（源码级）

### 2.1 值得直接进报告的原文（保留英文原句，附出处）

| # | 原文 | 出处 | 用途 |
|---|---|---|---|
| 1 | "A new task episode is not always a new problem. Past attempts may already hold the key to the robot's next success." | Abstract, p.1 | 开篇钩子 |
| 2 | "accumulating interaction experience does not by itself establish which parts of that experience apply under new conditions. … memory reuse can introduce inappropriate actions into subsequent tasks." | Intro, p.2 | 核心矛盾定义 |
| 3 | "Our insight is to couple experience reuse and refinement through explicit applicability conditions." | Intro, p.2 | 洞见句 |
| 4 | "Recorded numerical parameters can be reused when their reference frame, configuration dependencies, and relevant physical conditions still match. When an operation remains applicable but the geometry differs, the VLM selects new parameters from current measurements." | Sec 3.3, p.5 | 复用规则（数值参数的复用边界） |
| 5 | "The VLM can attach a case or knowledge entry ID to its motion request to indicate which experience it used, and the host checks whether the cited experience was presented and records the reference alongside the action." | Sec 3.3, p.5 | 引用核验（experience_basis） |
| 6 | "the search ranks visible knowledge by lexical match and by similarity to an embedding of the question and declared physical conditions. It takes up to 20 candidates from each ranking, alternates lexical and semantic candidates by rank, and deduplicates by entry and revision. The embedding model is frozen Qwen3-Embedding-0.6B." | App. B, p.13 | 检索机制 |
| 7 | "The host checks source access, record versions, and configuration dependencies before committing that group. Those checks establish record consistency. Physical interpretation comes from the evidence examined by the models." | App. B, p.13 | 发布纪律：host 管一致性，物理解释归模型 |
| 8 | "measured finger intervals cannot certify holding" | App. C Listing C1, p.13 | 提示词哲学：测量不越权下结论 |
| 9 | "Privileged simulator information and benchmark evaluator outputs stay outside both models' inputs and the experience library." | Sec 4.1, p.5 | 信息边界声明（全部实验可信度的前提） |
| 10 | 工具描述："Results are candidates: check the object, action and conditions; a mismatched object or sequence does not answer the question." | 仓库 `research/snowball/knowledge.py:37`（query_experience 工具描述） | 代码里写给模型看的同一立场 |

### 2.2 三层库的真实形态（SQLite schema，`research/snowball/storage/schema.py:5-54` 与 `storage/catalog.py:25-29`）

- `evidence` 表：id / run / sequence / kind / path / **sha256** / payload——每条原始证据带内容哈希；观测按 run+sequence 排序，`after_receipt` 建索引把"动作前后"缝起来。
- `claims` 表（条件案例）：id / **revision**（版本链）/ kind / module / text / **conditions** / dependencies / epistemic / status，UNIQUE(id,revision)。
- `reusable_knowledge` 表（可复用知识）：同上外加 domain/family/question/params/strength/use_hint/unknowns/refs；`refs` 存 JSON 引用列表（type=case/knowledge/evidence + relation=support/counter/related + reason）。
- 配套表：`claim_evidence`（精确版本引用）、`decisions`（每次发布决策留痕）、`claim_reviews`（NEEDS_WORK 复审）、`pending_events`（悬而未决的物理解释）、`case_navigation`（检索用分类）。
- **论文与代码对应**：论文 App. B Table B1 的三层语义与库表一一对应；"revision 保留反例"对应 `refs[].relation='counter'` 与发布器强制校验"Retain counter"（`test_promotion.py:158` 证实反例不可静默消失）。

### 2.3 检索与资格判定：host 到底做什么、不做什么（Q1 探针的代码依据）

- **检索 = 候选生成，不是过滤**（`research/snowball/hybrid.py:67-118`）：词法（SQLite FTS5，`library.lexical_knowledge`）与稠密（Qwen3-Embedding-0.6B，`retrieval_encoder.json` 钉死 CPU/2 线程/1024 维，检索指令原文 *"Given a robot manipulation question, retrieve conditional physical experiences that may help answer it, including relevant limitations and counterexamples."*）各取 20 个（`DEPTH=20`，hybrid.py:11），按 `bm_first-interleave20-statement-v1` 交错合并。每次查询读预算 **6000 字节**（`experience/reading.py:76`），装不下的条目降级为 navigation 句柄（`exact_read_required`），页间用 `candidate_continuation` 续读。
- 返回给模型的回答固定带一句免责声明（hybrid.py:193，Q1 探针逐字捕获）：
  > "Ranked historical candidates, not verified relevance or applicability. Declared conditions are not measurements; explicit counter references are not exhaustive or reviewed."
- **知识卡资格字段**（`library.knowledge_view`，library.py:103-271）：`applicability` = {changed_dependencies, unknown_conditions, different_conditions, different_descriptions, unknown_dependencies}；`default_eligible`（library.py:263-266）= 有支持 && status=active && strength≠hypothesis && 无（依赖 pin 变化/未验证 pin/条件不同/争议/源已修订）。注意：**自由文本条件不合只进 unknown_conditions + different_descriptions，不阻断 default_eligible**（`different_conditions` 在当前代码里恒为空——条件比对只产出 match_declared/unknown，见 `qualification.py:15-19` "Equality of two model declarations is weaker than a measured match"）。
- **案例卡资格字段**（`storage/search.py:213` → `qualification.qualify`，qualification.py:91-121）：结构 pin（body/attachment/part）做身份比对，differ → `category` 从 conditional_candidate 降为 **analogy**；`geometry_equivalence` 恒为 `unknown_not_proved_by_binding_identity`；`current_fact` 恒 False。
- **规划臂特例**（hybrid.py:17-23 `_opposite_arm` + reading.py:85-95）：planner 拒路后的内部检索会对"显式单臂前提冲突"的条目做唯一一次条件驱动的硬处理——`default_eligible=False` + `planning_arm_review` 标注 + 排序垫底（"Only an explicit single-arm premise conflicts; no prose transfer inference"）。
- **夹爪语义**（qualification.py:30-37）：*"An increased opening command invalidates retention, never proves release"*——张开指令作废"仍持物"声明，但绝不证明已释放。
- **host 侧其他机械检查**：发布时校验来源访问、记录版本、配置依赖（`management/publication.py`）；修订必须先按记录版本重读旧证据（`docs/reproduction.md`："Revision requires reading the retained case references at their recorded versions"）；`experience_basis` 声明会核对"引用的经验确实在本集交付过"（论文 Sec 3.3 与 App. B）。

### 2.4 信息边界（Q2 探针的代码依据）

- `information.py`：`PRIVATE_FIELDS`（official_success / task_outcome / env_step / step_limit / physics_dt / process_score_100 / remaining_steps …，25-35 行）在 `model_view` 投影中剥除；结束原因改写为 "recorded_execution_boundary; cause_not_available"；`source_view` 拒绝非证据类（episode_result 直接 ValueError）；文件头自述立场（3-4 行）："This is an information policy, not a claim that historical interpretations were formed without labels. Public controller receipts are not task outcome labels."
- 私有评测与公共证据物理隔离：`RunTrace.event(..., visibility='private')` 的事件不占公共序列号（`test_information_boundary.py:53-61`）；`MemoryStore._register` 拒绝非 policy 可见性（memory.py:114-121，"Private evaluation is not eligible memory evidence"）。
- 两条**文本闸**：案例提交 `cases.py:125-131`（`experience_requires_observable_physical_information_not_simulator_counters_or_outcomes`）、知识发布 `knowledge_publication.py:50-64`（`knowledge_requires_...`）——都对**JSON 序列化后**的载荷跑 `text_available` 正则（`information.py:97-104`）。
- 读侧兜底：`library.visible_knowledge`（library.py:377-381）对每条候选的 question/text/use_hint/conditions/unknowns/params 重跑 `text_available`，不过关的行对模型不可见。

---

## 3. 本线程的反事实证据（独立核验）

执行环境：本机 AMD Ryzen 9 PRO 8945HS（16 核）/ 37 GiB RAM / 无 GPU / 无 Isaac Sim。全部动作为纯 CPU、免模型凭据。探针固定件对齐官方测试夹具（`research/tests/test_manager.py::ManagerTests.setUp` + `manager_fixtures.OfflineIndex` 确定性检索替身），符合"默认臂先对齐已知行为再跑扰动臂"的纪律。

### 3.1 Q1：条件流转字段审计（`code/probe_q1_condition_audit.py`，结果 `code/results_q1_condition_audit.json`）

沿 demo 骨架建库：4 条证据（known_config → observation → receipt → observation）→ `store.submit` 提交 4 个案例（含一个带 `depends_on=['execution']` 的支持案例、一个反例案例、一个 body 几何案例）→ `library.publish_knowledge` 发布 6 条知识（带反例的 / 干净的 / hypothesis 强度的 / 带 execution pin 的 / 两条大 unknowns 的）。然后对真实工具入口 `session.query_experience` / `read_experience` 跑 11 个臂。核心结果（全部逐字段核实）：

1. **候选而非过滤**：搜索回答的 `interpretation` 逐字等于 hybrid.py:193 的免责声明；`selection_policy=bm_first-interleave20-statement-v1`。
2. **声明条件不合不降资格**：条目 arm=left、当前声明 arm=right 时，卡片 `unknown_conditions=['arm']`、`different_descriptions={'arm':{'source':'left','current':'right'}}`，而 **default_eligible 仍为 True**（A/B/C 三臂对照）。host 不替模型做物理裁决。
3. **结构 pin 变化才硬拦**：把会话依赖 execution e1→e2 后，带 execution pin 的知识条目 `changed_dependencies=['execution']`、default_eligible 翻为 False（I/J 臂直读对照）。
4. **反例机制逐字段工作**：带反例引用的条目 `counter_cases=1`、`counter_sources=[{...,author_reason:'Tilted press left the lever high.', added_with_unchanged_statement:false}]`、`source_contested=true`、default_eligible=False（H 臂 detail 直读；`drill_down.refs` 保留支持+反例的精确版本）。
5. **hypothesis 强度不参与默认推荐**：strength=hypothesis 的条目 default_eligible=False。
6. **案例层的类比降级**：body pin b1→b2 后，body 几何案例 `body_and_binding_comparison={body:'differ'}`、`category` conditional_candidate→**analogy**、`different_conditions=['body']`（K 臂）。
7. **规划臂硬降级**：`_planning_no_path_arm='right'` 时，arm=left 的条目获得 `planning_arm_review`、default_eligible=False（D 臂）——唯一由条件触发的硬降级，且只发生在 planner 拒路范围内。
8. **预算行为**：6000 字节页预算下，大 unknowns 条目（~4.2KB 语句）被降级为 navigation 句柄，`omitted_candidates` 与 `candidate_continuation` 如实记账（A/C/F 臂）。
9. **顺手证实**：知识文本 ≤1800 字节是 host 强制（`knowledge_publication.py:174`），不只是 schema 声明；知识 ID 由 host 分配（提交带 id 会被拒）。

**这一组证据改变了什么判断**：读论文时容易把"适用条件"想象成检索阶段的硬过滤；实测证明它是**交付给 VLM 的咨询性标注**——host 的硬约束只覆盖结构身份（依赖 pin、执行契约）与证据一致性。这把论文 Sec 3.3 那句"compares its conditions with the current situation"的执行主体钉死在 VLM 身上，也解释了为什么消融里去掉条件案例层只掉 ~2.4pp（条件的价值靠模型判断力兑现，而非机制强制）。

### 3.2 Q2：特权信息走私测试（`code/probe_q2_privilege_gates.py`，结果 `code/results_q2_privilege_gates.json`）

五道闸 × 5 个走私向量，先复跑官方 `test_information_boundary.py` 的全部断言（14/14 一致），再扩展。结果矩阵（详见 `assets/snowball-fig3-probe-results.png` B 面板）：

| 向量 | Gate0 证据准入 | Gate1 案例提交 | Gate2 知识发布 | Gate3 读取可见性 | Gate4 投影 | 端到端可达模型 |
|---|---|---|---|---|---|---|
| `"official_success":true`（引号相邻，JSON 转义） | — | 放行 | 放行 | **拦截** | — | **否** |
| `task_outcome=success`（词表缺口） | — | 放行 | 放行 | 放行 | 放行 | **是** |
| `official outcome is success`（值集缺 success） | — | 放行 | 放行 | 放行 | 放行 | **是** |
| `remaining env steps: 42`（短语变体） | — | 放行 | 放行 | 放行 | 放行 | **是** |
| `physics_step=22`（官方已覆盖） | — | 拦截 | 拦截 | 拦截 | — | 否 |

两个代码级发现（均为独立核验，可复跑）：

- **JSON 转义致盲**：两条文本闸都先 `json.dumps` 再跑 `_EXPLICIT_PRIVILEGE` 正则（`information.py:97-104`）。正则字符类 `[\\"\x27]`（源码 raw string 写法）实际含反斜杠，面对 JSON 转义产生的 `\"` 序列（`official_success\"` 后跟 `:`）时，`?` 量词无论吃不吃反斜杠都无法对齐 `[=:]`——于是**凡引号相邻的特权模式一旦被 JSON 转义即失配**。微测试：`text_available('"official_success":true')=False`（原始串，官方断言），但 `text_available(json.dumps({'text':'"official_success":true'}))=True`。端到端：携带该文本的知识条目**发布成功、写入 SQLite**。
- **词表缺口**：`task_outcome`、`score_cut` 不在正则词表内；`official outcome is success` 的值集只收 true/false/0/1/pass/fail，不收 success；`remaining env steps` 与已覆盖的 `remaining steps`/`env steps remaining` 措辞不同。这类无引号向量**端到端直达模型**（发布 → 入可见集 → 精确读取原文返回，探针实测 delivered_text 原样带出）。
- **但纵深防御仍在**：引号相邻向量虽写入库，读侧 `visible_knowledge` 对库内**原始文本**（未经转义）重扫时将其拦下——精确读取返回 `NEEDS_WORK: Exact selectors not visible at this snapshot`。即：写闸有洞、读闸补位；真正直达模型的只有无引号词表缺口语种。Gate0（证据准入拒 private）与 Gate4（投影剥离）全程有效。

**这一组证据改变了什么判断**：论文 Sec 4.1 "privileged simulator information … stay outside both models' inputs and the experience library" 的**结构性保障成立**（评测器输出从不进公共证据、模型从未见过判定结果），且这是 56.50% 等数字可信的主要支柱；但"文本闸"这层防御的实际强度低于其单测给人的印象——单测全部用原始字符串，而两个执行点都在扫描 JSON 序列化后的形式。对报告的含义：引用该声明时保留"结构性隔离"表述、去掉"文本闸严密"的暗示；同时这是一个可上游反馈的具体 bug（修复方向：逐字段扫描原始值，或字符类兼顾 `\"` 转义并补齐 task_outcome/score_cut 词项）。

### 3.3 Q3：公开产物能复核什么（`sha256sum -c` + 全量离线测试）

- `sha256sum -c SOURCE_SHA256SUMS`：**316/316 全部 OK**，与 RELEASE.json `workspace_source_files: 316`、`source_manifest_sha256: 84812e69…` 一致。
- 离线测试套件（`python3 -m venv .venv && .venv/bin/pip install -e '.[test]' && PYTHONPATH=research .venv/bin/python -B -m pytest -q research/tests`）：**715 passed, 97 skipped, 205 subtests passed, 0 failed**（16.45s，纯 CPU）。skip 项为需要 RoboDojo/历史归档的测试——与 CONTRIBUTING.md "Tests that need RoboDojo or historical files report the unavailable prerequisite as a skip" 一致。
- **能复核的**：机制层全部（封存/校验、检索、资格判定、发布校验、信息边界、demo 端到端）；`snowball demo` 输出 snapshot SHA-256 与三个事件 ID（本线程实测通过）。
- **只能审计、不能重算的**：论文全部仿真数字。56.50% RoboDojo 需 Isaac Sim 5.1 + RoboDojo 适配层 + 冻结 layouts，这些在**受限 deployment bundle** 里（`docs/reproduction.md`："The reference overlay and historical layout manifests currently require access to the restricted deployment bundle"），公开仓不含；本机亦无 Isaac Sim。held-out 27.3%→35.5%（133/480→171/480）与 Franka 真机数字同理只能审计协议描述。
- **口径对账**（写报告时必须分清）：56.50% 是五维**宏平均** SR（RoboDojo 官方口径："mean across the five capability dimensions, rather than across all tasks"，RoboDojo 论文 Sec 3.1.3），池化口径为 1,167/2,100=55.57%；RELEASE.json `deployment_reference` 的 deposit_coin 22 集封存链 10 成功（45.5%）与论文 Table 3 的 Deposit Coin 26.7%（40/150，累积库消融）**协议不同，不可互换引用**。

### 3.4 Table 3 token 悖论的代码级账目（推断，非仿真实测）

论文 Table 3：全库 34.7% 池化成功 vs 两层（去案例）32.3% vs append-only 31.3%；而 token 上**全库比两层省 17.9%、比 append-only 多 8.6%**。去掉一层反而更贵，机制上我们的账目如下（标注：代码级推断，依据下列源码事实，未跑仿真验证）：

1. **案例是"一次写入、多次文本读取"的压缩层**。案例文本 ≤1800 字符（cases.py:127 强制）、知识文本 ≤1800 字节（knowledge_publication.py:174）、单次查询读预算 6000 字节（reading.py:76）。有案例层时，执行 VLM 对"当时发生了什么"的追问以文本卡消化；去掉案例层后，同样的解释需求只能反复打开**带图像的原始证据页**（manager 证据读取按 selector 整组交付、带 JPEG，`management/evidence.py` 与 `manager.api.evidence_max_images` 页上限），图像 token 远贵于文本卡。
2. **两层变体的知识条目被迫变长**：没有案例承接"未决细节"，知识语句要自带更多上下文 → 语句更大 → 6000B 页装得更少 → 更多页/更多查询 → token 上升。这与官方测试验证的"搜索不切碎语句、超限降级 navigation"行为一致（`test_hybrid_retrieval.py`）。
3. **append-only 便宜在省掉修订成本**：修订要求"按记录版本重读被引案例"（reproduction.md 明文，publication.py 强制），即每次 revise 前都要付证据重读成本；append-only 免了这笔，但代价是错误知识无法修正（成功率高 3.4pp 的差距）。附录 C 还披露准备阶段最多内联 2 条知识、至多选 12 条 ID（Listing C2），上下文前缀有硬界。
4. 交叉验证：Table 3 中 Deposit Coin 全库 3.66M vs 两层 4.67M（−21.7%）——短任务、少图像的任务差得少；Play Stacking Toy / Make Toast / Fill Pen Holder 这类多步骤、多观测任务差 19–24%。与"图像重读是主要变量"的推断相容。

---

## 4. 前作与邻里坐标（均实读）

**直接承重前作**：
- **RoboDojo（2607.04434，基准）**：42 仿真任务 = 12 泛化 + 6 记忆 + 8 长程 + 8 精密 + 8 开放，每任务 50 集、共 2,100 集；总分按五维宏平均（"preventing dimensions with more tasks from dominating"）。SnowBall 全部仿真结论的协议地基。
- **PyRUA-Lean（2610.01939，harness 谱系前身）**：GPT-6 Astra 把原语写进 Python cell、本地检查重试、只回传请求的图像/状态；RoboDojo 51.6% SR（原公开榜第一）。SnowBall 改的两刀：**放弃代码合成回到动作原生**（直接发 EEF 位姿目标 + 分段计划预览），再加经验库——62.91 Score / 56.50% SR 对 55.26 / 50.35%。
- **EmbodiedEvo（2610.18867，最强 agent 基线）**：把经验蒸馏成 code Skills + Lessons；RoboDojo-Sim 自报 44.48 Score / 37.82% SR。SnowBall 不写代码、保留原始证据层、执行器可回看。

**横向邻里**：
- **RoboHarn-Evo（2609.37583）**：结构最近亲——分层物理知识（Task Knowledge + Action Knowledge）+ 物理反馈修订 + 适用性更新（RMBench +24.2pp）。差异：无执行器直读原始证据层、无 host 端引用核验。
- **PhysMem（2602.20323）**：test-time 记忆，**verify-before-apply**（新观测检验通过才晋级知识）。SnowBall 反其道：候选直接给 VLM、host 不做物理裁决，靠"条件标注 + 事后修订 + 反例保留"兜底——两种哲学的对照是报告的好素材。
- **LEXP（2610.41320）**：最接近的"lessons + 适用条件 + 上下文反馈"harness（真机 12 任务 63.9% vs 裸 Astra 5.6%）；SnowBall 多出证据链回看与引用核验。
- **ASPIRE（2607.00272）**：code-as-policy + 技能库 + 进化搜索；对照出 SnowBall"动作原生"定位。
- **GPT-Policy（2609.19138）**：同属"冻结 VLM + 上下文"，但上下文是**外部演示**；与 SnowBall 的**自我经验**形成"经验来源"轴上的对照。

---

## 5. 与仓库记忆的连线

- **学习通道阶梯**（2026-09-22 记忆）：纯上下文 → context 指挥权重 → 权重固化。SnowBall 是第一级（纯上下文经验复用）的精心实现——用"条件 + 证据链 + 修订"回应了同日记忆里 GPT-Policy 的"演示双刃"发现；但论文同样**未测"经验库何时误导"**（消融只证净收益 +3.4pp，无失败模式分析）。
- **AIRD/Beyond Final Scores**（2026-08-17 记忆）：经验复用对弱模型收益最大、harness 收益不跨任务族。SnowBall 只用了最强的 GPT-6-astra，"条件化经验库对弱模型是否放大收益"未测——是天然的下一步判别实验。
- **RoboDojo-Mirror 分母审计教训**（2026-12-01 记忆）：引用 56.50% 时必须注明宏平均口径，并与池化 55.57% 并列；任何"X% 的失败由 Y 解释"都要先画样本漏斗。
- **MEMORY.md 关注项**（快/慢权重与经验固化）：SnowBall 证明了 context 级固化的工程上限（+3.4pp、token 可控）；它不改变权重，因此与"低成本固化入深权重"的支线是互补而非竞争关系。

---

## 6. 开放问题与确切卡点

1. **RoboDojo 完整仿真复跑不可行**：本机无 Isaac Sim（无 GPU、NVML 驱动失配），且 RoboDojo 适配层/冻结 layouts 在受限 deployment bundle 中（`docs/reproduction.md` 明言需要访问权限），公开仓不含；Colab T4 同样缺 Isaac Sim 环境与受限资产。→ 56.50% 与 27.3%→35.5% 只能走 3.3 节的审计路线，已如实标注。
2. **"经验库何时误导"未测**（论文缺口）：所有消融都是净收益；没有"检索到的旧经验在什么条件下导致错误动作"的失败模式分析。GPT-Policy 的演示双刃现象是否在自我经验库上复现，需要带失败归因的对照实验（依赖仿真，卡点同上）。
3. **弱模型收益曲线未测**（论文缺口 + AIRD 记忆方向）：换小底座后条件化经验的边际收益是否放大。
4. **Q2 缺口的上游修复**：`text_available` 的字符类 `[\"\x27]` 与 JSON 转义的相互作用、以及 task_outcome/score_cut/值集词项缺失——可作为 issue 反馈给仓库；修复后重跑 `probe_q2_privilege_gates.py` 应全部转为 BLOCKED。
5. **token 悖论的定论**：3.4 节账目是代码级推断；定论需在 RoboDojo 上对三层/两层变体做逐阶段 token 分解（卡点同 1）。

## 7. 复跑命令

```sh
# 探针（CPU、免凭据、免安装；仓库在 code/snowball-probe）
cd code/snowball-probe
PYTHONPATH=research:research/tests python3 probe_q1_condition_audit.py   # → results_q1_condition_audit.json
PYTHONPATH=research:research/tests python3 probe_q2_privilege_gates.py   # → results_q2_privilege_gates.json

# 离线测试套件（Q3）
python3 -m venv .venv && .venv/bin/python -m pip install -e '.[test]'
PYTHONPATH=research .venv/bin/python -B -m pytest -q research/tests      # 715 passed, 97 skipped
sha256sum -c SOURCE_SHA256SUMS                                            # 316/316 OK

# 结果图
.venv/bin/python -m pip install matplotlib
.venv/bin/python draw_probe_figure.py   # → runs/2026-12-08-snowball-mincount/assets/snowball-fig3-probe-results.png
```

## 8. 资产与证据来源标注

| 资产 | 路径 | 来源 |
|---|---|---|
| 图1 论文总览 | `runs/2026-12-08-snowball-mincount/assets/snowball-fig1-overview.png` | 论文 Figure 1（仓库自带 `assets/paper-overview.png`，1570×814） |
| 图2 执行与经验管理 | `assets/snowball-fig2-execution-memory.png` | 论文 Figure 2（自仓库 PDF 300DPI 裁剪，2220×1580） |
| 图3 探针结果 | `assets/snowball-fig3-probe-results.png` | 本线程自绘（Q1 字段审计 + Q2 闸门矩阵） |
| Q1 探针/结果 | `snowball-2612.05284/code/probe_q1_condition_audit.py` + `results_q1_condition_audit.json` | 独立核验 |
| Q2 探针/结果 | `code/probe_q2_privilege_gates.py` + `results_q2_privilege_gates.json` | 独立核验 |
| 离线测试/哈希对账 | 见 3.3 节命令与数字 | 独立核验 |
| 论文数字（56.50%/27.3→35.5%/Franka 75% vs 42.5% 等） | 论文 Table 1/2/3、Sec 4 | 论文自报（本轮未复算仿真） |
| token 悖论账目 | 本 README 3.4 节 | 代码级推断（明确非实测） |

README 引用的关键行号（供复查）：`hybrid.py:11-13,17-23,67-118,193`；`library.py:103-271（default_eligible 263-266）,319-397（可见性过滤 377-381）,431-504`；`qualification.py:15-19,30-37,91-121`；`information.py:25-35,43-62,97-104,107-121`；`cases.py:125-131`；`knowledge_publication.py:50-64,174`；`memory.py:113-121`；`experience/reading.py:76`；`knowledge.py:37`；`storage/schema.py:5-54`；`storage/catalog.py:25-29`。
