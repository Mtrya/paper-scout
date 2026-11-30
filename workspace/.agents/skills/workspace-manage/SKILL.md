---
name: workspace-manage
description: "Paper Scout 的工作区布局、命名规则、产物追踪与清理策略、运行包校验器、分支/PR 收尾,以及 INDEX.md 覆盖日志。"
user-invocable: false
---

# workspace-manage

## 布局

```text
.
├── memories/
│   ├── MEMORY.md                         # 近稳定的研究方向入口
│   └── <date>-memory.md                  # typed 跨巡航记忆
├── papers/<area>/<slug>-<id>.md          # 下载的论文或研究文章 Markdown
├── code/                                 # 忽略的实验台,用于外部信号工作
├── drafts/                               # 忽略的 DocxXML、媒体与暂存产物
└── runs/
    ├── INDEX.md                          # 覆盖日志 / 去重事实源
    └── <run-id>/                         # 持久运行包
        ├── report.docxxml                # 已交付报告的源文件
        ├── checklist.md                  # 人工完成闸门
        ├── assets/                       # 面向报告的资产与小型结果产物
        └── <thread-id>/                  # 论文、文章或跨作品研究线程
            ├── README.md                 # 保留证据时必需
            ├── code/                     # 可选保留的探针、脚本、复现
            └── patches/                  # 可选保留的针对外部代码的补丁
```

一个线程是一个持久的调查单元。它可以是一篇论文或研究文章、一次跨作品比较、一个方法问题、一条代码路径,或一个由候选池激发的可建造想法。当仅依赖精读、跨论文三角验证、源码追踪或数学推导而无需自写脚本/补丁时,线程目录可以只含 `README.md`;当没有任何有意义的外部信号可以保留时,线程目录也可以只含 `BLOCKER.md`。

## 命名

运行 id 以日期开头、尽量可读,例如 `2026-06-07-cosmos3-grail-qwenvla`。论文集没有现成名字时,不要硬造花哨的 slug。

文本缓存文件以标题 slug 开头、论文或文章 id 结尾,归入固定的规范研究方向目录(优先复用已有目录,不要自造单复数或近义变体如 `world-model/`、`wam/`、`llm-agents/`、`linear-attention/`;规范目录为 `world-models/`、`vla/`、`robotics/`、`control/`、`perception/`、`agents/`、`architectures/`、`systems/`,细则见 `papers/README.md`):

- `papers/vla/robosemanticbench-2606.02277.md`
- `papers/world-models/cosmos3-2606.02800.md`

线程 id 要可读且稳定:

- `runs/2026-06-07-cosmos3-grail-qwenvla/cosmos3-2606.02800/`
- `runs/2026-06-07-cosmos3-grail-qwenvla/action-tokenization/`

## 目录规则

- `memories/MEMORY.md`:被追踪的近稳定研究方向入口,不作为逐轮索引。
- `memories/<date>-memory.md`:被追踪的跨巡航记忆;条目 schema 与检索规则遵循 `memory-manage`。
- `papers/`:被追踪的持久论文与研究文章文本缓存。
- `code/`:忽略的实验台。在这里克隆仓库、创建虚拟环境、跑实验、给上游代码打补丁、写临时探针。不要把有用工作的唯一副本留在这里。
- `drafts/`:忽略的暂存区。随意覆盖。绝不把持久内容放在这里。
- `runs/<run-id>/report.docxxml`:被追踪的已交付报告源文件。
- `runs/<run-id>/checklist.md`:被追踪的人工完成闸门。
- `runs/<run-id>/assets/`:被追踪的扁平目录,放面向报告的资产与小型结果产物。
- `runs/<run-id>/<thread-id>/README.md`:被追踪的说明,解释保留的代码或补丁。
- `runs/<run-id>/<thread-id>/code/`:被追踪的、值得保留的精选代码。
- `runs/<run-id>/<thread-id>/patches/`:被追踪的、值得保留的精选补丁。
- `runs/<run-id>/<thread-id>/BLOCKER.md`:无法保留代码或补丁证据时,被追踪的障碍说明。
- 工作区根目录:不放散落的运行脚本或临时输出。

## 产物策略

暂存之前,检查 `.gitignore` 与实际状态:

```bash
git status --short --ignored
git check-ignore -v <path>
```

绝不强制添加被忽略的文件。如果某个被忽略的文件应当持久化,先把精选的副本、补丁、结果或 README 移入正确的被追踪运行包。

需要追踪:

- `memories/` 下的长期入口与日期记忆
- `papers/` 下的论文 Markdown
- `runs/<run-id>/report.docxxml` 已交付报告源文件
- `runs/<run-id>/checklist.md` 运行清单
- `runs/<run-id>/assets/` 下面向报告的资产
- `runs/<run-id>/<thread-id>/` 下的线程证据
- `runs/INDEX.md`

确认交付后清理:

- `code/` 回到只剩 `README.md`
- `drafts/` 回到只剩 `README.md`
- 其他被忽略的暂存,仅在持久证据已晋升之后清理

## 体积预算

运行包只装精选证据,不装原料。校验器在 prepublish 与 final 两种模式下强制:

- 单文件 ≤ 2MB,运行包总量 ≤ 20MB(常态应远低于上限;逼近上限说明有原料误入)。
- 权重与 checkpoint(`.npz`/`.pt`/`.pth`/`.ckpt`/`.safetensors`)永不进运行包,`runs/` 下由 gitignore 拦截。

原始产物一律不进包:评测帧条、关键帧抽取、逐 episode trace、原始模型输出大文件、录制的演示包、下载的数据集。它们要么留在被忽略的工作区 `code/`(本轮内可用),要么由入库脚本确定性重建——README 写明重建命令即可。入库的是脚本、补丁、汇总指标、小尺寸结果图,以及报告引用的精选图。

报告图入库前压缩:最长边 ≤1600px;PNG 经 `optimize=True` 保存后仍超 2MB 的,量化到 256 色。原始分辨率已在飞书文档里,仓库留的是可读档案,不是像素级原件。

## 校验器

把校验器当作运行契约中可机器检查的子集。清单仍然是更广的人工契约。

发布前运行:

```bash
python3 .agents/skills/workspace-manage/scripts/verify_run.py runs/<run-id> --mode prepublish
```

交付、清理与索引更新之后运行:

```bash
python3 .agents/skills/workspace-manage/scripts/verify_run.py runs/<run-id> --mode final
```

校验器检查:

- `report.docxxml`、`checklist.md`、`assets/` 存在。
- `report.docxxml` 含有至少两个不同的 `[[figure-anchor:...]]` 锚点。
- 至少存在一个线程目录。
- 每个非保留的运行级目录都是合法线程。
- 线程要么是 `BLOCKER.md`,要么是 `README.md`(可单存阅读/追踪/推导证据,或搭配 `code/`、`patches/` 或两者兼有);README.md 与 BLOCKER.md 都必须非空——零字节或纯空白的说明文件不构成证据。
- 存在的 `code/` 或 `patches/` 目录内至少有一个非空文件。
- `report.docxxml` 与 `report_group.docxxml` 的正文不含伪 LaTeX(`<latex>`、`<pre>`、`<whiteboard>`、`<code>`、链接与锚点之外的 `\命令`、`^`、单字符下标——含希腊字母下标——即 FAIL);`assets/figures.json` 的图注同理(图注不渲染 `<latex>`,允许 Unicode 下标)。
- style lint(硬伤底线):模型口吻、Markdown 泄漏、三段式版面标签("是什么/为什么/怎么样")、以及论文内部坐标(式号、附录号、`snake_case` 标识符)进正文 FAIL;图注同理(式号/附录号 FAIL,`snake_case` 与非通用全大写缩写 WARNING)。不再对否定比例、段落字数、禁用词、破折号或加粗密度做机械 lint。
- 体积预算:单文件 ≤ 2MB、运行包总量 ≤ 20MB、无权重/checkpoint 扩展名。
- final 模式下 `code/` 和 `drafts/` 只剩各自的 README 标记。
- final 模式要求 `runs/INDEX.md` 提到该运行 id。

## 清单模板

`runs/<run-id>/checklist.md` 是本次巡航的人工完成契约。发布前它必须存在且全部为真,但它不被机器解析。

```md
# Paper Scout 巡航清单

## 运行
- 运行 id:
- 覆盖时段:
- 报告:
- 飞书文档:
- 子代理模型分配(调查 / 写作与装配 / 冷读):

## 研究契约
- [ ] 报告前置的是从论文加外部信号中赢得的洞见,而不是论文内容的重组。
- [ ] 每个深度线程都有建设性的研究动作,或一个精确的障碍说明。
- [ ] 关键论断有代码、探针、补丁、相关工作、数据样本、推导、产出物支撑,或明确陈述的障碍。
- [ ] 报告讲清了这次巡航学到的、仅靠重读论文文本无法看出的东西。

## 报告契约
- [ ] 报告可扫读:清晰的开篇综述、有力的分节、教学型示意图与实验图/表/公式、错落有致的飞书富文本脚手架;读者读完后能复述每条深度线程的核心判断。
- [ ] `report.docxxml` 中至少有两个图锚点。
- [ ] 全文提纲与各线程提纲范围匹配;提纲标明线程开场锚点,每份简报含白板底稿(矛盾、切口、判定边界)、关键原文素材、叙事提纲、衔接契约、图示计划(含教学型示意图)与硬约束,写手只获得其职责所需的提纲与材料。
- [ ] 每个深度线程先给具体问题/失败案例再引入符号与前作,机制从剥离后的简化情形讲到真实系统。
- [ ] 预检阶段已核对系统上下文与工具接口中的可选子代理模型别名(记入 `drafts/models.md`),写作、装配与冷读已显式选用写作与结构判断俱佳的模型并在本清单顶部写明实际使用的模型别名(仅当系统上下文与工具均未公布任何可选别名时才允许回退,并写明核对依据)。
- [ ] 深度线程读起来像同事摊开论文在白板前讲透(提前回应读者会追问的问题),而不是填模板、堆砌事实或纯 `<p>` 灰砖墙。
- [ ] 轻量留意的论文与深度线程被干净地区分开。
- [ ] 事实与深度锐评关、冷读者顺序首读关全部通过,冷读仅基于正文与图注、能分辨论文结论与自得判断、结构性修订后已重读。

## 保存契约
- [ ] 持久证据在线程目录中。
- [ ] 面向报告的资产在 `assets/` 中。
- [ ] `code/` 和 `drafts/` 不持有持久工作的唯一副本。
- [ ] 工作区校验器 prepublish 模式通过。

## 发布契约
- [ ] 报告已发布。
- [ ] 用户通知已送达,或无 `lark-cli` 时已走仅本地兜底。
- [ ] `runs/INDEX.md` 已更新。
- [ ] 工作区校验器 final 模式通过。
```

## INDEX.md

持久去重日志。只追加,新的在前。

**侦查之前先读。**按去重规则执行:
- 若当轮为精简聚焦任务,跳过此前所有已覆盖的论文与研究文章;
- 若当轮为深入实验任务,跳过此前被标为实验级覆盖的论文;仅核验级覆盖或只在短名单出现的论文,值得补做真实实验时允许发起升级深挖(除非被明确指示);
- 短名单中的论文或文章如仍相关且及时,可以再次出现。

记号按论文粒度读:一篇论文是否实验级覆盖,看它是否与 `实验` 记号关联,不看所在线程的整体深度。历史条目的深度线程没有证据级记号时,从条目正文与运行包判断该线程的覆盖深度。

**确认交付后追加。**记录:

- 运行日期/时间
- 覆盖时段
- 飞书文档 URL
- 运行包路径
- 深度线程,带证据级记号:`实验`(含真实权重/数据的实验或实测探针)或 `核验`(精读、源码追踪、推导、轻量核验)。记号挂在论文 id 上;线程覆盖多篇且深度不同时逐篇标注——`<thread> (实验, <id1>; 核验, <id2>)`,深度一致或单篇时合并——`<thread> (实验, <id1>, <id2>)`;不围绕单篇论文的线程,记号标在线程名上
- 已覆盖论文与文章
- 短名单论文与文章

科学空间文章以 `scientific-spaces:<archive-id>` 作为覆盖 id,博客文章以规范 URL 作为覆盖 id,并在深度线程或背景中保留原站 URL;若文章与论文共同构成一个线程,两者都记录。条目保持简洁,不要改写历史。

## 预检

1. 确保 `memories/`、`papers/`、`code/`、`runs/`、`drafts/` 存在,缺失则创建。
2. 读 `runs/INDEX.md`(如存在)。
3. 按 `memory-manage` 完成与本轮主题相关的记忆检索。
4. 运行前检查 git 状态。如果工作区有无关改动,停下并报告。
5. 在分支上开始本次巡航,而不是 `main`/`master`。使用形如 `scout/YYYY-MM-DD` 或 `scout/YYYY-MM-DD-<topic>` 的分支,撞名时加后缀。
6. 趁上下文干净、尚未发生压缩,核对系统上下文(如 `<system-reminder>`)与子代理工具定义中公布的可选模型别名及适用定位,写入 `drafts/models.md`(若确实均未公布任何可选别名,也在该文件中写明核对依据)。`drafts/models.md` 属于暂存文件,收尾阶段随 `drafts/` 一并清理。
7. 绝不把候选池或暂存写进 `runs/`。

## 收尾与 PR

在飞书文档已创建、媒体已插入、用户私信已送达(或已走仅本地兜底)、`runs/INDEX.md` 已更新之后:

1. 按产物策略把所有持久材料移入被追踪的位置。
2. 清理被忽略的暂存,使 `code/` 和 `drafts/` 只剩各自的 README 标记。
3. 运行最终校验:

```bash
python3 .agents/skills/workspace-manage/scripts/verify_run.py runs/<run-id> --mode final
```

4. 检查 `git status --short`。它应该只显示持久的日期记忆、论文缓存、运行包和 `runs/INDEX.md`。
5. 只暂存持久产出:

```bash
git add memory papers runs
```

6. 用以运行为中心的信息提交,例如 `Add 2026-06-07 paper scout report`。
7. 推送分支并创建 ready-to-review 的 PR(不要创建 draft PR)。
8. 等待 CI 通过后合并,然后切回 `main` 并同步最新状态:

```bash
gh pr checks --watch
gh pr merge --squash --delete-branch
git switch main
git pull
```

9. 如果推送、PR 创建或合并因认证/网络不可用而失败,停下并报告分支名、提交 SHA 和确切的失败原因;不要强行收尾。
