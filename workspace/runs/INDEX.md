# Run Index

Compact coverage log and dedup source of truth, newest first. Before serious scouting, read this to avoid repeating papers or research threads already covered. After each delivered run, append one block. Run reports and preserved evidence live in `runs/<run-id>/`, not here.

Entry format:

```
## YYYY-MM-DD — <period covered>
- Doc: <url>
- Run: runs/<run-id>/
- Deep threads: <thread name> (实验, <paper ids if any>), <thread name> (实验, <id1>; 核验, <id2>)
- Covered papers: <id>, <id>, ...
- Shortlisted papers: <id>, <id>, ...
```

证据级记号挂在论文 id 上:`实验`(含真实权重/数据的实验或实测探针)或 `核验`(精读、源码追踪、推导、轻量核验)。线程覆盖多篇且深度不同时逐篇标注,深度一致时合并;不围绕单篇论文的线程,记号标在线程名上。历史条目(2026-11-19 之前)无此记号,覆盖深度从条目正文判断。

## 2026-12-07 — 2026-11-30 至 2026-12-07（聚焦巡航：NeDO 与边界校准，1:1）
- Doc: https://fudan-nlp.feishu.cn/docx/XIVKdDjawoD0SaxEjqmcgf8hnBc
- Run: runs/2026-12-07-nedo-boweow/
- Deep threads: Neural Deformable Optimizer 学习型迭代求解器的接口边界解剖：梯度空间结构、尺度量级 vs 自适应、DAT 共生机制与 MPM 结构对比轴 (实验, zhoujingyu.com/nedo; 核验, VBD 2403.06321, DAT, MLS-MPM, Metamizer/FNOPT), 无监督分词的边界校准（BOW/EOW）：贝叶斯桥、2n 转移折叠与自举估计质量瓶颈 (实验, spaces:12036; 核验, spaces:3956, P06-1085, P18-1007)
- Covered papers: zhoujingyu.com/nedo（NeDO，无 arXiv/HF 编号，2026-12-04 发布）, spaces:12036, spaces:3956, P06-1085, P18-1007, MLS-MPM（Hu et al. SIGGRAPH 2018）
- Shortlisted papers: 2612.05284, 2611.38651, 2612.07395, FrontierCS 2（BAIR 博客 2026-12-03）
- 核心结果: NeDO 侧（官方仓+权重已开源，Colab T4 13 臂反事实+Q4）：发布版为简化推理配置（khis=1、scale 限幅 [−1,1]、无 Π_s、无训练代码）；梯度空间结构是硬边界——零/常数/混洗梯度分别第 8/27/54 步发散（幅值相同、结构破坏即崩）；尺度头量级承重（冻结 1.0 首步梯度比暴涨约 600 倍、全程不收敛、末态能量 488.6）、冻结正确量级 1e-4 末态能量相当（3.85 vs 3.80）但末 32 步残差 0.0474 vs 0.0071、末步 0.0809 vs 0.0038（自适应头优 6.7–21 倍）——首报「冻结略优于学习 scale」系 post20=[20:] 窗口伪影，第一关复算抓出；K 扫描末态能量 K=10 即饱和（218.8→3.72 约 60 倍，K≥10 平台 3.72–3.81）、K=10 残差 0.128 优于 K=15 0.167（接触混沌）；DAT 真实发生（470/2400 迭代、峰值步 36% 顶点、全程仅 0.23% 槽位）且不锁死（156/160 步端点梯度下降，仅 47 步严格单调——「严格单调」首报系端点比较被第一关抓出）；hist_predicted 臂排除历史记账一阶因素（0.121 vs 0.167，不发散）；DAT-off 数值稳但能量 +72%、拉伸 +19%、本场景未进入硬保证承重区间（ε=1e-5 候选代理 DAT on/off 全程 0——代理口径，非论文精确三角形对）；Q4 two-layers 复现规模逐项吻合（23,059/45,411、零相交代理、K=5 末帧 0.72mm vs K=20 0mm）但 T4 速度 2.9–3.45 eff-FPS 且 K=20（8.69s）反快于 K=5（10.33s）——短程计时被固定开销污染，不做硬件线性折算；MPM 对比轴（论文全文未提 MPM，本轮自建）：MLS-MPM 原文与参考实现为显式 P2G–G2P，「隐式增量势能同构」标为分析外推；mesh-FEM+DAT 在薄壳自接触+硬无穿透结构性占优、MPM 在拓扑变化占优、学习接口可挂但 DAT 截断需要三角面片对不可移植。边界校准侧（本机 CPU 复刻探针，4,000 句/65k 字带真词表合成语料）：等价性关卡全过（退化臂 q≡0.5 与经典臂逐位一致——q≡0.5 对所有路径统一平移 l·log0.5、argmax 不变）；消融 0.516→仅 BOW 0.657/仅 EOW 0.654/完整 0.684（边界精度 0.9996）；真词表上限臂（反事实）0.995——机制方向正确、收益几乎全卡在 V₀ 估计质量（粘连块把 q(「的」) 稀释到 0.175，真值≈1；完整臂单字命中 2,920 vs 仅 BOW 6,429 vs 上限 17,296）；词级 F1 仅 BOW（0.355）反超完整（0.277）、λ=2 只恢复到 0.279——EOW 因子对估计污染不对称敏感；迭代自增强实锤（q(「的」) 0.175→0.052→0.041→0.043→0.041 非严格单调，整体 F1 平台化掩盖）；稳健性反证（第一关抓出后披露）：order=4 时仅 BOW 0.739 反超完整 0.674（增益仅 +0.011）、仅 EOW 0.660 无增益，seed=1 0.512→0.679——「完整校准最优、两因子协同」的排序依赖配置；Goldwater 2006 的 p# 恒定几何分布恰是 EOW 的常数 q 简化版（实测 0.5 最好）、无上下文 Unigram 的精确 ML 解是整段不切；Kudo SP-Unigram 无边界随机变量、BytePiece 不预切分故必须显式建模边界（一半设计、一半评测配置）；BytePiece 官方从未发布边界正确率评测、0.9.1 关校准两遍 BPB 已低于 0.9.0 开校准三遍（+6% 压缩率系 0.8.3→0.9.0 同剪枝口径、单域 11–26%）。
- 备注: 用户点名 NeDO 且特别关注与 MPM 等传统可变形体仿真方法的比较（MPM 轴为独立小节+自绘对比图，增量势能同构标明显式/隐式口径与事实/推断边界）。机器人/仿真轴 × NLP/数学轴 1:1，跨主题观察：不动经典框架骨架、把修正外挂到结构不变量上（NeDO 保增量势能与收敛语义、边界校准保 Viterbi 拓扑与复杂度），天花板由外挂信号质量决定——边界校准线实测（0.684 vs 0.995）、NeDO 线仅对抗性注入（未测外推，第一关降级后如实分线）。本机无 GPU，NeDO 全部实验 Colab T4（余额约 170 CU）；zenmux 后端当日瞬时故障（三实例连败），第一关复核与冷读均换 fnlp/nex-n2.6（仍与写手 gemini 异模）；调查与写手中断型故障两次（NeDO 调查员、BOW/EOW 写手），前者凭产物落盘判定收货、后者由主代理按核实数字接管修订。

## 2026-12-06 — 2026-11-29 至 2026-12-06（聚焦巡航：Peel 与 ProbFormer，1:1）
- Doc: https://fudan-nlp.feishu.cn/docx/XGZ7dm2YOozr4jxgMjEco0mIn5e
- Run: runs/2026-12-06-peel-probformer/
- Deep threads: How to Peel with a Knife 主观削皮品味的标签口径审计与 Kendall 剥离力学补全：撕裂墙、切穿天花板与奖励加权克隆的饱和边界 (实验, 2603.03280; 核验, 2303.04137, 2410.09309), ProbFormer 一阶解析方差传播的保真度解剖：注意力单向高估、残差稀释、K=4 初始化噪声与 SD3 反事实 (实验, 2612.05810; 核验, 1805.11327, 2310.11142, 2502.20946)
- Covered papers: 2603.03280, 2612.05810, 2303.04137, 2410.09309, 1805.11327, 2310.11142, 2502.20946, 2612.03329
- Shortlisted papers: 2612.00725, 2612.02942, 2612.02442, 2612.05086
- 核心结果: Peel 侧（代码已发布 toruowo/how-to-peel @c831b22）：全部“定量”成分是单人专家盯腕部相机视频打的离散标签（6 档厚度 + 0–9 整轨分；奖励合成 local_r<0.1 坏档一票否决、否则 0.8·local+0.2·global；2Hz vs 代码 segment_len=15 帧≈0.67Hz 三倍口径差，约 1.1 万 vs 3.2 万段级标签）；"up to 40%"= 苹果单品类 n=5 的 3/5→5/5（区间 [57,100]），土豆 +20pp、黄瓜基座即 100%；跨品类近邻迁移均值 73.3% 而博客至今仍标 over 90%；Kendall 补全力学层：θ<22.3° 皮先撕裂（张力饱和 15N vs 抗撕 7.5N）、N>N_cut≈39.6N 切穿失控（N_cut∝b_eff：钝刀更难切穿）、受控带自稳/切穿正反馈失稳——与失败分型假设映射（论文未测材料参数）；RWBC 合成解剖：β=2 ESS 仅 25.3%、clamp(max=20) 在 β≈1 即触顶、β↑ 反使 ESS 回升 40.5% 而位移停止增长；源码断层：部署 lam=0.5 vs 训练 0.7、加权用真实标签而非 predicted preference、基座权重未发布、土豆数据 COMING SOON、Dropbox JS 门禁记 blocker。ProbFormer 侧（官方仓逐行）：解析传播=一阶 delta method+对角闭式（算子级标定吻合 1e-8）；注意力单元方差 2.37×/3.0× 单向高估且排序 Spearman 0.305，整块被残差稀释至 1.0003 近无偏、级联 6 块 1.006–1.024、排序 0.9385→0.9892（保真度口径）；K=4 初始化 χ²₃ 中位相对误差 0.532、掩码两两 Jaccard 0.546（重合率 71%）/对真值 0.575；消融薄边际：Boundary 简版 0.662 vs 全量 0.665——逐块传播只值 0.003，初始化拿走总增益 0.015 的大头；SD3-Medium 反事实（6 提示词×前 3 步）：base 0.3419 > random 0.3300 > uncertainty 0.3251，不确定度掩码与随机不可分；18 条轨迹逐块 trace：方差中位增长 1.27e7×、排序与初始化块 Spearman 首块 1.0→末块 0.105（漂移口径）、top10 份额 0.111→0.218；代码自述"noise-sensitivity descriptor, not calibrated posterior uncertainty"是准确身份；仓库实有 backbones/flux.py（FLUX.1-dev 路径），仅 SD3.5/LoRA/融合算子被拒。
- 备注: 机器人轴+架构/数学轴 1:1，两线同答“不动主干、把目标外化为旁路信号”（跨主题观察）。本机 GPU 失配全程 CPU + Colab（SD3 bf16 推理，余额约 184 CU）。冷读者四轮连环抓出真问题（Jaccard 71% 换算缺失、b_eff 方向与线程 README 同源笔误、Jazbec 双重身份、FLUX/SD3 代码边界、τ 一票否决方向），第一关五轮补核——聚焦流的写作与审校不降标得到兑现。BAIR《Fantastic ML Discoveries》（2612.03329，专家核证 48 任务基准、FanML-Alchemy r=0.92）以推荐通读收录。

## 2026-12-05 — 2026-11-28 至 2026-12-05（聚焦巡航：Recurloop 与 WTM，1:1）
- Doc: https://fudan-nlp.feishu.cn/docx/E8hQdQ07XoanDBxxdYuc4Zgvnhg
- Run: runs/2026-12-05-recurloop-wtm/
- Deep threads: Recurloop 双轴循环的运行时承重分解：反馈存在/携带内容/门控方向/注入剂量四级反事实与 Standard 双语义 (实验, 2612.03907; 核验, 2608.08888, 2611.34923), World Turing Machine 读写共享路由的代数身份：delta-rule 对齐、无擦除分歧与涌现组织的容量条件 (实验, 2612.00140; 核验, 2605.22791)
- Covered papers: 2612.03907, 2612.00140, 2608.08888, 2611.34923, 2605.22791
- Shortlisted papers: 2612.03216, 2612.04257, 2612.05396, 2612.05210, 2612.06322
- 核心结果: Recurloop 侧（官方 113M 真实权重+逐行源码核验）：推理期切断横向反馈 CE 2.9829→4.8024（+1.82 nat）、QA-BPB +47%——对论文训练期消融差 0.023 nat 约 79 倍（跨语料粗比口径）；pass1≡α=0 逐批一致（max|Δ|=8.1e-6，残差唯一来源为每趟 H⁰ 噪声种子，同种子逐位一致）——K 趟是平行独立分支而非深度延续，pass1≡α=0 是计算图的结构性恒等；四级反事实排序：反馈存在（+1.82）≈携带内容（+1.30）>>门控方向（+0.46）>注入剂量（+0.11），"剂量断崖"撤销（初版探针双乘 α 实现错误，经第一关独立复算抓出后修复重跑）；官方 latency 的 Standard 是无反馈语义（(1,1,False)，940.88≈论文 942.9）而论文正文写 conditioned on h_prev；GSM8K 75 题三臂 2.67→5.33→10.67%（端点 4×，Fisher p=0.68/0.37/0.098 单步不可分辨），论文 11.75% 的表格解码口径未随代码公开；T4 复测 FP(2) 保留 93.3% 吞吐（H100 86.6%）、Cached(2) 比值 0.956 vs 0.952、TTFT 2.06×/论文 1.95×；训练代码未发布（7:1 schedule/Eq.5/BPTT 均自报），Boxes 1.3B 两臂对照记 blocker（harness 已验证）。WTM 侧（无官方代码，推导+合成重实现）：Content 更新逐槽展开即 delta-rule（写键=槽的归一化读出分布、残差=目标−当前读、步长 clip(0.03·r_t)，四恒等式核到 1e-16/1.1e-6）；两处真分歧——Address 是持久几何键态（delta-rule 键为瞬态输入派生）、Content 无 erase 项（GDN-2 全部卖点在此缺位）；N=1 时 Route 退化为恒等（方向选择性完全住在 patch 维度），统一解释两项大消融（冻 Address 掉 41.7pp、去自适应掉 33.6pp 共同打击幅度轴）；涌现主张降格——微型端到端探针（37K 参数、6 训 2 留世界）五可学习臂 A_all 不可分（2 种子无检验），hash-by-pose 分布内全胜（0.574/0.561）而外推精确 0.000，无自适应步长 A_ret 反超原版（0.208–0.271 对 0.111–0.166，与论文方向相反）——共享路由承重需要软路由+大槽数容量条件（推断非证明）；协议核算：86.07（轨迹内）与 26.91（跨轨迹）两套口径不可互串，IVP 优势归因预测质量（同搜索下 19.1/16.2 对 56.8），chance level 因 gallery 未披露只能估算。
- 备注: 架构轴+具身空间轴 1:1，两线同答"持久状态的写接口怎么设计"（跨主题观察）。第一关独立复算抓出探针双乘 α 实现错误（真实权重复算吻合到 2e-8），六臂同进程重跑后核心叙事改写（切反馈代价更大、断崖撤销、门控升权）——调查探针先标定等价性再上量。本机 GPU 驱动失配全程 CPU+Colab T4（余额 187.38 CU）；zenmux 后端当日瞬时故障，冷读者三轮换 fnlp/nex-n2.6（仍与写手异模）。


- Doc: https://fudan-nlp.feishu.cn/docx/HEdDddUB0oCveDx1TxZcpEX4ndc
- Run: runs/2026-12-04-embodiverse-neso/
- Deep threads: EmbodiVerse 的规模、分母与故障引擎：四层漏斗、单任务单采样与扰动格审计 (实验, 2612.04362; 核验, 2510.13626, 2607.04434, 2403.09227), Neso 的 70.6% 归因：动作回包裁判、五层闭环与 18K 蒸馏语料的边界 (实验, 2612.02557; 核验, 2611.18562, 2612.01893)
- Covered papers: 2612.04362, 2612.02557, 2510.13626, 2607.04434, 2403.09227, 2611.18562, 2612.01893
- Shortlisted papers: 2612.04359, 2612.03306, 2612.04347, 2611.35688, 2612.02077
- 核心结果: EmbodiVerse 侧：声称 1,000 任务/143 本体，公开最大 catalog 500（143 本体、138 有任务；域 234/87/130/28/21），发布 100 → 现存 98（E003-T302 12-03、E092-T302 12-04 撤回），45 具本体无公开可跑任务；100 集一任务一次（n=100），47.0 vs 40.0 只差 7 个任务、SEM≈5pp，榜面 9 条与论文其余 9 数逐项相等但 47.0 无台账；500 集两种分母都自洽（146/143/34/20÷500 vs catalog 30.1/29.3/4.5/1.4；整数解 Astra 312、Opus 294；读法 A 同批 500，读法 B 各自已判定 episode，差距无定义）；扰动 12 任务×10 条件=120 对（加 nominal 132 格），单格 n=12、一次翻转 8.3pp，M+E 2/12、M 4/12、M+O Astra 3/Opus 4，M+E 只比各自次低格少一个 episode；引擎 O 11 算子（3 类载荷自报 + 7 静默）、E 9 算子（4 命令侧 + 5 物理侧）、M 3 模式（correct/absent/modified）；标定 40/1280/2560 样本、OLS 名义 SE 低估 4.0×/12.6×；ArrayBot 256 通道/512 标量/0.08s/2mm 每 tick/5mm=2.5 tick/500 步=40s 开环。Neso 侧：70.6%（基座 0.2%，约 1,000 H100-h），sft-000001 34 轮/33 调用，动作回包带 task_success（init 不带、get_observation 占 0.07%），99.8% 成功后 1–2 轮内结束、37.2% 再发调用被挡；0.162m→3.04s/66 步，0.27–0.33Hz vs 20–25Hz（60–95×）；进度 0.2/0.2/0.2/0.4，松手损失 −0.2 到 −0.8，−0.25 是示意；18K 语料 1,200 抽样全黑碗→盘子，21 种指令，47.4% 重抓；4B 71.6 vs 70.6（ID 打平）、Plus 63.6/67.8、PRO 59.2/68.2、Goal 26.6/30.4、L2 68/64、L3 20/36、pickup 8.7/60.0、三任务均值 2.9/25.1；token 21,564/42,001（48.7%）、200/450、25/42；表 4 六任务 11.7→31.7 vs 三任务 8.9→25.1；真机 12/40 vs GPT-6 10/20，区间重叠；训练代码未开源。
- 备注: EmbodiVerse 本机无 Isaac Sim/Newton/RTX，未跑任何 episode，只做 CPU 解析、源码追踪与合成探针；Neso 训练代码未开源（third_party/slime 空 submodule），4B 首轮探针因 Colab T4/SSL 失败记 blocker。两线无跨主题 h1；短名单 5 篇只作轻量留意。

## 2026-12-04 — 2026-11-27 至 2026-12-04（聚焦巡航：Born Attention 与 AnyH，1:1）
- Doc: https://fudan-nlp.feishu.cn/docx/P80Ydw26gobypgxrwA4cfNRJnSg
- Run: runs/2026-12-04-bornattention-anyh/
- Deep threads: Born 注意力的精确线性化：稀释律、衰减窗口与相位判别力分层 (实验, 2612.02459; 核验, 2610.08592, 2310.01655, 2510.27258), AnyH 执行视野运行时命令化：拨盘失效包络、off-menu 可寻址性与缩放几何 (实验, 2612.04360; 核验, 2602.07322, 2506.07339)
- Covered papers: 2612.02459, 2612.04360, 2610.08592, 2310.01655, 2510.27258, 2602.07322, 2506.07339, scientific-spaces:12029
- Shortlisted papers: 2611.33257, 2611.37432, 2611.39694, 2611.35793, 2612.03426, 2611.35690, 2611.35081
- 核心结果: Born 侧：稀释律实测钉死——plain Born needle 读出权重精确 d/T（0.00195=32/16384，差 0.3%）、信噪比恒等于 d=32 与 T 无关（实测 31.1–34.1）、特征谱压平至 0.0288–0.0339（1/d=0.03125，最大混合态实测）；衰减 γ_h=1−2^−(5+h) 使分母饱和于 N_eff/d、熵有界 3.5 nats，有效窗口 N_eff=2^(5+h)=32/64/128/256 tokens/头，chunkwise γ 代数 fp64 校验 1.2e-15；相位判别力分层——分数层 Born 结构性免疫（nuisance 100% 对 realdeg2 96.8%/softmax 75.5%，配"单一双线性形式必过零正弦"证明），端到端优势未转化（softmax 93.7% 对 born 26.8%/realdeg2 28.0%），已实测卡点为实数读出通路失明（冻结臂 100.0/95.6/73.8 经实数读出砍到 45.2/40.6/15.2），梯度自抑制是未验假设；CNet 仓（作者前作框架）CPU 测试全过（4e-7）、A100 基准表与论文 Table 5 逐位一致，但 PyTorch 训练脚本未放出——Table 4/6/7/8 与 fused kernel 时间全为自报。AnyH 侧：源码-论文逐公式映射逐行核验成立（官方仓无发布权重、仅 A2A 主干开源）；拨盘边界——常值延迟 L≤16 零停摆（L=16 取等零缓冲，仿真 3000 步 0.00）、L≥17 结构性破界（每周期净亏 2L−32 步，停摆率 (2L−32)/L，实测 11.6%/21.9%），真机 τ=1.0s 恰压 L=15 触顶临界；m=2 裕量只吸收约 2 步跳变（σ=1.5 抖动停摆 10.4% 对固定 17.6%），方波下零滞后 17.5%、滞后 1 步 37.1%、max 滤波压到 4.9%（论文未写、部署必需）；off-menu 有真实部署价值——跟踪玩具中拨盘下令 h=14/h=26 赢过全部固定菜单专家；近嵌套是训练产物——随机权重 58.6% → 合成收敛 0.78%（落论文 0.003–0.005 区间）→ Square 10-epoch 25.7% 三层阶梯；h/32 缩放编译进输运几何——推理期换 1 则偏离随 h 单调递减且 h=32 精确归零（数学必然）、换 h/8 达动作尺度 50.3%，严格正比于缩放失配（无对照组，为解释而非证明）；Trunc .000 vs 近嵌套张力的解读：短执行失败主因训练分布，消融跳变（h=2 处 .120→.297→.400）发生在训练配方之间。Square 权重仅训至 10 epoch（闭环 0/4），闭环级证据由合成任务承担，论文 59/60 Franka 与 11–12× 加速均为自报。
- 备注: 数学轴 + 具身轴 1:1；本机 GPU 驱动失配（NVML mismatch），全部实验 CPU 仿真级 + Colab 未动用（AnyH 管线 mujoco 轮子缺、CPU 足够）。科学空间《如何让GDN2更稳定一些？（二）》（spaces 12029，精确可行域 PSD 刻画）以推荐通读原文收录，接 2026-11-30 Stable GDN-2 战线。跨主题观察：把"看多远/走多远"从涌现属性变显式设计变量（Born 逐头窗口/AnyH 逐次视野），代价均落远端。

## 2026-12-03 — 2026-11-23 至 2026-12-03（聚焦巡航：CALVIN-MAX 与 PoolBot，1:1）
- Doc: https://fudan-nlp.feishu.cn/docx/GAwrdlTFcofgPkxX5K8c4wKUnEu
- Run: runs/2026-12-03-calvinmax-poolbot/
- Deep threads: 执行中变更的因果分解：三臂协议、进度载体与代价下界 (实验, 2611.31868; 核验, 2609.36518, 2612.01237), 人形台球的执行感知规划与母球停位审计 (实验, 2612.01696; 核验, 2508.21043, 2611.36564)
- Covered papers: 2611.31868, 2612.01696, 2609.36518, 2612.01237, 2508.21043, 2611.36564; CALVIN (Mees et al., 2022)
- Shortlisted papers: 2611.36564, 2611.34043, 2611.35793, 2611.37854, 2611.35690, 2611.41056
- 核心结果: CALVIN-MAX 侧：三臂协议在 10 策略、1,526 个 Max-A 案例上复现 +5.4 [+4.3,+6.4] / −0.6 [−2.2,+0.9] / 交互 +6.0 [+4.1,+7.9]，4/10 策略 Holm 后显著；realized 每策略 680–1,220（十策略合计 10,005），物理通道可达案例中 19–26% 不可实现、感知仅 0.1–1.3%，DDA 762 例未到 onset；assigned 口径损失 4.4–9.9 点，realized 口径 5.3–16.7 点；zero-fill 把交互稀释到 +4.1。机制侧：六条有队列策略 Mid−Pre +5.1，flush 后仍 +3.2，队列项逐策略 −0.3–+4.8；H=1 四策略 +5.5 [+4.0,+7.2] 对 chunked +5.2 [+3.8,+6.7]，无差异；OFT 无帧记忆仍 +5.6；rewind 的 Mid>rewind 10/10，但 rewind≈Pre 只 3/10；H6 条件化 −5.0…−16.8，不条件化 −11.6…−30.0（1.7–3.3 倍），5.0–16.8 是下界。PoolBot 侧：512 held-out 局清台 405（79.1%），107 未清中 99 以 scratch 结束（56 近库 <8 cm、31 safety、12 pot）；近库出杆母球丢失 31% 对 0.6%；0.10°/5 mm/s 是中位发射误差；ideal launch 93.2%，叠加 7,511 杆仿真记录误差 92.6%，实际 79.1%，13.5 点不属于发射分布；4 cm 是 MC 成功定义的一部分（去掉了 64.8%/161 scratch，保留 79.1%/99，14.3 点是联合差异）；CPU planner 512 局扫描 0–12 cm：清台 37.5–42.0%，scratch 0.56–0.59/局，code-4 0→13%，进袋 76.0→67.6%，0–8 cm 内 4 cm 只值 ≤2 点；几何分层近库 6.1%/8–20 cm 5.3%/>20 cm 5.0%，贴库朝库子集 5.7%（曝光 5.8% 对论文 5.1%），指向杆尖压球但未直接测量。
- 备注: 用户点名“最近有没有比较好的控制/机器人/具身论文”，本轮 1:1 两篇机器人为轴，无架构线。CALVIN-MAX 逐例数据来自 HF `savoji/CALVIN-MAX`，全部 CPU 重算；PoolBot 只有聚合结果，CPU planner 是投稿后版本（config r16）且无杆体接触，绝对清台率/scratch 率不可比，只做相对趋势。权重缺失（PoolBot 三个 checkpoint 未发布）是硬 blocker，未跑 Isaac。LEAP 作为横向邻里/推荐通读，不作为第三条深线。

## 2026-12-01 — 2026-11-23 至 2026-12-01（精简聚焦巡航：LoopTitan 与 RoboDojo-Mirror，1:1）
- Doc: https://fudan-nlp.feishu.cn/docx/A5EFdmROUoDXPpxWHwFcennwnmh
- Run: runs/2026-12-01-looptitan-mirror/
- Deep threads: 循环 MoE 的参数复访归因：匹配预算控制、残差缩放的优化器等价与步长边界 (实验, 2611.34821; 核验, 2609.01343, 2609.35751, 2611.34923), 具身策略的镜子测试：反射/障碍配对、分母审计与几何渲染审计 (核验, 2611.33010; 核验, 2607.04434, 2510.13626, 2611.30637)
- Covered papers: 2611.34821, 2611.33010, 2609.01343, 2609.35751, 2611.34923, 2607.04434, 2510.13626, 2611.30637
- Shortlisted papers: 2611.37432, 2611.39694, 2611.41224, 2611.38946
- 核心结果: LoopTitan 侧：五步配方分解显示 AdamW 下 looped 比标准 MoE-12 低 6.3 mBPB，但非重访控制组低 7.0 mBPB，重访本身 +0.7（±2.1 噪声内）；Muon 下 +0.6（±1.0 内）。形状变化贡献 4.5/3.0 mBPB；专家布局单独 +1.0 代价、残差缩放 −3.6，合计 −2.6。命题 1 把残差缩放等价为 (a; aW0, aη, λ/a) 的优化器重参数化；ε=1e-8 时稳态偏差约 9e-8、首步 3.2e-6，而全局范数裁剪在玩具双矩阵上可把偏差放大到约 1.4（机制边界，非 1.3B 实测）。预算复算：控制组 +1.10% 参数、−0.10% FLOPs、0.00% KV。加算力：多访一次 11.5 mBPB，非循环深层控制 10.4（90.2%），净剩 1.1。Muon 同尺寸步长 P90/P10=1.06，跨尺寸按 √max(p,q) 拉开。Mirror 侧：配对方向 92:16、McNemar p=3.8e-14，但显著性由双镜驱动（p=5.6e-6/8.7e-10），单镜两格仅 p=0.27/0.093；92 中只有 77 对满足基线成功进入 F，47/77 无接触 = 61.0% [49.2,72.0]，区间仍含 50%；F 仅占全部镜像失败 8.5%–30.4%，对单条件降幅上限 14.5%–52.3%；10/32 塌方格贡献 107.8/194.2=55.5%，baseline-adjusted 降幅 58.1/53.7/62.2/77.8 pp；发布代码里 dual 镜是沿对角线斜插的 Λ 形、5 cm 是最小法向间隙（single 可夹到 2.0 cm），面板为 0.85 灰无贴图、渲染走实时光栅，而镜面像素走 128 spp 路径追踪。真机 Franka 4 任务×10 trials 无面板对照，只能排除纯仿真渲染假象。
- 备注: 用户点名两篇，1:1 等权；未开第三条深线，TALA 留短名单。Mirror 未跑 Isaac Sim rollout（本机无仿真器与权重），止于表格复算、精确统计与发布代码静态审计；LoopTitan 的 90.2%/11.5/10.4 为论文自报，本轮未复跑训练。

## 2026-11-30 — 2026-11-23 至 2026-11-30（精简聚焦巡航：Stable GDN-2 与 HOG-WAM）
- Doc: https://fudan-nlp.feishu.cn/docx/LGQGdhq4MokDi2xPHsscGnH8nkb
- Run: runs/2026-11-30-gdn2-hogwam/
- Deep threads: Stable Gated DeltaNet-2 非正规擦除爆破、慢通道死锁与 [0,2] 边界 (实验, 2611.34051; 核验, 2605.22791, 2510.26692, 2611.08376, scientific-spaces:11945), HOG-WAM 未来定向梯度监督的噪声免疫边界与代码/统计审计 (实验, 2611.34811)
- Covered papers: 2611.34051, 2611.34811, 2605.22791, 2510.26692, 2611.08376, scientific-spaces:11945
- Shortlisted papers: 2611.27963, 2611.31201, 2611.28732, 2611.32884
- 核心结果: Stable GDN-2 侧：推导并经 20K FP64 模拟验证（2.2%–8.0%），r_t 仅在快通道解除写-擦死锁（b=0.05 时行能量 0.0685 vs 0.0049，14×），慢通道 d=0.999 上单步写入振幅仍缩至 4.47%；RTX 3060 7 变体 3 种子联想召回（192→512）显示 Stable 兼顾短程 0.835 与长程 0.593 且范数比 GDN-2 低 30.2%，D-Clip 慢通道 59.1% 被裁致 2/3 种子崩塌，β-Guard 97.0% 步收缩，MemT-1.0 缺 r_t 致快通道能量跌 3.4×、短程掉 5.8 pp，w/o DR 在洁净流最高（0.757）但快通道能量飙至 101.46；[0,2] 下证明对称算子仍满足 ||A_t^sym||_2≤1 但 b_t=2 存在线性反例 ||S_T||_F=√2 TV，S3 追踪（64→2048）Stable [0,2] 全种子范数 ≤184.9 且 s=2 达 0.989（但另 2 种子停 0.584/0.485），GDN-2 [0,2] 范数炸至 4.18e9；Lyapunov 64K 爆破相变由慢通道跨步共振触发（4K 对数范数 5.03 但有效秩已跌至 1.00，32K–40K 破 FP32，64K 达 10^76.11），原生 sqrt(1-exp(2g)) 在 BF16 |g|≤1.925e-3 梯度炸 -inf；代码审计确认 MemT-1.0（4b08b5d）仅公开 w/o RW 推理核且无反向 Triton 核。HOG-WAM 侧：源码审计确认 save_params_bf16 物理删除 5.00B HOG DiT，但部署 6.02B 中 83.04% 仍为 5B RGB DiT（1.248 TFLOP prefill + 44.24 MB KV），训练参数 1.83×/算力 1.83–1.87×，且 H_f 读 H_0 存潜在旁路；查明 FastWAM LIBERO-Plus 51.5%→74.49% 来自剥离文件名后缀、opengl 约定、去静止帧与 τ=8；真实 Franka 与 99 对 LIBERO-Plus pre-VAE 探针显示 mixed 噪声下 2×2 L2-Hys 把绿幕底噪抬高 1.29× 致 3-ch 栅格余弦跌至 0.316（Franka 0.069），故梯度输入必崩而干净梯度监督免疫高频噪点，但 Texture（0.366）与硬阴影（0.547）竞争归一化上限解释了 BG -2.70 pp；Franka 清洁 +19 pp 有 63.2% 来自积木堆叠（8/25→20/25），去积木后 p=0.3265、Noisy p=0.2933，RoboTwin 混合噪声 +4.00 pp 有 68.5% 来自 3 个任务且 open_microwave 5/6 条件垫底。

## 2026-11-29（重做） — 2026-11-23 至 2026-11-29；同一覆盖范围，补齐训练与反事实实验
- Doc: https://fudan-nlp.feishu.cn/docx/U5UQdrtCOoNbJ8xhXRWcB6slnid
- Run: runs/2026-11-29-mixture-of-loops-muir/
- Deep threads: Mixture-of-Loops Transformer 单趟解码的必要条件与固定点质量 (实验, 2611.34923), Muir 匹配滤波读出的定量边界与秩分配依据 (实验, 2611.08376)
- Covered papers: 2611.34923, 2611.08376, 2605.22791, 2405.10637, 2603.15619, 2610.02383, 2510.26692
- Shortlisted papers: 无
- 核心结果: MoLT 侧三组证据。(1) 三约束反事实（同权重同输入，float64，T=12，14 趟上限）：残差回喂只剩位置 0 匹配、N=13 最大误差 0.9348、greedy 0%；掩码放宽到含当前位置时位置 0 仍在第 1 趟匹配、其余位置 14 趟内无一匹配、最大误差 0.3726、greedy 因巧合仍 100%——生成一致不是等价性的充分证据；关掉 depth bank 三角等价仍精确成立（0.0），但输出整体偏离基线 0.6008、位置 0 注意力归零，说明它管的是当前位置内容不是跨位置三角性。(2) 训练循环深度（10.3M，WikiText-2，两千万 token/档，单种子，loop 权重均匀而非论文的 [1,2]）：N=1 最终趟 3.7011、单趟递推 5.4589（劣 1.76 nat，轨迹第 4 趟峰值 5.638 后停在 5.498）；N=2 最终趟 3.6541、单趟递推 3.5441（轨迹 3.660 到 3.658 走平，固定点反比训练输出低 0.11 nat）。训练时程把固定点推动 1.91 nat，却只把前向推动 0.047 nat，约 41 倍。(3) 训练后等价性：T=12/64 float64 最大 logit 误差 0.0、阶梯 1..12 完整，T=128 float32 为 1.12e-5 而 greedy 仍 100%；加速比从 T=12 的约 4 倍降到 T=128 的 2.3 倍。Muir 侧四组。(4) 行能量律的 11% 低估是论文附录已给出的秩一耦合修正（A=0.1115、1/(1−A)=1.1255 对实测 1.1192，差 0.57%），本轮做的是数值核验并推进到经验四阶矩（逐行中位误差 0.30%，51 倍展布完整复现）。(5) 写/擦除敏感度比在门控取值层面是 3.31（均匀键）/3.27（E.1 基线），对 SiLU 锐度与 80% 坐标清零几乎不动，只随键参与比变化；把键能量在 retention 时间上对调，实测 2.614 对 2.598，而闭式从 1.40 跳到 16.84——失效源于时间联合统计量不可分离，换成实测行能量的 plug-in 仍预测 2.6 倍跳变。论文的 13.2 是 logit 尺度、且自带 2.5–29.7 的层间展布，秩分配靠 SVD 截断与门冻结（ΔNLL_w/ΔNLL_b=14.5×）而非该比值。(6) 静态增益指数：几何族 p* 从 H=7 的 0.56 降到 H=1000 的 0.00，论文局部公式同处给 1.79；双峰族 p* 在 H=213 回到 1.02、收益 5.2%–22.7%；幂律族 p* 稳定在 0.60–0.66，到 H=425 仍有 2%–6% 收益。平均滞后 107 处三族分别是 0.10/0.62/1.02，仅凭平均时程不足以定权重。
- 备注: 同一覆盖范围的重做版，首版 https://fudan-nlp.feishu.cn/docx/QyORdmPXyoo558xVmRzcf725nXf 保留并在文首加取代指针。一次端到端学习门控探针未通过自身负对照（留出集 1.4%–1.9%，训练 CE 5e-4，记忆化固定 32 序列），整节撤下并删除对应图与绘图脚本。N=4、开放梯度对照未完成。本轮不开 PR，改动留在本地分支 scout/2026-11-29。

## 2026-11-29 — 2026-11-23 至 2026-11-29；MoLT 三角递推的 t+1 收紧与 Muir 的擦除-读出替代
- Doc: https://fudan-nlp.feishu.cn/docx/QyORdmPXyoo558xVmRzcf725nXf
- Run: runs/2026-11-29-mixture-of-loops-muir/
- Deep threads: Mixture-of-Loops Transformer 单趟解码等价性与稳定界收紧 (核验, 2611.34923), Muir 匹配滤波读出与擦除-读出替代 (核验, 2611.08376)
- Covered papers: 2611.34923, 2611.08376, 2605.22791, 2405.10637, 2603.15619
- Shortlisted papers: 无
- 核心结果: 官方最小 U-MoLT（commit 1313b83）上，float64 随机权重探针复现单趟递推与深 unroll 逐位一致：N=13 最大误差 0.0，逐位置首次匹配 1..12，全层与稀疏 [0,2] 两种 Loop KV 均成立，greedy 生成一致；逐位置稳定界从论文的 t+2 收紧到 t+1——定理把首趟输出当任意初值，代码首趟已执行同一个 F_0。MoLT-R/MoLT-KV/MoL-Hybrid、大 recipe 与 checkpoint 未发布，400B 质量数字不可外部复现。Muir 按 Appendix E.1 复现单头合成检索：行能量律 Spearman 1.0000、log-Pearson 0.99998，闭式整体低约 11%；H=27 单位增益最优擦除 0.7 / MSE 0.6372，半功率 0.5 / 0.6355，匹配滤波近似 0.5 / 0.6341，全白化 0.6783，static LS 0.6176；H=10/27/81 的单位增益最优擦除 0.9/0.7/0.3；双峰 ℓ∈{2,80} 的 per-lag LS 0.0876/0.9562 对 static 0.5738，解析 lag filter 0.1607/0.9580、余弦 0.965。核探针 C=256/d=128：朴素分块 75.4% 非有限，边界枢轴 0%，对 float64 参考最大相对误差 6.1e-8。训练表拆解：1.34B/100B token 总增益 20.4 mnat，低秩门+FFN 加宽 17.1（84%），匹配滤波 3.3（16%）；406M 解耦消融只压 gate +7.4 mnat、只加宽 FFN −20.5、等参 Muir −18.0（88%）。两篇均无公开权重/训练实现，机制判断以源码审计、推导与合成探针为界。
- 备注: 用户点名两篇，均作深度线程，无轻量短名单；本轮不开 PR，改动留在本地分支 scout/2026-11-29。2026-11-30 按新规范重做并重发于新文档，见上方「2026-11-29（重做）」条目。

## 2026-11-26 — 2026-11-20 至 2026-11-26；矩阵状态↔注意力接口的两条轴，与 Muon 收敛上界
- Doc: https://fudan-nlp.feishu.cn/docx/M4TNdDNu1ohBI5xj8fRcfmyqnch
- Run: runs/2026-11-26-motionmamba2-muon/
- Deep threads: Motion Mamba 2.0 官方权重复算 + ρ 审计读消融 + Loom 对撞 (实验, 2611.29897; 核验, 2607.08741, 2603.15569, 2611.30634), Muon 优化理论数值探针 (实验, scientific-spaces:12014; 核验, 2503.12645)
- Covered papers: 2611.29897, 2607.08741, 2603.15569, 2611.30634, scientific-spaces:12014, 2503.12645
- Shortlisted papers: 2611.25595, 2611.30898, 2611.29064, 2611.31977, 2611.26239, 2611.33010
- 核心结果: 释放的 MotionMamba2.pt 里 PCM 数值性惰性——16 层读门 |ρ|≤4.6e-7、推理期读消融两种模式配对差统计零、tanh(ρ) 是唯一读缩放、同一权重复现论文基准数字（208 帧根误差 2.167 对 2.17 报告精度内逐位一致）⟹ 论文 7.55cm 长程成绩本就不依赖 PCM 读，表 4 的"PCM 贡献 19.3%"应重读为训练轨迹/方差；长程载体是 Mamba-3 状态 + 门控混合；988 帧行为是"指令巡游 + 末端归巢"（倒 U 距离曲线，468 帧判别排除域内/域外解释，形态随期限伸缩）；与 Loom 的对撞给出读侧一死一活：接口存活取决于读者是否原生匹配。Muon 侧：右支漂移上界定量兑现，左支降噪在无标签噪声平稳区自洽归零（B 扫描快于 1/√B），动量真实降噪收益住在收敛瞬态——理论钉在稳态，实践吃在瞬态。
- 备注: 用户点名 Motion Mamba 2.0，裁定 Weight-Space Programming 集群（2611.21885/26450/25476/28833/26408）忽略；LoomAttention 判定与 MM2 同题并入对撞，第二条线由 Muon 理论承担。2026-11-29 按最新 report-compose 技能重写报告并重发于新文档；2026-11-26 首版文档 https://fudan-nlp.feishu.cn/docx/LR4Hdb131odkwFxqC7JcxTKDnmg 保持原样。

## 2026-11-20（重做） — 2026-11-13 至 2026-11-20；快慢耦合的停止权判据（同一覆盖范围，不新增实验）
- Doc: https://fudan-nlp.feishu.cn/docx/WZuWdZyCGogiCGxbRyycduixnZW
- Run: runs/2026-11-20-fast-slow-redo/
- Deep threads: REA 判官门停止权判据的因果分解与对账脚本 (实验, 2610.42053), AnyS1 官方权重 τ 复核与置信度上界分析 (实验, 2611.23751)
- Covered papers: 2610.42053, 2611.23751, 2610.39497
- Shortlisted papers: 2610.33775, 2611.24738, 2610.10498, 2609.34247
- 核心结果: 判官门净收益 = 失败占比×失败升级率×救回率 − 成功占比×误升级率×毁坏率，平衡点在首跑成功率约 0.79；标签平滑把置信度上界钉在 1−ε+ε/K，τ_cold=0.918 贴着天花板；单一全局阈值不迁移（SOPBench 100% 对 WebShop 80.0%）。
- 背景: 本条为 2026-11-20 同一覆盖范围的改写重做；旧运行包 runs/2026-11-20-fast-slow/ 与旧飞书文档 https://fudan-nlp.feishu.cn/docx/G1XndyNqcoDxZ1x8mvscV85pnBf 保持原样。

## 2026-11-20 — 2026-11-13 至 2026-11-20；快慢系统耦合的三层契约（续 11-19，不限于近期工作）
- Doc: https://fudan-nlp.feishu.cn/docx/G1XndyNqcoDxZ1x8mvscV85pnBf
- Run: runs/2026-11-20-fast-slow/
- Deep threads: REA 具身运行时的边界触发判官门契约 (2610.42053), AnyS1 单一 4B System-1 接管工作流枚举决策 (2611.23751), 条件交互理论的经济学与失效边界 (2610.39497)
- Covered papers: 2610.42053, 2611.23751, 2610.39497
- Shortlisted papers: 2611.24738, 2610.33775, 2611.21553, 2610.10498, 2609.34247, 2611.24789
- 核心结果: 在 REA 官方运行时上用抽屉玩具（400 seeds/格）复现门控分化并得到判官噪声不对称律——假 not-done 只耗步数、假 done 按 success=1−p_jam·α 线性没收成功率，异常门对静默失败完全失明；异步扫描证明建议年龄上限必须不小于大脑延迟。AnyS1 侧完成 Any-DP 全量审计（25,986 样本/1,072 技能与论文一致）并在启智 L40S 用官方权重复核 τ_cold=0.918：接管 24.8% 决策、一致率 95.3%，落在论文 ≥95% 定阈设计上。理论侧独立复推 Eq.13/筛选增益/遗憾相变全部吻合。综合：停止权可交给整体精度有限但完成精度高的判官，门控收益由效用相关交互密度 ρ_u 决定，升级梯是审计采样的天然位置。

## 2026-11-19 — 2026-11-13 至 2026-11-19；DASH 与快慢系统紧耦合
- Doc: https://fudan-nlp.feishu.cn/docx/XZTNdhJqioNrc9xJBVWcQWINnpe
- Run: runs/2026-11-19-dash-fast-slow/
- Deep threads: DASH × ScaleVLA 慢语义进入快动作 (实验, 2611.11854; 核验, 2611.21607), ForceHarness 物理证据回到慢决策 (实验, 2611.21099)
- Covered papers: 2611.11854, 2611.21607, 2611.21099, 2610.19604, 2512.20188, 2601.14945, 2506.07339, 2512.05964, 2512.01031
- Shortlisted papers: 2611.17831, 2611.20404, 2611.17767, scientific-spaces:12010
- 核心结果: 同一冻结 Qwen3-VL-2B 特征与仿真演示上的受控对照显示，慢语义陈旧 0.4 秒时，当前视觉与错位训练部分互相替代且各保留残余收益；ForceHarness 复现实验将质量的可靠不确定度与质心的偏乐观区间分开，指出上行协议应区分随机波动与残余偏置上界。综合得到紧耦合的三项约定：信息何时有效、误差由谁建模、停止权属于哪一侧。

## 2026-11-17 — 2026-11-15 Human2Sim2Robot 报告重写；同一覆盖范围，不新增实验
- Doc: https://fudan-nlp.feishu.cn/docx/PDv5dIfrfoO0mIx8cZZcE7PCn4T
- Run: runs/2026-11-17-human2sim2robot-v2d-rewrite/
- Deep threads: 同 2026-11-15；重组为物体轨迹与接触作用、单目手物重建、V2D 完整工作流与实跑、规模化成本与复用
- Covered papers: 不新增（继承 2026-11-15）
- Shortlisted papers: 不新增（继承 2026-11-15）
- 背景: 按新版写作引导补足背景、直接前作与作品机制，以任务表示和完整数据生产链组织叙事，再呈现实跑与规模化分析。独立顺序冷读、编辑整改、11 份媒体远端核验及机器门禁完成。旧文档 https://fudan-nlp.feishu.cn/docx/ValndncVdomI8nxySKuciLh1npg 与旧运行包保持原样。

## 2026-11-15 — Human2Sim2Robot 主线及 2025–2026 年相关论文；公开 V2D 工作流实跑
- Doc: https://fudan-nlp.feishu.cn/docx/ValndncVdomI8nxySKuciLh1npg
- Run: runs/2026-11-15-human2sim2robot-v2d/
- Deep threads: V2D 原片自动重建→重定向→物理专家→LeRobot 全链实测（NVIDIA-Isaac/video_to_data@1e862a8984bf28474c324c1b49db99b2da7ece80）, 物体轨迹与接触力旋量的动作接地 (2504.12609, 2607.00033, 2505.07096), 单目视频的手物与接触几何 (2606.19333, 2610.18822), 条件专家与任务簇复用的规模化分析 (2511.09484)
- Covered papers: 2504.12609, 2607.00033, 2505.07096, 2505.24853, 2511.09484, 2606.19333, 2610.18822
- Shortlisted papers: 2611.02968 (ReContact), 2608.07045 (C2Dex), 2609.19119 (Track, Articulate, Act)
- 核心结果: 原片自动链与人工修正参考链分别完成 12/12 与 10/10 物理任务验收，各导出 10 条、5190 时间步、30 视频的 LeRobot 数据；IK 零内部收敛不妨碍状态反馈专家完成任务，同任务同本体专家复用获得两条直接证据。未微调 GR00T，未测闭环视觉策略。

## 2026-11-12 — 2026-11-10 至 2026-11-12；另含点名 SLA 与 GR00T 2 技术报告
- Doc: https://fudan-nlp.feishu.cn/docx/NFRKd4RciokJWKxr36ecKV10nib
- Run: runs/2026-11-12-sla-gr00t2/
- Deep threads: SLA 真实权重反事实与动作时程 (2611.08373), GR00T 2 联合生成 × Human-1M 真实数据 × GRPO 历史基线 (gr00t2-whitepaper)
- Covered papers: 2611.08373, gr00t2-whitepaper
- Shortlisted papers: 2611.12870, 2611.12885, 2611.14488, 2611.12324, 2611.11166, 2611.09501, scientific-spaces:12003
- 科学空间线索: 《让炼丹更科学一些（十一）：无调度学习率新思路》 https://spaces.ac.cn/archives/12003

## 2026-11-09 — 2026-11-06 至 2026-11-09；另含点名 RoboTTT 与科学空间前序文章
- Doc: https://fudan-nlp.feishu.cn/docx/L0s0dYFRmohSBWxK2vNckRv6nyg
- Run: runs/2026-11-09-robotttt-attention-compression/
- Deep threads: Attention→TTT 写入谱与读出几何 (scientific-spaces:11823, scientific-spaces:11993, 2602.21204), RoboTTT 末层更新配对实验 (2607.15275)
- Covered papers: scientific-spaces:11823, scientific-spaces:11993, 2602.21204, 2607.15275, 2611.08376
- Shortlisted papers: 2611.06817, 2611.02660, 2611.09382, 2611.08376, 2611.08373

## 2026-11-05 — 2026-11-03 至 2026-11-05(冻结先验归因探针 × 语料审计 × TNAS 复现)
- Doc: https://fudan-nlp.feishu.cn/docx/UA4mdh5TBo6YNPxodQ7cYXTtnae
- Run: runs/2026-11-05-dreamx-primesim-tnas/
- Deep threads: DreamX × LARYBench 冻结先验归因探针 (2611.05377, 2604.11689), PrimeSim 语料审计与开源核查 (2611.04870), Say the Same Act Differently TNAS InstructVLA 侧复现 (2611.04166)
- Covered papers: 2611.05377, 2604.11689, 2611.04870, 2611.04166
- Shortlisted papers: 2611.06918 (NEO-VLA), 2611.04391 (H2RB), 2611.05163 (RoboTryOn), 2611.02497 (RoboColosseum), 2611.02782 (History Forcing), 2611.04449 (Near-Zero Token Embeddings), 2611.05306 (You don't need long context), 2611.05609 (On-Policy Distillation 泛化上限)
- 背景: DreamX 线程跑了 15 臂冻结先验探针(Cosmos-Predict2.5-2B,LARYBench CALVIN 两帧回归,train 19,000 / val 11,969,均值地板 A0=0.987):VAE 潜空间 attentive probe 0.836–0.943 破地板、LARY 官方巨型 MLP(152M)仅到 0.818(位置 0.813→0.252 而朝向 0.718→1.257,容量做子维度再分配);DiT σ=1.0 特征层曲线非单调 l13=0.898 唯一破地板,l20 最差 1.185,巨型 MLP 在 DiT 上 epoch 1 即过拟合。DreamX 表 1 裁掉 LARY 原表全部冻结编码器基线(DINOv3 0.22 等)、混用两帧与恢复中间帧两协议、LARY 发布版只有端点帧使第三方无法复现其评测条件;其 0.15 与冻结先验之间约六倍差距归于 LoRA 训练与致密帧输入。PrimeSim 语料表帧率级属实(RT-1 3.17Hz/Bridge 5.05Hz 吻合原生控制频率),DROID 510h 含未成功轨迹,InternData-A1 4,000h 被从 sim 重划为 real,In-House 9,540h(31.7%)不可审计;WorldSimProbe 五基线 100% 照录原论文;仓库三占位文件假开源。TNAS 复现(启智 4090,200 例):ρ 均值 6.36%/中位 5.92%(论文 5.28%/4.90%),等范数 q=1 位移 tnas 0.161 = rand 16 倍、nll 7.6 倍,KL 2.34e-2 vs 论文 2.20e-2 几乎逐位;位移绝对值系统性高论文约 45%(层索引 0/1-indexed 歧义)。复现三坑:推理 ckpt 全冻结须手动解冻、autograd 目标勿用切片视图、flow 初始噪声必须配对(否则全方向假阳性 ~1.0)。
- 执行教训: 两套守门进程曾并发重复跑同一探针链(setsid 旧守门未被 ps grep 发现);大特征实验前先写守门脚本并验证存活;编辑闸会把正确的 11,969 改成事实源里写错的 11,970——事实源本身先对齐磁盘真值;`push_report.py` 用 scout-exp venv(需 PIL)。

## 2026-11-03 — 2026-10-29 至 2026-11-03(WAM 动作头读什么 × 空间状态探针 × harness 归因)
- Doc: https://fudan-nlp.feishu.cn/docx/UMDPdhA0vovI4wxc3ZYcJFIQnud
- Run: runs/2026-11-03-wam-readout/
- Deep threads: WorldBridge × CausalWAM 动作头读出 (2610.40748, 2610.42096), Probing Spatial State 发布物重分析 (2610.40636), uni-robot-agent 调度器微基准 (2611.01560)
- Covered papers: 2610.40748, 2610.42096, 2610.40636, 2611.01560
- Shortlisted papers: 2610.35850 (OSWAM), 2610.42053 (REA), 2610.40614 (L3G-World), 2610.31670 (S²)
- 背景: 合成世界 37 runs(共享编码器 + 视频头 + 稠密/top-k 动作头)把 WorldBridge 的监督分解与 CausalWAM 的稀疏路由放进同一张表。稠密头 OOD 2.1%,与零动作/随机动作的 1.19%/1.24% 同量级;k=1 在五个种子上三好两坏(42–49% vs 4%),好种子把查询分散到图像边缘、坏种子挤在中心;加 OOD 视频把好种子抬到 47–66%,坏种子仍 4.2–4.7%,模式比例不变;一条/五条演示让 k=1 的 ID 掉到 40–60%/32.3%。留出 cue probe 47.1%(机会 50%),选中 token 的目标位置读出 ID R² 0.96–0.99、OOD −0.09/0.22:编码器没保留标记,k=1 只是空间覆盖采样,不是因果选择。CausalWAM 的稀疏路由是残差分支(门控 + 稠密通路仍在),定理还要求雅可比行非退化与支撑大小已知;我们的 token k 不是潜变量支撑。Probing 重算:持久化—相机位姿 ρ=+0.80(n=9,p=0.010,LOO +0.71..+0.98);预测—可见场景六对 0.48–0.65(p=0.15–0.23),预测—持久化九模型为 −0.38/−0.20,论文 |ρ|<0.1 依赖被排除的 CogVideoX;动作可归因份额 DINOv2/VideoMAE/V-JEPA2 64–75%,生成式视频模型 24–38%;C3 120 行全部 CI>1/3 但 87% 边距为负、中位 |margin| 0.00064,只有 DINOv2 同时有正边距与 0.100 敏感度。启智 notebook IDE 仍报 JupyterTerminal 不可达,GPU 交互走不通;全部实验在本机 RTX 3060 上完成。OSWAM 12GB checkpoint 在本机下载时出现尾部缺口,补尾后 zip 的 data/0 CRC 仍坏,已转为完整重下,探针待跑。RUA 重分析:同一个 Qwen3.8-Flash-Next 换 harness,Score 从 RoboProbe 1.90 到 uni-robot-agent 31.39(跨度 29.49);同一 harness 内 GPT-6 Astra 51.90 对 Qwen 31.39(跨度 20.51);摘要的 31.39 对 28.97 只有 2.42 分,是跨 harness 比较。真机 Qwen 49.50 对 π0.5 47.75,但 agent 额外用 D405 深度、基线只吃 RGB;模拟器深度消融给 Qwen 4.50 分,大于真机 1.75 分优势。合成调度测试(三次稳定):0.25 秒推理 5.00→4.00(1.00 隐藏),1.5 秒推理 10.00→6.00(4.00 隐藏、2.00 暴露);流水线能隐藏的推理上限就是动作时间。
- 执行教训: 本机 12GB 显存跑不动 OSWAM 5B;`uv` 装 torch 2.15+cu132 约 8.5 分钟;`push_report.py` 需 venv PIL;图注在 `assets/figures.json`,锚点名必须与报告裸行一致;合成实验的种子数要写进表注(k=1 五种子、k=2/4/稠密两种子、五条演示单种子)。

## 2026-10-28 — 2026-10-26 至 2026-10-28(未来表示的角色:辅助损失/预训练目标/条件输入)
- Doc: https://fudan-nlp.feishu.cn/docx/IaIMdSwDjo85H6xGSutcA1NfnAR
- Run: runs/2026-10-28-jam-lewm-rynnlam/
- Deep threads: JAM (2610.37219), LeWM 局部动作几何 (2610.31716), RynnLAM 家族 (2610.34356, 2610.36791)
- Covered papers: 2610.37219, 2610.31716, 2610.34356, 2610.36791
- Shortlisted papers: 2610.37381 (PDRVLA), 2610.36068 (Rollback), 2610.37255 (Policy-Harness), 2610.19687 (FSPO), 2610.27364 (Predictive Closure), 2610.29915 (CausalAlign)
- 背景: 同周"免生成未来监督"合流。玩具网格(12 配置×3 seeds)显示辅助 foresight 的增益是优化侧正则、与动力学信息脱钩(随机 0.885 vs 基线 0.860,常数 0.862 持平,oracle 只抬绝对状态探针);生成角色下目标质量是生死线(随机 0.618/常数 0.590 远低于 oracle 0.810 与基线 0.860),长预算后 oracle 0.868 > 基线、随机 0.820 仍低——崩塌大头是预算,角色差异保留。LeWM 复测显示局部动作响应近似状态无关固定图(跨状态一致性 0.727 vs 环境 0.516),D_G×plan-ρ 呈必要非充分(−0.43)。RynnLAM 探针量化相机解耦不均匀(z^m 污染≈内容变化,z^a 平移 24px 时 Δ 为内容 3 倍)。启智 notebook IDE 全故障,全部本机完成(官方 LeWM/RynnLAM 权重 + 本机模拟器与脚本专家)。

## 2026-10-26 — 截至 2026-10-26 的近期论文池；用户点名 SuperMimic，本机双深线程
- Doc: https://fudan-nlp.feishu.cn/docx/YEA7dYS5toULMqxBflHcYg67n3c
- Run: runs/2026-10-26-supermimic-ropedia/
- Deep threads: SuperMimic (2610.28480), Ropedia W0 (2610.26855)
- Covered papers: 2610.28480, 2610.26855
- Shortlisted papers: 2610.27628 (PAR), 2610.29997 (DONIC)
- 背景: 本机真实训练、评价协议修正与同轨迹配对显示，SuperMimic 缩小配置中训练覆盖继续改善而留出整体回落，短窗世界模型误差不能独自解释策略失败；Ropedia 真实 5B midtrain 干预显示相机分支确实影响视点，文本与首帧能补偿任务语义，但精确几何、时序和本体外观仍会失联。前作与对照包括 BeyondMimic、SONIC、MorphMimic、Visual Action Prompts、OSCAR、DreamDojo。

## 2026-10-20 — 2026-10-19 报告重修(读者反馈驱动的可读性重修 + 六条规则落地)
- Doc: https://fudan-nlp.feishu.cn/docx/Jxhkddm2CoQPlYx81bcc7Ty9nRg (修订版;原版 TqavdJunyo7nEOxbqkUcRaNVnzd 保持不动)
- Run: runs/2026-10-19-whyfar-linearmem-natura-astra/(report.docxxml 已替换为修订稿,原稿在 git 历史)
- Deep threads: 同 2026-10-19,不新增覆盖
- Covered papers: 不新增(2605.30161, 2610.13527, 2609.33093, 2610.22471, natura-1-blog)
- Shortlisted papers: 不新增
- 背景: 触发是用户对"探针之下"章的成批反馈(未定义缩写 WFLU/HLAR、数字无锚点、悬空引用"官方仓公式/论文 Eq.3"、J 热图未定义、具名直接前作 J-Space 未先于 S-Space 登场)。两轮修订(重写工单 + 冷读者闸 34 卡点)逐条修复,另修正 SpinBench 模型归属一处事实错误。乘积口径段经 CPU 探针裁决后重写:J_mult 平台值 2.005–2.007/2.477–2.480 是逐 source margin 方差决定的头无关常数(mean(m₀²)=2.006/2.479,与 GPU 原值差 <2e-6,带头信息的分解残差 ≤0.002),探针 probe_margins.py 与逐 source 数据已入运行包。规则侧六条经用户逐条批准落盘:读者模型根句("作者自己检查恒为真、信息量恒为零,可读性只能由无上下文的读者测量")、闸门 4 恢复为独立冷读者闸(全新子代理只读报告全文)、闸门 1 加具名直接前作先读先登场、verify_run 新机器检查(正文坐标 FAIL、图注坐标 FAIL、snake_case/全大写 WARNING)、paper-deep-dive 同步具名前作句、harness 级规则 H。执行教训:lark-cli 无 messages-delete 子命令,误发的测试消息无法撤回——验证 IM 通路不要实发 ping;uv 建 CPU torch venv 复算 96 头 J_mult 约 11 分钟;lark-cli 走 ~/.nvm node v24.21.0,用户凭据自动续期正常。落地后用户把 v2 文档里的中文简称(远看向上/线性记忆一文)全部手动改回英文原题——读起来更顺;写作规则随之补一条(概念与术语段):指称论文一律用英文原题,首现给全题,之后用原题的自然短形式,不译成中文、不自造缩写;运行包源文件已同步他的改法。

## 2026-10-19 — 用户点名五篇(WFLU×S-Space 空间表征 × HLAR 记忆复现 × Natura/Astra 协议对质)
- Doc: https://fudan-nlp.feishu.cn/docx/TqavdJunyo7nEOxbqkUcRaNVnzd
- Run: runs/2026-10-19-whyfar-linearmem-natura-astra/
- Deep threads: WFLU×S-Space 同权重对撞(同一 Qwen2.5-VL-3B、同批 EmbSpatial 题;WFLU 复现 CohD 0.0436 对论文 0.043 几乎逐位,抓到官方仓 VD-EI 实现≠论文 Eq.3——0.463 vs 0.439;S-Space 梯度轴移植后第 24 层距离坐标读出 0.665 与同层 CohD 0.032 共存:距离是低信噪比(d′ 0.74 vs 水平 1.75、范数 6.0 vs 32.2)不是不存在;层级时序:绝对坐标 L24 峰、垂直化纠缠 L26–28 才跳到 VD-EI 0.45)(2605.30161, 2610.13527), HLAR 独立复现 + τ 交叉(纯 torch GDN-340M 栈与 fla 对拍 1.1e-5;write→retain 复现(donor 写 ratio 0.795、512 filler 后 L11H2 留 6.8% 相对状态差),read 断裂:native 四选一 25.0% 恒猜 "green"、整状态置换 margin 只移 0.0023,论文 46.9% 与 L20H2 hub 不可复现;新增 τ 交叉:慢头承载长延迟记忆 ρ=+0.84@0/+0.61@512,但载体是 L11H2(τ=1582)不是论文的 L20H2(τ=6.17,512 保留排 49/96)——"hub=最慢头"半证伪)(2609.33093), Natura-1×SenseNova 协议对质(16.7 与 81.9 是协议光谱两端非矛盾;16.7 不可复算(11 维简单均值 30.3,聚合权重未公开);交集一致:Wuji 灵巧手无人类先验 0 分、有人类 grasp script 3/3;bimanual 与 recovery 两标签两边构念不同;两点 scaling 等效指数真机 MSE 每翻倍 −22.2%、方向同 Dyna-2(6.85×)但非 law;四段演示视频逐帧审计无硬切,柠檬段"长杆"文字与画面(人手)不符;RoboRSI 只放出 LIBERO 家族,27B 权重预计 2026-10-20)(natura-1-blog, 2610.22471)
- Covered papers: 2605.30161, 2610.13527, 2609.33093, 2610.22471, natura-1-blog
- Shortlisted papers: 无(点名制,五篇全深挖)
- 背景: 三线程收敛同一形状——"在"与"用"之间隔着读出层:坐标在表征里但关系读出弱、事实写进状态但 LM head 读不出、能力在模型里但协议决定测到哪端(15.56→81.9 由 ICL/闭环/10× 预算叠出)。跨轮衔接:τ 分布来自 2026-10-08 STEPQuant;world-clock 接上 2026-07-31 πR² 的观测陈旧度解释与 2026-09-16 AGP 的大脑-小脑接口。执行教训:verify_run 线程目录只许 README+code(+patches),results 挪 code/results/ 即合规;push_report.py 需 PIL,用 code/.venv/bin/python 跑;编辑闸抓到 DexJoCo 55 episode(非 60)等 10 处;论文式(6)文字差分/字面乘积两口径都要算。

## 2026-10-16 — 2026-10-13 至 2026-10-16(合流周:WAM×策略两篇深挖 + XTrace 实测 + Cortex 固化探针)
- Doc: https://fudan-nlp.feishu.cn/docx/KlBmdNghjonODmxJl6WcQ6T3n6e
- Run: runs/2026-10-16-greenwam-onewm-xtrace-cortex/
- Deep threads: GreenWAM (2610.18774), OneWM (2610.21095), XTrace (2609.28769, 用户预约), Cortex (2610.20399)
- Covered papers: 2610.18774, 2610.21095, 2609.28769, 2610.20399
- Shortlisted papers: 2610.12818 (LeWAM), 2610.18568 (WAVE-0), 2610.12099 (UNITAS), 2610.14351 (WATCH), 2610.06598 (SimForcing), 2610.21306 (VLA-Δ), 2610.20524 (TFP), 2610.15715 (NoteBank), 2610.22070 (MaLoW)
- 背景: 本周池内至少八篇论文同问"世界模型与动作模型是否一个模型"(上列全部 WAM×action 论文),四种接口答案(身体轴 79 槽/时间轴干净前缀/隐空间 JEPA/3D 度量)。归因缺口是最大空地:互益来自目标还是 5B 视频先验,GreenWAM 打包接口与数据、OneWM 锁死同一先验,均无正面回答。实测修正:GreenWAM 的 WorldArena 63.31 实为截帽榜 #35/127、RoboTwin 67.54=#5/20 且论文 Table 3 漏 PatchWAM/ViGAR;XTrace 字节级失真的 86% 是控制位重排(论文解释只覆盖文本级)、逐地址可行性小内核 50–73%、运行期被 CUPTI/Triton 3.6 library API/ILLEGAL_ADDRESS 三层挡住(开销声称未验证);Cortex"预期查询更优"玩具探针未显著(+10pp,CI 跨 0)而"rehearsal 内容决定恢复范围"锐利成立。执行教训:编辑闸(agent-66)抓到 6 处必须改,最狠的是 OneWM 配比顺序颠倒(60/25/15 实为全噪/部分/全净)——写手片段过 lint 不等于机制正确;open_id 仍 ou_4fb6(auth status 可查)。

## 2026-10-16 — 2026-10-12 报告重修(同一批证据按新写作规范重写)
- Doc: https://fudan-nlp.feishu.cn/docx/PxhUdbgFfopV8XxqGM4cAoSenee (重修版;原版 IlJNdkts7oIWyfxfjtxcwT9DnFh 保持不动)
- Run: runs/2026-10-12-cyfa-mmflow-scorecenter-dreamtrue-art/(与 2026-10-12 同一运行包,report.docxxml 已替换为重修稿,原稿在 git 历史)
- Deep threads: 同 2026-10-12,不新增覆盖
- Covered papers: 不新增(2609.36259, 2609.40362, 2609.20807, 2610.12572, 2610.12468)
- Shortlisted papers: 不新增
- 背景: 触发是 10-12 报告的 13 条读者反馈(三段式版面标签、承重术语无定义、伪 LaTeX、数字无锚点、小图竖排、地基缺失等)。流水线:写作简报→五写手子代理→编辑闸(密度/衔接/证据)+独立冷读者(报出 19 处卡点,全修)→首尾+机器门禁。随重修落地的事实级修正:MF 对 JanusFlow 换同口径(三基准均分 75.3 对 80.9,原"相当"不成立);ART 补末段回升(谷底 −2.69 后回升至 −0.93/终测 −1.60)、能量峰值 4.5→4.4、spread 0.45–0.57→0.26–0.55、命题 1 网格 9 档→5 档;DT 腕部焦距 +3.2→+3.6/+3.2/+6.9、RoboMIND 补报 camera_left 34° 离群、nDTW 列口径分清录播/反事实;SC 头部覆盖 99.9% 与 99.45% 两口径各归其位。执行教训:非交互 bash 不加载 nvm,lark-cli 前需 export ~/.nvm/versions/node/v24.21.0/bin;PAPER_SCOUT_USER_ID 不在 .bashrc,收件 open_id 从 auth status 或 ~/.local/share/lark-cli 凭据文件名查。同日审校闸门重构(六闸→三闸+机器门禁,冷读者降为读者模型原则),见 report-compose calibration。

## 2026-10-12 — 2026-10-09 至 2026-10-12 + 用户点名三篇(构造性消除:循环时钟 × 全连续流 × 漂移-信号分解 × 标定基础设施)
- Doc: https://fudan-nlp.feishu.cn/docx/IlJNdkts7oIWyfxfjtxcwT9DnFh
- Run: runs/2026-10-12-cyfa-mmflow-scorecenter-dreamtrue-art/
- Deep threads: CyFA 精读 + 真实 400M 权重三探针(时钟画像复现:55 近一头 δ̄=0.9964 + 40 输入依赖头 0.5113 对论文 56/40;干预 +0.041/+0.156/+0.136 对论文 +0.045/+0.124/+0.138;新发现:时钟随内容类重调,重复文本 δ̄→0.436;回绕安全性部分证伪——近一头残迹 1.6%β 安全、输入依赖头 64%β 最劣 27.9×β,但混叠不伤 next-token(相关 −0.017/−0.091),召回任务未测;状态有效秩 PR 1.8–10.9 远低于 iid 85,低秩来自数据非时序)(2609.36259), Multimodal Flow 精读 + 官方 text decoder round-trip 探针(T5-small 潜→6 层 decoder 通道 100% 无损(236 样本 7641 token),容忍预算 σ_e=1.0 仍 98.85%,块内联合编码(leave-one-out 93%);瓶颈不在通道在 flow backbone 端点误差;代码-论文出入:标量归一化非逐维)(2609.40362), Score Centering 精读 + 玩具精确验证(漂移=向采样器蒸馏钉成直线:cos(E∇L, ∇KL(q‖p))=+1.000000;SC 期望梯度 1.6e-8 机器零;复现崩溃形态+诊断陷阱——vanilla 崩时 ‖p−q‖ 反缩到 0.004;未复现:有信号档强分离,drift 只占 signal 15–30%,IS 温和区反全面略好)(2609.20807), DiffusionART 精读 + 2D 玩具命题核验(命题 1/2 与引理 1 精确成立 ≤1e-7,q 逐状态偏 1/2 且小 t 残差可翻转总力;温和修正:聚合残差仅 6.8%(相干性 0.22 vs 引导 0.66),4 步粗求解器才 22.9%;恢复力 4.9× 未复现(实测 0.38);新发现:纯在线单更新下 β 是空操作;官方 nft_loss 恢复系数 ∝β 与论文 ∝β² 不符)(2610.12572), DreamTrue 精读 + 标定发布物独立复算(DROID:精标定 ΔT 0.5–6.2cm/ΔR 1.2–6.6° 是小幅系统修正,wrist fx +3.2~6.9%;AgiBot fy/fx=1.323 非方像素=640×480→360 管线缩放;init→精标定 19–70cm/10–43° 印证 32 初始化;发布物内部自洽(哈希链/双份内参/再投影闭环 6e-5px 全对),但 153,666 集全量包未放出、SAM3 掩码缺、IoU 声明无法独立核验、标定优化器未开源)(2610.12468)
- Covered papers: 2609.36259, 2609.40362, 2609.20807, 2610.12572, 2610.12468
- Shortlisted papers: 2610.06801, 2610.13205, 2610.06100, 2610.02840, 2610.02054, 2610.03391, 2610.12442, 2610.00864, 2610.12772, 2610.12299, 2610.13021, 2609.38173
- 背景: 五篇共享同一方法论——找到更新量/递推里"逐点消不掉、靠期望抵消"的项并构造性消掉(SC 的 E[R]·s̄ 与 NFT 的 (2q−1)e 同构;CyFA 换坐标消传输;DreamTrue 在数据侧消失准),为"软损失塑表征、硬约束管记账"判据添三个新实例。WAM 接口战线升温(池内 PointWAM/UniWAM/Native-Action-Prior 三连)。执行教训:push_report.py 需 PIL 且系统 python 无 pip——用带 matplotlib 的 venv 跑;bot 私信 open_id 又轮换(新 ou_4fb6…,auth status 可查);mineru read CLI 直连远程不依赖本地 API;DROID euler 约定与 KarlP README 的 scipy 示例相反(extrinsic xyz);大 tar 块内无序时 HTTP range 二分不可行需稠密扫描。

## 2026-10-08 — 2026-10-06 至 2026-10-08(WAM 从能跑到能运营:长上下文 × 实时化 × 状态量化)
- Doc: https://fudan-nlp.feishu.cn/docx/VlhrddNxXo8whzxZ74rcL0OfnWc
- Run: runs/2026-10-08-longwam-rtwam-stepquant/
- Deep threads: Long-WAM 精读 + 发布资产核验(13 个 checkpoint 已发、真开源加分成立;但中心对照"AR 底座 vs 双向底座吃长上下文"在发布物中不可复现——双向底座配置与训练数据未放,障碍在报告中精确说明;"能访问历史 ≠ 会使用历史",GR-1 +15.4pt 只有 AR 预训练底座吃得动)(2610.10528), RealtimeWAM 精读 + 玩具蒸馏五臂实验(57 万参数 flow 专家,5 臂 × 3 seeds;前提反转:玩具里未训练教师 1 步 92.0% > 10 步 86.6%,m=2 轨迹平均即抹平→差距是采样方差,蒸馏前提"多步教师是上界"不成立;local-global gap 部分复现且更细:CD-only 局部目标压 17.6 倍但终点误差 U 形回弹,论文 1/(1−τ)² 加权口径下收尾比不训练还差 54%,机制=CD 把误差沿 τ 抹平、抹掉教师低噪声端优势;补出论文缺失的 TA-only 臂:TA-only≈CD+TA,CD 无可测增量,两损失互相拉扯(加 CD 使 TA 目标变差 17–27%,加 TA 使 CD 目标变差 7.6 倍);λ=0.2/1.0 无分离;蒸馏最忠实的两臂终点误差降 15 倍而成功率反降 8.7pt——失败的是"多步端点=更好动作"这层映射)(2610.06617), STEPQuant 精读 + 真实 GDN 权重三探针(纯 GDN 340M 96 头,弱 LM 背景 WT2 PPL~990;探针 A 复现且更强:门控半衰期 τ ↔ INT6 累积误差 ρ=0.809 vs 论文 0.8004,最长寿 1/4 头占末端误差 97.2% vs 52.5%;探针 B 方向复现量级偏弱:exact-read oracle 7.55×/7.73× vs 论文 26.82×/18.65×,总比值被少数大误差头主导;探针 C INT6 崩盘未复现但与论文理论自洽:该模型 τ 中位 2.8 token 误差被即时冲刷,均匀 INT6 excess NLL 仅 +0.0012——崩盘是模型条件依赖的,用前先量 τ 分布)(2609.38169)
- Covered papers: 2610.10528, 2610.06617, 2609.38169
- Shortlisted papers: 2610.08448, 2610.07767, 2610.04299, 2609.39306, 2610.05719, 2610.04933, 2610.06647
- 背景: 三条线程共同回答"WAM 运营的边际成本在哪"——观测记忆(Long-WAM 19.2s 上下文)、动作生成时延(RealtimeWAM 299.7→12.2ms)、循环状态位宽(STEPQuant);STEPQuant 量化的正是"小脑快权重矩阵"的物理形态,门控半衰期分布决定它要不要花活。跨主题方法论:诊断先行(m-平均前提检查、τ 分布测量,成本极低却能推翻实验设计);oracle/干预类探针必须配零位移 sanity 臂(下标 off-by-one 曾把增益虚增到 42742×)。执行教训:verify_run 线程目录除 name-set 白名单外还须含 code/ 或 patches/,纯调查线程也要放核验脚本;npz 在 ban 列表,拆成 .npy。

## 2026-10-07 — 2026-09-23 至 2026-10-06(astra 时代的小脑进化:混合控制边界 × 自进化稳定性 × RL 增益几何)
- Doc: https://fudan-nlp.feishu.cn/docx/Aq96db6SmoxASlxDTDrcuhxSnWe
- Run: runs/2026-10-07-astra-ascent-vlarl/
- Deep threads: astra 六域评测精读 + 混合控制×先验质量网格(36 格真实 astra 决策;P3"危险中间态"证伪——biased 6/6≈direct 5/6、硬偏置拒 72/76、最长连续接受 ≤2 vs oracle 7;机制=审查落在内容层而非信任层,接触型提案 oracle 4/4 vs 损坏臂 0/136;P1 弱支持/P2 支持/P4 部分支持;介入率 76.5-100% vs 论文 14.4% 系协议差异不可并列)(2609.38537), ASCENT×ouroboros 精读 + 在线 TTT 六臂对照(Qwen3-0.6B+LoRA r=16,240 任务相位漂移流,3.2 GPU·h;核心 B3 反驳且归属相反——门控放大提升 +0.246 vs RFT +0.200、末段 1.29×,30 buffer 只放行 3 个、NLL 三级台阶;hindsight 软目标稳定第一但流内 −0.050 持平;B5 支持 ouroboros 因果主张——冻结生成逐位拉回 base、NLL +0.014→−0.078;B4 反驳:分界线是"目标是否来自学习者当前策略";B1 部分反驳——RFT 未跌破 base 但失稳签名全在)(2610.05303, 2610.05076), 低秩 VLA-RL 精读 + 玩具机制复测(2D 推块 57 万参数 flow 策略,BC 0.888→RL 0.969 × 5 seeds;低秩签名精确复现 r95 卡在 K=10;"增益住在 TS"反向——TS-only 31% vs 非 TS 91%;ssg 分工排序反转;shift 探针 AUC 0.918 被随机方向对照 0.902 推翻;steering 零增益;锋利正结果:TS 行为贡献全压前 4 奇异方向 留 36%/去 3%)(2609.34599)
- Covered papers: 2609.38537, 2610.05303, 2610.05076, 2609.34599
- Shortlisted papers: 2609.36012, 2609.34981, 2609.35427, 2610.01939, 2609.38078, 2609.28256, 2609.25053, 2609.38886, 2609.28654
- 背景: 三线程共同回答"astra 时代小脑以什么方式存在与进化";最重要单点是 B3 归属反转——提升 ↔ 已验证轨迹硬目标+独立真实文本门控,稳定 ↔ 切断自生成反馈(门控/冻结生成/冻结教师同向),"稳定与提升相取舍"不成立;跨线程猜想:可进化性-稳定性矛盾可用更新通道带宽来换,与线性注意力/RNN 小脑同构。执行教训:后台 GPU subagent 要"先落袋再求完"(首轮 2h 墙钟被杀时运行包为空);线程目录是精确 name-set 白名单;旧 lark open_id 失效换新。

## 2026-09-22 — 2026-09-15 至 2026-09-22(学习通道阶梯:纯上下文 → context 指挥权重 → 权重固化机制)
- Doc: https://fudan-nlp.feishu.cn/docx/HiUkdvITHoWiGrxt15nczot0nBc
- Run: runs/2026-09-22-gptpolicy-parts-composecl/
- Deep threads: GPT-Policy 精读 + 仿真上下文消融(官方仓通读确认只有真机回路、README 承诺的 RoboDojo 仿真评测未发布,故自建 matplotlib 2D 仿真 + codex gpt-6-astra 后端跑 3 任务 × 4 档上下文 × 3 种子 = 36 格;T1 按按钮开门:无演示/目标图 6/6 全胜、demo 两臂 0/6(3 格首步幻觉 done + 2 格坐标轴自陷 x/y 互换且模型自述"坐标轴误换" + 1 格释放偏差);T2 对齐插入/T3 钩子取物:仅 demo-action 各 1/3,无演示臂 T3 零次想到钩子而 demo-video 臂 32/19 次提到、败在 5cm 度量误差 vs demo-action 1.4mm——动作数值提供纯视频给不了的度量锚点,即论文"视频+动作 > 纯视频"的机制级复现;28 失败格归因:首步幻觉 9、上下文伪影 0、真失败 17(含 6 格假阳性完成)、超时 2)(2609.19138), PARTS 精读 + 玩具复现与验证器噪声拷问(2D 点质量三段链,base=BC 27%,4 臂 × 3 种子 × 60k 步;ε=0 时 27%→97±1%,稀疏 RL 79±23% 且退化;verifier 翻转噪声 ε≤0.3 平台 0.92–0.95、0.5 陡崩 0.37±0.41——阈值型容忍,代价先在样本效率 3.8k→11.0k 步,误标成功触发更多重试 346→373 部分补偿;计划外:正优势截断必需(对称优势曾把 93% 打到 0%)、fresh-actor 重训 ≥150 步摧毁策略)(2609.21788), ComposeCL 精读 + 玩具尺度机制解剖(2 层 transformer d=128、20 任务 × 100 条 key→value、LoRA r=8、6 臂 × 2 种子;超可加复现 replay+1.10pp、merge+0.15pp vs 组合 +4.40pp 交互 +3.15(3.5 倍),SI×merge 负交互 −1.7/−3.5pp 且 SI 即时习得仅 90.6%;机制三则:merge 把旧记忆搬出可训练坐标(年龄 1 存活率 0.23→0.49)、replay 是方向稳定的反遗忘拉力(cos −0.057、92% 步为负、自一致性 +0.171 为当前任务 5 倍)、SI 坐标错配直证(初始惩罚 0.05→3.1 等价于把上一任务更新再施加一遍,而旧 Ω 与新坐标相关性仍 0.78–0.88——排序有效语义已变);诊断插曲:replay 有效性受教师生成分布集中度调制,回放样本命中真实 key 为 0 时整条链失效)(2609.06986)
- Covered papers: 2609.19138, 2609.21788, 2609.06986
- Shortlisted papers: 2609.22966, 2609.18487, 2609.24682, 2609.17524, 2609.20800, 2609.14320
- 背景: 三篇互不相干的工作在"模型如何学会它原本不会的事"上构成一架阶梯——context 即时可删但随 token 计价、context 指挥的权重更新负责瓶颈修补、固化机制决定长期持有;三个实验分别打在三级上,共同指向 09-22 快/慢权重讨论里"小脑如何自进化"的实证地面。可建造的问题:没有工作把三级装进同一个系统(同一大脑既用 context 即时适应、又能发起瓶颈练习、还能把练好的东西按 replay+merge 配方固化)。

## 2026-09-17 — 单锚点纯实验巡航:有技巧地找 astra+code 的能力边界(Polanyi 三机制探针族)
- Doc: https://fudan-nlp.feishu.cn/docx/KapIdF0h6o8JGJx4bwScnJ3WnVg(通俗重写版;旧版 J9uDdAakXo12g7x0zkEccX6SnUd 因术语密度过高被替代,文内已留指针)
- Run: runs/2026-09-17-boundary-astra/
- Deep threads: Show-Harness 精读 + D/E 条件复测(论文唯一保留锚点;5 条件 × 5 回合 25/25 全破解——论文 1/20 的 D 条件(任意符号无约定)被 astra 开局 6 次调用探测全映射、零冗余;论文未做的 E 条件(任意符号+仅图像)5/5,三处泄漏堵净后成绩不变;论文负结果是被试的而非范式的)(2609.10522), 拦截族(机制③:每次桥调用世界前进 0.5s 不冻结;速度档 5/5/5/3/0,全知可行性上界逐回合审计——19 可捕捕 18、6 不可捕全部 ≤3 调用带数字论证放弃,唯一漏判 v4/t3 是"观测吃掉窗口"的刀锋局且 astra 自算与独立复算毫米级一致;抖动档 σ∈{5,15,30,60}° 打出本轮唯一真实破口:j5 全可捕只捕 2、j30 4 可捕捕 2——拦截落空后错选数学上无望的等速追击 43–82 步不止损,而 j15/j60 达全知最优;破口在策略元认知不在物理), 投掷族(机制②:2 维隐藏参数+5 档随机游走非平稳,25/25 与 oracle 同效率;d4 改用压平弹道缩短飞行时间的灵敏度削减策略,风漂移按 ½aT² 自动衰减), 绳索族(机制①:MuJoCo 单臂四关梯子 L0 刚杆/L1 链拉直/L2 摆形/L3 绕柱 ≥0.85 圈;L0 3/5(180° 反转未核验,余 56 预算)、L1 v1 2/5→v2 5/5(prompt 判据 A/B)、L2 5/5、L3 3/5(两败绕数达标 0.8875/0.883 但死从未告知的平坦性判据 on_table)、L3X 屏蔽泄漏环绕数 5/5(不算积分,过绕 ~20% 余量对冲,Δw 均值 0.99 vs L3 0.92);全部失败归因判据可观测性,无一例归因塑形能力;感知探针 10 例双通道:判据操作化后环绕判断 8/10(失误全是 |w|=0.500 刀锋)、自交叉 9/10 与 8/10、端点距离 10/10;环境三 bug 史含 astra 自行诊断持久化 bug)
- Covered papers: 2609.10522
- Shortlisted papers: (本轮按用户指令不看池内其他论文)
- 背景: 框架=Polanyi 默会通道三失效机制(①状态不可符号化/②结果空间病态/③关键快区间);边界图 v1:符号接地[实证攻破]、机制③[攻破一半]、机制①[实证守住但破口不在预想处——失败类=判据可观测性]、机制②[实证守住+仅论证];三路径含义:benchmark 要让错误策略有诱惑力且审计决策质量(全知上界法);蒸馏的最佳对象=可行性审计元行为;小脑领土修正为"状态说不清 × 判据只能体感核验"的交集,且余量策略(过绕/压平)能自发对冲不可观测性。

## 2026-09-16 — 2026-09-14 至 2026-09-16(astra 时代的接口三线:下行=程序、上行=逐方向不确定度、第三通道协议名存实亡)
- Doc: https://fudan-nlp.feishu.cn/docx/Yg12deKX7ogmbRx4nfVcawkQnXg
- Run: runs/2026-09-16-agp-syncworld-kdn/
- Deep threads: AGP 精读 + 实验 A(astra 本人在 2D 沙盒复刻 AGP 7 命令桥:6 任务 26/26;balance 全部直接合成 PD 控制器(θ:ω≈4:1 与 LQR 参考同构);windx 单样本系统辨识——第一投当探针反推风加速度,第二投偏差 0.6mm;balpush 禁控制器后 agent 写 shell 循环包住桥命令原地重建小脑,98/250 预算;副产物:同一份力序列开环回放发散、反馈重算收敛——反馈是控制律本体)(2609.12541), KDN 精读 + 玩具探针(循环联想记忆=线性高斯状态空间滤波,delta 规则=不追踪协方差特例;v1-v4 弧:稠密键机制无意义→同质各向同性最优→异质 70% 噪声池化仍优→100% 噪声各向同性崩溃 0.41 比固定 β 还差、对角唯一全制度近最优;机制=池化置信度被可靠多数锚定后饿死持续噪声方向;陈述:逐方向不确定度的价值在跨制度鲁棒性,不在制度内)(2609.07816), SyncWorld 复现 + 可观性探针跟进(发布权重首跑:272 帧 PSNR 27.78/SSIM 0.954,逐段无累积漂移,抓放接触段语义失败而指标钝感;证伪:标定收益真实——全零标定 4/4 组一致变差 -0.35~-0.93dB,但不按逐自由度协议分解——抹旋转三槽在转动主导 ep(4.24×)上零效应,段级相关 4 组仅 1 组 -0.56;协议结构在发布权重上名存实亡)(2609.09155)
- Covered papers: 2609.12541, 2609.07816, 2609.09155
- Shortlisted papers: 2609.12641, 2609.07398, 2609.11561, 2609.10522, 2609.05324, 2609.04280, 2609.10895, 2609.05588, 2609.07064, 2609.10540, 2609.07470, 2609.02886, 2608.16590, 2609.12419
- 背景: astra+π0.5 刷爆 RoboDojo(62.6 vs 第二 38.26;Astra Direct 仅 37.81),分层架构工业级验证,问题从"要不要分层"移到"层间怎么说话";接口三通道各投一票(下行=程序/上行=逐方向不确定度/上下文=协议名存实亡);RL 讨论留存(大脑=agentic RL 成熟;小脑=goal-conditioned RL 难在奖励;封建制解耦、版本闸口;危险区=双侧同速共适应)。

## 2026-09-14 — 2026-08-28 至 2026-09-14(OPD 解构:教师噪声、单 query、自监督熵整形 × 世界模型的结局分布)
- Doc: https://fudan-nlp.feishu.cn/docx/RdUmdp9eZodfQmxxeZ2c7NdEn3e
- Run: runs/2026-09-14-opsa-pawbench-syncworld/
- Deep threads: A1 教师噪声独立复测(真实权重:4B 教师符号噪声 31.3% vs 论文同口径 30.6%;14B 教师合计 27.2% 但结构翻转——正确答案被否定率 41.9%→66.7%、错误答案被肯定率 27.7%→13.9%;505 条响应/367 可用)(2608.31046), A2 五条件机制训练(自研轻量 PG 环,0.6B 学生 × 1.7B 教师,opd/单 query/固定负/固定正/OPSA + base 六臂同协议:**pass@4 全部 6.0% 且解出同一批三题**,avg@4 3.5–5.5%;动态按预测分离:教师 |A| 是固定负优势的 20 倍量级而长度/熵轨迹几乎重合、单 query 信号衰减最快(|A| 2.00→0.96)、固定正优势 25 步未复现论文坍缩反而熵升;三配置探针证明地板是模型真实能力而非协议)(2608.31046 + 2609.04172), A3 发布权重核验 + 截断诊断(AIME24 官方数据与 grader:base pass@4 20.0%/avg@4 10.0% → OPSA 40.0%/24.2%;30 题里 26 题的批次至少一条回答撞 16384 上限,整批自然结束的 16 条回答全对;双倍预算(32768)重测最截断的 6 题:24 条从 0 正确变 3 正确,其余失败分"没写完"(9 条连 \boxed{} 都没写出)与"写错了"(第 4 题自然结束于 23189 token 而答案 240 vs 80))(2608.31046), 实验 B 随机结局玩具世界(解析参考分布,五动作 500 次 rollout 平均 TVD:det 0.721 / VAE 0.208 / z-diffusion 0.102 / oracle 0.039;支持覆盖率 1/9、6/9、6/9、8/9)(2608.27345), SyncWorld 代码审计(标定 episode 进上下文;发布权重与论文四点差异:主干 Wan2.2-5B→Cosmos3-Nano、动作单位米→厘米、跨注意→MoT 联合自注意、标定 12→6 段——论文主表数字无法用发布权重复现)(2609.09155)
- Covered papers: 2608.31046, 2609.04172, 2608.27345, 2609.07398, 2609.09155
- Shortlisted papers: 2608.12564, 2608.24646, 2608.26872, 2609.00188, 2609.02886, 2609.03241, 2609.05588, 2609.08798, 2609.10522, 2609.10540, 2609.11561
- 背景: 两条主线在"分布"上会合——OPSD 侧证明教师内容近乎可剥离(收益 = 压制学生自己采样的低概率 token 的分布整形),世界模型侧证明单条可信轨迹 ≠ 结局分布对齐。可复用判据两条:其一,长 CoT 评测必须报告 token 预算与自然结束率(小预算下 avg@k 只是下界);其二,机制类对照实验要求学生能力高于评测地板(0.6B × MATH-500 上六臂共享同一地板)。

## 2026-08-27 — 2026-08-26(WAM 接口的抽象层级)
- Doc: https://fudan-nlp.feishu.cn/docx/C3UVd4N4cosmCxxkVFIcf43anxf
- Run: runs/2026-08-27-gigabrain-lawa-worldecho/
- Deep threads: GigaBrain-0.7 精读(三系统:S2 PaliGemma2-3B 规划 / S1 双流 VLA 3.5B+0.5B / S3 世界价值模型 5B,子目标图+二元优势注入 prompt 推理恒取 1;骨干更大更差 Gemma4 8.5B 叠衣服 0%;双流 vs 交叉注意 0.221s vs 0.073s;System3 消融礼物包装 0→80%;RoboTwin Hard 67.9% vs π0.5 46.0% 但 Easy 反输 66.8 vs 70.7;EBench 33.30 非第一)(2608.15875), LAWA 精读 + 实验 C(潜动作意图接口=冻结 ViPRA 式分词器+SAM2 掩码辅助+第一人称预训练;RoboCasa 65.6/80.8 比 Fast-WAM +9.6/+4.5,承重墙=无预训练时比 Joint-WAM 低 3.4/2.0;实验 C 玩具 WAM-IF:全量 lawatok 3.0% vs joint 26.25% 锚点假说全量证伪,少样本 lawatok 16.0% vs 其他 3/7/7% 锚点收益只在数据稀缺处显现,与论文 few-shot 放大模式同向;全量<少样本倒挂悬案)(2608.24882), WorldEcho/WorldSync 精读 + 实验 D(off-expert 动作跟随诊断:五类查询+视觉门+SE(3) NDTW 门控误差;WorldSync=扩覆盖+AFE+IE;实验 D 玩具 AC-WM EE-ADE 中位 px n=60/类:demo 1.14/xstate 2.27/perturb 3.13/random 8.64 单调退化复现;扩覆盖 random 反略差 8.93;IE 唯一改善最远分布查询 -11%,方向同论文、幅度弱得多,论文 -34%;arm-loss≈0 玩具无纹理视觉崩溃半边复现不了)(2608.24885)
- Covered papers: 2608.15875, 2608.24882, 2608.24885
- Shortlisted papers: 2608.24115(PonderPounce), 2608.24101(TrAct), 2608.23041(AutoSaddler), 2608.24714(GaussianWAM), 2608.23831(ARLI), 2608.24845(LAION-BVD)
- 背景: 三篇按接口抽象层级排开(LAWA 潜动作 token 最贴动作 / GigaBrain 标量价值+子目标图最贴语义 / WorldEcho 不立接口而给视频式未来立度量+修复配方);锚点假说分裂结果(全量证伪、few-shot 成立且放大),IE 因果消融方向成立幅度弱;逐样本 ADE 未落盘做不了显著性检验,教训记入记忆

## 2026-08-26 — 2026-08-25(WAM 接口形态专题)
- Doc: https://fudan-nlp.feishu.cn/docx/JZA7djXUEoVGTwxXQVIcpxXXnch
- Run: runs/2026-08-26-hydra0-ld4wam-unimem/
- Deep threads: Hydra-0 精读 + 实验 A(AllTracker×DROID 6 集地基噪声:中位 2-7px 干净但阵发性爆发,半数集 p95 16-84px、inlier 低至 50%,ep004 相机中途被动漂移 48px;仿射拟合吸收未知外参的残差法)(2608.18077), LD4WAM 精读 + LDM 代码核验 + 实验 B(冻结 LDM 在 OOD DROID 上的运动探针:val R²≈0.02-0.07 全地板、仅 z 维可解 0.20→0.39;DINOv3 过拟合对照 train 0.99/val 负;幅度对照排除逐集外参错位;检索 same_ep 0.376 vs cross_ep 0.162=外观泄漏;roll ±π 环绕假警报修复)(2608.22403), UniMem 精读 + openpi fork 代码审计(事件驱动记忆、关键帧缓存 90ms 恒定;null 权重 0.02 的 append-only 不对称;作者自文档化 seeding PE bug;MemER 失败模式实证分层接口脆性;无权重)(2608.22869)
- Covered papers: 2608.18077, 2608.22403, 2608.22869
- Shortlisted papers: 2608.22591(WorldToken), 2608.22364(WAM-OPD), 2608.23486(GeoWAM), 2608.20430(RISE), 2608.23224(TOWN-VLA), 2608.20169(Task-CoEvolve);2608.23189(EchoWM)、2608.23565(ReWorld)按窄定义减分
- 背景: WAM 动作接口三形态拼齐(Dyna-2 分离边际场 / Hydra-0 像素流 / LD4WAM 潜动力学桥),两个实验各咬后两者一口:像素流地基噪声阵发、潜桥 OOD 掉崖;记忆线 UniMem 投"单骨干+自我监测上行"一票。悬念:z 维幸存或可作跨域鲁棒性探针;阵发坏段是否=接触密集段

## 2026-08-24 — 2026-08-18 to 2026-08-24(推理时算力专题)
- Doc: https://fudan-nlp.feishu.cn/docx/SZx8d42kDoom9Hxn5FvcPSSBnXe
- Run: runs/2026-08-24-tau0vla-dalewm/
- Deep threads: τ₀-VLA 精读 + 代码解剖 + 启智实跑(混合线性注意力骨干 18/24 层 GatedDeltaNet;零样本夹爪常数偏移失败 MSE 0.01126;冻骨干微调 500 步 202 秒 MSE→0.00264;FM 步数 K=1≈K=10 平台期;from_pretrained 静默解冻 bug 及补丁)(2608.16885), DA-LeWM 诊断复刻到自家 LeWM/PSG 检查点(Plan-Real 0.665→0.670 接地头不修决策对齐预言证实;CEM elite 崩塌复现;Cube 缺口以扰动演示候选补上;Claim-1 0.583→0.722)(2608.18746), Dyna-2 官方博客按技术报告精读(100 万小时纯人类视频 WAM;嵌套等比例 ladder;首个人→机零样本转移 scaling law;视频=独立 scaling axis 归因实验;单步蒸馏追逐博弈 10203ms→110ms)
- Covered papers: 2608.16885, 2608.18746, dyna-2-blog(https://www.dyna.co/dyna-2);2608.14022(ForgeWM)曾精读但因不符合窄定义世界模型从报告撤下
- Shortlisted papers: 2608.19891, 2608.16590, 2608.14036, 2608.19197, 2608.18701, 2608.14441, 2608.15008, 2608.17393
- 背景: 三篇共同指向"推理算力往哪花"(高层束搜索/低层砍步数/排序保真是地基);低维控制分布上多步去噪边际收益薄的跨域互证;决策对齐与信息充分性独立轴在自家模型上证真,下一步动作=加 inverse/goal-action 头

## 2026-08-24 — 外参标定 × 相机中心动作专题第二日(组会终稿)
- Doc: https://fudan-nlp.feishu.cn/wiki/PA11wO4UXiwLV1kyJuyc8Xcenkb(组会终稿,写入用户 wiki;巡航版见 08-21 条目)
- Run: runs/2026-08-21-camvla-calibration/(新增线程 exp-intrinsic-ekf / exp-frame-rep / exp-imagespace-precision / exp-recovery-channels / action-interface 测绘;终稿 assets/report_final.docxxml)
- Deep threads: 内参三实验(管线审计:有效焦距离散 2–3.4 倍、预处理沉默重写几何;OpenVLA 焦距 ±10% 仍保 60–70%;EKF 联合估计:可观性靠深度多样性不靠旋转、联合 CRB 恶化 53×、串行标定烙错、焦距失配被外参无声吸收无告警、热维护分层 Q 滞后<0.6%), 实验 B2 动作表示公平对照(差别=信息可得性:Base+稠密位姿可达 ~1.0 但需 10× 数据;B2b 跨本体 Cam 无标签未见本体 0.983 vs 基座系全条件 ~0.4——相机系=构造性解耦), 图像空间动作表示 23 篇测绘(四族=时间密度轴切片;三元悖论在轨迹层消解;免标定仅 ATM/TraceVLA/PIVOT;RVT-2 唯一真机毫米级;ReKep 自动接地 44.3% vs 人工 68.6%)(2010.14406, 2209.05451, 2306.14896, 2406.08545, 2402.07872, 2403.03174, 2401.00025, 2412.10345 等), 实验 G/H 精度预算(横向 Z·δu/f 免费、深度 δZ=Z²δd/(bf) 买基线 b·f≳50 抓取/130–270 插入、双目间旋转 1°→38mm vs delta 0.87mm 44×、平面内旋转两点白送 0.57°、出平面 1° 级必须外观模板)
- Covered papers(新增): 2010.14406, 2209.05451, 2306.14896, 2406.08545, 2306.17817, 2402.10885, 2402.07872, 2403.03174, 2406.10721, 2310.11441, 2401.00025, 2405.01527, 2407.15208, 2401.11439, 2410.11758, 2311.01977, 2412.10345, 2302.00111, 2310.10639, 2307.05973, 2409.01652, 2501.03841, 1903.06684
- 背景: 组会终稿四章按行推进(内参→外参→仅变换表示→图像空间表示),沿安装形态收句;混合架构扩为四段式(学习式冷启动+批处理对准+滤波热维护+协方差进策略);执行经验:push_report --existing-doc/--as user、lark-cli ok:true 静默失败守卫、GitHub 100MB 硬限(实验数据集不入库)

## 2026-08-21 — 外参标定 × 相机中心动作(老师交办专题,不限近期)
- Doc: https://fudan-nlp.feishu.cn/docx/XyOpdswlmokrp9xMAzPcBgPSnJl
- Run: runs/2026-08-21-camvla-calibration/
- Deep threads: CamVLA 精读 + 第三方复现代码核验(相机系 delta + 几何头自估 hand-eye,平移相消,特征源消融)(2607.05396), OC-VLA 精读 + Dita 代码核验(官方仓空壳=Dita+flag;训练只依赖 R、部署端平移误差以 R^⊤δt 泄漏)(2508.13103), 标定线(ARC-Calib 探索运动 3 次 0.0225rad;FastCal 松耦合+FIM 秩揭示 TSVD+时间衰减;结构可观≠数据集可观)(2503.14701, 1902.10585), 动作接口线误差路径谱系(AxisGuide 渲染坐标轴 6°/3cm 内不掉、BARX EE traces 收益在训练期、ContactFlow 3D 接触点条件整链敏感)(2606.06761, 2607.27549, 2607.26579), 实验 A:EKF 在线 hand-eye(直线运动留 1 维不可观 FIM 1.3e-9 vs 体积 1.9e3;体积运动近 CRB 0.21°/0.11cm;Q 匹配阶跃半恢复 ~9s;误差 ACF(1)=0.90-0.96 慢变偏差;Q=0 自信地错 vs 批处理 GN 达 CRB), 实验 B:blob-world 孪生头(Base 单视角 8/19 点脆断 vs Cam 全 1.0;K=1 三种误差形态全补偿,K=5 static 唯一破功 0.90/0.98——边界=重规划频率), 实验 C:OpenVLA-7B×LIBERO-Spatial 真实权重 222 集(baseline 85% 复现;raw ±15°=0 崩溃复现;rescue 只在 task0@+10° 恢复 0.40→1.00,±15° 双符号均 0——崩溃以视觉编码漂移为主、动作系失配为辅)
- Covered papers: 2607.05396, 2508.13103, 2503.14701, 1902.10585, 2606.06761, 2607.27549, 2607.26579
- Shortlisted papers: 2604.15814, 2601.08034, 2408.10562, 2503.14051, 2311.01335, 2603.05868, 2506.22242, 2510.02268, 2601.08414, 2601.01188
- 背景: 外参来源四代谱系 × 动作表示误差路径谱系;三条判据:delta 动作只需旋转(平移相消)、误差时间结构×重规划频率是成败边界、动作系修复是感知修复的补集;架构空白=学习式冷启动+滤波热维护+协方差进策略没人做全

## 2026-08-17 — 2026-08-15 to 2026-08-17
- Doc: https://fudan-nlp.feishu.cn/docx/RE8YdxIiaomTHWxQusBc9RGxnMb
- Run: runs/2026-08-16-omega0-psgjepa/
- Deep threads: PSG-JEPA 真实复训 + 逐维可辨识性探针(H200 双模型同种子 10 epoch;baseline 逐维 r 与像素可见性相关 0.42=缺口机制证据;接地头外科手术式修补:腕部偏航 r 0.03→0.76、关节速度 ≤0.20→0.73-0.91 由动态头 Δq 监督注入、未监督 privileged 维原地不动;长程 rollout 改善复现 30 步 1.65 vs 1.90)(2608.06799), ω-0/ω-HOME 数据集探针(并发度 mop 0.866 vs apple 0.048;遥操作时延 70-230ms;target 只覆盖腕部 6 关节)(2608.06375), Marionette 精读(显式状态外置 + 零参数图形桥;软惩罚被优化器交易掉、硬约束成立的阴性结果)(2608.14530), Cosmos 3 精读(五模态 MoT、动作=token、条件方案即噪声掩码、15000 位置间隔)(2606.02800), Beyond Final Scores 精读(经验复用弱模型收益最大、harness 演化不跨任务族、钻空子五倍于真创新)(2608.13417)
- Covered papers: 2608.06799, 2608.06375, 2608.14530, 2606.02800, 2608.13417
- 背景: 主线四篇构成"动作/状态如何住进世界模型"的谱系:PSG-JEPA 钉潜变量 → ω-0 蒸馏控制器潜变量 → Marionette 状态外置 → Cosmos 3 动作 token 化;横切判据=软损失塑表征、硬约束管记账

## 2026-08-15 — 2026-08-13 to 2026-08-15
- Doc: https://fudan-nlp.feishu.cn/docx/M51udmbAiomUdZx0EhDcM6rynhc
- Run: runs/2026-08-15-cmd-evoke/
- Deep threads: CMD 精读 + 线性高斯玩具三对照(acausal 梯度比解析单调增 0.08→0.38;关键发现=错配代价是训练瞬态而非稳态:W=A 良性不动点,同预算下双向学生被拖慢,ar=0.9 因果 16 轮到真值/双向 32 轮,途中部署误差差 0.42=4 倍噪声底;Prefix Scoring 同量级,ar=0.9 误差 0.441→0.169)(2608.13391), EVOKE 代码审计 + H200 真机实跑(57GB 权重;diffusion 2.01s/chunk 复现论文 2.11s 口径,完整管线 10.2s;segment prompt 切换实测生效;warp-off 对照证实"warp=唯一相机通道"但零样本 i2v 下 warp on 反而色彩漂移)(2608.13546), DreamX-Phi 作交叉邻居(离线完整轨迹下双向 DMD 合法,补全规则另一面)(2608.13489)
- Covered papers: 2608.13391, 2608.13546, 2608.13489
- Shortlisted papers: 2608.13552, 2608.13049, 2608.11739, 2608.12990, 2608.10538, 2608.13560, 2608.11350
- 背景: 监督信号第三轴(部署信息集对齐)确立——与清晰度轴、分布形状轴并列;CMD(时间边界)/EVOKE(时域+条件调度+空间状态)/DreamX-Phi(离线合法性)三篇同日收敛

## 2026-08-13 — 2026-08-11 to 2026-08-13
- Doc: https://fudan-nlp.feishu.cn/docx/UlnrdNhbKoG2x8xeuD0c5A1cnnd
- Run: runs/2026-08-13-geniworld-uopsd-nwat/
- Deep threads: GeniWorld 精读 + Ctrl-World 代码三角验证 + 四条件接口消融玩具重建(渲染接口域内/接地优势属实,但论文盲区答案偏"接地":static≈shuffle≈motion;OOD 泛化与 few-step 鲁棒性在玩具尺度不成立→归因预训练先验而非接口)(2608.06332), U-OPSD 精读 + 方法重建 + 错误共识训练动态探针(巩固侧 pass@1 +5.7/+11.0 泛化成立、失明侧一字不动、放大侧在 held-out 露出尾巴 wrong_agree 0.589→0.701;τ=0.5 把"自信地错∩不一致"交集切掉)(2608.06296), NWAT 轻线程(位置>打分器;模糊效用信号下学习型价值模型打不过启发式,与 RynnValue/U-OPSD 拼出监督信号清晰度光谱)(2608.08389)
- Covered papers: 2608.06332, 2608.06296, 2608.08389
- Shortlisted papers: 2608.10915, 2608.10744, 2608.10299, 2608.09096, 2608.02508, 2608.10875
- 背景: Dyna-2 新闻(2026-08-10,1M 小时人类视频 WAM,宣称首个纯人类数据 scaling law;技术报告未放出,数字待核验)

## 2026-08-12 — 2026-08-11 to 2026-08-12
- Doc: https://fudan-nlp.feishu.cn/docx/AwcedMOnpo0EyAxs5mFclI3inAe
- Run: runs/2026-08-12-rynnvalue-shortcuts-ouroboros/
- Deep threads: RynnValue 精读 + 官方 4B 权重八条件捷径压力测试(内容接地证实 shuffle ρ=0.76;多尺度回退检测;frozen 时序泄漏与 Success 假阴性两个警告)(2608.09853), Invisible Shortcuts 精读 + 三真实编码器 MP/SPD 实测(SigLIP 57%/CLIP 53%/DINOv2 18% 痕迹梯度)(2608.05424), Ouroboros 精读 + 947 commit git 考古(74% agent 署名、BIBLE 自修订 12 次、86.74% 官方 PR 未合入)(2608.08311)
- Covered papers: 2608.09853, 2608.05424, 2608.08311
- Shortlisted papers: 2608.09888, 2608.09819, 2608.07169, 2608.08285, 2608.08097, 2608.08722

## 2026-08-10 — 2026-08-08 to 2026-08-10
- Doc: https://fudan-nlp.feishu.cn/docx/ViE2dEgqmonnOqx3CnZcHAWOnDd
- Run: runs/2026-08-10-roundtrip-worldtrace-simwam/
- Deep threads: Round-Trip Consistency 精读 + 六机制 Lorenz/单摆对照探针("吸引子失明"猜想证伪为虚警,C_i 测的是逆向腿)(2608.00675), WorldTrace 精读 + Qwen3 真实权重 RoPE 相消三组测量(逐频率存活、logit 平凡性、softmax 读权重)(2608.07408), SimWAM 精读 + 推理路径审计(视频塔未退场)+ 双 checkpoint census/IL-RL delta + 4090 prefill 截断探针(表征第 ~15 层收敛、prefill 仅占延迟 4.5%)(2608.07468)
- Covered papers: 2608.00675, 2608.07408, 2608.07468
- Shortlisted papers: 2608.05424, 2608.06729, 2608.06375, 2608.06994, 2608.06799, 2608.01851, 2608.05219, 2608.05703, 2608.06756

## 2026-08-08 — 2026-08-06 to 2026-08-08
- Doc: https://fudan-nlp.feishu.cn/docx/TKxSdihK6oEffBxiCUhcnSlxnHh
- Run: runs/2026-08-08-mass-memorytrust/
- Deep threads: MASS 精读 + typed-carrier 核心消融独立复现（5.61M/2.85M 双模型）+ 三探针（合法平行世界线 70.6%、确定性流 tick 1 全分歧、世界死亡吸引子 24–50 唯一状态）(2608.06257), When Memory Lies 精读 + SpatialSTALE 测试床重建与校准 + 模态鸿沟开源复跑（Qwen3-VL-8B 文本 1.000 vs 视觉 0.158)+ 图像消融（"对图像敏感但读不懂"第三种失败模式）+ 四因素仲裁曲线（文本天花板 null result)(2608.04574)
- Covered papers: 2608.06257, 2608.04574
- Shortlisted papers: 2608.05369, 2608.01964, 2608.05013, 2607.23783, 2608.06197, 2608.05042, 2608.03392, 2608.06374

## 2026-08-07 — 2026-08-04 to 2026-08-06
- Doc: https://fudan-nlp.feishu.cn/docx/N50edTJGso5vkzxtW9FceyWJnzf
- Run: runs/2026-08-07-worldcycle-wamspace/
- Deep threads: WorldCycle 精读 + ABot-World-0 六协议可逆循环探针（sink 锚定骗过闭环指标；avatar 转身代逆平移；回归后功能衰减 3×）(2608.04964), WAM 未来监督空间之争：ST-WAM/SG-WAM 精读与代码审计 + 三元组诊断独立复现 99 组（核心主张成立、VAE 判别率数字翻转、DINO 不变性过剩新发现）(2607.28993, 2608.01397)
- Covered papers: 2608.04964, 2607.28993, 2608.01397
- Shortlisted papers: 2608.03207, 2608.00486, 2608.02603, 2608.02580, 2608.02713, 2608.01127, 2607.29613, 2608.03994

## 2026-08-05 — 2026-07-20 to 2026-08-05
- Doc: https://fudan-nlp.feishu.cn/docx/Mc34d9LkeounK4xcyrLcpqIDnmf
- Run: runs/2026-08-05-visual-memory-posthoc-faithfulness/
- Deep threads: VLA 视觉记忆：NativeMEM/SOMA 精读 + MemoryVLA 固定槽 consolidation 代码审计与完整 checkpoint 结构核验 + History-Swap benchmark 设计（2607.06678, 2605.22283）, hindsight 合理化：Post-Hoc Reasoning 分阶段 Qwen3-VL-8B activation steering + Faithful Self-Evolvers 扰动代码审计与 uptake×robustness 二维重定义（2603.01437, 2601.22436）
- Covered papers: 2607.06678, 2605.22283, 2603.01437, 2601.22436
- Shortlisted papers: —（四篇均进入两条深挖线；本条为同日初稿经用户反馈后的唯一 canonical 大修版）

## 2026-08-03 — 2026-08-02 to 2026-08-03
- Doc: https://fudan-nlp.feishu.cn/docx/IOIwdEw2hoSguvxr1qNcs3YunWg
- Run: runs/2026-08-03-vtla-vipe-spatialcli/
- Deep threads: N₀-VTLA 精读 + 代码解剖(放出权重≠论文架构)+ 真实权重合成批次 z 敏感性探针 (2607.23782), VIPE 精读 + Wan2.2-5B 条件帧编辑反向检验(8 场景 × 3 编辑真实生成) (2607.25537), SpatialCLI 精读 + 放出范围核验(Internalize 数据未放出) (2607.27703)
- Covered papers: 2607.23782, 2607.25537, 2607.27703
- Shortlisted papers: 2607.28415, 2607.22561, 2607.21848, 2607.22393, 2607.23806, 2607.25308

## 2026-08-02 — 2026-07-31 to 2026-08-02
- Doc: https://fudan-nlp.feishu.cn/docx/Pfa4dqGlVoC9q4xmUd6cudzDnzh
- Run: runs/2026-08-02-ace-phizero-shadowdancer/
- Deep threads: ACE-Data-0 测量引擎规格核验 + 发布状态三角验证 (2607.28625), PhiZero 精读 + Wan2.2-5B 8 场景物理失败模式解剖实验 (2607.28624), ShadowDancer 精读 + sprites cross-shadow 正则/配对机制探针 (2607.28362)
- Covered papers: 2607.28625, 2607.28624, 2607.28362
- Shortlisted papers: 2607.27180, 2607.26056, 2607.26037, 2607.26754, 2607.27380, 2607.26760, 2607.28227, 2607.28568, 2607.22798, 2607.23402

## 2026-07-31 — 2026-07-18 to 2026-07-30
- Doc: https://qcn0umnxrmj2.feishu.cn/docx/B10IdsJp0okcqXxwei2cPQlGnkg (本地副本: runs/2026-07-31-abotworld-umi-turbovla/report.docxxml)
- Run: runs/2026-07-31-abotworld-umi-turbovla/
- Deep threads: ABot-World-0 4090 实跑 + 640-block 可控性阵发崩溃实验 (2607.19191), UMI 数据 fidelity×scale + HiFi-UMI-2K recovery 含量测量 (2607.15330, 2607.25895), 实时策略口径核验 + πR² staircase 玩具复现 (2607.27205, 2607.26055)
- Covered papers: 2607.19191, 2607.15330, 2607.25895, 2607.27205, 2607.26055
- Shortlisted papers: 2607.26754, 2607.26037, 2607.18367, 2607.23909, 2607.19343, 2607.18703, 2607.17977, 2607.27180, 2607.13429, 2607.24744, 2607.11498, 2607.25337, 2607.16401, 2607.14183, 2607.21655, 2607.24653

## 2026-07-18 — 2026-07-17
- Doc: https://fudan-nlp.feishu.cn/docx/P3S7dtwhyomKNZxULvocMplknX6
- Run: runs/2026-07-18-badwam-robotttt-gamestate/
- Deep threads: BadWAM world-action drift toy-WAM reconstruction + attack probe (2607.15207), RoboTTT fast-weight context probe (2607.15275), Pixels-to-States game-engine taxonomy triangulation (2607.14076)
- Covered papers: 2607.15207, 2607.15275, 2607.14076
- Shortlisted papers: 2607.13399, 2607.14777, 2607.15038, 2607.14187, 2607.14935, 2607.14952

## 2026-07-17 — 2026-07-16
- Doc: https://fudan-nlp.feishu.cn/docx/DVafdVjjvowpWPxo7x8cIJzmnQe
- Run: runs/2026-07-17-gigaworld05-harness-spear/
- Deep threads: GigaWorld-Policy-0.5 action-centered WAM code+weights verification (2607.13960), Harness Handbook behavior localization + mini-handbook probe on real Terminus-2 (2607.13285), SPEAR UE reflection-driven simulator code trace (2607.06701)
- Covered papers: 2607.13960, 2607.13285, 2607.06701
- Shortlisted papers: 2607.13104, 2607.12747, 2607.07702, 2607.12625, 2607.13921, 2607.12477, 2607.12395, 2607.13125, 2607.13639, 2607.09786

## 2026-07-16 — 2026-07-14 to 2026-07-15
- Doc: https://fudan-nlp.feishu.cn/docx/UIt3d2fE0oc8F7xZ0aAcPaFMnyf
- Run: runs/2026-07-16-densereward-terrazero-flowwam/
- Deep threads: DenseReward failure synthesis for dense rewards (2607.13033), TerraZero procedural driving sim and zero-demo self-play (2607.13028), FlowWAM optical flow as unified action representation for WAMs (2607.13017)
- Covered papers: 2607.13033, 2607.13028, 2607.13017
- Shortlisted papers: 2607.12992, 2607.12931, 2607.12892, 2607.12659, 2607.12571, 2607.12356

## 2026-07-14 — 2026-07-08 to 2026-07-14
- Doc: https://fudan-nlp.feishu.cn/docx/CQBSdrQELoOXcExGR83cZzasnvc
- Run: runs/2026-07-14-genception-lhtb-robodojo/
- Deep threads: GenCeption generative video as universal vision prior (2607.09024), Long-Horizon-Terminal-Bench dense grading for long-horizon agents (2607.08964), RoboDojo sim-and-real manipulation diagnosis (2607.04434)
- Covered papers: 2607.09024, 2607.08964, 2607.04434
- Shortlisted papers: 2607.09657, 2607.09661, 2607.06403, 2607.06291, 2607.05373, 2607.02403, 2607.04988, 2607.04425, 2607.06838, 2607.08716

## 2026-07-13 — 2026-07-08 to 2026-07-13
- Doc: https://fudan-nlp.feishu.cn/docx/UC4pdUL3bo8OS1xXokIch228nKb
- Run: runs/2026-07-13-lingbot-kinematic-memory/
- Deep threads: LingBot world models (2607.07675, 2607.07534), Imagined Rollouts kinematic diagnosis (2607.05966), MIRA multiplayer world models (2607.05352)
- Covered papers: 2607.07675, 2607.07534, 2607.05966, 2607.05352
- Shortlisted papers: 2607.07608, 2607.06442, 2607.06018, 2607.04434, 2607.03723, 2607.05765, 2607.08716, 2607.08768, 2606.30111, 2607.02501, 2607.07508, 2607.06987

## 2026-07-12 — 2026-07-08 to 2026-07-11
- Doc: https://fudan-nlp.feishu.cn/docx/XjeTdcYjroyDJUxikhPcEAE3nld
- Run: runs/2026-07-12-lamem-rynnworld-sieve/
- Deep threads: LaMem-VLA latent-memory probe (2607.07608), RynnWorld-4D code trace and 4D-policy analysis (2607.06559), SIEVE structure-aware selection probe (2607.06442)
- Covered papers: 2607.07608, 2607.06559, 2607.06442
- Shortlisted papers: 2607.08716, 2607.04988, 2607.03751, 2607.06558, 2607.06291, 2607.05352, 2607.06018, 2607.05765, 2607.05390, 2607.07534, 2607.07675, 2607.02466, 2607.04434, 2607.06403, 2607.02646, 2607.07508, 2607.08763, 2607.03748, 2607.03723, 2607.08768, 2607.06838

## 2026-07-11 — 2026-06-28 to 2026-07-11
- Doc: https://fudan-nlp.feishu.cn/docx/JaRGdeEawoAvAKxPQCgc3ZHFnUg
- Run: runs/2026-07-11-gigaworld-vla-corrector-physis/
- Deep threads: GigaWorld-1 world-model policy evaluation (2607.02642), PhysisForcing physics-reinforced world simulator (2606.28128), VLA-Corrector detect-and-correct inference (2607.01804)
- Covered papers: 2607.02642, 2606.28128, 2607.01804
- Shortlisted papers: 2607.06559, 2607.05390, 2607.02403, 2607.02517, 2607.05966, 2607.04434, 2607.07608, 2607.03751, 2607.00678, 2607.00272, 2607.02501

## 2026-06-27 — 2026-06-26 to 2026-06-27
- Doc: https://fudan-nlp.feishu.cn/docx/RXoKdXYYtowcXjxSELKckfghnRb
- Run: runs/2026-06-27-icwm-fastlew-hallucination/
- Deep threads: In-Context World Modeling for Robotic Control (2606.26025), Fast LeWorldModel (2606.26217), Hallucination in World Models is Predictable and Preventable (2606.27326)
- Covered papers: 2606.26025, 2606.26217, 2606.27326
- Shortlisted papers: 2606.27364, 2606.26790, 2606.26907

## 2026-06-25 — 2026-06-23 to 2026-06-25
- Doc: https://fudan-nlp.feishu.cn/docx/NXqedB7DAo2mx3xLcyhct759ndd
- Run: runs/2026-06-25-robotwin-foresight-beyond-gradients/
- Deep threads: RoboTwin 2.0 synthetic bimanual data engine (2506.18088), Foresight failure detection with action-conditioned world-model latents (2606.23085), Learning Beyond Gradients heuristic-learning paradigm (blog)
- Covered papers: 2506.18088, 2606.23085
- Shortlisted papers: 2606.20092, 2606.24742, 2606.22540

## 2026-06-22 — 2026-06-15 to 2026-06-22
- Doc: https://fudan-nlp.feishu.cn/docx/WA6hdqAhWox75Zx0DkRcAxULnTG
- Run: runs/2026-06-22-humanscale-playful-imagewam-wrbench/
- Deep threads: HumanScale egocentric vs. real-robot pretraining (2606.20521), ImageWAM image-editing world-action model (2606.19531), WRBench persistent-state diagnosis (2606.20545), Playful RATS code-as-policy play learning (2606.19419)
- Covered papers: 2606.20521, 2606.19531, 2606.20545, 2606.19419
- Shortlisted papers: 2606.15133, 2606.20515, 2606.19980, 2606.16122, 2606.20083, 2606.19495, 2606.18847, 2606.17480, 2606.18558, 2606.17030, 2606.14667, 2606.19338, 2606.00793, 2606.18180

## 2026-06-18 — 2026-06-16 to 2026-06-18
- Doc: https://fudan-nlp.feishu.cn/docx/Yc1HdNNXEoTGk2xuG3rcVtpEnSb
- Run: runs/2026-06-18-guava-kairos-omniagent/
- Deep threads: Guava harness for embodied manipulation (2606.18363), Kairos native world model stack (2606.16533), OmniAgent active perception (2606.19341)
- Covered papers: 2606.18363, 2606.16533, 2606.19341
- Shortlisted papers: 2606.18375, 2606.18208, 2606.18180, 2606.18216, 2606.17628, 2606.17861

## 2026-06-17 — 2026-06-16 to 2026-06-17
- Doc: https://fudan-nlp.feishu.cn/docx/B5IxdNyLAoqHcNxyoZHc7CGenMJ
- Run: runs/2026-06-17-aceego-actworld-motionvla/
- Deep threads: ACE-Ego-0 egocentric-robot VLA pretraining (2606.17200), ActWorld action-aware interactive world model (2606.17730), MotionVLA dual-stream humanoid motion tokenizer (2606.15142)
- Covered papers: 2606.17200, 2606.17730, 2606.15142
- Shortlisted papers: 2606.17054, 2606.17030, 2606.15768, 2606.17043, 2606.16519

## 2026-06-16 — 2026-06-15 to 2026-06-16
- Doc: https://fudan-nlp.feishu.cn/docx/NtxjdBv3AoNSQPxWD4XcqFpqnce
- Run: runs/2026-06-16-gam-apt-dreamx/
- Deep threads: Geometric Action Model (2606.17046), APT action-expert pretraining (2606.12366), DreamX-World 1.0 (2606.16993)
- Covered papers: 2606.17046, 2606.12366, 2606.16993
- Shortlisted papers: 2606.15631, 2606.09813, 2606.06194, 2606.14777, 2606.16295, 2606.17030, 2606.16519

## 2026-06-15 — 2026-06-15
- Doc: https://fudan-nlp.feishu.cn/docx/SVnEd0IsyobD8fx71yPcHPCynsd
- Run: runs/2026-06-15-mu0-hyvla/
- Deep threads: μ₀ 3D interaction-trace world model (2606.13769), Hy-Embodied-0.5-VLA full robot learning stack (2606.14409)
- Covered papers: 2606.13769, 2606.14409
- Shortlisted papers: 2606.13679, 2606.14249, 2606.14579, 2606.12384

## 2026-06-07 — 2026-05-28 to 2026-06-07
- Doc: https://fudan-nlp.feishu.cn/docx/G8dFd8ry2oC3yZxdIb3cGvwonnc
- Run: runs/2026-06-07-cosmos3-grail-qwenvla/
- Deep threads: Cosmos 3 omnimodal world models (2606.02800), Qwen-VLA text-to-action pretraining (2605.30280), GRAIL synthetic humanoid loco-manipulation (2606.05160)
- Covered papers: 2606.02800, 2605.30280, 2606.05160
- Shortlisted papers: 2606.03603, 2606.01247, 2606.03985

## 2026-06-10 — 2026-06-08 to 2026-06-10
- Doc: https://fudan-nlp.feishu.cn/docx/I2QadXXR6o0i9Kx8U5UcKbb5npf
- Run: runs/2026-06-10-oasis-ahawam-tbdvla/
- Deep threads: OASIS sim-to-real humanoid loco-manipulation (2606.08548), AHA-WAM async world-action modeling (2606.09811), TBD-VLA temporal block diffusion VLA (2606.07895), QGF test-time gradient guidance for flow policies (2606.11087)
- Covered papers: 2606.08548, 2606.09811, 2606.07895, 2606.11087
- Shortlisted papers: 2605.25077, 2606.06556, 2606.09669, 2606.11129, 2606.09828, 2606.07723, 2606.06476

## 2026-06-14 — 2026-06-08 to 2026-06-14
- Doc: https://fudan-nlp.feishu.cn/docx/VpjwdvelZo2tW6xUjP3ccv8lnp5
- Run: runs/2026-06-14-weaver-eurekagent-repwam/
- Deep threads: WEAVER latent world model for manipulation (2606.13672), RepWAM representation visual-action tokenizer (2606.13674), EurekAgent environment engineering for autonomous research (2606.13662)
- Covered papers: 2606.13672, 2606.13674, 2606.13662
- Shortlisted papers: 2606.12072, 2606.01027, 2606.11482, 2606.09426, 2606.08039, 2606.13681, 2606.11926, 2606.11119

## 2026-06-12 — 2026-06-11 to 2026-06-12
- Doc: https://fudan-nlp.feishu.cn/docx/YT9Rd6YeLoHZxQx1TczcBWpCn1e
- Run: runs/2026-06-12-spatialclaw-moverse-labvla/
- Deep threads: LabVLA scientific-lab VLA (2606.13578), MoVerse panoramic Gaussian world model (2606.13376), SpatialClaw code-as-action spatial reasoning (2606.13673)
- Covered papers: 2606.13578, 2606.13376, 2606.13673
- Shortlisted papers: 2606.12195, 2606.13681, 2606.13662, 2606.11926, 2606.12373

## 2026-06-11 — 2026-06-08 to 2026-06-11
- Doc: https://fudan-nlp.feishu.cn/docx/Li5YdEumooOkIrxTQgfcBivRnKe
- Run: runs/2026-06-11-alebench-worldpilot-embodiedr1-nextforcing/
- Deep threads: ALE-Bench long-horizon algorithm engineering (2506.09050), World Pilot steering VLAs with WAM priors (2606.12403), Next Forcing multi-chunk prediction for causal world models (2606.11187), Embodied-R1.5 unified embodied foundation model (2606.11324)
- Covered papers: 2506.09050, 2606.12403, 2606.11187, 2606.11324
- Shortlisted papers: 2606.09828, 2606.12072, 2606.07100

---
## 2026-08-14 — 2026-08-12 to 2026-08-14
- Doc: https://fudan-nlp.feishu.cn/docx/P9EvdAocBodeppxMXwocrPbVnrd
- Run: runs/2026-08-14-rift-forewam-simcol/
- Deep threads: 免 rollout WAM 谱系精读 + 玩具重建(RIFT 干预协议全复现:四项破坏干预 0% 成功率、终态重放部分恢复;五变体同骨干:单趟生产者 0-7.5% vs rollout 26.2%,噪声槽 7.5%>learned token 0%;计划注入探针:动作跟随指令不跟随注入缓存,读动力学值不读计划身份)(2608.11521, 2608.11605), 模拟器坍缩最小复现(Qwen3-4B×P4G-mini REINFORCE G=4×20 步:single/cot 坍缩签名可见,口头化采样保多样性方向复现;cot 修复在玩具尺度未复现)(2608.12253)
- Covered papers: 2608.11521, 2608.11605, 2608.12253, 2608.04404, 2603.16666, 2604.25859
- Shortlisted papers: 2608.11739, 2608.11671, 2608.12063, 2608.11350, 2608.12078, 2608.12314
- 背景: 免 rollout WAM 三方案同日收敛(RIFT anticipation token / ForeWAM 噪声槽 / Faster-WAM),监督信号"分布形状轴"确立(点估计退化梯度、分布保持留信息区间)
