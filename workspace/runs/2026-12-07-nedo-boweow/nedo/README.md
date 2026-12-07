# NeDO 深度线程 · 调查包（runs/2026-12-07-nedo-boweow/nedo/）

目标论文：**Neural Deformable Optimizer (NeDO)** — Jingyu Zhou*, Chenyang Zhou*, Junjie Cao†, Miles Macklin, Anka He Chen†（大连理工 + NVIDIA，2026-12-04 发布）。项目页 https://zhoujingyu.com/nedo/ ，官方代码 https://github.com/zhojyu/nedo （commit d8584335350e，2026-12-06 的简化推理版）。

本包自足地记录：问题与机制主线、关键原文、数字口径、repo/论文差异、阶段 B 全部反事实探针的结果与解读、与 MPM 的结构对比轴、复跑方式。论文 PDF 与全文缓存：`code/nedo/nedo.pdf`、`papers/robotics/neural-deformable-optimizer-nedo.md`。

## 1. 问题与机制主线（动机 → 洞见 → 方案）

**前人卡在什么矛盾上。** 学习型布料仿真器此前是"one-shot"的：网络一次前向直接预测下一帧（ContourCraft、SENC、ClothTransformer）。这个形态有三个结构性死穴：(1) 无法用更多算力换更高精度——没有可迭代的残差，算完即结束；(2) 传统求解器的数值保险（CCD、DAT 截断等）必须挂在"求解器迭代"上逐迭代过滤，而 one-shot 没有迭代可挂，穿透只能靠训练损失或事后滤波，实测每帧仍累积数百至数千个相交三角形对；(3) 长序列/剧烈动作下误差漂移、穿模、崩坏。反过来，传统数值求解器各有特征弱点：局部求解器（VBD、Jacobi 类）信息每迭代只传播一环，高分辨率下收敛慢；全局求解器（Newton、IPC）每迭代贵且极端变形下数值脆弱；primal 类怕高刚度比，dual 类怕高质量比。

**本作动的最小关键一刀。** 把神经网络从"预测帧"改成"预测**迭代求解器的一步更新**"：网络只读隐式 Euler 增量势能的梯度 + 最近若干次迭代的梯度/更新历史，输出一次顶点位置更新；更新后重新求梯度再喂给网络，如此迭代。这一改动的杠杆在于：目标函数与 Newton/VBD 完全相同（同一个增量势能），所以 residual、收敛这些数值求解器的语义**原封不动地适用**；学习迭代之间可以交错插入 DAT 几何截断（每次迭代后都截断），于是获得硬性无穿透保证且不锁死布料；训练不需要教师求解器、不需要仿真数据——增量势能本身（更新后的 G 值）就是损失。

**为什么只吃梯度就能泛化。** 梯度定义在顶点上、与网格类型/材料参数/能量公式解耦：新能量（缝合、塑性、四面体弹性）只要能算梯度就能直接换，不用改网络不用重训；三角形网格训出的网络直接跑四面体网格。论文 §5 用实验证明这个 113,574 参数的网络实际学出了 Jacobi 预条件梯度下降 + CG 动量 + 全局线搜索的三件套（见 §2 关键原句 5）。

## 2. 关键原文（报告直接摊出配批注）

1. *"The cause is the one-shot formulation. It has no way to spend more compute for more accuracy. Numerical safeguards that keep classical solvers stable, which usually interleave with solver iterations, have nowhere to attach."*（§1——问题陈述最锋利的一句）
2. *"NeDO behaves like a real iterative solver rather than a surrogate. It minimizes the same objective as traditional primal solvers for implicit Euler … so the usual notions of residual and convergence apply to it unchanged."*（§1——身份宣言：是求解器不是代理模型）
3. *"The only physical properties NeDO reads from the scene are gradients of the incremental potential … No other physical properties such as mass, material, positions, deformation or Hessians are passed to the neural network."* + *"gradients live on vertices, so the same network runs on any mesh, of triangles or tetrahedra."*（§1——接口定义与泛化来源）
4. *"prior learned optimizers [Metamizer, FNOPT] target smooth energies on regular grids, where contact is at most a soft repulsion term, whereas cloth contact brings a non-smooth energy, an active set that changes every iteration, and a hard penetration-free requirement."*（§1——与既有学习型优化器的分界线）
5. §5 机制三件套：*"a per-vertex step length that scales inversely with the curvature of the vertex, which acts as the preconditioner; momentum with the convergence rate of conjugate gradient (CG); and a global scale that places each step at the energy minimum along the update, which acts as the line search."* 实测锚点：条件数 709 的 1024 顶点布片上 30 迭代剩 9.7e-6（PCG 8.0e-6、CG 7.1e-5、GD 0.14）；单步移除剩余能量 0.34（PCG 0.32、GD+精确线搜索 0.20）；与 PCG 步夹角 ≈41°；Jacobi 方向+上次更新解释 72% 的更新量。
6. 消融锚点（Table 2）：去掉当前梯度直接发散；khis=0 发散（历史是必需品）；去掉全局 scale 梯度范数 0.658→1.914、每迭代重预测 scale 2.782、per-node scale 发散；context window n=0 只差 22%（图卷积贡献小，信息主要来自梯度与历史）。

**核心图**（assets/ 内有从 PDF 裁出的原图）：
- `nedo_fig4_framework.png`（论文 Fig. 4）：数据流总览。看图要点：(a) scale 是全网格共享的 3 维"全局线搜索"，不是逐顶点的；(b) 历史更新按上一轮 scale 归一——网络读的是相对量，这是跨场景/跨刚度泛化的关键；(c) 图卷积只有一轮邻居均值。
- `nedo_fig24_convergence.png`（论文 Fig. 24）：等 wall-clock 收敛曲线——NeDO（红）比 VBD 低约 2 个数量级、比 Newton-CG 低约 4 个数量级；纵轴即相对残差。
- `nedo_fig29_mechanism.png`（论文 Fig. 29）：五联机制证据（收敛/预条件指数 q≈1/动量/线搜索比）。

## 3. 数字口径审计（审校锚点）

| 论文主张 | 精确口径 |
|---|---|
| residual 比 VBD 低 2 个数量级、比 Newton-CG 低 4 个数量级 | Fig. 24，**等 wall-clock 时间**，单/多层服装场景，所有方法带 DAT；逐迭代 NeDO≈Newton-CG；单迭代 0.37ms vs VBD 2.43ms（6.6×，同场景实测）；Newton/L-BFGS/Block-Jacobi 需线搜索否则不收敛，NeDO/VBD 不需要 |
| 45K 三角形超实时 | Two layers：23.1K 顶点/45.4K 三角形，h=1/300s，单张 RTX 4090；K=5 时 64.98 eff-FPS（平均 3.08ms/步）、K=20 时 28.40；eff-FPS 按 60FPS 渲染目标折算（1 帧=5 步） |
| 110K 参数、<2h 训练 | 113,574 参数；RTX 4090 上 **98 分钟**；500K 步、batch 8、pool 12 实例、Muon、lr 1e-4→1e-7 余弦；论文全部实验共用这一次训练 |
| Breakdancing 边界 | K=5 锁死发散；K=20 完成且零相交 21.55 FPS（GIPC 0.134，差 2 个数量级） |
| 鲁棒性 | 分辨率 225→501K 顶点（10 迭代）：梁长误差 VBD 160% vs NeDO 12%；刚度比 100:1、15 迭代：1.0mm vs VBD 110.2mm；质量比 100:1：0.5mm vs XPBD 57mm；全压平四面体网格恢复（Newton 直接失败） |
| 计时构成 | 碰撞检测 53.5% + DAT 11.4% 在几何侧；网络前向仅 15.8%（Two layers，10 迭代）——学习部分不是瓶颈，几何查询才是 |

## 4. repo（发布版）与论文的配置差异

| 项 | 论文 | 发布版 repo（d8584335350e） | 对结果口径的影响 |
|---|---|---|---|
| 历史长度 khis | 3（消融最优） | 1（网络输入 9 通道 = 当前梯度+上轮梯度+上轮更新） | 消融显示 khis=1→3 的 ratio 差异很小（0.046→0.044），预期影响轻微，但严格说发布版≠论文配置 |
| VBD 自适应初始化 | 每步从 VBD 自适应初始化出发 | `predictor_gravity` 开关存在但默认关闭；重力改由能量项进入（与 Y=X+hV+h²g 代数等价） | 初始化行为与论文描述不完全一致 |
| scale 递归 | s←s·exp(l)，l 无界 | l 被限幅到 [−1,1]（controller=2tanh(·/2)−1），log_scale 下限 −20 | 限制更保守；探针 Q1b 直接测其影响 |
| DAT 后尺度修正 | Algorithm 1 有 Π_s 修正 | 未实现——历史存实际截断位移、但保留预测 scale | Q2 探针专门检验这一差异是否承重 |
| 训练代码 | 500K 步自监督 | 未发布（README：full implementation later） | 复训/微调不可行，阶段 B 只做推理级实验 |

## 5. 阶段 B 探针：设置与结果（Colab T4，官方权重，全部可复跑）

**公共设置**：场景 `cloth_sphere`（5 层 51×51 布片落在旋转球+地面上，程序化生成；13,005 顶点/25,000 三角形；dt=1/300s；rollout 160 步，覆盖下落-冲击-压缩接触密集段）；权重 `checkpoints/2026-12-05.pt`；K 默认 15；固定种子；逐臂指标落盘 `code/<arm>.json`。诊断纪律：注入臂的 fed-RMS 与 true-RMS 相对差 ≤2.1e-7（注入量与声称一致）；零梯度臂 diag=1 属预期（注入即清零）。

**校准（calib.json）**：插桩手动循环 vs 库 `Solver.step` 非图路径，20 步后最大顶点位置差 2.6e-4；库自身 CUDA-graph 路径 vs 非图路径差 4.8e-4——同量级。判定：差异来自碰撞检测/嵌入查表原子操作的非确定性在接触混沌动力学中的放大，**无系统性插桩偏差**；下文所有对比按数量级解读。

### Q1a 梯度注入——"梯度就够了"的边界
| 臂 | 结局 | 末态 |
|---|---|---|
| native | 160 步全程收敛 | late-ratio 0.167，final 3.8e-3，能量 12.25→3.80 |
| 零梯度 | **第 8 步发散** | 能量 2356，edge 13.9 |
| 常数梯度（同 RMS） | **第 27 步发散** | 能量 6402，edge 77.9 |
| 顶点混洗梯度 | **第 54 步发散** | 能量 3.2e7，edge 300.6 |

→ 网络真正读取的是梯度场的**空间结构**：幅值相同但无结构（常数）或结构错位（混洗）都致命。论文的"gradients are all you need"成立的前提是"真的是那个梯度"。图：`assets/nedo_q1ab_counterfactual.png`。

### Q1b 全局 scale 头——量级是命门，自适应是增益
| 臂 | late-ratio | 末态能量 | edge_max |
|---|---|---|---|
| native（学习 scale） | 0.167 | 3.80 | 1.255 |
| 冻结在初始 1e-4 | 0.069 | 3.85 | 1.133 |
| 冻结在 1.0 | 0.92（不收敛） | 488.6 | 23.9 |

native 的 s 分布：中位 2.7e-4、p25-p75=7.8e-5~1.4e-3（自适应范围 ~28×）。→ 步长量级必须与场景位移尺度匹配（本场景 ~1e-4 m/步量级），冻结在正确量级即可工作（甚至略优）；放大 4 个数量级即灾难。论文"global scale matters"的消融在推理侧成立，但承重的是**量级**而非逐步自适应（在本场景/发布版限幅配置下）。图：`assets/nedo_q1ab_counterfactual.png`。

### Q1c 迭代预算 × DAT（图：`assets/nedo_q1c_residual_curves.png`）
| 臂 | late-ratio | 末态能量 | edge_max |
|---|---|---|---|
| K=5 | 0.613 | 218.8 | 12.6（明显过拉伸，未发散） |
| K=10 | 0.128 | 3.72 | 1.24 |
| K=15（native） | 0.167 | 3.80 | 1.255 |
| K=20 | 0.034 | 3.77 | 1.289 |
| K=30 | 0.012 | 3.81 | 1.224 |
| K=15，DAT off | 0.076 | 6.53 | 1.489 |
| K=30，DAT off | 0.078 | 6.64 | 1.488 |

→ 迭代预算-质量权衡（论文 Fig. 25 形态）复现：K=5 欠收敛、K≥20 残差降一个数量级以上。K=15 与 K=10 的次序颠倒属接触混沌噪声（原子非确定性跨轨迹放大），按趋势解读。DAT-off 在本场景**数值上稳定**，但能量 +71%、边缘拉伸 +19%。

### Q2 DAT 交替为什么不锁死（图：`assets/nedo_q2_dat_mechanism.png`；交叉验证 `code/xcheck_dat.json`）
- DAT 在本场景**真实干活**：470/2400 次迭代发生裁剪，共 70,543 次顶点移动被截断；裁剪集中在 step 50–95 的冲击压缩段（峰值 4,700 次/步），裁剪时平均截掉 37% 的预测位移（中位 0.371，最大 0.686）。
- **截断不锁死的直接证据**：156/160 个时间步中，grad_norm 从迭代 0 到迭代 K 仍然下降。
- **机制定位**：hist_predicted 臂（历史存预测更新而非实际截断位移——即论文 Algorithm 1 的 Π_s 想修正的差异）**不发散**且 late-ratio 0.121 vs native 0.167、final 7.9e-3 vs 3.8e-3。→ 让学习求解器与几何截断共生的承重机制是**每次迭代重读截断态的新鲜梯度**；历史记账是二阶因素（至少在 khis=1 + scale 限幅的发布版配置下）。repo 未实现 Π_s 在本场景无可见后果。
- 相交交叉验证：DAT on/off 在 step 40/80/120/160 的相交代理（ε=1e-5 m 的 VT/EE 候选对）均为 **0**——本场景未进入 DAT 硬保证承重的剧烈自接触区间；DAT 的收益在此体现为精度/健康度（能量 -71%、拉伸 -19%），而非"有无穿透"。论文中 DAT 承重的区间是 breakdancing 类剧烈自接触（Fig. 20/21），需服装动作数据，程序化场景不可达（卡点已记入开放问题）。

### Q4 two-layers 官方场景对照论文 Table 1（`code/q4_two_layers_*.json`）
- 场景规模复现：**23,059 顶点 / 45,411 三角形**（论文 23.1K/45.4K ✓）。
- **零相交复现**：K=5 与 K=20 全程 0 相交对（ε=1e-5 代理；论文 Iself=Ilayer=Ibody=0 ✓）。
- 布体穿透：K=5 末态 0.72mm、K=20 末态 0.0mm——与论文"K=5 贴合/摩擦不足、K=20 干净"的定性结论一致。
- 速度：T4 上 K=5 **2.9–3.1 eff-FPS**、K=20 **3.45 eff-FPS**（CUDA graph 开/关无显著差异）；论文 4090 为 64.98/28.40。差距 ~20×，主因是 T4 vs 4090 算力（~5×）及发布版简化配置；定性结论（零相交、不发散、服装贴身）全部复现。**报告引用速度数字时必须标注硬件与配置**。

## 5b. 探针产物清单（code/）

- `nedo_probe.py`：主探针（场景构建/13 臂定义/注入与冻结实现/逐步逐迭代记录）；`calib.json` + 13 个 `<arm>.json` 为其输出。
- `nedo_xcheck.py` → `xcheck_dat.json`：DAT on/off 相交代理计数。
- `nedo_q4.py` → `q4_two_layers_k5.json`、`q4_two_layers_k20.json`；`nedo_q4graph.py` → `q4_two_layers_k5_graph.json`：官方 two-layers 场景对照。
- `nedo_plots.py` → assets/nedo_q1c_residual_curves.png、nedo_q1ab_counterfactual.png、nedo_q2_dat_mechanism.png；`nedo_mpm_diagram.py` → assets/nedo_mpm_comparison.png。
- `setup_nedo_colab.py`、`bootstrap_upload.py`、`run_all.py`、`runner_*.py`：Colab 执行链（bootstrap 内嵌脚本 base64 后写至 /content，runner 分阶段子进程执行，支持断连后按已落盘 JSON 续跑）。

## 6. 与 MPM 的结构对比轴（用户点名）

**前置事实：论文全文未提及 MPM/material point**（已全文检索确认）。MPM 是粒子–网格混合的另一条离散化路线，其增量势能形式与 NeDO 所在的 mesh-FEM 传统同构（隐式视角下都在最小化隐式 Euler 的增量势能），但自由度、接触与拓扑处理完全不同。

| 维度 | mesh-FEM（NeDO/VBD） | MLS-MPM（Hu et al. SIGGRAPH 2018） |
|---|---|---|
| 自由度/增量势能 | 顶点位置 X；G(X)=½‖X−Y‖²_M+E(X) | 网格节点速度（隐式）；粒子 F_p 经 APIC/MLS 传输依赖节点速度 |
| 梯度定义在 | 顶点（Hessian 单环稀疏） | 网格节点/粒子；stencil=3×3×3 B 样条支撑 |
| 接触 | VT/EE 几何对+三次能量+DAT 截断 → **硬**无穿透，薄壳成立 | 体积材料靠网格单值速度场天然互斥（体积意义上的软保证）；**薄壳是结构弱点**：布厚<网格距时自接触不可分辨 |
| 拓扑变化 | 需重网格/手工切边 | 天然支持（无连接性，原生切割） |
| 大变形/翻转 | 压平恢复实验 | F_p 演化天然适合，翻转需小心 |
| 学习接口挂接 | 已成立 | 可挂（节点/粒子为图节点），但图动态变化、全局池化对象不稳定；**DAT 无 MPM 对应物**——截断需要三角面片对，硬无穿透保证不可移植 |
| 判定 | 布料自接触+硬不可穿透：**mesh-FEM+DAT 结构性占优**（正是论文站位） | 拓扑变化/颗粒/多材料体积耦合占优；互补而非替代 |

图：`assets/nedo_mpm_comparison.png`（自绘教学示意图，标出接口可移植性与 DAT 不可移植性）。

## 7. 复跑方式

硬件：本机无 CUDA；全部 GPU 实验在 **Colab T4**（Tesla T4, 15 GiB, torch 2.14.1+cu130, warp-lang 1.18.0）完成。官方权重 `checkpoints/2026-12-05.pt`（113,574 参数，与论文一致）随 repo 克隆获得。

```bash
# 1) 环境准备（Colab VM 上；torch/numpy/scipy/matplotlib 用 Colab 预装）
colab exec -s <session> -f setup_nedo_colab.py     # pip 装 warp-lang==1.18.0 trimesh pyyaml；git clone 官方 repo
# 2) 上传探针脚本（bootstrap 内嵌 base64 写到 /content）
colab exec -s <session> -f bootstrap_upload.py
# 3) 校准 + 13 个反事实臂（逐臂增量落盘 /content/out/<arm>.json，断连后重跑即续）
colab exec -s <session> --timeout 0 -f runner_calib.py
colab exec -s <session> --timeout 0 -f runner_arms.py
# 4) 图 + MPM 示意图 + DAT 相交交叉验证
colab exec -s <session> --timeout 0 -f runner_xfigs.py
# 5) Q4：two-layers 官方场景（自动下载 308MB examples 包，zip 套 zip 需双层解压）
colab exec -s <session> --timeout 0 -f runner_q4.py
# 6) 取回
colab download -s <session> /content/out/<file>.json <local>
colab download -s <session> /content/figs/<file>.png <local>
colab stop -s <session>
```

注意：`colab exec -f` 把文件内容作为 kernel cell 执行、不落盘，故脚本先经 bootstrap 写到 /content 再以子进程运行；warp 内核编译缓存在 VM 磁盘（/root/.cache/warp），跨进程复用。

探针场景：`cloth_sphere`（5 层 51×51 布片落在旋转球上，程序化生成、零外部数据；13,005 顶点/25,000 三角形；dt=1/300s，探针 rollout 160 步，覆盖下落-冲击-压缩接触密集段）。所有臂固定种子、共享同一场景与官方权重；每臂记录逐步/逐迭代指标并写入 JSON。

## 8. 开放问题（含具体卡点）

- **论文级 khis=3 + VBD 自适应初始化的完整版行为**：训练代码未发布（README 明确"future update"），无法复训检验；发布版推理只能测 khis=1 配置。若完整版发布，值得重跑 Q1 系列确认结论外推。
- **DAT 硬保证承重区间的实证**：本线程的 sphere 场景未进入"没有 DAT 就漏穿透"的区间（DAT-off 仍零相交，只是能量/拉伸变差）。要实证该分界需要剧烈自接触的服装动作场景（论文用 breakdancing），依赖 examples 数据包中的动作序列与更长 rollout——数据包已在本线程验证可下载解压，探针脚本可直接复用，留给报告阶段或下轮巡航按需加跑。
- **scale 头在不同位移尺度场景的必要性**：本场景冻结 s=1e-4 即近最优（其中位恰好落在学习 scale 的分布内）；大位移场景（撕裂、抛掷）中冻结小步长是否仍够用，需要对应场景的 rollout 才能判定，本轮未覆盖。
- **Π_s 尺度修正**：已在本场景检验——hist_predicted 臂不发散且与 native 同量级，该修正在发布版配置（khis=1、scale 限幅）下不承重；论文完整配置（khis=3、无界 scale）下是否承重，受限于完整实现未发布，无法检验。
