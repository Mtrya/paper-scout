# wtm-2612.00140 — World Turing Machine: Learning Read-Write Memory for 3D Worlds

线程：`runs/2026-12-05-recurloop-wtm/wtm-2612.00140/`。调查日期 2026-12-05。
论文：arXiv 2612.00140（Mingrui Wu 等，UCAS/Westlake；项目页 https://mingrui-wu.github.io/worldtm/ ）。
本包证据来源分层见 §7；探针与图的可复跑命令见 §9，资产清单见 §10。

---

## 1. 白板底稿三要素

**前人卡在什么具体矛盾上。** 空间世界模型要从部分观测积累证据，并支持在任意（含未访问）位姿上查询。三条既有路线各卡一处：前馈式（VGGT、LVSM）每次推理重算全局、没有跨步持久的场景状态，证据用完即弃；持续状态式（CUT3R 的循环态、FSM/LaCT 的快权重）有状态，但状态的组织不为"空间可寻址"而学，且 FSM 类靠测试时梯度更新（论文报告其每决策 1985 TFLOPs、IVP 仅 16.2%）；逐场景优化（SCR/ACE 系）不在线。论文自己的问题陈述："The central challenge lies in learning to organize, access, and revise the evolving state so that it remains useful for future queries."（§1）

**本作动了哪一刀。** 不是"引入 Address-Content 记忆"（D-NTM 2017 已有该抽象），而是**预测引导的写入**：每次写入前，Reader 先在当前观测位姿上做一次读（预测 Ŷ_t⁻），其末层路由 R_t 同时决定 (a) Content 吸收预测残差 Y_t−Ŷ_t⁻ 的路径、(b) Address 吸收几何证据（位姿+伪深度）的路径——"对一个 patch 的预测有贡献的槽位，也负责吸收该 patch 的新证据"（项目页原话）。公式核心是 Route 算子（Eq.8）：`Route_t(E)=diag(r_t+ε)^{-1} R_t^T E`，其中 r_t=R_t^T·1_N 是每槽读质量。两个训练目标（邻域 nbr + 回放 rep/未访问 unv）在不直接监督记忆的情况下塑造写入。

**为什么这么做有效、代价与边界。** 有效：读贡献即写路由，使"哪个槽该更新"由机制自身回答——被读得多的槽（对当前预测承担责任的槽）获得大步长写入（α=clip(0.03·r_t,0,1)），读不到的槽几乎不写，天然保护已有内容；Address 随几何证据演化，使同一槽位能服务一组相邻位姿而非单个位姿。代价与边界：①需要可靠的位姿输入（GT 位姿；换成 VGGT 估计位姿 R@1 26.9→24.7，App Table 13）；②固定容量带来干扰-保持权衡（Fig 9：三房间长游中 256 槽版本对首房间预测掉到 0.513，1024 槽回访后 0.670）；③优势集中在稀疏观测体制（2–6 帧；8 帧时 VGGT 追平，Fig 7）；④预测的是 DINOv2 特征而非像素，检索/匹配是主战场，细粒度外观重建不是（App 7.2 的 RAE 解码图模糊）。

## 2. 关键原文句（保留原语言，带读法锚点）

1. "The central challenge lies in learning to organize, access, and revise the evolving state so that it remains useful for future queries."（§1 开篇——问题定义。）
2. "we tie memory access and revision through latent view prediction, so that the same learned access mechanism governs both querying the current world state and incorporating newly observed evidence."（§1——两大改动之二，即读写共享路由。）
3. "WTM differs in the prediction-guided writing mechanism: the memory access predicting an observation also guides how its evidence is incorporated."（§2 Related Work 末——作者自己给出的一句话 novelty 定位；与 FSM/LaCT 的区别全在这句。）
4. "Rather than simply storing observations under their viewpoints for retrieval, WTM integrates complementary evidence across viewpoints into a shared scene state that supports queries beyond visited viewpoints."（§1——记忆的目标不是"按位姿存取"，而是跨视角证据整合。）
5. "The slots that contribute to predicting a patch should also incorporate new evidence from that patch."（项目页——共享路由原则的最直白表述。）
6. "3D location shows the strongest correlation, exceeding ray, visual feature, and image-grid location. Since the Reader receives only memory and pose at inference, this correspondence suggests that WTM learns to route query patches by their inferred spatial regions, inducing a geometric organization of memory."（§4.3——涌现空间组织主张的证据句；ρ=0.307/0.264/0.194/0.168，跨视角对应 AUROC 0.947 对 DINO 0.856。）
7. "An imagined observation does not provide new scene evidence, and feeding WTM's own prediction back through the Writer would not constitute the prediction–correction update for which the memory is trained."（App 8.1——为何不用 rollout 规划；"只写真实观测"原则的清晰表述。）
8. "Retrieval instead evaluates whether the predicted representation can distinguish the correct queried view from other views in the same scene… A prediction may achieve high average feature similarity while still lacking sufficient viewpoint discrimination."（App 8.2——为何用检索而非绝对相似度做主指标。）

## 3. 机制推导：Route 算子与 delta-rule 的对应（Q1）

**推导（每步可独立核对；数值验证见 §3.2）。** 记第 t 步写前读 Ŷ_t⁻=R_t C_t（R_t∈R^{N×L} 为 Reader 末层路由，已对 head 取平均）。论文 Eq.8–11 的 Content 更新为

```
Z_C = Route_t(Y_t − Ŷ_t⁻) = diag(r_t+ε)^{-1} R_t^T (Y_t − R_t C_t),  r_t = R_t^T 1_N
ΔC  = α_t^C ⊙ f_dir(Z_C),   α_t^C = clip(0.03·r_t, 0, 1) ⊙ σ(MLP([C_t, Z_C]))
C_{t+1} = C_t + ΔC
```

逐槽展开（取 f_dir 为线性即可看清结构）：

```
C_{t+1}[l] = C_t[l] + α_l · ⟨ k_l , Y_t − R_t C_t ⟩,   k_l := R_t[:,l]/(r_l+ε) ∈ R^N
```

即：**槽 l 的写入 = 沿"该槽的归一化读出分布" k_l 写入"目标特征减当前读出"的 delta 项，步长正比于该槽的读质量**。这与 DeltaNet（GDN-2 论文 Eq.5/13）的 `S ← S + β k (v − S^T k)^T`（= 局部回归 loss 的一步梯度）逐项对应：

| delta-rule 侧 | WTM Content 侧 |
|---|---|
| k_t：读写同一个键 | k_l=R[:,l]/(r_l+ε)：读路由转置归一化（读键=写键） |
| v_t − S^T k_t：目标减当前读 | Y_t − R_t C_t：目标特征减写前预测 |
| β_t：由当前 token 派生的步长 | clip(0.03·r_t)·σ(MLP)：由该槽读质量派生的步长 |
| 每步一个 rank-1 关联 | 每次写聚合 N 个 patch 残差的槽级加权混合 |

**两处分歧（本作真正的新意所在）**：①**键的生命周期**——delta-rule 的键由当前输入派生、瞬态存在；WTM 的 Address 是持久状态，由几何证据经同一个 Route 算子更新（切空间投影+固定半径球面插值），即"键本身在被学习地写"，这是 D-NTM"地址/内容分离"的动态化。②**无 erase/衰减**——GDN-2 的全部卖点是把 erase 与 write 解耦并加通道衰减；WTM 的 Content 更新没有衰减项也没有 erase 门，干扰靠路由专化、有限容量与 replay 损失吸收。

**N=1 退化（关键代数事实，已验证）**：单 patch 时 `Route_t(E)` 第 l 行 = R[0,l]/(R[0,l]+ε)·E ≈ E，对所有槽相同——**路由只通过 α 调幅度，方向选择性完全来自 patch 维度**。推论：per-patch 查询结构（learned Q_0 网格 × 位姿条件化）是这套机制的方向选择性的承重墙；没有 per-patch 结构时（R 各行相同），Route 进一步退化为"所有槽拿同一个 patch 均值"。这解释了论文消融中"去 r_t 自适应写强度"是最大单组件损失（R@1 86.07→52.49，Table 10）——槽间分化在幅度上靠 r_t、在内容方向上靠 patch 混合，二者都必须有 per-patch 路由结构才成立。

### 3.2 代数验证（我们的推导核对，非论文命题）

`code/q1_algebra_check.py`（float64）：I1 N=1 退化最大偏差 1.11e-16（且各槽方向散布 1.11e-16）；I2 同行路由退化为 patch 均值偏差 1.14e-06；I3 一般情形=手工逐槽混合，偏差 2.22e-16；I4 delta-rule 形式改写偏差 5.55e-17。四条恒等式全部机器精度成立。

## 4. 承重前作与横向邻里

### 4.1 直接承重前作（论文表格对撞）

- **FSM-LVSM-3D**（Fast Spatial Memory with Elastic Test-Time Training，arXiv 2604.07350，ECCV 2026，MIT-IBM/UMich/UMass；开源 github.com/Mars-tin/fast-spatial-mem + HF 权重 marstin/fast-spatial-mem）。同题不同写的最尖锐对照：FSM 的 LaCET 块维护快权重 θ 与流式 EMA 锚 θ*（θ*←βθ*+(1−β)θ），快权重按 chunk 对 KV 关联损失做梯度下降（其 Eq.7：L=−[θ₂(SiLU(θ₁k)∘(θ₃k))]^T v），再用 Fisher/MAS 重要度弹性地把 θ 拉回锚（EWC 式），仅输入视角 token 参与更新。**继承**：在线场景状态、长序列、4D。**改的一刀**：把"测试时梯度快权重更新"换成"闭式路由槽写入"——无测试时梯度。论文数字：IVP 16.2% 对 WTM 56.8%，每决策 1985 对 25.9 TFLOPs；4D 动态区域 cos 0.563 对 0.826；ScanNet 检索 22.62% 对 26.91%。注意 FSM 的强项是 4D 新视角渲染质量（Stereo4D PSNR 32.16），WTM 不做像素级比较。
- **VGGT / VGGT-Ω**（CVPR 2025/2026）。前馈 3D 重建代表。**继承**：位姿观测→场景预测的设定与评测协议（VGGT 无位姿输入，评测时用 GT 输入位姿回投融合点云再渲染查询位姿）。**改的一刀**：全局注意力整段重算 → 持久槽记忆+学习读写。数字：0.528/26.91% 对 0.273/24.36%；**边界**：8 帧输入时两者持平（~33%，Fig 7）——WTM 的优势专属于稀疏体制。
- **ViewAgent / ViewSuite**（Planning with the Views，arXiv 2605.29563，NeurIPS 2026；代码/模型开源）。ViewSuite=ScanNet 点云上的 6-DoF 视图规划环境（P2V/V2P 四选一准确率；IVP 以位姿距离判成功，阈值=1×步长：0.5m/30°；测试集 530 对×3 任务=1590 实例）。ViewAgent=Qwen2.5-VL-7B 经视图图蒸馏训练的任务专用模型。**继承**：基准与"视图规划=主动证据收集"的问题。**改的一刀**：学策略 → 预测记忆+贪心候选位姿搜索（无需任务训练）：IVP 56.8% 对 47.8%，每决策 0.3s/25.9 TFLOPs 对 1.2s/68.9。同搜索协议下 VGGT-Ω 19.1%、FSM 16.2%——优势确实来自预测质量而非搜索。
- 另有 LVSM（NVS 基线，0.271/20.95）、CUT3R（循环态，0.205/10.91）、MASt3R-SfM（0.228/10.04）、Voxel Feature Memory（非参数体素基线，0.329/11.48——我们探针中 hash 臂的论文版）、Spa3R（DINOv3 匹配空间对照：13.38% 对 WTM-DINOv3 22.27%）、RAE-NWM（导航世界模型对照：场景巡游设置下 WTM 稳步升到 85%+ 而 RAE-NWM 停在 15–20%，Fig 10b）。

### 4.2 横向邻里（同问题不同路线 / 可结合的化学反应）

- **Gated DeltaNet-2**（arXiv 2605.22791，NVIDIA，NeurIPS 2026）：delta-rule 线最新坐标，本线程的数学对照面（见 §3）。**可结合点**：WTM 的 Content 更新无 erase/衰减，而 GDN-2 恰好证明解耦 erase/write 在多关联干扰下更强——把 GDN-2 式门控装进 WTM 的槽写入是自然的后续实验。**分歧**：见 §3。
- **WBench-Long**（arXiv 2612.05396，Meituan，2026-12-02）：分钟到小时交互世界模型基准（840 session/120 环境/17 个开源模型；最强模型 2 分钟内 revisit 82.52% → 10 分钟以上仅 19.39%）。**坐标意义**：它把"空间记忆随交互时长衰减"做成了标度曲线——正是 WTM Fig 9（三房间 retention）所测现象的模型侧版本；WTM 这类显式槽记忆是该基准尚未覆盖的架构族。**引用保留**：其 revisit 率条件于"门控复核"（剔除静止/坍塌 rollout），分母是幸存者——引用时必须带此说明。
- **Recurloop Transformer**（arXiv 2612.03907，本运行另一深线，全开源）：语言模型侧的"状态跨步存活"——水平环把每位置终态馈入下一 token，原则是"保住不受扰动的 token 通路"。与 WTM 的交叉线：两者都在回答"反馈/状态何时有益"，WTM 的对应原则是"只让真实观测触发写入"（App 8.1）。一个管深度/时间双环 superposition，一个管空间证据积累——报告可作跨轴注脚。
- **记忆线接口**：本线程直接接 2026-11-26 记忆「矩阵状态↔注意力接口的存活，取决于读者是否原生匹配」。WTM 是 MM2 的反面构造：Reader 与记忆联合训练、每次写入都过 Reader 路由，接口被构造性地上电；该记忆的"下一项判别性实验"（超缓存工况是否唤醒接口）在 WTM 里的对应物是容量-保持曲线（Fig 9）。也接 2026-12-04 Born 稀释律：有限状态的记忆带宽税——Fig 9 就是稀释律的空间版实例；差异在"均匀交税（Born 的 1/T）还是结构性交税（WTM 的干扰局域化于被重访区域）"。

## 5. 探针证据（Q2：涌现空间组织是路由机制的产物，还是容量分配的必然？）

**预设问题与判别方向（开工前写定）**：论文的"涌现空间组织"（Fig 5、Table 4）没有随机路由/哈希对照。若共享路由机制本身产生空间专化，则（a）WTM 臂应比 uniform/shuffle 臂有更高的槽-空间纯度与外推力；（b）打乱写路由（slot-shuffle，对应论文"独立写路由"消融 86.07→59.33）应显著变差；（c）去掉质量自适应（no-r-adaptive，对应 86.07→52.49）应变差。若各臂在玩具尺度分不开，只能报告"玩具尺度无法分离"，不得升格为"路由不产生组织"。

### 5.1 固定投影探针：机制数学不自学（阴性结果，已核验）

`code/probe2d.py`（纯 numpy，6 臂×3 种子，2D 16×16 网格+墙遮挡，N=16 patch 射线，L=256→64 槽，位姿码=固定随机 ReLU 网，per-patch 查询=位姿码+网格码）：**所有软路由臂全线趴平**（A≈0.09–0.15，外推≈0，纯度≈均匀），hash-by-pose 臂在 L=64（4 格/槽碰撞）下 A≈0.52。两轮诊断定位了两个真障碍：
- **冷启动陷阱**：近均匀路由下 r_l≈N/L，α=clip(0.03 r)≈0.002/写，内容永不积累，路由-地址-内容回路点不着火。真实 WTM 逃脱此陷阱靠的是**训练**——位姿编码器/查询/键投影全部端到端学习，路由集中度是训出来的性质，不是固定数学的涌现。
- **无内容匹配通道**：固定随机投影下，路由只按"地址码相似"匹配，不存在"这个槽的内容是否关于我问的区域"的匹配（真实模型的 Q^C·K^C 项由训练对齐）。

**这改变了一个判断**：不能把论文的"emergent spatial organization"读成"写规则的固定数学性质"；它是训练后系统的性质。要检验它，必须让模型学起来。

### 5.2 微型端到端 WTM：跨世界训练、留出世界测试（主探针）

`code/probe2d_learned.py`（torch CPU）：把探针升格为论文设定的最小忠实版——
- **任务**：6 个训练世界（各自随机傅里叶平滑场+特异成分的特征、各自墙布局）中沿轨迹行走，逐步写入观测（N=16 patch 射线），并在邻域/回放/未访问位姿上做写后预测（损失权重 1.0/0.5/0.2+0.1‖ΔC‖²，论文 Eq.15–16 同构）；记忆逐步 detach（论文 App 6.2：无 BPTT）。
- **测试**：2 个留出世界。区域 A 巡游写入→测 A（采集）与 B（从未写入区外推）；区域 B 巡游→测 A（保持/干扰）与 B。
- **臂**：wtm-routing / uniform / patch-shuffle / slot-shuffle / no-r-adaptive（均训练）+ hash-by-pose（oracle 几何逐 patch one-hot，非参数、不训练——论文 Voxel Feature Memory 的探针版）。
- 规模：L=64 槽、d_A=64、d_y=32、轨迹 400 步/episode、12K 训练步、约 37K 参数。**这是合成重实现（我们的实现，非官方）**，检验的是机制组织，不是 ScanNet 数字。

结果（2 种子均值±std；留出世界上评测；原始输出见 `code/q2_learned_*.log` 与 `code/q2_learned_results.json`，槽位组织可视化见 `assets/wtm-probe-slotmap.png`）：

| 写路由臂 | A 区域预测 | B 未写入区外推 | A 保持(B 巡游后) | B 写入后 | 槽纯度 | 空间散布 |
|---|---|---|---|---|---|---|
| **wtm-routing** | 0.351±0.016 | 0.141±0.015 | 0.139±0.028 | 0.359±0.008 | 0.006 | 8.2 |
| uniform | 0.390±0.020 | 0.133±0.011 | 0.231±0.029 | 0.357±0.029 | 0.032–0.041 | 6.9–7.1 |
| patch-shuffle | 0.352±0.014 | 0.139±0.016 | 0.139±0.027 | 0.359±0.008 | 0.003–0.006 | 4.1–8.2 |
| slot-shuffle | 0.357±0.011 | 0.134±0.021 | 0.142±0.029 | 0.359±0.009 | 0.006 | 8.2 |
| no-r-adaptive | 0.357±0.020 | 0.142±0.010 | 0.240±0.032 | 0.332±0.016 | 0.001–0.002 | 1.4–2.7 |
| hash-by-pose（不训练） | **0.575±0.001** | **0.000** | **0.568±0.007** | **0.594±0.018** | 0.323–0.336 | 3.9 |

**结果判读（这就是 Q2 的答案）**：
1. **玩具尺度无法分离各臂的任务性能**：五个训练臂在采集/外推/写入后预测上全部落在彼此 1 个 std 内（0.33–0.41 / 0.11–0.15 / 0.33–0.39）。写路由规则不是这个微型任务的性能瓶颈——这既不证实也不证伪论文在该机制于真实规模下的收益。
2. **hash 是"完美记忆+零外推"的下界样本**：oracle 几何的逐格哈希在采集/保持上碾压所有学习臂（0.575/0.568），但外推精确为 0（未写入槽内容为零）——它就是论文 Voxel Feature Memory 基线（0.329/11.48，被 WTM 0.528/26.91 压制）的探针版：真实场景的遮挡与跨视角混合使死记硬背失败，而我们的平滑合成世界对哈希太友好。
3. **近 one-hot 路由下，读写共享是近似对称性**：seed1 中 wtm/patch-shuffle/slot-shuffle 三臂的评测数字几乎重合（0.366/0.155/0.166 vs 0.366/0.155/0.166 vs 0.367/0.154/0.170）——当路由足够集中时，打乱写路由只是给槽位换名（Address 更新用同一置换路由，系统自洽重标号），共享性不承重。**共享路由只在软路由（每 patch 质量摊在多槽）时才可能承重**——那是真实模型的 regime（1024 patch×512 槽、训练出的软注意力），不是 16-patch 微型模型可达的。这为论文"独立写路由 86.07→59.33"的消融给出一个尺度解释，而非反驳。
4. **质量自适应步长在微型尺度是保持的代价而非收益**：no-r-adaptive（常数 α）与 uniform 的 A 保持（0.240/0.231）好于 wtm-routing（0.139）——mass-adaptive 写得狠，B 巡游的干扰也更深。与论文最大消融（去 r_t 自适应 86.07→52.49）符号相反：该收益属于真实规模/数据结构，微型合成世界无法复现其方向。
5. **组织几何与任务精度脱钩**：slotmap（assets/wtm-probe-slotmap.png）显示 wtm-routing 的 argmax 路由塌缩到近单槽，no-r-adaptive 反而高度局域化（散布 1.4–2.7），但精度相同——**微型模型里"空间组织"不驱动精度**。论文 Fig 5 的漂亮分区是训练后大模型的现象，toy 重实现得不到，也不该硬凑。


### 5.3 每项证据改变了什么判断

- 代数恒等式（§3.2）：把"读写共享路由"从口号钉成可核对的结构——WTM=delta-rule 的键换成读出分布、再加一个可演化几何键态；同时排除"单 patch 探针能测方向选择性"的错误设计。
- 固定探针阴性结果（§5.1）：否决"写规则固定数学即可涌现组织"的强解读，把涌现的来源指向训练出的路由集中度（冷启动陷阱）。
- 训练型探针（§5.2）：微型尺度上各写路由臂任务性能不可分；共享路由在近 one-hot 路由下是近似对称性（换名不换解），只在软路由 regime 才可能承重；质量自适应步长在微型尺度呈保持代价。**净效果：论文的消融量级与涌现叙事在玩具尺度均无法独立复现——报告中论文数字应标注"作者自报"，我们的探针只支持机制结构的同一性（delta-rule 同构），不支持消融量级的独立验证。**

## 6. 评测协议核算（Q3）

1. **两套协议，数字不可互串**：Table 1/6 的 26.91% 来自跨轨迹基准（ScanNet test，同场景双轨迹互为输入/目标，4 个空间紧凑关键帧作输入，剔除靠近输入的目标，检索容差 0.1m/10°）；Table 2/9/10/11 的 86.07% 来自轨迹内协议（全部关键帧作输入，检索无容差）。论文有标注，但引用时必须带协议名。
2. **位姿信息对等性**：位姿条件方法（WTM 等）拿输入位姿并在目标位姿上直接查询；VGGT 这类无位姿输入的方法被喂 GT 输入位姿做回投融合——各方法都以某种形式拿到 GT 位姿，对比基本对等。WTM 假设车上自估位姿可靠（App 7.4：估计位姿仅小幅掉点 26.9→24.7），这是部署侧前提而非隐藏不公。
3. **IVP 归因**：同搜索下 VGGT-Ω 19.1%、FSM 16.2%、WTM 56.8%——优势在预测质量不在搜索。搜索广度的边际收益小：H=3→4 仅 +2.1pp 而 query 数 ×5.4（420→2250/步）；B=10→15 +5.5pp。**未闭合的问题**：ViewSuite 原文指出前沿 VLM 的 IVP 成功多发生在"目标变得可观察之后"（move-until-see-then-match）；WTM 未报告其成功中"预测先于可见"的占比——它的机制宣称支持"看见之前定位"，但该归因未被直接测量。
4. **chance level 无法钉死（具体卡点）**：论文未给检索 gallery 规模。轨迹内协议 gallery=轨迹全部 held-out 视图（每关键帧 2 个 → ~2×关键帧数）；跨轨迹协议 gallery=配对轨迹全部 held-out 视图。G 未知 → chance=1/G 只能给出 ~1%–10% 的区间；且 0.1m/10° 容差会把近重复帧计为正确，进一步抬高绝对数。**结论**：R@1 的跨方法相对比较有效（同协议同 gallery），绝对水平不可当"定位正确率"读。
5. **边界清单**：①稀疏体制专属优势（8 帧持平，Fig 7）；②MASt3R-SLAM 用 150× 输入拿 35.81% R@1 反超（Table 6，仅参考）；③RGB 空间直评下 WTM 仍领先（VGGT-Ω PSNR-R@1 8.02/LPIPS-R@1 14.17 对 26.91），排除"本征空间自利"质疑；④教师编码器消融（Table 12）：DINOv2 检索最好（86.07%）尽管 cos 更低——视角可分性≠预测精度，CLIP 崩（43.73%，margin −0.008）；⑤容量：1024 槽 88.64% 对 512 槽 86.07%，长游保持随容量单调改善（Fig 9）；⑥种子稳定性 Table 7：三种子 26.91/27.73/27.54（主表用最低的 seed7，诚实）；⑦全部数字无官方代码可复核（见 §7）。

## 7. 证据来源分层

- **论文自报、无官方代码可复核**：ScanNet/ViewSuite 全部数字、消融、涌现分析。开源彻查（GitHub API，2026-12-05）：作者 mingrui-wu 全部公开仓库=OSI-Bench、UCAS 课程作业、个人主页、一个 fork——**无 WTM 代码与权重**；项目页无 code 链接。训练规格 8×A100/30K 步，本轮未复现（blocker，见 §8）。
- **我们的合成重实现（非官方）**：§3.2 代数验证、§5.1 固定投影探针、§5.2 微型端到端 WTM。所有配置/种子/原始输出在本包 `code/`（q1_algebra_check.py、probe2d.py、probe2d_learned.py、rebuild_json.py、q2_results.json、q2_learned_results.json、q2_learned_*.log）。
- **他人论文自报（我们仅转录）**：FSM/LaCT 数字（其项目页与论文）、GDN-2 公式、ViewSuite 协议与 VLM 榜、WBench-Long 摘要级数字（含 survival-gate 保留）。

## 8. 未解之问与具体卡点

1. **"看见之前定位"的归因未测**：WTM 的 IVP 成功中，多少发生在目标尚未可观察时？卡点：无官方代码/权重，ViewSuite 逐 episode 日志不可得；需作者放出评测轨迹或我们在其协议上重实现（超出本轮）。
2. **检索 gallery 规模未披露**：chance level 无法钉死（§6.4）。卡点：论文与附录均未给每场景 held-out 视图数；可从 ScanNet 轨迹长度近似估计，但属推测。
3. **涌现组织的训练动力学**：我们的微型探针显示路由集中度是训练出来的；论文未提供训练中路由熵/集中度的轨迹。卡点：无训练代码；复现需 8×A100×30K 步（本轮算力与成本外，明确 blocker）。
4. **无 erase 的长程干扰**：Content 无衰减项，理论上靠有限槽位+门控吸收干扰；Fig 9 只测了 3 房间。更长游（WBench-Long 式小时级）下该设计是否保持，无数据。卡点：同 3，且 WBench-Long 不覆盖槽记忆架构族。
5. **玩具尺度效应量偏小**：我们的固定投影探针各臂分不开（§5.1），训练型探针（§5.2）是机制隔离的下限版本；其结论只适用于"该机制在微型合成世界的表现"，不能外推为对论文 ScanNet 数字的证实或证伪。

## 9. 复跑命令

```bash
# 本包 code/ 即脚本副本；运行环境 venv 在工作区忽略区 code/wtm/venv
VENV=workspace/code/wtm/venv/bin/python
$VENV code/q1_algebra_check.py            # §3.2 四条代数恒等式（<1s）
$VENV code/probe2d.py                     # §5.1 固定投影六臂（约 5s）
# §5.2 训练型探针：按臂并行（每进程 3 torch 线程；串行约 40 分钟，并行约 12 分钟）
cd workspace/code/wtm
for arm in wtm-routing uniform slot-shuffle patch-shuffle no-r-adaptive hash-by-pose; do
  nohup ./venv/bin/python probe2d_learned.py $arm 0,1 >> q2_learned_$arm.log 2>&1 &
done
./venv/bin/python rebuild_json.py                # 汇总各臂日志为 q2_learned_results.json
$VENV ../../runs/2026-12-05-recurloop-wtm/wtm-2612.00140/code/fig_q2.py   # 结果图（写 assets/；需在 code/wtm 下取 JSON）
./venv/bin/python draw_bridge.py                 # 自绘 Route 桥图（写 assets/）
```

注意：并行进程曾互相覆盖共享的 q2_learned_results.json（最后写者胜），故以 `rebuild_json.py` 从各臂日志重建为准；日志同时保留首次 hash 臂的崩溃栈（`R.numpy()` 需 `detach()`，已修复）——记录在案，便于复核。

环境：工作区忽略区 `workspace/code/wtm/venv`（python3.13 + numpy 2.5.5 + matplotlib 3.11 + torch 2.15 CPU）。本机 16 核 CPU；GPU 驱动失配未用；Colab 未动用（探针为 CPU 量级，无需升档）。

## 10. 资产清单（本包与 assets/）

- `runs/2026-12-05-recurloop-wtm/wtm-2612.00140/README.md`：本文件。
- `runs/2026-12-05-recurloop-wtm/wtm-2612.00140/code/`：晋升的探针脚本与结果 JSON/日志。
- `runs/2026-12-05-recurloop-wtm/assets/wtm-img-07.png`：论文 Fig 2 主架构图（机制主图，首选）。
- `runs/2026-12-05-recurloop-wtm/assets/wtm-img-11.png`：论文 Fig 5 涌现空间组织三联图（证据图，次选）。
- `runs/2026-12-05-recurloop-wtm/assets/wtm-img-06.png`：论文 Fig 1 总览（备选）。
- `runs/2026-12-05-recurloop-wtm/assets/wtm-img-08.png`：论文 Fig 3 Memory Cross-Attention 块（备选）。
- `runs/2026-12-05-recurloop-wtm/assets/wtm-route-bridge.png`：自绘 Route 算子桥图（论文没有的 delta-rule 对应图）。
- `runs/2026-12-05-recurloop-wtm/assets/wtm-probe-arms.png`、`wtm-probe-slotmap.png`、`wtm-probe-profile.png`：探针结果图。
