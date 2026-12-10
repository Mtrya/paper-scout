# 线程 innovation-pair — 新息判据的统一代数与双变量分离（跨论文推导）

**证据级**：实验（五组命题含两条例析证明、两条例析+数值、一条设计规格；全部数值为本机 CPU numpy 探针，合成流）。

## 调查对象

跨论文核验：把「新息/不确定度驱动的保留判据」写成统一代数，逐篇对照原始递推式验证或击破五个映射。对象：DeltaS（2609.27470）、RetentiveKV（2605.04075）、MEM1（2506.15841）、Miras（2504.13173）、FoldAgent（2510.11967）、InftyThink+（2602.06960）。

## 证据结构

- 阶段 A 逐篇判定：`drafts/innovation-retention-phaseA.md`（判定表 + 原始公式誊录）；论文缓存 `papers/agents/{deltas-2609.27470,retentivekv-2605.04075,mem1-2506.15841,miras-2504.13173,foldagent-2510.11967,infythinkplus-2602.06960}.md`。
- 阶段 B 命题化：`drafts/innovation-phaseB.md`（463 行，五命题 + Q_C 规格）；探针 `code/innovation-probe/`（prop1_identity / prop2_clock / prop3_kalman / prop4_quadrant / prop5_condition + common.py，图在 figs/）；阶段 A 试点 `code/retention_probe.py`。
- 精选证据晋升：`assets/t2-quadrant-teaching.png`（教学图）、`assets/quadrant.png`、`assets/conditioning.png`。

## 五命题状态

1. 衰减通道下的新息恒等式——严格证明：二次恒等式（复算残差 0）+ 稳态界 `‖ΔS‖/β‖e‖−1 ≤ √((1−α)/(1+α))`，典型偏差 ≈0.3(1−α)；chunk 级分子是相干和 `‖U_c‖`（随机相位下约为逐 token 新息之和的 1/√T；T=6、α=0.995 实测 0.40）。
2. 内嵌时钟——常数流严格（闭式与递推差 3.3e-16；400 副本 top-8：漂移 {2..9}、绝对新息 {1..8}、白化 {1..4,397..400}）；一般流置换相关 −0.94/−0.89 降格为观察；分桶为条件陈述（全局事件命中 0/3，4 桶 2/3）。
3. delta rule = 常增益卡尔曼——精确（每步重置先验后在机器精度内相同，50 步最大差 6.5e-17）；三处缺失的行为后果：R=0、无 Q（α=0.9/gap=50 时 NIS 0.991 vs 带膨胀 0.000）、增益冻结 βk（不转向高方差方向、不随置信度收缩）。
4. 象限分离——构造+数值：三类事件（冗余/真新/饱和）落在双变量对数平面（散点图横轴为方差、纵轴为新息），绝对新息与漂移把饱和排真新之上（AUC 0.025）、白化把冗余排真新之上（0.297 vs 0.010）；二元组三类总体 2D 最近质心 97.5%（构造流）。P 是键几何逆 Gram 代理，非值后验。
5. 可逆性条件数判据——严格：读回误差 ≤ ‖E‖/σ_min(K)（对手扰动达等号）；衰减使 κ ≥ h^(−span)（h=0.99、span=600 时 κ=416）。RetentiveKV 线性可逆但病态 vs FoldAgent 不可逆但可重算。

## 五组映射判定

DeltaS「drift=新息」不成立（分子≈β‖e‖、分母是状态质量）；RetentiveKV「熵门控≈过程噪声 Q」不成立（熵是 Toeplitz 衰减底数 σ(H)^(n−m)，主递推无残差；弱版本「高熵→慢衰减」单调向成立）；MEM1「折叠≡缺协方差后验滤波」部分成立（摊销估计器、目标=任务奖励、硬截断重置）；Miras「retention gate≈Q」不成立（近端正则项；更准读法：保留强度=学习率倒数）；FoldAgent/InftyThink+ 判据是 RL 学出的策略+给定结构边界。MEM1 venue 来源冲突（ICLR 2026 proceedings vs 仓库 News workshop），成文未写 venue。

## Q_C 规格（设计未执行，blocker）

压缩代价声明协议：条目化（六类原子条目）、隔离（不给原始 tag）、三种问法、Wilson 区间+回合 cluster bootstrap、传播 Σ_{t+1}≈J_C Σ J_Cᵀ+Q_C（对角测得、混合项来自混淆矩阵、三层实现 L0/L1/L2）。本机无可用 LLM，无任何数值；完整规格见 `drafts/innovation-phaseB.md` §6。

## 复现

```bash
cd code/innovation-probe
uv run --with numpy --with matplotlib --no-project python prop1_identity.py   # 其余 prop*.py 同理
```

## 边界

合成流探针；P 为键几何代理；象限与 AUC 结论是构造流的性质，非真实流测量；Q_C 无数值。
