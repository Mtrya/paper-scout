# how-to-peel-2603.03280 — 调查线程包

论文：**How to Peel with a Knife: Aligning Fine-Grained Manipulation with Human Preference**（arXiv:2603.03280v2，CoRL 2026，UC Berkeley；Toru Lin\*/Shuying Deng\*/Zhao-Heng Yin/Pieter Abbeel/Jitendra Malik）。线程目录：`runs/2026-12-06-peel-probformer/how-to-peel-2603.03280/`。官方代码与数据集已发布：github.com/toruowo/how-to-peel @ **c831b22**（本线程克隆于 `code/peel/how-to-peel/`）。

**一句话结论**：这篇论文的真正贡献不是"会削皮"，而是把**连续、主观的任务质量**变成可学习的奖励信号——用冻结基座 DP 编码器的 latent 读出人类品味，再用范数受限的加性残差把策略推向高分演示区。我们（1）从 Kendall 剥离力学补全了论文完全缺失的物理层：浅角失稳的机制是**皮膜撕裂**（不是论文说的"力调制"玄学），给出 θ_tear≈22° 的撕裂墙与 N_cut≈40N 的切穿天花板，相图三区与论文失败分型（score 1 too low / score 2 too high / 厚度分档）一一对应；（2）源码级审计确认论文奖励表逐值正确、但 β/λ/‖δ‖/λ_reg 等关键超参未入论文、且存在训练-部署不一致（lam 0.7 vs 0.5、部署残差签名不符、部署包未发布）；（3）用合成演示证明 reward-weighted BC 是"演示分布内重加权"——β=2（论文配置）下只有 **25%** 的帧有效驱动微调（ESS），且因 MAX_WEIGHT=20 的截断，β≥4 后修正饱和。数据集力流审计因 Dropbox JS 门禁无法程序化取回，按规矩记 blocker（见 §8）。

证据分层：标注【独立核验】= 我们从源码/推导/计算直接得到；标注【论文自报】= 仅论文表格数字；标注【推算】= 由论文数字+代码格式推算、假设已写明。

## 1. 白板底稿三要素

**前人卡在什么具体矛盾上**：食物准备、手术、手工艺这类任务有两重耦合瓶颈（论文 §1 原文）：(1) **量**——接触娇嫩、失败即毁坏物体，高质量演示难以规模化采集；(2) **质**——成功判据连续、主观、难以数学化（"土豆削得好不好"），导致定量评测与奖励设计都做不了。模型法（经典切削控制线）对建模误差/标定漂移/物体变化脆弱；学习法又吃数据。已有机身偏好学习工作集中在仿真或强约束真机设定、二元成功判据（论文对 FDPP/PEBBLE 等的定位）。

**本作动了哪两刀**：以持刀削皮为代表性任务，两阶段分解——
1. **先学物理**：SpaceMouse 遥操作（无触觉反馈）采集 50/150/200 条（黄瓜/苹果/土豆）力觉+双腕相机+本体演示，训一个极简 Diffusion Policy（ResNet-18→64 维视觉 + MLP 力编码，2 层 64 维 MLP 去噪器，10Hz 6 维 EEF 增量动作；动作按 ±0.005 归一 ≈ 每步 5mm/0.005rad）。底层 500Hz 阻抗控制器镇定快接触自由度。
2. **再学品味**：人类按两档分辨率打标——段级（代码 segment_len=15 帧≈1.5s）6 档厚度类别 + 轨迹级 0–9 Likert 整体分（单人专家标注）；奖励 = 查表映射的加权混合（`reward_utils.py · get_combined_reward`：local_r < τ=0.1 的坏厚度档一票否决——只取 local_r，global 分不掺入；否则 0.8·local + 0.2·global）。奖励模型 r_ψ(z_t,a_t) 是**建在冻结基座 DP 编码器 latent（192 维）上的 3 层 MLP**——品评用的表征就是学剥皮用的表征；再训 2 层残差头 π_res(z_t, a_base, h_t)（h_t 为奖励模型隐特征投影到 16 维），以 reward-weighted BC 训练，部署时 a = a_base + λ·δ，δ 做 L2 范数硬截断。

**为什么有效、代价与边界**：有效——冻结基座保住接触行为，残差只做"向高分演示区移动"的小修正（我们的合成分析：修正量被 ‖δ‖≤1.0/1.5 与 λ_blend=0.7 限制在归一化动作空间的 ~15-30%），苹果成功率 60%→100%、土豆 80%→100%（论文自报，n=5）。代价——品味信号完全来自**单位标注者**的肉眼分类（无任何仪器化厚度/力测量），标注量约万段级（§8 推算）；边界——零样本迁移是**选过的近邻品类**（苹果→梨 90%、土豆→白萝卜 80%、黄瓜→西葫芦 50%，论文自报），跨形态迁移失败（黄瓜→苹果等），且瓜果被夹在台钳里、无需抓取稳定。

## 2. 关键原文句（保留原语言，供报告直接引用）

1. "The fundamental bottlenecks lie in two coupled aspects: (1) quantity – collecting high-quality demonstrations at scale is difficult when contact is delicate and failures can damage the object; (2) quality – task success is often continuous, subjective, and difficult to specify mathematically."（§1）
2. "Unlike using a peeler – where the blade depth and contact angle are mechanically regulated – peeling with a knife requires precise force control under unstable blade-surface contact, accurate real-time tracking of complex geometries, and generalization across variances of natural produce."（§1）
3. "This task is challenging due to the subtle and highly variable boundary between skin and edible flesh, which demands precise force modulation and stable tool-object contact throughout the motion."（§4 Task definition）
4. "This objective assumes that high-quality demonstrations contain useful local corrections around the base policy's behavior; the residual parameterization limits the finetuned policy to additive action adjustments rather than re-learning the full action distribution from scratch."（§3.3——方法学的核心自白，我们的 Q3 分析检验的正是这个假设）
5. "This shows transfer to selected held-out produce rather than general cross-category transfer."（§4.1——论文自己划的边界）
6. "grayscale image input forces the policy to focus on geometric features rather than produce texture, greatly aiding generalization."（附录 G；RGB 消融直接崩到 0%[0,43]）
7. "We report success rates with 95% Wilson score confidence intervals [43] in brackets; differences with overlapping intervals should be interpreted with caution."（§4）

## 3. 核心图与素材（assets/）

| 文件 | 内容 | 报告用法 |
|---|---|---|
| `peel_fig2_framework.png`（论文图 2） | 两阶段框架 | 首选机制图。看图要点：**两把锁**——(B) 奖励模型与 (C) 残差策略共用**冻结**的 DP 编码器；(C) 中 π_base 也冻结；r_t 走虚线（只做 BC 权重）、h_t 走实线（条件输入）；a_final = a_base + a_res |
| `peel_fig4_likert.png`（论文图 4） | 0–9 Likert 图鉴（前视图） | "隐式成功判据被操作化"的直接证据：0=discard、1=too low（切进果肉）、2=too high（没切到皮）、3=too short……9=long, thin；成功线 = score>3 |
| `peel_fig5_thickness.png`（论文图 5） | 6 档厚度类别（腕部视角） | 定量成分的真面目：是人类看腕部相机图像打的类别标签，不是传感器测量 |
| `peel_phase_map.png`（自绘·招牌图 1） | 剥皮操作相图 | 三区：θ<θ_tear 皮的撕裂墙 / 受控剥离窗口（内嵌厚度分档）/ N>N_cut 切穿失控；把论文失败分型映射到物理平面 |
| `peel_mechanism_curves.png`（自绘） | 张力墙 T(θ) 与厚度余量 δ_cut(θ) | 浅角失稳机制：T 饱和于 √(2ΓEh)=15N，越过皮撕裂载荷 7.5N 即撕皮 |
| `peel_model_checks.png`（自绘） | 标定臂核验 | 玩具模型的解析极限与数值解吻合证据（见 §6） |
| `rwbc_2d_reweight.png`（自绘·招牌图 2） | reward-weighted BC 重加权 | 所有加权解都在演示支撑内、指向好样本方向；β 增大箭头变长但迅速饱和 |
| `rwbc_1d_mechanism.png`（自绘） | 1D 机制三联图 | 语料+奖励+BC 解；β 扫掠与 ‖δ‖ 截断饱和；ESS(β)——β=2 时仅 25% 帧有效驱动 |

## 4. 数字口径审计（防报告夸大）

| 项 | 口径 | 判定 |
|---|---|---|
| "100% same-produce success" | n=10 试验/品类，Wilson 95%CI [72,100] |【论文自报】成立但下界仅 72%；注意附录 Table 11 里 **potato 基座 200 条只有 80%**，100% 是微调后策略 |
| "improving by up to 40%" | apple 成功率 60%→100%（+40 **个百分点**），potato 80%→100%（+20）；分数 3.8→7.1 / 5.9→7.3 |【独立核验-表格复算】"up to"=取最大值；是百分点不是相对百分比；只在 apple/potato 做（黄瓜基座已 100%/8.5 封顶，无微调评测） |
| 零样本迁移 | 论文 v2：zucchini 50%[24,76] / pear 90%[60,98] / daikon 80%[49,94]，均值 73.3%，正文自述 "over 70% average" |【论文自报】近邻品类选择性迁移；**BAIR 博客与项目页至今仍写 "maintaining over 90% success rates"——73%≠90%+，超卖**。值得点名的背景：论文 v1 摘要（2026-03）自己也写 "over 90%"，v2（2026-11）已改为分类数字，博客晚于 v2 一个月仍沿用旧口径 |
| Likert 制式 | **0–9 共 10 档**（非 5/7 分制），每档带专名；成功 = score>3；**单人**专家标注 |【独立核验-代码】reward_utils.py 全局表 {0:0,…,6:0.6,7:0.8,8:0.9,9:1.0} 与论文 Table 8 逐值一致 |
| 段级标注 | 论文说 "2Hz 分段"；代码 segment_len=15 帧@10Hz=**1.5s/段（≈0.67Hz）**、overlap=3 |【独立核验-代码】论文-代码存在 3 倍口径差（2Hz vs 0.67Hz），报告按代码口径 |
| 微调超参 | 论文未报 |【独立核验-代码】β=2.0(apple)/2.5(potato)、blend λ=0.7、‖δ‖≤1.0/1.5、Eq.(1) 正则 delta_reg=1e-3、reward_feat_dim=16、z 维 192、MAX_WEIGHT=20 |
| 奖励表 | 论文 Table 7/8 |【独立核验-代码】逐值一致（apple local {0.3,1.0,0.8,0.3,0,0}，potato {0.5,1.0,0.5,0.1,0,0}） |
| 试验次数 | 10（总评/迁移/采样效率）、5（微调对比与相机/模态消融） |【论文自报】除两端点外差异大多 CI 重叠 |
| 力/物理数据 | **全文无**力曲线、厚度毫米值、角度数据 |【独立核验】"力敏感"任务零力数据呈现；"定量"成分实为人类类别标签——这是本审计最大的发现 |

## 5. 代码审计（commit c831b22，克隆于 code/peel/how-to-peel/）

**发布范围**：数据采集栈（SpaceMouse/键盘/启发式规划器遥操作、加权最小二乘 IK=附录 D、500Hz 阻抗控制、ATI NetFT、SAM2 实时分割）+ 残差微调训练全流程（reward_model.py / res_policy.py / dataset / configs）+ **三个品类演示数据集**（Dropbox；apple 3 分卷、cucumber 2 分卷已放出，potato 6 分卷标 COMING SOON）。

**逐条核验结论**：
1. 【独立核验】奖励映射与论文逐值一致（含 τ=0.1、L=15、O=3、α=0.85/0.75）。
2. 【独立核验】论文 Eq.(1) 的实现 = `res_policy.py` L237-240：`delta=clip_by_norm(head([z,a_base,proj(h)]), delta_norm_max); loss=(w*(delta-(a_gt-a_dp))²).mean() + delta_reg*delta².mean()`——**论文没提 δ 的范数硬截断**，正则系数 delta_reg=1e-3 也未入论文。
3. 【独立核验】权重实现 = 人类标注奖励 z 分数化（截断 ±5σ）→ exp(βr) → 截断 ≤20 倍均值 → 归一化。论文 w_t=exp(βr_t)/E[exp(βr_t)] 的表述省略了 z 分数化与截断，且"higher **predicted** preference"措辞不准——**权重直接用人类奖励，不是奖励模型预测**；奖励模型只提供条件特征 h_t。
4. 【独立核验】训练-部署不一致：部署 `policies.py` 硬编码 `self.lam=0.5`（训练配置 0.7）；部署残差模型调用 `forward(z_cond)` 只吃 z，与训练代码 214 维输入的 ResidualHead 签名不符。
5. 【发布缺口】部署侧残差来自未随仓库发布的内部包 `residual_policy_with_iql`（policies.py 顶层无条件 import，缺包则 main.py 无法启动）；基座 DP 的构建 API 注明 "not included in this code base and must be custom defined"；无任何训练 checkpoint 发布。→ **数据采集、奖励模型训练、残差训练可复现；基座权重与真机部署不可完整复现**。
6. 【独立核验】小不一致：apple 残差阶段 config `reward_alpha: 0.75`，与论文/奖励模型阶段的 0.85 不一致（可能为提交遗漏）；奖励模型 config `valid_ratio: 0.0`（论文称 20% 留出验证）。
7. 【独立核验】数据格式：`root/<全局Likert分>/<轨迹时间戳>/`，全局分即目录名；每帧 `data_*.pkl`（力 6 维、双腕 mask、动作）+ `wrist{,2}_{rgb,depth}` + `label_*.csv` 段标签；力按 ±10N/±1Nm 归一。

## 6. Q1：剥离力学推导与稳定性相图（本线程主力）

论文 49 条参考文献中**没有任何剥离/断裂力学条目**（已逐条核对；最接近的是模型切削线 [20-26]）。"力调制与角度维持"在论文里是学习行为描述，没有物理解释。我们补上这一层，推导每步可独立核对（完整步骤与代码见 `code/peel_model.py`，配置与结果见 `code/peel_model_summary.json`；所有材料参数为**示例量级**，主张的是相图结构而非绝对数值）：

1. **Kendall 剥离能量平衡**（Kendall 1975，弹性薄膜从基体剥离，单位宽度）：Γ_i = p·(1−cosθ) + p²/(2E_s h_s)，p=F/b 为皮瓣张力。两项均为正——弹性项**减小**所需剥离力。
2. **解出张力-角度关系**：p(θ) = E h·[√(x²+2Γ/(Eh)) − x]，x=1−cosθ。极限：p(90°)→Γ_i（经典结果）；p(0°)→√(2Γ_i E h)≈**1000 N/m**（有限墙）——浅角时几何做功项消失，撕裂能全靠弹性松弛供能，皮必须被拉到 p/(Eh)=10% 应变。
3. **弯曲边界层修正**：过渡区能量 U_bend=θ²√(Bp)/4（线性化梁-柱精确解，系数 1/4 由数值求积验证，rel err 8e-5）。对 h_s=0.5mm 果皮 **U_bend/几何项 < 0.11%**（armC）——薄皮场景 Kendall 近似极好；此修正只对厚/硬膜（如包装膜）才重要。
4. **浅角失稳的真实机制是皮撕裂**：所需张力 b·p(θ) 饱和于 b·√(2ΓEh)=15N；皮的抗撕载荷 T_tear=σ_tear·b·h_s（示例 σ_tear=1MPa → 7.5N）。p(θ)=σ_tear·h_s 解出 **θ_tear=arccos(1−x_tear)，x_tear=(x_c²−q²)/(2q)**，q=σ_tear h_s/(Eh)，x_c²=2Γ/Eh → **θ_tear≈22.3°**。θ<θ_tear 时皮先撕——对应"削不动/皮成条撕裂"，论文失败分型里的低分区。
5. **切穿天花板**：刃口下裂纹楔劈的能量释放率 G=2N²/(πE_f b_eff²)（χ=2/π），令 G=R_f 得 **N_cut=b_eff√(R_f E_f/χ)≈39.6N**（b_eff=2mm 为刃口有效断裂宽度；N_cut ∝ b_eff——刀越钝 b_eff 越大、越难压裂果肉，N_cut 越高；利刃轻压即穿，N_cut 更低、安全余量更小）。
6. **厚度控制**：超出剥离底座的法向力把刃口压深，δ(N,θ)=√(2tanα_w·(N−N_peel)/(k·b))——论文 6 档厚度类别即 δ 的有序分带。
7. **操作相图**（peel_phase_map.png）：θ<θ_tear 撕皮区（→乱皮低分）/ 受控剥离窗口（N∈[N_peel(θ), N_cut]，内嵌 nominal→excessive 厚度带）/ N>N_cut 切穿失控区（→score 1 "too low"）。N_peel(θ)=b·p·(sinθ+μcosθ) 随摩擦上移（μ=0.5 时窗口显著收窄——解释苹果"皮滑更难"）。**稳定性不对称**：受控剥离支自稳（压得越深地基反力越大），切穿支失稳（裂纹加深→更易扩展→跑飞）——这解释了论文里苹果失败近乎二值（窄窗+失稳悬崖）而土豆宽容。

**标定纪律**（2026-12-05 校准例）：先跑标定臂再上量——armA 弯曲层系数（数值求积 vs 解析，8e-5）、armB 极限（p(90°)→Γ、p(0°)→√(2ΓEh)，rel err ~4e-4）、armB2 求解器 vs 闭式解、armC 被忽略项量级。过程中抓出并修正了两处自家 bug（λ 捕获全局变量、Kendall 公式符号写反导致虚假"硬墙"——修正后机制标签从"无解"改为更物理的"皮撕裂"）。

## 7. Q3：reward-weighted BC 到底在做什么（合成演示）

用**仓库真实奖励表**（reward_utils.py 的 APPLE_GLOBAL_REWARD）与**仓库同款加权逻辑**（res_policy.py make_weights_from_reward：z 分数→exp(βr)→截断 20×均值→归一）在合成语料上解剖（`code/rwbc_synthetic.py`，seed=0，N=4000；结果 `code/rwbc_summary.json`，图 `rwbc_1d_mechanism.png`、`rwbc_2d_reweight.png`）：

1. **本质是演示分布内重加权**：加权 BC 解 = 把均匀 BC 均值（0.05）向高分区移动（β=2 时移到 −0.36，靠近好样本中心 −0.35）；2D 图里所有 β 的解都落在演示支撑内——**"重新模仿但偏向好样本"，不是超出演示支撑的策略改进**。这正面检验了论文 §3.3 的假设句。
2. **有效样本量**：论文配置 β=2.0 时 **ESS 仅 25.3%**（β=2.5 → 28.5%）——名义上用全部演示，实际约四分之一的帧在驱动微调。
3. **截断导致饱和**：MAX_WEIGHT=20 使 β≥4 后移位与 ESS 均饱和（β=2→8：shift −0.41→−0.35，wmax 反而 5.6→2.7）——加大 β 不能继续"提味"，这是论文没讨论的实践边界。
4. **与 FDPP（RL+KL）/IQL-weighted 的对照论述**：在 150-200 条演示、5 次试验的体制下，学 critic（IQL-weighted）方差爆炸（论文 Table 2：0% 成功），全参数 RL 微调（FDPP 路线）需在线数据与 KL 锚定；reward-weighted BC + 残差把问题退化成"一次加权回归"，是数据最省、方差最小的选择——代价是**改进上界被演示支撑封顶**（无法发现演示里不存在的行为）。

## 8. Q2：数据集力流审计——blocker 与替代推算

**Blocker（如实记录）**：数据集仅托管于 Dropbox `scl` 链接。我们尝试了全部可程序化路径：`dl=1`、`raw=1`、`dl.dropboxusercontent.com` 直链域、浏览器 UA、cookie 二次请求、解析中间页找签名 URL——**全部返回 JS 渲染的 HTML 中间页**（诊断脚本存 `code/colab_diag*.py`，证据：242KB `<!DOCTYPE html>`、魔数非 zstd）。按 remote-compute 纪律，不伪装手工浏览器下载。**要解锁需：有头浏览器人工下载，或作者换托管（HF/GitHub Release）**。Colab 会话已验活并关闭（余额 184.54 CU，未消耗 GPU）。

**替代推算（标注成本，标注【推算】，假设已列）**：按论文轨迹数（apple 150 / potato 200）× 单刀时长（Table 1 黄瓜成功轨迹均值 46s，假设 apple/potato 同量级）× 代码分段（1.5s/段）：**两个奖励模型约需 ~1.1 万段级标签 + 350 条轨迹级标签，全部出自同一位标注者**；仅 apple 一类就需通读约 2 小时的逐段停放的腕部视频。这就是"把品味变成奖励"的真实人力价格——论文只在 limitation 里一句带过。

## 9. 前作与邻里坐标

- **Diffusion Policy**（Chi et al., RSS 2023, arXiv:2303.04137）：基座策略类；本作削到 2 层 64 维 MLP 去噪器 + ResNet-18 视觉，继承多模态动作分布能力，改刀在数据侧（力觉遥操作）。
- **UMI**（Chi et al., RSS 2024）：继承相对末端轨迹表征（泛化到任意基座位置）。
- **ACP**（Hou et al., arXiv:2410.09309）：动觉示教恢复柔顺参数路线；本作 Table 1 用其"示教+调参回放全失败（0%）"反证 SpaceMouse+固定阻抗的取舍。
- **FDPP**（Chen et al., arXiv:2501.08259）：最近邻偏好微调前作（成对偏好+RL+KL）；本作改为绝对分值 MSE 回归 + 冻结基座加性残差 + 混合标签。
- **Jamdagni & Jia**（T-RO 2024, 40:4526-4543）：切削断裂力学建模线——方法论对极；本作零力学公式，我们的 Q1 正是补这条腿。
- **Vegetable Peeling case study**（Chen et al., arXiv:2407.07884）：同任务、灵巧手在手术内重定向路线。
- **RoboNinja**（Xu et al., RSS 2023, arXiv:2302.11553）：可微切削仿真出示范，对照本作真机遥操作出示范。
- **Kendall 1975**（J. Phys. D 8:1449）：剥离力学地基，论文未引——本线程的推导切口。

## 10. 未解之问与具体卡点

1. **真实力流是否携带厚度类别信号**（按类别分层的 |F| 分布、失败段前力尖峰）：卡在 Dropbox JS 门禁（§8）——需浏览器人工下载数据集后用 `code/colab_analyze.py`（已写好、自足）分析。
2. **基座 DP 权重与部署残差包未发布**：无法端到端复现微调后策略；复现路线=用已发布数据集+公开 DP 代码按论文配置自训基座（论文 DP 细节部分缺失：动作 chunk/horizon 未写明）。
3. ** potato 数据集 COMING SOON**：发布页有 6 个分卷链接但标注未放出。
4. **cut 侧参数（b_eff、σ_tear、k）未标定**：相图的**结构**（三区、失稳不对称、摩擦与韧性比的影响）对参数稳健，但 θ_tear/N_cut 的绝对数值依赖示例材料参数——需要文献实测（果皮 σ_tear、Γ_i、R_f）或用真实数据拟合后才有定量预言力。
5. **α=0.75 vs 0.85（apple 残差阶段 config）**：无法从仓库判断是笔误还是真实微调设置。

## 11. 复跑指南

环境：`code/peel/venv`（numpy 2.5.5 / scipy 1.18.1 / matplotlib 3.11.2，CPU 即可，全程本机、无 GPU）。种子：合成演示 seed=0；力学模型确定性无随机。

```bash
cd <paper-scout>/workspace
# Q1 力学模型：JSON + 3 图（相图/机制曲线/标定核验）
./code/peel/venv/bin/python code/peel/toy/peel_model.py \
  runs/2026-12-06-peel-probformer/how-to-peel-2603.03280/code/peel_model_summary.json \
  runs/2026-12-06-peel-probformer/assets
# Q3 合成演示：JSON + 2 图（需仓库奖励表路径作第 3 参数）
./code/peel/venv/bin/python code/peel/toy/rwbc_synthetic.py \
  runs/2026-12-06-peel-probformer/how-to-peel-2603.03280/code/rwbc_summary.json \
  runs/2026-12-06-peel-probformer/assets \
  code/peel/how-to-peel/residual_policy/residual_policy/utils/reward_utils.py
# Q2 数据审计（需先人工从 Dropbox 下载数据集并解包到 Colab/本机）
# 脚本与诊断见 code/colab_download_extract.py、code/colab_analyze.py、code/colab_diag*.py
```

运行日志存 `code/peel_model_run.log`、`code/rwbc_run.log`。源码审计对象：`code/peel/how-to-peel/`（commit c831b22）。
