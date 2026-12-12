# WM4VLA（arXiv 2612.17132）深度线程：把延迟当作一等公民的世界模型前瞻

**论文**：Real-Time VLAs with World Model Foresight（AAAI 2027），清华深研院等，2026-12-10 v1。
**代码**：https://github.com/ky-ji/WM4VLA （Apache-2.0；权重 HF `Kerwin0001/WM4VLA`）。
**本线程证据形态**：精读 + 官方仓源码逐行追踪 + 本机 CPU 玩具闭环探针（两个）。无 GPU 实验；Colab 未动用（立项单 B3 已否决：硬件不同数字不可横比）。

---

## 1. 白板底稿：三要素

**前人卡在什么矛盾上**。VLA 一次推理约百毫秒，动作 chunking 让机器人在推理期间继续执行旧 chunk（异步执行），于是每个新 chunk 开跑时，它依据的观测已是 h 步前的旧画面——**观测-执行错位**。已有两条修补路线都只修"机器人知道自己什么状态"：RTC 把新 chunk 里确定会执行的前 d 步冻结、其余做 inpainting（动作侧连续性）；VLASH 用已承诺动作把本体状态前推到执行时刻（状态侧）。两者都没有刷新视觉——原文最锋利的一句：*"Neither refreshes the visual observation. Instead, they update what the policy knows about the robot, not what it sees."*

**本作动了哪一刀**。在 VLA 推理之前插一级世界模型：用旧观测 + 已承诺动作前缀，**直接预测执行时刻的 RGB 观测**，让冻结的 VLA 对着"即将看到的画面"规划。调度上强制先预测后推理，于是出现本文最有价值的结构：**每一毫秒世界模型延迟都拉长所需预测视野**——`T_comp = δ_WM + δ_VLA，h_min = ⌈T_comp/Δt⌉`（Eq.3）；实测 δ_WM=31.3ms、δ_VLA=63.7ms，ρ=δ_WM/δ_VLA=0.491，h(d)=⌈1.491·d⌉ → (d,h)∈{(1,2),(2,3),(3,5),(4,6)}（Eq.19）。预测器既要准又要快，且两个目标通过调度**数学上耦合**。

**为什么有效、代价是什么**。有效边界由本文探针给出（见 §5）：当陈旧偏置 h·v̄ 超过任务容差 r（B>1）时，预测以压倒性优势胜出（Kinetix d_π=8：12%→67%，oracle 88%）；当场景近乎静止（B≈0）时陈旧无害，预测噪声纯亏损——这正是论文自报的 Meta-World Easy 组 d=3/d=4 反例（67.14 vs 73.09；68.57 vs 72.74，WM4VLA 输给 Naive Async）。代价有二：串行路径变长（真机端到端 144.7ms vs Naive Async 106.1ms，+36%），以及预测误差直接打进 VLA 的视觉分布（所以需要 WM4VLA+ 用预测帧微调弥合）。

## 2. 关键原文与读法批注

- 摘要：*"Because forecasting precedes VLA inference, every millisecond of world-model latency extends the required forecast horizon, tightly coupling forecasting accuracy and speed."* ——全文的纲领句；读这篇论文就是看这对耦合如何被同时压向两个可行端。
- Sec 4.1 Eq.3：`T_comp = δ_WM + δ_VLA, h_min = ⌈T_comp/Δt⌉, T_stall = [T_comp − hΔt]₊`。**读法**：这不只是调度公式，它是"快系统对慢系统提出的硬约束"——慢系统（WM+VLA）每慢 1ms，快系统（控制器 Δt）就要求慢系统看得更远 1/Δt 步，而看得更远更难、更慢。正反馈环的出口只有一个：把 δ_WM 压到远小于 δ_VLA（31.3 vs 63.7ms，ρ=0.491）。
- Sec 4.2：*"The prefix specifies how the scene evolves, while horizon conditioning specifies when the forecast lands."* ——动作前缀管"怎么演化"，horizon 条件管"落在何时"，一个模型服务调度器的所有视野（多视野训练还比六个单视野模型 PSNR 高 1.74–2.80 dB，Table 7）。
- Sec 4.2 Eq.5：`(o_{t−h}, M_{t,h}, h̄, x) ↦ o_t`，只监督目标帧。原文理由：*"avoids rolling out intermediate frames, where prediction errors can accumulate."* 本文探针 2 给出更强的结构性理由：滚动预测的延迟 δ_roll=h·δ_step 会反过来抬高 h_min，紧调度下**根本无法闭环**（§5.3）。
- Sec 5.4：*"Remaining below half of the 64 ms VLA latency keeps the required forecast horizon short."* ——加速的意义被作者自己说破了：不是让系统更快（端到端反而比 Naive Async 慢 38.6ms），而是**把 h 压回低误差区**。4.18s 时 h_min≈84 tick，预测必是垃圾；31.3ms 时 h=2~3，预测才新鲜。
- Limitations：*"Conditioning the world model on a single visual frame also limits explicit velocity perception for independently moving objects, while longer forecast horizons can accumulate prediction error."* ——单帧条件 = 无速度感知，对独立运动物体（传送带球）的预测全靠学到的运动先验；这是 horizon 条件之外第二个隐藏的"动力学速率上限"。

## 3. 方法机制与源码逐行证据

仓库 4730 个文件（含 vendored cosmos-predict2.5 / LightX2V / RLinf / kinetix）。关键实现逐条核对：

| 论文机制 | 源码位置（相对 `metaworld/`） | 逐行依据 |
|---|---|---|
| Eq.6 掩码动作前缀（[a;1] 有效槽，其余 [0;0]） | `cosmos-predict2.5/wm4vla/conditioning/action_sequence.py` | `pack_masked_action_sequence` L17-51：`packed[:delay,:dim]=actions; packed[:delay,dim]=1.0`，其余置零 |
| Eq.8 视野归一 h̄=(h−1)/(D−1) | 同上 | `normalize_delay_scalar` L8-14 |
| Eq.9/28 五帧伪视频 [o_t, o_{t+h}, o_{t+h}, o_{t+h}, o_{t+h}] | `cosmos-predict2.5/wm4vla/datasets/dataset_metaworld.py` | L647-649 `np.stack([source, target, target, target, target], axis=0)`；K6-tree 联合变体（Causal 对照臂）L614-680 |
| horizon 经 AdaLN 注入每个 DiT 块（Fig.3） | `cosmos-predict2.5/cosmos_predict2/_src/predict2/action/networks/action_conditioned_minimal_v1_lvg_dit.py` | `delay_embedder_B_D`/`delay_embedder_B_3D` MLP L184-191 → `_get_horizon_embeddings` L276-291；动作经 `action_position_embedding`（L167-170，可学习位置嵌入）+ cross-attention L242 |
| Eq.4 预测替换陈旧帧 + 历史不足回退 | `RLinf/wm4vla_rlinf/src/wm4vla_rlinf/latency/observation.py` | `build_delayed_policy_image` L41-98：条件帧=`image_history[-(delay+1)]`（即 o_{t−h}），条件动作=最近 delay 步；`reason` 字段审计三态 delay_zero / insufficient_history / predicted |
| 31.3ms 计时口径 | `cosmos-predict2.5/wm4vla/scripts/benchmark_accelerated_metaworld_wm.py` | `_run_single` L349-427：20 次预热（L361-368）+200 次采样（L375-386），每次 `torch.cuda.synchronize` 包夹（L276-278），`timing_scope: "synchronized_end_to_end_adapter_request"`（L413）；加速档案 L54-73（reduce-overhead 全图编译、source-only encoding、selective decoding、single_step_fastpath，且强制 num_steps=1 L190-191）；合成固定输入 L264-273 |

**代码-论文出入（逐条）**：
1. **真机在线 h 重估未发布**。论文 D.3："horizon … reestimated online from the number of 20 Hz controller ticks between the start of observation processing and the arrival of the corresponding action chunk … The estimate is not clamped." 仓内只有 fixed/uniform 两种**仿真注入**延迟调度（`RLinf/wm4vla_rlinf/src/wm4vla_rlinf/latency/schedule.py`）；真机 Franka/传送带部署栈整体不在仓库中。
2. **Table 17 的 RTC 341.18ms 是本作自测口径**。RTC 原文未给同口径数字；机制（每个去噪步做 ΠGDM 梯度引导的 vector-Jacobian 反传，RTC 原文 Sec 3.1/3.3）与 341ms 量级相容，但无法独立交叉核验，引用时应注明口径。
3. benchmark 用纯灰图 + linspace 动作（合成输入）——测的是稳态吞吐延迟而非真实观测分布下的延迟；对编译图形状无影响，口径可接受，但严格说 31.3ms 是"该适配器在此输入下的均值"，不是逐帧真实负载。

**发布状态核实**：权重齐（LightVAE 16MB、Cosmos 1-step student 3.9GB、π0.5 base/WM4VLA+ 各 8GB、DreamDojo 套件 16.1GB），评测/训练脚本齐（benchmark、subprocess 评测、Kinetix eval_wm4vla_env.py），环境说明齐（metaworld 走 vendored 依赖，kinetix 走 uv+JAX）。**Kinetix 的世界模型 checkpoint 未随 Model Zoo 发布**（Zoo 仅 Meta-World MT50），Kinetix 侧只有训练脚本。

## 4. 承重前作与横向邻里坐标

**直接承重前作（实读）**：
- **RTC**（arXiv 2506.07339，Black/Galliker/Levine，NeurIPS 2025）：异步 chunking = 动作 inpainting（冻结前 d 步 + 软掩码指数衰减），纯推理期、免训练。本作沿用其 Kinetix 12 任务基准与 d=⌊δ/Δt⌋ 记号。**它没做的**：观测永远是旧的；且 inpainting 的逐去噪步反传让推理变慢（本作实测 341ms vs Naive Async 106ms），反而放大陈旧。
- **VLASH**（arXiv 2512.01031，Tang et al.，MIT/NVIDIA）：用已承诺动作把本体状态前推到执行时刻 + 微调时偏移状态增广；原文明说 *"the future environment observation is unknown"*——视觉这半边留给本作补上。本作的 s̃_t（因果状态传播）即继承这一半。
- **Training-Time RTC**（arXiv 2512.05964）：把 inpainting 修正挪进训练，消推理开销。同门加速线。
- 世界模型控制传统（DayDreamer、Dream-to-Manipulate、VLMPC）：预测在规划/训练环内；本作把预测改成**部署期、延迟补偿型、面向任意冻结 VLA 的 RGB 预测器**——这是切口所在。骨干 Cosmos-Predict2.5-2B，蒸馏 DMD2。

**横向邻里（同题"预测补陈旧"的抽象层级轴）**：

| 方法 | 预测什么（抽象层级） | 与策略的耦合 | Meta-World macro（d=1-4 均值） |
|---|---|---|---|
| EagleVLA（2607.12659） | VLM 骨干内的执行时刻**特征** | 特征级、需改骨干 | 31.06% |
| AHEAD（2606.02486） | **潜空间**预测 | 潜变量、策略专属 | 34.39% |
| F2F-AP（2604.02408） | 图像历史→物体**光流** | 与扩散策略联合训练 | 58.92% |
| **WM4VLA+（本作）** | 完整 **RGB** 观测 | 像素级、任意冻结 VLA 即插即用 | **63.17%** |

本作选了轴上最"笨"的端点（RGB），换来零策略改动与跨骨干迁移（GR00T-N1.6 上同样领先，Table 6）；代价是预测误差直接打进策略视觉分布，必须再配 WM4VLA+ 适配。**SpecWAM**（2612.05210，12-10 已覆盖）是同族对照：都在"花预测误差买资源"，SpecWAM 买的是调用次数（层内草稿+验算），本作买的是陈旧度（预测换延迟）。**MPC 传统**（VLMPC）：预测状态/代价再优化动作；本作不做动作优化，只做观测替身——预测对象从状态换成观测，买到渲染保真与策略兼容，付出的是误差进分布。

## 5. 本机探针：把权衡结构测穿

**硬件与工具**：本机 CPU（AMD Ryzen 9 PRO 8945HS，16 线程，无 GPU），Python 3.13.15，numpy 2.5.5，matplotlib 画图；`uv run --with numpy --with matplotlib --no-project`。全部脚本相对路径，结果在 `code/results/*.csv`。

**误差标定（锚到论文真实数字）**。预测误差 ε(h)=κ·h^α；α 由论文 Table 7（multi-horizon teacher 的 PSNR-h）最小二乘拟合：MSE=10^(−PSNR/10) 对 h 回归得 **α=0.1467**（h=1→6 的 MSE 只增 1.72 倍——PSNR 的 dB 刻度把误差增长压缩得很平，这点本身值得一提）；κ=0.0119·D0，0.0119 是论文 h=1 的像素 RMS（PSNR 38.4753 → RMS 0.0119），D0=6 为玩具初始间距。

### 5.1 探针 1：陈旧 vs 预测的闭环相图（`probe1_staleness_forecast.py`）

任务：球以恒速 v̄ 沿 +y 穿过工作区（**无过程噪声**——把不可预测游走归零，让陈旧偏置与预测噪声成为仅有的两个误差源），机器人（双积分器+阻力）须持续跟随球，连续 12 步距离 ≤r=0.5 判成功（dwell 判据，排除"追逐迟早蹭到"的漏洞）。五臂共享动力学/规划器/种子，只换规划器拿到的位置估计：oracle（真值）/ stale（h 步前旧值，=Naive Async）/ forecast（真值+ε(h) 高斯噪声，=WM4VLA）/ stale_extrap（旧值+带误差的速度外推，解析补偿 lateral 臂）/ sync_stall（新鲜观测但每周期先滑行 h 步，同步执行代价）。控制为级联 P（位置误差→带速度帽的期望速度→加速度），离散稳定性要求位置增益<2，取 0.7；速度伺服取软增益 1.0 并加 drag/(Kv·Kp)≈0.43 步前馈以消除稳态拖尾（这两处是调试中抓出的真 bug，见标定记录）。

**标定纪律（calibration.md）执行结果**：stale(h=0) ≡ oracle 逐位一致 ✓；forecast(κ=0) ≡ oracle 逐位一致 ✓；forecast 臂实测输入 RMS = 0.0720/0.0912/0.0977 vs 声称 ε(1)/ε(5)/ε(8)=0.0714/0.0904/0.0969（偏差 <2.4%）✓；球轨迹跨臂逐位一致（外生噪声按种子共享）✓。标定曾拦下两个真 bug：κ 参数未接入噪声、RMS 诊断按种子数而非分量数归一（差 √2）。

**结果一：临界线精确落在 B=1**（B=h·v̄/r）。v̄ 切片（h=5）：v̄≤0.1 时 stale=oracle=100%；v̄≥0.15 时 stale=0%、forecast=100%（`probe1_slice_vbar.csv`；图 `assets/wm4vla-slice-vbar.png`）。理论线 h·v̄=r 与仿真重合。

**结果二：(B,E) 净收益相图**（`probe1_phase_BE.csv`；图 `assets/wm4vla-phase-diagram.png`）。B=陈旧偏置/容差，E=预测噪声/容差：

- **反转区（B≲1 且 E≳0.5）**：陈旧无害、预测噪声纯亏损。B=0,E=2 时 forecast 9% vs stale 100%（F−S=−0.91）。
- **预测区（B≥2）**：陈旧致命，所有 E≤2 下 forecast 全面胜出（E=2 时仍 +0.07~+0.12）。
- **验证钩子兑现**：Meta-World Easy d=3/d=4 的反转（67.14 vs 73.09 等）正是 B≈0、E 中等（论文锚点 E≈0.18）落在反转区边缘的形态；传送带/Kinetix 动态任务是 B≫1 的深红区。注意像素 RMS 系统性低估物体级误差，真实 E 比玩具锚点大——真实反转区比图中更大。
- **意外发现**：解析速度外推臂在低速区（v̄≤0.1）反而**不如** plain stale（0.83 vs 1.00）——速度知识有 15% 误差时，补偿注入的假速度在陈旧无害区是纯伤害；只在中间带（v̄≈0.15-0.3）它接近可用，高速区仍崩。"补偿不如不补"的边界取决于知识误差×h 与陈旧偏置之比。

### 5.2 结果三：滚动预测在真实调度下不是更差，而是无法闭环（`probe2_direct_vs_rolling.py`）

同单步质量（h=1 同误差 κ）下：直接 h 步预测误差 κ·h^α（α=0.147，缓慢）；滚动 h 次单步误差 κ·√h（MC 验证随机游走律，200k 样本；真实 DiT 重编码还有相关漂移，只会更差）。**调度可行性**（h ≥ ⌈(δ_VLA+δ_WM)/Δt⌉）：真机口径（Δt=50ms、δ_VLA=107ms、δ_step=31.3ms）下直接 h_min=3、滚动 h_min=6，可行点误差比 2.08×；Meta-World 口径 d=2 时 δ_step=31.3ms 已吃满控制周期 31.85ms，滚动 h_min 发散（**不可行**），d=3、4 同；只有最松的 d=1 两者都可行（误差比 1.28×）。这就是"直接预测、不生成中间帧"的架构必然性：滚动的 δ_WM 随 h 线性增长进入 h_min 不等式，形成自增强环（h 越大→越慢→要求看得更远→h 更大），紧调度下无解。（图 `assets/wm4vla-direct-vs-rolling.png`）

### 5.3 延迟账本（`make_figures.py`，图 `assets/wm4vla-latency-ledger.png`）

Table 4 六级累计：4178.7 →去 CFG 2259.7 →**DMD2 蒸馏 127.4（单项 17.7×，最大头）**→ LightVAE 96.2 →**全图编译 42.9（2.24×，次大头）**→ 仅编码源帧 34.9 → 选择性解码 31.3ms；PSNR 不降反升 34.43→37.33 dB（LightVAE 域适配 +2.2dB）。没有换骨干、没有量化。账本读法：31.3ms<63.7ms 的意义是 ρ<0.5、h 被压在 2~3——加速不是让系统更快（真机端到端 144.7ms 反而比 Naive Async 慢 38.6ms），而是让 latency↔horizon 耦合留在可盈利区间。

## 6. 与主线判据的对照（快慢系统耦合）

- **干预时钟应学习而非固定**：半兑现。h 不是固定重规划频率——真机协议按 20Hz 控制器 tick 实测在线重估且不 clamp（测量驱动的事件时钟）；但它是测出来的，不是训练学出来的。
- **频率比不写死**：结构上兑现、训练上未兑现。ρ=δ_WM/δ_VLA 作为一等参数显式进入调度 h(d)=⌈(1+ρ)d⌉——频率比出现在耦合方程里，但它是实测硬件常数，不是涌现量。
- **接口应是学习的潜变量而非符号**：故意反其道。RGB 像素接口换取任意冻结 VLA 即插即用与跨骨干迁移；代价是预测误差直接进视觉分布、需要 WM4VLA+ 再适配。与 EagleVLA（特征）/AHEAD（潜变量）/F2F-AP（光流）构成抽象层级轴，本作在轴的最"重"端拿到最高分。
- **可审计性**（权威状态战线的趣味交叉）：`build_delayed_policy_image` 的 `reason` 字段（delay_zero/insufficient_history/predicted）让每次"用没用世界模型、为什么"可审计——与"软损失塑表征、硬约束管记账"的判据同构。

## 7. 证据分级与开放问题

**证据分级**：论文精读+官方仓逐行追踪=核验；两个本机 CPU 玩具探针=实验级（玩具尺度：动力学、任务、误差模型全部受控，非真实 VLA/真实权重）。论文数字（成功率、延迟）均为自报，未复跑（无 GPU；31.3ms 口径已源码核实为合法稳态均值）。

**开放问题（含具体卡点）**：
1. 预测误差随场景速度/动力学复杂度的增长曲线：玩具里 ε(h) 与 v̄ 无关（标定常数），真实世界模型在快场景下 ε 会变大，反转区因此比相图更大。卡点：需要他们在不同动力学速率下测 WM 的 PSNR——论文未测，仓库训练脚本在但 Kinetix WM 权重未发布，Meta-World 权重可下但本机无 GPU 跑 DiT。
2. 真机在线 h 重估协议无实现可查（未发布），其稳定性（tick 计数抖动 → h 抖动 → 预测落点抖动）是部署判断的关键未测面——与 2026-12-04 AnyH 记忆里"拨盘规则在抖动下必须配保守延迟估计器"的教训同构。
3. 单帧条件对独立运动物体的速度盲区：传送带球能成是因为皮带速度可作为先验学出；对变向/变速物体，h 越大越接近瞎猜。多帧历史/流式 KV 是论文自己指出的方向。
4. 134× 里 DMD2 独占 17.7×——"世界模型前瞻"范式的可行性几乎完全押在少步蒸馏上；蒸馏掉的是什么（分布的哪部分）决定了预测误差的形态，值得单独一条线追。

**复跑**：`cd runs/2026-12-12-kla-wm4vla/wm4vla-2612.17132/code && uv run --with numpy --no-project probe1_staleness_forecast.py && uv run --with numpy --no-project probe2_direct_vs_rolling.py && uv run --with numpy --with matplotlib --with pillow --no-project make_figures.py`。种子 SEED=20261212（各配置派生子种子），探针先跑标定臂（不通过即中止）。
