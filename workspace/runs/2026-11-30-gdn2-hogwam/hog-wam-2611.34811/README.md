# HOG-WAM (`2611.34811`): Future Gradient Prediction 深度调查线程包

- **论文**：*HOG-WAM: Improving Visual Robustness through Future Gradient Prediction*（Boxuan Dong 等，PKU & NUS，[arXiv:2611.34811](https://arxiv.org/abs/2611.34811)）
- **官方仓库**：`https://github.com/iPPLab/HOG-WAM`（本地审计快照：`code/HOG-WAM/`）
- **本线程证据等级**：**核验 + 轻量实测探针（`lite` 流）** —— 完成全量源码逐行审计、架构算力/显存精算、跨纸 FastWAM 基线差异归因、真实 Franka/LIBERO-Plus 图像上的确定性 HOG 物理/尺度探针，以及附录表 `S6 / S8–S9` 的全量统计拆解（未加载 Wan2.2 VAE 或策略权重重跑闭环仿真）。
- **核心判断一句话**：**工程上，HOG-WAM 是彻底且诚实的推理无开销方案（`save_params_bf16` + `load_fastwam` 真剥离 5B `HOG DiT`，但并非无骨干——部署态 83.0% 参数仍是做单帧 prefill 的 5B `RGB DiT`）；机制上，它用干净未来 HOG 强迫 `RGB DiT` 滤除像素噪声（LIBERO-Plus 传感器噪声 `+4.75 pp`、RoboTwin 混合噪声 `+4.00 pp`），却因局部 `2×2` L2-Hys 与全局 `max(energy)` 归一化在强背景纹理/投射阴影下放大杂波能量，在背景与光照偏移上反而退步（`-2.70 pp` / `-2.54 pp`）；统计学上，RoboTwin `Mixed noise` `+4.00 pp` 由 `handover_block` 等 3 个任务贡献 `68.5%` 增量（中位数仅 `+1.0 pp`），Franka 干净环境 `+19 pp` 主要由绿幕 `Block stacking`（`+48 pp, p=0.0014`）拉动，其余任务 CIs 大幅重叠且含噪环境（`p=0.29`）未达统计显著。**

---

## 1. 白板综论：问题本质、最小改动与关键原文

### 前人卡在什么矛盾上

世界动作模型（WAM）通过在训练期预测未来帧来塑造视觉表征，并在推理期改为仅编码当前帧以降低延迟（FastWAM）。然而监督目标决定了模型学什么：**纯 RGB 未来预测把物理几何与光照、色彩、传感噪声绑在一起**——外观变化时表征一起漂移；反之，若直接把输入或输出全换成梯度特征（如 HOG），又会丢掉颜色与细粒度外观线索，导致“拿红杯子还是蓝杯子”的语言指代坍塌。

> **关键原文（Abstract & Sec. 1）**：
> "RGB prediction supervises object structure together with color, texture, and illumination. These appearance cues help identify objects, but they also vary with lighting and sensor conditions while the manipulation goal remains unchanged."
>
> "Why training-only supervision? A descriptor useful for supervising a representation need not replace its sensory input. Our HOG raster compresses orientation statistics and removes chromatic information; RGB retains cues for object identity and instruction grounding."

### HOG-WAM 动了哪一刀

最小关键改动非常干净：**保持输入端（RGB）与输出端（Action DiT）完全不变，仅在训练期并联第三座 5B 专家 `HOG DiT`**，监督确定性的未来 HOG 栅格潜变量，并通过**非对称混合注意力掩码（Asymmetric Mixed Attention）**强行规定“HOG 查询可以读 RGB 键/值，但 RGB 与 Action 绝对看不见 HOG”（图 1、图 3）：

$$
\frac{\partial \widehat{u}^a}{\partial Z^h} = 0, \qquad \nabla_{\theta_v} \mathcal{L}_h \not\equiv 0
$$

> **关键原文（Eq. 4 & Sec. 4.1）**：
> "The policy consequently learns from gradient supervision without depending on a predicted HOG raster during execution. RGB observations preserve object-identity cues, and auxiliary predictions are excluded from action inputs."
>
> "The HOG DiT is removed at inference, so both policies execute the same architecture with the same parameter count, and the benefit resides in the trained RGB and action weights."

![HOG-WAM 训练态三塔架构图](../assets/hogwam-fig1-arch.png)
*图 1（裁剪自官方仓库 `hog-wam-overview.png` 左半部分）：训练期三条流并行——RGB 与确定性 HOG 序列分别经冻结 Wan2.2 VAE 编码后进入 30 层 `RGB DiT`（5.00B）与 `HOG DiT`（5.00B），`Action DiT`（1.02B）只读观测帧 `V_0` 的 RGB K/V。看图陷阱：左侧画出的“HOG sequence”缩略图是黑底细白边缘线稿，但代码 `models/hog.py` 真正喂进 VAE 的是 `8×8` 像素块状 3 通道张量（见图 3 实测）。*

![HOG-WAM 非对称注意力掩码图](../assets/hogwam-fig3-asymmetric-mask.png)
*图 2（裁剪自论文第 5 页 Figure 3）：每层 30 个 MoT 块内的混合自注意力与 Q/K 可见性矩阵（$Q$ 为行、$K$ 为列）。关键看图点有三：(1) 前两行 $V_0, V_f$ 对 $H_0, H_f, A$ 全灰盲视，保证了部署期删掉 `HOG DiT` 后前向数值与全模型完全一致；(2) **第 4 行 $H_f$ 同时点亮 $V_0, V_f, H_0, H_f$**——即未来 HOG 预测既能读当前干净 `H_0` 又能偷看未来 `V_f`；(3) 第 5 行 $A$ 只读 $V_0$ 与各动作拷贝对角块（论文训练 $\tau=8$ 份动作拷贝）。*

---

## 2. 源码逐行审计：剥离边界、算力账单与 `51.5% → 74.49%` 基线归因

本节全部路径基于 `code/HOG-WAM/src/fastwam_tpu/` 与参数清单 fixture 实读核对，对应指标由 [`audit_arch_and_stats.py`](code/audit_arch_and_stats.py) 导出至 [`results_stats_audit.json`](code/results_stats_audit.json)。

### 2.1 推理端究竟删干净了什么、留下了什么

沿着训练导出到服务部署的整条调用链追踪，HOG-WAM **确实物理移除了 `HOG DiT`**，但没有去掉 `RGB DiT`：

1. **训练构图**（`training/train.py:149-206`）：仅当 `visual_input_mode == "rgb"` 且 `training_towers == "rgb_hog_action"` 时实例化 `mot.hog`（与 `mot.video` 同规格 30 层 5B `WanVideoDiT`）。
2. **导出剥离**（`training/checkpoint.py:275-297`，`save_params_bf16`）：在写入推理 `bf16` 快照前显式执行 `{k: v for k, v in mot.items() if k != "hog"}`；由于 `models/mot.py:164-210`（`build_hog_mot_attention_mask`）保证 RGB 和 Action 查询对 HOG 键全 `False`，该删除是结构等价导出，而非近似截断（`tests/test_hog_tower.py:56-76` 数值对拍通过）。
3. **加载与推理服务器**（`inference/load.py:253-272`、`eval/scripts/fastwam_model_server.py:121-122`、`tools/libero_plus_policy_server.py:61`）：评估服务启动时强制覆写 `training_towers="rgb_action"`，`load_fastwam` 用默认的 `include_hog=False` 实例化双塔 `FastWAM`，`restore_into` 做严格键集合匹配。`inference/policy.py:343-347` 仅在 `visual_input_mode == "rgb_to_hog"` 消融模式下才调用 `hog_image()`；标准 `HOG-WAM` 推理图里既没有 `hog_image` 也没有 `HOG DiT`。

然而“推理零额外开销”只相对于 **FastWAM** 成立；在绝对资源上，**部署模型仍是一个 6.02B 巨型骨架**：

| 项目 | FastWAM（训练/部署） | HOG-WAM（训练） | HOG-WAM（部署） | 实测依据与公式来源 |
| :--- | :---: | :---: | :---: | :--- |
| **参数总量（RoboTwin，含 proprio）** | `6,020,749,518`（6.021B） | `11,020,537,230`（11.021B, **1.830×**） | `6,020,749,518`（6.021B） | `official_key_inventory.json` + `wan22_5b_orbax_inventory.json` |
| ↳ 其中 `RGB DiT` / `HOG DiT` / `Action DiT` | 5.000B / — / 1.021B | 5.000B / **5.000B** / 1.021B | **5.000B (83.04%)** / 已删 / 1.021B | `4,999,787,712` vs `1,020,900,366` + `61,440` |
| **bf16 权重内存（十进制 GB）** | 12.04 GB | **22.04 GB** | 12.04 GB（外加冻结 VAE） | 参数量 × 2 bytes |
| **单样本训练 FLOPs（$\tau=1$ 对拍）** | `10.928` TFLOP | `21.396` TFLOP | — | 与仓库 `train_log_completed.txt:246`（10.928）及 `test_train_step.py:307`（~21.4）逐位一致 |
| **RoboTwin 实训单样本 FLOPs（$\tau=8, B=1024$）** | `12.309` TFLOP | `22.956` TFLOP (**1.865×**) | — | `train.py:351-393`（$S_v=360, S_a=256$） |
| **RoboTwin 全程总算力（29,365 steps）** | `370.14` EFLOPs | `690.27` EFLOPs (**+320.1 EFLOPs**) | — | `steps × global_batch × per_sample` |
| **LIBERO 实训单样本 FLOPs（$\tau=8, B=256$）** | `10.496` TFLOP | `19.233` TFLOP (**1.832×**) | — | `specs/libero.yaml`（$S_v=294, S_a=256$） |
| **RoboTwin 单次重规划推理算力与 KV** | 3.752 TFLOP / 44.24 MB | — | **1.248 TFLOP RGB prefill (33.3%) + 2.504 TFLOP 10 步 Action + 44.24 MB KV** | `120` 视频 token 单帧 prefill + `[30, 1, 120, 3072]` bf16 K/V（LIBERO `98` token 为 `1.054 + 2.502 TFLOP`, `36.13 MB` KV） |

### 2.2 代码中存在但论文未披露的两处设计隐患与开关

1. **`hog_condition_mode="current"` 梯度短路风险（`models/fastwam.py:507-517` + `config.py:680`）**：训练时第 0 帧 `H_0` 喂入的是**干净当前帧 HOG 潜变量** `inputs.hog_latents[:, :, 0:1]`，而且第 4 行 $H_f$ 注意力同时看见 $[V_0, V_f, H_0, H_f]$（且第 0 帧本身在 `L537` `pred_hog = pred_hog[:, :, 1:]` 被踢出损失）。这意味着 `HOG DiT` 既可以用现成的 $H_0$ 外推静态背景边缘，又可以用 $V_f$ 读出动作/物体变化，从而**削弱必须经由 $V_0$ 反传塑形的梯度压力**。源码注释里明确写了作者自己实现了 `"none"`（全零占位）与 `"noise"`（纯高斯噪声替代 $H_0$），“never mix in current-frame HOG”——但论文完全未报告这组消融结果。
2. **`hog_dit_init` 默认从 RGB 拷贝（`training/train.py:179-191`）**：默认 `hog_dit_init="copy_rgb"` 把 `RGB DiT` 的 Wan2.2 预训练权重整棵复制到 `HOG DiT`（代码中也留了未在论文消融的 `"random"` 分支）。若无对照实验，无法区分一部分早期训练稳定性究竟来自 HOG 目标本身，还是来自“10B 等效模型容量 + 同源预训练视频先验热启动”。

### 2.3 为何本文里的 FastWAM 在 LIBERO-Plus 上从 `51.5%` 暴涨到 `74.49%`？

横向文献中，`ST-WAM`（`st-wam-2607.28993.md:220`）与 `ForeWAM`（`forewam-2608.11605.md:174`）引用的 `Fast-WAM`（源自 `2603.22078`）在 LIBERO-Plus 上只有 **51.5%**，`SG-WAM`（`sg-wam-2608.01397.md:149`）表 2 记作 **50.0%**——而本篇匹配复训的 `FastWAM` 直接拿到了 **74.49%**，甚至高于 `ST-WAM`（**72.8%**）与 `SG-WAM`（**73.0%**）！审计 `code/HOG-WAM/` 找到四个在工程层面足以解释 20+ pp 鸿沟的具体实现：

- **剥离 LIBERO-Plus 元数据后缀污染（`tools/libero_plus_eval.py:44-51`）**：代码注释直白指出，LIBERO-Plus 的文件名转指令逻辑会在非语言扰动任务里把 `table/view/initstate/noise` 编号塞进指令字符串；本仓库评测脚本在 `category != 'Language Instructions'` 时强制替换回原始训练指令，防止文本条件被评测集元数据干扰。
- **锁定 `opengl` 图像朝向（`tools/libero_plus_eval.py:87` + `data/libero.py:3-5`）**：训练 HDF5 使用 raw OpenGL 朝向，评测显式钉死 `macros.IMAGE_CONVENTION = 'opengl'`，避免像许多 VLA/WAM 基线评测那样受 robosuite 全局截图方向切换导致的静默上下翻转掉分。
- **数据层过滤零动作静帧（`data/libero.py:24-36`，`retained_indices`）**：剔除夹爪不变且位移范数 `< 1e-4` 的静止帧，压缩无效停顿、提升有效训练密度。
- **训练时 $\tau=8$ 动作多拷贝与原生 7 维 OSC 契约（`configs/training/libero-baseline.example.yaml`、`specs/libero.yaml`）**：每条视觉样本并发 8 个独立时间步/噪声的动作块并做标准 `224×448` 双摄拼接微调 13,200 步（effective batch 256）。

### 2.4 对两条命中记忆的检验与修正结论

- **验证并细化 [`memories/2026-08-10-memory.md`](../../memories/2026-08-10-memory.md)（SimWAM 推理路径审计规则）**：
  - *原规则*：论文声称“推理时丢弃 X”往往只丢了未来帧生成头，5B 视频 DiT 仍在推理时跑满 30 层 prefill 占着 12GB+ 显存。
  - *本次结论*：规则的**警惕方向正确，但边界需精细区分“全删辅助塔 vs 保留主感知骨干”**——在 HOG-WAM 中，11B 训练图里的 `5.00B` `HOG DiT` 是**真被 `save_params_bf16` 与 `load_fastwam` 物理剔除**（不同于 SimWAM 未删视频塔）；但留下的 `6.02B` FastWAM 本体里，**`83.04%` 的参数量（`5.00B`）与 `33.3%` 的 RoboTwin 重规划 FLOPs 依然是做单帧 K/V 缓存的 `RGB DiT`**，因此它仍是“带 5B 视频骨干的重感知-动作模型”，而不是轻量化行动头。
- **补充 [`memories/2026-08-07-memory.md`](../../memories/2026-08-07-memory.md)（未来监督空间之争：DINOv3 vs Wan-VAE vs HOG）**：
  - *原判断*：`DINOv3` 在 LIBERO-Plus 上出现严重的跨任务同质化底噪（`S_cross=0.862, S_init_final=0.952`），使任务进展信号淹没在布局常量里。
  - *本次补充*：确定性 HOG 栅格把 `S_cross` 压到了极低的 `0.200`（见第 3 节），彻底消除了 DINOv3 式的高基线拥挤，但代价是**在强背景纹理和局部阴影扰动下引入新的能量竞争失真**，从而在“抗传感器加性噪声”与“抗背景贴图杂波”之间划出一条完全正交的鲁棒边界。

---

## 3. 物理与空间探针：为什么“传感噪声涨分、背景与光照掉分”？

我们将 `code/HOG-WAM/src/fastwam_tpu/models/hog.py:23-113` 与 `tools/rgb_perturbation.py:70-114` 逐行复刻为纯 NumPy 探针 [`probe_hog_physics.py`](code/probe_hog_physics.py)（通过了 `tests/test_hog_tower.py` 全量平图像与水平/垂直符号翻转单元测试），测试对象涵盖：(a) 论文第 7 页提取的 4 张真实 `640×480` Franka 清洁观测图 + 9 张 LIBERO-Plus 清洁锚帧（合计 $n=13$）在 RoboTwin-Plus 4 种扰动 (`PAPER_PROFILES`) 下的逐阶段保真度与信噪比；(b) `2026-08-07` 缓存在 `runs/2026-08-07-worldcycle-wamspace/wam-future-space/code/` 的真实 **99 对 LIBERO ↔ LIBERO-Plus 图块（`200×200`）与 36 对 `cross_task` 控制对**。

> **测量口径声明**：受本机未下载 Wan2.2 VAE 权重约束（`lite` 流边界），本探针测得的是 **RGB 像素空间 `[-1,1]`、中心差分、8×8 Cell 直方图、`2×2` L2-Hys 与 `hog_image()` 3 通道栅格空间**的物理统计量；与 `2026-08-07` `DINOv3 / Wan-VAE` 潜空间参考值同轴对比时仅统计共同可用的 `S_same` 与 `S_cross`（缓存拼图不含 `_final` 帧，故不计算 `same_task_init_final` 判别率）。

### 3.1 `hog_image` 的真实张量结构与纸面图 4 的反差

论文图 4 展示的 HOG 示意是像素级细白线框，但代码 `hog.py:78-113` 送入 Wan2.2 VAE 的其实是按 `8×8` 像素单元重复平铺的**低频块状 3 通道栅格**（使每个 `16×16` VAE patch 恰好对应 `2×2` HOG cell）：

$$
\text{Ch}_0 = \operatorname{clip}\!\left(\frac{2 E}{\max_{x,y} E} - 1,\,-1,\,1\right),\quad \text{Ch}_1 = \frac{\sum_b h_b \cos 2\theta_b}{\max_{x,y} E},\quad \text{Ch}_2 = \frac{\sum_b h_b \sin 2\theta_b}{\max_{x,y} E}
$$

其中 $E = \sum_{b=1}^9 h_b$ 为 `2×2` 块级 L2-Hys 归一化后的 9-bin 能量和。这一数学形式埋下了两个在表里直接显影的物理机制：

![真实 8x8 3通道 HOG 栅格教学对比图](../assets/hogwam-hog-raster-teaching.png)
*图 3（实测图）：`models/hog.py` 在真实 Franka（第 1–2 行，640×480）与真实 LIBERO-Plus（第 3–5 行，200×200）上的 3 通道张量可视化。第 2 列是送入 VAE 的真 3 通道图像（`[-1,1]→[0,1]`），第 3 列是归一化能量 `e / max(e)`，第 4 列是二倍角方向矢量 `(cos2θ, sin2θ)`。注意看第 2 行混合噪声把绿幕与黑桌面全部染成橙色噪声海，以及第 4 行卵石贴图桌面在 Ch0 中亮过前景机械臂与碗碟！*

### 3.2 四组扰动下的逐级信噪比与余弦实测（$n=13$ 张真实/仿真观测）

| 扰动（`PAPER_PROFILES`） | RGB `[-1,1]` 余弦 / SNR | Raw 差分梯度 `(gx,gy)` | 8×8 Cell 直方图 | 2×2 L2-Hys 直方图 | **HOG 3 通道栅格** `[-1,1]` | 0-Origin HOG `[e/s, c2, s2]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mixed noise** ($\sigma=10$, sp $0.05$) | `0.980` (`+14.2 dB`) | `0.817` (`+3.2 dB`) | `0.890` | `0.841` (`+4.9 dB`) | **`0.316` (`-1.4 dB`)** *(Franka `0.069`)* | `0.926` (`+6.5 dB`) |
| **Warm filter** (`tint 0.25`) | `0.993` (`+19.2 dB`) | `1.000` (`+32.0 dB`) | `1.000` | `0.999` (`+27.6 dB`) | **`0.998` (`+26.2 dB`)** | `1.000` (`+34.0 dB`) |
| **Underexposure** (`-0.5 EV`) | `0.831` (`+5.2 dB`) | `1.000` (`+10.7 dB`) | `1.000` | `0.994` (`+19.7 dB`) | **`0.993` (`+19.4 dB`)** | `0.999` (`+26.7 dB`) |
| **Reduced contrast** (`0.80×`) | `1.000` (`+13.9 dB`) | `1.000` (`+13.9 dB`) | `1.000` | `0.996` (`+21.0 dB`) | **`0.994` (`+20.2 dB`)** | `0.999` (`+27.8 dB`) |

这组数字一次打穿了两个核心物理机制：

1. **为什么 `RGB-to-HOG` 在传感器噪声上惨败（74.14% → 64.02%），而 `HOG-WAM` 反而显著涨分（+4.75 pp）？**
   在测试期输入高斯+椒盐噪声（`Mixed noise`）后直接算 `[-1,0,+1]` 中心差分，`Raw Grad` 立即掉到 `0.817`（`+3.2 dB`）；看似 `8×8` 池化能部分抵消零均值噪声（`0.890`），但紧接着 **`2×2` L2-Hys 会在平滑区域把微弱随机梯度归一化到与真实边缘同量级**：在 Franka `Block stacking` 的纯色绿幕背景上（`results_hog_probe.json`），干净时绿幕归一化能量均值为最大值的 `0.529`，加噪后直接膨胀 `1.291×` 到 `0.683`（全图中位数/最大值从 `0.481` 抬高到 `0.671`），各向同性噪声把 9 个方向 bin 全部填满使定向矢量趋零，导致真正喂进 `RGB-to-HOG` 的 3 通道去中心化栅格余弦暴跌至 **`0.109`（SNR `-3.26 dB`）**（$n=13$ 平均 `0.316, -1.39 dB`）。（注：`0-origin` 看似 `0.926` 仅因 `e/scale` 全图偏置在 `+0.5..+0.7` 制造了直流偏置假余弦，一旦用 `-1` 基线映射回 `[-1,1]` 真实结构立即现形。）相反，**`HOG-WAM` 在推理时不经过 `hog_image`**，训练期只用干净未来帧的 HOG 做目标，恰恰迫使 5B `RGB DiT` 学会忽略高频传感器噪点、重构清洁对象边界。
2. **为什么全球仿射光照（`Warm/Underexposure/Contrast`）在探针里达到 `0.993–0.998` 不变性，真实基准收益却微弱甚至负向？**
   `hog_image` 理论上只靠灰度和中心差分 + L2-Hys 抵消全图统一乘加 $aY+\delta$（故合成全局滤镜/欠曝下 `SNR` 达 `+19.4..+26.2 dB`）。但在更贴近真实物理的 **LIBERO-Plus 真实配对集** 上情况截然不同（表如下）。

### 3.3 真实 LIBERO ↔ LIBERO-Plus 99 对三元组标尺位置

| 表征空间 | 测量口径 | `S_cross` (`n=36` 跨任务) | `S_same` (`Clean`, `n=16`) | `S_same` (`All`, `n=99`) | `Light-Dark` (`n=26`) | `Texture` (`n=16`) | `Camera` (`n=9`) | `Fog` (`n=10`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DINOv3** | `08-07` 潜空间 | **0.862** | 0.959 | 0.862 | 0.950 | 0.834 | 0.859 | 0.739 |
| **Wan2.2 VAE** | `08-07` 潜空间 | 0.467 | 0.793 | 0.617 | 0.712 | 0.497 | 0.411 | 0.536 |
| **RGB `[-1,1]`** | 本轮像素直测 | 0.341 | 0.923 | 0.662 | 0.691 | 0.488 | 0.315 | 0.580 |
| **HOG `L2-Hys` 9-bin** | 本轮 cell 特征 | 0.683 | 0.855 | 0.774 | 0.826 | 0.743 | 0.627 | 0.719 |
| **HOG 3 通道栅格** | 本轮栅格(未过VAE) | **0.200** | 0.597 | 0.421 *(margin +0.222)* | **0.547** *(较 Clean 仅 -0.050)* | **0.366** *(较 Clean -0.231)* | **0.069** | 0.343 |
| **HOG `0-origin` 栅格** | 本轮去 `-1` 直流基线 | 0.811 | 0.918 | 0.873 *(margin +0.062)* | 0.904 | 0.852 | 0.783 | 0.843 |

![HOG 阶段抗噪与 LIBERO-Plus 空间标尺对比图](../assets/hogwam-snr-and-space-probe.png)
*图 4（实测图）：左图 (A) 显示 `Mixed noise` 下 `RGB-to-HOG` 的输入经差分与归一化后在 `[-1,1]` 栅格塌缩至 `0.32`（`-1.4 dB`），而三种全局线性光色扰动几乎无损。右图 (B) 将 `HOG` 与 `RGB` 放到 `2026-08-07` 同一批 99 对样本与 36 对跨任务对照的坐标系中（注：DINOv3 与 Wan-VAE 为 `08-07` 潜空间参考值，HOG/RGB 为预 VAE 空间直测）：HOG 消除了 DINOv3 `0.862` 的跨任务底噪，且在真实 `Light-Dark` 下对 Clean 的衰减（`0.597→0.547`）远小于 RGB（`0.923→0.691`），但遇到桌面 `Texture` 贴图与 `Camera` 视角像素平移时剧烈掉线。*

结合这张表，Paper Table 2/3/6 中几个看似矛盾的现象全部得到合理解释：
- **为何 LIBERO-Plus `Background (-2.70 pp)` 与 `Lighting (-2.54 pp)` 双双小幅掉分？** 因为真实的 LIBERO-Plus 背景纹理（如卵石、网格桌布 `T5 lp_313`）并不是零梯度平面，而是充满高频边缘，使 `L2-Hys` 把整片桌面均匀点亮为 `0.5–0.6` 量级（`T5 lp_313` 中位数/最大值能量 `0.487 → 0.604`，`HOG 3-ch` 掉至 `0.366`，`L2-Hys` 对跨任务余弦边际从 `+0.172` 缩水到仅 `+0.060`）；同时真实 `Light-Dark` 包含强烈斜向投射阴影（如 `T5 lp_166`），制造出高对比度的伪阴影边界线。此时训练出的 `RGB DiT` 必须花费容量去拟合背景纹路与阴影边缘，反而不如未受 `L_h` 约束的 FastWAM 干净。
- **为何 `HOG 3-ch` 栅格在 `Camera` 下仅 `0.069`，策略反而在 `Camera viewpoint` 上涨了 `+4.07 pp`？** 这是**否定型判定证据**：原始逐像素对齐的 HOG 栅格本身在视角移动下相关性比 RGB 还低（`0.069` vs `0.315`），这排除了“HOG 特征本身具备视角不变性”的猜测；`+4.07 pp`（CI `[-0.14, +8.16]` 略跨零）更合理的物理归因是：要求从受损观察重构清晰未来结构边界迫使 5B `RGB DiT` 在视角偏移后仍优先追踪场景主几何轮廓与机械臂相对位姿，而非依赖训练视角的背景纹理快捷方式。

---

## 4. 附录全量统计拆解与断言边界：`Table S6` 与 `Table S8–S9`

我们对论文附录全部 400 次 Franka 实机实验（Table S6）和 50 个 RoboTwin 任务 × 6 条件 × 4 模型共 1,200 个单元格（Tables S8–S9）做逐项统计检验与配对分布拆解（[`audit_arch_and_stats.py`](code/audit_arch_and_stats.py) 校验全部 24 列求和与论文 `Total / 5,000` 完全一致）。

![RoboTwin 配对任务分布与 Franka Wilson CI 审计图](../assets/hogwam-robotwin-franka-audit.png)
*图 5（实测图）：左图 (A) 展示 RoboTwin 50 个任务在 6 个条件下的逐任务配对增量 `HOG-WAM - FastWAM`，黄带标出 `0002-eval_policy_client-canonical-seed.patch` 实测的无配对场景种子漂移底噪带（±4 pp 典型波动）；右图 (B) 展示 Franka Table S6 的 95% Wilson 置信区间、双边 Fisher 检验 p 值与去掉 `Block stacking` 后的敏感性。*

### 4.1 RoboTwin 50 任务（Tables S8–S9）：均值的寡头效应与未配对种子噪声

仓库补丁 `eval/patches/0002-eval_policy_client-canonical-seed.patch:20-25`（官方运行脚本 `eval/run_robotwin.sh:19` `unset TW_SEEDLIST`）记录了一个极关键的评测工程事实：**上游 RoboTwin 在遇到专家规划器（mplib/curobo）抽风解不出时会自动 `now_seed += 1` 向后滑行；跨 13 轮归档日志实测，同一起始种子跑出的场景列表平均仅 91.9% 重叠（25 集里 23 集相同、最差 16 集），仅这一项就引入与模型能力无关的 `±4 pp` 典型波动与 `±16 pp` 极端波动**。对比这一尺度：

| RoboTwin 条件 | FastWAM 均值 | HOG-WAM 均值 | 配对均值 Δ | **配对中位数 Δ** | 胜 / 平 / 负（50 任务） | 落在 `±4 pp` 种子底噪带内 | Wilcoxon 双边 $p$ | 最大正向任务（F→H, Δ） | 最大负向任务（F→H, Δ） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **Clean** | `92.08%` | `91.88%` | `-0.20 pp` | **`0.0`** | 17 / 16 / 17 | **42 / 50 (84%)** | `0.731` | `turn_switch` (62→68, +6) | `open_microwave` (66→49, **-17**) |
| **Randomized** | `91.30%` | `91.36%` | `+0.06 pp` | **`0.0`** | 22 / 9 / 19 | **37 / 50 (74%)** | `0.819` | `turn_switch` (71→80, +9) | `open_microwave` (69→60, **-9**) |
| **Mixed noise** | `78.86%` | `82.86%` | `+4.00 pp` | **`+1.0`** | 28 / 6 / 16 | **26 / 50 (52%)** | `0.0470` | `handover_block` (12→67, **+55**) | `place_can_basket` (59→47, -12) |
| **Warm filter** | `89.16%` | `89.96%` | `+0.80 pp` | `+0.5` | 25 / 13 / 12 | **35 / 50 (70%)** | `0.0305` | `hanging_mug` (41→56, +15) | `open_microwave` (65→28, **-37**) |
| **Underexposure** | `90.90%` | `91.48%` | `+0.58 pp` | **`0.0`** | 20 / 14 / 16 | **39 / 50 (78%)** | `0.428` | `hanging_mug` (48→61, +13) | `open_microwave` (75→64, **-11**) |
| **Reduced contrast** | `89.14%` | `90.00%` | `+0.86 pp` | **`0.0`** | 20 / 13 / 17 | **41 / 50 (82%)** | `0.245` | `dump_bin_bigbin` (78→93, +15) | `open_microwave` (47→28, **-19**) |

拆解全量任务分布后，两个重要结论浮出水面：
1. **`Mixed noise` 的 `+4.00 pp` 平均增益（共 +200 成功集）高度集中于 3 个任务**：仅 `handover_block`（`12→67`, `+55`）、`put_bottles_dustbin`（`15→69`, `+54`）和 `dump_bin_bigbin`（`42→70`, `+28`）就占去 **`137 / 200 = 68.5%`** 的总净增成功集！其余多数任务变动微小——**中位数仅为 `+1.0 pp`**，且 50 个任务里仍有 `16` 个出现负差、`26` 个落在 `±4 pp` 种子底噪带内。另外五个条件的中位数全在 `0.0` 到 `+0.5 pp` 之间，`70%–84%` 的任务落在 `±4 pp` 内。
2. **`open_microwave` 在 6 个条件中的 5 个里都是最大输家**：在 `Clean (-17)`、`Randomized (-9)`、`Warm filter (-37, 65→28)`、`Underexposure (-11)`、`Reduced contrast (-19)` 全部显著掉分（RoboTwin-Plus 4 条件均值 `-13.25 pp`）。合理机理解释在于微波炉门的光滑银白色漆面与反光拉手在滤镜/对比度变动下本身边缘稀薄而高光梯度多变，且单个 29,365 步 checkpoint 对特定脆弱任务的动力学稳定性本来敏感。

### 4.2 Franka 实机（Table S6）的统计杠杆与“为何实机比仿真增益大得多”

| Franka 任务 / 汇总（$n=25$/任务） | Clean: FastWAM → HOG-WAM | Clean Δ / Fisher $p$ | Noisy: FastWAM → HOG-WAM | Noisy Δ / Fisher $p$ |
| :--- | :---: | :---: | :---: | :---: |
| **Bracket reorientation** | `10/25` (40% `[23.4,59.3]`) → `12/25` (48% `[30.0,66.5]`) | `+8 pp` (`p=0.776`) | `3/25` → `5/25` (12% → 20%) | `+8 pp` (`p=0.702`) |
| **Produce placement** | `15/25` (60% `[40.7,76.6]`) → `17/25` (68% `[48.4,82.8]`) | `+8 pp` (`p=0.769`) | `8/25` → `10/25` (32% → 40%) | `+8 pp` (`p=0.769`) |
| **Block stacking** | `8/25` (32% `[17.2,51.6]`) → **`20/25` (80% `[60.9,91.1]`)** | **`+48 pp` (`p=0.0014`)** | `6/25` → `9/25` (24% → 36%) | `+12 pp` (`p=0.538`) |
| **Cylinder insertion** | `7/25` (28% `[14.3,47.6]`) → `10/25` (40% `[23.4,59.3]`) | `+12 pp` (`p=0.551`) | `0/25` → `0/25` (0% → 0%) | `0 pp` (`p=1.000`) |
| **全部 4 任务汇总（$n=100$）** | `40/100` (40%) → `59/100` (59%) | **`+19.0 pp` (`p=0.0107`)** | `17/100` → `24/100` (17% → 24%) | `+7.0 pp` (`p=0.293`) |
| **去掉 `Block stacking`（$n=75$）** | `32/75` (42.7%) → `39/75` (52.0%) | **`+9.3 pp` (`p=0.3265`)** | `11/75` → `15/75` (14.7% → 20.0%) | `+5.3 pp` (`p=0.518`) |

为什么实机平均跨度（`40% → 59%`）比 RoboTwin（`92.08% → 91.88%`）大得多？不需要神秘化，两层可核实因素合在一起即可解释：
1. **单任务绝对杠杆 + 绿幕高对比几何**：论文第 7 页原图（`fig4_raw-004.png`）显示 Franka 背后是**几乎无纹理的纯色绿幕**，桌面是哑光深黑平面、上放高亮红蓝方块；这正是 HOG 梯度结构监督最舒服的场景——没有像 LIBERO-Plus 卵石桌布那样的高频背景杂波抢能量。然而即便如此，单任务里也只有 `Block stacking` 显著爆发（`8→20`），其余三个任务各自都只在 `p = 0.55–0.78` 的有限样本涨落区间；拿掉 `Block stacking` 后，Clean 汇总即从 `p=0.011` 退回 `p=0.327`（Noisy 下更只有 `p=0.293`，精细对齐任务 `Cylinder insertion` 双方均 `0/25` 崩溃）。
2. **数据量差 30 倍带来的表征正则增益**：RoboTwin 训练使用 `27,225` 条演示（含每任务 500 条域随机化场景）把 `FastWAM` 已经推到 `91.3%–92.1%` 饱和区，辅助结构损失空间本来极窄；而 Franka 只有 `900` 条示教、单 checkpoint、未配对评测（Sec. D 明文承认 `Evaluation coverage: one trained checkpoint per model ... analyzed as unpaired observations`）。在低数据状态 `40%` 基线上，额外 11B 双流几何监督能带来更大的正则化收益，但同时也把单次训练种子运气折叠进数字里。

---

## 5. 横向坐标与可验证研究假说

| 路线 | 代表作 | 未来监督目标 / 读出方式 | LIBERO-Plus（跨论文实测/自报参考*） | 结构性长板与核心短板 |
| :--- | :--- | :--- | :---: | :--- |
| **原基线（匹配协议）** | FastWAM (`HOG-WAM` 重跑) | 纯 Wan2.2 VAE RGB | **74.49%** | 干净数据+动作拷贝下本身很强；无辅助感知正则时对高频像素加噪较脆（RoboTwin Mixed noise 掉 13.2 pp）。 |
| **语义-时空双专家** | ST-WAM (`2607.28993`) | VAE + DINOv3 未来 + CAIR 历史检索 | **72.8%** *(其基线记 51.5%)* | 抗外观偏移强（背景/照明领先），但 DINOv3 单帧存在 `0.862/0.952` 高底噪，进展梯度较薄。 |
| **自引导 EMA 隐空间** | SG-WAM (`2608.01397`) | 策略 EMA 内生特征（0.9B） | **73.0%** *(其基线记 50.0%)* | 不依赖冻结外部视觉塔，抗视角/背景均衡，但缺冻结不变性担保。 |
| **轻量隐式未来 KV** | ForeWAM (`2608.11605`) | Future-KV + 隐式动作监督 | **61.6%** *(其基线记 51.5%)* | 聚焦推理解耦与推理降延迟。 |
| **确定性梯度辅助（本作）** | **HOG-WAM (`2611.34811`)** | 未来 8×8 L2-Hys 3-ch HOG + 单向掩码 | **75.26%** *(Sensor noise `+4.75 pp`)* | **推理零额外参数（删 HOG DiT）**、低跨任务底噪（`0.200`）；但 **训练算力 1.86×（690 EFLOPs）**、**仍保留 5B RGB DiT prefill**、且 `L2-Hys` 与 `max(E)` 会在杂波/阴影上产生能量拥挤与失真。 |

*\*注：跨论文的 `LIBERO-Plus` 绝对值受评测脚本（指令剥离、`opengl` 朝向）与训练配方（$\tau=8$、`retained_indices`）显著影响，应以各自配对基线之差为主、跨论文绝对分仅作坐标参考。*

**两条可直接检验的后续实验问题**（供后续实验流使用）：
1. **堵上 `H_0` 快捷方式**：直接用仓库已写好但未报告的 `hog_condition_mode="noise"` 重训对照（如 LIBERO 13.2k steps），检验强迫 `HOG DiT` 完全失去干净当前帧 `H_0` 后，`RGB DiT` 被迫承担更重结构重构是否能把原本持平的 `Background (-2.70 pp)` 或 `Clean` 分数拉高。
2. **中层收敛与能量重标定假说**（延续 `2026-08-10` SimWAM 探针发现）：在真实权重上对 `HOG-WAM` 与 `FastWAM` 跑一次 `k=0..30` 浅层截断动作探针，检验辅助 HOG 梯度是否让动作决策信息在 `RGB DiT` **更浅层**提前收敛（对比 SimWAM 第 ~15 层收敛）；并把 `hog.py:109` 的全图 `max(energy)` 替换成无全局压缩或背景抑制的分量损失。

---

## 6. 本线程产物索引与可复现命令

- **可复跑代码与结构化 JSON**（位于 `runs/2026-11-30-gdn2-hogwam/hog-wam-2611.34811/code/`）：
  - [`audit_arch_and_stats.py`](code/audit_arch_and_stats.py) → 输出 [`results_stats_audit.json`](code/results_stats_audit.json) 与 `../assets/hogwam-robotwin-franka-audit.png`
  - [`probe_hog_physics.py`](code/probe_hog_physics.py) → 输出 [`results_hog_probe.json`](code/results_hog_probe.json)、`../assets/hogwam-hog-raster-teaching.png` 与 `../assets/hogwam-snr-and-space-probe.png`
- **资产目录**（位于 `runs/2026-11-30-gdn2-hogwam/assets/`）：
  - [`hogwam-fig1-arch.png`](../assets/hogwam-fig1-arch.png)（1256×871，架构图裁剪）
  - [`hogwam-fig3-asymmetric-mask.png`](../assets/hogwam-fig3-asymmetric-mask.png)（1417×671，Figure 3 非对称注意力掩码裁剪）
  - [`hogwam-hog-raster-teaching.png`](../assets/hogwam-hog-raster-teaching.png)（1438×1464，3 通道 `8×8` HOG 栅格教学对比实测图）
  - [`hogwam-snr-and-space-probe.png`](../assets/hogwam-snr-and-space-probe.png)（1485×609，逐级余弦保真度与 LIBERO-Plus 空间标尺图）
  - [`hogwam-robotwin-franka-audit.png`](../assets/hogwam-robotwin-franka-audit.png)（1581×649，RoboTwin 50 任务配对分布与 Franka Wilson CI 审计图）

从 `workspace/` 根目录一键复现全部测量与绘图：

```bash
MPLCONFIGDIR=/tmp/matplotlib uv run --offline --no-project --python 3.12 --with numpy --with matplotlib -- \
  python runs/2026-11-30-gdn2-hogwam/hog-wam-2611.34811/code/audit_arch_and_stats.py

MPLCONFIGDIR=/tmp/matplotlib uv run --offline --no-project --python 3.12 --with numpy --with pillow --with matplotlib -- \
  python runs/2026-11-30-gdn2-hogwam/hog-wam-2611.34811/code/probe_hog_physics.py
```

*(注：若在没有本地 `drafts/images/hog-wam-2611.34811/fig4_raw-*.png` 的新环境中运行，请先从 arXiv PDF 第 7 页执行 `pdfimages -png -f 7 -l 7 <pdf> drafts/images/hog-wam-2611.34811/fig4_raw`；即使缺少 Franka 图像，`probe_hog_physics.py` 仍会自动完成仓库内追踪的 99 对 LIBERO-Plus 与 36 对跨任务对照的全部探针。)*
