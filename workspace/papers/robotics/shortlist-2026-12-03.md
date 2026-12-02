# 短名单缓存 · 2026-12-03

本轮巡航的轻量短名单。收录标准：与“执行中的世界（变更的时机与动作的残局）”相邻、近期出现、暂未达到深度线程门槛。以下数字除特别标注外均来自论文摘要，未经本轮独立复算。

## LEAP: Lean as Policy for Verifiable Robot Control

- arXiv: [2611.36564](https://arxiv.org/abs/2611.36564) · HF: [papers/2611.36564](https://huggingface.co/papers/2611.36564)
- 作者：Weichen Fan 等（2026-11-26 发布）
- 摘要要点：语言模型代理把任务的全部可行动作集写成 Lean 4 的 action family，建立在共享物理定律库上；目标、物理与本体约束和用户偏好分离。目标函数在集合中选一个成员，机器人在动作前用精确区间算术、可选 Lean 内核对该成员做核验，核验只覆盖 action family 声明的范围。实例化系统 LEAP-Harness 从观测与指令写出 Lean 可行动作，再采样经核验的关节命令；在 RoboDojo、RoboCasa365、LIBERO-Pro 上验证。
- 代码状态：论文给出 [github.com/WeichenFan/LEAP](https://github.com/WeichenFan/LEAP)；本轮打开时仓库只有 README 与演示资产，未见可运行代码。
- 价值：把“执行前验证”推到形式化方法的极端，与执行期安全核验直接相邻。概念栈较高，适合通读原文。

## WISER-RL: A Wake-Sleep Learning Mechanism for Robot Reinforcement Learning from One Demonstration

- arXiv: [2611.34043](https://arxiv.org/abs/2611.34043) · HF: [papers/2611.34043](https://huggingface.co/papers/2611.34043)
- 作者：2026-11-25 发布（HF 页面未列全作者）
- 摘要要点：单条人类演示下机器人自主成功率低，RL 缺乏奖励反馈。wake 阶段 GPTDAgger 监测扩散策略采样动作的分歧，超过阈值时由冻结的 GPT 控制器借助检索经验接管回合；sleep 阶段 CAER 比较视觉匹配的成功轨迹，对剩余步数更多且动作冲突的窗口降权；策略模仿重加权成功样本，并经离线优势引导 RL 同时利用成功与失败，再收集下一轮。最终在线 PPO 精调后，六个 LIBERO 任务各 100% 评估成功，两个真机任务各 100% 试验成功（论文自报）。
- 价值：与“执行中接管与重规划”直接相邻；其自报的高成功率需结合测试分母审慎评估。

## Mem-TTT: Plug-in Memory for Pretrained VLAs via Recall-Supervised Test-Time Training

- arXiv: [2611.35793](https://arxiv.org/abs/2611.35793) · HF: [papers/2611.35793](https://huggingface.co/papers/2611.35793) · 项目页：[mem-ttt.github.io](https://mem-ttt.github.io/)
- 作者：2026-11-30 发布（HF 页面未列全作者）
- 摘要要点：TTT 用在线快权重为 VLA 提供情景记忆，但端到端用动作损失训练单一平坦状态会覆盖早期线索、保留无监督且优化慢。Mem-TTT 是插件式自监督多模态记忆库：并行视觉与动作流把冻结 VLM token 与已执行动作块写入有界短窗快权重编码器，再按对数深度递归折叠为层次合并树；用时间戳召回重建过去视觉特征与动作，记忆学习与策略控制解耦。论文自报 GR00T N1.7 在 RMBench 从 23.4% 提到 79.9%，π0.5 在 RoboMME 近乎翻倍并超过端到端 TTT 基线 12.7 点，真机双臂灵巧操作四任务均值从 33.5% 到 77.8%。
- 价值：具身记忆的测试时快权重路线，与长程序贯执行中如何保留世界状态的主线在记忆端呼应。

## ALV: Advancing Whole-Body Intelligence in Reverse, from Action to Language to Vision

- arXiv: [2611.37854](https://arxiv.org/abs/2611.37854) · HF: [papers/2611.37854](https://huggingface.co/papers/2611.37854) · 项目页：[galaxygeneralrobotics.github.io/alv](https://galaxygeneralrobotics.github.io/alv/) · 代码：[GalaxyGeneralRobotics/ALV](https://github.com/GalaxyGeneralRobotics/ALV)
- 作者：2026-11 发布（HF 页面未列全作者）
- 摘要要点：从身体向上构建全身智能，按动作、语言、视觉顺序学习。四流残差 VQ tokenizer 仅从全身 tracker 能稳定忠实执行的轨迹学运动词表；流匹配 DiT 在该空间内由语言生成运动；滚动重规划与转接感知后训练让机器人在已运动时切换指令；生成主干再迁移到 VLA 策略。论文自报 100 N 推力下最大跌倒率 0.0%（文本到运动基线 2.2–63.2%），内部/外部测试集 R@3 为 90.4/85.0，运动中途改指令的规则成功率从 26.6% 提到 40.0% 且不增参数，因果解码器只需 240 ms 前瞻，HumanoidArena 总体成功率比随机动作初始化高 16.7 点（79.0 对 62.4）。
- 价值：对“先语言视觉、再动作”的常见顺序提出反向路线；其“运动中改指令”与本轮 CALVIN-MAX 的 Mid 臂正好互补，是本轮最接近深度线却因概念栈与篇幅暂列短名单的一篇。

## Endogenous and Exogenous Memory for World Action Models

- arXiv: [2611.35690](https://arxiv.org/abs/2611.35690) · HF: [papers/2611.35690](https://huggingface.co/papers/2611.35690)
- 作者：2026-11-26 发布（HF 页面未列全作者）
- 摘要要点：世界动作模型擅长短程操作，长程任务需记住已不可见的信息；现有方法或保留全部帧、或按回合位置而非内容压缩、或按内容选择但依赖额外监督。EM-WAM 用视频专家自身信号构造两种互补记忆：内生记忆由任务目标自顶向下驱动，用门控层的状态刷新分保留信息帧、其余压成少量视觉摘要 token；外生记忆由意外事件自底向上驱动，事件不可见后仍用它调制动作专家。作者同时提出 RMBench-Dynamic（八个双臂任务、含意外事件）。论文自报 RMBench 81.7%、RMBench-Dynamic 58.8%，真机 60 次试验成功 57 次。
- 价值：把“记住中途发生的外界扰动”做成显式机制，与 CALVIN-MAX 讨论的执行期变更传导高度互补。

## Dexify: Dexterous Hand-Object Retargeting Made Easy with a Differentiable World Model

- arXiv: [2611.41056](https://arxiv.org/abs/2611.41056) · HF: [papers/2611.41056](https://huggingface.co/papers/2611.41056)
- 作者：2026-11-30 发布（HF 页面未列全作者）
- 摘要要点：灵巧手数据稀缺，第一视角视频中的人类手物交互是潜在大规模来源，但现有转换方法要么忽略物理，要么需要逐片段优化或昂贵的无模型 RL。Dexify 用可微世界模型反传训练一个策略，把记录的人类手物交互转换成仿真中物理可行的机器人手轨迹；世界模型看手物接触几何，策略看相对每只手的物体输入；一个镜像模块同时服务双手，单手片段可训练双手共用权重。训练集为 37 小时参考、3,406 个物体（84% 由第一视角视频重建）。论文自报单卡约 15 GPU 小时转换 69.4% 训练片段、51.0% 未见物体的零样本片段，并以不到一半训练算力（15 对 34 GPU 小时）超过近期开源 SOTA tracker。
- 价值：灵巧操作的一条轻量数据合成路线；15 小时与 69.4% 均为论文自报，本轮未复算。
