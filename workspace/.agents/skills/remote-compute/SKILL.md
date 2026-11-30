---
name: remote-compute
description: "当深度调查需要超出本机的算力(GPU 探针、复现、消融、批量推理)时,按 本机 → Colab 的顺序选择执行后端,并把证据带回线程包。"
user-invocable: false
---

# remote-compute

本技能回答一个问题:当一个值得做的研究动作超出本机算力时,后端怎么选。答案是按代价从低到高依次尝试,而不是盲目放弃或降级成纯阅读。

## 何时使用

在研究动作需要 GPU、大内存或较大权重下载时使用:复现关键实验、跑消融、对模型做探针、批量推理、评价基准子集。MinerU 解析、小规模 CPU 探针和代码阅读留在本机。若当轮任务仅要求轻量聚焦核验,不要提交重型 GPU 训练或长时间作业;轻量 GPU 验证或绘图优先使用本机或 Colab。

## 后端顺序

1. **本机**。计算密集但不需要大量下载的动作留在本机:小模型推理、轻量复现、绘图、CPU 探针。本机存储有限,先把数据需求算清楚,不要为了跑一个探针把几十 GB 权重落到本地盘。
2. **Colab**。需要单卡 GPU、或下载量较大但不必长期驻留的动作走 Colab。它是临时的、用完即弃的机器,不必担心磁盘被撑爆,适合探针、小规模复现、4B 级模型推理与绘图。月度计算单元有限(约 200 CU,大致相当于 100 小时 T4 或十几到几十小时 A100/H100),开销敏感的作业优先。

本机不可用、显存不足或下载量过大时再上 Colab。

## Colab

环境里有 `colab` CLI(`google-colab-cli`)时,headless 用法:

```bash
timeout 30 colab usage </dev/null                  # 余额与速率;授权缺失会等 stdin,关掉并限时,失败=Colab 不可用
colab run --gpu T4 --timeout 0 train.py --steps 200  # 一次性:建机、执行、流式回传 stdout、删机
```

`colab run` 的脚本参数按 `sys.argv[1:]` 原样转发。`--timeout` 计的是"多久没有输出",默认 30 秒;安静的训练步骤要么定期打印进度,要么显式设 `--timeout 0`。`colab run` 只回传 stdout,VM 释放后其上的文件即丢失:要保留的结果要么在脚本里打印(关键数字、小表),要么走会话模式先 `colab download` 取回文件再 `colab stop`。

需要多次交互时用会话。会话名带运行/线程标识保证唯一——撞名会覆盖会话存储里的既有条目,`colab stop` 只会停到新会话,被打断的旧会话漏跑吃配额:

```bash
colab sessions                                    # 新建前查现状,有同名旧会话先处理
colab new -s <run-id>-<thread> --gpu A100
colab install -s <run-id>-<thread> numpy pandas
colab exec -s <run-id>-<thread> -f probe.py --output-image drafts/probe.png
colab download -s <run-id>-<thread> /content/results.json drafts/results.json
colab stop -s <run-id>-<thread>                   # 只 stop 本轮创建的会话
```

约定:

- 会话会被回收。任务要能被打断后重跑,不要把唯一副本留在远端;结果先用 `colab download` 取回,再 `colab stop`。
- GPU 型号写进线程包(例如 T4、A100、H100),重跑的结论不能跨型号外推。
- 认证配置与会话状态在 `~/.colab-cli-oauth-config.json`、`~/.config/colab-cli/` 下,属于本机环境;不要把 token 或配置副本写进工作区、运行包或任何被追踪的文件。

## 工具

- `scripts/pget.py`:并行 HTTP range 下载器(`pget.py <url> <out> [threads]`),hf-mirror 等慢源大文件(>10GB)必备——单连接可能只有 0.6MB/s,16-24 线程可到 8-15MB/s。自带 206 校验与分块重试;下完仍须做完整性抽查(safetensors header + safe_open 抽样;pth 用 `zipfile.testzip`)。

## 证据规则不变

远程执行不改变 `paper-deep-dive` 的证据契约:

- 探针、脚本、复现的持久副本晋升到 `runs/<run-id>/<thread-id>/code/`,面向报告的结果产物晋升到 `runs/<run-id>/assets/`。
- 不要让持久结果只存在于 Colab 会话或临时日志里;把关键数字、曲线和产物取回本地线程包。
- `README.md` 里写清后端与型号(本机 / Colab)、机型或环境、配额,以及重跑方式。

## 兜底

本机没有合适算力、Colab 又不可用或超出单卡/会话上限时,如实记录 blocker:写明缺的是本机算力、Colab 授权/配额还是任务超单卡规格,以及要解开它需要什么条件。落放形态跟线程走:已有 README 证据(源码追踪、推导、核验)的线程,把 blocker 写成 README 的一节;只有无线索可保留的线程才单立 `BLOCKER.md`——校验器只接受这两种线程形态。

- `colab` CLI 不在 PATH 上、未登录或授权失败:视为 Colab 不可用;两档都不可用时记 blocker,不要把手工在浏览器里跑的过程伪装成自动执行,也不要假设自己能操作网页。
- 一档是否可用,按该动作实际所需的资源判定,不是一律要 GPU:MuJoCo/robosuite 仿真级实验本机 CPU 就能诚实地跑,GPU 实验才需要 GPU 后端。当启动指令明确要求真实实验时,判定标准是"存在能诚实跑该实验的后端";两档都满足不了时如实记 blocker 并在报告中说明,不要用玩具实验冒充"真实权重、真实数据"的实验。