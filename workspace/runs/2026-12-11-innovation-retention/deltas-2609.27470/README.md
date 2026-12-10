# 线程 deltas-2609.27470 — 读出递推状态作 KV 淘汰：DeltaS 的新息假说、抵消机制与结构代价

**证据级**：实验（本机 CPU 玩具双记忆探针 + 骨干源码追踪 + 量纲核算，5 种子；论文基准数字未复跑，需 9B 权重与 H100，如实记界）。

## 调查对象

DeltaS — *Reading the Gated Linear Attention State for KV Cache Eviction in Streaming Video*（arXiv 2609.27470）。流式视频多模态模型混合骨干（3:1 线性:全注意力）下的 query-agnostic KV 淘汰：用门控 delta 线性注意力递推状态的 chunk 级归一化净变化（state drift）给全注意力层 KV 打分。

## 证据结构

- 全文精读与机制重建：`papers/agents/deltas-2609.27470.md`；直接前作 Gated DeltaNet（2412.06464）与 HOLA（2607.02303，明确把残差命名为卡尔曼新息）缓存于 `papers/agents/`。
- 官方仓 `github.com/MaumAI-Company/DeltaS` 为空仓（2026-12-11 复核 `gh repo view` isEmpty:true，createdAt=pushedAt=2026-09-23，zero commits）——论文「Code available」不成立，blocker 如实记录；机制按论文文本重建 + transformers 5.27.0 骨干源码佐证（`modeling_qwen3_5.py` 行号出处见阶段 B 报告 §6）。
- 探针：`code/deltas-probe/`（probe_deltas.py 主探针、bench_state_diff.py 量纲核算），结果与 4 图在 `code/deltas-probe/results/`，5 种子。
- 精选证据晋升：`assets/t1-decomposition.png`（教学图）、`assets/fig1-recall-heatmap.png`、`assets/fig4-gate-controls.png`、论文原图 `paper-fig3-drift.png`、`paper-fig4-overview.png`。

## 核心结论

1. 分子即新息：恒等式 `S_t−S_{t−1}=(α_t−1)S_{t−1}+β_t e_t k_tᵀ`（数值 3.24e-16）。**逐 token 单步**下，状态漂移与 `β_t‖e_t‖` 的偏差 0.18%（α=0.995）到 2.7%（α=0.9）；DeltaS 实际用的是 **chunk 级**净变化，它等于块内各次写入的相干和 `‖U_c‖`，约为逐 token 新息之和的 40%（α=0.995、每块 6 token；随机相位 1/√6≈0.41），与相干和本身的偏差 1.1%。
2. 衰减地板在最终分数里不成立：内容固定只拨门控，decay-only 变 2.511×（[2.449,2.584]）、完整 ΔS 变 1.000×（[0.89,1.13]）；两通道余弦 −0.38（写回补衰减）。此为对调查初期「衰减地板」预期的推翻与自我修正。
3. 衰减项非免费：干净流长延迟召回 inn_norm 27.2% vs ΔS 19.6%（−7.6，5/5 种子为负）；但它在延迟重要流上不是纯负（ΔS 22.6 vs `β‖e‖` 18.6，+4.0，3/5 为正）。归一化本身 +1.6（5/5 非负）；池化粒度影响更大——逐 head 等权平均（drift_headmean）干净流长延迟 26.6%，但保留 8/8 干扰块、延迟重要流只保 0.2/6。
4. 三组对抗失效边界：干扰流 8/8 干扰块入选（占 50% 预算，新息类全体召回 19.3–21.5% < uniform 25.0%；4 桶 19.2–23.4%）；延迟重要流全局排序只保 0.8–2.0/6（4 桶 0.4–2.2/6），长延迟召回 18.6–23.9%（4 桶 16.8–22.8%）——同档参照是 uniform 13.6% 与同档 Belady 14.8%，全体查询的 45.9% 不是该档上限；α 拨盘只重排中段（top-16 Jaccard 0.87–0.95）。
5. 量纲：状态 48 MiB（24 层×32 value head×128×128 fp32）；2.07 ms 是 192 MiB 带宽下限（0.06–0.13 ms）的 16–34 倍，1.9% 由框架调度主导。

## 复现

```bash
cd code/deltas-probe
uv run --with numpy --with matplotlib --no-project python probe_deltas.py --seeds 5
uv run --with numpy --no-project python bench_state_diff.py
```

## 边界

玩具的键值流与查询到达过程是人工设定；结论只落在判据的数学性质层，不外推为 DeltaS 在真实基准上的表现。真实 VLM 门控语义、DeltaS 实际取状态的 API（空仓）不可核验。
