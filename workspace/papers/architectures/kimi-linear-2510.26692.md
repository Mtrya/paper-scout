# KIMI LINEAR: AN EXPRESSIVE, EFFICIENT ATTENTION ARCHITECTURE

TECHNICAL REPORT OF KIMI LINEAR

Kimi Team

<https://github.com/MoonshotAI/Kimi-Linear>

## ABSTRACT

We introduce Kimi Linear, a hybrid linear attention architecture that, for the first time, outperforms full attention under fair comparisons across various scenarios—including short-context, long-context, and reinforcement learning (RL) scaling regimes. At its core lies Kimi Delta Attention (KDA), an expressive linear attention module that extends Gated DeltaNet [111] with a finer-grained gating mechanism, enabling more effective use of limited finite-state RNN memory. Our bespoke chunkwise algorithm achieves high hardware efficiency through a specialized variant of the *Diagonal-Plus-Low-Rank* (DPLR) transition matrices, which substantially reduces computation compared to the general DPLR formulation while remaining more consistent with the classical delta rule.

We pretrain a Kimi Linear model with 3B activated parameters and 48B total parameters, based on a layerwise hybrid of KDA and Multi-Head Latent Attention (MLA). Our experiments show that with an identical training recipe, Kimi Linear outperforms full MLA with a sizeable margin across all evaluated tasks, while reducing KV cache usage by up to 75% and achieving up to  $6\times$  decoding throughput for a 1M context. These results demonstrate that Kimi Linear can be a drop-in replacement for full attention architectures with superior performance and efficiency, including tasks with longer input and output lengths.

To support further research, we open-source the KDA kernel and vLLM implementations <sup>1</sup>, and release the pre-trained and instruction-tuned model checkpoints. <sup>2</sup>

Figure 1: (a) Performance vs. acceleration. With strict fair comparisons with 1.4T training tokens, on MMLU-Pro (4k context length, red stars), Kimi Linear leads performance (51.0) at similar speed. On RULER (128k context length, blue circles), it is Pareto-optimal, achieving top performance (84.3) and  $3.98\times$  acceleration. (b) Time per output token (TPOT) vs. decoding length. Kimi Linear (blue line) maintains a low TPOT, matching GDN-H and outperforming MLA at long sequences. This enables larger batches, yielding a  $6.3\times$  faster TPOT (1.84ms vs. 11.48ms) than MLA at 1M tokens.

<sup>1</sup> <https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda>

<sup>2</sup> <https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct># 1 Introduction

As large language models (LLMs) evolve into increasingly capable agents [50], the computational demands of inference—particularly in long-horizon and reinforcement learning (RL) settings—are becoming a central bottleneck. This shift toward *RL test-time scaling* [95, 33, 80, 74, 53], where models must process extended trajectories, tool-use interactions, and complex decision spaces at inference time, exposes fundamental inefficiencies in standard attention mechanisms. In particular, the quadratic time complexity and the linearly growing key–value (KV) cache of softmax attention introduce substantial computational and memory overheads, hindering throughput, context-length scaling, and real-time interactivity.

Linear attention [48] offers a principled approach to reducing computational complexity but has historically underperformed softmax attention in language modeling—even for short sequences—due to limited expressivity. Recent advances have significantly narrowed this gap, primarily through two innovations: gating or decay mechanisms [92, 16, 114] and the delta rule [84, 112, 111, 71]. Together, these developments have pushed linear attention closer to softmax-level quality on moderate-length sequences. Nevertheless, purely linear structure remain fundamentally constrained by the finite-state capacity, making long-sequence modeling and in-context retrieval theoretically challenging [104, 4, 45].

Hybrid architectures that combine softmax and linear attention—using a few global-attention layers alongside predominantly faster linear layers—have thus emerged as a practical compromise between quality and efficiency [57, 100, 66, 12, 32, 81]. However, previous hybrid models often operated at limited scale or lacked comprehensive evaluation across diverse benchmarks. The core challenge remains: to develop an attention architecture that matches or surpasses full attention in quality while achieving substantial efficiency gains in both speed and memory—an essential step toward enabling the next generation of agentic, decoding-heavy LLMs.

In this work, we present **Kimi Linear**, a hybrid linear attention architecture designed to meet the efficiency demands of agentic intelligence and test-time scaling without compromising quality. At its core lies **Kimi Delta Attention (KDA)**, a hardware-efficient linear attention module that extends Gated DeltaNet [111] with a finer-grained gating mechanism. While GDN, similar to Mamba2 [16], employs a coarse head-wise forget gate, KDA introduces a channel-wise variant in which each feature dimension maintains an independent forgetting rate, akin to Gated Linear Attention (GLA) [114]. This fine-grained design enables more precise regulation of the finite-state RNN memory, unlocking the potential of RNN-style models within hybrid architectures.

Crucially, KDA parameterizes its transition dynamics with a specialized variant of the *Diagonal-Plus-Low-Rank* (DPLR) matrices [30, 71], enabling a bespoke chunkwise-parallel algorithm that substantially reduces computation relative to general DPLR formulations while remaining consistent with the classical delta rule.

Kimi Linear interleaves KDA with periodic full attention layers in a uniform 3:1 ratio. This hybrid structure reduces memory and KV-cache usage by up to 75% during long-sequence generation while preserving global information flow via the full attention layers. Through matched-scale pretraining and evaluation, we show that Kimi Linear consistently matches or outperforms strong full-attention baselines across short-context, long-context, and RL-style post-training tasks—while achieving up to  $6\times$  higher decoding throughput at 1M context length.

To facilitate further research, we release open-source KDA kernels with vLLM integration, as well as pre-trained and instruction-tuned checkpoints. These components are drop-in compatible with existing full-attention pipelines, requiring no modification to caching or scheduling interfaces, thereby facilitating research on hybrid architectures.

## Contributions

- • **Kimi Delta Attention (KDA):** a linear attention mechanism that refines the gated delta rule with improved recurrent memory management and hardware efficiency.
- • **The Kimi Linear architecture:** a hybrid design adopting a 3:1 KDA-to-global attention ratio, reducing memory footprint while surpassing full-attention quality.
- • **Fair empirical validation at scale:** through 1.4T token training runs, Kimi Linear outperforms full attention and other baselines in short/long context and RL-style evaluations, with full release of kernels, vLLM integration, and checkpoints.

## 2 Preliminary

In this section, we introduce the technical background related to our proposed Kimi Delta Attention.## 2.1 Notation

In this paper, we define  $\square_t \in \mathbb{R}^{d_k}$  or  $\mathbb{R}^{d_v}$ , s. t.,  $\square \in \{\mathbf{q}, \mathbf{k}, \mathbf{v}, \mathbf{o}, \mathbf{u}, \mathbf{w}\}$  denotes a  $t$ -th corresponding column vector, and  $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$  represents the matrix-form memory state.  $\mathbf{M}$  and  $\mathbf{M}^-$  denote lower-triangular masks with and without diagonal elements, respectively; for convenience, we also write them as Tril and StrictTril.

**Chunk-wise Formulation** Suppose the sequence is split into  $L/C$  chunks where each chunk is of length  $C$ . We define  $\square_{[t]} \in \mathbb{R}^{C \times d}$  for  $\square \in \{\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}, \mathbf{U}, \mathbf{W}\}$  are matrices that stack the vectors within the  $t$ -th chunk, and  $\square_{[t]}^r = \square_{tC+r}$  is the  $r$ -th element of the chunk. Note that  $t \in [0, L/C)$ ,  $r \in [1, C]$ . State matrices are also re-indexed such that  $\mathbf{S}_{[t]}^i = \mathbf{S}_{tC+i}$ . Additionally,  $\mathbf{S}_{[t]} := \mathbf{S}_{[t]}^0 = \mathbf{S}_{[t-1]}^C$ , i.e., the initial state of a chunk is the last state of the previous chunk.

**Decay Formulation** We define the cumulative decay  $\gamma_{[t]}^{i \rightarrow j} := \prod_{k=i}^j \alpha_{[t]}^k$ , and abbreviate  $\gamma_{[t]}^{1 \rightarrow r}$  as  $\gamma_{[t]}^r$ . Additionally,  $\mathcal{A}_{[t]} := \mathcal{A}_{[t]}^{i \rightarrow j} \in \mathbb{R}^{C \times C}$  is the matrix with elements  $\gamma_{[t]}^i / \gamma_{[t]}^j$ .  $\text{Diag}(\alpha_t)$  denotes the fine-grained decay,  $\text{Diag}(\gamma_{[t]}^{i \rightarrow j}) := \prod_{k=i}^j \text{Diag}(\alpha_{[t]}^k)$ , and  $\mathbf{\Gamma}_{[t]}^{i \rightarrow j} \in \mathbb{R}^{C \times d_k}$  is the matrix stack from  $\gamma_{[t]}^i$  to  $\gamma_{[t]}^j$ .

## 2.2 Linear Attention and the Gated Delta Rule

**Linear Attention as Online Learning.** Linear attention [48] maintains a matrix-valued recurrent state that accumulates key-value associations:

$$\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top, \quad \mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t.$$

From the fast-weight perspective [84, 85],  $\mathbf{S}_t$  serves as an associative memory storing transient mappings from keys to values. This update can be viewed as performing gradient *descent* on the unbounded correlation objective

$$\mathcal{L}_t(\mathbf{S}) = -\langle \mathbf{S}^\top \mathbf{k}_t, \mathbf{v}_t \rangle,$$

which continually reinforces recent key-value pairs without any forgetting. However, such an objective provides no criterion for which memories to erase, and the accumulated state grows unbounded, leading to interference over long contexts.

**DeltaNet: Online Gradient Descent on Reconstruction Loss.** DeltaNet [84] reinterprets this recurrence as online gradient *descent* on a reconstruction objective:

$$\mathcal{L}_t(\mathbf{S}) = \frac{1}{2} \|\mathbf{S}^\top \mathbf{k}_t - \mathbf{v}_t\|^2.$$

Taking a gradient step with learning rate  $\beta_t$  gives

$$\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t \nabla_{\mathbf{S}} \mathcal{L}_t(\mathbf{S}_{t-1}) = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top.$$

This rule—the classical *delta rule*—treats  $\mathbf{S}$  as a learnable associative memory that continually corrects itself toward the mapping  $\mathbf{k}_t \mapsto \mathbf{v}_t$ . The rank-1 update structure, equivalent to a generalized Householder transformation, supports hardware-efficient chunkwise parallelization [11, 112].

**Gated DeltaNet as Weight Decay.** Although DeltaNet stabilizes learning, it still retains outdated associations indefinitely. Gated DeltaNet (GDN) [111] introduces a scalar forget gate  $\alpha_t \in [0, 1]$ , yielding

$$\mathbf{S}_t = \alpha_t (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top.$$

Here,  $\alpha_t$  acts as a form of *weight decay* on the fast weights [8], implementing a forgetting mechanism analogous to data-dependent  $L_2$  regularization. This simple yet effective modification provides a principled way to control memory lifespan and mitigate interference, improving both stability and long-context generalization while preserving DeltaNet’s parallelizable structure.

From this perspective, we observe that GDN can be interpreted as a form of multiplicative positional encoding where the transition matrix is data-dependent and learnable, relaxing the orthogonality constraint of RoPE [115].<sup>3</sup>

<sup>3</sup>When the state transformation matrix preserves its orthogonality, absolute positional encodings can also be applied independently to  $\mathbf{q}$  and  $\mathbf{k}$  to be converted into relative positional encodings during the attention computation [87].### 3 Kimi Delta Attention: Improving Delta Rule with Fine-grained Gating

We propose Kimi Delta Attention (KDA), a new gated linear attention variant that refines GDN’s scalar decay by introducing a fine-grained diagonalized gate  $\text{Diag}(\boldsymbol{\alpha}_t)$  that enables fine-grained control over memory decay and positional awareness (as discussed in §6.1). We begin by introducing the chunkwise parallelization of KDA, showing how a series of rank-1 matrix transformations can be compressed into a dense representation while maintaining stability under diagonal gating. We then highlight the efficiency gains of KDA over the standard DPLR (*Diagonal-Plus-Low-Rank*) formulation [30, 71].

$$\mathbf{S}_t = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) \text{Diag}(\boldsymbol{\alpha}_t) \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top \in \mathbb{R}^{d_k \times d_v}; \quad \mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t \in \mathbb{R}^{d_v} \quad (1)$$

#### 3.1 Hardware-Efficient Chunkwise Algorithm

By partially expanding the recurrence for Eq. 1 into a chunk-wise formulation, we have:

$$\mathbf{S}_{[t]}^r = \underbrace{\left( \prod_{i=1}^r \left( \mathbf{I} - \beta_{[t]}^i \mathbf{k}_{[t]}^i \mathbf{k}_{[t]}^{i\top} \right) \text{Diag}(\boldsymbol{\alpha}_{[t]}^i) \right)}_{:=\mathbf{P}_{[t]}^r} \cdot \mathbf{S}_{[t]}^0 + \underbrace{\sum_{i=1}^r \left( \prod_{j=i+1}^r \left( \mathbf{I} - \beta_{[t]}^j \mathbf{k}_{[t]}^j \mathbf{k}_{[t]}^{j\top} \right) \text{Diag}(\boldsymbol{\alpha}_{[t]}^j) \right)}_{:=\mathbf{H}_{[t]}^r} \cdot \beta_{[t]}^i \mathbf{k}_{[t]}^i \mathbf{v}_{[t]}^{i\top} \quad (2)$$

**WY Representation** shi is typically employed to pack a series rank-1 updates into a single compact representation [11]. We follow the formulation of  $\mathbf{P}$  in Comba [40] to reduce the need for an additional matrix inversion in subsequent computations.

$$\mathbf{P}_{[t]}^r = \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) - \sum_{i=1}^r \text{Diag}(\boldsymbol{\gamma}_{[t]}^{i \rightarrow r}) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top} \quad \mathbf{H}_{[t]}^r = \sum_{i=1}^t \text{Diag}(\boldsymbol{\gamma}_{[t]}^{i \rightarrow r}) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top} \quad (3)$$

where the auxiliary vector  $\mathbf{w}_t \in \mathbb{R}^{d_k}$  and  $\mathbf{u}_t \in \mathbb{R}^{d_v}$  are computed via the following recurrence relation:

$$\mathbf{w}_{[t]}^r = \beta_{[t]}^r \left( \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) \mathbf{k}_{[t]}^r - \sum_{i=1}^{r-1} \mathbf{w}_{[t]}^i \left( \mathbf{k}_{[t]}^{i\top} \text{Diag}(\boldsymbol{\gamma}_{[t]}^{i \rightarrow r}) \mathbf{k}_{[t]}^r \right) \right) \quad (4)$$

$$\mathbf{u}_{[t]}^r = \beta_{[t]}^r \left( \mathbf{v}_{[t]}^r - \sum_{i=1}^{r-1} \mathbf{u}_{[t]}^i \left( \mathbf{k}_{[t]}^{i\top} \text{Diag}(\boldsymbol{\gamma}_{[t]}^{i \rightarrow r}) \mathbf{k}_{[t]}^r \right) \right) \quad (5)$$

**UT transform.** We apply the UT transform [46] to reduce non-matmul FLOPs, which is crucial to enable better hardware utilization during training.

$$\mathbf{M}_{[t]} = \left( \mathbf{I} + \text{StrictTril} \left( \text{Diag}(\beta_{[t]}) \left( \mathbf{\Gamma}_{[t]}^{1 \rightarrow C} \odot \mathbf{K}_{[t]} \right) \left( \frac{\mathbf{K}_{[t]}}{\mathbf{\Gamma}_{[t]}^{1 \rightarrow C}} \right)^\top \right) \right)^{-1} \text{Diag}(\beta_{[t]}) \quad (6)$$

$$\mathbf{W}_{[t]} = \mathbf{M}_{[t]} \left( \mathbf{\Gamma}_{[t]}^{1 \rightarrow C} \odot \mathbf{K}_{[t]} \right), \quad \mathbf{U}_{[t]} = \mathbf{M}_{[t]} \mathbf{V}_{[t]} \quad (7)$$

The inverse of a lower triangular matrix can be efficiently computed through an iterative row-wise approach by forward substitution in Gaussian elimination [28].

Equivalently, in matrix form, we can update the state in chunk-wise:

$$\mathbf{S}_{[t+1]} = \text{Diag}(\boldsymbol{\gamma}_{[t]}^C) \mathbf{S}_{[t]} + \left( \mathbf{\Gamma}_{[t]}^{i \rightarrow C} \odot \mathbf{K}_{[t]} \right)^\top (\mathbf{U}_{[t]} - \mathbf{W}_{[t]} \mathbf{S}_{[t]}) \in \mathbb{R}^{d_k \times d_v} \quad (8)$$During the output stage, we adopt an inter-block recurrent and intra-block parallel strategy to maximize matrix multiplication throughput, thereby fully utilizing the computational potential of Tensor Cores.

$$\mathbf{O}_{[t]} = \underbrace{\left( \mathbf{\Gamma}_{[t]}^{1 \rightarrow C} \odot \mathbf{Q}_{[t]} \right) \mathbf{S}_{[t]}}_{\text{inter chunk}} + \underbrace{\text{Tril} \left( \left( \mathbf{\Gamma}_{[t]}^{1 \rightarrow C} \odot \mathbf{Q}_{[t]} \right) \left( \frac{\mathbf{K}_{[t]}}{\mathbf{\Gamma}_{[t]}^{1 \rightarrow C}} \right)^{\top} \right)}_{\text{intra chunk}} \underbrace{\left( \mathbf{U}_{[t]} - \mathbf{W}_{[t]} \mathbf{S}_{[t]} \right)}_{\text{"pseudo"-value term}} \in \mathbb{R}^{C \times d_v} \quad (9)$$

### 3.2 Efficiency Analysis

In terms of representational capacity, KDA aligns with the generalized DPLR formulation, i.e.,  $\mathbf{S}_t = (\mathbf{D} - \mathbf{a}_t \mathbf{b}_t^{\top}) \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^{\top}$ , both exhibiting fine-grained decay behavior. However, such fine-grained decay introduces numerical precision issues during division operations (e.g., the intra-chunk computation in Eq. 9). To address this, prior work such as GLA [114] performs computations in the logarithmic domain and introduces secondary chunking in full precision. This approach, however, prevents full utilization of half-precision matrix multiplications and significantly reduces operator speed. By binding both variables  $\mathbf{a}$  and  $\mathbf{b}$  to  $\mathbf{k}$ , KDA effectively alleviates this bottleneck—reducing the number of second-level chunk matrix computations from four to two, and further eliminating three additional matrix multiplications. As a result, the operator efficiency of KDA improves by roughly 100% compared to the DPLR formulation. A detailed analysis is provided in §6.2.

Figure 2: Execution time of kernels for varying input lengths, with a uniform batch size of 1 and 16 heads.

## 4 The Kimi Linear Model Architecture

The main backbone of our model architecture follows Moonlight [62]. In addition to fine-grained gating, we also leverage several components to further improve the expressiveness of Kimi Linear. The overall Kimi Linear architecture is shown in Figure 3.

**Neural Parameterization** Let  $\mathbf{x}_t \in \mathbb{R}^d$  be the  $t$ -th token input representation, the input to KDA for each head  $h$  is computed as follows

$$\begin{aligned} \mathbf{q}_t^h, \mathbf{k}_t^h &= \text{L2Norm}(\text{Swish}(\text{ShortConv}(\mathbf{W}_{q/k}^h \mathbf{x}_t))) \in \mathbb{R}^{d_k} \\ \mathbf{v}_t^h &= \text{Swish}(\text{ShortConv}(\mathbf{W}_v^h \mathbf{x}_t)) \in \mathbb{R}^{d_v} \\ \alpha_t^h &= f(\mathbf{W}_\alpha^\top \mathbf{W}_\alpha^\downarrow \mathbf{x}_t) \in [0, 1]^{d_k} \\ \beta_t^h &= \text{Sigmoid}(\mathbf{W}_\beta^h \mathbf{x}_t) \in [0, 1] \end{aligned}$$

where  $d_k, d_v$  represent the key and value head dimensions, which are set to 128 for all experiments. For  $\mathbf{q}, \mathbf{k}, \mathbf{v}$ , we apply a ShortConv followed by a Swish activation, following [111]. The  $\mathbf{q}$  and  $\mathbf{k}$  representations are further normalized using L2Norm to ensure eigenvalues stability, as suggested by [112]. The per-channel decay  $\alpha_t^h$  is parameterized via a low-rank projection ( $\mathbf{W}_\alpha^\downarrow$  and  $\mathbf{W}_\alpha^\top$  with rank equal to the head dimension) and a decay function  $f(\cdot)$  similar to thoseFigure 3: Illustration of our Kimi Linear model architecture, which consists of a stack of blocks containing a token mixing layer followed by a MoE channel-mixing layer. Specifically, we interleave  $N$  KDA layers with one MLA layer for token mixing, where  $N$  is set to 3 in our implementation.

used in GDN and Mamba [111, 16]. Before the output projection through  $\mathbf{W}_o \in \mathbb{R}^{d \times d}$ , we use a head-wise RMSNorm [122] and a data-dependent gating mechanism [79] parameterized as:

$$\mathbf{o}_t = \mathbf{W}_o \left( \text{Sigmoid} \left( \mathbf{W}_g^\uparrow \mathbf{W}_g^\downarrow \mathbf{x}_t \right) \odot \text{RMSNorm} \left( \text{KDA} \left( \mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, \boldsymbol{\alpha}_t, \beta_t \right) \right) \right) \quad (10)$$

Here, the output gate adopts a low-rank parameterization similar to the forget gate, to ensure a fair parameter comparison, while maintaining performance comparable to full-rank gating and alleviating the Attention Sink [79]. The choice of nonlinear activation function is further discussed in §5.2.

**Hybrid model architecture** Long-context retrieval remains the primary bottleneck for pure linear attention, we therefore hybridize KDA with a small number of full global-attention (Full MLA) layers [19]. For Kimi Linear, we chose a layerwise approach (alternating entire layers) over a headwise one (mixing heads within layers) for its superior infrastructure simplicity and training stability. Empirically, a uniform 3:1 ratio, i.e., repeating 3 KDA layers to 1 full MLA layer, provided the best quality–throughput trade-off. We discuss other hybridization strategies in §7.2.

**No Position Encoding (NoPE) for MLA Layers.** In Kimi Linear, we apply NoPE to all full attention (MLA) layers. This design delegates the entire responsibility for encoding positional information and recency bias (see §6.1) to the KDA layers. KDA is thus established as the primary position-aware operator, fulfilling a role analogous to, or arguably stronger than, auxiliary components like short convolutions [3] or SWA [76]. Our findings align with prior results [110, 7, 19], who similarly demonstrated that complementing global NoPE attention with a dedicated position-aware mechanism yields competitive long-context performance.Figure 4: Results on synthetic tasks: palindrome, multi query associative recall, and the state tracking.

We note that NoPE offers practical advantages, particularly for MLA. First, NoPE enables their conversion to the highly-efficient pure Multi-Query Attention (MQA) during inference. Second, it simplifies long-context training, as it obviates the need for RoPE parameter adjustments, such as frequency base tuning or methods like YaRN [72].

## 5 Experiments

### 5.1 Synthetic tests

We start by evaluating KDA against other competing linear attention methods on three synthetic tasks, serving as benchmark tests for long-context performance. Across all experiments, we adopt a consistent model configuration of 2 layers with 2 attention heads, each having a head dimension of 128. For each task, we train the model for at most 20,000 steps with a grid search over learning rates in  $\{5 \times 10^{-5}, 1 \times 10^{-4}, 5 \times 10^{-4}, 1 \times 10^{-3}\}$ . We then present the best-performing training accuracy curves. Specifically, we compare two scenarios: (1) the performance of different tasks as training length increases from 256 to 2,048 tokens, measuring the peak accuracy; and (2) the convergence speed of KDA, GDN, and Mamba2 with a fixed context length of 1,024 tokens.

**Palindrome** Palindrome requires the model to reproduce a given sequence of random tokens in reverse order. As illustrated in Table 5.1, given an input like “O G R S U N E”, the model must generate its exact reversal. Such copying tasks are known to be difficult for linear attention models [45], as they struggle to precisely retrieve the entire history from a compressed, fixed-size memory state.

<table border="0">
<tr>
<td><b>Input</b></td>
<td>O</td><td>G</td><td>R</td><td>S</td><td>U</td><td>N</td><td>E</td><td>&lt;SEP&gt;</td><td>E</td><td>N</td><td>U</td><td>S</td><td>R</td><td>G</td><td>O</td>
</tr>
<tr>
<td><b>Output</b></td>
<td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>N</td><td>U</td><td>S</td><td>R</td><td>G</td><td>O</td><td>φ</td>
</tr>
</table>

**Multi Query Associative Recall (MQAR)** MQAR assesses the model’s ability to retrieve values associated with multiple queries that appear at various positions within the context. For instance, as shown in Table 5.1, the model is asked to recall 0 for the query B and 5 for G. This task is known to be highly correlated with language modeling performance [5].

<table border="0">
<tr>
<td><b>Input</b></td>
<td>A</td><td>1</td><td>C</td><td>3</td><td>B</td><td>0</td><td>M</td><td>8</td><td>G</td><td>5</td><td>E</td><td>4</td><td>&lt;SEP&gt;</td><td>B</td><td>G</td>
</tr>
<tr>
<td><b>Output</b></td>
<td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>φ</td><td>0</td><td>5</td>
</tr>
</table>Table 1: Ablation study on the hybrid ratio of KDA to MLA attention and other key components. We list the training and validation perplexities (lower is better) for comparison. The best-performing model, used in our final experiments, is highlighted in gray.

<table border="1">
<thead>
<tr>
<th></th>
<th>Training PPL (<math>\downarrow</math>)</th>
<th>Validation PPL (<math>\downarrow</math>)</th>
</tr>
</thead>
<tbody>
<tr>
<td>3:1</td>
<td><b>9.23</b></td>
<td><b>5.65</b></td>
</tr>
<tr>
<td>0:1</td>
<td>9.45</td>
<td>5.77</td>
</tr>
<tr>
<td>Hybrid ratio</td>
<td></td>
<td></td>
</tr>
<tr>
<td>1:1</td>
<td>9.29</td>
<td>5.66</td>
</tr>
<tr>
<td>7:1</td>
<td>9.23</td>
<td>5.70</td>
</tr>
<tr>
<td>15:1</td>
<td>9.34</td>
<td>5.82</td>
</tr>
<tr>
<td>w/o output gate</td>
<td>9.25</td>
<td>5.67</td>
</tr>
<tr>
<td>w/ swish output gate</td>
<td>9.43</td>
<td>5.81</td>
</tr>
<tr>
<td>w/o convolution layer</td>
<td>9.29</td>
<td>5.70</td>
</tr>
</tbody>
</table>

**Stack** We assess the state tracking capabilities [27] of each candidate by simulating the standard LIFO (Last In First Out) stack operations. Our setup involves 64 independent stacks, each identified by a unique ID. The model processes a sequence of two operations: 1) PUSH: an action like “ $\langle \text{PUSH} \rangle 1 G$ ” adds the element  $G$  to stack  $1$ ; 2) POP: an action like “ $\langle \text{POP} \rangle 0 E$ ” requires the model to predict the element  $E$  most recently pushed onto stack  $0$ . The objective is to accurately track the states of all stacks and predict the correct element upon each pop request.

Figure 4 shows the final results. Across all tasks, KDA consistently achieves the highest accuracy as the sequence length increases from 256 to 2,048 tokens. In particular, on the Palindrome and recall-intensive MQAR tasks, KDA converges significantly faster than GDN. This confirms the benefits of our fine-grained decay, which enables the model to selectively forget irrelevant information while preserving crucial memories more precisely. We also observe that Mamba2 [16], a typical linear attention that uses only multiplicative decay and lacks a delta rule, fails on all tasks in our model settings.

## 5.2 Ablation on Key Components of Kimi Linear

We conducted a series of ablation studies by directly comparing different models to the first-scale scaling law model, i.e., 16 heads, 16 layers. All models were trained with the same FLOPs budget and hyperparameters for a fair comparison. We report the training and validation perplexities (PPLs) in Table 1. The validation PPL is calculated on a high-quality dataset whose distribution differs significantly from the pre-training corpus, emphasizing generalization under distribution shift, and thus the differences in training and validation perplexities.

**Output gate** We compare our default Sigmoid output gate against two variants: one with no gating and another with swish gating. The results show that removing the gate degrades performance. Moreover, the swish gate adopted by [111] performs substantially worse than Sigmoid. Our observation is consistent with [79], who also conclude that Sigmoid gating offers superior performance. So we adopt Sigmoid across all of our experiments, including GDN-H.

**Convolution Layer** Lightweight depthwise convolutions with a small kernel size (e.g., 4) can be effective at capturing local token dependencies [3] and are widely adopted by many recent architectures [16, 5, 112]. We validate its efficacy in Table 1, demonstrating that convolutional layers continue to play a non-negligible role in hybrid models.

**Hybrid ratio** We performed an ablation study to determine the optimal hybrid ratio of KDA linear attention layers to MLA full attention layers. Among the configurations tested, the 3:1 ratio (3 KDA layers for every 1 MLA layer) yielded the best results, achieving the lowest training and validation losses. We observed clear trade-offs with other ratios: a higher ratio (e.g., 7:1) produced a comparable training loss but led to significantly worse validation performance, while a lower ratio (e.g., 1:1) maintained a similar validation loss but at the cost of increased inference overhead. Furthermore, the pure full-attention baseline (0:1) performed poorly. Thus, the 3:1 configuration offers the most effective balance between model performance and computational efficiency.

**NoPE vs. RoPE** As shown in Table 5, the Kimi Linear consistently excels on long-context evaluations, whereas Kimi Linear (RoPE) attains similar scores on short-context tasks. We posit that this divergence arises from how positional bias is distributed across depth. In Kimi Linear (RoPE), the global attention layer carries a strong, explicit relative positional signal, while the linear attention (e.g., GDN) contributes a weaker, implicit positional inductive bias. This mismatch yields an overemphasis on short-range order in the global layer, which benefits short contexts but makes the model less flexible when adapting mid-training to extended contexts. By contrast, Kimi Linear induces a moreTable 2: Model configurations and hyperparameters for scaling law experiments.

<table border="1">
<thead>
<tr>
<th># Act. Params.<sup>†</sup></th>
<th>Head</th>
<th>Layer</th>
<th>Hidden</th>
<th>Tokens</th>
<th>lr</th>
<th>batch size<sup>‡</sup></th>
</tr>
</thead>
<tbody>
<tr>
<td>653M</td>
<td>16</td>
<td>16</td>
<td>1216</td>
<td>38.8B</td>
<td><math>2.006 \times 10^{-3}</math></td>
<td>336</td>
</tr>
<tr>
<td>878M</td>
<td>18</td>
<td>18</td>
<td>1376</td>
<td>59.8B</td>
<td><math>1.790 \times 10^{-3}</math></td>
<td>432</td>
</tr>
<tr>
<td>1.1B</td>
<td>20</td>
<td>20</td>
<td>1536</td>
<td>85.2B</td>
<td><math>1.617 \times 10^{-3}</math></td>
<td>512</td>
</tr>
<tr>
<td>1.4B</td>
<td>22</td>
<td>22</td>
<td>1632</td>
<td>102.5B</td>
<td><math>1.486 \times 10^{-3}</math></td>
<td>576</td>
</tr>
<tr>
<td>1.7B</td>
<td>24</td>
<td>24</td>
<td>1776</td>
<td>128.0B</td>
<td><math>1.371 \times 10^{-3}</math></td>
<td>640</td>
</tr>
</tbody>
</table>

<sup>†</sup> Denotes the number of activated parameters in our MoE models, excluding embeddings.

<sup>‡</sup> All models were trained with a context length of 4,096.

Figure 5: The fitted scaling law curves for MLA and Kimi Linear.

balanced positional bias across layers, which improves robustness and extrapolation at long ranges, leading to stronger long-context performance. Regarding long context performance, as shown in Table 5, Kimi Linear achieves the best average score across different long context benchmarks, which verifies the benefits we claim in the last section.

### 5.3 Scaling Law of Kimi Linear

We conducted scaling law experiments on a series of MoE models following the Moonlight [62] architecture. In all experiments, we activated 8 out of 64 experts and utilized the Muon optimizer [62]. Details and hyperparameters are listed in Table 2.

For MLA, following the Chinchilla scaling law methodology [37], we trained five language models of different sizes, carefully tuning their hyperparameters through grid search to ensure optimal performance for each model. For KDA, we maintained the best hybrid ratio of 3:1 as ablated in Table 1. Except for this, we adhered strictly to the MLA training configuration without any modifications. As shown in Figure 5, Kimi Linear achieves  $\sim 1.16\times$  computational efficiency compared to the MLA baselines with compute optimal training. We expect that careful hyperparameter tuning will yield superior scaling curves for KDA.

### 5.4 Experimental Setup

**Kimi Linear and baselines settings** We evaluate our Kimi Linear model against a full-attention MLA baseline and a hybrid Gated DeltaNet (GDN-H) baseline, all of which share the same architecture, parameter count, and training setup for fair comparisons. The model configuration is largely aligned with Moonlight [62], with the key distinction that MoE sparsity is increased to 32. Each model activates 8 out of 256 experts, including one shared expert, resulting in 48 billion total parameters and 3 billion active parameters per forward pass. The first layer is implemented as a dense layer without MoE, ensuring stable training. To evaluate the effectiveness of NoPE in Kimi Linear, we also introduce a hybrid KDA baseline using RoPE with the same model configuration, referred to as Kimi Linear (RoPE).**Evaluation Benchmarks** Our evaluation encompasses three primary categories of benchmarks, each designed to assess distinct capabilities of the model:

- • **Language Understanding and Reasoning:** Hellaswag [121], ARC-Challenge [14], Winogrande [83], MMLU [36], TriviaQA [47], MMLU-Redux [26], MMLU-Pro [103], GPQA-Diamond [82], BBH [94], and [105].
- • **Code Generation:** LiveCodeBench v6 <sup>4</sup>[44], EvalPlus [60].
- • **Math & Reasoning:** AIME 2025, MATH 500, HMMT 2025, PolyMath-en.
- • **Long-context:** MRCR <sup>5</sup>, RULER [38], Frames [52], HELMET-ICL [118], RepoQA [61], Long Code Arena [13] and LongBench v2 [6].
- • **Chinese Language Understanding and Reasoning:** C-Eval [43], and CMMLU [55].

**Evaluation Configurations** All models are evaluated using temperature 1.0. For benchmarks with high variance, we report the score of  $\text{Avg}@k$ . For base model, We employ perplexity-based evaluation for MMLU, MMLU-Redux, GPQA-Diamond, and C-Eval. Otherwise, generation-based evaluation is adopted. To mitigate the high variance inherent to GPQA-Diamond, we report the mean score across eight independent runs. All evaluations are conducted using our internal framework derived from LM-Harness-Evaluation [10], ensuring consistent settings across all models.

#### 5.4.1 Pre-training recipe

**Pre-training recipe** All models are pretrained using a 4,096-token context window, the MuonClip optimizer, and the WSD learning rate schedule, processing a shared total of 1.4 trillion tokens sampled from the K2 pretraining corpus [50]. The learning rate is set to  $1.1 \times 10^{-3}$ , and the global batch size is fixed at 32 million tokens. They also adopt the same annealing schedule and long-context activation phase established in Kimi K2 [50].

Our final released Kimi Linear checkpoint is pretrained using the same procedure, but with an expanded total of 5.7 trillion tokens to match the pretraining tokens of Moonlight. In addition, the final checkpoint supports a context length of up to 1 million tokens. We compare the performance of Kimi Linear@5.7T and Moonlight in Appendix D

#### 5.4.2 Post-training recipe

**SFT recipe** The SFT dataset extends the Kimi K2 [50] SFT data by incorporating additional reasoning tasks, creating a large-scale instruction-tuning dataset that spans diverse domains with a heavy emphasis on math and coding. We employ a multi-stage SFT approach, initially training the model on a broad range of diverse SFT data for general instruction-following, followed by scheduled targeted training on reasoning-intensive data to enhance the model’s reasoning capabilities.

**RL recipe** For the RL training prompt set, we primarily integrate three data sources: mathematics, code, and STEM. The main purpose of this enhancement is to boost the model’s reasoning ability. Before conducting RL, we pre-selected data that matches a moderate difficulty level for the starting checkpoint.

A known risk of RL training is the potential degeneration of general capabilities. To mitigate this, we incorporate the PTX loss [70] during RL, following the practice of K2 [50]. This involves concurrent SFT on a high-quality, distributionally diverse dataset in the RL progress. Our PTX dataset spans both reasoning and general-purpose tasks. All data mentioned above are subsets derived from the training recipe of the K2 model [50].

For the RL algorithm, we use the same algorithm as in K1.5 [95], while introducing several advanced tricks. We noticed that the precision mismatch between training and inference engines may lead to unstable RL learning. Therefore we introduce truncated importance sampling, a method that effectively mitigates the policy mismatch between rollout and training [116]. We also dynamically adjust the KL penalty and the mini batch size (*i.e.*, the number of updates per iteration) to make the RL training stable and avoid collapse of entropy [15].

### 5.5 Main results

#### 5.5.1 Kimi Linear@1.4T results

**Pretrain results** We compared our Kimi Linear model against two baselines (MLA and hybrid GDN-H) using a 1.4T pretraining corpus in Table 3. The evaluation focused on three areas: general knowledge, reasoning (math and code), and Chinese tasks. Kimi Linear consistently outperformed both baselines across almost all categories.

<sup>4</sup>Questions from 2024.8 to 2025.5

<sup>5</sup><https://huggingface.co/datasets/openai/mrcr>- • **General Knowledge:** Kimi Linear scores highest on all of the key benchmarks like BBH, MMLU and HellaSwag.
- • **Reasoning:** It leads in math (GSM8K) and most code tasks (CRUXEval). However, it scores slightly lower on EvalPlus compared to GDN-H.
- • **Chinese Tasks:** Kimi Linear achieves the top scores on CEval and CMMLU.

In summary, Kimi Linear demonstrated the strongest performance, positioning it as a strong alternative to full-attention architectures at short context pretraining.

Table 3: Performance comparison of Kimi Linear with the full-attention MLA baseline and the hybrid GDN baseline, all after the same pretraining recipe. Kimi Linear consistently outperforms both MLA and GDN-H on short-context pretrain evaluations. Best per-column results are **bolded**.

<table border="1">
<thead>
<tr>
<th></th>
<th>Type Base</th>
<th>MLA</th>
<th>GDN-H</th>
<th>Kimi Linear</th>
</tr>
</thead>
<tbody>
<tr>
<td></td>
<td>Trained Tokens</td>
<td>1.4T</td>
<td>1.4T</td>
<td>1.4T</td>
</tr>
<tr>
<td rowspan="7"><i>General</i></td>
<td>HellaSwag</td>
<td>81.7</td>
<td>82.2</td>
<td><b>82.9</b></td>
</tr>
<tr>
<td>ARC-challenge</td>
<td>64.6</td>
<td>66.5</td>
<td><b>67.3</b></td>
</tr>
<tr>
<td>Winogrande</td>
<td>78.1</td>
<td>77.9</td>
<td><b>78.6</b></td>
</tr>
<tr>
<td>BBH</td>
<td>71.6</td>
<td>70.6</td>
<td><b>72.9</b></td>
</tr>
<tr>
<td>MMLU</td>
<td>71.6</td>
<td>72.2</td>
<td><b>73.8</b></td>
</tr>
<tr>
<td>MMLU-Pro</td>
<td>47.2</td>
<td>47.9</td>
<td><b>51.0</b></td>
</tr>
<tr>
<td>TriviaQA</td>
<td>68.9</td>
<td>70.1</td>
<td><b>71.7</b></td>
</tr>
<tr>
<td rowspan="5"><i>Math &amp; Code</i></td>
<td>GSM8K</td>
<td>83.7</td>
<td>81.7</td>
<td><b>83.9</b></td>
</tr>
<tr>
<td>MATH</td>
<td><b>54.7</b></td>
<td>54.1</td>
<td><b>54.7</b></td>
</tr>
<tr>
<td>EvalPlus</td>
<td>59.5</td>
<td><b>63.1</b></td>
<td>60.2</td>
</tr>
<tr>
<td>CRUXEval-I-cot</td>
<td>51.6</td>
<td>56.0</td>
<td><b>56.6</b></td>
</tr>
<tr>
<td>CRUXEval-O-cot</td>
<td>61.5</td>
<td>58.1</td>
<td><b>62.0</b></td>
</tr>
<tr>
<td rowspan="2"><i>Chinese</i></td>
<td>CEval</td>
<td>79.3</td>
<td>79.1</td>
<td><b>79.5</b></td>
</tr>
<tr>
<td>CMMLU</td>
<td>79.5</td>
<td>80.7</td>
<td><b>80.8</b></td>
</tr>
</tbody>
</table>

Table 4: Performance comparison of Kimi Linear with the full-attention MLA baseline and the hybrid GDN baseline, all using the same SFT recipe after pretraining. Kimi Linear consistently outperforms both MLA and GDN-H on short-context instruction-tuned benchmarks. Best per-column results are **bolded**.

<table border="1">
<thead>
<tr>
<th></th>
<th>Type Instruct</th>
<th>MLA</th>
<th>GDN-H</th>
<th>Kimi Linear</th>
</tr>
</thead>
<tbody>
<tr>
<td></td>
<td>Trained Tokens</td>
<td>1.4T</td>
<td>1.4T</td>
<td>1.4T</td>
</tr>
<tr>
<td rowspan="6"><i>General</i></td>
<td>BBH</td>
<td>68.2</td>
<td>68.5</td>
<td><b>69.4</b></td>
</tr>
<tr>
<td>MMLU</td>
<td>75.7</td>
<td>75.6</td>
<td><b>77.0</b></td>
</tr>
<tr>
<td>MMLU-Pro</td>
<td>65.7</td>
<td>64.8</td>
<td><b>67.4</b></td>
</tr>
<tr>
<td>MMLU-Redux</td>
<td>79.2</td>
<td>78.7</td>
<td><b>80.3</b></td>
</tr>
<tr>
<td>GPQA-Diamond (Avg@8)</td>
<td>57.1</td>
<td>58.6</td>
<td><b>62.1</b></td>
</tr>
<tr>
<td>LiveBench (Pass@1)</td>
<td>45.7</td>
<td><b>46.4</b></td>
<td>45.2</td>
</tr>
<tr>
<td rowspan="6"><i>Math &amp; Code</i></td>
<td>AIME 2025 (Avg@64)</td>
<td>20.6</td>
<td>21.1</td>
<td><b>21.3</b></td>
</tr>
<tr>
<td>MATH500 (Acc.)</td>
<td>80.8</td>
<td><b>83.0</b></td>
<td>81.2</td>
</tr>
<tr>
<td>HMMT 2025 (Avg@32)</td>
<td>11.3</td>
<td>11.3</td>
<td><b>12.5</b></td>
</tr>
<tr>
<td>PolyMath-en (Avg@4)</td>
<td>41.3</td>
<td>41.5</td>
<td><b>43.6</b></td>
</tr>
<tr>
<td>LiveCodeBench v6 (Pass@1)</td>
<td>25.1</td>
<td>25.4</td>
<td><b>26.0</b></td>
</tr>
<tr>
<td>EvalPlus</td>
<td><b>62.6</b></td>
<td>62.5</td>
<td>61.0</td>
</tr>
</tbody>
</table>

**SFT results** Kimi Linear demonstrates strong performance across both general and math & code tasks after undergoing the same supervised fine-tuning (SFT) recipe, consistently outperforming MLA and GDN-H. In general tasks, Kimi Linear leads across the board, achieving the top scores on various MMLU benchmarks, BBH, and GPQA-Diamond. In math & code tasks, it surpasses both baselines on difficult benchmarks like AIME 2025, HMMT 2025, PolyMath-en, and LiveCodeBench. Despite some minor exceptions like MATH500 and EvalPlus, Kimi Linear shows robust superiority across the tasks, confirming its clear superiority to the other models tested (GDN-H and MLA).Table 5: Comparisons of Kimi Linear with MLA, GDN-H, and Kimi Linear (RoPE) across long-context benchmarks. The last column reports the overall average ( $\uparrow$ ). All models are trained on 1.4T tokens. Best per-column results are **bolded**.

<table border="1">
<thead>
<tr>
<th rowspan="2"></th>
<th rowspan="2">RULER</th>
<th rowspan="2">MRCR</th>
<th rowspan="2">HELMET-ICL</th>
<th rowspan="2">LongBench V2</th>
<th rowspan="2">Frames</th>
<th rowspan="2">RepoQA</th>
<th colspan="2">Long Code Arena</th>
<th rowspan="2">Avg.</th>
</tr>
<tr>
<th>Lib</th>
<th>Commit</th>
</tr>
</thead>
<tbody>
<tr>
<td>MLA</td>
<td>81.3</td>
<td>22.6</td>
<td>88.0</td>
<td><b>36.1</b></td>
<td><b>60.5</b></td>
<td>63.0</td>
<td>32.8</td>
<td><b>33.2</b></td>
<td>52.2</td>
</tr>
<tr>
<td>GDN-H</td>
<td>80.5</td>
<td>23.9</td>
<td>85.5</td>
<td>32.6</td>
<td>58.7</td>
<td>63.0</td>
<td>34.7</td>
<td>30.5</td>
<td>51.2</td>
</tr>
<tr>
<td>Kimi Linear (RoPE)</td>
<td>78.8</td>
<td>22.0</td>
<td>88.0</td>
<td>35.4</td>
<td>59.9</td>
<td>66.5</td>
<td>31.3</td>
<td>32.5</td>
<td>51.8</td>
</tr>
<tr>
<td>Kimi Linear</td>
<td><b>84.3</b></td>
<td><b>29.6</b></td>
<td><b>90.0</b></td>
<td>35.0</td>
<td>58.8</td>
<td><b>68.5</b></td>
<td><b>37.1</b></td>
<td>32.7</td>
<td><b>54.5</b></td>
</tr>
</tbody>
</table>

Figure 6: The training and test accuracy curves for Kimi Linear@1.4T and MLA@1.4T during Math RL training. Kimi Linear consistently outperforms the full attention baseline by a sizable margin during the whole RL process.

**Long Context Performance Evaluation** We evaluate the long-context performance of Kimi Linear against three baseline models—MLA, GDN-H, and Kimi Linear (RoPE)—across several benchmarks at 128k context length (see Table 5). The results highlight Kimi Linear’s clear superiority in these long-context tasks. It consistently outperformed MLA and GDN-H, achieving the highest scores on RULER (84.3) and RepoQA (68.5) by a significant margin. This pattern of outperformance held across most other tasks, except for LongBench V2 and Frames. Overall, Kimi Linear achieved the highest average score (54.5), further reinforcing its effectiveness as a leading attention architecture in long-context scenarios.

**RL results** To compare the RL convergence properties of Kimi Linear and MLA, we conduct RLVR using the in-house mathematics training set from [50], and evaluate on mathematics test sets (e.g., AIME 2025, MATH500), while keeping the algorithm and all hyperparameters identical to ensure a fair comparison of performance.

As shown in Figure 6, Kimi Linear demonstrates better efficiency compared to MLA. On the training set, even though both models start at similar points, the growth rate of training accuracy for Kimi Linear is significantly higher than that of MLA, and the gap gradually widens. On the test set, similar phenomena are observed. For example, on MATH500 and AIME2025, Kimi Linear achieves faster and better improvement compared to MLA. Overall, in reasoning-intensive long-form generation under RL, we empirically observe that Kimi Linear performs significantly better than MLA.

**Summary of overall findings** During the pretraining and SFT stages, a clear performance hierarchy was established: Kimi Linear outperformed GDN-H, which in turn outperformed MLA. However, this hierarchy shifted in long-context evaluations. While Kimi Linear maintained its top position, GDN-H’s performance declined, placing it behind MLA. Furthermore, in the RL stage, Kimi Linear also demonstrated superior performance over MLA. Overall, Kimi Linear consistently ranked as the top performer across all stages, establishing itself as a superior alternative to full attention architectures.

## 5.6 Efficiency Comparison

**Prefilling & Decoding speed** We compare the training and decoding times for full attention MLA [19], GDN-H, and Kimi Linear in Figure 7a and Figure 7b. Note that all models are based on the Kimi Linear 48B setting, with the same number of layers and attention heads. We observe that: 1) Despite incorporating a more fine-grained decay mechanism, Kimi Linear introduces negligible latency overhead compared to GDN-H during prefilling. As shown in Figure 7a, theirFigure 7: (a) The prefilling time of MLA (full attention), hybrid GDN-H and our Kimi Linear. (b) The time per output token (TPOT) for MLA, GDN-H and Kimi Linear during decoding. (We use batch size = 1 here for tests.)

performance curves are virtually indistinguishable, confirming that our method maintains high efficiency. The hybrid Kimi Linear model demonstrates a clear efficiency advantage over the MLA baseline as sequence length increases. While its performance is comparable to MLA at shorter lengths (4k–16k), it becomes significantly faster from 128k onwards. This efficiency gap widens dramatically at scale, with Kimi Linear outperforming MLA by a factor of 2.3 for 512k sequences and 2.9 for 1M sequences. As shown in Figure 1b, Kimi Linear fully demonstrates its advantages during the decoding phase. For decoding at 1M context length, Kimi Linear is 6× faster than full attention.

## 6 Discussions

### 6.1 Kimi Delta Attention as learnable position embeddings

The standard attention in transformers is by design agnostic to the sequence order of its inputs [99], thus necessitating explicit positional encodings [75, 86]. Among various methods, RoPE [88] has emerged as the *de facto* standard in modern LLMs due to its effectiveness [98, 1, 19]. The mechanism of multiplicative positional encodings like RoPE can be analyzed through a generalized attention formulation:

$$s_{t,i} = \mathbf{q}_t^\top \left( \prod_{j=i+1}^t \mathbf{R}_j \right) \mathbf{k}_i \quad (11)$$

where the position relationship between the  $t$ -th query  $\mathbf{q}_t$  and the  $i$ -th key  $\mathbf{k}_i$  is reflected by the cumulative matrix products. RoPE defines the transformation matrix  $\mathbf{R}_j$  as a block diagonal matrix composed of  $d_k/2$  2D rotation matrices  $\mathbf{R}_j^k = \begin{pmatrix} \cos(j\theta_k) & -\sin(j\theta_k) \\ \sin(j\theta_k) & \cos(j\theta_k) \end{pmatrix}$  with **per-2-dimensional** angular frequency  $\theta_k$ . Due to the properties of rotation matrices, i.e.,  $\mathbf{R}_{t-i} = \mathbf{R}_t^\top \mathbf{R}_i$ , absolute positional information  $\mathbf{R}_t$  and  $\mathbf{R}_i$  can be applied separately to  $\mathbf{q}_t$  and  $\mathbf{k}_i$ , which are then transformed into relative positional information  $t - i$  encoded as  $\prod_{j=i+1}^t \mathbf{R}_j = \begin{pmatrix} \cos((t-i)\theta_k) & -\sin((t-i)\theta_k) \\ \sin((t-i)\theta_k) & \cos((t-i)\theta_k) \end{pmatrix}$ .

Consequently, we show that linear attentions with the gated delta rule can be expressed in a comparable formulation in Eq. 12. Similar forms for other attention variants are summarized in Table 6.

$$\mathbf{o}_t = \sum_{i=1}^t \left( \mathbf{q}_t^\top \left( \prod_{j=i+1}^t \mathbf{A}_j (\mathbf{I} - \beta_j \mathbf{k}_j \mathbf{k}_j^\top) \right) \mathbf{k}_j \right) \mathbf{v}_j \quad (12)$$

From this perspective, GDN can be interpreted as a form of multiplicative positional encoding whose transition matrix is data-dependent, thereby relaxing the orthogonality constraint imposed by RoPE and can be potentially more powerful [115].<sup>6</sup> This provides a potential solution to the known extrapolation issues of RoPE, whose fixed frequencies can cause overfitting to context lengths seen during training [108, 72]. Some recent works adopt workarounds like partial RoPE

<sup>6</sup>When preserving orthogonality, absolute positional encodings can be applied independently to  $\mathbf{q}$  and  $\mathbf{k}$ , which are then automatically transformed into relative positional encodings during the attention computation [87].Table 6: An overview of attention mechanisms in their mathematically equivalent recurrent ( $\mathbf{o}_t$ ) and parallel ( $\mathbf{O}$ ) forms. We omitted the normalization term and  $\beta_t$  to achieve a more concise representation. The function  $\phi$  refers to the infinite-dimensional feature space corresponding to the exponential kernel, i.e.,  $\phi(\mathbf{q})^\top \phi(\mathbf{k}) = \exp(\mathbf{q}^\top \mathbf{k})$ .

<table border="1">
<thead>
<tr>
<th></th>
<th>Recurrent form</th>
<th>Parallel form</th>
</tr>
</thead>
<tbody>
<tr>
<td>SA [99]</td>
<td><math>\sum_{j=1}^t \exp(\mathbf{q}_t^\top \mathbf{k}_j) \mathbf{v}_j</math></td>
<td><math>(\exp(\mathbf{QK}^\top) \odot \mathbf{M}) \mathbf{v}</math></td>
</tr>
<tr>
<td>SA + RoPE [88]</td>
<td><math>\sum_{j=1}^t \exp\left(\mathbf{q}_t^\top \left(\prod_{s=j+1}^t \mathbf{R}_s\right) \mathbf{k}_j\right) \mathbf{v}_j</math></td>
<td><math>(\exp(\mathbf{R}(\mathbf{Q})\mathbf{R}(\mathbf{K})^\top) \odot \mathbf{M}) \mathbf{v}</math></td>
</tr>
<tr>
<td>LA [101]</td>
<td><math>\sum_{j=1}^t (\mathbf{q}_t^\top \mathbf{k}_j) \mathbf{v}_j</math></td>
<td><math>(\mathbf{QK}^\top \odot \mathbf{M}) \mathbf{v}</math></td>
</tr>
<tr>
<td>Mamba2 [16]</td>
<td><math>\sum_{j=1}^t \left(\mathbf{q}_t^\top \left(\prod_{s=j+1}^t \alpha_s\right) \mathbf{k}_j\right) \mathbf{v}_j</math></td>
<td><math>(\mathbf{QK}^\top \odot \mathcal{A} \odot \mathbf{M}) \mathbf{v}</math></td>
</tr>
<tr>
<td>GLA [114]</td>
<td><math>\sum_{j=1}^t \left(\mathbf{q}_t^\top \left(\prod_{s=j+1}^t \text{Diag}(\alpha_s)\right) \mathbf{k}_j\right) \mathbf{v}_j</math></td>
<td><math>((\mathbf{Q} \odot \mathbf{\Gamma}) (\frac{\mathbf{K}}{\mathbf{R}})^\top \odot \mathbf{M}) \mathbf{v}</math></td>
</tr>
<tr>
<td>DeltaNet [84]</td>
<td><math>\sum_{j=1}^t \left(\mathbf{q}_t^\top \left(\prod_{s=j+1}^t (\mathbf{I} - \mathbf{k}_s \mathbf{k}_s^\top)\right) \mathbf{k}_j\right) \mathbf{v}_j</math></td>
<td><math>(\mathbf{QK}^\top \odot \mathbf{M}) (\mathbf{I} + \mathbf{KK}^\top \odot \mathbf{M}^-)^{-1} \mathbf{v}</math></td>
</tr>
<tr>
<td>FoX [58]</td>
<td><math>\sum_{j=1}^t \exp(\mathbf{q}_t^\top \mathbf{k}_j) \left(\prod_{s=j+1}^t \alpha_s\right) \mathbf{v}_j</math></td>
<td><math>(\exp(\mathbf{QK}^\top) \odot \mathcal{A} \odot \mathbf{M}) \mathbf{v}</math></td>
</tr>
<tr>
<td>DeltaFormer [125]</td>
<td><math>\sum_{j=1}^t \left(\phi(\mathbf{q}_t)^\top \left(\prod_{s=j+1}^t (\mathbf{I} - \phi(\mathbf{k}_s) \phi(\mathbf{w}_s)^\top)\right) \phi(\mathbf{k}_j)\right) \mathbf{v}_j</math></td>
<td><math>(\exp(\mathbf{QK}^\top) \odot \mathbf{M}) (\mathbf{I} + \exp(\mathbf{WK}^\top) \odot \mathbf{M}^-)^{-1} \mathbf{v}</math></td>
</tr>
<tr>
<td>PaTH-FoX [115]</td>
<td><math>\sum_{j=1}^t \exp\left(\mathbf{q}_t^\top \left(\prod_{s=j+1}^t (\mathbf{I} - \mathbf{w}_s \mathbf{w}_s^\top)\right) \mathbf{k}_j\right) \left(\prod_{s=j+1}^t \alpha_s\right) \mathbf{v}_j</math></td>
<td><math>(\exp((\mathbf{QK}^\top \odot \mathbf{M}) (\mathbf{I} + \mathbf{WW}^\top \odot \mathbf{M}^-)^{-1}) \odot \mathcal{A} \odot \mathbf{M}) \mathbf{v}</math></td>
</tr>
<tr>
<td>GDN [111]</td>
<td><math>\sum_{j=1}^t \left(\mathbf{q}_t^\top \left(\prod_{s=j+1}^t \alpha_s (\mathbf{I} - \mathbf{k}_s \mathbf{k}_s^\top)\right) \mathbf{k}_j\right) \mathbf{v}_j</math></td>
<td><math>(\mathbf{QK}^\top \odot \mathcal{A} \odot \mathbf{M}) (\mathbf{I} + \mathbf{KK}^\top \odot \mathcal{A} \odot \mathbf{M}^-)^{-1} \mathbf{v}</math></td>
</tr>
<tr>
<td>Comba [40]</td>
<td><math>\sum_{j=1}^t \left(\mathbf{q}_t^\top \left(\prod_{s=j+1}^t (\alpha_s - \mathbf{k}_s \mathbf{k}_s^\top)\right) \mathbf{k}_j\right) \mathbf{v}_j</math></td>
<td><math>(\mathbf{QK}^\top \odot \mathcal{A} \odot \mathbf{M}) (\mathbf{I} + \mathbf{KK}^\top \odot \mathcal{A}^{i-1/j} \odot \mathbf{M}^-)^{-1} \mathbf{v}</math></td>
</tr>
<tr>
<td>RWKV7 [71]</td>
<td><math>\sum_{j=1}^t \left(\mathbf{q}_t^\top \left(\prod_{s=j+1}^t (\text{Diag}(\alpha_s) - (\mathbf{b}_s \odot \hat{\mathbf{k}}_s) \hat{\mathbf{k}}_s^\top)\right) \mathbf{k}_j\right) \mathbf{v}_j</math></td>
<td><math>((\mathbf{Q} \odot \mathbf{\Gamma}) (\frac{\mathbf{K}}{\mathbf{R}})^\top \odot \mathbf{M}) \left(\mathbf{I} + (\hat{\mathbf{K}} \odot \overset{0 \rightarrow t-1}{\mathbf{\Gamma}}) (\frac{\mathbf{K} \odot \mathbf{B}}{\mathbf{R}})^\top \odot \mathbf{M}^- \right)^{-1} \mathbf{v}</math></td>
</tr>
<tr>
<td>KDA (ours)</td>
<td><math>\sum_{j=1}^t \left(\mathbf{q}_t^\top \left(\prod_{s=j+1}^t \text{Diag}(\alpha_s) (\mathbf{I} - \mathbf{k}_s \mathbf{k}_s^\top)\right) \mathbf{k}_j\right) \mathbf{v}_j</math></td>
<td><math>((\mathbf{Q} \odot \mathbf{\Gamma}) (\frac{\mathbf{K}}{\mathbf{R}})^\top \odot \mathbf{M}) \left(\mathbf{I} + (\mathbf{K} \odot \mathbf{\Gamma}) (\frac{\mathbf{K}}{\mathbf{R}})^\top \odot \mathbf{M}^- \right)^{-1} \mathbf{v}</math></td>
</tr>
</tbody>
</table>

[7] or even forgo explicit positional encodings entirely (NoPE) [49, 76, 19]. Given that GDN serves as an analogue role to RoPE, we choose NoPE for global full attention layers (MLA) in our model, allowing positional information to be captured dynamically by our proposed KDA model.

Moreover, a key strength of RoPE is its fine-grained positional encoding, achieved by assigning different rotation frequencies to each pair of dimensions, which functions analogously to a Nonuniform Fourier Transform [7, 41] along the feature dimension. Standard GDN, however, employs a per-head scalar decay and lacks this per-dimensional diversity, which motivates us to propose KDA with a learnable channel-wise gate.

## 6.2 Relation to DPLR

(Gated) DeltaNet can be generalized to a more expressive *Diagonal-Plus-Low-Rank* (DPLR) structure, defined as  $\mathbf{D} - \mathbf{a}_t \mathbf{b}_t^\top$ . This structure was also explored in models such as S4 [30], which employed a static DPLR formulation as the state transition matrix. During computation, this matrix is typically jointly diagonalized into the complex plane, thereby restricting its expressiveness to diagonal transformations [64].

While the DPLR structure introduces richer model interactions and can potentially enhance recall through its key-value update rule, it also suffers from a notable limitation: high computational cost and poor parallelizability. These drawbacks make DPLR inherently slower in large-scale or real-time scenarios, where maintaining parameter efficiency becomes a crucial design challenge.

To address this issue, KDA introduces a constrained variant of DPLR, where Eq. 1 can be rewritten as  $\mathbf{S}_t = (\text{Diag}(\alpha_t) - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) \text{Diag}(\alpha_t) \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$  with the correspondence between the two given by:

$$\mathbf{S}_t = (\mathbf{D} - \mathbf{a}_t \mathbf{b}_t^\top) \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top, \text{ s.t., } \mathbf{D} = \text{Diag}(\alpha_t), \mathbf{a}_t = \beta_t \mathbf{k}_t, \mathbf{b}_t = \mathbf{k}_t \odot \alpha_t.$$

Furthermore, by sharing  $\alpha_t$ , we can factor it out as in Eq. 1, enabling a fine-grained multiplicative decay over  $\mathbf{S}_t$  in a manner similar to GLA [114], followed by a Householder-style transformation like DeltaNet [84, 112] for efficient```

1 def chunk_dplr(q, k, v, a, b, g, chunk_size):
2     B, H, T, K, V, BT = *q.shape, v.shape[-1], chunk_size
3     NT, S = T // BT, k.new_zeros(B, H, K, V)
4     q, k, v, a, b, g = map(lambda x: rearrange(x, 'b h (n c)
5     ↪ d -> b h n c d', c=BT), [q, k, v, a, b, g])
6     gc = g.cumsum(-2)
7     Aab, Aak, Aqb, Aqk = (torch.zeros(B, H, NT, BT, BT) for
8     ↪ _ in range(4))
9     for i in range(BT):
10         a_i, q_i, g_i = (x[:, :, :, i, None] for x in (a, q,
11         ↪ gc))
12         mask = (torch.arange(BT) <= i)[..., None]
13         s1_i = (g_i - gc).exp().where(mask, 0)
14         s2_i = (g_i - g[:, :, :, i, None] - gc).where(mask, 0)
15         Aqk[:, :, :, i, :] = (q_i * k * s1_i).sum(-1)
16         Aqb[:, :, :, i, :] = (q_i * b * s1_i).sum(-1)
17         Aab[:, :, :, i, :] = (a_i * b * s2_i).sum(-1)
18         Aak[:, :, :, i, :] = (a_i * k * s2_i).sum(-1)
19         for i in range(1, BT):
20             Aab[:, :, :, i, :] = Aab[:, :, :, i, :] + (Aab[:, :, :,
21             ↪ None] * Aab[:, :, :, i]).sum(-2)
22         Aab = Aab + torch.eye(BT)
23         u, w = Aab @ (Aak @ v), Aab @ ((gc-g).exp() * a)
24         o = torch.zeros_like(v)
25         mask = torch.triu(torch.ones(BT, BT), diagonal=1)
26         for i in range(0, NT):
27             q_i, k_i, v_i, u_i, w_i, b_i = (x[:, :, i] for x in
28             ↪ (q, k, v, u, w, b))
29             o1 = Aqk[:, :, i] @ v_i
30             o2 = Aqb[:, :, i] @ (u_i + w_i @ S)
31             o3 = (q_i * gkc[:, :, i].exp()) @ S
32             o[:, :, i] = o1 + o2 + o3
33             decay = (gc[:, :, i, -1, None] - gc[:, :, i]).exp()
34             S = S * gc[:, :, i, -1, None].exp()
35             S += (k_i * decay).transpose(-1, -2) @ v_i
36             S += (b_i * decay).transpose(-1, -2) @ (u_i + w_i @ S)
37         return o, S

```

(a) PyTorch-style pseudo code for chunkwise DPLR.

```

1 def chunk_kda(q, k, v, a, b, g, chunk_size):
2     B, H, T, K, V, BT = *q.shape, v.shape[-1], chunk_size
3     NT, S = T // BT, k.new_zeros(B, H, K, V)
4     q, k, v, g = map(lambda x: rearrange(x, 'b h (n c) ...
5     ↪ -> b h n c ...', c=BT), [q, k, v, g])
6     gc = g.cumsum(-2)
7     Aqk, Akk = (torch.zeros(B, H, NT, BT, BT) for _ in
8     ↪ range(2))
9     for i in range(BT):
10         k_i, q_i = k[:, :, :, i, None], q[:, :, :, i, None]
11         g_i = gc[:, :, :, i+1, :]
12         mask = (torch.arange(BT) <= i)[..., None]
13         s1_i = (g_i - gc).exp().where(mask, 0)
14         s2_i = (gc - g_i).exp()
15         Aqk[:, :, :, i, :] = (q_i * k * s1_i).sum(-1)
16         Akk[:, :, :, i, :] = (k_i * k * s2_i).sum(-1)
17         mask = torch.triu(torch.ones(BT, BT), diagonal=0)
18         A = -Akk.masked_fill(mask, 0)
19         for i in range(1, BT):
20             A[:, :, :, i, :] = A[:, :, :, i, :] + (A[:, :, :,
21             ↪ None] * A[:, :, :, i].clone()).sum(-2)
22         A = (A + torch.eye(BT))
23         w, u = A @ (gc.exp() * k), A @ v
24         o = torch.zeros_like(v)
25         mask = torch.triu(torch.ones(BT, BT), diagonal=1)
26         for i in range(0, NT):
27             q_i, k_i, u_i, g_i, w_i = (x[:, :, i] for x in (q, k,
28             ↪ u, gc, w))
29             o[:, :, i] = (q_i * g_i.exp()) @ S + Aqk @ (u_i - w_i @ S)
30             decay = (g_i[:, :, -1, :] - g_i).exp()
31             S = S * g_i[:, :, -1, None].exp()
32             S += (k_i * decay).transpose(-1, -2) @ v_i
33         return o, S

```

(b) PyTorch-style pseudo code for chunkwise KDA.

state updating. We provide a side-by-side comparison of the chunkwise PyTorch-style pseudocode implementations for DPLR and KDA in Listing 8a and Listing 8b. The key improvements are highlighted below:

- • Listing 8a Line 13-16 vs., Listing 8b Line 14-15 : the reciprocal of the cumulative decay term  $1/\Gamma$  in chunkwise form (Eq. 9) can introduce numerical instability. While we can resolve this issue by secondary chunking [113], it incurs additional computation and I/O overhead. By fixing  $a = b = k$  in the DPLR formulation, KDA removes the need for two secondary chunking steps, substantially reducing redundant operations and improving overall efficiency.
- • Listing 8a Line 25-27, 31-32 vs., Listing 8b Line 26, 29 : KDA further eliminates roughly three matrix multiplications during inter-chunk and output computation, leading to significant kernel-level acceleration.

We further benchmark the kernel speed in Fig. 2, showing that KDA achieves nearly  $2\times$  the speed of DPLR for sequence lengths up to 64k.

### 6.3 Complexity Analysis

**Training flops** We maintain a similar number of parameters in Kimi Linear as in the full attention MLA. The linear projection calculation remains identical to that of the global attention layer. The key distinction lies in the FLOPs associated with attention computation. For simplicity, we focus on non-variable length scenarios. Based on the implementation of the gated rule kernel, the theoretical FLOPs for a single attention head with headdim  $d_h$  and a fixed chunk size  $C = 64$  in the gated delta rule [102] (per sequence of length  $T$ ) are as follows:

$$\text{FLOPs}_{\text{KDA}}(T; C, d_h) = 6Td_h^2 + 3TCd_h + TC^2. \quad (13)$$

For full (global) attention, the dominant term per head is

$$\text{FLOPs}_{\text{Attn}}(T; d_h) = 2T^2d_h. \quad (14)$$

**Inference strategy and cost** The inference strategy in Kimi Linear employs a hybrid approach to optimize both computational and I/O efficiency. During the prefill phase, the model utilizes a FLOP-intensive chunk kernel (seeTable 7: An overview of different attention mechanisms through the lens of state updating rules and their learning objective under the TTT framework [90]. We ignore all normalizer terms and activation/kernel functions for brevity.

<table border="1">
<thead>
<tr>
<th></th>
<th>Objective <math>\mathcal{L}</math></th>
<th>Update rule <math>\mathbf{S}_t = \mathbf{S}_{t-1} - \nabla_{\mathbf{S}_{t-1}} \mathcal{L}</math></th>
</tr>
</thead>
<tbody>
<tr>
<td>LA [48]</td>
<td><math>-\langle \mathbf{S}_{t-1}^\top \mathbf{k}_t, \mathbf{v}_t \rangle</math></td>
<td><math>\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top</math></td>
</tr>
<tr>
<td>RetNet [92]</td>
<td><math>-\beta_t \langle \mathbf{S}_{t-1}^\top \mathbf{k}_t, \mathbf{v}_t \rangle + \frac{1}{2} \|\sqrt{1-\alpha} \mathbf{S}_{t-1}\|_F^2</math></td>
<td><math>\mathbf{S}_t = \alpha \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top</math></td>
</tr>
<tr>
<td>Mamba2 [16]</td>
<td><math>-\beta_t \langle \mathbf{S}_{t-1}^\top \mathbf{k}_t, \mathbf{v}_t \rangle + \frac{1}{2} \|\sqrt{1-\alpha_t} \mathbf{S}_{t-1}\|_F^2</math></td>
<td><math>\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top</math></td>
</tr>
<tr>
<td>GLA [114]</td>
<td><math>-\langle \mathbf{S}_{t-1}^\top \mathbf{k}_t, \mathbf{v}_t \rangle + \frac{1}{2} \left\| \sqrt{\text{Diag}(\mathbf{1} - \alpha_t)} \mathbf{S}_{t-1} \right\|_F^2</math></td>
<td><math>\mathbf{S}_t = \text{Diag}(\alpha_t) \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top</math></td>
</tr>
<tr>
<td>HGRN2 [77]</td>
<td><math>-\langle \mathbf{S}_{t-1}^\top (\mathbf{1} - \alpha_t), \mathbf{v}_t \rangle + \frac{1}{2} \left\| \sqrt{\text{Diag}(\mathbf{1} - \alpha_t)} \mathbf{S}_{t-1} \right\|_F^2</math></td>
<td><math>\mathbf{S}_t = \text{Diag}(\alpha_t) \mathbf{S}_{t-1} + (\mathbf{1} - \alpha_t) \mathbf{v}_t \mathbf{v}_t^\top</math></td>
</tr>
<tr>
<td>Longhorn [59]</td>
<td><math>\frac{1}{2} \|\mathbf{S}_{t-1}^\top \mathbf{k}_t - \mathbf{v}_t\|_{\text{Diag}(\beta_t)}^2</math></td>
<td><math>\mathbf{S}_t = \left( \mathbf{I} - \frac{\beta_t}{1+\beta_t \mathbf{k}_t^\top \mathbf{k}_t} \mathbf{k}_t \mathbf{k}_t^\top \right) \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top</math></td>
</tr>
<tr>
<td>Comba [40]</td>
<td><math>\frac{\beta_t}{2} \|\mathbf{S}_{t-1}^\top \mathbf{k}_t - \mathbf{v}_t\|^2 + \frac{1}{2} \|\sqrt{1-\alpha_t} \mathbf{S}_{t-1}\|_F^2</math></td>
<td><math>\mathbf{S}_t = \left( \alpha_t - \beta_t \mathbf{k}_t \mathbf{k}_t^\top \right) \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top</math></td>
</tr>
<tr>
<td>RWKV7 [71]</td>
<td><math>\frac{1}{2} \|\mathbf{S}_{t-1}^\top \tilde{\mathbf{k}}_t - \mathbf{v}_t\|^2 + \frac{1}{2} \left\| \sqrt{\text{Diag}(\mathbf{1} - \alpha_t)} \mathbf{S}_{t-1} \right\|_F^2</math></td>
<td><math>\mathbf{S}_t = \left( \text{Diag}(\alpha_t) - \left( \mathbf{b}_s \odot \hat{\mathbf{k}}_s \right) \hat{\mathbf{k}}_t^\top \right) \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top</math></td>
</tr>
<tr>
<td>GDN [111]</td>
<td><math>\frac{\beta_t}{2} \left\| \tilde{\mathbf{S}}_{t-1}^\top \mathbf{k}_t - \mathbf{v}_t \right\|^2</math></td>
<td><math>\mathbf{S}_t = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) \alpha_t \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top</math></td>
</tr>
<tr>
<td><b>KDA (ours)</b></td>
<td><math>\frac{\beta_t}{2} \left\| \tilde{\mathbf{S}}_{t-1}^\top \mathbf{k}_t - \mathbf{v}_t \right\|^2</math></td>
<td><math>\mathbf{S}_t = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) \text{Diag}(\alpha_t) \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top</math></td>
</tr>
</tbody>
</table>

For GDN and KDA, the update can be viewed as performing an Stochastic Gradient Descent (SGD) process on the decayed state  $\tilde{\mathbf{S}}$ , that is,  $\mathbf{S}_t = \tilde{\mathbf{S}}_{t-1} - \nabla_{\tilde{\mathbf{S}}_{t-1}} \mathcal{L}$ , where  $\tilde{\mathbf{S}}_{t-1}$  is decayed by scalar or fine-grained gate.

§ 3.1), while switching to the more efficient recurrent kernel (Eq. 2) for autoregressive generation. A key advantage of the Linear KDA is its ability to maintain a fixed-sized state ( $d_k \times d_v$  per head, with  $d_k = d_v = 128$ ) regardless of sequence length. For our hybrid model, as sequence length increases, the I/O-bounded decoding time approaches a maximum hybrid efficiency ratio of 3:1 compared to full attention. This trend is reflected in Fig. 7b, where Kimi Linear achieves a  $2.3\times$  speedup at a 1M token context. Additionally, by eliminating the need for a large, linear-scaling KV cache, Kimi Linear is able to reallocate memory resources to support larger batch sizes, enhancing overall throughput. In long-context scenarios (up to 1M tokens), this memory efficiency results in a theoretical decoding speedup of up to  $6.3\times$  (see Fig. 1b).

## 7 Related Works

### 7.1 Efficient Subquadratic Attention

The quadratic time complexity of the standard self-attention mechanism [99] remains a fundamental bottleneck for processing long contexts in Transformer-based models. This limitation has become increasingly critical as large language models (LLMs) are now expected to handle million-token sequences for tasks such as agentic tool use and repository-level code analysis [19, 50]. To overcome this challenge, a substantial body of research has explored more efficient attention mechanisms [91, 89], which can broadly be categorized into two main directions: (1) linear attention, and (2) sparse attention.

**Linear Attention** reformulates the quadratic attention map into kernelized feature interactions, replacing the softmax with a positive feature map so that attention can be computed through two associative matrix products [48]. This eliminates the explicit  $\mathcal{O}(T^2)$  similarity matrix and enables linear-time computation with respect to sequence length. Subsequent work strengthens the vanilla linear attention significantly through more refined memory control, shifting from data-independent “decay” [92, 78] to more adaptive, data-dependent mechanisms [29, 93], and refining the decay granularity from coarse headwise [16] to precise, channel-wise decay. GLA generalizes these approaches with diagonal, channel-wise gates that balance expressiveness and efficiency while retaining chunk-wise parallelism [113, 114]. Table 7 summarizes the corresponding update rules. Collectively, these methods cast attention as a compact recurrent memory updated with parallel prefix-scan operators and fused matrix multiplies, aligning well with modern accelerators [42].

A complementary view connects linear attention to *fast-weight* memory [84]: the state is a low-capacity associative table updated online by Hebbian-like rules [69], while slow weights amortize when to store, update, or forget [68].

In Table 7, we provide a summary of the existing efficient token mixing methods, comparing them from the perspectives of state update mechanisms and optimization objectives.From this perspective, gating and decay serve as learnable criteria that mitigate interference and stabilize optimization [90]. Despite these advances, linear attention still lags full attention on exact copying and fine-grained selection in extreme long-context retrieval. This motivates hybrid designs (interleaving linear and full attention) and more structured updates. In particular, the gated delta rule used by GDN/KDA introduces rank-1 corrective updates to the fast-weight state, improving targeted retention while remaining parallelizable at the operator level [112].

**Linear Attention with Gating Mechanism** The vanilla Linear Attention [48] is known to lack the selection mechanism inherent in softmax attention [99], falling short in expressiveness. To address this, Gated Linear Attention models have emerged as memory-efficient and parallelizable alternatives [113, 114, 29]. Instead of storing an ever-expanding KV cache, these models employ a fixed-size matrix-valued state and learnable gates to selectively retain and forget information. This design achieves expressive power comparable to softmax attention [65, 125, 64] while maintaining constant time and memory complexity during inference time. The general recurrent formulation of such models for memory update  $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$  can be expressed as:

$$\mathbf{S}_t = \mathbf{A}_t \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top, \quad \mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t. \quad (15)$$

The primary distinction among various gated linear attention mechanisms lies in the parameterization of the forget gate  $\mathbf{A}_t$ , as summarized in Table 7. For instance, RetNet [92] uses a data-independent scalar decay  $\alpha$ , and Mamba2 [16] employs a data-dependent scalar  $\alpha_t$ . Specifically, GLA [114] utilized a diagonalized fine-grained matrix  $\text{Diag}(\alpha_t) \in \mathbb{R}^{d_k \times d_k}$ , offering an effective trade-off between efficiency and performance. Other variants are displayed in Table 7.

**Sparse Attention** A separate body of work reduces the quadratic complexity of standard attention by exploiting its inherent sparsity, approximating the full attention score by performing the computation on a strategically selected subset of tokens. The central challenge lies in identifying this subset effectively without degrading model performance. Early methods often utilized efficient, training-free static patterns, such as sliding and dilated windows [20, 31, 107], or fixed patterns [120, 35], but their rigid structure often compromises model accuracy. More advanced methods determine the important positions based on the context, such as clustering [51, 106] and lightweight routing mechanisms [25, 73, 2, 9], but this dynamic selection process introduces a computational overhead that can prevent them from achieving their full theoretical speedup without dedicated kernel acceleration [21]. Some models further introduce training-free sparsification during the inference stage [107, 109].

Recent approaches to sparse attention have begun to prioritize hardware co-design, as exemplified by NSA [119, 96] and MoBA [63], which both move from token-level to chunk-level selection. In NSA, each query dynamically selects chunks based on scores produced by an MLP. The method’s efficiency relies on its use of Grouped-Query Attention (GQA) [98] with a large head count (typically a multiple of 16), a configuration specifically designed to accelerate computation through highly parallelized tensor–matrix multiplications. Similarly, MoBA performs top- $k$  chunk selection, but leverages log-sum-exp (LSE) scores computed efficiently via flash-attention kernels [17]. In contrast to NSA and MoBA, the recently proposed DeepSeek-V3.2-Exp Attention (DSA) [18] revives token-level sparsity, maintaining efficiency through a learnable full-attention indexer implemented with low-precision fp8 and a small head dimension for token selection.

**Discussion** Linear attention and sparse attention represent two distinct pathways toward efficient long-context modeling. Sparse attention tends to retrieve fine-grained historical information more effectively, but this advantage comes at the cost of storing the entire KV cache for token selection, making it less efficient than linear attention models that maintain a constant state. Moreover, sparse attention performs only information selection, and its theoretical expressive upper bound remains that of full attention. In contrast, linear attention, grounded in the principle of “compression as intelligence”, enables generalization with a fixed-size state and, when combined with the Delta learning rule, can achieve theoretically stronger expressive capacity. Although linear attentions have traditionally been criticized for weak retrieval ability, this limitation can be mitigated through state expansion [23, 34, 117, 39] or related techniques. Nevertheless, despite these advantages, linear attention remains limited by current hardware implementations and the absence of optimized inference infrastructure. Our work overcomes these limitations with Kimi Linear, a powerful model integrated with vLLM for efficient inference. Our proposed KDA delivers competitive performance compared to the full-attention baseline (Table 3) and achieves over a  $2\times$  decoding speedup at the one-million-token context (Figure 7b). Despite their distinct approaches to efficient long-context modeling, linear attention and sparse attention are not mutually exclusive. Future work could explore hybrid models that integrate the strengths of both, leveraging the compression and generalization capabilities of linear attention with the fine-grained retrieval advantages of sparse attention to further enhance model performance and efficiency.## 7.2 Hybrid Model

Despite efficiency, pure Linear Attention still struggle with precise memory retrieval and exact copying [45, 104] This deficiency hinders their adoption in industrial-scale LLMs where robust long-context recall (e.g., beyond 1M tokens) and reliable tool-use over extensive code repositories are critical [50]. Recent work shows that Linear Attention and full attention can effectively complement each other, leading to various hybrid designs.

**Intra-layer hybrid** One category of hybrid architectures is the intra-layer hybrid, which adaptively fuses the outputs of different mechanisms within each layer. A common implementation fuses outputs from heterogeneous heads within each layer, such as combining standard attention with state space models (SSMs) [22, 56]. In contrast, sequence-level approaches apply distinct mechanisms to different parts of the input. For example, some use linear attention for past context and SWA for recent tokens [123, 54, 67], while NHA [24] compresses the history with GSA [124] and combines it with local sliding window context to emulate a standard attention operation.

**Inter-layer Hybrid** A key drawback of the intra-layer hybrid is the increased system complexity and inference overhead. The heterogeneous mechanisms require separate computational paths, complicating optimizations like distributed parallelism. To mitigate this challenge, inter-layer hybrids have become a more widely adopted and practical strategy in LLMs [66, 57, 97]. This approach involves stacking distinct layer types, such as full attention and a linear alternative, in a predefined ratio. Building on this paradigm, we implement a simple yet effective strategy: interleaving linear and full attention layers at a fixed 3:1 ratio (see § 5.2 for ablations). This regular, repeating structure simplifies KV cache management and integrates seamlessly with standard optimizations. For the linear component of our hybrid, we deviate from the common practice of using Mamba2 [16]. Instead, we employ KDA, as we found it yields superior overall performance, particularly in retrieval and copying abilities.

**Discussion** Recent work indicates that hybrid models can be sensitive to adjustments in the RoPE base frequency, a vulnerability that complicates context window extension [126]. This sensitivity can hinder the model’s ability to extrapolate to longer sequences. To address this challenge, recent models have trended towards solutions that incorporate No Position Embeddings (NoPE). Falcon-H [126], for example, uses an unconventionally high base frequency (e.g.,  $b \approx 10^{11}$ ) to push its positional encoding to a near-NoPE state. Architecturally, SwanGPT [76] interleaves RoPE-based layers with NoPE-based full attention layers. Aligning with this direction, we found that hybridizing our KDA layers with NoPE full attention is also a highly effective strategy, facilitating straightforward context window extension.

## Conclusion

We introduce Kimi Linear, a hybrid linear attention architecture designed to meet the efficiency demands of agentic intelligence and test-time scaling without sacrificing quality. Central to Kimi Linear is Kimi Delta Attention (KDA), an advanced linear attention module with a channel-wise gating mechanism that enhances memory control and enables RNN-style models in hybrid architectures. By interleaving KDA with global attention in a 3:1 ratio, Kimi Linear reduces memory usage by up to 75%, while achieving up to  $6.3\times$  higher decoding throughput and outperforming full-attention baselines. Our approach provides a scalable, efficient solution for large language models, with open-source KDA kernels and pre-trained checkpoints facilitating further research.## References

- [1] Sandhini Agarwal et al. “gpt-oss-120b & gpt-oss-20b model card”. In: *arXiv preprint arXiv:2508.10925* (2025).
- [2] Joshua Ainslie et al. “Colt5: Faster long-range transformers with conditional computation”. In: *arXiv preprint arXiv:2303.09752* (2023).
- [3] Zeyuan Allen-Zhu. “Physics of Language Models: Part 4.1, Architecture Design and the Magic of Canon Layers”. In: *SSRN Electronic Journal* (May 2025). Available at SSRN: <https://ssrn.com/abstract=5240330> or <http://dx.doi.org/10.2139/ssrn.5240330>. DOI: 10.2139/ssrn.5240330.
- [4] Simran Arora et al. “Simple linear attention language models balance the recall-throughput tradeoff”. In: *Forty-first International Conference on Machine Learning*. 2024. URL: <https://openreview.net/forum?id=e93ffDcpH3>.
- [5] Simran Arora et al. *Zoology: Measuring and Improving Recall in Efficient Language Models*. 2023. arXiv: 2312.04927 [cs.CL].
- [6] Yushi Bai et al. “Longbench v2: Towards deeper understanding and reasoning on realistic long-context multi-tasks”. In: *arXiv preprint arXiv:2412.15204* (2024).
- [7] Federico Barbero et al. “Round and Round We Go! What makes Rotary Positional Encodings useful?” In: *Proceedings of ICLR*. 2025. URL: <https://openreview.net/forum?id=GtvuNrK58a>.
- [8] Ali Behrouz et al. “Atlas: Learning to optimally memorize the context at test time”. In: *arXiv preprint arXiv:2505.23735* (2025).
- [9] Amanda Bertsch et al. “Unlimiformer: Long-range transformers with unlimited length input”. In: *Advances in NeurIPS* 36 (2023), pp. 35522–35543.
- [10] Stella Biderman et al. “Lessons from the trenches on reproducible evaluation of language models”. In: *arXiv preprint arXiv:2405.14782* (2024).
- [11] Christian Bischof and Charles Van Loan. “The WY Representation for Products of Householder Matrices”. In: *SIAM Journal on Scientific and Statistical Computing* (1987), s2–s13. URL: <https://doi.org/10.1137/0908009>.
- [12] Aaron Blakeman et al. “Nemotron-h: A family of accurate and efficient hybrid mamba-transformer models”. In: *arXiv preprint arXiv:2504.03624* (2025).
- [13] Egor Bogomolov et al. “Long code arena: a set of benchmarks for long-context code models”. In: *arXiv preprint arXiv:2406.11612* (2024).
- [14] Peter Clark et al. “Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge”. In: *arXiv:1803.05457v1* (2018).
- [15] Ganqu Cui et al. “The entropy mechanism of reinforcement learning for reasoning language models”. In: *arXiv preprint arXiv:2505.22617* (2025).
- [16] Tri Dao and Albert Gu. “Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality”. In: *CoRR* abs/2405.21060 (2024). DOI: 10.48550/ARXIV.2405.21060. arXiv: 2405.21060. URL: <https://doi.org/10.48550/arXiv.2405.21060>.
- [17] Tri Dao et al. “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness”. In: *Advances in NeurIPS*. 2022, pp. 16344–16359. URL: [https://proceedings.neurips.cc/paper\\_files/paper/2022/file/67d57c32e20fd0a7a302cb81d36e40d5-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2022/file/67d57c32e20fd0a7a302cb81d36e40d5-Paper-Conference.pdf).
- [18] DeepSeek-AI. *DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention*. 2025.
- [19] DeepSeek-AI et al. *DeepSeek-V3 Technical Report*. 2025. arXiv: 2412.19437 [cs.CL]. URL: <https://arxiv.org/abs/2412.19437>.
- [20] Jiayu Ding et al. *LongNet: Scaling Transformers to 1,000,000,000 Tokens*. 2023. arXiv: 2307.02486 [cs.CL]. URL: <https://arxiv.org/abs/2307.02486>.
- [21] Juechu Dong et al. *Flex Attention: A Programming Model for Generating Optimized Attention Kernels*. 2024. arXiv: 2412.05496 [cs.LG]. URL: <https://arxiv.org/abs/2412.05496>.
- [22] Xin Dong et al. *Hymba: A Hybrid-head Architecture for Small Language Models*. 2024. arXiv: 2411.13676 [cs.CL]. URL: <https://arxiv.org/abs/2411.13676>.
- [23] Jusen Du et al. “Mom: Linear sequence modeling with mixture-of-memories”. In: *arXiv preprint arXiv:2502.13685* (2025).
- [24] Jusen Du et al. “Native Hybrid Attention for Efficient Sequence Modeling”. In: *arXiv preprint arXiv:2510.07019* (2025).
- [25] Tianyu Fu et al. “Moa: Mixture of sparse attention for automatic large language model compression”. In: *arXiv preprint arXiv:2406.14909* (2024).- [26] Aryo Pradipta Gema et al. “Are we done with mmlu?” In: *arXiv preprint arXiv:2406.04127* (2024).
- [27] Riccardo Grazzi et al. “Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues”. In: *Proceedings of ICLR*. 2025. URL: <https://openreview.net/forum?id=UvTo3tVBk2>.
- [28] Joseph F. Grcar. “How ordinary elimination became Gaussian elimination”. In: *Historia Mathematica* 38.2 (May 2011), pp. 163–218. ISSN: 0315-0860. DOI: [10.1016/j.hm.2010.06.003](https://doi.org/10.1016/j.hm.2010.06.003). URL: <http://dx.doi.org/10.1016/j.hm.2010.06.003>.
- [29] Albert Gu and Tri Dao. *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. 2023. arXiv: [2312.00752](https://arxiv.org/abs/2312.00752) [cs.LG].
- [30] Albert Gu, Karan Goel, and Christopher Ré. *Efficiently Modeling Long Sequences with Structured State Spaces*. 2022. arXiv: [2111.00396](https://arxiv.org/abs/2111.00396) [cs.LG].
- [31] Xiangming Gu et al. *When Attention Sink Emerges in Language Models: An Empirical View*. 2025. arXiv: [2410.10781](https://arxiv.org/abs/2410.10781) [cs.CL]. URL: <https://arxiv.org/abs/2410.10781>.
- [32] Yuxian Gu et al. *Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search*. 2025. arXiv: [2508.15884](https://arxiv.org/abs/2508.15884) [cs.CL]. URL: <https://arxiv.org/abs/2508.15884>.
- [33] Daya Guo et al. “DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning”. In: *Nature* 645.8081 (2025), pp. 633–638.
- [34] Han Guo et al. “Log-linear attention”. In: *arXiv preprint arXiv:2506.04761* (2025).
- [35] Qipeng Guo et al. “Star-transformer”. In: *arXiv preprint arXiv:1902.09113* (2019).
- [36] Dan Hendrycks et al. *Measuring Massive Multitask Language Understanding*. 2021. arXiv: [2009.03300](https://arxiv.org/abs/2009.03300) [cs.CY]. URL: <https://arxiv.org/abs/2009.03300>.
- [37] Jordan Hoffmann et al. *Training Compute-Optimal Large Language Models*. 2022. arXiv: [2203.15556](https://arxiv.org/abs/2203.15556) [cs.CL]. URL: <https://arxiv.org/abs/2203.15556>.
- [38] Cheng-Ping Hsieh et al. “RULER: What’s the Real Context Size of Your Long-Context Language Models?” In: *arXiv preprint arXiv:2404.06654* (2024).
- [39] Jiaxi Hu et al. “Attractor memory for long-term time series forecasting: A chaos perspective”. In: *Advances in NeurIPS* 37 (2024), pp. 20786–20818.
- [40] Jiaxi Hu et al. “Comba: Improving Nonlinear RNNs with Closed-loop Control”. In: *arXiv preprint arXiv:2506.02475* (2025).
- [41] Ermo Hua et al. “Fourier Position Embedding: Enhancing Attention’s Periodic Extension for Length Generalization”. In: *arXiv preprint arXiv:2412.17739* (2024).
- [42] Weizhe Hua et al. “Transformer Quality in Linear Time”. In: *Proceedings of ICML*. Ed. by Kamalika Chaudhuri et al. PMLR, 2022, pp. 9099–9117. URL: <https://proceedings.mlr.press/v162/hua22a.html>.
- [43] Yuzhen Huang et al. “C-eval: A multi-level multi-discipline chinese evaluation suite for foundation models”. In: *Advances in NeurIPS* 36 (2023), pp. 62991–63010.
- [44] Naman Jain et al. “Livecodebench: Holistic and contamination free evaluation of large language models for code”. In: *arXiv preprint arXiv:2403.07974* (2024).
- [45] Samy Jelassi et al. *Repeat After Me: Transformers are Better than State Space Models at Copying*. 2024. arXiv: [2402.01032](https://arxiv.org/abs/2402.01032) [cs.LG].
- [46] Thierry Joffrain et al. “Accumulating Householder transformations, revisited”. In: (2006), pp. 169–179. URL: <https://doi.org/10.1145/1141885.1141886>.
- [47] Mandar Joshi et al. “Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension”. In: *arXiv preprint arXiv:1705.03551* (2017).
- [48] Angelos Katharopoulos et al. “Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention”. In: *Proceedings of ICML*. Ed. by Hal Daumé III and Aarti Singh. PMLR, 2020, pp. 5156–5165. URL: <https://proceedings.mlr.press/v119/katharopoulos20a.html>.
- [49] Amirhossein Kazemnejad et al. “The impact of positional encoding on length generalization in transformers”. In: *Advances in NeurIPS* 36 (2023), pp. 24892–24928.
- [50] Team Kimi et al. “Kimi k2: Open agentic intelligence”. In: *arXiv preprint arXiv:2507.20534* (2025).
- [51] Nikita Kitaev, Łukasz Kaiser, and Anselm Levsikaya. “Reformer: The efficient transformer”. In: *arXiv preprint arXiv:2001.04451* (2020).
- [52] Satyapriya Krishna et al. “Fact, fetch, and reason: A unified evaluation of retrieval-augmented generation”. In: *arXiv preprint arXiv:2409.12941* (2024).
- [53] Hanyu Lai et al. “A Survey of Post-Training Scaling in Large Language Models”. In: *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 2025, pp. 2771–2791.- [54] Disen Lan et al. “Liger: Linearizing Large Language Models to Gated Recurrent Structures”. In: *arXiv preprint arXiv:2503.01496* (2025).
- [55] Haonan Li et al. “CMMLU: Measuring massive multitask language understanding in Chinese”. In: *Findings of the Association for Computational Linguistics: ACL 2024*. Ed. by Lun-Wei Ku, Andre Martins, and Vivek Srikumar. Bangkok, Thailand: Association for Computational Linguistics, Aug. 2024, pp. 11260–11285. DOI: [10.18653/v1/2024.findings-acl.671](https://doi.org/10.18653/v1/2024.findings-acl.671). URL: <https://aclanthology.org/2024.findings-acl.671/>.
- [56] Yixing Li et al. “Transmamba: Flexibly switching between transformer and mamba”. In: *arXiv preprint arXiv:2503.24067* (2025).
- [57] Opher Lieber et al. *Jamba: A Hybrid Transformer-Mamba Language Model*. 2024. arXiv: [2403.19887](https://arxiv.org/abs/2403.19887) [cs.CL].
- [58] Zhixuan Lin et al. “Forgetting transformer: Softmax attention with a forget gate”. In: *arXiv preprint arXiv:2503.02130* (2025).
- [59] Bo Liu et al. “Longhorn: State Space Models are Amortized Online Learners”. In: *ArXiv abs/2407.14207* (2024). URL: <https://api.semanticscholar.org/CorpusID:271310065>.
- [60] Jiawei Liu et al. “Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation”. In: *Thirty-seventh Conference on NeurIPS*. 2023. URL: <https://openreview.net/forum?id=1qv610Cu7>.
- [61] Jiawei Liu et al. “Repoqa: Evaluating long context code understanding”. In: *arXiv preprint arXiv:2406.06025* (2024).
- [62] Jingyuan Liu et al. *Muon is Scalable for LLM Training*. 2025. arXiv: [2502.16982](https://arxiv.org/abs/2502.16982) [cs.LG]. URL: <https://arxiv.org/abs/2502.16982>.
- [63] Enzhe Lu et al. *MoBA: Mixture of Block Attention for Long-Context LLMs*. 2025. arXiv: [2502.13189](https://arxiv.org/abs/2502.13189) [cs.LG]. URL: <https://arxiv.org/abs/2502.13189>.
- [64] William Merrill, Jackson Petty, and Ashish Sabharwal. “The illusion of state in state-space models”. In: *arXiv preprint arXiv:2404.08819* (2024).
- [65] William Merrill and Ashish Sabharwal. “The Parallelism Tradeoff: Limitations of Log-Precision Transformers”. In: *Transactions of the Association for Computational Linguistics* 11 (2023), pp. 531–545. DOI: [10.1162/tacl\\_a\\_00562](https://doi.org/10.1162/tacl_a_00562). URL: <https://aclanthology.org/2023.tacl-1.31/>.
- [66] MiniMax et al. *MiniMax-01: Scaling Foundation Models with Lightning Attention*. 2025. arXiv: [2501.08313](https://arxiv.org/abs/2501.08313) [cs.CL].
- [67] Tsendsuren Munkhdalai, Manaal Faruqui, and Siddharth Gopal. *Leave No Context Behind: Efficient Infinite Context Transformers with Infinitesimal Attention*. 2024. arXiv: [2404.07143](https://arxiv.org/abs/2404.07143) [cs.CL].
- [68] Tsendsuren Munkhdalai and Adam Trischler. *Metalearning with Hebbian Fast Weights*. 2018. arXiv: [1807.05076](https://arxiv.org/abs/1807.05076) [cs.NE]. URL: <https://arxiv.org/abs/1807.05076>.
- [69] Tsendsuren Munkhdalai et al. “Metalearned Neural Memory”. In: *ArXiv abs/1907.09720* (2019). URL: <https://api.semanticscholar.org/CorpusID:198179407>.
- [70] Long Ouyang et al. “Training language models to follow instructions with human feedback”. In: *Advances in NeurIPS* 35 (2022), pp. 27730–27744.
- [71] Bo Peng et al. *RWKV-7 “Goose” with Expressive Dynamic State Evolution*. 2025. arXiv: [2503.14456](https://arxiv.org/abs/2503.14456) [cs.CL].
- [72] Bowen Peng et al. “Yarn: Efficient context window extension of large language models”. In: *arXiv preprint arXiv:2309.00071* (2023).
- [73] Piotr Piękos, Róbert Csordás, and Jürgen Schmidhuber. “Mixture of Sparse Attention: Content-Based Learnable Sparse Attention via Expert-Choice Routing”. In: *arXiv preprint arXiv:2505.00315* (2025).
- [74] Aske Plaat et al. “Reasoning with large language models, a survey”. In: *CoRR* (2024).
- [75] Ofir Press, Noah Smith, and Mike Lewis. “Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation”. In: *Proceedings of ICLR*. 2022. URL: <https://openreview.net/forum?id=R8sQPpGCv0>.
- [76] Krishna C. Puvvada et al. *SWAN-GPT: An Efficient and Scalable Approach for Long-Context Language Modeling*. 2025. arXiv: [2504.08719](https://arxiv.org/abs/2504.08719) [cs.CL].
- [77] Zhen Qin et al. *HGRN2: Gated Linear RNNs with State Expansion*. 2024. arXiv: [2404.07904](https://arxiv.org/abs/2404.07904) [cs.CL].
- [78] Zhen Qin et al. *TransNormerLLM: A Faster and Better Large Language Model with Improved TransNormer*. 2024. arXiv: [2307.14995](https://arxiv.org/abs/2307.14995) [cs.CL].
- [79] Zihan Qiu et al. *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free*. 2025. arXiv: [2505.06708](https://arxiv.org/abs/2505.06708) [cs.CL].- [80] Xiaoye Qu et al. “A survey of efficient reasoning for large reasoning models: Language, modality, and beyond”. In: *arXiv preprint arXiv:2503.21614* (2025).
- [81] Qwen Team. *Qwen3-Next: Towards Ultimate Training & Inference Efficiency*. Accessed: 2025-10-27. Sept. 2025.
- [82] David Rein et al. “Gpqa: A graduate-level google-proof q&a benchmark”. In: *First Conference on Language Modeling*. 2024.
- [83] Keisuke Sakaguchi et al. *WinoGrande: An Adversarial Winograd Schema Challenge at Scale*. 2019. arXiv: [1907.10641](#) [cs.CL]. URL: <https://arxiv.org/abs/1907.10641>.
- [84] Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. “Linear Transformers Are Secretly Fast Weight Programmers”. In: *Proceedings of ICML*. Ed. by Marina Meila and Tong Zhang. PMLR, 2021, pp. 9355–9366. URL: <https://proceedings.mlr.press/v139/schlag21a.html>.
- [85] Imanol Schlag, Tsendsuren Munkhdalai, and Jürgen Schmidhuber. *Learning Associative Inference Using Fast Weight Memory*. 2021. arXiv: [2011.07831](#) [cs.LG]. URL: <https://arxiv.org/abs/2011.07831>.
- [86] Peter Shaw, Jakob Uszkoreit, and Ashish Vaswani. *Self-Attention with Relative Position Representations*. 2018. arXiv: [1803.02155](#) [cs.CL].
- [87] Jianlin Su. *Linear Attention: A Brief History of Imitation, Innovation, and Feedback*. June 2025. URL: <https://kexue.fm/archives/11033>.
- [88] Jianlin Su et al. “Roformer: Enhanced transformer with rotary position embedding”. In: *Neurocomputing* 568 (2024), p. 127063.
- [89] Weigao Sun et al. *Speed Always Wins: A Survey on Efficient Architectures for Large Language Models*. 2025. arXiv: [2508.09834](#) [cs.CL]. URL: <https://arxiv.org/abs/2508.09834>.
- [90] Yu Sun et al. “Learning to (Learn at Test Time): RNNs with Expressive Hidden States”. In: *ArXiv* abs/2407.04620 (2024). URL: <https://api.semanticscholar.org/CorpusID:271039606>.
- [91] Yutao Sun et al. “Efficient attention mechanisms for large language models: A survey”. In: *arXiv preprint arXiv:2507.19595* (2025).
- [92] Yutao Sun et al. *Retentive Network: A Successor to Transformer for Large Language Models*. 2023. arXiv: [2307.08621](#) [cs.CL].
- [93] Yutao Sun et al. *You Only Cache Once: Decoder-Decoder Architectures for Language Models*. 2024. arXiv: [2405.05254](#) [cs.CL]. URL: <https://arxiv.org/abs/2405.05254>.
- [94] Mirac Suzgun et al. “Challenging big-bench tasks and whether chain-of-thought can solve them”. In: *arXiv preprint arXiv:2210.09261* (2022).
- [95] Kimi Team et al. *Kimi k1.5: Scaling Reinforcement Learning with LLMs*. 2025. arXiv: [2501.12599](#) [cs.AI]. URL: <https://arxiv.org/abs/2501.12599>.
- [96] MiniCPM Team et al. *MiniCPM4: Ultra-Efficient LLMs on End Devices*. 2025. arXiv: [2506.07900](#) [cs.CL]. URL: <https://arxiv.org/abs/2506.07900>.
- [97] Tencent Hunyuan Team et al. “Hunyuan-turbos: Advancing large language models through mamba-transformer synergy and adaptive chain-of-thought”. In: *arXiv preprint arXiv:2505.15431* (2025).
- [98] Hugo Touvron et al. *LLaMA: Open and Efficient Foundation Language Models*. 2023. arXiv: [2302.13971](#) [cs.CL].
- [99] Ashish Vaswani et al. “Attention is All you Need”. In: *Advances in NeurIPS*. Ed. by I. Guyon et al. Curran Associates, Inc., 2017. URL: [https://proceedings.neurips.cc/paper\\_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf).
- [100] Roger Waleffe et al. *An Empirical Study of Mamba-based Language Models*. 2024. arXiv: [2406.07887](#) [cs.LG]. URL: <https://arxiv.org/abs/2406.07887>.
- [101] Sinong Wang et al. *Linformer: Self-Attention with Linear Complexity*. 2020. arXiv: [2006.04768](#) [cs.LG].
- [102] Yaoyu Wang. *Understanding DeltaNet from the Perspective of Inference Frameworks*. May 2025. URL: <https://yywangcs.notion.site/DeltaNet-1fefc9f5d80580a496f8eb406a496f09>.
- [103] Yubo Wang et al. “Mmlu-pro: A more robust and challenging multi-task language understanding benchmark”. In: *Advances in NeurIPS* 37 (2024), pp. 95266–95290.
- [104] Kaiyue Wen, Xingyu Dang, and Kaifeng Lyu. “Rnns are not transformers (yet): The key bottleneck on in-context retrieval”. In: *arXiv preprint arXiv:2402.18510* (2024).
- [105] Colin White et al. “Livebench: A challenging, contamination-free llm benchmark”. In: *arXiv preprint arXiv:2406.19314* 4 (2024).
- [106] Yuhuai Wu et al. “Memorizing transformers”. In: *arXiv preprint arXiv:2203.08913* (2022).- [107] Guangxuan Xiao et al. “Efficient streaming language models with attention sinks”. In: *arXiv preprint arXiv:2309.17453* (2023).
- [108] Wenhan Xiong et al. *Effective Long-Context Scaling of Foundation Models*. 2023. arXiv: [2309.16039](#) [cs.CL]. URL: <https://arxiv.org/abs/2309.16039>.
- [109] Ruyi Xu et al. “Xattention: Block sparse attention with antidiagonal scoring”. In: *arXiv preprint arXiv:2503.16428* (2025).
- [110] Bowen Yang et al. *Rope to Nope and Back Again: A New Hybrid Attention Strategy*. 2025. arXiv: [2501.18795](#) [cs.CL]. URL: <https://arxiv.org/abs/2501.18795>.
- [111] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. “Gated Delta Networks: Improving Mamba2 with Delta Rule”. In: *Proceedings of ICLR*. 2025. URL: <https://openreview.net/forum?id=r8H7xhYPwz>.
- [112] Songlin Yang and Bailin Wang. “Parallelizing Linear Transformers with the Delta Rule over Sequence Length”. In: *ArXiv abs/2406.06484* (2024). URL: <https://api.semanticscholar.org/CorpusID:270371554>.
- [113] Songlin Yang and Yu Zhang. *FLA: A Triton-Based Library for Hardware-Efficient Implementations of Linear Attention Mechanism*. 2024. URL: <https://github.com/fla-org/flash-linear-attention>.
- [114] Songlin Yang et al. “Gated Linear Attention Transformers with Hardware-Efficient Training”. In: *Proceedings of ICML*. PMLR, 2024.
- [115] Songlin Yang et al. “PaTH Attention: Position Encoding via Accumulating Householder Transformations”. In: *arXiv preprint arXiv:2505.16381* (2025).
- [116] Feng Yao et al. *Your Efficient RL Framework Secretly Brings You Off-Policy RL Training*. Aug. 2025. URL: <https://fengyao.notion.site/off-policy-rl>.
- [117] Morris Yau et al. “Sequential-Parallel Duality in Prefix Scannable Models”. In: *arXiv preprint arXiv:2506.10918* (2025).
- [118] Howard Yen et al. “HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly”. In: *International Conference on Learning Representations (ICLR)*. 2025.
- [119] Jingyang Yuan et al. *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*. 2025. arXiv: [2502.11089](#) [cs.CL]. URL: <https://arxiv.org/abs/2502.11089>.
- [120] Manzil Zaheer et al. “Big bird: Transformers for longer sequences”. In: *Advances in NeurIPS* 33 (2020), pp. 17283–17297.
- [121] Rowan Zellers et al. “HellaSwag: Can a Machine Really Finish Your Sentence?” In: *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*. 2019.
- [122] Biao Zhang and Rico Sennrich. “Root mean square layer normalization”. In: *Advances in NeurIPS* 32 (2019).
- [123] Michael Zhang et al. “Lolcats: On low-rank linearizing of large language models”. In: *arXiv preprint arXiv:2410.10254* (2024).
- [124] Yu Zhang et al. *Gated Slot Attention for Efficient Linear-Time Sequence Modeling*. 2024. arXiv: [2409.07146](#) [cs.CL].
- [125] Shu Zhong et al. “Understanding Transformer from the Perspective of Associative Memory”. In: *arXiv preprint arXiv:2505.19488* (2025).
- [126] Jingwei Zuo et al. *Falcon-H1: A Family of Hybrid-Head Language Models Redefining Efficiency and Performance*. 2025. arXiv: [2507.22448](#) [cs.CL]. URL: <https://arxiv.org/abs/2507.22448>.## A Contributions

The authors are listed in order of the significance of their contributions, with those in project leadership roles appearing last. The project is developed at Moonshot AI, with several external collaborators that are marked with #. Names marked with an asterisk (\*) indicate people who are no longer part of our team.

<table><tbody><tr><td>Yu Zhang<sup>1</sup></td><td>Junjie Yan</td></tr><tr><td>Zongyu Lin*</td><td>Zhejun Jiang</td></tr><tr><td>Xingcheng Yao</td><td>Weixiao Huang</td></tr><tr><td>Jiaxi Hu<sup>2</sup></td><td>Bohong Yin</td></tr><tr><td>Fanqing Meng</td><td>Jiacheng You</td></tr><tr><td>Chengyin Liu</td><td>Chu Wei</td></tr><tr><td>Xin Men</td><td>Zhengtao Wang</td></tr><tr><td>Songlin Yang<sup>#3</sup></td><td>Chao Hong</td></tr><tr><td>Zhiyuan Li</td><td>Yutian Chen</td></tr><tr><td>Wentao Li</td><td>Guanduo Chen</td></tr><tr><td>Enzhe Lu</td><td>Yucheng Wang</td></tr><tr><td>Weizhou Liu</td><td>Huabin Zheng</td></tr><tr><td>Yanru Chen</td><td>Feng Wang</td></tr><tr><td>Weixin Xu</td><td>Yibo Liu</td></tr><tr><td>Longhui Yu</td><td>Mengnan Dong</td></tr><tr><td>Yejie Wang</td><td>Zheng Zhang</td></tr><tr><td>Yu Fan</td><td>Siyuan Pan</td></tr><tr><td>Longguang Zhong</td><td>Wenhao Wu</td></tr><tr><td>Enming Yuan</td><td>Yuhao Wu</td></tr><tr><td>Dehao Zhang</td><td>Longyu Guan</td></tr><tr><td>Yizhi Zhang</td><td>Jiawen Tao</td></tr><tr><td>T.Y. Liu</td><td>Guohong Fu<sup>#1</sup></td></tr><tr><td>Haiming Wang</td><td>Xinran Xu</td></tr><tr><td>Shengjun Fang</td><td>Yuzhi Wang</td></tr><tr><td>Weiran He</td><td>Guokun Lai</td></tr><tr><td>Shaowei Liu</td><td>Yuxin Wu</td></tr><tr><td>Yiwei Li</td><td>Xinyu Zhou</td></tr><tr><td>Jianlin Su</td><td>Zhilin Yang</td></tr><tr><td>Jiezhong Qiu<sup>4</sup></td><td>Yulun Du</td></tr><tr><td>Bo Pang</td><td></td></tr></tbody></table>

<sup>1</sup> Soochow University, China

<sup>2</sup> The Hong Kong University of Science and Technology (Guangzhou)

<sup>3</sup> Massachusetts Institute of Technology

<sup>4</sup> Hangzhou Institute of Medicine, CAS## B Derivations for Chunkwise Parallelism of KDA

We first recall the recurrent form of KDA:

$$\begin{aligned} \mathbf{S}_{[t]}^r &= \underbrace{\left( \prod_{i=1}^r \left( \mathbf{I} - \beta_{[t]}^i \mathbf{k}_{[t]}^i \mathbf{k}_{[t]}^{i\top} \right) \text{Diag}(\boldsymbol{\alpha}_{[t]}^i) \right)}_{:=\mathbf{P}_{[t]}^r} \cdot \mathbf{S}_{[t]}^0 + \underbrace{\sum_{i=1}^r \left( \prod_{j=i+1}^r \left( \mathbf{I} - \beta_{[t]}^j \mathbf{k}_{[t]}^j \mathbf{k}_{[t]}^{j\top} \right) \text{Diag}(\boldsymbol{\alpha}_{[t]}^j) \right)}_{:=\mathbf{H}_{[t]}^r} \cdot \beta_{[t]}^i \mathbf{k}_{[t]}^i \mathbf{v}_{[t]}^{i\top} \\ &= \mathbf{P}_{[t]}^r \cdot \mathbf{S}_{[t]}^0 + \mathbf{H}_{[t]}^r \end{aligned}$$

Our goal is to transform  $\mathbf{P}_{[t]}^r$  and  $\mathbf{H}_{[t]}^r$  into matrix forms suitable for parallel computation.

We show that  $\mathbf{P}_{[t]}^r$ , which involves the cumulative product of generalized Householder matrices, can be optimized using the classic WY representation.

**Proposition 1.** *The matrix  $\mathbf{P}_{[t]}^r$  can be expressed as:*

$$\mathbf{P}_{[t]}^r = \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) - \sum_{i=1}^r \text{Diag}(\boldsymbol{\gamma}_{[t]}^{i \rightarrow r}) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top} \quad (16)$$

where the auxiliary vector  $\mathbf{w}_{[t]}^r \in \mathbb{R}^{d_k}$  is computed via the following recurrence relation:

$$\mathbf{w}_{[t]}^r = \beta_{[t]}^r \left( \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) \mathbf{k}_{[t]}^r - \sum_{i=1}^{r-1} \mathbf{w}_{[t]}^i \left( \mathbf{k}_{[t]}^{i\top} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^r \right) \right) \quad (17)$$

*Proof.* We proceed with a proof by mathematical induction.

**Inductive Step:** Assume the proposition holds for  $r - 1$ , i.e.,  $\mathbf{P}_{[t]}^{r-1} = \text{Diag}(\boldsymbol{\gamma}_{[t]}^{r-1}) - \sum_{i=1}^{r-1} \text{Diag}(\boldsymbol{\gamma}_{[t]}^{i \rightarrow r-1}) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top}$ . We now derive:

$$\begin{aligned} \mathbf{P}_{[t]}^r &= \left( \mathbf{I} - \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{k}_{[t]}^{r\top} \right) \text{Diag}(\boldsymbol{\alpha}_{[t]}^r) \mathbf{P}_{[t]}^{r-1} \\ &= \left( \mathbf{I} - \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{k}_{[t]}^{r\top} \right) \text{Diag}(\boldsymbol{\alpha}_{[t]}^r) \left( \text{Diag}(\boldsymbol{\gamma}_{[t]}^{r-1}) - \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r-1} \right) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top} \right) \\ &= \left( \mathbf{I} - \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{k}_{[t]}^{r\top} \right) \left( \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) - \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top} \right) \\ &= \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) - \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top} - \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{k}_{[t]}^{r\top} \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) + \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{k}_{[t]}^{r\top} \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top} \\ &= \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) - \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top} - \mathbf{k}_{[t]}^r \left( \beta_{[t]}^r \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) \mathbf{k}_{[t]}^r \right)^\top + \mathbf{k}_{[t]}^r \left( \beta_{[t]}^r \sum_{i=1}^{r-1} \mathbf{w}_{[t]}^i \left( \mathbf{k}_{[t]}^{i\top} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^r \right) \right)^\top \\ &= \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) - \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top} - \mathbf{k}_{[t]}^r \underbrace{\left( \beta_{[t]}^r \left( \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) \mathbf{k}_{[t]}^r - \sum_{i=1}^{r-1} \mathbf{w}_{[t]}^i \left( \mathbf{k}_{[t]}^{i\top} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^r \right) \right) \right)^\top}_{\mathbf{w}_{[t]}^r} \\ &= \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) - \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top} - \mathbf{k}_{[t]}^r \mathbf{w}_{[t]}^{r\top} \\ &= \text{Diag}(\boldsymbol{\gamma}_{[t]}^r) - \sum_{i=1}^r \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{w}_{[t]}^{i\top} \end{aligned}$$

The inductive step holds. ■

Similar to  $\mathbf{P}_{[t]}^r$ ,  $\mathbf{H}_{[t]}^r$  can also be expressed in a parallelizable form.**Proposition 2.** The matrix  $\mathbf{H}_{[t]}^r$  can be expressed as:

$$\mathbf{H}_{[t]}^r = \sum_{i=1}^r \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top} \quad (18)$$

where the auxiliary vector  $\mathbf{u}_{[t]}^r \in \mathbb{R}^{d_v}$  is computed via the following recurrence relation:

$$\mathbf{u}_{[t]}^r = \beta_{[t]}^r \left( \mathbf{v}_{[t]}^r - \sum_{i=1}^{r-1} \mathbf{u}_{[t]}^i \left( \mathbf{k}_{[t]}^{i\top} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^r \right) \right) \quad (19)$$

*Proof.* We again use mathematical induction.

**Inductive Step:** Assume the proposition holds for  $r - 1$ .

$$\begin{aligned} \mathbf{H}_{[t]}^r &= \left( \mathbf{I} - \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{k}_{[t]}^{r\top} \right) \text{Diag}(\boldsymbol{\alpha}_{[t]}^r) \mathbf{H}_{[t]}^{r-1} + \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{v}_{[t]}^{r\top} \\ &= \left( \mathbf{I} - \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{k}_{[t]}^{r\top} \right) \text{Diag}(\boldsymbol{\alpha}_{[t]}^r) \left( \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r-1} \right) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top} \right) + \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{v}_{[t]}^{r\top} \\ &= \left( \mathbf{I} - \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{k}_{[t]}^{r\top} \right) \left( \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top} \right) + \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{v}_{[t]}^{r\top} \\ &= \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top} - \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{k}_{[t]}^{r\top} \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top} + \beta_{[t]}^r \mathbf{k}_{[t]}^r \mathbf{v}_{[t]}^{r\top} \\ &= \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top} - \mathbf{k}_{[t]}^r \left( \beta_{[t]}^r \sum_{i=1}^{r-1} \left( \mathbf{k}_{[t]}^{r\top} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \right) \mathbf{u}_{[t]}^i \right)^\top + \mathbf{k}_{[t]}^r \beta_{[t]}^r \mathbf{v}_{[t]}^{r\top} \\ &= \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top} + \mathbf{k}_{[t]}^r \underbrace{\left( \beta_{[t]}^r \left( \mathbf{v}_{[t]}^r - \sum_{i=1}^{r-1} \mathbf{u}_{[t]}^i \left( \mathbf{k}_{[t]}^{i\top} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^r \right) \right) \right)^\top}_{\mathbf{u}_{[t]}^r} \\ &= \sum_{i=1}^{r-1} \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top} + \mathbf{k}_{[t]}^r \mathbf{u}_{[t]}^{r\top} \\ &= \sum_{i=1}^r \text{Diag} \left( \boldsymbol{\gamma}_{[t]}^{i \rightarrow r} \right) \mathbf{k}_{[t]}^i \mathbf{u}_{[t]}^{i\top} \end{aligned}$$

The inductive step holds. ■## C Pseudo Code for chunkwise KDA

---

```

1 def chunk_kda(
2     q: torch.Tensor,
3     k: torch.Tensor,
4     v: torch.Tensor,
5     g: torch.Tensor,
6     beta: torch.Tensor,
7     initial_state: Optional[torch.Tensor] = None,
8     chunk_size: int = 64
9 ):
10     dtype = v.dtype
11     B, T, H, K, V, C = *q.shape, v.shape[-1], chunk_size
12     N = T // C
13
14     q, k, v, g, beta = map(
15         lambda x: rearrange(x, 'b (n c) h ... -> b h n c ...', c=C).to(torch.float),
16         [q, k, v, g, beta]
17     )
18     q = q * K**-0.5
19     g = g.cumsum(-2)
20     mask = torch.triu(torch.ones(C, C, dtype=torch.bool, device=q.device), diagonal=0)
21
22     A = torch.zeros(B, H, N, C, C, dtype=torch.float, device=q.device)
23     for i in range(C):
24         k_i = k[..., i, :]
25         g_i = g[..., i:i+1, :]
26         A[..., i] = torch.einsum('... c d, ... d -> ... c', k * (g - g_i).exp(), k_i)
27     A = A * beta[..., None]
28     # matrix inverse by forward substitution
29     A = -A.masked_fill(mask, 0)
30     for i in range(1, C):
31         A[..., i, :i] = A[..., i, :i].clone() + (A[..., i, :, None].clone() * A[..., :,
32             :i].clone()).sum(-2)
33     A = (A + torch.eye(C, dtype=torch.float, device=q.device)) * beta[..., None, :]
34
35     w = A @ (g.exp() * k)
36     u = A @ v
37
38     S = k.new_zeros(B, H, K, V)
39     if initial_state is not None:
40         S += initial_state
41     o = torch.zeros_like(v)
42     # strictly lower triangular
43     mask = torch.triu(torch.ones(C, C, dtype=torch.bool, device=q.device), diagonal=1)
44     for i in range(0, N):
45         # [B, H, C, ...]
46         q_i, k_i, u_i, g_i, w_i = q[:, :, i], k[:, :, i], u[:, :, i], g[:, :, i], w[:, :, i]
47         A = torch.zeros(B, H, C, C, dtype=torch.float, device=q.device)
48         # secondary chunking for numerical stability
49         for j in range(C):
50             k_j = k[:, :, i, j]
51             g_j = g[:, :, i, j:j+1, :]
52             A[..., j] = torch.einsum('... c d, ... d -> ... c', q_i * (g_i - g_j).exp(), k_j)
53         A = A.masked_fill(mask, 0)
54         v_i = u_i - w_i @ S
55         o[:, :, i] = (q_i * g_i.exp()) @ S + A @ v_i
56         S = S * rearrange(g_i[:, :, -1].exp(), 'b h k -> b h k 1')
57         S += rearrange((g_i[:, :, -1:] - g_i).exp() * k_i, 'b h c k -> b h k c') @ v_i
58     return rearrange(o, 'b h n c d -> b (n c) h d').to(dtype)

```

---

**Listing 1:** Pseudo PyTorch-style code snippet for KDA chunked form.## D Kimi Linear@5.7T results

Following Moonlight, we also trained Kimi Linear with an extended 5.7T token dataset to demonstrate its effectiveness. With  $3\times$  sparsity and a new attention architecture design, Kimi Linear consistently outperforms Moonlight across nearly all benchmarks, underscoring the efficacy of the new architecture. The results are shown in Table 8 for base model and Table 9 for instruction tuned model. Moonlight-Instruct was not evaluated (“-”) on tasks exceeding its 8K context limit.

Kimi Linear@5.7T obtains a score of 94.8 on RULER at 1M context length. This long context performance reinforces that Kimi Linear is a promising alternative to full-attention architectures, delivering comparable or superior results while potentially offering more efficient resource utilization.

Table 8: Performance of Kimi-Linear-Base and Moonlight-Base across diverse tasks.

<table border="1">
<thead>
<tr>
<th colspan="2">Benchmark</th>
<th>#Shots</th>
<th>Kimi-Linear-Base</th>
<th>Moonlight-Base</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="2">Architecture</td>
<td>-</td>
<td>MoE</td>
<td>MoE</td>
</tr>
<tr>
<td colspan="2"># Activated Params</td>
<td>-</td>
<td>3B</td>
<td>3B</td>
</tr>
<tr>
<td colspan="2"># Total Params</td>
<td>-</td>
<td>48B</td>
<td>16B</td>
</tr>
<tr>
<td colspan="2">Trained Tokens</td>
<td>-</td>
<td>5.7T</td>
<td>5.7T</td>
</tr>
<tr>
<td rowspan="6"><i>General</i></td>
<td>TriviaQA</td>
<td>5-shots</td>
<td>75.2</td>
<td>66.2</td>
</tr>
<tr>
<td>SimpleQA</td>
<td>5-shots</td>
<td>10.1</td>
<td>5.6</td>
</tr>
<tr>
<td>MMLU-Pro</td>
<td>5-shots</td>
<td>54.8</td>
<td>42.4</td>
</tr>
<tr>
<td>MMLU-redux</td>
<td>5-shots</td>
<td>79.7</td>
<td>73.8</td>
</tr>
<tr>
<td>WinoGrande</td>
<td>5-shots</td>
<td>81.5</td>
<td>74.6</td>
</tr>
<tr>
<td>GPQA-Diamond (avg@8)</td>
<td>5-shots</td>
<td>40.4</td>
<td>35.2</td>
</tr>
<tr>
<td rowspan="4"><i>Math</i></td>
<td>MATH</td>
<td>4-shots</td>
<td>58.5</td>
<td>45.3</td>
</tr>
<tr>
<td>GSM8k</td>
<td>8-shots</td>
<td>86.3</td>
<td>77.2</td>
</tr>
<tr>
<td>GSM8k-platinum</td>
<td>8-shots</td>
<td>89.6</td>
<td>79.4</td>
</tr>
<tr>
<td>CMATH</td>
<td>6-shots</td>
<td>85.5</td>
<td>79.6</td>
</tr>
<tr>
<td rowspan="4"><i>Code</i></td>
<td>CRUXEval-I-cot</td>
<td>0-shots</td>
<td>61.0</td>
<td>45.9</td>
</tr>
<tr>
<td>CRUXEval-O-cot</td>
<td>0-shots</td>
<td>67.0</td>
<td>46.6</td>
</tr>
<tr>
<td>LiveCodeBench (v6)</td>
<td>1-shots</td>
<td>20.0</td>
<td>14.3</td>
</tr>
<tr>
<td>EvalPlus</td>
<td>-</td>
<td>64.9</td>
<td>50.3</td>
</tr>
<tr>
<td rowspan="2"><i>Chinese</i></td>
<td>C-Eval</td>
<td>5-shots</td>
<td>83.3</td>
<td>77.6</td>
</tr>
<tr>
<td>CSimpleQA</td>
<td>5-shots</td>
<td>53.5</td>
<td>34.7</td>
</tr>
</tbody>
</table>

Table 9: Performance of Kimi-Linear-Instruct and Moonlight-Instruct across diverse tasks.

<table border="1">
<thead>
<tr>
<th colspan="2">Benchmark</th>
<th>Kimi-Linear-Instruct</th>
<th>Moonlight-Instruct</th>
</tr>
</thead>
<tbody>
<tr>
<td colspan="2">Architecture</td>
<td>MoE</td>
<td>MoE</td>
</tr>
<tr>
<td colspan="2"># Activated Params</td>
<td>3B</td>
<td>3B</td>
</tr>
<tr>
<td colspan="2"># Total Params</td>
<td>48B</td>
<td>16B</td>
</tr>
<tr>
<td colspan="2">Trained Tokens</td>
<td>5.7T</td>
<td>5.7T</td>
</tr>
<tr>
<td rowspan="6"><i>General</i></td>
<td>RULER@128k</td>
<td>95.4</td>
<td>-</td>
</tr>
<tr>
<td>RULER@1M</td>
<td>94.8</td>
<td>-</td>
</tr>
<tr>
<td>GPQA-Diamond (Avg@8)</td>
<td>71.7</td>
<td>24.7</td>
</tr>
<tr>
<td>MMLU-Redux (EM)</td>
<td>86.9</td>
<td>66.9</td>
</tr>
<tr>
<td>MMLU-Pro (EM)</td>
<td>72.7</td>
<td>43.8</td>
</tr>
<tr>
<td>FaithJudge (1-Hallu.)</td>
<td>64.2</td>
<td>56.0</td>
</tr>
<tr>
<td rowspan="3"><i>Math</i></td>
<td>AIME 2025 (Avg@64)</td>
<td>58.6</td>
<td>-</td>
</tr>
<tr>
<td>MATH500 (Acc.)</td>
<td>94.6</td>
<td>58.0</td>
</tr>
<tr>
<td>HMMT 2025 (Avg@32)</td>
<td>44.5</td>
<td>-</td>
</tr>
<tr>
<td rowspan="4"><i>Code</i></td>
<td>LiveCodeBench v6 (Pass@1)</td>
<td>45.7</td>
<td>11.9</td>
</tr>
<tr>
<td>OJBench (Pass@1)</td>
<td>14.2</td>
<td>-</td>
</tr>
<tr>
<td>Humaneval<sup>+</sup></td>
<td>70.9</td>
<td>46.3</td>
</tr>
<tr>
<td>MBPP<sup>+</sup></td>
<td>72.4</td>
<td>56.3</td>
</tr>
</tbody>
</table>

