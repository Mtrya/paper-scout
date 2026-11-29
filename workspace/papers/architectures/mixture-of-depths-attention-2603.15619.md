<!-- page 1 of 18 -->

arXiv:2603.15619v1 [cs.CL] 16 Mar 2026

Transformer Decoder

IByteDanceSeed

# Mixture-of-Depths Attention

**Lianghui Zhu**<sup>1,2,∗</sup>, **Yuxin Fang**<sup>2,†</sup>, **Bencheng Liao**<sup>1,2,∗</sup>, **Shijie Wang**<sup>2</sup>, **Tianheng Cheng**<sup>2</sup>, **Zilong Huang**<sup>2</sup>, **Chen Chen**<sup>2</sup>, **Lai Wei**<sup>2</sup>, **Yutao Zeng**<sup>2</sup>, **Ya Wang**<sup>2</sup>, **Yi Lin**<sup>2</sup>, **Yu Li**<sup>2</sup>, **Xinggang Wang**<sup>1</sup>,#

<sup>1</sup>School of EIC, Huazhong University of Science & Technology,<sup>2</sup>ByteDance Seed

†Project Lead,#Corresponding author

Visible Relationships of Mixture-of-Depths Attention

![Image block](doc:9da0521/tier:basic/page:1/block:9)

![Chart block](doc:9da0521/tier:basic/page:1/block:10)

Figure 1 We propose mixture-of-depths attention (MoDA) to address the modern LLM’s information dilution problem in a dynamic and hardware-efficient way. Compared with vanilla causal sequence attention, MoDA additionally allows query to attend to depth memories, i.e., depth KV pairs $\{ K _ { i } , V _ { i } \} _ { i = 0 } ^ { l - 1 }$ at the same query position from preceding layers.

**Abstract:** Scaling depth is a key driver for large language models (LLMs). Yet, as LLMs become deeper, they often suffer from signal degradation: informative features formed in shallow layers are gradually diluted by repeated residual updates, making them harder to recover in deeper layers. We introduce mixture-of-depths attention (MoDA), a mechanism that allows each attention head to attend to sequence KV pairs at the current layer and depth KV pairs from preceding layers. We further describe a hardwareefficient algorithm for MoDA that resolves non-contiguous memory-access patterns, achieving 97.3% of FlashAttention-2’s efficiency at a sequence length of 64K. Experiments on 1.5B-parameter models demonstrate that MoDA consistently outperforms strong baselines. Notably, it improves average perplexity by 0.2 across 10 validation benchmarks and increases average performance by 2.11% on 10 downstream tasks, with a negligible 3.7% FLOPs computational overhead. We also find that combining MoDA with post-norm yields better performance than using it with pre-norm. These results suggest that MoDA is a promising primitive for depth scaling. **Correspondence:** [xgwang@hust.edu.cn](mailto:xgwang@hust.edu.cn)

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>\*</sup>This work was done when Lianghui Zhu and Bencheng Liao was interning at ByteDance Seed.</span></small>

1

<!-- page 2 of 18 -->

![Chart block](doc:9da0521/tier:basic/page:2/block:1)

# of Tokens (B)

![Chart block](doc:9da0521/tier:basic/page:2/block:3)

![Chart block](doc:9da0521/tier:basic/page:2/block:4)

# of Tokens (B)

![Chart block](doc:9da0521/tier:basic/page:2/block:6)

Figure 2 Comparing MoDA and strong open-sourced baseline, i.e., OLMo2 [27], with validation loss and downstream performance under the 1.5B-parameter setting. Models using MoDA achieve lower C4 [30] validation loss and better downstream performance, i.e., HellaSwag [48], WinoGrande [32], and ARC-Challenge [10], than OLMo2.

## 1 Introduction

Recent progress in large language models (LLMs) [1, 15, 23, 37] has been driven by scaling along four major dimensions: context length [8, 11, 47], training data [1, 37], model width [4, 38], and model depth [6, 40]. Although these dimensions remain effective, incremental gains are becoming increasingly costly, motivating interest in complementary architectural scaling strategies. In current LLM practice, scaling is often realized more through data, context, and especially width, whose optimization behavior and system efficiency are generally easier to realize at scale. Depth, by contrast, remains comparatively under-exploited despite its strong representational appeal. In principle, deeper stacks can support richer hierarchical computation. Yet modern Transformers often fail to convert additional layers into proportional benefits due to the optimization problem [16] and information dilution [20, 28]. The resulting question is central to the architecture design: how can a model scale depth while maintaining optimization stability and preventing information dilution?

The standard residual pathway (ResNet-style) improves optimization stability in deep networks [16], but it still compresses depth history into a single hidden-state trajectory, leaving information dilution largely unresolved. Many methods [22, 42, 49] have been tried to address this problem by upgrading the residual connection. Dense cross-layer connections (DenseNet-style) preserve richer layer-wise history and thus mitigate information dilution [7, 20, 28], but their parameter growth is substantial at LLM scale, which has limited their adoption as a mainstream architecture. The success of attention [39] in sequence modeling suggests a broader principle: data-dependent dynamic mixing can preserve and retrieve historical information more effectively than fixed-pattern aggregation. This motivates extending the same principle from sequence modeling to depth modeling, i.e., enabling each layer to adaptively read useful states from earlier layers. Adaptive cross-layer retrieval is therefore promising, yet practical designs still require a better balance among expressivity, efficiency, and hardware friendliness.

In this work, we introduce mixture-of-depths attention (MoDA), a unified attention mechanism in which each head jointly attends to sequence KV of the current layer and depth KV from all preceding layers. Methodologically, we analyze Transformer stacking through a “read, operate, write” lens, comparing depth residual, depth dense, and depth attention in a common design space. MoDA occupies an efficient point that preserves data-dependent depth retrieval without dense cross-layer overhead.

To make MoDA practical at scale, we develop a hardware-aware implementation [12, 13, 43] that fuses sequence and depth attention in one forward pass with shared online-softmax states. Besides, the proposed chunk-aware depth-KV layout and group-aware indexing significantly improve memory access efficiency. This fused kernel reaches 97.3% of FlashAttention-2 efficiency at 64K sequence length, showing that depth-aware aggregating can be integrated without sacrificing modern GPU efficiency.

We validate MoDA on decoder-only language models trained with the 400B-token OLMo2 recipe [27] at 700M and 1.5B scales. In our main 1.5B setting, MoDA improves average perplexity by 0.2 across 10 validation benchmarks and increases average downstream performance by 2.11% on 10 tasks. We also find that combining MoDA with post-norm yields better performance than using it with pre-norm. Additional analyzes, i.e., model-size scaling, attention visualization, and layer-number studies, show robust gains and reduced attention-sink [41] behavior via better probability allocation to informative sequence and depth KV.

The contributions of this paper are summarized as:

2

<!-- page 3 of 18 -->

• We propose MoDA, a unified attention formulation for dynamic mixtures of sequence and depth, which improves the aggregation of depth-wise information and addresses the information dilution problem of modern LLMs in a data-dependent way.

• We present a hardware-efficient fused algorithm that makes MoDA practical for long-context LLM training. It reaches 97.3% of FlashAttention-2 efficiency at 64K sequence length with numerical precision within the allowed range.

• We provide extensive empirical evidence and comprehensive ablations that MoDA consistently and substantially outperforms the strong open-source baseline, OLMo2, across large-scale corpora at multiple model scales, validating each design choice and establishing MoDA as a reliable foundation for depth scaling in LLMs.

## 2 Mixture-of-Depths Attention

## 2.1 Preliminary

Most modern large language models are built on the Transformer architecture [39], where self-attention is the primary token-mixing operator. Given a sequence of $T$ tokens $\begin{aligned} { { X } = ( { x } _ { 1 } , { x } _ { 2 } , \ldots , { x } _ { T } ) \in \mathbb { R } ^ { T \times D } } \\ \end{aligned}$ (with hidden dimension D), self-attention first projects tokens into queries (Q), keys (K), and values (V ) via trainable matrices $\overset { \sim } { W _ { Q } \in \mathbb { R } ^ { D \times ( H _ { q } d ) } }$ and $\widetilde { W _ { K } , W _ { V } } \in \mathbb { R } ^ { D \times ( H _ { k } d ) }$ . Under grouped query attention (GQA) [2], $H _ { q } = G H _ { k }$ $H _ { k } = H _ { v }$ , and $D = H _ { q } d { : }$

$$
Q = X W _ { Q } , \quad K = X W _ { K } , \quad V = X W _ { V } ,\tag{1}
$$

where $Q \in \mathbb { R } ^ { T \times ( H _ { q } d ) }$ and $K , V \in \mathbb { R } ^ { T \times ( H _ { k } d ) }$ The attention operator computes pairwise similarity between queries and keys, applies a softmax to obtain per-head attention weights $\tilde { A _ { h } } \in \mathbb { R } ^ { \bar { T } \times T }$ , and returns a weighted sum of values:

$$
\operatorname { A t t e n t i o n } ( Q , K , V ) = \operatorname { C o n c a t } _ { h = 1 } ^ { H _ { q } } \left( \operatorname { s o f t m a x } \left( \frac { Q _ { h } K _ { \phi ( h ) } ^ { T } } { \sqrt { d } } + \mathcal { M } \right) V _ { \phi ( h ) } \right)\tag{2}
$$

where $Q_{h} \in \mathbb{R}^{T \times d},   K_{j}, V_{j} \in \mathbb{R}^{T \times d}$ , and $\phi ( h ) = \lceil h / G \rceil$ maps each query head to its shared key-value head. Here, $\mathcal { M } \in \mathbb { R } ^ { T \times T }$ is an additive attention mask. For causal attention, $\mathcal { M } _ { i j } = 0 \mathrm { ~ i f ~ } j \leq i$ and $\mathcal { M } _ { i j } = - \infty$ otherwise. For full attention, M is all zeros.

## 2.2 Stacking Transformers Along the Depth Stream

Deep neural networks have enabled breakthroughs across domains, especially after the introduction of residual connections [16]. Scaling studies [18, 19, 21] further show that increasing depth can substantially improve performance [33, 36]. This motivates a natural question:

Is the residual connection the optimal mechanism for propagating information through depth stream?

Along the depth stream, we can view a Transformer block as a three-step procedure: read, operate, and write. We use this lens to describe different mechanisms for stacking Transformer blocks. For clarity, the first two mechanisms (Depth Residual [16], Depth Dense [20, 28]) are reference designs used to define the depth-stream design space. We introduce Depth Attention as an intermediate formulation and conceptual bridge. Our major technical contribution in this section starts from Mixture-of-Depths Attention (MoDA), which unifies sequence and depth retrieval in one unified softmax operator.

Depth Residual. In depth residual connections [16, 35], the “read” step is identity and the “write” step is add. The “operate” step is the token-mixing operator, i.e., attention, or the feed-forward network (FFN), denoted by $\mathcal { F } ( \cdot )$ . As shown in $Fig. 3(a)$ , the structure of depth residual can be formulated as follows:

$$
X _ { l } = X _ { 0 } + \sum _ { i = 1 } ^ { l - 1 } \mathcal { F } ( X _ { i } , \mathcal { W } _ { i } ) ,\tag{3}
$$

where $\mathcal { W } _ { i }$ is the set of trainable weight matrices for the i-th layer.

3

<!-- page 4 of 18 -->

![Image block](doc:9da0521/tier:basic/page:4/block:1)

Figure 3 Conceptual comparison of mechanisms that utilize the depth stream. (a) Depth Residual [16] is the standard residual connection along depth: it reads the current representation and writes back by addition. (b) Depth Dense [20, 28] reads a set of historical representations and linearly projects them back to width $D;$ it writes back by concatenation along depth, preserving all intermediate states. (c) We introduce Depth Attention as an intermediate formulation, which uses attention to read historical depth KV pairs in a data-dependent way. It writes back by concatenating the current layer’s keys and values along depth. (d) We propose the upgraded version of Depth Attention, i.e., Mixture-of-Depths Attention (MoDA), which combines depth attention with standard sequence attention. It writes both the current layer’s output and its KV pairs to depth streams for subsequent layers.

This formulation alleviates vanishing gradients and enables training deep networks. However, the depth stream is continuously compressed into a fixed-size tensor $X _ { l } \in \mathbb { R } ^ { \widetilde { T \times D } }$ via repeated superposition, which dilutes salient features and leads to signal degradation.

Depth Dense. To mitigate signal degradation, depth-dense methods [20, 28] connect all layers along the depth stream. At the “read” step, they form the input to layer l by linearly projecting the set of preceding representations $\{ X _ { i } \in \mathbb { R } ^ { T \times D } \} _ { i = 0 } ^ { l - 1 }$ back to shape $T \times D$ . At the “write” step, the layer output is concatenated with the historical set along depth. As shown in Fig. 3(b), the structure of depth dense can be formulated as follows:

$$
\{ X _ { i } \} _ { i = 0 } ^ { l } = \{ X _ { 0 } , \mathcal { F } ( \{ X _ { 0 } \} , \mathcal { W } _ { 1 } ) , \mathcal { F } ( \{ X _ { 0 } , X _ { 1 } \} , \mathcal { W } _ { 2 } ) , \cdots , \mathcal { F } ( \{ X _ { i } \} _ { i = 0 } ^ { l - 1 } , \mathcal { W } _ { l } ) \} ,\tag{4}
$$

where $\mathcal { W } _ { i }$ is the set of trainable weight matrices for the i-th layer.

Depth-dense connections propagate information through depth losslessly, because concatenation does not compress the historical set. However, they incur high cost and enforce a fixed connectivity pattern: the computation grows as $O ( T L ^ { 2 } D ^ { 2 } )$ in dominant terms, which is prohibitive for large models.

Depth Attention. To reduce cost while retaining adaptive connectivity, we propose depth attention that reads historical depth information using attention in a data-dependent way, as illustrated in Fig. 3(c). At the “read” step, in the GQA-group view $( H _ { k } d = D / G )$ , we denote one query-group representation by $Q _ { l - 1 } \in \mathbb { R } ^ { T \times \frac { D } { G } }$ and the corresponding historical key-value sets by $\{ K _ { i } \in \mathbb { R } ^ { T \times \frac { D } { G } } \} _ { i = 0 } ^ { l - 1 }$ and $\{ V _ { i } \in \mathbb { R } ^ { T \times \frac { D } { G } } \} _ { i = 0 } ^ { l - 1 }$ The resulting input $X _ { l } ^ { \mathrm { i n } }$ is then fed into the “operate” step:

$$
X _ { l } ^ { \mathrm { i n } } = \operatorname { A t t e n t i o n } ( Q _ { l - 1 } , \{ K _ { i } \} _ { i = 0 } ^ { l - 1 } , \{ V _ { i } \} _ { i = 0 } ^ { l - 1 } ) ,\tag{5}
$$

where attention is performed along the depth dimension: for token $t ,$ the query $Q _ { l - 1 , t }$ attends only to the depth keys and values $\{ K _ { i , t } , V _ { i , t } \} _ { i = 0 } ^ { \bar { l - 1 } }$ from the same token position across layers. After the “operate” step, the current layer output $X _ { l } ^ { \mathrm { o u t } }$ is fed to the “write” step, which produces new query/key/value projections:

$$
Q _ { l } = X _ { l } ^ { \operatorname { o u t } } W _ { Q , l } ^ { \operatorname { W } } , \quad K _ { l } = X _ { l } ^ { \operatorname { o u t } } W _ { K , l } ^ { \operatorname { W } } , \quad V _ { l } = X _ { l } ^ { \operatorname { o u t } } W _ { V , l } ^ { \operatorname { W } } ,\tag{6}
$$

4

<!-- page 5 of 18 -->

Table 1 Asymptotic complexity of depth-stream mechanisms. Here, T is the sequence length, D is the model width, G is the group size of Group Query Attention (GQA) [2], $H _ { k }$ is the number of key heads (equal to value heads $H _ { v } )$ $H _ { q }$ is the number of query heads $(=GH_{k})$ , d is the head dimension, and L is the number of layers. We report dominant terms and omit constant factors.

| Methods | Depth Dense | Depth Attention | Mixture-of-Depths Attention |
| --- | --- | --- | --- |
| Is data-dependent? Is unified softmax? | ×× | x | ンン |
| Parameters | $\textstyle { \frac { 1 } { 2 } } G ^ { 2 } L ^ { 2 } H _ { k } ^ { 2 } d ^ { 2 } + { \frac { 1 } { 2 } } G ^ { 2 } L H _ { k } ^ { 2 } d ^ { 2 }$ $\stackrel { \kappa } { O } ( L ^ { 2 } D ^ { \sharp } )$ | $G ^ { 2 } L H _ { k } ^ { 2 } d ^ { 2 } + 2 G L H _ { k } ^ { 2 } d ^ { 2 }$ $\stackrel { \circ } { \cal O } ( L D ^ { 2 } )$ | $2 G L H _ { k } ^ { 2 } d ^ { 2 }$ $O ( L \frac { D ^ { \stackrel { n } { 2 } } } { G } )$ |
| Decoding Cache | $G L H _ { k } d$ $O ( L D )$ | $2 L H _ { k } d$ $\begin{array} { r } { O ( L \frac { D } { G } ) } \end{array}$ | $2 L H _ { k } d$ $\begin{array} { r } { O ( L \frac { D } { G } ) } \end{array}$ |
| Prefilling Cache | $G T L H _ { k } d$ $O ( T L D )$ | $2 T L H _ { k } d$ $\begin{array} { r } { O ( T L \frac { D } { G } ) } \end{array}$ | $2 T L H _ { k } d$ $\begin{array} { r } { O ( T L \frac { D } { G } ) } \end{array}$ |
| Decoding FLOPs | $G ^ { 2 } L H _ { k } ^ { 2 } d ^ { 2 } + G ^ { 2 } L ^ { 2 } H _ { k } ^ { 2 } d ^ { 2 }$ $\stackrel { \kappa } { \cal O } ( L ^ { 2 } D ^ { 2 } )$ | $2 G L ^ { 2 } H _ { k } d + 2 G L H _ { k } d$ $O ( L ^ { 2 } D )$ | $2 G L ^ { 2 } H _ { k } d + 2 G L H _ { k } d$ $O ( L ^ { 2 } D )$ |
| Prefilling FLOPs | $G ^ { 2 } T L H _ { k } ^ { 2 } d ^ { 2 } + G ^ { 2 } T L ^ { 2 } H _ { k } ^ { 2 } d ^ { 2 }$ $\stackrel { \kappa } { O } ( T L ^ { 2 } D ^ { 2 } )$ | $2 G T L ^ { 2 } H _ { k } d + 2 G T L H _ { k } d$ $O ( T L ^ { 2 } D )$ | $2 G T L ^ { 2 } H _ { k } d + 2 G T L H _ { k } d$ $O ( T L ^ { 2 } D )$ |

where $W _ { Q , l } ^ { \mathrm { W } } , W _ { K , l } ^ { \mathrm { W } } , W _ { V , l } ^ { \mathrm { W } } \in \mathbb { R } ^ { D \times \frac { D } { G } }$ are trainable matrices for the layer-l “write” operation, and $Q _ { l } , K _ { l } , V _ { l } \in \mathbb { R } ^ { T \times }$ DG denote per-group projections. We concatenate $K _ { l }$ and $V _ { l }$ along depth for future reads, while $Q _ { l }$ is passed forward to the next layer.

Compared with depth-dense connections, depth attention reads historical information adaptively with much lower cost. Its computation scales as $O ( T L ^ { 2 } D )$ , which is a factor of $\frac { 1 } { D }$ smaller than depth dense.

Mixture-of-Depths Attention. Building upon the Depth Attention, we now propose mixture-of-depths attention (MoDA). MoDA adds depth-level information to standard sequence-level attention and fuses these operations into a single operator. As illustrated in Fig. 1 and Fig. 3(d), MoDA reads the current hidden state $X _ { l - 1 }$ and the historical depth KV stream $\{ ( K _ { i } , V _ { i } ) \} _ { i = 0 } ^ { l - 1 }$ . During the “operate” step, we apply MoDA to enable each token to attend to both the sequence-level keys and values and its own historical depth-wise keys and values, with all attention scores normalized jointly under a single softmax function. The implementation detail of MoDA is presented in Alg. 1. At the “write” step, for the attention layer, we append the current layer’s key-value pair to the depth stream so that subsequent layers can access them. For the FFN layer, we obtain its corresponding key-value pair via a light-weight KV projection.

Overall, MoDA provides an efficient, data-dependent mechanism for exploiting depth history with substantially lower overhead than dense cross-layer connectivity. Furthermore, aggregating the sequence and depth information in one softmax operation provides a uniform representation space.

Complexity analysis. Complexity analysis is critical for modern LLM design, we also present the detailed complexity analysis among depth-aware designs, e.g., depth dense, depth attention, and MoDA. Table 1 reports complete complexity and dominant asymptotic terms, where T is sequence length, D is model width, L is the number of layers, head dimension $d ,$ and G is the GQA group size. Notably, $H _ { q } = G H _ { k }$

5

From Table 1, Depth Dense is dominated by quadratic depth growth. Its parameter term is $O ( L ^ { 2 } D ^ { 2 } )$ , decoding cache is O(LD), and both decoding and prefilling FLOPs contain quadratic-depth and quadratic-width terms, $\mathrm { i . e . , } ~ O ( L ^ { 2 } \dot { D } ^ { 2 } )$ and $O ( T L ^ { 2 } D ^ { 2 } )$ . The proposed Depth Attention is a data-dependent method, which removes the dominant quadratic-width projection accumulation across depth, reducing parameters to $O ( L D ^ { 2 } )$ . It also lowers cache to $O ( L D / G )$ and compute to $O ( L ^ { 2 } D )$ and $O ( T L ^ { \bar { 2 } } D )$ for decoding and prefilling, respectively. Compared with Depth Attention, MoDA keeps the same favorable FLOPs order and cache order, but further reduces parameter complexity from $O ( L D ^ { 2 } )$ to $O ( L D ^ { 2 } / G )$ . The key reason is that MoDA reuses the query projection from sequence attention, so no extra depth-query projection is introduced. Especially in GQA settings, only grouped depth key/value projections are needed. This makes MoDA the most parameter-efficient

<!-- page 6 of 18 -->

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 MoDA: Hardware-aware Forward Pass
1: Input: $\mathbf { Q } \in \mathbb { R } ^ { T _ { q } \times ( H _ { k } d ) } ,   \mathbf { K } , \mathbf { V } \in \mathbb { R } ^ { T _ { k v } \times ( H _ { k } d ) } ,   \mathbf { K } ^ { \mathrm { d e p t h } } ,   \mathbf { V } ^ { \mathrm { d e p t h } } \in \mathbb { R } ^ { ( T _ { k v } L ) \times ( H _ { k } d ) }$ , group number G
2: Output: $\mathbf { O } \in \mathbb { R } ^ { T _ { q } \times ( H _ { k } \overset { \prime } { d } ) }$
3: Partition Q, K, V into hardware-friendly query/key/value blocks
4: Ensure each query block aligns with $G$ for correct base-time mapping
5: for each query block index $b _ { q }$ do
6: Load $\mathbf { Q } _ { [ b _ { q } ] }$ from HBM to SRAM (on chip)
7: Initialize on-chip states: m $\leftarrow - \infty , a c c \leftarrow 0 , o \leftarrow 0$
8: For each query row index $i _ { q }$ in block $b _ { q } ,$ compute base-time: $t _ { b a s e } ( i _ { q } ) = \lfloor i _ { q } / G \rfloor$
9: Let $t _ { b a s e } ^ { s t a r t } = \operatorname * { m i n } _ { i _ { q } \in b _ { q } } t _ { b a s e } ( i _ { q } )$ and $\begin{array} { r } { \hat { t _ { b a s e } ^ { l a s t } } = \operatorname* { m a x } _ { i _ { q } \in b _ { q } } t _ { b a s e } ( i _ { q } ) } \end{array}$
10: Define $\tilde { t } _ { b a s e } ^ { e n d } = t _ { b a s e } ^ { l a s t } + 1$ as the exclusive upper bound
11: for sequence key block $b _ { s }$ with $b _ { s } &lt; t _ { b a s e } ^ { s t a r t }$ do
12: Load $( \mathbf { K } _ { [ b _ { s } ] } , \mathbf { V } _ { [ b _ { s } ] } )$ from HBM to SRAM
13: On chip, compute $\begin{array} { r } { S = \frac { \mathbf { Q } _ { [ b _ { q } ] } \mathbf { K } _ { [ b _ { s } ] } ^ { \top } } { \sqrt { d } } } \end{array}$
√d
14: On chip, calculate OnlineSoftmaxUpdate $\mathfrak { t } ( m , a c c , o , S , \mathbf { V } _ { [ b _ { s } ] } )$ , i.e., the next two lines:
15: On chip, $\begin{array} { l } { m ^ { \prime } = \operatorname* { m a x } ( m , \operatorname* { m a x } S ) , \: a c c ^ { \prime } = a c c \cdot 2 ^ { m - m ^ { \prime } } + \sum 2 ^ { S - m ^ { \prime } } , \: o ^ { \prime } = o \cdot 2 ^ { m - m ^ { \prime } } + \sum 2 ^ { S - m ^ { \prime } } \mathbf { V } _ { [ b _ { s } ] } } \\ \end{array}$
16: On chip, update $( m , a c c , o ) \gets ( m ^ { \prime } , a c c ^ { \prime } , o ^ { \prime } )$
17: end for
18: for sequence key block $b _ { s }$ with $\begin{array} { r } { t _ { b a s e } ^ { s t a r t } \leq b _ { s } &lt; t _ { b a s e } ^ { e n d } } \end{array}$ do
19: Load $( \mathbf { K } _ { [ b _ { s } ] } , \mathbf { V } _ { [ b _ { s } ] } )$ from HBM to SRAM
20: Denote by $i _ { k }$ the sequence-key index in the current key block.
21: On chip, compute $\begin{array} { r } { \tilde { S } = \frac { \mathbf { Q } _ { [ b _ { q } ] } \mathbf { K } _ { [ b _ { s } ] } ^ { \circ } } { \sqrt { d } } } \end{array}$ and apply grouped causal mask $( \lfloor i _ { q } / G \rfloor \geq i _ { k } )$
22: On chip, update $( m , a c c , o ) \overleftarrow { \scriptstyle \mathrm { O N L I N E S O F T M A X U P D A T E } } ( m , a c c , o , S , \mathbf { V } _ { [ b _ { s } ] } )$
23: end for
24: for depth block index $b _ { d }$ with $\begin{array} { r } { t _ { b a s e } ^ { s t a r t } L \leq b _ { d } &lt; t _ { b a s e } ^ { e n d } L } \end{array}$ do
25: Load $( \mathbf { K } _ { [ b _ { d } ] } ^ { \mathrm { d e p t h } } , \mathbf { V } _ { [ b _ { d } ] } ^ { \mathrm { d e p t h } } )$ from HBM to SRAM
26: Denote by $j _ { d }$ the flattened depth-column index in the current block, i.e., $j _ { d } \in \operatorname { c o l s } ( b _ { d } )$
27: On chip, compute $\begin{array} { r } { S _ { d } = \frac { \mathbf { Q } _ { [ b _ { q } ] } ( \mathbf { \tilde { K } } _ { [ b _ { d } ] } ^ { \mathrm { d e p t h } } ) ^ { \top } } { \sqrt { d } } } \end{array}$ and apply mask $\mathfrak { c } ( i _ { q } , j _ { d } ) = \mathbf { 1 } [ \lfloor i _ { q } / G \rfloor = \lfloor j _ { d } / L \rfloor ]$
28: On chip, update (m, acc, o) ← OnlineSoftmaxUpdate $( m , a c c , o , S _ { d } , \mathbf { V } _ { [ b _ { d } ] } ^ { \operatorname { d e p t h } } )$
29: end for
30: On chip, normalize $o \gets o / a c c$
31: Store output block $\mathbf { O } _ { [ b _ { q } ] }$ from SRAM to HBM
32: end for
33: return O
</div>

option in Table 1, while preserving linear-in-width compute behavior and low-cache scaling.

Overall, Table 1 shows that MoDA keeps the data-dependent behavior of attention while avoiding the dominant quadratic-depth parameter growth overhead of dense cross-layer connections. MoDA aggregates sequence and depth information with a unified softmax operator, which provides better representation and efficiency in practice, especially in regimes with large L and long T.

## 3 Hardware-aware efficient MoDA

Naïvely PyTorch-implemented [29] MoDA requires non-contiguous reads of historical depth states, which degrades GPU utilization. We develop a hardware-aware implementation that reorganizes depth-stream tensors to enable contiguous memory access and fused computation.

6

<!-- page 7 of 18 -->

![Chart block](doc:9da0521/tier:basic/page:7/block:1)

Figure 4 Hardware view of MoDA depth-cache access. Left: flash-compatible hardware-efficient MoDA keeps a depth KV cache of length T × L for each sequence, so each query potentially scans a long concatenated depth KV. Right: chunk-aware MoDA groups queries by chunk size C and reorganizes depth KV by chunk, reducing the effective depth span from $T \times L$ to $( C \times L ) / G$ per chunk, where G is the GQA group number. This layout improves depth KV calculation efficiency and reduces memory access overhead.

## 3.1 Preliminary

Modern GPUs are optimized for throughput-oriented, large-scale data-parallel workloads, where the same operation is applied to many elements in parallel [12, 13, 44–46]. Therefore, efficient attention kernels should be organized to expose regular, massively parallel computation rather than irregular per-element control flow.

Streaming multiprocessors (SMs). An NVIDIA GPU is composed of many SMs, which are the basic on-chip units for parallel execution and resource management. High utilization requires enough independent blocks to keep many SMs active. In large language model (LLM) training with long-context sequences and relatively small batch sizes, parallelization along the temporal dimension is especially important.

Compute units: CUDA cores vs. Tensor Cores. Within each SM, instructions are dispatched to different execution units. CUDA cores support general arithmetic instructions, while Tensor Cores provide much higher throughput for structured matrix multiply-accumulate operations. As a result, practical high-performance kernels should maximize regular matmul-style computation to better exploit Tensor Cores.

Memory hierarchy: HBM and on-chip SRAM. End-to-end performance is jointly determined by compute throughput and data movement. HBM offers large capacity but higher access latency, whereas on-chip SRAM structures, i.e., registers, shared memory, and cache, are much faster but limited in size. Hence, a key design principle is to improve tiling and data reuse so that hot data stays on chip and HBM traffic is minimized.

These principles directly motivate our hardware-aware MoDA design. We reorganize depth KV layout and fuse computation to reduce non-contiguous memory access and improve effective compute utilization.

## 3.2 Hardware-aware Considerations for MoDA

Flash-Compatible depth KV layout. Naïvely implementing depth attention with explicit PyTorch for-loops over historical depth KV is typically slow on GPUs, because it induces irregular gather-like memory access and under-utilizes tensor-core-friendly block compute. Our first step is a flash-compatible depth-KV layout that flattens the depth cache along a single axis of length $T \times L$ . Thus for each sequence position t, its L depth states are stored contiguously. In this way, each query only needs to map to its corresponding depth range $[ t L , ( t + 1 ) L )$ to access the correct depth KV slice. This turns depth lookup into contiguous block reads and makes the depth phase compatible with FlashAttention-style kernels. Although this flattened formulation is substantially faster than explicit PyTorch for-loops over historical depth KV, it still introduces a compute-efficiency issue in the depth phase. In the depth-score matrix $\mathbf { S } ^ { \mathrm { d e p t h } } \in \mathbb { R } ^ { \bar { T \times ( T L ) } }$ , only a block-diagonal region is valid. Specifically, for query row $i _ { q } ,$ only depth-column indices $j _ { d } \in [ i _ { q } L , ( i _ { q } + 1 ) L )$ are needed, while

7

<!-- page 8 of 18 -->

the remaining entries are masked. We define this ratio as depth utilization, i.e., if computed densely over the full $T \times ( T L )$ matrix, the depth utilization is $\begin{array} { r } { \eta _ { \mathrm { d e p t h } } = \frac { \vec { T \cdot L } } { \vec { T \cdot ( T \cdot L ) } } = \frac { 1 } { \vec { T } } } \end{array}$

Chunk-aware depth KV layout. As illustrated in Fig. 4, flash-compatible depth KV layout forces each query block to traverse a long vectorized concatenated depth axis of length $T \times L$ , which is unfavorable for depth utilization. We therefore reorganize depth KV in a chunk-aware manner, i.e., queries are divided into chunks, and each chunk only accesses the corresponding depth-KV span for its covered range. From a chunk-aware perspective, a query chunk of length $C$ is paired with a local depth-KV region of size $C \times L .$ constructed by concatenating the L depth states of the covered C sequence positions. The kernel therefore computes chunked depth attention over this packed $C \times L$ region, rather than scanning the global $T \times L$ depth axis for every chunk. This local layout substantially reduces unnecessary HBM traffic from masked, out-of-range depth entries and improves depth utilization to $\begin{array} { r } { \eta _ { \mathrm { d e p t h } } = \frac { \boldsymbol { T } \cdot \boldsymbol { L } } { \boldsymbol { T } \cdot ( \boldsymbol { C } \cdot \boldsymbol { L } ) } = \frac { 1 } { \boldsymbol { C } } } \end{array}$

Group-aware depth KV calculation. Our key observation is that, under the mapping $T _ { q } = G   T _ { k v } ,   G$ adjacent query rows share the same base-time index $[ i _ { q } / G ]$ and can therefore reuse the same depth KV blocks. Based on this, we design a group-aware depth-KV computation, i.e., for a query chunk of length $C ,$ only $C / G$ base-time rows are unique, so the required depth span is $( C / G ) \times L$ rather than $C \times L$ Under the fused block-matmul and mask execution, this increases effective depth utilization to $\begin{array} { r } { \frac { G \times L } { C \times L } = \frac { G } { C } } \end{array}$ . The same base-time mapping is used consistently in both masks, $i.e.,   \lfloor i_q/G \rfloor \geq i_k$ for sequence causality and $\lfloor i _ { q } / G \rfloor = \lfloor j _ { d } / L \rfloor$ for depth matching. Notably, $i _ { k }$ is the sequence-key index, while $j _ { d }$ is the flattened depth-column index. In practice, we also align query-block boundaries with G, i.e., make block size divisible by $G ,$ to avoid cross-group boundary handling inside one tile and simplify vectorized execution.

## 3.3 Hardware-Efficient MoDA Implementation

Preparation. Algorithm 1 follows the group-aware mapping $T _ { q } = G   T _ { k v }$ . The inputs are query $\mathbf { Q } \in \mathbb { R } ^ { T _ { q } \times ( H _ { k } d ) }$ sequence key/value K, $\mathbf { V } \in \mathbb { R } ^ { T _ { k v } \times ( H _ { k } \widetilde { d } ) }$ , and depth key/value $\mathbf { K } ^ { \mathrm { d e p t h } }$ , Vdepth $\bar { \in \mathbb { R } ^ { ( T _ { k v } L ) \times ( \check { H _ { k } } d ) } }$ , with output $\bar { \mathbf { O } \in \mathbb { R } ^ { T _ { q } \times ( \vec { H } _ { k } \vec { d } ) } }$ and $H _ { k } d = D / G$ . For notation clarity, $b _ { q } , b _ { s } , b _ { d }$ denote block indices, while $i _ { q } , i _ { k } , j _ { d }$ denote element indices inside a block.

Before entering the main loops, all tensors are tiled into hardware-friendly blocks, and each query block is aligned to $G .$ For each query block $b _ { q }$ , we load $\mathbf { Q } _ { [ b _ { q } ] }$ from HBM to SRAM and initialize on-chip online-softmax states (m, acc, o), where m is the running maximum logit, acc is the running softmax normalizer, and o is the running unnormalized output accumulator. For each query row index $i _ { q }$ in $b _ { q 1 }$ , we compute its base-time index $t _ { b a s e } ( i _ { q } ) = \lfloor i _ { q } / G \rfloor$ , and define $\begin{array} { r } { t _ { b a s e } ^ { s t a r t } = \operatorname* { m i n } _ { i _ { q } \in b _ { q } } t _ { b a s e } ( i _ { q } ) } \end{array}$ and $\begin{array} { r } { t _ { b a s e } ^ { e n d } = \operatorname* { m a x } _ { i _ { q } \in b _ { q } } t _ { b a s e } ( i _ { q } ) + 1 } \end{array}$ . The half-open interval $[ t _ { b a s e } ^ { s t a r \bar { t } } , t _ { b a s e } ^ { e n d } )$ is then reused by both sequence and depth loops, ensuring index consistency. For intuition, if $G = 4$ and one query block contains rows $i _ { q } = 8 , \ldots , 1 5$ , then $t _ { b a s e } ( i _ { q } ) \in \{ 2 , 3 \}$ , hence $t _ { b a s e } ^ { s t a r t } = 2$ and $t _ { b a s e } ^ { e n d } = 4$

Sequence attention loops. The sequence phase contains two loops and both reuse the same accumulator states $( m , a c c , o )$ . For fully visible blocks $( b _ { s } < t _ { b a s e } ^ { s t a r t } )$ , we load $( \mathbf { K } _ { [ b _ { s } ] } , \mathbf { V } _ { [ b _ { s } ] } )$ from HBM to SRAM, compute $S = \mathbf { Q } _ { [ b _ { q } ] } \mathbf { K } _ { [ b _ { s } ] } ^ { \top } / \sqrt { d } ,$ , and call OnlineSoftmaxUpdate. In this region, all keys are earlier than the current query base-time, so no causal mask is required. For boundary blocks $( t _ { b a s e } ^ { s t a r t } \leq b _ { s } < t _ { b a s e } ^ { e n d } )$ , the same pipeline is used with grouped causal masking $\lfloor i _ { q } / G \rfloor \geq i _ { k }$ . Hence, logits from multiple sequence blocks are accumulated into one online-softmax state without intermediate HBM materialization. This is equivalent to processing a longer concatenated key sequence while keeping computation blockwise.

Depth attention loop. After sequence accumulation, the kernel enters the depth loop with flattened depth indices $b _ { d } \in [ t _ { b a s e } ^ { s t a r t } L , t _ { b a s e } ^ { e n d } L )$ . The factor L maps a base-time index to its contiguous depth span of length L. For each depth block, $( \mathbf { K } _ { [ b _ { d } ] } ^ { \mathrm { \hat { d e p t h } } } , \mathbf { V } _ { [ b _ { d } ] } ^ { \mathrm { \hat { d e p t h } } } )$ is loaded from HBM to SRAM, and depth logits $S _ { d } = \mathbf { Q } _ { [ b _ { q } ] } ( \mathbf { K } _ { [ b _ { d } ] } ^ { \operatorname { d e p t h } } ) ^ { \top } / \sqrt { d }$ are computed. We then apply the depth mask

$$
\mathit { m a s k } ( i _ { q } , j _ { d } ) = \mathbf { 1 } \bigg [ \bigg \lfloor \frac { i _ { q } } { G } \bigg \rfloor = \bigg \lfloor \frac { j _ { d } } { L } \bigg \rfloor \bigg ] : =  \begin{cases} { 1 , } & { j _ { d } \in \left[ L \left\lfloor \frac { i _ { q } } { G } \right\rfloor , L \left( \left\lfloor \frac { i _ { q } } { G } \right\rfloor + 1 \right) \right) , } \\ { 0 , } & { \operatorname { o t h e r w i s e } . } \\ \end{cases}
$$

8

<!-- page 9 of 18 -->

Table 2 Efficiency comparison of hardware-efficient MoDA and FlashAttention-2 Triton kernels under “forward&backward” setting. We report runtime (ms), depth utilization $\left( \eta _ { \mathrm { d e p t h } } \right)$ , and relative extra time across three scaling settings. Here, B denotes batch size, d denotes head dimension, and C denotes chunk size. We launch all experiments on A100 GPU with bfloat16 data type.

<table><tr><td>No.</td><td>T</td><td>G</td><td> $H _ { q }$ </td><td> $H _ { k }$ </td><td>L</td><td>FA2-triton (ms)</td><td>MoDA-triton (ms)</td><td> $( \eta _ { \mathrm { d e p t h } } )$  Depth Utilization</td><td>Extra Time Percentage</td></tr><tr><td colspan="10">Scaling Sequence Length T (B=1, d=64, C=64)</td></tr><tr><td></td><td>4096</td><td>8</td><td>64</td><td>8</td><td>64</td><td>7.970</td><td>10.750</td><td>12.50%</td><td>25.86%</td></tr><tr><td></td><td>8192</td><td>8</td><td>64</td><td>8</td><td>64</td><td>28.700</td><td>35.427</td><td>12.50%</td><td>18.99%</td></tr><tr><td></td><td>16384</td><td>8</td><td>64</td><td>8</td><td>64</td><td>116.700</td><td>127.661</td><td>12.50%</td><td>8.59%</td></tr><tr><td></td><td>32768</td><td>8</td><td>64</td><td>8</td><td>64</td><td>459.854</td><td>480.914</td><td>12.50%</td><td>4.38%</td></tr><tr><td>(5)</td><td>65536</td><td>8</td><td>64</td><td>8</td><td>64</td><td>1831.668</td><td>1883.026</td><td>12.50%</td><td>2.73%</td></tr><tr><td colspan="10">Scaling GQA Group Size G</td></tr><tr><td>(6)</td><td>16384</td><td>2</td><td>16</td><td>8</td><td>64</td><td>28.982</td><td>39.741</td><td>3.12%</td><td>27.07%</td></tr><tr><td></td><td>16384</td><td>4</td><td>32</td><td>8</td><td>64</td><td>58.071</td><td>68.939</td><td>6.25%</td><td>15.76%</td></tr><tr><td>E8</td><td>16384</td><td>8</td><td>64</td><td>8</td><td>64</td><td>116.700</td><td>127.661</td><td>12.50%</td><td>8.59%</td></tr><tr><td>(9)</td><td>16384</td><td>16</td><td>128</td><td>8</td><td>64</td><td>233.700</td><td>244.900</td><td>25.00%</td><td>4.57%</td></tr><tr><td>(10)</td><td>16384</td><td>32</td><td>256</td><td>8</td><td>64</td><td>467.107</td><td>480.767</td><td>50.00%</td><td>2.84%</td></tr><tr><td colspan="10">Scaling Model Depth L (B=1, d=64, C=64)</td></tr><tr><td>(11) (12)</td><td>16384</td><td>8</td><td>64</td><td>8</td><td>64</td><td>116.700</td><td>127.661</td><td>12.50%</td><td>8.59%</td></tr><tr><td>(13)</td><td>16384</td><td>8</td><td>64</td><td>8</td><td>128</td><td>116.700</td><td>138.224</td><td>12.50%</td><td>15.57%</td></tr><tr><td></td><td>16384</td><td>8</td><td>64</td><td>8</td><td>256</td><td>116.700</td><td>167.958</td><td>12.50%</td><td>30.52%</td></tr></table>

which keeps only depth entries matched to the same base-time index as the query row. The masked logits are then passed to OnlineSoftmaxUpdate, reusing the same (m, acc, o) states as the sequence phase. Finally, we normalize once on chip via $o \gets o / a c c ,$ write $\mathbf { O } _ { [ b _ { q } ] }$ back to HBM, and return O after all query blocks are processed.

## 3.3.1 Efficiency Comparison

Table 2 reports end-to-end “forward&backward” runtime of hardware-efficient MoDA against FlashAttention-2 Triton under controlled settings. We sweep sequence length T, GQA group size G, and model depth L while fixing the remaining factors in each block (B=1, d=64, C=64). Besides raw runtime (ms), we also report depth utilization and the relative extra time percentage of MoDA.

When scaling sequence length, i.e., let T increase from 4096 to 65536, with G=8, L=64, both kernels follow the expected growth trend, while the relative extra time percentage of MoDA consistently decreases from 25.86% to 2.73%. This indicates that as sequence computation becomes dominant, the additional depth path is increasingly amortized. When scaling group size G from 2 to 32 at fixed T=16384, depth utilization rises from 3.12% to 50.00%, and the extra time percentage drops from 27.07% to 2.84%.

In contrast, when scaling model depth at fixed T=16384 and G=8, FlashAttention-2 runtime remains constant 116.700 ms, while MoDA runtime increases from 127.661 to 167.958 ms. Accordingly, the extra time percentage rises from 8.59% to 30.52%, which is consistent with the fact that deeper depth streams introduce more depth-KV processing. Overall, the results show that the proposed implementation has predictable linearly scaling behavior and remains efficient in long-sequence, high-utilization regimes.

## 4 Experiment

In this section, we demonstrate the expressivity and efficiency of the proposed MoDA through the experiments on Large Language Model (LLM).

9

<!-- page 10 of 18 -->

Table 3 Performance of different mixture-of-depths attention (MoDA) variants on the training set, C4 validation set, and downstream benchmarks. We train the 700M models on 400B tokens. For MoDA settings: ‘Sequence KV’ means the each token only attends to the sequence keys/values, can be regarded as the vanilla attention mechanism. ‘Depth KV’ means the each token attends to its depth keys/values. ‘Extra FFN KV Proj.’ means further project the FFN’s input X to the depth keys/values, which are then used in subsequent attention operations. ‘Extra Attn KV Proj.’ means set individual depth key/value projections rather than reuse the original key/value projections of sequence attention. The width D, GQA group size G, sequence length T are set to 1024, 2, and 4096, respectively. We further report the parameters and FLOPs of the models.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Layer Sequence</td><td colspan="4">Mixture-of-Depths Attention (MoDA) Extra FFN</td><td rowspan="2">Params (M)</td><td rowspan="2">FLOPs (T)</td><td rowspan="2">Train PPL</td><td rowspan="2">C4Val PPL</td><td rowspan="2">Downstream Average</td></tr><tr><td>KV</td><td></td><td>Depth KV Proj. KV</td><td>Extra Attn KV Proj.</td></tr><tr><td colspan="10">Baseline Models</td></tr><tr><td>(1) OLMo2</td><td>36</td><td></td><td></td><td></td><td></td><td>669.0</td><td>8.01</td><td>14.49</td><td>18.59</td><td>56.93</td></tr><tr><td>(2) OLMo2</td><td>38</td><td></td><td></td><td></td><td></td><td>700.5</td><td>8.41</td><td>14.27</td><td>18.31</td><td>57.11</td></tr><tr><td colspan="10">Our Models</td></tr><tr><td>(3) Ours</td><td>36</td><td></td><td></td><td></td><td></td><td>669.0</td><td>8.02</td><td>14.08</td><td>18.48</td><td>58.10</td></tr><tr><td>Ours (4)</td><td>36</td><td></td><td>ンン</td><td>V</td><td></td><td>705.7</td><td>8.33</td><td>13.90</td><td>18.21</td><td>58.87</td></tr><tr><td>Ours (5)</td><td>36</td><td></td><td>V</td><td>V</td><td>V</td><td>742.4</td><td>8.63</td><td>13.83</td><td>18.17</td><td>58.97</td></tr></table>

## 4.1 Experimental Setups

Model Architecture and Training Settings. We conduct main experiments on language models of different sizes: 700M, and 1.5B. Following the popular practice, we adopt group query attention (GQA) [2] for 700M and 1.5B models. We train them on the 400B-token-subsets of OLMo2 [27] dataset. All models are trained in bfloat16 (bf16) precision. The global batch size is set to 1024, and the context sequence length is set to 4096. More detailed training configurations, such as learning rate schedule, AdamW [25] optimizer, etc., are following the OLMo2 [27] implementation.

Evaluation Details. We evaluate the models on popular benchmarks, including PiQA [5], HellaSwag [48], WinoGrande [32], OpenBookQA [26], BoolQA [9], SciQA [3], COPA [31], MMLU [17], ARC-easy (ARC-E) and ARC-challenge (ARC-C) [10]. We further report the training perplexity (PPL), C4 validation perplexity (Val PPL), and per-domain validation perplexity on C4 [30], ICE [27], m2d2-s2orc [24], Pile [14], Wiki-text [27], and dolma [34] validation sets, which includes Books, Common Crawl, peS2o, Reddit, and Stack.

## 4.2 Main Results

## 4.2.1 MoDA Variants

We first compare the results of different mixture-of-depths attention (MoDA) variants on the 700M model size. All models use a scheduler that warms up to a maximum learning rate of 3e-4 in 2k training steps, then decay to 3e-5 following the cosine schedule. We present experimental results in Table 3. To provide a fair comparison, we supplement the vanilla attention mechanism (OLMo2) as a baseline (row 1). Because the extra FFN KV projection introduces additional parameters, we also report the more-parameter baseline (row 2) with two additional layers. These methods introduce a comparable number of parameters/FLOPs than the proposed MoDA models.

From Table 3, we can observe that: (i) Depth KV significantly improves performance. Our method (row 3) keeps the same number of parameters as the baseline (row 1), but insert each token’s depth KV into the attention computation. Note that we directly reuse the preceding layer’s sequence KV as the depth KV, which would not introduce additional projection parameters. With only 0.12% extra FLOPs, it improves 0.41 train PPL, 0.11 C4 validation PPL, and 1.17 downstream averaged metrics (row 1 vs. row 3). (ii) FFN layers’ depth KV matters. Experiment in row 3 only considers treat the preceding attention layers’ KV as the depth KV, which ignores the FFN layers. We further add additional KV projections to enhance the original FFN , which projects the FFN’s input X to its corresponding depth keys/values. Comparing row 3

10

<!-- page 11 of 18 -->

Table 4 Performance of the proposed MoDA models with varying model sizes on the downstream benchmarks. We train the 700M and 1.5B models on the 400B tokens of OLMo2 dataset. The width D, GQA group size G, sequence length T are set to 1024, 2, and 4096, respectively. We mark the best performance with the bold font.

<table><tr><td>Model</td><td>PIQA</td><td>Hella- Swag</td><td>Wino- Grade</td><td>OpenBook- QA</td><td>BoolQA</td><td>SciQ</td><td>ARC-E</td><td>ARC-C</td><td>COPA</td><td>MMLU</td><td>Average</td></tr><tr><td colspan="10">700M Models</td></tr><tr><td>(1) OLMo2</td><td>73.72</td><td>58.77</td><td>55.33</td><td>35.60</td><td>56.24</td><td>89.50</td><td>66.84</td><td>33.44</td><td>77.00</td><td>24.69</td><td>57.11</td></tr><tr><td>Ours (2)</td><td>73.39</td><td>59.19</td><td>60.22</td><td>37.20</td><td>59.33</td><td>89.60</td><td>67.37</td><td>34.78</td><td>82.00</td><td>25.61</td><td>58.87</td></tr><tr><td colspan="10">1.5B Models</td></tr><tr><td>(3) OLMo2</td><td>76.55</td><td>65.86</td><td>63.22</td><td>38.80</td><td>63.61</td><td>90.60</td><td>72.98</td><td>42.47</td><td>81.00</td><td>27.73</td><td>62.28</td></tr><tr><td>Ours (4)</td><td>76.82</td><td>66.24</td><td>65.59</td><td>41.60</td><td>67.34</td><td>92.10</td><td>72.81</td><td>46.82</td><td>85.00</td><td>29.59</td><td>64.39</td></tr></table>

Table 5 Per-domain validation perplexity of the proposed MoDA models with varying model sizes. We train the 700M and 1.5B models on the 400B tokens of OLMo2 dataset. The width D, GQA group size G, sequence length T are set to 1024, 2, and 4096, respectively. Lower perplexity indicates better performance and is marked with the bold font.

<table><tbody><tr><td>Model</td><td>C4</td><td>ICE</td><td>m2d2-s2orc</td><td>Pile</td><td>Wiki-text</td><td>Books</td><td>CC</td><td>peS2o</td><td>Reddit</td><td>Stack</td><td>Average</td></tr><tr><td colspan="12">700M Models</td></tr><tr><td>(1) OLMo2</td><td>18.32</td><td>17.43</td><td>24.37</td><td>9.53</td><td>12.26</td><td>16.78</td><td>20.53</td><td>9.17</td><td>23.84</td><td>3.93</td><td>15.61</td></tr><tr><td>(2) Ours</td><td>18.29</td><td>17.24</td><td>23.64</td><td>9.48</td><td>12.06</td><td>16.58</td><td>20.52</td><td>9.14</td><td>23.75</td><td>3.90</td><td>15.46</td></tr><tr><td colspan="12">1.5B Models</td></tr><tr><td>(3) OLMo2</td><td>16.16</td><td>15.37</td><td>21.10</td><td>8.45</td><td>10.41</td><td>14.19</td><td>18.13</td><td>8.19</td><td>21.21</td><td>3.57</td><td>13.67</td></tr><tr><td>(4) Ours</td><td>15.97</td><td>15.08</td><td>20.92</td><td>8.33</td><td>10.16</td><td>13.95</td><td>17.88</td><td>8.09</td><td>20.85</td><td>3.52</td><td>13.47</td></tr></tbody></table>

and row 4, we can observe that incorporating KV from FFN improves 0.18 train PPL, 0.27 C4 validation PPL, and 0.77 downstream averaged metrics. While comparing row 4 with more-parameter baseline (row 2), it improves 0.37 train PPL, 0.10 C4 validation PPL, and 1.76 downstream averaged metrics. Notably, row 4 has similar number of parameters/FLOPs as row 2, but achieves better performance, which demonstrates that FFN’s depth information also contributes to the mixture-of-depths attention (MoDA). (iii) Extra Attn KV Projection is overly saturated. Based on the row 4, we further introduce additional depth KV projection, which specifically projects the attention layers’ input X to the depth keys/values. Comparing row 4 and row 5, we can observe that incorporating Extra Attn KV Projection only improves 0.07 train PPL, 0.04 C4 validation PPL, and 0.10 downstream averaged metrics. However, this modification introduces a non-trivial overhead (from 705.7M to 742.4M parameters and from 8.33T to 8.63T FLOPs), indicating that the additional attention-side depth projection is close to saturation.

Overall, these experiments reveal a clear design principle for MoDA: injecting depth information is effective, but the gains are highly sensitive to where additional projections are introduced. In particular, reusing attention-side depth KV already provides strong improvements at almost no cost, while adding FFN-side depth KV yields the best accuracy-efficiency trade-off. By contrast, introducing extra attention KV projections brings only marginal gains with noticeable parameter/FLOPs overhead. Therefore, we adopt the setting in row 4 as the default MoDA variant in the following scaling up experiments (Section 4.2.2).

## 4.2.2 Scaling MoDA with Model Size

We study whether the gains of MoDA persist when scaling model size from 700M to 1.5B under the same training budget of 400B tokens. We report downstream benchmark results in Table 4 and domain-level validation perplexity in Table 5. From these two tables, we can observe that: (i) MoDA provides stable average gains on downstream benchmarks across model scales. For 700M models, row 1 v.s. row 2 in Table 4 improves the average from 57.11 to 58.87, which is +1.76. For 1.5B models, row 3 v.s. row 4 improves the average from 62.28 to 64.39, which is +2.11. (ii) Downstream gains are broadly observed across commonsense, reasoning, and broad-knowledge tasks. On commonsense and causal discrimination

11

<!-- page 12 of 18 -->

Table 6 Layer-number analysis of MoDA under deeper (48-layer) and shallower (24-layer) model settings. We compare vanilla attention (OLMo2) and MoDA variants with different MoDA choices, under both pre-norm and post-norm configurations. Models are trained with the same data recipe, and we report parameter count, FLOPs, and FineWeb-Edu validation loss. Across both depth regimes, introducing Depth KV consistently improves validation loss, and adding Extra FFN KV Projection yields further gains at moderate compute overhead.

<table><tr><td>Model</td><td>Layer</td><td>Norm</td><td colspan="3">Mixture-of-Depths Attention (MoDA) Sequence KV Extra FFN KV Proj. Depth KV</td><td>Params (M)</td><td>FLOPs (G)</td><td>FineWeb-Edu Val Loss</td></tr><tr><td colspan="10">Experiments with Deeper Models (48 Layers)</td></tr><tr><td>OLMo2 (1)</td><td>48</td><td>prenorm</td><td></td><td></td><td></td><td>123.38</td><td>136.61</td><td>3.3800</td></tr><tr><td>OLMo2 (2)</td><td>48</td><td>postnorm</td><td></td><td></td><td></td><td>123.38</td><td>136.61</td><td>3.4062</td></tr><tr><td>(3) Ours</td><td>48</td><td>prenorm</td><td></td><td>V</td><td></td><td>123.38</td><td>137.89</td><td>3.3759</td></tr><tr><td>Ours (4)</td><td>48</td><td>postnorm</td><td></td><td>V</td><td></td><td>123.38</td><td>137.89</td><td>3.3653</td></tr><tr><td>(5) Ours</td><td>48</td><td>prenorm</td><td></td><td>V L</td><td></td><td>128.11</td><td>144.00</td><td>3.3656</td></tr><tr><td>(6) Ours</td><td>48</td><td>postnorm</td><td></td><td></td><td></td><td>128.11</td><td>144.00</td><td>3.3484</td></tr><tr><td colspan="9">Experiments with Shallower Models (24 Layers)</td></tr><tr><td>OLMo2 (7)</td><td>24</td><td>postnorm</td><td>V</td><td></td><td></td><td>71.35</td><td>78.19</td><td>3.4740</td></tr><tr><td>Ours (8)</td><td>24</td><td>postnorm</td><td></td><td></td><td></td><td>71.35</td><td>78.51</td><td>3.4537</td></tr><tr><td>Ours (9)</td><td>24</td><td>postnorm</td><td></td><td></td><td>V</td><td>73.72</td><td>81.24</td><td>3.4338</td></tr></table>

tasks, the gains on HellaSwag, WinoGrande, and COPA are +0.42, +4.89, and +5.00 at 700M, and +0.38, +2.37, and +4.00 at 1.5B. On science-oriented and harder reasoning tasks, the gains on OpenBookQA, ARC-C, and SciQ are +1.60, +1.34, and +0.10 at 700M, and +2.80, +4.35, and +1.50 at 1.5B. We also observe consistent gains on broad-knowledge benchmarks, including BoolQ with +3.09 and +3.73, and MMLU with +0.92 and +1.86, for 700M and 1.5B, respectively. (iii) Validation perplexity gains are broad and consistent across domains. In Table 5, row 1 v.s. row 2 at 700M lowers average PPL from 15.61 to 15.46 and improves all ten domains. The largest 700M reduction appears on m2d2-s2orc, where PPL decreases from 24.37 to 23.64. At 1.5B, row 3 v.s. row 4 lowers average PPL from 13.67 to 13.47 and also improves all ten domains. Notable 1.5B reductions appear on Reddit from 21.21 to 20.85, on ICE from 15.37 to 15.08, and on Wiki-text from 10.41 to 10.16.

Overall, the two tables provide consistent evidence from complementary evaluation views. Table 4 shows improvements on end-task performance, while Table 5 shows improved language modeling quality across diverse domains.

## 4.3 Analysis

## 4.3.1 Analyzing MoDA with Layer Number

To study whether MoDA remains effective under different depth budgets, we conduct layer-number experiments on small models using the FineWeb-Edu data pipeline. We reserve an additional held-out split from FineWeb-Edu for validation and report validation loss for all settings. Specifically, we evaluate both deeper models (48 layers) and shallower models (24 layers), and compare vanilla attention with MoDA variants under pre-norm/post-norm configurations. For all runs in this subsection, the model width is 384, the number of query heads is 6, and the number of key/value heads is 2.

From the layer-number results, we observe that: (i) Depth KV consistently improves validation loss across different layer numbers. For 48-layer models, adding Depth KV reduces loss from 3.3800 to 3.3759 in pre-norm setting (row 1 vs. row 3), and from 3.4062 to 3.3653 in post-norm setting (row 2 vs. row 4). For 24-layer models, adding Depth KV also reduces loss from 3.4740 to 3.4537 (row 7 vs. row 8). (ii) In deeper models, post-norm benefits more from Depth KV than pre-norm. At 48 layers, row 2 vs. row 4 gives a loss reduction of 0.0409 in post-norm, while row 1 vs. row 3 gives 0.0041 in pre-norm. This indicates that Depth KV has stronger optimization impact in the post-norm configuration for deeper stacks. (iii) Extra FFN KV Projection provides additional gains on top of Depth KV. For 48-layer models, adding Extra FFN KV Projection further reduces loss from 3.3759 to 3.3656 in pre-norm (row 3 vs. row 5), and from 3.3653 to 3.3484 in post-norm (row 4 vs. row 6). For 24-layer models, it further reduces loss from

12

<!-- page 13 of 18 -->

Table 7 Ablation of the proposed kernel implementation strategies under a fixed configuration. Each row incrementally enables one optimization component: (1) naive PyTorch baseline, (2) Flash-compatible depth-KV layout, (3) Flashcompatible & chunk-aware depth-KV layout, and (4) Flash-compatible & chunk-aware & group-aware indexing. We report end-to-end “forward&backward” runtime in milliseconds (ms), where lower is better and the best performance is marked with the bold font. Experiments are run on a single A100 GPU with bfloat16 under fixed setting $B { = } 1 ,   T { = } 1 0 2 4 ,   G { = } 8 ,   H _ { q } { = } 6 4 ,   H _ { k } { = } 8 ,   d { = } 6 4 ,   L { = } 6 4 ,   C { = } 6 4$

| No. | Naive Torch Flash-Compatible Chunk-Awa | re Group-Aware Time (ms) |
| --- | --- | --- |
|  | B=1, T=1024, G=8, H<sub>q</sub>=64, H<sub>k</sub>=8, d= | 64, L=64, C=64 |
| (1) | ✔ | 2128.900 |
| (2) | ✔ | 13.102 |
| (3) | ✔ ✔ | 6.286 |
| (4) | ✔ ✔ | ✔ 1.460 |

3.4537 to 3.4338 (row 8 vs. row 9). Overall, these results show that MoDA remains effective under layer scaling, and FFN-side depth information brings additional gains when compute budget allows.

## 4.3.2 Analyzing MoDA with Attention Visualization

To better understand how MoDA changes token interactions, we visualize attention heatmaps for the 700M model trained on 400B tokens (Fig. 5). Under the combined-softmax formulation, each query attends over the concatenated Sequence KV | Depth KV space (red dashed line indicates the boundary). Notably, the depth-KV part contains both attention KV and FFN KV.

From the heatmaps, we observe non-trivial and persistent attention mass on the depth-KV block, especially in middle and late layers. This indicates that the model actively retrieves cross-layer depth information instead of relying only on sequence-local context. We also find a complementary pattern: heads with sharper diagonal sequence attention still allocate part of probability to depth slots, while broader heads tend to rely more heavily on depth-KV entries.

Another important observation is that MoDA exhibits attention patterns that differ from the typical attention sink behavior observed in the visualized heads. Rather than collapsing a large fraction of probability mass onto a few fixed sink positions, the attention in these heads appears to be distributed more broadly across sequence and depth slots, including slots that may be relevant to the task.

This qualitative difference suggests that MoDA may alter how attention mass is allocated in long-context settings. In particular, the visualization indicates that some probability mass is redistributed away from fixed sink positions toward sequence/depth locations that potentially carry useful information. While these patterns are intriguing, their precise functional role remains unclear and warrants further investigation.

Overall, the visualization is consistent with the core intuition of MoDA: depth information can serve as a complementary retrieval channel to standard sequence attention. At the same time, the changed attention-sink pattern may point to additional mechanisms or insights beyond the original design motivation, which should be studied more carefully in future work.

## 4.3.3 Analyzing MoDA with Efficiency

To quantify the practical efficiency contribution of each kernel design, we perform an incremental ablation and report end-to-end “forward&backward” runtime in Table 7. All experiments are conducted on a single A100 GPU with bfloat16 under fixed setting B=1, T=1024, G=8, $H _ { q } { = } 6 4$ , H<sub>k</sub>=8, d=64, L=64, C=64. Noting that naive PyTorch implementation is not optimized for efficiency, we only report the comparison under a short sequence length, i.e., T=1024.

From Table 7, we observe that: (i) Flash-compatible depth-KV layout already provides orders-of-magnitude acceleration over naive implementation. Row 1 vs. row 2 reduces runtime from 2128.900 ms to 13.102 ms, i.e., about 162.5× faster. (ii) Chunk-aware depth-KV layout further improves

13

<!-- page 14 of 18 -->

Mixture-of-depth Attention (MoDA) Heatmaps | combined-softmax | Layers=[0, 11, 23, 35]

![Image block](doc:9da0521/tier:basic/page:14/block:2)

Figure 5 Mixture-of-Depths Attention (MoDA) heatmaps with the combined-softmax formulation. Columns correspond to uniformly sampled layers {0, 11, 23, 35}, and rows correspond to randomly selected heads in each layer. The first column shows attention over sequence KV only, while the other columns show concatenated Sequence KV | Depth KV ; the red dashed line marks the boundary between the two KV blocks. Across layers and heads, substantial attention mass is consistently assigned to the depth-KV block, indicating that MoDA effectively leverages depth information in addition to standard sequence attention.

14

<!-- page 15 of 18 -->

efficiency by reducing memory-access overhead. On top of Flash compatibility, row 2 vs. row 3 lowers runtime from 13.102 ms to 6.286 ms, corresponding to a 52.0% reduction. (iii) Group-aware indexing is essential for fully exploiting group reusing mechanism. Adding group-aware indexing (row 3 vs. row 4) further reduces runtime from 6.286 ms to 1.460 ms, giving an additional 4.31× speedup. Overall, combining all three optimizations yields the best runtime and achieves about 1458× end-to-end speedup over the naive PyTorch baseline (row 1 vs. row 4).

## 5 Conclusion

In this paper, we present MoDA, a unified depth-aware attention mechanism for LLM to improve depth-wise information aggregating and mitigate depth-efficiency gaps from optimization difficulty and information dilution. We further develop a hardware-aware fused kernel with unified online-softmax states, chunk-aware depth-KV layout, and group-aware indexing to maintain efficient long-context execution. Experiments on 700M and 1.5B models trained with the OLMo2 recipe show consistent gains in perplexity and downstream performance under modest overhead. These results suggest that explicit retrieval of historical depth information is a practical and effective primitive for scaling Transformer depth. We will release the full implementation of MoDA, and we hope it will serve as a foundation for building stronger large language models in the open-source community. Beyond language modeling, MoDA is architecture-agnostic and can be readily integrated into multimodal intelligence, visual understanding, and world models, where Transformers are increasingly adopted. We believe that principled depth-aware information aggregating will bring broad and lasting benefits across these diverse domains.

## 6 Discussion

## 6.1 Scaling MoDA for Industrial Training via Advanced CUDA Engineering

Although the current hardware-aware MoDA kernel already achieves competitive efficiency against FlashAttention-2, it is not yet the endpoint for industrial-scale training, e.g., trillion-parameter models. In large production runs, additional CUDA engineering remains critical, including improved memory scheduling, deeper computation pipelining, and tighter overlap between fused attention kernels and distributed communication. These optimizations do not change the algorithmic behavior of MoDA, but can further reduce memory stalls and kernel-launch overhead, improve end-to-end throughput, and increase cluster-level training efficiency. Therefore, we view future CUDA optimization as an important direction for turning MoDA from an efficient research operator into a robust primitive for industrial LLM training.

## 6.2 Mitigating Memory Bottlenecks with Bounded Depth-KV Slot Caching

When scaling to very deep networks, caching all depth-KV states from all historical layers introduces substantial memory and bandwidth overhead. The cost grows linearly with depth, and can become the dominant bottleneck in long-context training and serving. As a result, full depth-KV caching is increasingly hard to sustain at industrial scale.

A practical direction is to use a fixed-size Depth KV slot buffer. Instead of storing all depth-KV entries, each query only attends to a bounded set of slots. The slot budget is fixed to S, where $S \ll L$ , and the system dynamically decides which depth-KV entries are kept. Two policies are natural. One is dynamic selection, which scores candidate depth-KV entries by utility and keeps the top-S entries. The other is a sliding-window policy, which keeps the most recent depth-KV entries and evicts older ones. A hybrid design can also be used, where part of the slots are reserved for recency and the rest for high-score global memories.

This design changes the effective depth memory from an unbounded cache to a bounded cache. The memory and bandwidth terms move from depth-dependent scaling to slot-dependent scaling. It also provides a stable tensor shape for fused kernel implementation. In practice, the key challenge is the quality of slot assignment. Future work should study how to train the selection policy jointly with MoDA, and how to balance quality, latency, and hardware efficiency under a fixed slot budget.

15

<!-- page 16 of 18 -->

## References

[1] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. arXiv:2303.08774, 2023.

[2] Joshua Ainslie, James Lee-Thorp, Michiel De Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints. In EMNLP, 2023.

[3] Sören Auer, Dante AC Barone, Cassiano Bartz, Eduardo G Cortes, Mohamad Yaser Jaradeh, Oliver Karras, Manolis Koubarakis, Dmitry Mouromtsev, Dmitrii Pliukhin, Daniil Radyush, et al. The sciqa scientific question answering benchmark for scholarly knowledge. Scientific Reports, 2023.

[4] Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, et al. Qwen technical report. arXiv:2309.16609, 2023.

[5] Yonatan Bisk, Rowan Zellers, Jianfeng Gao, Yejin Choi, et al. Piqa: Reasoning about physical commonsense in natural language. In AAAI, 2020.

[6] Chen Chen and Lai Wei. Post-layernorm is back: Stable, expressive, and deep. arXiv:2601.19895, 2026.

[7] Yunpeng Chen, Jianan Li, Huaxin Xiao, Xiaojie Jin, Shuicheng Yan, and Jiashi Feng. Dual path networks. NeurIPS, 2017.

[8] Rewon Child, Scott Gray, Alec Radford, and Ilya Sutskever. Generating long sequences with sparse transformers. arXiv:1904.10509, 2019.

[9] Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. Boolq: Exploring the surprising difficulty of natural yes/no questions. In ACL, 2019.

[10] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge. arXiv:1803.05457, 2018.

[11] Zihang Dai, Zhilin Yang, Yiming Yang, Jaime G Carbonell, Quoc Le, and Ruslan Salakhutdinov. Transformer-xl: Attentive language models beyond a fixed-length context. In ACL, 2019.

[12] Tri Dao. Flashattention-2: Faster attention with better parallelism and work partitioning. arXiv:2307.08691, 2023.

[13] Tri Dao, Dan Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. Flashattention: Fast and memory-efficient exact attention with io-awareness. NeurIPS, 2022.

[14] Leo Gao, Stella Biderman, Sid Black, Laurence Golding, Travis Hoppe, Charles Foster, Jason Phang, Horace He, Anish Thite, Noa Nabeshima, et al. The pile: An 800gb dataset of diverse text for language modeling. arXiv:2101.00027, 2020.

[15] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv:2501.12948, 2025.

[16] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In CVPR, 2016.

[17] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. arXiv:2009.03300, 2020.

[18] Joel Hestness, Sharan Narang, Newsha Ardalani, Gregory Diamos, Heewoo Jun, Hassan Kianinejad, Md Mostofa Ali Patwary, Yang Yang, and Yanqi Zhou. Deep learning scaling is predictable, empirically. arXiv:1712.00409, 2017.

[19] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training compute-optimal large language models. arXiv:2203.15556, 2022.

[20] Gao Huang, Zhuang Liu, Laurens Van Der Maaten, and Kilian Q Weinberger. Densely connected convolutional networks. In CVPR, 2017.

16

<!-- page 17 of 18 -->

[21] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. arXiv:2001.08361, 2020.

[22] Baisheng Li, Banggu Wu, Bole Ma, Bowen Xiao, Chaoyi Zhang, Cheng Li, Chengyi Wang, Chengyin Xu, Chi Zhang, Chong Hu, et al. Virtual width networks. arXiv:2511.11238, 2025.

[23] Aixin Liu, Bei Feng, Bin Wang, Bingxuan Wang, Bo Liu, Chenggang Zhao, Chengqi Dengr, Chong Ruan, Damai Dai, Daya Guo, et al. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model. arXiv:2405.04434, 2024.

[24] Kyle Lo, Lucy Lu Wang, Mark Neumann, Rodney Kinney, and Daniel S Weld. S2orc: The semantic scholar open research corpus. In ACL, pages 4969–4983, 2020.

[25] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In ICLR, 2019.

[26] Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? a new dataset for open book question answering. In EMNLP, 2018.

[27] Team OLMo, Pete Walsh, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Shane Arora, Akshita Bhagia, Yuling Gu, Shengyi Huang, Matt Jordan, et al. 2 olmo 2 furious. arXiv:2501.00656, 2024.

[28] Matteo Pagliardini, Amirkeivan Mohtashami, Francois Fleuret, and Martin Jaggi. Denseformer: Enhancing information flow in transformers via depth weighted averaging. NeurIPS, 2024.

[29] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. Pytorch: An imperative style, high-performance deep learning library. NeurIPS, 2019.

[30] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. JMLR, 2020.

[31] Melissa Roemmele, Cosmin Adrian Bejan, and Andrew S Gordon. Choice of plausible alternatives: An evaluation of commonsense causal reasoning. In AAAI, 2011.

[32] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. CACM, 2021.

[33] Karen Simonyan and Andrew Zisserman. Very deep convolutional networks for large-scale image recognition. arXiv:1409.1556, 2014.

[34] Luca Soldaini, Rodney Kinney, Akshita Bhagia, Dustin Schwenk, David Atkinson, Russell Authur, Ben Bogin, Khyathi Chandu, Jennifer Dumas, Yanai Elazar, et al. Dolma: An open corpus of three trillion tokens for language model pretraining research. In ACL, 2024.

[35] Rupesh Kumar Srivastava, Klaus Greff, and Jürgen Schmidhuber. Highway networks. arXiv:1505.00387, 2015.

[36] Christian Szegedy, Wei Liu, Yangqing Jia, Pierre Sermanet, Scott Reed, Dragomir Anguelov, Dumitru Erhan, Vincent Vanhoucke, and Andrew Rabinovich. Going deeper with convolutions. In CVPR, 2015.

[37] Gemini Team, Rohan Anil, Sebastian Borgeaud, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, Katie Millican, et al. Gemini: a family of highly capable multimodal models. arXiv:2312.11805, 2023.

[38] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. Llama: Open and efficient foundation language models. arXiv:2302.13971, 2023.

[39] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. NeurIPS, 2017.

[40] Hongyu Wang, Shuming Ma, Li Dong, Shaohan Huang, Dongdong Zhang, and Furu Wei. Deepnet: Scaling transformers to 1,000 layers. TPAMI, 2024.

[41] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. Efficient streaming language models with attention sinks. arXiv:2309.17453, 2023.

[42] Zhenda Xie, Yixuan Wei, Huanqi Cao, Chenggang Zhao, Chengqi Deng, Jiashi Li, Damai Dai, Huazuo Gao, Jiang Chang, Kuai Yu, et al. mhc: Manifold-constrained hyper-connections. arXiv:2512.24880, 2025.

17

<!-- page 18 of 18 -->

[43] Songlin Yang and Yu Zhang. Fla: A triton-based library for hardware-efficient implementations of linear attention mechanism, 2024. URL [https://github.com/fla-org/flash-linear-attention.](https://github.com/fla-org/flash-linear-attention)

[44] Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated linear attention transformers with hardware-efficient training. arXiv:2312.06635, 2023.

[45] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving mamba2 with delta rule. arXiv:2412.06464, 2024.

[46] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. NeurIPS, 2024.

[47] Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Yuxing Wei, Lean Wang, Zhiping Xiao, et al. Native sparse attention: Hardware-aligned and natively trainable sparse attention. In ACL, 2025.

[48] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. Hellaswag: Can a machine really finish your sentence? In ACL, 2019.

[49] Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, and Xun Zhou. Hyper-connections. ICLR, 2025.

18