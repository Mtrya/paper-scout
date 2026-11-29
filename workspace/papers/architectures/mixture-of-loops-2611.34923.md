<!-- page 1 of 35 -->

arXiv:2611.34923v1 [cs.LG] 25 Nov 2026

ByteDance Seed

# Mixture-of-Loops Transformer

**Lianghui Zhu**<sup>1,2</sup>, **Shijie Wang**<sup>2,†</sup>, **Xinggang Wang**<sup>1</sup>, **Jinze Bai**<sup>2</sup>, **Bo Wang**<sup>3</sup>, **Xiang Bai**<sup>1</sup>

<sup>1</sup>Huazhong University of Science & Technology,<sup>2</sup>ByteDance Seed,<sup>3</sup>University of Toronto

![Image block](doc:f9e4c25/tier:basic/page:1/block:6)

Figure 1 MoLT family. (a) A residual-loop reference carries preceding-loop computation through its recurrent state. (b) MoLT-R combines loop residual with direct MoLA reads of current-loop and preceding-loop local KV for expressivity. (c) MoLT-KV restarts from embeddings and reads preceding-loop memory KV at j < t and current-loop local KV via MoLA for efficiency, enabling single-traversal MoL decoding. (d) U-MoLT pairs a loop KV MoLT Encoder with a causal, cross-only MoLT Decoder, separating memory construction from prediction readout for balanced efficiency and quality. MoLT-R, MoLT-KV, and the U-MoLT encoder show all-layer MoLA under their feedback forms. Feed-forward sublayers and normalization are omitted. See Section 5 for a detailed comparison.

**Abstract:** Looped Transformers boost expressivity by reusing shared layers across loops, yet at the cost of efficiency. Pushing their expressivity–efficiency frontier requires rethinking the core mechanism connecting adjacent loops: What should be passed as a Transformer loops? We introduce Mixture-of-Loops Transformer (MoLT), whose Mixture-of-Loops Attention (MoLA) uses keys and values (KV) as memory for selective reuse across depths and loops. Under loop residual, MoLT-R retains the residual stream and reads local KV across loops for expressivity. Under loop KV, MoLT-KV instead restarts from embeddings and reads current-loop local KV with preceding-loop memory KV at earlier positions for efficiency. MoLT-KV eliminates same-position cross-loop dependence and, paired with loop forcing for parallel training, unlocks single-traversal Mixture-of-Loops (MoL) decoding beyond the training loop horizon. To balance efficiency and quality, we introduce U-shaped MoLT (U-MoLT), which separates memory construction from prediction readout and skips unused decoder traversals without changing predictions. In 400B-token pretraining, U-MoLT outperforms OLMo3 across 700M/1.5B dense and 3B MoE models, achieving 1.7× validation cross-entropy (CE) token efficiency at 700M while improving 3B MoE 10-domain perplexity by 0.75 and 10-task accuracy by 2.1 percentage points. In 100B-token continued pretraining of Qwen3.5-0.8B-Base, our U-MoLT adaptation lowers CE on all 11 domains over the matched baseline with 1.4× mean token efficiency. At inference, U-MoLT with MoL-Hybrid-2 matches non-looped OLMo3 latency at 996.6 vs. 1,000.6 ms on S-size (∼113M) models.

†**Project Lead**

**Correspondence:** [xgwang@hust.edu.cn](mailto:xgwang@hust.edu.cn)

**Code:** [https://github.com/hustvl/MoLT](https://github.com/hustvl/MoLT)

1

<!-- page 2 of 35 -->

![Image block](doc:f9e4c25/tier:basic/page:2/block:1)

![Image block](doc:f9e4c25/tier:basic/page:2/block:2)

Figure 2 Model quality and inference efficiency. (a) Validation perplexity across 10 domains on the left and downstream accuracy across 10 tasks on the right, comparing OLMo3 and U-MoLT at 700M dense and 3B MoE scales after 400B tokens. U-MoLT consistently outperforms OLMo3 at both scales. Each axis is linearly scaled between its observed extrema, labeled at the inner (worst) and outer (best) rings, so that outward indicates better performance. (b) Inference latency in milliseconds of S-size (∼113M) models for 4,096-token prefill and 64 single-token decoding steps. Using 1- and 2-loop parallel prefill followed by single-traversal MoL decoding, MoL-Hybrid-1 and MoL-Hybrid-2 reduce fixed 2-loop latency to a level comparable to single-loop OLMo3.

## 1 Introduction

Model architecture design is fundamentally a tradeoff between expressivity and efficiency. Recent frontier architectures have largely advanced this tradeoff through sparser computation, linear attention, and richer cross-layer connectivity [14, 27, 28, 55, 65, 70]. More recently, looped Transformers have risen to the forefront of architecture design and achieved remarkable success [9, 15, 19, 57, 69, 71]. This stems from reusing parameters across repeated loops for stronger expressivity, though at the cost of efficiency. Building on this paradigm, we pursue next-generation foundation model architectures that combine stronger expressivity with high computational efficiency. Achieving this requires rethinking the core mechanism connecting adjacent loops: What should be passed as a Transformer loops?

The standard answer is loop residual, which passes each loop’s output directly into the next loop. This choice bottlenecks both expressivity and efficiency. Repeatedly compressing computation into a single residual stream causes information dilution across layers and loops, leading to representational degradation. Moreover, each token depends on its own preceding-loop output, forcing inference to run every loop sequentially. Instead of relying solely on a residual stream, our answer is to pass computed keys and values (KV) as memory for selective reuse across depths and loops.

We introduce Mixture-of-Loops Transformer (MoLT), whose Mixture-of-Loops Attention (MoLA) lets each layer jointly attend to KV from different depths and loops (Fig. 1). Under loop residual, MoLT-R keeps the residual stream across loops for maximum expressivity. MoLA directly reads current-loop and preceding-loop local KV at the same token position, mitigating information dilution through selective reuse. When decoding

2

<!-- page 3 of 35 -->

efficiency is the priority, keeping the residual stream still requires sequential loop execution. To remove this bottleneck, we ask whether each loop can start afresh and rely purely on KV memory.

This motivates the loop KV paradigm, in which each loop restarts from embeddings. In MoLT-KV, MoLA jointly reads memory KV projected from the preceding loop’s outputs at strictly earlier positions and currentloop local KV at the current token. We introduce loop forcing to train this paradigm, supervising every loop while training each feedback loop in parallel from preceding-loop memory KV rather than sequentially decoded prefixes. Because each loop restarts from embeddings and reads memory KV only from earlier positions, a token no longer depends on its own preceding-loop output. This unlocks Mixture-of-Loops (MoL) decoding, where each new token skips the preceding loops and traverses the shared stack once. It reads cached prefix memory KV alongside current-loop local KV and appends new memory KV for subsequent tokens, extending looped computation beyond the training loop horizon. For fast prompt processing, MoL-Hybrid decoding further pairs parallel fixed-loop prefill with MoL decoding.

MoLT-KV brings single-traversal decoding to a plain stack while looping all layers. To further lower prefill cost and balance efficiency with quality, we introduce U-shaped MoLT (U-MoLT), inspired by encoder-source reuse in YOCO, Universal YOCO, and DeepSeek’s CED architecture [14, 55, 56]. U-MoLT separates memory construction from prediction readout. It pairs a loop KV MoLT Encoder with a cross-only MoLT Decoder that reads the normalized encoder output through independent per-layer decoder KV projections. The decoder stays outside the encoder loop and does not depend on decoder states at earlier positions. At inference, U-MoLT therefore skips decoder traversals at intermediate loops and non-final prompt positions without changing the next-token prediction.

Across scales and architectures, MoLT pushes the expressivity and efficiency frontier of looped models (Fig. 2). In 400B-token from-scratch pretraining against OLMo3, U-MoLT improves mean validation perplexity and downstream accuracy on 700M dense, 1.5B dense, and 3B mixture-of-experts (MoE) models. At 700M scale, MoLT-R and U-MoLT raise 10-task accuracy by 2.6 and 2.5 percentage points, and U-MoLT matches OLMo3’s final mean validation cross-entropy with 1.7× token efficiency. On 3B MoE models with 660M active parameters, U-MoLT lowers 10-domain perplexity by 0.75 and raises 10-task accuracy by 2.1 percentage points. Beyond pretraining from scratch, we validate cross-architecture continued pretraining on Qwen3.5-0.8B-Base, where U-MoLT reduces validation cross-entropy on all 11 domains over the matched 100B-token baseline with 1.4× mean token efficiency. At inference, MoL-Hybrid decoding eliminates the latency penalty of fixed-loop decoding while preserving prediction quality. On S-size (∼113M) models with 4,096-token prompts and 64 decoding steps, U-MoLT with MoL-Hybrid-2 runs in 996.6 ms, matching non-looped OLMo3 at 1,000.6 ms.

The contributions of this paper are summarized as follows:

• We address the expressivity–efficiency bottleneck of looped Transformers and propose a new family of model architectures, MoLT, spanning MoLT-R (loop residual), MoLT-KV (loop KV), and U-MoLT. Through MoLA, MoLT passes computed KV as memory for selective reuse across depths and loops, while U-MoLT separates memory construction from prediction readout.

• We introduce loop-forcing training and MoL decoding. To our knowledge, MoL decoding is the first single-traversal scheme that runs looped Transformers beyond the training loop horizon. By reading cached prefix memory KV alongside current-loop local KV, it halves shared-stack decoding traversals relative to fixed 2-loop decoding. With parallel prefill, MoL-Hybrid decoding cuts fixed 2-loop latency by 32–50% on S-size MoLT-KV and U-MoLT for 4,096-token prompts and 64 decoding steps, matching non-looped OLMo3 latency.

• We provide extensive empirical evidence and comprehensive ablations showing that MoLT consistently outperforms non-looped baselines across scales and architectures. In 400B-token pretraining against OLMo3 on 700M and 1.5B dense and 3B MoE models, U-MoLT reaches 1.7× token efficiency at 700M, while lowering 10-domain perplexity by 0.75 and raising 10-task accuracy by 2.1 percentage points on 3B MoE. In addition, in 100B-token continued pretraining of Qwen3.5-0.8B-Base, our U-MoLT adaptation reduces validation cross-entropy on all 11 domains over the matched baseline with 1.4× mean token efficiency.

3

<!-- page 4 of 35 -->

## 2 Related Work

Looped Transformers Sharing weights across depth goes back to Universal Transformers and ALBERT [15, 30]. Recent work scales looped language models across dense and MoE architectures [9, 19, 57, 71], varies loop depth through adaptive token routing or elastic compute budgets [2, 24], stabilizes deep unrolls [32, 44], and adapts pretrained models into looped backbones [8, 26, 35]. These approaches primarily carry computation across loops through the residual state. MoLT instead uses KV as memory for selective reuse across depths and loops. As summarized in Table 1, it spans MoLT-R under loop residual, MoLT-KV under loop KV, and the encoder–decoder variant U-MoLT.

Attention across depth Beyond standard residual connections, DenseFormer [42] aggregates earlier layer outputs with static weights, whereas Mixture-of-Depths Attention (MoDA) [70] and Attention Residuals [27] use input-dependent weights. In particular, MoDA jointly reads sequence KV and same-token depth KV within a single pass. In looped architectures, CoTFormer, Dreamer, and RecurTrace expose intermediate representations across repeated computation [29, 38, 59]. In contrast, MoLA unifies cross-loop KV reuse and same-token depth attention within one attention distribution. Under loop residual, MoLT-R augments current-loop local KV with preceding-loop local KV at the same token position, allowing each layer to directly read intermediate representations from earlier layers in the current loop and all layers of the preceding loop. Under loop KV, MoLT-KV pairs current-loop local KV with strict-prefix memory KV from the preceding loop, separating same-token depth attention from cross-loop contextual feedback. Here, feedback refers to passing computed representations from one loop into the next.

Prefix feedback and loop forcing Caching earlier hidden states across segments begins with same-level recurrence in Transformer-XL [13], whereas Staircase Attention and Feedback Transformer expose higher-level representations from earlier chunks or a weighted layer mixture as memory for subsequent tokens [17, 25]. In non-looped Transformers, Layer-Condensed KV Cache (LCKV) shares top-layer KV across condensed layers under a strict-prefix mask [62], and Recurrent Transformer attends to layer-output prefix KV alongside own-input KV within each layer [41]. Parallel iterative refinement has also been studied for latent thought tokens and hidden-state feedback [7, 16, 23, 58, 63, 67], whereas Deep Equilibrium Models solve for fixed points via root finding [3]. MoLT-KV introduces the loop KV paradigm for looped Transformers, pairing strict-prefix memory KV projected per layer from the preceding loop’s output with current-loop local KV at the current token. Through loop forcing, MoLT supervises next-token prediction at every loop from the initial memory-building pass onward, aligning cross-loop representations for recursive reuse beyond the training loop horizon. Combined with embedding restart and strict-prefix masking, this interface yields finite-prefix stabilization in token order without contraction assumptions or iterative root finding (Section B.1).

KV sharing and efficient looped decoding Sharing KV caches reduces memory and computation in deep and looped Transformers. Cross-Layer Attention shares projected KV across adjacent layers [5], and recent looped models reduce KV overhead by updating a shared cache, replaying selected loops, or sharing final-loop KV [12, 33, 45]. Looped Prediction Transformer (LPT) jointly attends to a layer’s first-loop KV cache and a current-loop sliding window, yet still relies on residual feedback and executes all loops sequentially per token [39]. Parallel Loop Transformer (PLT) reduces decoding latency by overlapping loops across token positions via shifted states [61], whereas LoopFold batches multiple loop depths for the same token prefix using predicted loop inputs and a corrector [53]. Rather than executing or overlapping multiple loops per token, MoLT-KV and U-MoLT eliminate same-position cross-loop dependence through embedding restart and strict-prefix memory KV, unlocking single-traversal MoL decoding beyond the training loop horizon. Each new token reads cached prefix memory KV and appends its own memory KV in one traversal. MoL-Hybrid decoding further combines parallel fixed-loop prefill with this single-traversal decoding update, retaining prompt parallelism alongside reduced decoding cost and a single persistent KV history for the shared stack.

Decoder with encoder-sourced KV Separating memory construction from prediction readout reduces both KV storage and prefill computation. YOCO builds a shared global KV cache in a self-decoder and reuses it across a cross-decoder [55], and Universal YOCO loops the self-decoder that constructs this cache [56].

4

<!-- page 5 of 35 -->

Table 1 Architectural comparison with related methods. Each row lists the loop input, sequence KV, same-token depth KV, decoder design, and decoding traversals per generated token. A dash indicates an absent component or a non-looped architecture. In MoLT-KV and U-MoLT, loop 1 reads current-loop sequence KV at $j < t .$ Subsequent feedback loops read memory KV projected per layer from the preceding loop’s output at $j < t ,$ whereas MoL decoding reads cached prefix memory KV projected from earlier tokens’ outputs at $j < t .$ Here enc. and dec. abbreviate encoder and decoder traversals, including self-decoder and cross-decoder stacks.

<table><tbody><tr><td>Method</td><td>Loop input</td><td>Sequence KV</td><td>Depth KV (at t)</td><td>Decoder</td><td>Decode traversals</td></tr><tr><td>MoDA [70]</td><td>-</td><td>Current layer (j ≤ t)</td><td>Earlier layers</td><td>-</td><td>1</td></tr><tr><td>Feedback Transformer [17]</td><td>-</td><td>Layer-mixture memory (j &lt; t)</td><td>-</td><td>-</td><td>1</td></tr><tr><td>LCKV [62]</td><td>-</td><td>Shared top-layer KV (j &lt; t)</td><td>-</td><td>-</td><td>1</td></tr><tr><td rowspan="2">Recurrent Transformer [41]</td><td>-</td><td>Layer-output KV</td><td>Own input (shared</td><td>-</td><td>1</td></tr><tr><td></td><td>(j &lt; t)</td><td>proj.)</td><td></td><td></td></tr><tr><td>LPT [39]</td><td>Residual state</td><td>First-loop + window (j ≤ t)</td><td>-</td><td>-</td><td>N</td></tr><tr><td>PLT [61]</td><td>Shifted residual</td><td>First-loop + gated window</td><td>-</td><td>-</td><td>N (overlapped)</td></tr><tr><td>Universal YOCO [56]</td><td>Residual state</td><td>Self-decoder (j ≤ t)</td><td>-</td><td>Cross-only (shared KV)</td><td>N enc. + 1 dec.</td></tr><tr><td>DeepSeek CED [14]</td><td>-</td><td>Encoder (j ≤ t)</td><td>-</td><td>Per-layer KV + local attn.</td><td>1 enc. + 1 dec.</td></tr><tr><td rowspan="2">MoLT-R</td><td>Residual state</td><td>Current-loop</td><td>Current-loop &amp;</td><td>-</td><td>N</td></tr><tr><td></td><td>(j ≤ t)</td><td>preceding-loop local KV</td><td></td><td></td></tr><tr><td rowspan="2">MoLT-KV</td><td>Embedding restart</td><td>Loop-output</td><td>Current-loop local KV</td><td>-</td><td>1 (MoL)</td></tr><tr><td></td><td>memory KV</td><td>(incl. own)</td><td></td><td></td></tr><tr><td rowspan="2">U-MoLT</td><td>Embedding restart</td><td>Loop-output</td><td>Current-loop local KV</td><td>Cross-only</td><td>1 enc. + 1 dec.</td></tr><tr><td></td><td>memory KV</td><td>(incl. own)</td><td>(per-layer KV)</td><td>(MoL)</td></tr></tbody></table>

DeepSeek-V4.1-Flash (CED) applies per-layer projections from the encoder output for global attention while retaining decoder-local sliding-window attention [14]. LooM repeats decoder layers after the first over a fixed global memory [64], whereas Looped CED repeats the encoder while still evaluating all encoder rounds per token at inference [31]. U-MoLT avoids both multi-loop decoding and cross-position decoder coupling. Its loop KV MoLT Encoder enables single-traversal MoL decoding with one encoder–decoder pass per generated token, while its causal, cross-only MoLT Decoder reads the normalized encoder output through independent per-layer decoder KV projections outside the encoder feedback path. U-MoLT can therefore omit unused decoder traversals at earlier prompt positions and intermediate loops without changing requested predictions.

## 3 Mixture-of-Loops Transformer

Given tokens $x _ { 0 } , \ldots , x _ { T - 1 }$ , a looped Transformer repeatedly applies a shared network to produce representations for predicting $x _ { t + 1 }$ from $x   \leq   t$ . Each pass through the shared network is called a loop. Passing computation from one loop into the next is referred to as cross-loop feedback, and we call subsequent loops after the first feedback loops. In the residual-feedback Loop Model, each loop passes its final state to the next. Its intermediate representations are not retained for direct reads in later loops, and each token remains dependent on its own preceding-loop state.

We introduce Mixture-of-Loops Transformer (MoLT), which uses KV as memory for selective reuse across depths and loops through Mixture-of-Loops Attention (MoLA) (Figs. 1 and 3). MoLT-R carries the preceding residual state forward and exposes retained local KV, while MoLT-KV restarts from embeddings and receives earlier-loop context through strict-prefix memory KV. Both are plain MoLT models: their shared loop stack has MoLA at every layer and feeds directly into the prediction head. U-shaped MoLT (U-MoLT) separates

5

<!-- page 6 of 35 -->

memory construction from prediction readout. Its MoLT Encoder uses loop KV to build feedback memory across loops, while its separate MoLT Decoder reads the encoder output to predict the next token. MoLT-R prioritizes expressivity, MoLT-KV brings single-traversal decoding to a plain stack, and U-MoLT balances efficiency and quality through an encoder–decoder split, as compared in Section 5. We first define the feedback interfaces and the attention computation they support (Sections 3.1 and 3.2), separate memory construction from prediction readout (Section 3.3), and then present loop-forcing training and MoL decoding (Sections 3.4 and 3.5).

Visible Attention Relationships across Loops and Depths

![Chart block](doc:f9e4c25/tier:basic/page:6/block:3)

Figure 3 Visible attention relationships across loops and depths. Columns index tokens and numbered rows index layers within each loop. The highlighted query Q lies at layer $\ell = 2$ and token $t = 3$ in loop $r > 2 ,$ with full-history local KV shown. (a) The Loop Model reads current-loop sequence KV at $j \leq t.   (b)$ MoLT-R additionally reads earlier current-loop local KV and all preceding-loop local KV at token t. (c) MoLT-KV reads memory KV projected from $z ^ { r - 1 }$ only at $j < t ,$ with the cross marking the excluded diagonal, together with current-loop local KV including the layer’s own KV at t. (d) U-MoLT keeps this visibility in the MoLT Encoder and adds a decoder query $Q _ { D }$ , whose stack starts from the raw encoder output $X ^ { r , L _ { E } }$ and reads decoder KV projected from $z ^ { r }$ at $j \leq t$ (blue arrow). See Section 5 for a detailed comparison.

## 3.1 Loop Residual and Loop KV

A feedback interface determines what a loop retains and how the next loop receives it. Each loop initializes a residual stream, applies L blocks of MoLA and feed-forward, and produces an output for prediction and subsequent feedback. We index loops by $r \geq 1$ and layers by $\ell   \in   \{ 0 , \ldots , L   -   1 \}$ . Layers have distinct parameters within a loop and share those parameters across loops. We write $X ^ { r , \ell }$ for the residual stream entering layer ℓ and $z ^ { r }$ for the normalized loop output. We write MoL $\operatorname { _ { \ell } A } _ { \ell } ( X , { \mathcal { S } } , { \mathcal { D } } )$ with three arguments: the layer input X, the sequence KV sources $\mathcal { S } ,$ and the depth KV sources D. MoLA projects its query from X and jointly reads the KV supplied by $\mathcal { S }$ and D. These collections contain the selected sources’ projected KV pairs, with key normalization and RoPE already applied. We omit the query indices $( r , \ell , t )$ on the source collections below, and ⊔ concatenates their KV pairs. MoLA returns the attention update after head concatenation and output projection. FFN denotes the feed-forward sublayer. For clarity, the layer updates and projections

6

<!-- page 7 of 35 -->

below omit standard block normalization. The two feedback forms differ in how the retained computation enters this shared network.

Loop residual Passing a loop’s final state into the next loop provides a direct way to carry its computation forward. MoLT-R follows this residual feedback path and also retains local KV to make intermediate representations directly readable. Its sequence KV sources $\mathcal { S } _ { X }$ are the current layer inputs $X _ { j } ^ { r , \ell }$ at $j \leq t ,$ represented by their local KV projections. The subscript X identifies the representation supplying these KV. Its depth KV sources are $\mathcal { D } _ { \mathrm { c u r } } ^ { < \ell }$ and $\mathcal { D } _ { \mathrm { p r e v } }$ . Here $\mathcal { D } _ { \mathrm { c u r } } ^ { < \ell }$ contains current-loop local KV projected from earlier-layer inputs $X _ { t } ^ { r , k }$ with $0 \leq k < \ell ,$ and $\mathcal { D } _ { \mathrm { p r e v } }$ contains preceding-loop local KV retained from all layers $X _ { t } ^ { r - 1 , k }$ with $0 \leq k < L$ . We call the reading layer’s local KV projected from $X _ { t } ^ { r , \ell }$ its own KV. Because own KV are already included in $\mathcal { S } _ { X }$ , they are not added to $\mathcal { D } _ { \mathrm { c u r } } ^ { < \ell }$ . The initial state is $e ( x _ { t } )$ in loop 1 and $z _ { t } ^ { r - 1 }$ thereafter:

$$
\begin{aligned} { X _ { t } ^ { r , 0 } =  \begin{cases} { e ( x _ { t } ) , } & { r = 1 , } \\ { z _ { t } ^ { r - 1 } , } & { r > 1 , } \\ \end{cases}  \qquad \widehat { X } _ { t } ^ { r , \ell } = X _ { t } ^ { r , \ell } + \operatorname { M o L A } _ { \ell } } & { { } \left( X _ { t } ^ { r , \ell } , \mathcal { S } _ { X } , \mathcal { D } _ { \operatorname { c u r } } ^ { < \ell } \sqcup \mathcal { D } _ { \operatorname { p r e v } } \right) , } \\ { X _ { t } ^ { r , \ell + 1 } = \widehat { X } _ { t } ^ { r , \ell } + \operatorname { F F N } _ { \ell } } & { { } \left( \widehat { X } _ { t } ^ { r , \ell } \right) , \qquad z ^ { r } = \operatorname { N o r m } ( X ^ { r , L } ) . } \\ \end{aligned}\tag{1}
$$

Here $e ( x _ { t } )$ denotes the token embedding, $\hat { X } ^ { r , \ell }$ is the residual stream after the attention update, and Norm is an affine RMSNorm. For $r = 1 ,   \mathcal { D } _ { \mathrm { p r e v } } = \varnothing$ because no preceding-loop local KV exist. The residual carries the preceding loop’s output, while attention selectively reads current-loop and preceding-loop local KV.

Loop KV MoLT-KV reuses earlier computation as memory while allowing each loop to start afresh from embeddings. It reads memory KV projected from the preceding loop’s normalized output only at $j < t .$ Embedding restart removes the preceding residual state at t, and the strict-prefix mask excludes that position from memory reads. Together, these rules remove same-position cross-loop dependence while retaining contextual feedback.

Each completed loop supplies the memory representation for the next. Its sequence KV sources $S _ { \mathrm { m e m } }$ are the preceding-loop outputs $z _ { j } ^ { r - 1 }$ at $j < t ,$ represented by layer $\ell ^ { \flat } \mathrm { s }$ memory KV projections. In contrast to MoLT-R’s $\mathcal { D } _ { \mathrm { c u r } } ^ { < \ell }$ , its depth KV sources $\mathcal { D } _ { \mathrm { c u r } }$ contain current-loop local KV projected from $X _ { t } ^ { r , k }$ with $0 \leq k \leq \ell .$ including own KV at $k = \ell .$ For feedback loops $( r > 1 )$ , the forward computation is

$$
\begin{aligned} { } & { { } X _ { t } ^ { r , 0 } = e ( x _ { t } ) , \qquad \widehat { X } _ { t } ^ { r , \ell } = X _ { t } ^ { r , \ell } + \operatorname { M o L A } _ { \ell } \Bigl ( X _ { t } ^ { r , \ell } , \mathcal { S } _ { \operatorname { m e m } } , \mathcal { D } _ { \operatorname { c u r } } \Bigr ) , } \\ { } & { { } \qquad X _ { t } ^ { r , \ell + 1 } = \widehat { X } _ { t } ^ { r , \ell } + \operatorname { F F N } _ { \ell } \Bigl ( \widehat { X } _ { t } ^ { r , \ell } \Bigr ) , \qquad z ^ { r } = \operatorname { N o r m } ( X ^ { r , L } ) . } \\ \end{aligned}\tag{2}
$$

The next loop projects its memory KV from $z ^ { r }$ . This interface separates earlier-token context from the current token’s computation. The first loop uses the same MoLA updates with current-loop sequence KV at $j < t$ in place of $S _ { \mathrm { m e m } }$ . Once the prefix memory is ready, the shared network can therefore compute the current token and use its output to extend that memory.

## 3.2 Mixture-of-Loops Attention

MoLA combines sequence context and same-position depth sources in a single attention distribution, following MoDA’s joint sequence–depth normalization [70]. For a query at loop r, layer ℓ, and position t, we denote the sequence KV sources by $S _ { t } ^ { r , \ell }$ and the depth KV sources by $\mathcal { D } _ { t } ^ { r , \ell }$ . The two feedback forms differ in how they construct these two sources.

Sequence KV Sequence KV provide context along token positions. In loop residual, $\mathcal { S } _ { t } ^ { r , \ell } = \mathcal { S } _ { X }$ contains current-loop sequence KV from the reading layer at $j \leq t ,$ projected from its input $X _ { j } ^ { r , \ell }$

$$
k _ { j , \mathrm { l o c } } ^ { r , \ell } = \mathrm { R o P E } _ { j } \Big ( \mathrm { N o r m } ( X _ { j } ^ { r , \ell } W _ { K , \mathrm { l o c } } ^ { \ell } ) \Big )   , \qquad v _ { j , \mathrm { l o c } } ^ { r , \ell } = X _ { j } ^ { r , \ell } W _ { V , \mathrm { l o c } } ^ { \ell } .\tag{3}
$$

7

<!-- page 8 of 35 -->

Head indices are suppressed throughout. Each query or key projection uses a separate Norm, applied per head, followed by positional rotation $\mathrm { R o P E } _ { j }$

In loop $K V ,$ sequence context instead comes from the preceding loop’s output $z ^ { r - 1 }$ . For feedback loops $( r > 1 )$ the reading layer projects memory KV as

$$
k _ { j , \mathrm { m e m } } ^ { r , \ell } = \mathrm { R o P E } _ { j } \big ( \mathrm { N o r m } ( z _ { j } ^ { r - 1 } W _ { K , \mathrm { m e m } } ^ { \ell } ) \big )   , \qquad v _ { j , \mathrm { m e m } } ^ { r , \ell } = z _ { j } ^ { r - 1 } W _ { V , \mathrm { m e m } } ^ { \ell } .\tag{4}
$$

Its sequence sources $\mathcal { S } _ { t } ^ { r , \ell } = \mathcal { S } _ { \mathrm { m e m } }$ contain these memory KV only at $j < t ,$ excluding the preceding-loop state at the query position. The first loop uses current-loop sequence KV at $j < t$ because preceding-loop memory is unavailable, while retaining the same joint sequence–depth attention.

Depth KV Depth KV make intermediate representations at the current token directly readable. Both feedback forms use the local projections in Eq. (3) at $j = t$ to produce these sources. A layer that supplies local KV is a writer, and a layer that reads them is a reader. Each local KV pair is available before its writer’s attention update and can be retained for later readers.

In loop residual, $\mathcal { D } _ { t } ^ { r , \ell } = \mathcal { D } _ { \mathrm { c u r } } ^ { < \ell } \sqcup \mathcal { D } _ { \mathrm { p r e v } }$ combines the selected current-loop and preceding-loop local KV at t. Unlike loop KV’s memory KV, these preceding-loop local KV retain their original projections without being reprojected from the loop output. Preceding-loop writers may be deeper than the current reader because that loop has already finished. Own KV are already included in $S _ { t } ^ { r , \ell }$ and are not added again. In the first loop, $\mathcal { D } _ { \mathrm { p r e v } } = \mathcal { D }$

In loop $K V ,   \mathcal { D } _ { t } ^ { r , \ell } = \mathcal { D } _ { \mathrm { c u r } }$ contains only local KV produced within the current loop. The full-history default includes all earlier layers at t together with the current layer’s own KV. Own KV supply the current-token input excluded from the strict-prefix sequence sources. Reading these depth sources requires neither the current layer’s attention output nor the preceding-loop state $z _ { t } ^ { r - 1 }$

Joint attention Both feedback forms project the query from the current layer’s input and jointly read $S _ { t } ^ { r , \ell }$ and $\mathcal { D } _ { t } ^ { r , \ell }$ with one attention distribution:

$$
q _ { t } ^ { r , \ell } = \operatorname { R o P E } _ { t } \Bigl ( \operatorname { N o r m } ( X _ { t } ^ { r , \ell } W _ { Q } ^ { \ell } ) \Bigr ) \: , \quad o _ { t } ^ { r , \ell } = \frac { \sum _ { ( k , v ) \in \mathcal { S } _ { t } ^ { r , \ell } \sqcup \mathcal { D } _ { t } ^ { r , \ell } } \operatorname { e x p } ( s ( q _ { t } ^ { r , \ell } , k ) ) v } { \sum _ { ( k , v ) \in \mathcal { S } _ { t } ^ { r , \ell } \sqcup \mathcal { D } _ { t } ^ { r , \ell } } \operatorname { e x p } ( s ( q _ { t } ^ { r , \ell } , k ) ) } .\tag{5}
$$

Here $s ( \boldsymbol { q } , \boldsymbol { k } ) = h ^ { - 1 / 2 } \boldsymbol { q } ^ { \top } \boldsymbol { k }$ , where h is the head width. The query therefore determines how much each source contributes, with no separate learned gate over loops. Concatenating the head outputs and applying the output projection gives the MoLA term in Eqs. (1) and (2). Local KV remain available until all their readers finish.

The shared softmax makes the relative logit scales of sequence and depth sources relevant to their weights. We apply affine RMS QK normalization independently across the dimensions of each query and key head [22, 68], followed by RoPE [54]. Stored depth keys retain their writer’s normalization and rotation, and readers reuse them without further normalization.

## 3.3 U-MoLT: Separating Memory Construction and Prediction Readout

In plain MoLT-KV, the shared stack constructs feedback memory and feeds its output directly to the prediction head. Adding layers to this stack for prediction would also deepen memory construction in every loop. U-MoLT separates these roles by using the loop KV stack as a MoLT Encoder and adding a causal, cross-only MoLT Decoder for prediction, following YOCO’s self-decoder/cross-decoder organization [55]. The encoder has $L _ { E }$ MoLA layers and the decoder has $L _ { D }$ cross-attention layers. The decoder reads the encoder output, while feedback remains determined by the encoder alone $( \mathrm { F i g . ~ 4 } )$ . Prediction readout consists of the prediction head in plain MoLT and the decoder followed by the prediction head in U-MoLT.

The decoder starts from the raw encoder output $Y ^ { r , 0 } = X ^ { r , L _ { E } }$ . Its attention reads decoder KV projected from the normalized encoder output $z ^ { r } = \mathrm { N o r m } ( X ^ { r , L _ { E } } )$ . For layers $d \in \{ 0 , \ldots , L _ { D } - 1 \}$ with residual input

8

<!-- page 9 of 35 -->

![Image block](doc:f9e4c25/tier:basic/page:9/block:1)

Figure 4 U-MoLT separates memory construction from prediction readout. (a) U-MoLT architecture expanding Fig. 1(d) for feedback loop $r > 1$ with all-layer MoLA and full-history local KV. The downward MoLT Encoder restarts from token embeddings, while the upward, cross-only MoLT Decoder starts from the raw encoder output $X ^ { r , L _ { E } }$ . The normalized encoder output $z ^ { r }$ supplies memory KV for the next loop along orange dashed edges and decoder KV along blue edges, while teal edges carry current-loop local KV at token t. (b) MoLT Encoder block at layer ℓ. It concatenates current-loop local KV $\mathcal { D } _ { \mathrm { c u r } }$ from layers $0 \leq k \leq \ell$ at token t with strict-prefix memory KV $\mathcal { S } _ { \mathrm { m e m } }$ projected from $z _ { < t } ^ { r - 1 }$ for $j < t$ via ⊔ in the Mixture-of-Loops Attention kernel. In loop 1, current-loop sequence KV replace $\mathcal { S } _ { \mathrm { m e m } }$ . (c) MoLT Decoder block at layer d. It attends causally to per-layer decoder KV $( k _ { j , \mathrm { e n c } } ^ { r , d } , v _ { j , \mathrm { e n c } } ^ { r , d } )$ for $j \leq t ,$ projected from the normalized encoder output $z _ { \leq t } ^ { r }$ . Block normalization is omitted.

$Y ^ { r , d }$ , the projections are

$$
q _ { t } ^ { r , d } = \operatorname { R o P E } _ { t } \Bigl ( \operatorname { N o r m } ( Y _ { t } ^ { r , d } W _ { Q } ^ { d } ) \Bigr ) \: , \quad k _ { j , \operatorname { e n c } } ^ { r , d } = \operatorname { R o P E } _ { j } \bigl ( \operatorname { N o r m } ( z _ { j } ^ { r } W _ { K , \operatorname { e n c } } ^ { d } ) \bigr ) \: , \quad v _ { j , \operatorname { e n c } } ^ { r , d } = z _ { j } ^ { r } W _ { V , \operatorname { e n c } } ^ { d } .\tag{6}
$$

Decoder layer d reads the decoder KV $\{ ( k _ { j , \mathrm { e n c } } ^ { r , d } , v _ { j , \mathrm { e n c } } ^ { r , d } ) : j \leq t \}$ and completes its residual and feed-forward updates to produce $Y _ { t } ^ { r , d + 1 }$ . All decoder layers share the normalized encoder output $z ^ { r }$ , while keeping separate decoder KV projections and caches. The prediction head therefore receives the raw loop output in plain MoLT or the final decoder output in U-MoLT:

$$
p _ { \theta } ^ { r } ( \cdot \mid x _ { \leq t } ) = \operatorname { s o f t m a x } ( \operatorname { N o r m } ( H _ { t } ^ { r } ) W _ { \operatorname { v o c a b } } ) \: , \qquad H ^ { r } =  \begin{cases} { X ^ { r , L } , } & { \operatorname { p l a i n ~ M o L T } , } \\ { Y ^ { r , L _ { D } } , } & { \operatorname { U - M o L T } . } \\ \end{cases}\tag{7}
$$

Here $W _ { \mathrm { v o c a b } }$ is the vocabulary projection.

Keeping the cross-only decoder outside the feedback path allows decoder traversals to be scheduled independently of encoder recurrence. At inference, U-MoLT can omit intermediate-loop decoder traversals and run the decoder only at the final prompt position without changing the next-token prediction (Section B.3). This separation also keeps decoder updates from altering the normalized encoder output read by later tokens.

## 3.4 Loop Forcing: Mixture-of-Loops Training

We train the MoLT family by supervising next-token predictions at successive loops of the shared network. Under loop KV, this multi-loop supervision trains the cross-token feedback recurrence in parallel across token positions via loop forcing.

9

<!-- page 10 of 35 -->

Multi-loop objective All loops share the same ground-truth token sequence and next-token targets. For a general loop count N, we combine the per-loop cross-entropy losses as

$$
\mathcal { L } _ { r } = - \frac { 1 } { | \Omega | } \sum _ { t \in \Omega } \operatorname { l o g } p _ { \theta } ^ { r } ( x _ { t + 1 } \mid x _ { \leq t } ) , \qquad \mathcal { L } = \sum _ { r = 1 } ^ { N } \alpha _ { r } \mathcal { L } _ { r } , \qquad \alpha _ { r } = \frac { w _ { r } } { \sum _ { k = 1 } ^ { N } w _ { k } } .\tag{8}
$$

Here Ω contains valid prediction positions, $p _ { \theta } ^ { r }$ is the model’s next-token distribution at loop $r ,$ and the normalized weights $\alpha _ { r }$ set each loop’s contribution. In U-MoLT, each supervised loop runs the decoder and prediction head to compute its prediction loss. Each supervised loop trains its prediction path, and we compare loop-loss weights in Section 4.2.

Loop forcing For MoLT-KV and U-MoLT, applying $\operatorname { E q . }$ (8) with positive weight on every loop defines loop forcing. Analogous to teacher forcing, each feedback loop trains in parallel across tokens from the preceding loop’s strict-prefix memory KV rather than from sequentially decoded prefixes, reducing training from T sequential steps to N parallel passes. Allowing gradients through cross-loop feedback additionally lets later-loop losses refine the earlier computation that produces the feedback sources, while per-loop supervision remains applicable when cross-loop gradients are detached. After 2-loop training, single-traversal decoding achieves similar mean continuation CE to fixed 2-loop decoding on the evaluated windows (Section 4.4). Three design choices help support this shift to recursively generated prefix memory KV (Section B.2). Shared-readout supervision encourages the supervised loop outputs $z ^ { 1 }$ and $z ^ { 2 }$ to align. Embedding restart anchors each token’s residual stream to $e ( x _ { t } )$ , while output and QK normalization keep activations and attention logits bounded.

## 3.5 Mixture-of-Loops Decoding

We consider three decoding schedules: fixed-loop decoding, Mixture-of-Loops (MoL) decoding, and MoL Hybrid decoding. All MoLT variants support fixed-loop decoding, which preserves the chosen finite-loop computation. MoL decoding combines current-loop local KV with cached prefix memory KV and skips the preceding loops at each new token. In MoLT-KV and U-MoLT, embedding restart and strict-prefix loop KV feedback remove same-position cross-loop dependencies, enabling one traversal per decoding step. Both MoL decoding and MoL-Hybrid decoding use this single-traversal update, differing in how they initialize prompt memory KV. A traversal executes the full Transformer backbone in plain MoLT or the encoder in U-MoLT once, over either the prompt or one token position, while a decoder traversal executes the MoLT Decoder once over the requested positions. Prefill supplies the first continuation prediction, and each decoding step consumes one token to predict the next.

Fixed-loop decoding Fixed-loop prefill executes N traversals of the shared network, processing prompt positions in parallel within each loop. Fixed 2-loop decoding sets $N = 2$ . Each loop retains its own prefix sequence KV cache. During decoding, each new input token passes through all N loops, reading and extending their respective caches before computing the final-loop prediction. MoLT-R also passes the current token’s normalized output and selected local KV from each loop to the next. These same-position sources require the token’s loops to execute in order. This preserves the chosen finite-loop computation and requires N network traversals per decoding step.

Mixture-of-Loops decoding Applied from empty caches, MoL decoding processes the prompt one token at a time. At each position, one traversal starts from $e ( x _ { t } )$ , jointly reads completed prefix memory KV at $j < t$ and current-loop local KV through MoLA, and produces a new output. Memory KV projected from the normalized output are appended to the cache for later tokens. Decoding uses the same update, so both phases require one traversal per token.

MoL-Hybrid decoding MoL-Hybrid decoding combines fixed-loop parallel prefill with the MoL decoding update. MoL-Hybrid-1 and MoL-Hybrid-2 use 1-loop and 2-loop prefill, respectively, initializing prompt memory KV by projecting $z ^ { 1 }$ and $z ^ { 2 }$ . In U-MoLT, decoder KV come from the final prefill loop. The prediction

10

<!-- page 11 of 35 -->

at the final prefill position supplies the distribution for the first continuation token. Each decoding step uses one traversal and extends the retained caches, including memory KV projected from each new output. The history therefore combines finite-loop prompt caches with KV recursively appended during decoding, trading exact equivalence to an empty-cache sweep for parallel prompt processing.

Key properties and inference costs Because embedding restart and strict-prefix memory reads at $j   <   t$ remove same-position cross-loop dependence, every feedback loop reduces to a strictly triangular recurrence across token positions. Position 0 has an empty prefix and stabilizes by loop 2 from any initial state, and each subsequent position stabilizes one loop after its prefix (Section B.1). Empty-cache MoL decoding therefore reaches the unique stabilized solution matched by every unroll of depth $r \geq t + 2$ . After a length-P prompt, MoL-Hybrid decoding preserves the same cross-token recursion over continuation positions $m = t - P \geq 0$ matching any multi-loop unroll that holds the prompt fixed and updates only the continuation for $s \geq m + 2$ loops. Although each token traverses the shared stack once during decoding, recursive prefix memory propagation, current-loop depth KV, and U-MoLT’s separate decoder preserve multi-loop prefix computation rather than collapsing to single-loop depth. Even with an equal split $L _ { E } = L _ { D } = L / 2$ , U-MoLT reaches at least $3 L / 2$ blocks of causal path depth over earlier tokens, compared with at most L in a non-looped L-layer Transformer.

Together, U-MoLT and loop KV close the inference efficiency gap in two steps. First, even under fixed 2-loop execution, omitting unused decoder traversals lets equal-split U-MoLT match a non-looped L-layer Transformer in full-prompt prefill block depth $( 2 L _ { E } = L )$ and quadratic prefill attention, while keeping decoding traversals and persistent KV storage at 1.5× instead of $2 \times$ . Second, switching to MoL or MoL-Hybrid decoding lowers both an L-layer MoLT-KV stack and any U-MoLT partition with $L _ { E } + L _ { D } = L$ to L block traversals per decoding step and a single persistent prefix KV history for the shared stack, matching a non-looped L-layer Transformer in total persistent KV storage. Under MoL-Hybrid-2, equal-split U-MoLT therefore matches a non-looped backbone across all four dominant inference costs while retaining parallel prefill. Its remaining decoding overhead consists of $L _ { E }$ extra memory KV projections and small depth attention, which scales as an $O ( L _ { E } / T )$ fraction of sequence attention under full history. During 2-loop prefill, it also adds the single-position decoder readout at $P - 1$ , prompt decoder KV projections, and extra memory KV projections. Section B provides the formal proofs, loop-forcing alignment analysis, and complete traversal, KV-storage, and computational cost breakdowns for the all-layer loop KV architectures, and Section 4.4 evaluates these schedules empirically.

## 4 Experiments

The all-layer MoLA architecture in Section 3 provides the reference for our ablations. We begin with S-size ablations of MoLT components and training choices. The scaling experiments evaluate model quality in larger dense and MoE models. The inference experiments compare teacher-forced prediction quality and execution cost across schedules. Finally, we compare the continued pretraining performance of Qwen3.5-0.8B-Base with and without our MoLT adaptation.

## 4.1 Experimental Setup

Models and training budgets Following the GPT-S scale convention [6, 47], the S-size (∼113M) studies use an OLMo3-style pre-norm Transformer backbone of width 768 with grouped-query attention [1], QK normalization, and SwiGLU, organized as either a plain 12-layer model or a 6-layer loop stack followed by a 6-layer decoder. Their training pipeline uses GPT-2 tokenization, a 1,024-token context, and 3B training tokens from the FineWeb dataset [43].

The scaling experiments cover 700M and 1.5B dense models and 3B MoE models with 660M active pa rameters, using 400B training tokens. All these experiments use the OLMo3 engineering pipeline [40], the OLMo-mix-0625-official mixture, Dolma2 tokenization, and 4,096-token contexts. The Qwen adaptation starts from Qwen3.5-0.8B-Base [46] and continues pretraining each compared architecture on 100B input tokens using the same Qwen tokenizer and 4,096-token context.

11

<!-- page 12 of 35 -->

Table 2 Architecture component ablations on S-size models. Here cur. abbreviates current and X abbreviates cross. Depth source × disables depth KV, while cur. layer reads only own KV. X layer adds earlier current-loop local KV, and X loop further adds all preceding-loop local KV. Both ∆ Params and ∆ FLOPs are relative to the same-loop baseline, namely method (1) for 1 loop and method (2) for 2 loops. Bold marks the lowest validation CE in each block at update 5,722. Step reports median maximum-rank update time over the final 500 updates.

<table><tr><td rowspan="2">Method ID</td><td rowspan="2">Num. Loops</td><td rowspan="2">Feedback form</td><td colspan="2">MoLA kernel</td><td rowspan="2">Decoder KV</td><td rowspan="2">∆ Params (M)</td><td rowspan="2">∆ FLOPs (%)</td><td rowspan="2">CE loss↓</td><td rowspan="2">Step (ms) ↓</td></tr><tr><td>Depth source</td><td>Placement</td></tr><tr><td>OLMo3 Baseline (12 layers)</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>(1)</td><td>1</td><td>X</td><td>×</td><td>X</td><td>X</td><td>0.000</td><td>0.00</td><td>3.318</td><td>494</td></tr><tr><td>(2)</td><td>2</td><td>Residual</td><td>X</td><td>X</td><td>X</td><td>0.000</td><td>0.00</td><td>3.299</td><td>942</td></tr><tr><td colspan="10">MoLT-R (12 layers)</td></tr><tr><td>(3)</td><td>2</td><td>Residual</td><td>X layer</td><td>dense</td><td>X</td><td>0.000</td><td>+0.08</td><td>3.293</td><td>984</td></tr><tr><td>(4)</td><td>2</td><td>Residual</td><td>X layer</td><td>sparse</td><td>X</td><td>0.000</td><td>+0.03</td><td>3.295</td><td>965</td></tr><tr><td>(5)</td><td>2</td><td>Residual</td><td>X loop</td><td>dense</td><td>X</td><td>0.000</td><td>+0.16</td><td>3.284</td><td>1,029</td></tr><tr><td>(6)</td><td>2</td><td>Residual</td><td>X loop</td><td>sparse</td><td>X</td><td>0.000</td><td>+0.08</td><td>3.286</td><td>984</td></tr><tr><td colspan="10">(12 layers) MoLT-KV</td></tr><tr><td>(7)</td><td>2</td><td>KV</td><td>X</td><td>dense</td><td>X</td><td>+3.540</td><td>0.00</td><td>3.322</td><td>968</td></tr><tr><td>(8)</td><td>2</td><td>KV</td><td>X</td><td>sparse</td><td>X</td><td>+1.770</td><td>0.00</td><td>3.310</td><td>954</td></tr><tr><td>(9)</td><td>2</td><td>KV</td><td>cur. layer</td><td>dense</td><td>X</td><td>+3.540</td><td>+1.36</td><td>3.308</td><td>998</td></tr><tr><td>(10)</td><td>2</td><td>KV</td><td>cur. layer</td><td>sparse</td><td>X</td><td>+1.770</td><td>+0.68</td><td>3.296</td><td>973</td></tr><tr><td>(11)</td><td>2</td><td>KV</td><td>X layer</td><td>dense</td><td>X</td><td>+3.540</td><td>+1.43</td><td>3.302</td><td>1,051</td></tr><tr><td>(12)</td><td>2</td><td>KV</td><td>X layer</td><td>sparse</td><td>X</td><td>+1.770</td><td>+0.71</td><td>3.291</td><td>997</td></tr><tr><td>(13)</td><td>2</td><td>KV</td><td>X loop</td><td>dense</td><td>X</td><td>+3.540</td><td>+1.52</td><td>3.297</td><td>1,101</td></tr><tr><td>(14)</td><td>2</td><td>KV</td><td>X loop</td><td>sparse</td><td>X</td><td>+1.770</td><td>+0.75</td><td>3.286</td><td>1,018</td></tr><tr><td colspan="10">U-MoLT (6+6 layers)</td></tr><tr><td>(15)</td><td>2</td><td>KV</td><td>cur. layer</td><td>dense</td><td>self</td><td>+1.771</td><td>+0.68</td><td>3.300</td><td>969</td></tr><tr><td>(16)</td><td>2</td><td>KV</td><td>cur. layer</td><td>dense</td><td>shared</td><td>+0.296</td><td>-0.44</td><td>3.297</td><td>951</td></tr><tr><td>(17)</td><td>2</td><td>KV</td><td>cur. layer</td><td>dense</td><td>re-proj.</td><td>+1.771</td><td>+0.68</td><td>3.282</td><td>968</td></tr><tr><td>(18)</td><td>2</td><td>KV</td><td>cur. layer</td><td>sparse</td><td>self</td><td>+0.886</td><td>+0.34</td><td>3.298</td><td>956</td></tr><tr><td>(19)</td><td>2</td><td>KV</td><td>cur. layer</td><td>sparse</td><td>shared</td><td>-0.589</td><td>-0.78</td><td>3.293</td><td>935</td></tr><tr><td>(20)</td><td>2</td><td>KV</td><td>cur. layer</td><td>sparse</td><td>re-proj.</td><td>+0.886</td><td>+0.34</td><td>3.282</td><td>964</td></tr><tr><td>(21)</td><td>2</td><td>KV</td><td>X layer</td><td>dense</td><td>self</td><td>+1.771</td><td>+0.70</td><td>3.293</td><td>986</td></tr><tr><td>(22)</td><td>2</td><td>KV</td><td>X layer</td><td>dense</td><td>shared</td><td>+0.296</td><td>-0.42</td><td>3.291</td><td>959</td></tr><tr><td>(23)</td><td>2</td><td>KV</td><td>X layer</td><td>dense</td><td>re-proj.</td><td>+1.771</td><td>+0.70</td><td>3.279</td><td>982</td></tr><tr><td>(24)</td><td>2</td><td>KV</td><td>X layer</td><td>sparse</td><td>self</td><td>+0.886</td><td>+0.35</td><td>3.296</td><td>969</td></tr><tr><td>(25)</td><td>2</td><td>KV</td><td>X layer</td><td>sparse</td><td>shared</td><td>-0.589</td><td>-0.77</td><td>3.289</td><td>940</td></tr><tr><td>(26)</td><td>2</td><td>KV</td><td>X layer</td><td>sparse</td><td>re-proj.</td><td>+0.886</td><td>+0.35</td><td>3.279</td><td>965</td></tr><tr><td>(27)</td><td>2</td><td>KV</td><td>X loop</td><td>dense</td><td>self</td><td>+1.771</td><td>+0.72</td><td>3.294</td><td>995</td></tr><tr><td>(28)</td><td>2</td><td>KV</td><td>X loop</td><td>dense</td><td>shared</td><td>+0.296</td><td>-0.40</td><td>3.291</td><td>976</td></tr><tr><td>(29)</td><td>2</td><td>KV</td><td>X loop</td><td>dense</td><td>re-proj.</td><td>+1.771</td><td>+0.72</td><td>3.273</td><td>1,001</td></tr><tr><td>(30)</td><td>2</td><td>KV</td><td>X loop</td><td>sparse</td><td>self</td><td>+0.886</td><td>+0.36</td><td>3.294</td><td>967</td></tr><tr><td>(31)</td><td>2</td><td>KV</td><td>X loop</td><td>sparse</td><td>shared</td><td>-0.589</td><td>-0.76</td><td>3.285</td><td>947</td></tr><tr><td>(32)</td><td>2</td><td>KV</td><td>X loop</td><td>sparse</td><td>re-proj.</td><td>+0.886</td><td>+0.36</td><td>3.276</td><td>968</td></tr></table>

Evaluation metrics We evaluate downstream accuracy on 10 benchmarks: PIQA [4], HellaSwag [66], Wino-Grande [51], OpenBookQA [37], BoolQ [10], SciQ [60], ARC-Easy (ARC-E) and ARC-Challenge (ARC-C) [11], COPA [50], and MMLU [21]. We report final-checkpoint accuracy for each task and the arithmetic mean across tasks.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">For language modeling, we report cross-entropy (CE) and perplexity (PPL), where lower values are better. The scaling experiments evaluate PPL on C4 [48], ICE [20], M2D2-S2ORC [34, 49], the Pile [18], WikiText-103 [36], and 5 Dolma domains [52]: Books, Common Crawl, peS2o, Reddit, and Stack. We report per-domain PPL and the arithmetic mean across these 10 domains. For Qwen continued pretraining, we evaluate CE on fixed validation blocks across 11 domains, adding Dolma Wiki to the 10 domains above, and report their mean.</span></small>

12

<!-- page 13 of 35 -->

## 4.2 Component Ablations

We study how feedback, depth sources, and decoder design affect model quality under a common training protocol. Table 2 compares 32 S-size configurations in four blocks: OLMo3 Baseline, MoLT-R, MoLT-KV, and U-MoLT. All models are trained on 3B input tokens in BF16 with Muon, using seed 11 and the same parameter initialization. Two-loop models use equal loop-loss weights, i.e., 1:1. We report final-loop CE, update time, and parameter and FLOP differences relative to the baseline with the same loop count: method (1) for 1 loop and method (2) for 2 loops.

The first three blocks in Table 2 use complete 12-layer stacks, while U-MoLT splits the stack into a 6-layer encoder and a 6-layer decoder. The depth-source choices progressively expand same-token local KV access: cur. layer reads the current layer, X layer adds cross-layer sources in the current loop, and X loop further adds cross-loop sources. For MoLT-KV and U-MoLT, X loop is an extended ablation beyond the current-loop default in Section 3.2. Conversely, for MoLT-R, X layer ablates the preceding-loop local KV reads included in Sections 3.1 and 3.2. Modern LLMs [28] often use hybrid architectures that mix full attention with linear or sparse attention layers. To test partial placement, we compare dense placement, which applies MoLA (or strict-prefix KV feedback in no-depth controls) at every layer, with sparse placement, which applies it at alternating layers while retaining ordinary causal self-attention at the remaining layers. For U-MoLT, self constructs decoder KV from each layer’s own hidden states, while shared and re-proj. read the encoder output through shared and independent per-layer KV projections, respectively, with re-proj. and current-loop X layer corresponding to the Section 3.3 U-MoLT design.

Looping and depth reuse improve prediction Residual looping improves prediction with unchanged parameter count. Moving from the single-loop method (1) to the 2-loop method (2) lowers CE from 3.318 to 3.299, a gain of 0.019 at the same input-token budget. Both models have 112.972M parameters. The 2-loop recipe doubles logical training FLOPs and increases update time from 494 to 942 ms.

Direct depth access further strengthens residual feedback. With dense placement, method (3) adds current-loop cross-layer sources to method (2) and lowers CE by 0.006. Method (5) further adds preceding-loop sources and improves on method (2) by 0.015. The preceding-loop gain also holds with sparse placement, where method (6) improves on method (2) by 0.013. Adding depth KV therefore lowers the best MoLT-R CE to 3.284 without adding parameters.

Expanding depth KV sources also improves MoLT-KV under both placements. Without depth KV, methods (7) and (8) reduce feedback layers to strict-prefix cross-attention that cannot read KV at the current position. Both perform worse than the 2-loop baseline (2), and dense method (7) even performs worse than the single-loop baseline (1). CE decreases steadily from no depth to current-layer, cross-layer, and cross-loop access. Adding own KV provides a direct same-position attention path alongside strict-prefix memory KV, complementing the residual and FFN paths. Reading earlier layers and the preceding loop brings further gains without adding parameters. In Table 2, no-depth methods (7) and (8) show 0.00% ∆FLOPs because loop 2 projects only memory KV in place of local KV, whereas adding own KV computes both projections in loop 2 (+1.36% dense, +0.68% sparse) and expanding further to X layer or X loop reuses those local KV with negligible extra attention FLOPs.

Placement depends on the feedback form Dense placement gives the best MoLT-R quality, while sparse placement gives MoLT-KV both lower CE and faster updates in all 4 source conditions. For MoLT-KV, sparse placement reduces CE by 0.011–0.012 relative to dense placement and saves 1.770M parameters. Comparing the two feedback forms, MoLT-R outperforms MoLT-KV with dense cross-loop sources, while MoLT-KV outperforms MoLT-R with sparse cross-layer sources. These results make feedback form and placement a joint design choice, with sparse KV feedback retaining ordinary self-attention between feedback layers.

Independent decoder KV projections improve U-MoLT The U-shaped design allows decoder KV sources and projections to be chosen separately from encoder feedback. With ordinary decoder self-attention, moving from full-stack MoLT-KV to a 6+6 split improves all 3 dense source conditions but raises CE in their sparse counterparts. This split changes the feedback boundary from layer 11 to layer 5 and assigns the

13

<!-- page 14 of 35 -->

Table 3 Effect of loop-loss weights on per-loop validation CE. All runs use S-size U-MoLT with sparse MoLA placement, full-history current-loop local KV, and 3B training tokens. Loss weight gives the ratio of loop 1 to loop 2 loss weights. Bold marks the lowest CE for each loop.

<table><tr><td rowspan="2">Loss weight</td><td colspan="2">1:1</td><td colspan="2">1:2</td><td colspan="2">1:4</td></tr><tr><td>Loop 1</td><td>Loop 2</td><td>Loop 1</td><td>Loop 2</td><td>Loop 1</td><td>Loop 2</td></tr><tr><td>CE loss↓</td><td>3.306</td><td>3.279</td><td>3.315</td><td>3.276</td><td>3.322</td><td>3.272</td></tr></table>

remaining 6 layers to prediction. We therefore compare decoder KV sources within each fixed U-MoLT encoder configuration.

Independent decoder KV projections give the most consistent gain in the component study. All 6 matched triplets of decoder KV configurations follow the same CE ordering: re-proj. is best, followed by shared and then self. Relative to self, re-proj. lowers CE by 0.014–0.021 with the same parameter count and less than 1% change in update time. Sharing the projections saves 1.475M parameters but increases CE by 0.009–0.018 relative to re-proj. Because shared computes one decoder KV projection instead of 6 per loop, it also yields negative ∆FLOPs relative to the 2-loop baseline. The consistent ordering supports separating encoder memory construction from decoder updates, with each decoder layer projecting the normalized encoder output independently. We discuss this decoupling further in Section 5.

Depth sources and decoder KV configuration work together Within U-MoLT, current-loop cross-layer access improves all 6 combinations of placement and decoder KV configuration, and preceding-loop access further improves both re-proj. configurations. Under dense placement, adding preceding-loop sources to re-proj. lowers CE by 0.006 from method (23) to method (29). For self, the same change from method (21) to method (27) does not improve CE. Across the 9 matched dense and sparse U-MoLT pairs, dense placement gives lower CE in 2 pairs, sparse placement gives lower CE in 4, and 3 tie, showing no consistent advantage for dense placement.

Dense cross-loop re-proj. in method (29) achieves the lowest CE in the full matrix, reaching 3.273 at 1,001 ms/update. It adds 1.771M parameters and 0.72% logical training FLOPs relative to the 2-loop baseline. Sparse cross-loop re-proj. in method (32) offers a faster alternative at 3.276 CE and 968 ms/update. Dense cross-layer re-proj. in method (23) reaches 3.279 at 982 ms/update. These choices expose the quality and update-cost tradeoff of depth information reuse. Because the cross-loop variants read preceding-loop local KV at the same token, only the current-loop variants support single-traversal MoL decoding.

Greater final-loop loss weight improves final-loop prediction We compare first-to-second-loop loss weights of 1:1, 1:2, and 1:4 in Table 3. The comparison uses the same architecture and 3B-token training recipe as method (26) in Table 2.

Increasing the relative weight on the second-loop loss consistently lowers second-loop CE but raises first-loop CE across the three settings. Changing the weights from 1:1 to 1:4 lowers second-loop CE from 3.279 to 3.272, while first-loop CE rises from 3.306 to 3.322. The component analysis in Table 2 uses 1:1 weights to compare architectures under a common learning objective. We next evaluate model quality at larger dense and MoE scales.

## 4.3 Scaling to Dense and MoE Models

We evaluate whether MoLT’s quality gains extend to larger dense and MoE models at a common budget of 400B input tokens. The comparison covers 700M and 1.5B dense models and 3B MoE models with 660M active parameters. Tables 4 and 5 report final-checkpoint accuracy on 10 tasks and perplexity on 10 text domains, respectively, with averaged scores across tasks or domains. For MMLU, we report accuracy under the MMLU Var protocol. All results are evaluated at the final checkpoint using final-loop predictions for the looped models, while single-traversal MoL decoding is evaluated separately in Section 4.4.

14

<!-- page 15 of 35 -->

Table 4 Final-checkpoint downstream accuracy. Values are percentages, where higher is better. Avg. is the mean across the 10 tasks. MMLU accuracy is evaluated under the MMLU Var protocol. Bold marks the highest score in each model block.

<table><tr><td>Method</td><td>PIQA</td><td>Hella Swag</td><td>Wino Grande</td><td>OpenBook QA</td><td>BoolQ</td><td>SciQ</td><td>ARC-E</td><td>ARC-C</td><td>COPA</td><td>MMLU</td><td>Avg. ↑</td></tr><tr><td colspan="10">700M dense models</td><td></td><td></td></tr><tr><td>OLMo3</td><td>70.7</td><td>53.1</td><td>55.8</td><td>36.2</td><td>56.0</td><td>89.3</td><td>66.4</td><td>35.4</td><td>69.0</td><td>33.9</td><td>56.6</td></tr><tr><td>MoLT-R</td><td>72.5</td><td>55.8</td><td>58.0</td><td>36.2</td><td>62.0</td><td>92.5</td><td>69.6</td><td>38.1</td><td>73.0</td><td>34.3</td><td>59.2</td></tr><tr><td>U-MoLT</td><td>72.4</td><td>55.0</td><td>56.0</td><td>37.2</td><td>59.4</td><td>90.2</td><td>69.1</td><td>35.5</td><td>81.0</td><td>35.4</td><td>59.1</td></tr><tr><td colspan="10">1.5B dense models</td><td></td><td></td><td></td></tr><tr><td>OLMo3</td><td>73.9</td><td>59.9</td><td>58.4</td><td>37.4</td><td>63.7</td><td>91.8</td><td>74.2</td><td>40.4</td><td>76.0</td><td>36.6</td><td>61.2</td></tr><tr><td>U-MoLT</td><td>74.8</td><td>61.8</td><td>59.0</td><td>39.0</td><td>65.7</td><td>93.0</td><td>74.2</td><td>42.1</td><td>79.0</td><td>37.0</td><td>62.6</td></tr><tr><td colspan="10">3B MoE models, , 660M active parameters</td><td></td><td></td></tr><tr><td>OLMo3</td><td>72.9</td><td>59.3</td><td>59.5</td><td>35.4</td><td>63.1</td><td>89.8</td><td>70.1</td><td>36.7</td><td>77.0</td><td>36.7</td><td>60.1</td></tr><tr><td>U-MoLT</td><td>73.2</td><td>62.0</td><td>59.9</td><td>37.6</td><td>64.4</td><td>90.5</td><td>73.9</td><td>41.8</td><td>80.0</td><td>38.2</td><td>62.2</td></tr></table>

Table 5 Final-checkpoint validation perplexity across 10 domains. Lower is better, and bold marks the lowest perplexity in each model block. Books, CC, peS2o, Reddit, and Stack are 5 Dolma domains, where CC denotes Common Crawl. Avg. is the mean across the 10 domains.

<table><tr><td>Method</td><td>C4</td><td>ICE</td><td>M2D2- S2ORC</td><td>Pile</td><td>WikiText- 103</td><td>Books</td><td>CC</td><td>peS2o</td><td>Reddit</td><td>Stack</td><td>Avg. ↓</td></tr><tr><td colspan="10">700M dense models</td><td></td><td></td><td></td></tr><tr><td>OLMo3</td><td>18.68</td><td>18.59</td><td>21.25</td><td>9.43</td><td>12.36</td><td>16.50</td><td>21.53</td><td>8.78</td><td>25.51</td><td>3.75</td><td>15.64</td></tr><tr><td>MoLT-R</td><td>17.82</td><td>17.59</td><td>19.77</td><td>9.04</td><td>11.70</td><td>15.63</td><td>20.53</td><td>8.47</td><td>24.26</td><td>3.63</td><td>14.84</td></tr><tr><td>U-MoLT</td><td>17.89</td><td>17.44</td><td>19.75</td><td>9.04</td><td>11.56</td><td>15.74</td><td>20.62</td><td>8.44</td><td>24.48</td><td>3.62</td><td>14.86</td></tr><tr><td colspan="10">1.5B dense models</td><td></td><td></td><td></td></tr><tr><td>OLMo3</td><td>16.53</td><td>16.72</td><td>18.75</td><td>8.49</td><td>10.62</td><td>14.23</td><td>19.05</td><td>7.94</td><td>22.77</td><td>3.45</td><td>13.86</td></tr><tr><td>U-MoLT</td><td>15.81</td><td>15.52</td><td>17.77</td><td>8.11</td><td>9.92</td><td>13.50</td><td>18.16</td><td>7.63</td><td>21.71</td><td>3.34</td><td>13.15</td></tr><tr><td colspan="10">660M active parameters models, 3B MoE</td><td></td><td></td></tr><tr><td>OLMo3</td><td>16.61</td><td>17.67</td><td>18.42</td><td>8.48</td><td>10.91</td><td>14.32</td><td>19.11</td><td>7.98</td><td>22.93</td><td>3.44</td><td>13.99</td></tr><tr><td>U-MoLT</td><td>15.76</td><td>16.47</td><td>17.59</td><td>8.08</td><td>10.05</td><td>13.53</td><td>18.16</td><td>7.64</td><td>21.82</td><td>3.31</td><td>13.24</td></tr></table>

Quality gains extend across model scales U-MoLT improves mean accuracy and lowers perplexity at all three scales. Relative to OLMo3, average accuracy increases by 2.5, 1.4, and 2.1 percentage points at 700M dense, 1.5B dense, and 3B MoE, respectively. Perplexity improves in each of the 10 domains at each scale, including a reduction in mean PPL from 13.99 to 13.24 for the MoE model. The downstream gains are similarly broad: U-MoLT improves 9 tasks and ties ARC-E at 1.5B, and improves all 10 tasks on the 3B MoE model.

Both feedback forms improve the 700M baseline MoLT-R and U-MoLT both improve the 700M model, reaching mean accuracies of 59.2% and 59.1% against OLMo3’s 56.6%. Their mean perplexities fall to 14.84 and 14.86 from 15.64, with improvements in all 10 domains. MoLT-R achieves the best aggregate scores in this block, while U-MoLT leads on OpenBookQA, COPA, and MMLU. This contrast reflects their complementary roles. MoLT-R prioritizes quality under fixed-loop execution, whereas U-MoLT delivers nearly matching quality while supporting the MoL decoding schedule analyzed in Section B.

Faster convergence with fewer training tokens On a paired 700M/400B run using a separate split of OLMo-mix-0625-official with periodic 11-domain evaluation (adding Dolma Wiki), U-MoLT matches OLMo3’s 400B-token mean validation CE at 232.8B tokens (1.7× token efficiency) and achieves a 1.5× gain on smoothed final-loop training CE. At 400B tokens, U-MoLT lowers CE across all 11 domains, reducing the equal-domain mean from 2.598 to 2.553 (Section A, Figs. 6 and 7).

15

<!-- page 16 of 35 -->

## 4.4 MoL Decoding: Quality and Efficiency

We compare the prediction quality and latency of fixed 2-loop, Mixture-of-Loops (MoL), MoL-Hybrid-1, and MoL-Hybrid-2 decoding (Section 3.5). Fixed 2-loop decoding runs two traversals per step, MoL decoding runs one traversal per token from empty caches, and MoL-Hybrid-1 and MoL-Hybrid-2 pair 1- and 2-loop parallel prefill with the MoL decoding update. This comparison separates the benefits of parallel prefill and single-traversal decoding.

Each model is evaluated under all four schedules using the same weights and continuation targets. The main comparison uses a separate pair of 3B-token S-size MoLT-KV and U-MoLT checkpoints trained with detached feedback gradients, distinct from the open-gradient ablations in Table 2. MoLT-KV applies memory feedback at alternating layers $( 0 ,   2 ,   \ldots ,   1 0 )$ while retaining current-loop depth access across all 12 layers, whereas U-MoLT uses dense memory feedback across its 6-layer encoder. Although Section B analyzes all-layer MoLA stacks, the same stabilization bounds extend to sparse feedback placement (Section B.1). Non-feedback layers read causal current-loop sequence KV at $j \leq t ,$ together with current-loop depth KV at t when enabled, without directly reading preceding-loop KV. Their states and current-loop sequence KV caches therefore stabilize jointly with $z _ { t } ^ { r }$ at $r \geq t + 2$ For fixed-prompt continuations, both MoL-Hybrid decoding and the fixed-prompt continuation unroll (Corollary 2) also freeze and reuse each non-feedback layer’s prompt current-loop sequence KV from the final prefill loop. This preserves the $s \geq m + 2$ bound. Under single-traversal decoding, each non-feedback layer retains one current-loop sequence KV cache in place of a memory KV cache, preserving the same total persistent KV cache payload (Section B.3) with fewer memory projections. We score 8 fixed windows, each with a 128-token prompt used only as context. CE is computed on the following 896 teacher-forced continuation targets per window, totaling 7,168 scored targets per schedule. The first target is predicted from the final prefill logits, and the remaining 895 targets are predicted during decoding. Table 6 reports CE, PPL, and their differences from fixed 2-loop decoding alongside total execution time on one H20 GPU at batch size 1.

Table 6 Quality and total latency on matched continuation text. Each model is evaluated from the same checkpoint across all four decoding schedules on 8 windows totaling 7,168 targets. MoL-Hybrid-1 and MoL-Hybrid-2 use 1- and 2-loop parallel prefill followed by MoL decoding. Both ∆CE and ∆PPL are differences from fixed 2-loop decoding computed from unrounded values. Per-window total time covers the 128-token prefill and 895 decoding steps, averaged across the 8 windows (5 runs per window) on one H20 GPU at batch size 1.

| Method | Decoding schedule | CE ↓ | PPL ↓ | ∆CE | ∆PPL | Total (s) |
| --- | --- | --- | --- | --- | --- | --- |
| MoLT-KV | Fixed 2-loop | 3.320 | 27.67 | 0.0000 | 0.000 | 31.510 |
| MoLT-KV | Mixture-of-Loops | 3.321 | 27.68 | +0.0002 | +0.006 | 19.109 |
| MoLT-KV | MoL-Hybrid-1 | 3.322 | 27.71 | +0.0014 | +0.039 | 16.786 |
| MoLT-KV | MoL-Hybrid-2 | 3.321 | 27.68 | +0.0002 | +0.005 | 16.852 |
| U-MoLT | Fixed 2-loop | 3.280 | 26.58 | 0.0000 | 0.000 | 23.430 |
| U-MoLT | Mixture-of-Loops | 3.280 | 26.58 | +0.0002 | +0.006 | 18.143 |
| U-MoLT | MoL-Hybrid-1 | 3.280 | 26.57 | -0.0002 | -0.004 | 16.053 |
| U-MoLT | MoL-Hybrid-2 | 3.280 | 26.56 | -0.0005 | -0.012 | 16.873 |

MoL-Hybrid decoding reduces latency with small perplexity changes MoL-Hybrid decoding reduces total latency, with ∆CE between −0.0005 and +0.0014 and ∆PPL between −0.012 and +0.039. For MoLT-KV, MoL-Hybrid-1 and MoL-Hybrid-2 reduce total time by 46.7% and 46.5% relative to fixed 2-loop decoding, with ∆PPL of +0.039 and +0.005, respectively. For U-MoLT, the time reductions are 31.5% and 28.0%, while PPL decreases by 0.004 and 0.012. MoL-Hybrid-1 gives the lowest latency for both checkpoints, while MoL-Hybrid-2 gives the lower PPL of the two variants. MoL decoding takes longer overall than either MoL-Hybrid variant because it processes the prompt sequentially.

Fewer traversals reduce decoding time A separate timing study isolates prefill and decoding costs for 128-token and 4,096-token prompts (Table 7). Each request runs a full prompt prefill followed by 64 single-token decoding steps, producing 65 continuation predictions. The 128-token entries and both 4,096-token Mixture-of-Loops

16

<!-- page 17 of 35 -->

Table 7 Prefill and decoding latency for short and long prompts. Times are reported in seconds for prompt prefill followed by 64 single-token decoding steps. The 128-token entries and both 4,096-token Mixture-of-Loops entries run on one H20 GPU in BF16 at batch size 1. The 9 fixed-loop and MoL-Hybrid entries at 4,096 tokens match the summary timings in Fig. 2(b). MoL-Hybrid-1 and MoL-Hybrid-2 use 1- and 2-loop parallel prefill followed by MoL decoding.

<table><tr><td rowspan="2">Method</td><td rowspan="2">Schedule</td><td colspan="3">Prompt: 128 tokens</td><td colspan="3">Prompt: 4,096 tokens</td></tr><tr><td>Prefill</td><td>Decode</td><td>Total</td><td>Prefill</td><td>Decode</td><td>Total</td></tr><tr><td>OLMo3</td><td>Fixed 1-loop</td><td>0.0129</td><td>0.9776</td><td>0.9905</td><td>0.0181</td><td>0.9825</td><td>1.0006</td></tr><tr><td>Loop OLMo3</td><td>Fixed 2-loop</td><td>0.0245</td><td>1.9617</td><td>1.9862</td><td>0.0347</td><td>1.9396</td><td>1.9743</td></tr><tr><td>MoLT-R</td><td>Fixed 2-loop</td><td>0.0256</td><td>1.8707</td><td>1.8963</td><td>0.0356</td><td>1.9412</td><td>1.9768</td></tr><tr><td>MoLT-KV</td><td>Fixed 2-loop</td><td>0.0297</td><td>1.8290</td><td>1.8587</td><td>0.0362</td><td>1.9439</td><td>1.9801</td></tr><tr><td>MoLT-KV</td><td>Mixture-of-Loops</td><td>2.2539</td><td>0.9370</td><td>3.1909</td><td>72.8810</td><td>0.9592</td><td>73.8402</td></tr><tr><td>MoLT-KV</td><td>MoL-Hybrid-1</td><td>0.0161</td><td>0.9542</td><td>0.9703</td><td>0.0193</td><td>0.9702</td><td>0.9895</td></tr><tr><td>MoLT-KV</td><td>MoL-Hybrid-2</td><td>0.0328</td><td>0.9650</td><td>0.9978</td><td>0.0378</td><td>0.9688</td><td>1.0066</td></tr><tr><td>U-MoLT</td><td>Fixed 2-loop</td><td>0.0242</td><td>1.4291</td><td>1.4533</td><td>0.0245</td><td>1.4430</td><td>1.4675</td></tr><tr><td>U-MoLT</td><td>Mixture-of-Loops</td><td>1.4386</td><td>0.9509</td><td>2.3895</td><td>46.2151</td><td>0.9633</td><td>47.1784</td></tr><tr><td>U-MoLT</td><td>MoL-Hybrid-1</td><td>0.0182</td><td>0.9674</td><td>0.9856</td><td>0.0183</td><td>0.9712</td><td>0.9895</td></tr><tr><td>U-MoLT</td><td>MoL-Hybrid-2</td><td>0.0268</td><td>0.9675</td><td>0.9944</td><td>0.0265</td><td>0.9701</td><td>0.9966</td></tr></table>

Table 8 Qwen3.5-0.8B-Base adaptation after 100B tokens of continued pretraining. Qwen3.5-CT retains the original architecture, while both U-MoLT adaptations use re-proj. decoder attention. U-MoLT-CT1 builds decoder GDN memory from each layer’s own input, whereas U-MoLT-CT2 builds it from the encoder output. All models are evaluated on fixed validation blocks, with bold marking the lowest CE per domain. CC denotes Common Crawl, and Avg. is the mean across the 11 domains.

| Method | C4 | ICE | M2D2-S2ORC | Pile | WikiText-103 | Books | CC | peS2o | Reddit | Stack | Wiki | Avg. ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-CT | 2.759 | 2.967 | 2.995 | 2.057 | 2.401 | 2.710 | 2.939 | 2.039 | 3.170 | 1.042 | 2.376 | 2.496 |
| U-MoLT-CT1 | 2.741 | 2.945 | 2.983 | 2.042 | 2.380 | 2.690 | 2.920 | 2.025 | 3.154 | 1.036 | 2.359 | 2.480 |
| U-MoLT-CT2 | 2.745 | 2.946 | 2.985 | 2.045 | 2.383 | 2.694 | 2.923 | 2.028 | 3.157 | 1.040 | 2.363 | 2.483 |

entries are measured on one H20 GPU in BF16 at batch size 1. The 9 fixed-loop and MoL-Hybrid entries at 4,096 tokens report the summary timings plotted in Fig. 2(b).

MoL and MoL-Hybrid decoding approximately halve MoLT-KV’s decoding time by reducing block traversals from 24 to 12 per decoding step. U-MoLT reduces them from 18 to 12: its fixed 2-loop schedule already omits the unused first-loop decoder and executes two 6-layer encoder traversals followed by one 6-layer decoder traversal. This difference explains the smaller reduction in decoding time for U-MoLT. Both architectures reach similar decoding times with a single traversal. All models share the same backbone implementation, and MoLA layers use our fused MoLA kernel. With equal block traversals per step, single-traversal MoLT decoding reaches latencies close to non-looped OLMo3, consistent with the small extra depth-attention and memory KV projection work in Section B.3.

Parallel prefill reduces total latency for long prompts MoL-Hybrid decoding keeps prompt processing fast as context length grows. On the matched 128-token H20 measurements, MoL-Hybrid reduces total time relative to sequential MoL decoding from 3.1909 to 0.9703–0.9978 s for MoLT-KV and from 2.3895 to 0.9856–0.9944 s for U-MoLT. At 4,096 tokens, sequential MoL decoding grows to 73.8402 s for MoLT-KV and 47.1784 s for U-MoLT on H20, whereas MoL-Hybrid totals remain near one second in the Fig. 2(b) summary at 0.9895–1.0066 s and 0.9895–0.9966 s. Within that 4,096-token summary, MoL-Hybrid totals are 49.2–50.0% lower than fixed 2-loop decoding for MoLT-KV and 32.1–32.6% lower for U-MoLT. Under MoL-Hybrid-2, U-MoLT also achieves shorter 4,096-token prefill than MoLT-KV by omitting decoder blocks at non-final

17

<!-- page 18 of 35 -->

![Chart block](doc:f9e4c25/tier:basic/page:18/block:1)

Figure 5 Validation CE trajectories during 100B-token Qwen continued pretraining. Each panel shows validation CE from 25B tokens onward. Teal arrows mark where U-MoLT-CT1 reaches Qwen3.5-CT’s final CE via linear interpolation, and annotated factors report the corresponding input-token speedup. Both U-MoLT adaptations are evaluated from their second-loop predictions.

prompt positions.

## 4.5 Adapting Qwen through Continued Pretraining

We test whether the MoLT feedback interface improves an existing pretrained backbone through matched continued pretraining (CT). Starting from Qwen3.5-0.8B-Base, we train Qwen3.5-CT, U-MoLT-CT1, and U-MoLT-CT2 on the same 100B-token stream with the same tokenizer and AdamW schedule. Training uses a 1.05M-token global batch and a peak learning rate of $1 0 ^ { - 4 }$ , with a 1.05B-token warmup and cosine decay to $1 0 ^ { - 5 }$ . Qwen3.5-CT retains the original architecture, while U-MoLT-CT1 and U-MoLT-CT2 apply two MoLT adaptations. Evaluation uses fixed validation blocks from 11 domains and their mean CE, with final second-loop predictions for the adaptations. Table 8 compares the three architectures after 100B tokens of continued pretraining.

U-MoLT-CT1 and U-MoLT-CT2 differ in the source used to construct decoder Gated DeltaNet (GDN) [65] memory. Qwen3.5-0.8B-Base has 24 layers, comprising 18 GDN layers and 6 full-attention layers. Both adaptations split this backbone into a 12-layer encoder and a 12-layer decoder, with 9 GDN layers and 3 full-attention layers in each half. In the encoder, the 3 full-attention layers act as MoLA feedback layers reading strict-prefix memory KV from the preceding loop, while the 9 GDN layers remain recurrent sequence layers whose states reset between loops. Both use the re-proj. decoder-attention design in Table 2, with independent decoder KV projections at each attention layer. U-MoLT-CT1 constructs memory in the 9 decoder GDN layers from each layer’s own input, following the self source choice. Because these decoder GDN layers retain dependence on earlier decoder states, U-MoLT-CT1 is not strictly cross-only like pure-attention U-MoLT. U-MoLT-CT2 instead projects decoder GDN KV, decay gates, and update strengths from the normalized encoder output, while keeping queries and output gates dependent on the decoder state. Because

18

<!-- page 19 of 35 -->

each Qwen3.5 GDN layer applies a length-4 causal convolution to its queries, U-MoLT-CT2 still retains short-range cross-position decoder dependence across its 9 decoder GDN layers (a 28-token trailing window) rather than exact single-position prefill omission. The two adaptations share initialization, parameter count, encoder computation, and equal loop-loss weights.

MoLT improves all 11 domains over the matched baseline Both adaptations achieve lower CE than Qwen3.5- CT in every validation domain after 100B tokens. U-MoLT-CT1 reduces the equal-domain mean from 2.496 to 2.480, and U-MoLT-CT2 reaches 2.483 (Table 8). These broad improvements show that loop feedback transfers to an existing pretrained backbone under the same input-token budget, using additional shared-weight loop computation. Retaining decoder-state GDN writes gives the strongest adaptation. U-MoLT-CT1 outperforms U-MoLT-CT2 in all 11 domains, with a mean CE advantage of 0.003.

U-MoLT-CT1 reaches the baseline endpoint with fewer input tokens U-MoLT-CT1 matches Qwen3.5-CT’s final domain-level CE after 66.3–78.3B input tokens along the recorded training trajectories (Fig. 5). Across the 11 domains, this yields a 1.28–1.51× input-token speedup, or 1.4× on average. These matching points are measured along the full 100B-token learning-rate schedule.

The adaptations add only 3.15M parameters, increasing the language backbone from 752.39M to 755.54M, or 0.42%. With this small parameter overhead, loop reuse consistently improves the pretrained model across all 11 domains.

## 5 Discussion

Choosing among MoLT family architectures MoLT-R, MoLT-KV, and U-MoLT target distinct regimes across expressivity, efficiency, and backbone structure. Table 9 summarizes their mechanisms, inference profiles, and intended use cases.

MoLT-R prioritizes expressivity over single-traversal inference. It keeps the residual stream across loops instead of passing earlier loops only through the normalized loop output. Without adding parameters, MoLA directly reads current-loop and preceding-loop local KV at the same token position. In Tables 4 and 5, MoLT-R reaches the highest 700M aggregate scores, with 59.2% mean 10-task accuracy and 14.84 mean 10-domain PPL. It also achieves the lowest validation CE among plain 12-layer stacks in Table 2. Our preliminary observations further indicate that its gain over plain residual feedback grows with effective computational depth, where information dilution in a single residual stream becomes more severe. MoLT-R therefore fits expressivity-critical settings that can afford fixed N-loop decoding and N sequence KV caches.

MoLT-KV prioritizes decoding efficiency with minimal architectural inductive bias. Embedding restart and strict-prefix memory KV remove same-position cross-loop dependence. Each decoding token can then skip preceding-loop traversals and run one traversal of the shared stack under MoL decoding. Relative to fixed N-loop decoding, this cuts per-step decoding traversals and persistent KV storage by a factor of N. At N = 2, MoL-Hybrid decoding reduces total S-size MoLT-KV latency by nearly half in Tables 6 and 7. Meanwhile, reading cached prefix memory KV across the shared L-layer stack preserves multi-loop computation over the prefix, as analyzed in Section B.1. Because MoL-Hybrid-2 still runs 2L full-prompt prefill blocks in MoLT-KV, this variant fits generation-heavy workloads where decoding dominates latency, matching U-MoLT’s decoding speed. It also fits standard or hybrid backbones where additional architectural inductive bias is undesired.

U-MoLT builds on loop KV by adding an architectural inductive bias tailored to autoregressive language modeling. It separates memory construction in a looped MoLT Encoder from prediction readout in a causal, cross-only MoLT Decoder. By Proposition 2, U-MoLT omits unused decoder traversals during prefill and intermediate loops. With an equal split $L _ { E } = L _ { D } = L / 2$ , MoL-Hybrid-2 removes the 2× prefill block depth of MoLT-KV. As shown in Section B.3, it matches a non-looped L-layer backbone in full-prompt prefill block depth, quadratic prefill attention, decoding traversals, and persistent KV storage. With independent decoder KV projections, U-MoLT also lowers validation CE relative to MoLT-KV across all matched settings in Table 2. U-MoLT is therefore our default choice for general-purpose pure-attention language models.

19

<!-- page 20 of 35 -->

Table 9 Quick-reference comparison of the three MoLT variants. Costs compare an L-layer stack with N loops, with $L _ { E } + L _ { D } = L$ in U-MoLT, against a non-looped L-layer backbone. Inference profile lists the schedule, full-prompt prefill blocks, per-step decode blocks, and persistent KV storage. Under MoL-Hybrid decoding with $k \in \{ 1 , 2 \}$ prefill loops, persistent KV counts cached prefix KV across the shared stack and, for U-MoLT, the decoder. U-MoLT prefill additionally runs $L _ { D }$ single-token decoder blocks at the final prompt position.

| Variant | Primary focus | Mechanism &amp; layout | Inference profile | Best suited for |
| --- | --- | --- | --- | --- |
| MoLT-R | Maximum expressivity | Plain L-layer stack, loop residual, current- &amp; preceding-loop local KV | Fixed N-loop NL prefill, NL decode N× persistent KV | Expressivity-critical or deeper N-loop regimes with zero added parameters |
| MoLT-KV | Plain-stack efficiency | Plain L-layer stack, embedding restart, loop KV, current-loop local KV | MoL-Hybrid, k∈{1, 2} kL prefill, L decode 1× persistent KV | Generation-heavy workloads or plain backbones with less inductive bias |
| U-MoLT | Balanced efficiency &amp; quality | $L _ { E } { + } L _ { D }$ split, loop KV encoder, cross-only decoder with per-layer KV | MoL-Hybrid, k∈{1, 2} $k L _ { E } { \mathrm { ~ p r e f i l l , ~ } } L { \mathrm { \dot { d e c o d e } } }$ 1× persistent KV | General-purpose pure-attention LLMs needing matched prefill and decode cost |

Representational decoupling in U-MoLT A natural question is why U-MoLT outperforms MoLT-KV in validation CE even though it loops only half the layers. We attribute this gain to decoupling two conflicting roles in deep autoregressive layers. In a standard stack, deep layers near the prediction head face two competing pressures. First, for prediction, hidden states near the output must progressively collapse toward the next-token distribution $p ( x _ { t + 1 } \mid x _ { \leq t } )$ . This process discards or rewrites fine-grained semantic details of the current token. Second, for memory, self-attention KV are projected directly from each layer’s hidden states. Those same deep layers must therefore preserve clean historical context for future tokens at $t ^ { \prime } > t .$ MoLT-KV sharpens this conflict because its normalized loop output $z ^ { r }$ feeds the vocabulary projection while also supplying memory KV to the next loop.

U-MoLT physically isolates these two responsibilities. The normalized encoder output $z ^ { r }$ sits midway through the network rather than directly beneath the prediction head. It can therefore act as a high-fidelity shared memory without collapsing toward next-token logits. In contrast, hidden states in the cross-only MoLT Decoder never supply KV for future tokens and never feed back into the encoder. The decoder residual stream can therefore specialize toward predicting $x _ { t + 1 }$ without contaminating the memory read by later tokens. Even at the deepest decoder layers, independent decoder KV projections can still read clean context from $z ^ { r }$ right before the final prediction. Our ablations in Table 2 are consistent with this view. Across all 6 matched U-MoLT triplets, decoder self-attention under the self setting raises CE by 0.014–0.021 relative to independent per-layer projections under re-proj. Independent projections also beat shared projections by 0.009–0.018 CE, showing that decoder layers benefit from separate views of the same normalized encoder output. In Table 8, however, this cross-only decoder design also depends on the backbone’s sequence layers. On Qwen3.5, forcing decoder GDN layers to read only encoder-projected memory in U-MoLT-CT2 lags U-MoLT-CT1 by 0.003 mean CE across the 11 domains, while still not achieving exact single-position prefill omission (Section 4.5). On hybrid backbones with non-attention sequence mixers, retaining decoder-state recurrence in hybrid U-MoLT adaptations or using plain MoLT stacks therefore remains an important alternative.

Beyond two stages: Encoder–Neck–Decoder architectures U-MoLT splits a looped Transformer into two stages, using a looped encoder for memory construction and a cross-only decoder for prediction readout. A natural generalization is a three-stage Encoder–Neck–Decoder architecture. In this layout, a non-looped encoder extracts foundational context, a looped middle neck performs iterative cross-loop refinement, and a cross-only decoder handles prediction readout. Informally, this forms a “giraffe” network whose recurrent depth is elongated in the middle neck while keeping the encoder and decoder non-looped. In our preliminary experiments extending U-MoLT to this three-stage layout, looping the middle neck achieved the strongest validation results. This points toward an even cleaner separation among input encoding, iterative refinement, and prediction readout. We leave a systematic study of this “giraffe” architecture, including stage partitioning and inference schedules, to future work.

20

<!-- page 21 of 35 -->

Scaling to larger models Computational constraints have limited our scaling experiments to 700M and 1.5B dense models and 3B MoE models. How the gains from loop reuse evolve with larger model capacity and training budgets remains an open question. A broader scaling study could compare allocating additional computation to larger models or to additional loops, measuring prediction quality alongside training and inference cost. Such experiments would help determine how to balance parameter capacity and shared-weight loop computation as MoLT scales up.

## 6 Conclusion

In this paper, we present Mixture-of-Loops Transformer (MoLT), which uses keys and values (KV) as memory to selectively reuse computation across depths and loops. Through Mixture-of-Loops Attention (MoLA), MoLT spans MoLT-R under loop residual for expressivity and MoLT-KV under loop KV for plain-stack efficiency. Under loop KV, embedding restart and strict-prefix memory KV remove same-position cross-loop dependence. Trained via loop forcing, this enables single-traversal MoL decoding beyond the training loop horizon, while MoL-Hybrid decoding adds parallel prefill. To balance efficiency and quality, U-MoLT further separates memory construction from prediction readout and omits unused decoder traversals at inference. Experiments on 700M and 1.5B dense models and 3B MoE models trained with the OLMo3 recipe show consistent gains in perplexity and downstream accuracy. Continued pretraining on Qwen3.5-0.8B-Base confirms effective transfer to pretrained backbones, and MoL-Hybrid decoding achieves substantial latency reductions over fixed-loop decoding. These results suggest that explicit KV reuse across depths and loops is a practical and effective primitive for scaling computational depth in looped Transformers. We will release the full implementation of MoLT, and we hope it will serve as a foundation for building stronger looped large language models in the open-source community. MoLT integrates naturally with dense, MoE, and hybrid backbones. Beyond language modeling, it can be readily extended to multimodal intelligence, visual understanding, and world models, where iterative Transformer computation is increasingly adopted. We believe that principled information reuse across depths and loops will bring broad and lasting benefits across these diverse domains.

## References

[1] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. GQA: Training generalized multi-query transformer models from multi-head checkpoints. In EMNLP, 2023.

[2] Sangmin Bae, Yujin Kim, Reza Bayat, Sungnyun Kim, Jiyoun Ha, Tal Schuster, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Aaron Courville, and Se-Young Yun. Mixture-of-Recursions: Learning dynamic recursive depths for adaptive token-level computation. In NeurIPS, 2025.

[3] Shaojie Bai, J. Zico Kolter, and Vladlen Koltun. Deep equilibrium models. In NeurIPS, 2019.

[4] Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. PIQA: Reasoning about physical commonsense in natural language. In AAAI, 2020.

[5] William Brandon, Mayank Mishra, Aniruddha Nrusimha, Rameswar Panda, and Jonathan Ragan-Kelley. Reducing transformer key-value cache size with cross-layer attention. In NeurIPS, 2024.

[6] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. In NeurIPS, 2020.

[7] Ziyang Cai, Xingyu Zhu, Yihe Dong, Yinghui He, and Sanjeev Arora. T<sup>2</sup>MLR: Transformer with temporal middle-layer recurrence. In ICLR Workshop, 2026.

[8] Lizhang Chen, Jonathan Li, Chen Liang, Ni Lao, and Qiang Liu. Training-free looped transformers. arXiv:2605.23872, 2026.

[9] Yanbei Chen, Anirudh Goyal, and Raghuraman Krishnamoorthi. Scaling laws for looped mixture of experts. arXiv:2609.40316, 2026.

[10] Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. BoolQ: Exploring the surprising difficulty of natural yes/no questions. In NAACL, 2019.

[11] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? Try ARC, the AI2 reasoning challenge. arXiv:1803.05457, 2018.

21

<!-- page 22 of 35 -->

[12] Victor Conchello Vendrell, Arnau Padrés Masdemont, Niccolò Grillo, Jordi Ros-Giralt, Arash Behboodi, and Fabio Valerio Massoli. Memory-efficient looped transformer: Decoupling compute from memory in looped language models. arXiv:2605.07721, 2026.

[13] Zihang Dai, Zhilin Yang, Yiming Yang, Jaime Carbonell, Quoc V. Le, and Ruslan Salakhutdinov. Transformer-XL: Attentive language models beyond a fixed-length context. In ACL, 2019.

[14] DeepSeek-AI. DeepSeek-V4.1-Flash: Pushing the limits of KV cache compression. arXiv:2609.19969, 2026.

[15] Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, and Łukasz Kaiser. Universal transformers. In ICLR, 2019.

[16] Shivam Duggal, Zongze Wu, William T. Freeman, Antonio Torralba, Richard Zhang, and Eli Shechtman. Latent lattice language models. arXiv:2611.21608, 2026.

[17] Angela Fan, Thibaut Lavril, Edouard Grave, Armand Joulin, and Sainbayar Sukhbaatar. Addressing some limitations of transformers with feedback memory. arXiv:2002.09402, 2020.

[18] Leo Gao, Stella Biderman, Sid Black, Laurence Golding, Travis Hoppe, Charles Foster, Jason Phang, Horace He, Anish Thite, Noa Nabeshima, Shawn Presser, and Connor Leahy. The Pile: An 800GB dataset of diverse text for language modeling. arXiv:2101.00027, 2020.

[19] Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, Siddharth Singh, Brian R. Bartoldson, Bhavya Kailkhura, Abhinav Bhatele, and Tom Goldstein. Scaling up test-time compute with latent reasoning: A recurrent depth approach. In NeurIPS, 2025.

[20] Sidney Greenbaum and Gerald Nelson. The international corpus of English (ICE) project. World Englishes, 1996.

[21] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In ICLR, 2021.

[22] Alex Henry, Prudhvi Raj Dachapally, Shubham Shantaram Pawar, and Yuxuan Chen. Query-key normalization for transformers. In Findings of EMNLP, 2020.

[23] Zeyi Huang, Xuehai He, LiLiang Ren, Yiping Wang, Baolin Peng, Hao Cheng, Shuohang Wang, Pengcheng He, Jianfeng Gao, Yong Jae Lee, and Yelong Shen. Latent recurrent transformer: Architecture exploration, training strategies, and scaling behavior. In Findings of EMNLP, 2026.

[24] Ahmadreza Jeddi, Marco Ciccone, and Babak Taati. LoopFormer: Elastic-depth looped transformers for latent reasoning via shortcut modulation. In ICLR, 2026.

[25] Da Ju, Stephen Roller, Sainbayar Sukhbaatar, and Jason Weston. Staircase attention for recurrent processing of sequences. In NeurIPS, 2022.

[26] Ferdinand Kapl, Emmanouil Angelis, Kaitlin Maile, Johannes von Oswald, and Stefan Bauer. From growing to looping: A unified view of iterative computation in LLMs. In ICML, 2026.

[27] Kimi Team. Attention residuals. arXiv:2603.15031, 2026.

[28] Kimi Team. Kimi K3: Open frontier intelligence. arXiv:2607.24653, 2026.

[29] Jonas Knupp, Jan Hendrik Metzen, Jeremias Bohn, Georg Groh, and Kristian Kersting. Depth-recurrent attention mixture (Dreamer): Giving latent reasoning the attention it deserves. In NeurIPS, 2026.

[30] Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, and Radu Soricut. ALBERT: A lite BERT for self-supervised learning of language representations. In ICLR, 2020.

[31] Jiaqi Leng, Minshen Zhang, Zhaofeng Sun, Yu-Yang Qian, Peng Zhao, and Hao Zhang. Looping deeper without growing the KV cache: Recurrent depth for causal encoder-decoders. arXiv:2611.13378, 2026.

[32] Shuzhen Li, Yifan Zhang, Jiacheng Guo, Quanquan Gu, and Mengdi Wang. DeepLoop: Depth scaling for looped transformers. arXiv:2607.13491, 2026.

[33] Lucia Licakova, Niklas Schmidinger, Lukas Hauzenberger, Sebastian Böck, and Sepp Hochreiter. Architectures and KV replay for depth-recurrent language models. In NeurIPS Workshop, 2026.

[34] Kyle Lo, Lucy Lu Wang, Mark Neumann, Rodney Kinney, and Daniel Weld. S2ORC: The Semantic Scholar open research corpus. In ACL, 2020.

[35] Andrei Marchenko, Viacheslav Bezrukov, Oleg Kashurin, Inessa Fedorova, Dmitry Bocharov, Yuliana Shakhvalieva, Maria Tikhonova, and Valerii Ternovskii. Closing the loop: Practical training recipes for looped language models. arXiv:2610.00673, 2026.

[36] Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models. In ICLR, 2017.

22

<!-- page 23 of 35 -->

[37] Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? A new dataset for open book question answering. In EMNLP, 2018.

[38] Amirkeivan Mohtashami, Matteo Pagliardini, and Martin Jaggi. CoTFormer: A chain of thought driven architecture with budget-adaptive computation cost at inference. In ICLR, 2025.

[39] Giovanni Monea, Keshav Ramji, Yousef El-Kurdi, Luis A. Lastras, Yoav Artzi, Nathan Godey, and Ramón Fernandez Astudillo. The surprising effectiveness of shared memory in looped transformers. arXiv:2610.02383, 2026.

[40] Olmo Team. Olmo 3. arXiv:2512.13961, 2025.

[41] Costin-Andrei Oncescu, Depen Morwani, Samy Jelassi, Alexandru Meterez, Mujin Kwun, and Sham Kakade. The recurrent transformer: Greater effective depth and efficient decoding. arXiv:2604.21215, 2026.

[42] Matteo Pagliardini, Amirkeivan Mohtashami, Francois Fleuret, and Martin Jaggi. DenseFormer: Enhancing information flow in transformers via depth weighted averaging. In NeurIPS, 2024.

[43] Guilherme Penedo, Hynek Kydlíček, Loubna Ben Allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro von Werra, and Thomas Wolf. The FineWeb datasets: Decanting the web for the finest text data at scale. In NeurIPS, 2024.

[44] Hayden Prairie, Zachary Novack, Taylor Berg-Kirkpatrick, and Daniel Y. Fu. Parcae: Scaling laws for stable looped language models. In COLM, 2026.

[45] Hayden Prairie, Jacob M. Ryan, Taylor Berg-Kirkpatrick, and Daniel Y. Fu. BeNice! Closing looping’s inferencememory gap via KV-sharing. arXiv:2610.31633, 2026.

[46] Qwen Team. Qwen3.5: Towards native multimodal agents. Technical Blog, [https://qwen.ai/blog?id=qwen3.5](https://qwen.ai/blog?id=qwen3.5),2026.

[47] Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, and Ilya Sutskever. Language models are unsupervised multitask learners. OpenAI blog, 2019.

[48] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. JMLR, 2020.

[49] Machel Reid, Victor Zhong, Suchin Gururangan, and Luke Zettlemoyer. M2D2: A massively multi-domain language modeling dataset. In EMNLP, 2022.

[50] Melissa Roemmele, Cosmin Adrian Bejan, and Andrew S. Gordon. Choice of plausible alternatives: An evaluation of commonsense causal reasoning. In AAAI Spring Symposium, 2011.

[51] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. WinoGrande: An adversarial Winograd schema challenge at scale. In AAAI, 2020.

[52] Luca Soldaini, Rodney Kinney, Akshita Bhagia, Dustin Schwenk, David Atkinson, Russell Authur, Ben Bogin, Khyathi Chandu, Jennifer Dumas, Yanai Elazar, Valentin Hofmann, Ananya Jha, Sachin Kumar, Li Lucy, Xinxi Lyu, Nathan Lambert, Ian Magnusson, Jacob Morrison, Niklas Muennighoff, Aakanksha Naik, Crystal Nam, Matthew Peters, Abhilasha Ravichander, Kyle Richardson, Zejiang Shen, Emma Strubell, Nishant Subramani, Oyvind Tafjord, Evan Walsh, Luke Zettlemoyer, Noah Smith, Hannaneh Hajishirzi, Iz Beltagy, Dirk Groeneveld, Jesse Dodge, and Kyle Lo. Dolma: An open corpus of three trillion tokens for language model pretraining research. In ACL, 2024.

[53] Feichen Song, Boyi Zeng, Yiqin Hao, Shixiang Song, He Li, Yizhou Yang, Zitong Wang, Yifan Liu, Ziwei He, and Zhouhan Lin. LoopFold: Parallelizing recurrent depth in looped transformers. arXiv:2610.35556, 2026.

[54] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. RoFormer: Enhanced transformer with rotary position embedding. Neurocomputing, 2024.

[55] Yutao Sun, Li Dong, Yi Zhu, Shaohan Huang, Wenhui Wang, Shuming Ma, Quanlu Zhang, Jianyong Wang, and Furu Wei. You only cache once: Decoder-decoder architectures for language models. In NeurIPS, 2024.

[56] Yutao Sun, Li Dong, Tianzhu Ye, Shaohan Huang, Jianyong Wang, and Furu Wei. Universal YOCO for efficient depth scaling. arXiv:2604.01220, 2026.

[57] Shaowen Wang, Ge Zhang, Kairong Luo, Yuhao Wu, Shaofan Liu, Jiaheng Liu, Wenhao Huang, Shen Yan, and Jian Li. SMELT: Scaling laws for compute-matched MoE looped transformers. arXiv:2609.01343, 2026.

[58] Xi Wang, Ziyang Cai, Zheng Zhan, Harry Dong, Ying Fan, Gustavo de Rosa, Tim Pearce, and John Langford. Full-bandwidth transformer. arXiv:2608.08888, 2026.

[59] Yuxiang Wang, Kunyu Feng, Yingda Shen, Haoning Xu, Junyu Wang, and Zhizheng Wu. RecurTrace: Adaptive latent reasoning with loop-time memory. arXiv:2609.03379, 2026.

23

<!-- page 24 of 35 -->

[60] Johannes Welbl, Nelson F. Liu, and Matt Gardner. Crowdsourcing multiple choice science questions. In WNUT, 2017.

[61] Bohong Wu, Mengzhao Chen, Xiang Luo, Shen Yan, Qifan Yu, Fan Xia, Tianqi Zhang, Hongrui Zhan, Zheng Zhong, Xun Zhou, Siyuan Qiao, and Xingyan Bin. Parallel loop transformer for efficient test-time computation scaling. arXiv:2510.24824, 2025.

[62] Haoyi Wu and Kewei Tu. Layer-condensed KV cache for efficient inference of large language models. In ACL, 2024.

[63] Haoyi Wu, Zhihao Teng, and Kewei Tu. Parallel continuous chain-of-thought with Jacobi iteration. In EMNLP, 2025.

[64] Lele Yang, Muxi Diao, Zhonghao Yan, Jiankang Chen, Bin Wen, Tingting Gao, Wentao Zhang, Kongming Liang, Zhanyu Ma, and Weiran Xu. LooM: Loop-invariant memory for causal encoder–decoder language models. arXiv:2611.06835, 2026.

[65] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving Mamba2 with delta rule. In ICLR, 2025.

[66] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. HellaSwag: Can a machine really finish your sentence? In ACL, 2019.

[67] Boyi Zeng, He Li, Shixiang Song, Yixuan Wang, Zitong Wang, Ziwei He, Xinbing Wang, and Zhouhan Lin. PonderLM-2: Pretraining LLM with latent thoughts in continuous space. In ICML, 2026.

[68] Biao Zhang and Rico Sennrich. Root mean square layer normalization. In NeurIPS, 2019.

[69] Xuanlei Zhao, Hailun Xu, Kai Wang, Yang Luo, Yingxuan Ren, Zirui Zhu, Yuxuan Lou, Kun Xu, Yan Wang, Kanchan Sarkar, and Yang You. Unlocking the power of loops in pretrained LLMs with loop residuals. arXiv:2611.31094, 2026.

[70] Lianghui Zhu, Yuxin Fang, Bencheng Liao, Shijie Wang, Tianheng Cheng, Zilong Huang, Chen Chen, Lai Wei, Yutao Zeng, Ya Wang, Yi Lin, Yu Li, and Xinggang Wang. Mixture-of-depths attention. arXiv:2603.15619, 2026.

[71] Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, Ziniu Li, Haoran Que, Boyi Wei, Zixin Wen, Fan Yin, He Xing, Lu Li, Jiajun Shi, Kaijing Ma, Shanda Li, Taylor Kergan, Andrew Smith, Xingwei Qu, Mude Hui, Bohong Wu, Qiyang Min, Hongzhi Huang, Xun Zhou, Wei Ye, Jiaheng Liu, Jian Yang, Yunfeng Shi, Chenghua Lin, Enduo Zhao, Tianle Cai, Ge Zhang, Wenhao Huang, Yoshua Bengio, and Jason Eshraghian. Scaling latent reasoning via looped language models. arXiv:2510.25741, 2025.

24

<!-- page 25 of 35 -->

![Chart block](doc:f9e4c25/tier:basic/page:25/block:1)

![Chart block](doc:f9e4c25/tier:basic/page:25/block:2)

Figure 6 Training and validation token efficiency at 700M scale from 80B to 400B tokens. The left panel plots smoothed final-loop training CE, sampled every 100 steps through step 95,300 with a 20-point moving average. The right panel plots the separate 11-domain mean validation CE curve. Teal arrows trace horizontally from OLMo3’s final plotted CE to the matching U-MoLT curve, and gray arrows show the final CE gap. U-MoLT achieves a 1.5× input-token speedup on smoothed final-loop training CE with a final gap of 0.035. On 11-domain mean validation CE, U-MoLT reaches OLMo3’s 400B loss at 232.8B tokens, yielding a 1.7× speedup and a final gap of 0.045.

Table 10 Per-domain validation CE and token speedup at 700M scale and 400B tokens. Paired 11-domain run on a separate 400B data split from Table 5. Lower CE is better, and ∆CE and ∆PPL = 100[exp(∆CE) − 1] use unrounded values, giving the relative change in geometric mean perplexity on the equal-domain mean row. Match tokens is where U-MoLT reaches OLMo3’s 400B CE. Speedup is 400.0B/Match tokens.

| Domain | OLMo3 CE | U-MoLT CE | ∆ CE | ∆ PPL (%) | Match tokens (B) | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| C4 | 2.909 | 2.867 | -0.042 | -4.13% | 240.4 | 1.7× |
| Books | 2.774 | 2.729 | -0.045 | -4.38% | 277.1 | 1.4× |
| Common Crawl | 3.051 | 3.010 | -0.041 | -4.00% | 242.6 | 1.6× |
| peS2o | 2.157 | 2.122 | -0.035 | -3.49% | 239.2 | 1.7× |
| Reddit | 3.220 | 3.182 | -0.037 | -3.66% | 240.0 | 1.7× |
| Stack | 1.303 | 1.272 | -0.031 | -3.01% | 249.9 | 1.6× |
| Wiki | 2.536 | 2.493 | -0.044 | -4.27% | 250.5 | 1.6× |
| ICE | 2.893 | 2.832 | -0.061 | -5.87% | 187.9 | 2.1× |
| M2D2-S2ORC | 3.021 | 2.975 | -0.046 | -4.52% | 217.1 | 1.8× |
| Pile | 2.225 | 2.186 | -0.039 | -3.87% | 236.5 | 1.7× |
| WikiText-103 | 2.491 | 2.417 | -0.074 | -7.15% | 201.6 | 2.0× |
| Equal-domain mean | 2.598 | 2.553 | -0.045 | -4.40% | 232.8 | 1.7× |

## .1 Per-Domain Validation Trajectories

## A 700M/400B Convergence and Scaling Study

This appendix details the paired 700M/400B convergence and compute study in Section 4.3 across 11 periodic evaluation domains (including Dolma Wiki). Because it uses a separate 400B data split from Tables 4 and 5, absolute CE values differ slightly from ln(PPL) in Table 5, with consistent relative gains across shared domains.

25

<!-- page 26 of 35 -->

![Chart block](doc:f9e4c25/tier:basic/page:26/block:1)

Figure 7 Per-domain validation CE trajectories at 700M scale from 80B to 400B tokens. Each panel shows validation CE for OLMo3-700M and U-MoLT-700M, where lower is better. Teal arrows mark where U-MoLT reaches OLMo3’s final 400B CE via linear interpolation, and gray arrows show the final CE gap. Annotated factors report the resulting input-token speedup, ranging from 1.4× to 2.1× across domains.

Table 11 Configuration, training cost, and token efficiency for the 700M models trained on 400B tokens. Wall-clock runtime and GPU-hours cover the complete 400B-token training run.

| Quantity | OLMo3 baseline | U-MoLT | Ratio / ∆ |
| --- | --- | --- | --- |
| Unique trainable parameters | 700.53M | 711.02M | +1.50% |
| Backbone organization | 38L (1 loop) | 19L + 19L (2 loops) | shared weights |
| Block execution (train / eval) | 38 / 38 | 76 / 57 | 2.00× / 1.50× |
| Theoretical training FLOPs (PFLOPs) | 2.446 × 10<sup>6</sup> | 4.918 × 10<sup>6</sup> | 2.01× |
| Total wall-clock runtime (hours) | 110.1 | 219.2 | 1.99× |
| Total compute (H20 GPU-hours, 64 GPUs) | 7,049 | 14,026 | 1.99× |
| Peak active GPU memory (GiB) | 43.6 | 58.4 | 1.34× |
| Tokens to match 400B baseline CE | 400.0B | 232.8B (1.7×) | -41.8% |

## A.1 Training Convergence and Compute Cost

Both models are trained from scratch on a deterministic 400B-token split of OLMo-mix-0625-official with 4,096-token contexts and a 4.19M-token global batch over 95,368 steps. They use the Dolma2 tokenizer with a padded vocabulary size of 100,352 and tied embeddings. Optimization uses AdamW with $\beta _ { 1 } = 0 . 9$ $\beta _ { 2 } = 0 . 9 5$ , weight decay 0.1 excluding embeddings, and gradient clipping 1.0. The learning rate warms up over 2,000 steps to $3 \times 1 0 ^ { - 4 }$ and follows cosine decay to $3 \times 1 0 ^ { - 5 }$ . The OLMo3 baseline is a 38-layer dense Transformer with width 1,024, 16 query heads, 8 KV heads [1], QK normalization, and 700.53M unique parameters. U-MoLT partitions the 38 blocks into a 19-layer encoder and a 19-layer decoder, totaling 711.02M parameters, or +1.50%. It runs N = 2 shared-weight loops with sparse MoLA placement at even encoder

26

<!-- page 27 of 35 -->

![Chart block](doc:f9e4c25/tier:basic/page:27/block:1)

Figure 8 Downstream answer BPB trajectories at 700M scale from 80B to 400B tokens. Each panel shows gold-answer BPB for OLMo3-700M and U-MoLT-700M across 11 representative benchmarks, where lower is better. Teal arrows mark where U-MoLT reaches OLMo3’s final 400B BPB via linear interpolation, with input-token speedups from 1.4× to 2.6×, and gray arrows show the final BPB gap. Across all 55 answer-BPB evaluations in the suite, U-MoLT improves 44 evaluations, reducing mean BPB from 1.094 to 1.075 with a 1.6× token speedup.

layers and full-history current-loop depth KV. Because validation only uses the final-loop predictions, U-MoLT omits the first-loop decoder during evaluation and executes 57 blocks per token versus 38 in the baseline.

Table 11 and Fig. 6 summarize the compute cost and token efficiency of the 700M/400B comparison. With only +1.50% additional parameters, U-MoLT achieves a 1.5× token speedup on smoothed final-loop training CE with a final gap of 0.035. On 11-domain mean validation CE, it matches OLMo3’s 400B endpoint at 232.8B tokens, yielding a 1.7× token speedup, or 41.8% fewer tokens. In total compute, 2-loop training uses 2.01× theoretical FLOPs, 1.99× wall-clock runtime, and 1.34× peak active GPU memory. Because U-MoLT reaches the baseline’s final FLOP budget at 198.9B tokens, midway through the 400B cosine schedule, an exact equal-compute comparison requires a dedicated run decayed to completion at that budget.

Fig. 7 and Table 10 report validation CE across all 11 domains. U-MoLT leads across all 11 domains from 12.6B tokens through 400B tokens. At 400B tokens, equal-domain mean CE drops by 0.045, from 2.598 to 2.553, corresponding to a 4.40% reduction in geometric mean perplexity across the 11 domains. Per-domain perplexity reductions range from 3.01% on Stack to 7.15% on WikiText-103. Across domains, matching OLMo3’s final CE yields a 1.4–2.1× input-token speedup, or 1.7× overall, reaching 2.0× on WikiText-103 and 2.1× on ICE.

## A.2 Downstream Answer-Likelihood Trajectories

On these paired 700M/400B runs, Fig. 8 tracks gold-answer bits per byte (BPB), where lower is better, across 11 representative science QA, reading-comprehension, math, and code benchmarks, complementing Table 4. Across all 55 answer-BPB evaluations in the OLMo3 suite, U-MoLT improves 44 evaluations and reduces

27

<!-- page 28 of 35 -->

the overall mean from 1.094 to 1.075, matching OLMo3’s 400B endpoint at 243.3B tokens for a $1 . 6 \times$ token speedup. Notable token speedups reach 2.6× on SciQ, 2.4× on $\mathrm { S Q u A D }$ , 2.2× on MultiPL-E MBPP, 2.1× on SciRIFF and GSM8K, and 1.7× on Minerva Math. Because BPB evaluates teacher-forced log-likelihood on reference solutions, it measures answer probability rather than free-form generation pass rates.

## B Analyzing Loop KV: Recurrence, Loop Forcing, and Efficiency

Why can loop KV break the sequential-loop decoding bottleneck while preserving multi-loop computation over the prefix, whereas loop residual cannot? We answer this question for the all-layer MoLA stacks of MoLT-KV and U-MoLT in three steps. First, we derive the strictly triangular recurrence of loop KV and verify autoregressive causality (Section B.1). This establishes single-traversal equivalence for MoL and MoL-Hybrid decoding and quantifies the resulting multi-loop path depth over the prefix. Second, we explain how loop forcing trains this token-ordered recurrence in parallel and how 2-loop training prepares the model for recursively generated prefix memory KV (Section B.2). Third, we prove decoder omission for U-MoLT and quantify traversal, KV-storage, and per-traversal computational costs (Section B.3).

## B.1 Strictly Triangular Recurrence and Single-Traversal Decoding

Strictly triangular recurrence Under loop residual, token t in feedback loop $r   >   1$ depends on its own preceding-loop output $z _ { t } ^ { r - 1 }$ . In MoLT-R, it also reads preceding-loop local KV $\mathcal { D } _ { \mathrm { p r e v } }$ at position t. This same-position cross-loop dependence forces inference to run all N loops sequentially before producing a token’s final output.

Under loop KV, embedding restart fixes the layer-0 input at $X _ { t } ^ { r , 0 } = e ( x _ { t } )$ , and strict-prefix memory reads restrict $S _ { \mathrm { m e m } }$ to $z _ { < t } ^ { r - 1 }$ . Current-loop depth KV $\mathcal { D } _ { \mathrm { c u r } }$ come only from layers $k \leq \ell$ at position t, so they introduce no cross-loop dependence. Layer projections, RoPE, normalization, and feed-forward updates are also position-wise. For fixed inputs and deterministic evaluation, every feedback loop therefore reduces to the strictly triangular map

$$
z _ { t } ^ { r } = F _ { t } ( x _ { t } , z _ { < t } ^ { r - 1 } ) , \qquad r \geq 2 .\tag{9}
$$

The index t records the token’s RoPE position and prefix length. Parameters and depth-source selection are shared across loops without loop-index dependence. Together with embedding restart from $e ( x _ { t } )$ , this makes $F _ { t }$ identical for all $r \geq 2$ . Each evaluation of $F _ { t }$ runs one traversal of the shared stack with MoLA from $e ( x _ { t } )$ followed by output normalization. At $t = 0$ , strict-prefix sequence KV are empty, so including own KV keeps every layer’s KV set nonempty.

Loop 1 reads current-loop sequence KV at $j < t$ and current-loop depth KV at $k \leq \ell$ of position t. Its raw and normalized outputs therefore depend only on $x   \leq   t$ . Inside each evaluation of $F _ { t }$ in Eq. (9), every layer reads only strictly earlier positions $j < t$ and current-position states at t. Induction over loops keeps every raw and normalized loop output dependent only on $x   \leq   t$ under fixed-loop decoding. Induction over token positions gives the same property for MoL decoding, and for MoL-Hybrid decoding after its fixed-loop prefill. With MoLT-KV’s position-wise prediction head and U-MoLT’s causal cross-only decoder over $j \leq t ,$ all three schedules preserve autoregressive causality.

Finite-prefix stabilization and empty-cache MoL decoding Because Eq. (9) has no diagonal dependence across loops, a sufficiently long unroll stabilizes from earlier positions to later ones. LCKV proves finite-iteration equivalence for top-layer feedback under a similar triangular dependency [62]. Here the same induction extends to per-layer memory KV projections from the loop output, current-loop depth KV, and a distinct first-loop initialization. It also carries over to U-MoLT’s decoder readout and MoL-Hybrid’s parallel prefill below.

Proposition 1 (Finite-prefix stabilization). For fixed inputs and shared deterministic maps in ${ \mathit { E q . ~ } } ( 9 )$ with own KV included in $\mathcal { D } _ { \mathrm { c u r } }$ , there is a unique stabilized solution $z _ { t } ^ { \star } = F _ { t } ( x _ { t } , z _ { < t } ^ { \star } )$ . Starting from any first-loop states $z ^ { 1 }$ , position t equals $z _ { t } ^ { \star }$ for every $r \geq t + 2$

Proof. The solution is constructed uniquely in token order. $\mathrm { A t } \; t   =   0 , \; F _ { 0 }$ has no memory argument, so $z _ { 0 } ^ { r } = F _ { 0 } ( x _ { 0 } ) = z _ { 0 } ^ { \star }$ for all $r \geq 2$ , regardless of $z _ { 0 } ^ { 1 }$ . Suppose the claim holds for positions $j < t$ . For $r \geq t + 2$

28

<!-- page 29 of 35 -->

the preceding loop satisfies $r - 1 \geq j + 2$ for every $j < t .$ . Hence $z _ { < t } ^ { r - 1 } = z _ { < t } ^ { \star }$ , and substitution into Eq. (9) gives $z _ { t } ^ { r } = z _ { t } ^ { \star }$ . No contraction assumption is needed because the dependency graph is strictly triangular.

MoL decoding implements this token-ordered recurrence directly from empty caches.

Corollary 1 (Token-ordered recurrence). Assume the conditions of Proposition 1, together with the deterministic shared stack and readouts in Eqs. (2), (6) and (7). Processing a fixed input sequence from empty caches by evaluating $F _ { 0 } , F _ { 1 } , \ldots , F _ { T - 1 }$ once in token order produces the stabilized solution $z ^ { \star }$ . At every position t, the raw outputs and next-token distributions match every unroll of depth $r \geq t + 2$ . Across the length-T sequence, they match every unroll of depth $r \geq T + 1$

Proof. By induction on $t ,$ evaluating $F _ { 0 } , F _ { 1 } , \ldots , F _ { T - 1 }$ from empty caches yields $z _ { t } ^ { \star }$ at every position. For any $r \geq t + 2$ , Proposition 1 gives $z _ { < t } ^ { r - 1 } = z _ { < t } ^ { \star }$ . Both executions therefore enter the shared stack at position t with the same embedding $e ( x _ { t } )$ and normalized prefix outputs $z _ { < t } ^ { \star } .$ Induction over layers preserves all current-loop depth KV and the raw output $X _ { t } ^ { r , L }$ or $X _ { t } ^ { r , L _ { E } }$ . In MoLT-KV, the prediction head receives the same raw output, so the next-token distributions agree. In U-MoLT, every position $j \leq t$ satisfies $r \geq j + 2 ,$ so $z _ { \leq t } ^ { r } = z _ { \leq t } ^ { \star } .$ The decoder starts from the same raw encoder output and projects the same decoder KV from $z _ { \leq t } ^ { \star } ,$ so the next-token distributions also agree. □

Because every position yields the same next-token distribution, token-by-token induction extends this equivalence to autoregressive generation under greedy decoding or matched sampling draws. At each step t, empty-cache MoL decoding matches any unroll of depth $r \geq t + 2$ evaluated on the generated prefix $x   \leq   t$

Parallel prefill and conditional stabilization under MoL-Hybrid decoding Empty-cache MoL decoding recovers the full-sequence stabilized solution $z ^ { \star } \; ( \mathrm { C o r o l l a r y ~ 1 } )$ , but it processes prompt tokens sequentially. MoL-Hybrid decoding keeps parallel prefill over a length-P prompt by initializing prompt memory KV from parallel k-loop outputs $z _ { < P } ^ { k } ,$ , with $k \in \{ 1 , 2 \}$ . In U-MoLT, prompt decoder KV are also projected from $z _ { < P } ^ { k }$ . After predicting the first continuation token x<sub>P</sub> at position $P - 1$ , MoL-Hybrid decoding applies $F _ { t }$ once per continuation token $t = P + m$ for $m \geq 0 ;$

$$
z _ { t } ^ { \operatorname { h y b } } = F _ { t } \Big ( x _ { t } , \left[ z _ { < P } ^ { k } , z _ { P : t - 1 } ^ { \operatorname { h y b } } \right] \Big ) \: , \qquad t \geq P .\tag{10}
$$

Because prompt states stay fixed at $z _ { < P } ^ { k }$ instead of stabilizing to $z _ { < P } ^ { \star } ,$ the full-sequence guarantee of Corollary 1 applies only to empty-cache MoL decoding. However, Eq. (10) preserves the same strictly triangular structure over continuation indices $m = t - P \geq 0$ . Parallel prefill therefore does not cap continuation depth at k loops. To formalize this, we compare Eq. (10) with a multi-loop unroll that holds prompt outputs fixed at $z _ { < P } ^ { k }$ and repeatedly updates only the continuation.

Corollary 2 (Prompt-conditioned stabilization). Fix a length-P prompt $x _ { \le P }$ with frozen prompt outputs $z _ { < P } ^ { k }$ from parallel k-loop prefill, and consider fixed continuation inputs $x _ { P } , \ldots , x _ { T - 1 }$ indexed by $m = t -$ $P   \geq   0$ Under the assumptions of Corollary 1, applying Eq. (10) once per continuation token yields a unique stabilized continuation $z _ { P ; T - 1 } ^ { \mathrm { h y b } }$ . Consider any fixed-prompt continuation unroll defined for $s \geq 2$ by $\begin{array} { r } { \tilde { z } _ { t } ^ { s } = F _ { t } ( x _ { t } , [ z _ { < P } ^ { k } , \tilde { z } _ { P : t - 1 } ^ { s - 1 } ] ) } \end{array}$ . It starts from arbitrary initial continuation states $\tilde { z } _ { P : T - 1 } ^ { 1 }$ while keeping $z _ { < P } ^ { k }$ frozen. In U-MoLT, both schedules use the same frozen prompt decoder KV projected from $z _ { < P } ^ { k }$ . At every continuation position $t = P + m$ , the raw outputs and next-token distributions of Eq. (10) match every such continuation unroll of depth $s \geq m + 2$

Proof. Define the shifted maps $\widetilde { F } _ { m } ( x _ { P + m } , u _ { < m } ) = F _ { P + m } ( x _ { P + m } , [ z _ { < P } ^ { k } , u _ { < m } ] )$ for $m \geq 0$ . Because $z _ { < P } ^ { k }$ is fixed across loops, $\{ \widetilde { F } _ { m } \} _ { m \geq 0 }$ has the same strictly triangular form as Eq. (9) over $m \geq 0$ . Applying Proposition 1 to $\{ \widetilde { F } _ { m } \} _ { m \geq 0 }$ yields the unique stabilized continuation $z _ { P ; T - 1 } ^ { \mathrm { h y b } }$ , with $\tilde { z } _ { t } ^ { s }   =   z _ { t } ^ { \mathrm { h y b } }$ for all $s \geq m + 2$ . For any $s \geq m + 2$ , every earlier continuation position $j$ with $P \leq j <$ t satisfies $s - 1 \geq ( j - P ) + 2$ . Both schedules therefore enter the shared stack at $t = P + m$ with the same $e ( x _ { t } )$ , frozen $z _ { < P } ^ { k }$ , and continuation prefix $z _ { P ; t - 1 } ^ { \mathrm { h y b } } .$ Induction over layers therefore preserves all current-loop depth KV and the raw loop output, so MoLT-KV next-token distributions agree. In U-MoLT, prompt decoder KV at $j < P$ come from the same frozen $z _ { < P } ^ { k } ,$

29

<!-- page 30 of 35 -->

and every continuation position $P \leq j \leq t$ satisfies $s \geq ( j - P ) + 2$ . Hence $\tilde { z } _ { j } ^ { s } = z _ { j } ^ { \mathrm { h y b } }$ for $P \leq j \leq t$ . The decoder therefore starts from the same raw encoder output and reads the same decoder KV, giving identical next-token distributions. □

The same token-by-token induction extends this equivalence to autoregressive generation under greedy decoding or matched sampling draws. With continuation recursion preserved, the two prefill depths trade prompt representation quality against prefill cost. MoL-Hybrid-1 minimizes prefill latency and projects prompt memory KV from $z _ { < P 1 } ^ { 1 }$ , matching the memory source seen during 2-loop training. However, its prompt states stay at single-loop depth, and its first continuation prediction at $P - 1$ remains at loop-1 quality. In U-MoLT, its prompt decoder KV are also projected from $z _ { < P } ^ { 1 }$ throughout decoding. MoL-Hybrid-2 matches fixed 2-loop prediction at $P - 1$ and retains 2-loop prompt depth through $z _ { < P } ^ { 2 }$ . It projects prompt memory KV, and prompt decoder KV in U-MoLT, from $z _ { < P } ^ { 2 }$ for all continuation tokens.

Extension to sparse feedback placement The stabilization results in Proposition 1 and Corollaries 1 and 2 also extend to sparse feedback placement, such as the alternating-layer MoLT-KV checkpoint evaluated in Section 4.4. Each non-feedback layer reads causal current-loop sequence KV at $j \leq t$ and current-loop depth KV at t when enabled, without directly reading preceding-loop KV. The position induction in Proposition 1 and Corollary 1 therefore tracks every non-feedback layer’s current-loop sequence KV cache together with the normalized loop outputs $z _ { t } ^ { r }$ $At $r \geq t + 2$$ , both $z _ { < t } ^ { r - 1 }$ and each non-feedback layer’s current-loop sequence KV at $j < t$ have stabilized. Layer induction at position t then determines each non-feedback layer’s current-loop sequence KV at $t ,$ the raw output, and $z _ { t } ^ { \star }$ . For Corollary 2, both schedules also freeze and reuse the same loop-k current-loop sequence KV at every non-feedback layer over $j < P$ . MoL-Hybrid decoding then matches every such unroll of depth $s \geq m + 2$

Multi-loop computation over the prefix The stabilization bounds $r \geq t + 2$ and $s \geq m + 2$ reflect recursive memory propagation across tokens rather than repeated traversals of the same token. In a non-looped L-layer Transformer, layer ℓ reads sequence KV only from layer ℓ of earlier tokens. Because information never feeds from deeper layers back to shallower ones, any causal path traverses at most L blocks. For the all-layer stacks analyzed above, every shared-stack layer starting from layer 0 reads per-layer memory KV projected from completed normalized loop outputs at $j < t .$ . In fixed 2-loop execution, a causal path from an earlier token $x _ { j }$ with $j < t$ traverses up to 2L blocks in MoLT-KV and $2 L _ { E } + L _ { D }$ blocks in U-MoLT. Even with an equal split $L _ { E } = L _ { D } = L / 2$ , U-MoLT reaches $3 L / 2$ blocks over prefix context, exceeding a non-looped L-layer Transformer. Under MoL decoding, each token passes through the shared stack once from $e ( x _ { t } )$ yet each $\boldsymbol { z } _ { i } ^ { \star }$ builds on earlier stabilized outputs. From every earlier token $j < t ,$ the longest causal path traverses $( \dot { t } - j + 1 ) L$ blocks in MoLT-KV or $( t - j + 1 ) L _ { E } + L _ { D }$ blocks in U-MoLT. Because $t - j + 1 \geq 2 ,$ this maximum path depth is always at least the fixed 2-loop depth. MoL-Hybrid continuation steps preserve the same cross-token recursion from frozen prompt outputs $z _ { < P } ^ { k }$

Because embedding restart removes same-token cross-loop dependence and strict-prefix memory excludes $j = t ,$ , the current token traverses the shared stack only once along the path to its own output. Loop KV therefore trades same-token looping for cross-token memory recursion. Within each traversal, current-loop depth attention over $\mathcal { D } _ { \mathrm { c u r } }$ supplies same-position attention, and U-MoLT’s cross-only decoder adds causal readout over normalized encoder outputs at $j \leq t .$ . The empirical contribution of these components is measured in Table 2. A single traversal per token preserves multi-loop computation over the prefix through cross-token memory recursion.

## B.2 Parallel Training with Loop Forcing and Cross-Loop Alignment

The preceding results identify the unroll computed by single-traversal decoding, leaving two practical questions. First, how can we train $F _ { t }$ without running a sequential recurrence across all $T$ token positions? Second, how does training on $2$ loops prepare the model to use recursively generated prefix memory $\mathrm { K V } ,$ and how does this change in memory source affect continuation quality?

30

<!-- page 31 of 35 -->

Parallelizing feedback training with loop forcing Under loop residual, training and fixed-loop inference execute the same N-loop computation. Under loop KV, single-traversal decoding instead evaluates the token-ordered recurrence $z _ { t } ^ { \star } = F _ { t } ( x _ { t } , z _ { < t } ^ { \star } )$ . Directly training this recurrence requires $T$ sequential steps across the sequence, which is prohibitive at long context lengths. Loop forcing restores sequence parallelism in the same way teacher forcing parallelizes autoregressive training. For each feedback loop $r \geq 2 ,$ loop forcing conditions $F _ { t }$ on the preceding loop’s normalized outputs $z _ { < t } ^ { r - 1 }$ rather than on the sequentially constructed prefix $z _ { < t } ^ { \star }$ . Loop 1 computes $z ^ { 1 }$ in parallel using current-loop sequence KV. Each subsequent loop evaluates $F _ { t }$ in parallel across all positions. The multi-loop loss in Eq. (8) supervises every loop with positive weight. Training therefore runs in $N$ parallel passes instead of $T$ sequential steps. Loop forcing works with either open or detached cross-loop gradients. Open gradients let later-loop losses also refine earlier loop outputs through memory KV.

Cross-loop alignment and continuation quality The hardest extrapolation setting is $N = 2 ,$ where $F _ { t }$ never sees its own outputs during training. Analogous to exposure bias in autoregressive decoding, 2-loop training evaluates $F _ { t }$ only on memory KV projected from loop-1 outputs $z _ { < t } ^ { 1 }$ . Those outputs are produced with current-loop sequence KV rather than by $F _ { t }$ itself. During MoL decoding, $F _ { t }$ instead reads prefix memory KV projected from its own earlier outputs. Under MoL-Hybrid decoding with $k \in \{ 1 , 2 \}$ prefill loops, $F _ { t }$ reads frozen prompt memory KV projected from $z _ { < P } ^ { k }$ together with continuation memory KV recursively appended from its own earlier outputs. Without alignment across loops, recursive extrapolation over hundreds of continuation tokens could cause representation drift. Three training and architectural choices help support this shift in memory source.

First, supervising next-token prediction at every loop through the shared prediction readout encourages $z ^ { 1 }$ and $z ^ { 2 }$ to align under 2-loop training. In MoLT-KV, the shared vocabulary projection maps each supervised $z ^ { r }$ directly to next-token logits. In U-MoLT, the shared cross-only decoder starts from $\bar { X } ^ { r , L _ { E } }$ and reads $z ^ { r }$ through independent decoder KV projections across all $L _ { D }$ layers. Both loops also run the same shared stack from $e ( x _ { t } )$ . Together, these shared components encourage $z ^ { 1 }$ and $z ^ { 2 }$ to remain compatible when memory KV projections trained on $z ^ { 1 }$ are applied to $z ^ { 2 }$ and later recursive outputs. With detached gradients, loop-1 loss is the only loss that backpropagates into $z ^ { 1 }$ , directly aligning it with the shared readout. With open gradients, later-loop losses also backpropagate into $z ^ { 1 }$ through memory KV. Positive loop-1 weight then prevents later-loop losses from reshaping $z ^ { \bar { 1 } }$ solely as an internal feedback source. In Table $^ { 3 , }$ raising the relative weight on loop 2 lowers loop-2 CE but raises loop-1 CE. Loop-loss weights therefore trade loop-1 CE against loop-2 CE.

Second, embedding restart anchors each token’s residual stream to $e ( x _ { t } )$ , and single-traversal decoding runs the shared stack only once per token. Even when memory propagates recursively across hundreds of earlier positions, earlier normalized loop outputs never overwrite the current token’s residual stream. Instead, they enter only through softmax attention over prefix memory KV, competing with current-loop depth KV along the current token’s residual stream. Unlike unrolling loop residual to depth $r \geq t + 2$ at the same token, long continuations under MoL decoding therefore avoid compounding same-token residual drift away from $e ( x _ { t } )$

Third, even without a contraction assumption, normalization keeps activations and attention logits uniformly bounded across arbitrarily long recursive histories. For fixed parameters, output normalization bounds every normalized loop output and its projected memory values independently of position and unroll depth. Starting from a bounded token embedding $e ( x _ { t } )$ , each layer forms a softmax convex combination of sequence and depth values before its residual and feed-forward updates. Across a single finite traversal, layer induction therefore keeps every layer state and its current-loop local values bounded regardless of sequence length. In U-MoLT, the same finite-layer induction bounds the $L _ { D }$ decoder layers over projected decoder values. With norm-preserving RoPE, per-head affine RMS QK normalization further bounds attention logits.

At $t > 0$ under MoL decoding and across MoL-Hybrid continuation steps, each token still evaluates the feedback map $F _ { t }$ over prefix memory KV rather than running the loop-1 path. At the same time, 2-loop training under loop forcing supervises only one feedback step from $z ^ { 1 }$ to $z ^ { 2 } ,$ , so it does not train the recursion for extra gains over longer chains. Together with the three mechanisms above, these properties motivate the empirical evaluation in Section 4.4. In Table $6 ,$ MoL and MoL-Hybrid decoding achieve similar mean continuation CE to fixed 2-loop decoding on the evaluated windows. Across 8 windows totaling 7,168 teacher-forced targets,

31

<!-- page 32 of 35 -->

∆CE relative to fixed 2-loop decoding stays between −0.0005 and +0.0014.

## B.3 Computation and KV Storage

We now show how single-traversal decoding and U-MoLT’s cross-only decoder remove repeated per-step traversals, unused decoder traversals, and per-loop prefix KV caches.

Omitting unused decoder traversals In U-MoLT, the cross-only decoder reads only encoder-sourced decoder KV and stays outside the encoder feedback path.

Proposition 2 (Decoder omission). Fix the encoder schedule and its outputs, and consider the deterministic cross-only decoder and prediction head in $E q s .$ . (6) and (7). Every requested next-token distribution at position t is unchanged when all decoder work is omitted at unrequested loops. At requested loops, omitting decoder query, cross-attention, and feed-forward updates at other positions also leaves that distribution unchanged, provided decoder KV remain available at $j \leq t$

Proof. Omitting the decoder at an unrequested loop leaves subsequent encoder loops unchanged because decoder outputs are not fed back. At any requested position $t ,$ the decoder starts from the raw encoder output at t. Each decoder layer depends only on the preceding decoder state at t and on decoder KV projected from normalized encoder outputs at $j \leq t .$ Induction over decoder layers makes the next-token distribution at t independent of decoder states at all other positions. □

For next-token inference, the decoder runs its query, cross-attention, and feed-forward updates only at the final prefill position and once per decoding step. It projects decoder KV only from the final normalized encoder outputs of prefill and of each decoding step. In multi-loop prefill or decoding, all decoder work is skipped at intermediate loops. Because Proposition 2 holds for any fixed encoder schedule, this omission applies to fixed-loop, MoL, and MoL-Hybrid decoding alike.

Repeated block traversals Under loop residual, inference remains tied to fixed-loop execution and requires N shared-stack traversals per decoding step, or NL block traversals. Under loop KV, MoL and MoL-Hybrid decoding instead use one shared-stack traversal per decoding step, compared with N in fixed-loop decoding. Table 12 compares prefill block traversals, per-step decoding traversals, and prediction targets across U-MoLT schedules. Loop-forcing training runs the decoder at all N loops. At inference, Proposition 2 cuts fixed-loop U-MoLT from $N ( L _ { E } + L _ { D } )$ to $N L _ { E }$ full-prompt prefill blocks and from $N ( L _ { E } + L _ { D } )$ to $N L _ { E } + L _ { D }$ decoding blocks per step. For an L-layer MoLT-KV stack or a U-MoLT model partitioned with $L _ { E } + L _ { D } = L$ layers, both MoL and MoL-Hybrid decoding execute exactly L block traversals per decoding step, matching a non-looped L-layer Transformer. Relative to fixed 2-loop decoding with decoder omission in U-MoLT, this halves decoding traversals in MoLT-KV from 2L to L and reduces U-MoLT from $2 L _ { E } + L _ { D }$ to $L _ { E } + L _ { D }$

Prefill further separates the schedules and architectures. Empty-cache MoL decoding processes a length-P prompt one token at a time, losing prompt parallelism. This requires $P L _ { E }$ sequential single-token encoder block traversals in U-MoLT, or $P L$ in MoLT-KV. MoL-Hybrid-1 and MoL-Hybrid-2 restore parallel prefill with $k \in \{ 1 , 2 \}$ loops. An L-layer MoLT-KV stack runs kL full-prompt block traversals, doubling non-looped prefill depth at $k = 2 .$ . It then projects prompt memory KV from $z _ { < P } ^ { k }$ to initialize decoding. By Proposition 2, U-MoLT runs only $k L _ { E }$ full-prompt encoder block traversals. It then projects prompt memory KV and decoder KV from $z _ { < P } ^ { k }$ and runs $L _ { D }$ single-token decoder blocks at position $P - 1$ . With an equal split $L _ { E } = L _ { D } = L / 2$ , 2-loop prefill in U-MoLT executes $2 L _ { E } = L$ full-prompt block traversals. MoL-Hybrid-2 therefore matches a non-looped L-layer backbone in both full-prompt block depth and per-step decoding traversals.

KV storage MoL decoding also reduces persistent KV storage by retaining one prefix history for the shared stack instead of one per loop. Let D denote the hidden width, $H _ { k v }$ the number of KV heads, and h the dimension of each head. For U-MoLT with MoLA at every encoder layer and one decoder KV history for

32

<!-- page 33 of 35 -->

Table 12 Prefill and decoding block traversals in U-MoLT. Prefill blocks counts block traversals over a length-P prompt. Parallel schedules run each block across all P prompt tokens at once, whereas Mixture-of-Loops runs P sequential single-token steps of $L _ { E }$ encoder blocks. In the last three schedules, Prefill blocks counts encoder traversals only. With decoder omission, U-MoLT projects prompt decoder KV from the final normalized encoder outputs of prefill and runs $L _ { D }$ single-token decoder blocks only at position $P - 1$ . MoL-Hybrid-1/2 with $k \in \{ 1 , 2 \}$ prefill loops also projects prompt memory KV from $z _ { < P } ^ { k }$ after prefill. Encoder and Decoder list block traversals per decoding step, where each step consumes one token and predicts the next. The first two schedules run N encoder loops with per-loop prefix KV caches. Here $m = t - P \geq 0$ indexes continuation tokens, and s indexes the fixed-prompt continuation unroll. For MoLT-KV, set $L _ { E } = L$ and $L _ { D } = 0$

| Decoding schedule | Prefill blocks |  |  | Encoder Decoder Prediction target |
| --- | --- | --- | --- | --- |
| Fixed-loop, full decoder | Parallel, $N ( L _ { E } + L _ { D } )$ | $N L _ { E }$ | $N L _ { D }$ | Final prediction of the N-loop model |
| Fixed-loop, omitted decoder Parallel, | $N L _ { E }$ | NLE | $L _ { D }$ | Same final prediction as above |
| Mixture-of-Loops | Sequential, $P \times L _ { E }$ | $L _ { E }$ | $L _ { D }$ | Stabilized solution, $r \geq t + 2$ |
| MoL-Hybrid-1/2 | Parallel, kLE | $L _ { E }$ | $L _ { D }$ | Prompt-conditioned continuation, $s \geq m + 2$ |

final-loop predictions, per-layer KV projections give the following payloads for a length-T cached sequence:

$$
C _ { \operatorname { N l o o p } } = 2 T H _ { k v } h ( N L _ { E } + L _ { D } ) , \qquad C _ { \operatorname { M o L } } = 2 T H _ { k v } h ( L _ { E } + L _ { D } ) .\tag{11}
$$

MoL-Hybrid decoding has the same payload $C _ { \mathrm { M o L } }$ after prefill. For MoLT-KV, replace $L _ { E }$ with the stack depth L and omit the decoder term $L _ { D }$ in these expressions and the remaining cost analysis. Even under fixed 2-loop decoding with an equal split $L _ { E } = L _ { D } = L / 2$ , U-MoLT retains only one decoder KV cache. Its persistent KV storage therefore stays at 1.5× of a non-looped L-layer Transformer rather than 2×. Under MoL and MoL-Hybrid decoding, any U-MoLT partition with $L _ { E } + L _ { D } = L$ and any L-layer MoLT-KV stack reach $C _ { \mathrm { M o L } } = 2 T H _ { k v } h L$ , matching a non-looped L-layer Transformer of the same KV width. By contrast, exact fixed-loop decoding in the full-context Loop Model and MoLT-R baselines retains N full-length sequence KV caches across loops, keeping the N-fold KV-cache growth. These expressions count scalar elements for one sequence, with batch size and bytes per element determining the byte cost. They count persistent KV caches only and exclude temporary local KV and runtime overhead.

Local KV used only for depth attention can be released after their last reader at the current token. Sequence and decoder KV instead remain available as prefix caches for later tokens. In fixed-loop decoding, the shared stack keeps current-loop sequence KV for loop 1 and memory KV for each feedback loop. In MoL and MoL-Hybrid decoding, only one persistent memory KV cache is retained after prefill. Table 13 separates these stored objects by lifetime and sharing.

Table 13 Memory objects and their lifetimes. Sizes count stored scalar elements for one sequence and exclude batch size and runtime buffers. Paired sizes correspond to a length-T parallel loop and a single decoding step, respectively. A projected KV cache may coexist with the normalized loop output from which it is computed. For MoLT-KV, set $L _ { E } = L$ and omit decoder KV.

| Object | Typical size | Lifetime and sharing |
| --- | --- | --- |
| Normalized loop output | TD or D | Temporary output used to project memory KV and, in U-MoLT, decoder KV |
| Sequence KV, per history | 2TL<sub>E</sub>H<sub>kv</sub>h | Prefix cache: loop 1 current-loop sequence KV or memory KV |
| Decoder KV | 2TL<sub>D</sub>H<sub>kv</sub>h | U-MoLT: projected per layer from normalized encoder output |
| Depth KV, full history | ≤ 2TL<sub>E</sub>H<sub>kv</sub>h or ≤ 2L<sub>E</sub>H<sub>kv</sub>h | Transient local KV retained until the last reader in a length-T loop or decoding step |
| Depth KV, own only | 2TH<sub>kv</sub>h or 2H<sub>kv</sub>h | Own KV at the active layer, released after attention |

Projection and attention work Let $H _ { q }$ denote the number of query heads and $K _ { \ell } = | \mathcal { D } _ { t } ^ { r , \ell } |$ the number of local KV pairs read at layer ℓ. Separate memory projections add $2 D H _ { k v } h$ dense projection parameters per

33

<!-- page 34 of 35 -->

MoLA layer, or $2 L _ { E } D H _ { k v } h$ for the encoder, shared across loops. In U-MoLT, decoder KV projections replace standard self-attention KV projections and add no extra parameters. Keeping MoLA within the $L _ { E ^ { \prime } }$ -layer encoder therefore reduces added parameters and per-step memory projections relative to an L-layer MoLT-KV stack. Reusing local KV projections for depth reads adds no extra projection matrices, while affine QK normalization contributes gain parameters and elementwise work.

The first loop projects current-loop sequence KV at every layer and reuses them for depth attention, requiring $2 L _ { E } T D H _ { k v } h$ multiply-accumulates over a length-T sequence. In a parallel feedback loop $r > 1$ , memory KV projections from $z ^ { \dot { r - 1 } }$ and local KV projections from $\bar { X } ^ { r , \ell }$ each require $2 L _ { E } T D H _ { k v } h$ multiply-accumulates across $T$ positions and $L _ { E }$ layers. To initialize decoding after k-loop prefill over a length-P prompt, MoL-Hybrid decoding additionally projects prompt memory KV from $z _ { < P } ^ { k } ,$ requiring $2 L _ { E } P D H _ { k v } h$ multiply-accumulates. Each single-token MoL or MoL-Hybrid step reuses cached prefix memory KV without reprojection. It projects only the new normalized loop output into memory KV and computes current-loop local KV, requiring $2 L _ { E } D H _ { k v } h$ multiply-accumulates each. In U-MoLT, decoder KV projections require $2 L _ { D } P D H _ { k v } h$ multiplyaccumulates during prefill and $2 L _ { D } D H _ { k v } h$ per decoding step. When $L _ { E } + L _ { D } = L$ , local and decoder KV projections match the $L$ standard KV projections per decoding step, leaving only $L _ { E }$ extra memory KV projections. In equal-split 2-loop prefill, the two encoder loops already run $2 L _ { E } = L$ layers of current-loop sequence and local KV projections. MoL-Hybrid-2 therefore adds loop-2 memory, handoff memory, and prompt decoder KV projections.

Across all $L _ { E }$ MoLA layers, one length-T loop costs $O ( L _ { E } T ^ { 2 } H _ { q } h )$ for sequence attention and

$$
O \Bigg ( T H _ { q } h \sum _ { \ell = 0 } ^ { L _ { E } - 1 } K _ { \ell } \Bigg )\tag{12}
$$

for depth attention. For a single decoding step with T cached positions, these costs become $O ( L _ { E } T H _ { q } h )$ for sequence attention and $O ( H _ { q } h \textstyle \sum _ { \ell = 0 } ^ { L _ { E } - 1 } K _ { \ell } )$ for depth attention.

With full-history depth KV, $K _ { \ell } = \ell   +   1$ and $\textstyle \sum _ { \ell = 0 } ^ { L _ { E } - 1 } K _ { \ell } = L _ { E } ( L _ { E } + 1 ) / 2$ , giving $O ( L _ { E } ^ { 2 } T H _ { q } h )$ per length-T loop and $O ( L _ { E } ^ { 2 } H _ { q } h )$ per decoding step. Because sequence length typically far exceeds encoder depth, full-history depth attention accounts for only an $O ( L _ { E } / T )$ fraction of sequence attention in both full-sequence loops and single-token decoding. This explains why expanding depth access from own KV to full history adds negligible attention FLOPs in Table 2. Keeping MoLA within the $L _ { E } \mathrm { - l a y e r }$ encoder in U-MoLT reduces this $O ( L _ { E } ^ { 2 } )$ term further. When minimal depth overhead is desired, restricting depth reads to own KV with $K _ { \ell } = 1$ lowers depth attention work to $O ( L _ { E } T H _ { q } h )$ per length-T loop and $O ( L _ { E } H _ { q } h )$ per decoding step.

In U-MoLT, Proposition 2 also removes quadratic prefill attention in the decoder. Running the decoder only at position $P - 1$ lowers prefill decoder attention from $O ( L _ { D } P ^ { 2 } H _ { q } h )$ to $O ( L _ { D } P H _ { q } h )$ . Each decoding step adds $O ( L _ { D } T H _ { q } h )$ of decoder attention. Under MoL and MoL-Hybrid decoding, encoder sequence attention and decoder attention over cached positions therefore total $O ( L T H _ { q } h )$ when $L _ { E } + L _ { D } = L$ . With an equal split $L _ { E } = L _ { D } = L / 2$ , 2-loop prefill in U-MoLT matches a non-looped L-layer Transformer in quadratic prefill attention, whereas MoL-Hybrid-1 cuts it in half.

Together, these bounds show how U-MoLT and loop KV close the inference efficiency gap in two steps. First, even under fixed 2-loop execution, Proposition 2 lets equal-split U-MoLT match non-looped full-prompt block depth and quadratic prefill attention. It also keeps decoding traversals and persistent KV storage at 1.5× instead of $2 \times .$ , while reaching $3 L / 2$ blocks of prefix path depth. Second, MoL and MoL-Hybrid decoding avoid repeating the shared stack at each step and avoid separate per-loop prefix KV caches. Both architectures therefore run L decoding blocks per step with one persistent prefix KV history for the shared stack. Under MoL-Hybrid-2, equal-split U-MoLT matches a non-looped L-layer Transformer across all four dominant costs while keeping parallel prefill. Its remaining decoding overhead is small depth attention and $L _ { E }$ extra memory KV projections, while 2-loop prefill adds the decoder readout at $P - 1$ , prompt decoder KV projections, and extra memory KV projections.

Sparse feedback placement keeps the same persistent KV storage by retaining one current-loop sequence KV cache per non-feedback layer. Despite the remaining projection, depth-attention, and prompt handoff costs

34

<!-- page 35 of 35 -->

above, MoL-Hybrid decoding lowers total latency relative to fixed 2-loop decoding in the S-size evaluations of Section 4.4. It cuts total time by 28.0–46.7% for 128-token prompts with 895 steps in Table 6, and by 32.1–50.0% for 4,096-token prompts with 64 steps in Table 7. On 4,096-token prompts, U-MoLT with MoL-Hybrid-2 runs in 0.9966 s versus 1.0006 s for non-looped OLMo3.

35