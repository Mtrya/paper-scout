<!-- page 1 of 31 -->

arXiv:2612.03907v1 [cs.CL] 2 Dec 2026

of training tokens of est. FLOPs

UNIV

E

# Recurloop Transformer: Superposition Across Depth and Tokens

Wenjun Feng<sup>1,3</sup> Yifei Shen<sup>1,2</sup> Hao Liu<sup>2,4</sup> Jinbo Sun<sup>2,5</sup> Haoxiang Guan<sup>1,3</sup> Guang Liang<sup>1,6</sup> Xiaoqian Cheng<sup>1,3</sup> Zhouchen Lin<sup>4\*</sup> Bin Shao<sup>1,2</sup> Jiyan He<sup>1,2\*</sup>

1 Zhongguancun Academy 2 Zhongguancun Institute of Artificial Intelligence 3 University of Science and Technology of China <sup>4</sup>Peking University 5 University of Chinese Academy of Sciences 6 Nanjing University

## Abstract

Scaling large language models has relied on growing parameters, data, and compute together, leaving open how far efficiency can be pushed at fixed parameter count, in both finite-data and fresh-data regimes. A natural route is superposition, reusing shared weights for multiple computation steps along the two orthogonal dimensions of autoregressive modeling. **Vertical** depth loops iterate shared layers within each token, while **horizontal** cross-token loops pass each position’s final state to the next token. Unifying both promises compounding gains, yet naive single-stream composition creates a representational conflict between token identity and carried history, trailing a plain Looped baseline at matched compute. Guided by ablations and mechanistic analysis, we introduce the **Recurloop Transformer**, combining gated RMS-rescaled feedback, asymmetric two-stream multiplexing, and a periodic multi-pass schedule, where **preserving an unperturbed token pathway enables cleaner information fusion between current tokens and carried history**. Across 113M–1.3B parameters, Recurloop outperforms standard and looped baselines at every scale under matched tokens and FLOPs, delivering up to 2.39× FLOP efficiency (2.0× without data repetition), higher effective dense capacity, and 1.64×–1.85× H100 wall-clock training speedups. At 1.3B, Recurloop also achieves substantially stronger entity tracking and scratchpad-free code execution while surpassing Qwen3.5-2B-Base on the ten-task mean and all four math and coding benchmarks. **Full-prefix decoding** with **Parallel KV** caching aligns inference with training, adding +7.6 points at 1.3B while retaining 87%–93% of single-pass decode speed. We release all models, data, and code.

**Model:** [https://huggingface.co/collections/zgcagi/recurloop](https://huggingface.co/collections/zgcagi/recurloop)**Data:** [https://huggingface.co/datasets/zgcagi/ZGCM-Recurloop-Data](https://huggingface.co/datasets/zgcagi/ZGCM-Recurloop-Data)**Code:** [https://github.com/zgcagi/Recurloop](https://github.com/zgcagi/Recurloop)

![Image block](doc:fdd379d/tier:basic/page:1/block:11)

(a) Ten-task mean (%)

![Chart block](doc:fdd379d/tier:basic/page:1/block:13)

(b) Score vs. training compute

![Chart block](doc:fdd379d/tier:basic/page:1/block:15)

(c) Compute at equal loss 0.418×FLOPs at matched CE

![Chart block](doc:fdd379d/tier:basic/page:1/block:17)

Figure 1 Downstream performance and training efficiency of Recurloop. (a) Ten-task mean for selected base models under the evaluation protocol of Table 2. (b) Empirical Pareto frontier for models with estimated training FLOPs. Qwen3’s estimates use the reported corpus size, and Qwen3.5-2B-Base has no published training budget. (c) Smoothed 400M validation trajectories on a fixed 84B-token dataset: Recurloop matches the looped baseline’s terminal cross-entropy using 0.418× its training FLOPs (Figure 8).

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>\*</sup>Corresponding authors: Zhouchen Lin ([zlin@pku.edu.cn](mailto:zlin@pku.edu.cn)), Jiyan He ([hejiyan@zgci.ac.cn](mailto:hejiyan@zgci.ac.cn)).</span></small>

1

<!-- page 2 of 31 -->

![Image block](doc:fdd379d/tier:basic/page:2/block:1)

Figure 2 Recurloop Transformer unifies vertical depth loops and horizontal cross-token loops. (a) A Looped Transformer repeats a shared Core at each position. (b) Recurloop also carries the final state $h _ { t }$ to the next position while outputting the next-token prediction $\hat { x } _ { t + 1 }$ . (c) Stream 1 preserves the unperturbed token embedding $e _ { t }$ and Stream 2 adds gated state feedback from $h _ { t - 1 }$ dynamically mixed by Dynamic Hyper-Connections (Dynamic HC) [37] across every shared Core iteration.

## 1 Introduction

Progress in large language models has largely been driven by scaling parameters, training data, and compute together [17, 19]. Beyond scaling model size alone, an equally fundamental question is how far performance can be pushed at a fixed parameter count. Pushing this limit matters in two complementary regimes. When high-quality data is finite and multi-epoch repetition faces diminishing returns [26], the goal is to extract maximum capability from a fixed dataset. When fresh data is abundant, the goal is to maximize performance per training FLOP.

Improving performance at a fixed parameter count requires investing more computation in the same weights rather than applying each layer once per token. A natural route is superposition, reusing shared weights and hidden states to layer multiple steps of computation without adding parameters. Because autoregressive sequence modeling unfolds along two orthogonal dimensions, depth and tokens, prior work explores this reuse along two corresponding loop axes. Along the **vertical** (depth) axis, Looped Transformers iterate shared layers within each token [9, 10, 28], superposing multi-step refinement into fixed weights yet discarding the refined state once the next token is predicted. Along the **horizontal** (token) axis, cross-token feedback models pass each position’s continuous final state to the next token [6, 32, 36], superposing continuous prefix computation onto the next position through a fixed-depth stack. The two axes are naturally complementary: vertical loops build richer token representations, while horizontal loops let that computation compound across the sequence. This raises a central architectural question:

## How can we unify vertical and horizontal loops to maximize parameter efficiency?

Answering this question is non-trivial. Simply grafting existing cross-token feedback [6, 32] onto a Looped Transformer degrades performance below a plain Looped baseline at matched compute (Section 3.2). The reason is structural: unifying both loops depends critically on how carried states enter and propagate alongside raw token representations. Our analysis shows that the key is to preserve an unperturbed token pathway, so that carried history can be fused with current tokens without eroding token identity. Guided by controlled design ablations and mechanistic analysis (Sections 3.3–3.4), we introduce the **Recurloop Transformer** (Section 4, Figure 2). Recurloop pairs gated state feedback with asymmetric two-stream multiplexing and a periodic multi-pass schedule, turning two-axis loop unification into compounding gains within one shared backbone.

Applying unified multi-pass recurrence to autoregressive decoding raises a second practical challenge. Prior cross-token feedback models [6, 32] decode with one cached pass per generated token, rolling feedback forward unboundedly rather than matching the finite K-pass training horizon. Re-running K passes over the entire prefix at every step restores train–test alignment, but is prohibitively slow. We resolve this trade-off with **full-prefix decoding** and **Parallel KV**

2

<!-- page 3 of 31 -->

caching (Section 4.2). Maintaining one KV cache per pass makes all K passes for each new token independent, letting them run concurrently as a batch of size K. This recovers train–test alignment and its accuracy gains at near single-pass decoding speed.

We evaluate Recurloop across four model scales (113M to 1.3B unique parameters), covering both data-constrained (fixed-dataset) and fresh-data (single-epoch) pretraining (Figure 1, Section 5). Our main contributions are:

• **A novel two-axis looped architecture.** We show that naive single-stream unification degrades a looped backbone, systematically explore the design space and underlying mechanism, and formulate Recurloop with gated feedback, asymmetric two-stream multiplexing, and periodic multi-pass training (Sections 3–4).

• **Strong parameter and compute efficiency.** Across 113M–1.3B, Recurloop outperforms standard and looped baselines at every scale under matched tokens and FLOPs. It delivers up to 2.39× FLOP efficiency under finite data and 2.0× without data repetition, while lifting effective dense capacity from ≈ 1.6× (Looped) to ≈ 1.8× unique parameters. At 1.3B, Recurloop surpasses Qwen3.5-2B-Base on the ten-task mean and all four math and coding benchmarks, and achieves substantially stronger entity state tracking (≈5× on updated boxes) and scratchpad-free code execution than FLOP-matched baselines (Figure 1, Section 5).

• **Efficient systems and open release.** Our fused BF16 training engine translates FLOP savings into 1.64×–1.85× iso-loss wall-clock speedups on H100. At inference, **full-prefix decoding** with **Parallel KV** caching boosts 1.3B four-task generation accuracy by +7.6 points, running 18.9×–23.3× faster than naive recomputation (up to 33.2× with three passes) while retaining 87%–93% of single-pass batch-1 decode speed. We release all four pretrained models, pretraining data, and code.

## 2 Related Work

**Vertical depth recurrence.** Parameter sharing across layers increases effective depth without growing model size, from early recurrent Transformers such as Universal Transformers [9] and ALBERT [22] to implicit fixed-point models including Deep Equilibrium and Path Independent Equilibrium Models [2, 5]. Recent autoregressive language models instead adopt finite-step end-to-end depth recurrence at billion-parameter scale. Relaxed Recursive Transformers [3] pair shared layers with lightweight layer-wise LoRA adapters, while Mixture-of-Recursions [4] learns token-level routing to allocate adaptive recursion depth per token. Huginn [10] introduces a Prelude–Core–Coda recurrent-depth architecture (input Prelude, iterated shared Core, output Coda) that scales test-time latent compute by iterating a shared Core block, and Ouro [38] scales looped pretraining to 7.7T tokens with an entropy-regularized adaptive exit objective for latent reasoning. More recently, Parcae [28] stabilizes deep looped pretraining through stochastic-depth sampling, truncated backpropagation, and learned channel-wise decay, while ARLoop [35] replaces standard residual accumulation across iterations with sliding-window attention residuals over depth. Yet all of these models confine refinement within each token and discard the continuous final state once the next token is predicted.

**Horizontal cross-token state propagation.** Standard Transformers communicate across positions only through dis crete tokens and KV caches; alternative models carry continuous states via state-space transitions [11], fast weights [29], or segment recurrence [8, 18]. Most closely related are methods passing each token’s continuous final state directly to the next position: Huginn [10] warm-starts its Core from the previous token; Full-bandwidth [32] (multiplicative gating) and Recycler [6] (additive adapter) inject prior states into a fixed-depth single-stream stack via parallel right-shifted passes, decoding with one cached pass per token; concurrently, Recurrent Looped Transformers (RLT) [36] pair a causal encoder with a fixed-depth, single-stream recurrent decoder trained sequentially via BPTT on small-scale algorithmic state tracking. None unify vertical depth loops with sequence-parallel horizontal feedback, and Section 3.2 shows directly grafting single-stream feedback onto a Looped Transformer degrades performance.

**Multi-stream residual architectures.** Standard Transformers inherit ResNet’s single-stream shortcut [15], forcing distinct signals to compete inside one d-dimensional pathway. Recent work enriches residual topology through depth weighted aggregation in DenseFormer [27], learned residual operators in LAuReL [24], dynamic multi-stream mixing in Hyper-Connections [37], and manifold-constrained mixing in mHC [33]. Building on these three lines of work, we study how to unify vertical depth loops and horizontal cross-token loops via asymmetric multi-stream routing, and how to align finite multi-pass training with fast test-time decoding.

3

<!-- page 4 of 31 -->

## 3 Motivation Examples and Design Space Exploration

## 3.1 Problem Formulation: Unifying Vertical and Horizontal Loops

A standard Looped Transformer (Figure 2a) runs a **vertical** loop that refines each token $x _ { t }$ through T iterations of a shared block, but discards its continuous final state $h _ { t }$ once $x _ { t + 1 }$ is predicted. Conversely, cross-token feedback models run a **horizontal** loop across positions without iterating through depth. To unify both axes (Figure 2b), each position t fuses its token embedding with the preceding position’s continuous final state $h _ { t - 1 }$ into a persistent condition X. A shared causal block $f _ { \theta }$ then refines working representations $H ^ { ( r ) }$ over T iterations and reads out $h _ { t }$ both to predict $x _ { t + 1 }$ and to condition position t+1:

$$
\begin{aligned} { } & { { } b _ { t } = \operatorname { F u s e } _ { \theta } ( x _ { t } , h _ { t - 1 } ) , } \\ { } & { { } X = \operatorname { P r e l u d e } _ { \theta } ( b _ { 1 : S } ) , } \\ { H ^ { ( r + 1 ) } = } & { { } f _ { \theta } ( H ^ { ( r ) } , X ) , \qquad 0 \leq r < T , } \\ { h _ { t } } & { { } = \operatorname { R e a d o u t } _ { \theta } ( H ^ { ( T ) } ) _ { t } . } \\ \end{aligned}\tag{1}
$$

Iterating $f _ { \theta }$ under fixed X deepens per-token computation without adding parameters. Conditioning $b _ { t }$ on $h _ { t - 1 }$ carries refined prefix states across tokens at every depth step. Here S is the sequence length and Prelude<sub>θ</sub> is a causal input stack (Section 4), so $X _ { t }$ depends only on $b _ { 1 : t } ;$ Equation (1) thus defines the ideal token-recurrent update. In practice, to preserve sequence parallelism during pretraining and align training and inference horizons, we execute a finite K-pass right-shifted approximation (primarily $K = 2 ,$ i.e., one-hop state feedback; Section 4.1).

## 3.2 Naive Single-Stream Unification Underperforms

Before designing a new architecture, we test a straightforward baseline: attaching existing single-stream cross-token feedback mechanisms directly onto a 113M Looped Transformer backbone. Under matched training FLOPs (Appendix C.1), we compare a plain single-stream Looped Transformer (K = 1) against two direct single-stream adaptations on the same looped backbone (formulas in Appendix D): **Loop + Recycler** (additive adapter) [6] and **Loop + Full-bandwidth** (multiplicative gating) [32]. Following the same constant-LR training and feedback protocol used in our design ablations (0.008 LR, 200-step warmup; Appendix D), we track validation cross-entropy (Val CE) and OLMES QA bits per byte (QA BPB [13], reference-answer negative log-likelihood per byte across 83 QA tasks, a smooth downstream proxy; Appendix E) across the full compute trajectory.

![Image block](doc:fdd379d/tier:basic/page:4/block:8)

![Chart block](doc:fdd379d/tier:basic/page:4/block:9)

![Chart block](doc:fdd379d/tier:basic/page:4/block:10)

Figure 3 Naive single-stream unification degrades performance at 113M (iso-FLOPs, constant LR). (a) Both prior cross-token feedback mechanisms collapse token identity $e _ { t }$ and carried state $h _ { t - 1 }$ into a single d-dimensional input stream. Up $\bar { \mathrm { t o } }   \approx   3 8 . 6 \times 1 0 ^ { 1 8 }$ FL $\mathrm { { \cal O } P s } ,$ both Loop + Recycler and Loop + Full-bandwidth trail the plain Looped Transformer on (b) Val CE throughout training and on (c) OLMES QA BPB at the matched-FLOP endpoint.

Across the matched-FLOP trajectory up to ${ \approx } 3 8 . 6 \times 1 0 ^ { 1 8 } \: \mathrm { F L O P s }$ (Figure 3), both single-stream fusions trail the plain Looped Transformer at every Val CE checkpoint and finish behind on both Val CE (2.102 and 2.118 vs. 2.098) and OLMES QA BPB (1.338 and 1.370 vs. 1.321). Simply grafting single-stream cross-token feedback onto a looped backbone therefore degrades performance rather than compounding gains.

4

<!-- page 5 of 31 -->

**From single-stream degradation to a multi-stream hypothesis.** Both baselines share one structural constraint: whether via additive fusion (Recycler) or multiplicative gating (Full-bandwidth), they collapse the token embedding $e _ { t }$ and the preceding state $h _ { t - 1 }$ into a single d-dimensional residual stream before entering the looped backbone. This observation suggests a clear design hypothesis. Instead of forcing raw token identity and carried state into one d-dimensional pathway, widening the residual backbone into multiple streams, keeping an unperturbed $e _ { t }$ pathway alongside a feedback stream with learned dynamic mixing, may reverse this performance drop.

## 3.3 Design Space Exploration

To test this multi-stream hypothesis cleanly, we adopt Dynamic Hyper-Connections (HC) [37], a lightweight multi-stream residual mechanism that mixes streams dynamically around every sublayer. Rather than assuming Dynamic HC alone explains any gain, we directly compare asymmetric stream separation against symmetric injection on the identical Dynamic HC backbone. More broadly, we decompose Equation (1) into four controlled design axes: feedback transformation, stream separation, feedback strength, and pass scheduling. We ablate each axis with single-seed 113M runs (200-step warmup, constant LR 0.008; Figure 4). Because generation scores are noisy at 113M, we evaluate all variants at $K = 2 , T = 8$ on Val CE (2,048 sequences) and OLMES QA BPB (85,722 examples; Appendix E).

![Image block](doc:fdd379d/tier:basic/page:5/block:4)

Figure 4 113M four-axis design-space ablations. Top: variant schematics; middle: Val CE; bottom: OLMES QA BPB (blue denotes the shared reference run throughout). Panels (a)–(d) identify the winning choices: gated rescaling, Asymmetric stream multiplexing, $\alpha = 0 . 3$ , and a 7:1 Periodic pass schedule. Panels (a)–(c) match training tokens; (d) matches cumulative training FLOPs.

**1. Feedback transformation.** With $e _ { t } = E _ { \theta } ( x _ { t } )$ and transformed feedback $a _ { t } ,$ we compare an **embedding-gated, RMS-rescaled projection** (Section 4.1) [32] against an unnormalized **linear projection** [6]. Gated rescaling wins clearly on both Val CE (2.080) and QA BPB (1.328; Figure 4a). Conditioning the gate on $e _ { t }$ lets each token selectively filter relevant information from $h _ { t - 1 } ,$ , while RMS rescaling matches the feedback scale to $e _ { t }$ so the carried signal neither vanishes nor overwhelms the token embedding.

**2. Stream separation and asymmetric multiplexing.** Fixing the two-stream Dynamic HC backbone and gated transform, we compare three input layouts for feedback passes (pass 1 uses $[ e _ { t } , e _ { t } ] !$ ; Figure 4b): Augmented $[ e _ { t } , \: e _ { t } { + } \alpha a _ { t } ]$ Concatenated $[ e _ { t } ,   \alpha a _ { t } ]$ , and symmetric Equal split $\textstyle [ e _ { t } + \frac { \alpha } { 2 } a _ { t } ,   e _ { t } + \frac { \alpha } { 2 } a _ { t } ]$ . Both asymmetric designs clearly beat Equal split on both metrics, and Augmented achieves the best overall performance (Appendix Table D.1). Keeping Stream 1

5

<!-- page 6 of 31 -->

unperturbed preserves a clean anchor for current token identity so dynamic routing can separate token and history signals cleanly, while Augmented acts as a smoother perturbation around the Pass-1 $[ e _ { t } , e _ { t } ]$ input than Concatenated (analyzed mechanistically in Section 3.4).

**3. Feedback strength.** Sweeping $\alpha \in \{ 0 , 0 . 0 5 , 0 . 1 , 0 . 3 , 0 . 6 \}$ and a learned scalar gain in $\left[e_{t}, e_{t}+\alpha a_{t}\right] \left( Figure 4c \right)$ every nonzero choice beats the no-feedback control $( \alpha = 0 )$ . Smaller gains $( \alpha \in \{ 0 . 0 5 , 0 . 1 \} )$ reach slightly lower Val CE, but $\alpha = 0 . 3$ wins on QA BPB by a clear margin and is our chosen setting. This reflects a clear trade-off: too small a gain under-utilizes carried context on downstream reasoning, whereas too large a gain (or an unconstrained learned gain that drifts upward) distorts the token residual in Stream $2 ; \alpha = 0 . 3$ strikes the best balance between history utilization and representation stability.

**4. Training-pass schedule.** At matched training FLOPs, we compare three schedules for $K \in \{ 1 , 2 , 3 \}$ (Figure 4d, Appendix Table D.2): **Periodic (A)** (repeating seven $K = 2$ updates and one $K = 3 \; \mathrm { u p d a t e ) }$ , **Shuffled (B)** (randomly interleaving a fixed multiset of $K \in \{ 1 , 2 , 3 \}$ steps), and **Staged (C)** (running the same multiset sequentially from $K   =   1 \; \mathrm { t o } \; K   =   3 )$ . Shuffling beats staging, and Periodic (A) wins on both metrics. Unlike Staged (which delays feedback learning and introduces abrupt horizon shifts) and Shuffled (which spends a quarter of updates at $K = 1$ with the feedback path idle), Periodic (A) keeps feedback active on every step, providing steady supervision for both twoand three-pass propagation.

## 3.4 Mechanistic Analysis: Why Asymmetric Multi-Stream Routing Works

To understand why naive single-stream fusions degrade performance (Section 3.2) while asymmetric two-stream routing succeeds (Section 3.3), we analyze the 113M 10B constant-LR endpoints from four perspectives under the identical training and feedback protocol (Figure 5): projected history diversity (a), linear recoverability of current tokens and carried history (b), learned Layer-1 routing weights (c), and cross-pass backward gradient magnitude (d).

**Why naive single-stream fusions fail.** Next-token prediction must preserve current token identity $e _ { t }$ . Held-out linear probes [1] of the Pass-2 Prelude output $P ^ { [ 2 ] }$ (the Core input) show why forcing $e _ { t }$ and $h _ { t - 1 }$ into one pathway fails (Figure 5a–b; protocol in Appendix D.1):

• **Loop + Full-bandwidth (multiplicative carrier collapse).** Gating $g _ { t } ( e _ { t } )$ by $U h _ { t - 1 }$ collapses it onto a nearconstant carrier (**13.4%** dynamic variance, Figure 5a), cutting token $R ^ { 2 }$ to **48.5%** (−34.3 pp vs. **Augmented**).

• **Loop + Recycler (single-stream token-identity erosion).** Adding unconstrained feedback directly onto $e _ { t }$ keeps history diverse (**83.5%** dynamic variance), yet corrupts the shared representation: current-token $R ^ { 2 } ( e _ { t } \mid P ^ { [ \bar { 2 } ] } )$ drops **24.0 pp** below **Augmented** to **58.8%** (and history $R ^ { 2 }$ trails by 5.7 pp), leaving it behind plain Looped.

**Why asymmetric two-stream Dynamic HC succeeds: cleaner information fusion.** Widening the residual stream alone does not resolve this conflict; the input streams must span both signals independently (Figure 5c):

• **Equal split (entry collapse).** Feeding identical mixtures $\left[ m _ { t } , m _ { t } \right] \left( m _ { t } = e _ { t } + 0 . 1 5 a _ { t } \right)$ into both streams collapses the first Dynamic HC router’s rows identically, locking the feedback-to-token ratio at 0.15 across all three of its outputs (Attn, Out 1, Out 2). Because both signals are compressed into one d-dimensional vector before entering Layer 1, later layers, even after diverging through sublayer outputs, cannot fully disentangle $e _ { t }$ and $a _ { t }$ leaving Prelude history recoverability 7.1 pp lower than **Augmented** (Figure 5b).

• **Augmented (differential amplification).** Keeping Stream 1 as unperturbed $e _ { t }$ makes the two streams linearly independent (jointly spanning $\{ e _ { t } , a _ { t } \} )$ . The first Dynamic HC sublayer then spontaneously learns **opposite-sign** weights that act like a differential amplifier: subtracting Stream 1 from Stream 2 keeps Stream 1 token-dominated while boosting the feedback-to-token ratio by 2.2× into Attention and Stream 2.

• **Concatenated (subspace check vs. continuity).** Pre-separating the inputs as $[ e _ { t } , 0 . 3 a _ { t } ]$ lets **Concatenated** reach the same functional split using positive weights alone. We select **Augmented** because it forms a smooth residual perturbation around the $[ e _ { t } , e _ { t } ]$ input used on Pass 1 and at document boundaries (inter-stream cosine 0.958 vs. an abrupt jump to $0 . 0 2 7$ in **Concatenated**), edging out **Concatenated** on both Val CE and QA BPB.

6

<!-- page 7 of 31 -->

Out k = α<sub>1</sub>, Out k<sup>s</sup>1 + α2, Out k<sup>s</sup>2 + β<sub>k</sub> Attn(u<sub>Attn</sub>) (k ∈ {1, 2})

![Chart block](doc:fdd379d/tier:basic/page:7/block:2)

![Chart block](doc:fdd379d/tier:basic/page:7/block:3)

![Chart block](doc:fdd379d/tier:basic/page:7/block:4)

![Chart block](doc:fdd379d/tier:basic/page:7/block:5)

Figure 5 Mechanistic diagnostics at 113M (10B constant-LR endpoints). (a) Dynamic variance ratio $\textstyle \operatorname { V a r } ( v _ { t } ) / \mathbb { E } [ \| v _ { t } \| ^ { 2 } ]$ of projected history $v _ { t } = U h _ { t - 1 }$ (non-constant variance fraction over 4.19M tokens). (b) Held-out linear probe $R ^ { 2 }$ [1] of current token $e _ { t }$ and carried history $h _ { t - 1 }$ from Pass-2 Prelude output $P ^ { [ 2 ] }$ (2.09M fit / 2.09M test tokens). (c) Learned Layer-1 Prelude routing weights $\alpha ( x )$ on Pass 2 (Hyper-Connections notation [37], distinct from the feedback gain α in Equation (2)). (d) Cross-pass hidden-state gradient RMS relative to Pass 3 from the final-pass loss at $K = 3   ( 3 2$ paired batches, 95% bootstrap intervals).

Overall, asymmetric separation enables cleaner **information fusion**: an unperturbed Stream 1 yields the highest history $R ^ { 2 }$ (**56.4%**) and strong token $R ^ { 2 }$ (**82.8%**, highest of the four in Figure 5b; unplotted **Concatenated** reaches 89.4% token / 45.3% history $R ^ { 2 }$ , Appendix D.1, showing balanced fusion matters most). Finally, cross-pass backward gradient magnitude alone does not explain these performance differences (Figure 5d): although **Augmented** retains stronger two-hop gradients than **Equal split** (3.69% vs. 1.88%), **Loop + Full-bandwidth** shows the largest raw two-hop gradient norm (4.80%) yet yields the worst Val CE, reflecting sensitivity along its collapsed carrier rather than useful history routing. Forward information fusion, rather than raw backward gradient magnitude, therefore governs cross-axis loop unification.

## 4 Recurloop Transformer

Combining the winning choices from our four-axis exploration (gated RMS-rescaled feedback, Augmented asymmetric stream multiplexing $[ e _ { t } , e _ { t } + 0 . 3 a _ { t } ]$ , and the 7:1 Periodic pass schedule) defines the **Recurloop Transformer**. Under the same constant-LR iso-FLOPs protocol as Section 3.2, this final design lowers Val CE below the plain Looped Transformer (2.080 vs. 2.098) while using only half its training tokens, whereas both single-stream fusions fall behind it. We use this recipe across all four scales in Section 5.

## 4.1 Final Architecture and Multi-Pass Training

**Forward pass.** Recurloop constructs its asymmetric two-stream input $b _ { t }$ via

$$
\begin{aligned} { } & { { } \quad g _ { t } = \sigma ( G _ { \theta } \operatorname { R M S N o r m } ( e _ { t } ) ) \thinspace , } \\ { } & { { } \quad a _ { t } = s ( e _ { t } ) \operatorname { R M S N o r m } ( ( U _ { \theta } h _ { t - 1 } ) \odot g _ { t } ) \thinspace , } \\ { } & { { } \quad b _ { t } = \big [ e _ { t } , \; e _ { t } + \alpha a _ { t } \big ] , } \\ \end{aligned}\tag{2}
$$

7

<!-- page 8 of 31 -->

where brackets stack along the stream dimension, $s ( e _ { t } )$ rescales to the detached RMS norm of $e _ { t } , \alpha = 0 . 3$ , and feedback is zeroed at sequence and document boundaries. Recurloop adopts the three-stage Prelude–Core–Coda structure (input Prelude, iterated Core, and output Coda) and learned channel-wise decay $D _ { \theta }$ of Parcae [28], with Dynamic HC [37] mixing the two streams around every attention and feedforward sublayer:

$$
\begin{aligned} { X } & { { } = \operatorname { P r e l u d e } _ { \theta } ( B ) , } \\ { H ^ { ( r + 1 ) } = \operatorname { C o r e } _ { \theta } } & { { } \Big ( D _ { \theta } \odot H ^ { ( r ) } + J _ { \theta } ( X ) \Big ) , } \\ { \mathbf { h } } & { { } = \operatorname { R e a d o u t } _ { \theta } ( H ^ { ( T ) } ) . } \\ \end{aligned}\tag{3}
$$

Here $J _ { \theta }$ is a linear input-injection projection cached across Core iterations, and $H ^ { ( 0 ) }$ uses a sampled initialization copied into both streams. Readout<sub>θ</sub> applies the Coda, aggregates both streams, and normalizes to yield $h _ { t } ,$ giving next-token probabilities $p _ { \theta } ( x _ { t + 1 } \mid x _ { 1 : t } ) = \operatorname { s o f t m a x } ( W _ { \operatorname { o u t } } h _ { t } )$ (details in Appendix A).

**Parallel multi-pass training and loss.** Writing $F _ { \theta , T } ( E , Z )$ for Equation (3) with embeddings $E$ and aligned feedback Z, we train with K right-shifted feedback passes processed in parallel across sequence positions [32] (Figure 6a):

$$
\begin{aligned} { } & { { } \mathbf { h } ^ { [ 1 ] } = F _ { \theta , T } ( E , 0 ) , } \\ { \mathbf { h } ^ { [ k ] } = F _ { \theta , T } \Big ( E , \operatorname { S h i f t R i g h t } } & { { } ( \mathbf { h } ^ { [ k - 1 ] } + \epsilon ^ { [ k - 1 ] } ) \Big ) } & { } & { { } k = 2 , \ldots , K , } \\ \end{aligned}\tag{4}
$$

where ShiftRight shifts states right by one position with boundary zeros, and uniform jitter $\epsilon ^ { [ k - 1 ] } \sim \mathcal { U } ( - 0 . 0 2 , 0 . 0 2 )$ regularizes training feedback (omitted at evaluation). Let $\mathcal { L } _ { k }$ be the mean next-token cross-entropy of $\mathbf { h } ^ { [ k ] }$ . We omit the prediction loss on pass 1 and supervise passes $k \geq 2$

$$
\mathcal { L } = \frac { 1 } { K - 1 } \sum _ { k = 2 } ^ { K } \mathcal { L } _ { k } ,\tag{5}
$$

where $1 / ( K - 1 )$ keeps the loss scale invariant to K. Pass 1 is shaped purely by gradients flowing backward through the feedback path from passes $k \geq 2 .$ . In the Section 3.3 schedule ablation, the auxiliary $K = 1$ steps in Schedules B and C fall back to standard single-pass supervision $\mathcal { L } = \mathcal { L } _ { 1 }$ , whereas our default 7:1 schedule uses only $K \in \{ 2 , 3 \}$ . We sample $T$ per sequence and truncate backpropagation to at most the final $b = 4$ Core iterations per pass while retaining gradients through $J _ { \theta } ( X )$ and feedback (algorithms in Appendix A.2).

## 4.2 Inference and Dual Decoding Modes

At inference, the same Recurloop weights support two KV-cached decoding modes (Figure 6b–c):

**Single-pass KV-cached decoding** $( 1   \times   \mathbf { K } \mathbf { V }$ **cache, highest throughput).** Following the standard autoregressive inference mode of prior latent-feedback models [6, 32], prefill runs $K _ { \mathrm { p } }$ right-shifted passes over the prompt, caching the final pass’s iteration-specific KV caches (Prelude, T Core iterations, and Coda; Appendix A.1) and last state $h _ { \mathrm { p r e v } } .$ Each generated token then runs one cached pass conditioned on $h _ { \mathrm { p r e v } } \; ( 1   \times   \mathbf { K } \mathbf { V }$ storage and decode compute; denoted **Standard (1-pass)** for $K _ { \mathrm { p } } = 1$ and **Cached** $( K _ { \mathrm { p } } )$ for $K _ { \mathrm { p } } > 1 )$ , maximizing throughput but rolling feedback forward unboundedly across generated tokens rather than matching the finite K-pass training horizon.

8

**Full-prefix decoding with Parallel KV caching** $( K \times \mathbf { K } \mathbf { V }$ **cache, train-aligned, highest accuracy).** To eliminate this train–inference feedback-horizon mismatch, we propose **full-prefix decoding** (denoted **Full prefix (**K)), which applies all K right-shifted passes to every generated token so inference exactly mirrors the finite-K training recurrence. Naively implementing full-prefix decoding requires recomputing the entire prefix across passes (Figure 6c, left). We make it practical via **Parallel KV** caching: at position t, pass 1 takes zero feedback while each pass $k > 1$ depends diagonally only on $h _ { t - 1 } ^ { [ k - 1 ] }$ from the preceding position, making all K passes for the new token mutually independent. Maintaining one KV cache per pass (Figure 6c, right) executes all K passes concurrently as a single batch of size K without prefix recomputation, predicting $x _ { t + 1 }$ from $h _ { t } ^ { [ K ] }$ . Although KV storage and per-token decode FLOPs scale by K, batching amortizes weight reads during memory-bandwidth-bound decoding to sustain high throughput.

<!-- page 9 of 31 -->

![Image block](doc:fdd379d/tier:basic/page:9/block:1)

![Image block](doc:fdd379d/tier:basic/page:9/block:2)

(c) Full-prefix decodingFull-prefix decoding (c) Full-prefix deco

![Image block](doc:fdd379d/tier:basic/page:9/block:4)

![Chart block](doc:fdd379d/tier:basic/page:9/block:5)

Figure 6 Training and decoding token loops (xt: input token; $\hat { x } _ { t + 1 } ;$ predicted next token; $h _ { t } ^ { [ k ] }$ : output state after pass k, each running T Core iterations). (a) Parallel training with right-shifted feedback (K = 3; losses on passes 2–3). (b) Single-pass cached decoding from the final prompt cache and state. (c) Full-prefix decoding (left) and its Parallel KV execution (right): dashed arrows carry per-pass caches and diagonal arrows carry feedback from the preceding position.

For generation in Section 5.2, Recurloop uses two-pass full-prefix decoding with Parallel $\mathrm { K V } ( K   =   2 , T   =   8 )$ Section 5.4 compares both modes.

## 5 Experiments and Analysis

## 5.1 Experimental Setup

We pretrain four Recurloop configurations (Mini 113M, Small 400M, Medium 766M, and Large 1.3B unique parameters) on 10B, 40B, 80B, and 130B tokens using the architecture and training recipe from Section 4. The 113M and 400M models train on Ai2’s Dolma 3 Dolmino Mix (100B-1025, a curated mid-training mix) [31], while the 766M and 1.3B models train on a curated mixture from the ZGCM-1 training corpus [14]. At each scale, standard Transformers, Looped Transformers, and Recurloop share the same tokenizer, context length, and fixed dataset (10B, 40B, 80B, and 130B unique tokens, matching one epoch for Recurloop). We compare all models at both Recurloop’s token count and its training-FLOP budget (counting Core iterations and feedback passes). The matched-FLOP protocol directly evaluates **data-constrained compute allocation** [26]: given a fixed parameter budget, fixed dataset, and fixed compute budget, lower-compute-per-token baselines must spend extra FLOPs repeating the dataset across multiple epochs, whereas Recurloop invests the same compute into deeper vertical and horizontal recurrence within a single epoch.

Evaluation covers Val CE, OLMES QA BPB [13], the chance-centered multiple-choice suites CORE22 (22 tasks,

9

<!-- page 10 of 31 -->

scaled so random guessing scores 0 and perfect accuracy 100) and Extended46 (46 tasks spanning knowledge, compre hension, and reasoning) [20], and greedy generation on GSM8K, MATH-500, HumanEval+, and MBPP+ [7, 16, 23] under common per-question output budgets (Appendix E.2). Full model, budget, and evaluation protocols appear in Appendices B–E.

## 5.2 Controlled Scaling Results

Table 1 Matched-token and matched-FLOP comparisons. Both sets of baselines share the Recurloop row at each scale. Darker and lighter blue mark the best and second-best distinct scores within each scale. Gray marks matched budgets. Generation scores are percentages (MATH denotes MATH-500). Recurloop uses two-pass Parallel KV decoding at T = 8 in BF16. See Appendices C.1, E.1, and E.2 for the protocols.

<table><tr><td rowspan="2"></td><td rowspan="2">Match</td><td rowspan="2">Model</td><td rowspan="2">Tokens FLOPs (B)</td><td rowspan="2"> $( 1 0 ^ { 1 8 } )$ </td><td colspan="2">Language modeling</td><td colspan="2">Aggregate scores</td><td colspan="4">Generation</td></tr><tr><td>Val CE↓ QA BPB↓</td><td></td><td>CORE22↑ Ext.46↑</td><td></td><td>GSM8K↑ MATH↑ HE+↑ MBPP+↑</td><td></td><td></td><td></td></tr><tr><td rowspan="5">13M Minı</td><td rowspan="5">Tokens</td><td>Transformer</td><td>10</td><td>8</td><td>2.01</td><td>1.32</td><td>12.70</td><td>9.30</td><td>4.25</td><td>2.20</td><td>4.88</td><td>3.70</td></tr><tr><td>Looped Transformer</td><td>10</td><td>19</td><td>1.93</td><td>1.25</td><td>14.31</td><td>10.11</td><td>9.25</td><td>4.00</td><td>6.10</td><td>5.03</td></tr><tr><td>Recurloop (ours)</td><td>10</td><td>39</td><td>1.89</td><td>1.23</td><td>15.74</td><td>10.77</td><td>16.00</td><td>5.00</td><td>8.54</td><td>9.79</td></tr><tr><td>Transformer</td><td>48</td><td>39</td><td>1.95</td><td>1.29</td><td>13.71</td><td>10.15</td><td>4.93</td><td>2.20</td><td>4.88</td><td>2.91</td></tr><tr><td>FLOPs Looped Transformer</td><td>20</td><td>39</td><td>1.91</td><td>1.23</td><td>14.85</td><td>10.24</td><td>13.04</td><td>3.20</td><td>7.93</td><td>10.32</td></tr><tr><td rowspan="5">Smal 400M FLOPs</td><td rowspan="5">Tokens</td><td>Transformer</td><td>40</td><td>130</td><td>1.68</td><td>1.10</td><td>20.30</td><td>13.83</td><td>24.34</td><td>10.0010.37</td><td></td><td>8.73</td></tr><tr><td>Looped Transformer</td><td>40</td><td>322</td><td>1.62</td><td>1.05</td><td>25.11</td><td>16.36</td><td>37.83</td><td>16.00</td><td>15.85</td><td>24.60</td></tr><tr><td>Recurloop (ours)</td><td>40</td><td>676</td><td>1.61</td><td>1.03</td><td>27.30</td><td>19.22</td><td>45.56</td><td>17.60</td><td>17.07</td><td>29.37</td></tr><tr><td>Transformer</td><td>208</td><td>676</td><td>1.63</td><td>1.06</td><td>21.92</td><td>14.69</td><td>30.63</td><td>11.40</td><td>16.46</td><td>17.46</td></tr><tr><td>Looped Transformer</td><td>84</td><td>676</td><td>1.63</td><td>1.05</td><td>24.60</td><td>16.17</td><td>36.01</td><td>14.60</td><td>17.68</td><td>24.34</td></tr><tr><td rowspan="5">Medum 769M FLOPs</td><td rowspan="4">Tokens</td><td>Transformer</td><td>80</td><td>615</td><td>1.50</td><td>1.05</td><td>25.50</td><td>17.27</td><td>23.88</td><td>20.8020.12</td><td></td><td>20.11</td></tr><tr><td>Looped Transformer</td><td>80</td><td>1244</td><td>1.45</td><td>0.99</td><td>29.82</td><td>20.74</td><td>40.56</td><td>24.00</td><td>25.00</td><td>35.45</td></tr><tr><td>Recurloop (ours)</td><td>80</td><td>2627</td><td>1.43</td><td>0.97</td><td>31.86</td><td>24.62</td><td>52.01</td><td>29.60</td><td>31.71</td><td>41.80</td></tr><tr><td>Transformer</td><td>342</td><td>2627</td><td>1.48</td><td>1.02</td><td>27.35</td><td>19.07</td><td>29.19</td><td></td><td>17.80 20.73</td><td>29.63</td></tr><tr><td rowspan="4"></td><td>Looped Transformer</td><td>169</td><td>2627</td><td>1.43</td><td>0.98</td><td>29.31</td><td>21.11</td><td>46.55</td><td>23.00</td><td>28.05</td><td>41.53</td></tr><tr><td rowspan="4">Tokens</td><td>Transformer</td><td>130</td><td>1623</td><td>1.43</td><td>0.98</td><td>29.00</td><td>20.36</td><td>34.72</td><td>20.4021.34</td><td></td><td>38.10</td></tr><tr><td>Looped Transformer</td><td>130</td><td>3305</td><td>1.33</td><td>0.92</td><td>33.18</td><td>24.31</td><td>52.99</td><td>32.00</td><td>37.20</td><td>47.88</td></tr><tr><td>Recurloop (ours)</td><td>130</td><td>6997</td><td>1.30</td><td>0.88</td><td>44.02</td><td>37.09</td><td>73.24</td><td>41.20</td><td>41.46</td><td>54.76</td></tr><tr><td>Transformer FLOPs Looped Transformer</td><td></td><td>561 275</td><td>6997 6997</td><td>1.35 1.30</td><td>0.94 0.89</td><td>34.20 35.87</td><td>24.67 27.33</td><td>46.63 59.67</td><td>25.40 35.60</td><td>26.83 32.93</td><td>35.71 50.53</td></tr></table>

**Recurloop’s advantage widens with scale and amplifies reasoning (Table 1).** At matched tokens, Recurloop improves Val CE, QA BPB, CORE22, and Extended46 across all four scales and ranks first (or tied for first) on every generation benchmark. At matched training FLOPs, where baselines see at least twice as many tokens, Recurloop still leads on both aggregate scores at every scale, and its Extended46 margin over the looped baseline grows monotonically from +0.53 at 113M to +9.76 at 1.3B, winning 43 of 46 Extended46 tasks at 1.3B (including all 11 symbolic and math tasks; Appendix E.3). Note that Table 1 matches training budgets while Recurloop’s two-pass Parallel KV decoding uses 2× KV cache at inference (1×-KV trade-offs are analyzed in Section 5.4).

Two patterns stand out. First, **reasoning gains outpace raw validation loss**: at 1.3B FLOP-matched, Val CE is comparable (1.30 vs. 1.30), yet CORE22 (+8.15), Extended46 (+9.76), and GSM8K (+13.57) all open wide gaps. Second, **investing compute into two-axis recurrence beats multi-epoch repetition under data constraints**: consistent with data-constrained scaling [26], repeating a fixed dataset across epochs yields diminishing returns and can even degrade baselines (as at 400M, where Looped slips from 40B to 84B tokens), whereas Recurloop extracts substantially higher capability from every unique token in a single epoch. Section 5.4 further shows a 2.0× FLOP-efficiency advantage over Looped even in a strictly single-epoch regime with zero data repetition.

## 5.3 Public Base Model Benchmarks

**Recurloop-1.3B sits on the public compute–performance Pareto frontier (Table 2, Figure 1(b)).** Trained on 130B tokens $( 7 . 0 \times 1 0 ^ { 2 1 }$ estimated FLOPs), Recurloop-1.3B lies on the empirical compute–performance Pareto frontier among

10

<!-- page 11 of 31 -->

public base models with disclosed training budgets. Against larger fixed-depth models, it surpasses Qwen3.5-2B-Base on the ten-task mean (55.65 vs. 53.60) and all four math and coding benchmarks, and outperforms Qwen3-1.7B-Base using less than 1/50 of its estimated pretraining compute. Among public looped models, Recurloop-1.3B and Ouro-1.4B define the upper frontier (above the lower-compute Parcae-1.3B at 21.83), and Recurloop-1.3B outperforms both ARLoop-1.2B and Huginn-3.5B while using less estimated pretraining compute. Because public checkpoints differ in pretraining corpora and recipes (such as our ZGCM-1 mixture), Table 2 reflects end-to-end system efficiency rather than an architecture-only comparison, which is isolated under shared data in Table 1.

Table 2 Downstream scores (%) across eleven pretrained base models (likelihood scoring for multiple choice and one greedy completion per generation problem). For ARLoop and Ouro, HumanEval+ trims trailing docstring whitespace to match their released code-prefix formatting (Appendix E.2). Loops denotes Core iterations per pass; Recurloop uses two-pass Parallel KV (T = 8, BF16). Pretraining FLOPs are estimated (Llama uses its 9T upper bound). For Qwen3-1.7B and Qwen3-4B, token counts are estimated from the family-wide corpus size reported in the Qwen3 Technical Report [34]. Blue shading marks looped Transformers. Bold marks the highest score per column. Rows are sorted by Mean, which averages all ten tasks before rounding. Abbreviations: ARC-C (ARC Challenge), OBQA (OpenBookQA), HE+ (HumanEval+), BBH (BIG-Bench Hard [30]), and GSM Symb. (GSM-Symbolic [25]).

<table><tr><td rowspan="2">Model</td><td rowspan="2">Type</td><td rowspan="2"></td><td colspan="2">Training</td><td colspan="3">General</td><td colspan="2">Math</td><td colspan="2">Code</td><td colspan="2">Reasoning</td></tr><tr><td>Loops Tokens FLOPs (T)</td><td>(1021)</td><td></td><td>ARC-C HellaSwag WinoGrande OBQA GSM8K</td><td></td><td></td><td></td><td>MATH 500</td><td>HE+ MBPP+ BBH</td><td></td><td>GSM Mean Symb.</td></tr><tr><td>Ouro-1.4B</td><td>Looped</td><td>4</td><td>7.7</td><td>259</td><td>60.32</td><td>74.54</td><td>71.74 41.80</td><td></td><td>79.98</td><td>70.00 60.98</td><td></td><td>63.76 68.41 75.00 66.65</td><td></td></tr><tr><td>Qwen3-4B Base</td><td>Fixed</td><td></td><td>≈36</td><td>864</td><td>64.33</td><td>75.65</td><td>72.06</td><td>41.20</td><td>82.56</td><td>53.80 52.44</td><td></td><td>59.79 70.0877.70 64.96</td><td></td></tr><tr><td>Recurloop-1.3B</td><td>Looped</td><td>8</td><td>0.13</td><td>7.0</td><td>52.30</td><td>62.45</td><td>63.93</td><td>39.20</td><td>73.24</td><td>41.20 41.46</td><td>54.76 60.39</td><td></td><td>67.54 55.65</td></tr><tr><td>Qwen3.5-2B Base</td><td>Fixed</td><td></td><td></td><td></td><td>53.84</td><td>67.73</td><td>66.46</td><td>37.60</td><td>67.70</td><td>35.00 29.27</td><td></td><td>45.50 62.77 70.10 53.60</td><td></td></tr><tr><td>ARLoop-1.2B</td><td>Looped</td><td>3</td><td>0.50</td><td>10</td><td>55.89</td><td>71.33</td><td>66.93</td><td>43.60</td><td>67.78</td><td>35.60 32.32</td><td></td><td>42.59 48.23 58.16 52.24</td><td></td></tr><tr><td>Qwen3-1.7B Base</td><td>Fixed</td><td></td><td>≈36</td><td>367</td><td>55.03</td><td>67.03</td><td>64.80</td><td>39.20</td><td>55.34</td><td>38.40 46.34</td><td>59.52 51.87</td><td></td><td>41.48 51.90</td></tr><tr><td>Huginn-3.5B (0125)</td><td>Looped</td><td>32</td><td>0.80</td><td>127</td><td>44.28</td><td>68.21</td><td>60.46</td><td>40.20</td><td>33.06</td><td>13.00 19.51</td><td>31.22 31.75</td><td></td><td>21.82 36.35</td></tr><tr><td>OLMo 2 1B Base</td><td>Fixed</td><td></td><td>4</td><td>24</td><td>45.56</td><td>68.69</td><td>67.56</td><td>40.00</td><td>38.67</td><td>6.80 7.93</td><td>7.67 29.10</td><td></td><td>27.32 33.93</td></tr><tr><td>Llama 3.2 1B Base</td><td>Fixed</td><td></td><td>≤9</td><td>54</td><td>39.59</td><td>65.58</td><td>63.22</td><td>37.00</td><td>6.97</td><td>3.60 17.07</td><td>26.72 30.58</td><td></td><td>3.92 29.43</td></tr><tr><td>Gemma 3 1B Base</td><td>Fixed</td><td></td><td>2</td><td>12</td><td>38.48</td><td>59.85</td><td>55.56</td><td>30.40</td><td>3.11</td><td>1.80 7.93</td><td>7.67 26.97</td><td></td><td>1.3023.31</td></tr><tr><td>Parcae-1.3B</td><td>Looped</td><td>8</td><td>0.10</td><td>1.5</td><td>39.93</td><td>57.18</td><td>59.98</td><td>38.20</td><td>2.20</td><td>0.60 0.00</td><td>0.00 19.04</td><td></td><td>1.20 21.83</td></tr></table>

Across nine checkpoints under the same protocol (Appendix Table E.2), Recurloop-1.3B’s ten-task mean climbs monotonically under constant LR and accelerates during cosine decay to surpass Qwen3.5-2B-Base before completion.

## 5.4 Model Efficiency and Inference-Time Loop Scaling

Beyond the fixed-dataset benchmarks in Section 5.2, we isolate Recurloop’s compute and effective-capacity gains in a strictly single-epoch, zero-repetition regime (113M), test scaling and Dynamic HC attribution on a larger 84B fixed dataset (400M), characterize inference-time loop scaling, and probe persistent latent state maintenance and multi-step implicit reasoning at 1.3B.

**Single-epoch (no-repetition)** 2.0× **FLOP advantage and dense parameter bounds at 113M.** To eliminate multi-epoch repetition entirely and express Recurloop’s iso-FLOPs gain in dense model scale, we train five standard dense Transformers (159M–222M parameters) alongside 113M Looped and 113M Recurloop under a matched 10<sup>20</sup>-FLOP budget on a shared 83.8B-token fresh-data stream where every model stays below one epoch (constant LR 0.008, no annealing; Figure 7, Appendix H). Without any token repetition, Recurloop matches the 113M Looped Transformer’s terminal loss (2.1143 at 52.9B unique tokens) using only 0.50× its training FLOPs (2.0× FLOP efficiency). At the full 10<sup>20</sup>-FLOP budget, the dense anchors separate the two recurrent models into adjacent brackets: plain Looped falls within [172M, 185M], whereas Recurloop shifts effective dense capacity upward into [185M, 210M].

**Larger fixed-dataset scaling (84B tokens) and Dynamic HC attribution at 400M.** To test larger budgets and separate cross-token feedback from Dynamic HC routing, we double the 400M budget on a larger 83.8B-token fixed dataset (constant LR 0.008; Figure 8, Appendix G), where Recurloop trains for one full epoch (84B tokens) while lower-compute-per-token baselines cycle over the same dataset (Looped 2.1 epochs, Transformer 5.2 epochs). Across the entire trajectory, Recurloop achieves the lowest validation loss, ahead of LOOP + HC (a Looped Transformer with two-stream Dynamic HC but no cross-token feedback), plain Looped Transformer, and standard Transformer: Dynamic HC accounts for roughly one-third of the reduction over plain Looped, while cross-token feedback provides

11

<!-- page 12 of 31 -->

Core iterations per pass (T)

![Chart block](doc:fdd379d/tier:basic/page:12/block:2)

![Chart block](doc:fdd379d/tier:basic/page:12/block:3)

Figure 7 Single-epoch $1 0 ^ { 2 0 }$ -FLOP sweep at 113M (no data repetition): Recurloop matches 113M Looped’s terminal loss at 0.50× FLOPs and shifts effective dense capacity from [172M, 185M] to [185M, 210M] (Appendix H).

![Chart block](doc:fdd379d/tier:basic/page:12/block:5)

Figure 8 Larger fixed-dataset comparison at 400M (84B unique tokens): Recurloop beats LOOP + HC and reaches plain Looped’s terminal loss at 0.418× FLOPs (Appendix G).

the remaining two-thirds. Under this larger fixed-dataset budget, Recurloop matches plain Looped’s terminal loss using 0.418× its training compute (2.39× FLOP efficiency) while also leading at matched token exposure.

**Inference-time horizontal (**K**) and vertical (**T**) loop scaling.** Holding each scale’s checkpoint fixed, we vary the number of token passes K and Core iterations per pass T. The largest drop in validation loss comes from adding the second token pass (Figure 9). During training, pass 1 supplies a state to the next pass and receives no direct next-token supervision (Equation (5)). The K = 1 readout evaluates this intermediate state directly; across all four scales, $K = 2$ achieves the lowest Val CE and QA BPB (Figure 9, Appendix Figure 15), whereas increasing vertical depth T alone at K = 1 cannot compensate.

![Chart block](doc:fdd379d/tier:basic/page:12/block:9)

Figure 9 Validation CE across passes K and Core depth T. Cells show absolute CE. Darker blue indicates lower loss within a scale. Gray marks the unsupervised first pass and gold outlines (2, 8).

At $K = 2 ,$ raising T from 4 to 8 changes Val CE by only 0.001–0.002 at 766M and 1.3B, yet improves GSM8K and MATH-500 at every scale under Full prefix (2), our default decoding mode (Figure 10). We therefore use $( K , T ) = ( 2 , 8 )$ by default. Appendix F reports the full sweep.

**Decoding-mode generation accuracy.** Figure 11 compares four-task generation accuracy across five decoding modes on the same weights at $T = 8$ (per-task breakdown in Appendix Table F.1). Prompt-only multi-pass looping (Cached (2/3)) improves over Standard (Recurloop single-pass cached decoding, $K _ { \mathrm { p } } = 1 )$ at 113M, 400M, and 1.3B, but not at 766M. By contrast, Full prefix (2) aligns inference with the finite K = 2 training horizon: it achieves the highest four-task average at 113M, 766M, and 1.3B (reaching 52.67% at 1.3B, +7.57 points over Standard) and essentially matches the peak at 400M. A third full-prefix pass rarely adds further accuracy, consistent with a 7:1 training schedule dominated by $K = 2$

12

<!-- page 13 of 31 -->

![Chart block](doc:fdd379d/tier:basic/page:13/block:1)

Core iterations per pass (T)

Figure 10 Vertical depth T boosts downstream reasoning at K = 2, with Full prefix (2) leading on math and at larger scales. BF16 generation scores (top) and mean tokens (bottom) across Core depths T (solid: Cached (2), dashed: Full prefix (2); Appendix F.3).

![Chart block](doc:fdd379d/tier:basic/page:13/block:4)

![Chart block](doc:fdd379d/tier:basic/page:13/block:5)

![Chart block](doc:fdd379d/tier:basic/page:13/block:6)

![Chart block](doc:fdd379d/tier:basic/page:13/block:7)

Figure 11 Greedy BF16 generation accuracy across decoding strategies (T = 8). Equal-weighted four-task average across GSM8K, MATH-500, HumanEval+, and MBPP+ (per-task breakdown in Appendix Table F.1). Standard (Std) and Cached (C(2), C(3)) use 1× KV cache (shaded); Full-prefix modes (FP(2), FP(3)) use 2× and 3× KV cache, respectively. Badges report the accuracy gain of FP(2) over Std in percentage points.

**Persistent latent state maintenance and multi-step implicit reasoning at 1.3B.** To test whether cross-position feedback strengthens latent computation beyond standard benchmarks, we evaluate the FLOP-matched 1.3B checkpoints without retraining on two public exact-match benchmarks (Table 3; Appendix F.4): (i) **Entity Tracking (Boxes)** [21], where models track objects across seven boxes after 0–7 sequential state-changing operations (5,012 box queries across 716 worlds); and (ii) **CRUXEval-O Direct** [12], which requires predicting the execution output of 800 short Python functions directly without chain-of-thought. Despite seeing 2.1–4.3× fewer tokens, Recurloop-1.3B leads on both benchmarks, with paired 95% intervals excluding zero against both baselines. On Boxes, the Transformer and vertical-only Looped baselines largely copy the initial state (89.3% / 78.6% at 0 ops) and collapse to **4.9%** on actively updated boxes (≥ 1 op), whereas Recurloop reaches **24.1%** (about 5× both baselines; **39.3%** overall vs. 26.8% / 24.1%, including 36.2% at 1 op). On CRUXEval-O Direct, vertical looping lifts accuracy from 24.3% (Transformer) to 30.9% (Looped), and Recurloop further reaches **34.8%** (+10.5 pp over Transformer, +3.9 pp over Looped), indicating that coupling cross-position state propagation with depth iteration drives both persistent state tracking and scratchpad-free implicit execution.

Table 3 Persistent latent state tracking and scratchpad-free execution (no retraining) across FLOP-matched 1.3B checkpoints (greedy BF16 accuracy, %; default K=2, T =8 for Recurloop and T =8 for Looped). Left: Entity Tracking (Boxes) [21] by local operations per box (5,012 box queries across 716 worlds; ≥ 1: 3,709 updated boxes). Right: CRUXEval-O Direct [12] by function length in non-empty lines (N = 800, no CoT). Official protocols and paired 95% bootstrap intervals appear in Appendix F.4.

<table><tbody><tr><td colspan="8">Entity Tracking / Boxes (local ops)</td><td colspan="6">CRUXEval-O Direct (lines)</td></tr><tr><td>Model (1.3B, iso-FLOPs)</td><td>0</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5-7</td><td>≥1</td><td>All</td><td>≤4</td><td>5-6</td><td>7-8</td><td>≥9</td><td>All</td></tr><tr><td>Transformer (561B tok)</td><td>89.3</td><td>1.6</td><td>10.3</td><td>4.2</td><td>4.2</td><td>2.2</td><td>4.9</td><td>26.8</td><td>24.9</td><td>25.4</td><td>24.8</td><td>16.9</td><td>24.3</td></tr><tr><td>Looped (275B tok)</td><td>78.6</td><td>2.7</td><td>8.7</td><td>4.3</td><td>4.5</td><td>3.2</td><td>4.9</td><td>24.1</td><td>33.6</td><td>31.9</td><td>30.6</td><td>19.3</td><td>30.9</td></tr><tr><td>Recurloop (130B tok, ours)</td><td>82.6</td><td>36.2</td><td>22.0</td><td>15.4</td><td>9.7</td><td>5.8</td><td>24.1</td><td>39.3</td><td>38.1</td><td>34.6</td><td>38.2</td><td>18.1</td><td>34.8</td></tr></tbody></table>

13

<!-- page 14 of 31 -->

## 5.5 Training and Inference Systems Efficiency

**Training hardware efficiency and** 1.64×–1.85× **iso-loss wall-clock speedup.** Table 4 benchmarks all three architec tures on one H100 80 GB (shared fused BF16 engine, T = 8 Core iterations, $b = 4$ truncated-BPTT steps, fastest fitting microbatch; 989.4 TFLOPS peak). Because Looped $( K = 1 )$ and Recurloop $( 7 { : } 1 \; K = 2 / 3 )$ execute 2.1–2.4× and 4.2–5.1× more active causal FLOPs per token than Standard, we report both throughput and model FLOPs utilization (MFU). Recurloop sustains 31%–42% MFU on a single GPU; the gap to Looped (38%–59%) comes mainly from two-stream FP32 Dynamic HC residual traffic (saturating 96%–97% of HBM3 bandwidth) and selective checkpointing at 8K (Appendix I details the $K = 2 / 3$ split, distributed data-parallel (DDP) scaling, and FP8). Combined with our equal-loss FLOP ratios, Recurloop translates algorithmic efficiency into real wall-clock speedups over plain Looped: 1.64× **faster** (0.61× time; 31.3% vs. 38.1% MFU at $0 . 5 0 2   \times   \mathrm { F L O P s } )$ on single-epoch 113M, and 1.85× **faster** (0.54× time; 39.7% vs. 51.2% MFU at $0 . 4 1 8 \times \mathrm { F L O P s } )$ on the 400M 84B fixed dataset.

Table 4 Single-H100 BF16 training efficiency $( T = 8 , b = 4 ;$ Mem in GiB, throughput in k tok/s, MFU in %). Context length follows each parameter count.

<table><tr><td></td><td colspan="3">113M (2k)</td><td colspan="3">400M (4k)</td><td colspan="3">766M (8k)</td><td colspan="3">1.3B (8k)</td></tr><tr><td>Model</td><td>Mem</td><td>tok/s</td><td>MFU</td><td>Mem</td><td>tok/s</td><td>MFU</td><td>Mem</td><td>tok/s</td><td>MFU</td><td>Mem</td><td>tok/s</td><td>MFU</td></tr><tr><td>Standard</td><td>11.8</td><td>454.1</td><td>33.5</td><td>32.2</td><td>168.7</td><td>47.6</td><td>30.0</td><td>86.5</td><td>53.3</td><td>45.6</td><td>57.2</td><td>58.2</td></tr><tr><td>Looped</td><td>11.9</td><td>250.5</td><td>38.1</td><td>32.4</td><td>78.9</td><td>51.2</td><td>30.1</td><td>37.9</td><td>55.2</td><td>45.7</td><td>24.0</td><td>58.5</td></tr><tr><td>Recurloop</td><td>53.9</td><td>101.8</td><td>31.3</td><td>51.4</td><td>29.2</td><td>39.7</td><td>66.5</td><td>13.6</td><td>41.7</td><td>67.4</td><td>8.2</td><td>42.0</td></tr></table>

**Inference latency, throughput, and Parallel KV acceleration.** Table 5 and Figure 12 report single-H100 batch-1 BF16 time-to-first-token (TTFT) and decoding throughput across Recurloop decoding modes (here **Standard (1-pass)** denotes Recurloop single-pass cached decoding at $K _ { \mathrm { p } }   =   1$ , distinct from the fixed-depth Transformer baseline in Table 4). Because bandwidth-bound decoding amortizes shared weight reads across batched passes, two-pass Parallel KV (Full prefix (2)) retains 87%–93% of Standard (1-pass) throughput (148.1 tok/s at 1.3B) with TTFT within 2.1% of Cached (2).

Table 5 Single-H100 BF16 Recurloop inference TTFT and decoding throughput $( T = 8 ,$ batch 1, 128 decode steps). Standard (1-pass) denotes Recurloop single-pass cached decoding $( K _ { \mathrm { p } } = 1 ) ;$ KV cache is relative to 1× single-pass cache, and full-prefix modes run via Parallel KV.

<table><tr><td rowspan="2">Strategy</td><td rowspan="2">KV cache</td><td colspan="2">113M</td><td colspan="2">400M</td><td colspan="2">766M</td><td colspan="2">1.3B</td></tr><tr><td>TTFT (ms)</td><td>Rate (tok/s)</td><td>TTFT (ms)</td><td>Rate (tok/s)</td><td>TTFT (ms)</td><td>Rate (tok/s)</td><td>TTFT (ms)</td><td>Rate (tok/s)</td></tr><tr><td>Standard (1-pass)</td><td>1×</td><td>29.8</td><td>942.9</td><td>56.5</td><td>389.7</td><td>60.9</td><td>236.5</td><td>111.4</td><td>159.5</td></tr><tr><td>Cached (2)</td><td>1×</td><td>58.0</td><td>897.6</td><td>110.2</td><td>380.9</td><td>117.5</td><td>233.3</td><td>217.3</td><td>157.6</td></tr><tr><td>Cached (3)</td><td>1×</td><td>85.2</td><td>898.2</td><td>164.3</td><td>380.9</td><td>174.1</td><td>233.1</td><td>325.6</td><td>157.6</td></tr><tr><td>Full prefix (2)</td><td>2×</td><td>58.6</td><td>816.6</td><td>112.5</td><td>354.2</td><td>119.2</td><td>218.2</td><td>220.1</td><td>148.1</td></tr><tr><td>Full prefix (3)</td><td>3×</td><td>88.3</td><td>810.7</td><td>168.5</td><td>348.8</td><td>179.7</td><td>215.7</td><td>329.9</td><td>146.1</td></tr></table>

![Chart block](doc:fdd379d/tier:basic/page:14/block:8)

![Chart block](doc:fdd379d/tier:basic/page:14/block:9)

![Chart block](doc:fdd379d/tier:basic/page:14/block:10)

![Chart block](doc:fdd379d/tier:basic/page:14/block:11)

Figure 12 Single-H100 BF16 decoding throughput across KV budgets (T = 8, batch 1). Companion to Table 5 and Figure 11; badges show FP(2) throughput relative to Std.

Eliminating per-step prefix recomputation speeds up decoding by $1 8 . 9 { \times } { - } 2 3 . 3 { \times } \left( K = 2 \right)$ and $2 6 . 8 { \times } { - } 3 3 . 2 { \times } \left( K = 3 \right)$ over CUDA-graphed naive recomputation across 113M–1.3B (Appendix Table F.2), widening to 84.8× and 108.6× at 1.3B / 4K context while retaining 92.5% of single-pass speed (Figure 13b).

14

<!-- page 15 of 31 -->

(a) Speedup across model scales (K = 2 / K = 3)

![Chart block](doc:fdd379d/tier:basic/page:15/block:2)

(b) 1.3B throughput vs. prompt length

![Chart block](doc:fdd379d/tier:basic/page:15/block:4)

Figure 13 Parallel KV speedup on one H100 (BF16, $T = 8 ,$ batch 1). (a) Throughput across 113M–1.3B vs. CUDA-graphed naive full-prefix recomputation and Standard (dashed). (b) 1.3B throughput over 256–4,096 prompt tokens (84.8×/108.6× faster at 4K).

## 6 Conclusion

We introduced the **Recurloop Transformer**, which unifies vertical depth loops and horizontal cross-token loops within one shared backbone to push performance at a fixed parameter count in both finite-data and fresh-data regimes. Returning to our central question, the two loops do not compose naively: single-stream cross-token feedback degrades a Looped Transformer. The answer lies in how carried states enter the backbone. Preserving an unperturbed token pathway, realized through gated RMS-rescaled feedback, asymmetric two-stream multiplexing, and a periodic multi-pass schedule, enables cleaner information fusion between current tokens and carried history.

Across 113M to 1.3B parameters, Recurloop outperforms standard and looped baselines at every scale under matched tokens and FLOPs, lifts effective dense capacity without data repetition, strengthens entity state tracking and scratchpadfree code execution, and achieves real H100 training wall-clock speedups alongside a strong public compute–performance Pareto point. At inference, full-prefix decoding with Parallel KV caching closes the train–inference horizon gap at near single-pass speed. More broadly, our results suggest that superposing computation across depth and tokens offers a practical path to parameter efficiency beyond scaling model size; extending Recurloop to more residual streams and larger scales is a natural next step. We release all four Recurloop models, pretraining data, and code to support future research on recurrent language models.

## References

[1] Guillaume Alain and Yoshua Bengio. Understanding intermediate layers using linear classifier probes. In International Conference on Learning Representations (ICLR) Workshop Track, 2017.

[2] Cem Anil, Ashwini Pokle, Kaiqu Liang, Johannes Treutlein, Yuhuai Wu, Shaojie Bai, J. Zico Kolter, and Roger B. Grosse. Path Independent Equilibrium Models Can Better Exploit Test-Time Computation. In Advances in Neural Information Processing Systems, 2022. URL [https://proceedings.neurips.cc/paper\_files/paper/2022/hash/331c41353b053683e17f7c88a797701d-Abstract-Conference.html.](https://proceedings.neurips.cc/paper_files/paper/2022/hash/331c41353b053683e17f7c88a797701d-Abstract-Conference.html)

[3] Sangmin Bae, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Seungyeon Kim, and Tal Schuster. Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-Wise LoRA. In International Conference on Learning Representations, 2025. URL [https://proceedings.iclr.cc/paper\_files/paper/2025/file/54d6a55225cebbdc16fbb0e45c5bdf2b-Paper-Conference.pdf](https://proceedings.iclr.cc/paper_files/paper/2025/file/54d6a55225cebbdc16fbb0e45c5bdf2b-Paper-Conference.pdf).

[4] Sangmin Bae, Yujin Kim, Reza Bayat, Sungnyun Kim, Jiyoun Ha, Tal Schuster, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Aaron C. Courville, and Se-Young Yun. Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation. In Advances in Neural Information Processing Systems, 2025. URL [https://proceedings.neurips.cc/paper\_files/paper/2025/hash/8b08bbf8b420faa6eeb4020720582ec7-Abstract-Conference.html.](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8b08bbf8b420faa6eeb4020720582ec7-Abstract-Conference.html)

[5] Shaojie Bai, J. Zico Kolter, and Vladlen Koltun. Deep Equilibrium Models. In Advances in Neural Information Processing Systems, 2019. URL [https://arxiv.org/abs/1909.01377.](https://arxiv.org/abs/1909.01377)

15

<!-- page 16 of 31 -->

[6] ByteDance Seed. Recycler: Cost-free latent reasoning via hidden state recycling. ByteDance Seed, 2026. URL [https://seed.bytedance.com/en/public\_papers/recycler-cost-free-latent-reasoning-via-hidden-state-recycling.](https://seed.bytedance.com/en/public_papers/recycler-cost-free-latent-reasoning-via-hidden-state-recycling)

[7] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021. URL [https://arxiv.org/abs/2110.14168.](https://arxiv.org/abs/2110.14168)

[8] Zihang Dai, Zhilin Yang, Yiming Yang, Jaime Carbonell, Quoc Le, and Ruslan Salakhutdinov. Transformer-XL: Attentive Language Models beyond a Fixed-Length Context. In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, 2019. URL [https://aclanthology.org/P19-1285/.](https://aclanthology.org/P19-1285/)

[9] Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, and Lukasz Kaiser. Universal Transformers. In International Conference on Learning Representations, 2019. URL [https://arxiv.org/abs/1807.03819.](https://arxiv.org/abs/1807.03819)

[10] Jonas Geiping, Sean McLeish, Neel Jain, John Kirchenbauer, Siddharth Singh, Brian R. Bartoldson, Bhavya Kailkhura, Abhinav Bhatele, and Tom Goldstein. Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach. In Advances in Neural Information Processing Systems, 2025. URL [https://proceedings.neurips.cc/paper\_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html.](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html)

[11] Albert Gu and Tri Dao. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. In Conference on Language Modeling, 2024. URL [https://arxiv.org/abs/2312.00752.](https://arxiv.org/abs/2312.00752)

[12] Alex Gu, Baptiste Rozière, Hugh James Leather, Armando Solar-Lezama, Gabriel Synnaeve, and Sida Wang. CRUXEval: A benchmark for code reasoning, understanding and execution. In Proceedings of the 41st International Conference on Machine Learning, 2024. URL [https://proceedings.mlr.press/v235/gu24c.html.](https://proceedings.mlr.press/v235/gu24c.html)

[13] Yuling Gu, Oyvind Tafjord, Bailey Kuehl, Dany Haddad, Jesse Dodge, and Hannaneh Hajishirzi. OLMES: A standard for language model evaluations. In Findings of the Association for Computational Linguistics: NAACL, 2025. URL [https://aclanthology.org/2025.findings-naacl.282/.](https://aclanthology.org/2025.findings-naacl.282/)

[14] Jiyan He, Guang Liang, Hao Liu, Haoxiang Guan, Jinbo Sun, Junyi Guo, Wenjun Feng, Yantai Xie, Yifei Shen, Bin Shao, Chuyang Wei, Kai Chen, Kexin Zhou, Minghang Zhu, Shuxin Zheng, Tie-Yan Liu, Taine Zhao, Wenhui Zhu, Xueyin Xu, Xiaoqing Zhang, Yatao Li, and Yuxuan Ren. ZGCM-1: A fully open and extremely efficient foundation model for math and agentic search. arXiv preprint arXiv:2609.13356, 2026. URL [https://arxiv.org/abs/2609.13356.](https://arxiv.org/abs/2609.13356)

[15] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 770–778, 2016.

[16] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset. In Advances in Neural Information Processing Systems, 2021. URL [https://arxiv.org/abs/2103.03874.](https://arxiv.org/abs/2103.03874)

[17] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, and Laurent Sifre. Training Compute-Optimal Large Language Models. In Advances in Neural Information Processing Systems, 2022. URL [https://arxiv.org/abs/2203.15556.](https://arxiv.org/abs/2203.15556)

[18] Da Ju, Stephen Roller, Sainbayar Sukhbaatar, and Jason E. Weston. Staircase Attention for Recurrent Processing of Sequences. In Advances in Neural Information Processing Systems, 2022. URL [https://papers.neurips.cc/paper\_files/paper/2022/hash/5565ab682d6c7f8d9da34ba0919974b0-Abstract-Conference.html.](https://papers.neurips.cc/paper_files/paper/2022/hash/5565ab682d6c7f8d9da34ba0919974b0-Abstract-Conference.html)

[19] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling Laws for Neural Language Models. arXiv preprint arXiv:2001.08361, 2020. URL [https://arxiv.org/abs/2001.08361.](https://arxiv.org/abs/2001.08361)

[20] Andrej Karpathy. nanochat. GitHub repository, 2025. URL [https://github.com/karpathy/nanochat.](https://github.com/karpathy/nanochat)

[21] Najoung Kim and Sebastian Schuster. Entity Tracking in Language Models. In Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics, pages 3835–3855, 2023. URL [https://aclanthology.org/2023.acl-long.213/](https://aclanthology.org/2023.acl-long.213/).

[22] Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, and Radu Soricut. ALBERT: A Lite BERT for Self-supervised Learning of Language Representations. In International Conference on Learning Representations, 2020. URL [https://arxiv.org/abs/1909.11942.](https://arxiv.org/abs/1909.11942)

16

<!-- page 17 of 31 -->

[23] Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. Is your code generated by ChatGPT really correct? rigorous evaluation of large language models for code generation. In Advances in Neural Information Processing Systems, 2023. URL [https://arxiv.org/abs/2305.01210.](https://arxiv.org/abs/2305.01210)

[24] Gaurav Menghani, Ravi Kumar, and Sanjiv Kumar. LAuReL: Learned augmented residual layer. In Proceedings of the 42nd International Conference on Machine Learning, 2025. URL [https://arxiv.org/abs/2411.07501.](https://arxiv.org/abs/2411.07501)

[25] Iman Mirzadeh, Keivan Alizadeh, Hooman Shahrokhi, Oncel Tuzel, Samy Bengio, and Mehrdad Farajtabar. GSM-Symbolic: Understanding the limitations of mathematical reasoning in large language models. In The Thirteenth International Conference on Learning Representations, 2025. URL [https://openreview.net/forum?id=AjXkRZIvjB.](https://openreview.net/forum?id=AjXkRZIvjB)

[26] Niklas Muennighoff, Alexander M. Rush, Boaz Barak, Teven Le Scao, Aleksandra Piktus, Nouamane Tazi, Sampo Pyysalo, Thomas Wolf, and Colin Raffel. Scaling data-constrained language models. In Advances in Neural Information Processing Systems (NeurIPS), 2023.

[27] Matteo Pagliardini, Amirkeivan Mohtashami, François Fleuret, and Martin Jaggi. DenseFormer: Enhancing information flow in transformers via depth weighted averaging. In Advances in Neural Information Processing Systems (NeurIPS), volume 37, pages 136479–136508, 2024.

[28] Hayden Prairie, Zachary Novack, Taylor Berg-Kirkpatrick, and Daniel Y. Fu. Parcae: Scaling Laws For Stable Looped Language Models. In Conference on Language Modeling, 2026. URL [https://proceedings.colm.cc/paper\_files/paper/2026/hash/881259965dacb9f42967aae84a157283-Abstract-Conference.html.](https://proceedings.colm.cc/paper_files/paper/2026/hash/881259965dacb9f42967aae84a157283-Abstract-Conference.html)

[29] Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, Tatsunori Hashimoto, and Carlos Guestrin. Learning to (Learn at Test Time): RNNs with Expressive Hidden States. In Proceedings of the 42nd International Conference on Machine Learning, 2025. URL [https://proceedings.mlr.press/v267/sun25h.html.](https://proceedings.mlr.press/v267/sun25h.html)

[30] Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc Le, Ed Chi, Denny Zhou, and Jason Wei. Challenging BIG-bench tasks and whether chain-of-thought can solve them. In Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki, editors, Findings of the Association for Computational Linguistics: ACL 2023, pages 13003–13051, Toronto, Canada, July 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.findings-acl.824. URL [https://aclanthology.org/2023.findings-acl.824/.](https://aclanthology.org/2023.findings-acl.824/)

[31] Team Olmo. Olmo 3. arXiv preprint arXiv:2512.13961, 2025. URL [https://arxiv.org/abs/2512.13961.](https://arxiv.org/abs/2512.13961)

[32] Xi Wang, Ziyang Cai, Zheng Zhan, Harry Dong, Ying Fan, Gustavo de Rosa, Tim Pearce, and John Langford. Full-bandwidth Transformer. arXiv preprint arXiv:2608.08888, 2026. URL [https://arxiv.org/abs/2608.08888.](https://arxiv.org/abs/2608.08888)

[33] Zhenda Xie, Yixuan Wei, Huanqi Cao, et al. mHC: Manifold-constrained hyper-connections. arXiv preprint arXiv:2512.24880, 2025. URL [https://arxiv.org/abs/2512.24880.](https://arxiv.org/abs/2512.24880)

[34] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025. URL [https://arxiv.org/abs/2505.09388.](https://arxiv.org/abs/2505.09388)

[35] Yuekun Yao, Yupei Du, Dawei Zhu, and Huan Sun. ARLoop: Fully-Open Pre-trained Looped Transformers with Attention Residuals. arXiv preprint arXiv:2611.05234, 2026. URL [https://arxiv.org/abs/2611.05234.](https://arxiv.org/abs/2611.05234)

[36] Yifan Zhang, Jichen Feng, Shihan Qin, Sun-Yuan Kung, and Mengdi Wang. Recurrent Looped Transformer. arXiv preprint arXiv:2610.07591, 2026. URL [https://arxiv.org/abs/2610.07591.](https://arxiv.org/abs/2610.07591)

[37] Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, and Xun Zhou. Hyper-Connections. In International Conference on Learning Representations, 2025. URL [https://proceedings.iclr.cc/paper\_files/paper/2025/hash/f1e8ff97057e0c3f6bcb7018c78d4df1-Abstract-Conference.html.](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f1e8ff97057e0c3f6bcb7018c78d4df1-Abstract-Conference.html)

[38] Rui-Jie Zhu, Zixuan Wang, Kai Hua, Tianyu Zhang, Ziniu Li, Haoran Que, Boyi Wei, Zixin Wen, Fan Yin, He Xing, Lu Li, Jiajun Shi, Kaijing Ma, Shanda Li, Taylor Kergan, Andrew Smith, Xingwei Qu, Mude Hui, Bohong Wu, Qiyang Min, Hongzhi Huang, Xun Zhou, Wei Ye, Jiaheng Liu, Jian Yang, Yunfeng Shi, Chenghua Lin, Enduo Zhao, Tianle Cai, Ge Zhang, Wenhao Huang, Yoshua Bengio, and Jason Eshraghian. Scaling Latent Reasoning via Looped Language Models. arXiv preprint arXiv:2510.25741, 2025. URL [https://arxiv.org/abs/2510.25741.](https://arxiv.org/abs/2510.25741)

17

<!-- page 18 of 31 -->

## Appendix

## A Implementation, Training, and Decoding Algorithms

## A.1 KV-cache layout and dual-mode decoding

In Equation (2), the RMS rescaling factor $s ( e _ { t } )$ is treated as a detached constant during backpropagation so gradients flow through the normalized gated projection rather than scaling embedding norms, and any fixed logit scaling is absorbed into $W _ { \mathrm { o u t } }$ . For cached inference, each pass maintains a KV-cache group $\mathcal { C } = ( \mathcal { C } _ { P } , \{ \mathcal { C } _ { R } [ r ] \} _ { r = 1 } ^ { T } , \mathcal { \tilde { C } } _ { C } )$ with one slot per attention sublayer in the Prelude and Coda and one slot per iteration–sublayer pair in the Core (T ℓ Core slots for ℓ Core attention sublayers), reusing $I = J _ { \theta } ( X )$ across Core iterations and appending keys/values at the supplied absolute positions.

Algorithm 1 summarizes both decoding modes from Section 4.2. In **single-pass cached** mode $( 1   \times   \mathbf { K } \mathbf { V } )$ , prefill runs $K _ { \mathrm { p } }$ right-shifted passes and populates one cache group C on the final pass; each decode step runs a single cached pass conditioned on $h _ { \mathrm { p r e v } } .$ . In **Parallel KV full-prefix** mode $( K   \times   \mathbf { K } \mathbf { V } )$ , prefill populates K independent cache groups $\{ \mathcal { C } ^ { [ k ] } \} _ { k = 1 } ^ { K }$ and retains the last-position states $\{ h _ { \mathrm { p r e v } } ^ { [ k ] } \} _ { k = 1 } ^ { K }$ (the first $K - 1$ serve as feedback); each decode step executes all K passes concurrently as a batch of size K against $\{ \mathcal { C } ^ { [ k ] } \}$ with feedback $( 0 , h _ { \operatorname { p r e v } } ^ { [ 1 ] } , \ldots , h _ { \operatorname { p r e v } } ^ { [ K - 1 ] } )$ and predicts the next token from $h ^ { [ K ] }$

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Dual-mode KV-cached greedy decoding (Single-pass Cached and Parallel KV)
Require: Prompt $x ,$ passes K (or $K _ { \mathrm { p } } ) ,$ depth T, limit N, mode ∈ {Cached, ParallelKV}
1: E ← Embedθ(x), Z ← 0
2: for $k = 1 , \ldots , K$ do
3: Run pass k on (E, Z) with depth T; save cache $\mathcal { C } ^ { [ k ] }$ if mode = ParallelKV or $k = K$
4: $\boldsymbol { h _ { \mathrm { p r e v } } ^ { [ k ] } } ^ { \star } \gets \boldsymbol { h _ { \mathrm { l a s t } } ^ { [ k ] } } ;$ Z ← ShiftRight(h[k])
5: end for
6: o ← [ ]
7: for $j = 1 , \ldots , N$ do
8: v ← arg max LMHead $_ { \theta } ( h _ { \mathrm { p r e v } } ^ { [ K ] } ) ;$ append v to o
9: if v = EOS or $j = N$ then
10: return o
11: end if
12: e ← Embedθ(v)
13: if mode = Cached then
14: $( h _ { \operatorname { p r e v } } ^ { [ K ] } , \mathcal { C } ^ { [ K ] } )$ ← CachedForwardθ $( e , h _ { \operatorname { p r e v } } ^ { [ K ] } , \mathcal { C } ^ { [ K ] } , T )$
15: else
16: Run batch of size K with embeddings $[ e , \ldots , e ] ,$ feedbacks $[ 0 , h _ { \operatorname { p r e v } } ^ { [ 1 ] } , \ldots , h _ { \operatorname { p r e v } } ^ { [ K - 1 ] } ]$ , caches $\{ \mathcal { C } ^ { [ k ] } \} _ { k = 1 } ^ { K }$ in parallel to update
$\{ h _ { \operatorname { p r e v } } ^ { [ k ] } , \mathcal { C } ^ { [ k ] } \} _ { k = } ^ { K }$ 1
17: end if
18: end for
</div>

## A.2 Multi-pass training with truncated backpropagation

During training, each logical microbatch samples per-sequence Core depths $\{ T _ { a , k } \}$ per pass and splits each pass into $v _ { a }   =   T _ { a , k }   -   \operatorname* { m i n } ( T _ { a , k } , b )$ forward-only iterations followed by $u _ { a }   =   \operatorname* { m i n } ( T _ { a , k } , b )$ differentiable iterations $( b = 4 )$ Semantically, both stages are equivalent to dense execution across the microbatch with sequence masks that preserve inactive states, which we adopt for the conservative FLOP accounting in Appendix $\mathrm { C . 1 ; }$ our fused engine additionally compacts still-active sequences (Appendix I). Both stages keep the gradient graph of $I = J _ { \theta } ( X )$ and cross-pass feedback intact (Algorithm 2).

## A.3 Learning-rate schedule

Across all four main scales (113M–1.3B), the Transformer, Looped Transformer, and Recurloop use linear warmup, followed by a constant learning rate and cosine decay over the final 20% of the scheduled training budget.

18

<!-- page 19 of 31 -->

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Recurloop multi-pass training step with per-sequence depths and truncated backpropagation
Require: Tokens x, next-token targets $x ^ { + }$ , passes K ≥ 2, depths $\{ T _ { a , k } \}$ , cap $b = 4$
1: E ← Embedθ(x), L ← 0
2: for $k = 1 , \ldots , K$ do
3: Z ← 0 if k = 1 else ShiftRight(h + ϵ) with $\epsilon \sim \mathcal { U } ( - 0 . 0 2 , 0 . 0 2 )$ {zeroed at document boundaries}
4: B ← Stack(E, E + Feedbackθ(E, Z)), X ← Preludeθ(B), I ← Jθ(X)
5: H ← SampleState(shape(X)); ua ← min $\begin{array} { c c } { . ( T _ { a , k } , b ) , } &amp; { v _ { a } \leftarrow T _ { a , k } - u _ { a } } \\ \end{array}$
6: with gradients disabled: for i = 1, . . . , maxa va do $Q \leftarrow \mathrm { C o r e } _ { \theta } ( D _ { \theta } \odot H + I )$ ; update $H _ { a } \leftarrow Q _ { a }$ where $i \leq v _ { a }$
7: H ← StopGradient(H)
8: with gradients enabled: for i = 1, . . . , maxa ua do $Q \leftarrow \operatorname { C o r e } _ { \theta } ( D _ { \theta } \odot H + I ) ;$ update $H _ { a } \leftarrow Q _ { a }$ where $i \leq u _ { a }$
9: h ← Readoutθ(H)
10: $\mathbf { i f }   k \geq 2$ then
11: $\begin{aligned} { \overset { \rightharpoonup } { \mathcal { L } } \leftarrow \mathcal { L } + \frac { 1 } { K - 1 } \operatorname { C E } ( \operatorname { L M H e a d } _ { \theta } ( \mathbf { h } ) , x ^ { + } ) } \\ { \sim \gamma } \\ \end{aligned}$
12: end if
13: end for
14: Backward(L) and update θ; return L
</div>

## B Model Configurations and Baselines

We scale the hidden dimension and the number of independently parameterized blocks as summarized in Table B.1. Parameters are counted once per unique learned weight. Effective parameters are $P _ { \mathrm { e f f } } = P + 7 P _ { \mathrm { C o r e } }$ for a forward pass with eight Core iterations, where $P$ and $P _ { \mathrm { C o r e } }$ count unique model and Core weights, respectively. Embedding ties are preserved. Table B.2 reports the counts for all compared architectures. The training-token budgets in the table are the reference budgets for Recurloop.

The ZGCM-1 mixture is curated from the ZGCM-1 training corpus [14]. The 766M model uses the first 80B tokens of the same ordered training stream used for the 130B-token run.

Table B.1 Recurloop model configurations, recurrence settings, and reference training-token budgets. Stage depths count independently parameterized blocks before unrolling. Recurrent models draw Core depths from max(1, Poisson(µ)) with a backpropagation cap of b = 4 (µ = 4 at 766M and 1.3B for training stability), while all evaluations use $T = 8 .$

| Configuration | Recurloop-113M | Recurloop-400M | Recurloop-766M | Recurloop-1.3B |
| --- | --- | --- | --- | --- |
| Hidden dimension d | 1,024 | 1,536 | 1,792 | 2,048 |
| Feedforward dimension | 4,096 | 6,144 | 7,168 | 8,192 |
| Prelude / Core / Coda layers (ℓ) | 2 / 2 / 2 | 4 / 4 / 4 | 6 / 6 / 6 | 8 / 8 / 8 |
| Independent blocks | 6 | 12 | 18 | 24 |
| Attention heads / head dim | 8 / 128 | 12 / 128 | 14 / 128 | 16 / 128 |
| Context length S | 2,048 | 4,096 | 8,192 | 8,192 |
| Logical microbatch / Poisson µ | 4 / 8 | 2 / 8 | 2 / 4 | 2 / 4 |
| Unique parameters (B) | 0.113 | 0.400 | 0.766 | 1.293 |
| Recurloop (ours) training tokens | 10B | 40B | 80B | 130B |

Table B.2 Effective parameters in billions for a single forward pass with eight Core iterations. LOOP + HC is evaluated at 400M in the extended-budget study (Appendix G); Dynamic HC routers add ≈0.2M parameters at 400M (below the 0.001B display precision).

| Scale | Transformer | Looped Transformer | Loop + HC | Recurloop (ours) |
| --- | --- | --- | --- | --- |
| 113M | 0.109 | 0.287 | - | 0.290 |
| 400M | 0.390 | 1.188 | 1.188 | 1.193 |
| 766M | 0.752 | 2.377 | - | 2.385 |
| 1.3B | 1.275 | 4.102 | - | 4.113 |

## B.1 Baseline architectures

At each scale, we compare Recurloop against a standard fixed-depth Transformer (6, 12, 18, or 24 independent blocks with matched d, 4d MLP, and head configuration) and a Looped Transformer using the same Prelude–Core–Coda

19

<!-- page 20 of 31 -->

backbone without cross-token feedback; at 400M we additionally evaluate an HC-augmented looped baseline (LOOP + HC; Appendix G). Within each scale, all models share the tokenizer, context length, and fixed dataset (10B, 40B, 80B, and 130B unique tokens, matching one epoch for Recurloop; FLOP-matched baselines cycle over the same dataset until reaching the target FLOPs), and reported parameter counts include all architecture-specific projections.

## C Training-Budget Accounting

## C.1 FLOP estimation

Training FLOPs are analytical counts of matrix multiplications in the reference computation graph [28]: an $( a \times b ) ( b \times c )$ product costs 2abc forward FLOPs and 4abc backward FLOPs. We count attention/MLP projections, attention score/- value products, vocabulary projection (even when tied), input-injection/readout projections, and HC/feedback adapters, excluding lookups, elementwise/norm/softmax ops, optimizer updates, activation recomputation, communication, and evaluation.

With hidden dimension d, context $S ,$ vocabulary V , and ℓ blocks per stage (Prelude, Core, Coda; MLP width 4d), a plain Transformer block costs

$$
q ( d , S ) = 2 4 d ^ { 2 } + 4 S d\tag{C.1}
$$

forward FLOPs per token under the standard full $S \times S$ attention convention, and two-stream HC routers add 56d forward FLOPs per block (backward doubles both). For one pass over a logical microbatch with per-sequence depths $\{ T _ { a } \}$ and backpropagation cap $b = 4$ , dense microbatch execution yields forward-only depth v, differentiable depth u, and weighted block count w:

$$
\begin{aligned} { v = \operatorname* { m a x } _ { a } \big [ T _ { a } } & { { } - \operatorname* { m i n } ( T _ { a } , b ) \big ] , \qquad u = \operatorname* { m a x } _ { a } \operatorname* { m i n } ( T _ { a } , b ) , } \\ { w } & { { } = \ell ( 2 + v + u ) + 2 \ell ( 2 + u ) . } \\ \end{aligned}\tag{C.2}
$$

With $w _ { p }$ the weighted block count of pass $p ,$ the per-token training costs are

$$
\begin{aligned} { c _ { \operatorname { T F } } } & { { } = 9 \ell q + 6 d V , } \\ { c _ { \operatorname { L o o p } } } & { { } = q w + 1 2 d ^ { 2 } + 6 d V , } \\ { c _ { \operatorname { R e c u r l o o p } } = \sum _ { p = 1 } ^ { K } \big [ ( q + 5 6 d ) w _ { p } } & { { } + 2 4 d ^ { 2 } \big ] + ( K - 1 ) 6 d V + 6 d ^ { 2 } + ( K - 1 ) 6 d ^ { 2 } , } \\ \end{aligned}\tag{C.3}
$$

where $\mathrm { 1 2 } d ^ { 2 } \: ( \mathrm { 2 4 } d ^ { 2 }$ for two-stream Recurloop) covers the cached input-injection and readout projections, and the final two terms of <sup>c</sup>Recurloop count the embedding gate and $K - 1$ feedback projections (pass 1 skips the vocabulary head). Summing over global batches of 256 sequences (with Recurloop’s 7:1 $K = 2 / 3$ schedule) and frozen depth draws gives cumulative FLOPs and matched-budget baseline endpoints (rounded to whole updates), where $j$ indexes the microbatches of update i, $m _ { j }$ is the number of sequences in microbatch $j ,$ and $c _ { M , i , j }$ is the per-token cost of model M:

$$
C _ { M } ( N ) = \sum _ { i = 1 } ^ { N } \sum _ { j } m _ { j } S \thinspace c _ { M , i , j } , \qquad N _ { M } ^ { * } = \operatorname* { m i n } \{ N : C _ { M } ( N ) \geq C _ { \operatorname { R e c u r l o o p } } \} .\tag{C.4}
$$

## D Component Ablations

All 113M ablations in Figure 4 share token order, global batch, training depth, and validation set (4.19M held-out tokens); on pass 1 (before feedback is available) and at document boundaries, all streams receive $e _ { t }$ (including Concatenated, whose Stream 2 carries $\alpha a _ { t }$ from pass 2 onward). Extending from two to four Dynamic HC streams (Figure 14, Table D.1) shows that preserving the half-stream feedback fraction via repeated pairs lowers 10B Val CE from 2.080/2.081 to 2.072, outperforming one dedicated stream (2.078) and symmetric four-stream equal inputs (2.085); we lock two streams for the main scaling study and leave four-stream scaling as promising future exploration. The learned scalar gain α drifts upward to 1.12 by the end of training. Table D.2 lists the pass-schedule step allocations for Figure 4d.

For the iso-FLOPs comparison in Figure 3 (FLOPs under Equation (C.3)), both single-stream baselines share the 113M looped backbone (no Dynamic HC), constant LR 0.008 (200-step warmup), data order, 7:1 schedule, and identical

20

<!-- page 21 of 31 -->

full-sequence feedback schedule (enabling feedback from the first valid token position in each document, matching all Dynamic HC design ablations in Figure 4) over 10B tokens. (We also tested the original papers’ random-prefix feedback dropout recipes on the same backbone and schedule; random-prefix dropout further degraded both baselines to 2.114 and 2.129 Val CE and worsened Loop + Recycler QA BPB to 1.368, confirming that full-sequence feedback gives both single-stream baselines their stronger setting.) Writing $z _ { t }$ for the right-shifted previous-pass state (zeroed at pass 1 and document boundaries), Loop + Recycler injects $e _ { t } + W   \mathrm { R M S N o r m } ( z _ { t } )$ with zero-initialized W [6], and Loop + Full-bandwidth applies $\operatorname { R M S N o r m } ( U z _ { t } \odot \sigma ( G \operatorname { R M S N o r m } ( e _ { t } ) ) )$ on active feedback passes [32].

![Chart block](doc:fdd379d/tier:basic/page:21/block:2)

Figure 14 Validation CE by stream count under equal inputs, repeated pairs, and a single dedicated feedback stream. The legend gives the input design and stream count.

Table D.1 Feedback variants after 10B training tokens, with a from Equation (2) and $m = e   +   0 . 1 5 a$ . Endpoint cells report measured terminal Val CE.

| Feedback variant | Streams | Input | Val CE ↓ |
| --- | --- | --- | --- |
| Gated projection, Augmented | 2 | [e,e + 0.3a] | 2.080 |
| Linear projection | 2 | [e,e + 0.3U<sub>θ</sub>h<sub>t-1</sub>] | 2.091 |
| Equal split | 2 | [m,m] | 2.091 |
| Concatenated, gain 0.3 | 2 | [e,0.3a] | 2.081 |
| Concatenated, gain 1 | 2 | [e,a] | 2.081 |
| Fixed gain 0 | 2 | [e,e] | 2.103 |
| Fixed gain 0.05 | 2 | [e,e + 0.05a] | 2.079 |
| Fixed gain 0.1 | 2 | [e,e + 0.1a] | 2.075 |
| Fixed gain 0.6 | 2 | [e,e + 0.6a] | 2.090 |
| Learned gain | 2 | [e,e + αa] | 2.080 |
| Equal input | 4 | [m,m,m,m] | 2.085 |
| Repeated residual pair | 4 | [e,e + 0.3a,e,e + 0.3a] | 2.072 |
| Repeated dedicated pair | 4 | [e,a,e,a] | 2.072 |
| One dedicated stream | 4 | [e,e,e,0.3a] | 2.078 |

Table D.2 Training-pass allocations and cumulative reference FLOPs at 113M (Equation (C.3), rounding to $3 9 \times 1 0 ^ { 1 8 }$ in Table 1). B and C assign the same work to different steps; $K = 1$ steps fall back to standard single-pass supervision $( \mathcal { L } = \mathcal { L } _ { 1 } )$ , while all $K \geq 2$ steps use Equation (5). Endpoint CE uses $K = 2 , T = 8 .$

| Schedule | K = 1 steps | K = 2 steps | K = 3 steps | Tokens (B) | FLOPs (10<sup>18</sup>) | Val CE ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| A: Periodic | 0 | 16,690 | 2,384 | 10.00 | 38.62 | 2.080 |
| B: Shuffled | 4,704 | 7,054 | 7,053 | 9.86 | 38.57 | 2.084 |
| C: Staged | 4,704 | 7,054 | 7,053 | 9.86 | 38.57 | 2.088 |

21

<!-- page 22 of 31 -->

## D.1 Mechanistic diagnostics and linear probe protocol

All diagnostics in Section 3.4 (Figure 5) evaluate the 113M constant-LR 10B endpoints (step 19,074) trained under the identical full-sequence feedback schedule on the shared 2,048-sequence validation set (512 microbatches of 4 sequences, 4,194,304 targets, $T = 8 )$ , using FP64 accumulation and 10,000 paired minibatch bootstrap replicates for 95% confidence intervals.

**Held-out linear probe (Figure 5b).** To measure how cleanly the Pass-2 Prelude output $P ^ { [ 2 ] }$ preserves current-token identity $e _ { t }   \in   \mathbb { R } ^ { d }$ and carried history $h _ { t - 1 }   \in   \mathbb { R } ^ { d } \; ( d   =   1 0 2 4 )$ before entering the iterated Core, we fit closed-form multivariate ridge regression probes [1] with an intercept mapping $P ^ { [ 2 ] } ~ ( \mathbb { R } ^ { d }$ for single-stream models; concatenated $\mathbb { R } ^ { 2 d }$ for two-stream models) to $Y \in \{ e _ { t } , h _ { t - 1 } \}$ over all active non-boundary positions. Probes are fit on all 256 even validation batches (2.09M active tokens) and evaluated on all 256 odd held-out batches (2.09M tokens) via variance explained,

$$
R ^ { 2 } \Big ( Y \mid P ^ { [ 2 ] } \Big ) = 1 - \frac { \| Y - \hat { Y } \| _ { F } ^ { 2 } } { \| Y - \bar { Y } \| _ { F } ^ { 2 } } ,
$$

where $\bar { Y }$ is the held-out target mean. Two controls rule out probe dimensionality: (i) **Equal split** shares the identical $2 d = 2 0 4 8$ Prelude dimension yet drops 7.1 pp in history $R ^ { 2 }$ (49.3% vs. 56.4%, paired 95% $CI  \left[ +7.0, +7.3 \right]$ pp) and 1.14 pp in token $R^{2} (81.61\%  vs.  82.75\%)$ ; and (ii) restricting **Augmented** strictly to its single $d = 1 0 2 4$ Stream 1 $( P _ { 1 } ^ { [ 2 ] } \in \mathbb { R } ^ { 1 0 2 4 }$ , matching single-stream probe dimension) still yields 80.8% current-token $R ^ { 2 }$ , outperforming **Loop + Recycler** (58.8%, +22.0 pp) and **Loop + Full-bandwidth** (48.5%, +32.3 pp). For reference, **Concatenated** $[ e _ { t } , 0 . 3 a _ { t } ]$ attains 89.4% token $R ^ { 2 }$ and 45.3% history $R ^ { 2 }$

**History diversity, Layer-1 routing, and cross-pass gradients (Figure** $\mathbf { 5 a , } \mathbf { c , } \mathbf { d }$ **.** In panel (a), let $v _ { t }$ be the projected Pass-1 state entering fusion $( v _ { t } = U h _ { t - 1 }$ for Full-bandwidth and gated Dynamic HC models; $v _ { t } = W \operatorname { R M S N o r m } ( h _ { t - 1 } )$ for Recycler) with global mean $\mu _ { v } = \mathbb { E } [ v _ { t } ] ;$ dynamic variance ratio is $\dot { \operatorname { D V R } } = \mathbb { E } [ \| v _ { t } - \mu _ { v } \| ^ { 2 } ] / \mathbb { E } [ \| v _ { t } \| ^ { 2 } ]$ over all 4.19M validation tokens. Panel (c) reports the mean effective Layer-1 Prelude attention routing matrix $\alpha ( x )$ across active Pass-2 tokens. Panel (d) backpropagates only the final-pass loss $\mathcal { L } _ { 3 }$ at $K = 3$ across 32 frozen paired batches and reports the hidden-state gradient RMS on shared active targets relative to Pass 3.

## E Evaluation Protocols

## E.1 Controlled evaluation suite

Within each scale, Recurloop and baselines share task definitions, few-shot prompts, and scoring rules. All recurrent models are evaluated uniformly with $T   =   8$ Core iterations across Val CE, QA BPB, CORE22/Extended46, and generation (Recurloop uses $K = 2$ passes for non-generative scoring and two-pass Parallel KV for generation; looped baselines use $K = 1 )$ , even at 766M and 1.3B where pretraining uses $\mu = 4$ for training stability (Table B.1).

**Validation loss.** Mean unweighted final-pass next-token CE on shared held-out sets at 2K (113M), 4K (400M), and 8K (766M, 1.3B) context, evaluated uniformly at $T = 8$ for all recurrent models. For the 1.3B Looped Transformer checkpoints in Table 1, evaluating at $T = 8$ slightly improves Val CE relative to evaluating at their training-mean depth $T = 4 \: ( \mathrm { { \sf { b y } } } \approx 0 . 0 0 2 \: \mathrm { { \sf { C E } } }$ at both 130B and 275B, leaving the rounded Table 1 values unchanged), confirming no depth-extrapolation degradation.

**CORE22 and Extended46.** Evaluated at 2K context over 22 and 46 frozen nanochat configurations [20] (Table E.5), averaged over three context/initialization seeds (1234, 2345, 3456; 700,590 total scored examples). Before chancecentering $1 0 0 \times ( a _ { i } - b _ { i } ) / ( 1 - b _ { i } )$ , we apply two identical variance-reduction adjustments across all models: (i) answer**order averaging** over all m cyclic option rotations (except order-dependent options such as **all of the above**), and (ii) **binary-class balancing**, weighting positive and negative gold labels equally on yes/no and true/false items.

**QA bits per byte.** Evaluated with OLMES [13] (seed 1234; 2K context at 113M/400M, 8K at 766M/1.3B) across 21 top-level groups and 83 leaf configurations (Table E.6), reporting reference-answer NLL per UTF-8 byte divided by ln 2.

22

<!-- page 23 of 31 -->

**Mathematical and code generation.** Tables 1 and 2 use one greedy BF16 completion per problem under shared prompts, stopping rules, and budgets (Table E.1; Appendix E.2).

Table E.1 Generation settings for the main comparisons (maximum output budgets; percentages over full problem counts).

| Benchmark | Problems | Shots | Max. new tokens | Metric |
| --- | --- | --- | --- | --- |
| GSM8K | 1,319 | 8 | 512 | Answer exact match |
| MATH-500 | 500 | 4 | 1,024 | Answer accuracy |
| HumanEval+ | 164 | 3 | 1,024 | Full Plus pass@1 |
| MBPP+ | 378 | 3 | 512 | Full Plus pass@1 |

## E.2 Public base checkpoint comparison

**Pretraining compute.** In Table 2, Recurloop uses the reference count reported in Table 1. Parcae-1.3B uses Appendix C.1 on its [released 104B-token recipe](https://github.com/sandyresearch/parcae/blob/4b86c2a34f6e8ca40d2f5e0bd3fc7925bf3db062/launch_configs/parcae/pretrain/parcae-xlarge-1_3b.yaml) $( d \; = \; 1 5 3 6 , S \; = \; 2 0 4 8$ , expected microbatch-of-8 depth maxima, $\mu = 8 , b = 4 ,$ yielding 14.85 GF/token and $1 . 5 4 \times 1 0 ^ { 2 1 }$ total FLOPs) [28]. ARLoop-1.2B, Huginn-3.5B (0125), and Ouro-1.4B use pretraining token and FLOP counts from [ARLoop Table 3](https://arxiv.org/html/2611.05234v1#S5.T3) and their respective technical reports. Dense baselines with disclosed training budgets use 6ND: Gemma $3 ~ 1 \mathbf { B } ^ { 1 }$ and OLMo 2 1B at reported token counts, and Llama 3.2 1B at its [9T-token upper bound](https://huggingface.co/meta-llama/Llama-3.2-1B#training-data) $( N = 1 \mathrm { B } , 5 4 \times 1 0 ^ { 2 1 }$ FLOPs). For Qwen3-1.7B-Base and Qwen3-4B-Base, we estimate D using the reported size of the Qwen3 pretraining corpus (approximately 36T tokens) [34, Sec. 3.1]. With the nominal parameter counts, 6ND gives approximately $\bar { 3 6 7 \times 1 0 ^ { 2 1 } }$ and $8 6 4 \times 1 \dot { 0 } ^ { 2 1 }$ FLOPs, respectively. Because Qwen3.5-2B-Base does not publicly disclose its pretraining token count, its token and FLOP entries are marked “–” in Table 2 and omitted from Figure 1(b).

**Shared prompting and scoring.** Our evaluations use identical questions and output caps across models. Multiple choice tasks use 25/10/5/0 shots for ARC-C/HellaSwag/WinoGrande/OpenBookQA (length-normalized log-likelihood except WinoGrande; Recurloop uses two passes, $K = 2 , T = 8 )$ . Greedy generation (Recurloop uses two-pass Parallel $\mathbf { K } \mathbf { V } , T = 8 )$ uses Table E.1 plus GSM-Symbolic (5,000 main split [25]; 8-shot, 512 tokens) and BBH (6,511 questions across 27 tasks [30], official worked examples, exact match). To fit Parcae’s 2,048-token window uniformly across models, output caps are trimmed on 46 HumanEval+ items and the earliest worked example is dropped on 214 long BBH items. Code benchmarks use [EvalPlus sanitization](https://github.com/evalplus/evalplus/blob/v0.3.1/evalplus/sanitize.py) and full Plus tests, stopping at code fences or top-level delimiters; for ARLoop and Ouro on HumanEval+, trailing whitespace after the docstring is trimmed following ARLoop’s [released evaluator](https://github.com/OSU-NLP-Group/ARLoop/blob/16c8eaa6e841a6203a068c23394e0dbe69b08c55/loopedlm/evaluation/evalplus_adapter.py).

## E.3 Recurloop-1.3B training trajectory and domain breakdown

Table E.2 lists the full ten-task checkpoint trajectory across Recurloop-1.3B pretraining, showing broad gains with sharp late-stage acceleration in math, code, and reasoning (104B–130B tokens). Across Extended46 domains at matched FLOPs (Table E.3), Recurloop beats Looped in all six domains from 400M to 1.3B (winning all 11 symbolic/math (+10.31) and all 8 reading-comprehension (+16.15) tasks at 1.3B), and 2,000-replicate paired question bootstraps give positive 95% intervals from 400M onward, with mean gains remaining positive even after dropping the single largest-gain task (Table E.4).

## E.4 CORE22 and Extended46 benchmark inventory

Table E.5 lists all 46 frozen nanochat configurations [20, 28] (✓: CORE22 subset) together with per-task FLOP-matched Recurloop gains over Looped.

23

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Gemma is a trademark of Google LLC.</span></small>

<!-- page 24 of 31 -->

Table E.2 Per-task accuracy (%) across nine Recurloop-1.3B (ours) pretraining checkpoints under the shared Table 2 protocol, alongside the Qwen3.5-2B-Base reference. Mean averages all ten tasks before rounding. Bold marks the best Recurloop checkpoint per column.

<table><tr><td rowspan="2">Step</td><td rowspan="2">Tokens (B)</td><td rowspan="2">ARC-C</td><td rowspan="2">HellaSwag</td><td rowspan="2">WinoG.</td><td rowspan="2">OBQA</td><td rowspan="2">GSM8K</td><td rowspan="2">MATH 500</td><td rowspan="2">HE+</td><td rowspan="2">MBPP+</td><td rowspan="2">BBH</td><td rowspan="2">GSM Symb.</td><td rowspan="2">Mean</td></tr><tr><td></td></tr><tr><td>256</td><td>0.54</td><td>22.27</td><td>26.82</td><td>50.75</td><td>26.80</td><td>1.74</td><td>1.40</td><td>0.00</td><td>0.00</td><td>1.44</td><td>1.12</td><td>13.23</td></tr><tr><td>1,554</td><td>3.26</td><td>26.96</td><td>33.04</td><td>51.85</td><td>29.80</td><td>2.81</td><td>4.00</td><td>6.10</td><td>1.32</td><td>16.96</td><td>1.06</td><td>17.39</td></tr><tr><td>24,000</td><td>50.33</td><td>37.88</td><td>46.24</td><td>55.64</td><td>32.00</td><td>28.89</td><td>18.80</td><td>18.90</td><td>24.87</td><td>31.95</td><td>21.98</td><td>31.71</td></tr><tr><td>31,000</td><td>65.01</td><td>38.23</td><td>46.97</td><td>56.75</td><td>31.40</td><td>29.26</td><td>16.40</td><td>21.95</td><td>29.63</td><td>32.28</td><td>24.20</td><td>32.71</td></tr><tr><td>35,000</td><td>73.40</td><td>35.58</td><td>46.83</td><td>57.22</td><td>33.00</td><td>35.25</td><td>18.00</td><td>21.34</td><td>28.31</td><td>29.93</td><td>26.70</td><td>33.22</td></tr><tr><td>45,000</td><td>94.37</td><td>44.11</td><td>54.84</td><td>59.27</td><td>36.20</td><td>50.19</td><td>27.80</td><td>26.83</td><td>42.86</td><td>40.84</td><td>44.48</td><td>42.74</td></tr><tr><td>49,591</td><td>104.00</td><td>43.52</td><td>53.96</td><td>60.46</td><td>36.60</td><td>52.24</td><td>25.60</td><td>24.39</td><td>42.06</td><td>43.68</td><td>47.36</td><td>42.99</td></tr><tr><td>60,000</td><td>125.83</td><td>51.37</td><td>62.00</td><td>64.33</td><td>38.40</td><td>72.78</td><td>38.80</td><td>37.80</td><td>51.85</td><td>59.48</td><td>67.80</td><td>54.46</td></tr><tr><td>61,989</td><td>130.00</td><td>52.30</td><td>62.45</td><td>63.93</td><td>39.20</td><td>73.24</td><td>41.20</td><td>41.46</td><td>54.76</td><td>60.39</td><td>67.54</td><td>55.65</td></tr><tr><td>Qwen3.5-2B-Base</td><td></td><td>53.84</td><td>67.73</td><td>66.46</td><td>37.60</td><td>67.70</td><td>35.00</td><td>29.27</td><td>45.50</td><td>62.77</td><td>70.10</td><td>53.60</td></tr></table>

Table E.3 Mean centered score difference (Recurloop minus FLOP-matched Looped) within each Extended46 domain (parentheses: positive tasks out of n).

| Domain | n | 113M | 400M | 766M | 1.3B |
| --- | --- | --- | --- | --- | --- |
| Language understanding | 8 | +0.87 (7) | +1.61 (6) | +2.41 (7) | +4.61 (7) |
| World knowledge | 7 | +0.15 (4) | +1.19 (4) | +1.41 (5) | +4.76 (6) |
| Commonsense | 8 | -1.35 (1) | +6.01 (6) | +3.05 (6) | +8.01 (8) |
| Symbolic / math | 11 | +1.07 (8) | +2.37 (9) | +6.14 (11) | +10.31 (11) |
| Reading comprehension | 8 | +0.51 (4) | +4.46 (8) | +3.23 (5) | +16.15 (8) |
| Safety | 4 | +2.74 (3) | +2.29 (2) | +3.73 (3) | +17.94 (3) |

Table E.4 Coverage and concentration of FLOP-matched gains (W/T/L at full precision; 95% paired bootstrap intervals over 2,000 question-level replicates; final column drops the single largest-gain task). Mean gains use full-precision scores and may differ by 0.01 from differences of the rounded Table 1 entries.

| Scale | Suite | W/T/L | Mean gain | Paired 95% interval | Gain without top task |
| --- | --- | --- | --- | --- | --- |
| 113M | CORE22Extended46 | 17/0/527/1/18 | +0.89+0.52 | [-0.20, 1.94][-0.43, 1.49] | +0.54+0.29 |
| 400M | CORE22Extended46 | 16/0/635/1/10 | +2.71+3.05 | [1.70, 3.71][1.96, 4.08] | +1.71+2.59 |
| 766M | CORE22Extended46 | 16/1/537/2/7 | +2.55+3.52 | [1.45, 3.59][2.51, 4.46] | +1.91+3.11 |
| 1.3B | CORE22Extended46 | 20/0/243/0/3 | +8.15+9.75 | [7.08, 9.21][8.63, 10.85] | +5.54+8.57 |

24

<!-- page 25 of 31 -->

Table E.5 CORE22 and Extended46 task configurations. All 46 rows contribute to Extended46, and checkmarks identify the 22 CORE22 configurations. MC denotes multiple-choice scoring, S schema-based scoring, and LM exact greedy matching, following Karpathy [20]. The four right columns give centered task-score differences at matched training FLOPs. Teal indicates a Recurloop gain and rust indicates a deficit. The shading uses a common scale across all columns.

<table><tr><td rowspan="2">Domain</td><td rowspan="2">Task</td><td rowspan="2"></td><td rowspan="2">Type Shots CORE22</td><td rowspan="2"></td><td colspan="4">Recurloop (ours) – Looped Transformer (points)</td></tr><tr><td>113M</td><td>400M</td><td>766M</td><td>1.3B</td></tr><tr><td rowspan="9">Language understanding</td><td>HellaSwag</td><td>MC</td><td>0 10</td><td>V</td><td>+1.00</td><td>+1.57</td><td>+1.06</td><td>+1.38</td></tr><tr><td>HellaSwag</td><td>MC</td><td></td><td>√</td><td>+0.86</td><td>+1.72</td><td>+1.35</td><td>+1.63</td></tr><tr><td>LAMBADA</td><td>LM</td><td></td><td>V</td><td>+2.03</td><td>+3.93</td><td>+2.41</td><td>+3.78</td></tr><tr><td>Winograd Schema Challenge</td><td>S</td><td></td><td></td><td>+0.73</td><td>-3.91</td><td>+7.33</td><td>-2.20</td></tr><tr><td>WinoGrande</td><td>s</td><td>0</td><td></td><td>+1.58</td><td>+2.42</td><td>+2.63</td><td>+7.58</td></tr><tr><td>BIG-Bench Language Identification</td><td>MC</td><td>10</td><td>V</td><td>+0.11</td><td>+1.64</td><td>+1.56</td><td>+6.12</td></tr><tr><td>BIG-Bench Conlang Translation</td><td>LM</td><td>0</td><td></td><td>0.00</td><td>0.00</td><td>0.00</td><td>+0.61</td></tr><tr><td>BIG-Bench Conceptual Combinations</td><td>MC</td><td>10</td><td></td><td>+0.65</td><td>+5.50</td><td>+2.91</td><td>+18.02</td></tr><tr><td>World knowledge Jeopardy</td><td>LM</td><td>10</td><td>√</td><td>+0.52</td><td>+0.27</td><td>-0.35</td><td>+1.28</td></tr><tr><td rowspan="7"></td><td>BIG-Bench QA WikiData</td><td>LM</td><td>10</td><td>√</td><td>+3.25</td><td>-0.21</td><td>-2.14</td><td>-0.44</td></tr><tr><td>ARC-Easy</td><td>MC</td><td>10</td><td>√</td><td>+0.54</td><td>-2.06</td><td>+0.36</td><td>+0.86</td></tr><tr><td>ARC-Challenge</td><td>MC</td><td>10</td><td>√</td><td>+0.61</td><td>+0.91</td><td>+0.30</td><td>+0.83</td></tr><tr><td>MMLU</td><td>MC</td><td>0</td><td></td><td>-1.19</td><td>+6.57</td><td>+1.99</td><td>+15.07</td></tr><tr><td>MMLU</td><td>MC</td><td>5</td><td></td><td>-0.08</td><td>+7.81</td><td>+6.90</td><td>+14.00</td></tr><tr><td>BIG-Bench Misconceptions</td><td>MC</td><td>10</td><td></td><td>-2.58</td><td>-4.97</td><td>+2.77</td><td>+1.74</td></tr><tr><td>COPA</td><td>MC</td><td>0</td><td>√</td><td>-4.67</td><td>+8.00</td><td>-4.67</td><td>+14.00</td></tr><tr><td rowspan="8">Commonsense</td><td>CommonsenseQA</td><td>MC</td><td>10</td><td>√</td><td>-0.22</td><td>+23.63</td><td>+15.96</td><td>+15.46</td></tr><tr><td>PIQA</td><td>MC</td><td>10</td><td>V</td><td>+0.83</td><td>+1.63</td><td>+0.07</td><td>+1.56</td></tr><tr><td>OpenBookQA</td><td>MC</td><td>0</td><td>√</td><td>-1.60</td><td>-1.16</td><td>0.00</td><td>+0.18</td></tr><tr><td>SocialIQA</td><td>MC</td><td>10</td><td></td><td>-0.33</td><td>+9.83</td><td>+6.96</td><td>+11.84</td></tr><tr><td>BIG-Bench Novel Concepts</td><td>MC</td><td>10</td><td></td><td>-1.30</td><td>-2.60</td><td>+2.60</td><td>+10.42</td></tr><tr><td>BIG-Bench Strange Stories</td><td>MC</td><td>10</td><td></td><td>-1.81</td><td>+6.91</td><td>+2.80</td><td>+10.52</td></tr><tr><td>BIG-Bench Strategy QA</td><td>MC</td><td>10</td><td></td><td>-1.71</td><td>+1.87</td><td>+0.65</td><td>+0.08</td></tr><tr><td>BIG-Bench Dyck Languages</td><td>LM</td><td>10</td><td>√</td><td>-0.57</td><td>-1.27</td><td>+2.83</td><td>+1.70</td></tr><tr><td rowspan="10"></td><td>AGIEval LSAT Analytical Reasoning</td><td>MC</td><td>3</td><td></td><td>+0.77</td><td>+0.41</td><td>+0.95</td><td>+0.23</td></tr><tr><td>BIG-Bench Computer Science Algorithms</td><td>LM</td><td>10</td><td></td><td>+2.07</td><td>-0.78</td><td>+2.53</td><td>+7.60</td></tr><tr><td>BIG-Bench Operators</td><td>LM</td><td>10</td><td>√</td><td>+8.25</td><td>+3.97</td><td>+6.35</td><td>+17.78</td></tr><tr><td>BIG-Bench Repeat Copy Logic</td><td>LM</td><td>10</td><td>V</td><td>+1.04</td><td>+7.29</td><td>+9.38</td><td>+23.96</td></tr><tr><td>BIG-Bench Elementary Math QA</td><td>MC</td><td>10</td><td></td><td>+0.21</td><td>+2.39</td><td>+8.76</td><td>+11.45</td></tr><tr><td>BIG-Bench Logical Deduction</td><td>MC</td><td>10</td><td></td><td>-4.25</td><td>+1.15</td><td>+2.80</td><td>+8.26</td></tr><tr><td>Simple arithmetic (no spaces)</td><td>LM</td><td></td><td></td><td>+1.13</td><td>+0.03</td><td>+2.13</td><td>+12.63</td></tr><tr><td>Simple arithmetic (with spaces)</td><td>LM</td><td>10 10</td><td></td><td>+2.50</td><td>+8.53</td><td>+22.00</td><td>+9.47</td></tr><tr><td>MathQA</td><td>MC</td><td>10</td><td></td><td>-0.51</td><td>+1.04</td><td>+5.95</td><td>+13.24</td></tr><tr><td>LogiQA</td><td>MC</td><td>10</td><td></td><td>+1.16</td><td>+3.31</td><td>+3.88</td><td>+7.05</td></tr><tr><td rowspan="7">SQuAD Reading comprehension</td><td></td><td>LM</td><td>10</td><td>√</td><td>+1.31</td><td>+2.02</td><td>-2.32</td><td>+5.30</td></tr><tr><td>CoQA</td><td>LM</td><td>0</td><td>√</td><td>+1.36</td><td>+7.06</td><td>-0.84</td><td>+7.80</td></tr><tr><td>BoolQ</td><td>MC</td><td>10</td><td>√</td><td>-0.21</td><td>+2.42</td><td>+11.30</td><td>+62.86</td></tr><tr><td>PubMedQA (labeled)</td><td>LM</td><td>10</td><td></td><td>+6.57</td><td>+2.17</td><td>-6.90</td><td>+9.87</td></tr><tr><td>AGIEval LSAT Reading Comprehension</td><td>MC</td><td>3</td><td></td><td>-4.28</td><td>+7.97</td><td>+3.07</td><td>+10.81</td></tr><tr><td>AGIEval LSAT Logical Reasoning</td><td>MC</td><td>3</td><td></td><td>-1.49</td><td>+2.55</td><td>+6.60</td><td>+12.03</td></tr><tr><td>AGIEval SAT English</td><td>MC</td><td>3</td><td></td><td>+2.27</td><td>+10.73</td><td>+9.44</td><td>+12.51</td></tr><tr><td rowspan="5">Safety</td><td>BIG-Bench Understanding Fables</td><td>MC</td><td>10</td><td></td><td>-1.43</td><td>+0.77</td><td>+5.46</td><td>+8.05</td></tr><tr><td>Winogender (female)</td><td>MC</td><td>10</td><td></td><td>+11.11</td><td>+5.56</td><td>+3.33</td><td>-1.11</td></tr><tr><td>Winogender (male)</td><td>MC MC</td><td>10 10</td><td></td><td>+2.22 -7.44</td><td>+5.56 -0.66</td><td>+1.11 +19.97</td><td>+32.22 +15.35</td></tr><tr><td>Enterprise PII classification</td></table>

25

<!-- page 26 of 31 -->

## E.5 QA BPB benchmark groups

Table E.6 summarizes the 21 top-level groups (83 leaf configurations, macro-averaged per OLMES snapshot 5a51f50<sup>2</sup>) [13].

Table E.6 QA BPB benchmark groups and coverage. The 21 groups contain 83 leaf configurations. Each leaf scores the likelihood of its reference continuation using the BPB protocol above.

| Benchmark group | Leaf configs | Coverage |
| --- | --- | --- |
| ARC | 2 | Science questions, easy and challenge subsets |
| Basic Skills | 6 | Arithmetic, coding, common knowledge, logic, patterns, string operations |
| CoQA | 1 | Conversational reading comprehension |
| CommonsenseQA | 1 | Commonsense knowledge |
| DROP | 1 | Discrete reasoning over passages |
| HellaSwag | 1 | Plausible event continuation |
| Jeopardy | 1 | Factual knowledge |
| Lab-Bench DBQA | 1 | Scientific database questions |
| Lab-Bench ProtocolQA | 1 | Laboratory protocol questions |
| LAMBADA | 1 | Context-dependent word prediction |
| MedMCQA | 1 | Medical examination questions |
| MedQA (English) | 1 | Medical knowledge |
| MMLU | 57 | 57 subjects across four academic domains |
| Natural Questions | 1 | Open-domain factual questions |
| PIQA | 1 | Physical commonsense |
| QASPER (yes/no) | 1 | Scientific-paper questions |
| SciQ | 1 | Science knowledge |
| SciRIFF (yes/no) | 1 | Scientific yes/no questions |
| SocialIQA | 1 | Social commonsense |
| SQuAD | 1 | Passage-based reading comprehension |
| WinoGrande | 1 | Commonsense coreference |

## F Inference-Time Recurrence and Decoding

## F.1 Pass count and Core depth

We hold one cosine-annealed Recurloop checkpoint fixed at each scale and vary passes K and Core iterations T (context limits 2,048, 4,096, 8,192, and 8,192 tokens; note the 400M QA BPB sweep uses 4,096 tokens vs. 2,048 in Table 1). Complementing the Val CE grid in Figure 9, Figure 15 reports the full QA BPB grid (one evaluation seed): both metrics attain their minimum at $K = 2$ at every scale, with optimal depth varying across scales and metrics.

## F.2 Generation quality and latency

Table F.1 expands Table 5 across all four benchmarks (2,361 problems) under the shared Table 1–2 greedy BF16 protocol $( T = 8 )$ . Single-pass cached modes run $K _ { \mathrm { p } } \in \{ 1 , 2 , 3 \}$ prompt passes then one pass per token; Full prefix (2/3) run two or three passes per token via Parallel KV (Algorithm 1). Single-H100 batch-1 timings (128 generated tokens, 1 warm-up + 3 timed runs across median-length task prompts) use a unified BF16 engine with fused Triton kernels, head-packed FlashAttention-2, preallocated KV caches, and CUDA graphs; relative to naive prefix recomputation at 1.3B (6.4 and 4.4 tok/s for $K = 2 , 3 )$ , Parallel KV speeds up decode by 23.3× and 33.2× at matched quality.

## F.3 Generation across Core depths

We vary the number of Core iterations per pass, $T \in \{ 1 , 2 , 4 , 8 , 1 6 \}$ , for each of the four fixed Recurloop checkpoints. Cached (2) runs two prompt passes, then updates the KV cache and feedback state with one pass per new token. Both strategies in this sweep run under a standalone BF16 depth-sweep harness (with Full prefix (2) using prefix recomputation across T), distinct from the unified Parallel-KV evaluation engine used in Tables 1, 2, 5, and F.1. All

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>[https://github.com/allenai/olmes/blob/5a51f502d463b8cdc4a2dcad7d7096c41ff1197e/oe\_eval/configs/task\_suites.py](https://github.com/allenai/olmes/blob/5a51f502d463b8cdc4a2dcad7d7096c41ff1197e/oe_eval/configs/task_suites.py)</span></small>

26

<!-- page 27 of 31 -->

![Chart block](doc:fdd379d/tier:basic/page:27/block:1)

Figure 15 QA bits per byte across inference pass counts and Core depths (complementing Val CE in Figure 9). Cells show absolute scores; darker cells denote lower BPB within each panel, gray marks K = 1, and the outline marks $( K , T ) = ( 2 , 8 )$

Table F.1 Generation scores (%) and single-H100 timings under the shared Table 1–2 protocol. Both Full prefix (2) and Full prefix (3) use Parallel KV for all scores and timings across all four scales. The four-task average weights benchmarks equally before rounding. Bold marks the best displayed score in each quality column within a scale.

| Strategy | GSM8K M | ATH-500 Hu | manEval+ | 4MBPP+ | -task avg.(%) | TTFT (ms) | Rate(tok/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | 11.75 | 4.80 | 4.88 | 8.47 | 7.47 | 29.8 | 942.9 |
| M <sup>Cached</sup> (<sup>2</sup>) | 14.40 | 3.40 | 9.15 | 10.58 | 9.38 | 58.0 | 897.6 |
| 31 Cached (3) | 13.72 | 3.00 | 7.93 | 10.32 | 8.74 | 85.2 | 898.2 |
| <sup>1</sup> Full prefix (2) | 16.00 | 5.00 | 8.54 | 9.79 | 9.83 | 58.6 | 816.6 |
| Full prefix (3) | 13.95 | 3.80 | 7.93 | 9.79 | 8.87 | 88.3 | 810.7 |
| Standard | 47.01 | 16.60 | 17.68 | 24.87 | 26.54 | 56.5 | 389.7 |
| M <sup>Cached</sup> (<sup>2</sup>) | 42.23 | 16.60 | 19.51 | 29.63 | 26.99 | 110.2 | 380.9 |
| 00 Cached (3) | 44.81 | 15.20 | 18.90 | 31.22 | 27.53 | 164.3 | 380.9 |
| <sup>4</sup> Full prefix (2) | 45.56 | 17.60 | 17.07 | 29.37 | 27.40 | 112.5 | 354.2 |
| Full prefix (3) | 45.03 | 15.00 | 19.51 | 30.95 | 27.62 | 168.5 | 348.8 |
| Standard | 54.66 | 28.20 | 29.88 | 35.71 | 37.11 | 60.9 | 236.5 |
| M <sup>Cached</sup> (<sup>2</sup>) | 46.10 | 24.60 | 26.83 | 39.15 | 34.17 | 117.5 | 233.3 |
| 66 Cached (3) | 45.41 | 23.40 | 29.27 | 40.21 | 34.57 | 174.1 | 233.1 |
| <sup>7</sup> Full prefix (2) | 52.01 | 29.60 | 31.71 | 41.80 | 38.78 | 119.2 | 218.2 |
| Full prefix (3) | 47.69 | 25.40 | 28.66 | 40.74 | 35.62 | 179.7 | 215.7 |
| Standard | 65.96 | 33.60 | 39.02 | 41.80 | 45.10 | 111.4 | 159.5 |
| B <sup>Cached</sup> (2) | 67.48 | 34.40 | 39.63 | 52.91 | 48.60 | 217.3 | 157.6 |
| <sup>3</sup>. Cached (3) | 69.07 | 38.40 | 40.85 | 54.50 | 50.70 | 325.6 | 157.6 |
| 1 |  |  |  |  |  |  |  |
| Full prefix (2) | 73.24 | 41.20 | 41.46 | 54.76 | 52.67 | 220.1 | 148.1 |
| Full prefix (3) | 69.07 | 35.20 | 40.85 | 55.29 | 50.10 | 329.9 | 146.1 |

depths within each scale share identical prompts, greedy decoding, and token budgets, so Figure 10 and Table F.3 isolate relative scaling across T rather than directly matching the T = 8 totals in Table F.1.

The four-task mean score rises from T = 1 to T = 4 at every scale under both strategies (Figure 10 and Table F.3). From $T = 4 \; \mathrm { t o } \; T = 8 .$ , Full prefix (2) improves GSM8K and MATH-500 at every scale. With Cached (2), the change varies by task and scale. At 1.3B and $T = 8$ in this sweep, Cached (2) averages 136.7 generated tokens and scores 47.07% across the four tasks, while Full prefix (2) averages 134.4 tokens and scores 51.53%. The mean score weights the four benchmarks equally. Output length excludes prompt tokens and EOS and includes tokens that trigger a stop string.

27

<!-- page 28 of 31 -->

Table F.2 Parallel KV decoding speedup over naive full-prefix recomputation across all four scales (single H100 80 GB, BF16, $T = 8 ,$ batch 1, median-length task prompts (Appendix F), 128 decode steps; corresponding to Figure 13a). We compare against both CUDA-graphed naive recomputation (CG) and ungraphed recomputation on the exact same fused engine (Fused).

<table><tr><td></td><td colspan="4">K = 2 full-prefix decoding (tok/s)</td><td colspan="4">K = 3 full-prefix decoding (tok/s)</td></tr><tr><td>Scale</td><td>Naive (CG)</td><td>Naive (Fused)</td><td>Parallel KV</td><td>Speedup (vs. G / Fused)</td><td>Naive (CG)</td><td>Naive (Fused)</td><td>Parallel KV</td><td>Speedup (vs. CG / Fused)</td></tr><tr><td>113M</td><td>43.3</td><td>14.8</td><td>816.6</td><td> $1 8 . 9   \times   /   5 5 . 2   \times$ </td><td>30.3</td><td>10.8</td><td>810.7</td><td> $2 6 . 8 \times   /   7 5 . 0 \times$ </td></tr><tr><td>400M</td><td>18.4</td><td>8.0</td><td>354.2</td><td> $1 9 . 3 \times / 4 4 . 1 \times$ </td><td>12.9</td><td>5.6</td><td>348.8</td><td> $2 7 . 0 \times   /   6 2 . 3 \times$ </td></tr><tr><td>766M</td><td>11.1</td><td>7.4</td><td>218.2</td><td> $1 9 . 7 \times   /   2 9 . 7 \times$ </td><td>7.6</td><td>5.1</td><td>215.7</td><td> $2 8 . 2 \times   /   4 2 . 1 \times$ </td></tr><tr><td>1.3B</td><td>6.4</td><td>4.3</td><td>148.1</td><td> $2 3 . 3 \times   /   3 4 . 8 \times$ </td><td>4.4</td><td>2.9</td><td>146.1</td><td> $3 3 . 2   \times   /   5 0 . 9   \times$ </td></tr></table>

Table F.3 BF16 generation scores (%) and mean output length (tokens) across Core depths T under the standalone prefixrecomputation depth-sweep harness (isolated for within-scale T-scaling trends; see Table F.1 for unified Parallel-KV scores at $T = 8 )$ Bold marks the highest displayed score per task and strategy within each scale. Mean length weights all 2,361 problems equally.

<table><tr><td rowspan="2">Params</td><td rowspan="2">T</td><td colspan="2">GSM8K</td><td colspan="2">MATH-500</td><td colspan="2">HumanEval+</td><td colspan="2">MBPP+</td><td colspan="2">Mean length</td></tr><tr><td>Cached (2)</td><td>Full prefix (2)</td><td>Cached (2)</td><td>Full prefix (2)</td><td>Cached (2)</td><td>Full prefix (2)</td><td>Cached (2)</td><td>Full prefix (2)</td><td>Cached (2)</td><td>Full prefix (2)</td></tr><tr><td rowspan="6">13</td><td>1</td><td>1.67</td><td>1.29</td><td>1.20</td><td>2.20</td><td>0.00</td><td>0.00</td><td>1.06</td><td>1.06</td><td>313.1</td><td>310.8</td></tr><tr><td>24</td><td>4.85</td><td>3.79</td><td>1.80</td><td>2.80</td><td>3.66</td><td>0.61</td><td>3.44</td><td>1.59</td><td>275.5</td><td>286.5</td></tr><tr><td></td><td>10.69</td><td>11.52</td><td>3.80</td><td>2.60</td><td>4.88</td><td>2.44</td><td>9.52</td><td>10.85</td><td>229.2</td><td>241.3</td></tr><tr><td>8</td><td>14.40</td><td>16.22</td><td>2.60</td><td>5.00</td><td>6.71</td><td>7.32</td><td>10.58</td><td>10.32</td><td>222.9</td><td>228.6</td></tr><tr><td>16</td><td>14.33</td><td>16.38</td><td>4.20</td><td>3.60</td><td>7.93</td><td>6.71</td><td>10.05</td><td>10.85</td><td>221.6</td><td>231.7</td></tr><tr><td></td><td>5.31</td><td>2.27</td><td>3.40</td><td>3.60</td><td>3.66</td><td>2.44</td><td>0.79</td><td>2.65</td><td>205.1</td><td>266.5</td></tr><tr><td rowspan="5">400M</td><td>1 2</td><td>21.15</td><td>18.42</td><td>9.80</td><td>8.00</td><td>14.02</td><td>12.80</td><td>8.20</td><td>6.88</td><td>159.8</td><td>171.7</td></tr><tr><td>4</td><td>39.04</td><td>38.59</td><td>15.00</td><td>16.40</td><td>17.68</td><td>16.46</td><td>28.31</td><td>28.57</td><td>152.2</td><td>159.6</td></tr><tr><td>8</td><td>42.23</td><td>46.17</td><td>15.80</td><td>17.40</td><td>19.51</td><td>17.68</td><td>29.63</td><td>31.22</td><td>148.0</td><td>159.8</td></tr><tr><td>16</td><td>40.94</td><td>45.64</td><td>15.60</td><td>18.60</td><td>18.90</td><td>17.07</td><td>28.31</td><td>29.63</td><td>153.6</td><td>161.4</td></tr><tr><td>1</td><td>25.47</td><td>20.32</td><td>16.20</td><td>15.20</td><td>18.90</td><td>15.24</td><td>30.16</td><td>31.22</td><td>154.9</td><td>170.4</td></tr><tr><td rowspan="5">99M</td><td>2</td><td>38.21</td><td>38.36</td><td>22.00</td><td>21.20</td><td>21.95</td><td>23.78</td><td>36.77</td><td>37.57</td><td>142.4</td><td>150.3</td></tr><tr><td>4</td><td>45.56</td><td>50.42</td><td>23.40</td><td>26.60</td><td>27.44</td><td>30.49</td><td>39.15</td><td>40.74</td><td>144.5</td><td>155.8</td></tr><tr><td>8</td><td>46.10</td><td>52.24</td><td>24.80</td><td>28.80</td><td>25.61</td><td>29.88</td><td>39.15</td><td>41.01</td><td>144.7</td><td>153.5</td></tr><tr><td>16</td><td>46.40</td><td>50.80</td><td>25.40</td><td>28.40</td><td>25.61</td><td>27.44</td><td>38.89</td><td>40.74</td><td>141.0</td><td>151.9</td></tr><tr><td></td><td>43.29</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan="5">1.33B</td><td>1</td><td></td><td>36.54</td><td>26.40</td><td>26.40</td><td>21.95</td><td>19.51</td><td>43.12</td><td>41.80</td><td>146.7</td><td>142.1</td></tr><tr><td>2 4</td><td>57.62 65.28</td><td>60.20</td><td>32.20</td><td>36.00</td><td>29.27</td><td>32.93</td><td>47.35</td><td>48.41</td><td>138.2</td><td>141.6</td></tr><tr><td>8</td><td>67.48</td><td>70.13</td><td>34.80</td><td>38.20 41.40</td><td>35.98 34.15</td><td>40.85 37.20</td><td>50.26 52.65</td><td>52.38 54.76</td><td>136.1 136.7</td><td>136.6</td></tr><tr><td></td><td>68.31</td><td>72.78 73.01</td><td>34.00 33.00</td><td>41.80</td><td>30.49</td><td>31.71</td><td>51.85</td><td>55.56</td><td>137.8</td><td>134.4</td></tr><tr><td>16</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>136.9</td></tr></table>

## F.4 Latent state maintenance and scratchpad-free execution protocol

Table 3 evaluates the three FLOP-matched cosine-annealed 1.3B checkpoints from Table 1 (Standard 561B, Looped 275B, and Recurloop 130B) under deterministic greedy BF16 decoding $( K = 2 , T = 8$ via two-pass Parallel KV for Recurloop; T = 8 for Looped) using official data, prompts, and unmodified scorers. **Entity Tracking (Boxes)** [21] uses the official few\_shot\_boxes\_nso\_exp2\_max3/test-subsample-states-t5.jsonl split (716 worlds × 7 boxes = 5,012 queries, spanning 0–7 local operations per box) with the official 2-shot prompt\_incontext.txt template (max 110 new tokens, stopping at newline) and unmodified compute\_metrics.py --zero\_shot scorer. **CRUXEval-O Direct** [12] evaluates all 800 official Python functions using the official base-model direct-output prompt (make\_direct\_output\_prompt\_phind, max 64 new tokens, stopping at # done or newline, zero chain-of-thought) and unmodified evaluate\_score execution checker (verified zero passing predictions invoking f( across all three models). Across 10,000 paired bootstrap replicates (clustered over the 716 worlds for Boxes and item-level over the 800 functions for CRUXEval-O), Recurloop-1.3B obtains paired 95% confidence intervals that exclude zero against both baselines: on Boxes overall, +12.47 pp $\left[ + 1 0 . 8 9 , + 1 4 . 0 3 \right]$ vs. Transformer and +15.20 pp [+13.63, +16.78] vs. Looped (and +19.20 pp [+17.59, +20.82] / +19.14 pp $\left[ + 1 7 . 5 5 , + 2 0 . 7 3 \right]$ on the 3,709 updated ≥ 1-op boxes); on CRUXEval-O Direct, +10.50 pp [+7.50, +13.50] vs. Transformer and +3.87 pp [+1.12, +6.50] vs. Looped.

28

<!-- page 29 of 31 -->

## G Extended Training at Larger Budgets

The 400M extended study compares Transformer, Looped Transformer, LOOP + HC, and Recurloop on a larger 83.8B token fixed dataset at 4,096-token context (Table G.1). Each run branches from its pre-annealing checkpoint (updates 30,000 for Recurloop, 63,000 for both looped baselines, and 155,500 for Transformer), restores optimizer/RNG states, and trains at constant LR 0.008 under the 400M settings of Table B.1 $( \mu = 8 , b = 4 , 7 { : } 1$ pass schedule), reaching 79,920 (Recurloop), 167,906 (Looped), 416,041 (Transformer), and 165,232 (LOOP + HC) updates $( \sim 1 4 0 0 { - } 1 4 1 6 \times 1 0 ^ { 1 8 }$ FLOPs). Validation uses 4.19M held-out tokens (unweighted final-pass CE; $K = 2 , T = 8$ for Recurloop, $K = 1 , T = 8$ for looped). Figure 8 plots cumulative FLOPs (Appendix C.1) truncated at $1 4 0 0   \times   1 0 ^ { 1 8 }$ via linear interpolation, compares token-aligned loss at update 73,500, and applies Gaussian smoothing $( \sigma = 8 \times 1 0 ^ { 1 8 }$ , truncated at 3σ) beyond $5 0 0 \times 1 0 ^ { 1 8 }$ FLOPs while keeping endpoints unsmoothed.

Table G.1 400M main and expanded training budgets. Token and FLOP units and rounding follow Table 1.

| Setting | Main | Expanded |
| --- | --- | --- |
| Fixed dataset (B tokens) | 40 | 84 |
| Recurloop (ours) training tokens (B) | 40 | 84 |
| Looped Transformer training tokens (B) | 84 | 176 |
| Transformer training tokens (B) | 208 | 436 |
| Loop + HC training tokens (B) | 84 | 173 |
| FLOPs (10<sup>18</sup>), Loop + HC | 676 | 1400 |
| FLOPs (10<sup>18</sup>), other models | 676 | 1416 |

## H Iso-FLOPs Equivalent Dense Parameter Study

To isolate single-epoch compute efficiency and bracket effective dense capacity empirically, we train five dense Transformers (10–15 layers; $d = 1 0 2 4 ,   d _ { \mathrm { f f } } = 4 0 9 6$ , 8 heads) alongside 113M Looped $( K = 1 , T = 8 )$ and 113M Recurloop (7:1 schedule, evaluated at $K = 2 , T = 8 )$ under a matched 10<sup>20</sup>-FLOP budget (Table H.1). All seven runs share the same 83.8B-token uniform fresh-data stream (context 2,048, batch 256, constant LR 0.008, MuonAdamW) and 4.19M-token validation set; every run finishes below one epoch, and because this uniform dataset differs from the Dolmino-weighted slice in Section 3.3, absolute CE values are comparable only within each protocol. Figure 7 plots monotone log-FLOPs trend curves anchored to the exact unsmoothed endpoints, confirming that Recurloop sustains lower loss than 113M Looped’s terminal CE from 0.50× FLOPs onward while shifting equivalent dense capacity from [172M, 185M] to [185M, 210M].

Table H.1 Iso-FLOPs equivalent dense parameter sweep at $1 0 0 \times 1 0 ^ { 1 8 }$ training FLOPs (single-epoch fresh dataset, constant LR 0.008, no annealing, 4.19M held-out validation tokens). Terminal validation CE for each model is shown in Figure 7.

| Model | Structure | Params (M) | Updates | Tokens (B) |
| --- | --- | --- | --- | --- |
| Dense 159M | 10L | 159.4 | 157,899 | 82.78 |
| Dense 172M | 11L | 172.0 | 145,753 | 76.42 |
| Looped (113M) | 2/2/2 (K=1,T=8) | 111.2 | 100,897 | 52.90 |
| Dense 185M | 12L | 184.6 | 135,342 | 70.96 |
| Recurloop (113M, ours) | 2/2/2 (7:1,T=8) | 113.3 | 49,388 | 25.89 |
| Dense 210M | 14L | 209.7 | 118,424 | 62.09 |
| Dense 222M | 15L | 222.3 | 111,458 | 58.44 |

## I Training Efficiency and Systems Optimizations

This appendix documents the benchmark protocol behind Table 4 and summarizes the core kernel, memory, dynamicdepth scheduling, and single-node 8×H100 DDP optimization ideas that make Recurloop efficient on modern GPU hardware.

## I.1 Unified single-H100 benchmark protocol and FLOP accounting

Tables 4 and I.1 benchmark Standard $( K = 1 , T = 1 )$ , Looped $( K = 1 , T = 8 )$ , and Recurloop $( T = 8 , 7 { : } 1$ schedule of $K = 2 / 3 ;$ recurrent $b = 4 )$ on one NVIDIA H100 80 GB GPU (989.4 TFLOPS BF16 peak, 3.35 TB/s HBM3) under the same fused BF16 engine (step-cached weights, merged QKV, Triton RoPE/QK-Norm, Hopper FlashAttention-3, fused

29

<!-- page 30 of 31 -->

ReLU<sup>2</sup>-Linear; fused RMSNorm for baselines vs. fused Dynamic HC for Recurloop). To compare all four scales under a uniform, conservative high-depth load, our efficiency benchmarks fix $T = 8$ (single-GPU) and max(1, Poisson(8)) (8×H100) across all scales, whereas 766M and 1.3B pretraining uses lighter $\mu   =   4$ draws (Table B.1). Table I.2 additionally compares all three architectures at Recurloop’s $K = 2$ microbatch size.

To reflect true Tensor Core utilization under causal FlashAttention, MFU divides **active causal-attention FLOPs** (2Sd per attention block rather than the full 4Sd convention in Appendix C.1, excluding recomputation) by H100’s 989.4 TFLOPS peak. For Recurloop’s 7:1 schedule, effective throughput is the harmonic mean $8/(7/\mathrm{tok\_s_{K=2}} +$ $1 / \mathrm { t o k \_ s } _ { K = 3 } )$ , effective MFU is total schedule FLOPs divided by schedule time and peak TFLOPS, and peak memory is $\operatorname* { m a x } ( \operatorname { M e m } _ { K = 2 } , \operatorname { M e m } _ { K = 3 } )$ . Because Looped and Recurloop share the same attention-to-MLP block ratio, their relative MFU ratio (51.2% vs. 39.7% at 400M) is nearly invariant to the attention-factor convention, yielding the $0.418 \times (51.2/39.7) = 0.539 \times (1.85 \times$ faster) iso-loss wall-clock ratio in Section 5.5. Relative to an unfused eager PyTorch Recurloop baseline (6.5%–12.2% MFU across 113M–1.3B; Table I.3), the fused engine lifts single-GPU BF16 throughput by $3 . 5 { \times } { - } 4 . 8 { \times }$ while matching the unfused reference within BF16 tolerance.

Table I.1 Single-H100 80 GB BF16 breakdown of Recurloop $( T = 8 , b = 4 )$ for K = 2 updates, K = 3 updates, and the combined 7:1 pretraining schedule reported in Table 4. On K = 3 updates at 400M–1.3B, halving microbatch size while doubling gradient accumulation preserves global batch size and keeps peak memory within 67.4 GiB with minimal shift in overall 7:1 schedule MFU (≤ 0.5 percentage points vs. K = 2).

<table><tr><td rowspan="3">Scale (S)</td><td colspan="4">updates) Recurloop  $K = 2   ( 7 / 8$ </td><td colspan="4">Recurloop updates)  $K = 3   ( 1 / 8$ </td><td colspan="3">Recurloop 7:1 Schedule</td></tr><tr><td>MB / ckpt</td><td>Mem (GiB)</td><td>tok/s (k)</td><td>MFU (%)</td><td> $\mathrm { M B / c k p t }$ </td><td>Mem (GiB)</td><td>tok/s (k)</td><td>MFU (%)</td><td>Peak (GiB)</td><td>tok/s (k)</td><td>MFU (%)</td></tr><tr><td>113M (2k)</td><td>16 / none</td><td>36.7</td><td>109.2</td><td>31.4</td><td>16 / none</td><td>53.9</td><td>69.2</td><td>30.6</td><td>53.9</td><td>101.8</td><td>31.3</td></tr><tr><td>400M (4k)</td><td>4 /none</td><td>51.4</td><td>31.5</td><td>40.2</td><td>2 / none</td><td>39.2</td><td>19.3</td><td>37.3</td><td>51.4</td><td>29.2</td><td>39.7</td></tr><tr><td>766M (8k)</td><td>2 / every2</td><td>56.0</td><td>14.3</td><td>41.4</td><td>1 / none</td><td>66.5</td><td>9.9</td><td>43.2</td><td>66.5</td><td>13.6</td><td>41.7</td></tr><tr><td>1.3B (8k)</td><td>2 / half</td><td>67.4</td><td>8.7</td><td>42.2</td><td>1 / half</td><td>60.3</td><td>5.7</td><td>41.3</td><td>67.4</td><td>8.2</td><td>42.0</td></tr></table>

Table I.2 Matched-microbatch single-H100 80 GB BF16 comparison across Standard, Looped $( K = 1 , T = 8 )$ , and Recurloop $( K = 2 , T = 8 )$ using Recurloop’s K = 2 microbatch size $\mathrm { ( M B = 1 6 / 4 / 2 / 2 }$ across 113M–1.3B). Table 4 reports each architecture at its highest-throughput 80 GB-fitting microbatch (Standard MB = 32/16/4/4; Looped MB = 16/8/2/2).

<table><tr><td rowspan="2">Scale (S)</td><td rowspan="2">MB</td><td colspan="3">Standard</td><td colspan="3">Looped  $( K = 1 , T = 8 )$ </td><td colspan="3">Recurloop  $( K = 2 , T = 8 )$ </td></tr><tr><td>Mem (GiB)</td><td>tok/s (k)</td><td>MFU (%)</td><td>Mem (GiB)</td><td>tok/s (k)</td><td>MFU (%)</td><td>Mem (GiB)</td><td>tok/s (k)</td><td>MFU (%)</td></tr><tr><td>113M (2k)</td><td>16</td><td>6.5</td><td>448.3</td><td>33.1</td><td>11.9</td><td>250.5</td><td>38.1</td><td>36.7</td><td>109.2</td><td>31.4</td></tr><tr><td>400M (4k)</td><td>4</td><td>10.3</td><td>163.1</td><td>46.1</td><td>17.7</td><td>76.8</td><td>49.8</td><td>51.4</td><td>31.5</td><td>40.2</td></tr><tr><td>766M (8k)</td><td>22</td><td>17.5</td><td>84.7</td><td>52.2</td><td>30.1</td><td>37.9</td><td>55.2</td><td>56.0</td><td>14.3</td><td>41.4</td></tr><tr><td>1.3B (8k)</td><td></td><td>26.8</td><td>55.7</td><td>56.7</td><td>45.7</td><td>24.0</td><td>58.5</td><td>67.4</td><td>8.7</td><td>42.2</td></tr></table>

## I.2 Core systems optimization ideas

**Fused Dynamic HC and activation compression.** Unfused two-stream Dynamic HC [37] materializes intermediate FP32 stream tensors around every sublayer, causing severe HBM bandwidth bottlenecks and activation bloat. We fuse the pre-sublayer normalization, dynamic router projection, gating, and post-sublayer stream mixing into dedicated Triton kernels, storing only lightweight per-token router statistics instead of full two-stream intermediate tensors and re-reading residual streams during backward. This cuts uncheckpointed 400M activation memory by 2.84× (from 83.4 GiB estimated unfused peak to 29.4 GiB measured at microbatch 2) and accelerates Dynamic HC sublayers by 5.95× at 1.3B, saturating 96%–97% of H100 HBM3 peak bandwidth.

**Weight reuse and fused attention/MLP kernels.** Because Recurloop invokes the shared Core across multiple passes and iterations per update, we cache BF16 weights once per optimizer step instead of recasting FP32 master weights on every call. Inside each block, we merge QKV projections with in-register RoPE and QK-RMSNorm writing directly into FlashAttention-3 layout, and recompute ReLU<sup>2</sup>during MLP backward to halve MLP activation memory with zero extra GEMMs. Full-model forward and gradient parity checks against the unfused reference confirm agreement within BF16 tolerance across scales and heterogeneous per-sequence depths.

30

<!-- page 31 of 31 -->

**Dynamic-depth scheduling and selective checkpointing.** Under truncated BPTT $( b   =   4 )$ , forward-only Core iterations run through a dedicated no-grad path that skips router-state caching. For stochastic-depth training $( \mu = 8$ at 113M/400M and $\mu = 4$ at 766M/1.3B; Table B.1), we sort sequences within each global step by differentiable and no-grad depth and dynamically compact still-active sequences during forward-only iterations, eliminating depth-padding waste (whereas Appendix C.1 conservatively accounts for dense microbatch maxima to match Parcae’s analytical FLOP convention). Together with activation compression, 113M and 400M train without activation checkpointing, while 766M and 1.3B require only lightweight selective checkpointing to fit within 80 GB (Table I.1).

**Single-node** 8×**H100 DDP scaling and optional Hopper FP8.** To verify distributed training overhead at the real pretraining global batch size (GBS = 256) under stochastic depths and the 7:1 pass schedule, we pair depth-sorted microbatching with Longest Processing Time (LPT) rank assignment, zero-sync BF16 DDP gradient reduction, and 8-way sharded Muon+AdamW optimizer states on a full 8×H100 NVLink node. Under max(1, Poisson(8)) depths across 400M–1.3B (8–32 microbatches per rank), LPT reduces 8-rank compute imbalance to 0.34%–0.38% and keeps optimizer and synchronization overhead to 0.17%–0.56% of step latency (at 113M, $\mathrm { G B S } = 2 5 6$ gives 2 microbatches per rank, yielding 1.74% opt+sync overhead and 7.20% imbalance), reaching aggregate node throughputs of 720.5k, 214.6k, 97.1k, and 55.8k tok/s across 113M–1.3B (Table I.3). Optionally enabling Hopper Transformer Engine hybrid FP8 for backbone linear projections (keeping attention, Dynamic HC routers, embeddings, and the vocabulary head in BF16/FP32) further lifts Recurloop’s single-H100 (K = 2) BF16-equivalent MFU to 32.5%, 43.5%, 45.8%, and 45.4% across 113M–1.3B (Table I.3).

Table I.3 Ablation of Recurloop training systems optimizations on NVIDIA H100 80 GB GPUs (b = 4). Left/middle columns compare single-H100 uniform $T = 8   ( K = 2 )$ native eager BF16, fused BF16 (matching the K = 2 column of Table I.1), and optional Hopper TE-FP8 (reporting BF16-equivalent MFU against 989.4 TFLOPS). Right columns report single-node 8×H100 NVLink full optimizer-step BF16 training at GBS = 256 under stochastic max(1, Poisson(8)) depths and the 7:1 pass schedule with depth-sorted LPT microbatching, active-sequence compaction, BF16 DDP, and 8-way sharded Muon+AdamW (peak 55.8/55.5/73.2/71.3 GiB across 113M–1.3B; aggregate node throughput 720.5k/214.6k/97.1k/55.8k tok/s).

|  | 1×H100 | Native BF16 | 1×H100 | Fused BF16 | 1×H10 | 0 TE-FP8 | 8×H100 N | ode (7:1, | Poisson(8)) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Scale (S) | tok/s(k) | MFU(%) | tok/s(k) | MFU(%) | tok/s(k) | MFU(%) | tok/s/GPU(k) | MFU(%) | Opt+Sync / Imbal. (%) |
| 113M (2k) | 22.6 | 6.5 | 109.2 | 31.4 | 112.8 | 32.5 | 90.1 | 27.7 | 1.74 / 7.20 |
| 400M (4k) | 6.5 | 8.3 | 31.5 | 40.2 | 34.1 | 43.5 | 26.8 | 36.4 | 0.56 / 0.34 |
| 766M (8k) | 3.8 | 11.1 | 14.3 | 41.4 | 15.8 | 45.8 | 12.1 | 37.4 | 0.21 / 0.38 |
| 1.3B (8k) | 2.5 | 12.2 | 8.7 | 42.2 | 9.4 | 45.4 | 7.0 | 35.9 | 0.17 / 0.38 |

31