<!-- page 1 of 35 -->

arXiv:2602.10743v2 [cs.LG] 10 Jun 2026

# Kalman Linear Attention: Parallel Bayesian Filtering For Efficient Language Modelling and State Tracking

**Vaisakh Shaj Cameron Barker Aidan Scannell Andras Szecsenyi Elliot J. Crowley Amos Storkey**

University of Edinburgh, United Kingdom

## Abstract

State-space language models such as Mamba and gated linear attention (GLA) offer linearcomplexity, parallelisable alternatives to transformers, but their linear state updates limit expressivity and robust state tracking. We close this gap from a probabilistic angle, casting sequence mixing as exact Bayesian filtering with the Kalman filter as the core primitive. Classical Kalman filters give principled state and uncertainty estimates but are viewed as inherently sequential; we show that reparameterising them in information form turns their updates into an associative scan - so the per-token recurrent update is non-linear (a Möbius/precision recursion) yet remains temporally parallel. The resulting Kalman Linear Attention (KLA) layer is a drop-in sequence mixer that performs time-parallel probabilistic inference, carries an explicit belief-state uncertainty, and is strictly more expressive than GLA-style linear updates at the same computational cost. This expressivity translates directly into stronger state tracking: KLA solves permutation-composition $( A _ { 5 } )$ tasks that linear SSMs and attention cannot, while stay ing scan-parallel. As a drop-in primitive it also matches or improves on modern SSMs and GLAs across synthetic token-manipulation and zero-shot commonsense benchmarks, and is among the first stacked Bayesian-filtering primitives trained at the billion-token scale.

## 1. Introduction

Scaling sequence modelling beyond quadratic attention (Vaswani et al., 2017) is a central goal in large language

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">rd</span></small>

Table 1. High-level comparison of sequence-mixing primitives. KLA combines the efficiency of SSMs with nonlinear (Möbius) updates and explicit belief-state uncertainty.

|  | Softmax Attention | SSMs / GLA | KLA |
| --- | --- | --- | --- |
| Expressivity | Nonlinear | Linear | Fractional lin. (Möbius) |
| Training eff. | O(T<sup>2</sup>) | O(T) | O(T) |
| Inference eff. | O(T) | O(1) | O(1) |
| Seq. uncertainty | ✗ | ✗ | ✓ |
| Parallel training | ✓ | ✓ | ✓ |

and foundation model research.<sup>1</sup> This has motivated interest in RNN-like architectures that support linear-time sequence modelling with efficient parallel training. Recent state-space models (SSMs), including S4/S5 (Gu et al., 2021; Smith et al., 2022), Mamba (Gu & Dao, 2023; Dao & Gu, 2024), and their successors, achieve this with O(log T) depth, O(T) work, and linear or sublinear memory. This is essential for handling long contexts, on-device deployment and energy efficiency.

Despite their efficiency, adoption of SSMs is not as widespread as attention-based transformers. Recent work reinterprets modern SSMs and linear RNNs, including Mamba, as gated variants of linear attention (GLA) (Yang et al., 2023), where performance largely depends on how gates are defined. In all of these, the underlying hidden state updates are linear or affine, which limits their expressivity compared to softmax attention, whose normalisation induces nonlinear interactions between tokens. Furthermore, none of these represent state uncertainty explicitly. This contrasts with longstanding probabilistic linear state-space formalisms whose Kalman-filter updates carry explicit state uncertainty and update it through nonlinear precision recursions.

In this paper, we ask: Can we overcome the linear update constraints common to current GLA models to develop a state-space block that efficiently implements exact Kalman filter updates?

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Correspondence to: Vaisakh Shaj &lt;vaisakhs.shaj@gmail.com&gt;.</span></small>

We introduce **Kalman Linear Attention (KLA)**, which formulates sequence modelling as a Bayesian filtering problem. KLA models two sources of uncertainty: process noise, which captures uncertainty in state evolution, and

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Proceedings of the 43 International Conference on Machine Learning, Seoul, South Korea. PMLR 306, 2026. Copyright 2026 by the author(s).</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Code: [github.com/vaisakh-shaj/kalman-linear-attention](https://github.com/vaisakh-shaj/kalman-linear-attention)</span></small>

1

<!-- page 2 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

![Chart block](doc:fd54116/tier:basic/page:2/block:2)

Downstream scaling: pure GPT vs. hybrids

![Chart block](doc:fd54116/tier:basic/page:2/block:4)

Figure 1. (a) Expressivity. Minimum number of blocks required to solve the $A _ { 5 }$ (alternating group on 5 elements) permutationcomposition task (Merrill et al., 2024). KLA’s fractional-linear (Möbius) updates fall between a fully nonlinear RNN and linear SSMs/transformers, solving the task at constant depth (1–2 blocks) where linear SSMs/attention require depth growing with sequence length, while remaining parallel-trainable. (b) Downstream scaling. Zero-shot accuracy (averaged over eight commonsense benchmarks) of softmax-attention GPT vs. GPT+SSM hybrids at 45M and 180M parameters. Replacing a single final attention layer with KLA (GPT+KLA) gives the strongest complement to attention.

observation noise, which captures uncertainty in the information provided by each input token. Crucially, this uncertainty is not merely an output: it directly controls how new information is gated in state spaces.

At first glance, such Bayesian updates seem inherently sequential. Our key insight is that the information form of the Kalman filter admits a fractional-linear / Möbius associative structure that can be implemented using parallel scan-based algorithms, despite its nonlinear update computation. This allows Kalman-style updates to achieve the same O(log T) parallel depth as models such as Mamba. The result is the **KLA** layer: a drop-in replacement for standard SSM or attention layers.

It is not enough to implement a new primitive without establishing that the extra expressiveness provides a benefit. We study the suitability of this continuous-state probabilistic model for discrete language modelling both theoretically and empirically, demonstrating important gains.

**Contributions.** Our contributions are as follows:

**C1 Associative reparameterisation of Kalman filtering:** we reparameterise the diagonal linear-Gaussian filter in information form, showing the precision recursion is a Möbius (fractional-linear) map that composes associatively, enabling parallel prefix scans.

**C2 Nonlinear gating from uncertainty:** the precisionratio gates are history-dependent and nonlinear, going beyond linear/affine SSM and gated linear-attention updates while preserving linear-time scan structure.

**C3 Kalman Linear Attention layer:** we introduce KLA, a

drop-in sequence mixer for modern language-modelling pipelines that produces explicit belief-state uncertainty.

**C4 Scaling and empirical validation:** our scan-based implementation scales efficiently with sequence length and matches or outperforms modern SSMs and GLAs on state-tracking, associative recall, and zero-shot commonsense reasoning, and is among the first stacked Bayesian filters pretrained at the billion-token scale.

**Conflict of Interest Disclosure.** The authors declare no financial or other conflicts of interest; this is purely academic work.

## 2. Related Work

**Attention as filtering.** The idea that intelligent systems must filter information predates modern self-attention: in cognitive science, early theories framed attention as a mechanism that suppresses irrelevant signals and routes task-relevant ones under limited processing capacity (Broadbent, 1957; Treisman, 1969; Deutsch & Deutsch, 1963; Nielsen & Garcia, 2009). The core theme across these views is that attention allocates scarce processing by selecting what matters in context.

In modern language models, transformer self-attention can be viewed as a form of context-based filtering (Vaswani et al., 2017). Tokens compete via similarity and the softmax suppresses most inputs whilst allowing a small subset to dominate the update. But this selection is exemplar-based: it requires retaining and comparing against all past keys/values rather than compressing them into a fixed-size state, incurring $\mathcal { O } ( T ^ { 2 } )$ cost at long context lengths.

2

<!-- page 3 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

**Bayesian filtering and precision-control as attention.** Bayesian filters perform filtering as posterior inference: prior beliefs are updated with new observations weighted by their precision (inverse variance), so more reliable observations exert greater influence whilst unreliable evidence is downweighted. This yields a principled, interpretable gating mechanism where selection follows from uncertainty propagation.

Precision-weighted prediction errors have also been proposed as a computational account of attention in neuroscience and predictive coding (Rao & Ballard, 1999; Feldman & Friston, 2010). In this view, attention modulation is based upon confidence in sensory signals as opposed to deterministic reweighting. We adopt this view and show that Bayesian filters can be integrated into modern sequence modelling.

**Sequence models as test-time in-context online learners.** Concurrently, recent sub-quadratic mixers have been unified as online learners that solve a per-token regularised regression in closed form, a view first articulated for SSMs by Longhorn (Liu et al., 2025; Wang et al., 2025) and extended in linear-attention and delta-rule variants (Yang et al., 2023; 2024; Hatamizadeh et al., 2026); we situate KLA within this view in Section 4.2 (with the full template in Section 4.3), where its posterior-mean update emerges as a gated RNN update with an adaptive learning rate from filtering. The closest layers to KLA, MesaNet (von Oswald et al., 2025) and Gated KalmaNet (Peng et al., 2026), solve a regularised least-squares objective much like ours, but (i) assume a static, deterministic latent state - no transition dynamics, unlike a Bayesian filter - and (ii) require expensive iterative solvers (conjugate gradient and Chebyshev, respectively). KLA instead retains a transition and process noise, giving a closedform, scan-parallel fractional-linear (Möbius) posterior-mean update (Theorems 1 and 2) that needs neither a steady-state assumption nor an inner solver. More broadly, KLA shows that exact Bayesian filtering is itself scan-parallelisable, with no approximations, steady-state assumptions, or test-time solvers. Unlike recent mixers, it moreover admits a strictly more expressive Möbius update, which translates into measurable gains on state tracking and common-sense reasoning (Figure 1 and Table 4).

**Temporal parallelisation of Bayesian filters.** Särkkä & García-Fernández (2020) pioneered temporal parallelisation of Bayesian filtering and smoothing using prefix-sum algorithms, requiring specialised parameterisations to ensure associativity. To achieve associativity, they construct it by lifting each filtering step into a 5-tuple augmented representation, in the linear case. We show that no such augmentation is needed: Kalman updates in the information form are already Möbius maps, so precision composes by $2 \times 2$ matrix multiplication, a minimal, GPU-friendly structure (Theorems 1 and 2). Beyond parallelisation, we integrate these proba-

bilistic primitives into learnable neural sequence models for language, where token-dependent observation likelihoods and dynamics are learned from data rather than specified a priori.

**Deep Kalman filters and probabilistic state-space models.** Kalman filtering (Kalman, 1960) has a long history in RL, control, and world modelling (Haarnoja et al., 2017; Watter et al., 2015; Hafner et al., 2019; 2020; Shaj Kumar et al., 2023). Deep Kalman filters embed linear-Gaussian SSMs in neural networks, trained by exact or variational inference (Krishnan et al., 2015; 2017; Karl et al., 2017; Fraccaro et al., 2016; Becker et al., 2019; Shaj et al., 2021), but their recurrent update limits scalability to long contexts. Recent deep-RL work pairs deterministic SSM backbones with Kalman-style dynamics via Särkkä’s temporal parallelisation (Becker et al., 2024), or replaces them with parallelised Kalman layers for uncertainty under partial observability (Luis et al., 2024). In contrast, we adopt KLA as a standalone, closed-form probabilistic primitive for language modelling, competing directly with modern SSM/GLA mixers without an extra deterministic scaffold. Crucially, whereas these prior approaches typically employ a single Kalman layer, we hierarchically stack KLA across many lay ers, training deep multi-layer Bayesian-filtering architectures for language modelling at the billion-token scale.

## 3. Background and Preliminaries

Modern language models can be abstracted as the composition of two functions (Alonso et al., 2025): a shared representation (compression) map $f ( \cdot ; \theta )$ and a task-specific head g. Given a prompt $x _ { 1 : T }$ of sequence length T, the backbone (the pretrained model) produces a compact latent representation $z _ { 1 : T } = f ( x _ { 1 : T } ; \theta )$ that captures structure in the language; the head then maps $z _ { 1 : T }$ to outputs $y _ { 1 : T } \left( \mathbf { e . g . } \right.$ ., next-token prediction, tagging, regression). Concrete parameterisations for f balance expressivity with computational tractability: transformers use softmax attention as the core primitive, whereas state-space models (SSMs) such as Mamba adopt structured recurrence with linear complexity.

**Deterministic state-space models (SSMs) and Mamba.** Popular SSMs such as Mamba originate from structured statespace models (Gu et al., 2021). Building on their diagonal simplification (Gupta et al., 2022), a linear SSM maps a scalar input signal $x ( t )$ to an output $y ( t )$ through a latent state $\boldsymbol { h } ( t ) \in \mathbb { R } ^ { \tilde { N } }$

$$
h ^ { \prime } ( t ) = \mathbf { A } h ( t ) + \mathbf { B } x ( t ) , \qquad y ( t ) = \mathbf { C } h ( t ) ,\tag{1}
$$

with $x ( t ) , y ( t ) \in \mathbb { R } , \; \mathbf { A } = \operatorname { d i a g } ( a _ { 1 } , \ldots , a _ { N } ) , \; \mathbf { B } \in \mathbb { R } ^ { N }$ and $\mathbf { C } \in \mathbb { R } ^ { N }$ . After discretisation, one processes a $D -$ dimensional sequence $\mathbf { X } \in \mathbb { R } ^ { T \times D }$ by running D indepen-

3

<!-- page 4 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

dent copies of this recurrence, one per feature coordinate, or channel, each with its own scalar input x(t).

**Mamba (S6)** (Gu & Dao, 2023) makes this recurrence inputdependent (selective). For a single channel the update is

$$
\mathbf { h } _ { t } = \bar { \mathbf { a } } _ { t } \odot \mathbf { h } _ { t - 1 } + \bar { \mathbf { b } } _ { t } \thinspace x _ { t } , \qquad y _ { t } = \mathbf { c } _ { t } ^ { \top } \mathbf { h } _ { t } ,\tag{2}
$$

where $x _ { t } , y _ { t }   \in   \mathbb { R } ;$ this system can be applied independently to each feature channel of a D-dimensional sequence. Here $\mathbf { h } _ { t }   \in   \mathbb { R } ^ { N }$ is the latent state, $\bar { \mathbf { a } } _ { t } , \bar { \mathbf { b } } _ { t }   \in   \mathbb { R } ^ { N }$ are discretised diagonal dynamics, and $\mathbf { c } _ { t }   \in   \mathbb { R } ^ { N }$ is an input-dependent readout (the selective counterpart of C in Equation (1)). The key property is selectivity: all parameters $( \bar { \mathbf { a } } _ { t } , \bar { \mathbf { b } } _ { t } , \mathbf { c } _ { t } )$ are computed from the current input $x _ { t } ,$ allowing the model to selectively filter which information to retain or discard at each step, while preserving linear-time scanning. This input-dependent gating can be seen as a learned form of filtering; in Section 3 we formalise this intuition through Bayesian filtering with explicit uncertainty.

**State expansion.** The dimension N in Equation (2) is a design choice known as state expansion (Gupta et al., 2022; Poli et al., 2024; Yu & Erichson, 2025). With $N { = } 1$ , each feature channel maintains a single scalar recurrence and the state is $\mathbf { h } _ { t } \in \mathbb { R } ^ { D }$ . Setting N>1 equips every channel with N parallel memory slots, expanding the state to $\mathbf { H } _ { t } \in \mathbb { R } ^ { N \times D }$ Stacking the per-channel dynamics accordingly, we write $\bar { \mathbf { A } } _ { t } , \bar { \mathbf { B } } _ { t } \stackrel { \smallsmile } { \in } \mathbb { R } ^ { \hat { N \times D } }$ and $\mathbf { C } _ { t } \in \dot { \mathbb { R } ^ { 1 \times N } }$ . How the dynamics are allocated across these slots is itself an algorithmic decision: $\bar { \mathbf { A } } _ { t }$ and $\bar { \mathbf { B } } _ { t }$ may be distinct per slot or shared (tied) across channels, depending on the model variant. State expansion trades a larger memory footprint $( N { \times } D { \mathrm { ~ v s . ~ } } D )$ for richer per-channel recurrence histories, as each slot can capture a different effective time-scale.

**Attention from the SSM perspective.** Ignoring scaling constants, auto-regressive softmax self-attention computes

$$
\begin{array} { r } { \mathbf { Y } = \mathrm { s o f t m a x } ( \mathbf { Q } \mathbf { K } ^ { \top } + \mathbf { M } ) \mathbf { V } , } \end{array}\tag{3}
$$

where $\mathbf { Q } , \mathbf { K } , \mathbf { V } = \mathbf { X } \mathbf { W } _ { q } , \mathbf { X } \mathbf { W } _ { k } , \mathbf { X } \mathbf { W } _ { v }$ for $\mathbf { X } , \mathbf { Q } , \mathbf { K } , \mathbf { V } \in$ $\mathbb { R } ^ { T \times D } , \mathbf { \hat { W } } _ { q } , \mathbf { W } _ { k } , \mathbf { W } _ { v } \in \mathbb { R } ^ { D \times D }$ and $\mathbf { M } \in ( - \infty , 1 ) ^ { T \times T }$ is an auto-regressive mask.

Unlike the linear recurrence in Equation (2), softmax attention maintains a distinct memory of each $\mathbf { K } _ { t }$ and $\mathbf { V } _ { t } ,$ yielding $\mathcal { O } ( T ^ { 2 } )$ time and memory complexity.

By removing softmax we obtain Linear Attention $\begin{array} { r } { \mathbf { y } _ { t }   =   \mathbf { q } _ { t } \sum _ { i = 0 } ^ { t } \mathbf { k } _ { i } ^ { \top } \mathbf { v } _ { i } } \end{array}$ which permits an alternate recurrent form (Katharopoulos et al., 2020) that can be calculated in $\mathcal { O } ( T )$ time and $\mathcal { O } ( 1 )$ memory complexity, given by

$$
\mathbf { H } _ { t } = \mathbf { G } _ { t } \odot \mathbf { H } _ { t - 1 } + \mathbf { k } _ { t } ^ { \top } \mathbf { v } _ { t } \qquad \mathtt { a n d } \qquad \mathbf { y } _ { t } = \mathbf { q } _ { t } \mathbf { H } _ { t } .\tag{4}
$$

where $\mathbf { G } _ { t } \in \mathbb { R } ^ { N \times D }$ is an optional gating term.

Identifying $\mathbf { G } _ { t }   \equiv   \bar { \mathbf { A } } _ { t } ,   \mathbf { k } _ { t } ^ { \top }   \equiv   \bar { \mathbf { B } } _ { t }$ and $\mathbf { q } _ { t } \equiv \mathbf { C } _ { t }$ shows that GLA (Yang et al., 2023) matches Mamba when $\mathbf { W } _ { v } = \mathbf { I }$

**Gaussian state-space models and Bayesian filtering.** A classical probabilistic lens on sequential data is state estimation: we posit an (unobserved) latent state $\mathbf { z } _ { t } \; \in \; \mathbb { R } ^ { d }$ that evolves over time, and assume the observed sequence $\mathbf { o } _ { t } \in \mathbb { R } ^ { p }$ provides noisy evidence about that state. The goal of Bayesian filtering is to maintain the posterior belief $p ( \mathbf { z } _ { t } | \mathbf { o } _ { 1 : t } )$ online, recursively combining a dynamics prior (predict) with an observation likelihood (update).

When the dynamics and observations are linear with Gaussian noise, we obtain a linear-Gaussian state-space model:

$$
\mathbf { z } _ { t } = \mathbf { A } _ { t } \mathbf { z } _ { t - 1 } + \mathbf { w } _ { t } , \qquad \mathbf { w } _ { t } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { P } _ { t } ) ,\tag{5}
$$

$$
\mathbf { o } _ { t } = \mathbf { C } _ { t } \mathbf { z } _ { t } + \mathbf { v } _ { t } , \qquad \mathbf { v } _ { t } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { \Sigma } _ { t } ^ { \operatorname { o b s } } ) ,\tag{6}
$$

in which the filtering posterior remains Gaussian, $p ( \mathbf { z } _ { t } \mid$ $\mathbf { o } _ { 1 : t } ) = \mathcal { N } ( \pmb { \mu } _ { t } , \pmb { \Sigma } _ { t } )$ and can be computed in closed form via the Kalman filter (KF), which is optimal in the minimum mean-squared error (MMSE) sense under these assumptions.

**Control versus observation: two ways to read a token sequence.** This filtering view contrasts with the common “controlled dynamics” interpretation of deterministic mixers (e.g. SSM/CDE-style models) (Muca Cirone et al., 2024), where the input is an exogenous control driving the hidden state forward; Bayesian filtering instead treats it as noisy observations of a stochastic latent process. This swap, control versus observation, changes what is random and what computation is appropriate, forward simulation versus posterior inference (Figure 8). We adopt the filtering perspective throughout, yielding an attention-like mixer with explicit uncertainty propagation.

**Notational conventions.** We index token sequences by $t \; \in \; \{ 1 , \ldots , T \}$ . Bold uppercase terms denote matrices (or collections over time), lowercase denotes scalars, and boldface denotes vectors/sequences $( \mathbf { e . g . , ~ } \mathbf { x } _ { t } )$ In the diagonal (per-coordinate) parameterisation, we identify diagonal matrices with their diagonal terms and apply scalar recursions elementwise. An overbar denotes the discretised counterpart of a continuous-time parameter, $\mathbf { c . g . } \quad \bar { a } _ { t }$ is obtained by discretising a continuous-time decay parameter.

For completeness, Appendix C includes additional background material on related mathematical constructs such as Möbius (Fractional Linear) Transforms, the Information Form of Gaussian distributions, and Information Filters.

## 4. Method

We introduce Kalman Linear Attention (KLA) as a probabilis tic sequence mixer. Instead of deterministically updating a

4

<!-- page 5 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

![Image block](doc:fd54116/tier:basic/page:5/block:2)

Figure 2. From OU dynamics to parallel inference. (Top) Continuous-time OU prior. (Middle) Discrete linear-Gaussian SSM. (Bottom) Möbius scan for parallel posterior state estimation.

hidden state as in modern SSM mixers, KLA maintains a belief state over a latent representation, consisting of a posterior mean and an explicit uncertainty (precision/covariance). This probabilistic view turns sequence mixing into state estimation from noisy token evidence, and provides a principled mechanism for adaptivity and a gating mechanism derived from relative uncertainties of state and observation.

Our method is organised around two ideas. **(i) A probabilistic SSM view of sequence mixing.** We cast token processing as inference in a linear-Gaussian state-space model. Each token contributes a (noisy) observation $v _ { t }$ of the latent state through an observation operator $k _ { t } ,$ while the latent evolves under a continuous-time stochastic prior that we discretise for sequences.

**(ii) Parallelisable filtering via information form.** We address the main obstacle to using Bayesian filters as sequence mixers: classical filtering is recursive and appears inherently sequential. We show that by working in information form (precisions and natural parameters), the posterior updates acquire a parallelisation-friendly Möbius (fractional-linear) structure. This yields a scalable implementation of Bayesian sequence mixing with the computational profile of modern linear-time mixers, while preserving clear probabilistic semantics.

**Notation and scope.** Throughout this section, blue terms denote uncertainty-aware quantities absent in deterministic SSMs. For readability, the remainder of this section fixes the state-expansion factor to $N { = } 1$ and presents the diagonal (per-channel) Kalman filter, so that every recursion reduces to scalar (elementwise) operations. The state-expanded $( N { > } 1 )$ form - in which the state becomes a matrix $\mathbf { H } _ { t } \in \mathbb { R } ^ { N \times D } \textrm { - i s }$ given in Table 3 and Algorithm 1. We stress that this matrix arises solely from state expansion (parallel memory slots per channel) and is not a full covariance: KLA’s covariance/pre-cision remains diagonal throughout.<sup>2</sup>

## 4.1. Stochastic Dynamics and Token Likelihood

**Dynamics prior (predict step) via OU discretisation.** Modern SSM mixers (Gu et al., 2021; Smith et al., 2022) are often motivated from continuous-time dynamics and then discretised to operate on token sequences. In this view, a simple linear ODE yields a discrete-time recurrence in which the discretised decay $\bar { \mathbf { a } } _ { t }$ acts as a forget factor, and the step size $\Delta t$ controls the effective time scale. This provides an appealing interpretation of SSM channels as a spectrum of memories parameterised by their decay rates.

KLA adopts the same continuous-to-discrete modelling pipeline, but makes one conceptual change: we treat latent evolution as inherently uncertain. Concretely, we specify a continuous-time stochastic dynamics prior and discretise it exactly. We use an Ornstein-Uhlenbeck (OU) process as the prior because it is the canonical mean-reverting diffusion (and the continuous-time analogue of a stable AR(1)): it pre-serves exponential forgetting while introducing an explicit process-noise term that captures unmodelled variability and uncertainty in the latent dynamics. Under exact discretisation, the OU prior induces a Gaussian transition

$$
\mathbf { z } _ { t } \mid \mathbf { z } _ { t - 1 } \sim \mathcal { N } \big ( \bar { \mathbf { a } } _ { t } \odot \mathbf { z } _ { t - 1 } , \: \bar { \operatorname { p } } _ { t } \big ) ,\tag{7}
$$

$$
\bar { \mathbf { a } } _ { t } = e ^ { - \mathbf { a }   \Delta t } , \qquad \bar { \mathbf { p } } _ { t } = \frac { \mathbf { p } ^ { 2 } } { 2 \mathbf { a } } \odot \Big ( 1 - e ^ { - 2 \mathbf { a }   \Delta t } \Big ) ,\tag{8}
$$

where $\bar { \mathbf { a } } _ { t }$ denotes the decay and $\bar { \mathbf { p } } _ { t }$ the process-noise variance.

**Multi-channel specialisation.** Importantly, $\bar { \mathbf { p } } _ { t }$ is coupled to $\bar { \mathbf { a } } _ { t }$ by construction: the same decay and time-scale parameters a that control decay also determine how uncertainty accumulates between observations. This yields per-channel specialisation along two linked axes: memory decay and drift.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">ηt, µt</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">N 1</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">N 1</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">N×D</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>2</sup>KLA uses two equivalent state parameterisations related by the precision: are the per-channel ( = ) information- and moment-form means, and Ht, St ∈ Rtheir state-expanded ( > ) counterparts, related by t = t ⊙ t ( e ηt = t ⊙ µt). H Λ S i. .  λ The parallel scan runs in the information form H Algorithm 1); ( t, the moment form (S<sub>t</sub>, Table 3) is an equivalent representation used by the query readout. The explicit state-expanded recursions are given in Equations (22) and (23).</span></small>

5

<!-- page 6 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

Table 2. Notation alignment across attention, SSMs, and KLA. Precisions $( \mathbf { \lambda } , \mathbf { \Lambda } ^ { \mathrm { v } } , \mathbf { \Lambda } ^ { \mathrm { p } } )$ are inverse variances encoding confidence: higher precision means lower uncertainty.

<table><tr><td>Attention</td><td>Deterministic SSM / KLA (probabilistic) GLA</td><td></td></tr><tr><td>Query operator  $\mathbf { q } _ { t }$ </td><td>Output/readout map  $\mathbf { C } _ { t }$ </td><td>Query/readout opera- tor qt</td></tr><tr><td>Key operator  $\mathbf { k } _ { t }$ </td><td>Input to latent map  $\mathbf { b } _ { t }$ </td><td>Observation model/op- erator kt</td></tr><tr><td>Value  $\mathbf { v } _ { t }$ </td><td>Token input/control Noisy observation  $\mathbf { u } _ { t }$ </td><td> $\mathbf { v } _ { t }$ </td></tr><tr><td>Output  $\mathbf { y } _ { t }$ </td><td>Output  $\mathbf { y } _ { t }$ </td><td>Output  $\mathbf { y } _ { t }$ </td></tr><tr><td colspan="3">Hidden state (implicit in attention, explicit in SSMs/KLA):</td></tr><tr><td></td><td>Hidden state  $\mathbf { h } _ { t }$ </td><td>belief Posterior  $\mathcal { N } ( \pmb { \mu } _ { t } , \mathbf { \Lambda } _ { t } ^ { - 1 } )$  over zt</td></tr><tr><td></td><td>State decay  $\bar{\mathbf{a}}_{t}$   $e ^ { - \mathbf { a } ( t ) \Delta t }$ </td><td>State decay  $\begin{array} { r l } { \bar { \mathbf { a } } _ { t } } & { { } = } \end{array}$   $e ^ { - \mathbf { a } \Delta t }$ </td></tr><tr><td colspan="3">Uncertainty terms (explicit in KLA only):</td></tr><tr><td></td><td></td><td> $\mathbf { \Lambda } _ { t } ^ { \mathrm { v } }$  Value precision  $\lambda _ { t }$  State precision</td></tr><tr><td></td><td></td><td>Process noise  $\begin{array} { r l } { \bar { \bf p } _ { t } } & { { } = } \end{array}$   $\begin{array} { r } { \frac { \mathbf { p } ^ { 2 } } { 2 \mathbf { a } } \odot ( 1 - e ^ { - 2 \mathbf { a } \Delta t } ) } \end{array}$ </td></tr></table>

Different coordinates can learn different decay rates (shortvs. long-memory channels), and their process noise $\bar { \mathbf { p } } _ { t }$ sets how freely each channel can drift away from its predicted trajectory between tokens. This is different from Mamba, where the timescale/discretisation parameter is token-dependent and undertakes the role of selection/filtering at each timestep, whereas in our case selection/filtering is achieved purely via uncertainties without overloading $\Delta _ { t }$ with additional roles.

**Input token likelihood as noisy evidence (update step).** To connect this dynamics prior to input token sequences, we model each token as providing noisy evidence about the latent state:

$$
\mathbf { v } _ { t } \mid \mathbf { z } _ { t } \sim \mathcal { N } \big ( \mathbf { k } _ { t } \odot \mathbf { z } _ { t } ,   ( \Lambda _ { t } ^ { \mathrm { v } } ) ^ { - 1 } \big ) ,\tag{9}
$$

where $\mathbf { v } _ { t }$ is token-derived content, $\mathbf { k } _ { t }$ is an observation operator, and $\mathbf { \Lambda } _ { t } ^ { \mathrm { v } }$ is the value precision representing confidence in the token evidence. Combining Equation $( 7 )$ with Equation (9) yields a linear-Gaussian state-space model, and sequence mixing corresponds to posterior inference of the latent state given token evidence.

**Output readout as a query/task-conditioned projection of the belief state.** So far, $( \mathbf { k } _ { t } , \mathbf { v } _ { t } , \mathbf { \Lambda } _ { t } ^ { \mathrm { v } } )$ define how input token evidence updates the latent belief $p ( \mathbf { z } _ { t } | \mathbf { v } _ { 1 : t } )$ . A remaining design choice is how to use this belief to produce an output representation for downstream prediction. Deterministic SSM mixers typically apply a readout $\mathbf { y } _ { t } = \mathbf { C } _ { t } \odot \mathbf { h } _ { t }$ while transformers use a query to determine what information should be extracted from stored context. KLA adopts an analogous view: the query $\mathbf { q } _ { t }$ specifies what we want to

read out from the inferred belief state at time t. To make this explicit, we introduce a (linear-Gaussian) readout model

$$
\mathbf { y } _ { t } \mid \mathbf { z } _ { t } \; \sim \; \mathcal { N } \big ( \mathbf { q } _ { t } \odot \mathbf { z } _ { t } , \; ( \mathbf { \Lambda } _ { t } ^ { \operatorname { o u t } } ) ^ { - 1 } \big ) ,\tag{10}
$$

where $\mathbf { A } _ { t } ^ { \mathrm { o u t } }$ is an output precision (readout noise). In this work we take the deterministic-readout limit $\mathbf { \Lambda } _ { t } ^ { \mathrm { o u t } }   \rightarrow   \infty$ (equivalently, zero readout noise), so that the output is the posterior mean projection

$$
\mathbf { y } _ { t } \; = \; \mathbf { q } _ { t } \odot \mathbf { \mu } _ { t } ,\tag{11}
$$

which mirrors the role of a query-conditioned readout in attention and a $\mathbf { C } _ { t }$ -projection in SSMs. An intuitive analogy is accumulating beliefs over time via posterior inference through an input modality $\mathbf { v } _ { t }$ (say image sensors) via observation model $\mathbf { k } _ { t }$ and converting the latent beliefs to an output modality (say proprioceptive sensors) $\mathbf { y } _ { t }$ via query model $\mathbf { q } _ { t }$

**Gaussian SSM view of** $q = k = v$ **interactions.** We can summarise the attention-aligned probabilistic interpretation as a linear-Gaussian state-space model in which keys and values parameterise the likelihood (token evidence), while queries parameterise a readout applied after inference. Let $\mathbf { z } _ { t }$ denote the latent state and let $( \mathbf { k } _ { t } , \mathbf { v } _ { t } , \mathbf { \Lambda } _ { t } ^ { \mathrm { v } } )$ be token-dependent likelihood parameters produced from the input sequence. The generative model is:

**Prior**

$$
\mathbf { z } _ { t } \mid \mathbf { z } _ { t - 1 } \sim \mathcal { N } \big ( \bar { \mathbf { a } } _ { t } \odot \mathbf { z } _ { t - 1 } , \bar { \mathbf { p } } _ { t } \big ) ,
$$

**Evidence**

$$
\mathbf { v } _ { t } \mid \mathbf { z } _ { t } \sim \mathcal { N } \big ( \mathbf { k } _ { t } \odot \mathbf { z } _ { t } , \; ( \mathbf { \Lambda } _ { t } ^ { \operatorname { v } } ) ^ { - 1 } \big ) ,\tag{12}
$$

**Readout**

(13)

$$
\mathbf { y } _ { t } \mid \mathbf { z } _ { t } \sim \mathcal { N } \big ( \mathbf { q } _ { t } \odot \mathbf { z } _ { t } , \; ( \mathbf { \Lambda } _ { t } ^ { \operatorname { o u t } } ) ^ { - 1 } \big ) .\tag{14}
$$

In this view, $\mathbf { k } _ { t }$ specifies the observation geometry (how token evidence constrains the latent), $\mathbf { v } _ { t }$ is the observed token evidence, and $\mathbf { \Lambda } _ { t } ^ { \mathrm { v } }$ is its reliability (precision). The query $\mathbf { q } _ { t }$ instead specifies what component of the inferred latent state is exposed as the output.

## 4.2. Parallel Inference via Möbius and Affine Scans

A major obstacle to using Bayesian filters as sequence mixers is that classical filtering is recursive and thus appears inherently sequential. Our key observation is that, in information form, the updates admit a compositional structure that can be implemented with parallel scans.

**Information form.** We represent the Gaussian posterior by its precision and natural (canonical) parameter:

$$
p ( \mathbf { z } _ { t } \mid \mathbf { v } _ { 1 : t } ) = \mathcal { N } ( \mathbf { \mu } _ { t } , \mathbf { \lambda } _ { t } ^ { - 1 } ) , \qquad \mathbf { \eta } _ { t } : = \mathbf { \lambda } _ { t } \odot \mathbf { \mu } _ { t } .\tag{15}
$$

This parameterisation is convenient because, in linear-Gaussian models, incorporating token evidence corresponds to adding canonical parameters (precisions and information means), while the remaining “predict” transformation induced by the dynamics takes a structured form. As we show

6

<!-- page 7 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

next, these structured updates compose associatively across time, which is exactly what enables parallel prefix scans.

**Theorem 1** (Precision Update as a Möbius Transformation). Let $\lambda _ { t }$ be the posterior precision at time t in the diagonal linear-Gaussian model Equation (7)–Equation (9). Define $\phi _ { t } : = \mathbf { k } _ { t } ^ { 2 } \odot \Lambda _ { t } ^ { \mathrm { v } }$ Then the map $\lambda _ { t - 1 } \mapsto \lambda _ { t }$ is a linearfractional (Möbius) transform:

$$
\mathbf { \lambda } _ { t } = \mathbf { M } _ { t } ( \mathbf { \lambda } _ { t - 1 } ) = \frac { \mathbf { \alpha } _ { t } \odot \mathbf { \lambda } _ { t - 1 } + \mathbf { \beta } _ { t } } { \mathbf { \gamma } _ { t } \odot \mathbf { \lambda } _ { t - 1 } + \mathbf { \delta } _ { t } } ,\tag{16}
$$

$$
\mathbf { M } _ { t } = \left( \begin{matrix} { \mathbf { \alpha } _ { t } } & { \mathbf { \beta } _ { t } } \\ { \gamma _ { t } } & { \mathbf { \delta } _ { t } } \\ \end{matrix} \right) = \left( \begin{matrix} { 1 + \bar { \operatorname { p } } _ { t } \odot \phi _ { t } } & { \mathbf { \bar { a } } _ { t } ^ { 2 } \odot \phi _ { t } } \\ { \bar { \operatorname { p } } _ { t } } & { \mathbf { \bar { a } } _ { t } ^ { 2 } } \\ \end{matrix} \right) .\tag{17}
$$

**Interpretation: precision track as uncertainty-driven gating.** While Equation (16) is nonlinear in $\lambda _ { t - 1 }$ , it admits a simple “gate-like” rearrangement:

$$
\lambda _ { t } = \underbrace { ( \bar { \mathbf { a } } _ { t } ^ { 2 } + \bar { \mathrm { p } } _ { t } \odot \lambda _ { t - 1 } ) ^ { - 1 } \odot \lambda _ { t - 1 } } _ { ( \mathit { c o n f l d e n c e \: h i s t o r y } ) } \: + \: \underbrace { \phi _ { t } = \mathrm { k } _ { t } ^ { 2 } \odot \Lambda _ { t } ^ { \vee } } _ { ( \mathit { c o n f l d e n c e \: i n \: c u r r e n t \: t o k e r } }\tag{18}
$$

The shared denominator $\bar { \mathbf { a } } _ { t } ^ { 2 } + \bar { \mathbf { p } } _ { t } \odot \pmb { \lambda } _ { t - 1 }$ introduces history dependence: as accumulated precision grows, the model naturally becomes more selective about incorporating new evidence. We name its inverse $\rho _ { t } \mathrel { \mathop : } = 1 \oslash ( \bar { \mathbf { a } } _ { t } ^ { 2 } + \bar { \mathbf { p } } _ { t } \odot \lambda _ { t - 1 } )$ so the history term of Equation (18) is $\rho _ { t } \odot \lambda _ { t - 1 }$ . The same factor $\rho _ { t }$ reappears in the mean recursion below as the forget gate $\mathbf { f } _ { t } = \mathbf { \rho } _ { t } \odot \bar { \mathbf { a } } _ { t }$ (Theorem 2), tying the precision and mean tracks together and inducing the input/forget-gate behaviour of the mean update (Equation (19)).

**Corollary 1.1** (Precision Updates via Parallel Prefix Scan). Given $\lambda _ { 0 }$ and matrices $\{ \mathbf { M } _ { t } \} _ { t = 1 } ^ { T }$ from Theorem 1, the posterior precisions $\{ \pmb { \lambda } _ { t } \} _ { t = 1 } ^ { T }$ can be computed by a parallel prefix scan over $\{ \mathbf { M } _ { t } \}$ with $\mathcal { O } ( T )$ work and O(log T) depth.

**Theorem 2** (Mean Update as Affine Transformations). Let $\pmb { \eta } _ { t } : = \lambda _ { t } \odot \pmb { \mu } _ { t }$ be the posterior information mean and $\Lambda _ { t } ^ { \mathrm { v } }$ the value precision. Given the precision path $\{ \lambda _ { t } \}$ , the information mean evolves affinely:

$$
\mathbf { \eta } _ { t } = \underbrace { ( \mathbf { \bar { a } } _ { t } ^ { 2 } + \bar { \mathbf { \mathit { p } } } _ { t } \odot \mathbf { \lambda } _ { t - 1 } ) ^ { - 1 } \odot \mathbf { \bar { a } } _ { t } } _ { \mathbf { f } _ { t } \quad ( \mathit { h i s t o r y - d e p e n d e n t f o r g e t \: g a t e } ) } \odot \mathbf { \eta } _ { t - 1 } + \underbrace { \mathbf { k } _ { t } \odot \mathbf { \Lambda } _ { t } ^ { \vee } \odot \mathbf { v } _ { t } } _ { \mathit { t o k e n \: e v i d e n c e } } .\tag{19}
$$

**Corollary 2.1** (Mean Updates via Parallel Prefix Scan). The posterior information means $\{ \eta _ { t } \} _ { t = 1 } ^ { T }$ are computable via parallel prefix scan over the affine transformations in Theorem 2 in $\mathcal { O } ( T )$ work and O(log T) depth.

**Special cases:** Under deterministic $( \mathbf { p } _ { t } = 0 )$ and linear timeinvariant (LTI) settings, the KLA updates reduce to convolutions computable in $\mathcal { O } ( \log T )$ time via FFT (see Theorem 3 in the Appendix).

## 4.3. KLA as an In-Context Online Learner: A Precision-Weighted Least-Squares View

Recent sub-quadratic mixers are increasingly unified through an online-learning / fast-weight lens, first articulated for SSMs by Longhorn (Liu et al., 2025) and developed in followup linear-attention and delta-rule work (Schlag et al., 2021; Yang et al., 2023; 2024; Katharopoulos et al., 2020; Dao & Gu, 2024): each recurrent update is the closed-form minimiser of a per-token objective that trades a proximal term (stay close to the decayed memory) against $\mathrm { a } \hbar t$ term (absorb the current token evidence).

We can show that KLA’s equivalent moment-form recursion admits an online update that is a gated RNN update solving a local precision-weighted least-squares objective. Reading the information-mean recursion of Theorem 2 in moment coordinates, $\pmb { \mu } _ { t } = \pmb { \eta } _ { t } \oslash \pmb { \lambda } _ { t }$ , collapses the predict/update pair into this single gated recurrence - the diagonal/scalar instance of the KLA row of Table 3:

**Corollary 2.2** (Posterior-mean recursion as a gated RNN update). The moment-form posterior mean $\pmb { \mu } _ { t } = \pmb { \eta } _ { t } \oslash \lambda _ { t }$ of the information recursion in Theorem 2 satisfies the gated recurrence

$$
\mathbf { \mu } _ { t } = \bar { \mathbf { a } } _ { t } \odot \Bigl ( \mathbf { 1 - } \frac { \mathbf { k } _ { t } ^ { 2 } \odot \Lambda _ { t } ^ { \vee } } { \lambda _ { t } } \Bigr ) \odot \mathbf { \mu } _ { t - 1 } \: + \: \frac { \mathbf { k } _ { t } \odot \Lambda _ { t } ^ { \vee } \odot \mathbf { v } _ { t } } { \lambda _ { t } } ,\tag{20}
$$

the diagonal/scalar instance of the KLA state update in Table 3.

We prove Corollary 2.2 in Section D. Concretely, this gated update is the exact minimiser $\begin{array} { l } { \mathbf { \mu } _ { t } \; = \; \operatorname { a r g } \operatorname* { m i n } _ { \mathbf { \mu } } L _ { t } } \\ \end{array}$ of the precision-weighted least-squares objective

$$
L _ { t } ( \pmb { \mu } ) = \Lambda _ { t } ^ { \vee } \left\| \mathbf { v } _ { t } \mathbf { - k } _ { t } \odot \pmb { \mu } \right\| ^ { 2 } + \rho _ { t } \odot \lambda _ { t - 1 } \left\| \pmb { \mu } \mathbf { - \bar { a } } _ { t } \odot \pmb { \mu } _ { t - 1 } \right\| ^ { 2 } ,\tag{21}
$$

balancing a fit term (weighted by the observation precision $\mathbf { \Lambda } _ { t } ^ { \mathrm { v } } )$ against a proximal term anchoring $\mu$ to the propagated mean $\bar { \mathbf { a } } _ { t } \odot \mathbf { \mu } _ { t - 1 }$ with weight the prior precision $\lambda _ { t } ^ { \mathrm { p r i o r } } = \rho _ { t } \odot \lambda _ { t - 1 } \enspace .$ the history-dependent factor $\rho _ { t }$ of Equation (18), i.e. the prior-to-previous precision ratio. Table 3 places KLA in this template alongside representative delta-rule and gated mixers. KLA’s nonlinearity is supplied entirely by the process noise $\bar { \mathbf { p } } _ { t } ,$ which enters only through the state-dependent factor $\rho _ { t }$ of the Möbius precision recursion (Theorem 1). Fixing $\bar { \mathbf { p } } _ { t } = \mathbf { 0 }$ makes $\rho _ { t }$ constant and linearises the recursion, collapsing KLA to a fixed-forgetting linear recurrence. We isolate the effect of $\bar { \mathbf { p } } _ { t }$ in Section 5.6.

## 4.4. KLA as a Drop-in Probabilistic Sequence Mixer

In order to instantiate the above parallel Bayesian filter as a neural network layer, we parametrise the observation value and precision $( \mathbf { v } _ { t } , \mathbf { \Lambda } _ { t } ^ { \mathrm { v } } )$ as well as the observation and readout operators $( \mathbf { k } _ { t } , \mathbf { q } _ { t } )$ in terms of the layer input sequence

7

<!-- page 8 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

(a) KLA block.

![Image block](doc:fd54116/tier:basic/page:8/block:3)

(b) Importance of OU stochastic dynamics for filter stability.

Figure 3. (a) The KLA block follows Mamba’s fused-MLP design, with the Kalman filter as a drop-in mixer (full architecture in Section A). (b) Ablating the OU prior dynamics and discretisation (Section 4.1): OU discretisation improves accuracy and learning stability, especially for deeper models.

Table 3. Local online objectives and state updates across linear-attention mixers. Orange marks the forget gate (coefficient of $\mathbf { S } _ { t - 1 } )$ green the write gate (coefficient of $\mathbf { k } _ { t } \mathbf { v } _ { t } ^ { \top } )$ , and blue the quantities unique to KLA - the precision weights in the objective (the only precision-weighted least-squares in the table, as marked by the underbrace) and the Möbius recursion supplying $\mathbf { \Lambda } _ { t } .$ Subscript t denotes per-token learned quantities; symbols without subscript denote global parameters. KLA differs structurally by deriving its gating from a coupled recursion - the matrix-Möbius precision update of Theorem 1 (Equation (22)) - whose solution Λ<sub>t</sub> supplies the precision-ratio gain visible in both forget and write terms.

<table><tr><td>Method</td><td> $\mathcal { L } _ { t } ( \mathbf { S } )$  Local online objective</td><td>State update*</td><td>Gates from</td></tr><tr><td colspan="4">Correlation write into a (decayed) state</td></tr><tr><td>Linear Attn.</td><td> $\| \mathbf { S } - \mathbf { S } _ { t - 1 } \| _ { F } ^ { 2 } - 2 \langle \mathbf { S } ^ { \top } \mathbf { k } _ { t } , \mathbf { v } _ { t } \rangle$ </td><td> $\mathbf { S } _ { t } = \mathbf { S } _ { t - 1 } + \mathbf { k } _ { t } \mathbf { v } _ { t } ^ { \top }$ </td><td></td></tr><tr><td>Mamba-1 (S6)</td><td> $\| \mathbf { S } - \bar { \mathbf { A } } _ { t } \mathbf { S } _ { t - 1 } \| _ { F } ^ { 2 } - 2 \langle \mathbf { S } ^ { \top } \mathbf { k } _ { t } , \mathbf { v } _ { t } \rangle$ </td><td> $\mathbf { S } _ { t } = \bar { \mathbb { A } } _ { t } \mathbf { S } _ { t - 1 } + \mathbf { k } _ { t } \mathbf { v } _ { t } ^ { \top }$ </td><td> $\mathbf { A } , \bar { \mathbf { A } } _ { t }$ </td></tr><tr><td>Mamba-2</td><td> $\left\| \mathbf { S } - \alpha _ { t } \mathbf { S } _ { t - 1 } \right\| _ { F } ^ { 2 } - 2 \langle \mathbf { S } ^ { \top } \mathbf { k } _ { t } , \mathbf { v } _ { t } \rangle$ </td><td> $\mathbf { S } _ { t } = \alpha _ { t } \mathbf { S } _ { t - 1 } + \mathbf { k } _ { t } \mathbf { v } _ { t } ^ { \top }$ </td><td> $a , \alpha _ { t }$ </td></tr><tr><td colspan="4">Delta (residual) write</td></tr><tr><td>DeltaNet (Schlag et al., 2021)</td><td> $\begin{aligned} { \| \mathbf { S } - \mathbf { S } _ { t - 1 } \| _ { F } ^ { 2 } - 2 \langle \mathbf { S } ^ { \top } \mathbf { k } _ { t } , \: \beta _ { t } ( \mathbf { v } _ { t } - \mathbf { S } _ { t - 1 } ^ { \top } \mathbf { k } _ { t } ) \rangle } \\ \end{aligned}$ </td><td> $\mathbf { S } _ { t } = ( \mathrm { I } - \beta _ { t } \mathbf { k } _ { t } \mathbf { k } _ { t } ^ { \top } ) \mathbf { S } _ { t - 1 } + \beta _ { t } \mathbf { k } _ { t } \mathbf { v } _ { t } ^ { \top }$ </td><td> $\beta _ { t }$ </td></tr><tr><td>Gated DeltaNet</td><td> $\begin{array} { r } { \| \mathbf { S } - \alpha _ { t } \mathbf { S } _ { t - 1 } \| _ { F } ^ { 2 } - 2 \langle \mathbf { S } ^ { \top } \mathbf { k } _ { t } ,   \beta _ { t } ( \mathbf { v } _ { t } - ( \alpha _ { t } \mathbf { S } _ { t - 1 } ) ^ { \top } \mathbf { k } _ { t } ) \rangle } \end{array}$ </td><td> $\mathbf { S } _ { t } = \alpha _ { t } ( \mathbf { I } - \beta _ { t } \mathbf { k } _ { t } \mathbf { k } _ { t } ^ { \top } ) \mathbf { S } _ { t - 1 } + \beta _ { t } \mathbf { k } _ { t } \mathbf { v } _ { t } ^ { \top }$ </td><td> $\alpha _ { t } , \beta _ { t }$ </td></tr><tr><td>KDA (Team et al., 2025)</td><td> $\| \mathbf { S } - \mathbf { D } _ { t } \mathbf { S } _ { t - 1 } \| _ { F } ^ { 2 } - 2 \langle \mathbf { S } ^ { \top } \mathbf { k } _ { t } , \: \beta _ { t } ( \mathbf { v } _ { t } - ( \mathbf { D } _ { t } \mathbf { S } _ { t - 1 } ) ^ { \top } \mathbf { k } _ { t } ) \rangle$ </td><td> $\mathbf { S } _ { t } = ( \mathbf { I } - \beta _ { t } \mathbf { k } _ { t } \mathbf { k } _ { t } ^ { \top } ) \mathbf { D } _ { t } \mathbf { S } _ { t - 1 } + \beta _ { t } \mathbf { k } _ { t } \mathbf { v } _ { t } ^ { \top }$ </td><td> $\mathbf { D } _ { t } , \beta _ { t }$ </td></tr><tr><td>GDN-2 (Hatamizadeh et al., 2026) ∥S —</td><td> $\| \mathbf { D } _ { t } \mathbf { S } _ { t - 1 } \| _ { F } ^ { 2 } - 2 \langle \mathbf { S } ^ { \top } \mathbf { k } _ { t } , \: \mathbf { w } _ { t } \mathbf { v } _ { t } - ( \mathbf { D } _ { t } \mathbf { S } _ { t - 1 } ) ^ { \top } \mathbf { b } _ { t } \mathbf { k } _ { t } \rangle$ </td><td> $\mathbf { S } _ { t } = ( \mathbf { I } - \mathbf { k } _ { t } ( \mathbf { b } _ { t } \mathbf { k } _ { t } ) ^ { \top } ) \mathbf { D } _ { t } \mathbf { S } _ { t - 1 } + \mathbf { k } _ { t } ( \mathbf { w } _ { t } \mathbf { v } _ { t } ) ^ { \top }$ </td><td> $\mathbf { D } _ { t } , \mathbf { b } _ { t } , \mathbf { w } _ { t }$ </td></tr><tr><td colspan="4">Bayesian fltering write</td></tr><tr><td>KLA (Ours)</td><td> $\Lambda _ { _ t } ^ { \operatorname { p r i o r } } { \| { \bf S } - { \bf \bar { A } } { \bf S } _ { t - 1 } \| } _ { F } ^ { 2 } + \Lambda _ { _ t } ^ { \it { v } } { \| { \bf S } ^ { \top } { \bf k } _ { t } - { \bf v } _ { t } \| } _ { 2 } ^ { 2 }$ </td><td> $\mathbf { S } _ { t } = \bar { \mathbb { A } } \Big ( \mathbb { I } - \frac { \mathbf { k } _ { t } ^ { 2 } ( \Lambda _ { t } ^ { v } ) ^ { \top } } { \Lambda _ { t } } \Big ) \mathbf { S } _ { t - 1 } + \frac { \mathbf { k } _ { t } ( \Lambda _ { t } ^ { v } \mathbf { v } _ { t } ) ^ { \top } } { \Lambda _ { t } }$ </td><td> $\bar { \mathbf { A } } , \bar { \mathbf { P } } , \mathbf { \Lambda } _ { t } ^ { v } ,$  Möbius recursion  $( \Lambda _ { t } )$ </td></tr></table>

<sup>∗</sup>For two matrices A, B of equal shape we overload the fraction $\overline { { \mathbf { A } / \mathbf { B } } }$ to denote element-wise (Hadamard) division; products between vectors of equal dimension $( \mathtt { e . g . } \; \mathbf { b } _ { t } \mathbf { k } _ { t } , \mathbf { w } _ { t } \mathbf { v } _ { t } , \mathbf { \Lambda } _ { t } ^ { v } \mathbf { v } _ { t } )$ are element-wise. Vector outer products such as $\mathbf { k } _ { t } \mathbf { v } _ { t } ^ { \top }$ and $\mathbf { k } _ { t } ^ { 2 } ( \mathbf { \Lambda } _ { t } ^ { v } ) ^ { \top }$ form $d _ { k }   \times   d _ { v }$ matrices in the standard way.

$x _ { 1 : T }$ . The observation variance is parametrised such that it is positive. For the continuous stochastic prior (Section 4.1), we treat $\mathbf { a } _ { t }$ and $\mathbf { p } _ { t }$ as learnable, time-invariant parameters a and p, respectively, in contrast to Mamba where $\mathbf { a } _ { t }$ is token-dependent and time-varying.

The block architecture follows a fused MLP architecture as shown in Figure 3a. Following the Mamba design, we employ standard scaffolding components paired with the KLA sequence mixer: a 1D causal convolution with kernel size 4 and SiLU activation, along with residual connections and simple nonlinearities. See Figure 7 and Appendix A for more architecture and implementation details. We implement efficient Triton (Tillet et al., 2019) kernels for the Linear and Möbius parallel scan primitives; however, we do not fuse the whole block into a single kernel, which has been shown

to be necessary in order to minimise memory movement and achieve peak performance in other SSMs, especially for the backward pass. Additionally, the KLA posterior mean recurrence can be unrolled into an equivalent matrix multiplication with a lower-triangular “attention” matrix; we visualise this structure in Figure 10 (Appendix E).

## 4.5. Training Loss

We use two training losses. **(i) Posterior mean:** logits $\ell _ { t } =$ $g _ { \theta } ( \mathbf { y } _ { t } )$ are read out from the posterior mean $\mathbf { y } _ { t } = \mathbf { q } _ { t } \odot \mathbf { \mu } _ { t }$ and trained with cross-entropy. **(ii) Log marginal likelihood:** we minimise the negative log marginal likelihood of the output token under the latent posterior (a Monte-Carlo objective), which provides an additional training signal for the posterior variances; the equations and details are given in Appendix A.

8

<!-- page 9 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

## 5. Experiments

We evaluate KLA as a drop-in sequence mixer for language modelling. Although KLA is derived from continuous-time Gaussian filtering, our goal is pragmatic: to test whether a Bayesian filtering view of selection/attention can retain the efficiency and accuracy of modern deterministic mixers, while yielding interpretable uncertainty-driven gating behaviour, and, crucially, whether such a probabilistic primitive can be stacked into deep networks and trained at scale.

**Experimental questions.** We address four questions:

• **(Q1) Compute and scaling:** how does the parallel implementation of KLA scale with sequence length, and how does it compare to a recurrent (time-stepped) Kalman implementation in wall-clock and memory?

• **(Q2) Model quality as a single-block primitive:** as a drop-in mixer block, does KLA match or improve upon deterministic sub-quadratic alternatives (SSMs / linear attention) on controlled synthetic language-modelling tasks that probe core LM skills (long-range dependence, retrieval, and compression)?

• **(Q3) State-tracking expressivity:** does the fractionallinear structure induced by information-form filtering translate into stronger state-tracking capabilities (e.g., permutation composition) than linear SSM/attention baselines, while retaining scan-parallelisability?

• **(Q4) Stacking and scale:** can KLA be stacked into deep architectures and pretrained at the billion-token scale, matching attention and SSM/GLA backbones as a standalone mixer and complementing attention as a hybrid on zero-shot commonsense benchmarks?

Finally, we ablate architectural choices within the KLA block to isolate what enables stable deep stacking of a probabilistic primitive.

## 5.1. Baselines

We compare KLA against softmax attention and four recent state-of-the-art sub-quadratic mixers spanning the main architectural paradigms for efficient sequence modelling. **GPT** (Vaswani et al., 2017): a standard softmax-attention transformer, included as a strong $\mathcal { O } ( T ^ { 2 } )$ reference in the pretraining setting. (i) **Recurrent architectures. mL-STM** (Beck et al., 2024): a modern LSTM variant featuring multiplicative interactions between hidden states and inputs, exponential gating, and improved training parallelisation. (ii) **Structured state-space models. Mamba** (Gu & Dao, 2023): a widely used selective SSM with input-dependent state-transition matrices and gating, discussed in Section 3. **GDN** (Gated DeltaNet) (Yang et al., 2024): a delta-rule-based state-space model with selective gating for memory updates, combining principles from associative memory with modern

![Chart block](doc:fd54116/tier:basic/page:9/block:12)

Figure 4. Compute scaling of parallel KLA. Forward+backward (training) runtime vs. sequence length across the four KLA implementations: a naive recurrent (time-stepped) Kalman update, a Torch associative scan, a custom Triton associative-scan kernel, and a custom CUDA Möbius-scan kernel that avoids materialising expanded states in HBM. The scan-based variants match the O(log T) profile of modern SSM/GLA mixers; the recurrent baseline OOMs at long sequence lengths. The forward-only (prompt-processing) curve and full setup are in Appendix E.3.

SSM architectures and representing the current state of the art in SSM-based language modelling. (iii) **Linear attention. GLA** (Gated Linear Attention) (Yang et al., 2023): a linearattention variant that unifies several modern linear RNN/SSM formulations, including Mamba, under a common framework. Throughout, models are matched on parameter count and effective state size; full configurations are in Appendix G.

## 5.2. Compute Scaling of Parallel KLA

Scaling probabilistic primitives to long contexts while retaining efficient training parallelism remains comparatively underexplored, and competitive throughput is won not by asymptotics alone but by mathematical reparameterisation and hardware-aware programming acting in sync. To make this concrete, we benchmark four KLA implementations that progressively expose this interplay: (i) a naive recurrent (time-stepped) Kalman update; (ii) a mathematically parallel formulation via a Torch associative scan; (iii) a hardwareoptimised custom Triton associative-scan kernel; and (iv) a custom CUDA kernel that implements the Möbius scan directly with a fused scan that avoids materialising the expanded (lifted) states in HBM, keeping the recurrence in fast on-chip (SRAM) memory - the same kernel-fusion principle that underpins the selective-scan implementation of Mamba (Gu & Dao, 2023). The scan-based implementations scale efficiently with sequence length compared to the recurrent counterpart, confirming that information-form filtering admits the same scan-parallel O(log T) profile as modern SSM/GLA-style mixers. Crucially, the Torch scan captures only the reparameterisation, whereas the CUDA kernel adds the memory-traffic savings on top: at T=2048 - the longest sequence the recurrent baseline fits before running out of memory - the CUDA kernel is roughly 350× faster than the classic recurrent Kalman update, and this gap widens with T (the recurrent update OOMs at T=4096). At pre-training scale such per-step gains compound across billions of tokens

9

<!-- page 10 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

| Algorithm | Compre-ssion | Memori-zation | Context Recall | Noisy Recall | Fuzzy Recall | Selective Copy |
| --- | --- | --- | --- | --- | --- | --- |
| GDN | 65.53 | 99.93 | 99.94 | 99.95 | 37.04 | 90.30 |
| GLA | 49.45 | 99.99 | 73.60 | 85.24 | 18.22 | 82.41 |
| Mamba | 78.35 | 99.96 | 99.92 | 99.93 | 30.83 | 80.60 |
| mLSTM | 57.17 | 99.98 | 99.98 | 99.99 | 25.43 | 36.61 |
| KLA (Ours) | 85.03 | 98.87 | 99.95 | 99.93 | 45.70 | 90.67 |
| KLA+ (Ours) | 88.87 | 99.94 | 99.94 | 99.95 | 43.32 | 91.45 |

(a) MAD-Lab accuracy (%).

![Chart block](doc:fd54116/tier:basic/page:10/block:4)

(b) Posterior variance on Selective Copy.

Figure 5. KLA as a single-block primitive: quality and uncertainty. (a) Test accuracy (%, ↑) on the MAD synthetic-LM suite for GDN, GLA, Mamba, mLSTM, KLA, and probabilistic decoding KLA +; all methods are matched on parameter count and effective state size, with darker shading = higher accuracy. (b) Posterior variance on Selective Copy: variance decreases as evidence accumulates while sharp spikes align with copy-relevant tokens, an interpretable filtering/selection signal.

and thousands of optimisation steps into hours-to-days of saved GPU wall-clock, and correspondingly more efficient and sustainable use of expensive accelerator resources. The forward+backward (training) runtime curve is shown in Figure 4; the forward-only (prompt-processing) curve and full setup are in Appendix E.3.

## 5.3. KLA as a Single-Block Primitive on Synthetic Language Modelling

**MAD synthetic LM suite.** We evaluate KLA and the baselines as a single-block primitive on the MAD-Lab benchmark (Poli et al., 2024), a set of six synthetic tokenmanipulation tasks that test different LM skills (Table 7). We match parameter counts and effective state sizes and use a common encoder-decoder training protocol across all methods (dataset details in Appendix F; hyperparameters in Appendix G). Evaluating as a single block isolates the contribution of the update mechanism itself, free of confounds from depth or memory budget.

**Results.** Figure 5a shows that KLA is competitive across the suite and best-in-class precisely where selection under uncertainty is required: it attains the top score on Fuzzy Recall (45.7) and Selective Copy (90.7), the latter a task popularised by Mamba (Gu & Dao, 2023). Notably, whereas Mamba’s selectivity is driven by token-dependent, time-varying transition dynamics, KLA keeps its dynamics parameters (a, ∆, p) as time-invariant global parameters and instead derives selectivity from the uncertainty ratios of the Möbius precision recurrence (Equation (16)). On Compression - which measures how faithfully a model can reconstruct its context from a single final hidden-state vector - KLA (85.0) and KLA+ (88.9) lead all baselines, consistent with information-form filtering acting as a near least-squares-optimal context compressor. The one mild exception is pure Memorization (98.9 vs. ∼99.9 for the strongest baselines): we read this small gap as KLA favouring adaptive in-context filtering over rote stor-

age of a static key–value dictionary into weights, a sensible trade-off given its uncertainty-weighted inductive bias. Finally, probabilistic decoding (KLA+, marginalisation under the learned posterior) further improves Selective Copy and Compression and closes the Memorization gap, indicating that propagating the full predictive distribution - i.e. secondorder (variance) statistics - through the loss in a principled manner yields measurable gains and is a promising avenue for future research.

**Mechanistic behaviour: posterior uncertainty visualisations.** To characterise how KLA filters information, we visualise the posterior variance on Selective Copy (Figure 5b). Rather than claiming calibrated uncertainty estimation, we use it as a diagnostic of the model’s internal filtering dynamics. In Selective Copy, the posterior variance generally decreases over time as evidence accumulates, while sharp variance spikes align with copy-relevant positions, indicating timesteps where the model treats the input as especially informative for updating its belief.

**Long-context associative recall (MQAR).** As a stress test of the single-block primitive under heavy memory load, we evaluate on Multi-Query Associative Recall (MQAR) (Arora et al., 2023), which directly probes the capacity of a fixedsize recurrent state to store and retrieve many key-value associations. Following the Zoology benchmark, we adopt a considerably harder configuration than typically studied - sequence length T=2048 with vocabulary size V =256 - which directly probes the storage-capacity limits of fixed-size states. KLA consistently outperforms Mamba across all dimensions and substantially outperforms GLA (which fails to learn the task in this extreme setting), reaching near-perfect accuracy (> 95%) at dimension 256; GDN’s delta rule is stronger at the lowest dimensions, where it also operates with a larger effective state. We attribute KLA’s robustness to its Möbius precision updates (Equation (18)), which adaptively

10

<!-- page 11 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

![Chart block](doc:fd54116/tier:basic/page:11/block:2)

(a) Long-context MQAR accuracy vs. dimension.

![Chart block](doc:fd54116/tier:basic/page:11/block:4)

(b) Process-noise ablation on MAD tasks.

Figure 6. Single-block analyses of KLA. (a) Long-context MQAR (T=2048, V =256): KLA reaches near-perfect accuracy $( > 9 5 \% )$ at dimension 256, outperforming GDN and Mamba, while GLA fails to learn the task in this challenging setting. (b) Process-noise ablation on MAD tasks: fixing $\mathbf { p } _ { t } \mathbf { = } 0$ (deterministic dynamics) collapses the Möbius precision recurrence to a fixed-gate linear recurrence, degrading the selection-heavy tasks (Selective Copy, Compression) while leaving memorisation and exact recall unchanged (full per-task breakdown in Table $^ { 6 , }$ Appendix E.1).

down-weight new observations once the state saturates — an implicit, learned compression mechanism analogous to selective pattern storage in high-capacity associative memories (Storkey & Valabregue, 1997), without requiring explicit dimension scaling. The full dimension sweep is shown in Figure 6a; the data configuration is given in Appendix E.2.

## 5.4. State Tracking and Permutation-Group Expressivity

**Why** $A _ { 5 }$ **matters.** A central open question is whether sub-quadratic sequence models can track state beyond highly-parallel shortcut computation (Merrill & Sabharwal, 2023; Merrill et al., 2024). Recent theory shows that common linear/diagonal SSMs (e.g. S4, Mamba), despite their recurrent form, share the bounded-depth expressivity limits of transformers, they are simulable by highly-parallel circuit classes (informally $\mathrm { \widetilde { \mathrm { ( T C ^ { 0 } ) } } }$ C ) and cannot solve inherently sequential state-tracking whose difficulty grows with sequence length. A canonical example is the word problem for the alternating group $A _ { 5 }$ (the smallest non-solvable subgroup of $S _ { 5 } )$ , which is $\mathrm { N C ^ { 1 } }$ -complete and serves as a minimal benchmark for hard state tracking (Merrill et al., 2024).

**Result.** Following Merrill et al. (2024), Figure 1(a) shows that KLA solves the $A _ { 5 }$ task at constant depth with only 1-2 layers, whereas linear SSM/attention baselines require depth that grows with sequence length in this regime. Among the parallel-trainable architectures we consider, KLA is the only one to solve the task at constant depth; concurrent work shows linear RNNs can also acquire state tracking through negative eigenvalues (Grazzi et al., 2025), whereas KLA achieves it through the nonlinearity of the Möbius precision recurrence. This is consistent with KLA’s fractional-linear (information-form) updates: each step stays scan-parallelisable, yet the state evolution is richer than a linear recurrence, placing KLA beyond $\mathrm { T C ^ { 0 } }$ while preserving the parallel-scan structure of efficient

SSM/linear-attention models.

## 5.5. Stacking KLA for Language Modelling at Scale

The experiments above isolate KLA as a single (1-2 block) primitive. We now ask whether it can be stacked into deep networks and trained at scale: we pretrain KLA and all baselines from scratch on FineWeb-Edu at **45M** (1.8B tokens) and **180M** (10.9B tokens) parameters, with matched optimiser and token budget, reporting zero-shot accuracy on eight commonsense benchmarks (full protocol in Appendix G). To our knowledge this is the first large-scale from-scratch pretraining of a stacked probabilistic-filtering primitive propagating belief states between blocks, and we regard stable training at this scale as a contribution in itself. Stacking also raises an interface question absent for deterministic mixers: KLA emits a full posterior at every step; as a first iteration we propagate only the mean between blocks (a single posterior sample performs comparably), leaving full-posterior propagation to future work.

**Standalone KLA is competitive.** Table 4 shows KLA is competitive with softmax attention, Mamba, and GDN at both scales (with per-task strengths on HellaSwag and PIQA). Its advantage is largest at shallow depth and narrows as baselines add layers (in our 24-layer experiments), as predicted by our expressivity analysis (Section 5.4). It underperforms on the clean copying task LAMBADA, consistent with uncertainty-weighted updates favouring robust over verbatim recall (cf. Section 5.3).

**A single KLA layer improves a GPT.** Unlike prior hybrids that interleave many layers, we replace only the final layer of a softmax-attention GPT with an SSM-like block (KLA, Mamba, or GDN), motivated by evidence that uncertainty concentrates in later layers (Agarwal et al., 2025). At 180M, GPT+KLA improves over pure GPT and

11

<!-- page 12 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

Table 4. Language modelling at two academic scales. Zero-shot accuracy (%) on eight commonsense benchmarks at 45M (1.8B tokens) and 180M (10.9B tokens). Bold = best within each size block, underline = second. Rows above the dashed line are standalone mixers; the row below it is the hybrid GPT+KLA, in which only the final attention layer of GPT is replaced with a KLA block. Per-size comparisons against the analogous GPT+Mamba and GPT+GDN hybrids are in Figure 1(b).

| Model | LAMB. acc↑ | HellaS. acc<sub>n</sub> ↑ | PIQA acc↑ | Arc-E acc↑ | Arc-C acc<sub>n</sub> ↑ | WinoGr. acc↑ | OBQA acc↑ | BoolQ acc↑ | Average acc↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-45M | 16.00 | 28.60 | 58.00 | 40.20 | 20.60 | 50.00 | 27.40 | 37.40 | 34.78 |
| Mamba-45M | 9.20 | 29.20 | 59.80 | 37.20 | 25.40 | 48.80 | 25.40 | 61.60 | 37.08 |
| GDN-45M | 16.00 | 28.20 | 58.40 | 39.00 | 23.40 | 52.60 | 27.20 | 45.20 | 36.25 |
| KLA-45M | 7.60 | 28.80 | 58.60 | 40.60 | 23.20 | 52.20 | 27.40 | 63.00 | 37.68 |
| GPT+KLA-45M | 16.00 | 28.20 | 58.60 | 42.80 | 23.00 | 50.80 | 24.40 | 62.80 | 38.33 |
| GPT-180M | 28.80 | 32.20 | 63.40 | 51.00 | 27.00 | 49.20 | 31.20 | 54.80 | 42.20 |
| Mamba-180M | 24.00 | 30.60 | 63.00 | 51.00 | 27.20 | 53.80 | 33.00 | 55.80 | 42.30 |
| GDN-180M | 27.80 | 31.60 | 60.40 | 45.60 | 25.80 | 53.40 | 30.00 | 60.80 | 41.93 |
| KLA-180M | 22.40 | 34.00 | 63.00 | 50.00 | 26.00 | 53.60 | 32.40 | 60.80 | 42.78 |
| GPT+KLA-180M | 30.20 | 34.40 | 64.20 | 55.80 | 29.00 | 51.80 | 31.00 | 63.20 | 44.95 |

over the analogous GPT+Mamba and GPT+GDN hybrids on average and most tasks (Table 4; Figure 1(b)), showing KLA is an effective drop-in complement to attention, not merely a substitute.

## 5.6. Ablations

Finally, we isolate the two modelling choices that matter most. Stable deep stacking of a probabilistic primitive was possible only because of the mean-reverting Ornstein-Uhlenbeck (OU) prior (Section 4.1, Figure 2): naive stacking was unstable and standard fixes (gradient clipping, lower learning rates) did not help at the root, whereas the OU prior keeps the latent dynamics bounded, letting KLA stack to 12 and 24 blocks stably with no gradient explosions (gradient clipping 3.0 for all models; Figure 3b confirms improved stability and accuracy on Selective Copy, especially at depth) - to our knowledge the first stable backpropagation through stacked blocks that propagate belief states between layers and through time. A second ablation (Figure 6b, Appendix E.1) isolates the process-noise parameter $\mathbf { p } _ { t }$ as the source of KLA’s nonlinear gating: $\mathbf { p } _ { t }$ enters only through the Möbius precision recurrence (Theorem 1), via the state-dependent factor $\pmb { \rho } _ { t } = \mathbf { 1 } \oslash ( \bar { \mathbf { a } } _ { t } ^ { 2 } + \bar { \mathbf { p } } _ { t } \odot \pmb { \lambda } _ { t - 1 } )$ , so setting $\mathbf { p } _ { t } \mathbf { = } 0   \mathrm { f r e e z e s }   \mathbf { \rho } _ { t }$ to a constant and collapses the recurrence to a fixed-gate linear update. This costs both expressivity (the gate no longer adapts to accumulated history) and stability: without injected process noise the posterior precision $\lambda _ { t }$ accumulates unbounded, making the filter overconfident, whereas a non-zero p<sub>t</sub> caps it and maintains a fading memory. Removing process noise leaves memorisation and exact recall essentially unchanged but degrades the selection-heavy tasks (Selective Copy −14.9, Compression −12.1 points), a 4.7-point average drop (Table 6).

## 6. Conclusion

In this paper, we propose a scalable probabilistic sequencemodelling primitive, the KLA layer, which treats language modelling as a state estimation problem from noisy observations. We show that posterior inference in these models is tractable for very long sequences via parallel scans, and that the resulting gating mechanisms are strictly more expressive than those of modern deterministic linear SSMs and RNNs. Our experiments indicate the promise of KLA as a scalable primitive within the language and probabilistic sequence-modelling toolbox.

## 7. Limitations and Future Work

This paper is a first iteration on a fundamental algorithmic family - exact Bayesian filters as parallelisable sequencemodelling primitives - and we deliberately start from the simplest possible assumptions: diagonal, linear time-invariant (LTI) dynamics with a linear-Gaussian observation model. Accordingly, the focus is to isolate what the Bayesian filtering update contributes in a minimal but impactful setting; most experiments use shallow configurations rather than deep, large-scale pretraining, and we do not claim state-of-the-art performance on web-scale corpora, very long-context regimes, or open-ended generative benchmarks.

This minimal starting point yields a clear capability profile. KLA is already directly usable where its strengths are structural: state tracking and permutation composition, associative recall (MQAR), and, as a single drop-in block, complementing attention in a hybrid with gains that carry over to zeroshot commonsense reasoning. Its current headroom lies in standalone long-context retrieval and raw next-token quality, which we attribute to the deliberately minimal, time-invariant dynamics of this first iteration; relaxing these assumptions is

12

<!-- page 13 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

a natural direction for future members of the family.

We have also not explicitly exploited the posterior covariance for applications where uncertainty quantification may be critical (e.g., epistemic prompt uncertainty, hallucination detection, and out-of-distribution prompt detection), which are likely areas where KLA could excel; we leave this for future work. Finally, because the underlying state-space formulation is inherently continuous, a promising direction is to move beyond the language domain to vision and multi-modal foundation models over continuous modalities, where an explicit belief-state uncertainty may be especially natural.

## Impact Statement

This paper presents work whose goal is to advance the field of Machine Learning. There are many potential societal consequences of our work, none of which we believe must be specifically highlighted here. The KLA layer provides principled uncertainty quantification, which could benefit applications requiring calibrated predictions, though, as with any language modelling primitive, deployment should consider potential misuse.

## Acknowledgements

We thank Henry Gouk, Nikolay Malkin, Thomas Lee, and Stephan Kostov for their valuable feedback on this draft at various stages. We also thank Wouter Boomsma, Frederikke Isa Marin, Jose Cano Reyes, and Jude Harris for the informative discussions over the course of this research. This project has received funding from the European Union’s Horizon Europe research and innovation programme under grant agreement No. 101120726. This work was funded by UK Research and Innovation (UKRI) under the UK government’s Horizon Europe funding Guarantee 10085198. We also gratefully acknowledge the support of the UK Engineering and Physical Sciences Research Council (EPSRC), under grant EP/W002876/1 and through PhD Studentships within the CDT in Machine Learning Systems, School of Informatics, University of Edinburgh (EP/Y03516X/1). The authors acknowledge the use of resources provided by the Isambard AI National AI Research Resource (AIRR) (McIntosh-Smith et al., 2024). Isambard-AI is operated by the University of Bristol and is funded by the UK Government’s Department for Science, Innovation and Technology (DSIT) via UK Research and Innovation; and the Science and Technology Facilities Council [ST/AIRR/I-A-I/1023].

## References

Agarwal, N., Dalal, S. R., and Misra, V. The bayesian geometry of transformer attention. arXiv preprint arXiv:2512.22471, 2025.

Alonso, C. A., Sieber, J., and Zeilinger, M. N. State space models as foundation models: A control theoretic overview. In 2025 American Control Conference (ACC), pp. 146–153. IEEE, 2025.

Anderson, B. D. and Moore, J. B. Optimal filtering. Courier Corporation, 2005.

Arora, S., Eyuboglu, S., Timalsina, A., Johnson, I., Poli, M., Zou, J., Rudra, A., and Ré, C. Zoology: Measuring and improving recall in efficient language models. arXiv preprint arXiv:2312.04927, 2023.

Beck, M., Pöppel, K., Spanring, M., Auer, A., Prudnikova, O., Kopp, M., Klambauer, G., Brandstetter, J., and Hochreiter, S. xLSTM: Extended long short-term memory. Advances in Neural Information Processing Systems, 37: 107547–107603, 2024.

Becker, P., Pandya, H., Gebhardt, G., Zhao, C., Taylor, C. J., and Neumann, G. Recurrent Kalman networks: Factorized inference in high-dimensional deep feature spaces. In International Conference on Machine Learning, pp. 544–552. PMLR, 2019.

Becker, P., Freymuth, N., and Neumann, G. KalMamba: Towards efficient probabilistic state space models for RL under uncertainty. In ICML 2024 Workshop: Aligning Reinforcement Learning Experimentalists and Theorists, 2024.

Bisk, Y., Zellers, R., Gao, J., Choi, Y., et al. Piqa: Reasoning about physical commonsense in natural language. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, pp. 7432–7439, 2020.

Blelloch, G. E. Prefix sums and their applications. In Synthesis of Parallel Algorithms, pp. 35–60. Morgan Kaufmann, 1990.

Broadbent, D. E. A mechanical model for human attention and immediate memory. Psychological review, 64(3):205, 1957.

Clark, C., Lee, K., Chang, M.-W., Kwiatkowski, T., Collins, M., and Toutanova, K. Boolq: Exploring the surprising difficulty of natural yes/no questions. In Proceedings of the 2019 conference of the north American chapter of the association for computational linguistics: Human language technologies, volume 1 (long and short papers), pp. 2924–2936, 2019.

Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., and Tafjord, O. Think you have solved question answering? try arc, the ai2 reasoning challenge. arXiv preprint arXiv:1803.05457, 2018.

13

<!-- page 14 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

Dao, T. and Gu, A. Transformers are ssms: Generalized models and efficient algorithms through structured state space duality. arXiv preprint arXiv:2405.21060, 2024.

Deutsch, J. A. and Deutsch, D. Attention: Some theoretical considerations. Psychological review, 70(1):80, 1963.

Feldman, H. and Friston, K. J. Attention, uncertainty, and free-energy. Frontiers in human neuroscience, 4:215, 2010.

Fraccaro, M., Sønderby, S. K., Paquet, U., and Winther, O. Sequential neural models with stochastic layers. Advances in Neural Information Processing Systems, 29:2207–2215, 2016.

Grazzi, R., Siems, J., Franke, J. K. H., Zela, A., Hutter, F., and Pontil, M. Unlocking state-tracking in linear RNNs through negative eigenvalues. In International Conference on Learning Representations, 2025.

Gu, A. and Dao, T. Mamba: Linear-time sequence modeling with selective state spaces. arXiv preprint arXiv:2312.00752, 2023.

Gu, A., Goel, K., and Re, C. Efficiently modeling long sequences with structured state spaces. In International Conference on Learning Representations, 2021.

Gupta, A., Gu, A., and Berant, J. Diagonal state spaces are as effective as structured state spaces. Advances in Neural Information Processing Systems, 35:22982–22994, 2022.

Haarnoja, T., Tang, H., Abbeel, P., and Levine, S. Reinforcement learning with deep energy-based policies. In International Conference on Machine Learning, pp. 1352–1361. PMLR, 2017.

Hafner, D., Lillicrap, T., Fischer, I., Villegas, R., Ha, D., Lee, H., and Davidson, J. Learning latent dynamics for planning from pixels. In International Conference on Machine Learning, pp. 2555–2565. PMLR, 2019.

Hafner, D., Lillicrap, T., Ba, J., and Norouzi, M. Dream to control: Learning behaviors by latent imagination. In International Conference on Learning Representations, 2020.

Hatamizadeh, A., Choi, Y., and Kautz, J. Gated deltanet-2: Decoupling erase and write in linear attention. arXiv preprint arXiv:2605.22791, 2026.

Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., de Las Casas, D., Hendricks, L. A., Welbl, J., Clark, A., Hennigan, T., Noland, E., Millican, K., van den Driessche, G., Damoc, B., Guy, A., Osindero, S., Simonyan, K., Elsen, E., Vinyals, O., Rae, J. W., and Sifre, L. Training compute-optimal large language models.

Advances in Neural Information Processing Systems, 35, 2022.

Kalman, R. E. A new approach to linear filtering and pre-diction problems. Transactions of the ASME–Journal of Basic Engineering, 82(Series D):35–45, 1960.

Karl, M., Sölch, M., Bayer, J., and van der Smagt, P. Deep variational Bayes filters: Unsupervised learning of state space models from raw data. In International Conference on Learning Representations, 2017.

Karpathy, A. nanochat: The best chatgpt that \$100 can buy, 2025. URL [https://github.com/karpathy/nanochat](https://github.com/karpathy/nanochat).

Katharopoulos, A., Vyas, A., Pappas, N., and Fleuret, F. Transformers are RNNs: Fast autoregressive transformers with linear attention. In International Conference on Machine Learning, pp. 5156–5165. PMLR, 2020.

Khan, M. E. Matrix inversion lemma and information filter. Honeywell Techonology Solutions Lab, Bangalore, India, 2005.

Kingma, D. P. and Ba, J. Adam: A method for stochastic optimization. In International Conference on Learning Representations, 2015.

Krishnan, R. G., Shalit, U., and Sontag, D. Deep Kalman filters. arXiv preprint arXiv:1511.05121, 2015.

Krishnan, R. G., Shalit, U., and Sontag, D. Structured inference networks for nonlinear state space models. In Proceedings of the AAAI Conference on Artificial Intelligence, pp. 2101–2109, 2017.

Liu, B., Wang, R., Wu, L., Feng, Y., Stone, P., and Liu, Q. Longhorn: State space models are amortized online learners. In International Conference on Learning Representations, 2025.

Luis, C. E., Bottero, A. G., Vinogradska, J., Berkenkamp, F., and Peters, J. Uncertainty representations in statespace layers for deep reinforcement learning under partial observability. arXiv preprint arXiv:2409.16824, 2024.

McIntosh-Smith, S., Alam, S., and Woods, C. Isambard-AI: a leadership-class supercomputer optimised specifically for Artificial Intelligence. In Proceedings of the Cray User Group, pp. 44–54. 2024.

Merrill, W. and Sabharwal, A. The parallelism tradeoff: Limitations of log-precision transformers. Transactions of the Association for Computational Linguistics, 11:531–545, 2023.

14

<!-- page 15 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

Merrill, W., Petty, J., and Sabharwal, A. The illusion of state in state-space models. arXiv preprint arXiv:2404.08819, 2024.

Mihaylov, T., Clark, P., Khot, T., and Sabharwal, A. Can a suit of armor conduct electricity? a new dataset for open book question answering. In Proceedings of the 2018 conference on empirical methods in natural language processing, pp. 2381–2391, 2018.

Muca Cirone, N., Orvieto, A., Walker, B., Salvi, C., and Lyons, T. Theoretical foundations of deep selective statespace models. Advances in Neural Information Processing Systems, 37:127226–127272, 2024.

Nielsen, F. and Garcia, V. Statistical exponential families: A digest with flash cards. arXiv preprint arXiv:0911.4863, 2009.

Paperno, D., Kruszewski, G., Lazaridou, A., Pham, N.-Q., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., and Fernández, R. The lambada dataset: Word prediction requiring a broad discourse context. In Proceedings of the 54th annual meeting of the association for computational linguistics (volume 1: Long papers), pp. 1525–1534, 2016.

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Kopf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., and Chintala, S. PyTorch: An Imperative Style, High-Performance Deep Learning Library. Advances in Neural Information Processing Systems, 32, 2019.

Penedo, G., Kydlícek, H., allal, L. B., Lozhkov, A., Mitchell, ˇ M., Raffel, C., Von Werra, L., and Wolf, T. The fineweb datasets: Decanting the web for the finest text data at scale. Advances in Neural Information Processing Systems, 37: 30811–30849, 2024.

Peng, L., Chattopadhyay, A., Zancato, L., Nunez, E., Xia, W., and Soatto, S. Gated kalmanet: A fading memory layer through test-time ridge regression. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 20212–20222, 2026.

Poli, M., Thomas, A. W., Nguyen, E., Ponnusamy, P., Deiseroth, B., Kersting, K., Suzuki, T., Hie, B., Ermon, S., Re, C., Zhang, C., and Massaroli, S. Mechanistic design and scaling of hybrid architectures. In International Conference on Machine Learning, pp. 40908–40950. PMLR, 2024.

Rao, R. P. and Ballard, D. H. Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects. Nature neuroscience, 2(1):79–87, 1999.

Sakaguchi, K., Bras, R. L., Bhagavatula, C., and Choi, Y. Winogrande: An adversarial winograd schema challenge at scale. Communications of the ACM, 64(9):99–106, 2021.

Särkkä, S. and García-Fernández, Á. F. Temporal parallelization of bayesian smoothers. IEEE Transactions on Automatic Control, 66(1):299–306, 2020.

Schlag, I., Irie, K., and Schmidhuber, J. Linear transformers are secretly fast weight programmers. In International Conference on Machine Learning, pp. 9355–9366. PMLR, 2021.

Shaj, V., Becker, P., Büchler, D., Pandya, H., van Duijkeren, N., Taylor, C. J., Hanheide, M., and Neumann, G. Action-conditional recurrent kalman networks for forward and inverse dynamics learning. In Conference on Robot Learning, pp. 765–781. PMLR, 2021.

Shaj Kumar, V., Gholam Zadeh, S., Demir, O., Douat, L., and Neumann, G. Multi time scale world models. Advances in Neural Information Processing Systems, 36:26764–26775, 2023.

Smith, J. T., Warrington, A., and Linderman, S. Simplified state space layers for sequence modeling. In International Conference on Learning Representations, 2022.

Storkey, A. and Valabregue, R. Hopfield learning rule with high capacity storage of time-correlated patterns. Electronics Letters, 33:1803 – 1804, 11 1997.

Team, K., Zhang, Y., Lin, Z., Yao, X., Hu, J., Meng, F., Liu, C., Men, X., Yang, S., Li, Z., et al. Kimi linear: An expressive, efficient attention architecture. arXiv preprint arXiv:2510.26692, 2025.

Tillet, P., Kung, H.-T., and Cox, D. Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, pp. 10–19, 2019.

Treisman, A. M. Strategies and models of selective attention. Psychological review, 76(3):282, 1969.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I. Attention is all you need. Advances in Neural Information Processing Systems, 30, 2017.

von Oswald, J., Scherrer, N., Kobayashi, S., Versari, L., Yang, S., Schlegel, M., Maile, K., Schimpf, Y., Sieberling, O., Meulemans, A., et al. Mesanet: Sequence modeling by locally optimal test-time training. arXiv preprint arXiv:2506.05233, 2025.

15

<!-- page 16 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

Wang, K. A., Shi, J., and Fox, E. B. Test-time regression: a unifying framework for designing sequence models with associative memory. arXiv preprint arXiv:2501.12352, 2025.

Watter, M., Springenberg, J. T., Boedecker, J., and Riedmiller, M. A. Embed to control: A locally linear latent dynamics model for control from raw images. Advances in Neural Information Processing Systems, 28:2746–2754, 2015.

Yang, G., Hu, E., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., Ryder, N., Pachocki, J., Chen, W., and Gao, J. Tuning large neural networks via zero-shot hyperparameter transfer. Advances in Neural Information Processing Systems, 34:17084–17097, 2021.

Yang, S., Wang, B., Shen, Y., Panda, R., and Kim, Y. Gated linear attention transformers with hardware-efficient training. arXiv preprint arXiv:2312.06635, 2023.

Yang, S., Kautz, J., and Hatamizadeh, A. Gated delta networks: Improving Mamba2 with delta rule. arXiv preprint arXiv:2412.06464, 2024.

Yu, A. and Erichson, N. B. Block-biased mamba for long-range sequence processing. arXiv preprint arXiv:2505.09022, 2025.

Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., and Choi, Y. Hellaswag: Can a machine really finish your sentence? In Proceedings of the 57th annual meeting of the association for computational linguistics, pp. 4791–4800, 2019.

16

<!-- page 17 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

## Appendix

## Appendix outline

• Appendix A: Architecture Details (p. 18)

– Figure 5: Model Architecture Diagram (p. 18)

– Algorithm 1: Kalman Linear Attention (p. 19)

– Training Loss

• Appendix B: Notation (p. 20)

• Appendix C: Extended Background (p. 20)

– Mobius / Fractional-Linear Transformations (p. 20)

– Information Form of Gaussian Distributions (p. 20)

– Kalman and Information Filters (p. 21)

• Appendix D: Theorems and Proofs (p. 23)

• Appendix E: Additional Empirical Results (p. 27)

– Ablation On The Importance Of Process Noise Parameter (p. 27)

– Forward Pass Runtime Scaling (p. 28)

– Equivalent Attention Matrix (p. 28)

– Attention Map Visualisation (p. 28)

• Appendix F: Datasets and Benchmarks Used (p. 31)

– MAD LM Suite (p. 31)

– Long-Context MQAR (p. 32)

• Appendix G: Hyperparameters Used (p. 33)

– Experimental Protocol (p. 33)

– Training Hyperparameters (p. 33)

– MAD-Lab Hyperparameters (p. 33)

– MQAR Hyperparameters (p. 33)

– A5 State Tracking Hyperparameters (p. 34)

17

<!-- page 18 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

## A. Architecture Details

![Image block](doc:fd54116/tier:basic/page:18/block:3)

Figure 7. Model architecture used in our experiments. The KLA block is a drop-in replacement for Transformer or SSM blocks. We follow a similar block structure to Mamba, fusing the sequence mixing and gated MLP into a single block. We additionally employ QK-Norm and use an expansion factor of 1. Tokens are embedded and passed through a sequence mixer, then decoded to logits. The sequence mixer is a drop-in primitive that can be instantiated as attention variants, or other SSM/Filter modules. Many mixers are paired with standard scaffolding - e.g., 1D convolutions, residual/skip connections, and simple nonlinearities (elementwise multiplication or activations) - shown on the right.

**State-expanded matrix form of the scans.** The Mobius-Scan and Linear-Scan steps are the state-expanded $( N { > } 1 )$ matrix versions of the per-channel recursions Equations (16) and (19). Adopting the column-vector convention of Table 3 $( \mathbf { k } _ { t } \in \mathbb { R } ^ { N } , \mathbf { v } _ { t } , \mathbf { \Lambda } _ { t } ^ { \mathrm { v } } \in \mathbb { R } ^ { D }$ , information-mean state $\mathbf { H } _ { t }   =   \eta _ { t }$ and precision $\boldsymbol { \Lambda } _ { t }$ in $\tilde { \mathbb { R } ^ { N \times D } }$ ; see footnote 2), they read

$$
\mathbf { \Lambda } _ { t } = \frac { ( \mathbf { 1 } + \bar { \mathbf { P } } \odot \mathbf { \Phi } _ { t } ) \odot \mathbf { \Lambda } _ { t - 1 } + \bar { \mathbf { A } } ^ { 2 } \odot \mathbf { \Phi } _ { t } } { \bar { \mathbf { P } } \odot \mathbf { \Lambda } _ { t - 1 } + \bar { \mathbf { A } } ^ { 2 } } , \qquad \mathbf { \Phi } _ { t } = \mathbf { k } _ { t } ^ { 2 } \left( \mathbf { \Lambda } _ { t } ^ { \mathsf { v } } \right) ^ { \top } ,\tag{22}
$$

$$
\mathbf { H } _ { t } = \mathbf { F } _ { t } \odot \mathbf { H } _ { t - 1 } + \mathbf { k } _ { t } \left( \mathbf { \Lambda } _ { t } ^ { \mathbf { v } } \odot \mathbf { v } _ { t } \right) ^ { \top } , \qquad \mathbf { F } _ { t } = \bar { \mathbf { A } } \oslash \big ( \bar { \mathbf { A } } ^ { 2 } + \bar { \mathbf { P } } \odot \mathbf { \Lambda } _ { t - 1 } \big ) ,\tag{23}
$$

where $\odot , \oslash$ act elementwise on $N \times D$ arrays, and the rank-one outer products $\mathbf { k } _ { t } ^ { 2 } ( \mathbf { \Lambda } _ { t } ^ { \mathrm { v } } ) ^ { \top }$ and $\mathbf { k } _ { t } ( \mathbf { \Lambda } _ { t } ^ { \operatorname { v } } \odot \mathbf { v } _ { t } ) ^ { \top }$ supply the per-slot evidence (mirroring the $\mathbf { k } _ { t } \mathbf { v } _ { t } ^ { \top }$ term of Table 3). Here $\mathbf { H } _ { t } = \eta _ { t }$ is the information (natural-parameter) mean; the moment-form state of Table 3 is $\mathbf { S } _ { t } = \mathbf { H } _ { t } \oslash \mathbf { \Lambda } _ { t } \left( \mathrm { i . e . } \; \pmb { \mu } _ { t } = \pmb { \eta } _ { t } \oslash \pmb { \lambda } _ { t } \right)$ , and the posterior mean reads out as $\mathbf { y } _ { t } = \mathbf { q } _ { t } \mathbf { S } _ { t }$ . Setting $N { = } 1$ recovers the scalar recursions Equations (16) and (19).

**Architecture.** We use a consistent language modelling architecture across all models and baselines, as illustrated in Figure 7. The architecture follows a standard pattern: input tokens are embedded, passed through a sequence mixer layer, and then decoded to output logits. The sequence mixer serves as a drop-in primitive that can be instantiated as KLA, Mamba, GLA, or other SSM/attention variants.

Following the Mamba design, we employ standard scaffolding components paired with the sequence mixer: a 1D causal convolution with kernel size 4 and SiLU activation, along with residual connections and simple nonlinearities (elementwise multiplication). We use standard state expansion (see Section 3); the state-expansion factor $N$ (sometimes called d\_state in SSM codebases) is set to 16 by default, following Gu & Dao (2023). More extensive exploration of scaffolding configurations optimally suited to the KLA filtering mixer can be a direction for future work.

We implemented KLA with PyTorch (Paszke et al., 2019) and used the Adam optimiser (Kingma & Ba, 2015) for training the models.

18

<!-- page 19 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Kalman Linear Attention
1: Input: X : (B, T, 1, D)
2: Output $\mathbf { Y } ^ { \mu } : ( \mathtt { B } , \mathtt { T } , \mathtt { 1 } , \mathtt { D } )$
3: Output (Optional) $\mathbf { Y ^ { \Sigma } } : ( \mathtt { B } , \mathtt { T } , \mathtt { 1 } , \mathtt { D } )$
4: A, P, ∆ : (N, D) ← Parameters ▷ A: Gating/decay, P: Process noise, ∆: Discretisation step size
5: $\mathbf { K } : ( \widetilde { \mathtt { B } } , \mathtt { T } , \mathtt { N } , \mathtt { 1 } ) \leftarrow f _ { \theta _ { k } } ( \mathbf { X } )$ ▷ Observation operator
6: $\mathbf { Q } : \dot { ( \mathtt { B } , \mathtt { T } , \mathtt { 1 } , \mathtt { N } ) } \leftarrow \dot { f _ { \theta _ { q } } ( \mathbf { X } ) }$ ▷ Readout operator
7: $\mathbf { V } , \mathbf { \Lambda } ^ { \operatorname { v } } : ( \mathtt { B } , \mathtt { T } , \mathtt { 1 } , \mathtt { D } ) \leftarrow f _ { \theta _ { v , \lambda ^ { \operatorname { v } } } } ( \mathbf { X } )$ ▷ Observation mean and precision, $\lambda ^ { \mathrm { v } } \in \mathbb { R } ^ { + }$
8: Ā : (N, D) ← OU-Discretisation(A, ∆) ▷ See Equation (8)
9: P¯ : (N, D) ← OU-Discretisation(A, P, ∆)
10: $\mathbf { \Lambda } : ( \mathtt { \hat { B } , \hat { T } , \hat { N } , \mathtt { D } } ) \leftarrow \mathtt { M o b i u s { - } S c a n } ( \mathbf { K } , \mathbf { \hat { \Lambda } } ^ { \vee } , \mathbf { \hat { P } } , \mathbf { \hat { A } } )$ ▷ matrix form: Equation (22)
11: H : (B, T, N, D) ← Linear-Scan(K, Λv, V, Λ, P¯ , Ā ) ▷ information mean η; matrix form: Equation (23)
12: $\mathbf { Y } ^ { \mu } : ( \mathtt { \widetilde { B } } , \mathtt { \widetilde { T } } , \mathtt { \widetilde { 1 } } , \mathtt { \widetilde { D } } ) \leftarrow \mathbf { Q } ( \mathbf { H } \mathbf { \Lambda } ^ { - 1 } )$
13: if Decode Variance then
14: $\mathbf { Y ^ { \Sigma } } : ( \mathtt { B } , \mathtt { T } , \mathtt { 1 } , \mathtt { D } ) \leftarrow \mathbf { Q } ^ { 2 } \mathbf { \Lambda } ^ { - 1 }$
15: Return: $\mathbf { Y } ^ { \mu } , \dot { \mathbf { Y } ^ { \Sigma } }$
16: else
17: Return: $\mathbf { Y } ^ { \mu }$
18: end if
</div>

**Training loss.** We consider two training losses. Throughout, the decoder is applied to the query-conditioned readout $\mathbf { y } _ { t } = \mathbf { q } _ { t } \odot \mathbf { z } _ { t } ;$ when the readout noise is zero this is a deterministic linear map, so conditioning on $\mathbf { z } _ { t } \; \mathbf { o r } \; \mathbf { y } _ { t }$ is equivalent up to this transformation.

**(i) Posterior mean:** logits $\ell _ { t }   =   g _ { \theta } ( \mathbf { y } _ { t } )$ are obtained from the posterior-mean readout $\mathbf { y } _ { t } = \mathbf { q } _ { t } \odot \mathbf { \mu } _ { t }$ and trained with cross-entropy.

**(ii) Log marginal likelihood:** minimises the negative log marginal likelihood of the output token $o _ { t }$ under the latent posterior,

$$
\begin{aligned} { - \operatorname { l o g } p _ { \theta } ( o _ { t } \mid \mathbf { X } ) } & { { } = - \operatorname { l o g } \int \underbrace { p _ { \theta } ( o _ { t } \mid \mathbf { y } _ { t } ) } _ { \operatorname { d e c o d e r } } \underbrace { p _ { \theta } ( \mathbf { z } _ { t } \mid \mathbf { X } ) } _ { \operatorname { K L A } \operatorname { p o s t e r i o r } } d \mathbf { z } _ { t } } \\ { } & { { } \approx - \operatorname { l o g } \left( \frac { 1 } { S } \sum _ { s = 1 } ^ { S } p _ { \theta } ( o _ { t } \mid \mathbf { y } _ { t } ^ { ( s ) } ) \right) , } \\ \end{aligned}\tag{24}
$$

with $\mathbf { z } _ { t } ^ { ( s ) } \sim p _ { \theta } ( \mathbf { z } _ { t } \mid \mathbf { X } )$ and $\mathbf { y } _ { t } ^ { ( s ) } = \mathbf { q } _ { t } \odot \mathbf { z } _ { t } ^ { ( s ) }$ . Equivalently, the estimator can be written as a logsumexp:

$$
\begin{aligned} { } & { { } - \operatorname { l o g } p _ { \theta } ( o _ { t } \mid \mathbf { X } ) } \\ { } & { { } \approx - \operatorname { l o g } \Biggl ( \frac { 1 } { S } \sum _ { s = 1 } ^ { S } p _ { \theta } ( o _ { t } \mid \mathbf { y } _ { t } ^ { ( s ) } ) \Biggr ) } \\ { } & { { } = - \operatorname { l o g } \operatorname* { s u m } _ { s = 1 } ^ { S } \biggl ( \operatorname { l o g } p _ { \theta } ( o _ { t } \mid \mathbf { y } _ { t } ^ { ( s ) } ) \biggr ) + \operatorname { l o g } S , } \\ \end{aligned}\tag{25}
$$

which reduces to cross-entropy when S=1. We show this for a single time-step; it can be trivially extended across timesteps.

19

<!-- page 20 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

## B. Notation

Throughout the paper we use the following convention:

<table><tr><td>Symbol</td><td>Meaning</td></tr><tr><td> $t$ </td><td>Time index</td></tr><tr><td> $z _ { t }$ </td><td>Latent state at time t</td></tr><tr><td> $v _ { t }$ </td><td>Value (observed token/features) at time t</td></tr><tr><td> $A _ { t }$ </td><td>State transition matrix</td></tr><tr><td> $P _ { t }$ </td><td> $\bar { P } _ { t } )$  Process noise covariance (discretized:</td></tr><tr><td> $C _ { t }$ </td><td>Observation (likelihood) matrix</td></tr><tr><td> $\Lambda _ { t } ^ { \mathrm { v } }$ </td><td>Value precision (inverse observation variance)</td></tr><tr><td> $\mathcal { N } ( \mu , \Sigma )$ </td><td>Gaussian in moment form</td></tr><tr><td> $\mathcal { N } ( \eta , \Lambda )$ </td><td> $\eta = \Lambda \mu , \; \Lambda = \Sigma ^ { - 1 }$  Gaussian in canonical form;</td></tr><tr><td> $\mu _ { t } ^ { \mathrm { p r i o r } } , \Sigma _ { t } ^ { \mathrm { p r i o r } }$ </td><td> $\eta _ { t } ^ { \mathrm { p r i o r } } , \Lambda _ { t } ^ { \mathrm { p r i o r } } )$  Predictive prior mean/cov at t (canonical:</td></tr><tr><td> $\mu _ { t } , \Sigma _ { t }$ </td><td> $\eta _ { t } , \Lambda _ { t } )$  Posterior mean/cov at t (canonical:</td></tr><tr><td colspan="2">Beliefs (linear-Gaussian case):</td></tr><tr><td colspan="2"> $z _ { t } \mid v _ { 1 : t - 1 } \sim \mathcal { N } ( \mu _ { t } ^ { \operatorname { p r i o r } } , \thinspace \Sigma _ { t } ^ { \operatorname { p r i o r } } )$ </td></tr><tr><td> $z _ { t } \mid v _ { 1 : t } \sim \mathcal { N } ( \mu _ { t } , \thinspace \Sigma _ { t } )$ </td><td>(predictive prior) (posterior)</td></tr></table>

Diagonal (per-dimension) specialisation. When matrices are diagonal, we identify them with their diagonal vectors and switch to bold lowercase: $A _ { t }   \equiv   \mathbf { a } _ { t } ,   B _ { t }   \equiv   \mathbf { b } _ { t } ,   K _ { t }   \equiv   \mathbf { k } _ { t }   ( \mathrm { k e y } ) ,   P _ { t }   \equiv   \mathbf { p } _ { t }$ (process noise); value precision $\Lambda _ { t } ^ { \mathrm { v } }$ is treated as a scalar. All algebra becomes elementwise: products use the Hadamard operator $\odot ,$ superscripts like $\mathbf { a } _ { t } ^ { 2 }$ denote elementwise squares, and $\bar { ( \cdot ) ^ { - 1 } }$ on lowercase vectors means elementwise inverse.

| Full (matrix) | Diagonal notation (this paper) | Implication (elementwise) |
| --- | --- | --- |
| A<sub>t</sub> | at | (Atx) = at ⊙ x; A2t ⇒ a2t |
| K<sub>t</sub> | k<sub>t</sub> | KtΣKt⊤ ⇒ k2t ⊙ Σ (key) |
| P<sub>t</sub> | p<sub>t</sub> | Process noise cov.; P¯t ⇒ p¯<sub>t</sub> (discretized) |
| Λvt | Λvt | Scalar value precision (variance = (Λvt)-1) |

## C. Extended Background

## C.1. Möbius / Fractional-Linear Transformations.

A Möbius (a.k.a. fractional-linear) transformation is the map

$$
z \; \mapsto \; \frac { a z + b } { c z + d } , \qquad a d - b c \neq 0 .
$$

It generalises the familiar affine form $( c = 0$ gives $a z + b )$ by introducing an additional denominator term. Each transform is represented (up to multiplication by a nonzero scalar) by $\mathrm { ~ a ~ 2 ~ } \times \mathrm { ~ 2 ~ }$ matrix $M   =   \binom { a b } { c d }$ and acts on a scalar z via the linear–fractional rule

$$
M ( z ) \; : = \; \frac { a z + b } { c z + d } .
$$

Composing multiple transforms amounts to multiplying their representing matrices, so associativity and invertibility (whenever det $M \neq 0 )$ follow directly. Geometrically, Möbius transforms can be viewed as compositions of translations, rotations/scalings, and a crucial nonlinear ingredient—inversion—which affine transformations cannot capture. The denominator also provides a built-in self-normalisation: as the state grows, it is automatically rescaled, producing saturation and stability effects reminiscent of gating or normalisation layers, but achieved directly through the update itself.

## C.2. Information Form of Gaussian Distributions and Information Filters.

Gaussians belong to the exponential family (Nielsen $\&$ Garcia, 2009), so the posterior can be written in canonical (information) form with precision $\Lambda _ { t }   =   \Sigma _ { t } ^ { - 1 }$ and natural parameter $\eta _ { t }   =   \Lambda _ { t } \mu _ { t }$ . Filtering recursions in this parameterisation

20

<!-- page 21 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

are known as information filters (IF) (Anderson & Moore, 2005; Khan, 2005). They are algebraically equivalent to the standard (moment) Kalman updates; only the representation of the Gaussian belief differs. Crucially, the canonical posterior updates are linear–additive in $( \eta , \Lambda )$ , a property we leverage for scalable sequence modelling in Section 4.

## C.3. Control vs Observation View Of Token Processing

State-space models can be understood from two complementary perspectives (Figure 8):

**Observation view (traditional SSM/Kalman filter).** In classical Bayesian filtering, input tokens are treated as noisy observations of a hidden state. The model assumes: (i) a latent state $z _ { t }$ evolves over time via learned dynamics, and (ii) each token $v _ { t }$ is a noisy measurement generated from this state. The goal is to infer the hidden state from the observed tokens—asking “what underlying state could have produced these observations?”

**Control view (Mamba/S6).** In contrast, Mamba treats input tokens as control signals that directly drive the state. There is no observation noise or inference step; tokens deterministically update the hidden state via $z _ { t } = A _ { t } z _ { t - 1 } + B _ { t } u _ { t }$ . The state simply accumulates information from inputs—asking “how should I update my memory given this new input?”

**Why this matters.** The observation view naturally provides uncertainty quantification: since tokens are noisy measurements, the model maintains a posterior distribution over states rather than a point estimate. This is the foundation of KLA—we treat language modelling as Bayesian filtering where tokens inform our belief about an underlying semantic state.

![Image block](doc:fd54116/tier:basic/page:21/block:8)

(a) Observation view: tokens $v _ { t }$ are noisy observations of latent state $z _ { t } .$ . Blue arrows show inference direction.

![Image block](doc:fd54116/tier:basic/page:21/block:10)

(b) Control view: tokens $u _ { t }$ directly drive state updates by forward simulation rather than posterior inference.

Figure 8. Two views of state-space sequence models. Left: Bayesian/observation view - tokens are measurements, inference recovers hidden state. Right: Control view (Mamba) - tokens are inputs that deterministically update state.

## C.4. Kalman and Information Filters

## C.4.1. BAYESIAN FILTERING AS POSTERIOR INFERENCE.

Bayesian filters (Kalman, information-filter variants) are inference schemes—procedures that compute posterior beliefs about latent states from noisy data. The Kalman filter assumes a Gaussian linear state-space model: the latent evolves via a (possibly time-varying) linear transition $A _ { t }$ with unmodelled variability captured by process noise $P _ { t } ,$ and each observed token feature $v _ { t }$ is generated by an observation model $C _ { t }$ with observation noise covariance $\Sigma _ { t } ^ { \mathrm { o b s } }$ . The filter then computes $p ( z _ { t } \mid v _ { 1 : t } )$ sequentially by combining the dynamics prior with token evidence.

In this linear–Gaussian setting, inference has closed-form solutions: in the moment parametrisation $( \mu _ { t } , \Sigma _ { t } )$ the scheme is called the **Kalman filter**, while in the canonical parametrisation $( \eta _ { t } , \Lambda _ { t } )$ it is called the **information filter**. Both are algebraically equivalent, differing only in how Gaussian beliefs are represented.

**Intuition on noise.** In our linear–Gaussian state-space model, the “noise” terms $\varepsilon _ { t }$ and $\nu _ { t }$ are not claims that language or the world is intrinsically random; they compactly represent uncertainty and unmodeled effects (domain shift, annotation/embedding error, missing context). Their covariances $P _ { t }$ and $\Sigma _ { t } ^ { \mathrm { o b s } }$ calibrate trust in dynamics vs. data—larger $P _ { t }$ yields more adaptivity (faster forgetting), while larger $\Sigma _ { t } ^ { \mathrm { o b s } }$ leans on the prior—producing principled “gates” via precision ratios. In contrast, ‘noise’ in diffusion models is an algorithmic corruption deliberately added in a forward process to define a denoising/score-matching objective; its schedule $( \beta _ { t } )$ is chosen for optimisation/SNR shaping rather than for model

21

<!-- page 22 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

Table 5. Two equivalent views at time t: moment (KF) vs. canonical (IF). Superscript “prior” denotes the predictive prior; unadorned symbols denote the posterior.

| Belief / Parameters | Kalman Filter (moment form) | Information Filter (canonical form) |
| --- | --- | --- |
| Prior / Prediction $z _ { t } \mid v _ { 1 : t - 1 } \sim \mathcal { N } ( \mu _ { t } ^ { \operatorname { p r i o r } } , \thinspace \Sigma _ { t } ^ { \operatorname { p r i o r } } )$ | $\mu _ { t } ^ { \mathrm { p r i o r } } = A _ { t } \mu _ { t - 1 }$ $\widetilde { \Sigma } _ { t } ^ { \operatorname { p r i o r } } = A _ { t } \Sigma _ { t - 1 } A _ { t } ^ { \top } + P _ { t }$ | $\eta _ { t } ^ { \mathrm { p r i o r } } = \Lambda _ { t } ^ { \mathrm { p r i o r } } A _ { t } \Lambda _ { t - 1 } ^ { - 1 } \eta _ { t - 1 }$ $\Lambda _ { t } ^ { \operatorname { p r i o r } } = \big ( A _ { t } \Lambda _ { t - 1 } ^ { - 1 } A _ { t } ^ { \top } + P _ { t } \big ) ^ { - 1 }$ |
| Posterior / Update | $\mu _ { t } = \mu _ { t } ^ { \operatorname { p r i o r } } + K _ { t } \big ( v _ { t } - C _ { t } \mu _ { t } ^ { \operatorname { p r i o r } } \big )$ | $\Lambda _ { t } = \Lambda _ { t } ^ { \mathrm { p r i o r } } + C _ { t } ^ { \top } \Lambda _ { t } ^ { \mathrm { v } } C _ { t }$ |
| $z _ { t } \mid v _ { 1 : t } \sim \bar { \mathcal { N } ( \mu _ { t } , \Sigma _ { t } ) }$ | $\Sigma _ { t } = ( I - K _ { t } C _ { t } ) \Sigma _ { t } ^ { \operatorname { p r i o r } }$ | $\eta _ { t } = \eta _ { t } ^ { \mathrm { p r i o r } } + C _ { t } ^ { \top } \Lambda _ { t } ^ { \mathrm { v } } v _ { t }$ |
|  | $\begin{array} { c } { K _ { t } = \Sigma _ { t } ^ { \operatorname { p r i o r } } C _ { t } ^ { \top } ( C _ { t } \Sigma _ { t } ^ { \operatorname { p r i o r } } C _ { t } ^ { \top } + } \\ { ( \Lambda _ { t } ^ { \operatorname { v } } ) ^ { - 1 } ) ^ { - 1 } } \\ \end{array}$ |  |

measurement uncertainty.

22

<!-- page 23 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

## D. Theorems and Proofs

**Theorem 1** (Precision Update as a Möbius Transformation). Let $\lambda _ { t }$ be the posterior precision at time t in the diagonal linear-Gaussian model Equation (7)–Equation (9). Define $\phi _ { t } : = \mathbf { k } _ { t } ^ { 2 } \odot \Lambda _ { t } ^ { \mathrm { v } }$ . Then the map $\lambda _ { t - 1 } \mapsto \lambda _ { t }$ is a linear-fractional (Möbius) transform:

$$
\mathbf { \lambda } _ { t } = \mathbf { M } _ { t } ( \mathbf { \lambda } _ { t - 1 } ) = \frac { \mathbf { \alpha } _ { t } \odot \mathbf { \lambda } _ { t - 1 } + \mathbf { \beta } _ { t } } { \mathbf { \gamma } _ { t } \odot \mathbf { \lambda } _ { t - 1 } + \mathbf { \delta } _ { t } } ,\tag{16}
$$

$$
\mathbf { M } _ { t } = \left( \begin{matrix} { \mathbf { \alpha } _ { t } } & { \mathbf { \beta } _ { t } } \\ { \gamma _ { t } } & { \mathbf { \delta } _ { t } } \\ \end{matrix} \right) = \left( \begin{matrix} { 1 + \bar { \operatorname { p } } _ { t } \odot \phi _ { t } } & { \mathbf { \bar { a } } _ { t } ^ { 2 } \odot \phi _ { t } } \\ { \bar { \operatorname { p } } _ { t } } & { \mathbf { \bar { a } } _ { t } ^ { 2 } } \\ \end{matrix} \right) .\tag{17}
$$

Proof of Theorem 1. Consider the 1D (or diagonal) linear–Gaussian state space model

$$
z _ { t } = \bar { a } _ { t } \thinspace z _ { t - 1 } + \varepsilon _ { t } , \qquad \varepsilon _ { t } \sim \mathcal { N } ( 0 , \bar { p } _ { t } ) , \qquad v _ { t } = k _ { t } \thinspace z _ { t } + \nu _ { t } , \qquad \nu _ { t } \sim \mathcal { N } ( 0 , ( \Lambda _ { t } ^ { \operatorname * { v } } ) ^ { - 1 } ) ,
$$

and define the posterior precision $\lambda _ { t } : = \operatorname { V a r } ( z _ { t } \mid v _ { 1 : t } ) ^ { - 1 }$

**Step 1 (Information-form predict/update).**

$$
\begin{aligned} { \mathsf { ( p r e d i c t ) } \quad \lambda _ { t } ^ { \operatorname { p r i o r } } \; = \; \left( \bar { a } _ { t } ^ { 2 } \lambda _ { t - 1 } ^ { - 1 } + \bar { p } _ { t } \right) ^ { - 1 } \; = \; \frac { \lambda _ { t - 1 } } { \bar { a } _ { t } ^ { 2 } + \bar { p } _ { t }   \lambda _ { t - 1 } } , \qquad \mathsf { ( u p d a t e ) } \quad \lambda _ { t } \; = \; \lambda _ { t } ^ { \operatorname { p r i o r } } + k _ { t } ^ { 2 } \Lambda _ { t } ^ { \operatorname { v } } . } \\ \end{aligned}
$$

**Step 2 (Single-step recursion and rearrangement).** Eliminate the intermediate $\lambda _ { t } ^ { \mathrm { p r i o r } }$ to obtain

$$
\lambda _ { t } \; = \; \frac { \lambda _ { t - 1 } } { \bar { a } _ { t } ^ { 2 } + \bar { p } _ { t }   \lambda _ { t - 1 } } \; + \; k _ { t } ^ { 2 } \Lambda _ { t } ^ { \mathrm { v } } \; = \; \frac { \left( 1 + \bar { p } _ { t }   k _ { t } ^ { 2 } \Lambda _ { t } ^ { \mathrm { v } } \right) \lambda _ { t - 1 } + \bar { a } _ { t } ^ { 2 } k _ { t } ^ { 2 } \Lambda _ { t } ^ { \mathrm { v } } } { \bar { p } _ { t }   \lambda _ { t - 1 } + \bar { a } _ { t } ^ { 2 } } .
$$

Hence $\lambda _ { t }$ is a linear–fractional (Möbius) transform of $\lambda _ { t - 1 }$

$$
\lambda _ { t } \; = \; M _ { t } ( \lambda _ { t - 1 } ) \; = \; \frac { \alpha _ { t } \lambda _ { t - 1 } + \beta _ { t } } { \gamma _ { t } \lambda _ { t - 1 } + \delta _ { t } } , \qquad M _ { t } \; = \; \left( \begin{matrix} { \alpha _ { t } } & { \beta _ { t } } \\ { \gamma _ { t } } & { \delta _ { t } } \\ \end{matrix} \right) \; = \; \left( \begin{matrix} { 1 + \bar { p } _ { t } \: \phi _ { t } } & { \bar { a } _ { t } ^ { 2 } \phi _ { t } } \\ { \bar { p } _ { t } } & { \bar { a } _ { t } ^ { 2 } } \\ \end{matrix} \right) ,
$$

where $\phi _ { t } : = k _ { t } ^ { 2 } \Lambda _ { t } ^ { \mathrm { v } }$ . Thus, the precision recursion is a Möbius transformation with the stated matrix form. The diagonal multivariate case follows by applying the same scalar derivation to each diagonal element.

**Corollary 1.1** (Precision Updates via Parallel Prefix Scan). Given $\lambda _ { 0 }$ and matrices $\{ \mathbf { M } _ { t } \} _ { t = 1 } ^ { T }$ from Theorem 1, the posterior precisions $\{ \boldsymbol { \lambda } _ { t } \} _ { t = 1 } ^ { T }$ can be computed by a parallel prefix scan over $\{ \mathbf { M } _ { t } \}$ with $\mathcal { O } ( T )$ work and $\mathcal { O } ( \log T )$ depth.

Proof of Corollary 1.1. By Theorem 1, each precision update is a Möbius transformation: $\lambda_{t} = M_{t}(\lambda_{t-1})$ . Since Möbius transformations compose via matrix multiplication, the precision at time t can be expressed as

$$
\lambda _ { t } = \big ( M _ { t } \circ M _ { t - 1 } \circ \cdots \circ M _ { 1 } \big ) ( \lambda _ { 0 } ) = M _ { 1 : t } ( \lambda _ { 0 } ) ,
$$

where the composition $\textstyle M _ { 1 : t } \: : = \: \prod _ { s = 1 } ^ { t } M _ { s }$ is computed via standard $2 \times 2$ matrix multiplication. Since matrix multiplication is associative, the product $M _ { 1 : T }$ can be computed via a parallel prefix scan (Blelloch, 1990) with $\mathcal { O } ( T )$ work and $\mathcal { O } ( \log T )$ depth on $T$ processors. Once the prefix products $\{ M _ { 1 : t } \} _ { t = 1 } ^ { T }$ are available, each precision $\lambda _ { t } = M _ { 1 : t } ( \lambda _ { 0 } )$ is obtained in $\mathcal { O } ( 1 )$ time, yielding the claimed complexity. □

**Remark** (Practical Implementation). In practice, the parallel prefix scan can be implemented efficiently on modern hardware using frameworks such as JAX’s lax.associative\_scan or PyTorch’s parallel primitives. The $\mathcal { O } ( \log T )$ depth translates to logarithmic wall-clock time on sufficiently parallel hardware, matching the computational efficiency of deterministic SSMs like Mamba while maintaining probabilistic semantics.

23

<!-- page 24 of 35 -->

24

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

Theorem 2 (Mean Update as Affine Transformations). Let $\pmb { \eta } _ { t } : = \lambda _ { t } \odot \pmb { \mu } _ { t }$ be the posterior information mean and $\Lambda _ { t } ^ { \mathrm { v } }$ the value precision. Given the precision path $\{ \lambda _ { t } \}$ , the information mean evolves affinely:

$$
\mathbf { \eta } _ { t } = \underbrace { ( \mathbf { \bar { a } } _ { t } ^ { 2 } + \bar { \mathbf { \mathit { p } } } _ { t } \odot \mathbf { \lambda } _ { t - 1 } ) ^ { - 1 } \odot \mathbf { \bar { a } } _ { t } } _ { \mathbf { f } _ { t } \quad ( \mathit { h i s t o r y - d e p e n d e n t f o r g e t \: g a t e } ) } \odot \mathbf { \eta } _ { t - 1 } \quad + \quad \underbrace { \mathbf { k } _ { t } \odot \mathbf { \Lambda } _ { t } ^ { \vee } \odot \mathbf { v } _ { t } } _ { \mathit { t o k e n \: e \nu i d e n c e } } .\tag{19}
$$

Proof of Theorem 2. Write the information parameters as $\eta _ { t } : = \Lambda _ { t } \mu _ { t }$ and let $\Lambda _ { t } ^ { \mathrm { v } }$ denote the value precision. The information-form measurement update is

$$
\Lambda _ { t } \; = \; \Lambda _ { t } ^ { \mathrm { p r i o r } } + k _ { t } ^ { 2 } \Lambda _ { t } ^ { \mathrm { v } } , \qquad \eta _ { t } \; = \; \eta _ { t } ^ { \mathrm { p r i o r } } + k _ { t }   \Lambda _ { t } ^ { \mathrm { v } }   v _ { t } ,
$$

so the observation contribution is affine with coefficient $k _ { t }   \Lambda _ { t } ^ { \mathrm { v } }$

For the time-prediction of the information mean, use $\mu _ { t } ^ { \mathrm { p r i o r } }   =   \bar { a } _ { t }   \mu _ { t - 1 } \; \mathrm { a n d } \; \eta _ { t } ^ { \mathrm { p r i o r } }   =   \Lambda _ { t } ^ { \mathrm { p r i o r } } \mu _ { t } ^ { \mathrm { p r i o r } }$ . Eliminating the means gives

$$
\eta _ { t } ^ { \mathrm { p r i o r } } \; = \; \Lambda _ { t } ^ { \mathrm { p r i o r } }   \bar { a } _ { t }   \mu _ { t - 1 } \; = \; \Lambda _ { t } ^ { \mathrm { p r i o r } }   \bar { a } _ { t }   \Lambda _ { t - 1 } ^ { - 1 }   \eta _ { t - 1 } .
$$

Hence, given the (known) precision path $\{ \Lambda _ { t } , \Lambda _ { t } ^ { \mathrm { p r i o r } } \}$

$$
\eta _ { t } \; = \; \underbrace { \big ( \Lambda _ { t } ^ { \operatorname { p r i o r } } \bar { a } _ { t } \: \Lambda _ { t - 1 } ^ { - 1 } \big ) } _ { f _ { t } } \: \eta _ { t - 1 } \; + \; k _ { t } \: \Lambda _ { t } ^ { \operatorname { v } } v _ { t } , \qquad \mu _ { t } \; = \; \Lambda _ { t } ^ { - 1 } \eta _ { t } .
$$

Finally, substituting the information-form predict step $\Lambda _ { t } ^ { \mathrm { p r i o r } } = \Lambda _ { t - 1 } / ( \bar { a } _ { t } ^ { 2 }   +   \bar { p } _ { t }   \Lambda _ { t - 1 } )$ (Step 1 of the proof of Theorem 1) eliminates $\Lambda _ { t } ^ { \mathrm { p r i o r } }$ from the forget gate,

$$
f _ { t } \; = \; \Lambda _ { t } ^ { \mathrm { p r i o r } }   \bar { a } _ { t }   \Lambda _ { t - 1 } ^ { - 1 } \; = \; \frac { \bar { a } _ { t } } { \bar { a } _ { t } ^ { 2 } + \bar { p } _ { t }   \Lambda _ { t - 1 } } \; = \; \big ( \bar { a } _ { t } ^ { 2 } + \bar { p } _ { t }   \Lambda _ { t - 1 } \big ) ^ { - 1 } \bar { a } _ { t } ,
$$

which is exactly the forget gate in the statement of Theorem 2. This proves the claimed affine form.

**Corollary 2.2** (Posterior-mean recursion as a gated RNN update). The moment-form posterior mean $\pmb { \mu } _ { t } = \pmb { \eta } _ { t } \oslash \lambda _ { t }$ of the information recursion in Theorem 2 satisfies the gated recurrence

$$
\mathbf { \mu } _ { t } = \bar { \mathbf { a } } _ { t } \odot \Big ( \mathbf { 1 } - \frac { \mathbf { k } _ { t } ^ { 2 } \odot \Lambda _ { t } ^ { \vee } } { \lambda _ { t } } \Big ) \odot \mathbf { \mu } _ { t - 1 } \; + \; \frac { \mathbf { k } _ { t } \odot \Lambda _ { t } ^ { \vee } \odot \mathbf { v } _ { t } } { \lambda _ { t } } ,\tag{20}
$$

the diagonal/scalar instance of the KLA state update in Table 3.

Proof of Corollary 2.2. By Theorem $\begin{array} { r } { 2 , \eta _ { t } = f _ { t }   \eta _ { t - 1 } + k _ { t }   \Lambda _ { t } ^ { \mathrm { v } }   v _ { t } } \end{array}$ with forget gate $f _ { t } = \lambda _ { t } ^ { \mathrm { p r i o r } }   a _ { t }   \lambda _ { t - 1 } ^ { - 1 }$ . By Step 1 of the proof of Theorem 1, the predicted precision is

$$
\lambda _ { t } ^ { \operatorname { p r i o r } } \; = \; \frac { \lambda _ { t - 1 } } { a _ { t } ^ { 2 } + p _ { t } \: \lambda _ { t - 1 } } \; = \; \rho _ { t } \: \lambda _ { t - 1 } , \qquad \lambda _ { t } \; = \; \lambda _ { t } ^ { \operatorname { p r i o r } } + k _ { t } ^ { 2 } \: \Lambda _ { t } ^ { \operatorname { v } } .
$$

Substituting $\eta _ { t - 1 } = \lambda _ { t - 1 }   \mu _ { t - 1 }$ and $\mu _ { t } = \eta _ { t } / \lambda _ { t } ,$ and using $f _ { t }   \lambda _ { t - 1 } = \lambda _ { t } ^ { \mathrm { p r i o r } }   a _ { t } ,$

$$
\mu _ { t } \; = \; \frac { \lambda _ { t } ^ { \operatorname { p r i o r } } \mathop { a _ { t } } \mu _ { t - 1 } + k _ { t } \operatorname { \Lambda _ { t } ^ { v } } v _ { t } } { \lambda _ { t } } .
$$

Since $\lambda _ { t } ^ { \mathrm { p r i o r } } = \lambda _ { t } - k _ { t } ^ { 2 }   \Lambda _ { t } ^ { \mathrm { v } }$ , we have $\lambda _ { t } ^ { \mathrm { p r i o r } } / \lambda _ { t } = 1 - k _ { t } ^ { 2 }   \Lambda _ { t } ^ { \mathrm { v } } / \lambda _ { t }$ , hence

$$
\mu _ { t } \: = \: a _ { t } \Big ( 1 - \frac { k _ { t } ^ { 2 } \: \Lambda _ { t } ^ { \operatorname { v } } } { \lambda _ { t } } \Big ) \mu _ { t - 1 } + \frac { k _ { t } \: \Lambda _ { t } ^ { \operatorname { v } } } { \lambda _ { t } } \: v _ { t } ,
$$

the claimed gated recurrence. The diagonal multivariate case applies elementwise.

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">kt k ii</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">at ≡ a,</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">pt = ;</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">λ0  η0  0,</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Theorem 3 (Convolutional Form for Deterministic LTI Systems). Under the conditions: (i) time-invariant dynamics, ≡ ; ( ) deterministic dynamics, process noise 0 and (iii) zero initial conditions = = both the precision and information mean updates reduce to block-Toeplitz convolutions computable in O(T log T) time via FFT/NTT:</span></small>

<!-- page 25 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

**Precision updates:** $\begin{array} { r } { \mathbf { \Lambda } _ { t } = \sum _ { s = 0 } ^ { t } \mathbf { a } ^ { - 2 ( t - s ) } \odot \mathbf { k } ^ { 2 } \odot \mathbf { \Lambda } _ { s } ^ { \mathrm { v } } } \end{array}$

**Information mean updates:** $\begin{array} { r } { \pmb { \eta } _ { t } = \mathbf { k } \odot \sum _ { s = 0 } ^ { t } \mathbf { a } ^ { - ( t - s ) } \odot \mathbf { \Lambda } _ { s } ^ { \mathrm { v } } \odot \mathbf { v } _ { s } , \qquad \pmb { \mu } _ { t } = \mathbf { \Lambda } _ { t } ^ { - 1 } \odot \pmb { \eta } _ { t } } \end{array}$

Proof of Theorem 3. When $p _ { t } = 0$ (deterministic dynamics), the Möbius transformation from Theorem 1 simplifies. Specifically, with zero process noise, the precision recursion becomes $\lambda_{t}=a^{-2}\lambda_{t-1}+k^{2}\Lambda_{t}^{\mathrm{v}}$ . For time-invariant a and $k ,$ this unrolls to:

$$
\lambda _ { t } = a ^ { - 2 t } \lambda _ { 0 } + k ^ { 2 } \sum _ { s = 0 } ^ { t } a ^ { - 2 ( t - s ) } \Lambda _ { s } ^ { \operatorname * { v } }
$$

which is a discrete convolution with kernel $\kappa [ n ] = k ^ { 2 } a ^ { - 2 n }$

Similarly, from Theorem 2, when $p _ { t }   =   0$ we have $f _ { t }   =   a ^ { - 1 }$ constant, so the information mean recursion $\eta _ { t } =$ $a^{-1} \eta_{t-1} + k \Lambda_{t}^{\mathrm{v}} v_{t}$ unrolls to:

$$
\eta _ { t } = k   \sum _ { s = 0 } ^ { t } a ^ { - ( t - s ) }   \Lambda _ { s } ^ { \operatorname * { v } }   v _ { s } .
$$

which is also a convolution with kernel $h [ n ] = k   a ^ { - n }$

Both convolutions have Toeplitz structure and can be computed via FFT in $\mathcal { O } ( \log T )$ parallel time using the convolution theorem. □

**Remark** (Practical Note). While theoretically interesting, the convolutional form is primarily relevant for perfectly deterministic systems $( \mathbf { p } = \mathbf { 0 } ) .$ . In practice, KLA uses the more general parallel scan formulation (Corollary 1.1) which handles stochastic dynamics $( \mathbf { p } _ { t } > \mathbf { 0 } )$ efficiently.

25

<!-- page 26 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

**Corollary 2.1** (Mean Updates via Parallel Prefix Scan). The posterior information means $\{ \eta _ { t } \} _ { t = 1 } ^ { T }$ are computable via parallel prefix scan over the affine transformations in Theorem $2$ in $\mathcal { O } ( T )$ work and $\mathcal { O } ( \log T )$ depth.

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Proof of Corollary 2.1. From Theorem $^ { 2 , }$ the information mean update has the affine form:
$\eta _ { t } = f _ { t } \eta _ { t - 1 } + k _ { t } \Lambda _ { t } ^ { \operatorname * { v } } v _ { t }$
where $\begin{array} { r } { f _ { t } = \frac { a _ { t } } { a _ { t } ^ { 2 } + p _ { t } \lambda _ { t - 1 } } } \end{array}$ (which simplifies to $a ^ { - 1 }$ when $p _ { t } = 0 ) .$
Define the binary associative operator $\oplus$ on pairs $( f , b )$ by:
$( f _ { 2 } , b _ { 2 } ) \oplus ( f _ { 1 } , b _ { 1 } ) = ( f _ { 2 } f _ { 1 } , f _ { 2 } b _ { 1 } + b _ { 2 } )$
This is the standard associative operator for affine transformations.
The composed transformation at time t is:
$( f _ { 1 : t } , b _ { 1 : t } ) = ( f _ { t } , k _ { t } \Lambda _ { t } ^ { \vee } v _ { t } ) \oplus ( f _ { t - 1 } , k _ { t - 1 } \Lambda _ { t - 1 } ^ { \vee } v _ { t - 1 } ) \oplus \cdots \oplus ( f _ { 1 } , k _ { 1 } \Lambda _ { 1 } ^ { \vee } v _ { 1 } )$
which gives $\eta _ { t } = f _ { 1 : t } \eta _ { 0 } + b _ { 1 : t } .$
Since $\oplus$ is associative, the sequence of compositions can be computed via a parallel prefix scan (Blelloch, 1990) with
$\mathcal { O } ( T )$ work and $\mathcal { O } ( \log T )$ depth. Once all information means $\{ \eta _ { t } \} _ { t = \frac { 1 } { 2 } } ^ { T }$ are computed, the posterior means are obtained
by normalising with the precision path from Corollary 1.1: $\mu _ { t } = \Lambda _ { t } ^ { - 1 } \eta _ { t }$ □
</div>

–appendices continue on next page–

26

<!-- page 27 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

## E. Additional Empirical Results

## E.1. Ablation on the Importance of Process Noise Parameter

We conduct an ablation that isolates the process-noise parameter by fixing $\mathbf { p } _ { t } = 0$ (deterministic dynamics) while leaving the rest of KLA unchanged — in particular its adaptive, input-dependent observation operator $\mathbf { k } _ { t } .$ Setting $\mathbf { p } _ { t } = 0$ freezes the state-dependent factor $\rho _ { t }$ in the Möbius precision recurrence to a constant and collapses it to a fixed-gate linear update; the recurrence is still a parallel prefix scan with $\mathcal { O } ( T )$ work and $\mathcal { O } ( \log T )$ depth, but its gating is no longer history-dependent. (The stronger convolutional form of Theorem 3, computable via FFT, requires both $\mathbf { p } _ { t } = 0$ and a time-invariant observation operator $\mathbf { k } _ { t } \equiv \mathbf { k } ;$ with the adaptive $\mathbf { k } _ { t }$ retained here the ablated system is linear but not time-invariant.) This ablation investigates whether the nonlinear gating supplied by process noise translates into practical benefits.

Table 6 compares full KLA (learnable, time-invariant process noise p) against a deterministic variant with process noise fixed to zero $\scriptstyle ( \mathbf { p } _ { t } = 0$ , but retaining observation variance $( \Lambda ^ { \mathrm { v } } ) ^ { - 1 } )$ , which collapses the Möbius precision recurrence to a fixed-gate linear update. In the single-block MAD-Lab baseline setting the memorisation and recall tasks are essentially saturated for every architecture and show little cross-method variance (Figure 5a); the skills that actually discriminate between models are Compression, Fuzzy Recall, and Selective Copy. Turning process noise off degrades exactly these three hardest tasks, while leaving memorisation, context recall, and noisy recall at ∼100%: Selective Copy and Compression each fall by more than 10 points (−14.9 and −12.1, respectively) and Fuzzy Recall by 2.5, for a 4.7-point average drop.

Table 6. Process-noise ablation on the MAD-Lab suite (accuracy $\% , \uparrow )$ . Full KLA (learnable, time-invariant process noise p) versus a deterministic variant with $\mathbf { p } _ { t } \mathbf { = } 0 ,$ which collapses the Möbius precision recurrence to a fixed-gate linear update. With-noise baselines are the single-block MAD results of Figure 5a. Removing process noise leaves memorisation and exact recall unchanged but degrades the selection-heavy tasks (Selective Copy, Compression).

| KLA variant | Compr. | Mem. | CR | NR | Fuzzy | Sel. Copy | Avg. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Learnable p (full) | 85.03 | 98.87 | 99.95 | 99.93 | 45.70 | 90.67 | 86.69 |
| (deterministic) $\mathbf { p } _ { t } \mathbf { = } 0$ | 72.91 | 100.00 | 100.00 | 100.00 | 43.21 | 75.73 | 81.98 |
| $\Delta \: ( \mathrm { z e r o - f u l l } )$ | -12.12 | +1.13 | +0.05 | +0.07 | -2.49 | -14.94 | -4.71 |

These drops move KLA from best-in-class to near the bottom of the field on the very skill it is designed for: on Selective Copy the deterministic variant (75.7) trails every baseline except mLSTM (Figure 5a), erasing KLA’s selection-underuncertainty advantage. The effect is more pronounced at the larger pretraining scale of Section 5.5, with longer contexts and multiple stacked KLA blocks: there, fixing $\mathbf { p } _ { t } \mathbf { = } 0$ frequently destabilises training and diverges to NaNs, as the precision recursion degenerates into a linear scan in which the posterior precision $\lambda _ { t }$ grows unbounded and the nonlinear, historydependent gating (Equation (18)) is lost; a non-zero process noise caps the accumulated precision and restores a fading, well-conditioned memory. A theoretical investigation of the stability properties of the system, particularly regarding Riccati controllability and observability, and the role of $\mathbf { p } _ { t }$ in system stabilisation, represents an interesting direction for future work.

## E.2. Long-Context Associative Recall (Full Sweep)

Multi-Query Associative Recall (MQAR) (Arora et al., 2023) is particularly demanding for fixed-size recurrent architectures, as it directly tests their capacity to store and retrieve multiple key–value associations — a fundamental bottleneck often limited by state dimensionality. Following the Zoology benchmark (Arora et al., 2023), we evaluate on a considerably harder configuration than typically studied: sequence length $T = 2 0 4 8$ with vocabulary size $V = 2 5 6$ (matching or exceeding model dimensions; see Table 9).

Figure 6a reveals distinct scaling behaviours across architectures. KLA consistently outperforms Mamba across all dimensions and substantially outperforms GLA, which fails to learn the task under this extreme setting. At lower dimensions (d = 64, 128), GDN performs best; its delta-rule mechanism is specifically designed for strong associative recall at limited capacity (Yang et al., 2024), and it operates with a slightly higher effective state size (see Table 12). At $d = 2 5 6$ , KLA outperforms all baselines and reaches near-perfect accuracy $( > 9 5 \% )$

We hypothesise that uncertainty-weighted updates help mitigate state “saturation” under heavy key–value load. Unlike purely additive accumulators, KLA’s fractional-linear (Möbius) precision updates (Equation (18)) adaptively down-weight observations based on posterior uncertainty: when the latent state becomes saturated with many associations, high-confidence

27

<!-- page 28 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

historical information naturally suppresses unreliable new observations. This provides an implicit, learned compression mechanism, analogous to selective pattern storage in high-capacity associative memories (Storkey & Valabregue, 1997), without requiring explicit dimension scaling.

## E.3. Runtime Scaling

**Setup.** We benchmark forward-only runtimes for three KLA implementations: a recurrent (time-stepped) Kalman update, the built-in Torch associative scan, and a custom Triton associative scan kernel. All measurements use Torch 2.9.1 on an NVIDIA A100 (80GB), hidden size 960, and float32 precision. The forward-only pass uses a batch size of 1, simulating test-time prompt processing for a 182 million parameter model—critical for deploying sequence models in production settings.

**Results.** Figure 9 shows that the scan-based implementations scale efficiently with sequence length compared to the recurrent counterparts. These results confirm that information-form filtering can be implemented with the same scan-parallel profile as modern SSM/GLA-style mixers, making KLA practical for long-context prompt processing.

![Chart block](doc:fd54116/tier:basic/page:28/block:6)

Figure 9. Forward pass (prompt processing) runtime scaling. Wall-clock runtime of KLA implementations across sequence lengths during forward-only pass. Torch Scan uses torch.\_higher\_order\_ops.associative\_scan; Triton Scan uses custom forward kernels.

## E.4. Equivalent Attention Matrix

As shown in Theorem 2, the information-mean recurrence $\eta _ { t } = f _ { t }   \eta _ { t - 1 } + k _ { t }   \Lambda _ { t } ^ { \mathrm { v } }   v _ { t }$ (Equation (19)) can be unrolled into a lower-triangular attention matrix W whose entries are products of history-dependent forget gates $f _ { s } ,$ , keys $k _ { j }$ , and observation precisions $\Lambda _ { j } ^ { \mathrm { v } }$ . Folding in the output readout query q and posterior precision scaling $\lambda ^ { - 1 }$ gives the full per-channel sequence transformation $\mathbf { M } _ { \mathrm { s e q } } = \mathrm { d i a g } ( \mathbf { q } \odot \lambda ^ { - 1 } )$ W, so that $\mathbf { y } = \mathbf { M } _ { \mathrm { s e q } }   \mathbf { v }$ (plus init-state terms). Figure 10 visualises this two-step structure.

## E.5. Kalman Attention Map Visualisation

Unrolling the information-mean recurrence equation 19 yields the lower-triangular matrix W described in Section E.4; folding in the readout query $\mathbf { q } _ { t }$ and precision scaling $\lambda ^ { - 1 }$ gives the per-channel sequence transformation $\mathbf { M } _ { \mathrm { s e q } } = \mathrm { d i a g } ( \mathbf { q } \odot$ $\lambda ^ { - 1 } )$ W (cf. Figure 10). Because $\mathbf { M } _ { \mathrm { s e q } }$ is lower-triangular, it has the same causal structure as a standard attention matrix; we therefore call it the Kalman Attention Matrix.

Figures 11 to 13 visualise the Kalman attention patterns learned by KLA on three MAD-Lab tasks, each showing four randomly chosen channels. The attention weight at position $( t , s )$ reflects how much the posterior mean at step t is influenced by the observation at step s, weighted by the learned precision ratio.

These visualisations demonstrate that KLA learns task-appropriate attention patterns: selective retrieval for copying tasks, channel specialisation for recall, and uniform retention for memorization—all while maintaining the causal structure inherent to the Kalman filter formulation.

28

<!-- page 29 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

![Image block](doc:fd54116/tier:basic/page:29/block:2)

Figure 10. **Block architecture and equivalent attention form.** Left: The block architecture follows the fused-MLP design of Mamba, with the Kalman Filter as a drop-in replacement for any SSM/Attention primitive. Right: Unrolling the information-mean recurrence (Equation (19): $\eta _ { t } = f _ { t }   \eta _ { t - 1 } + k _ { t }   \Lambda _ { t } ^ { \mathrm { v } }$ vt) yields a lower-triangular matrix W whose entries are products of history-dependent forget gates $f _ { s } , \mathrm { k e y s } \; k _ { j }$ , and observation precisions $\Lambda _ { j } ^ { \mathrm { v } }$ . Applying the output readout query $q _ { i }$ and posterior precision $\lambda _ { i } ^ { - 1 ^ { \prime } }$ gives the full sequence transformation $\mathbf { M } _ { \operatorname { s e q } } = \operatorname { d i a g } ( \mathbf { q } \odot \lambda ^ { - 1 } )$ W—the precision terms being unique to KLA and absent in standard SSMs/GLA.

![Image block](doc:fd54116/tier:basic/page:29/block:4)

Figure 11. Attention maps for Selective Copying (sequence length 256). The model learns sparse, intermittent vertical bands, attending strongly to a small set of task-relevant positions (mostly copy positions). They either activate or suppress these relevant positions. Differences across channels indicate channel-level specialisation in which positions are retrieved.

29

<!-- page 30 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

![Image block](doc:fd54116/tier:basic/page:30/block:2)

Figure 12. Attention maps for In-Context Recall (sequence length 128). The patterns are sparse and “pointer-like”: within each channel, attention concentrates on a small set of source positions (vertical bands) across many target steps, with a mostly low-activation background. Channels show specialisation trends.

![Image block](doc:fd54116/tier:basic/page:30/block:4)

Figure 13. Attention maps for Memorization (sequence length 32). The smoother, more gradual decay reflects the task’s requirement to maintain information uniformly across the sequence. All channels show similar patterns, indicating that memorization benefits from redundant, distributed storage rather than selective attention.

30

<!-- page 31 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

Table 7. Mapping from language skills/capabilities to the synthetic probe tasks. Green ✓ indicates the primary probes/tasks for these skills.

| Language Skill / Capability | In-context (MQAR) | Fuzzy Recall | Noisy Recall | Selective Copy | Com-pression | Memo-rization |
| --- | --- | --- | --- | --- | --- | --- |
| Prompt-level associative retrieval &amp; in-context learning | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| (bindings, multi-query, remapping, basic composition) |  |  |  |  |  |  |
| Selective attention &amp; noise robustness | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ |
| (noisefiltering, long-context stability, calibration) |  |  |  |  |  |  |
| Ordered copying &amp; pointer-like control flow | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ |
| (order-sensitive working memory) |  |  |  |  |  |  |
| Information aggregation/bottlenecking | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ |
| (token concatenationfor downstream decoding) |  |  |  |  |  |  |
| Parametric memory of stable facts | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ |
| (weight-based knowledge) |  |  |  |  |  |  |

## F. Datasets and Benchmarks Used

## F.1. MAD LM Suite

To evaluate KLA as a language-modelling primitive, we use a standardised suite of six discrete token manipulation tasks. We adopt the MAD framework (Poli et al., 2024), which consolidates synthetic tasks from prior work into a common specification of data generation, splits, and evaluation. Each task probes a distinct capability (associative retrieval, span compositionality, noise robustness, ordered copying, single-token information aggregation, and parametric memory), allowing us to disentangle model strengths and weaknesses across language skills (see Table 7).

We use the baseline configuration from the MAD framework for all six tasks. Table 8 summarises the key parameters for each task.

Table 8. Baseline configurations for the six MAD tasks used in our experiments.

<table><tbody><tr><td rowspan="2">Parameter</td><td rowspan="2">In-context (MQAR)</td><td rowspan="2">Fuzzy Recall</td><td rowspan="2">Noisy Recall</td><td rowspan="2">Selective Copy</td><td rowspan="2">Compression</td><td rowspan="2">Memorization</td></tr><tr></tr><tr><td>Vocab size</td><td>16</td><td>16</td><td>16</td><td>16</td><td>16</td><td>256</td></tr><tr><td>Training seqs</td><td>12,800</td><td>12,800</td><td>12,800</td><td>12,800</td><td>12,800</td><td>256</td></tr><tr><td>Sequence length</td><td>128</td><td>128</td><td>128</td><td>256</td><td>32</td><td>32</td></tr><tr><td>Noise tokens (%)</td><td>-</td><td>-</td><td>20%</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Key/value split</td><td>8/8</td><td>8/8</td><td>8/8</td><td>-</td><td>-</td><td>128/128</td></tr></tbody></table>

**Additional task-specific settings:** Selective Copy (SC) uses num\_copy=16; In-Context Recall (CR) and Fuzzy Recall (FR) use multi\_query=True; FR uses motif sizes $k = v = 3 ;$ Noisy Recall (NR) uses noise\_vocab=16 with noise fraction 0.2.

## F.1.1. TASK DESCRIPTIONS

**In-context recall (MQAR).** Sequences consist of key-value pairs with separate vocabularies. The model must predict values for keys that appeared earlier in the sequence. Key-value mappings are randomly shuffled between sequences, forcing the model to learn in-context rather than memorising fixed associations.

**Fuzzy in-context recall.** An extension of in-context recall where keys and values are represented by variable-length spans (1–3 tokens). This tests the model’s ability to handle compositional keys and maintain associations across multi-token representations.

**Noisy in-context recall.** Similar to in-context recall, but with 20% of tokens from a separate noise vocabulary randomly inserted. This evaluates the model’s robustness to irrelevant information and selective attention capabilities.

**Selective copying.** Sequences contain random tokens interspersed with special [blank] and [insert] tokens. The model must copy non-special tokens to [insert] positions in order, while learning to ignore tokens near [blank] markers. This tests selective memorisation and order-preserving working memory.

31

<!-- page 32 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

**Compression.** Sequences of random tokens ending with a compression token [c]. The model must compress all sequence information into the representation at the compression token position, such that a fixed two-layer MLP can reconstruct any input token given the compressed representation plus a positional encoding.

**Memorization.** A fixed key-value dictionary is used across all sequences. In each sequence, keys appear with their values masked by [insert] tokens. The model must learn the fixed mappings from the training data, as values never appear in the input during training.

## F.1.2. STANDARD TRAINING SETUP IN MAD FRAMEWORK

All tasks use the same architectural scaffolding and training procedure. Training hyperparameters are detailed in Section G.

For most tasks, the training objective is standard next-token prediction via log likelihood (cross-entropy loss). The **Compression** task uses a different setup: the model’s output at the compression token position is passed through a separate two-layer MLP decoder (dimensions [240, 120]) along with a positional encoding to reconstruct each token in the sequence. During training, the model learns to compress the entire sequence into a single representation that enables accurate reconstruction.

All models use a single-layer architecture with a model dimension $d _ { \mathrm { m o d e l } } = 1 2 8$ and an effective state size of 2048.

## F.2. Long-Context MQAR

Table 9 lists the data configuration for the long-context MQAR benchmark task (Arora et al., 2023).

Table 9. Long-Context MQAR data parameters.

<table><tr><td colspan="5">Long-Context Multi-Query Associative Recall (MQAR)</td></tr><tr><td>Setting</td><td>Seq. length</td><td>Vocab size</td><td>Training seqs</td><td>Eval seqs</td></tr><tr><td>CR (hard)</td><td>2,048</td><td>256</td><td>12,800</td><td>1,280</td></tr></table>

32

<!-- page 33 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

## G. Implementation Details

## G.1. Experimental Protocol

**Statistical significance.** For the synthetic and state-tracking experiments we report results averaged over 5 random seeds to ensure statistical reliability, with all model comparisons using the same random seeds to ensure fairness; for these tasks we report the mean performance across seeds. For the A5 state tracking task, we consider a task solved if the model achieves $\geq 9 0 \%$ accuracy in at least one of the five seeds. The language-modelling pretraining experiments of Section 5.5 are the exception: following standard pretraining practice, each model is trained once owing to its substantially higher compute cost.

**Open-source code.** The complete implementation, including all custom kernels and experimental code, is publicly available at [github.com/vaisakh-shaj/kalman-linear-attention](https://github.com/vaisakh-shaj/kalman-linear-attention) to facilitate reproducibility and future research.

## G.2. Training Hyperparameters

We use default settings unless specifically stated otherwise. Table 10 lists the training configuration used across all experiments.

Table 10. Training Hyperparameters (fixed across all models and tasks)

| Hyperparameter | Value |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | 1 × 10<sup>-3</sup> |
| Learning rate schedule | None |
| Maximum epochs | 750 |
| Early stopping patience | 70 epochs |
| Gradient clipping | 5.0 |
| Weight decay | 0.0 |
| Precision | 32-bit float |

**KLA-specific settings:** We use encoder MLP hidden dimension = 120, decoder MLP dimensions = [240, 120], process noise scale $\mathbf { p } = 0 . 0 1$ (initial value), discretisation timestep range $\Delta _ { t } \in [ 0 . 0 0 1 , 0 . 1 ]$ , causal convolution kernel $\mathrm { s i z e } = 4 .$ , and Monte Carlo samples = 10 (used for KLA probabilistic decoding; see Figure 5a).

## G.3. MAD-Lab Hyperparameters

To ensure fair comparison, all models are configured with equal effective state sizes by adjusting architecture-specific expansion parameters. For each model dimension, we match the total number of parameters used for state representation across architectures. Note that GatedDeltaNet does not allow exact state-size matching due to constraints on the minimum number of heads and the requirement that expanded key and value dimensions be multiples of 16 or 32. Hence, we assign GatedDeltaNet the next-largest feasible value compared to the other baselines. Table 11 shows the dimensional configuration for each architecture.

Table 11. Model Dimensions (configured for equal state size $S = 2 0 4 8 )$

| Model | # Blocks | d<sub>model</sub> | d<sub>state</sub> | Other | S |
| --- | --- | --- | --- | --- | --- |
| KLA (Ours) | 1 | 128 | 8 | expand=1 | 2048 |
| Mamba | 1 | 128 | 16 | expand=1 | 2048 |
| GatedDeltaNet | 1 | 128 | - | e<sub>k</sub>=0.5, e<sub>v</sub>=1.0, H=4 | 2048 |
| GLA | 1 | 128 | - | e<sub>k</sub>=0.5, e<sub>v</sub>=1.0, H=4 | 2048 |
| mLSTM | 1 | 128 | - | H=16, proj_factor=2.0 | 2048 |

Batch size: We use a batch size of 172 for all MAD-Lab experiments.

## G.4. MQAR Hyperparameters

For the MQAR (hard) experiments, we evaluate across three model dimensions with equal state sizes per dimension. All models use 2 layers (repeated blocks). As in the MAD-Lab setup, GatedDeltaNet is given the nearest feasible configuration

33

<!-- page 34 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

(see above). Table 12 lists the configuration for each architecture at each dimension.

Table 12. MQAR Model Configurations (state-matched per dimension)

<table><tr><td>Model</td><td># Blocks</td><td> $d _ { \mathrm { m o d e l } }$ </td><td> $d _ { \mathrm { s t a t e } }$ </td><td>Other</td><td>State Size</td></tr><tr><td colspan="6">d = 64 (batch size = 64)</td></tr><tr><td>KLA</td><td></td><td>64</td><td>16</td><td>expand=1</td><td>2,048</td></tr><tr><td>Mamba</td><td></td><td>64</td><td>16</td><td>expand=2</td><td>2,048</td></tr><tr><td>GatedDeltaNet</td><td>222</td><td>64</td><td></td><td> $e_{k}=0.75,e_{v}=1.5,H=2$ </td><td>2,304</td></tr><tr><td>GLA</td><td>2</td><td>64</td><td>1</td><td> $e_{k}=1.0, e_{v}=1.0, H=4$ </td><td>2,048</td></tr><tr><td colspan="6">d = 128 (batch size = 32)</td></tr><tr><td>KLA</td><td></td><td>128</td><td>16</td><td>expand=1</td><td>4,096</td></tr><tr><td>Mamba</td><td></td><td>128</td><td>16</td><td>expand=2</td><td>4,096</td></tr><tr><td>GatedDeltaNet</td><td>222</td><td>128</td><td></td><td> $e _ { k } { = } 0 . 7 5 ,   e _ { v } { = } 1 . 5 ,   H { = } 4$ </td><td>4,608</td></tr><tr><td>GLA</td><td>2</td><td>128</td><td></td><td> $e _ { k } { = } 0 . 5 , e _ { v } { = } 1 . 0 , H { = } 4$ </td><td>4,096</td></tr><tr><td colspan="6">d = 256 (batch size = 16)</td></tr><tr><td>KLA</td><td>2</td><td>256</td><td>16</td><td>expand=1</td><td>8,192</td></tr><tr><td>Mamba</td><td></td><td>256</td><td>16</td><td>expand=2</td><td>8,192</td></tr><tr><td>GatedDeltaNet</td><td>22</td><td>256</td><td>一</td><td> $e_{k}=0.75,e_{v}=1.5,H=8$ </td><td>9,216</td></tr><tr><td>GLA</td><td>2</td><td>256</td><td></td><td> $e _ { k } { = } 0 . 2 5 ,   e _ { v } { = } 1 . 0 ,   H { = } 4$ </td><td>8,192</td></tr></table>

## G.5. A5 State Tracking Hyperparameters

For the A5 state tracking experiments (Section 5.4), we use $d _ { \mathrm { m o d e l } } = 1 0 2 4$ and $d _ { \mathrm { s t a t e } } = 1 6$ for KLA. We train for up to 500 epochs with early stopping (patience 50), and a learning rate of $3 \times 1 0 ^ { - 4 }$ , and we evaluate over 5 seeds. Values for the baselines are reported as in Merrill et al. (2024).

## G.6. Language-Modelling Pretraining and Evaluation Details

This appendix gives the pretraining and evaluation details for the language-modelling experiments of Section 5.5 (results in Table 4). Our pretraining pipeline - data loading, the AdamW parameter grouping, the µP-style learning-rate scaling, and the trapezoidal learning-rate schedule - follows the nanochat recipe (Karpathy, 2025), which we adapt to our two academic compute budgets and to KLA’s state-space parameters.

**Compute.** All language-modelling models were trained on NVIDIA GH200 Grace Hopper Superchips on the Isambard-AI National AI Research Resource (AIRR) (McIntosh-Smith et al., 2024).

**Pretraining corpus and objective.** All models are pretrained on FineWeb-Edu (Penedo et al., 2024) with the standard next-token-prediction (cross-entropy) objective in single precision (fp32); only the token-embedding table is stored in bfloat16 for memory, while all computation - including the parallel scan - runs in fp32. We use the nanochat BPE tokenizer (Karpathy, 2025) with a vocabulary of 32,768 tokens, trained on the pretraining corpus. We train at two academic scales: a 45M-parameter model on 1.8B tokens and a 180M-parameter model on 10.9B tokens, in both cases following an approximately Chinchilla-style token budget (Hoffmann et al., 2022).

**Models and baselines.** Both the 45M and 180M models use a 12-layer backbone, and all architectures are parametermatched at each scale. We compare four standalone mixers - GPT (softmax attention), Mamba, Gated DeltaNet (GDN), and KLA- and the hybrid GPT+KLA, in which only the final attention layer of the GPT backbone is replaced by a KLA block (Section 5.5). Baseline state/expansion settings are matched following the conventions in Section G.3; we report the KLA-specific per-scale configuration in Table 13.

**Optimisation.** Following nanochat (Karpathy, 2025), all parameters are optimised with AdamW $( \beta = ( 0 . 8 , 0 . 9 5 )$ $\epsilon = 1 0 ^ { - 1 0 } )$ and gradient clipping 3.0 (Section 5.6); the Muon optimiser is disabled. Parameters are partitioned into groups - token embeddings, the unembedding (LM head), 2-D hidden weights, 1-D parameters, and the state-space parameters $( \lambda , \Delta , \mathbf { q } , A )$ - and the state-space group is trained at 0.1× the hidden learning rate with zero weight decay, reflecting its higher sensitivity inside the recurrent scan. Base learning rates are tuned at a reference width $d _ { \mathrm { m o d e l } } = 7 6 8$ and token batch

34

<!-- page 35 of 35 -->

Parallel, Scalable and Efficient Bayesian Filters for Language Modelling

size $B = 2 ^ { 1 9 }$ , and transferred to other widths and batch sizes by the $\mu \mathrm { P } \mathrm { - s t y l e }$ factor $\sqrt { 7 6 8 / d _ { \mathrm { m o d e l } } }$ (Yang et al., 2021) and the Adam batch-scaling factor $\sqrt { B / 2 ^ { 1 9 } }$ . The learning-rate schedule is constant followed by a linear warmdown over the final 40% of training, with no warmup. The remaining settings are summarised in Table 13.

Table 13. KLA language-modelling pretraining configurations. We report KLA-specific settings only; both scales use a 12-layer KLA backbone, and baseline configurations are state-matched following Section G.3. Following nanochat (Karpathy, 2025), all parameters are optimised with AdamW $\widetilde ( \beta = ( 0 . 8 , 0 . 9 5 ) , \epsilon = 1 0 ^ { - 1 0 } )$ and Muon is disabled. The per-group AdamW learning rate is the base rate scaled internally by $\sqrt { 7 6 8 / d _ { \mathrm { m o d e l } } } \cdot \sqrt { B / 2 ^ { 1 9 } }$ (with B the token batch size); the state-space parameters $( \lambda , \Delta , \mathbf { q } , A )$ use an additional 0.1× multiplier, and token embeddings use a separate base rate of 0.3 (scaled by the same factor).

| KLA hyperparameter | 45M | 180M |
| --- | --- | --- |
| Layers (depth) | 12 | 12 |
| d<sub>model</sub> | 496 | 1360 |
| d<sub>state</sub> | 32 | 32 |
| Causal conv. kernel size | 4 | 4 |
| Process-noise init p | 0.01 | 0.01 |
| Discretisation range ∆<sub>t</sub> | [0.001, 0.1] | [0.001, 0.1] |
| Context length | 2048 | 2048 |
| Training tokens | 1.8B | 10.9B |
| Tokenizer vocabulary | 32,768 | 32,768 |
| Optimiser | AdamW | AdamW |
| Base learning rate (hidden) | 4 × 10<sup>-3</sup> | 4 × 10<sup>-3</sup> |
| SSM learning-rate multiplier | 0.1 | 0.1 |
| Effective peak LR (hidden) | 2.5 × 10<sup>-3</sup> | 3.0 × 10<sup>-3</sup> |
| Effective peak LR (SSM) | 2.5 × 10<sup>-4</sup> | 3.0 × 10<sup>-4</sup> |
| Embedding learning rate (base) | 0.3 | 0.3 |
| LR schedule | constant then linear decay | constant then linear decay |
| Warmup steps | 0 | 0 |
| Warmdown fraction | 0.4 | 0.4 |
| Weight decay (2-D hidden/lm_head) | 0.1 | 0.1 |
| Weight decay (embed/1-D/SSM) | 0.0 | 0.0 |
| Global batch size (tokens) | 131,072 | 524,288 |
| Gradient clipping | 3.0 | 3.0 |
| Precision | fp32 | fp32 |

**Zero-shot evaluation.** We report zero-shot performance on eight commonsense benchmarks: LAMBADA (OpenAI split) (Paperno et al., 2016), HellaSwag (Zellers et al., 2019), PIQA (Bisk et al., 2020), ARC-Easy and ARC-Challenge (Clark et al., 2018), WinoGrande (Sakaguchi et al., 2021), OpenBookQA (Mihaylov et al., 2018), and BoolQ (Clark et al., 2019) (Table 4). We report accuracy (acc) for all tasks except HellaSwag and ARC-Challenge, for which we report lengthnormalised accuracy (acc<sub>n</sub>).

35