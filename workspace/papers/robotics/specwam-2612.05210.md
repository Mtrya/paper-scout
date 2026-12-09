<!-- page 1 of 14 -->

arXiv:2612.05210v1 [cs.LG] 3 Dec 2026

# SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

**Yuye Li** <sup>1</sup> 2 **Liulei Li** <sup>1</sup> **Ruoyu Qi** <sup>1</sup> **Guanghui Ren** <sup>3</sup> **Wei-Shi Zheng** <sup>2</sup> 4 **Wenguan Wang** <sup>1</sup>

## Abstract

In world action models (WAMs) with cached video features, an action expert still generates each action chunk with ten sequential denoising steps, which dominate the inference time. Speculative decoding reduces this cost by letting a cheap draft propose the chunk and the original model, i.e., the teacher, verify it. However, it treats the draft and the teacher as alternatives, ignoring that an accepted draft can still be improved and that a rejected one still carries useful information. To tackle this, we present SPECWAM, a draft-and-correct framework in which the draft and the frozen teacher produce every executed chunk together. A cache-aware draft student reads the teacher’s cache and drafts the whole chunk in one pass. An in-batch check-and-redraw then noises the draft to a low and a high level and takes one teacher step on each in a single batched call: the low-noise copy corrects an accepted draft, and the high-noise copy redraws a rejected one. Only 3.3M LoRA parameters are trained, and training takes less than one GPU-hour, over 180× less than reported for one-step students. With the same draft, SPECWAM outperforms speculative decoding by 18.84% on RoboTwin 2.0, while using one teacher call instead of 2.70. Built upon two cached-video WAMs, it performs on par with its ten-step teachers on RoboTwin 2.0 and LIBERO, and zero-shot on LIBERO-Plus. With a bit-invariant execution engine, it further runs up to 23.7× faster than the official teacher.

## 1. Introduction

World action models (WAMs), which build robot policies on pre-trained video diffusion backbones, are a promising

![Image block](doc:228d848/tier:basic/page:1/block:8)

Figure 1. Motivation of SPECWAM. (a) In speculative decoding, an accepted draft is executed as it is (❶), and a rejected one is regenerated from noise (❷). (b) In SPECWAM, the teacher corrects an accepted draft (❶) and redraws a rejected one from its noised copy (❷), both within one call.

route towards general-purpose manipulation (Kim et al., 2026; Li et al., 2026b; Yuan et al., 2026; Zhao et al., 2026a; Ye et al., 2026; Hu et al., 2025). In recent WAMs such as FastWAM (Yuan et al., 2026) and FasterWAM (Zhao et al., 2026a), a flow-matching action expert (Lipman et al., 2023; Liu et al., 2023b) generates each action chunk with ten sequential denoising steps, conditioned on cached features of the video backbone (Fig. 1). These ten steps, however, take about three quarters of the inference time (231 of 306 ms per request with FasterWAM in eager execution; §B), which limits the deployment of WAMs in real-time control. Simply running fewer steps is no remedy: with one step instead of ten, the success rate of FastWAM on RoboTwin 2.0 drops from 91.3% to 69.4%. Speculative decoding (Leviathan et al., 2023; Chen et al., 2023) has thus become an appealing way to reduce this cost. A cheap draft proposes the output and the original model, i.e., the teacher, verifies it, so that the teacher’s accuracy can be retained while most of its sequential steps are skipped.

Speculative schemes for robot policies (Wang et al., 2025a; Zheng et al., 2026; Niu et al., 2026) follow a common practice, which lets the teacher test the actions of a cheap draft, executes those that pass as they are, and replaces the rest, e.g., by a full pass of the teacher from pure noise (Niu et al., 2026). Despite different draft models and acceptance tests, they share an implicit assumption that the draft and the

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Zhejiang University, Hangzhou, China <sup>2</sup>Shenzhen Loop Area Institute, Shenzhen, China <sup>3</sup>AgiBot, Shanghai, China 4Sun Yatsen University, Guangzhou, China. Correspondence to: Wenguan Wang &lt;wenguanwang@zju.edu.cn&gt;.</span></small>

Preprint. December 4, 2026.

1

<!-- page 2 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

teacher are alternatives: each executed action comes either from the draft or from the teacher. Verification thus only judges a draft, and the draft is only a disposable guess. This leaves two questions unaddressed: ❶ whether an accepted draft can still be improved by the teacher, and ❷ whether a rejected draft still carries information worth using.

In existing schemes, the answer to both is no, which causes two problems. **First**, the teacher’s call is wasted upon acceptance (❶). It only decides to keep the draft, although it already computes where the teacher would move the draft. Every error of an accepted draft is thus executed as it is. **Second**, the draft is wasted upon rejection (❷). The fallback discards it and re-runs all ten teacher steps from pure noise, as if the draft had never been made. Consequently, such schemes fall well short of the teacher’s accuracy, e.g., with our draft and test, a FLASH-style scheme reaches only 72.40% on RoboTwin 2.0 with FastWAM at 2.70 calls, far below the 91.30% of its ten-step teacher.

We argue that the answer to both is yes, i.e., the draft and the teacher can jointly produce the executed chunk rather than serve as alternatives. ❶ Accepting a draft does not mean it cannot be improved: the teacher’s step that checks the draft already corrects it, at no extra inference cost. ❷ Rejecting a draft does not mean it is useless: a rejected draft is usually smooth but misplaced, i.e., its error is almost entirely a low-frequency offset and drift (Fig. 2). A single teacher step from the heavily noised draft can remove such an error, whereas a single step from pure noise must also build the fine structure of the chunk, and leaves it jittery.

Based on these insights, we propose SPECWAM, a draftand-correct framework that keeps the frozen teacher in the loop (Fig. 1(b)). SPECWAM leaves the teacher untouched and adds two components around it. **1)** A cache-aware draft student, i.e., the teacher’s block at the last conditioning layer adapted with LoRA (Hu et al., 2022), reads the cache of that layer and emits the whole chunk in one pass. **2)** An in-batch check-and-redraw (Fig. 3(c)) noises the draft to a low and a high level, and takes one teacher step from each copy to σ = 0 in a single batched call. If the correction of the low-noise copy is small, the draft is accepted, and its teacher-corrected version is executed instead of the original (❶). Otherwise, the one-step output of the high-noise copy, i.e., the teacher’s redraw of the draft, is executed (❷). Thus, every executed chunk is jointly produced by the draft student and exactly one teacher call. The check determines how much the teacher corrects the draft, rather than whether to use the draft or the teacher, so that a good draft keeps its detail and a bad one is redrawn.

Overall, SPECWAM puts to use both the teacher’s call and the draft, which existing schemes waste, with a frozen teacher and a single teacher call per request. This offers several advantages. **First**, SPECWAM is cheap to train. The

![Chart block](doc:228d848/tier:basic/page:2/block:7)

![Chart block](doc:228d848/tier:basic/page:2/block:8)

Figure 2. Mechanism analysis of the redraw (§4.3). Error: RMS distance to the ten-step teacher under the same noise E; dotted line: two teacher seeds. (a) A rejected draft is smooth but misplaced, whereas one step from pure noise jitters. (b) Only the redraw from the draft itself nears the teacher’s own spread.

teacher stays frozen, and only 3.3M LoRA parameters of a single block are trained on cached features, in at most 0.53 GPU-hours. **Second**, the cost is fixed. Every request takes exactly one teacher call, so the latency has no rejection tail, and the threshold only sets how many drafts are redrawn rather than how many calls are spent. **Finally**, a bit-invariant execution (BIE) engine removes the host-side overheads of SPECWAM while reproducing its reference outputs bit by bit.

We evaluate SPECWAM with two cached-video WAMs (i.e., FasterWAM and FastWAM) on RoboTwin 2.0 (Chen et al., 2026b) and LIBERO (Liu et al., 2023a), and further test FastWAM zero-shot on LIBERO-Plus (Fei et al., 2026). With one teacher call per request, SPECWAM performs on par with its own teacher in all four settings, as do the published one-step accelerations of the same two WAMs, yet with only 3.3M trainable parameters (Table 1). Diagnostic experiments further show that the draft and the teacher are both needed: the draft alone reaches 52.90%, and one teacher step from pure noise 69.35%. They also show that no single noise level serves all requests, and that the score, rather than the fraction of redrawn drafts, drives the gain (Tables 2 and 3). Executing an accepted draft without the teacher’s correction lowers success by 19.84%, and redraw-

2

<!-- page 3 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

ing a rejected draft from pure noise instead of its noised copy lowers it by 3.24%. Evaluated zero-shot on LIBERO-Plus, SPECWAM also remains on par with its teacher (Table 4). Together with BIE, SPECWAM runs up to 23.7× faster than the official teacher.

## 2. Related Work

**Efficient World Action Models.** WAMs build robot policies on video generation backbones (Team Wan et al., 2025; Bi et al., 2026). Some jointly denoise future video and actions (Shen et al., 2025; Ye et al., 2026; Wang et al., 2026c), running the video backbone at every step, whereas recent WAMs condition actions on cached features of the current observation (Yuan et al., 2026; Ma et al., 2026), or keep a cheap form of the future, such as a single forward over noisy future slots (Zhao et al., 2026a), sparse look-ahead latents (Wang et al., 2026a), or down-sampled future tokens (Li et al., 2026a). Beyond model design, inference is further accelerated by quantization (Zhou et al., 2026), portable runtimes (Xu et al., 2026), asynchronous execution (Black et al., 2025c; Zhu et al., 2026), and fused kernels and device graphs (Tillet et al., 2019; Dao et al., 2022; Gray, 2019; Lv et al., 2026). Once the video features are cached, however, the sequential denoising steps of the action expert dominate each request, and cutting them naively costs accuracy.

Our work follows the cached-feature route, and focuses on these action steps. SPECWAM reads the same cache for a one-pass draft, and its execution engine, unlike quantization and portable runtimes, leaves the numerics unchanged, so that the speedup comes at no cost in fidelity to the teacher.

**Few-Step Diffusion and Flow Policies.** Diffusion (Ho et al., 2020; Chi et al., 2025; Ze et al., 2024) and flowmatching (Black et al., 2025b;a; Funk et al., 2024) policies generate action chunks (Zhao et al., 2023) with many network evaluations, and are accelerated by reducing either the number of steps or the cost of each (Lu et al., 2022; Ma et al., 2024; Geng et al., 2025; Zhang et al., 2025). The former relies on implicit samplers (Song et al., 2021) or on progressive, consistency, distribution-matching, and onestep distillation (Salimans & Ho, 2022; Song et al., 2023; Kim et al., 2024; Luo et al., 2023; Prasad et al., 2024; Yin et al., 2024b;a; Wang et al., 2025b; Luan et al., 2026), which RealtimeWAM (Lv et al., 2026), Flash-WAM (Akbari et al., 2026), and OSWAM (Zhang et al., 2026) bring to WAMs. The latter reuses features across steps or chunks (Ma et al., 2024; Liu et al., 2025; Xu et al., 2025; Zhao et al., 2026b; Liu et al., 2026; Ding et al., 2026). Closer to ours, 1Step-WAM (Su et al., 2026) freezes the backbone and calibrates

the first teacher step with a small head, and AnyStep-WAM (Wang et al., 2026b) distills a tunable-budget student and selects its budget per request with a learned scheduler. Nevertheless, a distilled student replaces the teacher at deployment: it requires retraining the action expert, and the executed chunk is never checked by the teacher.

In contrast, SPECWAM keeps the frozen teacher at deployment, and distills (Hinton et al., 2015) only a single-block draft on cached features. Every chunk it executes thus passes through the teacher: an accepted draft is corrected in one step, and a rejected draft is redrawn in one step from a heavily noised copy. Both steps share a single teacher call, so a request costs as much as one call of a one-step student, without retraining the teacher.

**Speculative Decoding.** Speculative decoding drafts tokens with a small model and verifies them in parallel with the large one, so that the accepted tokens follow the distribution of the large model exactly (Leviathan et al., 2023; Chen et al., 2023; Miao et al., 2024; Li et al., 2024). Self-speculative variants draft with a part of the target model itself (Zhang et al., 2024; Elhoushi et al., 2024), and speculative sampling has also been formulated for diffusion models (De Bortoli et al., 2025). In robotics, Spec-VLA (Wang et al., 2025a) and KERV (Zheng et al., 2026) accelerate autoregressive VLAs at the token level with relaxed acceptance, KERV completing rejected actions with a kinematic filter; SV-VLA (Wang et al., 2026d) and PACT-VLA (Zhu et al., 2026) verify or select chunks against newer observations, the latter by a flow residual of the frozen policy; and FLASH (Niu et al., 2026) drafts the chunk of a diffusion VLA with a single block and tests it by the teacher’s reconstruction from the noised draft. In all of them, the draft and the teacher are alternatives, and the test only decides what to keep: accepted actions are executed as they are, and rejected ones are replaced rather than refined from the draft.

We take a further step by letting the draft and the teacher produce the executed chunk together in one teacher call. The check of SPECWAM chooses a noise level rather than whether to keep the draft: a low level corrects an accepted draft while keeping its detail, and a high level lets the teacher redraw a rejected one from the draft, both in the same call. We score a draft by the teacher’s residual, as is common practice (Bajpai et al., 2026; Niu et al., 2026; Zhu et al., 2026); instead of an exact acceptance, which a flow-matching policy does not admit, the check bounds the teacher’s one-step correction of every accepted draft.

## 3. Methodology

We first formalize speculative decoding on cached-video WAMs and show that existing schemes treat the draft and the teacher as alternatives (§3.1). Based on this view,

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>Of the two concurrent works named Faster-WAM (Ma et al., 2026; Zhao et al., 2026a), we build on the latter.</span></small>

3

<!-- page 4 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

SPECWAM lets the two produce the executed chunk together (Fig. 3): a cache-aware draft student proposes the draft from the teacher’s cache (§3.2), and an in-batch checkand-redraw corrects or redraws it within one batched teacher call (§3.3). A bit-invariant execution engine further removes host-side overheads without changing any output (§3.4).

## 3.1. Preliminaries

**Problem Statement.** Given an observation and a language instruction, a cached-video WAM (Yuan et al., 2026; Zhao et al., 2026a) predicts a chunk of H actions with J dimensions each, $\bar { \pmb { A } \in \mathbb { R } ^ { H \times J } }$ , and executes its first R actions. It encodes the inputs with a video diffusion transformer (Team Wan et al., 2025) and caches the keys and values of the video tokens. We denote this cache, together with the text embeddings and the proprioceptive state, as M. The chunk is then generated by flow matching (Lipman et al., 2023; Liu et al., 2023b) conditioned on $\mathcal { M } .$ Given noise $\pmb { E } \in \mathbb { R } ^ { H \times J }$ from a fixed seed, the noisy version of a clean chunk A at level $\sigma \in [ 0 , 1 ]$ is $\pmb { A } ^ { \sigma }   =   ( 1   -   \sigma ) \pmb { A }   +   \sigma \pmb { E }$ , and the WAM predicts its velocity $E   -   { \pmb A }$ as $f ( \boldsymbol { A } ^ { \sigma } , \sigma ; \mathcal { M } )$ . The original WAM, termed the teacher, starts from $\pmb { A } ^ { \sigma _ { 0 } }   =   \pmb { E }$ and applies N Euler steps over $1   =   \sigma _ { 0 }   >   \cdots   >   \sigma _ { N }   =   0 ;$

$$
\mathbf { \mathit { A } } ^ { \sigma _ { n + 1 } } = \mathbf { \mathit { A } } ^ { \sigma _ { n } } + \left( \sigma _ { n + 1 } - \sigma _ { n } \right) f ( \mathbf { \mathit { A } } ^ { \sigma _ { n } } , \sigma _ { n } ; \mathcal { M } ) ,\tag{1}
$$

which yields the teacher’s chunk $\pmb { A } = \pmb { A } ^ { \sigma _ { N } }$ We write $\Phi ( X ; \sigma )$ for running the remaining steps of Eq. 1 from a noisy chunk X at level $\sigma ,$ so that $\pmb { A }   =   \Phi ( \pmb { E } ; 1 )$ . Speculative decoding (Leviathan et al., 2023; Niu et al., 2026) replaces most of these steps with a cheap draft Â. The teacher tests the draft with a binary decision $\delta ( \hat { A } )$ , and falls back to its own chunk if the draft fails:

$$
\boldsymbol { A } _ { \mathsf { s p e c } } = \begin{cases} { \hat { \boldsymbol { A } } , } & { \mathrm { i f } \quad \delta ( \hat { \boldsymbol { A } } )   =   1 , } \\ { \Phi ( \boldsymbol { E } ; 1 ) , } & { \mathrm { o t h e r w i s e } . } \end{cases}\tag{2}
$$

Eq. 2 skips most teacher steps when a draft is accepted. However, each executed chunk comes either from the draft or from the teacher, i.e., the two are alternatives. In this work, we study how to let the teacher improve an accepted draft and start from a rejected one.

**Core Idea.** Eq. 2 allows neither, due to two properties: **i)** upon acceptance, the executed chunk is Â itself, so the teacher only judges the draft and never acts on it; **ii)** upon rejection, Φ starts from E, so the draft is discarded. To solve these problems, we feed the draft to the teacher in both branches, each with a single step:

$$
\begin{array} { r } { \boldsymbol { A } ^ { * } = \left\{ \begin{aligned} & { \Psi ( \hat { \boldsymbol { A } } ^ { \sigma _ { \mathrm { c h k } } } ; \sigma _ { \mathrm { c h k } } ) , \quad \mathrm { i f } \quad s   \leq   \tau , } \\ & { \Psi ( \hat { \boldsymbol { A } } ^ { \sigma _ { \mathrm { r } } } ; \sigma _ { \mathrm { r } } ) , \quad \mathrm { o t h e r w i s e } , } \end{aligned} \right. } \end{array}\tag{3}
$$

where $A ^ { * }$ is the executed chunk, Â is proposed by a cacheaware draft student (§3.2), $\hat { \pmb { A } } ^ { \sigma }   =   ( 1   -   \sigma ) \hat { \pmb { A } }   +   \sigma \pmb { E }$ is the draft

noised to level $\sigma , \Psi ( \boldsymbol { X } ; \sigma )   =   \boldsymbol { X }   -   \sigma f ( \boldsymbol { X } , \sigma ; \mathcal { M } )$ is a single Euler step from level σ to $0 ,   \sigma _ { \mathrm { c h k } }$ and $\sigma _ { \mathrm { r } }$ are a low check level and a high redraw level (§3.5), and s is the score of the check, taken from the accepted branch itself, with a threshold τ (§3.3). As the two branches are evaluated in the same call as the check, neither adds inference cost beyond it.

## 3.2. Cache-Aware Draft Student

The draft should cost far less than a teacher call, yet be close enough for one teacher step to correct it. We hence build it on the cache M, which the teacher computes anyway: the draft student $f _ { \mathrm { D F T } }$ is a single diffusion-transformer block (Peebles & Xie, 2023) that reads the keys and values $\pmb { K } _ { c _ { L } } , \pmb { V } _ { c _ { L } } \in \mathbb { R } ^ { S \times D }$ of the S video tokens at the last conditioning layer $c_{L} \left(  Fig.  3( b ) \right)$ . Its tokens $\pmb { Z } ^ { \prime } { = } \left[ \pmb { Z } ; \pmb { q } \pmb { W } _ { \mathrm { s t } } \right]$ , i.e., H learnable action queries $\scriptstyle \left[ \boldsymbol { Z } \in \mathbb { R } ^ { H \times d } \right.$ and the proprioceptive state q projected by $W _ { \mathrm { s t } } ,$ , attend to the cache together with themselves:

$$
\mathbf { Z } ^ { \prime }   \leftarrow   \mathbf { Z } ^ { \prime }   +   \mathrm { M H A } \big ( \mathbf { Z } ^ { \prime } \mathbf { W } _ { Q } , [ \mathbf { K } _ { c _ { L } } ; \mathbf { Z } ^ { \prime } \mathbf { W } _ { K } ] , [ \mathbf { V } _ { c _ { L } } ; \mathbf { Z } ^ { \prime } \mathbf { W } _ { V } ] \big ) ,\tag{4}
$$

where $\boldsymbol { W } _ { Q } , \boldsymbol { W } _ { K } , \boldsymbol { W } _ { V }   \in   \mathbb { R } ^ { d \times D }$ project to the attention width $D , [ \cdot ; \cdot ]$ stands for concatenation along the token axis, and MHA is multi-head attention (Vaswani et al., 2017) with an output projection to width d. The block then cross-attends to the text embeddings T in M, and a linear head $\boldsymbol { W } _ { \mathrm { o u t } }   \in   \mathbb { R } ^ { d \times J }$ maps the H queries to Â. As the teacher’s block at $c _ { L }$ has been trained to attend to these keys and values, we initialize $f _ { \mathrm { D F T } }$ from it and train only LoRA (Hu et al., 2022) adapters, together with Z, $W _ { \mathrm { s t } } ,$ and $W _ { \mathrm { o u t } } \left( \xi \mathrm { A } \right)$

**Distillation Objective.** The student is distilled offline (Hinton et al., 2015) towards the teacher’s chunk $\pmb { A }   =   \Phi ( \pmb { E } ; 1 )$ Since only the first R actions of a chunk are executed (Zhao et al., 2023), the loss weights the actions by position:

$$
\begin{array} { r } { \mathcal { L } _ { \mathrm { D r a f t } } = \sum _ { i = 1 } ^ { H } w _ { i } \: \frac { 1 } { J } \sum _ { j = 1 } ^ { J } \mathrm { S m o o t h L 1 } \big ( \hat { \pmb { A } } ( i , j ) { - } \pmb { A } ( i , j ) \big ) , } \end{array}\tag{5}
$$

where $A ( i , j )$ is the $( i , j )$ -th element of $A ,$ and the weights w<sub>i</sub> emphasize the executed prefix and give a small weight to the rest $( \S \mathrm { A } )$

## 3.3. In-Batch Check-and-Redraw

The in-batch check-and-redraw decides between the two branches of Eq. 3. Such a check should add no teacher computation beyond Eq. 3 itself. We hence take it from the accepted branch, $i . e .$ , one Euler step of the teacher from the lightly noised draft $\hat { A } ^ { \sigma _ { \mathrm { c h k } } }$ to 0:

$$
\bar { \mathbf { A } } = \hat { \mathbf { A } } ^ { \sigma _ { \mathrm { c h k } } } - \sigma _ { \mathrm { c h k } } \mathbf { U } _ { \mathrm { c h k } } = \hat { \mathbf { A } } + \sigma _ { \mathrm { c h k } } \left( \mathbf { E } - \hat { \mathbf { A } } - \mathbf { U } _ { \mathrm { c h k } } \right) ,\tag{6}
$$

where $U _ { \mathrm { c h k } } \; = \; f ( \hat { \mathbf { A } } ^ { \sigma _ { \mathrm { c h k } } } , \sigma _ { \mathrm { c h k } } ; \mathcal { M } )$ , and the second form writes Ā as the draft plus a correction. This correction vanishes when the teacher’s velocity equals the velocity

4

<!-- page 5 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

![Image block](doc:228d848/tier:basic/page:5/block:2)

Figure 3. Overall pipeline of SPECWAM (§3). (a) The video backbone caches the keys and values once per request. (b) The draft student reads the last conditioning layer cL and emits the draft Â in one pass. (c) One batch-2 call of the frozen teacher yields the corrected draft $\bar { A } ,$ whose distance to Â is the score s, and the redraw Ã, executed when s > τ .

$E - \hat { A }$ implied by the draft, so its size is the teacher’s flow-matching residual at the draft. Since a flow-matching teacher, unlike a language model (Leviathan et al., 2023), offers no tractable likelihood to verify a draft, such a residual is the common test of a sample (Bajpai et al., 2026; Niu et al., 2026; Zhu et al., 2026; Chen et al., 2026a). The check therefore scores the correction itself, over the executed pre-fix and the motion dimensions:

$$
s = \operatorname* { m a x } _ { 1 \leq i \leq R } \Big ( \frac { 1 } { | \mathcal { J } | } \textstyle \sum _ { j \in \mathcal { J } } \big ( \bar { \mathbf { \mathit { A } } } ( i , j ) - \hat { \mathbf { \mathit { A } } } ( i , j ) \big ) ^ { 2 } \Big ) ^ { 1 / 2 } ,\tag{7}
$$

where $\mathcal { T }$ is the set of motion dimensions, $i . e . ,$ all action dimensions except the grippers.

The noise level trades faithfulness to the draft against the freedom of the teacher (Meng et al., 2022): at a low $\sigma ,$ the teacher can only nudge the draft and keeps its detail, whereas at a high $\sigma ,$ it can remove a large error while the draft still enters its input through the term (1−σ)Â of $\hat { \pmb { A } } ^ { \sigma }$ An accepted draft, whose correction is small, is thus best served by the low check level, as a high level would also let the teacher change the detail that the draft already got right (§4.3). A rejected draft, in contrast, is typically smooth but misplaced, $i . e .$ , its error is almost entirely a low-frequency offset and drift, which a nudge at $\sigma _ { \mathrm { c h k } }$ only partly removes (Fig. 2(b)). It instead needs a high redraw level $\sigma _ { \mathrm { r } }$ , from which a single teacher step removes such an error; a single step from pure noise, $i . e . ,   \sigma = 1$ , must also build the fine structure of the chunk, and leaves it jittery (Fig. 2). The check therefore decides per request how much the teacher corrects the draft.

However, a rejected draft would then be redrawn only after the check, adding one sequential teacher call. As a batched call on two rows takes about as long as a call on one row (§C), we also noise the draft to $\sigma _ { \mathrm { r } }$ and evaluate the two noised drafts as two rows of one call (Fig. 3(c)):

$$
[ \mathbf { U } _ { \mathrm { c h k } } , \mathbf { U } _ { \mathrm { r } } ] = f \big ( [ \hat { \mathbf { A } } ^ { \sigma _ { \mathrm { c h k } } } , \hat { \mathbf { A } } ^ { \sigma _ { \mathrm { r } } } ] ,   [ \sigma _ { \mathrm { c h k } } , \sigma _ { \mathrm { r } } ] ;   \mathcal { M } \big ) ,\tag{8}
$$

where $[ \cdot , \cdot ]$ stacks the two rows along the batch axis, and the redraw row gives $\tilde { \pmb { A } }   =   \hat { \pmb { A } } ^ { \sigma _ { \mathrm { r } } }   -   \sigma _ { \mathrm { r } } \pmb { U } _ { \mathrm { r } } . \mathrm { ~ I f ~ } s   >   \tau ,   \tilde { \pmb { A } }$ is executed instead of Ā. Both are available after the same call, so every request costs exactly one teacher call regardless of $\tau ,$ and τ only sets the fraction of drafts that are redrawn rather than lightly corrected (Fig. 4). Since only drafts with $s \leq \tau$ are accepted, the teacher’s correction of every accepted draft is bounded by τ on the executed motion dimensions, and no draft is executed without a teacher step.

## 3.4. Bit-Invariant Execution

BIE changes how a request is executed, not what it computes. Once the teacher calls are reduced, host-side overheads of many small kernels dominate the latency (§B). Common remedies alter the numerics (Zhou et al., 2026; Xu et al., 2026), so the executed chunk would no longer be the one that SPECWAM computes. We therefore admit only transformations that reproduce the reference implementation bit by bit on every request, i.e., Â, Ā, Ã, s, the decision, and $A ^ { * }$ ; this excludes any change of matrix-multiplication kernels, attention backends, precision, or reduction order. Under this constraint, BIE fuses element-wise operators into Triton (Tillet et al., 2019) kernels and captures each request as a single CUDA graph; the choice between Ā and Ã is a host-side select on outputs already computed (§A).

## 3.5. Implementation Details

**Network Architecture.** FastWAM (Yuan et al., 2026) uses the keys and values of each conditioning layer as they are, whereas FasterWAM (Zhao et al., 2026a) also encodes future latent slots and merges those of each layer interval by Interval KV-Fusion. The draft student has hidden width d = 1024 and attention width D = 3072; it reads layer $c _ { L }$ = 28 of FasterWAM and layer 29 of FastWAM (§A). The student has 3.3M trainable parameters, and its adapters are merged into the block for deployment.

5

<!-- page 6 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

Table 1. Quantitative results (§4.2) on RoboTwin 2.0 (Chen et al., 2026b) and LIBERO (Liu et al., 2023a). Gray rows are reported by the cited papers or Su et al. (2026) for reference. ∗: parameter count estimated from released FP32 LoRA weights. Speedup: end-to-end over the ten-step teacher; ours includes BIE (§4.3).

| Method | Teacher | TPraairnaambsle↓ | Calls↓ | Rob Clean↑ | oTwin 2.0 Rand.↑ | (%)Avg.↑ | LIBERO (%) Avg.↑ | Speedup↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FasterWAM (Zhao et al., 2026a) [ArXiv26] | FasterWAM | - | 10.00 | 93.20 | 92.66 | 92.93 | 98.9 | 1.0× |
| RealtimeWAM (Lv et al., 2026) [ArXiv26] | FasterWAM | 96M<sup>∗</sup> | 1.00 | 92.98 | 92.30 | 92.64 | 99.0 | 13.6× |
| SPECWAM | FasterWAM | 3.3M | 1.00 | 92.76 | 93.60 | 93.18 | 98.6 | 21.1× |
| FastWAM (Yuan et al., 2026) [ArXiv26] | FastWAM | - | 10.00 | 92.00 | 90.60 | 91.30 | 96.7 | 1.0× |
| DMD2 (Yin et al., 2024a) [NeurIPS24] | FastWAM | 2.04B | 1.00 | 82.48 | 83.40 | 82.94 | - | 4.54× |
| SnapFlow (Luan et al., 2026) [ArXiv26] | FastWAM | 1.02B | 1.00 | 90.52 | 86.96 | 88.74 | - | 4.53× |
| AnyStep-WAM (Wang et al., 2026b) [ArXiv26] | FastWAM | 104.4M | 1.00 | 89.12 | 89.44 | 89.28 | - | - |
| Flash-WAM (Akbari et al., 2026) [ArXiv26] | FastWAM | 1.02B | 1.00 | 90.44 | 89.80 | 90.12 | - | 4.54× |
| RealtimeWAM (Lv et al., 2026) [ArXiv26] | FastWAM | 165M<sup>∗</sup> | 1.00 | 91.96 | 89.72 | 90.84 | 97.0 | 24.6× |
| 1Step-WAM (Su et al., 2026) [ArXiv26] | FastWAM | 13.4M | 1.00 | 91.10 | 90.68 | 90.89 | 96.6 | 7.4× |
| SPECWAM | FastWAM | 3.3M | 1.00 | 91.60 | 90.88 | 91.24 | 97.1 | 23.7× |

**Distillation Procedure.** The student is trained with Eq. 5 on labels generated by a single offline pass of the frozen teacher with seed 42 for both the video and action noise; each record stores the cached keys and values of the read layer, the text embeddings, the state, and the final chunk (§A). Training thus runs only the student block, never the teacher or the video transformer.

**Deployment.** Both teachers predict H = 32 actions per chunk and use N = 10 steps with shift 5 on both benchmarks. As the instruction is fixed within an episode, BIE computes its text embeddings once per episode. In all four settings, we use the check level $\sigma _ { \mathrm { c h k } }   =   0 . 2$ and the redraw level $\sigma _ { \mathrm { r } }   =   0 . 8 ,$ , fixed a priori by an offline sweep on calibration data, and the threshold $\tau _ { 7 5 } ,$ where $\tau _ { p }$ is the p-th percentile of the scores recorded in calibration rollouts that execute the raw draft (§4.1). The executed length R follows the replanning interval of each teacher: 10 on LIBERO, and 28 (FasterWAM) or 24 (FastWAM) on RoboTwin 2.0.

## 4. Experiment

We evaluate SPECWAM with two cached-video WAMs as teachers on three simulation benchmarks (§4.1), and compare it with recent WAM acceleration methods (§4.2). In §4.3, we conduct diagnostic experiments to examine its essential designs, together with its training cost and latency.

## 4.1. Experimental Setup

**Datasets.** We conduct experiments on three widely used public simulation benchmarks of robot manipulation:

• **RoboTwin 2.0** (Chen et al., 2026b) contains 50 bimanual tasks in a clean and a randomized domain. Following the official protocol, each method runs 100 episodes per task and domain, i.e., 10,000 test episodes in total.

• **LIBERO** (Liu et al., 2023a) has four suites (i.e., Spatial, Object, Goal, and Long) of 10 tasks with 50 initial states each, i.e., 2,000 test episodes in total for each method.

• **LIBERO-Plus** (Fei et al., 2026) perturbs the LIBERO episodes along seven dimensions, i.e., camera viewpoint,

robot initial state, language, light, background, sensor noise, and object layout, for 10,030 episodes in total.

**Training.** We keep the teacher frozen and train only the draft student, once per teacher and benchmark. All students share one recipe, i.e., AdamW (Loshchilov & Hutter, 2019) with a learning rate of $5   \times   1 0 ^ { - 4 }$ and a batch size of 16 on one GPU (§A). The students trained on LIBERO are directly evaluated on LIBERO-Plus without further tuning.

**Base Models.** We build SPECWAM upon two cachedvideo WAMs, i.e., FastWAM (Yuan et al., 2026) and Faster-WAM (Zhao et al., 2026a), each serving as its own teacher. We compare SPECWAM against recent acceleration methods for these teachers, including one-step students (i.e., DMD2 (Yin et al., 2024a), SnapFlow (Luan et al., 2026), Flash-WAM (Akbari et al., 2026), RealtimeWAM (Lv et al., 2026), and 1Step-WAM (Su et al., 2026)), and the one-step teacher. A speculative scheme in the style of FLASH (Niu et al., 2026) is additionally compared in §4.3.

**Testing.** We follow the official evaluation of both teachers with seed 42. The threshold is calibrated once per teacher and benchmark on rollouts with seeds disjoint from the test seeds, and the LIBERO thresholds are kept unchanged on LIBERO-Plus (§A). All runs use the reference execution, which BIE reproduces bitwise in all tests (§A).

**Evaluation Metric.** Following the official protocols (Liu et al., 2023a; Chen et al., 2026b), the success rate is adopted as the primary metric. We also report the request latency and Calls, i.e., the mean number of teacher calls per request. A batch-2 call counts as one; the draft is not counted.

## 4.2. Comparison with State-of-the-Art

**RoboTwin 2.0 (Chen et al., 2026b).** Table 1 compares SPECWAM with its teachers and recent WAM acceleration methods. With FasterWAM as the teacher, SPECWAM reaches 93.18% average success, outperforming the ten-step teacher (92.93%) by **0.25%**, and RealtimeWAM (Lv et al., 2026) by **0.54%** with 29× fewer trainable parameters (3.3M vs. 96M). With FastWAM, it reaches **91.24%**, on par with

6

<!-- page 7 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

Table 2. Analysis of essential components (§4.3).

| Variant | Calls↓ | Success (%)↑ |
| --- | --- | --- |
| Teacher, 10 steps | 10.00 | 91.30 |
| Draft only | 0.00 | 52.90 |
| Teacher, 1 step | 1.00 | 69.35 |
| FLASH-style | 2.70 | 72.40 |
| SPECWAM | 1.00 | 91.24 |

the teacher (91.30%) and above all one-step students of the same teacher, including RealtimeWAM (90.84%) and 1Step-WAM (Su et al., 2026) (90.89%). In the randomized domain, it exceeds the ten-step teacher with both teachers (**93.60%** vs. 92.66% and **90.88%** vs. 90.60%). These results show that SPECWAM retains the accuracy of its teacher at one teacher call per request, while keeping the teacher frozen and every executed chunk produced by the teacher.

**LIBERO (Liu et al., 2023a).** Table 1 also reports the success averaged over the four suites. SPECWAM reaches 98.6% with FasterWAM and 97.1% with FastWAM, within 0.4% of the ten-step teachers (98.9% and 96.7%). With Fast-WAM, it also exceeds RealtimeWAM (97.0%) and 1Step-WAM (96.6%). These results confirm that SPECWAM pre-serves the accuracy of its teacher across both benchmarks and both teachers, at one teacher call per request.

**Comparison with the One-Step Teacher.** Running the teacher with a single step from pure noise is a trainingfree way to cut its calls. With FastWAM on RoboTwin 2.0, it reaches only 69.35% (Table 2), whereas SPECWAM is higher by **21.89%** with the same single teacher call, as its single step starts from the draft rather than from pure noise.

## 4.3. Diagnostic Experiment

To gain more insights into SPECWAM, we conduct a set of diagnostic experiments with FastWAM on all 10,000 RoboTwin 2.0 episodes, unless otherwise specified. All variants share the scenes and instructions of the teacher.

**Key Component Analysis.** We first investigate whether the draft and the teacher benefit from working together (Table 2). The first row gives the ten-step teacher for reference, and the next two rows execute the draft or a single teacher step alone. Three crucial conclusions can be drawn. **First**, the draft is a starting point for the teacher rather than a policy: executed alone on every request (‘Draft only’), it reaches only 52.90%. **Second**, a single teacher step does not suffice on its own: starting from pure noise, it reaches 69.35%. **Third**, our full model achieves the best performance by starting the teacher from the draft: with the same single teacher call, SPECWAM reaches **91.24%**, close to the 91.30% of the ten-step teacher. This confirms that the two are complementary: SPECWAM improves the draft by **38.34%** and the one-step teacher by **21.89%**.

**Comparison with Speculative Decoding.** We then com-

Table 3. Analysis of in-batch check-and-redraw (§4.3). $\sigma _ { \mathrm { c h k } }$ and $\sigma _ { \Gamma }$ are the noise levels executed upon acceptance and rejection, and each variant uses one teacher call.

| Variant | σchk | σ<sub>r</sub> | Success (%)↑ |
| --- | --- | --- | --- |
| Always correct | 0.2 | 0.2 | 89.89 |
| Fixed level | 0.4 | 0.4 | 89.00 |
| Always redraw | 0.8 | 0.8 | 90.39 |
| Random gate | 0.2 | 0.8 | 89.93 |
| Raw draft on acceptance | - | 0.8 | 71.40 |
| Redraw from noise | 0.2 | 1.0 | 88.00 |
| SPECWAM | 0.2 | 0.8 | 91.24 |

![Chart block](doc:228d848/tier:basic/page:7/block:13)

Figure 4. Impact of the threshold τ (§4.3). $\tau _ { p } \colon$ the p-th percentile of the calibration scores.

pare SPECWAM with a speculative scheme in the style of FLASH (Niu et al., 2026) (‘FLASH-style’ in Table 2). This scheme executes accepted drafts as proposed (❶) and regenerates rejected ones from pure noise with ten teacher steps (❷). It reaches only 72.40% at 2.70 calls on average, i.e., lower than SPECWAM by **18.84%** with 2.7× the calls, and only 3.05% above the one-step teacher. This suggests that treating the draft and the teacher as alternatives costs both accuracy and calls, whereas SPECWAM lets the draft and the teacher work together within one teacher call.

**In-Batch Check-and-Redraw.** We next examine the inbatch check-and-redraw (Table 3). The first question is which drafts to redraw. Applying one level to all drafts reaches at most 90.39% (‘Always redraw’). Redrawing at random (‘Random gate’), with the same two levels and the same 15% redraw rate as SPECWAM, reaches 89.93%, only 0.04% above ‘Always correct’ (89.89%). In contrast, redrawing the drafts selected by the score reaches 91.24%, $i . e .$ , higher than ‘Always correct’ by **1.35%**. This confirms that the gain comes from which drafts are redrawn, not from how many. As τ decreases, moving from ‘Always correct’ to ‘Always redraw’ (Fig. 4), success peaks at $\tau _ { 7 5 }$ (91.24%) and drops to 90.00% at $\tau _ { 9 0 }$ and 90.15% at $\tau _ { 2 5 } ,$ as too few or too many drafts are redrawn. Hence, we use $\tau _ { 7 5 }$ by default.

The second question is what each branch executes. For accepted drafts (❶), executing the raw draft instead of the corrected draft (‘Raw draft on acceptance’) isolates the teacher’s light correction: success drops by **19.84%** to 71.40%. This confirms that an accepted draft still benefits from the teacher’s correction (❶). For rejected drafts (❷), redrawing in one step from pure noise instead of the

7

<!-- page 8 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

Table 4. Impact of distribution shift (§4.3) on LIBERO-Plus (Fei et al., 2026) with FastWAM.

| Method | LIBERO (%)↑ | LIBERO-Plus (%)↑ |
| --- | --- | --- |
| Teacher | 96.7 | 50.49 |
| SPECWAM | 97.1 | 51.42 |

Table 5. Training cost of the draft student (§4.3). Gray rows are values reported by the original papers; ∗: estimated as in Table 1. Mem.: peak training memory.

| Method | Trainable params↓ | GPU-h↓ | Mem. (GB)↓ |
| --- | --- | --- | --- |
| RealtimeWAM | 165M<sup>∗</sup> | 129 | 24.73 |
| AnyStep-WAM | 104.4M | - | >20 |
| Flash-WAM | 1.02B | 96 | >20 |
| 1Step-WAM | 13.4M | - | - |
| SPECWAM | 3.3M | 0.53 | 0.63 |

noised draft (‘Redraw from noise’) lowers success by **3.24%** to 88.00%, even 1.89% below ‘Always correct’ (89.89%). This corroborates that a rejected draft still provides a useful starting point for the teacher’s redraw (cf . §3.3).

**Mechanism Analysis.** To understand why a single step from the draft suffices, we analyze the error of the rejected drafts in Fig. 2. Of this error, 99% is a per-joint offset and a slow drift, i.e., the draft is smooth but misplaced. The light correction only halves this error (0.129 →0.065), whereas the redraw brings it to 0.021, close to the distance between two teacher samples (0.018). Redrawing from another request’s draft at the same level is worse (0.032), so the redraw relies on the draft itself rather than on the noise level alone. One step from pure noise, in contrast, carries 7× the high-frequency energy of the teacher, i.e., the jitter in Fig. 2(a). The two levels also cross over: for accepted drafts, the light correction stays closer to the teacher than the redraw (0.0058 vs. 0.0081), whereas for rejected drafts, the redraw is three times closer (0.021 vs. 0.065). In closed loop, accordingly, redrawing every draft lowers success by 0.85% (Table 3). This explains why accepted drafts are kept at the low level and rejected ones are redrawn from the noised draft rather than from pure noise (cf . §3.3).

**Distribution Shift.** We further study the robustness of SPECWAM by evaluating the LIBERO policies zero-shot on LIBERO-Plus (Table 4; per perturbation in Table C.1). SPECWAM reaches 51.42% average success over the seven perturbations, higher than the teacher (50.49%) by **0.93%**. Note that neither the draft student nor the threshold is tuned on LIBERO-Plus. This suggests that SPECWAM keeps the teacher’s accuracy beyond the training distribution.

**Cache-Aware Draft Student.** In addition, we examine the training cost of the draft student (Table 5). The student has only **3.3**M trainable parameters, 4× fewer than the nextsmallest student (1Step-WAM, 13.4M), and uses at most 0.53 GPU-hours and **0.63** GB of peak memory per teacher and benchmark, while RealtimeWAM needs 24.73 GB. As each optimization step only reads the cached keys and values

Table 6. Request latency (§4.3) on an H100. FrW/FW: Faster-WAM/FastWAM. Alg.: eager SPECWAM over the eager teacher; BIE: its further speedup. Eager columns re-encode the text for every request, as the official policy does; BIE also caches the text embeddings (1.27× of its speedup).

| Setting | Teacher (ms Eager↓ | ) SPECW Eager↓ | AM (ms) BIE↓ | Speedup Alg.↑ BIE↑ Total↑ |
| --- | --- | --- | --- | --- |
| FrW, RoboTwin 2.0 | 315.55 | 104.43 | 16.39 | 3.02× 6.37× 19.2× |
| FrW, LIBERO | 319.60 | 107.09 | 15.15 | 2.98× 7.07× 21.1× |
| FW, RoboTwin 2.0 | 398.48 | 93.89 | 18.25 | 4.24× 5.14× 21.8× |
| FW, LIBERO | 410.77 | 93.65 | 17.35 | 4.39× 5.40× 23.7× |

and updates the draft block, the teacher never runs during training. This confirms that the cache-aware design keeps distillation cheap, i.e., over **180**× fewer GPU-hours than the reported costs of RealtimeWAM and Flash-WAM.

**Bit-Invariant Execution.** Finally, we assess the request latency (Table 6). On RoboTwin 2.0, SPECWAM is already 3.02× and 4.24× faster than the teacher in eager execution with FasterWAM and FastWAM, respectively. BIE, which also caches the text embeddings, further accelerates it by 6.37× and 5.14× while reproducing the reference outputs bitwise, so that the two factors multiply to **19.2**× and **21.8**×, i.e., 16.39 and 18.25 ms per request. LIBERO shows the same trend, with total speedups of **21.1**× and **23.7**×. This verifies that the two gains are complementary.

## 5. Conclusion

In this work, we present SPECWAM, a draft-and-correct decoding framework that accelerates cached-video WAMs with the frozen teacher kept in the loop. Instead of deciding whether to execute the draft or the teacher, SPECWAM drafts the whole chunk via a cache-aware draft student, and lets a single batched teacher call correct an accepted draft and redraw a rejected one via an in-batch check-and-redraw. SPECWAM enjoys several merits: **i)** every request costs exactly one teacher call, so its latency is fixed; **ii)** it requires minimal training cost, as the teacher stays frozen and only 3.3M parameters are trained in under one GPU-hour; and **iii)** it generalizes well, keeping the teacher’s accuracy zero-shot under unseen perturbations. Extensive experiments with two cached-video WAMs on three simulation benchmarks verify that SPECWAM performs on par with its teachers and, together with a bit-invariant execution engine, runs up to 23.7× faster than the official teacher. We hope this work encourages the community to look beyond accepting or rejecting a draft, as what the teacher can make of a draft deserves equal attention for efficient robot policies.

## Impact Statement

This paper presents work whose goal is to advance the field of machine learning, specifically the inference efficiency of learned robot manipulation policies. Faster policies may

8

<!-- page 9 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

make robots cheaper to deploy, and the same safety supervision as for the original policies applies. We see no other societal consequences that must be highlighted.

## References

Akbari, A., Zhang, C., Akbari, A., Zhao, L., Chen, Y., Chen, W., Zhang, X., Yuan, G., and Wang, Y. Flash-WAM: Modality-Aware Distillation for World Action Models. arXiv preprint arXiv:2606.05254, 2026.

Bajpai, D. J., Agarwal, S., Saxena, A., Kulkarni, K., Mitra, S., and Hanawal, M. K. FlowCast: Trajectory Forecasting for Scalable Zero-Cost Speculative Flow Matching. In ICLR, 2026.

Bi, H., Tan, H., Xie, S., Wang, Z., Huang, S., Liu, H., Zhao, R., Feng, Y., Xiang, C., Rong, Y., Zhao, H., Liu, H., Su, Z., Ma, L., Su, H., and Zhu, J. Motus: A Unified Latent Action World Model. In CVPR, pp. 35101–35113, 2026.

Black, K., Brown, N., Darpinian, J., Dhabalia, K., Driess, D., Esmail, A., Equi, M. R., Finn, C., Fusai, N., Galliker, M. Y., Ghosh, D., Groom, L., Hausman, K., ichter, b., Jakubczak, S., Jones, T., Ke, L., LeBlanc, D., Levine, S., Li-Bell, A., Mothukuri, M., Nair, S., Pertsch, K., Ren, A. Z., Shi, L. X., Smith, L., Springenberg, J. T., Stachowicz, K., Tanner, J., Vuong, Q., Walke, H., Walling, A., Wang, H., Yu, L., and Zhilinsky, U. π<sub>0</sub>.5: a Vision-Language-Action Model with Open-World Generalization. In CoRL, pp. 17–40, 2025a.

Black, K., Brown, N., Driess, D., Esmail, A., Equi, M. R., Finn, C., Fusai, N., Groom, L., Hausman, K., Ichter, B., Jakubczak, S., Jones, T., Ke, L., Levine, S., Li-Bell, A., Mothukuri, M., Nair, S., Pertsch, K., Shi, L. X., Smith, L., Tanner, J., Vuong, Q., Walling, A., Wang, H., and Zhilinsky, U. π<sub>0</sub>: A Vision-Language-Action Flow Model for General Robot Control. In RSS, 2025b.

Black, K., Galliker, M. Y., and Levine, S. Real-Time Execution of Action Chunking Flow Policies. In NeurIPS, 2025c.

Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv preprint arXiv:2302.01318, 2023.

Chen, S., Moradi, M., Paynabar, K., and Yan, H. Flow Mismatching: Unsupervised Anomaly Detection via Velocity Discrepancies in Flow Matching Models. In NeurIPS, 2026a.

Chen, T., Chen, Z., Chen, B., Cai, Z., Liu, Y., Li, Z., Liang, Q., Lin, X., Ge, Y., Gu, Z., Deng, W., Guo, Y., Nian, T., Xie, X., Chen, Q., Su, K., Xu, T., Liu, G., Hu, M., Gao,

H.-A., Wang, K., Liang, Z., Qin, Y., Yang, X., Luo, P., and Mu, Y. RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation. In ICML, pp. 13673–13699, 2026b.

Chi, C., Xu, Z., Feng, S., Cousineau, E., Du, Y., Burchfiel, B., Tedrake, R., and Song, S. Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. The International Journal of Robotics Research, 44(10–11), 2025.

Dao, T., Fu, D. Y., Ermon, S., Rudra, A., and Re, C. FlashAt- ´ tention: Fast and Memory-Efficient Exact Attention with IO-Awareness. In NeurIPS, 2022.

De Bortoli, V., Galashov, A., Gretton, A., and Doucet, A. Accelerated Diffusion Models via Speculative Sampling. In ICML, pp. 12590–12631, 2025.

Ding, K., He, Y., Quan, R., and Yang, Y. WAM-Cache: Staleness-Bounded KV Reuse for Efficient World Action Models. arXiv preprint arXiv:2610.11401, 2026.

Elhoushi, M., Shrivastava, A., Liskovich, D., Hosmer, B., Wasti, B., Lai, L., Mahmoud, A., Acun, B., Agarwal, S., Roman, A., Aly, A., Chen, B., and Wu, C.-J. Layer-Skip: Enabling Early Exit Inference and Self-Speculative Decoding. In ACL, 2024.

Fei, S., Wang, S., Shi, J., Dai, Z., Cai, J., Qian, P., Ji, L., He, X., Zhang, S., Fei, Z., Fu, J., Gong, J., and Qiu, X. LIBERO-Plus: A Progressive Robustness Benchmark for Visual-Language-Action Models. In CVPR, pp. 38574–38583, 2026.

Funk, N., Urain, J., Carvalho, J., Prasad, V., Chalvatzaki, G., and Peters, J. ActionFlow: Equivariant, Accurate, and Efficient Policies with Spatially Symmetric Flow Matching. arXiv preprint arXiv:2409.04576, 2024.

Geng, Z., Deng, M., Bai, X., Kolter, Z., and He, K. Mean Flows for One-step Generative Modeling. In NeurIPS, 2025.

Gray, A. Getting Started with CUDA Graphs. NVIDIA Technical Blog, 2019.

Hinton, G., Vinyals, O., and Dean, J. Distilling the Knowledge in a Neural Network. arXiv preprint arXiv:1503.02531, 2015.

Ho, J., Jain, A., and Abbeel, P. Denoising Diffusion Probabilistic Models. In NeurIPS, 2020.

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. LoRA: Low-Rank Adaptation of Large Language Models. In ICLR, 2022.

9

<!-- page 10 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

Hu, Y., Guo, Y., Wang, P., Chen, X., Wang, Y.-J., Zhang, J., Sreenath, K., Lu, C., and Chen, J. Video Prediction Policy: A Generalist Robot Policy with Predictive Visual Representations. In ICML, pp. 24328–24346, 2025.

Kim, D., Lai, C.-H., Liao, W., Murata, N., Takida, Y., Uesaka, T., He, Y., Mitsufuji, Y., and Ermon, S. Consistency Trajectory Models: Learning Probability Flow ODE Trajectory of Diffusion. In ICLR, 2024.

Kim, M. J., Gao, Y., Lin, T.-Y., Lin, Y.-C., Ge, Y., Lam, G., Liang, P., Song, S., Liu, M.-Y., Finn, C., and Gu, J. Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning. arXiv preprint arXiv:2601.16163, 2026.

Leviathan, Y., Kalman, M., and Matias, Y. Fast Inference from Transformers via Speculative Decoding. In ICML, 2023.

Li, J., Guo, T., Ye, Y., Zhang, R., Chi, X., Sun, Q., Li, Y., Lou, Y., Wang, J., Lu, Z., Guo, M., and Zhang, S. Efficient-WAM: A 1B-Parameter World-Action Model with Low-Cost Future Imagination. arXiv preprint arXiv:2606.10040, 2026a.

Li, L., Zhang, Q., Luo, Y., Yang, S., Wang, R., Zhang, L., Yu, M., Gao, Z., Xue, N., Zhou, B., Zhu, X., Ding, M., Shen, Y., and Xu, Y. Causal World Modeling for Robot Control. In RSS, 2026b.

Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. In ICML, pp. 28935–28948, 2024.

Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., and Le, M. Flow Matching for Generative Modeling. In ICLR, 2023.

Liu, B., Zhu, Y., Gao, C., Feng, Y., Liu, Q., Zhu, Y., and Stone, P. LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning. In NeurIPS Datasets and Benchmarks Track, 2023a.

Liu, F., Zhang, S., Wang, X., Wei, Y., Qiu, H., Zhao, Y., Zhang, Y., Ye, Q., and Wan, F. Timestep Embedding Tells: It’s Time to Cache for Video Diffusion Model. In CVPR, 2025.

Liu, H., Li, Y., Ji, K., Chen, X., Cui, H., Shen, Y., Meng, Y., Wu, C., Jiang, J., Li, B., and Wang, Z. RealtimeWAM: How Fast Can I Run My World Action Model? arXiv preprint arXiv:2610.10079, 2026.

Liu, X., Gong, C., and Liu, Q. Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. In ICLR, 2023b.

Loshchilov, I. and Hutter, F. Decoupled weight decay regularization. In ICLR, 2019.

Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., and Zhu, J. DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps. In NeurIPS, 2022.

Luan, W., Li, J., Zhao, W., Ma, R., and Wu, T. SnapFlow: One-Step Action Generation for Flow-Matching VLAs via Progressive Self-Distillation. arXiv preprint arXiv:2604.05656, 2026.

Luo, S., Tan, Y., Huang, L., Li, J., and Zhao, H. Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference. arXiv preprint arXiv:2310.04378, 2023.

Lv, C., Du, J., Feng, S., Yong, Y., Gu, S., Yang, S., Gong, R., Ren, S., Zhang, T., and Wang, W. RealtimeWAM: One-Step Asynchronous World Action Models. arXiv preprint arXiv:2610.06617, 2026.

Ma, L., Yang, R. H., Abyaneh, A., Xue, G. Z., Rahmati, B., Clemente, M., Hu, Z., Chen, A., Cao, T., Zhang, Z., and Zhang, Y. Faster-WAM: Do World Action Models Need Deep Action Modules? arXiv preprint arXiv:2608.02365, 2026.

Ma, X., Fang, G., and Wang, X. DeepCache: Accelerating Diffusion Models for Free. In CVPR, 2024.

Meng, C., He, Y., Song, Y., Song, J., Wu, J., Zhu, J.-Y., and Ermon, S. SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations. In ICLR, 2022.

Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R. Y. Y., Zhu, A., Yang, L., Shi, X., Shi, C., Chen, Z., Arfeen, D., Abhyankar, R., and Jia, Z. SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification. In ASPLOS, pp. 932–949, 2024.

Niu, J., Gu, K., Zhao, Y., Liang, S., Wang, T., Hu, X., Wang, Y., and Li, H. Realtime-VLA FLASH: Speculative Inference Framework for Diffusion-based VLAs. arXiv preprint arXiv:2605.13778, 2026.

Peebles, W. and Xie, S. Scalable Diffusion Models with Transformers. In ICCV, 2023.

Prasad, A., Lin, K., Wu, J., Zhou, L., and Bohg, J. Consistency Policy: Accelerated Visuomotor Policies via Consistency Distillation. In RSS, 2024.

Salimans, T. and Ho, J. Progressive Distillation for Fast Sampling of Diffusion Models. In ICLR, 2022.

10

<!-- page 11 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

Shen, Y., Wei, F., Du, Z., Liang, Y., Lu, Y., Yang, J., Zheng, N., and Guo, B. VideoVLA: Video Generators Can Be Generalizable Robot Manipulators. In NeurIPS, 2025.

Song, J., Meng, C., and Ermon, S. Denoising Diffusion Implicit Models. In ICLR, 2021.

Song, Y., Dhariwal, P., Chen, M., and Sutskever, I. Consistency Models. In ICML, 2023.

Su, R., Chen, P., Geng, H., Zhang, S., Yuan, Z., Rong, Y., Yu, C., Huang, H., and Chen, T. 1Step-WAM: Your World Action Model but Faster using 1-Step Action Generation. arXiv preprint arXiv:2610.15625, 2026.

Team Wan, Wang, A., Ai, B., Wen, B., Mao, C., Xie, C.-W., Chen, D., Yu, F., Zhao, H., Yang, J., Zeng, J., Wang, J., Zhang, J., Zhou, J., Wang, J., Chen, J., Zhu, K., Zhao, K., Yan, K., Huang, L., Feng, M., Zhang, N., Li, P., Wu, P., Chu, R., Feng, R., Zhang, S., Sun, S., Fang, T., Wang, T., Gui, T., Weng, T., Shen, T., Lin, W., Wang, W., Wang, W., Zhou, W., Wang, W., Shen, W., Yu, W., Shi, X., Huang, X., Xu, X., Kou, Y., Lv, Y., Li, Y., Liu, Y., Wang, Y., Zhang, Y., Huang, Y., Li, Y., Wu, Y., Liu, Y., Pan, Y., Zheng, Y., Hong, Y., Shi, Y., Feng, Y., Jiang, Z., Han, Z., Wu, Z.-F., and Liu, Z. Wan: Open and Advanced Large-Scale Video Generative Models. arXiv preprint arXiv:2503.20314, 2025.

Tillet, P., Kung, H. T., and Cox, D. Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations. In MAPL, pp. 10–19, 2019.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., and Polosukhin, I. Attention Is All You Need. In NeurIPS, 2017.

Wang, L., An, Z., Zhang, M., Dai, C., Xu, Y., Cui, C., Wang, J., Yang, Z., Chen, Y., Zhou, L., and Lu, C.-T. GlanceWAM: Sparse Test-Time Imagination for World-Action Models. arXiv preprint arXiv:2608.23927, 2026a.

Wang, R., Wang, X., Yang, D., Li, Y., Chen, C., Wang, Z., and Qi, X. AnyStep-WAM: Budget-Aligned Distillation and Adaptive Inference for World Action Models. arXiv preprint arXiv:2609.33748, 2026b.

Wang, S., Yu, R., Yuan, Z., Yu, C., Gao, F., Wang, Y., and Wong, D. F. Spec-VLA: Speculative Decoding for Vision-Language-Action Models with Relaxed Acceptance. In EMNLP, 2025a.

Wang, Y., Huang, S., Li, M., Zhang, C., Liang, J., Jin, W., Chen, Y., Chi, X., Zhou, D., Yu, Q., Wang, Y.-K., Rui, Y., Yao, S., Yuan, Z., Shen, Z., Zhu, K., Zhu, Z., Gao, N., Chi, X., He, G., Zhang, S., Dong, H., Shao, L., and Zhao, H. OpenWAM: An Open, Modular Exploration Towards Systematic World-Action Model Pretraining. arXiv preprint arXiv:2609.07398, 2026c.

Wang, Z., Li, M., Mandlekar, A., Xu, Z., Fan, J., Narang, Y., Fan, L., Zhu, Y., Balaji, Y., Zhou, M., Liu, M.-Y., and Zeng, Y. One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation. In ICML, pp. 63399–63416, 2025b.

Wang, Z., Lin, Z., Li, R., Zhang, Y., Yang, X., Mi, S., and Wei, X.-S. Open-Loop Planning, Closed-Loop Verification: Speculative Verification for VLA. arXiv preprint arXiv:2604.02965, 2026d.

Xu, L., Li, B., Wu, H., Han, C., Li, X., Hua, M., Jiang, S., Cao, T., Li, C., Zhong, S., and Wang, S. Embodied.cpp: A Portable Inference Runtime of Embodied AI Models on Heterogeneous Robots. arXiv preprint arXiv:2607.02501, 2026.

Xu, S., Wang, Y., Xia, C., Zhu, D., Huang, T., and Xu, C. VLA-Cache: Efficient Vision-Language-Action Manipulation via Adaptive Token Caching. In NeurIPS, 2025.

Ye, S., Ge, Y., Zheng, K., Gao, S., Yu, S., Kurian, G., Indupuru, S., Tan, Y. L., Zhu, C., Xiang, J., Malik, A., Lee, K., Liang, W., Ranawaka, N., Gu, J., Xu, Y., Wang, G., Hu, F., Narayan, A., Bjorck, J., Wang, J., Kim, G., Niu, D., Zheng, R., Xie, Y., Wu, J., Wang, Q., Julian, R., Xu, D., Du, Y., Chebotar, Y., Reed, S., Kautz, J., Zhu, Y., Fan, L. J., and Jang, J. World Action Models are Zero-shot Policies. arXiv preprint arXiv:2602.15922, 2026.

Yin, T., Gharbi, M., Park, T., Zhang, R., Shechtman, E., Durand, F., and Freeman, W. T. Improved Distribution Matching Distillation for Fast Image Synthesis. In NeurIPS, 2024a.

Yin, T., Gharbi, M., Zhang, R., Shechtman, E., Durand, F., Freeman, W. T., and Park, T. One-step Diffusion with Distribution Matching Distillation. In CVPR, 2024b.

Yuan, T., Dong, Z., Liu, Y., and Zhao, H. Fast-WAM: Do World Action Models Need Test-time Future Imagination? arXiv preprint arXiv:2603.16666, 2026.

Ze, Y., Zhang, G., Zhang, K., Hu, C., Wang, M., and Xu, H. 3D Diffusion Policy: Generalizable Visuomotor Policy Learning via Simple 3D Representations. In RSS, 2024.

Zhang, G., Chen, L., Hu, X., Wang, P., Chen, J., He, C., and Zhang, L. OSWAM: An Effective World Action Model with One-Step Action Generation. arXiv preprint arXiv:2610.35850, 2026.

Zhang, J., Wang, J., Li, H., Shou, L., Chen, K., Chen, G., and Mehrotra, S. Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding. In ACL, 2024.

11

<!-- page 12 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

Zhang, Q., Liu, Z., Fan, H., Liu, G., Zeng, B., and Liu, S. FlowPolicy: Enabling Fast and Robust 3D Flow-Based Policy via Consistency Flow Matching for Robot Manipulation. In AAAI, pp. 14754–14762, 2025.

Zhao, T. Z., Kumar, V., Levine, S., and Finn, C. Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware. In RSS, 2023.

Zhao, W., Jiang, H., Shi, X., Liu, L., Huang, F., Su, Z., Sui, W., and Wang, X. Faster-WAM: Efficient Inference-Time Future Conditioning for Robust World Action Models. arXiv preprint arXiv:2608.04404, 2026a.

Zhao, W., Nguyen, L., Lu, Z., and Shang, Y. C3ache: Accelerating World Action Models with Cross Inference Chunk Cache. arXiv preprint arXiv:2606.08962, 2026b.

Zheng, Z., Mao, Z., Li, M., Chen, J., Sun, X., Zhang, Z., Cao, D., Mei, H., and Chen, X. KERV: Kinematic-Rectified Speculative Decoding for Embodied VLA Models. In DAC, 2026.

Zhou, J., Lv, J., Li, R., Zhang, L., Wang, Y., Zhang, W., and Qi, L. QuantWAMs: Calibrating at the Right Granularity for World Action Models. arXiv preprint arXiv:2607.28405, 2026.

Zhu, Y., Wu, R., Chen, Y., Zou, J., Hu, Y., and Chen, X. PACT-VLA: Speculative Action-Chunk Verification with Pre-Commit Observations. arXiv preprint arXiv:2610.28019, 2026.

12

<!-- page 13 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

Table A.1. Analysis of bitwise equality (§A) of BIE.

| Test | Cases | Identical↑ |
| --- | --- | --- |
| Fused kernels | 618 | 618 |
| Fixed observations, RoboTwin 2.0 | 192 | 192 |
| Fixed observations, LIBERO-Long | 192 | 192 |
| Closed-loop replay | 300 | 300 |

In the appendix, we provide the following items that provide deeper insight into our contributions:

• Implementation details $( \S A )$

• Latency details (§B)

• Additional results (§C)

• Discussion of limitations (§D)

## A. Implementation Details

**Inference Procedure.** Algorithm 1 summarizes one request of SPECWAM (§3).

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Inference procedure of SPECWAM (§A).
1: Input: observation and instruction, fixed noise E, lev-
els $\sigma _ { \mathrm { c h k } }$ and $\sigma _ { \mathbf { r } } ,$ threshold τ
2: M ← one pass of the video transformer and the text
encoder, with the state (cache)
3: $\hat { A } \leftarrow f _ { \mathrm { D F T } } ( \boldsymbol { K } _ { c _ { L } } , \boldsymbol { V } _ { c _ { L } } , \boldsymbol { T } , \boldsymbol { q } )$ (Eq. 4)
4: $\hat { A } ^ { \sigma _ { \mathrm { c h k } } } , \hat { A } ^ { \sigma _ { \mathrm { r } } } \leftarrow \mathrm { n o i s e } \; \hat { A }$ with $E$ at $\sigma _ { \mathrm { c h k } }$ and $\sigma _ { \mathrm { r } }$ (Eq. 3)
5: $[ U _ { \mathrm { c h k } } , U _ { \mathrm { r } } ] \leftarrow f ( [ \hat { A } ^ { \sigma _ { \mathrm { c h k } } } , \hat { A } ^ { \sigma _ { \mathrm { r } } } ] , [ \sigma _ { \mathrm { c h k } } , \sigma _ { \mathrm { r } } ] ; \mathcal { M } )$ (one call)
6: $\bar { A } \leftarrow \hat { A } ^ { \sigma _ { \mathrm { c h k } } } - \sigma _ { \mathrm { c h k } } U _ { \mathrm { c h k } }$ ; compute s (Eqs. 6-7)
7: $\tilde { A }   \leftarrow   \hat { A } ^ { \sigma _ { \mathrm { r } } }   -   \sigma _ { \mathrm { r } } U _ { \mathrm { r } }$ (redraw)
8: if $s   \leq   \tau$ then
9: return $\bar { A }$ (accepted)
10: end if
11: return $\tilde { A }$ (rejected; still 1 teacher call)
</div>

**Network Architecture.** The draft student has hidden width d= 1024, feed-forward width 4096, and 24 attention heads of width 128, i.e., D = 3072. On FasterWAM, it reads layer $c _ { L } = 2 8 ,$ the last of $L = 8$ conditioning layers, over the current frame and the future slots $( S = 2 9 4$ on LIBERO and 360 on RoboTwin 2.0). On FastWAM, it reads layer $c _ { L }   =   2 9$ , the last layer of its action expert, over the current frame. The student runs under BF16 autocast, and the gripper dimensions, excluded from J in Eq. 7, are kept in Eq. 5. Its adaptive-norm modulation takes the teacher’s embedding of $\sigma   =   0$ as input, i.e., the clean end of the schedule, as the draft is a clean chunk.

**Training Details.** All draft students are trained with AdamW (Loshchilov & Hutter, 2019) (betas (0.9, 0.95), weight decay 0.01), a 5% linear warm-up followed by co-sine decay, and a batch size of 16 on one GPU for 10 epochs. The learning rate is $5   \times   1 0 ^ { - 4 }$ , and the checkpoint with the lowest validation error is kept. In Eq. 5, SmoothL1 has a

Table B.1. Eager latency per component (§B) with FasterWAM on RoboTwin 2.0, averaged over 300 requests on an H100, with the text re-encoded for every request. –: not applicable.

| Component | Teacher (ms)↓ | SPECWAM (ms)↓ |
| --- | --- | --- |
| Text encoding | 21.57 | 21.58 |
| Camera pre-processing | 2.35 | 2.35 |
| VAE | 6.10 | 6.11 |
| Video prefill | 33.51 | 33.53 |
| Draft student | - | 1.96 |
| Action expert, per call | 23.07 | 23.69 |
| Action expert, all calls | 230.74 | 23.69 |
| Remaining policy work | 10.76 | 11.98 |
| Post-processing | 0.49 | 0.51 |
| Total | 305.52 | 101.71 |

unit transition point, and the weights, normalized to sum to one, are $w _ { i } \propto \gamma ^ {   i - 1 }$ for $i \leq P$ and $w _ { i } \propto \lambda \mathrm { ~ f o r ~ } i > P ; P$ is sampled from $\{ 1 , \cdots , 1 0 \}$ with $\gamma   =   0 . 9$ on LIBERO and fixed to R with $\gamma   =   1$ on RoboTwin 2.0, and $\lambda   =   0 . 1$ on both. The labels cover 20,000/300/300 observations per suite for train/val/test on LIBERO, with one student shared by the four suites, and 100,000/5,000/5,000 observations over the 50 tasks of RoboTwin 2.0.

**Low-Rank Adaptation.** Following self-speculative decoding (Zhang et al., 2024; Elhoushi et al., 2024), the student keeps the teacher’s block at $c _ { L }$ frozen and adds rank-64 adapters to its attention and feed-forward projections, together with a trainable modulation, $i . e . ,$ 3.33M trainable parameters on RoboTwin 2.0 and 3.31M on LIBERO for both teachers; the two counts differ only in the state and action dimensions. The adapters are merged into the block for deployment.

**Evaluation Protocol.** We follow the official evaluation of both teachers with seed 42. On RoboTwin 2.0, the first 100 seeds that pass the expert check are kept per task and domain, the instructions are drawn from the unseen set, and the instruction of each scene is drawn with a per-scene seed, so that every method runs on the same scenes and instructions. The thresholds are calibrated on 200 rollouts on RoboTwin 2.0, whose seeds do not overlap the test seeds, and on 20 rollouts per LIBERO suite on initial states 0 and 1.

**Bit-Invariant Execution.** BIE captures each request as one CUDA graph (Gray, 2019), from the VAE to the corrected draft, the redraw, and the score; the decision then selects one of the two outputs on the host. Within the graph, element-wise operators are fused into Triton (Tillet et al., 2019) kernels, the video prefill stops at layer $c _ { L } ,$ and constants and key-value buffers are allocated once per episode. None of these transformations changes the arithmetic of the reference, and the draft, the score, the decision, and the executed chunk are bitwise identical to the reference in all tests (Table A.1).

13

<!-- page 14 of 14 -->

SPECWAM: Unlocking Real-Time World Action Models in One GPU-Hour with Draft-and-Correct Decoding

Table C.1. Robustness results per perturbation (§C) on LIBERO-Plus (Fei et al., 2026) with FastWAM. Backgr.: background; Avg.: mean over the seven perturbations.

| Method | Calls↓ | Camera↑ | Robot↑ | Language↑ | Light↑ | Backgr.↑ | Noise↑ | Layout↑ | Avg.↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Teacher | 10.00 | 19.11 | 46.92 | 67.76 | 88.61 | 47.76 | 28.41 | 54.86 | 50.49 |
| SPECWAM | 1.00 | 16.14 | 45.87 | 70.85 | 85.03 | 47.68 | 29.92 | 64.46 | 51.42 |

Table C.2. Impact of the batch size (§C) on a teacher call of FastWAM with CUDA graphs on an H100. RT: RoboTwin 2.0.

| Batch | ms per LIBERO↓ | call <sub>RT</sub>↓ |
| --- | --- | --- |
| 1 | 7.86 | 7.75 |
| 2 | 8.37 | 8.29 |
| 3 | 8.78 | 8.72 |
| 4 | 9.10 | 9.04 |

## B. Latency Details

Table B.1 decomposes an eager request with FasterWAM on RoboTwin 2.0. As in the eager columns of Table 6, the text is re-encoded for every request. The breakdown is measured in a separate instrumented run, so its totals differ by about 3% from those in Table 6.

## C. Additional Results

Table C.1 reports the results on each LIBERO-Plus perturbation, and Table C.2 the cost of a teacher call under different batch sizes. On an H100 with CUDA graphs, stacking the redraw row with the check row adds only 0.51 ms (6.5%) on LIBERO and 0.54 ms (7.0%) on RoboTwin 2.0 to a teacher call (Table C.2). In eager execution, the latency stays nearly unchanged with the batch size, as a call is bound by kernel launches rather than by GPU compute, so the extra row is computed nearly for free.

## D. Limitations

SPECWAM relies on cached-video WAMs, in which the video features are computed once per request and shared by all action denoising steps. For WAMs that jointly denoise video and actions, such as OpenWAM-α (Wang et al., 2026c), the video transformer runs at every step, and a draft-and-correct request would not reduce the dominant cost. Note that the requirements of Eq. 3 also hold for flow-matching VLAs whose action expert reads a cached vision-language prefix (Black et al., 2025b;a). In addition, all experiments are run in simulation. In future work, we will extend SPECWAM to such VLAs and evaluate it on real robots.

14