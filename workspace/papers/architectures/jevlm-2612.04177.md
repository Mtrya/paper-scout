<!-- page 1 of 17 -->

arXiv:2612.04177v1 [cs.CV] 2 Dec 2026

![Chart block](doc:933ba7e/tier:basic/page:1/block:2)

# JeVLM: System 1.5 Made Easy for VLMs

Shihua Zhang, Haiquan Lu, Xinchao Wang

National University of Singapore, Singapore

suhzhang001@gmail.com, haiquanlu@u.nus.edu, xinchao@nus.edu.sg

## Abstract

Recent System 1 models offer fast, intuitive judgments without extended deliberation, while System 2 models rely on autoregressive reasoning in vision-language models (VLMs) to tackle complex problems. Rather than treating these two systems separately, we explore whether a single VLM can leverage its own rapid decisions to steer the reasoning process, combining strong performance and high efficiency within a System 1.5 framework. In this paper, we introduce **JeVLM**, a simple yet effective paradigm that turns a single frozen VLM into a System 1.5 reasoner by interleaving Pilot mode for fast System 1-style decisions with Jet mode for deliberate System 2-style reasoning and answering, without any additional training or auxiliary models. Specifically, Pilot controls **when to think**, adaptively initiating or terminating chain-of-thought (CoT) to avoid redundant and potentially misleading thinking. It also determines **what to see**, limiting the visual evidence initially delivered to Jet and supplying additional observations as needed. Guided by these decisions from Pilot, Jet reasons or directly answers using the available CoT trace and selected visual evidence. In turn, Jet’s evolving CoT trace informs Pilot’s subsequent decisions, forming a closed-loop **System 1.5** process to continuously adapt its own reasoning and visual evidence. Experiments across multiple VLM backbones and visual benchmarks demonstrate that **JeVLM** rivals both System 2 CoT and recent System 1.5 methods, while offering substantial speedups on these VLM backbones. The project page is available at [https://suhzhang.github.io/JeVLM](https://suhzhang.github.io/JeVLM).

## 1. Introduction

Benefiting from autoregressive chain-of-thought (CoT) reasoning of vision-language models (VLMs) [30, 51], modern intelligence systems are able to solve increasingly complex visual tasks, including visual question answering [40, 65], visual reasoning [15, 54], visual grounding [2, 34], video

![Chart block](doc:933ba7e/tier:basic/page:1/block:11)

![Image block](doc:933ba7e/tier:basic/page:1/block:12)

![Chart block](doc:933ba7e/tier:basic/page:1/block:13)

Figure 1. Paradigms of different methods. (a) Routing selects between System 1 and System 2. (b) Auxiliary model guides System 2 reasoning. (c) Paradigm of JeVLM. Pilot steers Jet, whose CoT informs subsequent decisions. Both share one frozen VLM. (d) Mean accuracy and latency across 10 benchmarks with Qwen3.8-27B-FP8 [39]. JeVLM establishes a new Pareto frontier.

understanding [9, 49], etc. [5, 41, 63]. Despite its impressive effectiveness, some studies regard such an exquisite yet heavy system as System 2, while proposing a significantly lighter System 1 that can make fast and intuitive judgments with fewer output tokens or even only one token [1, 58, 60]. A representative example is Jev [1], which can directly answer structured questions within a single forward pass, offering comparable performance to System 2 models in various easy tasks, e.g., multiple-choice question answering and text classification [6, 22, 25].

To combine the complementary nature of System 1’s efficiency and System 2’s effectiveness as mentioned above, a straightforward way is routing to select between fast and slow reasoning, either once or repeatedly throughout task

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">\*Corresponding author</span></small>

1

<!-- page 2 of 17 -->

execution [8, 57, 61], as shown in Figure 1(a). While promising, these methods primarily treat the two systems as alternatives, leaving their potential for deeper collaboration insufficiently explored. This motivates recent studies on System 1.5, which explore closer integration of fast prediction and deliberate reasoning [13, 50]. Figure 1(b) illustrates representative implementations that use auxiliary models to monitor and control ongoing reasoning [3, 28, 36]. Related approaches also learn control tokens that interleave textual reasoning and visual grounding [14]. However, these approaches rely on model-specific engineering or dedicated training for these control mechanisms, making it challenging to readily equip off-the-shelf VLMs with System 1.5 capabilities. This raises a practical question: Can System 1.5 be made easy for VLMs by using their own fast decision abilities to steer their reasoning process?

In this paper, we introduce **JeVLM**, a simple yet effec tive paradigm that enables an existing VLM itself to operate as a System 1.5 reasoner without additional training. As shown in Figure 1(c), **JeVLM** consists of two interleaved modes within the same frozen VLM $f _ { \phi } .$ . Specif ically, Pilot makes fast decisions about when to think and what to see without autoregressive token generation. These decisions then determine whether Jet should conduct CoT reasoning or proceed to answering, as well as what visual evidence it should receive. After each reasoning segment, Pilot updates the decisions based on all accumulated CoT context, guiding Jet’s subsequent reasoning as the task unfolds. This iterative collaboration allows **JeVLM** to adapt reasoning effort and visual evidence to the needs of each task, helping the model focus on useful observations and avoid unnecessary reasoning. In this way, **JeVLM** easily enables a single frozen VLM to operate as a System 1.5 reasoner without additional training or auxiliary models, while achieving better reasoning performance and lower inference latency, as shown in Figure 1(d).

In summary, our main contributions are as follows:

• Our proposed **JeVLM** shows that a single frozen VLM can implement System 1.5 through the interaction of its fast decisions and deliberate reasoning, without additional training or auxiliary models.

• We develop an iterative collaboration between Pilot and Jet to build the System 1.5, where System-1-style fast decisions jointly control CoT progression and visual evidence selection based on the evolving reasoning trace.

• Experiments across 3 VLM backbones and 10 benchmarks show that, compared with native CoT and existing methods, **JeVLM** achieves better accuracy, while reducing the inference latency.

## 2. Related Work

## 2.1. System 1 models

The view that System 1 is fast and intuitive while System 2 is slow and analytical originates from human cognition theories [17, 42]. In modern VLMs, they generally correspond to direct answering and explicit reasoning with autoregressive CoT [60], respectively. Recent studies further explore non-generative System 1 models such as Jev [1] that directly evaluate predefined answer options within a single forward pass, enabling fast and structured decision-making without autoregressive decoding. Related studies extend such decision models to multimodal inputs [37, 58, 66], develop specialized decision architectures [23, 67], examine decision capabilities in pretrained language models [26, 62], and even generate images [33].

## 2.2. Routing between System 1 and System 2

System 1 is efficient but may struggle with complex tasks, whereas System 2 offers stronger reasoning capabilities at a higher computational cost. Therefore, researchers propose routing that selects between direct answering and CoT to balance efficiency and reasoning ability. Some approaches learn this choice based on task difficulty [8, 46, 47, 61], while others use the confidence of initial predictions to determine whether additional reasoning is needed [31, 67]. More fine-grained approaches adapt reasoning depth across different steps of task execution [57]. Although routing can occur once or repeatedly, these methods primarily treat fast and slow inference as mutually exclusive execution paths. Our **JeVLM** instead uses fast decisions to guide ongoing CoT and select visual evidence, with the evolving reasoning trace informing subsequent decisions.

## 2.3. System 1.5 and adaptive reasoning

System 1.5 brings fast decisions and deliberate reasoning into closer collaboration. For example, System-1.5 Reasoning learns dynamic shortcuts across model depth and latent reasoning steps [50], while SanSi refines structured decisions through recurrent hidden-state computation without generating reasoning tokens [13]. More closely related to our work, SOMA uses a separate System 1 model to monitor and intervene in explicit System 2 reasoning, with the updated trace informing subsequent judgments [36]. Such ongoing control also involves deciding how much computation to allocate and when to stop CoT [43, 59]. DEER uses confidence in a trial answer to decide when to stop [55], while Certaindex allocates computation using answer consistency [12]. TrimR reads Yes/No probabilities from a separate lightweight verifier to check consistency between intermediate answers and stop redundant reasoning without generating verification text [28]. VTS-V similarly decides whether to continue visual reasoning, using a trained

2

<!-- page 3 of 17 -->

![Image block](doc:933ba7e/tier:basic/page:3/block:1)

Figure 2. Framework of JeVLM, with Pilot and Jet sharing one frozen VLM. In each loop, Pilot considers the question q, all input images I, and the available CoT trace. Its Reasoning Gate chooses between further CoT and answering, while its Evidence Selector selects images to supplement Jet’s existing context. Guided by the decisions, Jet either continues the CoT and returns the updated trace to Pilot for the next loop, or produces the final answer ending with EOS.

## 3.1. Overview

verifier to assess the evolving trajectory [3]. Additionally, visual reasoning in VLMs also involves deciding which evidence to use as CoT develops. Some methods revisit visual inputs or add informative observations to the reasoning context [4, 24, 32]. TVI-CoT learns Think, Look, and Answer control tokens to interleave textual reasoning, visual grounding, and answering [14]. For videos, Re-ViSe selects additional frames based on accumulated summaries, while VideoSeek gathers evidence through adaptive tool use [27, 53]. DMLR incorporates visual evidence into latent reasoning through feature injection [29], while ECRD guides decoding with an expanding pool of textual visual evidence and invokes a visual decider when uncertainty remains [64]. AVIS combines visual token pruning with a learned difficulty predictor that determines the number of reasoning rollouts [16]. Different from these methods, our **JeVLM** implements System 1.5 by coupling non-autoregressive decisions with autoregressive reasoning within a single frozen VLM, without additional training or auxiliary models. Using all input images and Jet’s evolving CoT, Pilot jointly decides whether to reason or answer and which images to add. These decisions then guide Jet, whose updated CoT in turn informs subsequent Pilot judgments.

## 3. Method

In this section, we present **JeVLM**, a System 1.5 framework that uses a single frozen VLM’s fast judgments to guide its reasoning and visual evidence selection. We first introduce the overall framework (Sec. 3.1) and then describe how Pilot decides when to think and what to see (Sec. 3.2). We next explain how Jet executes these decisions and feeds its evolving CoT back to Pilot, completing the inference loop (Sec. 3.3). Finally, we describe our efficient inference through context and parameter reuse (Sec. 3.4) and provide implementation details (Sec. 3.5).

In standard VLM inference, a model $f _ { \phi }$ takes a question q and visual input $\mathcal { I } = \{ \boldsymbol { I } _ { 1 } , \ldots , \dot { \boldsymbol { I } } _ { M } \}$ and generates a response through autoregressive next-token prediction [30, 54]. Each $I _ { i }$ is an image or a sampled video frame, and q includes the task instructions and required answer format. When CoT is enabled, the model keeps reasoning until producing the final answer, with the supplied images and accumulated CoT remaining in the context throughout inference [40, 51, 65]. However, as the CoT develops, the need for further reasoning and the relevance of individual images may change [53, 55]. Therefore, our JeVLM adds fast decisions on this inference process to control whether further reasoning is needed and which visual evidence to use. As shown in Figure 2, the same frozen VLM operates in Pilot mode for fast decisions and Jet mode for reasoning and answering. The two modes form a closed loop indexed by $k   =   1 , \ldots , K$ , with each loop consisting of Pilot’s decisions followed by Jet’s execution. In loop k, a Reasoning Gate decides whether further CoT is needed, while an Evidence Selector chooses images to add to Jet’s context. Both judgments use all input images and the available CoT history. Then Jet incorporates the selected images with its previous context, and follows the gate’s decision to reason or answer. When CoT reasoning is chosen and activated, Jet pauses after every $\Delta$ newly generated tokens and returns the accumulated trace back to Pilot for loop k + 1. Once final answer generation begins, Jet proceeds without thinking until the End of Sequence (EOS). This loop adjusts the amount of reasoning and the visual evidence supplied to Jet as the task unfolds, reducing unnecessary computation and distractions from irrelevant or ambiguous images.

## 3.2. Pilot mode for fast decisions

As discussed in Sec. 3.1, the need for further reasoning and visual evidence may change as CoT works toward an

3

<!-- page 4 of 17 -->

answer. We therefore use Pilot to assess whether further CoT is needed and which images would help. Figure 3 illustrates the details of Pilot, which includes a Reasoning Gate to decide whether to continue reasoning and an Evidence Selector to choose which images to add to the existing evidence. Note that these two components are not separate models. They are actually both implemented by the same frozen VLM model. Specifically, at the start of loop k, Pilot combines its current input state $\boldsymbol { s } _ { k } ^ { \mathrm { P i l o t } }   =   ( \boldsymbol { q } , \mathcal { I } , \mathcal { H } _ { k } , \mathcal { N } _ { k } )$ with two different types of statements $b _ { \mathrm { r e a s o n } }$ and $\{ \boldsymbol { b } _ { i } \; \mid \; i   \in   \mathcal { N } _ { k } \}$ . Here, Hk records the accumulated text context and selected images throughout the current CoT. $\mathcal { N } _ { k } \: = \: \{ 1 , \ldots , M \} \backslash \operatorname { I D } ( \mathcal { H } _ { k } )$ is the set of unselected image IDs, where $\mathrm { I D } ( \mathcal { H } _ { k } )$ extracts the IDs of already selected images in $\mathcal { H } _ { k }$ . And initially, $\mathcal { H } _ { 1 }   =   \emptyset$ and $\mathcal { N } _ { 1 } = \{ 1 , \ldots , M \}$ at the first loop. $b _ { \mathrm { r e a s o n } }$ asserts that further reasoning is needed, while $b _ { i }$ declares that an unselected image $I _ { i }$ would help answer the question, provided for the Reasoning Gate and Evidence Selector, respectively. The model judges whether each statement is true or false using the same state $s _ { k } ^ { \mathrm { P i l o t } } ,$ , guiding the subsequent reasoning control and evidence selection.

However, the frozen VLM cannot output a binary decision directly. Although it can generate a textual answer as “Yes” or “No”, this often requires autoregressive decoding and defeats our purpose of using $\mathtt { P i l o t }$ for fast decisions. To solve this, we obtain a decision score directly from the VLM’s logits of the first response token, and stop the decoding process before any other tokens are generated. For either type of statement, we construct a prompt $( s _ { k } ^ { \mathrm { P i l o t } } , b )$ containing the current state, the statement, and two options labeled $\text{" }  A  \text{" }$ for true and $\text{" } \mathbf{B} \text{" }$ for false. With thinking disabled, the VLM $f _ { \phi }$ outputs logits $z _ { k , b }$ of the full pre-defined vocabulary:

$$
\boldsymbol { z } _ { k , b } = \boldsymbol { f } _ { \phi } \big ( \boldsymbol { s } _ { k } ^ { \mathrm { P i l o t } } , \boldsymbol { b } \big ) .\tag{1}
$$

We then normalize the logits of $\text{" } \mathbf{A} \text{" }$ and $\text{" } \mathbf{B} \text{" }$ to obtain the probability for statement b being true:

$$
P _ { k } ( \mathrm { t r u e } \mid \boldsymbol { s } _ { k } ^ { \mathrm { P i l o t } } , \boldsymbol { b } ) = \frac { \exp { \boldsymbol { z } _ { k , b } [ \ell ( \mathrm { A } ) ] } } { \exp { \boldsymbol { z } _ { k , b } [ \ell ( \mathrm { A } ) ] } + \exp { \boldsymbol { z } _ { k , b } [ \ell ( \mathrm { B } ) ] } } ,\tag{2}
$$

where $\ell ( \cdot )$ gives the vocabulary index of a specific token. $P _ { k } ( \cdot )$ here may also be regarded as the score of the statement being true, so we can use it to make a binary decision easily with a threshold. With Eqs. (1) and (2), Pilot now can decide from these label logits without autoregressive decoding. And the Reasoning Gate and Evidence Selector apply their respective thresholds to turn these scores into decisions.

**Reasoning Gate.** We evaluate $b _ { \mathrm { r e a s o n } }$ using Eq. (2) and compare its reasoning score $p _ { k , \mathsf { r e a s o n } }$ with the threshold θ:

$$
\begin{aligned} &p_{k,\mathrm{reason}} = P_{k}(\mathrm{true} \mid \boldsymbol{s}_{k}^{\mathrm{Pilot}}, \boldsymbol{b}_{\mathrm{ reason}}), \\&c_{k,\mathrm{ reason}} = \mathbb{I}[p_{k,\mathrm{ reason}} \geq \theta],\\ \end{aligned}\tag{3}
$$

![Image block](doc:933ba7e/tier:basic/page:4/block:9)

Figure 3. Fast decisions in Pilot at loop k. The frozen VLM scores the reasoning and image selection statements using $\text{" } \mathbf{A} \text{" }$ (true) and $\text{" }\mathbf{B} \text{" }$ (false) logits. The Reasoning Gate and Evidence Selector apply thresholds θ and τ , respectively. Here, the gate selects answering, so Jet answers directly using its existing context $\mathcal { H } _ { k }$ together with the newly selected images $\mathcal { I } _ { k } ^ { \mathrm { n e w } } = \{ \boldsymbol { I } _ { 7 } , \boldsymbol { I } _ { 9 } \}$

where I[·] is the indicator function and $c _ { k , \mathrm { r e a s o n } }$ is the reasoning decision. When $c _ { k , \mathrm { r e a s o n } }   =   1$ , Jet proceeds with further CoT, while $c _ { k , \mathrm { r e a s o n } }   =   0$ steers it to produce the final answer, corresponding to the CoT and Answer paths in Figure 3.

**Evidence Selector.** Following the instruction of $c _ { k }$ ,reason, no matter whether Jet continues reasoning or proceeds to a final answer, it may still need additional visual evidence. We therefore evaluate $b _ { i }$ for each unselected image $I _ { i } ,   i \in$ $\mathcal { N } _ { k }$ . Again, we use Eq. (2) and compare its evidence score $p _ { k , i }$ with the threshold τ :

$$
\begin{aligned}p_{k,i} &= P_k(\mathrm{true} \mid \boldsymbol{s}_k^{\mathrm{Pilot}}, \boldsymbol{b}_i), \\c_{k,i} &= \mathbb{I}[p_{k,i} \geq \tau],\end{aligned}\tag{4}
$$

where $c _ { k , i } \; = \; 1$ selects image $I _ { i }$ as newly added, while $c _ { k , i } \; = \; 0$ leaves it still unselected. We collect these decisions for all image candidates as $\mathcal { C } _ { k }   =   \{ c _ { k , i } \} _ { i \in \mathcal { N } _ { k } }$ . As shown at the bottom of Figure 3, newly selected images join those already available in $\mathcal { H } _ { k }$ before Jet reasons or answers. And their IDs are removed from the unselected set, yielding $\mathcal { N } _ { k + 1 }$ for the next loop:

$$
\mathcal { N } _ { k + 1 } = \{ i \in \mathcal { N } _ { k } \mid c _ { k , i } = 0 \} .\tag{5}
$$

In Eqs. (3) and (4), both $c _ { k , \mathrm { r e a s o n } }$ and $\mathcal { C } _ { k }   =   \{ c _ { k , i } \} _ { i \in \mathcal { N } _ { k } }$ are computed from the same state $s _ { k } ^ { \mathrm { P i l o t } }$ using different statements b. Together, they specify the next action for Jet, determining whether it should reason and which additional images it should receive.

4

<!-- page 5 of 17 -->

## 3.3. Jet mode for reasoning and answering

Guided by $c _ { k , \mathrm { r e a s o n } }$ and $\mathcal { C } _ { k }$ from Pilot, Jet forms its input state $\pmb { s } _ { k } ^ { \mathrm { J e t } } = \dot { ( \pmb { q } , \mathcal { H } _ { k } , \mathcal { I } _ { k } ^ { \mathrm { n e w } } ) }$ , where $\mathcal { I } _ { k } ^ { \mathrm { n e w } } = \{ \pmb { I } _ { i } | c _ { k , i } = 1 \}$ is the set of newly selected images. Conditioned on $s _ { k } ^ { \mathrm { { J e t } } }$ , the same frozen VLM used as a decision model in Pilot now performs autoregressive next-token prediction:

$$
\boldsymbol { o } _ { k } = \left\{ \begin{aligned} & \boldsymbol { f } _ { \phi } ^ { \mathrm { r e a s o n } } \left( \boldsymbol { s } _ { k } ^ { \mathrm { J e t } } \right) , & c _ { k , \mathrm { r e a s o n } } = 1 , \\ & \boldsymbol { f } _ { \phi } ^ { \mathrm { a n s w e r } } \left( \boldsymbol { s } _ { k } ^ { \mathrm { J e t } } \right) , & c _ { k , \mathrm { r e a s o n } } = 0 . \end{aligned} \right.\tag{6}
$$

Here, $\boldsymbol { o } _ { k }$ denotes the output token sequence, and the superscripts on $f _ { \phi }$ denote the different termination settings of the reasoning and answering processes as seen in Figure 2. Concretely, the reasoning path enables CoT and limits the length of $o _ { k }$ to $\Delta$ tokens, while the answering path disables explicit thinking and generates the final response until an EOS token is produced.

Following Eq. (6), if $c _ { k , \mathrm { r e a s o n } } = 1$ and $\sigma _ { k }$ reaches a length of ∆ tokens, Jet will pause and return the newest accumulated CoT context back to Pilot for the next loop $k + 1 ;$

$$
\mathcal { H } _ { k + 1 } = [ \mathcal { H } _ { k } ; \mathcal { I } _ { k } ^ { \mathrm { n e w } } ; \boldsymbol { o } _ { k } ] ,\tag{7}
$$

where $[ \cdot ; \cdot ]$ means item appending, and $\mathcal { H } _ { k + 1 }$ extends the previous history with the newly selected images and reasoning tokens in execution order. Together with the remaining image IDs $\mathcal { N } _ { k + 1 }$ from Eq. (5), this gives the updated state $\pmb { s } _ { k + 1 } ^ { \mathrm { P i l o t } }   =   ( \pmb { q } , \mathcal { I } , \mathcal { H } _ { k + 1 } , \mathcal { N } _ { k + 1 } )$ . Using this state, Pilot of the next loop $k   +   1$ reassesses whether further CoT is needed and which unselected images would help, while taking into account the reasoning conducted by Jet. The resulting decisions then again guide ${ \mathsf { J e t   ^ { \circ } s } }$ next reasoning or answering, continuing the closed loop in Figure 2. And the loop ends when Jet produces the final answer with the EOS flag or reaches the cumulative output budget.

Through the interaction and interleaving from Eqs. (1) to (7), **JeVLM** combines fast decisions and autoregressive reasoning within a single frozen VLM to form a System 1.5 paradigm. The evolving CoT guides both when to reason and which images to use, allowing the model to limit unnecessary reasoning and incorporate relevant evidence as needed. We next describe how to limit the additional computation and memory needed to support these repeated decisions and transitions between modes.

## 3.4. Efficient inference

The loop in Secs. 3.2 and 3.3 uses repeated judgments and pauses to control reasoning, while directly executing these two modes leads to unnecessary computation and memory overhead. Thus, we design several techniques to reuse model parameters and cached context, reducing the cost of **JeVLM**’s inference. First, since both modes use the same frozen VLM, we run Pilot and Jet in a single inference engine with shared weights to save memory. Then,

within Pilot, Eqs. (3) and (4) require processing a common prefix $s _ { k } ^ { \mathrm { P i l o t } }$ across both the reasoning and image selection requests, so we cache their key and value (KV) states to reuse this computation. Each statement $b _ { \mathrm { r e a s o n } }$ or $b _ { i }$ is appended as a suffix. We also group the reasoning and image selection requests into batches, allowing the inference engine to evaluate several decisions together. Moreover, when **JeVLM** chooses to continue reasoning, both Pilot and Jet reuse most of their cached KV from the previous loop, since the new input only adds some tokens and images to the CoT history in Eq. (7) and removes some unselected image IDs in Eq. (5).

## 3.5. Implementation details

For **JeVLM**’s implementation, we use vLLM [18] as the inference engine on a single NVIDIA H100 80GB GPU, with Pilot and Jet sharing one frozen VLM instance. For the Reasoning Gate, we provide two configurations in Eq. (3), noted as **JeVLM**⋆and **JeVLM**. The accuracyoriented **JeVLM**⋆ uses a shared threshold $\theta   =   0 . 3$ across all loops. To further improve inference speed while maintaining accuracy, the fast version **JeVLM** keeps $\theta _ { 1 }   =   0 . 3$ for the initial decision and raises $\theta _ { 2 : K }   =   0 . 9$ for all later decisions to shorten CoT. Both configurations use a fixed threshold $\tau \; = \; 0 . 1$ for the Evidence Selector in Eq. (4). We analyze these settings in Secs. 4.1 and 4.2.3. Additionally, Jet proceeds with an interval of $\Delta   =   1 0 2 4$ tokens and an output budget of 128k tokens. See Sec. B.2 of the supplementary material for the inference setting details.

## 4. Experiments

In this section, we first evaluate the effectiveness and efficiency of **JeVLM** on video and image reasoning benchmarks in Sec. 4.1. Then we analyze how Pilot’s decisions influence the evolving CoT, ablate its two components, and study the hyperparameter settings in Sec. 4.2.

## 4.1. Standard benchmark evaluation

We evaluate **JeVLM** on 10 benchmarks covering both video and image reasoning. The video reasoning requires models to relate observations over time, accounting for event order and changes in object states or viewpoints beyond individual frames, while the image reasoning’s inputs may contain one or more images and require object perception and spatial understanding. As shown in Tables 1 and 2, the 6 video benchmarks are MVBench (MV) [21], Video-MME-v2 (MME-v2) [10], NExT-QA (NExT) [52], EgoSchema (Ego) [35], VSI-Bench-U (VSI-U) [56], and VSTI-Bench (VSTI) [7]. The first 4 cover general video understanding and reasoning, while the latter 2 focus on spatial reasoning across video frames. And the 4 image reasoning benchmarks are SPBench (SP) [20], MindCube (Mind) [48], BLINK [11], and ERQA [45]. The first 2 cover spatial

5

<!-- page 6 of 17 -->

Table 1. Native CoT versus JeVLM across 3 VLM backbones and 10 benchmarks. Bold marks the best result within each backbone.

<table><tr><td rowspan="2">Method</td><td colspan="4">Overall</td><td colspan="4">Video Reasoning</td><td colspan="4">Image Reasoning</td></tr><tr><td>Total Avg.↑</td><td>Lat. (s)↓</td><td>CoT (k tok.)↓</td><td>(GB)↓</td><td>Mem.</td><td>MV [21]</td><td>MME-v2 NExT [10] [52]</td><td>Ego VSI-U VSTI [7] Avg.↑ [35] [56]</td><td>SP [20] [48]</td><td>Mind BLINK</td><td>ERQA</td><td>[45] Avg.↑</td></tr><tr><td>Qwen3.5-9B [38]</td><td>60.43</td><td>70.90</td><td>8.27</td><td></td><td>57.72</td><td>69.75</td><td>34.00</td><td>80.50 73.00 47.60 61.68 61.09</td><td>53.06 58.50</td><td>70.19</td><td></td><td>56.00 59.44</td></tr><tr><td>+JeVLM*</td><td>61.97</td><td>58.63</td><td>6.55</td><td>57.92</td><td></td><td>70.00</td><td>36.25</td><td>80.75 73.2549.5768.23 63.01</td><td>54.70 59.50</td><td>70.40</td><td>57.00</td><td>60.40</td></tr><tr><td>+JeVLM</td><td>61.37</td><td>49.87</td><td>5.60</td><td></td><td>57.79</td><td>70.00</td><td>35.50</td><td>81.50 73.25 47.80 68.61 62.78</td><td>53.94 56.25</td><td>69.39</td><td>57.50</td><td>59.27</td></tr><tr><td>Qwen3.8-27B [39] 69.17 74.27</td><td></td><td></td><td>5.16</td><td></td><td>70.64</td><td>76.50</td><td>44.00</td><td>84.00 78.0057.24 70.59 68.39</td><td>55.95 77.00</td><td>82.42</td><td>66.00</td><td>70.34</td></tr><tr><td>+JeVLM*</td><td></td><td>70.7476.65</td><td>5.12</td><td>73.22</td><td></td><td>80.00</td><td>45.50</td><td>85.25 78.25 60.68 71.48 70.19</td><td>57.48 79.75</td><td>82.81</td><td>66.25</td><td>71.57</td></tr><tr><td>+JeVLM</td><td></td><td>69.14 58.69</td><td>3.89</td><td>73.22</td><td></td><td>79.00</td><td>44.75</td><td>85.25 77.75 59.6870.91 69.56</td><td>54.9676.50</td><td>80.09</td><td>62.50</td><td>68.51</td></tr><tr><td>Gemma4-12B [44] 49.41 371.12</td><td></td><td></td><td>10.21</td><td>64.15</td><td></td><td>52.25</td><td>26.75</td><td>67.75 60.75 25.1851.74 47.40</td><td>43.83 52.25</td><td>62.40</td><td></td><td>51.25 52.43</td></tr><tr><td>+JeVLM*</td><td></td><td>53.11 61.50</td><td>2.71</td><td>65.01</td><td></td><td>60.50</td><td>30.50</td><td>73.00 61.2529.8859.24 52.39</td><td>44.13 54.50</td><td>67.63</td><td>50.50</td><td>54.19</td></tr><tr><td>+JeVLM</td><td></td><td>52.7242.29</td><td>2.00</td><td>65.01</td><td></td><td>61.00</td><td>30.00</td><td>59.12 52.25 73.50 61.5028.39</td><td>43.52 52.75</td><td>67.42</td><td>50.00</td><td>53.42</td></tr></table>

reasoning, the third is about spatial and object perception, while the last focuses on robotics scenes and embodied reasoning. We follow each benchmark’s official scoring rules, except that Video-MME-v2 is reported as question accuracy. And we randomly choose up to 400 questions per benchmark (4000 questions in total) for evaluation to balance the number of questions across benchmarks and reduce the overall evaluation cost. Sec. B.1 describes more details about benchmarking and evaluation.

In the following, we organize the benchmark evaluation into two parts. The first compares native CoT with **JeVLM** under matched settings for each backbone, examining how fast decisions affect reasoning performance and inference costs across different VLMs. The second compares **JeVLM** with recent methods that adapt reasoning or visual evidence during inference, using the same backbone.

## 4.1.1. Original VLMs versus JeVLMs

**Compared variants.** We apply **JeVLM** to Qwen3.5-9B [38], Qwen3.8-27B-FP8 (denoted as Qwen3.8-27B in the following) [39], and Gemma4-12B [44], respectively. And all these VLMs turn on their “thinking” mode and use “xhigh” effort once available. For each backbone, native CoT receives all input images and follows the model’s own stopping rule, while **JeVLM** uses Pilot to decide when Jet should reason and which images it should receive, updating these decisions as the CoT develops. We include both configurations of **JeVLM**⋆and **JeVLM** as per Sec. 3.5. During evaluation of each VLM backbone, the three variants share the same model weights, source images or frames, generation sampling parameters, output budget, etc. The only difference is that **JeVLM**⋆and **JeVLM** additionally use prompts for reasoning decisions and image selection in Pilot, which don’t influence Jet’s context. And for Jet, the standard task prompt is only supplemented with original image sequence IDs before each image to indicate temporal order because sometimes only a subset is observed. Sec. B.2 details the shared settings and

differences among the three variants for each backbone. **Results.** Table 1 reports the comparisons across the 3 backbones. Avg. is the mean benchmark score within each reasoning task group, and each metric under Overall is averaged equally across all 10 benchmarks. Alongside Total Avg., we report latency (Lat., in seconds), thinking and answering tokens (CoT, in k tokens), and GPU memory (Mem., in GB). For each benchmark, latency and token counts are averaged over questions, while Mem. uses the recorded peak of the benchmark. Compared with native CoT, **JeVLM**⋆consistently improves both video and image reasoning, with larger gains in video reasoning. Notably, on the two smaller backbones, Qwen3.5-9B and Gemma4-12B, the performance gains are also accompanied by substantially shorter outputs and lower latency. These observations suggest that **JeVLM**⋆’s joint control of visual evidence and CoT helps the model focus on relevant information while limiting unnecessary reasoning, potentially alleviating overthinking and repetitive generation in these smaller models [19]. For Qwen3.8-27B, the score improvement comes with a slight latency increase and nearly unchanged output length. Memory usage remains close to native CoT across all backbones. Moreover, with a higher threshold for continuing CoT as in Sec. 3.5, **JeVLM** further shortens the outputs and reduces latency on every backbone. It retains higher overall scores than native CoT on the two smaller models and comparable performance on Qwen3.8-27B. While **JeVLM**⋆achieves the highest Total Avg., **JeVLM** offers faster inference with a modest reduction in score, allowing the same frozen VLM to favor either performance or efficiency through a simple threshold adjustment. More analysis is shown in Sec. 4.2.3. Sec. C reports per-benchmark scores and latency.

## 4.1.2. Comparison with advanced methods

**Compared methods.** We further compare **JeVLM**⋆ and **JeVLM** with recent adaptive inference methods for VLMs, using Qwen3.8-27B [39] as the common reasoning

6

<!-- page 7 of 17 -->

Table 2. Comparison with advanced inference methods using Qwen3.8-27B [39] as the backbone. The best, second-best, and third-best results are highlighted from darker to lighter purple.

<table><tbody><tr><td rowspan="2">Method</td><td colspan="3">Overall</td><td colspan="2">Video Reasoning</td><td>Image Reasoning</td></tr><tr><td>Total Lat. Avg.↑ (s)↓ (</td><td>CoT k tok.)</td><td>Mem. ↓ (GB)↓</td><td>MV MME-v2[21] [10]</td><td>NExT <sup>Ego</sup> VSI-U VSTI [52] [35] [56] [7] Avg.↑</td><td>SP Mind BLINK <sup>ERQA</sup> [20] [48] [11] [45] Avg.↑</td></tr><tr><td>ReViSe [53]</td><td>- -</td><td>-</td><td>-</td><td>36.25 18.25</td><td>28.75 31.50 - - -</td><td>- - - - -</td></tr><tr><td>VideoSeek [27]</td><td>- -</td><td>-</td><td>-</td><td>62.00 31.50</td><td>68.75 59.50 43.10 60.76 54.27</td><td>- - - - -</td></tr><tr><td>DEER [55]</td><td>69.07 64.46</td><td>4.49</td><td>69.82</td><td>76.75 42.50</td><td>86.00 78.50 54.33 72.48 68.43</td><td>59.56 74.50 80.62 65.50 70.05</td></tr><tr><td>VTS-V† [3]</td><td>61.93 60.92</td><td>3.09</td><td>125.23</td><td>70.50 39.75</td><td>76.50 73.75 52.96 63.73 62.87</td><td>49.96 65.50 68.92 57.75 60.53</td></tr><tr><td>SOMA‡ [36]</td><td>68.41 65.72</td><td>4.43</td><td>-</td><td>77.00 44.50</td><td>85.00 80.00 55.25 71.04 68.80</td><td>57.75 73.00 77.09 63.50 67.84</td></tr><tr><td>TrimR† [28]</td><td>69.03 60.74</td><td>4.21</td><td>85.28</td><td>77.75 41.25</td><td>85.50 77.75 54.35 71.85 68.08</td><td>60.05 76.25 80.54 65.00 70.46</td></tr><tr><td>JeVLM⋆</td><td>70.74 76.65</td><td>5.12</td><td>73.22</td><td>80.00 45.50</td><td>85.25 78.25 60.68 71.48 70.19</td><td>57.48 79.75 82.81 66.25 71.57</td></tr><tr><td>JeVLM</td><td>69.14 58.69</td><td>3.89</td><td>73.22</td><td>79.00 44.75</td><td>85.25 77.75 59.68 70.91 69.56</td><td>54.96 76.50 80.09 62.50 68.51</td></tr></tbody></table>

backbone. ReViSe [53] and VideoSeek [27] adapt the visual evidence used during inference, while DEER [55] controls reasoning through confidence-based stopping. We also include VTS-V [3], SOMA [36], and TrimR [28], which use auxiliary decision or verification models to guide ongoing reasoning. We follow the official configurations of the compared methods and use ReViSe’s plug-and-play setting for easy implementation. Both **JeVLM**⋆and **JeVLM** apply the same settings used in Sec. 4.1.1.

**Results.** Table 2 follows the metrics in Table 1. **JeVLM**⋆ achieves the highest Total Avg. and is the only method to improve on native Qwen3.8-27B as reported in Table 1. Here, ReViSe supports only multiple-choice questions, while VideoSeek requires video inputs, so these results are omitted correspondingly. Still, with a higher threshold for continuing CoT, **JeVLM** ranks second in Total Avg. and achieves the lowest average latency among methods evaluated on all 10 benchmarks. Note that VTS-V and TrimR use an additional H100 GPU for their auxiliary models (marked with †), while SOMA needs to call the Jev API [1] (marked with ‡) so we don’t report its Mem. Both **JeVLM**⋆and **JeVLM** perform decision making and reasoning within a single frozen VLM on one H100, obtaining these results without auxiliary models or API calling. Sec. C gives per-benchmark results for the compared methods across all three VLM backbones.

## 4.2. Analysis of JeVLM

After showing the promising benchmark evaluation results, we further analyze **JeVLM** to understand how its fast decisions contribute to reasoning performance and inference efficiency. We first examine how Pilot controls reasoning and visual evidence selection. Then we assess the contributions of its two components (Reasoning Gate and Evidence Selector) and study how their thresholds affect performance and latency.

Table 3. JeVLM’s early exit and image use under Pilot control.

<table><tr><td>Metric (%)</td><td colspan="3">Qwen3.5-9B [38] Qwen3.8-27B [39] Gemma4-12B [44]</td></tr><tr><td>Early exit</td><td>16.25</td><td>44.65</td><td>40.20</td></tr><tr><td>Image use</td><td>98.12</td><td>90.68</td><td>80.44</td></tr></table>

## 4.2.1. Behavior of Pilot mode

In this section, we examine how Pilot controls reasoning by deciding when Jet should skip or stop CoT and answer, and how it selects and progressively supplies visual evidence to support reasoning.

**Analysis of when to think.** In the first row of Table 3, we summarize early exit statistics from the recorded execution paths of **JeVLM** in Table 1. The early exit here measures the fraction of questions for which the Reasoning Gate steers Jet to answer without further CoT. **JeVLM** shows higher early exit rates on Qwen3.8-27B [39] and Gemma4-12B [44] than Qwen3.5-9B [38].

**Analysis of what to see.** In the second row of Table 3, the image use measures the number of images available to Jet in each loop as a percentage of all input images for that question. We average this percentage first over loops within a question and then over all questions with multiple input images in the evaluation set used in Sec. 4.1. The results show that Pilot reduces average image use across all 3 backbones, most noticeably on Gemma4-12B [44]. Figure 4 further illustrates how Pilot supplies evidence during reasoning on a MindCube question [48]. Here, the intermediate CoT guides Pilot to add the missing view when required. Compared with native CoT, which incorrectly selects the bedside table, **JeVLM** answers correctly with 91.0% fewer output tokens and a 14.0× speedup. We provide more cases in Sec. D.

7

<!-- page 8 of 17 -->

![Image block](doc:933ba7e/tier:basic/page:8/block:1)

Figure 4. Example of JeVLM’s progressive visual evidence selection and CoT termination control on a question in MindCube [48] based on Gemma4-12B [44]. In the 1st loop, Pilot starts Jet’s CoT with images 1 and 2, from which Jet infers the camera’s orientation and the need for the opposite view. Then in the 2nd loop, Pilot adds image 3, enabling Jet to identify the objects behind the camera. Finally in the 3rd loop, Pilot chooses direct answering and Jet gives the right option using the entire CoT trace. CoT excerpts are abbreviated.

Table 4. Ablations on JeVLM. Gray marks the reference JeVLM⋆, and bold marks the best results.

<table><tr><td rowspan="2">Variant</td><td>Video Reasoning</td><td>Image Reasoning</td><td rowspan="2">Total Lat.↓ Avg.↑ (s)</td></tr><tr><td>Lat.↓ CoT↓ Avg.↑ (s) (k tok.)Avg.↑ (s)</td><td>Lat.↓ CoT↓ (k tok.)</td></tr><tr><td rowspan="2">JeVLM* JeVLM</td><td>70.1971.284.668</td><td>71.5784.69 5.790</td><td rowspan="2">70.7476.65 69.14 58.69</td></tr><tr><td>69.56 56.993.694</td><td>68.51 61.254.178</td></tr><tr><td>w/o Ev. Sel. Vanilla 67.9867.544.34971.17 83.975.67069.2674.11</td><td>w/o Re. Gate 69.78 72.344.65771.50 85.125.77870.47 77.45</td><td>69.18 57.903.70868.4162.244.19068.87 59.64</td><td></td></tr></table>

## 4.2.2. Ablation study

We next assess the contributions of the Reasoning Gate (Re. Gate) and Evidence Selector (Ev. Sel.) by removing either or both from **JeVLM** based on Qwen3.8-27B [39], as shown in Table 4. All variants use the same questions, source images or frames, output budget, and decoding settings as in Sec. 4.1.1, with all thresholds fixed. Without Re. Gate, Jet always begins CoT and follows its native stopping rule, while without Ev. Sel., it receives all images from the original input. Removing both gives Vanilla. We average scores and inference costs in the same way as for Table 1. Compared with full **JeVLM**, removing Re. Gate improves the Avg. score, but increases inference latency in both groups, indicating that the gate primarily contributes to inference efficiency. Removing Ev. Sel. instead lowers the score with almost no change in inference cost. With both components, **JeVLM** achieves the lowest latency while maintaining a score close to Vanilla and competitive with Qwen3.8-27B backbone as reported in Table 1. We also add the accuracy version **JeVLM**⋆ here as a reference.

## 4.2.3. Hyperparameter settings

This section studies how the thresholds θ and τ in Eqs. (3) and (4) affect reasoning performance and latency. Ta-

Table 5. Hyperparameter settings on θ and τ . In the first two blocks, θ is shared across loops. The last block varies θ<sub>2</sub>:K with $\theta _ { 1 } = 0 . 3$ and τ = 0.1 fixed. Bold marks the best score and latency in each block.

<table><tr><td>0.1 θ (τ = 0.1) Avg./Lat.(s) 70.69/76.68 70.74/76.65 70.56/76.13 68.21/68.02 58.70/29.06</td><td>0.3</td><td>0.5 0.7</td><td>0.9</td></tr><tr><td>0.1 τ (θ = 0.3) Avg./Lat.(s) 70.74/76.65 69.54/76.73 68.32/79.60 65.04/75.28 65.70/72.15</td><td>0.5 0.3</td><td>0.7</td><td>0.9 0.9</td></tr><tr><td colspan="4">θ2:K 0.3 0.5 0.7 0.8 Avg./Lat.(s) 70.74/76.65 70.67/76.52 70.76/74.95 70.28/69.99 69.14/58.69</td></tr></table>

ble 5 reports Total Avg. and latency of JeVLM based on Qwen3.8-27B [39] on the same 10 benchmarks as in Table 1. In the first two blocks, we keep θ and τ constant across loops and vary one at a time. θ is tested with the default τ = 0.1 fixed, and τ with θ = 0.3 vice versa. Based on the results, we choose $( \theta , \tau ) = ( 0 . 3 , 0 . 1 )$ for the accuracyoriented JeVLM⋆.

Since later decisions can use the accumulated CoT to judge whether more reasoning is needed, we test whether raising only the continuation threshold can further reduce latency. We keep $\theta _ { 1 } = 0 . 3$ for the 1st loop, and vary θ<sub>2</sub>:K for all the following loops as seen in the last block of Table 5, with $\tau \; = \; 0 . 1$ and all other inference settings unchanged. $\theta _ { 2 : K } = 0 . 7$ gives the highest score with a slightly lower latency, while 0.8 and 0.9 further shorten inference with modest score reductions. Using $\theta _ { 2 : K }   =   0 . 9$ for continuation gives the lowest latency while maintaining performance competitive with other methods, so we adopt this setting for **JeVLM** in Tables 1 and 2.

## 5. Conclusion

We presented **JeVLM**, which derives decisions directly from a VLM’s output logits to steer its autoregressive reasoning and visual evidence selection. The interaction be-

8

<!-- page 9 of 17 -->

tween Pilot and Jet lets the model use intermediate CoT to reassess whether to continue reasoning and which observations to add. This allows evidence to enter when it becomes useful and helps curtail redundant CoT. Both Pilot and Jet share the same frozen VLM parameters, providing an easy realization of System 1.5 without a separate decision model or a new training stage. Evaluation on 3 VLM backbones and 10 image and video reasoning benchmarks shows that this design offers a favorable balance between answer quality and inference cost compared with native CoT and recent adaptive inference methods for VLMs.

## References

[1] Diogo Almeida. Introducing System One Models & Jev. TypeSafe AI Blog, 2026. 1, 2, 7

[2] Sule Bai, Mingxing Li, Yong Liu, Jing Tang, Haoji Zhang, Lei Sun, Xiangxiang Chu, and Yansong Tang. Univg-r1: Reasoning guided universal visual grounding with reinforcement learning. arXiv preprint arXiv:2505.14231, 2025. 1

[3] Tianyi Bai, Zengjie Hu, Fupeng Sun, Qiu Jiantao, Yizhen Jiang, Guangxin He, Bohan Zeng, Conghui He, Binhang Yuan, and Wentao Zhang. Multi-step visual reasoning with visual tokens scaling and verification. Advances in Neural Information Processing Systems, 38:74554–74592, 2026. 2, 3, 7

[4] Jing Bi, Filippos Bellos, Junjia Guo, Yayuan Li, Chao Huang, Yunlong Tang, Luchuan Song, Susan Liang, Zhongfei Zhang, Jason J Corso, et al. When to think and when to look: Uncertainty-guided lookback. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 5104–5113, 2026. 3

[5] Qixiang Chen, Cheng Zhang, Fucai Ke, Chi-Wing Fu, Jianfei Cai, and Jingwen Ye. Seek-and-view reasoning for multi-view spatial understanding. arXiv preprint arXiv:2610.11810, 2026. 1

[6] Tobias Deußer, Lorenz Sparrenberg, and Rafet Sifa. Evaluating and benchmarking the system one model jev. arXiv preprint arXiv:2609.37647, 2026. 1

[7] Zhiwen Fan, Jian Zhang, Renjie Li, Junge Zhang, Runjin Chen, Hezhen Hu, Kevin Wang, Peihao Wang, Huaizhi Qu, Shijie Zhou, et al. Vlm-3r: Vision-language models augmented with instruction-aligned 3d reconstruction. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 31054–31065, 2026. 5, 6, 7

[8] Gongfan Fang, Xinyin Ma, and Xinchao Wang. Thinkless: Llm learns when to think. Advances in neural information processing systems, 38:151268–151295, 2026. 2

[9] Kaituo Feng, Kaixiong Gong, Bohao Li, Zonghao Guo, Yibing Wang, Tianshuo Peng, Junfei Wu, Xiaoying Zhang, Benyou Wang, and Xiangyu Yue. Video-r1: Reinforcing video reasoning in mllms. Advances in Neural Information Processing Systems, 38:99114–99137, 2026. 1

[10] Chaoyou Fu, Haozhi Yuan, Yuhao Dong, Yi-Fan Zhang, Yunhang Shen, Xiaoxing Hu, Xueying Li, Jinsen Su, Chengwu Long, Xiaoyao Xie, et al. Video-mme-v2: Towards the next stage in benchmarks for comprehensive video

understanding. arXiv preprint arXiv:2604.05015, 2026. 5, 6, 7

[11] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. Blink: Multimodal large language models can see but not perceive. In Proceedings of the European Conference on Computer Vision, pages 148–166, 2024. 5, 6, 7

[12] Yichao Fu, Junda Chen, Siqi Zhu, Zheyu Fu, Zhongdongming Dai, Yonghao Zhuang, Yian Ma, Aurick Qiao, Tajana Rosing, Ion Stoica, and Hao Zhang. Efficiently scaling llm reasoning with certaindex. Advances in Neural Information Processing Systems, 38:141987–142025, 2025. 2

[13] Shuyu Gan, Young-Jun Lee, and Dongyeop Kang. Sansi: A looped typed decision model for system 1.5 thinking. arXiv preprint arXiv:2610.07730, 2026. 2

[14] Lianyu Hu, Xiaoyu Ma, Zeqin Liao, and Yang Liu. Tvi-cot: Text-visual interleaved chain-of-thought reasoning for multimodal understanding. In Proceedings of the International Conference on Machine Learning, 2026. 2, 3

[15] Wenxuan Huang, Bohan Jia, Shaosheng Cao, Zheyu Ye, Zhe Xu, Yao Hu, Shaohui Lin, et al. Vision-r1: Incentivizing reasoning capability in multimodal large language models. In Proceedings of the International Conference on Learning Representations, pages 63794–63812, 2026. 1

[16] Ahmadreza Jeddi, Minh Ngoc Le, Amirhossein Kazerouni, Hakki Can Karaimer, Hue Nguyen, Iqbal Mohomed, Michael Brudno, Alex Levinshtein, Konstantinos G Derpanis, Babak Taati, et al. Avis: Adaptive test-time scaling for vision-language models. arXiv preprint arXiv:2606.11576, 2026. 3

[17] Daniel Kahneman. A perspective on judgment and choice: mapping bounded rationality. American Psychologist, 58(9): 697, 2003. 2

[18] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In Proceedings of the Symposium on Operating Systems Principless, pages 611–626, 2023. 5

[19] Aristotelis Lazaridis, Aman Sharma, Dylan Bates, Brian King, Vincent Lu, and Jack FitzGerald. When can one neuron fix repetition loops in llms? arXiv preprint arXiv:2606.13705, 2026. 6

[20] Hongxing Li, Dingming Li, Zixuan Wang, Yuchen Yan, Hang Wu, Wenqi Zhang, Yongliang Shen, Weiming Lu, Jun Xiao, and Yueting Zhuang. Spatialladder: Progressive training for spatial reasoning in vision-language models. In Proceedings of the International Conference on Learning Representations, pages 76566–76592, 2026. 5, 6, 7

[21] Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, et al. Mvbench: A comprehensive multi-modal video understanding benchmark. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 22195–22206, 2024. 5, 6, 7

[22] Lichen Li, Ziping Dong, Sicheng Feng, Qi Li, and Xinchao Wang. So-arena: Benchmarking the capability spec-

9

<!-- page 10 of 17 -->

trum and reliability of system one models. arXiv preprint arXiv:2611.15777, 2026. 1

[23] Qi Li and Xinchao Wang. Jeva: System one models from first principles. arXiv preprint arXiv:2610.18773, 2026. 2

[24] Xiping Li and Jianghong Ma. Aim-cot: Active informationdriven multimodal chain-of-thought for vision-language reasoning. In Proceedings of the Annual Meeting of the Association for Computational Linguistics, pages 26656–26681, 2026. 3

[25] Xing Li, Qingcheng Chang, Jinzhong Ning, Changfeng Xu, Shenlong Zhang, Yijia Zhang, Ling Luo, and Hongfei Lin. Specialized decision models vs. general-purpose llms: Benchmarking jev across knowledge, reasoning, and multi-lingual tasks. arXiv preprint arXiv:2610.11978, 2026. 1

[26] Yinheng Li and Justin Wagle. Llm2jev: Llms are already jev-style decision models–when and how to fine-tune them. arXiv preprint arXiv:2610.02076, 2026. 2

[27] Jingyang Lin, Jialian Wu, Jiang Liu, Ximeng Sun, Ze Wang, Xiaodong Yu, Jiebo Luo, Zicheng Liu, and Emad Barsoum. Videoseek: Long-horizon video agent with tool-guided seeking. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 5465–5475, 2026. 3, 7

[28] Weizhe Lin, Xing Li, Zhiyuan Yang, Xiaojin Fu, Huiling Zhen, Yaoyuan Wang, Xianzhi Yu, Wulong Liu, Xiaosong Li, and Mingxuan Yuan. Trimr: Verifier-based training-free thinking trimming for efficient test-time scaling. In Proceedings of the International Conference on Learning Representations, pages 18235–18258, 2026. 2, 7

[29] Chengzhi Liu, Yuzhe Yang, Yue Fan, Qingyue Wei, Sheng Liu, and Xin Eric Wang. Reasoning within the mind: Dynamic multimodal interleaving in latent space. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 9225–9236, 2026. 3

[30] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. Advances in Neural Information Processing Systems, 36:34892–34916, 2023. 1, 3

[31] Shuming Liu, Mingchen Zhuge, Changsheng Zhao, Jun Chen, Lemeng Wu, Zechun Liu, Chenchen Zhu, Zhipeng Cai, Chong Zhou, Haozhe Liu, et al. Videoauto-r1: Video auto reasoning via thinking once, answering twice. arXiv preprint arXiv:2601.05175, 2026. 2

[32] Xu Liu, Yongheng Zhang, Qiguang Chen, Yao Li, Sheng Wang, and Libo Qin. Let’s think with images efficiently! an interleaved-modal chain-of-thought reasoning framework with dynamic and precise visual thoughts. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 32213–32221, 2026. 3

[33] Yuhe Liu, Qi Li, Shihua Zhang, and Xinchao Wang. Jeveration: System one models now generate. arXiv preprint arXiv:2611.24738, 2026. 2

[34] Yunze Man, De-An Huang, Guilin Liu, Shiwei Sheng, Shilong Liu, Liang-Yan Gui, Jan Kautz, Yu-Xiong Wang, and Zhiding Yu. Argus: Vision-centric reasoning with grounded chain-of-thought. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14268–14280, 2025. 1

[35] Karttikeya Mangalam, Raiymbek Akshulakov, and Jitendra Malik. Egoschema: A diagnostic benchmark for very longform video language understanding. Advances in Neural Information Processing Systems, 36:46212–46244, 2023. 5, 6, 7

[36] Ruizhi Qian, Lei Shi, Tianyu Hu, Bo Yan, Song Wang, and Yu Tian. Soma: Continuous monitoring and intervention for system two reasoning with system one models. arXiv preprint arXiv:2610.26793, 2026. 2, 7

[37] Luozheng Qin, Yuhan Zhu, Changhai Zhou, Qian Qiao, Jun Gao, Yuhua Zhou, Harry Zhang, Xiangyu Zeng, Yuxuan Liu, Kaijie Chen, et al. Mjev-spatial: System one spatial intelligence via native attention matching. arXiv preprint arXiv:2610.22276, 2026. 2

[38] Qwen Team. Qwen3.5: Towards native multimodal agents, 2026. 6, 7

[39] Qwen Team. Qwen3.8-Max: A new bar for coding and cowork, 2026. 1, 6, 7, 8

[40] Hao Shao, Shengju Qian, Han Xiao, Guanglu Song, Zhuofan Zong, Letian Wang, Yu Liu, and Hongsheng Li. Visual cot: Advancing multi-modal language models with a comprehensive dataset and benchmark for chain-of-thought reasoning. Advances in Neural Information Processing Systems, 37:8612–8642, 2024. 1, 3

[41] Quanxin Shou, Fangqi Zhu, Shawn Chen, Puxin Yan, Zhengyang Yan, Yikun Miao, Xiaoyi Pang, Zicong Hong, Ruikai Shi, Hao Huang, et al. Halo: A unified visionlanguage-action model for embodied multimodal chain-of-thought reasoning. In Proceedings of the International Conference on Machine Learning, pages 112742–112759, 2026. 1

[42] Keith E Stanovich and Richard F West. Individual differences in reasoning: implications for the rationality debate? Behavioral and Brain Sciences, 23:645–665, 2000. 2

[43] Renliang Sun, Wei Cheng, Dawei Li, Haifeng Chen, and Wei Wang. Stop when enough: Adaptive early-stopping for chain-of-thought reasoning. In Proceedings of the Annual Meeting of the Association for Computational Linguistics, pages 27250–27268, 2026. 2

[44] Gemma Team, Sherif El Abd, Vaibhav Aggarwal, Robin Algayres, Alek Andreev, Olivier Bachem, Ian Ballantyne, Cormac Brick, Victor Carbune, Michelle Casbon, et al. Gemma ˘ 4 technical report. arXiv preprint arXiv:2607.02770, 2026. 6, 7, 8

[45] Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. arXiv preprint arXiv:2503.20020, 2025. 5, 6, 7

[46] Songjun Tu, Jiahao Lin, Qichao Zhang, Xiangyu Tian, Linjing Li, Xiangyuan Lan, and Dongbin Zhao. Learning when to think: Shaping adaptive reasoning in r1-style models via multi-stage rl. Advances in Neural Information Processing Systems, 38:15181–15207, 2026. 2

[47] Jiaqi Wang, Kevin Qinghong Lin, James Cheng, and Mike Zheng Shou. Think or not? selective reasoning via reinforcement learning for vision-language models.

10

<!-- page 11 of 17 -->

Advances in Neural Information Processing Systems, 38: 111196–111234, 2026. 2

[48] Qineng Wang, Baiqiao Yin, Pingyue Zhang, Jianshu Zhang, Kangrui Wang, Zihan Wang, Jieyu Zhang, Keshigeyan Chandrasegaran, Han Liu, Ranjay Krishna, Saining Xie, Jiajun Wu, Fei-Fei Li, and Manling Li. Mindcube: Spatial mental modeling from limited views. In Proceedings of the International Conference on Learning Representations, pages 1–64, 2026. 5, 6, 7, 8

[49] Qi Wang, Yanrui Yu, Ye Yuan, Rui Mao, and Tianfei Zhou. Videorft: Incentivizing video reasoning capability in mllms via reinforced fine-tuning. Advances in Neural Information Processing Systems, 38:4350–4376, 2026. 1

[50] Xiaoqiang Wang, Suyuchen Wang, Yun Zhu, and Bang Liu. System-1.5 reasoning: Traversal in language and latent spaces with dynamic shortcuts. Advances in Neural Information Processing Systems, 38:65328–65351, 2026. 2

[51] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. Advances in Neural Information Processing Systems, 35:24824–24837, 2022. 1, 3

[52] Junbin Xiao, Xindi Shang, Angela Yao, and Tat-Seng Chua. Next-qa: Next phase of question-answering to explaining temporal actions. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 9772–9781, 2021. 5, 6, 7

[53] Chenwei Xu, Zhen Ye, Shang Wu, Weijian Li, Zihan Wang, Zhuofan Xia, Lie Lu, Pranav Maneriker, Fan Du, Manling Li, and Han Liu. Towards sparse video understanding and reasoning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 11357–11368, 2026. 3, 7

[54] Guowei Xu, Peng Jin, Ziang Wu, Hao Li, Yibing Song, Lichao Sun, and Li Yuan. Llava-cot: Let vision language models reason step-by-step. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 2087–2098, 2025. 1, 3

[55] Chenxu Yang, Qingyi Si, Yongjie Duan, Zheliang Zhu, Chenyu Zhu, Qiaowei Li, Minghui Chen, Zheng Lin, and Weipinng Wang. Dynamic early exit in reasoning models. In Proceedings of the International Conference on Learning Representations, pages 88170–88210, 2026. 2, 3, 7

[56] Jihan Yang, Shusheng Yang, Anjali W Gupta, Rilyn Han, Li Fei-Fei, and Saining Xie. Thinking in space: How multimodal large language models see, remember, and recall spaces. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 10632–10643, 2025. 5, 6, 7

[57] Ruihan Yang, Fanghua Ye, Xiang We, Ruoqing Zhao, Kang Luo, Xinbo Xu, Bo Zhao, Ruotian Ma, Shanyi Wang, Zhaopeng Tu, et al. Think fast and slow: Step-level cognitive depth adaptation for llm agents. arXiv preprint arXiv:2602.12662, 2026. 2

[58] Guanxu Yu and Yuhang Yao. Visual jev: Accurate and efficient decisions from shared visual context. arXiv preprint arXiv:2609.25845, 2026. 1, 2

[59] Tan Yue, Qiong Wu, and Dongyan Zhao. Mars: Multimodal adaptive reasoning model for avoiding overthinking. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 34539–34547, 2026. 2

[60] Duzhen Zhang, Zhong-Zhi Li, Ming-Liang Zhang, Jiaxin Zhang, Zengyan Liu, Yuxuan Yao, Haotian Xu, Junhao Zheng, Xiuyi Chen, Yingying Zhang, et al. From system 1 to system 2: A survey of reasoning large language models. IEEE Transactions on Pattern Analysis and Machine Intelligence, 48(3):3335–3354, 2026. 1, 2

[61] Jiajie Zhang, Nianyi Lin, Lei Hou, Ling Feng, and Juanzi Li. Adaptthink: Reasoning models can learn when to think. In Proceedings of the Conference on Empirical Methods in Natural Language Processing, pages 3716–3730, 2025. 2

[62] Jiamu Zhang, Tianze Yang, Yucheng Shi, Evan Chen, Zixiang Nie, Kelly Wan, Liangjie Hong, Ninghao Liu, and Liang Wu. Anyjev technical report. arXiv preprint arXiv:2610.00831, 2026. 2

[63] Shihua Zhang, Qiuhong Shen, Shizun Wang, Tianbo Pan, and Xinchao Wang. Make geometry matter for spatial reasoning. In Proceedings of the European Conference on Computer Vision, pages 231–249, 2026. 1

[64] Yongchang Zhang, Oliver Ma, Tianyi Liu, Guangquan Zhou, and Yang Chen. See it, say it, sorted: An iterative trainingfree framework for visually-grounded multimodal reasoning in lvlms. arXiv preprint arXiv:2602.21497, 2026. 3

[65] Zhuosheng Zhang, Aston Zhang, Mu Li, Hai Zhao, George Karypis, and Alex Smola. Multimodal chain-of-thought reasoning in language models. Transactions on Machine Learning Research, pages 1–25, 2024. 1, 3

[66] Yuhan Zhu, Xiangyu Zeng, Qingyi Si, Chenxu Yang, Yifei Li, Luozheng Qin, Junhao Zhou, Dingyu Yao, Jun Zhang, Chuanyu Qin, et al. Videojev: System one model for video understanding and interaction. arXiv preprint arXiv:2610.18615, 2026. 2

[67] Xialie Zhuang, Zunhai Su, Jia Pan, Ngai Wong, Guanhua Chen, and Chuan-Wei Kuo. Startlux-decision: Autothink decision models with reinforcement learning for calibrated deliberative decisions. arXiv preprint arXiv:2610.17309, 2026. 2

11

<!-- page 12 of 17 -->

# JeVLM: System 1.5 Made Easy for VLMs

Supplementary Material

Section A describes **JeVLM**’s inference loop and prompts, and Section B outlines the evaluation protocol. Section C compares per-benchmark scores and latency across all VLM backbones and advanced methods, and Section D shows how Jet uses newly selected images within several additional cases.

## A. JeVLM inference

## A.1. The Pilot-Jet inference loop

As shown in Figure 2, **JeVLM** uses a single frozen VLM for fast decisions in Pilot mode and for reasoning or answering in Jet mode. Algorithm S1 summarizes the inference loop:

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm S1 JeVLM inference
Input Question q, M images I
Thresholds Reasoning Gate $( \theta _ { 1 } , \theta _ { 2 : K } )$ , Evidence Selector τ
Interval ∆ CoT tokens Budget B total output tokens for Jet
k ← 1, $r \leftarrow B , \quad \mathcal { H } _ { 1 } \leftarrow \emptyset , \quad \mathcal { N } _ { 1 } \leftarrow \{ 1 , \ldots , M \}$
while $r &gt; 0$ do
Pilot $\pmb { s } _ { k } ^ { \mathrm { P i l o t } } \leftarrow ( \pmb { q } , \mathcal { I } , \mathcal { H } _ { k } , \mathcal { N } _ { k } )$
Compute ck,reason with $\theta _ { 1 } \operatorname { i f } k = 1 ,$ else $\theta _ { 2 : K }$ Eq. (3)
$\operatorname { A t } k = 1$ , apply the initial rules for $\{ c _ { 1 , i } \} _ { i \in \mathcal { N } _ { 1 } }$ Sec. A.2
For k &gt; 1, compute $\{ c _ { k , i } \} _ { i \in \mathcal { N } _ { k } }$ with τ Eq. (4)
$\mathcal { I } _ { k } ^ { \mathrm { n e w } } \leftarrow \{ \pmb { I } _ { i } \mid i \in \mathcal { N } _ { k } ,   c _ { k , i } = \tilde { 1 } \}$
Send $\mathcal { I } _ { k } ^ { \mathrm { n e w } }$ to Jet in input order
$\mathcal { N } _ { k + 1 } \leftarrow \{ i \in \mathcal { N } _ { k } \mid c _ { k , i } = 0 \}$ Eq. (5)
Jet $\begin{array} { r } { \pmb { s } _ { k } ^ { \mathrm { I e t } } \leftarrow ( \pmb { q } , \mathcal { H } _ { k } , \mathcal { I } _ { k } ^ { \mathrm { n e w } } ) , \quad \pmb { o } _ { k } \leftarrow [ ] } \end{array}$
Enable thinking exactly when $c _ { k , \mathrm { r e a s o n } } = 1$ Eq. (6)
repeat
Append the next token to $\boldsymbol { \sigma } _ { k } ,$ set $r \gets r - 1$
until EOS, $r = 0 ,$ or $( | \boldsymbol { o } _ { k } | = \Delta$ and Jet is still reasoning)
if EOS was emitted or $r = 0$ then break
$\mathcal { H } _ { k + 1 } \leftarrow [ \mathcal { H } _ { k } ; \mathcal { I } _ { k } ^ { \mathsf { n e w } } ; \mathbf { o } _ { k } ]$ $k \gets k + 1$ Eq. (7)
end while
return the answer tokens emitted by Jet
</div>

In loop k, Jet receives the images selected by Pilot and either reasons $( c _ { k , \mathrm { r e a s o n } } = 1 )$ or answers directly $( c _ { k , \mathrm { r e a s o n } } =$ 0). If Jet is still reasoning after ∆ new CoT tokens, it returns the updated history $\mathcal { H } _ { k + 1 }$ to Pilot for the next loop. Inference ends when Jet emits the end-of-sequence (EOS) token or the remaining budget r reaches 0.

## A.2. Initial image selection

With one image $( M \quad = \quad 1 )$ , Jet receives $I _ { 1 }$ directly and Pilot uses only the Reasoning Gate. For $M   >   1$ the first loop includes images with $p _ { 1 , i } \geq \tau \; ( i . e . \; c _ { 1 , i } = 1 )$

Furthermore, some questions may specify reference images or video frames, for example to compare images or define a viewpoint, then we set these references also as $c _ { 1 , i } = 1$ Notably, when the reference is frame a in a video, we select the sampled frame closest to that relative position. The sampling strategy is introduced in Sec. B.1. If the question names no reference and all image scores are below τ , we send all M images. In later loops, Pilot applies only the threshold in Eq. (4) to unselected images.

## A.3. Pilot decision prompts

The Reasoning Gate and Evidence Selector in Pilot use the same frozen VLM (Figure 3). The gate asks whether Jet needs further CoT $( b _ { \mathrm { r e a s o n } } )$ . For each candidate image $I _ { i } ,$ the selector asks whether seeing it would help Jet answer $( b _ { i } )$ . Table S1 shows both prompts. Each begins with the shared system instruction and evidence, then gives the corresponding statement and its A/B options. Specifically, in # Evidence, the bracketed text represents the question q, images $\mathcal { I } ,$ and history $\mathcal { H } _ { k }$ . The numbers in brackets after Delivered original image IDs identify images already sent to Jet by their positions in the original input, and the list is initially empty ([]). {at token} gives Jet’s cumulative output-token count, {cot} contains the block of reasoning that ends at {at token} (up to $\Delta$ tokens), and {delivered} lists new images’ original IDs when Jet receives them. $\# \mathrm { ~ \tt ~ C r i t e r i ~ }$ on introduces the statement. In $b _ { i } ,   \{ \mathrm { i } \}$ is the original ID of $I _ { i } .$ # Options labels the different options A (true) and B (false).

## A.4. Jet generation prompts

Guided by Pilot, Jet reasons or answers. Table S2 gives Jet’s prompt details. To start CoT, following the native CoT [38, 39, 44], Jet uses the Original benchmark prompt q with the initial images $\mathcal { I } _ { 1 } ^ { \mathrm { n e w } }$ that Pilot selects in the first loop (Section 3.3). For multi-image questions, the First-loop ID instruction asks Jet to use the original position printed in each Image label. During inference, when Pilot skips CoT in the first loop, the Direct-answer instruction requests the final answer in the task’s format. If no format is specified, we further add the Direct-answer suffix. To continue reasoning about q, Jet uses $\mathcal { H } _ { k }$ , which records the CoT tokens it generated and the images it received in earlier loops. We add the Continuation instruction only if Pilot chooses to continue CoT and delivers new images, prompting Jet to reassess its earlier conclusions using those images. When Pilot decides to stop CoT, the Final-answer instruction asks Jet to answer the

1

<!-- page 13 of 17 -->

Table S1. Pilot decision prompts. With thinking disabled, we score each statement from the first-token A/B logits (Eq. (2)). For spatial reasoning benchmarks, statement $b _ { i }$ uses spatial reasoning instead of visual reasoning.

```txt
Prompt structure Prompt detail
System instruction You are a System One decision model. You read the State and answer each Question
by choosing exactly one of the listed options. You never explain. You answer
with the single option label only.
Shared evidence # Evidence
[Original question, candidate images, and accumulated state]
Delivered original image IDs: []
Partial reasoning through completion token {at token}:
{cot}
Delivered original image IDs at completion token {at token}: {delivered}
Reasoning Gate # Criterion
statement breason Additional step-by-step reasoning is needed before a sufficiently supported final
answer to the original question can be produced.
# Options
A. yes: Start or continue reasoning before producing the final answer.
B. no: Produce the final answer now using the available evidence and reasoning.
Respond with only the letter of the best option.
Evidence Selector # Criterion
statement bi Original image {i} satisfies the image-delivery criterion.
Image-delivery criterion:
Given the question, current partial reasoning, and delivered images,
this image should be provided now to help resolve the remaining
visual reasoning.
# Options
A. yes: The statement is true.
B. no: The statement is false.
Respond with only the letter of the best option.
```

original question without further reasoning. Notably, for SPBench [20], we omit image IDs from Jet’s prompts because multi-view images in SPBench are unordered. And if Pilot skips CoT in the first loop, we append only the Direct-answer instruction to the original prompt.

## B. Evaluation protocol

## B.1. Benchmark preparation and scoring

**Question sampling.** To balance the number of questions across benchmarks and reduce evaluation cost, we use a fixed set of 400 questions per benchmark for all comparisons in Section 4. We sample without replacement using fixed random seeds, either uniformly from the evaluation split or uniformly within groups, with each group contributing questions roughly in proportion to its size. Specifically, we sample uniformly from the publicly labeled subset of EgoSchema [35], MindCube TinyBench [48], and the pooled validation set of BLINK [11]. For proportional sampling, we group MVBench [21] by task and the NExT-QA [52] multiple-choice test set by question type. On SP-Bench [20], VSI-Bench-U [56], and VSTI-Bench [7], we also include at least one question per group. We group all three by question type, further splitting SPBench by subset (single-image or multi-view) and answer format, and VSI-

Bench-U by source dataset. For Video-MME-v2 [10], we apply the same rule to videos grouped by their question-set annotations and keep all four questions from each of the 100 sampled videos. Finally, ERQA [45] contains exactly 400 questions, so we evaluate it in full.

**Frame sampling.** For video reasoning benchmarks, we follow the official frame samplers and select a fixed number of frames uniformly over each clip. The MVBench [21] sampler selects one frame near the midpoint of each equallength segment. We apply this rule with 16 segments on MVBench and NExT-QA [52] and 32 on EgoSchema [35]. When an MVBench example includes start and end times, we sample frames within that interval. For VSI-Bench-U [56] and VSTI-Bench [7], we sample 32 evenly spaced frames, including the first and last frames of the clip. Finally, we use the 64-frame setting of the Video-MME-v2 [10] sampler, which divides the clip into 65 equal intervals and selects a frame at each internal boundary.

**Input resolution.** On SPBench [20], MindCube [48], BLINK [11], and ERQA [45], we use the images supplied with each question at their original resolution. We also keep the original resolution when extracting video frames on MVBench [21], NExT-QA [52], and EgoSchema [35]. On VSI-Bench-U [56], VSTI-Bench [7], and Video-MME-

2

<!-- page 14 of 17 -->

Table S2. Jet generation prompts. Monospaced text gives the image labels and instructions added by JeVLM.

<table><tr><td>Prompt structure</td><td>Prompt detail</td></tr><tr><td rowspan="2">Task context</td><td>Original benchmark prompt q</td></tr><tr><td> $\mathcal { I } _ { k } ^ { \mathrm { n e w } } ,   \mathcal { H } _ { k }$  Images and history</td></tr><tr><td rowspan="2">Image IDs</td><td>Image label Original image ID {i}:</td></tr><tr><td>First-loopID instruction Image IDs refer to the original candidate pool and remain unchanged throughout this conversation. When referring to an image, use its original ID rather than its position in the delivered images.</td></tr><tr><td rowspan="4">Reasoning/answering instruction</td><td>Direct-answerinstruction Answer the original question now. Output only the final answer in the format required by the question. Do not include explanations, step-by-step reasoning, self-checks, or repeated answers.</td></tr><tr><td>Direct-answersuffix Your final answer must contain only the letter of the correct option.</td></tr><tr><td>Continuation instruction These are additional images for the same original question. Continue from your existing reasoning and incorporate the new visual evidence. Avoid repeating the question, listing all options again, or redoing analysis</td></tr><tr><td>already established. Revisit earlier conclusions when the new evidence requires it. Image IDs refer to the original candidate pool, not the order of delivery.</td></tr></table>

v2 [10], we downscale frames with more than 262,144 pixels while preserving their aspect ratio. At inference, each backbone receives images in the order provided with each question and RGB video frames in chronological order. It then resizes the inputs proportionally and aligns their dimensions to its patch grid. Both Qwen backbones [38, 39] use the same limits on total pixel count. For square inputs, the minimum resolution is 64×64 pixels, and the maximum is 512×512 for a video frame or $^ { 1 , 0 2 4 \times 1 , 0 2 4 }$ for an image. Gemma4-12B [44] uses up to 280 visual tokens per image or video frame and resizes square inputs to $7 6 8 \times 7 6 8$

**Scoring.** We use the official scoring rules for most of the benchmarks, with scores on 0-100 and give 0 to invalid or missing answers. On MVBench [21], NExT-QA [52], EgoSchema [35], MindCube [48], and ERQA [45], we report the percentage of questions answered correctly. For VSI-Bench-U [56], VSTI-Bench [7], and SPBench [20], we use accuracy for multiple-choice questions and mean relative accuracy [56] for numerical answers. We average scores within each question type and then across types. On BLINK [11], we report the mean of the 14 task accuracies. When we cannot directly match the response to an option, we use BLINK’s answer-matching prompt with GPT-5.6- Terra to identify the model’s choice. The original BLINK used GPT-3.5-Turbo for this step. For Video-MME-v2 [10], we score each question independently and report the percentage answered correctly across all 400 questions.

## B.2. Native CoT and JeVLM settings

For each backbone, we evaluate native CoT, **JeVLM**⋆, and **JeVLM** on the same questions (Section 4.1.1). All

Table S3. Inference settings for native CoT and JeVLM across the three backbones. Both JeVLM configurations share $\Delta , \theta _ { 1 }$ , and τ . They differ only in the threshold for continuing CoT, θ<sub>2</sub>:K.

| Setting | Value |
| --- | --- |
| Temperature / top-p / top-k | 1.0 / 0.95 / 20 |
| Presence / repetition penalty | 0 / 1 |
| Context limit | 262,144 tokens |
| Cumulative output budget B | 131,072 tokens |
| Decision interval ∆ | 1,024 tokens |
| Evidence Selector threshold τ | 0.1 |
| Configuration | (θ<sub>1</sub>,θ<sub>2</sub>:K) |
| JeVLM⋆ | (0.3,0.3) |
| JeVLM | (0.3,0.9) |

three use the same weights and candidate images or video frames. We run them in vLLM [18] on a single NVIDIA H100 80GB GPU with the sampling parameters, context limit, and output budget B in Table S3. Native CoT starts with all input images and follows the backbone’s stopping rule. In both **JeVLM** configurations, Pilot selects images for Jet and decides whether Jet should reason or answer directly. We enable thinking for native CoT and Jet’s reasoning turns and disable it for Pilot’s decisions and Jet’s direct answers. The two configurations differ only in the threshold $\theta _ { 2 : K }$ for continuing CoT, which is higher in **JeVLM**.

We run the unquantized Qwen3.5-9B [38] checkpoint in BF16 and control thinking through its single enable thinking switch. For Qwen3.8-27B [39], we use the FP8 checkpoint with BF16 activations. We set the

3

<!-- page 15 of 17 -->

Table S4. Scores and latency on Qwen3.5-9B, Qwen3.8-27B, and Gemma4-12B. Cells give score (↑) / mean latency (↓, s per question) on 400 questions per benchmark. Overall averages all ten benchmarks, and the two Avg. columns average the six video and four image benchmarks separately. Shading marks ranks 1-3 for each metric within each backbone and column.

<table><tr><td></td><td></td><td colspan="7">Video Reasoning</td><td colspan="5">Image Reasoning</td></tr><tr><td>Method</td><td>Overall</td><td>MV [21]</td><td>MME-v2 [10]</td><td>NExT [52]</td><td>Ego [35]</td><td>VSI-U [56]</td><td>VSTI [7]</td><td>Avg.</td><td>SP [20]</td><td>Mind [48]</td><td>BLINK [11]</td><td>ERQA [45]</td><td>Avg.</td></tr><tr><td colspan="10">Qwen3.5-9B [38]</td><td colspan="3"></td></tr><tr><td>Native CoT</td><td>60.43/70.90</td><td>69.75/37.39</td><td>34.00/126.69</td><td>80.50/21.90</td><td>73.00/21.47</td><td>47.60/124.83</td><td>61.68/110.79</td><td>61.09/73.85</td><td></td><td>53.06/66.06 58.50/80.65</td><td>70.19/51.05</td><td>56.00/68.14</td><td>59.44/66.48</td></tr><tr><td>ReViSe [53]</td><td></td><td>21.50/81.34</td><td>4.75/192.95</td><td>31.75/52.66</td><td>27.25/60.68</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>VideoSeek [27]</td><td></td><td>34.25/176.21</td><td>13.75/366.45</td><td>31.25/150.22</td><td>25.25/199.99</td><td>16.55/235.52</td><td>42.61/170.36</td><td>27.28/216.46</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>DEER [55]</td><td>60.57/52.70</td><td>69.00/24.02</td><td>36.00/133.97</td><td>84.50/13.81</td><td>74.00/12.91</td><td>49.43/83.32</td><td>59.81/75.06</td><td>62.12/57.18</td><td>52.57/33.80</td><td>60.50/66.23</td><td>68.90/37.31</td><td>51.00/46.60</td><td>58.24/45.99</td></tr><tr><td>VTS-V [3]</td><td>45.53/169.47</td><td>65.50/101.49</td><td>10.75/374.29</td><td>66.50/74.96</td><td>43.00/89.50</td><td>32.94/293.13</td><td>46.52/136.21</td><td></td><td></td><td></td><td></td><td>44.20/178.2645.31/154.0731.50/226.5062.81/114.9250.50/129.6747.53/156.29</td><td></td></tr><tr><td>SOMA [36]</td><td>55.68/66.84</td><td>65.50/40.89</td><td>28.25/168.82</td><td>81.75/14.51</td><td>71.50/24.24</td><td>39.89/87.78</td><td>54.89/102.18</td><td>56.96/73.07</td><td>51.84/52.88</td><td>51.75/72.41</td><td></td><td>61.70/44.2949.75/60.3753.76/57.49</td><td></td></tr><tr><td>TrimR [28]</td><td>61.14/65.56</td><td>70.75/34.60</td><td>35.75/149.94</td><td>83.25/17.01</td><td>75.25/18.47</td><td>48.43/94.20</td><td>60.74/75.75</td><td>62.36/65.00</td><td>53.14/53.53</td><td>60.75/76.74</td><td>70.85/47.01</td><td>52.50/88.29</td><td>59.31/66.39</td></tr><tr><td>JeVLM*</td><td>61.97/58.63</td><td>70.00/34.37</td><td>36.25/106.10</td><td>80.75/17.17</td><td>73.25/23.13</td><td>49.57/103.14</td><td>68.23/46.98</td><td>63.01/55.15</td><td>54.70/60.41</td><td>59.50/78.74</td><td>70.40/48.48</td><td>57.00/67.76</td><td>60.40/63.85</td></tr><tr><td>JeVLM</td><td>61.37/49.87</td><td>70.00/32.90</td><td>35.50/74.21</td><td>81.50/16.74</td><td>73.25/18.76</td><td>47.80/85.62</td><td>68.61/ /43.72</td><td>62.78/45.33</td><td>53.94/59.82</td><td>56.25/66.81</td><td>69.39/36.87</td><td>57.50/63.26</td><td>59.27156.69</td></tr><tr><td colspan="10">Qwen3.8-27B [39]</td><td colspan="3"></td></tr><tr><td>Native CoT</td><td>69.17/74.27</td><td>76.50/44.64</td><td>44.00/105.37</td><td>84.00/16.48</td><td>78.00/30.16</td><td>57.24/120.64</td><td>70.59/93.82</td><td>68.39/68.52</td><td>55.95/82.86</td><td>77.00/104.4682.42/63.88</td><td></td><td>66.00/80.35</td><td>70.34/82.89</td></tr><tr><td>ReViSe [53]</td><td></td><td>36.25/46.30</td><td>18.25/71.65</td><td>28.75/18.36</td><td>31.50/26.96</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>VideoSeek [27]</td><td></td><td>62.00/162.02</td><td>31.50/480.92</td><td>68.75/103.00</td><td>59.50/161.03</td><td>43.10/328.72</td><td>60.76/136.38</td><td>54.27/228.68</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>DEER [55]</td><td>69.07/64.46</td><td>76.75/33.40</td><td>42.50/105.37</td><td>86.00/11.59</td><td>78.50/25.97</td><td>54.33/95.24</td><td>72.48/79.54</td><td>68.43/58.52</td><td>59.56/77.41</td><td>74.50/85.48</td><td>80.62/57.67</td><td></td><td>65.50/72.9270.05/73.37</td></tr><tr><td>VTS-V [3]</td><td>61.93/60.92</td><td>70.50/57.31</td><td>39.75/107.96</td><td>76.50/27.21</td><td>73.75/42.67</td><td>52.96/91.73</td><td>63.73156.21</td><td>62.87/63.85</td><td>49.96/55.55</td><td>65.50/92.81</td><td>68.92/37.50</td><td>57.75/40.21</td><td>60.53/56.52</td></tr><tr><td>SOMA [36]</td><td>68.41/65.72</td><td>77.00/45.89</td><td>44.50/102.79</td><td>85.00/12.61</td><td>80.00/27.22</td><td>55.25/100.80</td><td>71.04/78.08</td><td>68.80/61.23</td><td>57.75/68.43</td><td>73.00/82.65</td><td>77.09/58.34</td><td>63.50/80.38</td><td>67.84/72.45</td></tr><tr><td>TrimR [28]</td><td>69.03/60.74</td><td>77.75/37.30</td><td>41.25/82.06</td><td>85.50/12.99</td><td>77.75/27.62</td><td>54.35/100.47</td><td>71.85/76.91</td><td>68.08/56.23</td><td>60.05/68.29 76.25/</td><td>78.85</td><td>80.54/57.63</td><td>65.00/65.28</td><td>70.46/67.51</td></tr><tr><td>JeVLM*</td><td>70.74/76.65</td><td>80.00/58.51</td><td>45.50/103.32</td><td>85.25/17.02</td><td>78.25/35.19</td><td>60.68/127.66</td><td>71.48/85.99</td><td>70.19/71.28</td><td>57.48/85.08</td><td>79.75/103.75</td><td>82.81/63.22</td><td>66.25/86.73</td><td>71.57/84.69</td></tr><tr><td>JeVLM</td><td>69.14/58.69</td><td>79.00/48.73</td><td>44.75/83.83</td><td>85.25/13.76</td><td>77.75/29.66</td><td>59.68/104.69</td><td>70.91/61.26</td><td>69.56/56.99</td><td>54.96/51.48</td><td>76.50/83.50</td><td>80.09/49.51</td><td>62.50/60.51</td><td>68.51/61.25</td></tr><tr><td colspan="10">Gemma4-12B [44]</td><td colspan="3"></td></tr><tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Native CoT ReViSe [53]</td><td>49.41/371.1252.25/487.0326.75/1372.5167.75/279.1060.75/394.21</td><td></td><td></td><td></td><td></td><td>25.18/870.51</td><td>51.74/52.64</td><td></td><td></td><td></td><td>47.40/576.0043.83/46.4652.25/88.1062.40/65.68</td><td>51.25/54.9552.43/63.80</td><td></td></tr><tr><td>VideoSeek [27]</td><td></td><td>1.00/64.61 49.00/1619.6328.75/3648.6664.25/2520.8653.75/2259.4824.14/2331.3147.01/2140.0344.48/2420.00</td><td>0.25/55.26</td><td>1.50/124.32</td><td>2.50/78.58</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>DEER [55]</td><td>51.71/283.0256.00/364.31</td><td></td><td>32.00/957.74</td><td>74.00/253.66</td><td>64.25/251.45</td><td>26.00/688.13</td><td>53.45/76.76</td><td>50.95/432.01</td><td>42.36/33.96</td><td>58.75/61.88</td><td>65.08/73.8945.25/68.4052.86/59.53</td><td></td><td></td></tr><tr><td>VTS-V [3]</td><td>48.54/242.56</td><td>60.75/112.36</td><td>14.00/631.85</td><td>72.50/58.60</td><td>50.75/116.14</td><td>20.98/201.09</td><td>50.46/93.95</td><td>44.91/202.33</td><td></td><td></td><td>46.92/277.7854.75/240.5865.30/433.2449.00/260.0553.99/302.91</td><td></td><td></td></tr><tr><td>SOMA [36]</td><td>50.64/333.2851.75/544.5927.50/1338.43</td><td></td><td></td><td>70.25/185.27</td><td>61.75/301.25</td><td>25.94/693.98</td><td>57.25/55.95</td><td>49.07/519.91</td><td>47.25/36.06</td><td>59.25/70.18</td><td>64.45/48.48</td><td>41.00/58.64</td><td>52.99/53.34</td></tr><tr><td>TrimR [28]</td><td>50.03/361.2453.75/537.66 26.25/1209.01</td><td></td><td></td><td>72.50/297.98</td><td>59.50/378.89</td><td>22.10/950.19</td><td>57.29/49.78</td><td>48.56/570.59</td><td>43.60/22.68</td><td>57.50/61.32</td><td>64.60/55.56</td><td>43.25/49.31</td><td>52.24/47.22</td></tr><tr><td>JeVLM*</td><td>53.11/61.50</td><td>60.50/30.06</td><td>30.50/217.80</td><td>73.00/30.50</td><td>61.25/84.46</td><td>29.88/47.00</td><td>59.24/ /19.01</td><td>52.39/71.47</td><td>44.13/21.06</td><td>54.50/70.59</td><td>67.63/58.39</td><td>50.50/36.10</td><td>54.19/46.54</td></tr><tr><td>JeVLM</td><td>52.72/42.29</td><td>61.00/35.11</td><td>30.00/105.37</td><td>73.50/15.42</td><td>61.50/66.12</td><td>28.39/62.03</td><td>59.12/ 15.69</td><td>/49.96 52.25/</td><td>43.52/17.74</td><td>52.75/43.30</td><td>67.42/35.76</td><td>50.00/26.37</td><td>53.42/30.79</td></tr></table>

1st 2nd 3rd Dashes mark unavailable results or averages with incomplete coverage. For the baselines, latency includes tool calls and waits for auxiliary models. The mean includes runs with no valid answer.

reasoning effort to xhigh in the initial system message for native CoT and Jet’s reasoning turns. As new images arrive, Jet keeps this message in context. For Gemma4-12B [44], we use the unquantized, instruction-tuned checkpoint in BF16 with its native thinking option. If Jet’s reasoning text has no closing marker, we add one before sending new images or instructions in the next message.

## B.3. Baseline implementation details

We keep each baseline’s settings fixed across benchmarks.

**Video frame selection.** We run ReViSe [53] in its published plug-and-play setting to select from the frames sampled for each video question (Section B.1). For VideoSeek [27], we restrict the authors’ overview, skim, and focus tools to the same candidate frames.

**Reasoning control.** DEER [55] asks the backbone for a trial answer during CoT. We follow the official stopping rule and end CoT if the model’s confidence in that answer exceeds the threshold. On all three backbones, DEER’s CoT and final answer share the output budget B, and we count trial-answer tokens separately. SOMA [36] calls Jev-1.13.0 through the Jev API [1] to decide when to intervene during

CoT. We use the authors’ overthinking configuration and apply their default controller settings.

**Auxiliary verifiers.** VTS-V [3] and TrimR [28] each use a second H100 for verification. For VTS-V, the released verifier and visual tools share this GPU. We use a verifier logitscore threshold of 600 and allow up to 10 steps. For video questions, we number the sampled frames in chronological order so a tool call can refer to a specific frame. We add any images the tools return to the backbone’s context. As for TrimR, we reimplement it following its published paper, monitoring the CoT every 50 generated tokens. To check whether successive reasoning segments reach the same answer, our BF16 Qwen2.5-7B-Instruct verifier reads only the question, any answer choices, and the last three sentences of each segment.

## C. Per-benchmark comparisons

Table S4 adds per-benchmark latency to the Qwen3.8-27B [39] results in Tables 1 and 2 and extends the baseline comparison to Qwen3.5-9B [38] and Gemma4-12B [44]. On all three backbones, **JeVLM**⋆achieves the highest overall score, and **JeVLM** has the lowest mean latency.

4

<!-- page 16 of 17 -->

## D. Progressive visual evidence selection

Figure S1 extends the example in Figure 4 to more cases. In (a), (c), and (d), Jet reasons over the new evidence and answers on its own in the 2nd loop. In (b), Jet continues reasoning until Pilot’s Reasoning Gate requests the final answer at the start of the 3rd loop. In (a), Jet initially sees only one of the two candidate poodles. When Pilot adds the black poodle in image 3, Jet chooses image 2 because its red color matches the reference. In (b), Jet considers stairs just outside the cropped view. It locates the same tray table in the wider view and identifies the shoes on the rug just beyond the crop’s left edge. Native CoT wrongly selects the stairs. In (c), Pilot first supplies frames 1, 5, and 15. From these frames, Jet is unsure whether the hand lifts the green object. Frames 7 and 9 then show the object tilting downward and falling off the table after the hand’s swipe, indicating a push. In (d), Jet initially sees three frames (10, 14, and 15) and considers both a bag and a blanket. Seeing the fabric drape over the table in frame 11 and billow in frame 16, it concludes that the person picked up the blanket.

5

<!-- page 17 of 17 -->

## (a) Visual similarity

## Question

ID: blink\_val\_Visual\_Similarity\_20

Initialize

Added

![Image block](doc:933ba7e/tier:basic/page:17/block:6)

![Image block](doc:933ba7e/tier:basic/page:17/block:7)

image 1

![Image block](doc:933ba7e/tier:basic/page:17/block:9)

image 2

image 3

Which of images 2 and 3 is most similar to reference image 1? A. the second image B. the third image

## (b) Outside the cropped view

## Question

ID: erqa\_0141

![Image block](doc:933ba7e/tier:basic/page:17/block:16)

![Image block](doc:933ba7e/tier:basic/page:17/block:17)

image 1

image 2

What object lies just outside the left edge of image 2 at the point [147, 2] in normalized [y, x] coordinates? A. shoes on rug B. trash can C. drinking glass D. stairs

## (c) Push or lift

## Question

![Image block](doc:933ba7e/tier:basic/page:17/block:23)

frame 1

![Image block](doc:933ba7e/tier:basic/page:17/block:25)

![Image block](doc:933ba7e/tier:basic/page:17/block:26)

frame 5

![Image block](doc:933ba7e/tier:basic/page:17/block:28)

![Image block](doc:933ba7e/tier:basic/page:17/block:29)

frame 7

frame 9

![Image block](doc:933ba7e/tier:basic/page:17/block:32)

frame 15

frame 16

Which description matches the action in the video? A. Pushing something so that it falls off the table B. Not sure C. Pulling something so that it ascends off the table

## (d) Bag or blanket

## Question

## ID: mvbench\_action\_sequence\_087

![Image block](doc:933ba7e/tier:basic/page:17/block:39)

![Image block](doc:933ba7e/tier:basic/page:17/block:40)

![Image block](doc:933ba7e/tier:basic/page:17/block:41)

![Image block](doc:933ba7e/tier:basic/page:17/block:42)

frame 14

frame 15

![Image block](doc:933ba7e/tier:basic/page:17/block:45)

frame 16

What happened after the person sat on the floor? A. Took the bag B. Took the phone/camera C. Took the blanket D. Took the box

## 1-st loop: reasoning

Initialize

![Image block](doc:933ba7e/tier:basic/page:17/block:50)

image 1

![Image block](doc:933ba7e/tier:basic/page:17/block:52)

image 2

Different grooming style, different setting, different pose. The breed is the same, but the look is quite different. … Since ID 3 is missing, **I can't really compare it.**

## 1-st loop: reasoning

## Initialize

![Image block](doc:933ba7e/tier:basic/page:17/block:57)

image 2

The point [147, 2] is on the **extreme left edge of the image.** … At [0, 0] there's something white. It looks like the base of a chair or a piece of furniture. … Could it be stairs?

![Image block](doc:933ba7e/tier:basic/page:17/block:60)

## Initialize

## 1-st loop: reasoning

![Image block](doc:933ba7e/tier:basic/page:17/block:63)

frame 1

frame 5

So the sequence shows a hand reaching for the green object, then the object disappearing from the table. … In image 5, the object still looks roughly flat but **maybe the hand is lifting? It's hard to tell.**

![Image block](doc:933ba7e/tier:basic/page:17/block:67)

## 1-st loop: reasoning

![Image block](doc:933ba7e/tier:basic/page:17/block:69)

![Image block](doc:933ba7e/tier:basic/page:17/block:70)

frame 15

frame 10

![Image block](doc:933ba7e/tier:basic/page:17/block:73)

frame 14

frame 15

image 1

## 2-nd loop: reasoning

In 15, it's a crumpled dark fabric with what looks like green lines. **It could be a bag or a blanket.** … The phone is on the table in all images, so they didn't take the phone. There's no box visible.

## Added

![Image block](doc:933ba7e/tier:basic/page:17/block:79)

image 3

Image 1: Red Poodle, Sport cut. Image 2: Red Poodle, Teddy cut. Image 3: **Black Poodle**, Fluffy cut. Image 2 is much more similar to Image 1 **due to the color.**

## 2-nd loop: reasoning

## Added

![Image block](doc:933ba7e/tier:basic/page:17/block:85)

The rug with shoes is to the left of the tray table. In image 2, **the tray table's left side is the edge of the frame.** So, just to the left of that edge in image 1 is the rug with shoes.

## 2-nd loop: reasoning

Added

![Image block](doc:933ba7e/tier:basic/page:17/block:89)

![Image block](doc:933ba7e/tier:basic/page:17/block:90)

frame 7

frame 9

In image 7, the green object is now tilted diagonally downward toward the right … In image 9, the green object is even more blurred and appears to be **falling vertically down past the table edge** … The hand's motion from 1 to 5 was a **rightward swipe (push)**, consistent with pushing.

## 2-nd loop: reasoning

![Image block](doc:933ba7e/tier:basic/page:17/block:95)

frame 11

![Image block](doc:933ba7e/tier:basic/page:17/block:97)

frame 16

In image 11, the person is holding up a large dark fabric that drapes down over the white table/bed. … In image 16, the person is holding up a large dark olive/green fabric with stripes, which **clearly drapes and billows like a blanket** or piece of cloth.

## Compare

## JeVLM

Answer: A · Tokens: 1,706 · Latency: 23.75 s

## Native CoT

Answer: A · Tokens: 2,620 · Latency: 36.20 s

## 2-nd loop:

## answering

**A. the second image**

## Compare

## JeVLM

Answer: A · Tokens: 2,055 · Latency: 28.41 s

## Native CoT

Answer: D · Tokens: 1,016

· Latency: 13.66 s

## 3-rd loop: answering

**A. shoes on rug**

## Compare

## JeVLM

Answer: A · Tokens: 1,458 · Latency: 20.89 s

## Native CoT

Answer: A · Tokens: 2,393 · Latency: 34.00 s

## 2-nd loop: answering

**A. Pushing something so that it falls off the table**

## Compare

Answer: C · Tokens: 1,440 · Latency: 21.34 s

## Native CoT

· Tokens: 1,636 · Latency: 23.46 s

## 2-nd loop:

**C. Took the blanket**

Figure S1. Progressive visual evidence selection on image and video reasoning questions. (a), (b) base on Gemma4-12B [44] and (c), (d) base on Qwen3.8-27B [39]. The red boxes in (b) mark the queried point in image 2 and corresponding area in image 1. The video inputs in (c) and (d) contain 16 sampled frames, and we just illustrate part of them.

6