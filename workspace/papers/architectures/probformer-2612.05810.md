<!-- page 1 of 23 -->

arXiv:2612.05810v1 [cs.CV] 3 Dec 2026

# Probabilistic Transformers for Generative Models

Hyunsoo Lee Jihwan Kim Sanghyeok Chu Jin Young Choi Sungsu Hur Bohyung Han Computer Vision Laboratory, Seoul National University {philip21, kjh26720, sanghyeok.chu, jychoi999, sshuh1215, bhhan}@snu.ac.kr

![Image block](doc:8f1412b/tier:basic/page:1/block:4)

Figure 1. Probabilistic Transformers for visual generation. We introduce Probabilistic Transformers (ProbFormer), which explicitly represent and propagate token-level uncertainty without additional training. We leverage the propagated uncertainty for fine-grained control over the generation trajectory, achieving promising results on image refinement, video refinement, and image diversification.

## Abstract

Transformers process information through deterministic token representations, leaving their associated uncertainty implicit. We introduce Probabilistic Transformers (Prob-Former), which explicitly represent and propagate tokenlevel uncertainty without additional training. Each probabilistic token is modeled as a Gaussian centered at its original deterministic representation, with variance characterizing its uncertainty. We then analytically propagate this uncertainty through pretrained Transformer blocks as an auxiliary state while preserving the original deterministic operations. In visual generation, this propagated uncertainty enables fine-grained control across three tasks: image refinement, video refinement, and image diversification. Empirically, we observe that high-uncertainty regions closely align with visible artifacts, suggesting that token-level uncertainty faithfully captures localized instability. ProbFormer consistently outperforms state-of-the-art baselines across diverse benchmarks, confirming that its propagated uncertainty provides informative signals beyond deterministic features. Project website: [https://hleephilip.github.io/ProbFormer](https://hleephilip.github.io/ProbFormer)

## 1. Introduction

Transformers [57], the de facto standard architecture in modern AI [9, 20, 21, 50, 53, 54, 61, 63, 64, 66], represent information through token features that evolve across blocks. For a given input, these features provide expressive yet deterministic representations, without explicitly characterizing their uncertainty. The uncertainty could capture information about a token’s response that its deterministic feature alone cannot convey, providing a richer basis for reasoning about and controlling Transformer behavior. This raises a practical question: Can pretrained Transformers represent uncertainty alongside their deterministic token representations?

While existing approaches such as Bayesian neural networks [5, 39, 40] model network parameters as probability distributions and infer their posterior, they focus on uncertainty in model weights rather than within a fixed pretrained model. In contrast, we consider a distinct source of variability: changes in token responses within a fixed model. We characterize this response variability as token-level uncertainty and explicitly model it by associating probability distributions with token representations. Since tokens are the basic units of Transformer operations, this formulation allows uncertainty to be tracked alongside the features as

1

<!-- page 2 of 23 -->

they evolve through the Transformer blocks.

We introduce **Probabilistic Transformers (Prob-Former)**, which explicitly represent and propagate tokenlevel uncertainty without additional training. ProbFormer represents each token as a Gaussian whose center is the model’s original deterministic feature and whose variance represents its associated uncertainty. We then propagate this uncertainty through Transformer blocks using first-order Taylor approximations [41], while leaving the model’s original deterministic representations unchanged. Importantly, ProbFormer requires no parameter updates, additional trainable modules, or modifications to the pretrained backbone. This propagated uncertainty provides an auxiliary signal for downstream decisions.

Transformer-based visual generative models [13, 33, 34, 58, 62], built upon diffusion [24, 51, 52] or flow matching [37, 38, 55], provide a concrete setting to leverage this auxiliary signal. In visual generation, deterministic predictions specify how to update the current sample, but fail to reveal where the model’s output is unstable or where multiple plausible outcomes coexist. In contrast, exploiting token-level uncertainty enables fine-grained control over the generation trajectory. Specifically, as shown in Figure 1, we use propagated uncertainty to identify where to suppress artifacts via refinement for images and videos [26, 60] and where to explore variations for diversification in images [3, 10, 29, 30, 32, 43].

Empirically, as shown in Figure 3, we observe that regions with high propagated uncertainty closely align with visible generation artifacts, suggesting that token-level un certainty faithfully captures localized instability. Across image refinement, video refinement, and image diversification, ProbFormer consistently outperforms state-of-the-art baselines on fidelity, prompt alignment, physical plausibility, and diversity benchmarks. Qualitatively, our propagated uncertainty enables refinement to satisfy object counts, counterfactual attributes, and physical interactions, while guiding diversification to produce rich variations without degrading visual quality. Ablation studies further confirm the effectiveness of the proposed components, showing that each contributes clear performance gains.

ProbFormer takes a step toward viewing Transformer computation as the evolution of distributions over token states, rather than trajectories of point-valued features alone. The proposed method realizes this perspective in a trainingfree form: it preserves the deterministic computation of the pretrained model while propagating token-level uncertainty as an auxiliary state. This provides a starting point for future Transformers in which uncertainty is not only tracked at inference time, but can also be learned and used directly in the model’s computation. We summarize our key contributions as follows:

• We introduce Probabilistic Transformers that jointly rep-

![Image block](doc:8f1412b/tier:basic/page:2/block:7)

Figure 2. ProbFormer applied to a pretrained generative Transformer. We model tokens as Gaussian representations and propagate their uncertainty through the model while preserving its original deterministic representations.

resent deterministic token features and their associated uncertainty without additional training.

• We derive analytical rules for propagating uncertainty through Transformer blocks while preserving the original token representations without modifications to the pretrained backbone.

• We demonstrate the effectiveness of propagated tokenlevel uncertainty in visual generation scenarios including image and video refinement, and image diversification.

## 2. Related work

**Uncertainty modeling and propagation.** Bayesian neural networks (BNN) [5, 39] model uncertainty through distributions over model parameters. Stochastic inference methods [17, 48] have been explored for uncertainty estimation and confidence calibration, while Deep Ensembles [35] combine predictions from independently trained models. Beyond parameter-level modeling, Lightweight Probabilistic Deep Networks [18] jointly propagate Gaussian activation means and variances, while Postels et al. [46] model dropoutinduced uncertainty. Probabilistic modeling has also been explored in Transformers. ProbTransformer [15] builds on conditional variational autoencoders (cVAEs) through learned position-wise Gaussian latent variables and hierarchical sampling, while Gaussian-process-based attention [6] models uncertainty in attention outputs for improved calibration. ProLIP [8] learns probabilistic image-text embeddings using an uncertainty token to capture input ambiguity. More recently, DIRECTOR [11] learns diffusion-style transitions to propagate representation uncertainty for calibration. In generative modeling, BayesDiff [31] combines last-layer Laplace inference with uncertainty updates across denoising timesteps. Jazbec et al. [27] use posterior-sampled models and a semantic likelihood to identify low-quality generations. De Vita and Belagiannis [12] estimate pixel-wise uncertainty from the variance of perturbed denoising predictions. Rather

2

<!-- page 3 of 23 -->

than learning additional latent distributions or inferring parameter posteriors, we introduce a training-free probabilistic Transformer that enables pretrained models to explicitly represent token-level uncertainty alongside their original features. By associating each token with an uncertainty state and defining its propagation through the Transformer blocks, this formulation makes uncertainty an additional component of the model’s representation while preserving the original outputs, yielding effective signals for downstream tasks.

**Refinement and diversification.** Beyond uncertainty modeling in visual generative models, an important question is how such information can guide interventions. Refinement and diversification provide two practical settings: refinement aims to improve prompt adherence and generation quality, whereas diversification seeks alternative outputs. IR-Guidance [60] addresses concept association bias in image generation by incorporating intermediate text-encoder representations into the conditioning signal during early denoising. P&P [26] performs video refinement through iterative perturb-and-predict sampling and uses differences between successive clean predictions. FlowMo [49] leverages patchwise variance in temporal motion representations to improve motion coherence in video generation. For diversification, DAVE [32] attenuates the spatially averaged component of intermediate Transformer features during early sampling. Alternatively, Group Inference [43] formulates group selection as a quadratic integer program that balances individual quality and pairwise diversity. Our method instead introduces a probabilistic token and propagates the uncertainty through the pretrained generative Transformer, using this signal for refinement and diversification.

## 3. Probabilistic Transformers (ProbFormer)

## 3.1. Probabilistic token with uncertainty

We represent the Transformer’s tokens as h $\in \mathbb { R } ^ { N \times D }$ , where N and D denote the number of tokens and embedding dimension, respectively. Here, we refer to $\mathbf { h } _ { i }$ as the i-th deterministic token. We now define the probabilistic token $\tilde { \mathbf { h } } _ { i } ,$ by associating each deterministic token with a Gaussian representation:

$$
\tilde { \mathbf { h } } _ { i } \sim \mathcal { N } \left( \mathbf { h } _ { i } , \operatorname { D i a g } ( \mathbf { u } _ { i } ) \right) ,\tag{1}
$$

where $\mathbf { u } _ { i } \in \mathbb { R } _ { \geq 0 } ^ { D }$ denotes the uncertainty, which is propagated through Transformer blocks as described below.

## 3.2. Training-free uncertainty propagation

We propagate token uncertainty through the operations in Transformer blocks: attention, nonlinearities, linear layers, normalization, etc. Here, we use the first-order delta method [41] to effectively approximate nonlinear transformations around the deterministic token. Combined with approximations, ProbFormer analytically propagates the uncertainty

without constructing full Jacobian matrices or performing backward passes during inference.

Consider an operation $f _ { i }$ whose output at the i-th token is $\mathbf { h } _ { i } ^ { \mathrm { o u t } } = f _ { i } ( \mathbf { h } _ { 1 } ^ { \mathrm { i n } } , \dots , \mathbf { h } _ { N } ^ { \mathrm { i n } } )$ . Under the Gaussian representation in Eq. (1), we define the random deviation as:

$$
\mathbf { \delta } _ { j } = \tilde { \mathbf { h } } _ { j } ^ { \operatorname { i n } } - \mathbf { h } _ { j } ^ { \operatorname { i n } } , \quad \mathbf { \delta } _ { j } \sim \mathcal { N } ( \mathbf { 0 } , \operatorname { D i a g } ( \mathbf { u } _ { j } ^ { \operatorname { i n } } ) ) .\tag{2}
$$

Assume $f _ { i }$ has a locally Lipschitz Jacobian in a neighborhood of the deterministic token sequence $( \mathbf { h } _ { 1 } ^ { \mathrm { i n } } , \dots , \mathbf { h } _ { N } ^ { \mathrm { i n } } )$ . A Taylor expansion around this sequence gives:

$$
\tilde { \mathbf { h } } _ { i } ^ { \operatorname { o u t } } = \mathbf { h } _ { i } ^ { \operatorname { o u t } } + \sum _ { j = 1 } ^ { N } \mathbf { J } _ { i j } \mathbf { \delta } _ { j } + \mathcal { O } \left( \sum _ { j = 1 } ^ { N } \| \mathbf { \delta } _ { j } \| _ { 2 } ^ { 2 } \right)\tag{3}
$$

where $\mathbf { J } _ { i j } = \partial f _ { i } / \partial \mathbf { h } _ { j } ^ { \mathrm { i n } }$ . Retaining the first-order term and applying a diagonal covariance closure across tokens yields:

$$
\mathbf { u } _ { i } ^ { \mathrm { o u t } } \approx \sum _ { j = 1 } ^ { N } \mathbf { J } _ { i j } ^ { \odot ^ { 2 } } \mathbf { u } _ { j } ^ { \mathrm { i n } } .\tag{4}
$$

where $\odot ^ { 2 }$ denotes the elementwise squaring operation. To enable recursive propagation across Transformer blocks, we assume the output also follows a Gaussian distribution, centered at its native deterministic token with variance given by its propagated uncertainty:

$$
\tilde { \mathbf { h } } _ { i } ^ { \operatorname { o u t } } \sim \mathcal { N } \left( \mathbf { h } _ { i } ^ { \operatorname { o u t } } , \operatorname { D i a g } ( \mathbf { u } _ { i } ^ { \operatorname { o u t } } ) \right) .\tag{5}
$$

Note that uncertainty propagation itself does not introduce explicit uncertainty-dependent corrections to the deterministic token, thereby preserving the pretrained model’s output while effectively providing an auxiliary signal for the applications introduced in Sec. 4.3. Further details, including operation-specific formulas, covariance terms, and additional approximations, are provided in Appendix A.

## 4. Uncertainty-aware visual generation

## 4.1. Conditional flow matching

Conditional flow matching [37, 38, 55] learns a timedependent velocity field that transports noise to data, enabling visual generation [13, 33, 58, 62]. Let $\sigma   \in   [ 0 , 1 ]$ denote the noise level, with $\sigma = 0$ corresponding to clean data and $\sigma = 1$ to pure noise. Given a clean data point x<sub>0</sub> and Gaussian noise $\boldsymbol { \epsilon } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ , the noisy latent at noise level σ is defined as:

$$
\mathbf { x } _ { \sigma } = ( 1 - \sigma ) \mathbf { x } _ { 0 } + \sigma \mathbf { \epsilon } .\tag{6}
$$

Conditioned on y (e.g., a text prompt), the pretrained model $\mathbf { v } _ { \theta } ( \mathbf { x } _ { \sigma } , \sigma , \mathbf { y } )$ is trained to predict the target velocity $\epsilon - \mathbf { x } _ { 0 }$ Generation proceeds from $\sigma = 1$ to $\sigma = 0$ , with an update:

$$
\mathbf { x } _ { \sigma - \Delta \sigma } = \mathbf { x } _ { \sigma } - \Delta \sigma \mathbf { v } _ { \theta } ( \mathbf { x } _ { \sigma } , \sigma , \mathbf { y } ) ,\tag{7}
$$

3

<!-- page 4 of 23 -->

where $\Delta \sigma > 0$ denotes the step size. The clean latent can be estimated at any noise level σ using the predicted velocity:

$$
\hat { \mathbf { x } } _ { 0 } = \mathbf { x } _ { \sigma } - \sigma \mathbf { v } _ { \theta } ( \mathbf { x } _ { \sigma } , \sigma , \mathbf { y } ) .\tag{8}
$$

## 4.2. Uncertainty initialization

Starting from the latent $\mathbf { x } _ { \sigma } ,$ we obtain the clean latent estimate $\hat { \mathbf { x } } _ { 0 }$ using Eq. (8). We then construct K perturbed candidates by adding Gaussian noise:

$$
\mathbf { x } _ { \sigma } ^ { ( k ) } = ( 1 - \sigma ) \hat { \mathbf { x } } _ { 0 } + \sigma \mathbf { \epsilon } ^ { ( k ) } , \quad \mathbf { \epsilon } ^ { ( k ) } \overset { \operatorname { i . i . d . } } { \sim } \mathcal { N } ( \mathbf { 0 } , \mathbf { I } ) .\tag{9}
$$

To align the candidates with the token representation space, each candidate $\mathbf { x } _ { \sigma } ^ { ( k ) }$ is propagated through the first b blocks of the Transformer, yielding token representations $\{ \mathbf { h } _ { \sigma , i } ^ { ( k ) } \} _ { i = 1 , k = 1 } ^ { N , K }$ . We initialize the uncertainty $\mathbf { u } _ { \sigma , i } ^ { \mathrm { i n } }$ of each token i as the elementwise sample variance across its K candidate representations:

$$
\mathbf { u } _ { \sigma , i } ^ { \operatorname { i n } } = \frac { 1 } { K - 1 } \sum _ { k = 1 } ^ { K } \left( \mathbf { h } _ { \sigma , i } ^ { ( k ) } - \frac { 1 } { K } \sum _ { j = 1 } ^ { K } \mathbf { h } _ { \sigma , i } ^ { ( j ) } \right) ^ { \odot ^ { 2 } } .\tag{10}
$$

This initialization captures candidate-induced uncertainty at the boundary layer, together with the deterministic token representation as the Gaussian mean.

## 4.3. Applications

We use propagated uncertainty to manipulate trajectories in a training-free manner. In this section, we show the two main applications of our method: refinement and diversification.

## 4.3.1. Refinement

We first construct the binary token mask at noise level σ. Let $\mathbf { u } _ { \sigma , i } ^ { \mathrm { p r o p } } \in \mathbb { R } _ { \geq 0 } ^ { D }$ denote the propagated uncertainty for the patch corresponding to token i. We obtain an uncertainty score for each token by

$$
o _ { \sigma , i } = \frac { 1 } { D } \sum _ { r = 1 } ^ { D } \sqrt { u _ { \sigma , i , r } ^ { \mathrm { p r o p } } } .\tag{11}
$$

Given a selection fraction $\rho   \in   ( 0 , 1 ]$ , we select the $k =$ $[ \rho N ]$ highest-scoring tokens and define the binary token mask. To apply this selection in latent space, we replicate each mask value across the corresponding patch pixels and use the unpatchify operation:

$$
\begin{aligned} { m _ { \sigma , i } } & { { } = \mathbf { 1 } \{ i \in \operatorname { T o p - k } ( ( o _ { \sigma , 1 } , \ldots , o _ { \sigma , N } ) ) \} , } \\ { \mathbf { m } _ { \sigma } } & { { } = ( m _ { \sigma , 1 } , \ldots , m _ { \sigma , N } ) ^ { \top } . } \\ { \mathbf { M } _ { \sigma } } & { { } = \operatorname { U n p a t c h i f y } ( \mathbf { m } _ { \sigma } \mathbf { 1 } _ { D } ^ { \top } ) . } \\ \end{aligned}\tag{12}
$$

We next construct a refinement proposal from the current clean estimate $\hat { \mathbf { x } } _ { 0 }$ . Let $\tilde { \mathbf { x } } _ { \sigma }$ denote its re-noised latent obtained

using Eq. (6) with a Gaussian noise ϵ independent of the candidates in Eq. (9). We then apply Eq. (8) to obtain a clean proposal $\hat { \mathbf { x } } _ { 0 } ^ { \mathrm { r e f } }$ . Finally, we update the current latent $\mathbf { x } _ { \sigma }$ as:

$$
\begin{array} { r } { \mathbf { x } _ { \sigma } ^ { \prime } = \mathbf { x } _ { \sigma } + ( 1 - \sigma ) \mathbf { M } _ { \sigma } \odot ( \hat { \mathbf { x } } _ { 0 } ^ { \mathrm { r e f } } - \hat { \mathbf { x } } _ { 0 } ) . } \end{array}\tag{13}
$$

This update applies the masked correction to the clean component. The model prediction is recomputed at $\mathbf { x } _ { \sigma } ^ { \prime } ,$ and sampling of Eq. (7) is applied. A mathematical analysis of the proposed update rule in Eq. (13) is provided in Appendix B.

## 4.3.2. Diversification

Our Gaussian token representation in Eq. (1) provides a straightforward mechanism for diversification. Starting from the uncertainty initialization boundary b, we propagate uncertainty through subsequent Transformer layers up to $d > b ,$ where d is a hyperparameter. Let $\mathbf { h } _ { \sigma , i }$ and $\mathbf { u } _ { \sigma , i } ^ { \mathrm { \dot { p } r o p } }$ denote the ith deterministic token and its propagated uncertainty at layer d and noise level σ. For each token position i, we sample a token from the corresponding Gaussian distribution:

$$
\tilde { \mathbf { h } } _ { \sigma , i } \sim \mathcal { N } ( \mathbf { h } _ { \sigma , i } , \alpha ^ { 2 } \operatorname { D i a g } ( \mathbf { u } _ { \sigma , i } ^ { \operatorname { p r o p } } ) ) ,\tag{14}
$$

where $\alpha > 0$ controls the sampling strength. The sampled tokens replace their original deterministic representations at layer d and are processed by the remaining Transformer layers using the standard deterministic forward pass, without further uncertainty propagation.

## 5. Experiments

We first examine the spatial correspondence between the propagated uncertainty and artifacts in generated images, validating that high-uncertainty regions can indicate where refinement is needed. We then evaluate three applications of our method: image refinement, video refinement, and image diversification.

## 5.1. Implementation details

Our method is implemented in PyTorch [44] and applied to pretrained generative Transformers [13, 33, 58] without additional training. For baselines, we follow the publicly released implementations. Task-specific settings are provided in the following paragraphs and Appendix C. We **bold** and <u>underline</u> the best and second-best results in each table, respectively.

## 5.2. Uncertainty analysis

We analyze the spatial correspondence between uncertainty and visual artifacts using the pretrained Stable Diffusion 3 [13]. Specifically, we examine text rendering, where character-level and word-level errors can be readily identified by comparing generated images with the input prompts. As shown in Figure 3, the uncertainty propagated by Prob-Former aligns well with visible text-generation errors, including malformed characters and incorrectly rendered words.

4

<!-- page 5 of 23 -->

![Image block](doc:8f1412b/tier:basic/page:5/block:1)

“DIFFUSION MODELS TURN RANDOM NOISE INTO BEAUTIFUL IMAGES”

In contrast, existing uncertainty estimation methods, such as BayesDiff [31] and Jazbec et al. [27], tend to highlight broader text regions and surrounding structures, making their uncertainty maps less specific to the errors. These examples suggest that ProbFormer provides a useful spatial signal for refinement, helping identify regions that may benefit from correction.

## 5.3. Image refinement

**Experimental setup.** Image refinement aims to improve prompt adherence through corrections during generation, particularly for complex scenes containing multiple objects or unconventional attributes. Such prompts require models to jointly satisfy object identities, counts, attributes, and spatial relationships. A particularly challenging case is counterfactual attribute generation for one-and-only entities, whose canonical appearances are strongly associated with specific attributes [60]. When a prompt contradicts these associations (e.g., “Machu Picchu made of clay”), a model may preserve the familiar appearance while omitting the requested attribute. We evaluate these challenges using Stable Diffusion 3 Medium [13] on OAO-AttackBench [60] and WHOOPS! [4], generating images at 1024 × 1024 resolution. We compare our method against the original Stable Diffusion 3 [13], Intermediate Text Representation Guidance (IR-Guidance) [60], BayesDiff [31], and an uncertainty es-

Figure 3. [Best viewed when magnified.] Spatial correspondence between uncertainty and text-generation artifacts. Red boxes mark text errors in Stable Diffusion 3 [13] outputs. The uncertainty estimated by ProbFormer aligns with malformed characters and incorrectly rendered text, whereas the baselines (BayesDiff [31], Jazbec et al. [27]) tend to highlight entire text regions and surrounding structures, including areas unrelated to the marked errors.

Table 1. Quantitative evaluation of image refinement on OAO-AttackBench [60] using the pretrained Stable Diffusion 3 [13].

| Method V | QAScore | ↑VE HR ↑ | V-C HR ↑ | VE-C HR | ↑TIFA ↑ |
| --- | --- | --- | --- | --- | --- |
| Base (SD3) [13] | 0.650 | 0.753 | 0.703 | 0.639 | 0.604 |
| IR-Guidance [60] | 0.654 | 0.760 | 0.701 | 0.642 | 0.601 |
| BayesDiff [31] | 0.651 | 0.751 | 0.698 | 0.633 | 0.603 |
| Jazbec et al. [27] | 0.660 | 0.774 | 0.714 | 0.658 | 0.625 |
| ProbFormer (Ours) | 0.665 | 0.780 | 0.721 | 0.664 | 0.629 |

Table 2. Quantitative evaluation of image refinement on the WHOOPS! [4] benchmark using the pretrained SD3 [13].

| Method V | QAScore ↑ | CHAIR-I ↓ | CHAIR-S ↓ | Recall ↑ |
| --- | --- | --- | --- | --- |
| Base (SD3) [13] | 0.799 | 0.195 | 0.222 | 0.846 |
| IR-Guidance [60] | 0.798 | 0.176 | 0.198 | 0.860 |
| BayesDiff [31] | 0.796 | 0.194 | 0.226 | 0.858 |
| Jazbec et al. [27] | 0.788 | 0.189 | 0.219 | 0.855 |
| ProbFormer (Ours) | 0.793 | 0.165 | 0.181 | 0.869 |

timation method of Jazbec et al. [27]. For Jazbec et al., we use their pixel-wise uncertainty estimates to construct the refinement mask and apply Eq. (13), isolating the utility of the uncertainty modeling.

**Metrics.** On OAO-AttackBench, we evaluate prompt alignment using VQAScore [36], graph-based hit rates (VE HR, V-C HR, and VE-C HR) [7, 60], and TIFA [25]. Here, V and E denote vertices representing objects and attributes and edges representing their bindings, respectively. These graphbased metrics assess object existence, attribute existence, and object–attribute binding, while TIFA evaluates whether the generated image satisfies the conditions specified in the prompt. On WHOOPS!, we report VQAScore [36], prompt-referenced CHAIR-I and CHAIR-S adapted from CHAIR [47], and object recall [60]. The CHAIR variants assess object mentions in generated image captions that are absent from the prompt, whereas recall measures the fraction of prompt-specified objects mentioned in the generated captions. Detailed definitions of the evaluation metrics and protocols are provided in Appendix C.

**Results.** We report quantitative results in Tables 1 and 2, showing that our method outperforms the baselines. Figure 4 further illustrates how our method captures complex combinations of objects, attributes, and relationships, including unconventional appearances and unusual situations. These results demonstrate the effectiveness of the proposed method in improving adherence to challenging compositional prompts via image refinement.

## 5.4. Video refinement

**Experimental setup.** Video refinement seeks to improve visual quality, physical coherence, and motion plausibil ity through additional corrections during generation. We

5

<!-- page 6 of 23 -->

![Image block](doc:8f1412b/tier:basic/page:6/block:1)

“Lightning striking a dilapidated shack on a clear sunny day.”

Figure 4. Qualitative comparisons of image refinement. (Row 1) ProbFormer places exactly two identical wooden blocks beneath opposite ends of the plank, whereas the baselines fail to jointly satisfy the requested block count, identical appearance, and placement. (Row 2) Our method correctly depicts one adult man, two adult women, and three dogs, while the baselines generate incorrect numbers of people or dogs. (Row 3) The proposed method renders the architecture as a matte clay model, whereas the baselines largely retain photographic scenery. (Row 4) Our result combines lightning with a bright daytime setting and sunlit vegetation, better capturing the unusual weather combination.

evaluate video refinement using the pretrained Wan2.2-T2V-A14B [58] on Dynamic-bench [26], which includes prompts involving multiple-object interactions, complex human motions, and physics-driven dynamics. The generated videos have a resolution of 832×480 pixels and contain 81 frames at 16 FPS. We compare against the original Wan2.2-T2V-A14B model [58], CFG-Zero\* [14], FlowMo [49], and P&P [26].

**Metrics.** We evaluate video-text alignment using VQAS-core [36] and ViCLIP [59], with ViCLIP scores multiplied by 100. In addition, we assess physical plausibility using the Physical Commonsense (PC) score from VideoPhy2- AutoEval [2], which evaluates whether the videos conform to physical commonsense. We also report the MJ-Video [56] score, which combines text alignment, safety, visual fineness, coherence and consistency, and bias and fairness.

6

<!-- page 7 of 23 -->

![Image block](doc:8f1412b/tier:basic/page:7/block:1)

“A cat paws at a dangling yarn ball, causing it to swing in a pendulum motion while the cat tries to grab it again.”

Figure 5. [Best viewed when magnified.] Qualitative comparisons of video refinement. (A) CFG-Zero\* [14], (B) FlowMo [49], (C) P&P [26], (D) ProbFormer (Ours). ProbFormer more clearly depicts the cat pawing at the dangling yarn ball, its subsequent swinging motion, and renewed attempts to grab it. CFG-Zero\* fails to capture the requested dangling-ball interaction, while FlowMo exhibits mismatches between the cat’s gaze and the ball’s position. P&P shows reaching behavior but less clearly conveys paw contact and the resulting pendulum-like swing.

Table 3. Quantitative evaluation of video refinement on Dynamicbench using the pretrained Wan2.2-T2V-A14B [58].

| Method | VQAScore ↑ | ViCLIP ↑ | PC ↑ | MJ-Video ↑ |
| --- | --- | --- | --- | --- |
| Base (Wan) [58] | 0.725 | 25.990 | 3.592 | 0.718 |
| CFG-Zero* [14] | 0.730 | 25.579 | 3.533 | 0.647 |
| FlowMo [49] | 0.730 | 26.002 | 3.575 | 0.720 |
| P&amp;P [26] | 0.734 | 25.906 | 3.583 | 0.754 |
| ProbFormer (Ours) | 0.744 | 26.033 | 3.633 | 0.755 |

**Results.** Table 3 shows quantitative evaluation results. As shown, ProbFormer achieves outstanding performance across baselines, outperforming them in all metrics. In addition, Figure 5 shows that ProbFormer better captures the actions and physical interactions described in the prompt, while baselines exhibit less coherent interactions or fail to reproduce key aspects of the specified motion.

## 5.5. Image diversification

**Experimental setup.** Image diversification aims to produce diverse realizations of the same prompt while maintaining visual quality. We evaluate image diversification using FLUX.1-dev [33] on prompts sampled from GenEval [19]. For each prompt, we generate eight images at 512 × 512 resolution. We compare against the original FLUX [33], Particle Guidance [10], SPELL [30], CNO [29], Group Inference [43], DAVE [32], Bhat et al. [3], and BayesDiff [31].

**Metrics.** We evaluate diversity using DINO feature distance [42] and the Vendi Score [16]. DINO distance measures the mean pairwise cosine distance between patch features of images generated from the same prompt. The Vendi Score measures the effective number of distinct samples by

Table 4. Quantitative evaluation of image diversification on the GenEval [19] benchmark using the pretrained FLUX [33].

| Method | DINO ↑ | Vendi ↑ | Aesthetic ↑ | MUSIQ ↑ |
| --- | --- | --- | --- | --- |
| Base (FLUX) [33] | 0.577 | 2.817 | 5.649 | 74.236 |
| Particle Guidance [10] | 0.582 | 2.904 | 5.623 | 73.853 |
| BayesDiff [31] | 0.577 | 2.810 | 5.648 | 74.239 |
| SPELL [30] | 0.634 | 3.573 | 5.455 | 69.395 |
| CNO [29] | 0.634 | 3.395 | 5.570 | 71.833 |
| Bhat et al. [3] | 0.683 | 3.591 | 5.592 | 74.439 |
| Group Inference [43] | 0.693 | 3.478 | 5.644 | 74.047 |
| DAVE [32] | 0.644 | 3.363 | 5.658 | 75.268 |
| ProbFormer (Ours) | 0.702 | 3.871 | 5.671 | 75.811 |

exponentiating the entropy of the normalized eigenvalues of a cosine-similarity matrix constructed from DINO features. We also measure the LAION-Aesthetic<sup>1</sup>score and MUSIQ [28] to validate whether diversification degrades image quality.

**Results.** As shown in Table 4, ProbFormer achieves the best performance across all metrics, indicating that our method effectively increases diversity without sacrificing image quality. Figure 6 presents qualitative comparisons with recent baselines, where our method produces a richer variety of high-quality images consistent with the text prompts. Additional visual comparisons with all baselines are provided in Appendix D.

## 5.6. Ablation study

We ablate uncertainty initialization and propagation on image refinement using three variants of ProbFormer. Constant

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>1</sup>https://github.com/christophschuhmann/improved-aesthetic-predictor</span></small>

7

<!-- page 8 of 23 -->

![Image block](doc:8f1412b/tier:basic/page:8/block:1)

“a photo of a refrigerator”

![Image block](doc:8f1412b/tier:basic/page:8/block:3)

“a photo of a bench and a vase”

Figure 6. Qualitative comparisons of image diversification. (A) FLUX [33], (B) CNO [29], (C) Bhat et al. [3], (D) Group Inference [43], (E) DAVE [32], (F) ProbFormer (Ours). (Left) Our method produces varied refrigerator views and scene arrangements while retaining rich details, including stocked interiors and surrounding kitchen elements. (Right) ProbFormer produces diverse plant arrangements on the vases, ranging from sparse flowering branches to dried grasses and lush floral bouquets, while retaining the bench-and-vase composition.

![Image block](doc:8f1412b/tier:basic/page:8/block:6)

Figure 7. Qualitative ablation study. (Top) ProbFormer captures both the central opening and ringed structure, whereas the ablations fail to preserve both. (Middle) Our method produces a hexagonal outline while retaining a cratered surface. (Bottom) The proposed method introduces lava-like textures into the pyramid scene, while the others show weaker material changes or distorted structures.

Table 5. Quantitative ablation study of image refinement on OAO-AttackBench [60] using the pretrained Stable Diffusion 3 [13].

| Method V | QAScore ↑ | VE HR ↑ | V-C HR ↑ | VE-C HR ↑ | TIFA ↑ |
| --- | --- | --- | --- | --- | --- |
| Constant Init. | 0.659 | 0.771 | 0.713 | 0.653 | 0.619 |
| Boundary | 0.662 | 0.774 | 0.696 | 0.643 | 0.627 |
| Empirical Output | 0.657 | 0.766 | 0.699 | 0.643 | 0.616 |
| ProbFormer (Ours) | 0.665 | 0.780 | 0.721 | 0.664 | 0.629 |

Initialization removes candidate-based uncertainty initialization, replacing the estimated variances in Eq. (10) with a fixed value while retaining uncertainty propagation. Boundary Uncertainty removes uncertainty propagation and instead constructs refinement scores directly from the initialized token variances at the boundary Transformer block. Empirical Output removes analytical uncertainty propagation and instead runs each re-noised candidate through the Transformer, estimating uncertainty from the variance across their output predictions. As shown in Table 5, ProbFormer achieves the best results across all metrics on OAO-AttackBench, supporting the utility of its initialization and propagation rules. Figure 7 provides qualitative comparisons, showing that our method better combines the attributes. The comparison with Empirical Output also shows that direct candidate-based variance estimation without propagation does not necessarily provide a more effective refinement signal.

8

<!-- page 9 of 23 -->

## 6. Conclusion

We introduce Probabilistic Transformers, which explicitly represent token-level uncertainty alongside deterministic features without additional training. By modeling each token as a Gaussian centered at its original representation and propagating uncertainty as an auxiliary state, our method preserves the model’s output while making probabilistic information available throughout the pretrained Transformer. Our analysis shows that high-uncertainty regions coincide with generation artifacts, suggesting that our propagated uncertainty provides an effective signal for refinement. Experiments on image refinement, video refinement, and image diversification demonstrate the value of the proposed method, outperforming state-of-the-art baselines. These findings show that probabilistic tokens provide useful information beyond deterministic features, enabling pretrained Transformers to support uncertainty-aware generation decisions without additional training.

## Acknowledgements

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation(IITP) grant funded by the Korea government(MSIT): RS-2025-25442338, AI star Fellowship Support Program (Seoul National Univ.) and RS-2026-25526850, HERMES-Net.

## References

[1] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer normalization. arXiv:1607.06450, 2016. 12

[2] Hritik Bansal, Clark Peng, Yonatan Bitton, Roman Goldenberg, Aditya Grover, and Kai-Wei Chang. Videophy-2: A challenging action-centric physical commonsense evaluation in video generation. In ICLR, 2026. 6

[3] Pradhaan S Bhat, Rishubh Parihar, Abhijnya Bhat, and R Venkatesh Babu. Don’t settle at the mode! mitigating diversity collapse in pretrained flow models via feature self-guidance. In ECCV, 2026. 2, 7, 8, 21, 22

[4] Nitzan Bitton-Guetta, Yonatan Bitton, Jack Hessel, Ludwig Schmidt, Yuval Elovici, Gabriel Stanovsky, and Roy Schwartz. Breaking common sense: Whoops! a vision-and-language benchmark of synthetic and compositional images. In ICCV, 2023. 5, 14

[5] Charles Blundell, Julien Cornebise, Koray Kavukcuoglu, and Daan Wierstra. Weight uncertainty in neural network. In ICML, 2015. 1, 2

[6] Wenlong Chen and Yingzhen Li. Calibrating transformers via sparse gaussian processes. In ICLR, 2023. 2

[7] Jaemin Cho, Yushi Hu, Jason Michael Baldridge, Roopal Garg, Peter Anderson, Ranjay Krishna, Mohit Bansal, Jordi Pont-Tuset, and Su Wang. Davidsonian scene graph: Improving reliability in fine-grained evaluation for text-to-image generation. In ICLR, 2024. 5

[8] Sanghyuk Chun, Wonjae Kim, Song Park, and Sangdoo Yun. Probabilistic language-image pre-training. In ICLR, 2025. 2

[9] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv:2507.06261, 2025. 1

[10] Gabriele Corso, Yilun Xu, Valentin De Bortoli, Regina Barzilay, and Tommi Jaakkola. Particle guidance: non-iid diverse sampling with diffusion models. In ICLR, 2024. 2, 7, 21, 22

[11] Manh Cuong Dao, Quang Hung Pham, Phi Le Nguyen, Thao Nguyen Truong, Bryan Kian Hsiang Low, and Trong Nghia Hoang. Diffusion-inspired reconfiguration of transformers for uncertainty calibration. arXiv:2602.08920, 2026. 2

[12] Michele De Vita and Vasileios Belagiannis. Diffusion model guided sampling with pixel-wise aleatoric uncertainty estimation. In WACV, 2025. 2

[13] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, Dustin Podell, Tim Dockhorn, Zion English, and Robin Rombach. Scaling rectified flow transformers for high-resolution image synthesis. In ICML, 2024. 2, 3, 4, 5, 8, 14, 15, 16, 17, 23

[14] Weichen Fan, Amber Yijia Zheng, Raymond A Yeh, and Ziwei Liu. Cfg-zero\*: Improved classifier-free guidance for flow matching models. arXiv:2503.18886, 2025. 6, 7, 18, 19, 20

[15] Jörg Franke, Frederic Runge, and Frank Hutter. Probabilistic transformer: Modelling ambiguities and distributions for rna folding and molecule design. NeurIPS, 2022. 2

[16] Dan Friedman and Adji Bousso Dieng. The vendi score: A diversity evaluation metric for machine learning. TMLR, 2023. 7

[17] Yarin Gal and Zoubin Ghahramani. Dropout as a bayesian approximation: Representing model uncertainty in deep learning. In ICML, 2016. 2

[18] Jochen Gast and Stefan Roth. Lightweight probabilistic deep networks. In CVPR, 2018. 2

[19] Dhruba Ghosh, Hannaneh Hajishirzi, and Ludwig Schmidt. Geneval: An object-focused framework for evaluating textto-image alignment. In NeurIPS Datasets and Benchmarks Track, 2023. 7, 15

[20] Sreyan Ghosh, Arushi Goel, Kaousheik Jayakumar, Lasha Koroshinadze, Nishit Anand, Siddharth Gururani, Hanrong Ye, Pritam Biswas, Yuanhang Su, Ehsan Hosseini-Asl, et al. Audio-visual flamingo: Open audio-visual intelligence for long and complex videos. arXiv:2607.16107, 2026. 1

[21] Sreyan Ghosh, Arushi Goel, Kaousheik Jayakumar, Lasha Koroshinadze, Nishit Anand, Zhifeng Kong, Siddharth Gururani, Sang-gil Lee, Jaehyeon Kim, Aya Aljafari, et al. Audio flamingo next: Next-generation open audio-language models for speech, sound, and music. arXiv:2604.10905, 2026. 1

[22] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In CVPR, 2016. 13

[23] Jonathan Ho and Tim Salimans. Classifier-free diffusion guidance. NeurIPS Workshop, 2021. 13

9

<!-- page 10 of 23 -->

[24] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. NeurIPS, 2020. 2

[25] Yushi Hu, Benlin Liu, Jungo Kasai, Yizhong Wang, Mari Ostendorf, Ranjay Krishna, and Noah A Smith. Tifa: Accurate and interpretable text-to-image faithfulness evaluation with question answering. In ICCV, 2023. 5

[26] Sangwon Jang, Taekyung Ki, Jaehyeong Jo, Saining Xie, Jaehong Yoon, and Sung Ju Hwang. Self-refining video sampling. ICML, 2026. 2, 3, 6, 7, 15, 18, 19, 20

[27] Metod Jazbec, Eliot Wong-Toi, Guoxuan Xia, Dan Zhang, Eric Nalisnick, and Stephan Mandt. Generative uncertainty in diffusion models. In UAI, 2025. 2, 5, 16, 17

[28] Junjie Ke, Qifei Wang, Yilin Wang, Peyman Milanfar, and Feng Yang. Musiq: Multi-scale image quality transformer. In ICCV, 2021. 7

[29] Byungjun Kim, Soobin Um, and Jong Chul Ye. Diverse textto-image generation via contrastive noise optimization. In ICLR, 2026. 2, 7, 8, 21, 22

[30] Michael Kirchhof, James Thornton, Louis Béthune, Pierre Ablin, Eugene Ndiaye, and Marco Cuturi. Shielded diffusion: Generating novel and diverse images using sparse repellency. ICML, 2025. 2, 7, 21, 22

[31] Siqi Kou, Lei Gan, Dequan Wang, Chongxuan Li, and Zhijie Deng. Bayesdiff: Estimating pixel-wise uncertainty in diffusion via bayesian inference. In ICLR, 2024. 2, 5, 7, 16, 17, 21, 22

[32] Dahee Kwon, Haeun Lee, and Jaesik Choi. Breaking the lockin: Diversifying text-to-image generation via representation modulation. ICML, 2026. 2, 3, 7, 8, 21, 22

[33] Black Forest Labs. Flux. [https://github.com/black-forest-labs/flux](https://github.com/black-forest-labs/flux), 2024. 2, 3, 4, 7, 8, 15, 21, 22

[34] Black Forest Labs, Stephen Batifol, Andreas Blattmann, Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dockhorn, Jack English, Zion English, Patrick Esser, et al. Flux. 1 kontext: Flow matching for in-context image generation and editing in latent space. arXiv:2506.15742, 2025. 2

[35] Balaji Lakshminarayanan, Alexander Pritzel, and Charles Blundell. Simple and scalable predictive uncertainty estimation using deep ensembles. NeurIPS, 2017. 2

[36] Zhiqiu Lin, Deepak Pathak, Baiqi Li, Jiayao Li, Xide Xia, Graham Neubig, Pengchuan Zhang, and Deva Ramanan. Evaluating text-to-visual generation with image-to-text generation. In ECCV, 2024. 5, 6, 14

[37] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. Flow matching for generative modeling. In ICLR, 2023. 2, 3

[38] Xingchao Liu, Chengyue Gong, and qiang liu. Flow straight and fast: Learning to generate and transfer data with rectified flow. In ICLR, 2023. 2, 3

[39] David JC MacKay. A practical bayesian framework for backpropagation networks. Neural computation, 1992. 1, 2

[40] Radford M Neal. Bayesian learning for neural networks. Springer Science & Business Media, 2012. 1

[41] Gary W Oehlert. A note on the delta method. The American Statistician, 1992. 2, 3

[42] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy V. Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel HAZIZA, Francisco Massa, Alaaeldin El-Nouby, Mido Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Herve Jegou, Julien Mairal, Patrick Labatut, Armand Joulin, and Piotr Bojanowski. DINOv2: Learning robust visual features without supervision. TMLR, 2024. 7

[43] Gaurav Parmar, Or Patashnik, Daniil Ostashev, Kuan-Chieh Jackson Wang, Kfir Aberman, Srinivasa Narasimhan, and Jun-Yan Zhu. Scaling group inference for diverse and high-quality generation. In ICLR, 2026. 2, 3, 7, 8, 21, 22

[44] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. Pytorch: An imperative style, high-performance deep learning library. NeurIPS, 2019. 4

[45] Ben Poole, Ajay Jain, Jonathan T. Barron, and Ben Mildenhall. Dreamfusion: Text-to-3d using 2d diffusion. In ICLR, 2023. 13

[46] Janis Postels, Francesco Ferroni, Huseyin Coskun, Nassir Navab, and Federico Tombari. Sampling-free epistemic uncertainty estimation using approximated variance propagation. In ICCV, 2019. 2

[47] Anna Rohrbach, Lisa Anne Hendricks, Kaylee Burns, Trevor Darrell, and Kate Saenko. Object hallucination in image captioning. In EMNLP, 2018. 5, 14

[48] Seonguk Seo, Paul Hongsuck Seo, and Bohyung Han. Learning for single-shot confidence calibration in deep neural networks through stochastic inferences. In CVPR, 2019. 2

[49] Ariel Shaulov, Itay Hazan, Lior Wolf, and Hila Chefer. Flowmo: Variance-based flow guidance for coherent motion in video generation. NeurIPS, 2025. 3, 6, 7, 18, 19, 20

[50] Mustafa Shukor, Dana Aubakirova, Francesco Capuano, Pepijn Kooijmans, Steven Palma, Adil Zouitine, Michel Aractingi, Caroline Pascal, Martino Russi, Andres Marafioti, et al. Smolvla: A vision-language-action model for affordable and efficient robotics. arXiv:2506.01844, 2025. 1

[51] Jascha Sohl-Dickstein, Eric Weiss, Niru Maheswaranathan, and Surya Ganguli. Deep unsupervised learning using nonequilibrium thermodynamics. In ICML, 2015. 2

[52] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. ICLR, 2021. 2

[53] Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, et al. Gemma 3 technical report. arXiv:2503.19786, 2025. 1

[54] Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. arXiv:2503.20020, 2025. 1

[55] Alexander Tong, Kilian FATRAS, Nikolay Malkin, Guillaume Huguet, Yanlei Zhang, Jarrid Rector-Brooks, Guy Wolf, and Yoshua Bengio. Improving and generalizing flow-based generative models with minibatch optimal transport. TMLR, 2024. 2, 3

10

<!-- page 11 of 23 -->

[56] Haibo Tong, Zhaoyang Wang, Zhaorun Chen, Haonian Ji, Shi Qiu, Siwei Han, Kexin Geng, Zhongkai Xue, Yiyang Zhou, Peng Xia, et al. Mj-video: Benchmarking and rewarding video generation with fine-grained video preference. NeurIPS, 2025. 6

[57] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. NIPS, 2017. 1, 12

[58] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, Jianyuan Zeng, Jiayu Wang, Jingfeng Zhang, Jingren Zhou, Jinkai Wang, Jixuan Chen, Kai Zhu, Kang Zhao, Keyu Yan, Lianghua Huang, Mengyang Feng, Ningyi Zhang, Pandeng Li, Pingyu Wu, Ruihang Chu, Ruili Feng, Shiwei Zhang, Siyang Sun, Tao Fang, Tianxing Wang, Tianyi Gui, Tingyu Weng, Tong Shen, Wei Lin, Wei Wang, Wei Wang, Wenmeng Zhou, Wente Wang, Wenting Shen, Wenyuan Yu, Xianzhong Shi, Xiaoming Huang, Xin Xu, Yan Kou, Yangyu Lv, Yifei Li, Yijing Liu, Yiming Wang, Yingya Zhang, Yitong Huang, Yong Li, You Wu, Yu Liu, Yulin Pan, Yun Zheng, Yuntao Hong, Yupeng Shi, Yutong Feng, Zeyinzi Jiang, Zhen Han, Zhi-Fan Wu, and Ziyu Liu. Wan: Open and advanced largescale video generative models. arXiv:2503.20314, 2025. 2, 3, 4, 6, 7, 14, 15, 18, 19, 20

[59] Yi Wang, Yinan He, Yizhuo Li, Kunchang Li, Jiashuo Yu, Xin Ma, Xinhao Li, Guo Chen, Xinyuan Chen, Yaohui Wang, et al. Internvid: A large-scale video-text dataset for multimodal understanding and generation. In ICLR, 2024. 6

[60] Soyoun Won, Aryan Yazdan Parast, Basim Azam, Jean Honorio, and Naveed Akhtar. Intermediate text representation guided text-to-image generation for enhancing one-and-only alignment. In ECCV, 2026. 2, 3, 5, 8, 14, 16, 17

[61] Bing Wu, Chang Zou, Changlin Li, Duojun Huang, Fang Yang, Hao Tan, Jack Peng, Jianbing Wu, Jiangfeng Xiong, Jie Jiang, et al. Hunyuanvideo 1.5 technical report. arXiv:2511.18870, 2025. 1

[62] Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng-ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, et al. Qwen-image technical report. arXiv:2508.02324, 2025. 2, 3

[63] Enze Xie, Junsong Chen, Yuyang Zhao, Jincheng YU, Ligeng Zhu, Yujun Lin, Zhekai Zhang, Muyang Li, Junyu Chen, Han Cai, Bingchen Liu, Daquan Zhou, and Song Han. SANA 1.5: Efficient scaling of training-time and inference-time compute in linear diffusion transformer. In ICML, 2025. 1

[64] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. arXiv:2505.09388, 2025. 1

[65] Biao Zhang and Rico Sennrich. Root mean square layer normalization. NeurIPS, 2019. 12

[66] Bing Zhao, Chenfei Wu, Deqing Li, Hao Meng, Jiahao Li, Jie Zhang, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kuan Cao, et al. Qwen-image-2.0 technical report. arXiv:2605.10730, 2026. 1

11

<!-- page 12 of 23 -->

# Probabilistic Transformers for Generative Models

Supplementary Material

## A. Operation-specific propagation mechanism

**Affine transformations.** For a token-wise affine transformation $\mathbf { h } _ { i } ^ { \mathrm { o u t } } = \mathbf { W } \mathbf { h } _ { i } ^ { \mathrm { i n } } + \mathbf { b }$ , uncertainty propagates as:

$$
\mathbf { u } _ { i } ^ { \mathrm { o u t } } = \mathbf { W } ^ { \odot ^ { 2 } } \mathbf { u } _ { i } ^ { \mathrm { i n } } .\tag{15}
$$

**Elementwise nonlinearities.** For an elementwise operation ϕ, the delta method rule becomes

$$
\mathbf { u } _ { i } ^ { \mathrm { o u t } } \approx \phi ^ { \prime } ( \mathbf { h } _ { i } ^ { \mathrm { i n } } ) ^ { \odot ^ { 2 } } \odot \mathbf { u } _ { i } ^ { \mathrm { i n } } .\tag{16}
$$

For a gated operation $\mathbf { h } _ { i } ^ { \mathrm { o u t } } = \phi ( \mathbf { a } _ { i } ) \odot \mathbf { b } _ { i }$ , let $\mathbf { c } _ { i }$ denote the retained coordinate-wise covariance between its two inputs. Defining $\mathbf { A } _ { i } = \phi ^ { \prime } ( \mathbf { a } _ { i } ) \odot$ b<sub>i</sub> and $\mathbf { B } _ { i } = \phi ( \mathbf { a } _ { i } )$ , we obtain

$$
\begin{aligned} { \mathbf { u } _ { i } ^ { \mathrm { o u t } } } & { { } \approx \mathbf { A } _ { i } ^ { \odot ^ { 2 } } \odot \mathbf { u } _ { i } ^ { a , \mathrm { i n } } + \mathbf { B } _ { i } ^ { \odot ^ { 2 } } \odot \mathbf { u } _ { i } ^ { b , \mathrm { i n } } } \\ { } & { { } \quad + 2 \mathbf { A } _ { i } \odot \mathbf { B } _ { i } \odot \mathbf { c } _ { i } . } \\ \end{aligned}\tag{17}
$$

**Normalization.** We use $r , c \in \{ 1 , \ldots , D \}$ to index scalar channel components. Normalization couples these components through its normalization statistics. We account for this dependence by differentiating the complete normalization operation at the deterministic token. For LayerNorm [1], we define the channel mean and normalization scale as:

$$
m _ { i } = \frac { 1 } { D } \sum _ { c = 1 } ^ { D } h _ { i , c } ^ { \mathrm { i n } } ,\tag{18}
$$

$$
s _ { i } ^ { \mathrm { L N } } = \left( \frac { 1 } { D } \sum _ { c = 1 } ^ { D } ( h _ { i , c } ^ { \mathrm { i n } } - m _ { i } ) ^ { 2 } \right) ^ { 1 / 2 } .\tag{19}
$$

The normalized component is defined as:

$$
\xi _ { i , r } = \frac { h _ { i , r } ^ { \mathrm { i n } } - m _ { i } } { s _ { i } ^ { \mathrm { L N } } } ,\tag{20}
$$

and the LayerNorm operates as:

$$
h _ { i , r } ^ { \mathrm { o u t } } = \gamma _ { r } \xi _ { i , r } + \beta _ { r } ,\tag{21}
$$

where $\gamma , \beta \in \mathbb { R } ^ { D }$ are the pretrained affine parameters. The Jacobian $\mathbf { \dot { J } } _ { i } ^ { \mathrm { L N } } \in \mathbb { R } ^ { D \times D }$ has entries

$$
J _ { i ; r c } ^ { \mathrm { L N } } = \frac { \gamma _ { r } } { s _ { i } ^ { \mathrm { L N } } } \left( \mathbf { 1 } \{ r = c \} - \frac { 1 } { D } - \frac { \xi _ { i , r } \xi _ { i , c } } { D } \right) .\tag{22}
$$

Under the diagonal covariance closure, the output uncertainty is calculated as:

$$
u _ { i , r } ^ { \mathrm { o u t } } \approx \sum _ { c = 1 } ^ { D } \left( J _ { i ; r c } ^ { \mathrm { L N } } \right) ^ { 2 } u _ { i , c } ^ { \mathrm { i n } } .\tag{23}
$$

RMSNorm [65] omits channel centering and uses the scalar scale

$$
s _ { i } ^ { \mathrm { R M S } } = \left( \frac { 1 } { D } \sum _ { c = 1 } ^ { D } { h _ { i , c } ^ { \mathrm { i n } } } ^ { 2 } \right) ^ { 1 / 2 } .\tag{24}
$$

RMSNorm’s output and Jacobian entries are

$$
h _ { i , r } ^ { \mathrm { o u t } } = \gamma _ { r } \frac { h _ { i , r } ^ { \mathrm { i n } } } { s _ { i } ^ { \mathrm { R M S } } } ,\tag{25}
$$

$$
J _ { i ; r c } ^ { \mathrm { R M S } } = \frac { \gamma _ { r } } { s _ { i } ^ { \mathrm { R M S } } } \left( \mathbf { 1 } \{ r = c \} - \frac { h _ { i , r } ^ { \mathrm { i n } } h _ { i , c } ^ { \mathrm { i n } } } { D ( s _ { i } ^ { \mathrm { R M S } } ) ^ { 2 } } \right) .\tag{26}
$$

The corresponding uncertainty update is

$$
u _ { i , r } ^ { \mathrm { o u t } } \approx \sum _ { c = 1 } ^ { D } \left( J _ { i ; r c } ^ { \mathrm { R M S } } \right) ^ { 2 } u _ { i , c } ^ { \mathrm { i n } } .\tag{27}
$$

Note that for either normalization, we omit the cross-channel covariances.

**Attention.** For a single attention head of dimension $d _ { h }$ let $\mathbf { h } _ { i } ^ { Q , \mathrm { i n } } , \mathbf { h } _ { i } ^ { K , \mathrm { i n } } , \mathbf { h } _ { i } ^ { V , \mathrm { i n } } \stackrel { \mathcal { C } } { \in } \mathbb { R } ^ { d _ { h } }$ denote the deterministic query, key, and value projections [57]. Their channel-wise uncertainty vectors $\mathbf { u } _ { i } ^ { \check { Q } , \mathrm { i n } } , \mathbf { u } _ { i } ^ { K , \mathrm { i n } } , \mathbf { \check { u } } _ { i } ^ { V , \mathrm { i n } }$ are obtained using the linear propagation rule defined in Eq. (15). The attention logits and weights are calculated as:

$$
s _ { i j } = \frac { ( \mathbf { h } _ { i } ^ { Q , \operatorname { i n } ) ^ { \top } } \mathbf { h } _ { j } ^ { K , \operatorname { i n } } } { \sqrt { d _ { h } } } , \quad a _ { i j } = \frac { \operatorname { e x p } ( s _ { i j } ) } { \sum _ { m } \operatorname { e x p } ( s _ { i m } ) } .\tag{28}
$$

Using first-order propagation and omitting query-key covariance, the scalar logit variance is

$$
u _ { i , j } ^ { S } \approx \frac { 1 } { d _ { h } } \sum _ { r = 1 } ^ { d _ { h } } \Big [ ( h _ { j , r } ^ { K , \operatorname { i n } } ) ^ { 2 } u _ { i , r } ^ { Q , \operatorname { i n } } + ( h _ { i , r } ^ { Q , \operatorname { i n } } ) ^ { 2 } u _ { j , r } ^ { K , \operatorname { i n } } \Big ] .\tag{29}
$$

For the softmax operation, we firstly note that

$$
\frac { \partial a _ { i j } } { \partial s _ { i m } } = a _ { i j } ( \mathbf { 1 } \{ j = m \} - a _ { i m } ) .\tag{30}
$$

Under a diagonal covariance closure over the logits, the attention-weight variance becomes:

$$
u _ { i j } ^ { A } \approx \sum _ { m } \left[ a _ { i j } \left( \mathbf { 1 } \{ j = m \} - a _ { i m } \right) \right] ^ { 2 } u _ { i m } ^ { S } .\tag{31}
$$

The deterministic attention output at token position i is

$$
\mathbf { h } _ { i } ^ { \mathrm { o u t } } = \sum _ { j } a _ { i j } \mathbf { h } _ { j } ^ { V , \mathrm { i n } } .\tag{32}
$$

Its channel-wise uncertainty is approximated by

$$
u _ { i , r } ^ { \mathrm { o u t } } \approx \sum _ { j } \left[ a _ { i j } ^ { 2 } u _ { j , r } ^ { V , \mathrm { i n } } + u _ { i j } ^ { A } ( h _ { j , r } ^ { V , \mathrm { i n } } ) ^ { 2 } \right] .\tag{33}
$$

12

<!-- page 13 of 23 -->

**Residual connections.** Consider a residual update [22]:

$$
\mathbf { h } _ { i } ^ { \mathrm { o u t } } = \mathbf { h } _ { i } ^ { \mathrm { i n } } + \mathbf { r } _ { i } ,\tag{34}
$$

where $\mathbf { r } _ { i } \in \mathbb { R } ^ { D }$ is the deterministic residual branch output. Let $\mathbf { u } _ { i } ^ { R } \in \mathbb { R } _ { \geq 0 } ^ { D }$ denote its propagated uncertainty. Omitting covariance between the skip and residual branches, we use

$$
\mathbf { u } _ { i } ^ { \mathrm { o u t } } \approx \mathbf { u } _ { i } ^ { \mathrm { i n } } + \mathbf { u } _ { i } ^ { R } .\tag{35}
$$

**Classifier-free guidance.** For models with explicit conditional and unconditional branches for classifier-free guidance [23], the guided output with guidance scale $g$ is

$$
\mathbf { h } _ { \theta } ^ { \mathrm { c f g } } = g \mathbf { h } _ { \theta } ^ { \mathrm { c } } + ( 1 - g ) \mathbf { h } _ { \theta } ^ { \mathrm { u c } } .\tag{36}
$$

We propagate each branch’s uncertainties through the Transformer layers using the operations discussed in the above paragraph, and denote the resulting vectors as $\mathbf { u } _ { i } ^ { \mathrm { c } }$ and $\mathbf { u } _ { i } ^ { \mathrm { u c } }$ respectively.

Here, both branches receive the same candidates. Their responses are therefore dependent, and we retain the covariance between corresponding coordinates. At the uncertainty initialization boundary layer, the scalar covariance for channel r of token i is estimated as

$$
\begin{aligned} { c _ { i , r } = \frac { 1 } { K - 1 } \sum _ { k = 1 } ^ { K } } & { { } \left( h _ { i , r } ^ { \operatorname { c } , ( k ) } - \frac { 1 } { K } \sum _ { m = 1 } ^ { K } h _ { i , r } ^ { \operatorname { c } , ( m ) } \right) } \\ { } & { { } \times \left( h _ { i , r } ^ { \operatorname { u c } , ( k ) } - \frac { 1 } { K } \sum _ { m = 1 } ^ { K } h _ { i , r } ^ { \operatorname { u c } , ( m ) } \right) . } \\ \end{aligned}\tag{37}
$$

Each component of $\mathbf { c } _ { i }$ measures covariance between the same token position and channel in the two branches. $\mathbf { A } \mathbf { p } -$ plying the local linearization to both branches gives

$$
\mathbf { c } _ { i } ^ { \prime } \approx \sum _ { j } ( \mathbf { J } _ { i j } ^ { \mathrm { c } } \odot \mathbf { J } _ { i j } ^ { \mathrm { u c } } ) \mathbf { c } _ { j } ,\tag{38}
$$

where

$$
\mathbf { J } _ { i j } ^ { a } : = \left. \frac { \partial f _ { i } } { \partial \mathbf { h } _ { j } } \right| _ { ( \mathbf { h } _ { 1 } , \ldots , \mathbf { h } _ { N } ) = ( \mathbf { h } _ { 1 } ^ { a } , \ldots , \mathbf { h } _ { N } ^ { a } ) } , \quad a \in \{ \mathrm { c } , \mathrm { u c } \} .\tag{39}
$$

Here, cross-coordinate covariance terms are omitted. We then also propagate the covariance term by iteratively applying Eq. (38) through the Transformer layers. Applying the uncertainty propagation for the linear combination in Eq. (36) gives:

$$
\mathbf { u } _ { i } ^ { \mathrm { c f g } } = g ^ { 2 } \mathbf { u } _ { i } ^ { \mathrm { c } } + ( 1 - g ) ^ { 2 } \mathbf { u } _ { i } ^ { \mathrm { u c } } + 2 g ( 1 - g ) \mathbf { c } _ { i } ^ { \prime } .\tag{40}
$$

Note that we retain the covariance in classifier-free guidance to capture the cancellation of positively correlated branch fluctuations when $g > 1$ , requiring only one additional scalar per coordinate. In contrast, within attention and residual operations, we use the covariance closures to limit dependencytracking complexity.

## B. Analysis of refinement update rule

**Connection to score distillation.** We provide a supporting analysis of the refinement correction, first relating it to score distillation and then interpreting its mean direction under an ideal-score assumption. The refinement described in Eq. (13) admits an equivalent noise residual form. For the linear flow matching path, the noise prediction associated with the velocity field is defined as:

$$
\begin{array} { r } { \hat { \epsilon } _ { \theta } ( \mathbf { x } _ { \sigma } , \sigma , \mathbf { y } ) = \mathbf { x } _ { \sigma } + ( 1 - \sigma ) v _ { \theta } ( \mathbf { x } _ { \sigma } , \sigma , \mathbf { y } ) . } \end{array}\tag{41}
$$

Combining Eqs. (6), (8), and (41) gives the algebraic identity

$$
\hat { \mathbf { x } } _ { 0 } ^ { \mathrm { r e f } } - \hat { \mathbf { x } } _ { 0 } = - \frac { \sigma } { 1 - \sigma } ( \hat { \mathbf { \epsilon } } _ { \theta } ( \tilde { \mathbf { x } } _ { \sigma } , \sigma , \mathbf { y } ) - \mathbf { \epsilon } ) .\tag{42}
$$

The latent update can therefore be written as:

$$
\begin{array} { r } { \mathbf { x } _ { \sigma } ^ { \prime } = \mathbf { x } _ { \sigma } - \sigma \mathbf { M } _ { \sigma } \odot ( \hat { \mathbf { \epsilon } } _ { \theta } ( \tilde { \mathbf { x } } _ { \sigma } , \sigma , \mathbf { y } ) - \mathbf { \epsilon } ) . } \end{array}\tag{43}
$$

Eq. (43) expresses refinement as a masked update driven by the noise residual used in score distillation sampling [45].

**Interpretation of the refinement direction.** To interpret the mean correction, fix a noise level $\sigma \in ( 0 , 1 )$ and conditioning input $\mathbf { y } .$ Let $p _ { 0 } ( \mathbf { x } _ { 0 } \mid \mathbf { y } )$ denote the target clean latent density. Its noisy marginal is obtained by applying the same linear flow matching perturbation process:

$$
p _ { \sigma } ( \mathbf { z } \mid \mathbf { y } ) : = \int \mathcal { N } ( \mathbf { z } ; ( 1 - \sigma ) \mathbf { x } _ { 0 } , \sigma ^ { 2 } \mathbf { I } ) p _ { 0 } ( \mathbf { x } _ { 0 } \mid \mathbf { y } ) \mathop { { d } \mathbf { x } _ { 0 } } .\tag{44}
$$

Equivalently, $p _ { \sigma } ( \cdot \mid \mathbf { y } )$ is the density of $( 1 - \sigma ) \mathbf { x } _ { 0 } + \sigma \mathbf { \epsilon } ,$ where $\mathbf { x } _ { 0 }   \sim   p _ { 0 } ( \cdot | \mathbf { y } )$ and $\boldsymbol { \epsilon } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ are independent. For the clean latent estimate $\hat { \mathbf { x } } _ { 0 }$ , the proposal re-noising distribution is given by:

$$
q _ { \sigma } ( \mathbf { z } \mid \hat { \mathbf { x } } _ { 0 } ) = \mathcal { N } ( \mathbf { z } ; ( 1 - \sigma ) \hat { \mathbf { x } } _ { 0 } , \sigma ^ { 2 } \mathbf { I } ) .\tag{45}
$$

We analyze the following fixed-noise level objective for the current clean latent estimate:

$$
\begin{aligned} { D _ { \sigma } ( \hat { \mathbf { x } } _ { 0 } ) } & { { } = \operatorname { K L } ( q _ { \sigma } ( \cdot \mid \hat { \mathbf { x } } _ { 0 } ) \mathbin \Vert p _ { \sigma } ( \cdot \mid \mathbf { y } ) ) } \\ { } & { { } = \mathbb { E } _ { \mathbf { z } \sim q _ { \sigma } ( \cdot \mid \hat { \mathbf { x } } _ { 0 } ) } \left[ \operatorname { l o g } \frac { q _ { \sigma } ( \mathbf { z } \mid \hat { \mathbf { x } } _ { 0 } ) } { p _ { \sigma } ( \mathbf { z } \mid \mathbf { y } ) } \right] . } \\ \end{aligned}\tag{46}
$$

At fixed $\sigma ,$ reducing this KL divergence increases the expected target log density of re-noised samples around $\hat { \bf x } _ { 0 } ,$

**Assumptions.** The following assumptions define the scope of this supporting analysis. We consider a fixed noise level $0 < \sigma < 1$ . Let $\mathcal { I }$ contain the current latent, clean latent estimate, conditioning input, statistical candidates, and binary mask $\mathbf { M } _ { \sigma }$ . These quantities are fixed conditional on I.

13

<!-- page 14 of 23 -->

(A1) Independent correction noise. The refinement proposal uses noise satisfying $\boldsymbol { \epsilon } \mid \mathcal { I } \sim \mathcal { N } ( \mathbf { 0 } , \mathbf { I } )$ . In particular, the mask is determined before this noise is drawn.

(A2) Ideal-score compatibility. The noise prediction associated with the velocity field satisfies

$$
\begin{array} { r } { \hat { \epsilon } _ { \theta } ( \mathbf { z } , \sigma , \mathbf { y } ) = - \sigma \nabla _ { \mathbf { z } } \log p _ { \sigma } ( \mathbf { z } \mid \mathbf { y } ) . } \end{array}\tag{47}
$$

(A3) Regularity. The KL divergence is finite and differentiable with respect to its clean latent estimate, and differentiation can be interchanged with expectation. The score and refinement correction are conditionally integrable.

We define the stochastic clean correction as $\mathbf { \Delta } _ { \sigma } = \hat { \mathbf { x } } _ { 0 } ^ { \mathrm { r e f } } -$ $\hat { \mathbf { x } } _ { 0 }$ . All gradients of $D _ { \sigma }$ below are taken with respect to $\hat { \mathbf { x } } _ { 0 }$

**Proposition 1** (Expected refinement direction). Under assumptions $( A I ) - ( A 3 ) ,$ the conditional mean of the refinement correction satisfies

$$
\mathbb { E } [ \mathbf { \Delta } _ { \sigma } \mid \mathcal { I } ] = - \frac { \sigma ^ { 2 } } { ( 1 - \sigma ) ^ { 2 } } \nabla D _ { \sigma } ( \hat { \mathbf { x } } _ { 0 } ) .\tag{48}
$$

Since $\mathbf { M } _ { \sigma } \: i s$ fixed conditional on $\mathcal { I } ,$ the masked correction satisfies

$$
\mathbb { E } \left[ \mathbf { M } _ { \sigma } \odot \mathbf { \Delta } _ { \sigma } \operatorname { | } \mathcal { I } \right] = - \frac { \sigma ^ { 2 } } { ( 1 - \sigma ) ^ { 2 } } \mathbf { M } _ { \sigma } \odot \nabla D _ { \sigma } ( \hat { \mathbf { x } } _ { 0 } ) .\tag{49}
$$

Thus, the expected correction is proportional to the negative gradient of the fixed-noise level KL divergence on the selected regions.

Proof. The re-noised proposal follows $q _ { \sigma } ( \cdot ; \hat { \mathbf { x } } _ { 0 } ) = \mathcal { N } ( ( 1 -$ $\sigma ) \hat { \mathbf { x } } _ { 0 } , \sigma ^ { 2 } \mathbf { I } )$ . Since its covariance is fixed, its entropy is independent of $\hat { \mathbf { x } } _ { 0 }$ . Using the reparameterization $\tilde { \bf x } _ { \sigma } \; = \;$ $( 1 - \sigma ) \hat { \mathbf { x } } _ { 0 } + \sigma \pmb { \epsilon } ,$ assumptions $( \mathrm { A } 1 ) - ( \mathrm { A } 3 )$ give:

$$
\begin{aligned} { \nabla D _ { \sigma } ( \hat { \mathbf { x } } _ { 0 } ) } & { { } = - ( 1 - \sigma ) \mathbb { E } \left[ \left. \nabla _ { \mathbf { z } } \operatorname { l o g } p _ { \sigma } ( \mathbf { z } \mid \mathbf { y } ) \right| _ { \mathbf { z } = \tilde { \mathbf { x } } _ { \sigma } } \big | \mathcal { I } \right] } \\ { } & { { } = \frac { 1 - \sigma } { \sigma } \mathbb { E } \left[ \hat { \mathbf { \epsilon } } _ { \theta } ( \tilde { \mathbf { x } } _ { \sigma } , \sigma , \mathbf { y } ) - \mathbf { \epsilon } \left| \right. \mathcal { I } \right] . \quad ( 3 } \\ \end{aligned}\tag{50}
$$

The second equality follows from ideal-score compatibility and $\mathbb { E } [ \boldsymbol { \epsilon } \mid \mathcal { I } ] = \mathbf { 0 }$ . By Eq. (42),

$$
\mathbf { \Delta } _ { \sigma } = - \frac { \sigma } { 1 - \sigma } ( \hat { \epsilon } _ { \theta } ( \tilde { \mathbf { x } } _ { \sigma } , \sigma , \mathbf { y } ) - \mathbf { \epsilon } ) .\tag{51}
$$

Taking conditional expectations and substituting Eq. (50) proves Eq. (48). Finally, since the mask is fixed conditional on I,

$$
\mathbb { E } \left[ \mathbf { M } _ { \sigma } \odot \mathbf { \Delta } _ { \sigma } \operatorname { | } \mathcal { I } \right] = \mathbf { M } _ { \sigma } \odot \mathbb { E } \left[ \mathbf { \Delta } _ { \sigma } \mid \mathcal { I } \right] ,\tag{52}
$$

which establishes Eq. (49).

Under the ideal-score assumption, the expected refinement correction is proportional to the negative gradient of the fixed-noise level KL divergence on the selected regions, providing a gradient-based justification of the uncertaintyguided refinement.

## C. Implementation details

## C.1. Uncertainty analysis

For uncertainty map visualization, we generate images using pretrained Stable Diffusion 3 Medium [13] with the following prompt template: “A front-facing close-up of a flat white sign displaying exactly ‘[TEXT]’ in large, bold, black uppercase sans-serif lettering, centered on one line. The sign fills the image. Plain white background, even lighting, no perspective distortion, no decorations, and no other text.” For ProbFormer, we use $K = 4$ candidates and initialize uncertainty after the first 25% of Transformer blocks. We independently normalize each map to $s \in [ 0 , 1 ]$ and apply the logarithmic display mapping $\log ( 1 + 1 0 s ) / \log ( 1 1 )$

## C.2. Image refinement

**Experimental setup.** We evaluate image refinement using Stable Diffusion 3 Medium [13] on OAO-AttackBench [60] and the WHOOPS! [4] benchmark. For a Transformer with L blocks, the boundary fraction $\beta$ specifies initialization after block $b = \lfloor \beta L \rfloor$ On OAO-AttackBench, we use $\beta = 0 . 2 5$ and selection fraction $\rho = 0 . 4 ,$ and on WHOOPS!, the corresponding values are $\beta = 0 . 1$ and $\rho = 0 . 2$ , respectively. For uncertainty initialization, we use $K = 4$ perturbed candi dates via Eq. (9). Refinement is then applied during the first 10% of sampling steps.

**Metrics.** On OAO-AttackBench, graph-based evaluation [60] separately queries the target object, its requested attribute, and their binding. The object and attribute correspond to vertices, while their association corresponds to an edge. A query is considered satisfied when its VQAS-core [36] is strictly greater than 0.5. Let $o , a ,$ and e denote the binary object, attribute, and binding outcomes, respectively. VE HR averages all three outcomes as $( o + a + e ) / 3$ V-C HR applies cascading evaluation to the vertices as $( o + o a ) / 2$ , so the attribute contributes only when the target object is also detected. VE-C HR additionally applies this requirement to the binding as $( o + o a + o a e ) / 3 .$ . On the WHOOPS! benchmark, we report prompt-referenced CHAIR-I, CHAIR-S, and object recall using the object vocabulary and synonym handling of CHAIR [47]. We first generate a descriptive caption for each image and identify the objects mentioned in it. CHAIR-I measures the fraction of these object mentions that are absent from the prompt, while CHAIR-S measures the fraction of captions containing at least one such mention. Recall measures the fraction of distinct objects specified in the prompt that also appear in the image captions.

## C.3. Video refinement

We evaluate video refinement using the pretrained Wan2.2- T2V-A14B [58] with 40 sampling steps on Dynamic-

14

<!-- page 15 of 23 -->

bench [26]. Each video contains 81 frames at 832 × 480 resolution and is encoded at 16 frames per second. We use $K   =   4$ , boundary fraction $\beta   =   0 . 2 5$ , and selection fraction $\rho = 0 . 2$ . As in image refinement, we apply refinement during the first 10% of sampling updates.

## C.4. Image diversification

For image diversification, we use the pretrained FLUX.1- dev [33] with prompts sampled from the GenEval [19] benchmark. For each prompt, we generate eight images at $5 1 2 \times 5 1 2$ resolution using 28 sampling steps. For Prob-Former, we use $K = 4$ and initialize uncertainty after the 5th Transformer block $( b   =   5 ,   \beta   =   0 . 1 )$ . We sample intermediate tokens at the 29th Transformer block (d = 29) during sampling steps 2–4, using sampling strength α = 15 in Eq. (14).

## D. Additional qualitative results

## D.1. Image refinement

Figures 8 and 9 present additional image-refinement comparisons using the pretrained Stable Diffusion 3 [13]. Compared with the baselines, ProbFormer better combines object identities with the unusual shapes, materials, and patterns specified in the prompts.

## D.2. Video refinement

We visualize additional video refinement results generated using the pretrained Wan2.2-T2V-A14B [58] in Figures 10, 11, and 12. Our method better captures the specified actions and their temporal relationship, including object collisions and coordinated movements.

## D.3. Image diversification

Figures 13 and 14 provide additional qualitative comparisons of image diversification. Each image is generated using the pretrained FLUX.1-dev [33]. Our method produces varied object appearances and scene arrangements while retaining rich visual details, showing greater variation and high quality than the baselines in these examples.

## D.4. Ablation study

We show additional ablation study results in Figure 15. Specifically, we show the effectiveness of uncertainty initialization and propagation. Our method better combines the requested object identities and attributes, supporting the usefulness of the proposed uncertainty initialization and propagation mechanism.

## E. Limitations

Our method relies on the representations and capabilities of the pretrained Transformers. Its effectiveness may therefore be limited when the underlying model is inadequately

trained or produces poor predictions. Although propagated uncertainty can served as an auxiliary signal, it cannot fully compensate for missing capabilities or systematic errors in the pretrained model.

## F. Societal impacts

Our method can support visual content creation for applications such as entertainment, advertising, and design by improving image and video generation and enabling exploration of diverse visual alternatives. However, it may also inherit biases and harmful generation capabilities from the pretrained models.

15

<!-- page 16 of 23 -->

![Image block](doc:8f1412b/tier:basic/page:16/block:1)

“Hexagon-shaped Mercury”

Figure 8. Additional qualitative comparisons of image refinement using Stable Diffusion 3 [13]. We compare our method against the original Stable Diffusion 3 [13], IR-Guidance [60], BayesDiff [31], and Jazbec et al. [27]. Our method produces results that more faithfully reflect the attributes specified in the text prompts.

16

<!-- page 17 of 23 -->

Base (SD3)

IR-Guidance

BayesDiff

Jazbec et al.

ProbFormer (Ours)

![Image block](doc:8f1412b/tier:basic/page:17/block:6)

“Angkor Wat made of jelly”

Figure 9. Additional qualitative comparisons of image refinement using Stable Diffusion 3 [13]. We compare our method against the original Stable Diffusion 3 [13], IR-Guidance [60], BayesDiff [31], and Jazbec et al. [27]. Our method produces results that more faithfully reflect the attributes specified in the text prompts.

17

<!-- page 18 of 23 -->

![Image block](doc:8f1412b/tier:basic/page:18/block:1)

“A red billiard ball rolls across a table, collides with a stationary blue ball, and the blue ball rolls away. A continuous shot from a fixed camera.”

![Image block](doc:8f1412b/tier:basic/page:18/block:3)

“A pristine snowbank collapses, triggering a small avalanche where clumps of snow break apart into powder as they slide.”

Figure 10. **Additional qualitative comparisons of video refinement using the pretrained Wan2.2-T2V-A14B [58].** We compare ProbFormer against the original Wan [58], CFG-Zero\* [14], FlowMo [49], and P&P [26]. Frames are arranged chronologically from left to right. **(Top)** Our method depicts the red ball approaching and contacting the stationary blue ball, followed by their separation with the blue ball rolling away and the red ball rebounding. This sequence more clearly captures the requested collision and its resulting motion. **(Bottom)** ProbFormer shows the snowbank breaking into smaller clumps that move downslope and disperse into powder. In contrast, Wan and FlowMo show abrupt changes in the snowbank geometry, CFG-Zero\* depicts large rocks moving upward rather than a downslope collapse, and P&P fails to clearly depict the collapse and fragmentation of the large blocks.

18

<!-- page 19 of 23 -->

![Image block](doc:8f1412b/tier:basic/page:19/block:1)

“A synchronized swimming team emerges from the water in a pyramid formation, holding the pose before sinking back down.”

Figure 11. Additional qualitative comparisons of video refinement using the pretrained Wan2.2-T2V-A14B [58]. We compare ProbFormer against original Wan [58], CFG-Zero\* [14], FlowMo [49], and P&P [26]. Frames are arranged chronologically from left to right. (Top) Our method depicts the cat pawing at the suspended ball, following its movement, and reaching toward it again as it swings. Base and FlowMo exhibit mismatches between the cat’s gaze and the ball’s position, while P&P shows reaching motions without clearly conveying the resulting pendulum swing. CFG-Zero\* does not reproduce the requested suspended-ball interaction. (Bottom) The proposed method shows the swimmers rising together into a triangular supporting formation, with the central swimmer emerging above the group and maintaining the elevated pose. The baselines instead depict a less structured lift or an unstable formation that does not clearly preserve the requested pyramid structure.

19

<!-- page 20 of 23 -->

![Image block](doc:8f1412b/tier:basic/page:20/block:1)

“A marshmallow is roasted over a fire, the outer skin bubbling, browning, and eventually catching a small blue flame.”

Figure 12. **Additional qualitative comparisons of video refinement using the pretrained Wan2.2-T2V-A14B [58].** We compare ProbFormer against original Wan [58], CFG-Zero\* [14], FlowMo [49], and P&P [26]. Frames are arranged chronologically from left to right. **(Top)** Our method keeps the wrecking ball visible as it strikes the glass facade and produces a cascade of reflective fragments around the impact region. The sequence more clearly connects the ball’s motion to the subsequent glass breakage. **(Bottom)** Our method depicts changes in the marshmallow’s surface during roasting, followed by the appearance of a small blue flame. Base and FlowMo show less visible progression in surface appearance and irregular flame shapes, while CFG-Zero\* shows a blue flame from the beginning. P&P produces larger flames that obscure the marshmallow and make the roasting process less apparent.

20

<!-- page 21 of 23 -->

“a photo of a bench and a vase”

![Image block](doc:8f1412b/tier:basic/page:21/block:2)

Figure 13. Additional qualitative comparisons of image diversification using the pretrained FLUX.1-dev [33]. We compare ProbFormer against FLUX [33], Particle guidance [10], BayesDiff [31], SPELL [30], CNO [29], Bhat et al. [3], Group inference [43], and DAVE [32]. (Left) Our method generates varied refrigerator views and scene arrangements with detailed interiors and surrounding objects. (Right) The proposed method produces diverse plant arrangements, vase appearances, and settings while retaining both objects.

21

<!-- page 22 of 23 -->

![Image block](doc:8f1412b/tier:basic/page:22/block:1)

Figure 14. Additional qualitative comparisons of image diversification using the pretrained FLUX.1-dev [33]. We compare ProbFormer against FLUX [33], Particle guidance [10], BayesDiff [31], SPELL [30], CNO [29], Bhat et al. [3], Group inference [43], and DAVE [32]. Our method generates diverse images with rich visual details while maintaining prompt adherence, whereas the baselines sometimes produce images that fail to satisfy the prompts (Red bounding boxes).

![Image block](doc:8f1412b/tier:basic/page:22/block:2)

“a photo of a hair drier”

22

<!-- page 23 of 23 -->

“Pyramids of Giza made of lava”

![Image block](doc:8f1412b/tier:basic/page:23/block:2)

“Mona-Lisa-style dragon”

Constant Init.

Boundary

![Image block](doc:8f1412b/tier:basic/page:23/block:6)

Empirical

![Image block](doc:8f1412b/tier:basic/page:23/block:8)

ProbFormer (Ours)

Constant Init.

Boundary

Empirical

![Image block](doc:8f1412b/tier:basic/page:23/block:13)

ProbFormer (Ours)

“Cylinder-shaped Mercury”

![Image block](doc:8f1412b/tier:basic/page:23/block:16)

![Image block](doc:8f1412b/tier:basic/page:23/block:17)

Figure 15. Additional qualitative ablation results using the pretrained Stable Diffusion 3 [13]. We compare the proposed method with Constant Initialization, Boundary Uncertainty, and Empirical Output. Our method better combines the requested shapes and styles with the target object identities, illustrating the contribution of uncertainty initialization and propagation.

23