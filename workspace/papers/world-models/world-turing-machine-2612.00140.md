<!-- page 1 of 20 -->

arXiv:2612.00140v1 [cs.CV] 30 Nov 2026

# World Turing Machine: Learning Read–Write Memory for 3D Worlds

**Mingrui Wu**<sup>1</sup> **Zhaozhi Wang**<sup>1</sup> **Shiping Fu**<sup>1</sup>

**Kaicheng Yu**<sup>2</sup> **Qixiang Ye**<sup>1</sup> **Tong Zhang**<sup>1,∗</sup>

<sup>1</sup>University of Chinese Academy of Sciences <sup>2</sup>Westlake University ∗Corresponding author

![Image block](doc:a371e6f/tier:basic/page:1/block:6)

Figure 1. World Turing Machine (WTM). The Writer incorporates each observation into memory by updating Address and Content with geometric and visual evidence, respectively. The Reader queries the memory to predict visual features at arbitrary viewpoints. The same interface naturally supports inverse matching by evaluating predictions over candidate poses.

## Abstract

Spatial world modeling requires collecting evidence across viewpoints and maintaining it in a persistent state for pre-dictions at unobserved views. However, organizing and accessing such accumulated information over time remains a central challenge. In this study, we introduce the **World Turing Machine (WTM)**, which addresses this through learned read–write computation over an Address–Content memory. This memory evolves with observations, while the learned read–write operations remain fixed at inference. Before each write, the Reader predicts incoming visual features from the current memory and the condition. The Writer reuses the Reader’s access weights to correct Content with prediction residuals and update Address with observation-derived geometric evidence. Local and global predictive objectives train acquisition, retention, and inference across viewpoints without directly supervising memory. The same Reader supports forward predic-

tion at unvisited poses and inverse pose matching against target-frame features, without an additional localization head. On ScanNet, **WTM** outperforms evaluated novelview synthesis and feed-forward 3D reconstruction baselines in held-out feature prediction. With a simple search over candidate poses, WTM achieves **68.5%** success on ViewSuite tasks without task-specific policy training, surpassing ViewAgent by **+15.9** percentage points, with lower computation and latency. Analyses reveal emergent spatial organization during online memory formation and show that the learned read–write mechanism generalizes across 3D environments. Project page: [https://mingrui-wu.github.io/worldtm/](https://mingrui-wu.github.io/worldtm/)

## 1. Introduction

Spatial world modeling aims to maintain an internal state of an environment from visual observations and use it to predict representations under arbitrary viewpoints. As each

1

<!-- page 2 of 20 -->

observation reveals only part of the environment, the state must retain earlier evidence and incorporate new observations as they arrive. The central challenge lies in learning to organize, access, and revise the evolving state so that it remains useful for future queries. Neural Turing Machines (NTMs) [17, 18] provide a natural abstraction to address this challenge: an explicit Address–Content memory manipulated through learned read and write operations.

We adapt this abstraction for spatial world modeling in two ways. First, we make the memory’s Address an evolving scene-specific state, rather than a fixed indexing space. The Address is revised by geometric evidence accumulated across observations at inference, allowing memory organization to adapt to the underlying spatial structure of the scene. Second, we tie memory access and revision through latent view prediction, so that the same learned access mechanism governs both querying the current world state and incorporating newly observed evidence.

Building on these principles, we introduce the World Turing Machine (WTM), illustrated in Fig. 1, a neural architecture with jointly trained Reader and Writer to construct, revise, and query an evolving world memory. WTM maintains a fixed-capacity Address–Content memory composed of slots, each containing a pair of vectors: Content stores latent evidence, while Address organizes how that evidence is accessed. At test time, all learnable parameters of WTM remain frozen, and no gradient-based or per-scene parameter optimization is performed. Instead, adaptation to each scene occurs solely through its scene-specific Address–Content memory, which is initialized upon entering the scene and updated by the Writer as new observations arrive. Rather than simply storing observations under their viewpoints for retrieval, WTM integrates complementary evidence across viewpoints into a shared scene state that supports queries beyond visited viewpoints.

Before each write, the Reader first predicts features corresponding to the observation’s camera pose from the memory. The Writer then follows a prediction-guided mechanism, reusing the Reader’s access weights to route prediction residuals into Content corrections and geometric evidence into Address adaptations. The same Reader supports both forward feature prediction at arbitrary poses and inverse viewpoint matching through search over candidate poses, without a localization head.

An effective write must make new evidence useful across viewpoints while preserving earlier knowledge. Yet the memory state has no direct supervision. We therefore jointly train the Reader and Writer through **local** and **global** predictions from updated memory. Local queries at neighboring poses encourage new evidence to support nearby viewpoint changes; global queries at previously visited and unvisited poses encourage retention and prediction from accumulated observations.

On ScanNet [13], the pose-conditioned **WTM** predicts held-out visual features given sparse observations, outperforming the evaluated novel-view synthesis, structure-frommotion, and feed-forward 3D reconstruction baselines. For spatial decision-making, we evaluate WTM on ViewSuite IVP, where an agent seeks to localize a target view in 6-DoF space [44]. WTM achieves **56.8%** success via inverse view matching over candidate poses without task-specific policy training, compared with 47.8% for the task-trained ViewAgent. Across all ViewSuite tasks, WTM reaches an average score of **68.5%**, **15.9** percentage points above ViewAgent. Further analyses show that learned memory routing develops a clear spatial organization and that WTM transfers to other datasets. The same read–write architecture also extends to pose–time queries in dynamic scenes.

The main contributions of this study include:

**(i) World Turing Machine.** We introduce a neural read– write architecture that maintains a persistent world memory, where predictive reads guide residual Content correction and geometric Address adaptation during inference.

**(ii) Learning persistent world memory.** We introduce local and global predictive objectives that train memory acquisition, retention, and prediction without direct supervision of its internal state.

**(iii) World memory for spatial decision making.** We show that the same Reader supports both forward view pre-diction and inverse viewpoint matching, enabling spatial decision making through search over candidate poses without task-specific policy training.

## 2. Related Work

**3D Reconstruction and View Prediction.** This encompasses geometric reconstruction and novel-view synthesis. SfM and SLAM methods [10, 14] recover camera poses and geometric scene models, while learned systems, such as DUSt3R and VGGT [42, 43, 46], infer scene structure and cameras from input images. Novel view synthesis has similarly moved toward feed-forward prediction from sparse observations, spanning generalizable NeRFs, Gaussian-splatting methods, and Transformer-based formulations [11, 12, 22, 49]. In a different way, WTM predicts visual embeddings, providing a shared feature memory for scene prediction and view matching rather than directly targeting dense geometry or RGB appearance.

**World Models and Persistent Scene Memory.** These models learn predictive representations for inference and control. The JEPA family [2, 3, 26] realizes this through target prediction directly in latent space. For 3D scenes, GQN [15] conditions novel-view generation on an aggregated scene representation, while CUT3R [45] maintains a recurrent state for geometry predictions. Recently,

2

<!-- page 3 of 20 -->

![Image block](doc:a371e6f/tier:basic/page:3/block:1)

Figure 2. WTM diagram. At step $t ,$ when the observation $I _ { t }$ arrives, the Reader first queries $\mathcal { M } _ { t }$ under condition $\xi _ { t }$ and predicts target features $\hat { \pmb { Y } } _ { t }$ . The Writer then uses the observation at time t and routing weights from the Reader to revise the memory into $\mathcal { M } _ { t + 1 }$

Spa3R [20] learns a compact spatial representation by pre-dicting feature fields at unseen viewpoints, and neural map methods [16, 30, 50] combine prediction with spatial memory. SCR (scene coordinate regression) methods [21, 38], including ACE and ACE-G [8, 9], construct scene-specific representations for visual localization but still require perscene optimization. More recent approaches, such as LaCT [53] and FSM [24], explore online state update for scene representation. Theory of Space [52] and View-Suite [44] further examine the use of acquired evidence for cross-view reasoning. WTM differs in the predictionguided writing mechanism: the memory access predicting an observation also guides how its evidence is incorporated.

**Neural Memory and Learned Updates.** Neural Turing Machines [17] learn differentiable read and write operations over explicit memory. D-NTM [18] further separates learned address vectors from writable content. Token Turing Machines [34] extend bounded-memory read– write computation to sequential visual processing, while ViTTM [19] adapts token-based memory computation to Vision Transformers. Fast-weight associative models offer a complementary formulation, using delta-rule updates to correct stored key–value associations [35, 47]. Testtime training [40] updates a model using a self-supervised objective on test inputs. These methods typically update key–value or Address–Content associations derived from the current sequential token input. WTM instead revises its Address with geometric evidence, organizing persistent visual Content for spatial queries, thus coupling such learned memory operations to the 3D world.

## 3. Methodology

We introduce the World Turing Machine (WTM) to maintain a compact world representation from partial observations (Fig. 2). We first outline its components, then describe the read–write mechanisms and training objectives.

## 3.1. Preliminaries: Model and Observations

**Model overview.** Building on the read–write memory abstraction of Neural Turing Machines (NTMs), WTM combines a persistent memory state with two learnable modules:

• **Persistent World Memory** maintains a compact state $\mathcal { M } _ { t } \; = \; ( A _ { t } , C _ { t } )$ before step t, where Address $A _ { t }$ describes how stored information is accessed and Content $C _ { t }$ retains accumulated visual information.

• **Reader** learns to query $\mathcal { M } _ { t }$ under a condition $\xi _ { q }$ and pre-dict visual features $\widehat { Y } _ { q } ,$

• **Writer** learns to incorporate incoming features $Y _ { t }$ and condition $\xi _ { t }$ by updating $A _ { t }$ and $C _ { t } ,$ producing $\mathcal { M } _ { t + 1 } =$ $( \boldsymbol { A } _ { t + 1 } , \boldsymbol { C } _ { t + 1 } )$ while retaining useful past information.

Here, t and $q$ index steps and queries, respectively. Together, these components form a continual prediction– guided updating process, with each write updating the memory available to subsequent reads.

**Shared feature space.** To connect memory updates with view prediction, the Writer’s visual evidence $Y _ { t }$ and the Reader’s output $\widehat { Y } _ { q }$ use the same feature space. For an image $I _ { t }$ acquired under condition $\xi _ { t }$ , a frozen teacher encoder Φ, DINOv2 [29], produces

$$
\mathbf { Y } _ { t } = \Phi ( \pmb { I } _ { t } ) \in \mathbb { R } ^ { N \times d _ { y } } ,\tag{1}
$$

where $N$ is the number of patch tokens in an image and $d _ { y }$

3

<!-- page 4 of 20 -->

is their feature dimension. Our primary setting uses camera pose as the condition, $\xi _ { t } = P _ { t }$

## 3.2. Persistent World Memory

To implement the memory state $\mathcal { M } _ { t } \; = \; ( A _ { t } , C _ { t } )$ within a fixed memory budget, we organize Address and Content into L persistent Address–Content slots, as

$$
\mathcal { M } _ { t } = ( \mathbf { A } _ { t } , \mathbf { C } _ { t } ) = \{ ( \mathbf { A } _ { t } [ l ] , \mathbf { C } _ { t } [ l ] ) \} _ { l = 1 } ^ { L } ,\tag{2}
$$

where $\boldsymbol { A } _ { t } \in \mathbb { R } ^ { L \times d _ { A } }$ contains descriptors for accessing the stored information, and $C _ { t } \in \mathbb { R } ^ { L \times d _ { C } }$ contains the accumulated visual content. We use $A _ { t } [ l ]$ and $C _ { t } [ l ]$ to denote the l-th slot. This separation allows WTM to adapt both how information is accessed and what information is retained. At the start of each episode, Address is initialized from fixed orthogonal codes and Content to zero. The Writer then updates both states as observations arrive.

## 3.3. Reader

To retrieve visual information under a query condition $\xi _ { q } ,$ the Reader takes memory $\mathcal { M } _ { t }$ and $\xi _ { q }$ as input and predicts

$$
\widehat { \mathbf { Y } } _ { q } = \mathcal { R } _ { \theta _ { R } } ( \mathcal { M } _ { t } , \xi _ { q } ) ,\tag{3}
$$

where $\theta _ { R }$ denotes learned Reader parameters and $\widehat { Y } _ { q } \in$ $\mathbb { R } ^ { N \times d _ { y } }$ . Reading requires no image at the query condition and leaves memory unchanged. The Reader starts from a learned grid $Q _ { 0 } \; \in \; \mathbb { R } ^ { N \times d }$ , one token per patch. A decoder [41] processes these tokens through self-attention, memory cross-attention, and an FFN in each block.

To query the memory at the target view, a condition encoder produces $e _ { q }   =   \psi _ { \mathrm { c o n d } } ( \xi _ { q } )$ , which modulates each block through AdaLN [31]. Memory cross-attention (Fig. 3) then retrieves information using both access descriptors and stored features. For query states $\boldsymbol { H } \in \mathbb { R } ^ { N }$ ×d entering a cross-attention layer, we form

$$
\begin{aligned} { } & { { } { { Q } ^ { A } } = \mathbf { H } \mathbf { W } _ { Q } ^ { A } , } & { } & { { } { { K } ^ { A } } = { { \mathbf { A } } _ { t } } \mathbf { W } _ { K } ^ { A } , } \\ { } & { { } { { Q } ^ { C } } = \mathbf { H } \mathbf { W } _ { Q } ^ { C } , } & { } & { { } { { K } ^ { C } } = { { \mathbf { C } } _ { t } } \mathbf { W } _ { K } ^ { C } , } & { } & { { } { { V } ^ { C } } = { { \mathbf { C } } _ { t } } \mathbf { W } _ { V } ^ { C } , } \\ \end{aligned}\tag{4}
$$

![Image block](doc:a371e6f/tier:basic/page:4/block:12)

Figure 3. Memory Cross-Attention in the Reader.

where the W matrices are learned projections; block and head indices are omitted. Address and Content similarity scores are added before normalization:

$$
\begin{aligned} { \mathbf { \boldsymbol { R } } = \operatorname { s o f t m a x } _ { \mathrm { s l o t } } } & { { } \left( \frac { \mathbf { Q } ^ { A } ( \mathbf { K } ^ { A } ) ^ { \top } + \mathbf { Q } ^ { C } ( \mathbf { K } ^ { C } ) ^ { \top } } { \sqrt { d _ { h } } } \right) , } \\ \end{aligned}\tag{5}
$$

where $d _ { h }$ is the per-head dimension and $\pmb { R } \in \mathbb { R } ^ { N \times L }$ assigns each query token weights over the L slots. The readout uses only Content values, as

$$
\begin{array} { r } { \pmb { H } ^ { \mathrm { o u t } } = ( \pmb { R } \pmb { V } ^ { C } ) \pmb { W } _ { O } , } \end{array}\tag{6}
$$

with learned output projection $W _ { O }$ . Address and Content jointly determine where to read, while Content supplies what is retrieved. The outputs are projected to the feature space to produce $\widehat { Y } _ { q }$

## 3.4. Writer

To incorporate new evidence, the Writer uses the observation $O _ { t } = ( \boldsymbol { Y } _ { t } , \boldsymbol { \xi } _ { t } , \boldsymbol { B } _ { t } )$ to update memory:

$$
\mathcal { M } _ { t + 1 } = \mathcal { W } _ { \theta _ { W } } ( \mathcal { M } _ { t } , O _ { t } ) ,\tag{7}
$$

where $\theta _ { W }$ denotes learned parameters and $B _ { t }$ is optional evidence. $( B _ { t } = \varnothing$ when unused). In our implementation, $B _ { t }$ can be metric depth from a monocular depth estimator.

WTM first obtains the pre-write prediction $\begin{array} { r l } { \widehat { Y } _ { t } ^ { - } } & { { } = } \end{array}$ $\mathcal { R } _ { \pmb { \theta } _ { R } } ( \mathcal { M } _ { t } , \xi _ { t } )$ and its final-layer routing $\pmb { R } _ { t }$ . To update the memory, both Content and Address aggregate their patch evidence $\pmb { E } \in \mathbb { R } ^ { N \times D }$ through

$$
\begin{array} { r } { \mathrm { R o u t e } _ { t } ( \pmb { E } ) = \mathrm { D i a g } ( \pmb { r } _ { t } + \pmb { \epsilon } ) ^ { - 1 } \pmb { R } _ { t } ^ { \top } \pmb { E } , } \end{array}\tag{8}
$$

where $\boldsymbol { r } _ { t } = \boldsymbol { R } _ { t } ^ { \top } \mathbf { 1 } _ { N } \in \mathbb { R } ^ { L }$ is the per-slot routing mass used for normalization, and $\epsilon \in \mathbb { R } _ { > 0 } ^ { L }$ is a small positive vector for numerical stability; D denotes the feature dimension.

**Content Update.** To update Content based on visual pre-diction errors, the Writer routes the residual and applies a gated update:

$$
\begin{aligned} { \mathbf { Z } _ { t } ^ { C } = \operatorname { R o u t e } _ { t } ( \mathbf { Y } _ { t } - \widehat { \mathbf { Y } } _ { t } ^ { - } ) , } \\ \end{aligned}
$$

$$
\begin{array} { r } { \pmb { d } _ { t } ^ { C } = f _ { \mathrm { d i r } } ( \pmb { Z } _ { t } ^ { C } ) , \qquad \pmb { \alpha } _ { t } ^ { C } = f _ { \mathrm { g a t e } } ( \pmb { r } _ { t } , \pmb { C } _ { t } , \pmb { Z } _ { t } ^ { C } ) , } \end{array}\tag{9}
$$

(10)

$$
\begin{array} { r } { \Delta \pmb { C } _ { t } = \pmb { \alpha } _ { t } ^ { C } \odot \pmb { d } _ { t } ^ { C } , \qquad \pmb { C } _ { t + 1 } = \pmb { C } _ { t } + \Delta \pmb { C } _ { t } . } \end{array}\tag{11}
$$

The learned MLPs $f _ { \mathrm { d i r } }$ and $f _ { \mathrm { g a t e } }$ produce the update direction and its strength, both in $\tilde { \mathbb { R } } ^ { L \times d _ { C } }$

**Address update.** To adapt Address, the Writer combines the pre-write Address-side queries $\boldsymbol { Q } _ { t } ^ { A }$ , which provide the current access signal, with the observation condition and auxiliary evidence

$$
\mathbf { Z } _ { t } ^ { A } = \operatorname { R o u t e } _ { t } \left( \psi _ { \operatorname { e v i d } } ( \mathbf { Q } _ { t } ^ { A } , \xi _ { t } , \mathbf { B } _ { t } ) \right) ,\tag{12}
$$

4

<!-- page 5 of 20 -->

where $\psi _ { \mathrm { e v i d } }$ is a learned encoder. In the pose-conditioned setting, $B _ { t }$ may include pseudo-depth to provide geometric cues. A learned projection proposes $\mathbf { \Delta } _ { t } ^ { A }   =   f _ { A } ( \pmb { Z } _ { t } ^ { A } )$ for adapting Address. To change the Address direction while preserving its norm, we project this displacement to the tangent space and apply a spherical update. With $\widehat { \boldsymbol { A } } _ { t } = \boldsymbol { A } _ { t } / \| \boldsymbol { A } _ { t } \| _ { 2 }$ and all subsequent operations slot-wise,

$$
\mathbf { \Delta } _ { t } ^ { A , \perp } = \mathbf { \Delta } _ { t } ^ { A } - \langle \mathbf { \Delta } _ { t } ^ { A } , \widehat { A } _ { t } \rangle \widehat { A } _ { t } ,\tag{13}
$$

$$
\begin{aligned} { \mathbf { \mathit { A } } _ { t + 1 } = \operatorname { S p h e r i c a l I n t e r p } } & { { } \Big ( \mathbf { \mathit { A } } _ { t } , \mathbf { \mathit { A } } _ { t } + \mathbf { \Delta } _ { t } ^ { A , \bot } ; \beta _ { t } ^ { A } \Big ) \: , } \\ \end{aligned}\tag{14}
$$

where $\beta _ { t } ^ { A }$ is a mass-adaptive update rate that increases with routing mass $\boldsymbol { r } _ { t } ,$ and SphericalInterp interpolates toward the proposed direction while preserving the fixed radius.

## 3.5. Training Objectives

The memory state has no direct ground-truth target. To learn how to organize, access, and update it, we train the Reader and Writer through predictions from the post-write state $\mathcal { M } _ { t + 1 }$ . For each supervised query q, the target is $\boldsymbol { Y } _ { q } = \boldsymbol { \Phi } ( \boldsymbol { I } _ { q } )$ In the primary pose-conditioned setting, where $\xi _ { q } = P _ { q } ,$ , we use two groups of objectives.

**Local supervision.** To make newly acquired evidence useful across nearby viewpoints, we query a neighboringview set $\mathcal { Q } _ { t } ^ { \mathrm { n b r } }$ around the current view. This neighboringview prediction objective encourages WTM to incorporate the observation and learn viewpoint transformations.

**Global supervision.** To keep memory useful across steps, we supervise visited reconstruction and unvisited-view extrapolation. The replay set $Q _ { t } ^ { \mathrm { r e p } }$ contains previously visited views and encourages retention of earlier information. The unvisited set $\mathcal { Q } _ { t } ^ { \mathrm { u n v } }$ requires prediction from accumulated evidence at views not yet written to memory.

Using teacher-feature MSE $\ell _ { \mathrm { M S E } }$ , we define, for $X \in$ $\{ n b r , r e p , u n v \}$ ,

$$
\mathcal { L } _ { X } = \mathbb { E } _ { q \in \mathcal { Q } _ { t } ^ { X } } [ \ell _ { \operatorname { M S E } } ( \mathcal { R } _ { \theta _ { R } } ( \mathcal { W } _ { \theta _ { W } } ( \mathcal { M } _ { t } , O _ { t } ) , P _ { q } ) \thinspace , \mathcal { Y } _ { q } ) ] \thinspace .\tag{15}
$$

To discourage unnecessarily large Content corrections, we also regularize the applied update with $\begin{array} { r l } { \mathcal { L } _ { \Delta C } } & { { } = } \end{array}$ $\| \Delta C _ { t } \| _ { F } ^ { 2 } / ( L d _ { C } )$ . Together, the complete objective of WTM is defined as

$$
\mathcal { L } = \underbrace { \mathcal { L } _ { \operatorname { n b r } } } _ { \operatorname { l o c a l } } + \underbrace { \lambda _ { r } \mathcal { L } _ { \operatorname { r e p } } + \lambda _ { u } \mathcal { L } _ { \operatorname { u n v } } } _ { \operatorname { g l o b a l } } + \lambda _ { d } \mathcal { L } _ { \Delta C } ,\tag{16}
$$

where $\lambda _ { r } , \lambda _ { u } ,$ and $\lambda _ { d }$ are loss weights to balance the contributions of the loss terms.

Table 1. View Prediction and Retrieval.

| Method | Cos. Sim. ↑ | R@1 (%) ↑ |
| --- | --- | --- |
| Non-parametric baselines† |  |  |
| Nearest Observed | 0.291 | 1.35 |
| Voxel Feature Memory | 0.329 | 11.48 |
| Novel View Synthesis |  |  |
| LVSM | 0.271 | 20.95 |
| FSM-LVSM-3D(TTT)‡ | 0.276 | 22.62 |
| SfM |  |  |
| MASt3R-SfM | 0.228 | 10.04 |
| Feed-Forward 3D |  |  |
| VGGT | 0.262 | 19.28 |
| VGGT-Ω | 0.273 | 24.36 |
| CUT3R | 0.205 | 10.91 |
| WTM-Pose (Ours) | 0.528 | 26.91 |

† Nearest Observed: Using the nearest input view as prediction. Voxel Feature Memory: Back-projecting observed features into a 3D voxel map. ‡ Test-time training.

## 4. Experiment

## 4.1. Training Pose-Conditioned WTM

**Training setup.** As the primary instantiation of WTM, WTM-Pose is trained on camera trajectories rendered from ScanNet meshes, detailed in Sec. 6.2 in the appendix.

**View prediction and retrieval.** To evaluate viewpoint feature prediction given sparse observations, we construct a benchmark on ScanNet test scenes, detailed in Sec. 6.3 in the appendix. The WTM memory is built upon $K = 4$ observations, while query viewpoints are sampled to be separated from the inputs, reducing near-view interpolation and emphasizing prediction across different viewpoints. In Table 1, we report Cos. Sim. in the teacher embedding space and top-1 retrieval accuracy. Retrieval is performed in all held-out views of the scene using Cos. Sim. It measures relative ranking and reveals representation collapse: sceneaverage predictions may attain similarity but fail to identify the correct target view.

WTM-Pose achieves a cosine similarity of 0.528 and an R@1 of 26.91%, outperforming NVS, SfM and feedforward 3D reconstruction baselines on both metrics. For a fair comparison, all methods are given the same number of posed observations. For methods that produce RGB outputs, we encode their predictions with the same teacher model before evaluation. Implementation details for WTM and the non-parametric baselines are provided in Sec. 6, with additional results and discussion of feature-space evaluation in Secs. 7.1 and 8.2 of the appendix.

As shown in Fig. 4, under this setting, reconstructionbased methods produce incomplete views in unobserved regions (row 1) and misaligned views when multi-view fusion fails (row 2). In contrast, WTM preserves the scene’s spatial

5

<!-- page 6 of 20 -->

![Image block](doc:a371e6f/tier:basic/page:6/block:1)

Figure 4. Qualitative view prediction results. With limited information about the queried viewpoint, VGGT produces incomplete or misaligned renderings. In contrast, WTM directly predicts latent features, preserving spatial structure. Features are visualized using PCA.

Table 2. Effect of training objectives. Local Acq. ∆ measures the cosine similarity gain on nearby views after a single write from initialized memory, reflecting instantaneous memory acquisition. Generalization Cos. Sim. is evaluated by splitting each scene into two spatially separated view sets, building memory from one set and predicting the other to measure generalization to unvisited views. This table uses a different evaluation setting from Table 1; see Sec. 6.3 in the appendix for details.

| Training objective | Cos. Sim. ↑ | R@1 (%) ↑ | Local Acq. ∆ ↑ | Generalization Cos. Sim. ↑ |
| --- | --- | --- | --- | --- |
| Local + Global (Full) | 0.662 | 86.1 | 0.199 | 0.578 |
| Global only | 0.531 | 16.3 | 0.071 | 0.508 |
| Local only | 0.611 | 53.4 | 0.221 | 0.522 |
| Local + Replay | 0.649 | 77.3 | 0.233 | 0.554 |
| Local + Unvisited | 0.658 | 83.3 | 0.176 | 0.578 |

structure and predicts features for unobserved query poses. These results suggest that WTM learns a persistent scene memory rather than reconstructing views solely from observed points, which enables it to infer representations for unexplored regions.

**Training objectives.** We ablate the two groups of objectives introduced in Sec. 3.5: **Local** supervision from neighboring-view prediction and **Global** supervision from replayed and unvisited views. We renormalize the loss coefficients to keep the overall supervision strength fixed when individual terms are removed. As shown in Table 2, removing Local supervision severely degrades both local acquisition and overall prediction, while a model trained with Local supervision alone remains substantially below the full model. This suggests that Local supervision provides the foundation for incorporating new observations and transferring their evidence across viewpoints.

Replay and unvisited supervision impose different pre-diction targets, but share a higher-level role. Replay requires previously acquired evidence to remain accessible after subsequent writes, whereas unvisited-view prediction requires the accumulated memory to support inference beyond observed viewpoints. Both therefore constrain each

write to remain useful beyond the current local observation, shaping the predictive memory state. Consistently, adding either objective atop Local supervision improves generalization, whereas global supervision alone is weak, indicating that the broader constraints rely on the acquisition capability learned from local supervision.

Together, these results show that Local supervision establishes effective acquisition, while Global supervision improves the persistence and predictive use of accumulated evidence. Combining both yields the strongest overall performance across the main evaluation metrics. We also provide additional ablations on WTM’s design choices in Sec. 7.3 and discussion on its retention in Sec. 7.5 in the appendix.

## 4.2. Utilizing WTM for view planning

**View Planning.** View planning requires an agent to move through a 3D scene and gather visual evidence in order to localize a given target view. This naturally matches WTM’s ability to query candidate viewpoints from accumulated memory. In the ViewSuite benchmark, P2V and V2P test the correspondence between camera motions and views, while its sequential IVP task requires an agent to move step by step toward a target viewpoint, receiving a new observation after each action.

6

<!-- page 7 of 20 -->

Table 3. Performance on ViewSuite: accuracy (%) for P2V/V2P and success rate (%) for IVP. We also report the inference time and computational cost per IVP decision, averaged across 10 steps and measured on a single A100 GPU. All three methods in the Iterative Inverse Matching group use the same search procedure. † The reported 0.12B counts only WTM’s trainable parameters. Including the frozen teacher encoder and depth estimator, the complete system comprises approximately 0.76B parameters.

<table><tr><td rowspan="2">Method</td><td rowspan="2">Parameters</td><td rowspan="2">P2V</td><td rowspan="2">V2P</td><td rowspan="2">IVP</td><td rowspan="2">All</td><td colspan="2">Cost per decision</td></tr><tr><td>Time (s)</td><td>TFLOPs</td></tr><tr><td>General VLMs</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>GPT-5.4 Pro [28]</td><td></td><td>53.1</td><td>50.7</td><td>18.5</td><td>40.8</td><td></td><td></td></tr><tr><td>Qwen3.5 [32]</td><td>397B</td><td>39.7</td><td>35.5</td><td>4.3</td><td>26.5</td><td></td><td></td></tr><tr><td>Qwen2.5-VL [4]</td><td>7B</td><td>29.5</td><td>24.2</td><td>2.5</td><td>18.7</td><td></td><td></td></tr><tr><td>Task-specifically Trained VLM</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>ViewAgent [44]</td><td>7B</td><td>57.3</td><td>52.8</td><td>47.8</td><td>52.6</td><td>1.2</td><td>68.9</td></tr><tr><td>Iterative Inverse Matching</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>VGGT-Ω [43]</td><td>1.1B</td><td></td><td></td><td>19.1</td><td></td><td>15.6</td><td>291.5</td></tr><tr><td>FSM-LVSM-3D [24]</td><td>0.31B</td><td></td><td></td><td>16.2</td><td></td><td>69.9</td><td>1985</td></tr><tr><td>WTM-Pose (Ours)</td><td>0.12B†</td><td>66.4</td><td>82.3</td><td>56.8</td><td>68.5</td><td>0.3</td><td>25.9</td></tr></table>

A key challenge in IVP is that the target region may not yet have been sufficiently observed during exploration. In such cases, reconstruction-based scene representations are limited by the visual evidence already acquired, whereas WTM is explicitly trained to infer views beyond those directly written into memory. IVP is also intrinsically sequential: each action reveals new evidence that should refine subsequent decisions, naturally matching WTM’s evolvingmemory formulation. We therefore use ViewSuite to test whether WTM provides useful signals for view planning.

**Testing View Planning with WTM.** WTM supports two complementary uses. Given a pose p, it runs **forward prediction** by querying the expected representation Ŷ (p). Given a target representation Y⋆, it performs **inverse viewpoint matching** by searching over candidate poses P, as

$$
p ^ { \star } = \operatorname { a r g } \operatorname* { m i n } _ { p \in \mathcal { P } } D \big ( \hat { \mathbf { Y } } ( p ) , \mathbf { Y } ^ { \star } \big ) ,\tag{17}
$$

where D is the Chamfer distance. These two operations instantiate P2V and V2P in one-shot setting.

IVP applies Eq. 17 repeatedly as memory evolves. At each step, we sample candidate poses from nearby viewpoints reachable through short action sequences (of length three in our main setting). WTM then predicts visual features at these poses and ranks the candidates by their Chamfer distance to the target view. The agent executes the full action sequence leading to the best-matching candidate and incorporates the resulting observation into memory before the next planning step, as detailed in Sec. 6.4 in the appendix. This simple, greedy planner isolates the ability of WTM to predict unseen views and leverage these predictions for view matching and interactive planning, without

relying on a learned planning policy. We do not use rolloutbased planning adopted by action-conditioned world models [25], as discussed in Sec. 8.1 in the appendix.

**Main Results.** As shown in Table 3, without any taskspecific training, WTM performs well across all View-Suite tasks. It substantially outperforms the VLMs across three tasks, and achieves **56.8%** success on multi-turn IVP. With only 120M trainable parameters, WTM outperforms ViewAgent (47.8%) with task-specific training by 9.0 percentage points on IVP. Regarding efficiency, WTM achieves substantially lower latency and computational cost than ViewAgent, even though the latter benefits from kernels highly optimized for VLMs, as reported in Table 3. Overall, WTM-Pose combined with simple greedy matching achieves **better performance at lower computational cost, without requiring a task-specific policy training**.

To separate the model’s contribution from the search procedure, we replace WTM with two view-prediction models under the same search rules. Their success rates drop to 19.1% and 16.2%, demonstrating that the performance advantage comes from WTM’s predictive capability rather than the search procedure. We provide additional results under different search budgets in Sec. 7.7 in the appendix.

## 4.3. Analysis

**Spatial structure in memory routing.** We analyze what organizes the routing R. Across pairs of queried patches, we measure how closely routing similarity tracks similarity in several attributes in Table 4. Among these attributes, which are not available to the Reader, 3D location shows the strongest correlation, exceeding ray, visual feature, and

7

<!-- page 8 of 20 -->

![Image block](doc:a371e6f/tier:basic/page:8/block:1)

Table 4. Routing similarity vs. query attributes. Spearman’s ρ is computed over queried patch pairs within each scene.

Table 5. Cross-dataset generalization of WTM. Mean cosine similarity of held-out-view predictions before (init. mem.) and after (written mem.) incorporating scene observations.

| Query attribute | ρ with R |
| --- | --- |
| 3D Location | 0.307 |
| Viewing Ray | 0.264 |
| Visual feature | 0.194 |
| Image grid | 0.168 |

<table><tbody><tr><td rowspan="2">Dataset</td><td rowspan="2">VGGT-Ω</td><td colspan="2">WTM (ScanNet-only)</td><td colspan="2">WTM (Mixed-data)</td></tr><tr><td>init. mem.</td><td>written mem.</td><td>init. mem.</td><td>written mem.</td></tr><tr><td>ScanNet rendered</td><td>0.649</td><td>0.501</td><td>0.662 (+0.161)</td><td>0.492</td><td>0.647 (+0.155)</td></tr><tr><td>ARKitScenes</td><td>0.341</td><td>0.379</td><td>0.478 (+0.099)</td><td>0.482</td><td>0.582 (+0.100)</td></tr><tr><td>ScanNet++</td><td>0.516</td><td>0.431</td><td>0.581 (+0.150)</td><td>0.482</td><td>0.632 (+0.150)</td></tr><tr><td>Average</td><td>0.502</td><td>0.437</td><td>0.574 (+0.137)</td><td>0.485</td><td>0.620 (+0.135)</td></tr></tbody></table>

![Image block](doc:a371e6f/tier:basic/page:8/block:6)

Figure 5. Emergent spatial organization of memory slots. Examples illustrate spatial locality, variation in coverage extent, and overlap across slots. Colors denote slots; points show query-patch locations with the strongest routing responses.

Figure 6. Illustration of extending WTM to dynamic scenes. WTM-4D learns to predict latent visual features queried at different poses and times. We visualize its predictions and the corresponding ground-truth features using PCA.

image-grid location. Since the Reader receives only memory and pose at inference, this correspondence suggests that WTM learns to route query patches by their inferred spatial regions, inducing a geometric organization of memory. Further analyses show that this spatial organization persists without depth input (Appendix Sec. 7.8).

Fig. 5 supports this interpretation: slots’ responses concentrate within a spatial region, whose size can vary from a broad surface, such as a wall, to a smaller area with fine detail. Multiple slots can cover the same region and jointly contribute to its feature predictions through the Reader’s weighted aggregation. Together, these observations suggest an emergent, distributed spatial organization of the memory.

**Cross-Dataset Generalization.** We evaluate whether WTM’s memory mechanism transfers beyond ScanNet us-

ing ARKitScenes and ScanNet++ [7, 48]. As shown in Table 5, updating memory consistently improves ScanNetonly WTM on all datasets. It outperforms VGGT-Ω despite the broader data mixture covering these domains.

To distinguish improved domain coverage from stronger memory use, we compare mixed-data and ScanNet-only training under the same budget. The former increases the average prediction similarity, both with initialized and written memory. However, the gain from memory writing over the initialized memory $\mathcal { M } _ { 0 }$ remains nearly unchanged across training and evaluation domains (the parenthesized gains in Table 5). This suggests that mixed-data training improves the underlying visual representations, while the benefit of WTM’s read–write memory mechanism remains.

**Beyond Pose Conditioning.** WTM can be extended beyond static 3D scenes by incorporating additional variables to the query condition. We explore this in a dynamic setting by jointly conditioning WTM on both camera pose and time, while retaining the same underlying read–write memory architecture. As shown in Fig. 6, we generate tabletop scenes where multiple cubes move over time while cameras orbit the scene. WTM-4D receives observations from two camera trajectories with their poses and timestamps, and is queried at held-out pose–time coordinates. The pre-dictions follow both viewpoint changes and the evolving object states, showing that the memory captures the spatiotemporal evolution of the scene. Quantitatively, WTM-4D achieves a dynamic-region cosine similarity of **0.826**, compared with **0.563** for FSM-LVSM-4D [24].

## 5. Conclusion

We proposed the **World Turing Machine (WTM)** to address a central challenge in spatial world modeling: how to accumulate and revise visual evidence from partial observations in a persistent memory that supports the prediction of unobserved representations. WTM maintains a persistent Address–Content memory operated on by learned Reader and Writer. Experiments show that WTM updates memory for unseen scenes without per-scene optimization, while adaptive addressing makes accumulated evidence accessi-

8

<!-- page 9 of 20 -->

ble across viewpoints. With a greedy search procedure, the same memory supports target-view localization and sequential decisions without task-specific policy training. These findings suggest that spatial inference can emerge as a downstream capability of learned read–write computation, extending scene modeling beyond reconstruction to evaluating spatial hypotheses as observations accumulate.

## LLM Usage Statement

We used OpenAI ChatGPT to assist in literature search, summarization, and analysis, and to check grammar and improve manuscript clarity. We also used OpenAI Chat-GPT for debugging and handling experiments. We did not use any LLM or AI-tool to help with our ideas, designs, and conclusions. We reviewed all AI-assisted outputs and verified their relevance and correctness through manual inspection. We take responsibility for the final content of this work, including all text, claims, and artifacts.

## References

[1] Eduardo Arnold, Jamie Wynn, Sara Vicente, Guillermo Garcia-Hernando, Aron Monszpart, Victor Adrian ´ Prisacariu, Daniyar Turmukhambetov, and Eric Brachmann. Map-free visual relocalization: Metric pose relative to a single image, 2022. 17

[2] Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, and Nicolas Ballas. Self-supervised learning from images with a joint-embedding predictive architecture. In 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 15619–15629. IEEE, 2023. 2

[3] Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Matthew Muckley, Ammar Rizvi, Claire Roberts, Koustuv Sinha, Artem Zholus, et al. V-jepa 2: Self-supervised video models enable understanding, prediction and planning. arXiv preprint arXiv:2506.09985, 2025. 2

[4] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report, 2025. 7

[5] Amir Bar, Gaoyue Zhou, Danny Tran, Trevor Darrell, and Yann LeCun. Navigation world models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 15791–15801, 2025. 19

[6] Axel Barroso-Laguna, Sowmya Munukutla, Victor Prisacariu, and Eric Brachmann. Matching 2d images in 3d: Metric relative pose from metric correspondences. In CVPR, 2024. 17

[7] Gilad Baruch, Zhuoyuan Chen, Afshin Dehghan, Tal Dimry, Yuri Feigin, Peter Fu, Thomas Gebauer, Brandon Joffe, Daniel Kurz, Arik Schwartz, and Elad Shulman. ARK-itscenes - a diverse real-world dataset for 3d indoor scene

understanding using mobile RGB-d data. In Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 1), 2021. 8

[8] Eric Brachmann, Tommaso Cavallari, and Victor Adrian Prisacariu. Accelerated coordinate encoding: Learning to relocalize in minutes using rgb and poses. In CVPR, 2023. 3

[9] Leonard Bruns, Axel Barroso-Laguna, Tommaso Cavallari, Aron Monszpart, Sowmya Munukutla, Victor Adrian ´ Prisacariu, and Eric Brachmann. Ace-g: Improving generalization of scene coordinate regression through query pre-training, 2025. 3

[10] Carlos Campos, Richard Elvira, Juan J. Gomez, Jos ´ e M. M. ´ Montiel, and Juan D. Tardos. ORB-SLAM3: An accurate ´ open-source library for visual, visual-inertial and multi-map SLAM. IEEE Transactions on Robotics, 37(6):1874–1890, 2021. 2

[11] David Charatan, Sizhe Lester Li, Andrea Tagliasacchi, and Vincent Sitzmann. pixelsplat: 3d gaussian splats from image pairs for scalable generalizable 3d reconstruction. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 19457–19467, 2024. 2

[12] Yuedong Chen, Haofei Xu, Chuanxia Zheng, Bohan Zhuang, Marc Pollefeys, Andreas Geiger, Tat-Jen Cham, and Jianfei Cai. MVSplat: Efficient 3D Gaussian Splatting from Sparse Multi-view Images, page 370–386. Springer Nature Switzerland, 2024. 2

[13] Angela Dai, Angel X Chang, Manolis Savva, Maciej Hal ber, Thomas Funkhouser, and Matthias Nießner. Scannet: Richly-annotated 3d reconstructions of indoor scenes. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 5828–5839, 2017. 2

[14] Bardienus Pieter Duisterhof, Lojze Zust, Philippe Weinzaepfel, Vincent Leroy, Yohann Cabon, and Jerome Revaud. Mast3r-sfm: a fully-integrated solution for unconstrained structure-from-motion. In 2025 International Conference on 3D Vision (3DV), pages 1–10. IEEE, 2025. 2

[15] S. M. Ali Eslami et al. Neural scene representation and rendering. Science, 360(6394):1204–1210, 2018. 2

[16] Marco Fraccaro, Danilo Jimenez Rezende, Yori Zwols, Alexander Pritzel, S. M. Ali Eslami, and Fabio Viola. Generative temporal models with spatial memory for partially observed environments. In Proceedings of the International Conference on Machine Learning, 2018. 3

[17] Alex Graves, Greg Wayne, and Ivo Danihelka. Neural turing machines, 2014. 2, 3

[18] Caglar Gulcehre, Sarath Chandar, Kyunghyun Cho, and Yoshua Bengio. Dynamic neural turing machine with soft and hard addressing schemes, 2017. 2, 3

[19] Purvish Jajal, Nick Eliopoulous, Benjamin Shiue-Hal Chou, George K. Thiravathukal, James C. Davis, and Yung-Hsiang Lu. Token turing machines are efficient vision models. In Proceedings of the Winter Conference on Applications of Computer Vision (WACV), pages 7887–7896, 2025. 3

[20] Haoyi Jiang, Liu Liu, Xinjie Wang, Yonghao He, Wei Sui, Zhizhong Su, Wenyu Liu, and Xinggang Wang. Spa3r: Pre-dictive spatial field modeling for 3d visual reasoning, 2026. 3, 20

9

<!-- page 10 of 20 -->

[21] Xudong Jiang, Fangjinhua Wang, Silvano Galliani, Christoph Vogel, and Marc Pollefeys. R-score: Revisiting scene coordinate regression for robust large-scale visual localization. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 11536–11546, 2025. 3

[22] Haian Jin, Hanwen Jiang, Hao Tan, Kai Zhang, Sai Bi, Tianyuan Zhang, Fujun Luan, Noah Snavely, and Zexiang Xu. LVSM: A large view synthesis model with minimal 3d inductive bias. In The Thirteenth International Conference on Learning Representations, 2025. 2

[23] Haotong Lin, Sili Chen, Jun Hao Liew, Donny Y. Chen, Zhenyu Li, Yang Zhao, Sida Peng, Hengkai Guo, Xiaowei Zhou, Guang Shi, Jiashi Feng, and Bingyi Kang. Depth anything 3: Recovering the visual space from any views. In Proceedings of the International Conference on Learning Representations, pages 141261–141285, 2026. 12

[24] Ziqiao Ma, Xueyang Yu, Haoyu Zhen, Yuncong Yang, Joyce Chai, and Chuang Gan. Fast spatial memory with elastic testtime training. In Proceedings of the European Conference on Computer Vision, 2026. 3, 7, 8

[25] Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann Le-Cun, and Randall Balestriero. Leworldmodel: Stable end to-end joint-embedding predictive architecture from pixels, 2026. 7, 12

[26] Lorenzo Mur-Labadia, Matthew Muckley, Amir Bar, Mido Assran, Koustuv Sinha, Mike Rabbat, Yann LeCun, Nicolas Ballas, and Adrien Bardes. V-jepa 2.1: Unlocking dense features in video self-supervised learning, 2026. 2, 17

[27] Riku Murai, Eric Dexheimer, and Andrew J. Davison. MASt3R-SLAM: Real-time dense SLAM with 3D reconstruction priors. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2025. 14 [28] OpenAI. Introducing GPT-5.4, 2026. 7

[29] Maxime Oquab, Timothee Darcet, Th ´ eo Moutakanni, Huy ´ Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, Mahmoud Assran, Nicolas Ballas, Wojciech Galuba, Russell Howes, Po-Yao Huang, Shang-Wen Li, Ishan Misra, Michael Rabbat, Vasu Sharma, Gabriel Synnaeve, Hu Xu, Herve Je- ´ gou, Julien Mairal, Patrick Labatut, Armand Joulin, and Piotr Bojanowski. Dinov2: Learning robust visual features without supervision, 2024. 3

[30] Emilio Parisotto and Ruslan Salakhutdinov. Neural map: Structured memory for deep reinforcement learning. In Proceedings of the International Conference on Learning Representations, 2018. 3

[31] William Peebles and Saining Xie. Scalable diffusion models with transformers. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 4172–4182, 2023. 4

[32] Qwen Team. Qwen3.5: Towards native multimodal agents, 2026. 7

[33] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision, 2021. 17

[34] Michael S Ryoo, Keerthana Gopalakrishnan, Kumara Kahatapitiya, Ted Xiao, Kanishka Rao, Austin Stone, Yao Lu, Julian Ibarz, and Anurag Arnab. Token turing machines. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 19070–19081, 2023. 3

[35] Imanol Schlag, Kazuki Irie, and Jurgen Schmidhuber. Linear ¨ transformers are secretly fast weight programmers. In Proceedings of the International Conference on Machine Learning, pages 9355–9366, 2021. 3

[36] Johannes Lutz Schonberger and Jan-Michael Frahm. ¨ Structure-from-motion revisited. In Conference on Computer Vision and Pattern Recognition (CVPR), 2016. 17

[37] Johannes Lutz Schonberger, Enliang Zheng, Marc Pollefeys, ¨ and Jan-Michael Frahm. Pixelwise view selection for unstructured multi-view stereo. In European Conference on Computer Vision (ECCV), 2016. 17

[38] Jamie Shotton, Ben Glocker, Christopher Zach, Shahram Izadi, Antonio Criminisi, and Andrew Fitzgibbon. Scene co-ordinate regression forests for camera relocalization in rgb-d images. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 2930–2937, 2013. 3

[39] Oriane Simeoni, Huy V. Vo, Maximilian Seitzer, Federico ´ Baldassarre, Maxime Oquab, Cijo Jose, Vasil Khalidov, Marc Szafraniec, Seungeun Yi, Michael Ramamonjisoa, ¨ Francisco Massa, Daniel Haziza, Luca Wehrstedt, Jianyuan Wang, Timothee Darcet, Th ´ eo Moutakanni, Leonel Sentana, ´ Claire Roberts, Andrea Vedaldi, Jamie Tolan, John Brandt, Camille Couprie, Julien Mairal, Herve J ´ egou, Patrick La- ´ batut, and Piotr Bojanowski. Dinov3, 2025. 17, 20

[40] Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, et al. Learning to (learn at test time): Rnns with expressive hidden states. arXiv preprint arXiv:2407.04620, 2024. 3

[41] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. Proceedings of Advances in Neural Information Processing Systems, 30, 2017. 4

[42] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, and David Novotny. VGGT: Visual geometry grounded transformer. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2025. 2

[43] Jianyuan Wang, Minghao Chen, Shangzhan Zhang, Nikita Karaev, Johannes Schonberger, Patrick Labatut, Piotr Bo- ¨ janowski, David Novotny, Andrea Vedaldi, and Christian Rupprecht. VGGT-Ω. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2026. 2, 7

[44] Kangrui Wang, Linjie Li, Zhengyuan Yang, Shiqi Chen, Zihan Wang, Li Fei-Fei, Jiajun Wu, Leonidas Guibas, Lijuan Wang, and Manling Li. Planning with the views, 2026. 2, 3, 7

[45] Qianqian Wang, Yifei Zhang, Aleksander Holynski, Alexei A. Efros, and Angjoo Kanazawa. Continuous 3d perception model with persistent state. In Proceedings of

10

<!-- page 11 of 20 -->

the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2025. 2

[46] Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris Chidlovskii, and Jerome Revaud. Dust3r: Geometric 3d vision made easy. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2024. 2

[47] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. Proceedings of Advances in Neural Information Processing Systems, 37:115491–115522, 2024. 3

[48] Chandan Yeshwanth, Yueh-Cheng Liu, Matthias Nießner, and Angela Dai. Scannet++: A high-fidelity dataset of 3d indoor scenes. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 12–22, 2023. 8

[49] Alex Yu, Vickie Ye, Matthew Tancik, and Angjoo Kanazawa. pixelNeRF: Neural radiance fields from one or few images. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2021. 2

[50] Jingwei Zhang, Lei Tai, Ming Liu, Joschka Boedecker, and Wolfram Burgard. Neural slam: Learning to explore with external memory, 2020. 3

[51] Mingkun Zhang, Wangtian Shen, Fan Zhang, Haijian Qin, Zihao Pei, and Ziyang Meng. Rae-nwm: Navigation world model in dense visual representation space. arXiv preprint arXiv:2603.09241, 2026. 19

[52] Pingyue Zhang, Zihan Huang, Yue Wang, Jieyu Zhang, Letian Xue, Zihan Wang, Qineng Wang, Keshigeyan Chandrasegaran, Ruohan Zhang, Yejin Choi, Ranjay Krishna, Jiajun Wu, Li Fei-Fei, and Manling Li. Theory of space: Can foundation models construct spatial beliefs through active exploration? In Proceedings of the International Conference on Learning Representations, 2026. 3

[53] Tianyuan Zhang, Sai Bi, Yicong Hong, Kai Zhang, Fujun Luan, Songlin Yang, Kalyan Sunkavalli, William Freeman, and Hao Tan. Test-time training done right. In Proceedings of the International Conference on Learning Representations, pages 157604–157638, 2026. 3

[54] Boyang Zheng, Nanye Ma, Shengbang Tong, and Saining Xie. Diffusion transformers with representation autoencoders. In Proceedings of the International Conference on Learning Representations, pages 35791–35820, 2026. 15

11

<!-- page 12 of 20 -->

# World Turing Machine: Learning Read–Write Memory for 3D Worlds

Supplementary Material

## 6. Implementation Details

## 6.1. Implementing WTM

**Feature space and memory.** We use a frozen DINOv2 ViT-L/14 as the visual teacher. Images are resized to $4 4 8 \times 4 4 8 .$ , producing a $3 2 \times 3 2$ grid of $N = 1 0 2 4$ patch tokens with feature dimension $d _ { y } = 1 0 2 4$ . We apply tokenwise LayerNorm to the teacher features and use the normalized tokens as both prediction targets and observation features for writing. WTM-Pose maintains $L = 5 1 2$ persistent Address–Content slots, with $d _ { A }   =   5 1 2$ and $d _ { C }   =   1 0 2 4$ At the beginning of each scene, Content is initialized to zero, while Address is initialized from a fixed deterministic orthogonal code shared across scenes. Memory is scenespecific and is reset when entering a new scene.

**Reader.** The Reader contains four Transformer decoder blocks with hidden width 1024 and 8 attention heads. Each block consists of self-attention, the memory cross-attention described in Sec. 3, and an FFN. The initial query $\boldsymbol { Q } _ { 0 }$ is a learned $3 2 \times 3 2$ grid of position-only tokens.

Camera poses are represented relative to the first observation of each scene. Translation and rotation are encoded using two MLPs and then concatenated into a pose embedding with 1024 dimensions. Then this pose embedding modulates every Reader block through AdaLN. Following LeWM [25], AdaLN is applied to the inputs of the self-attention, cross-attention, and FFN sublayers, respectively, in each block.

**Writer implementation.** The Writer reuses the routing $\pmb { R } _ { t }$ from the final Reader block for both memory updates. We average the routing weights across attention heads before applying Route<sub>t</sub>(·), and set the numerical-stability term to $\epsilon = 1 0 ^ { - 6 }$ for all slots.

**Content update.** For the Content update, $f _ { \mathrm { d i r } }$ is implemented as LayerNorm followed by a linear projection. We implement the gate $f _ { \mathrm { g a t e } }$ as the product of a routing-massdependent scale and a channel-wise learned gate. Specifically,

$$
\begin{align*}\boldsymbol{a}_{t}^{C} = \mathrm{clip}(0.03   r_{t}, 0, 1) & \in \mathbb{R}^{L \times 1}, \\\mathbf{g}_{t}^{C} = \sigma\big( \mathrm{MLP}\big( [\boldsymbol{C}_{t}, \boldsymbol{Z}_{t}^{C}] \big) \big) & \in \mathbb{R}^{L \times d_{C}}.\end{align*}
$$

and use

$$
\alpha _ { t } ^ { C } = \pmb { a } _ { t } ^ { C } \odot \mathbf { g } _ { t } ^ { C } .
$$

The notation follows Sec. 3. Thus, routing mass controls the overall update magnitude of each slot, while the learned

gate determines its per-channel update strength.

**Address update.** For WTM-Pose, the auxiliary evidence $B _ { t }$ in Eq. 12 is pseudo-depth produced by DepthAnythingV3 [23] aligned with the DINO patch grid. In each patch, we calculate the mean depth of all points, after applying a validity mask, so that $B _ { t }$ has dimension $3 2 \times 3 2$ in our DINOv2 setting. Together with the observation pose $\xi _ { t }$ it provides geometric evidence to $\psi _ { \mathrm { e v i d } }$ , while the pre-write Address-side queries $\boldsymbol { Q } _ { t } ^ { A }$ provide the current access signal.

The resulting routed evidence $Z _ { t } ^ { A }$ is mapped by $f _ { A }$ to the proposed Address displacement $\mathbf { \Delta } _ { t } ^ { A }$ . The update strength $\beta _ { t } ^ { A }$ uses the same mass-adaptive form,

$$
\beta _ { t } ^ { A } = \mathrm { c l i p } ( 0 . 0 3   r _ { t } , 0 , 1 ) .
$$

We then apply the tangent-space projection and spherical interpolation, in order to keep all address vectors a fixed magnitude. The configured spherical radius is √512.

**Extension to WTM-4D.** We extend the query condition from pose to joint pose–time conditioning in WTM-4D,

$$
\xi _ { q } ^ { 4 D } = ( P _ { q } , \tau _ { q } ) , \qquad \widehat { Y } _ { q } = \mathcal { R } _ { \theta _ { R } } ( M _ { t } , \xi _ { q } ^ { 4 D } ) ,
$$

where $\tau _ { q }$ denotes the physical timestamp of the queried view, rather than its frame index or observation order.

Given the episode start time $\tau _ { 0 }$ and episode length $\tau _ { a }$ , we first normalize time as

$$
u _ { \tau } = \frac { \tau - \tau _ { 0 } } { \tau _ { a } } ,
$$

and encode it using a fourier encoder followed by an MLP. The original pose encoder and position-only image queries remain unchanged. We combine pose and time conditioning additively at each block,

$$
\xi _ { l } ^ { 4 D } = \xi ^ { \mathrm { p o s e } } + \xi ^ { \mathrm { t i m e } } .
$$

We also augment the geometric evidence used by the Address writer. In WTM-Pose, pseudo-depth and camera geometry are converted into a reference-frame patch coordinate $\dot { \pmb { x } } _ { t , i } ^ { \mathrm { r e f } } \in \mathbb { R } ^ { 3 }$ with validity indicator $v _ { t , i }$ , and encoded as

$$
\begin{array} { r } { \pmb { h } _ { t , i } ^ { 3 D } = \phi _ { x } \left( [ \pmb { x } _ { t , i } ^ { \mathrm { r e f } } / 5 , \; \pmb { v } _ { t , i } ] \right) . } \end{array}
$$

WTM-4D augments this evidence with the timestamp of the observation,

$$
\begin{array} { r } { \pmb { h } _ { t , i } ^ { 4 D } = \phi _ { \pmb { x } \tau } \left( [ \pmb { x } _ { t , i } ^ { \mathrm { r e f } } / 5 , \; \gamma ( \pmb { u } _ { \tau _ { t } } ) , \; \pmb { v } _ { t , i } ] \right) . } \end{array}
$$

12

<!-- page 13 of 20 -->

We introduce no separate temporal attention term, keeping our WTM architecture fixed, except for changing the condition and geometric evidence from 3D to 4D in reader and writer.

WTM contains approximately 120M trainable parameters, excluding the frozen DINOv2 teacher encoder and the depth estimator.

**Non-parametric Baselines** We consider two non-parametric baselines. **Nearest Observed** directly uses the observed view closest to the query pose as its prediction. **Voxel Feature Memory** back-projects observed DINOv2 patch features into 3D using camera poses and pseudodepth, then merges them into 0.20 m voxels to match WTM’s memory budget (∼3 MiB). At query time, stored features are projected into the target view, retaining the frontmost feature per patch and filling uncovered regions using the nearest point to each viewing ray. Both baselines use the same four observations and evaluation protocol as WTM.

## 6.2. Training Setups

We construct training trajectories from the ScanNet meshes and their recorded camera trajectories. Camera poses are sampled from the original trajectories every 30 frames to form the observation keyframes. For each keyframe, we additionally sample two nearby held-out views at offsets of −10 and +10 frames. All views are rendered from the ScanNet meshes using fixed camera intrinsics. We pre-compute their DINOv2 teacher features and cache them for training, so the frozen teacher encoder does not need to be loaded online. We use rendered rather than raw ScanNet RGB primarily because it also allows us to obtain groundtruth views at arbitrary camera poses during evaluation. We only construct training episodes from ScanNet train set and keep the test set for evaluations.

Each training episode corresponds to one scene trajectory. At the beginning of an episode, memory is initialized as $M_{0} = \left( \boldsymbol{A}_{0}, \boldsymbol{C}_{0} \right)$ , where $A _ { 0 }$ is initialized from the fixed orthogonal Address code and $C _ { 0 }$ is zero. We then process the observation keyframes sequentially, with each newly observed keyframe producing one memory write and one optimization step.

For an observation at step t, the local neighboring-view objective uses its two associated held-out views. The replay objective samples $N _ { \mathrm { r e p } } = 2$ previously written keyframes, while the unvisited-view objective samples $N _ { \mathrm { u n v } } \quad = \quad 2$ keyframes from the same trajectory that have not yet been written into memory. If fewer valid targets are available for an objective, the unavailable targets are masked rather than replaced by additional samples. After every optimization step, the updated memory state is detached before the next observation is processed. Therefore, gradients never propa-

gate across observation steps and training does not use truncated backpropagation through time.

We train WTM on 8 NVIDIA A100 GPUs for a total of 30K steps, with a global batch size of 32. The first 20K updates use a constant learning rate of $\mathbf { 1 \times 1 0 ^ { - 4 } }$ , followed by cosine decay over the final 10K updates to $\mathbf { 1 \times 1 0 ^ { - 6 } }$ . We use AdamW with weight decay 0.01 and gradient clipping at 1.0. Unless otherwise specified, we set the loss weights to $( \lambda _ { \mathrm { n b r } } = 1 . 0 ) , ( \lambda _ { r } = 0 . 5 ) , ( \lambda _ { u } = 0 . 2 )$ , and $( \lambda _ { d } = 0 . 1 )$ for neighbor prediction, replay, unvisited-view prediction, and Content-delta regularization, respectively.

## 6.3. Unified Evaluation Protocols

We use two evaluation protocols for different purposes. For ScanNet, we follow the official dataset split when constructing the training and evaluation sets.

**WTM within-trajectory evaluation.** For experiments within the WTM setting, we use all keyframes along a Scan-Net trajectory as sequential observations to construct the memory, and query the resulting memory at all associated held-out views. For retrieval, the candidate gallery consists of all held-out views along the trajectory, and candidates are ranked by cosine similarity to the predicted representation. This protocol is used for evaluating WTM variants, trainingobjective ablations, and analyses of memory behavior. For this within-trajectory evaluation, we use no tolerance: a retrieval is counted as correct only if it matches the exact target viewpoint. We also construct corresponding evaluation sets for ARKitScenes and ScanNet++ using the same protocol for results reported in Table 5 of the main paper.

**Cross-trajectory view prediction benchmark.** For comparison with other methods, we construct a shared sparseobservation benchmark using ScanNet test scenes with multiple available trajectories. For each pair of trajectories $\left( \tau _ { a } , \tau _ { b } \right)$ from the same scene, we evaluate both directions: $\tau _ { a } \rightarrow \tau _ { b }$ , where observations are sampled from $\tau _ { a }$ and targets from $\tau _ { b } ,$ and $\tau _ { b }   \to   \tau _ { a }$ vice versa.

For each input trajectory, we select 4 spatially compact keyframes as observations shared by all methods, so that they cover only a limited region of the scene. Query views are taken from the paired trajectory, which typically follows a different spatial path through the room. We further remove query views that are spatially close to any input observation under a fixed threshold, and use the remaining views as held-out targets. This reduces near-view interpolation and emphasizes prediction in regions not directly covered by the sparse inputs. The resulting benchmark is intentionally challenging, as each method must predict distant cross-trajectory views from only four observations with limited scene coverage. For retrieval evaluation, we use a threshold of 0.1 m and 10°, treating alternative candidates within

13

<!-- page 14 of 20 -->

this threshold as correct to mitigate the effect of duplicate frames caused by little or no camera motion.

Each method is evaluated through its native inference interface while using the same input images and query views whenever applicable. Pose-conditioned methods receive the input observations and their camera poses and are queried directly at the target pose. For methods that do not take camera poses as input, for example, VGGT, which jointly predicts depth maps for the 4 input views in a single forward pass, we use the ground-truth input camera poses to back-project and fuse the RGB-D observations into a scene point cloud, which is then rendered from the queried pose.

## 6.4. Applying WTM to ViewSuite

We use bidirectional nearest-neighbor cosine similarity between predicted and target DINO features for view matching. This view-matching formulation naturally enables WTM to address the ViewSuite tasks. Given the pre-dicted and target patch-token sets $X = \{ x _ { i } \} _ { i = 1 } ^ { N }$ and $Y =$ $\{ y _ { j } \} _ { j = 1 } ^ { M }$ , respectively, we define their bidirectional Chamfer similarity as the average of the mean nearest-neighbor cosine similarities in both directions:

$$
\begin{aligned} { S _ { \operatorname { C h a m f e r } } ( X , Y ) } & { { } = \frac { 1 } { 2 } \Bigg [ \frac { 1 } { N } \sum _ { i = 1 } ^ { N } \operatorname* { m a x } _ { j } \frac { \mathbf { x } _ { i } ^ { \top } \mathbf { y } _ { j } } { \| \mathbf { x } _ { i } \| _ { 2 } \| \mathbf { y } _ { j } \| _ { 2 } } } \\ { } & { { } \quad + \frac { 1 } { M } \sum _ { j = 1 } ^ { M } \operatorname* { m a x } _ { i } \frac { \mathbf { x } _ { i } ^ { \top } \mathbf { y } _ { j } } { \| \mathbf { x } _ { i } \| _ { 2 } \| \mathbf { y } _ { j } \| _ { 2 } } \Bigg ] . } \\ \end{aligned}\tag{18}
$$

**P2V and V2P.** For both one-shot tasks, we initialize WTM using the first provided observation. In P2V, the Reader predicts the representation at the queried pose and selects the closest among the four candidate views. In V2P, we query the Reader at the four candidate poses and select the prediction that best matches the target view.

**IVP.** We use a simple and intuitive decision rule with a local search horizon H and an interaction budget B. Following the original ViewSuite protocol, each interaction step corresponds to one planning decision, which may execute multiple primitive actions. At each decision step, we construct a local candidate set consisting of the deduplicated endpoint poses of all valid action sequences of lengths 1 to H in the 10-action space. We set $H = 3$ in our main experiments. We then use a Chamfer-based score to match the queried candidate views against the target view, select the best-matching candidate, and greedily execute the action sequence toward it. The planner is simple and requires no task-specific training or parameter tuning. Candidate poses are generated only from the current camera pose and the predefined action space, without accessing ground-truth scene geometry or occupancy information. Apart from the new RGB observation returned after each action, the only

additional environment feedback used by the planner is a failure signal when the agent attempts to move beyond the scene boundary, upon which the planner selects an alternative action. This procedure is applied consistently to all evaluated methods.

## 7. More Experiment Results

## 7.1. More Results for View Prediction and Retrieval

Table 6 provides additional results on the cross-trajectory view prediction benchmark used in Sec. 4.1. We additionally include MASt3R-SLAM [27] as a reference for a full SLAM system. In our setting, however, MASt3R-SLAM requires dense sequential inputs and is therefore provided with approximately 150× more frames than the other methods. We include this result only as a SLAM reference rather than a directly comparable baseline.

Our primary evaluation encodes predicted views into the shared DINOv2 space, which provides a common representation for comparing methods with different output interfaces. However, this space is native to WTM but not to RGB reconstruction and novel-view synthesis methods. We therefore additionally evaluate RGB-producing methods directly in their output space. Specifically, for each predicted view we rank the candidate ground-truth views using either PSNR or LPIPS, using the standard AlexNet-based LPIPS model, and report the resulting R@1.

As shown in Table 6, the comparable RGB-based methods remain substantially below WTM in view retrieval even when evaluated directly in RGB space. For example, VGGT-Ω reaches 8.02% R@1 with PSNR and 14.17% with LPIPS, compared with 26.91% for WTM in its latent prediction space. This shows that WTM’s retrieval performance remains competitive even when RGB-producing baselines are evaluated in their native output space. The MASt3R-SLAM retrieval result is higher, but uses the substantially denser input described above and is not directly comparable.

We further investigate how retrieval performance scales with the number of input frames, as shown in Fig. 7. Both VGGT and WTM improve steadily as more frames are provided. WTM consistently outperforms VGGT with 2–6 input frames, while the two methods perform comparably with 8 frames. These results demonstrate that WTM maintains stronger view-prediction performance than the reconstruction-based baseline in the sparse-input regime, where only limited information is available, while also scaling favorably with additional observations. We do not report results beyond 8 input frames because many rooms in the ScanNet test scenes are relatively small; denser input sampling often leaves no held-out target frames that satisfy our spatial-separation criterion.

14

<!-- page 15 of 20 -->

Table 6. Full results on view prediction and retrieval.

| Method | Cos. Sim. ↑ | Cos. Sim. R@1 ↑ | PSNR R@1 ↑ | LPIPS R@1 ↑ |
| --- | --- | --- | --- | --- |
| Non-parametric baselines |  |  |  |  |
| Nearest Observed | 0.291 | 1.35 | 2.71 | 2.53 |
| Voxel Feature Memory | 0.329 | 11.48 | - | - |
| Novel View Synthesis |  |  |  |  |
| LVSM | 0.271 | 20.95 | 10.24 | 14.47 |
| FSM-LVSM-3D | 0.276 | 22.62 | 11.52 | 15.70 |
| SfM/SLAM |  |  |  |  |
| MASt3R-SfM | 0.228 | 10.04 | 5.43 | 5.85 |
| MASt3R-SLAM† | 0.309 | 35.81 | 6.41 | 20.72 |
| Feed-Forward 3D |  |  |  |  |
| VGGT | 0.262 | 19.28 | 6.58 | 12.02 |
| VGGT-Ω | 0.273 | 24.36 | 8.02 | 14.17 |
| CUT3R | 0.205 | 10.91 | 11.30 | 6.84 |
| WTM-Pose (Ours) | 0.528 | 26.91 | - | - |

† Uses approximately 150× denser input; included for reference only.

![Chart block](doc:a371e6f/tier:basic/page:15/block:4)

Figure 7. Retrieval Success Rate with Different Input Frames. We change the number of input frames while keep the targets fixed, so that the 4-frame-input scenario is our main benchmark reported before.

**Stability across training seeds.** To assess training stability, we train WTM with two additional random seeds (42 and 52). As shown in Table 7, WTM achieves consistent performance across three runs, with small standard deviations in both cosine similarity and retrieval accuracy.

## 7.2. Using WTM to Produce RGB Outputs

WTM is designed to predict view-conditioned latent representations rather than RGB pixels. We further decode WTM outputs into RGB images using a pretrained RAE decoder [54]. Since RAE and WTM operate in different feature spaces, we first apply a lightweight linear adapter to project WTM predictions into the RAE input space. We jointly train the adapter and the RAE decoder on our ren-

![Image block](doc:a371e6f/tier:basic/page:15/block:9)

Figure 8. Examples of decoding WTM predictions to images. Ground-truth images are shown in the first row, and the corresponding RAE-decoded WTM predictions are shown in the second row.

Table 7. Results across training seeds. Mean and standard deviation are computed over three WTM runs.

| Method | Cos. Sim. ↑ | R@1 (%) ↑ |
| --- | --- | --- |
| VGGT-Ω | 0.273 | 24.36 |
| WTM (seed 7) | 0.528 | 26.91 |
| WTM (seed 42) | 0.529 | 27.73 |
| WTM (seed 52) | 0.528 | 27.54 |
| WTM (Mean ± Std) | 0.5283 ± 0.0006 | 27.39 ± 0.43 |

dered data for 3K steps with batch size 64.

Qualitative results are shown in Fig. 8. The decoded images preserve the overall scene layout and major structures, while appearing blurry and lacking fine textures. This behavior is expected: WTM is trained to predict high-level view-dependent representations for spatial reasoning and retrieval, rather than optimizing photorealistic appearance reconstruction.

15

<!-- page 16 of 20 -->

We further evaluate RGB reconstruction quality on the same held-out view prediction benchmark using PSNR and LPIPS, as shown in Table 8. Although WTM is not designed for fine-grained pixel reconstruction, equipping it with an RAE decoder yields competitive RGB performance, including better results than VGGT. We do not attribute this to highly detailed image synthesis. Rather, on this challenging extrapolative prediction benchmark, reconstructionbased methods often fail to recover the target-view structure, whereas WTM preserves the major scene layout and semantic content despite lacking fine appearance details, as illustrated in Fig. 8.

## 7.3. Ablations on Design Choices

Unless otherwise specified, all ablations follow the WTM within-trajectory evaluation described in Sec. 6.3. We report prediction cosine similarity and retrieval after the full observation sequence.

**Memory and routing variants.** We first ablate the main components of the Address–Content memory in Table 9. Removing the Content contribution from memory routing causes a substantial drop in retrieval, showing that Address alone is insufficient for selecting memory slots. Conversely, removing the independent Address state and using Content-only memory also degrades performance considerably. Keeping Address but disabling its scene-dependent update performs similarly poorly, whether the static Address is initialized from the fixed orthogonal code or learned during training. Together, these results indicate that both the Address–Content separation and the continual adaptation of Address are important.

Table 8. View prediction quality. We evaluate predictions in the RGB space.

| Method | PSNR ↑ | LPIPS ↓ |
| --- | --- | --- |
| Nearest Observed† | 10.28 | 0.663 |
| Novel View Synthesis |  |  |
| LVSM | 12.21 | 0.707 |
| FSM-LVSM-3D | 12.44 | 0.656 |
| SfM/SLAM |  |  |
| MASt3R-SfM | 11.97 | 0.782 |
| MASt3R-SLAM | 10.95 | 0.779 |
| Feed-Forward 3D |  |  |
| VGGT | 12.00 | 0.748 |
| VGGT-Ω | 12.11 | 0.735 |
| CUT3R | 12.94 | 0.791 |
| WTM + RAE (Ours) | 12.10 | 0.675 |

† This baseline simply uses the nearest observed input view as prediction.

Table 9. Ablations on memory and routing.

| Variant | Cos. Sim. ↑ | R@1 ↑ |
| --- | --- | --- |
| Full WTM | 0.662 | 86.07 |
| w/o Content score S<sup>C</sup> | 0.615 | 66.34 |
| Content-only memory | 0.597 | 52.23 |
| Fixed orthogonal Address | 0.588 | 44.38 |
| Fixed learned Address | 0.599 | 50.00 |
| Independent Writer Routing | 0.605 | 59.33 |

**Writer and geometric evidence.** We next examine the Writer in Table 10. Removing depth from the Address evidence reduces retrieval performance, showing that explicit geometric evidence benefits memory organization. Nevertheless, the model retains substantial performance using camera pose alone, suggesting that pose conditioning already provides a strong spatial signal, while depth serves as complementary geometric evidence.

We also replace the prediction residual $Y _ { t } - \widehat { Y } _ { t } ^ { - }$ with the target feature Y<sub>t</sub> in the Content update. Replacing it in both the gating and Content evidence reduces retrieval performance, while retaining the residual for gating recovers most of the performance. Removing the slot-wise r<sub>t</sub>-adaptive write strength causes a substantial degradation, showing the importance of adapting the write magnitude to the routed evidence.

**Architecture and optimization sensitivity.** Finally, we vary optimization schedules and model capacity in Table 11. Our default training uses a constant learning rate for the first 20K steps followed by a 10K-step cosine decay, with batch size 32. Since Address slots are initialized using orthogonal codes, increasing the number of slots to 1024 requires increasing the Address dimension to 1024 accordingly.

Increasing the Reader depth from four to six blocks provides limited benefit, while further increasing it to eight blocks does not improve retrieval. Reducing either the Content width or the number of memory slots degrades performance, whereas increasing the Content width to 2048 does not provide additional gains. Scaling the memory capacity to 1024 slots yields substantially stronger performance, outperforming all other variants. Nevertheless, we retain 512 slots as our default configuration.

**Different teacher encoders.** We conduct a ablation of the frozen teacher encoder, keeping all other model configurations and the model size unchanged. The results, as shown in Table 12, show that DINOv2 achieves the highest retrieval success rate among the evaluated encoders. To understand why higher feature-prediction similarity does not necessarily translate into better retrieval performance,

16

<!-- page 17 of 20 -->

Table 10. Ablations on Writer design and geometric evidence.

| Variant | Cos. Sim. ↑ | R@1 ↑ |
| --- | --- | --- |
| Full WTM | 0.662 | 86.07 |
| w/o depth evidence | 0.651 | 77.42 |
| Replace residual Y<sub>t</sub> - Y<sup>b</sup>t- <sup>with</sup> <sup>Y</sup><sub>t</sub> <sup>in</sup> <sup>both</sup> <sup>gating</sup> <sup>and</sup> <sup>Content</sup> <sup>evidence</sup> | 0.660 | 80.81 |
| Replace residual Y<sub>t</sub> - Y<sup>b</sup>t- <sup>with</sup> <sup>Y</sup><sub>t</sub> <sup>in</sup> <sup>Content</sup> <sup>evidence</sup> <sup>only</sup> | 0.668 | 84.85 |
| w/o r<sub>t</sub>-adaptive write strength | 0.580 | 52.49 |

Table 11. Sensitivity to optimization and model capacity.

| Variant | Cos. Sim. ↑ | R@1 ↑ |
| --- | --- | --- |
| Default (cosine decay) | 0.662 | 86.07 |
| Constant LR | 0.647 | 76.74 |
| Linear decay | 0.661 | 84.34 |
| Reader: 6 blocks | 0.664 | 86.46 |
| Reader: 8 blocks | 0.659 | 83.47 |
| Content width: 512 | 0.641 | 77.25 |
| Content width: 2048 | 0.662 | 84.74 |
| Memory slots: 256 | 0.652 | 81.46 |
| Memory slots: 1024, d<sub>A</sub> = 1024 | 0.668 | 88.64 |

we analyze the geometry of the corresponding teacher feature spaces. WTM variants trained with DINOv3 [39] and V-JEPA 2.1 [26] achieve higher prediction cosine similarity, suggesting that their latent targets are easier to predict. However, their target representations are less well separated from those of competing viewpoints. In contrast, DINOv2 yields a larger retrieval margin despite its lower prediction cosine similarity. This result suggests that view discriminability, rather than prediction accuracy alone, is critical for this task, and that encoders producing more separable feature spaces in our domain are better suited to WTM. CLIP [33] exhibits a different failure mode: although its target feature space is not intrinsically more ambiguous, WTM predictions fail to preserve a positive retrieval margin. This behavior is consistent with CLIP’s relatively weak dense spatial correspondence, which may arise from its global image–text contrastive training objective.

## 7.4. Sensitivity to Depth and Pose Inputs

Our default WTM-Pose uses pseudo-depth together with ground-truth camera poses. We assume access to groundtruth pose because our primary goal is to study the read– write mechanism under pose-conditioned observations, a common setting in embodied tasks where agents can obtain reliable pose estimates from onboard sensors. We further test sensitivity to these geometric inputs by replacing pseudo-depth with ground-truth depth, or replacing the ground-truth input poses with camera poses estimated by

VGGT from the input views. As shown in Table 13, using ground-truth depth yields essentially unchanged performance, while pseudo poses cause only a small degradation. This suggests that WTM is relatively robust to estimation errors in the geometric inputs used by our primary setting.

## 7.5. Analyzing Retention under Memory Capacities

We further investigate WTM’s long-term retention and its dependence on memory capacity. As shown in Fig. 9, we evaluate three WTM variants with 256, 512, and 1024 memory slots on a long tour spanning three rooms. Throughout the tour, we track the cosine similarity between predicted and target features for a fixed set of held-out views sampled exclusively from the first room (A). After leaving A and traversing rooms B and C, all three variants exhibit a gradual decline in performance on these views as new observations accumulate. The 1024-slot variant, however, degrades most slowly before re-entering A, whereas the 256-slot variant suffers a pronounced drop, indicating that greater memory capacity improves robustness to interference from intervening observations. Although the 512- and 1024-slot variants perform comparably before returning to A, the 1024- slot variant achieves substantially better predictions after reentering and revisiting the room (0.670 vs. 0.650). These results suggest that increasing memory capacity facilitates information retention and integration over longer horizons, making larger-capacity WTM variants promising for deployment in larger-scale environments.

## 7.6. Additional Localization Baselines

To provide more directly comparable baselines for the ViewSuite P2V and V2P tasks, we evaluate four relativepose estimation approaches that can operate under the single-reference-view setting, without scene-specific training or optimization.

Specifically, Map-free [1] RPR directly predicts relative camera poses from image pairs; Map-free Matching + Depth combines image correspondences with monocular depth estimation; COLMAP-SIFT [36, 37] + Depth + PnP uses SIFT correspondences, predicted depth, and PnP for geometric pose estimation; and MicKey [6] estimates metric relative poses from learned correspondences. We adapt their relative-pose estimates to the P2V and V2P tasks under

17

<!-- page 18 of 20 -->

Table 12. Teacher-encoder ablations. We additionally report two measures of encoder feature-space geometry that may help explain the observed performance differences. Feature discrim. is the maximum cosine similarity between a ground-truth target feature and any non-matching gallery feature, with lower values indicating better feature separability. Retrieval margin is the difference between the best-positive and hardest-negative similarities, with higher values indicating better separation.

| Variant | Cos. Sim. ↑ | R@1 ↑ | Feature Discrim. ↓ | Retrieval margin ↑ |
| --- | --- | --- | --- | --- |
| DINOv2 ViT-L/14(default) | 0.662 | 86.07 | 0.511 | 0.024 |
| DINOv3 ViT-L/16 | 0.783† | 80.95 | 0.709 | 0.023 |
| V-JEPA 2.1 ViT-L/16 | 0.769† | 83.83 | 0.649 | 0.018 |
| CLIP ViT-L/14 | 0.679† | 43.73 | 0.507 | -0.008 |

†compute cosine similarities in each’s own feature space, thus not directly comparable.

![Chart block](doc:a371e6f/tier:basic/page:18/block:4)

Figure 9. Retention over long tours with varying memory capacities. We construct a long tour by connecting three rooms in sequence. Throughout the tour, we continually evaluate WTM’s predictive performance on a fixed set of held-out views sampled exclusively from the first room.

Table 13. Sensitivity to depth and pose inputs.

| Condition | Cosine Sim. ↑ | R@1 ↑ |
| --- | --- | --- |
| Pseudo depth + GT pose (ours default) | 0.528 | 26.9 |
| GT depth + GT pose | 0.527 | 27.1 |
| Pseudo depth + estimated pose | 0.525 | 24.7 |

the same evaluation protocol as WTM.

As shown in Table 14, WTM substantially outperforms all four baselines on both tasks, exceeding the strongest baselines by 28.31 and 42.64 percentage points on P2V and V2P, respectively. These results complement our comparisons with 3D reconstruction and novel-view synthesis methods, further demonstrating the effectiveness of WTM

Table 14. Comparison with localization baselines on View-Suite. Accuracy (%) on Path-to-View (P2V) and View-to-Path (V2P). All methods operate under the single-reference-view setting without scene-specific optimization.

| Method | P2V (%) ↑ | V2P (%) ↑ |
| --- | --- | --- |
| Map-free RPR | 37.74 | 35.47 |
| Map-free Matching + Depth | 33.02 | 31.70 |
| COLMAP-SIFT + Depth + PnP | 38.11 | 39.62 |
| MicKey | 33.77 | 31.70 |
| WTM-pose (Ours) | 66.42 | 82.26 |

for viewpoint matching with limited observations.

18

<!-- page 19 of 20 -->

## 7.7. Ablations on Search Horizon and Interaction Budget

We further ablate the interaction step budget B and local search horizon H used by WTM inverse matching in View-Suite IVP. As shown in Table 15, increasing the interaction budget consistently improves success for both horizon settings. Increasing the local horizon from $H = 3$ to $H = 4$ provides a smaller but consistent improvement, while increasing the number of candidate queries per movement step by approximately 5.4×. We use $H = 3$ and $B = 1 0$ as the default setting in our main experiments.

## 7.8. More Analyses on Routing

**Does spatial organization rely on depth input?** To examine whether depth evidence is necessary for the emergence of spatial organization, we train a WTM variant without pseudo-depth input. As shown in Table 16, the routing correlations remain similar to those of the original model. In particular, 3D location remains the most strongly correlated attribute, followed by viewing ray, visual features, and image-grid location. These results suggest that pseudodepth strengthens the learned spatial organization but is not necessary for its emergence.

**Analyzing routing through cross-view correspondence.** We further evaluate whether routing similarity captures physical correspondence across viewpoints. Patch pairs observing the same physical region (within $\tau   =   0 . 2 0   \mathrm { m } )$ are labeled positive, and we measure correspondence discrimination using AUROC. As shown in Table 17, the original WTM achieves 0.947 AUROC, substantially exceeding DINO features (0.856). Consistent with the correlation analysis above, WTM without depth retains strong correspondence discrimination (0.933 AUROC), further confirming that spatial organization emerges even without explicit depth evidence.

## 7.9. Comparison with RAE-NWM

Navigation World Models (NWMs) provide a natural comparison for predicting unobserved views, typically modeling transitions from a short, locally continuous observation context to future views [5]. WTM instead integrates incoming observations into a persistent scene memory and pre-dicts views by querying this memory from arbitrary viewpoints. For a strong matched baseline, we reproduce RAE-NWM [51] on our rendered ScanNet data in the same DI-NOv2 feature space, extending it to support variable-length observation contexts and adapting its action conditioning to our 6-DoF viewpoint setting. We then evaluate both models under the two settings illustrated in Fig. 10.

In the nearby-transition setting (Fig. 10a), the observations come from a short, locally continuous segment and the query is a nearby future view, closely matching the standard

Table 15. Results of different local search horizon and interaction budget on ViewSuite IVP. We report success rate (%) under different local planning horizons H and interaction budgets B. Query/step denotes the average number of candidate-view queries per planning decision.

<table><tr><td rowspan="2">Local horizon H</td><td colspan="2">Interaction budget B</td><td rowspan="2">Query/step</td></tr><tr><td>10</td><td>15</td></tr><tr><td> $H = 3$ </td><td>56.8</td><td>62.3</td><td>420</td></tr><tr><td> $H = 4$ </td><td>58.9</td><td>64.3</td><td>2,250</td></tr></table>

Table 16. Routing correlation without depth input. Spearman’s $\rho$ between routing similarity and query attributes, following Table 4 in the main paper.

| Model | 3D Location | Viewing Ray | Visual Feature | Image Grid |
| --- | --- | --- | --- | --- |
| Original WTM | 0.307 | 0.264 | 0.194 | 0.168 |
| WTM w/o Depth | 0.299 | 0.263 | 0.171 | 0.146 |

Table 17. Cross-view correspondence measured by AUROC. Higher AUROC indicates stronger discrimination of physically corresponding patches across viewpoints.

| Model | Grid | DINO | Address S<sup>A</sup> | Content S<sup>C</sup> | Routing R |
| --- | --- | --- | --- | --- | --- |
| Original WTM | 0.490 | 0.856 | 0.945 | 0.886 | 0.947 |
| WTM w/o Depth | 0.490 | 0.856 | 0.930 | 0.871 | 0.933 |

![Chart block](doc:a371e6f/tier:basic/page:19/block:15)

(a)

![Chart block](doc:a371e6f/tier:basic/page:19/block:17)

(b)

Figure 10. Comparison with RAE-NWM. (a) Nearby-transition setting: a sequence of context views is used to predict nearby future views. (b) Scene-tour setting: observations are sampled along a scene trajectory, while queries span the scene; tour progress denotes the fraction of the trajectory observed.

NWM setting. RAE-NWM performs slightly better with a

19

<!-- page 20 of 20 -->

single context view, but WTM surpasses it once multiple observations are available and remains consistently stronger as the context grows. Thus, although WTM consolidates observations into a compact memory rather than directly modeling transitions over the input context, it remains effective in this local regime.

The scene-tour setting (Fig. 10b) tests a different regime: observations are sparse and distributed along the scene trajectory, while queries span the scene. Here, WTM improves steadily as the tour progresses, reaching over 85% retrieval accuracy, whereas RAE-NWM remains around 15–20%. The gap highlights the benefit of continually integrating spatially distributed observations into a persistent scene memory.

## 8. Discussions

## 8.1. Why We Do Not Use Rollout-Based Planning

World action models (WAMs) are often used for planning by recursively rolling out imagined future states under planned action sequences. This setting differs from our view-planning problem. In typical world-model planning, actions change the underlying world state, and rollout pre-dicts the consequences of these state transitions. In View-Suite IVP, the scene itself is static: taking an action only changes the agent’s viewpoint and reveals new evidence, thereby updating its belief about the same underlying world.

This distinction makes recursive imagined-view rollout less natural for WTM. An imagined observation does not provide new scene evidence, and feeding WTM’s own prediction back through the Writer would not constitute the prediction–correction update for which the memory is trained. Instead, memory is updated only after a real observation is acquired. Moreover, WTM can directly query its current memory at an arbitrary candidate pose in a single Reader call, without sequentially imagining the intermediate views required to reach that pose. We therefore use direct spatial hypothesis testing to score candidate viewpoints, and reserve memory updates for newly acquired real observations.

## 8.2. Discussion on Evaluating in the Latent Space

Our view-prediction benchmark focuses on extrapolation from very sparse observations. Under this setting, accurately recovering fine-grained pixel appearance can be inherently difficult because much of the queried content is not directly observed. Our primary interest is therefore whether a model can infer sufficiently viewpoint-specific scene structure to support downstream operations such as view matching, localization, and planning, rather than whether it reconstructs every low-level visual detail.

This motivates our use of retrieval as the primary metric. Absolute cosine similarity depends on the feature space

Table 18. Comparison with Spa3R in DINOv3 feature space on the cross trajectory view prediction benchmark.

| Method | Cos. Sim. ↑ | R@1↑ |
| --- | --- | --- |
| Spa3R | 0.490 | 13.38 |
| WTM-DINOv3 | 0.632 | 22.27 |

in which predictions are represented, and is therefore most meaningful as an auxiliary measure of prediction quality. Retrieval instead evaluates whether the predicted representation can distinguish the correct queried view from other views in the same scene, which directly matches the inverse-view-matching operation used by WTM. A prediction may achieve high average feature similarity while still lacking sufficient viewpoint discrimination.

**Retrieval in native prediction spaces.** Our main evaluation encodes RGB predictions into the common DINOv2 space so that methods with different output interfaces can be compared under a unified metric. Since DINOv2 is also the native prediction space of WTM, we additionally evaluate RGB-producing methods directly in RGB space to remove this dependence. Specifically, we rank candidate views using PSNR or AlexNet-based LPIPS and report the resulting R@1, as shown in Table 6. Under the shared sparseinput setting, WTM reaches 26.91% R@1 in its native latent space, remaining above the retrieval accuracy obtained by RGB baselines using either PSNR or LPIPS. This indicates that WTM’s retrieval advantage is not solely a consequence of projecting RGB predictions into DINOv2 space. MASt3R-SLAM obtains a higher retrieval score under one metric, but uses approximately 150× denser input and is included only as a reference.

**Matched latent-space comparison.** For direct view pre-diction in feature space, the most closely related work to our knowledge is Spa3R [20], which learns a compact latent spatial representation and predicts feature fields at arbitrary unseen viewpoints. However, Spa3R is trained using a DI-NOv3 [39] teacher. To enable a matched comparison, we therefore train a WTM variant directly in DINOv3 space. Both methods are evaluated on the same cross-trajectory benchmark using identical DINOv3 targets and the same retrieval protocol. WTM-DINOv3 achieves an R@1 of **22.27%**, compared with 13.38% for Spa3R. This matched comparison further shows that WTM’s stronger viewpoint discrimination is not specific to its original DINOv2 teacher space.

20