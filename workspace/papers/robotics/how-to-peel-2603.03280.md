<!-- page 1 of 18 -->

arXiv:2603.03280v2 [cs.RO] 2 Nov 2026

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Equal contribution.</span></small>

# How to Peel with a Knife: Aligning Fine-Grained Manipulation with Human Preference

**Toru Lin**<sup>∗</sup> **Shuying Deng**<sup>∗</sup> **Zhao-Heng Yin Pieter Abbeel Jitendra Malik**

University of California, Berkeley

[https://toruowo.github.io/peel](https://toruowo.github.io/peel/)

![Image block](doc:bdfe06b/tier:basic/page:1/block:7)

Figure 1: An overview of our system setup and learned peeling policies. We use a 7-DoF Kinova Gen3 arm with impedance control. A custom designed mount holding a knife is attached to the tool end. Two wrist cameras are attached to the tool end and pointing towards the knife and produce. We collect data on three types of produce, train peeling policies that zero-shot transfer to three selected held-out produce types, and finetune the policies to improve peel quality as evaluated by a human annotator.

**Abstract:** Many essential manipulation tasks – such as food preparation, surgery, and craftsmanship – remain difficult for autonomous robots. These tasks are characterized not only by contact-rich, force-sensitive dynamics, but also by their “implicit” success criteria: unlike pick-and-place, task quality in these domains is continuous and subjective (e.g. how well a potato is peeled), making quantitative evaluation and reward design difficult. We present a learning framework for such tasks, using peeling with a knife as a representative example. Our approach follows a two-stage pipeline: first, we learn a robust initial policy via force-aware data collection and imitation learning, enabling generalization across object variations; second, we refine the policy through preference-based finetuning using a learned reward model that combines quantitative task metrics with qualitative human feedback, aligning policy behavior with human-evaluated task quality. Using only 50–200 peeling trajectories, our system achieves 100% same-produce success on cucumbers, apples, and potatoes, with performance improving by up to 40% through preference-based finetuning. Remarkably, policies trained on one produce category also transfer zero-shot to selected held-out produce categories, achieving 50% success on zucchini, 90% on pear, and 80% on daikon radish.

**Keywords:** Contact-Rich Manipulation, Imitation Learning, Human Preference

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">10th Conference on Robot Learning (CoRL 2026), Austin, Texas, USA.</span></small>

<!-- page 2 of 18 -->

## 1 Introduction

Many essential manipulation tasks – such as food preparation, surgery, and craftsmanship – remain challenging for autonomous robots despite recent progress in learning-based robotic manipulation [1–5]. The fundamental bottlenecks lie in two coupled aspects: (1) quantity – collecting high-quality demonstrations at scale is difficult when contact is delicate and failures can damage the object; (2) quality – task success is often continuous, subjective, and difficult to specify mathematically, making it hard to evaluate learning outcomes and optimize for objectives that match human judgment.

In this work, we study how to address these bottlenecks through the lens of peeling with a knife, a representative task in this problem class. Unlike using a peeler – where the blade depth and contact angle are mechanically regulated – peeling with a knife requires precise force control under unstable blade-surface contact, accurate real-time tracking of complex geometries, and generalization across variances of natural produce. Removing this constraint makes the task harder and more general; a knife is also preferred where a peeler is imprecise, e.g. for small patches of skin or inset blemishes. Furthermore, success is inherently difficult to quantify: beyond removing the skin, performance is also judged by the cleanliness, evenness, and efficiency of the cut. Prior works address these challenges only partially: model-based controllers are brittle to modeling errors, calibration drift, and object variation; learning-based methods tend to require large-scale data collection that is expensive or infeasible; and evaluation is often reduced to fixed quantitative metrics that poorly align with human judgments of quality, limiting real-world applicability.

We present a learning framework that addresses both the quantity and quality bottlenecks by separating skill acquisition from refinement. The key insight is to first learn a force-aware policy that stays within desirable contact patterns from demonstrations, then refine the policy using preference-based rewards derived from quantitative and qualitative human evaluation. Our approach follows a two-stage pipeline. First, we initialize a peeling policy using force-aware imitation learning, providing a strong baseline that generalizes across object variations. Second, we learn a reward model from human feedback and use it to finetune the policy, aligning its behavior with human-evaluated peel quality. We evaluate our method on real-world knife-based peeling across multiple produce categories, including cucumbers, apples, and potatoes. Using only 50–200 trajectories, our approach achieves 100% success on same-produce evaluations, with performance improving by up to 40% after preferencebased finetuning. Remarkably, policies trained on one produce category also generalize zero-shot to selected held-out produce categories with different geometry, compliance, and texture.

Our primary contributions are as follows. **First, a two-stage learning framework for aligning finegrained manipulation with human-evaluated task quality.** We separate learning the basic motion and contact patterns from refining human-evaluated task quality – through combining compliant data collection, force-aware imitation learning, and preference-based finetuning. **Second, hybrid preference rewards for peel quality.** We combine local quantitative labels for peel thickness with trajectory-level qualitative labels for overall peel quality, learn a reward model from these labels, and use the learned model to finetune policies. **Lastly, real-world evaluation of data-efficient transfer.** We show that visual, proprioceptive, and force sensing enable the learning of knife-peeling policies from 50–200 trajectories, including same-produce evaluations and zero-shot transfer to selected held-out produce categories.

Our results show that, for knife-based peeling, a policy initialized from demonstrations that already capture desirable motion and contact patterns can be further improved by preference-guided refinement – enabling precise and adaptive contact-rich manipulation from limited real-world experience. While our experiments are limited to knife-based peeling, we hypothesize that the same pipeline may extend to other manipulation tasks where human-evaluated quality is important.

## 2 Related Work

**Learning manipulation from human preference.** Modeling and learning from human preference is a long-standing problem in machine learning, with existing work spanning reinforcement learning [6, 7] and supervised learning [8]. Recently, this problem has gained renewed attention through applications

2

<!-- page 3 of 18 -->

![Image block](doc:bdfe06b/tier:basic/page:3/block:1)

Figure 2: An overview of our two-stage learning framework. Data collection: we teleoperate the robot and record two wrist RGB-D images, force-torque (F/T) readings, and delta end-effector (EEF) actions, which are annotated with human preference labels. (A) Base policy: a diffusion policy (DP) encoder maps vision $v _ { t }$ and force $f _ { t }$ to a latent feature $z _ { t } ,$ from which $\pi _ { \mathrm { b a s e } }$ predicts the action $a _ { t }$ (B) Reward model: with the DP encoder frozen (lock icon), the reward model is trained to regress the human-derived reward $r _ { t }$ from $( z _ { t } , a _ { t } )$ and exposes a hidden representation $h _ { t } .$ (C) Residual policy: with $\pi _ { \mathrm { b a s e } }$ frozen, $\pi _ { \mathrm { r e s } }$ predicts a correction $a _ { t } ^ { \mathrm { r e s } }$ from $z _ { t } ,$ the base action $a _ { t } ^ { \mathrm { b a s e } }$ , and $h _ { t } ,$ and is trained with reward-weighted behavioral cloning (Weighted BC); the executed action is $a _ { t } ^ { \mathrm { f i n a l } } = a _ { t } ^ { \mathrm { b a s e } } + a _ { t } ^ { \mathrm { r e s } }$

to large language models [9], and a growing body of work in robot learning [10–14]. However, existing robotics work largely focuses on simple tasks in simulation or highly constrained real-world settings – e.g. low-dimensional control, short-horizon manipulation, and binary success criteria – where preference modeling and reward learning are relatively straightforward [6, 10, 12, 13]. Our goal is narrower than general preference learning: rather than modeling diverse preferences across users, we align a real-robot policy with a fixed, human-defined notion of task quality, specified by an expert annotator through a rubric that combines a quantitative thickness metric with a qualitative holistic judgment. We conduct this study on knife-based peeling, where quality is continuous and tightly coupled to subtle force-motion interactions.

**Peeling with a knife.** We review adjacent tasks, including knife cutting and peeler-based peeling. Prior peeler-based systems have demonstrated meaningful peeling capability using model-based planning [15, 16], teleoperation data [17], or scripted policies [18, 19]. Our focus is complementary: knife-based peeling removes the mechanical constraint provided by a peeler and therefore requires precise regulation of force, blade angle, and depth along a continuously evolving contact surface to avoid slippage or breakage. Existing knife-cutting works [20–26] rely primarily on <u>classical model-based approaches</u>, differing mainly in heuristics and analytical models of force dynamics, perception, and knife motion. While these methods demonstrate feasibility, they exhibit limited generalization due to sensitivity to modeling errors and perception noise. <u>Learning-based approaches</u> remain scarce: RoboNinja [27] combines model-based control with a specialized differentiable cutting simulator. These limitations highlight the difficulty of collecting high-quality data and learning compliant policies for realistic knife-based peeling.

**Force-based manipulation.** Knife-based peeling is inherently force-sensitive, motivating learningbased approaches for generalization. Prior work incorporates force in the observation space, the action space, or both [17, 28–31]. To use force in observation space, existing works propose architectures to process signals from tactile or force-torque sensors, and add the encoded feature into observation vector. To use force in action space, a force-based controller such as impedance controller or admittance controller is often used to achieve compliant control. To tackle the challenge of data collection and learning compliant control, ACP [31] and DexForce [30] propose to collect data with kinesthetic teaching and recover the compliance parameters by estimating effective mass and inertia; but these estimations are largely hand-tuned and rule-based, limiting applicability to hard-to-model tasks like peeling. Other works collect data using specialized force-aware teleoperation systems [28, 29], which restrict accessibility. Simulation-based approaches for cutting [27, 32] and sim-to-real transfer [33, 34] have shown promise, but remain difficult to scale beyond simple insertion or cutting tasks due to the complexity of modeling cutting dynamics in deformable, heterogeneous produce [35, 36].

3

<!-- page 4 of 18 -->

## 3 How to Peel with a Knife

We present a two-stage framework to learn highly challenging fine-grained manipulation tasks, exemplified by knife-based peeling. The first stage trains a policy that can maintain blade-object contact across produce variation; the second stage refines the quality of policy’s contact behavior using a learned preference-based reward model. This section outlines the three main components of our final system: (1) system design; (2) efficient data collection and policy training to learn a generalizable policy (achieving at least 60% success rates); and (3) preference-based finetuning that uses a learned human preference reward model to improve the policy. The result is a system capable of peeling produce of various physical properties with a knife, achieving 100% success rates on seen produce and over 70% average success rates on selected held-out produce. Our system and framework are visualized in Figure 1 and 2.

## 3.1 System Design

**Hardware setup.** We use a Kinova Gen3 arm which has seven degrees of freedom (DoF). The arm can be torque-controlled which allows for implementation of an impedance controller. We mount an ATI mini45 force-torque sensor between the tool flange and end-effector. The sensor readings are streamed at 500Hz. To stably hold a knife, we custom design an end-effector knife mount (Figure 1; CAD rendering in Appendix G). We attach two RealSense D405 wrist cameras near the tool.

**Compliant control.** We implement an impedance controller to control the Kinova Gen3 arm. The learned policy does not directly command torques; it outputs 10Hz target commands that are tracked by a 500Hz low-level impedance controller on an Intel NUC. This separation assumes that fast contact stabilization is handled by the controller, while the learned policy provides slower geometric and force-aware corrections along the peel. Our implementation is heavily based on open-source projects [37, 38]. The detailed compliant controller parameters are listed in Appendix B.

## 3.2 Data Collection and Policy Training

**Infrastructure.** We collect high-quality peeling data using human teleoperation. Specifically, we use a 3Dconnexion SpaceMouse to control the 6-dimensional end-effector pose of the Kinova arm. To produce smoother end-effector motion in Cartesian space, we implement a weighted least-squares IK solver (see Appendix D for details). We record trajectories at the same 10Hz rate used by the learned policy, while the controller continues to run at 500Hz. The collected data include robot joint angles, force-torque sensor readings, and RGBD images from the two wrist cameras.

**Data processing.** We post-process the data in real time to obtain observations for policy training. We sub-sample the 500Hz force-torque stream by reading its latest value at each 10Hz policy step. We standardize the force-torque readings by subtracting the mean of first 10 samples from all future readings, and segment the RGBD images on knife and object masks separately. The segmentation masks are obtained from running SAM2 [39] online. We record proprioception as delta end-effector pose in the end-effector frame, as previous work [40] has demonstrated that using a relative endeffector trajectory as imitation target enables generalization to arbitrary base position.

**Training and inference.** With the collected dataset, we learn policies that take vision and force as input and predict proprioception (end-effector action commands). For visual inputs, we convert colored images to grayscale, multiply clipped depth values with binary segmented masks (both knife mask and object mask), concatenate the processed RGB and depth features, and apply random crop augmentation. For force inputs, we normalize the readings to [−1, 1]. We encode the visual features with ResNet [41] and the force features with MLP. We train the policy using Diffusion Policies [42] with a simple MLP-based denoiser network. During inference, we send actions at 10Hz.

4

<!-- page 5 of 18 -->

## 3.3 Policy Finetuning with Preference-based Reward

**Reward design.** The quality of a peel is difficult to capture with a single objective metric. Furthermore, different observers may weight multiple factors differently – e.g. peel thickness, continuity and smoothness, and the presence of defects. Among these, peel thickness has a clear geometric definition locally and provides a relatively objective signal, whereas properties such as visual uniformity and overall continuity are more long-horizon and rely strongly on human perceptual judgment. To capture both aspects, we use a hybrid reward with two annotation resolutions, consisting of a short-horizon quantitative component and a long-horizon qualitative component. The <u>quantitative</u> component measures local relative thickness of the peel. For this, we temporally segment each trajectory at 2Hz, and annotate each segment with one of the six thickness categories shown in Appendix A. The <u>qualitative</u> component captures holistic human preferences based on the overall visual appearance of the peel. These preferences are difficult to express using local or low-level metrics and are typically global in nature; accordingly, we assign a trajectory-level preference score using a Likert-type ordinal scale, as illustrated in Appendix A. The qualitative score is not a coarse re-estimate of thickness: it captures long-horizon continuity, smoothness, and defects that the 2Hz thickness labels cannot. All labels are provided by a single expert annotator applying this fixed rubric. Both label-to-reward mappings are structured lookup tables ordered by physical desirability, sharing the same structure across produce (Appendix C). We combine the two components using a weighted sum to produce a per-step reward signal that reflects both local geometric precision and global perceptual quality. Implementation details and weighting choices are provided in Appendix C.

**Reward-guided policy finetuning.** We finetune the peeling policy by freezing the base diffusion policy $\pi _ { \mathrm { b a s e } }$ and learning a residual policy that predicts action corrections guided by human preference. The frozen components include the base policy and its observation encoder; the learned components in this stage are the reward model and the residual policy. To enable preference-aware refinement, we first train a reward model offline prior to policy finetuning. The reward model $r _ { \psi } ( z _ { t } , a _ { t } )$ predicts a human preference score for a state-action pair, where $a _ { t }$ denotes the action recorded in the offline dataset, and $z _ { t }$ denotes the encoded latent feature produced by the frozen base policy observation encoder. It is implemented as a three-layer MLP and trained using a mean squared error objective to regress the normalized reward $r _ { t }$ derived from raw human annotations: $\mathcal { L } _ { \operatorname { r e w a r d } } { = } \mathbb { E } _ { ( z _ { t } , a _ { t } ) } [ \| r _ { \psi } ( z _ { t } , a _ { t } ) -$ $r _ { t } \| ^ { 2 } ]$ . In addition to the scalar reward prediction, the reward model exposes an intermediate hidden representation $h _ { t } \in \mathbb { R } ^ { d }$ , which is later used to condition the residual policy.

The residual policy $\pi _ { \mathrm { r e s } } ,$ implemented as a two-layer MLP, predicts an action correction conditioned on the base policy’s latent feature $z _ { t } ,$ the base action $a _ { t } ^ { \mathrm { b a s e } }$ , and the reward model’s hidden representation $h _ { t } \colon a _ { t } ^ { \mathrm { r e s } } = \pi _ { \mathrm { r e s } } ( z _ { t } , a _ { t } ^ { \mathrm { b a s e } } , h _ { t } )$ . The final action executed by the robot is obtained by adding the residual correction to the base action: $a _ { t } ^ { \mathrm { f i n a l } } = a _ { t } ^ { \mathrm { b a s e } } + a _ { t } ^ { \mathrm { r e s } }$

We train the residual policy using a reward-weighted behavioral cloning objective that encourages the predicted residual to match the difference between the dataset action and the base action:

$$
\mathcal { L } _ { \operatorname { r e s } } = \mathbb { E } _ { t } \Big [ w _ { t } \left\| a _ { t } ^ { \operatorname { r e s } } - ( a _ { t } - a _ { t } ^ { \operatorname { b a s e } } ) \right\| ^ { 2 } \Big ] + \lambda \operatorname { \mathbb { E } } _ { t } \big [ \| a _ { t } ^ { \operatorname { r e s } } \| ^ { 2 } \big ] \thinspace .\tag{1}
$$

The first term prioritizes imitating high-quality corrections, while the second term regularizes the magnitude of the residual action to prevent overcorrection. The per-step weight is defined as $w _ { t } { = } \operatorname { e x p } ( \beta r _ { t } ) \big / \mathbb { E } _ { t } [ \operatorname { e x p } ( \beta r _ { t } ) ]$ which emphasizes samples with higher predicted preference. This objective assumes that high-quality demonstrations contain useful local corrections around the base policy’s behavior; the residual parameterization limits the finetuned policy to additive action adjustments rather than re-learning the full action distribution from scratch.

## 4 Experiments

We evaluate the proposed framework by answering three questions: whether the base policy can execute knife peeling on real produce, which sensing and data-collection choices are crucial, and whether preference-based finetuning improves the quality of successful executions.

5

<!-- page 6 of 18 -->

| Method | Succ. | Score | Time |
| --- | --- | --- | --- |
| Heuristic Planner | 20%[6,51] | 1.8 | 50 |
| VR | 20%[6,51] | 2.1 | 69.5 |
| SpaceMouse (ours) | 100%[72,100] | 8.5 | 46 |
| Kinesthetic Teaching | 100%[72,100] | 7.2 | 13.8 |
| Replay | 0%[0,28] | 1.6 | N.A. |

Table 1: Data-collection quality and efficiency. Each score is averaged over 10 cucumber trajectories; brackets show 95% confidence intervals. Only trajectories with score above 3 are counted as successes. Average time taken is only calculated from successful trajectories.

**Task definition.** The peeling task requires removing a thin, continuous layer of outer skin from a produce item using a handheld knife, while aligning with human preferences over peel thickness, continuity, smoothness, and efficiency. This task is challenging due to the subtle and highly variable boundary between skin and edible flesh, which demands precise force modulation and stable toolobject contact throughout the motion. A high-quality peel removes a consistent layer of skin with minimal thickness, avoids cutting into the underlying flesh, and maintains smooth, energy-efficient knife motion without jitter or discontinuities. To standardize evaluation across irregularly shaped produce, we define a peel segment as a single stroke executed along the principal axis of the object (i.e. the longest line passing through its centroid). Each peeling trial consists of one or more such strokes, executed sequentially around the circumference until a full side of the surface is covered. While each demonstration contains a single stroke, deployment is autonomous multi-stroke peeling, and each trial is evaluated as one episode.

**Evaluation metrics.** We evaluate peeling performance using both qualitative and quantitative metrics derived from human preference and perception, as illustrated in Appendix A. The <u>qualitative</u> metric is a holistic preference score reflecting human judgments of overall peel thickness, length, and continuity. The <u>quantitative</u> metric measures local peel thickness as perceived from the robot’s onboard sensory data. We consider a peel with a qualitative score greater than 3 to be successful.

We use 10 trials for the data-collection comparison, produce generalization tests, and sampleefficiency study, and 5 trials for the finetuning comparisons and camera and modality ablations. We report success rates with 95% Wilson score confidence intervals [43] in brackets; differences with overlapping intervals should be interpreted with caution. Implementation details and hyperparameters are provided in Appendix E.

## 4.1 Overall Performance

**Task success rates and generalization.** We evaluate peeling on three produce types: cucumbers, apples, and potatoes. For generalization, we perform two kinds of tests: (1) on <u>same produce type</u> as training data, test generalization of the peeling behavior on different start poses and diverse produce instances with small variations in size, shape, stiffness, and surface texture; (2) on <u>unseen produce types</u>, test transfer to selected held-out produce with different geometry, compliance, and texture. For all tests with same produce type, we report a success rate of 100% [72,100] across cucumber, apple, and potato. Our cucumber policy achieves 50% [24,76] success rate on zucchini, apple policy 90% [60,98] on pear, and potato policy 80% [49,94] on daikon radish. This shows transfer to selected held-out produce rather than general cross-category transfer (see Section 4.5). Transfer to the visually similar zucchini is the weakest; we hypothesize that its firmer skin and higher pulp compliance shift the contact-force profile more than for pear or daikon. Videos are available on our project website.

## 4.2 How to Collect High-Quality Data for Peeling?

**Comparison of data collection methods.** We compare our SpaceMouse-based teleoperation method with model-based planner, VR-based teleoperation [44], and kinesthetic teaching followed by replay with heuristic-based compliance parameters [31]. For each data collection method, we evaluate the quality of 10 trajectories collected using qualitative metrics defined in Section 3.3. We show the success rate, average performance and time taken for each method in Table 1; it should be interpreted as a comparison of data collection pipelines under our hardware and controller rather than as a general ranking of teleoperation interfaces. The model-based planner plans a knife pose trajectory along the

6

<!-- page 7 of 18 -->

<table><tr><td rowspan="2">Method</td><td colspan="2">Apple</td><td colspan="2">Potato</td></tr><tr><td>Succ.</td><td>Score</td><td>Succ.</td><td>Score</td></tr><tr><td>Ours</td><td>100 [57,100]</td><td>7.1</td><td>100 [57,100]</td><td>7.3</td></tr><tr><td>Base Only</td><td>60 [23,88]</td><td>3.8</td><td>80 [38,96]</td><td>5.9</td></tr><tr><td>Quan. R.</td><td>40[12,77]</td><td>3.8</td><td>60 [23,88]</td><td>4.0</td></tr><tr><td>Qual. R.</td><td>0[0,43]</td><td>1.4</td><td>60 [23,88]</td><td>4.4</td></tr><tr><td>IQL-w</td><td>0[0,43]</td><td>0.2</td><td>0[0,43]</td><td>2.6</td></tr></table>

Table 2: Finetuning baseline comparison. Success rates (%) with 95% confidence intervals and average scores on apples and potatoes, over 5 trials each.

<table><tr><td rowspan="2">Reward</td><td colspan="2">Apple</td><td colspan="2">Potato</td></tr><tr><td>Succ.</td><td>Score</td><td>Succ.</td><td>Score</td></tr><tr><td>Ours</td><td>100[57,100]</td><td>7.1</td><td>100 [57,100]</td><td>7.3</td></tr><tr><td>PS+B</td><td>0[0,43]</td><td>0.0</td><td>0 [0,43]</td><td>0.0</td></tr><tr><td>P60+FG</td><td>0[0,43]</td><td>1.0</td><td>20[4,62]</td><td>3.8</td></tr><tr><td>PT+FG</td><td>40[12,77]</td><td>2.3</td><td>0[0,43]</td><td>1.2</td></tr></table>

Table 3: Reward design. Reward density over time – per-step (PS), per-60-steps (P60), or per-trajectory (PT) – and in value – binary (B) or fine-grained (FG). Ours is PS+FG.

<table><tr><td rowspan="2">Method</td><td colspan="2">Apple</td><td colspan="2">Potato</td></tr><tr><td>Succ.</td><td>Score</td><td>Succ.</td><td>Score</td></tr><tr><td>Ours</td><td>100 [57,100]</td><td>7.1</td><td>100 [57,100]</td><td>7.3</td></tr><tr><td>One-Step</td><td>0 [0,43]</td><td>1.2</td><td>60[23,88]</td><td>4.6</td></tr><tr><td>Filter</td><td>0[0,43]</td><td>1.0</td><td>80 [38,96]</td><td>5.2</td></tr></table>

Table 4: Using the learned reward. One-step advantage instead of raw reward (One-Step), and finetuning only on high-reward steps selected by a hard threshold (Filter).

<table><tr><td rowspan="2">Training</td><td colspan="2">Apple</td><td colspan="2">Potato</td></tr><tr><td>Succ.</td><td>Score</td><td>Succ.</td><td>Score</td></tr><tr><td>Ours</td><td>100[57,100]</td><td>7.1</td><td>100 [57,100]</td><td>7.3</td></tr><tr><td>Scratch</td><td>0 [0,43]</td><td>0.4</td><td>0[0,43]</td><td>0.0</td></tr><tr><td>No Res.</td><td>0 [0,43]</td><td>1.2</td><td>40[12,77]</td><td>3.0</td></tr></table>

Table 5: Training scheme. Reward-weighted training from scratch (Scratch) and finetuning the base policy without a residual network (No Res.), vs. our frozen base policy with a residual network.

object surface from a third-view point cloud (details in Appendix F). Since this baseline explicitly encodes a surface-following heuristic, it can peel with human-in-the-loop correction of the next desired knife pose. However, without online correction, it easily fails under variations of object geometries and surface properties – motivating a closed-loop, fully autonomous policy. Details on other data collection methods are provided in Appendix F. In our setup, SpaceMouse teleoperation – without additional modifications like adaptive compliance or haptic feedback – provides an efficient way to collect high-quality data for the challenging task of peeling with a knife.

## 4.3 How to Learn High-Performance Peeling Policies?

Ablation studies on camera placement (Table 9), data modalities (Table 10), and sample efficiency (Table 11) are detailed in Appendix G; grayscale vision and force-torque sensing each improve both success rate and average score, and using both wrist cameras yields the highest average score.

## 4.4 How to Align Learned Policies with Human Preference?

**Reward model validation.** On a held-out test set (20% of trajectories), the learned reward model closely tracks the human labels (Spearman $\rho = 0 . 8 5$ , Pearson r = 0.88, over 90% pairwise ranking accuracy). Samples where it deviates from the human labels are mostly ones the annotator also found ambiguous; we attribute this robustness to the labels reflecting a holistic assessment of concrete factors (e.g. peel thickness and length) rather than arbitrary taste.

**Comparison with baselines.** Our final policy is finetuned with both quantitative and qualitative rewards. To ensure fairness of comparison, we train all policies with the same dataset and compare against four baselines to isolate the role of finetuning and training objective: <u>Base Only</u>, the base policy without finetuning; <u>Quantitative Reward</u>, which finetunes using only the quantitative preference reward; <u>Qualitative Reward</u>, which finetunes using only the qualitative preference reward; and <u>IQL-weighted</u>, which trains critic networks following IQL [45], estimates Q and V , computes perstep advantages as $A = Q - V$ , and uses advantage-weighted supervised finetuning to emphasize actions that are relatively better than the policy’s expected behavior at the same state. We choose IQL-weighted as the external baseline because it uses the same learned reward model as our approach: our goal is to isolate the effect of the two-stage residual formulation under a shared reward rather than to propose a new preference learning algorithm, which we complement with ablations (Tables 3–5).

7

<!-- page 8 of 18 -->

We show quantitative results in Table 2 and qualitative comparison in Figure 3. In these experiments, reward-weighted supervised finetuning gives better performance than the offline RL-style criticguided finetuning variant with implicit Q-learning [45], while exhibiting better training stability. Using both reward components is also necessary: on apple, finetuning with only the quantitative or only the qualitative reward reaches 40% and 0% success, respectively. Results on apple are close to binary across Tables 2–5, unlike potato: apple peels have a narrower range of acceptable thickness, a more slippery skin, and larger curvature, so suboptimal policies fail immediately, whereas potato peels tolerate more imprecision.

**Designing human preference scores.** We explore two main design choices for representation of human preference: density across time horizon (per-step vs per-60- steps vs per-trajectory) and density in value (binary vs fine-grained). While denser rewards might provide better local credit assignment, they increase annotation effort. Empirically, we find the right balance lies at per-step, fine-grained reward values – where labor cost can be offset by learning a reward function from a small number of hand-annotated data (see details in Section 3.3). In Table 3, we show the quantitative comparison of finetuned policy performance from different reward designs.

![Image block](doc:bdfe06b/tier:basic/page:8/block:3)

Figure 3: Qualitative comparison with baselines. The peel quality of our policy is substantially higher than that of the baselines, even when both are counted as success, as indicated by the qualitative score (top right corner of each image).

**Utilizing learned reward model.** Given a reward model that can assign a per-step score to a trajectory, a key question is how to convert this learning signal into a policy update effectively. In addition to our final approach, we compare two alternatives: (A) <u>One-Step Advantage</u>: in-

stead of using the raw reward, we calculate a trajectory-centered “advantage” by first computing a trajectory baseline $b _ { \tau }$ , then forming a per-step advantage $A _ { t } = r _ { t }   -   b _ { \tau }$ , enabling more localized credit assignment when weighting behavior cloning updates. (B) <u>Binary Filtering</u>: instead of applying smooth per-step weighting via an exponential preference-based weight, we hard-select high-scoring steps using a binary filter, retaining only a fixed top fraction according to the preference reward, and finetune uniformly on the remaining samples without any additional weighting. Empirical results are shown in Table 4; our approach performs best among these tested ways of using the learned reward.

**Choosing the right training scheme.** Finally, we investigate two important design choices regarding training: (1) whether to use a residual network, and (2) whether to finetune on a frozen base policy or train from scratch. Our final policy freezes the base policy and learns only the residual correction. We compare the performance with two baselines: (1) <u>No Residual</u>: directly finetuning the base policy; (2) <u>From Scratch</u>: learning the policy from scratch with reward weighting. Empirical results are shown in Table 5. Both the two-stage training and the residual network are important for stable performance. We attribute this to the residual parameterization preserving the contact behavior of the frozen base policy, whereas the alternatives must re-learn the full action distribution from limited data.

## 4.5 Failure Cases

We systematically collect and study the failure cases. In addition to cutting too low and cutting too high (qualitative scores 1 and 2), failures occur when the learned policy encounters produce whose geometry, compliance, or surface texture changes the contact condition beyond what is represented in the demonstrations. For example, in our video, we show failures when deploying cucumber policy to apple, apple to potato, and potato to cucumber. These failures indicate that the method still assumes overlap between the training demonstrations and deployment conditions; extending transfer across larger material and shape shifts remains open.

8

<!-- page 9 of 18 -->

## 5 Conclusion

In this work, we propose a two-stage approach to learn knife-based peeling from real-world demonstrations and human preference labels. The key idea is to first learn a contact-maintaining peeling skill from force-aware demonstration data, then refine the policy’s motion quality with a reward model learned from human-evaluated quality labels. Across cucumbers, apples, and potatoes, our experiments show same-produce success from 50–200 trajectories, zero-shot transfer to selected held-out produce, and improved apple and potato performance after preference-based finetuning.

## 6 Limitations and Future Work

While our framework demonstrates promising performance on knife-based peeling, a key limitation is its reliance on manually collected, high-quality demonstrations. Improving scalability is therefore an important direction for future work. One promising extension is to incorporate online reinforcement learning as a finetuning stage, which recent work has shown to be effective for refining real-world manipulation policies [46–48]. Another direction is to reduce reliance on fully human teleoperation by adopting mixed-autonomy data collection, for example by combining model-based planners with intermittent human intervention, thereby lowering human effort while maintaining data quality. The reward design also involves manual effort: the label-to-reward mappings and weights are set per produce type, and all labels come from a single expert annotator; adapting rewards to new produce or other users, and modeling annotator disagreement, remain open. In addition, our comparisons use 5 or 10 real-world trials per condition, limiting confidence in smaller performance differences.

Beyond scalability, several modifications could further improve overall system performance. First, inspired by advances in large language model alignment, more expressive reward parameterizations – such as ranking-based or listwise rewards – may enable stronger alignment with human notions of task quality. Second, perception remains a bottleneck: augmenting the sensing setup with additional viewpoints (e.g. a front-facing camera) could improve estimation of peel thickness and surface quality. While orthogonal to this work, continued progress in depth sensing hardware and segmentation models would further benefit such systems.

More broadly, by introducing both qualitative and quantitative evaluation metrics for knife-based peeling and demonstrating how to learn an effective reward model from them, this work opens the door to systematic studies of the trade-off between data quality and data quantity in preference-based robot learning.

Finally, a practical limitation of real-world food manipulation research is the generation of food waste. We hope future work will explore reusable “surrogate produce” or improved simulation and sim-to-real transfer methods that enable similar experimentation with reduced environmental cost.

## Acknowledgments

We thank the authors of the open-source repositories that informed our implementation of the compliant controller on the Kinova Gen3 [37, 38, 49] for their technical guidance. We are grateful to Yifan Hou for initial advice on compliant controller implementation and for sharing resources related to mount design. We also thank Pingchuan Ma for assistance with photography and videography.

## References

[1] H.-S. Fang, C. Wang, H. Fang, M. Gou, J. Liu, H. Yan, W. Liu, Y. Xie, and C. Lu. AnyGrasp: Robust and efficient grasp perception in spatial and temporal domains. IEEE Transactions on Robotics, 39(5):3929–3945, 2023.

[2] T. Lin, K. Sachdev, L. Fan, J. Malik, and Y. Zhu. Sim-to-real reinforcement learning for vision-based dexterous manipulation on humanoids. In Proceedings of The 9th Conference on Robot Learning, volume 305 of Proceedings of Machine Learning Research, pages 4926–4940. PMLR, 2025.

9

<!-- page 10 of 18 -->

[3] R. Wang, J. Zhang, J. Chen, Y. Xu, P. Li, T. Liu, and H. Wang. DexGraspNet: A largescale robotic dexterous grasp dataset for general objects based on simulation. In 2023 IEEE International Conference on Robotics and Automation (ICRA), pages 11359–11366. IEEE, 2023.

[4] T. G. W. Lum, M. Matak, V. Makoviychuk, A. Handa, A. Allshire, T. Hermans, N. D. Ratliff, and K. Van Wyk. DextrAH-G: Pixels-to-action dexterous arm-hand grasping with geometric fabrics. In Proceedings of The 8th Conference on Robot Learning, volume 270 of Proceedings of Machine Learning Research, pages 3182–3211. PMLR, 2025.

[5] Physical Intelligence, K. Black, N. Brown, J. Darpinian, K. Dhabalia, D. Driess, A. Esmail, M. Equi, C. Finn, N. Fusai, et al. π<sub>0</sub>.5: a vision-language-action model with open-world generalization. arXiv preprint arXiv:2504.16054, 2025.

[6] P. F. Christiano, J. Leike, T. Brown, M. Martic, S. Legg, and D. Amodei. Deep reinforcement learning from human preferences. Advances in neural information processing systems, 30, 2017.

[7] C. Wirth, R. Akrour, G. Neumann, and J. Furnkranz. A survey of preference-based reinforcement ¨ learning methods. Journal of Machine Learning Research, 18(136):1–46, 2017.

[8] J. Furnkranz and E. H ¨ ullermeier. Pairwise preference learning and ranking. In ¨ European conference on machine learning, pages 145–156. Springer, 2003.

[9] Y. Chang, X. Wang, J. Wang, Y. Wu, L. Yang, K. Zhu, H. Chen, X. Yi, C. Wang, Y. Wang, et al. A survey on evaluation of large language models. ACM transactions on intelligent systems and technology, 15(3):1–45, 2024.

[10] B. Ibarz, J. Leike, T. Pohlen, G. Irving, S. Legg, and D. Amodei. Reward learning from human preferences and demonstrations in Atari. Advances in neural information processing systems, 31, 2018.

[11] J. Hejna, R. Rafailov, H. Sikchi, C. Finn, S. Niekum, W. B. Knox, and D. Sadigh. Contrastive preference learning: learning from human feedback without RL. In International Conference on Learning Representations, pages 18770–18798, 2024.

[12] D. J. Hejna III and D. Sadigh. Few-shot preference learning for human-in-the-loop RL. In Conference on Robot Learning, pages 2014–2025. PMLR, 2023.

[13] K. Lee, L. Smith, and P. Abbeel. PEBBLE: Feedback-efficient interactive reinforcement learning via relabeling experience and unsupervised pre-training. In Proceedings of the 38th International Conference on Machine Learning, volume 139 of Proceedings of Machine Learning Research, pages 6152–6163. PMLR, 2021.

[14] Y. Chen, D. K. Jha, M. Tomizuka, and D. Romeres. FDPP: Fine-tune diffusion policy with human preference. arXiv preprint arXiv:2501.08259, 2025.

[15] Y. Watanabe, K. Nagahama, K. Yamazaki, K. Okada, and M. Inaba. Cooking behavior with handling general cooking tools based on a system integration for a life-sized humanoid robot. Paladyn, Journal of Behavioral Robotics, 4(2):63–72, 2013.

[16] C. Dong, L. Yu, M. Takizawa, S. Kudoh, and T. Suehiro. Food peeling method for dual-arm cooking robot. In 2021 IEEE/SICE International Symposium on System Integration (SII), pages 801–806. IEEE, 2021.

[17] H. Xue, J. Ren, W. Chen, G. Zhang, Y. Fang, G. Gu, H. Xu, and C. Lu. Reactive diffusion policy: Slow-fast visual-tactile policy learning for contact-rich manipulation. In Proceedings of Robotics: Science and Systems (RSS), 2025.

10

<!-- page 11 of 18 -->

[18] T. Chen, E. Cousineau, N. Kuppuswamy, and P. Agrawal. Vegetable peeling: A case study in constrained dexterous manipulation. arXiv preprint arXiv:2407.07884, 2024.

[19] R. Ye, Y. Hu, Y. A. Bian, L. Kulm, and T. Bhattacharjee. MORPHeus: a multimodal onearmed robot-assisted peeling system with human users in-the-loop. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 9540–9547. IEEE, 2024.

[20] P. Long, W. Khalil, and P. Martinet. Force/vision control for robotic cutting of soft materials. In 2014 IEEE/RSJ international conference on intelligent robots and systems, pages 4716–4721. IEEE, 2014.

[21] X. Mu, Y. Xue, and Y.-B. Jia. Dexterous robotic cutting based on fracture mechanics and force control. IEEE Transactions on Automation Science and Engineering, 2023.

[22] X. Mu, Y. Xue, and Y.-B. Jia. Robotic cutting: Mechanics and control of knife motion. In 2019 International Conference on Robotics and Automation (ICRA), pages 3066–3072. IEEE, 2019.

[23] P. Jamdagni and Y.-B. Jia. Robotic cutting of fruits and vegetables: Modeling the effects of deformation, fracture toughness, knife edge geometry, and motion. IEEE Transactions on Robotics, 2024.

[24] B. Yang, H. Wang, W. Chen, and Z. Wang. Vision-based cutting control of deformable objects. In 2016 IEEE International Conference on Real-time Computing and Robotics (RCAR), pages 650–655. IEEE, 2016.

[25] L. Han, H. Wang, Z. Liu, W. Chen, and X. Zhang. Vision-based cutting control of deformable objects with surface tracking. IEEE/ASME Transactions on Mechatronics, 26(4):2016–2026, 2020.

[26] A. Straizys, M. Burke, and S. Ramamoorthy. Surfing on an uncertain edge: Precision cutting of ˇ soft tissue using torque-based medium classification. In 2020 IEEE International Conference on Robotics and Automation (ICRA), pages 4623–4629. IEEE, 2020.

[27] Z. Xu, Z. Xian, X. Lin, C. Chi, Z. Huang, C. Gan, and S. Song. RoboNinja: Learning an adaptive cutting policy for multi-material objects. In Proceedings of Robotics: Science and Systems (RSS), 2023.

[28] Z. He, H. Fang, J. Chen, H.-S. Fang, and C. Lu. FoAR: Force-aware reactive policy for contact-rich robotic manipulation. IEEE Robotics and Automation Letters, 2025.

[29] W. Liu, J. Wang, Y. Wang, W. Wang, and C. Lu. ForceMimic: Force-centric imitation learning with force-motion capture system for contact-rich manipulation. In 2025 IEEE International Conference on Robotics and Automation (ICRA), pages 1105–1112. IEEE, 2025.

[30] C. Chen, Z. Yu, H. Choi, M. Cutkosky, and J. Bohg. DexForce: Extracting force-informed actions from kinesthetic demonstrations for dexterous manipulation. IEEE Robotics and Automation Letters, 2025.

[31] Y. Hou, Z. Liu, C. Chi, E. Cousineau, N. Kuppuswamy, S. Feng, B. Burchfiel, and S. Song. Adaptive compliance policy: Learning approximate compliance for diffusion guided control. In 2025 IEEE International Conference on Robotics and Automation (ICRA), pages 4829–4836. IEEE, 2025.

[32] E. Heiden, M. Macklin, Y. S. Narang, D. Fox, A. Garg, and F. Ramos. DiSECt: A Differentiable Simulation Engine for Autonomous Robotic Cutting. In Proceedings of Robotics: Science and Systems, Virtual, July 2021. [doi:10.15607/RSS.2021.XVII.067](http://dx.doi.org/10.15607/RSS.2021.XVII.067).

[33] X. Zhang, C. Wang, L. Sun, Z. Wu, X. Zhu, and M. Tomizuka. Efficient sim-to-real transfer of contact-rich manipulation skills with online admittance residual learning. In Conference on Robot Learning, pages 1621–1639. PMLR, 2023.

11

<!-- page 12 of 18 -->

[34] X. Zhang, M. Tomizuka, and H. Li. Bridging the sim-to-real gap with dynamic compliance tuning for industrial insertion. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 4356–4363. IEEE, 2024.

[35] H. Yin, A. Varava, and D. Kragic. Modeling, learning, perception, and control methods for deformable object manipulation. Science Robotics, 6(54):eabd8803, 2021.

[36] G. Sochacki, X. Zhang, A. Abdulali, and F. Iida. Towards practical robotic chef: Review of relevant work and future challenges. Journal of Field Robotics, 41(5):1596–1616, 2024.

[37] A. L. Mitchell, T. Flatscher, and I. Posner. Task and joint space dual-arm compliant control, 2025. URL [https://arxiv.org/abs/2504.21159](https://arxiv.org/abs/2504.21159).

[38] J. Wu, W. Chong, R. Holmberg, A. Prasad, Y. Gao, O. Khatib, S. Song, S. Rusinkiewicz, and J. Bohg. TidyBot++: An open-source holonomic mobile manipulator for robot learning. In Conference on Robot Learning, 2024.

[39] N. Ravi, V. Gabeur, Y.-T. Hu, R. Hu, C. Ryali, T. Ma, H. Khedr, R. Radle, C. Rolland, ¨ L. Gustafson, E. Mintun, J. Pan, K. V. Alwala, N. Carion, C.-Y. Wu, R. Girshick, P. Dollar, and ´ C. Feichtenhofer. SAM 2: Segment anything in images and videos. In International Conference on Learning Representations, pages 28085–28128, 2025.

[40] C. Chi, Z. Xu, C. Pan, E. Cousineau, B. Burchfiel, S. Feng, R. Tedrake, and S. Song. Universal manipulation interface: In-the-wild robot teaching without in-the-wild robots. In Proceedings of Robotics: Science and Systems (RSS), 2024.

[41] K. He, X. Zhang, S. Ren, and J. Sun. Deep residual learning for image recognition. In CVPR, 2016.

[42] C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, and S. Song. Diffusion policy: Visuomotor policy learning via action diffusion. In RSS, 2023.

[43] E. B. Wilson. Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association, 22(158):209–212, 1927.

[44] T. Lin, Y. Zhang, Q. Li, H. Qi, B. Yi, S. Levine, and J. Malik. Learning visuotactile skills with two multifingered hands. In 2025 IEEE International Conference on Robotics and Automation (ICRA), pages 5637–5643. IEEE, 2025.

[45] I. Kostrikov, A. Nair, and S. Levine. Offline reinforcement learning with implicit Q-learning. In International Conference on Learning Representations, 2022.

[46] L. Ankile, Z. Jiang, R. Duan, G. Shi, P. Abbeel, and A. Nagabandi. Residual off-policy RL for finetuning behavior cloning policies. arXiv preprint arXiv:2509.19301, 2025.

[47] W. Xiao, H. Lin, A. Peng, H. Xue, T. He, Y. Xie, F. Hu, J. Wu, Z. Luo, L. Fan, et al. Self-improving vision-language-action models with data generation via residual RL. arXiv preprint arXiv:2511.00091, 2025.

[48] Y. Li, X. Ma, J. Xu, Y. Cui, Z. Cui, Z. Han, L. Huang, T. Kong, Y. Liu, H. Niu, et al. GR-RL: Going dexterous and precise for long-horizon robotic manipulation. arXiv preprint arXiv:2512.01801, 2025.

[49] R. Madan, R. K. Jenamani, and S. W. Han. gen3 compliant controllers: ROS package providing compliant controllers for the Kinova Gen3 arm. [https://github.com/empriselab/gen3\_compliant\_controllers](https://github.com/empriselab/gen3_compliant_controllers), 2024.

12

<!-- page 13 of 18 -->

A Reward Metric Visualizations

![Image block](doc:bdfe06b/tier:basic/page:13/block:2)

Figure 4: Front-view visualization of qualitative score metric. We use integer scores from 0 to 9 (the higher the better) to capture subjective human preferences based on the overall visual appearance of the peel.

![Image block](doc:bdfe06b/tier:basic/page:13/block:4)

Figure 5: Wrist-view visualization of quantitative score metric. We use six discrete thickness categories, where nominal denotes the most desired thickness. Details of how these categories are mapped to normalized scalar rewards can be found in Appendix C.

13

<!-- page 14 of 18 -->

## B Compliant Controller Details

We execute policy commands using a torque-level joint-space impedance controller with internal compliance adaptation. The controller runs at $\Delta t = 0 . 0 0 2   \mathrm { s }   ( 5 0 0   \mathrm { H z } )$ and outputs joint torques at each control step. All gain matrices $( K _ { p } , K _ { d } , K _ { r } , K _ { l } , K _ { l p } )$ are diagonal and positive definite unless otherwise specified.

Given desired joint trajectories $( q _ { d } ^ { t } , \dot { q } _ { d } ^ { t } )$ generated by an online trajectory generator and sensed joint states $( q _ { s } ^ { t } , \dot { q } _ { s } ^ { t } , \tau _ { s } ^ { t } )$ , we first compute a task tracking torque

$$
\begin{array} { r } { \tau _ { \mathrm { t a s k } } ^ { t } = - K _ { p } \big ( q _ { n } ^ { t } - q _ { d } ^ { t } \big ) - K _ { d } \big ( \dot { q } _ { n } ^ { t } - \dot { q } _ { d } ^ { t } \big ) + g ( q _ { s } ^ { t } ) , } \end{array}\tag{2}
$$

where $q _ { n } ^ { t } , \dot { q } _ { n } ^ { t }$ denote internal nominal joint states and $g ( q _ { s } ^ { t } )$ is the gravity compensation torque computed from the sensed joint configuration.

To induce compliance under external contact, the nominal joint acceleration is updated according to the discrepancy between the commanded torque and the measured joint torque, $\ddot { q } _ { n } ^ { t } = K _ { r } ^ { - 1 } \big ( \tau _ { \mathrm { t a s k } } ^ { t } -$ $\tau _ { s } ^ { f , t } )$ , where $K _ { r }$ is a diagonal stiffness matrix and $\tau _ { s } ^ { f , t }$ is a low-pass filtered version of the sensed torque, $\tau _ { s } ^ { f , t } = \alpha   \tau _ { s } ^ { t } + \widetilde { ( 1 - \alpha ) }   \tau _ { s } ^ { f , t - 1 }$ . This formulation allows the nominal trajectory to adapt when sustained torque discrepancies are observed, effectively introducing admittance-like compliance while retaining torque-level control.

The nominal joint velocity and position are updated using semi-implicit Euler integration, $\dot { q } _ { n } ^ { t + 1 } =$ $\dot { q } _ { n } ^ { t } + \ddot { q } _ { n } ^ { t }   \Delta t$ and $q _ { n } ^ { t + 1 } = q _ { n } ^ { t } + \dot { q } _ { n } ^ { t + 1 }   \Delta t$

To reduce drift between nominal and sensed trajectories during prolonged contact, we apply a friction-like coupling term

$$
\tau _ { f } ^ { t } = K _ { r } K _ { l } \Big ( ( \dot { q } _ { n } ^ { t } - \dot { q } _ { s } ^ { t } ) + K _ { l p } ( q _ { n } ^ { t } - q _ { s } ^ { t } ) \Big ) ,\tag{3}
$$

which damps relative motion and improves stability by softly pulling the nominal state toward the sensed state.

The final commanded torque is $\tau _ { c } ^ { t } = \tau _ { \mathrm { t a s k } } ^ { t } + \tau _ { f } ^ { t }$

Based on this formulation, the controller parameters used in our experiments are listed in Table 6.

| α | 0.01 |
| --- | --- |
| $K _ { r }$ | [0.3, 0.3, 0.3, 0.3, 0.18, 0.18, 0.18] |
| $K _ { l }$ | [106.2, 100.8, 106.2, 106.2, 131.4, 106.2, 106.2] |
| $K _ { l p }$ | [11.89, 25.52, 22.0, 22.0, 22.0, 22.0, 22.0] |
| $K _ { p }$ | [382.2, 296.4, 347.1, 400.0, 200.0, 200.0, 200.0] |
| $K _ { d }$ | [21.0, 17.5, 10.0, 10.0, 5.0, 5.0, 5.0] |

Table 6: Impedance controller parameters.

## C Reward Design Details

We use a hybrid reward formulation that combines quantitative and qualitative components. Each demonstration is annotated at two temporal resolutions: a segment-level quantitative score measuring relative peeling thickness, and a trajectory-level qualitative score capturing overall execution preference. Both label-to-reward mappings are structured lookup tables ordered by physical desirability rather than free hyperparameters: the quantitative reward peaks at the nominal thickness and decreases as the peel deviates from it in either direction, and the qualitative reward follows the same monotonic ordinal rubric for all produce. Apple and potato differ only in the quantitative reward scale (Table 7) and the reward weight α (Section C.3), because a given absolute thickness is penalized more on thin-skinned apples than on potatoes.

14

<!-- page 15 of 18 -->

## C.1 Quantitative reward

Quantitative scores are provided at the segment level (2 Hz). We use six discrete thickness categories (Figure 5): below nominal, nominal, slightly above nominal, above nominal, excessive, and N/A. These categories are mapped to normalized scalar rewards $\mathcal { R } _ { \mathrm { q u a n t } } \in [ 0 , 1 ]$ via task-specific lookup tables for apple and potato (Table 7).

| Quantitative label | Apple R<sub>quant</sub> | Potato R<sub>quant</sub> |
| --- | --- | --- |
| below nominal | 0.3 | 0.5 |
| nominal | 1.0 | 1.0 |
| slightly above nominal | 0.8 | 0.5 |
| above nominal | 0.3 | 0.1 |
| excessive | 0.0 | 0.0 |
| N/A | 0.0 | 0.0 |

Table 7: Quantitative reward mapping for apple and potato.

Quantitative rewards are converted into per-step signals by uniformly assigning the segment reward to all frames within the segment. To reduce boundary discontinuities, we apply a lightweight linear smoothing over the O overlapping frame pairs between adjacent segments. For the i-th overlap $( i = 0 , \ldots , O - 1 )$ , we interpolate as $\alpha _ { i } = ( i + 1 ) / ( O + 1 )$ and $r \gets \left( 1 - \alpha _ { i } \right) r _ { \mathrm { p r e v } } + \alpha _ { i }   r _ { \mathrm { n e x t } }$ , then assign the interpolated value symmetrically to both sides of the segment boundary.

## C.2 Qualitative reward

Each trajectory additionally receives a single qualitative preference score in the range [0, 9] (Figure 4), reflecting overall execution quality such as consistency, smoothness, and perceived preference. The qualitative score is mapped to a normalized scalar reward $\mathcal { R } _ { \mathrm { q u a l } }   \in   [ 0 , 1 ]$ using the task-specific lookup table shown in Table 8.

| Qualitative score | Descriptor | Apple R<sub>qual</sub> | Potato R<sub>qual</sub> |
| --- | --- | --- | --- |
| 0 | discard | 0.0 | 0.0 |
| 1 | too low | 0.1 | 0.1 |
| 2 | too high | 0.2 | 0.2 |
| 3 | too short | 0.3 | 0.3 |
| 4 | short, thick | 0.4 | 0.4 |
| 5 | short, thin | 0.5 | 0.5 |
| 6 | mid, thick | 0.6 | 0.6 |
| 7 | long, thick | 0.8 | 0.8 |
| 8 | mid, thin | 0.9 | 0.9 |
| 9 | long, thin | 1.0 | 1.0 |

Table 8: Qualitative reward mapping for apple and potato.

## C.3 Combined reward

At each timestep, the final reward is computed by combining quantitative and qualitative components:

$$
r = \left\{ \begin{aligned} & \mathcal{R}_{ quant }, & &  if   \mathcal{R}_{ quant } < \tau, \\ & \alpha   \mathcal{R}_{ quant } + \left( 1 - \alpha \right) \mathcal{R}_{ quall }, & &  otherwise . \end{aligned} \right.\tag{4}
$$

In all experiments, we set $\tau   =   0 . 1$ and use segment length $L   =   1 5$ with overlap $O   =   3$ . The weighting parameter α is set to 0.85 for the apple task and 0.75 for the potato task.

## D IK Solver Details

To produce smoother end-effector motion in Cartesian space, we implement a weighted least-squares inverse kinematics (IK) solver that dynamically adjusts how much each joint moves. Instead of

15

<!-- page 16 of 18 -->

treating all joints equally, it assigns adaptive weights computed from the Jacobian to penalize joints that cause large leverage, favoring distal joints (elbow/wrist) over proximal ones (base/shoulder). Our solver also uses a weighted null-space projector to stay close to the default pose without reintroducing jitter or violating the smoothness constraint.

## E Training Details and Hyperparameters

**Training details.** To train the final policies, we collect 50, 150, and 200 demonstrations for cucumber, apple, and potato, respectively, with each demonstration consisting of a single peel stroke; ablation studies in Appendix G use the numbers of trajectories specified there. All RGB-D observations are resized to (120, 160, 4) in height, width, and channels. Force-torque measurements from the ATI sensor are represented as a 6-dimensional vector, and proprioceptive input consists of a 7-dimensional joint-angle vector. The visual encoder is a ResNet-18 with a 64-dimensional output. The state encoder is a two-layer feedforward network with hidden dimension 64 and output dimension 64. We apply dropout with rate 0.1 to mitigate overfitting. For the diffusion policy, we use a two-layer feedforward denoising network with hidden dimension 64, which predicts 6-dimensional end-effector actions.

## F Data Collection Method Details

**Model-based planner.** We use a calibrated third-view L515 LiDAR camera to capture RGBD images of the peeling scene, and implement a planner based on visual inputs. Specifically, we first extract a segmented point cloud of the object, plan a dense trajectory on its surface with 20 waypoints, extract surface normal of the object at each waypoint, calculate the desired knife pose trajectory, and solve for the desired joint trajectory using IK. A visualization of the planning procedure is shown in Figure 6.

![Image block](doc:bdfe06b/tier:basic/page:16/block:6)

Figure 6: Model-based planner. A visualization of the planning procedure of our heuristic planner. We use a calibrated third-view LiDAR camera to capture the scene, extract a segmented point cloud of the object, and plan a dense trajectory on its surface that represents the peeling path. We then calculate the desired knife pose trajectory based on the surface normal of each waypoint on the path, and execute the planned trajectory with human-in-the-loop correction of knife pose via keyboard control (e.g. +20 degrees in yaw).

**VR teleoperation.** The <u>VR teleoperation</u> baseline is implemented following prior work [44]. We find that it performs much worse than SpaceMouse teleoperation on this peeling task. Reasonably, the instability of the physical action of holding the VR controllers and the noise in VR tracking performance both prevent teleoperator from reaching the precision and delicacy required for peeling.

**Kinesthetic teaching.** We evaluate <u>kinesthetic teaching</u> in two stages: first, collection of position trajectories; second, trajectory replay with hand-tuned compliance parameters using heuristics similar to ACP [31]. This is for fairer comparison with other methods, since trajectories collected with kinesthetic teaching have different effective compliance parameters from the original ones used by controller and cannot be simply recovered. From the results, we draw three findings: (1) it is substantially faster to collect peeling data with kinesthetic teaching; (2) its raw data quality is only mildly lower than that with SpaceMouse (Table 1) – likely because guiding the arm by hand requires strenuous yet precise muscle control; (3) however, replaying the collected trajectories fails entirely, even after extensive parameter tuning, because the effective compliance parameters during collection cannot be recovered for autonomous execution. Therefore, despite being faster, kinesthetic teaching does not yield usable training data in our setup, and we use SpaceMouse teleoperation instead.

16

<!-- page 17 of 18 -->

## G Observation and Action Space Design Details

![Image block](doc:bdfe06b/tier:basic/page:17/block:2)

Figure 7: End-effector mount. A CAD visualization of our custom end-effector mount design, including an arm connector, a force-torque sensor plate, two camera mounts, and a knife mount.

Table 9: **Wrist camera.** We study the relative importance of two wrist cameras on potato data. Interestingly, the before camera contributes to policy performance more than the after camera, suggesting the benefit of learning from a less occluded view.

Table 10: **Data modalities.** We denote grayscale RGB images as gRGB, original RGB images as RGB, depth images as D, and force-torque readings as F. Visual observation with grayscaled RGB and force-torque observation are both important.

| Num Cam | Success % | Avg. Score |
| --- | --- | --- |
| Both | 80[38,96] | 5.9 |
| Before Only | 100[57,100] | 4.8 |
| After Only | 60[23,88] | 3.2 |

| Modality | Success % | Avg. Score |
| --- | --- | --- |
| gRGB, D, F | 80[38,96] | 5.9 |
| gRGB, D | 60[23,88] | 5.2 |
| RGB, D, F | 0[0,43] | 1.6 |
| F | 0[0,43] | 0.6 |

Table 11: **Sample efficiency.** We study the correlation between number of trajectories and policy performance on potato data. We find that performance improves almost linearly in terms of both success rate and qualitative score as number of trajectories increases until success rate reaches 80%.

| Num Traj | Success % | Avg. Score |
| --- | --- | --- |
| 200 (100%) | 80[49,94] | 5.9 |
| 100 (50%) | 60[31,83] | 4.4 |
| 40 (20%) | 10[2,40] | 2.4 |

**Designing observation and action spaces.** We compare important design choices in camera placement, number of cameras, and choice of data modalities that enable precise, adaptive and generalizable peeling. For each design choice, we perform ablation experiments by comparing the task success rate and generalization. Results for each policy are obtained from running 5 evaluation trials with the best performing checkpoint on potatoes.

• Wrist camera: As shown in Figure 7, we attach two wrist cameras to the end effector mount. Subtly, since our peeling direction is fixed, one camera always capture the object and knife view slightly before the current peeling action, while the other camera always capture the object and knife view slightly after. In Table 9, we present an ablation study comparing using both cameras, only the before camera, and only the after camera. Using both cameras yields the highest average score (5.9, vs. 4.8 and 3.2 for a single camera), although the before-only policy succeeds in more of the 5 trials; this is reasonable since two cameras provide more information, including implicit 3D information. Furthermore, we find that the before camera contributes to policy performance more than the after camera. We hypothesize this is because the before camera captures a less occluded view of the contact between knife edge and produce than the after camera, due to the produce’s curved geometry.

• Data modalities: Our policy takes three types of sensing modalities as inputs: proprioception, vision, and touch. For vision, we use RGBD images where the original colored RGB is converted to grayscale. In Table 10, we quantitatively investigate how the input modalities affect policy performance. Results show that it is important to (1) use both visual and force-torque observations, and (2) convert RGB to grayscale. We reason that (1) is because of the force-sensitive and positionsensitive nature of our peeling task, and (2) because grayscale image input forces the policy to focus on geometric features rather than produce texture, greatly aiding generalization.

**Sample efficiency.** We study the efficiency of learning by empirically evaluating the correlation between number of demonstrations and policy performance on potato. The results are shown in

17

<!-- page 18 of 18 -->

Table 11. For potato peeling, 200 trajectories are needed to reach 80% success rate, with an average score of 5.9. This amounts to about 33 potatoes, where each potato contributes about 6 trajectories. Similarly, with 50 trajectories (about 8 cucumbers) our cucumber peeling policy achieves 100% success rate and an average score of 8.5; with 100 trajectories (about 17 apples) our apple peeling policy achieves 60% success rate and an average score of 3.8. For each reported number, the evaluation is conducted over 10 trials.

18