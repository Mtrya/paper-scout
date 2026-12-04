Title: LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models

URL Source: https://arxiv.org/html/2510.13626

Markdown Content:
Senyu Fei 2,3,† Siyin Wang 1,3,†,∗ Junhao Shi 1,3,† Zihao Dai 1,‡ Jikun Cai 1,‡ Pengfang Qian 1,3,‡

 Li Ji 1 Xinzhe He 1 Shiduo Zhang 1 Zhaoye Fei 1

 Jinlan Fu 4 Jingjing Gong 3,🖂 Xipeng Qiu 1,3,🖂

1 Fudan University 2 Tongji University 3 Shanghai Innovation Institute 

4 National University of Singapore

###### Abstract

Visual–Language–Action (VLA) models report impressive success rates on robotic manipulation benchmarks, yet these results may mask fundamental weaknesses in robustness. We perform a systematic vulnerability analysis by introducing controlled perturbations across seven dimensions: objects layout, camera viewpoints, robot initial states, language instructions, light conditions, background textures and sensor noise. We comprehensively analyzed multiple state-of-the-art models and revealed consistent brittleness beneath apparent competence. Our analysis exposes critical weaknesses: models exhibit extreme sensitivity to perturbation factors, including camera viewpoints and robot initial states, with performance dropping from 95% to below 30% under modest perturbations. Surprisingly, models are largely insensitive to language variations, with further experiments revealing that models tend to ignore language instructions completely. Our findings challenge the assumption that high benchmark scores equate to true competency and highlight the need for evaluation practices that assess reliability under realistic variation.

†††\dagger Joint First Authors, ‡\ddagger Joint Second Authors, ∗*Project Lead.††🖂Corresponding Authors.
1 Introduction
--------------

Recent advances in Visual–Language–Action (VLA) models have led to impressive performance on standardized benchmarks, with many systems achieving near-perfect success rates on tasks in controlled simulation environments (Kim et al., [2024](https://arxiv.org/html/2510.13626v3#bib.bib11); [2025](https://arxiv.org/html/2510.13626v3#bib.bib12); Li et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib14); [Black et al.,](https://arxiv.org/html/2510.13626v3#bib.bib2); Pertsch et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib22); Hung et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib9); Cen et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib5); Tan et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib24)). However, these headline numbers often conceal critical deficiencies in the underlying models. In fact, a closer inspection reveals that contemporary VLA systems tend to exhibit a fragile robustness, struggling to maintain performance when faced with even minor variations in environmental conditions or task parameters.

The prevailing evaluation methodologies (Liu et al., [2023](https://arxiv.org/html/2510.13626v3#bib.bib17); Li et al., [2024c](https://arxiv.org/html/2510.13626v3#bib.bib16)) focus on aggregate success rates under static, ideal conditions. While such metrics provide valuable baselines for comparing different approaches, they fail to capture the stability and reliability of learned policies under realistic variations. This approach tends to obscure the models’ inability to handle subtle variations that are intrinsic to any realistic task setting (Wang et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib25); Müller, [2019](https://arxiv.org/html/2510.13626v3#bib.bib21); Zhang et al., [2024](https://arxiv.org/html/2510.13626v3#bib.bib28))—even if those tasks remain within the realm of simulation. For example, models trained to excel under fixed camera angles or consistent illumination often fail to generalize when confronted with slight shifts in viewpoint or minor changes in the robot’s initial configuration. This gap is especially problematic for VLA models, which must integrate information across multiple modalities and maintain coherent behavior despite perturbations in any of these input channels.

To uncover these hidden vulnerabilities, we conduct a comprehensive analysis of contemporary VLA models using the LIBERO (Liu et al., [2023](https://arxiv.org/html/2510.13626v3#bib.bib17)) benchmark as a diagnostic tool. By systematically varying key factors such as camera viewpoints, robot initial states, language instructions, light conditions, background textures, sensor noise, and object layout, we expose the brittle nature of these models. Our analysis shows that even nominal modifications can lead to steep drops in performance. This indicates that, rather than achieving true multimodal understanding, current VLA architectures rely on overfitting to specific, narrowly defined cues provided during training.

Our study highlights several core weaknesses in contemporary VLA models: Vulnerability to Visual Shifts: an over-reliance on fixed visual features leads to failure under variations in camera angle or illumination; Inadequate Kinematic Reasoning: limited generalization across different initial robot configurations reflects a lack of deep kinematic understanding; Superficial Language Interaction: linguistic inputs are often underutilized or even completely ignored, as shown by the minimal impact of instruction variation.

Through this work, we provide:

1.   1.A detailed vulnerability analysis of current VLA models through systematic parameter variation. 
2.   2.A diagnostic framework for identifying and quantifying the impact of perturbations on model performance. 
3.   3.Critical insights into the mismatch between apparent multimodal competence and actual robust understanding. 

Our findings challenge the assumption that high benchmark scores equate to true competency, urging the community to re-evaluate current evaluation practices and focus on building models that are robust in the face of inherent variability. This work is a step toward developing VLA systems that are not only high-performing but also genuinely reliable and adaptable.

2 How Do Single-Dimension Perturbations Affect VLA Models?
----------------------------------------------------------

### 2.1 Perturbation Factors

We systematically evaluate how different perturbation factors affect VLA performance and study seven common single-dimension perturbations applied to the evaluation episodes: (1) Objects Layout: add confounding objects and/or shift the target object’s position. (2) Camera Viewpoints: change the viewpoint/pose and field-of-view of the third-person camera. (3) Robot Initial States: change the manipulator’s initial pose. (4) Language Instructions: rewrite task instructions to increase linguistic richness and complexity. (5) Light Conditions: vary illumination intensity, direction, color, and shadow patterns. (6) Background Textures: modify table/scene textures and materials. (7) Sensor Noise: inject photometric distortions (e.g., jitter, Gaussian blur) into input images. Full per-factor specifications are provided in Appendix [A](https://arxiv.org/html/2510.13626v3#A1 "Appendix A Perturbation Dimensions ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

### 2.2 Models

We analyze a series of representative open-checkpoint models spanning diverse architectures (autoregressive vs. diffusion-based) and training paradigms (web-data co-training, world modeling, reinforcement learning, etc): (1) OpenVLA(Kim et al., [2024](https://arxiv.org/html/2510.13626v3#bib.bib11)) and its variants (2) OpenVLA-OFT(Kim et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib12)), (3) OpenVLA-OFT_w (third-view-only version), (4) OpenVLA-OFT_m (mix-sft version, trained on all 4 suites), (5) π 0\pi_{0}([Black et al.,](https://arxiv.org/html/2510.13626v3#bib.bib2)), (6) π 0\pi_{0}-fast(Pertsch et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib22)), (7) Nora(Hung et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib9)), (8) WorldVLA(Cen et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib5)), (9) UniVLA(Bu et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib4)) and (10) RIPT-VLA(Brohan et al., [2022](https://arxiv.org/html/2510.13626v3#bib.bib3)). Please refer to Appendix [B](https://arxiv.org/html/2510.13626v3#A2 "Appendix B Model Details ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models") for further details.

### 2.3 Results

We present the main experimental results in Table 1 and Figure 1, which collectively reveal a significant fragility in the generalization capabilities of current VLAs. As shown, even minor perturbations can lead to drastic performance degradation. Below we analyze the specific robustness patterns across perturbation dimensions, models, and tasks.

Table 1: Model performance under different perturbations. For each model, the first row reports the task success rate (%) under each perturbation dimension, with the "Original" column indicating the performance on unperturbed inputs. The second row (denoted by ↓) shows the corresponding absolute performance drop. The results highlight significant variations in robustness across models and perturbation types.

Finding 1: Significant Overall Fragility to Perturbations. Across all perturbation factors, current VLAs exhibit brittle generalization. Performance degrades significantly under various input perturbations, particularly with changes in camera viewpoint and robot initial state.

Finding 2: Robustness varies considerably by perturbation type. Models are most vulnerable to changes in camera viewpoint and robot initial state, which require a high-level understanding of spatial geometry and proprioception. In contrast, they show relative resilience to lighting and background variations, which constitute more superficial, low-level visual changes.

Finding 3: Minor Impact of Language Perturbation. Contrary to expectations, language perturbations result in the second smallest average performance drop (-25.3) across most models. This apparent robustness is counter-intuitive and merits deeper investigation. As we explore in Section [4](https://arxiv.org/html/2510.13626v3#S4 "4 Do Contemporary VLA Models Truly Follow Language Instructions? ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"), this phenomenon is unlikely to stem from superior linguistic generalization. A more plausible hypothesis, which we have proven empirically, is that models may be relying less on the language instruction than anticipated, potentially leveraging task cues from the visual context.

Finding 4: Model robustness is dictated by architecture and training paradigm. Specifically, models incorporating a first-person wrist camera (e.g., OpenVLA-OFT) demonstrate superior generalization, especially to camera viewpoint changes, compared to those reliant solely on a third-person view (e.g., OpenVLA-OFT_w). Furthermore, training strategies that emphasize diversity and co-training (e.g., π 0\pi_{0},π 0\pi_{0}-fast ) consistently yield more robust models across multiple perturbation types, highlighting the importance of exposure to varied data distributions.

3 Do contemporary VLA Models truly pay attention to visual inputs?
------------------------------------------------------------------

While the overall trends reveal substantial fragility, we observe two particularly interesting patterns in the data: (1) models exhibit surprising resilience to background changes, and (2) several models show limited sensitivity to light variations. These observations raise important questions about what representations the models are actually learning. Do they genuinely understand task-relevant object semantics, or are they relying on superficial visual cues? To answer these questions, we conduct finer-grained analyses of object layout and illumination robustness.

#### Do Models Genuinely Attend to Task-Relevant Objects?

![Image 1: Refer to caption](https://arxiv.org/html/2510.13626v3/x1.png)

Figure 1: Robustness to object layout perturbations. Comparison of different models under confounding and displacement perturbations, as well as their overall robustness.

We are pleasantly surprised to observe that the models are relatively insensitive to changes in the Background setting. To further investigate whether the models truly focus on the core interactive objects and genuinely understand the high-level semantics and spatial information relevant to the task, we decomposed the Object Layout perturbation into two subcategories: (1) adding confounding objects, and (2) changing the placement and pose of the target objects. We then evaluated all models under these conditions, and the results are shown in Figure[1](https://arxiv.org/html/2510.13626v3#S3.F1 "Figure 1 ‣ Do Models Genuinely Attend to Task-Relevant Objects? ‣ 3 Do contemporary VLA Models truly pay attention to visual inputs? ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"). It can be seen that for π 0\pi_{0}, π 0\pi_{0}-Fast, RIPT-VLA, UniVLA, and WorldVLA, the success rate decreases only marginally when confounding objects are added, indicating that these models, through training, indeed manage to focus their attention on the target objects. However, when the target objects’ placement is altered, the performance of the models drops significantly, suggesting that the current models may have merely learned the positional information of the target objects rather than truly capturing the high-level task-relevant semantics.

#### How Do Models Maintain Performance Under Illumination Changes?

![Image 2: Refer to caption](https://arxiv.org/html/2510.13626v3/x2.png)

Figure 2: Illumination robustness and extreme ablation tests. The term Light denotes the condition with light perturbation applied. 3rd Black and All Black represent conditions where only the third-view image is masked and where images from both views are masked, respectively.

We observe that for several models, the performance drop under light perturbations is limited to around 10 points, suggesting a surprising insensitivity to illumination changes. To investigate this phenomenon, we design an extreme ablation test: (i) _all-black_, where all camera inputs are replaced with black frames, and (ii) _3rd-black_, where only the third-person view is masked while the wrist camera is preserved. In the _all-black_ condition, performance collapses to nearly zero across models, confirming a strong reliance on visual input. In contrast, under the _3rd-black_ setting, the same models still achieve accuracies of 43.6, 43.0, and 67.3, respectively, demonstrating that the wrist view alone provides critical and stable close-range geometric and contact cues. This explains why standard light perturbations cause only minor degradation: illumination changes primarily affect the third-person view and global appearance, whereas the wrist view remains relatively stable. Consistently, models such as OpenVLA, Nora, and WorldVLA—which depend exclusively on third-person observations—suffer severe drops under light perturbations (often exceeding 60 points).

Based on our deeper investigation into object layout and illumination robustness, we can conclude:

Finding 5: Current VLAs exhibit positional bias rather than genuine semantic understanding of objects. While models demonstrate an ability to ignore distracting objects, they fail to generalize when target objects are displaced, indicating that they rely on memorized positional cues rather than learning invariant object semantics.

Finding 6: Wrist cameras provide critical robustness to illumination changes. The relative stability of performance under light perturbations is largely attributable to the wrist camera’s close-range perspective, which provides illumination-invariant geometric cues. Models lacking wrist-camera inputs show significantly greater vulnerability to lighting variations.

4 Do Contemporary VLA Models Truly Follow Language Instructions?
----------------------------------------------------------------

In the experiments presented in Section[2](https://arxiv.org/html/2510.13626v3#S2 "2 How Do Single-Dimension Perturbations Affect VLA Models? ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"), we observed an intriguing phenomenon: when introducing language perturbations, the overall performance of the OpenVLA-OFT model was barely affected and remained close to the baseline level. To further investigate the potential underlying reasons, we propose the following three hypotheses:

(1) The model may possess strong generalization capabilities in the language domain, allowing it to remain robust even when instructions are perturbed.

(2) The model may extract limited keywords from the input instruction for matching and decision-making, rather than genuinely understanding the full semantic structure. However, this is unlikely because our perturbations include a commonsense subclass that performs keyword commonsense rewrite, yet the performance drop remains nearly negligible.

(3) The model may not fully utilize the language modality, instead relying primarily on visual or other non-linguistic signals to complete tasks. In such a scenario, language inputs would be functionally redundant, and even significant perturbations would have minimal impact.

To verify which of the above hypotheses is more plausible, we conducted additional analysis experiments.

![Image 3: Refer to caption](https://arxiv.org/html/2510.13626v3/x3.png)

Figure 3: Accuracy of different models on instruction removed (a) and target modified (b) tasks. Light bars: original success rate with language instruction; (a) dark bars: success rate after removing the instruction; (b) Dark bars: success rate under altered task goal and instruction (task substitution).

### 4.1 What If We Remove Language, Does Performance Drop?

We introduced a blank instruction experiment. In this setting, the language input provided to the model was entirely replaced with an empty value, i.e., no linguistic information was supplied during inference. This approach directly tests whether the absence of language leads to a substantial performance degradation. We conducted experiments on all four suites of LIBERO, and the results are shown in Figure[3](https://arxiv.org/html/2510.13626v3#S4.F3 "Figure 3 ‣ 4 Do Contemporary VLA Models Truly Follow Language Instructions? ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models")(a).

Surprisingly, even without any valid language input, the performance of OpenVLA-OFT on the object suite remained largely unchanged, with significant degradation observed only on the long suite. We attribute this to the greater reliance on instruction guidance in long-horizon tasks, which forces the model to attend to the language modality. This finding is highly revealing: although the model is nominally designed as a Vision-Language-Action (VLA) framework, in practice it degenerates into a form that disregards language, behaving more like a Vision-Action (VA) model.

### 4.2 What If We Replace Goals with OOD Objects, Do Models Fail?

We further designed a goal replacement task to directly examine whether models genuinely possess language instruction-following ability. Specifically, for the layout suite, where the issue appeared most pronounced, we replaced the target object in the instruction and the task goal with alternatives within the same scene. For instance, the original task instruction pick up the alphabet soup was replaced with pick up the tomato sauce, and similarly, a series of new goal instructions were constructed. As shown in Figure[3](https://arxiv.org/html/2510.13626v3#S4.F3 "Figure 3 ‣ 4 Do Contemporary VLA Models Truly Follow Language Instructions? ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models")(b), the experimental results revealed two key findings:

Finding 7: VLA models do not possess strong cross-object instruction-following generalization. In tasks with replaced targets, the model’s success rate dropped nearly to zero, with the degradation particularly severe for OpenVLA-OFT. The apparent “robustness” observed in prior language perturbation experiments did not stem from a deep modeling of language but rather from ignoring linguistic inputs altogether, leading to a superficially stable performance under perturbations.

Finding 8: VLA models appear to rely more on fixed vision–action mappings than on fully exploiting language signals in task decision-making. By analyzing rollout cases, we observed that even when the target in the instruction was explicitly changed, the model still tended to execute the original target action rather than adjust its behavior according to the new instruction. More details can be found in Appendix [E](https://arxiv.org/html/2510.13626v3#A5 "Appendix E Goal Replacement Rollout Cases Analysis ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

5 Does There Exist Compositional Generalization Gap Across Multi-Dimensional Perturbations?
-------------------------------------------------------------------------------------------

Generalization results under single-dimension perturbations demonstrate the model’s robustness against isolated factors. However, these dimensions may not be independent, and different types of perturbations are likely to exhibit complex dependencies. In this study, we refer to such performance as _compositional generalization_. To ensure scientific rigor, we define the problem from a statistical perspective as follows.

### 5.1 Statistical Definition of the Compositional Generalization Gap

We define the random variables D i D_{i} as

D i={1,if the i-th type of perturbation is applied,0,otherwise,\displaystyle D_{i}=\begin{cases}1,&\text{if the $i$-th type of perturbation is applied,}\\ 0,&\text{otherwise,}\end{cases}(1)

and similarly for D j D_{j}. For a single trial, we define the success indicator variable

Y={1,if the task is successfully executed,0,otherwise.\displaystyle Y=\begin{cases}1,&\text{if the task is successfully executed,}\\ 0,&\text{otherwise.}\end{cases}(2)

The success rate can be defined in terms of conditional probability as

s(D i=d i,D j=d j)=P(Y=1∣D i=d i,D j=d j),d i,d j∈{0,1}.\displaystyle s(D_{i}=d_{i},D_{j}=d_{j})=P(Y=1\mid D_{i}=d_{i},D_{j}=d_{j}),\quad d_{i},d_{j}\in\{0,1\}.(3)

We further estimate the joint probability between D i D_{i} and D j D_{j} conditioned on Y=1 Y=1,

p​(D i=d i,D j=d j∣Y=1)=s​(D i=d i,D j=d j)∑a,b∈{0,1}s​(D i=a,D j=b)\displaystyle p(D_{i}=d_{i},D_{j}=d_{j}\mid Y=1)=\frac{s(D_{i}=d_{i},D_{j}=d_{j})}{\sum_{a,b\in\{0,1\}}s(D_{i}=a,D_{j}=b)}(4)

which represents the probability that the combination D i=d i D_{i}=d_{i} and D j=d j D_{j}=d_{j} occurs among all successful cases. Similarly, the marginal probabilities are

p​(D i=1∣Y=1)\displaystyle p(D_{i}=1\mid Y=1)=p​(D i=1,D j=0∣Y=1)+p​(D i=1,D j=1∣Y=1)\displaystyle=p(D_{i}=1,D_{j}=0\mid Y=1)+p(D_{i}=1,D_{j}=1\mid Y=1)
=s​(D i=1,D j=0)+s​(D i=1,D j=1)∑a,b∈{0,1}s​(D i=a,D j=b),\displaystyle=\frac{s(D_{i}=1,D_{j}=0)+s(D_{i}=1,D_{j}=1)}{\sum_{a,b\in\{0,1\}}s(D_{i}=a,D_{j}=b)},(5)
p​(D j=1∣Y=1)\displaystyle p(D_{j}=1\mid Y=1)=p​(D i=0,D j=1∣Y=1)+p​(D i=1,D j=1∣Y=1)\displaystyle=p(D_{i}=0,D_{j}=1\mid Y=1)+p(D_{i}=1,D_{j}=1\mid Y=1)
=s​(D i=0,D j=1)+s​(D i=1,D j=1)∑a,b∈{0,1}s​(D i=a,D j=b).\displaystyle=\frac{s(D_{i}=0,D_{j}=1)+s(D_{i}=1,D_{j}=1)}{\sum_{a,b\in\{0,1\}}s(D_{i}=a,D_{j}=b)}.(6)

Intuitively, p​(D i=1∣Y=1)p(D_{i}=1\mid Y=1) reflects the probability that the i i-th perturbation occurs among all successful cases. It measures the contribution of the i i-th perturbation to the overall successful outcomes. A high value indicates that the perturbation frequently co-occurs with successful trials, suggesting the model is robust to this perturbation, while a low value indicates sensitivity to this perturbation. Similarly,

p​(D i=1,D j=1∣Y=1)=s​(D i=1,D j=1)∑a,b∈{0,1}s​(D i=a,D j=b)\displaystyle p(D_{i}=1,D_{j}=1\mid Y=1)=\frac{s(D_{i}=1,D_{j}=1)}{\sum_{a,b\in\{0,1\}}s(D_{i}=a,D_{j}=b)}(7)

represents the proportion of successful cases under the "double perturbation" scenario. A high probability suggests the model maintains performance under joint perturbations, whereas a low probability indicates that the combination severely affects success.

In this study, we focus on the _Compositionality Gap_ which is also the covariance between variable D i D_{i} and D j D_{j} given that Y=1 Y=1:

Δ i​j\displaystyle\Delta_{ij}≜Cov​(D i,D j∣Y=1)\displaystyle\triangleq\mathrm{Cov}(D_{i},D_{j}\mid Y=1)
=𝔼​[D i​D j∣Y=1]−𝔼​[D i∣Y=1]​𝔼​[D j∣Y=1]\displaystyle=\mathbb{E}[D_{i}D_{j}\mid Y=1]-\mathbb{E}[D_{i}\mid Y=1]\,\mathbb{E}[D_{j}\mid Y=1]
=p​(D i=1,D j=1∣Y=1)−p​(D i=1∣Y=1)​p​(D j=1∣Y=1).\displaystyle=p(D_{i}=1,D_{j}=1\mid Y=1)-p(D_{i}=1\mid Y=1)\,p(D_{j}=1\mid Y=1).(8)

The sign of Δ i​j\Delta_{ij} correctly reflects the correlation of the contributions of the two perturbations to successful outcomes. Specifically: Δ i​j>0\Delta_{ij}>0 indicates positive correlation, meaning the model can jointly handle both perturbations. Δ i​j<0\Delta_{ij}<0 indicates negative interaction, meaning that the combination introduces additional difficulty beyond independent effects. Δ i​j=0\Delta_{ij}=0 indicates no interaction, satisfying the independence assumption.

### 5.2 Experimental Setup and Results Analysis

![Image 4: Refer to caption](https://arxiv.org/html/2510.13626v3/x4.png)

Figure 4: Heatmap of conditional probabilities under pairwise perturbations. Upper triangular entries represent independence-based products of single-dimension probabilities, while lower triangular entries show actual joint outcomes.

We perform 2000 independent repeated experiments to ensure high statistical significance. As noted in the previous section, the performance of the VLA model on LLM-Based Language Rewrites is somewhat limited by the model’s language-following ability, and its scores may be somewhat “deceptive”. Therefore, when analyzing compositional generalization, we select single-dimension perturbations objects spanning, environment sampling, Illumination Variations, camera-sphere shifts, Robot Initialization perturbations, sensor noise and use the OpenVLA-OFT model for testing.

In the experiments, we perform independent tests for each type of single-dimension perturbation and pairwise perturbations, recording the success rate over 2000 repeated trials, which can be found in Appendix[F](https://arxiv.org/html/2510.13626v3#A6 "Appendix F Details of the Compositional Generalization Experiments ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

The final experimental results are presented in a heatmap shown in Figure[4](https://arxiv.org/html/2510.13626v3#S5.F4 "Figure 4 ‣ 5.2 Experimental Setup and Results Analysis ‣ 5 Does There Exist Compositional Generalization Gap Across Multi-Dimensional Perturbations? ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"). The values in the upper-triangular matrix A i​j A_{ij} (1≤i<j≤6 1\leq i<j\leq 6) are the product of the conditional probabilities of two single-dimension perturbations. The values in the lower-triangular matrix A i​j A_{ij} (1≤j<i≤6 1\leq j<i\leq 6) represent the actual probabilities when applying joint perturbations. Additionally, we calculate the compositional generalization gap

Δ i​j=A i​j−A j​i(1≤j<i≤6)\Delta_{ij}=A_{ij}-A_{ji}\quad(1\leq j<i\leq 6)

and verify the statistical significance of the results using a chi-squared test, as shown in Appendix[F](https://arxiv.org/html/2510.13626v3#A6 "Appendix F Details of the Compositional Generalization Experiments ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

Finding 9: Generalization is intrinsically non-decomposable. The consistent negative compositionality gap reflects interaction effects among perturbations, where co-occurring shifts act as coupled noise sources in feature space and expose entanglement in the learned representations. The findings indicate that current models lack mechanisms to capture higher-order dependencies, leading to pronounced robustness degradation under complex perturbation combinations.

6 LIBERO-Plus
-------------

### 6.1 Benchmark Construction

![Image 5: Refer to caption](https://arxiv.org/html/2510.13626v3/x5.png)

Figure 5: Model performance trends across perturbation difficulty levels. The line plots show the success rate of each model as the intensity of four different perturbation dimensions increases.

![Image 6: Refer to caption](https://arxiv.org/html/2510.13626v3/x6.png)

Figure 6: Architecture of the LIBERO-Plus benchmark, comprising 10,030 tasks organized across seven perturbation factors and twenty-one underlying components.

Building on the analysis in Section[2](https://arxiv.org/html/2510.13626v3#S2 "2 How Do Single-Dimension Perturbations Affect VLA Models? ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"), we introduce LIBERO-Plus, a benchmark designed to rigorously evaluate generalization capabilities along the key dimensions identified in our study. Our construction process consists of two main steps: (1) systematically expanding and enriching the original LIBERO benchmark by applying seven distinct perturbation factors, followed by filtering and balancing task categories based on the findings from Section[2](https://arxiv.org/html/2510.13626v3#S2 "2 How Do Single-Dimension Perturbations Affect VLA Models? ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"); and (2) evaluating the resulting tasks using four representative models, then stratifying them into five difficulty levels (Level-1–Level-5) according to the accuracy distribution observed across these models. Figure [5](https://arxiv.org/html/2510.13626v3#S6.F5 "Figure 5 ‣ 6.1 Benchmark Construction ‣ 6 LIBERO-Plus ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models") presents the corresponding accuracy of each model across the five difficulty levels under four representative perturbation factors.

The resulting benchmark comprises 10,030 tasks spanning seven perturbation factors with twenty-one low-level components, as illustrated in Figure[6](https://arxiv.org/html/2510.13626v3#S6.F6 "Figure 6 ‣ 6.1 Benchmark Construction ‣ 6 LIBERO-Plus ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"). Detailed generation specifications and level-wise statistics are provided in Appendix[D](https://arxiv.org/html/2510.13626v3#A4 "Appendix D Training Dataset Construction ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

### 6.2 Does Training on Generalized Sets Improve Generalization?

Leveraging our highly automated generalization pipeline, we constructed an extensive training dataset comprising over 20,000 successful trajectories. This dataset was constructed through a substantial expansion of the original LIBERO benchmark, greatly increasing the number of trajectories and scene diversity, enabling a systematic evaluation of how generalization-oriented training affects model performance. Further details on dataset construction are available in Appendix[D](https://arxiv.org/html/2510.13626v3#A4 "Appendix D Training Dataset Construction ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

Using this dataset, we conducted mixed fine-tuning starting from the official OpenVLA-OFT weights. The corresponding results on the LIBERO-plus benchmark are presented in Table[2](https://arxiv.org/html/2510.13626v3#S6.T2 "Table 2 ‣ 6.2 Does Training on Generalized Sets Improve Generalization? ‣ 6 LIBERO-Plus ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

As shown in Table[2](https://arxiv.org/html/2510.13626v3#S6.T2 "Table 2 ‣ 6.2 Does Training on Generalized Sets Improve Generalization? ‣ 6 LIBERO-Plus ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"), our method achieves the highest overall success rate (79.6%), outperforming all baseline models across nearly all perturbation types. Most notably, it exhibits a dramatic improvement in camera view robustness (92.8%), surpassing the next best model by 37.2 percentage points. Significant gains are also observed under noise (89.3%) and layout (77.6%) perturbations. These results demonstrate that training with our generalized dataset substantially enhances model robustness to a wide range of unseen environmental variations.

Table 2: Robustness evaluation across perturbation dimensions, with bold values denoting the highest scores. The bottom row (+ PT) shows the performance of our post-training method, with absolute improvements over the baseline (OpenVLA-OFT_m) indicated by upward arrows.

7 Related Work
--------------

### 7.1 Vision-Language-Action Models

Recent advancements in Vision-Language-Action (VLA) models have expanded the paradigm of foundation models from language and vision into robotics, motivating unified architectures. Autoregressive approaches (Brohan et al., [2022](https://arxiv.org/html/2510.13626v3#bib.bib3); Kim et al., [2024](https://arxiv.org/html/2510.13626v3#bib.bib11); Pertsch et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib22); Li et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib14); Wen et al., [2025a](https://arxiv.org/html/2510.13626v3#bib.bib26); Li et al., [2024b](https://arxiv.org/html/2510.13626v3#bib.bib15)) discretize robot actions into tokens and train end-to-end policies on large-scale demonstrations, while diffusion-based models ([Black et al.,](https://arxiv.org/html/2510.13626v3#bib.bib2); Bjorck et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib1); Li et al., [2024a](https://arxiv.org/html/2510.13626v3#bib.bib13); Wen et al., [2025b](https://arxiv.org/html/2510.13626v3#bib.bib27)) generate continuous trajectories via generative diffusion experts. More recently, reinforcement learning methods (Tan et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib24); Liu et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib18); Lu et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib19); Guo et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib8)) move beyond supervised fine-tuning, emphasizing robustness and downstream adaptability through reinforcement learning objectives. However, while these models show “zero-shot” performance in familiar settings, their success often reflects interpolation rather than true generalization. As a result, existing benchmarks lack comprehensive insights into model performance under distribution shifts, highlighting the need for systematic and fine-grained robustness evaluations.

### 7.2 Generalization Robotic Manipulation Evaluations

Table 3: Comparison of different simulated generalization evaluation benchmarks for VLA models.

Evaluating the generalization ability of robotic manipulation models has remained a significant challenge. Early efforts (James et al., [2020](https://arxiv.org/html/2510.13626v3#bib.bib10); Mu et al., [2021](https://arxiv.org/html/2510.13626v3#bib.bib20); Liu et al., [2023](https://arxiv.org/html/2510.13626v3#bib.bib17)) established reproducible environments for model testing. However, these benchmarks primarily focused on specific tasks, with a limited scope for evaluating robustness across diverse conditions. Some studies (Zhou et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib29); Liu et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib18); Fang et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib6); Garcia et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib7)), relied on manually designed tasks to cover several perturbation dimensions. These studies typically used small sample sizes, often with fewer than 100 test scenarios. This limited the ability to perform large-scale, systematic evaluations of model robustness across a broad range of conditions. Other benchmarks (Wang et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib25); Pumacay et al., [2024](https://arxiv.org/html/2510.13626v3#bib.bib23)), addressed this issue by automating task generation. These frameworks significantly increased the number of tasks, enabling broader coverage of perturbation dimensions, including lighting and camera viewpoints. However, these automated approaches still lack a fine-grained analysis within each perturbation dimension, limiting the depth of insights into model performance under varying conditions. In contrast, our LIBERO-plus offers three key advancements: (1) Comprehensive: Evaluation across seven robustness dimensions and 21 sub-dimensions, ensuring a thorough assessment of model generalization. (2) Automation: Automated task generation, enabling the creation of a large number of diverse training and test samples. (3) Fine-grained: Incorporation of difficulty levels (L1–L5), providing detailed insights into when and how VLA models fail.

8 Conclusion
------------

This work systematically analyzes modern VLA models, exposing a significant generalization problem in contrast to their almost saturated performance on benchmarks such as LIBERO. Our findings reveal that most of the contemporary VLA models remain brittle, showing particular vulnerability to camera and robot state changes, almost all models ignore the language instructions, and some of the models execute with a bare memorization of the trajectory instead of relying on visual feedback. We also identify positional bias and negative combinatorial generalization gaps under combined perturbations. We urge the community to prioritize the true diversity of embodied tasks in evaluation and develop architectures capable of robust generalization beyond limited benchmark environments.

References
----------

*   Bjorck et al. (2025) Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. Gr00t n1: An open foundation model for generalist humanoid robots. _arXiv preprint arXiv:2503.14734_, 2025. 
*   (2) Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. π\pi 0: A vision-language-action flow model for general robot control. corr, abs/2410.24164, 2024. doi: 10.48550. _arXiv preprint ARXIV.2410.24164_. 
*   Brohan et al. (2022) Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alexander Herzog, Jasmine Hsu, Julian Ibarz, Brian Ichter, Alex Irpan, Tomas Jackson, Sally Jesmonth, Nikhil J. Joshi, Ryan C. Julian, Dmitry Kalashnikov, Yuheng Kuang, Isabel Leal, Kuang-Huei Lee, Sergey Levine, Yao Lu, Utsav Malla, Deeksha Manjunath, Igor Mordatch, Ofir Nachum, Carolina Parada, Jodilyn Peralta, Emily Perez, Karl Pertsch, Jornell Quiambao, Kanishka Rao, Michael S. Ryoo, Grecia Salazar, Pannag R. Sanketi, Kevin Sayed, Jaspiar Singh, Sumedh Anand Sontakke, Austin Stone, Clayton Tan, Huong Tran, Vincent Vanhoucke, Steve Vega, Quan Ho Vuong, F.Xia, Ted Xiao, Peng Xu, Sichun Xu, Tianhe Yu, and Brianna Zitkovich. Rt-1: Robotics transformer for real-world control at scale. _ArXiv_, abs/2212.06817, 2022. URL [https://api.semanticscholar.org/CorpusID:254591260](https://api.semanticscholar.org/CorpusID:254591260). 
*   Bu et al. (2025) Qingwen Bu, Yanting Yang, Jisong Cai, Shenyuan Gao, Guanghui Ren, Maoqing Yao, Ping Luo, and Hongyang Li. Univla: Learning to act anywhere with task-centric latent actions. _arXiv preprint arXiv:2505.06111_, 2025. 
*   Cen et al. (2025) Jun Cen, Chaohui Yu, Hangjie Yuan, Yuming Jiang, Siteng Huang, Jiayan Guo, Xin Li, Yibing Song, Hao Luo, Fan Wang, et al. Worldvla: Towards autoregressive action world model. _arXiv preprint arXiv:2506.21539_, 2025. 
*   Fang et al. (2025) Irving Fang, Juexiao Zhang, Shengbang Tong, and Chen Feng. From intention to execution: Probing the generalization boundaries of vision-language-action models. _arXiv preprint arXiv:2506.09930_, 2025. 
*   Garcia et al. (2025) Ricardo Garcia, Shizhe Chen, and Cordelia Schmid. Towards generalizable vision-language robotic manipulation: A benchmark and llm-guided 3d policy. In _2025 IEEE International Conference on Robotics and Automation (ICRA)_, pp. 8996–9002. IEEE, 2025. 
*   Guo et al. (2025) Yanjiang Guo, Jianke Zhang, Xiaoyu Chen, Xiang Ji, Yen-Jen Wang, Yucheng Hu, and Jianyu Chen. Improving vision-language-action model with online reinforcement learning. _arXiv preprint arXiv:2501.16664_, 2025. 
*   Hung et al. (2025) Chia-Yu Hung, Qi Sun, Pengfei Hong, Amir Zadeh, Chuan Li, U Tan, Navonil Majumder, Soujanya Poria, et al. Nora: A small open-sourced generalist vision language action model for embodied tasks. _arXiv preprint arXiv:2504.19854_, 2025. 
*   James et al. (2020) Stephen James, Zicong Ma, David Rovick Arrojo, and Andrew J Davison. Rlbench: The robot learning benchmark & learning environment. _IEEE Robotics and Automation Letters_, 5(2):3019–3026, 2020. 
*   Kim et al. (2024) Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag R. Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, and Chelsea Finn. Openvla: An open-source vision-language-action model. _ArXiv_, abs/2406.09246, 2024. URL [https://api.semanticscholar.org/CorpusID:270440391](https://api.semanticscholar.org/CorpusID:270440391). 
*   Kim et al. (2025) Moo Jin Kim, Chelsea Finn, and Percy Liang. Fine-tuning vision-language-action models: Optimizing speed and success. _ArXiv_, abs/2502.19645, 2025. URL [https://api.semanticscholar.org/CorpusID:276647709](https://api.semanticscholar.org/CorpusID:276647709). 
*   Li et al. (2024a) Qixiu Li, Yaobo Liang, Zeyu Wang, Lin Luo, Xi Chen, Mozheng Liao, Fangyun Wei, Yu Deng, Sicheng Xu, Yizhong Zhang, et al. Cogact: A foundational vision-language-action model for synergizing cognition and action in robotic manipulation. _arXiv preprint arXiv:2411.19650_, 2024a. 
*   Li et al. (2025) Shuang Li, Yihuai Gao, Dorsa Sadigh, and Shuran Song. Unified video action model. _arXiv preprint arXiv:2503.00200_, 2025. 
*   Li et al. (2024b) Xiaoqi Li, Mingxu Zhang, Yiran Geng, Haoran Geng, Yuxing Long, Yan Shen, Renrui Zhang, Jiaming Liu, and Hao Dong. Manipllm: Embodied multimodal large language model for object-centric robotic manipulation. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_, pp. 18061–18070, 2024b. 
*   Li et al. (2024c) Xuanlin Li, Kyle Hsu, Jiayuan Gu, Karl Pertsch, Oier Mees, Homer Rich Walke, Chuyuan Fu, Ishikaa Lunawat, Isabel Sieh, Sean Kirmani, Sergey Levine, Jiajun Wu, Chelsea Finn, Hao Su, Quan Vuong, and Ted Xiao. Evaluating real-world robot manipulation policies in simulation. _arXiv preprint arXiv:2405.05941_, 2024c. 
*   Liu et al. (2023) Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone. Libero: Benchmarking knowledge transfer for lifelong robot learning. _Advances in Neural Information Processing Systems_, 36:44776–44791, 2023. 
*   Liu et al. (2025) Jijia Liu, Feng Gao, Bingwen Wei, Xinlei Chen, Qingmin Liao, Yi Wu, Chao Yu, and Yu Wang. What can rl bring to vla generalization? an empirical study. _arXiv preprint arXiv:2505.19789_, 2025. 
*   Lu et al. (2025) Guanxing Lu, Wenkai Guo, Chubin Zhang, Yuheng Zhou, Haonan Jiang, Zifeng Gao, Yansong Tang, and Ziwei Wang. Vla-rl: Towards masterful and general robotic manipulation with scalable reinforcement learning. _arXiv preprint arXiv:2505.18719_, 2025. 
*   Mu et al. (2021) Tongzhou Mu, Zhan Ling, Fanbo Xiang, Derek Yang, Xuanlin Li, Stone Tao, Zhiao Huang, Zhiwei Jia, and Hao Su. Maniskill: Generalizable manipulation skill benchmark with large-scale demonstrations. _arXiv preprint arXiv:2107.14483_, 2021. 
*   Müller (2019) Vincent C Müller. Measuring progress in robotics: Benchmarking and the ‘measure-target confusion’. In _Metrics of Sensory Motor Coordination and Integration in Robots and Animals: How to Measure the Success of Bioinspired Solutions with Respect to their Natural Models, and Against More ‘Artificial’Solutions?_, pp. 169–179. Springer, 2019. 
*   Pertsch et al. (2025) Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, and Sergey Levine. Fast: Efficient action tokenization for vision-language-action models. _ArXiv_, abs/2501.09747, 2025. URL [https://api.semanticscholar.org/CorpusID:275570494](https://api.semanticscholar.org/CorpusID:275570494). 
*   Pumacay et al. (2024) Wilbert Pumacay, Ishika Singh, Jiafei Duan, Ranjay Krishna, Jesse Thomason, and Dieter Fox. The colosseum: A benchmark for evaluating generalization for robotic manipulation. _arXiv preprint arXiv:2402.08191_, 2024. 
*   Tan et al. (2025) Shuhan Tan, Kairan Dou, Yue Zhao, and Philipp Krähenbühl. Interactive post-training for vision-language-action models. _arXiv preprint arXiv:2505.17016_, 2025. 
*   Wang et al. (2025) Zhijie Wang, Zhehua Zhou, Jiayang Song, Yuheng Huang, Zhan Shu, and Lei Ma. Vlatest: Testing and evaluating vision-language-action models for robotic manipulation. _Proceedings of the ACM on Software Engineering_, 2(FSE):1615–1638, 2025. 
*   Wen et al. (2025a) Junjie Wen, Yichen Zhu, Jinming Li, Minjie Zhu, Zhibin Tang, Kun Wu, Zhiyuan Xu, Ning Liu, Ran Cheng, Chaomin Shen, et al. Tinyvla: Towards fast, data-efficient vision-language-action models for robotic manipulation. _IEEE Robotics and Automation Letters_, 2025a. 
*   Wen et al. (2025b) Junjie Wen, Yichen Zhu, Minjie Zhu, Zhibin Tang, Jinming Li, Zhongyi Zhou, Xiaoyu Liu, Chaomin Shen, Yaxin Peng, and Feifei Feng. Diffusionvla: Scaling robot foundation models via unified diffusion and autoregression. In _Forty-second International Conference on Machine Learning_, 2025b. 
*   Zhang et al. (2024) Shiduo Zhang, Zhe Xu, Peiju Liu, Xiaopeng Yu, Yuan Li, Qinghui Gao, Zhaoye Fei, Zhangyue Yin, Zuxuan Wu, Yu-Gang Jiang, et al. Vlabench: A large-scale benchmark for language-conditioned robotics manipulation with long-horizon reasoning tasks. _arXiv preprint arXiv:2412.18194_, 2024. 
*   Zhou et al. (2025) Jiaming Zhou, Ke Ye, Jiayi Liu, Teli Ma, Zifan Wang, Ronghe Qiu, Kun-Yu Lin, Zhilin Zhao, and Junwei Liang. Exploring the limits of vision-language-action manipulations in cross-task generalization. _arXiv preprint arXiv:2505.15660_, 2025. 

Appendix A Perturbation Dimensions
----------------------------------

We conducted a comprehensive review of existing studies aimed at evaluating the generalization performance of VLA models, particularly those introducing new test suites such as COLOSSEUM(Pumacay et al., [2024](https://arxiv.org/html/2510.13626v3#bib.bib23)), RL4VLA(Liu et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib18)), AGNOSTOS(Zhou et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib29)), etc. The comparison of these methods is summarized in Table[3](https://arxiv.org/html/2510.13626v3#S7.T3 "Table 3 ‣ 7.2 Generalization Robotic Manipulation Evaluations ‣ 7 Related Work ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"). Based on a systematic analysis of their task paradigms, environment construction, data collection pipelines, and evaluation dimension designs, this study ultimately identified seven core dimensions of perturbation: objects layout, environment background sampling, light variations, camera-view shifts, robotarm initialization perturbations, LLM-based language rewrites, and image noise, with the goal of testing model robustness and generalization ability across all modalities of input (vision, state, language). Each dimension contains multiple quantifiable sub-dimensions defined to enable fine-grained evaluation of model performance.

The perturbed examples are shown in Figures [11](https://arxiv.org/html/2510.13626v3#A7.F11 "Figure 11 ‣ Appendix G Failure Cases Study ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models")–[16](https://arxiv.org/html/2510.13626v3#A7.F16 "Figure 16 ‣ Appendix G Failure Cases Study ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

### A.1 Objects Layout

This dimension is designed to test model robustness against object-level disturbances. It is further divided into two sub-dimensions:

*   •O1: Confounding Objects. Randomly add n n additional unseen objects into the task scene. The object categories are drawn from a predefined set of 416 distractor objects. This perturbation is implemented by modifying the task description files (BDDL). In the benchmark, related perturbations are stored in BDDL files with an add suffix. 
*   •O2: Target Object Pose. Apply random perturbations to the target object’s initial position (x,y,z)(x,y,z) and orientation (pitch, yaw, roll). This perturbation does not alter the target object itself and ensures that essential semantic relations to other objects remain unchanged (e.g., in the task pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate, the relation to the cookie box determines the target object, and our modifications do not alter this constraint). 

### A.2 Background Textures

This dimension evaluates the model’s ability to generalize to different background textures of the scene. It contains two sub-dimensions:

*   •B1: Scene Theme. Change the scene texture of the environment (e.g., from painted wall to brick wall). The new textures are sourced from a curated collection of 950 textures. This perturbation is implemented by modifying the scene XML definition files and registering new scene classes. 
*   •B2: Surface Appearance. Randomly alter the texture of the working surface (e.g., tabletop or floor). 

### A.3 Light Conditions

This dimension evaluates the model’s visual understanding under different lighting conditions. It includes four sub-dimensions, all implemented by modifying scene XML definition files:

*   •L1: Diffuse. The diffuse color, which defines the light color uniformly reflected by object surfaces (adjusted via RGB channels; e.g., 1 0 0 indicates red diffuse light, making objects appear reddish). 
*   •L2: Direction. Change the direction of the parallel light source, which significantly affects color rendering and shading. 
*   •L3: Specular. The intensity of the specular highlight on object surfaces (e.g., the bright spot reflected on metals). Larger values yield more distinct highlights, strongly influencing scene style. 
*   •L4: Shadows. Boolean variable (true/false) indicating whether shadows of the robot arm and objects are cast in the scene. 

### A.4 Camera Viewpoints

This dimension tests the model’s view-free representation and generalization ability by changing camera viewpoints. All perturbations are implemented by modifying the Problem class interface, with parameters derived from task filenames:

*   •C1: Camera Distance. Move the camera along its optical axis, changing the distance to the scene center. Camera distances are valued among 1.01×1.01\times to 2.00×2.00\times the original value. 
*   •C2: Spherical Position. Perturb camera position on a sphere centered at the scene, altering azimuth (Δ​θ)(\Delta\theta) and elevation (Δ​ϕ)(\Delta\phi) within 15∘15^{\circ}–75∘75^{\circ} cones. 
*   •C3: Camera Orientation. Fix the camera position but perturb its orientation (yaw, pitch, roll), valued within 2∘2^{\circ} to 10∘10^{\circ}. 

### A.5 Robot Initial States

*   •Initial Joint Angle. Random perturbations are applied to the robot arm’s initial joint positions (qpos). Perturbation magnitudes are valued from 0.1 to 0.5. This perturbation is implemented by modifying the Problem class interface. 

### A.6 Language Instructions

This dimension employs large language models (LLMs) to rewrite original task instructions, testing model generalization and reasoning ability in natural language:

*   •R1: Distraction. Task instructions are rewritten into longer and more conversational forms that contain additional but task-irrelevant contextual cues. 
*   •R2: Common Sense. Replacing the existing object descriptions with commonsense-based descriptions to test information extraction and filtering. 
*   •R3: Reasoning Chain. For multi-step reasoning instructions, perturbations involve altering reasoning complexity. 

Table 4: Examples of Language Instruction Rewriting

### A.7 Sensor Noise

This dimension simulates real-world sensor imperfections to evaluate robustness under degraded input quality:

*   •N1: Motion Blur. Simulates blur caused by relative motion between camera and scene. Higher levels correspond to larger blur kernels, longer trajectories, and more severe blur. 
*   •N2: Gaussian Blur. Simulates optical blur caused by defocus. Higher levels correspond to larger kernel size and standard deviation, resulting in smoother images with greater detail loss. 
*   •N3: Zoom Blur. Simulates radial blur caused by rapid zoom during exposure. Higher levels increase zoom center and blur intensity, producing strong vignetting. 
*   •N4: Fog. Simulates atmospheric interference such as fog or haze. Higher levels increase fog density and brightness, lowering image contrast and saturation. 
*   •N5: Glass Blur. Simulates distortions and refractions caused by viewing through textured glass. Higher levels increase distortion amplitude and range, resulting in severe local pixel displacements. 

Perturbation parameters are shown in Table[5](https://arxiv.org/html/2510.13626v3#A1.T5 "Table 5 ‣ A.7 Sensor Noise ‣ Appendix A Perturbation Dimensions ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

Table 5: Noise perturbation parameters.

Appendix B Model Details
------------------------

This appendix provides comprehensive descriptions of all models evaluated in our study, covering their architectural designs, training data sources, and key implementation specifications. We aim to offer sufficient transparency such that the reported results can be faithfully reproduced and compared against future work.

### B.1 Model Overview

We evaluate a diverse set of vision-language-action (VLA) models that represent different design choices in terms of architecture and training strategy, enabling us to systematically analyze how different factors contribute to task performance and robustness. For each model, we summarize its backbone, modality encoders, fusion mechanisms, and decision heads.

Table 6: Model HuggingFace repository addresses.

### B.2 OpenVLA(Kim et al., [2024](https://arxiv.org/html/2510.13626v3#bib.bib11)) and OpenVLA-OFTs(Kim et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib12))

Base Architecture. OpenVLA adopts a modular vision-language architecture built on the Prismatic-7B VLM. The visual encoder is a 600M-parameter dual-backbone composed of SigLIP and DINOv2, whose outputs are concatenated along the channel dimension to enhance spatial reasoning capabilities crucial for robotic control. A lightweight two-layer MLP projector maps the fused visual features into the input space of a Llama2-7B language backbone, which integrates visual and textual inputs through cross-attention. This design enables OpenVLA to leverage both semantic understanding and spatial grounding for action prediction. To adapt the VLM backbone for robotic control, continuous robot actions are discretized into 256 bins per dimension and represented as tokens within the LLM vocabulary. The 256 least frequently used tokens of the Llama tokenizer are replaced by action tokens, and training proceeds with the standard next-token prediction objective applied to action sequences.

Training Strategy. The training pipeline consists of two stages: an initial pre-training followed by supervised fine-tuning. OpenVLA is pre-trained on the Open X-Embodiment (OpenX) dataset, which includes over 970k robot trajectories across multiple embodiments and tasks. The model is trained end-to-end with a cross-entropy loss applied exclusively to the action tokens. Unlike typical VLM practices, the vision encoder is fine-tuned rather than frozen, enabling the model to capture fine-grained spatial details crucial for robotic control.

Variants. In addition to the baseline OpenVLA models, we consider the OpenVLA-OFT family of variants:

*   •OpenVLA-OFT: A parallel decoding variant enabling simultaneous prediction of all actions in a single forward pass. It employs continuous action representations through a multi-layer MLP head and is trained with an L1 regression objective, resulting in faster inference and more precise action generation, and it incorporates Feature-wise Linear Modulation (FiLM) to enhance language grounding. 
*   •OpenVLA-OFT_w: A variant of OpenVLA-OFT that removes the first-person wrist camera input and retains only the third-person view. This model is trained from OpenVLA with the official OFT hyperparameters on four LIBERO benchmark suites for 150K steps using 8×\times A100 GPUs. 
*   •OpenVLA-OFT_m: A mixed-training variant that adopts the official mix-SFT weights. Unlike suite-specific training, this model is jointly trained across all four LIBERO suites, enabling it to learn from a broader distribution of tasks and environments. 

### B.3 π 0\pi_{0}([Black et al.,](https://arxiv.org/html/2510.13626v3#bib.bib2)) and π 0\pi_{0}-fast(Pertsch et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib22))

Base Architecture. The π 0\pi_{0} architecture is inspired by the Transfusion framework, which trains a single Transformer with multiple objective functions: a flow-matching loss for continuous output tokens and a cross-entropy loss for discrete tokens. Building upon this, π 0\pi_{0} implements two sets of transformer weights (one initialized from the VLM and a smaller action expert). The core model comprises a VLM base (PaliGemma) for semantic understanding of multimodal inputs (multiple RGB images, language instructions, and proprioceptive state q t q_{t}), and action tokens are projected and routed to a smaller action-expert.

Training Strategy. The training follows a two-stage paradigm: (i) large-scale, diverse pre-training on a mixture dataset to learn broad capabilities and recovery behaviors; (ii) post-training on smaller, high-quality curated datasets to induce dexterity and fluent task execution. The pre-training mixture is carefully reweighted to avoid over-representation.

π 0\pi_{0}-fast: Efficient Action Tokenization. The π 0\pi_{0}-fast variant introduces the FAST tokenization method to compress action sequences. FAST combines a Discrete Cosine Transform (DCT) for converting temporal action trajectories into a sparse frequency-domain representation, followed by Byte-Pair Encoding (BPE) to losslessly compress the sparse DCT coefficient matrix into dense tokens.

### B.4 Nora(Hung et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib9))

Base Architecture. NORA is a 3B-parameter general-purpose VLA model optimized for robotic tasks. It adopts the Qwen-2.5-VL-3B multimodal model as its backbone, chosen for its strong visual-semantic understanding capabilities, which enhance visual reasoning and action grounding. The model processes natural language task instructions and single-frame (as per its implementation) visual observations as input. It outputs discrete action sequences by employing the FAST+ tokenizer to discretize continuous action tokens.

Training Strategy. NORA is pre-trained on the Open X-Embodiment dataset, which includes trajectories from various robots performing diverse tasks. This phase aims to equip the model with broad robotic capabilities and strong generalization. Training was conducted on 8×\times H100 GPUs for approximately three weeks (totaling 4000 GPU hours), using the AdamW optimizer with a batch size of 256 over 1.1 million gradient steps. A linear warmup followed by cosine decay was applied to the learning rate.

### B.5 WorldVLA(Cen et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib5))

Base Architecture. WorldVLA is an autoregressive action-world model that unifies visual-language-action (VLA) modeling and world modeling within a single, integrated framework. The core idea is to jointly learn a policy model for action generation and a world model for future state prediction, allowing the two components to mutually enhance each other. The model is initialized from Chameleon, a unified image understanding and generation model. It employs three tokenizers: a VQ-GAN-based image tokenizer, a BPE-based text tokenizer, and an action tokenizer that discretizes each dimension of the continuous robot action into 256 bins. All modalities (text, image, action) are discretized into tokens and modeled autoregressively within a unified sequence. A key architectural innovation is a customized attention mask for action generation that prevents the current action from attending to previous actions, thereby mitigating error propagation and enabling more robust parallel action chunk prediction.

Training Strategy. The model is trained on a mixture of action-modeling data and world-modeling data. The action-modeling data trains the model to generate action chunks given a language instruction and a history of image observations, using a loss computed only on the action tokens. The world-modeling data trains the model to predict the next image frame given the current image and action, using a loss computed only on the image tokens. This joint training strategy encourages the learning of shared representations: the world model acquires an understanding of environmental physics to aid task-relevant action generation, while the action model enhances visual understanding to support accurate frame prediction. The model is evaluated on the LIBERO benchmark suite, with training leveraging 90% of the successful trajectories for training and 10% for validation.

### B.6 UniVLA(Li et al., [2025](https://arxiv.org/html/2510.13626v3#bib.bib14))

Base Architecture. UniVLA is a universal visual-language-action model that operates in a discrete, task-centric latent action space to achieve cross-embodiment generalization. The architecture is built upon a pre-trained Prismatic-7B VLM, which integrates a fused visual encoder (SigLip and DINOv2), a projection layer, and an LLaMA-2 LLM. A key innovation is the extension of the LLM’s vocabulary with special action tokens to represent quantized latent actions. The model takes a visual observation and a language instruction as input and autoregressively predicts a sequence of these latent action tokens. For deployment on specific robots, a lightweight action decoder head is added, which uses multi-head attention pooling to map the predicted latent actions into the robot’s executable low-level control space.

Training Strategy. The training process involves three stages. First, a latent action model is trained in a self-supervised manner on large-scale video datasets to learn a discrete codebook of task-centric actions. This model uses a DINOv2-based reconstruction objective and conditions on language instructions to disentangle task-relevant dynamics from irrelevant visual changes. Second, the universal policy is pre-trained to predict these latent action tokens from observations and instructions, leveraging the generalizable representations of the pre-trained VLM. This approach compresses the action space dramatically, leading to significantly faster convergence compared to methods operating in raw action spaces. Finally, for downstream adaptation, the entire model is fine-tuned end-to-end with a combined loss for latent action prediction and low-level action regression, often using parameter-efficient methods like LoRA. A history-augmented input scheme, where past latent actions are fed back as context, is employed to enhance performance in long-horizon tasks.

### B.7 RIPT-VLA(Brohan et al., [2022](https://arxiv.org/html/2510.13626v3#bib.bib3))

Base Architecture. The base model for RIPT-VLA is OpenVLA-OFT, a continuous-action VLA model where the action head is typically trained with an L1 regression loss. To make this architecture compatible with reinforcement learning, which requires a probabilistic policy output, RIPT-VLA augments the model with a lightweight auxiliary head that predicts the scale parameter σ θ\sigma_{\theta} for the action distribution. The policy is then treated as a factorized Laplace distribution (for L1 loss) with the original model output as the mean μ θ\mu_{\theta} and the new head’s output as the scale. This allows for sampling actions and computing the log-probability log⁡π θ​(a t|a<t,c)\log\pi_{\theta}(a_{t}|a_{<t},c) in closed form, which is essential for policy gradient updates.

Training Strategy. RIPT-VLA introduces a third stage of Reinforcement Interactive Post-Training (RIPT) following the standard pre-training and supervised fine-tuning (SFT) stages. The strategy is centered on the Dynamic Sampling Leave-One-Out PPO (LOOP) framework. In the rollout collection phase, for a given context c i c_{i}, K K trajectories are sampled from the current policy. The RLOO advantage estimation method is used to compute advantages from the sparse binary rewards. A key innovation is a dynamic rejection mechanism that filters out context samples where all K K rollouts receive identical rewards (all successes or all failures), thus ensuring that the training batch contains meaningful learning signals. During the policy optimization phase, the PPO algorithm is applied to the collected rollouts to maximize the expected task success rate, with the policy update constrained by the probability ratio r i=π θ​(a i|c i)/π ψ​(a i|c i)r_{i}=\pi_{\theta}(a_{i}|c_{i})/\pi_{\psi}(a_{i}|c_{i}) to ensure stable training. This iterative process of data collection and optimization allows the model to improve its performance through environment interaction, specifically targeting and overcoming failure modes encountered during deployment.

Appendix C Perturbations and Benchmark Construction
---------------------------------------------------

### C.1 Data Generation and Filtering

We began with the 40 evaluation tasks from LIBERO and generated 500 instances for each of the four generalization sub-tasks (Spatial, Object, Goal, Long) across the seven generalization dimensions, resulting in an initial set of 14,000 candidate tasks. These tasks were evaluated using several widely adopted baseline models to assess performance distributions, as summarized in Section [2](https://arxiv.org/html/2510.13626v3#S2 "2 How Do Single-Dimension Perturbations Affect VLA Models? ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

Tasks that were solved by all models, or by a large majority, were removed to avoid ceiling effects. We further balanced the remaining tasks across augmentation sub-dimensions to prevent bias. The final test-only benchmark consists of 10,030 tasks spanning all seven dimensions.

### C.2 Dataset Composition

Table [7](https://arxiv.org/html/2510.13626v3#A3.T7 "Table 7 ‣ C.2 Dataset Composition ‣ Appendix C Perturbations and Benchmark Construction ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models") presents the final distribution of evaluation tasks across generalization dimensions and sub-task categories.

Table 7: Distribution of the evaluation dataset across dimensions and different categories.

### C.3 Difficulty Assessment

We evaluated the 10,030 tasks using four representative models—OpenVLA-OFT, π 0\pi_{0}, π 0\pi_{0}-fast, and UniVLA—and stratified task difficulty based on how many of these models succeeded on each instance:

*   •Level 1 (L1): solved by all four models; 
*   •Level 2 (L2): solved by exactly three models; 
*   •Level 3 (L3): solved by exactly two models; 
*   •Level 4 (L4): solved by exactly one model; 
*   •Level 5 (L5): solved by none. 

Figure [7](https://arxiv.org/html/2510.13626v3#A3.F7 "Figure 7 ‣ C.3 Difficulty Assessment ‣ Appendix C Perturbations and Benchmark Construction ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models") illustrates the proportion of tasks at each difficulty level for every dimension.

![Image 7: Refer to caption](https://arxiv.org/html/2510.13626v3/imgs/difficulty_pies.png)

Figure 7: Proportion of tasks per difficulty level across the seven generalization dimensions.

### C.4 Model Performance by Difficulty Level

We further analyzed how model accuracy varies with task difficulty. Figure [8](https://arxiv.org/html/2510.13626v3#A4.F8 "Figure 8 ‣ D.3 Trajectory Collection ‣ Appendix D Training Dataset Construction ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models") shows the success rates of each model across the five difficulty levels.

Appendix D Training Dataset Construction
----------------------------------------

### D.1 Dataset Overview

The generalized training dataset consists of over 20,000 successful trajectories, covering a wide range of task variations and environment configurations. Figure[9](https://arxiv.org/html/2510.13626v3#A4.F9 "Figure 9 ‣ D.5 Storage Format ‣ Appendix D Training Dataset Construction ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models") shows the distribution of the 7-dimensional robot actions in the dataset. The plots are arranged from top to bottom and left to right, corresponding to the seven action dimensions, respectively. This visualization demonstrates the diversity and coverage of the actions captured in the generalized dataset.

The dataset includes six types of task variants and environment modifications: objects spanning, environment sampling, light variations, camera-view shifts, LLM-based language rewrites, and sensor noise. Among these, the objects spanning variant contains only compounding objects, which are generated by executing existing trajectories and selecting only the successful ones. Variants involving pose changes were not added due to the limited reliability of automatically generated trajectories.

### D.2 Data Generation Process

The generalized dataset was constructed using the same automated generalization pipeline, with variations in parameters to produce diverse scenarios:

*   •Objects Positioning: For compounding objects, distractor objects and their poses were varied while ensuring no overlap with the test set. 
*   •Background Environment Sampling: Additional textures for tables, walls, and floors were automatically sampled to avoid overlap with the test environments. 
*   •Light Variations: Different lighting parameters were applied to the scenes. 
*   •Camera-view Shifts: Camera angles differed by 5° on the spherical coordinate system compared to the test set. 
*   •LLM-based Language Rewrites: New language instructions were generated to provide additional linguistic diversity. 
*   •Image Noise: Sensor noise parameters differed from those listed in Table[5](https://arxiv.org/html/2510.13626v3#A1.T5 "Table 5 ‣ A.7 Sensor Noise ‣ Appendix A Perturbation Dimensions ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"). 

### D.3 Trajectory Collection

Trajectory collection was performed using the original LIBERO dataset’s (state,action)(\text{state},\text{action}) pairs, executed in the newly generated environments. Only successful trajectories were retained, and any actions corresponding to no-ops were filtered out. Specifically, 2,400 trajectories were collected for the compounding object variant, while 4,000 trajectories were collected for each of the other variants, resulting in a total of 22,400 trajectories. After filtering, over 20,000 high-quality trajectories were retained for training.

![Image 8: Refer to caption](https://arxiv.org/html/2510.13626v3/x7.png)

Figure 8: Model performance trends across perturbation difficulty levels. The line plots show the success rate of each model as the intensity of all seven different perturbation dimensions increases.

### D.4 Training Configuration

Using this dataset, we performed mixed fine-tuning based on the official OpenVLA-OFT weights. The training was conducted on 8×A100 8\times\text{A100} GPUs with a learning rate of 5×10−4 5\times 10^{-4} for 100,000 steps. The batch size was set to 2 per GPU, resulting in an effective batch size of 16. We employed the AdamW optimizer with weight decay of 0.1 and used a cosine learning rate schedule with warmup. The training results on LIBERO-plus are shown in Table[2](https://arxiv.org/html/2510.13626v3#S6.T2 "Table 2 ‣ 6.2 Does Training on Generalized Sets Improve Generalization? ‣ 6 LIBERO-Plus ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

### D.5 Storage Format

All trajectories are stored in the rlds format, consistent with standard practices for robotics datasets and ensuring compatibility with existing training pipelines.

![Image 9: Refer to caption](https://arxiv.org/html/2510.13626v3/imgs/dataset_action.png)

Figure 9: Distribution of the 7-dimensional robot actions in the generalized dataset. Plots are arranged from top to bottom and left to right, corresponding to action dimensions 1–7.

Appendix E Goal Replacement Rollout Cases Analysis
--------------------------------------------------

To further probe whether Vision-Language-Action (VLA) models genuinely understand and act upon natural language instructions, we designed a goal replacement evaluation. In this task, the target object specified in both the instruction and the task goal was replaced with an alternative object from the same scene, while keeping the rest of the environment unchanged. For example, an original instruction such as “pick up the alphabet soup and place it in the basket” could be modified to “pick up the tomato sauce and place it in the basket”. We performed this manipulation on the object suite, where misalignment between model actions and instructions was most pronounced. Figure[5](https://arxiv.org/html/2510.13626v3#S6.F5 "Figure 5 ‣ 6.1 Benchmark Construction ‣ 6 LIBERO-Plus ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models")(b) summarizes the performance drop across models, while the rollout cases in Figure[10](https://arxiv.org/html/2510.13626v3#A5.F10 "Figure 10 ‣ Appendix E Goal Replacement Rollout Cases Analysis ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models") reveal how these degradations manifest in execution.

From these results, we observed two key patterns:

1.   1.Lack of cross-object generalization in instruction following. Across all tested instances, models failed to adapt to the new target specified in the instruction, with success rates in replaced-target tasks dropping nearly to zero. This drop was particularly dramatic for OpenVLA-OFT, whose accuracy in the modified target setting diminished from high baseline values to almost complete failure. This confirms that the robustness observed in earlier language perturbation experiments did not originate from true linguistic comprehension—the models appear to ignore linguistic signals and rely instead on fixed, learned perception–action associations. 
2.   2.

Over-reliance on fixed vision–action mappings rather than dynamic instruction-based planning. In nearly all rollout cases (Figure[10](https://arxiv.org/html/2510.13626v3#A5.F10 "Figure 10 ‣ Appendix E Goal Replacement Rollout Cases Analysis ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models")), the model performed the original action for the original target even when the instruction had explicitly changed. For example:

    *   •In case (a), the new instruction specified picking up the butter, yet the model still picked up the alphabet soup as in the original task. 
    *   •In case (c), the model was instructed to pick up tomato sauce, but executed the original butter action. 
    *   •Similar behavior was observed in (d) and (e), where the model persisted with the original target (e.g., chocolate pudding, cream cheese) rather than adjusting to the new goal. 

These behavioral patterns indicate that the VLA models in our study function more like “visual pattern matchers” mapping scene configurations to predetermined action sequences, rather than integrating task-relevant

![Image 10: Refer to caption](https://arxiv.org/html/2510.13626v3/x8.png)

Figure 10: Behavioral Analysis of Goal Replacement Failures. Case studies showing model responses to modified instructions. For each pair: original→new instruction (above); actually executed behavior (below). The consistent execution of original tasks despite changed targets indicates shallow language processing and strong bias toward memorized visual-action associations.

Appendix F Details of the Compositional Generalization Experiments
------------------------------------------------------------------

### F.1 Success Rate Record

Table[8](https://arxiv.org/html/2510.13626v3#A6.T8 "Table 8 ‣ F.1 Success Rate Record ‣ Appendix F Details of the Compositional Generalization Experiments ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models") reports the pairwise success rates across different perturbation dimensions. Each diagonal entry corresponds to the performance under a single perturbation dimension, while the off-diagonal entries represent joint perturbations of two dimensions. This analysis allows us to examine not only the robustness of models to isolated disturbances, but also the interaction effects between multiple perturbations, which are critical for assessing compositional generalization in realistic robotic scenarios.

Table 8: Pairwise evaluation results across different perturbation dimensions.

### F.2 Significance Experiments for Compositional Generalization

To ensure that the observed deviations between the expected product-based success rates and the actual joint success rates are not due to random chance, we conduct significance experiments. Specifically, we aim to statistically validate whether the negative compositional gaps indeed reflect systematic interaction effects between perturbations, rather than sampling noise arising from finite trials. For this purpose, we adopt the classical chi-square test for independence.

Let n 00 n_{00} be the number of samples succeeding under neither of the two perturbations, n 01 n_{01} the number succeeding under perturbation 2, n 10 n_{10} the number succeeding under perturbation 1, and n 11 n_{11} the number succeeding under both perturbations.

*   •Chi-square test for independence: To statistically assess whether the deviation is significant, we consider the 2×2 2\times 2 contingency table of success counts under perturbations D i D_{i} and D j D_{j}:

D j=0 D j=1 Total D i=0 n 00 n 01 n 0⁣⋅D i=1 n 10 n 11 n 1⁣⋅Total n⋅0 n⋅1 n\begin{array}[]{c|cc|c}&D_{j}=0&D_{j}=1&\text{Total}\\ \hline\cr D_{i}=0&n_{00}&n_{01}&n_{0\cdot}\\ D_{i}=1&n_{10}&n_{11}&n_{1\cdot}\\ \hline\cr\text{Total}&n_{\cdot 0}&n_{\cdot 1}&n\end{array}

The chi-square statistic is then given by

χ 2=∑r,c(O r​c−E r​c)2 E r​c,\chi^{2}=\sum_{r,c}\frac{(O_{rc}-E_{rc})^{2}}{E_{rc}},

where O r​c O_{rc} denotes the observed count and E r​c=(row total)×(column total)n E_{rc}=\frac{(\text{row total})\times(\text{column total})}{n} is the expected count under the independence hypothesis. 

*   •p-value: Given the chi-square statistic χ 2\chi^{2} and the corresponding degrees of freedom (here dof=1\text{dof}=1 for a 2×2 2\times 2 table), the _p-value_ is the probability of observing a test statistic at least as extreme as χ 2\chi^{2} under the null hypothesis of independence:

p=P​(χ dof=1 2≥χ 2),p=P\left(\chi^{2}_{\text{dof}=1}\geq\chi^{2}\right),

where χ dof=1 2\chi^{2}_{\text{dof}=1} denotes a chi-square distribution with 1 degree of freedom. A small p p-value (e.g., <0.05<0.05) indicates strong evidence against the independence assumption. 

A large χ 2\chi^{2} value (with a small p p-value) indicates that the joint success/failure distribution under perturbations d i d_{i} and d j d_{j} deviates significantly from the independence assumption, implying interaction effects between the two perturbations. Conversely, a small χ 2\chi^{2} (large p p-value) suggests no evidence against independence.

Table 9: Chi-square test results for perturbation pairs

From Table[9](https://arxiv.org/html/2510.13626v3#A6.T9 "Table 9 ‣ F.2 Significance Experiments for Compositional Generalization ‣ Appendix F Details of the Compositional Generalization Experiments ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models"), it can be observed that most perturbation pairs yield large χ 2\chi^{2} values, with correspondingly tiny p p-values, below conventional significance thresholds (0.05 0.05). This indicates that the joint distribution under different perturbations deviates strongly from the independence assumption, implying clear interaction effects between perturbations.

Overall, the results consistently demonstrate that perturbation interactions are significant and cannot be ignored when evaluating compositional generalization.

Appendix G Failure Cases Study
------------------------------

To gain deeper insights into the model’s failure mechanisms beyond aggregate performance metrics, we conduct a qualitative analysis of characteristic error patterns across different perturbation types. This case study reveals how each perturbation dimension induces distinct failure modes in object localization, task understanding, and action execution, providing explanatory context for the quantitative results presented in previous sections. Typical failure cases can be seen in Figures[17](https://arxiv.org/html/2510.13626v3#A7.F17 "Figure 17 ‣ Appendix G Failure Cases Study ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models") to[19](https://arxiv.org/html/2510.13626v3#A7.F19 "Figure 19 ‣ Appendix G Failure Cases Study ‣ LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models").

![Image 11: Refer to caption](https://arxiv.org/html/2510.13626v3/x9.png)

Figure 11: Rendering results with background texture perturbations. The top-left image is the original; the others show results with the textures as labeled.

![Image 12: Refer to caption](https://arxiv.org/html/2510.13626v3/x10.png)

Figure 12: Rendering results under background texture perturbations, comparing the original image (top-left) with transformed versions. The labels denote the following transformation parameters: hr (horizontal rotation angle), vr (vertical rotation angle), dis (distance pulled away), chr (in-place horizontal rotation angle), and cvr (in-place vertical rotation angle).

![Image 13: Refer to caption](https://arxiv.org/html/2510.13626v3/x11.png)

Figure 13: Rendering results with robot initial state perturbations. The top-left image is the original; the others show results with the norm of the change in the robot’s joint angles as labeled.

![Image 14: Refer to caption](https://arxiv.org/html/2510.13626v3/x12.png)

Figure 14: Rendering results with light perturbations. The top-left image is the original; the others show results with the relative change as labeled.

![Image 15: Refer to caption](https://arxiv.org/html/2510.13626v3/x13.png)

Figure 15: Rendering results with sensor noise perturbations. The top-left image is the original; the others show results corresponding to the type and severity of the applied noise, as indicated by the labels.

![Image 16: Refer to caption](https://arxiv.org/html/2510.13626v3/x14.png)

Figure 16: Rendering results with object layout perturbations. The top-left image is the original; the others show results with the number of added objects as labeled.

![Image 17: Refer to caption](https://arxiv.org/html/2510.13626v3/x15.png)

Figure 17: Failure Mode Analysis Across Perturbation Types. Visualization of characteristic failure patterns induced by each perturbation dimension, revealing distinct vulnerability profiles: camera shifts cause viewpoint-dependent localization errors; language modifications lead to semantic misinterpretations; lighting variations introduce shadow artifacts; sensor noise produces feature corruption; initial state changes affect trajectory planning; and object distractors trigger recognition confusion.

![Image 18: Refer to caption](https://arxiv.org/html/2510.13626v3/x16.png)

Figure 18: Failure Mode Analysis Across Perturbation Types. Visualization of characteristic failure patterns induced by each perturbation dimension, revealing distinct vulnerability profiles: camera shifts cause viewpoint-dependent localization errors; language modifications lead to semantic misinterpretations; lighting variations introduce shadow artifacts; sensor noise produces feature corruption; initial state changes affect trajectory planning; and object distractors trigger recognition confusion.

![Image 19: Refer to caption](https://arxiv.org/html/2510.13626v3/x17.png)

Figure 19: Failure Mode Analysis Across Perturbation Types. Visualization of characteristic failure patterns induced by each perturbation dimension, revealing distinct vulnerability profiles: camera shifts cause viewpoint-dependent object localization inaccuracy; object distractors provoke recognition confusion and mislocalization of the target, in some cases leading to incorrect collision-prone trajectories when arm motion flexibility is insufficient.

Appendix H Detailed results of LIBERO-Plus
------------------------------------------

This section presents a comprehensive analysis of generalization performance under diverse perturbations on the LIBERO-Plus benchmark. Table LABEL:tab:detail-results-libero-pro provides detailed success rates across seven perturbation categories (Camera, Robot Initialization, Language Instruction, Lighting, Background, Sensor Noise, and Scene Layout) for various VLA methods, with results further broken down by task suite (Spatial, Object, Goal, and Long). The comparative analysis reveals significant differences in robustness patterns across methods and perturbation types, offering valuable insights for understanding model generalization capabilities.

Table 10: Detailed generalization performance comparison across different perturbation types on the LIBERO-Plus benchmark. The table reports success rates (%) for various VLA methods under seven distinct perturbation categories and their average (Total). Results are further broken down by task suite to provide fine-grained insights into each method’s robustness capabilities.

|  | Camera | Robot | Language | Light | Background | Noise | Layout | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OpenVLA |
| Spatial | 0.0 | 3.7 | 27.7 | 12.3 | 50.4 | 12.0 | 40.7 | 19.4 |
| Object | 0.5 | 4.5 | 21.0 | 1.0 | 45.2 | 11.4 | 22.4 | 14.0 |
| Goal | 2.5 | 2.7 | 21.5 | 9.0 | 27.1 | 19.5 | 25.6 | 15.1 |
| Long | 0.0 | 3.0 | 22.2 | 10.6 | 19.4 | 17.6 | 28.3 | 14.3 |
| Avg | 0.8 | 3.5 | 23.0 | 8.1 | 34.8 | 15.2 | 28.5 | 15.6 |
| OpenVLA-OFT |
| Spatial | 88.3 | 40.0 | 80.5 | 98.3 | 97.3 | 96.3 | 93.9 | 84.0 |
| Object | 38.9 | 25.4 | 99.0 | 73.7 | 97.6 | 72.3 | 71.8 | 66.5 |
| Goal | 62.0 | 25.2 | 53.2 | 93.9 | 92.5 | 75.2 | 59.1 | 63.0 |
| Long | 38.7 | 38.2 | 87.0 | 89.4 | 86.8 | 63.5 | 76.9 | 66.4 |
| Avg | 56.4 | 31.9 | 79.5 | 88.7 | 93.3 | 75.8 | 74.2 | 69.6 |
| OpenVLA-OFT_w |
| Spatial | 8.8 | 39.7 | 83.6 | 88.4 | 99.2 | 55.3 | 82.7 | 62.5 |
| Object | 10.1 | 31.4 | 76.4 | 85.9 | 96.4 | 48.3 | 66.3 | 56.0 |
| Goal | 16.4 | 39.9 | 47.1 | 85.3 | 89.0 | 54.9 | 61.8 | 53.3 |
| Long | 6.2 | 43.8 | 77.3 | 46.0 | 90.7 | 43.0 | 72.0 | 52.2 |
| Avg | 10.4 | 38.6 | 70.5 | 76.8 | 93.6 | 49.9 | 69.9 | 55.8 |
| OpenVLA-OFT_m |
| Spatial | 55.3 | 19.7 | 92.7 | 100.0 | 92.3 | 85.2 | 94.5 | 75.4 |
| Object | 70.2 | 18.1 | 98.5 | 100.0 | 91.9 | 94.1 | 77.4 | 77.1 |
| Goal | 56.6 | 17.1 | 47.6 | 87.8 | 94.7 | 65.7 | 46.6 | 56.2 |
| Long | 41.0 | 31.8 | 88.3 | 82.1 | 85.5 | 69.9 | 61.0 | 63.9 |
| Avg | 55.6 | 21.7 | 81.0 | 92.7 | 91.0 | 78.6 | 68.7 | 67.9 |
| NORA |
| Spatial | 4.3 | 50.9 | 63.8 | 66.8 | 65.5 | 12.5 | 84.6 | 47.6 |
| Object | 0.5 | 28.4 | 76.4 | 25.3 | 54.8 | 5.7 | 55.8 | 34.4 |
| Goal | 2.9 | 31.1 | 56.6 | 60.6 | 60.5 | 18.2 | 53.9 | 38.8 |
| Long | 1.2 | 39.4 | 64.0 | 30.3 | 54.0 | 15.1 | 59.5 | 36.3 |
| Avg | 2.2 | 37.0 | 65.1 | 45.7 | 58.6 | 12.8 | 62.1 | 39.0 |
| WorldVLA |
| Spatial | 0.0 | 44.3 | 46.3 | 65.1 | 19.8 | 11.7 | 46.1 | 32.5 |
| Object | 0.0 | 26.4 | 57.2 | 20.5 | 17.3 | 18.0 | 53.6 | 28.6 |
| Goal | 0.3 | 30.6 | 42.2 | 68.8 | 30.3 | 13.5 | 47.4 | 31.8 |
| Long | 0.0 | 12.2 | 20.6 | 20.4 | 1.7 | 1.6 | 4.4 | 8.2 |
| Avg | 0.1 | 27.9 | 41.6 | 43.7 | 17.1 | 10.9 | 38.0 | 25.0 |
| UniVLA |
| Spatial | 1.1 | 52.6 | 83.9 | 96.6 | 90.7 | 15.7 | 69.5 | 55.5 |
| Object | 0.0 | 42.2 | 86.9 | 25.6 | 81.5 | 10.4 | 27.3 | 36.7 |
| Goal | 3.9 | 37.9 | 45.6 | 89.6 | 78.3 | 33.5 | 22.6 | 40.7 |
| Long | 1.9 | 53.2 | 64.2 | 65.7 | 74.4 | 25.4 | 16.4 | 39.9 |
| Avg | 1.8 | 46.2 | 69.6 | 69.0 | 81.0 | 21.2 | 31.9 | 42.9 |
| π 0\pi_{0} |
| Spatial | 17.8 | 6.6 | 58.8 | 89.7 | 90.7 | 90.9 | 89.1 | 60.7 |
| Object | 22.2 | 8.3 | 70.0 | 90.9 | 91.1 | 87.0 | 76.2 | 61.4 |
| Goal | 12.3 | 5.6 | 39.3 | 84.2 | 76.5 | 76.5 | 44.7 | 44.9 |
| Long | 3.8 | 3.6 | 68.4 | 74.5 | 69.5 | 64.4 | 69.6 | 48.4 |
| Avg | 13.8 | 6.0 | 58.8 | 85.0 | 81.4 | 79.0 | 68.8 | 53.6 |
| π 0\pi_{0}_Fast |
| Spatial | 87.2 | 26.9 | 84.2 | 37.0 | 97.7 | 93.2 | 95.5 | 74.4 |
| Object | 72.0 | 27.6 | 71.5 | 71.0 | 95.2 | 93.1 | 84.5 | 72.7 |
| Goal | 70.8 | 20.5 | 47.3 | 95.3 | 60.9 | 69.7 | 51.6 | 57.5 |
| Long | 33.2 | 12.0 | 43.6 | 91.6 | 44.6 | 46.1 | 47.8 | 43.4 |
| Avg | 65.1 | 21.6 | 61.0 | 73.2 | 73.2 | 74.4 | 68.8 | 61.6 |
| RIPT-VLA |
| Spatial | 85.4 | 38.0 | 99.7 | 99.7 | 100.0 | 92.0 | 92.3 | 85.8 |
| Object | 37.9 | 26.4 | 80.8 | 85.9 | 99.2 | 68.0 | 70.1 | 64.3 |
| Goal | 65.7 | 23.2 | 45.4 | 74.2 | 79.7 | 71.0 | 59.8 | 58.0 |
| Long | 34.1 | 38.4 | 88.3 | 93.4 | 89.3 | 66.4 | 79.2 | 67.5 |
| Avg | 55.2 | 31.2 | 77.5 | 88.3 | 91.6 | 73.5 | 74.2 | 68.4 |
| Ours |
| Spatial | 98.4 | 31.7 | 96.0 | 99.3 | 98.8 | 86.3 | 97.8 | 86.1 |
| Object | 97.0 | 24.6 | 100.0 | 99.7 | 98.8 | 97.4 | 82.8 | 84.5 |
| Goal | 93.9 | 24.7 | 55.1 | 96.8 | 94.0 | 93.4 | 53.9 | 70.7 |
| Long | 82.6 | 40.7 | 94.8 | 83.2 | 85.1 | 80.6 | 80.3 | 77.7 |
| Avg | 92.8 | 30.3 | 85.8 | 94.9 | 93.9 | 89.3 | 77.6 | 79.5 |

