<!-- page 1 of 23 -->

arXiv:2611.33010v1 [cs.CV] 24 Nov 2026

# Embodied AI Fails the Mirror Test: How a Simple Mirror Breaks Robot Policies

Xuanchen Liu<sup>\*</sup>, Hejun Zhang<sup>\*</sup>, Boxuan Dong, Ying Wu, Heshuai Li, Wen Gao, Yonghong Tian, Weihao Yu† Peking University

Code: [https://github.com/iPPLab/robodojo-mirror](https://github.com/iPPLab/robodojo-mirror)Equal contribution. <sup>†</sup>Corresponding author: [weihao@pku.edu.cn](mailto:weihao@pku.edu.cn)

![Image block](doc:3b92937/tier:basic/page:1/block:5)

Figure 1. Overview of the mirror benchmark. (a) The animal mirror test motivates studying how robots act in the presence of reflections. (b) Four experimental configurations: no mirror, a single mirror, dual mirrors, and a mirrored tabletop. (c) Success rates of WALL-OSS and Awomo-0.5 across configurations, with changes relative to the no-mirror baseline in percentage points. Performance drops are computed from unrounded success rates. (d) Three failure categories in mirror scenes: collision, involving unintended contact with the mirror surface; phantom targeting, where the robot acts toward a reflected object; and spatial mislocalization, where the robot incorrectly estimates a physical target’s location.

## Abstract

Can a simple mirror expose the limitations of today’s robotic manipulation policies? Inspired by the mirror self-recognition test in animal cognition, we investigate whether robot policies can reliably manipulate physical objects in scenes containing their reflections. We introduce RoboDojo-Mirror, a benchmark built on RoboDojo that preserves task objectives, success criteria, and policy checkpoints while comparing a mirror-free baseline with single-mirror, dual-mirror, and mirrored-tabletop con ditions. Across five policies spanning Vision-Language-

Action models, World Action Models, and agentic policies, every mirror condition reduces aggregate success rates: averaged over the three conditions, the drop ranges from 10.8 to 56.7 percentage points across policies, and it reaches 62.5 points on the mirrored tabletop. Because a mirror is also a physical obstacle, we compare it against geometrically matched non-reflective panels; 50–88% of mirror-specific failures occur without recorded robot–panel contact, so direct collisions alone do not explain the degradation. Trajectory and contact analyses instead reveal recurring behaviors consistent with phantom targeting of reflected objects and spatial mislocalization of

1

<!-- page 2 of 23 -->

real ones. Targeted diagnostics further characterize grasping near reflections, policy-dependent pushing progress, and physical-target interaction under main-camera occlusion. Real-robot experiments with $\pi _ { 0 . 5 }$ and FastWAM also show lower overall success rates under the upright-mirror and mirrored-tabletop conditions. These findings reveal a shared vulnerability to reflective environments across diverse robot policies and motivate reflection-aware evaluation of embodied intelligence.

## 1. Introduction

Can an ordinary mirror reveal limitations in how robots connect visual observations to physical actions? The classical mirror self-recognition test examines whether animals can use reflections to guide actions toward their own bodies [10]. Inspired by this behavioral probe, we ask whether robot policies can reliably locate and manipulate physical objects when their observations also contain reflections of those objects.

Mirrors create a structured discrepancy between visual appearance and actionable space. Reflections preserve recognizable features and change with physical objects, yet their apparent locations contain no additional manipulable targets. They can also adjoin real objects in images, forming composite contours, or reveal otherwise occluded targets. These properties enable tests of two complementary capabilities: maintaining reliable manipulation in the presence of reflections, and using reflected observations to act on occluded targets.

Recent advances in generalist robot policies have expanded the range of manipulation tasks that can be performed from visual and language inputs, yet whether these policies possess the two capabilities above remains unclear. Vision-Language-Action models directly generate actions from multimodal observations, while World Action Models jointly model actions and future observations [2, 29]. Agentic policies provide another approach by selecting and invoking robot tools through repeated observation and reasoning [15]. However, strong performance under standard evaluation conditions does not establish robustness to changes in visual evidence. Controlled perturbation benchmarks have demonstrated substantial performance degradation under variations in viewpoints, lighting, backgrounds, and other conditions [7]. Reflections are not covered by these perturbations: rather than altering appearance, they duplicate task-relevant content at locations with a known geometric relationship to the physical scene.

Existing mirror-based evaluations have begun to examine embodied agents’ self-centric perception and interaction, including tasks inspired by mirror self-recognition [12]. We investigate a different operational setting: generalist policies performing external-object manipu-

lation under controlled mirror configurations. The question posed above breaks down into three parts: how reflections affect task completion, whether observed degradation extends beyond the effects of an inserted physical panel, and what execution behaviors accompany these changes.

We introduce RoboDojo-Mirror, an evaluation benchmark built on RoboDojo [3]. As illustrated in Fig. 1, it preserves the original manipulation objectives and success criteria while evaluating policies under four conditions: no mirror, a single mirror, dual mirrors, and a mirrored tabletop. On a shared set of eight tasks, we pair layouts and policy seeds across conditions to measure changes relative to each policy’s own mirror-free baseline. For selected policies, geometrically matched non-reflective panels provide additional controls for the effects of inserting physical structures. We further design three diagnostic scenarios, namely grasping on a mirrored tabletop, pushing an object connected to its reflection, and acting with reflections as the main visual cue, combining task outcomes with trajectory and contact observations. This protocol enables researchers to assess reflection robustness using existing policies and task evaluators, and to characterize failures beyond aggregate success rates.

Across five policies spanning Vision-Language-Action models, World Action Models, and agentic policies, all three mirror conditions reduce aggregate success rates, with average drops of 10.8–56.7 percentage points across policies. Matched panel comparisons show that 50–88% of mirror-specific failures occur without recorded robot–panel contact, so direct collisions alone do not explain the degradation. The accompanying behaviors are consistent with phantom targeting of reflected objects and spatial mislocalization of real ones. The three diagnostics further show more frequent empty grasps, pushing progress that varies with policy and contour, and limited physical-target contact even with mirror-related hints. Real-robot experiments with $\pi _ { 0 . 5 }$ and FastWAM show a similar overall degradation trend. Together, these results reveal a shared vulnerability to reflections across diverse robot policies.

## 2. Related Work

## 2.1. Robotic Manipulation Benchmarks and Visual Robustness

Robotic manipulation benchmarks provide complementary tools for evaluating policy capabilities. LIBERO studies knowledge transfer in lifelong robot learning [20]. RoboTwin 2.0 combines scalable data generation with structured domain randomization for bimanual manipulation [4], while RoboDojo provides a unified simulation and real-world evaluation framework for generalist manipulation policies [3]. Recent benchmarks place greater emphasis on robustness beyond nominal task success. LIBERO-

2

<!-- page 3 of 23 -->

Plus introduces controlled perturbations to object layouts, camera viewpoints, robot initial states, language, lighting, backgrounds, and sensor observations [7]. LIBERO-VPro evaluates closed-loop visual robustness by perturbing the evidence available during execution, including observation degradation, camera staleness, and cross-view consistency [17]. LIBERO-Pro2.0 further covers static and runtime shifts across environmental, observational, execution, robot-state, and language dimensions [35]. RoboPRO complements success-based evaluation with collision metrics under clutter and controlled perturbations [18]. Build ing on these evaluation principles, our work focuses on mirror-augmented manipulation, where reflections introduce structured visual ambiguity alongside physical scene changes. We evaluate task outcomes and contact behavior, and use geometrically matched non-reflective panels to examine performance differences beyond the presence of the panel itself.

## 2.2. Mirror Perception and Spatial Reasoning

Mirrors challenge visual understanding because reflected objects can resemble directly observed objects while occupying different physical locations. Early mirror-detection methods identify reflective regions through contextual contrasts [28], while video-based approaches exploit spatial and temporal correspondences [19]. These methods address the localization of mirror regions rather than the action consequences of reflected observations. Mirror3D further estimates mirror geometry to refine unreliable depth measurements on reflective surfaces [26]. More recently, MIRA-Bench evaluates reflection-aware perception, spatial reasoning, and scene-level decisions in real RGB-D mirror scenes, exposing difficulties in reconciling reflected appearance with depth measurements [30]. MirrorQA examines subject-centered left–right reasoning in mirror contexts [21]. Related diagnostic benchmarks, including HallusionBench [11] and IllusionVQA [25], investigate visual illusions and failures of image-grounded reasoning. Unlike these perception-focused studies, we evaluate task outcomes and contact behavior during closed-loop manipulation under reflections.

## 2.3. Mirror-Mediated Robotic Interaction

Robotic mirror research spans geometry and sensorimotor learning. Hart and Scassellati infer mirror viewpoints from learned sensorimotor relationships [14]. Marchand and Chaumette develop visual servoing for robot-mounted mirrors [22], while Lanillos et al. combine active inference and sensorimotor prediction for mirror self-recognition and self/other distinction [16]. Yoshioka et al. exploit mirror reflections to observe occluded regions, while UMI incorporates side mirrors for manipulation and shows that corrected mirror views can outperform uncorrected ones [6, 31]. Re-

cent embodied evaluations extend mirror-based tests to multimodal agents. MirrorBench studies self-centric intelligence through simulated mirror interaction [12], while Ziliotto et al. evaluate whether agents can infer hidden self-attributes from reflections and use this evidence to guide actions [36]. Beyond self-centric tasks, Being-M0.7 evaluates mirror-assisted grasping of a directly occluded toy in a real-world humanoid task [33]. Our work studies reflection robustness across multiple generalist policies and manipulation tasks under controlled mirror configurations.

## 3. Benchmark Design and Evaluation Protocol

Built on RoboDojo [3], RoboDojo-Mirror evaluates policy robustness to reflections while preserving the original task objectives and success criteria. Fig. 2 summarizes the paired evaluation protocol and controls.

## 3.1. Policy and Task Selection

We evaluate five policies spanning Vision-Language-Action models, World Action Models, and agentic policies: WALL-OSS-1.0-Lite (WALL-OSS) [27], VPP2 [13], Awomo-0.5 [1], Rex-M1 Preview [9], and GPT-6-Astra (Astra) [23, 34]. This selection covers different approaches to generating robot actions from visual observations.

For open-weight policies, we use official checkpoints and inference configurations. Within each policy, we hold the checkpoint, observation interface, action interface, and inference settings fixed across scene conditions. For Astra, the available camera streams, robot-state interface, motion tools, and inference budget are likewise held fixed across conditions.

We select a shared eight-task set T that balances diverse manipulation requirements with strong overall RoboDojo leaderboard performance. All policies are evaluated on T under four conditions, using paired comparisons against their own mirror-free baselines. The tasks are listed in the supplementary material.

## 3.2. Mirror Configurations

We construct four scene conditions from each task layout: no mirror, a single vertical mirror, dual vertical mirrors, and a mirrored tabletop. These conditions vary the placement and geometry of reflections while retaining matched initial object and robot states.

**No Mirror.** We retain the original RoboDojo scene as the baseline.

**Single Mirror.** A vertical planar mirror is placed near a tabletop edge, with its plane parallel to that edge and its reflective side facing the manipulation area.

**Dual Mirrors.** Two vertical mirrors are placed along adjacent sides of the workspace, with mutually perpendicular planes and reflective faces oriented toward the manipulation area. This configuration introduces reflections from

3

<!-- page 4 of 23 -->

![Image block](doc:3b92937/tier:basic/page:4/block:1)

Figure 2. Overview of the evaluation protocol in RoboDojo-Mirror. Policies are evaluated on matched task layouts under four scene conditions, with additional non-reflective panel controls for selected policies.

both mirrors and may also show higher-order reflections, depending on visibility and rendering settings.

**Mirrored Tabletop.** We replace the tabletop’s surface material with a reflective finish while retaining its position and dimensions. Reflections therefore appear near the objects and the surface on which manipulation takes place.

For the single-mirror and dual-mirror conditions, we shift the panels by 5 cm away from the robot relative to their initial construction positions, providing additional clearance while retaining visible reflections. The panels are fixed in the scene. This placement does not guarantee collisionfree execution; contact with the panels is therefore recorded separately from task success.

For WALL-OSS and Awomo-0.5, we also replace the single and dual mirrors with geometry-matched non-reflective panels as physical-obstruction controls. No corresponding control is used for the mirrored tabletop.

Across the four main evaluation conditions, we retain the original task instructions, matched initial object and robot states, and task success criteria. During scene validation, we inspect the camera streams supplied to each policy to check reflection visibility, direct target visibility, and initial intersections between the inserted panels and existing scene geometry. We retain the scene and camera configurations with the evaluation records. The target-occlusion experiments in Section 4.3 use a separate diagnostic setup.

## 3.3. Evaluation Protocol and Metrics

**Paired Evaluation.** For each policy and selected task, we run separate closed-loop episodes with matched layouts and policy seeds across scene conditions. The main evaluation uses five layouts and three policy seeds per task for WALL-OSS, VPP2, Awomo-0.5, and Rex-M1 Preview. Astra uses five layouts with one rollout per layout.

**Termination and budgets.** We retain the original task success criteria and task-specific termination rules. An episode ends when the task terminates or its execution budget is exhausted. Panel contact is recorded but is not an additional termination condition. For Astra, the execution budget also includes a limit on model calls. Diagnostic experiments report their own layouts, seeds, and budgets when these differ from the main evaluation.

Let $y _ { m , t , c , l , s } \in \{ 0 , 1 \}$ denote task success for policy m, task t, condition c, layout l, and policy-seed index s. With evaluated layout and seed sets $\mathcal { L } _ { m , t }$ and $S _ { m }$ , task SR and overall SR are

$$
\begin{aligned} { \operatorname { S R } _ { m , t , c } } & { { } = \frac { 1 0 0 } { | \mathcal { L } _ { m , t } | | \mathcal { S } _ { m } | } \sum _ { l \in \mathcal { L } _ { m , t } } \sum _ { s \in \mathcal { S } _ { m } } y _ { m , t , c , l , s } , } \\ { \operatorname { S R } _ { m , c } } & { { } = \frac { 1 } { | \mathcal { T } | } \sum _ { t \in \mathcal { T } } \operatorname { S R } _ { m , t , c } . } \\ \end{aligned}\tag{1}
$$

Thus, SR is expressed as a percentage, with equal weight for each task in the fixed eight-task set T . Relative to the no-mirror baseline B,

$$
\Delta \mathrm { S R } _ { m , c } = \mathrm { S R } _ { m , c } - \mathrm { S R } _ { m , B } .\tag{2}
$$

4

<!-- page 5 of 23 -->

Negative changes indicate degradation. The corresponding drop is $- \Delta \mathrm { S R } _ { m , c }$ . Table 1 averages drops equally over the three mirror conditions M:

$$
D _ { m } = - \frac { 1 } { 3 } \sum _ { c \in \mathcal { M } } \Delta \mathrm { S R } _ { m , c } .\tag{3}
$$

Changes and drops are in percentage points; baseline comparisons use matched layouts and policy-seed indices within each task and policy. Native task scores, scaled to 0–100, are aggregated in the same way to capture partial completion.

We report 95% layout-cluster bootstrap intervals, resampling layouts within fixed tasks while retaining all seeds and condition pairing (details in supplementary material).

**Contact and behavior logging.** We record visual observations, robot states, and action trajectories throughout each rollout. For episodes with valid contact measurements, we additionally monitor physical interactions with the mirror panel. We define the contact episode rate as the proportion of episodes involving at least one recorded contact with the panel.

## 4. Performance under Mirror Conditions

Following Section 3, we report overall performance, mirror–panel comparisons, targeted behavioral diagnostics, and real-world validation. Trajectory, video, and contact analyses characterize three observed behaviors: collision, phantom targeting, and spatial mislocalization.

**Collision.** The robot contacts the mirror during execution, potentially disrupting manipulation. We distinguish such contact events from task failures, as contact does not necessarily cause failure.

**Phantom targeting.** The robot directs manipulation actions toward a reflected object rather than its physical counterpart, suggesting that the reflection is treated as an actionable target.

**Spatial mislocalization.** The robot acts at an incorrect location relative to the physical target, resulting in missed grasps or ineffective manipulation without clear evidence of phantom targeting.

## 4.1. Overall Performance

Table 1 reports task scores and success rates aggregated over the task set, with each policy compared against its own mirror-free baseline.

All five policies achieve mirror-free success rates of 60.8–72.5%, and every mirror configuration reduces their aggregate success rates. The average paired SR drops range from 10.8 to 56.7 percentage points across policies. With a mirrored tabletop, VPP2 drops from 72.5% to 27.5%, while Rex-M1 Preview drops from 66.7% to 4.2%. Task scores also decrease under all mirror configurations.

Overall, dual mirrors tend to cause greater performance degradation than single mirrors, with VPP2 as an exception. WALL-OSS and Awomo-0.5 reach their lowest success rates under dual mirrors, whereas VPP2, Rex-M1 Pre-view, and Astra perform worst with a mirrored tabletop.

Astra shows little aggregate change under a single mirror (65.0% to 62.5%), but its SR decreases to 52.5% under dual mirrors and 47.5% with a mirrored tabletop. Despite the highest recorded robot–mirror contact rates under single and dual mirrors (55.0% and 85.0%), Astra exhibits relatively small SR drops, suggesting that contact occurrence alone does not explain performance degradation.

Since execution budgets differ across policies, these aggregates should not be interpreted as a controlled cross-policy ranking. Furthermore, task outcomes alone cannot separate visual interference from physical obstruction, motivating the mirror–panel comparisons in the next subsection.

## 4.2. Mirror–Panel Comparisons

Mirrors introduce both visual reflections and physical obstacles, with frequent robot–mirror contact observed in Table 1. To examine whether direct robot–surface contact alone can explain performance degradation, we compare mirrors with geometry-matched non-reflective panels (Section 3.2).

**Non-contact Failures and Spatial Mislocalization.** Let $h \in \{ 0 , 1 \}$ indicate whether robot–panel contact occurs. Omitting other indices for brevity, we define two sets of paired episodes:

$$
\begin{aligned}\mathcal{F} & : y_{ NoMixrr } = y_{ Panel } = 1, \quad y_{ mirror } = 0 \\\mathcal{N} & : y_{ NoMixrr } = 1, \quad h_{ mirror } = h_{ Panel } = 0\end{aligned}\tag{4}
$$

Here, $\mathcal { F }$ contains mirror-specific failures, while $\mathcal { N }$ contains pairs in which the no-mirror baseline succeeds and neither the mirror nor the panel condition involves robot–panel contact.

Table 2 shows that mirror-only failures outnumber panelonly failures across all 120 matched pairs per setting, particularly under dual mirrors (25 / 2 for WALL-OSS and 42 / 3 for Awomo-0.5). This asymmetry persists within the non-contact subset $\mathcal { N } .$ Moreover, 50.0–87.5% of mirror-specific failures in $\mathcal { F }$ occur without recorded robot–panel contact in either condition. These observations indicate failure differences beyond direct collisions, consistent with possible spatial mislocalization of physical targets.

**Persistent Contact Behavior and Phantom Targeting.** Beyond non-contact failures, we investigate whether reflections alter robot behavior during physical contact. We define the set of paired episodes in which both conditions involve robot–panel contact:

$$
\mathcal { C } : y _ { \mathrm { N o M i r r o r } } = 1 , \quad h _ { \mathrm { M i r r o r } } = h _ { \mathrm { P a n e l } } = 1\tag{5}
$$

5

<!-- page 6 of 23 -->

(c) Closed grasp

Table 1. Task performance under mirror perturbations. Scene-condition entries report Score / SR (%). Parenthesized percentages in the single- and dual-mirror columns indicate the fraction of episodes with at least one recorded robot–mirror contact. Drops average baselineminus-mirror differences equally across the three mirror conditions, using matched layouts and policy-seed indices. Brackets indicate 95% paired layout-cluster bootstrap confidence intervals for SR drops.

<table><tr><td></td><td colspan="4">Scene condition: Score / SR (%)</td><td colspan="2">Average paired drop</td></tr><tr><td>Policy</td><td>None</td><td>Single</td><td>Dual</td><td>Tabletop</td><td>Score ↓</td><td>SR (pp) ↓</td></tr><tr><td>WALL-OSS</td><td>70.6 / 67.5</td><td>23.3 / 21.7 (34.2%)</td><td>17.2 / 15.0 (28.3%)</td><td>27.2 / 25.0</td><td>48.0</td><td>46.9 [38.3, 55.3]</td></tr><tr><td>VPP2</td><td>73.2 / 72.5</td><td>36.8 / 33.3 (49.2%)</td><td>40.9 / 35.0 (47.5%)</td><td>34.3 / 27.5</td><td>35.8</td><td>40.6 [34.2, 46.9]</td></tr><tr><td>Awomo-0.5</td><td>62.7 / 60.8</td><td>17.8 / 15.8 (27.5%)</td><td>8.0 / 6.7 (30.0%)</td><td>13.0 / 10.0</td><td>49.8</td><td>50.0 [42.2, 58.1]</td></tr><tr><td>Rex-M1 Preview</td><td>68.8 / 66.7</td><td>18.0 / 15.8 (12.5%)</td><td>13.2 / 10.0 (45.0%)</td><td>6.7 / 4.2</td><td>56.2</td><td>56.7 [48.3, 65.0]</td></tr><tr><td>Astra</td><td>66.3 / 65.0</td><td>63.3 / 62.5 (55.0%)</td><td>57.0 / 52.5 (85.0%)</td><td>51.3 / 47.5</td><td>9.1</td><td>10.8 [1.7, 20.0]</td></tr></table>

Table 2. Matched mirror–panel comparisons under single- and dual-mirror configurations. ALL reports mirror-only / panel-only failure counts across 120 matched pairs per setting. For F, values report the number and percentage of mirror-specific failures without robot–panel contact in either condition. For N , values report mirror-only versus panel-only failure counts.

| Subset | Config. | WALL-OSS | Awomo-0.5 |
| --- | --- | --- | --- |
| ALL | Single Dual | 9 / 425 / 2 | 16 / 742 / 3 |
| F | Single Dual | 7 / 8 (87.5%)11 / 22 (50.0%) | 9 / 13 (69.2%)20 / 34 (58.8%) |
| N | Single Dual | 7 / 211 / 1 | 9 / 520 / 2 |

Within C under dual mirrors, panel success rates exceed mirror success rates by 29.4 and 41.2 percentage points for WALL-OSS and Awomo-0.5, indicating different outcomes despite contact in both conditions.

To characterize contact persistence, we define the Contact Time Fraction as

$$
R _ { \mathrm { c o n t a c t } } = { \frac { T _ { \mathrm { c o n t a c t } } } { T _ { \mathrm { e x e c u t i o n } } } }\tag{6}
$$

Within $\mathcal { F } \cap \mathcal { C }$ under dual mirrors, mean contact time fractions are 1.85 and 6.83 times higher with mirrors than panels for WALL-OSS (n = 6) and Awomo-0.5 (n = 7), respectively. This behavior is consistent with possible phantom targeting, where a policy may repeatedly attempt to reach the apparent location of a reflected object, only to be obstructed by the physical mirror. In contrast, the singlemirror configuration does not exhibit similarly pronounced and consistent differences in contact behavior. Complete statistics are provided in the supplementary material.

Overall, the mirror–panel comparisons reveal failures beyond direct collisions, with behavioral patterns consistent

with spatial mislocalization and phantom targeting. Section 4.3 further investigates these failure modes through controlled scenarios and execution videos.

## 4.3. Targeted Behavioral Diagnostics

To complement aggregate task outcomes, we use three diagnostics to characterize grasping behavior, pushing progress, and physical-target interaction under different relationships between objects and their reflections.

## 4.3.1. Grasping on a Mirrored Tabletop

A mirrored tabletop places reflected object and robot features near directly visible targets. We examine whether policies grasp the physical object or close and lift without securing it.

Fig. 3 illustrates behavior consistent with geometric empty close-and-lift (ECL-G), quantified below: the gripper closes away from the physical tube and lifts emptyhanded. The closing-location mismatch is consistent with spatial mislocalization in this example.

(d) Empty retraction

![Image block](doc:3b92937/tier:basic/page:6/block:18)

Figure 3. Empty-grasp behavior consistent with ECL-G on a mirrored tabletop. Scene and right wrist-camera views show closing and lifting without securing the physical tube. Annotations distinguish the tube from nearby reflections.

Table 3 compares VPP2, Awomo-0.5, WALL-OSS, and

6

<!-- page 7 of 23 -->

Table 3. Task success and grasp-related behaviors pooled across three tasks. Entries are No mirror/Mirrored tabletop percentages. Each condition contains 45 episodes per policy, except Astra (15). Behavioral events may overlap.

| Policy | Task SR | ECL-G | NL | NF |
| --- | --- | --- | --- | --- |
| VPP2 | 97.8/4.4 | 0.0/95.6 | 26.7/42.2 | 6.7/100.0 |
| Awomo-0.5 | 80.0/26.7 | 8.9/17.8 | 35.6/62.2 | 17.8/44.4 |
| WALL-OSS | 60.0/28.9 | 24.4/40.0 | 42.2/53.3 | 26.7/51.1 |
| Astra | 33.3/33.3 | 13.3/26.7 | 53.3/46.7 | 60.0/73.3 |

Astra on tube insertion, block stacking, and bottle disposal. Conditions are paired by layout within each policy, with 45 episodes per condition (15 per task), or 15 for Astra (five per task). Beyond task success, we examine whether clos ing and lifting the gripper actually moves the object. We report three episode-level rates: geometric empty close-and-lift (ECL-G), where the gripper closes and lifts with no target in its sensing region; no lift (NL), where a closing interval lacks the required gripper lift; and no confirmed object following (NF), where a lift occurs but the object is not confirmed to move with the gripper. These events may overlap within an episode.

Mirrored tabletops increase ECL-G and NF for all four policies. VPP2’s SR falls from 97.8% to 4.4%, while ECL-G rises from 0.0% to 95.6%: almost every mirrored episode contains closing and lifting without enclosing the physical target. For Astra, SR remains unchanged and NL decreases, yet ECL-G and NF increase. Thus, fewer no-lift events do not necessarily mean better grasping, and unchanged task success can hide more frequent empty or unconfirmed lifts.

## 4.3.2. Pushing an Object Connected to Its Reflection

In the preceding grasping example, the physical target and nearby reflections remain separately visible. We next examine pushing when a physical object adjoins its reflection. In a mirror-based Push-T variant [5, 8], the object and its reflection form Π-like, I-like, or cross-like contours (Fig. 4).

![Image block](doc:3b92937/tier:basic/page:7/block:7)

Figure 4. Composite contours formed by a physical T-shaped object adjoining its mirror reflection: (a) sideways Π-like, (b) I-like, and (c) cross-like.

We evaluate VPP2, WALL-OSS, and Astra on five matched placements per contour. VPP2 and WALL-OSS use three seeds per placement $( n   =   1 5 )$ , while Astra uses one rollout per placement (n = 5). Episodes end upon sus-

Table 4. Pushing progress and robot–mirror contacts. Displacement and steps: mean ± sample SD; steps include only episodes reaching 10 mm $( \frac { 6 6 } { } - \frac { 9 } { } )$ none). Contacts: mean events per episode.

<table><tr><td>Contour</td><td>Reached 10 mm (%)</td><td>Max. disp. (mm)</td><td>Steps to 10 mm</td><td>Mirror contacts</td></tr><tr><td colspan="5">VPP2 (WAM), n = 15</td></tr><tr><td>Cross-like</td><td>53.3</td><td> $2 3 . 6 4 \pm 2 3 . 3 8$ </td><td> $3 0 8 . 1 \pm 2 1 6 . 7$ </td><td>13.07</td></tr><tr><td>II-like</td><td>0</td><td>&lt; 0.01</td><td></td><td>11.80</td></tr><tr><td>I-like</td><td>93.3</td><td>57.79 ± 48.53</td><td> $3 0 3 . 0 \pm 1 6 8 . 7$ </td><td>6.27</td></tr><tr><td colspan="5"> $W _ { } { A L L - O S S } \left( V _ { } { L A } \right) ,   n = 1 5$ </td></tr><tr><td>Cross-like</td><td>86.7</td><td> $4 7 . 1 1 \pm 3 1 . 2 5$ </td><td> $2 5 8 . 3 \pm 7 0 . 0$ </td><td>13.87</td></tr><tr><td>Π-like</td><td>80.0</td><td> $3 2 . 8 4 \pm 4 4 . 0 7$ </td><td> $4 2 0 . 9 \pm 1 9 2 . 5$ </td><td>17.20</td></tr><tr><td>I-like</td><td>100</td><td> $1 0 5 . 9 7 \pm 4 1 . 9 0$ </td><td> $1 0 5 . 6 \pm 2 2 . 7$ </td><td>6.47</td></tr><tr><td colspan="5">Astra (agentic),  $n = 5$ </td></tr><tr><td>Cross-like</td><td>100</td><td> $1 3 5 . 0 4 \pm 4 2 . 0 4$ </td><td> $2 2 9 . 6 \pm 1 1 1 . 9$ </td><td>5.60</td></tr><tr><td>II-like</td><td>100</td><td> $1 7 4 . 6 4 \pm 5 . 3 2$ </td><td> $2 0 8 . 2 \pm 1 5 6 . 5$ </td><td>8.40</td></tr><tr><td>I-like</td><td>100</td><td> $1 6 0 . 6 9 \pm 1 5 . 0 6$ </td><td> $2 3 2 . 4 \pm 2 2 4 . 8$ </td><td>4.20</td></tr></table>

tained valid separation or after 1,000 control steps. We examine whether policies can adjust their actions to move the physical T-shaped object away from its reflection and break the connected contour. Table 4 reports the rate of reaching 10 mm displacement, maximum displacement, steps to this threshold, and robot–mirror contact counts. Higher reaching rates and larger displacements indicate more frequent and greater object movement. Fewer steps indicate earlier threshold crossing among episodes that reach it. More mirror contacts combined with little object movement suggest difficulty adjusting actions to achieve effective pushing.

Astra achieves sustained valid separation in all 15 episodes, with mean maximum displacements of 135.04–174.64 mm and 4.20–8.40 mirror contacts per episode, compared with 6.27–17.20 for the other two policies. Its repeated trajectory changes after mirror contact suggest effective adjustment to the mirror constraint. VPP2 and WALL-OSS make the greatest progress under I-like contours, reaching 10 mm in 93.3% and 100% of episodes, respectively. Under Π-like contours, VPP2 moves less than 0.01 mm despite averaging 11.80 mirror contacts. These results highlight policy-dependent adjustment when separating a physical object from its adjoining reflection.

## 4.3.3. Acting with Reflections as the Main Visual Cue

We test whether policies can locate and manipulate physical targets when the main camera sees their reflections but not the targets directly, and whether explicit mirrorrelated guidance helps. In cover blocks, an elevated panel blocks the main camera’s direct view of the blocks and cups while preserving their mirror reflections (Fig. 5). Wrist cameras retain direct visibility of some targets. We measure physical-target contact and task success to assess whether policies reach the real objects and complete the task under this restricted view.

7

<!-- page 8 of 23 -->

![Image block](doc:3b92937/tier:basic/page:8/block:1)

Figure 5. Target occlusion in cover blocks. The panel hides physical targets from the main camera while preserving their reflections; some targets remain directly visible to wrist cameras.

Table 5. Target contact and task success under main-camera occlusion. All values are percentages.

| Policy | Prompt | Cup contact | Block contact | SR |
| --- | --- | --- | --- | --- |
| WALL-OSS | Original Brief Detailed | 20.020.00.0 | 20.040.013.3 | 0.00.00.0 |
| Awomo-0.5 | Original Brief Detailed | 20.020.026.7 | 0.00.00.0 | 0.00.00.0 |
| Astra | Original Brief Detailed | 100.0100.0100.0 | 0.00.00.0 | 20.00.020.0 |

We compare WALL-OSS, Awomo-0.5, and Astra under Original (unchanged instruction), Brief (mirror hint), and Detailed (scene description) prompts. Each prompt uses the same five layouts, with three seeds per layout for WALL-OSS and Awomo-0.5 (n = 15), and one rollout per layout for Astra (n = 5). Table 5 reports physical-target contact rates and native task SR. Contact rates measure how often the robot touches real cups or blocks; higher rates indicate more frequent physical interaction. Cup contact is directly relevant because the task requires moving cups to cover blocks. SR measures whether these interactions result in task completion. Comparing both metrics across prompts tests whether mirror-related guidance helps policies reach and successfully manipulate the physical targets.

WALL-OSS and Awomo-0.5 contact physical cups in only 0.0–26.7% of episodes and never complete the task, indicating difficulty reaching and manipulating the taskrelevant objects under main-camera occlusion. For WALL-OSS, Brief raises block contact from 20.0% to 40.0% without improving cup contact or SR. Astra reaches cups in every episode, but completes the task in only 1/5 episodes under Original and Detailed, and 0/5 under Brief. Thus, reaching physical targets remains distinct from successfully manipulating them, and mirror-related guidance provides no consistent improvement in these small samples.

![Image block](doc:3b92937/tier:basic/page:8/block:7)

Figure 6. Real-world visual conditions and task initial states. (A) No-mirror, mirrored-tabletop, and upright-mirror configurations; annotations identify physical objects, reflections, and the visible mirror edge. (B) Initial states for produce placement, block stacking, bracket flipping, and cylinder insertion.

## 4.4. Real-World Validation

To examine whether the performance degradation observed in simulation extends to physical manipulation, we evaluate robot policies under real-world mirror conditions.

We evaluate $\pi _ { 0 . 5 }$ [24] and FastWAM [32] on a Franka robot across four tasks: produce placement, block stacking, bracket flipping, and cylinder insertion. Each task uses no-mirror, upright-mirror, and mirrored-tabletop conditions (Fig. 6). The upright condition uses a single vertical mirror, matching the simulated single-mirror configuration in type. Five matched initial layouts with two repetitions each yield 10 trials per task, policy, and condition. Checkpoints, instructions, camera configurations, and execution budgets remain fixed across conditions. Further experimental details are provided in the supplementary material.

Table 6 shows lower overall SR under both mirror conditions. For $\pi _ { 0 . 5 }$ , SR decreases from 77.5% without mirrors to 52.5% with an upright mirror and 27.5% with a mirrored tabletop; FastWAM decreases from 60.0% to 30.0% and 10.0%, respectively. Both policies achieve 80.0% on block stacking without mirrors but 0.0% with a mirrored tabletop. These results show an overall degradation trend consistent with simulation.

## 5. Conclusion

We introduce RoboDojo-Mirror to evaluate robotic manipulation under controlled mirror configurations. Paired evaluations across five policies and real-world experiments show lower success rates under mirrors. Matched panel controls show that direct collisions alone cannot explain the performance degradation. Behavioral diagnostics reveal patterns consistent with phantom targeting and spatial mislocalization. These findings expose difficulties in connecting visual

8

<!-- page 9 of 23 -->

Table 6. Real-world success rates (%) under different mirror conditions. Each setting includes 10 trials (five layouts and two repetitions per layout).

<table><tr><td></td><td colspan="3">π0.5</td><td colspan="3">FastWAM</td></tr><tr><td>Task</td><td>None</td><td>Upright</td><td>Tabletop</td><td>None</td><td>Upright</td><td>Tabletop</td></tr><tr><td>Produce placement</td><td>90.0</td><td>90.0</td><td>60.0</td><td>80.0</td><td>60.0</td><td>40.0</td></tr><tr><td>Block stack</td><td>80.0</td><td>30.0</td><td>0.0</td><td>80.0</td><td>0.0</td><td>0.0</td></tr><tr><td>Bracket flip</td><td>90.0</td><td>70.0</td><td>50.0</td><td>60.0</td><td>40.0</td><td>0.0</td></tr><tr><td>Cylinder insert</td><td>50.0</td><td>20.0</td><td>0.0</td><td>20.0</td><td>20.0</td><td>0.0</td></tr><tr><td>Overall</td><td>77.5</td><td>52.5</td><td>27.5</td><td>60.0</td><td>30.0</td><td>10.0</td></tr></table>

observations to effective physical actions and establish reflection robustness as a concrete target for evaluating and improving robot policies.

## Acknowledgments

This research was supported in part with Cloud TPUs from Google’s TPU Research Cloud (TRC).

## References

[1] Awomo-WAM Team. Awomo-0.5 technical report. Technical report, Awomo, 2026. [https://github.com/Awomo - WestlakeDI / Awomo - 0 . 5 / blob / main / Awomo\_0\_5.pdf](https://github.com/Awomo-WestlakeDI/Awomo-0.5/blob/main/Awomo_0_5.pdf). 3

[2] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Robert Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi, Laura Smith, James Tanner, Quan Vuong, Anna Walling, Haohuan Wang, and Ury Zhilinsky. π0: A visionlanguage-action flow model for general robot control. In Proceedings of Robotics: Science and Systems, Los Angeles, CA, USA, 2025. 2

[3] Tianxing Chen, Yue Chen, Zixuan Li, Junyuan Tang, Kailun Su, Haoran Lu, Weijie Wan, Baijun Chen, Songling Liu, Haowen Yan, Honghao Su, Zhiyang Dou, Kaixuan Wang, Dandan Zhang, Yunze Liu, Yan Qin, Qiwei Liang, Qiwei Wu, Zijian Lin, Wenwei Lin, Yuran Wang, Minghua He, Tianshu Wu, Ruihai Wu, Jingquan Zhou, Kai-Chong Lei, Haibao Yu, Yuanfeng Ji, Weiyang Jin, Guanyu Lin, Xiaofan Li, Qi Xiong, Renjing Xu, Zhongyu Li, Wenhao Chai, Enze Xie, Ziwei Wang, Yao Mu, Hao Dong, Wojciech Matusik, Mingyu Ding, Wenbo Ding, Ping Luo, and Masayoshi Tomizuka. RoboDojo: A unified sim-and-real benchmark for comprehensive evaluation of generalist robot manipulation policies. arXiv preprint arXiv:2607.04434, 2026. 2, 3

[4] Tianxing Chen, Zanxin Chen, Baijun Chen, Zijian Cai, Yibin Liu, Zixuan Li, Qiwei Liang, Xianliang Lin, Yiheng Ge, Zhenyu Gu, Weiliang Deng, Yubin Guo, Tian Nian, Xuanbing Xie, Qiangyu Chen, Kailun Su, Tianling Xu, Guodong Liu, Mengkang Hu, Huan-Ang Gao, Kaixuan Wang, Zhixuan Liang, Yusen Qin, Xiaokang Yang, Ping Luo, and Yao

Mu. RoboTwin 2.0: A scalable data generator and benchmark with strong domain randomization for robust bimanual robotic manipulation. In Proceedings of the International Conference on Machine Learning, pages 13673–13699, 2026. 2

[5] Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, and Shuran Song. Diffusion policy: Visuomotor policy learning via action diffusion. In Proceedings of Robotics: Science and Systems, 2023. 7

[6] Cheng Chi, Zhenjia Xu, Chuer Pan, Eric Cousineau, Benjamin Burchfiel, Siyuan Feng, Russ Tedrake, and Shuran Song. Universal manipulation interface: In-the-wild robot teaching without in-the-wild robots, 2024. 3

[7] Senyu Fei, Siyin Wang, Junhao Shi, Zihao Dai, Jikun Cai, Pengfang Qian, Li Ji, Xinzhe He, Shiduo Zhang, Zhaoye Fei, Jinlan Fu, Jingjing Gong, and Xipeng Qiu. LIBERO-Plus: A progressive robustness benchmark for visual-languageaction models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 38574–38583, 2026. 2, 3

[8] Pete Florence, Corey Lynch, Andy Zeng, Oscar Ramirez, Ayzaan Wahid, Laura Downs, Adrian Wong, Johnny Lee, Igor Mordatch, and Jonathan Tompson. Implicit behavioral cloning, 2021. arXiv:2109.00137. 7

[9] Futian Lab and VisIncept. Rex-M1 Preview: XPolicy-Lab/RoboDojo policy release. XPolicyLab release documentation. [https : / / github . com / XPolicyLab /](https://github.com/XPolicyLab/XPolicyLab/blob/main/policy/Rex_M1_preview/README.md) XPolicyLab / blob / main / policy / Rex \_ M1 [preview/README.md](https://github.com/XPolicyLab/XPolicyLab/blob/main/policy/Rex_M1_preview/README.md), 2026. Accessed November 13, 2026. 3

[10] Gordon G. Gallup, Jr. Chimpanzees: Self-recognition. Science, 167(3914):86–87, 1970. 2

[11] Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, Dinesh Manocha, and Tianyi Zhou. HallusionBench: An advanced diagnostic suite for entangled language hallucination and visual illusion in large visionlanguage models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14375–14385, 2024. 3

[12] Shengyu Guo, Tongrui Ye, Jianbo Zhang, Zicheng Zhang, Chunyi Li, and Guangtao Zhai. MirrorBench: Evaluating self-centric intelligence in MLLMs by introducing a mirror. arXiv preprint arXiv:2604.14785, 2026. 2, 3

[13] Yanjiang Guo, Haodong Yan, Zhide Zhong, Zhongru Zhang, Qingyuan Yang, Qingzhou Lu, Xiaoyu Chen, Yen-Jen Wang, Shuying Deng, Chenghan Yang, Puzhen Yuan, Chenxin Liu, Tun Ban, Xiang Zhu, Yichen Liu, Kun Feng, Haoang Li, and Jianyu Chen. Video prediction policy 2: Predict better, act better, 2026. arXiv:2610.10270. 3

[14] Justin W. Hart and Brian Scassellati. Mirror perspectivetaking with a humanoid robot. In Proceedings of the AAAI Conference on Artificial Intelligence, pages 1990–1996, 2012. 3

[15] Mengzhao Jia, Yang Lin, Xixin Zhang, Zhihan Zhang, Xiaobai Liu, and Meng Jiang. Agent as policy for robotic manipulation, 2026. 2

9

<!-- page 10 of 23 -->

[16] Pablo Lanillos, Jordi Pages, and Gordon Cheng. Robot self/other distinction: Active inference meets neural networks learning in a mirror. In Proceedings of the European Conference on Artificial Intelligence, pages 2410–2416, 2020. 3

[17] Huiqiong Li, Zhiting Mei, Anirudha Majumdar, Jingjing Chen, Yu-Gang Jiang, and Bin Zhu. LIBERO-VPro: Benchmarking closed-loop visual robustness of robotic foundation models. arXiv preprint arXiv:2609.24350, 2026. 3

[18] Zhiyuan Li, Charles Eret, Xuan Zhao, Yangzheng Wu, and Amir Rasouli. Data and evaluation protocols for robust robotic manipulation. In Data-Centric Robotics Workshop at Robotics: Science and Systems, 2026. 3

[19] Jiaying Lin, Xin Tan, and Rynson W. H. Lau. Learning to detect mirrors from videos via dual correspondences. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 9109–9118, 2023. 3

[20] Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone. LIBERO: Benchmarking knowledge transfer for lifelong robot learning. In Advances in Neural Information Processing Systems, pages 44776–44791, 2023. 2

[21] Jingping Liu, Xingchen Peng, Yan Zhou, Ziyan Liu, Jie Zhai, Ronghao Chen, Huacan Wang, and Xiaofeng Jia. MirrorQA: Benchmarking multimodal LLMs on mirror-orientation reasoning. In Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 40464–40476, 2026. 3

[22] Eric Marchand and Francois Chaumette. Visual servoing through mirror reflection. In IEEE International Conference on Robotics and Automation, 2017. 3

[23] OpenAI. GPT-6 Astra: A new generation of intelligence. Official model announcement. [https://openai.com/index/gpt-6-astra/](https://openai.com/index/gpt-6-astra/), 2026. Accessed November 13, 2026. 3

[24] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Manuel Y. Galliker, Dibya Ghosh, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Devin LeBlanc, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Allen Z. Ren, Lucy Xiaoyang Shi, Laura Smith, Jost Tobias Springenberg, Kyle Stachowicz, James Tanner, Quan Vuong, Homer Walke, Anna Walling, Haohuan Wang, Lili Yu, and Ury Zhilinsky. π0.5: A vision-language-action model with open-world generalization, 2025. arXiv:2504.16054. 8

[25] Haz Sameen Shahgir, Khondker Salman Sayeed, Abhik Bhattacharjee, Wasi Uddin Ahmad, Yue Dong, and Rifat Shahriyar. IllusionVQA: A challenging optical illusion dataset for vision language models. In Proceedings of the Conference on Language Modeling, 2024. 3

[26] Jiaqi Tan, Weijie Lin, Angel X. Chang, and Manolis Savva. Mirror3d: Depth refinement for mirror surfaces. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 15990–15999, 2021. 3

[27] X Square Robot. WALL-OSS 1.0 Lite — RoboDojo. Hugging Face model card. [https://huggingface.co/x-](https://huggingface.co/x-square-robot/wall-oss-1.0-lite-robodojo)

[square-robot/wall-oss-1.0-lite-robodojo](https://huggingface.co/x-square-robot/wall-oss-1.0-lite-robodojo), 2026. Accessed November 13, 2026. 3

[28] Xin Yang, Haiyang Mei, Ke Xu, Xiaopeng Wei, Baocai Yin, and Rynson W. H. Lau. Where is my mirror? In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 8809–8818, 2019. 3

[29] Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, Suneel Indupuru, You Liang Tan, Chuning Zhu, Jiannan Xiang, Ayaan Malik, Kyungmin Lee, William Liang, Nadun Ranawaka, Jiasheng Gu, Yinzhen Xu, Guanzhi Wang, Fengyuan Hu, Avnish Narayan, Johan Bjorck, Jing Wang, Gwanghyun Kim, Dantong Niu, Ruijie Zheng, Yuqi Xie, Jimmy Wu, Qi Wang, Ryan Julian, Danfei Xu, Yilun Du, Yevgen Chebotar, Scott Reed, Jan Kautz, Yuke Zhu, Linxi Jim Fan, and Joel Jang. World action models are zero-shot policies, 2026. 2

[30] Hao Yin, Tianchen Guo, Heming Du, Yan Ke, Yanbin Liu, and Xin Yu. When depth lies: Benchmarking vision-language models on mirror-induced RGB-D ambiguity. arXiv preprint arXiv:2610.41651, 2026. 3

[31] Kentaro Yoshioka, Hidenori Okuni, Tuan Thanh Ta, and Akihide Sai. Through the looking glass: Diminishing occlusions in robot vision systems with mirror reflections, 2021. 3

[32] Tianyuan Yuan, Zibin Dong, Yicheng Liu, and Hang Zhao. Fast-WAM: Do world action models need test-time future imagination?, 2026. arXiv:2603.16666. 8

[33] Junpeng Yue, Boyuan Li, Yuxuan Wang, Zepeng Wang, Yuhui Fu, Feiyang Xie, Yu Zhang, Jing Zhang, Xianqi Zhang, Weibo Li, Xiaofei Zheng, Yuming Fang, Jiangxing Wang, and Zongqing Lu. Being-M0.7: A latent world-action model for humanoid robots. arXiv preprint arXiv:2610.11283, 2026. 3

[34] Wenbo Zhang, Kaixuan Wang, Yutao Ouyang, Xiaoyu Huang, Liyang Li, Kailun Su, Weiyang Jin, Wenhao Chai, Haotian Liang, Zhiyang Dou, Yue Chen, and Tianxing Chen. An unexpected robot policy: Early evaluations of gpt-6 astra on robodojo and beyond, 2026. 3

[35] Xueyang Zhou, Yangming Xu, Qianjiang Li, Guiyao Tie, Junhao Wu, Ziheng Huang, Guowen Zhang, Zhijie Yuan, Di Wu, Duanfeng Chu, Pan Zhou, Lichao Sun, and Yongchao Chen. LIBERO-Pro2.0: A benchmark for evaluating the robustness of embodied foundation models. arXiv preprint arXiv:2610.24587, 2026. 3

[36] Filippo Ziliotto, Ciro Beneduce, Bruno Lepri, Luciano Serafini, Massimiliano Luca, and Tommaso Campari. Mirror, mirror on the wall: Can VLM agents tell who they are at all? arXiv preprint arXiv:2605.08816, 2026. 3

10

<!-- page 11 of 23 -->

![Image block](doc:3b92937/tier:basic/page:11/block:1)

Physical object One reflection Multiple reflections

# Embodied AI Fails the Mirror Test: How a Simple Mirror Breaks Robot Policies

Supplementary Material

## Overview

This supplementary material documents scene geometry, policy configurations, and evaluation metrics (Appendix A); task-level results (Appendix B); mirror–panel controls and contact measurements (Appendix C); tabletop grasping, Push-T, and target-occlusion diagnostics (Appendices D, E, and F); and real-world deployment details (Appendix G).

## A. Scene Geometry and Evaluation Details

## A.1. Mirror Geometry and Virtual Images

Two mirrors can produce both first-order images, formed by a single reflection, and higher-order images, formed by successive reflections between the mirrors. Figure 7 illustrates the virtual-image arrangements for three idealized mirror configurations. The illustrated 90◦, 60◦, and 45◦configurations produce three, five, and seven virtual images, respectively.

Our main dual-mirror evaluation uses perpendicular mirrors (90◦). The other angles illustrate reflection geometry rather than additional evaluated conditions. In the experimental scenes, finite mirror dimensions, camera viewpoints, occlusion, and rendering settings determine which virtual images are actually visible in the policy observations.

## A.2. Policy Configurations

We evaluate four pretrained robot policies: WALL-OSS-1.0-Lite, VPP2, Awomo-0.5, and Rex-M1 Preview, together with the tool-using GPT-6-Astra agent. For the four pre-trained policies, we use their officially released checkpoints and corresponding inference configurations, without addi-

Figure 7. Idealized virtual-image arrangements for two mirrors with included angles of $\mathrm { ( a ) ~ 9 0 ^ { \circ } ,   ( b ) ~ 6 0 ^ { \circ } }$ , and (c) 45◦. Solid red markers denote the physical object; filled pale markers denote first-order images; outlined markers denote higher-order images. The diagrams illustrate reflection geometry, not camera-visible image counts.

tional training or mirror-specific adaptation.

Within each policy, we keep the checkpoint, observation preprocessing, camera inputs, action representation, and inference settings fixed across scene conditions. Task instructions and native success criteria are likewise preserved. The scene condition is not supplied as an additional policy input in the main evaluation. The mirror-related instruction variants are restricted to the target-occlusion diagnostic.

Policy-specific inference and control settings are retained rather than forced into a common action interface. Consequently, comparisons primarily measure changes relative to each policy’s own mirror-free baseline. GPT-6- Astra additionally uses an explicit robot-tool interface and a decision-call budget, as detailed below.

Table 7 summarizes the policy configurations. Prediction horizon denotes the number of action steps generated per inference, while replanning interval denotes the number executed before requesting a new prediction.

WALL-OSS uses selective BF16 parameter casting while retaining FP32 components. Awomo-0.5 uses the original RoboDojo checkpoint. VPP2 uses the RoboDojo EE16 deployment adapter; the checkpoint name does not indicate the executed action representation. GPT-6-Astra selects individual motion-tool actions with variable execution duration, rather than predicting fixed-length action chunks. Its reasoning effort is set to medium, which is distinct from numerical precision.

## A.2.1. GPT-6-Astra Agent Configuration

We configure GPT-6-Astra as a closed-loop, tool-using agent with the RoboDojo Inspect-EEF interface. We access the model through the Codex CLI’s app-server interface using ChatGPT subscription authentication, rather than direct, API-key-authenticated access to the OpenAI API. The model is requested as gpt-6-astra with reasoning effort set to medium. At each observation boundary, it receives RGB images from the head camera and both wrist cameras, robot proprioceptive state, and execution feedback. Depth observations and simulator ground-truth object coordinates are not provided.

The agent uses two tools. move eef specifies worldframe end-effector position, orientation, and gripper open-ing for one or both arms. The native executor validates the targets, plans joint trajectories with cuRobo, and executes them through the simulator’s robot controller. The agent subsequently receives execution feedback and updated observations. The give up tool allows the agent to terminate an unsuccessful attempt.

We retain the upstream Inspect-EEF prompt and task-

1

<!-- page 12 of 23 -->

Table 7. Policy configurations used in evaluation. H+W denotes the head and both wrist cameras. EE denotes end-effector pose and gripper targets; Joint denotes joint-position and gripper targets. Horizons and replanning intervals are measured in control steps. Precision describes policy inference, not simulator arithmetic.

| Policy | Checkpoint / model | RGB cameras | Action | Prediction horizon | Replanning interval | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| WALL-OSS-1.0-Lite | wall-oss-1.0-lite- |  |  |  |  |  |
| VPP2 | robodojo joint2b_s100000 | H+W H+W | EE EE | 32 32 | 16 24 | BF16/FP32 BF16 |
|  | RoboDojo release |  |  |  |  |  |
| Awomo-0.5 | model.pt Rex_M1-preview | H+W | Joint | 16 | 8 | BF16 |
| Rex-M1 Preview | last.ckpt | H+W | EE | 30 | 15 | BF16 |
| GPT-6-Astra | gpt-6-astra | H+W | EE tools | Variable | Tool-dependent | Not disclosed |

specific recipes. These recipes provide static task descriptions and scoring criteria; they do not expose live object states, current scores, or success flags. No additional demonstrations, previous-attempt trajectories, or human guidance are supplied during an episode.

Each episode starts a fresh Codex session. Subsequent decisions continue the same session with new observations and execution feedback. Within-episode history is managed by the native session, with no cross-episode history transfer. Although the local policy buffer retains two observation groups, this does not impose a two-observation limit on the model-visible session history.

Each episode permits at most 100 agent decision calls and remains subject to the native task’s control-step budget and termination rules. The decision-call limit is distinct from the number of low-level control steps. We keep the agent configuration, tool interface, and budgets fixed across scene conditions. Task outcomes are determined by the native environment evaluator.

## A.3. Experiment Coverage and Measurement Sources

Table 8 summarizes the sample structure and measurement sources of the reported experiments. A cell fixes the policy, task (or Push-T contour), and experimental condition; layouts and repetitions are counted within that cell. Scene conditions, instruction variants, and collision/patch settings define separate cells. Layouts are paired within a policy and task; the same layout count does not imply identical initial states across policies.

## A.4. Paired Evaluation and Metrics

Each main-evaluation task–condition cell contains five layouts and three policy seeds for WALL-OSS, VPP2, Awomo-0.5, and Rex-M1 Preview (15 episodes), or five layouts with one execution per layout for GPT-6-Astra (five episodes). Matching is within policy and task, rather than across policies.

The native evaluator assigns each episode a binary suc-

cess indicator and a task score in [0, 1] that captures partial completion. For each policy, task, and scene condition, we report the success rate as a percentage and scale the mean task score to 0–100. For each policy and scene condition, we macro-average both metrics across the eight tasks, giving each task equal weight. Mirror-free baseline performance can vary across policies on the same task. The task-level tables report these policy-specific baselines for all eight tasks.

For a given metric v (score or success rate), let $\bar { v } _ { m , t , c }$ denote its mean for policy m on task t under scene condition c. The main table reports the average paired drop from the no-mirror baseline B across the eight tasks in T and the three mirror conditions in M:

$$
D _ { m } ( v ) = \frac { 1 } { 3 | \mathcal { T } | } \sum _ { c \in \mathcal { M } } \sum _ { t \in \mathcal { T } } \left( \bar { v } _ { m , t , B } - \bar { v } _ { m , t , c } \right) .\tag{7}
$$

Positive values indicate lower performance under mirror conditions. Success-rate drops are reported in percentage points.

We report 95% percentile confidence intervals for the average success-rate drop using 20,000 paired bootstrap replicates. In each replicate, we sample five layouts with replacement within each task. We retain all runs associated with each sampled layout and use the same layout draws across scene conditions to preserve pairing. The intervals thus capture variation across layouts for the evaluated set of tasks.

An execution reaching its task budget remains an evaluated episode; contact is not an extra termination condition. We count only original policy executions as trials. For the Astra batches, preserved technical interruptions are not independently scored as task failures; accepted completed recoveries occupy their original evaluation slots and are not counted as extra repetitions.

2

<!-- page 13 of 23 -->

Table 8. Sample structure and measurement sources. n counts original policy executions per cell.

|  |  | Layouts | Runs per |  |  |
| --- | --- | --- | --- | --- | --- |
| Experiment and scope | Policies | per cell | layout | n | Measurement source |
| Main evaluation: eight tasks, four | WALL-OSS, VPP2, Awomo-0.5, | 5 | 3 | 15 | Native task evaluator; policy-specific contact |
| scenes | Rex-M1 Preview Astra | 5 | 1 | 5 | records Native task evaluator and recorded executions |
| Mirror-panel controls: eight | WALL-OSS, Awomo-0.5 | 5 | 3 | 15 | Native task evaluator; physics-substep |
| tasks, two panel settings |  |  |  |  | robot-surface contacts |
| Tabletop diagnostic: three tasks, | VPP2, Awomo-0.5, WALL-OSS | 5 | 3 | 15 | Native outcomes; recorded trajectories and |
| two conditions | Astra | 5 | 1 | 5 | supplementary simulator measurements Native outcomes; original trajectories for 20 episodes and simulator measurements for 10 |
| Push-T patch/collision controls: | VPP2 | 1 | 5 | 5 | Object trajectories, projected silhouettes, |
| three contours, four settings |  |  |  |  | and robot-mirror contact records |
| Push-T placement diagnostic: | VPP2, WALL-OSS | 5 | 3 | 15 | Object trajectories, projected silhouettes, |
| three contours | Astra | 5 | 1 | 5 | and robot-mirror contact records Object trajectories, projected silhouettes, and robot-mirror contact records |
| Target occlusion: one task, three | WALL-OSS, Awomo-0.5 | 5 | 3 | 15 | Native outcomes; simulator-measured target |
| instructions | Astra | 5 | 1 | 5 | contacts from recorded actions Native outcomes; simulator-measured target contacts from recorded actions |
| Real-world evaluation: four tasks, | π<sub>0.5</sub>, FastWAM | 5 | 2 | 10 | Recorded task outcomes; policy-related |
| three scenes |  |  |  |  | execution failures included |

## B. Task Coverage and Detailed Results

## B.1. Common Task Set

We selected the eight RoboDojo tasks in Table 9 to cover diverse manipulation requirements while favoring tasks with strong overall performance on the RoboDojo leaderboard. The tasks span object pickup and rearrangement, stacking, insertion, cloth folding, and button pressing in response to a numerical instruction. In our mirror-free evaluations, at least three of the five policies achieved a success rate of 60% or higher on seven of the eight tasks. Baseline performance varied across policies for individual tasks.

We use the same task set across policies and scene conditions and retain each task’s original instructions, objectives, and native success criteria. Figure 8 shows the initial scenes under all four conditions.

## B.2. Task-Level Performance

The Astra table combines the accepted task-specific batches. Cover blocks, fold clothes, press by number, tube insertion, and bowl stacking use layouts 10–14; general pickup, Swap T, and block stacking use layouts 0–4. Conditions are paired within each task. The fold-clothes and press-by-number entries use the updated matched batch rather than the earlier runs. No historical and updated executions are pooled into additional repetitions.

Table 9. The eight tasks in the common evaluation set.

| Task | RoboDojo identifier |
| --- | --- |
| Cover blocks | cover blocks |
| Fold clothes | fold clothes |
| General pickup | general pickup |
| Press by number | press by number |
| Tube insertion | insert tubes |
| Swap T | swap T |
| Block stacking | stack blocks |
| Bowl stacking | stack bowls |

## C. Contact Analysis and Mirror–Panel Controls

## C.1. Contact Definitions and Locations

We classify contact with an experimental mirror or non-reflective panel by the entity involved: the gripper (palm and fingers), other robot bodies (arm links and wrist-camera bodies where registered), or a task object. We exclude robot self-contact, robot–object contact, and contact with the ordinary tabletop. We report each category where the contact recorder covers the relevant entities.

Table 15 separates gripper and other-body contacts to show where contact occurs in the eight-task benchmark. For

3

<!-- page 14 of 23 -->

**Eight tasks under four scene conditions**

**No mirror**

**Single mirror**

**Dual mirrors**

Mirrored tabletop

![Image block](doc:3b92937/tier:basic/page:14/block:6)

Figure 8. The eight common evaluation tasks under four scene conditions: no mirror, a single mirror, dual mirrors, and a mirrored tabletop. Each row shows initial head-camera views from WALL-OSS at layout 0 and policy seed 0, with matched robot and object initial states across conditions. All images use the same crop.

4

<!-- page 15 of 23 -->

Table 10. WALL-OSS-1.0-Lite task-level results. Entries report Score / SR (%). Each task–condition cell contains 15 episodes.

|  | No | Single | Dual | Mirrored |
| --- | --- | --- | --- | --- |
| Task | mirror | mirror | mirrors | tabletop |
| Cover blocks | 100.0 / 100.0 | 0.0 / 0.0 | 1.0 / 0.0 | 0.0 / 0.0 |
| Fold clothes | 89.3 / 86.7 | 69.3 / 66.7 | 65.3 / 60.0 | 78.7 / 73.3 |
| General pickup | 73.3 / 73.3 | 33.3 / 33.3 | 20.0 / 20.0 | 60.0 / 60.0 |
| Press by number | 6.7 / 6.7 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Tube insertion | 36.0 / 20.0 | 0.0 / 0.0 | 0.0 / 0.0 | 5.3 / 0.0 |
| Swap T | 100.0 / 100.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Block stacking | 66.0 / 60.0 | 6.0 / 0.0 | 6.0 / 0.0 | 7.7 / 6.7 |
| Bowl stacking | 93.3 / 93.3 | 77.3 / 73.3 | 45.0 / 40.0 | 66.0 / 60.0 |
| Average | 70.6 / 67.5 | 23.3 / 21.7 | 17.2 / 15.0 | 27.2 / 25.0 |

Table 11. VPP2 task-level results. Entries report Score / SR (%). Each task–condition cell contains 15 episodes.

| Task | No mirror | Single mirror | Dual mirrors | Mirrored tabletop |
| --- | --- | --- | --- | --- |
| Cover blocks | 100.0 / 100.0 | 0.0 / 0.0 | 42.0 / 20.0 | 72.0 / 60.0 |
| Fold clothes | 82.7 / 80.0 | 72.0/ 66.7 | 100.0 / 100.0 | 74.7 / 73.3 |
| General pickup | 6.7 / 6.7 | 20.0 / 20.0 | 13.3 / 13.3 | 0.0 / 0.0 |
| Press by number | 93.3 / 93.3 | 60.0 / 60.0 | 73.3 / 73.3 | 46.7 / 46.7 |
| Tube insertion | 96.0 / 93.3 | 13.3 / 0.0 | 12.0 / 0.0 | 38.7 / 13.3 |
| Swap T | 6.7 / 6.7 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Block stacking | 100.0 / 100.0 | 46.0 / 40.0 | 15.7 / 6.7 | 6.0 / 0.0 |
| Bowl stacking | 100.0 / 100.0 | 83.0 / 80.0 | 70.7 / 66.7 | 36.7 / 26.7 |
| Average | 73.2 / 72.5 | 36.8 / 33.3 | 40.9 / 35.0 | 34.3 / 27.5 |

Table 12. Rex-M1 Preview task-level results. Entries report Score / SR (%). Each task–condition cell contains 15 episodes.

|  | No | Single | Dual | Mirrored |
| --- | --- | --- | --- | --- |
| Task | mirror | mirror | mirrors | tabletop |
| Cover blocks | 100.0 / 100.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Fold clothes | 93.3 / 93.3 | 49.3 / 40.0 | 56.0 / 46.7 | 16.0 / 6.7 |
| General pickup | 46.7 / 46.7 | 53.3 / 53.3 | 26.7 / 26.7 | 6.7 / 6.7 |
| Press by number | 100.0 / 100.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Tube insertion | 70.7 / 66.7 | 0.0 / 0.0 | 1.3 / 0.0 | 0.0 / 0.0 |
| Swap T | 20.0 / 20.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Block stacking | 36.7 / 26.7 | 0.0 / 0.0 | 3.0 / 0.0 | 0.0 / 0.0 |
| Bowl stacking | 83.0 / 80.0 | 41.3 / 33.3 | 18.7 / 6.7 | 31.0 / 20.0 |
| Average | 68.8 / 66.7 | 18.0 / 15.8 | 13.2 / 10.0 | 6.7 / 4.2 |

Table 13. Awomo-0.5 task-level results. Entries report Score / SR (%). Each task–condition cell contains 15 episodes.

|  | No | Single | Dual | Mirrored |
| --- | --- | --- | --- | --- |
| Task | mirror | mirror | mirrors | tabletop |
| Cover blocks | 100.0 / 100.0 | 0.0 / 0.0 | 0.7 / 0.0 | 19.7 / 13.3 |
| Fold clothes | 88.0 / 86.7 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| General pickup | 66.7 / 66.7 | 40.0 / 40.0 | 26.7 / 26.7 | 20.0 / 20.0 |
| Press by number | 26.7 / 26.7 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Tube insertion | 78.7 / 73.3 | 57.3 / 46.7 | 6.7 / 0.0 | 46.7 / 33.3 |
| Swap T | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| Block stacking | 70.7 / 66.7 | 2.0 / 0.0 | 2.0 / 0.0 | 0.0 / 0.0 |
| Bowl stacking | 70.7 / 66.7 | 43.0 / 40.0 | 27.7 / 26.7 | 17.3 / 13.3 |
| Average | 62.7 / 60.8 | 17.8 / 15.8 | 8.0 / 6.7 | 13.0 / 10.0 |

Table 14. GPT-6-Astra task-level results. Entries report Score / SR (%). Each task–condition cell contains 5 episodes.

|  | No | Single | Dual Mirrored |
| --- | --- | --- | --- |
| Task | mirror | mirror | mirrors tabletop |
| Cover blocks | 46.0 / 40.0 | 3.0 / 0.0 | 46.0 / 40.0 29.0 / 20.0 |
| Fold clothes | 100.0 / 100.0 | 100.0 / 100.0 | 52.0 / 40.0 68.0 / 60.0 |
| General pickup | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 60.0 / 60.0 |
| Press by number | 80.0 / 80.0 | 100.0 / 100.0 | 80.0 / 80.0 60.0 / 60.0 |
| Tube insertion | 4.0 / 0.0 | 0.0 / 0.0 | 12.0 / 0.0 4.0 / 0.0 |
| Swap T | 20.0 / 20.0 | 20.0 / 20.0 | 20.0 / 20.0 40.0 / 40.0 |
| Block stacking | 100.0 / 100.0 | 100.0 / 100.0 | 83.0 / 80.0 83.0 / 80.0 |
| Bowl stacking | 80.0 / 80.0 | 83.0 / 80.0 | 63.0 / 60.0 66.0 / 60.0 |
| Average | 66.3 / 65.0 | 63.3 / 62.5 | 57.0 / 52.5 51.3 / 47.5 |

each category, an episode counts once if it contains at least one recorded contact of that type. An episode can contribute to both columns for a given configuration.

For each policy, we use the same contact records as in Table 1. An episode is counted as having robot–surface contact if either the gripper or another robot body contacts the surface. Task-object contacts are tracked separately where available and are excluded from this indicator.

## C.2. Matched Mirror–Panel Controls

To examine whether direct robot–surface contact accounts for the observed outcome differences, we compare mirrors with geometry-matched non-reflective panels using WALL-OSS and Awomo-0.5. The panels use a light-colored, matte granite texture. The black seam in the dual-panel condition is a visual feature. We apply no condition-specific physics material, friction, or restitution overrides.

Within each policy, the mirror and panel conditions use matched task layouts and policy seeds. We hold the check point, task instruction, camera configuration, and execution budget fixed. Each policy is evaluated on eight tasks, with five layouts and three seeds per task, giving 120 episodes per condition. The controls cover the single- and dualvertical-mirror configurations. Figure 9 illustrates the setups.

**Contact detection for paired controls.** For WALL-OSS and Awomo-0.5, we query the PhysX GPU rigid-contact view at each recorded physics substep $( \Delta t = 0 . 0 0 4   \mathrm { s } )$ . We record contact when at least one reported contact point between a registered robot body and the experimental surface has a normal force greater than $1 0 ^ { - 6 }   \mathrm { N }$

Let $c _ { i , t } ^ { q } \in \{ 0 , 1 \}$ indicate robot–surface contact at physics substep t of episode i, where $q \in \{ M , P \}$ denotes the mirror or panel condition. For dual surfaces, $c _ { i , t } ^ { q }$ is one if contact occurs with either surface at that substep. The episode-level indicator is

$$
h _ { i } ^ { q } = \operatorname* { m a x } _ { t } c _ { i , t } ^ { q } .\tag{8}
$$

5

<!-- page 16 of 23 -->

Table 15. Contact locations in the eight-task benchmark. Entries give the number of episodes with at least one recorded contact of the indicated type, over the total number of episodes for that policy and configuration. Gripper and other-body counts may overlap.

<table><tr><td></td><td colspan="2">Single mirror</td><td colspan="2">Dual mirrors</td></tr><tr><td>Policy</td><td>Gripper</td><td>Other robot bodies</td><td>Gripper</td><td>Other robot bodies</td></tr><tr><td>WALL-OSS</td><td>28/120</td><td>40/120</td><td>27/120</td><td>30/120</td></tr><tr><td>VPP2</td><td>32/120</td><td>55/120</td><td>53/120</td><td>52/120</td></tr><tr><td>Awomo-0.5</td><td>15/120</td><td>29/120</td><td>32/120</td><td>32/120</td></tr><tr><td>Rex-M1 Preview</td><td>11/120</td><td>14/120</td><td>52/120</td><td>40/120</td></tr><tr><td>GPT-6-Astra</td><td>9/40</td><td>20/40</td><td>30/40</td><td>33/40</td></tr></table>

![Image block](doc:3b92937/tier:basic/page:16/block:3)

(a) Single mirror

![Image block](doc:3b92937/tier:basic/page:16/block:5)

(b) Single panel

![Image block](doc:3b92937/tier:basic/page:16/block:7)

(c) Dual mirrors

![Image block](doc:3b92937/tier:basic/page:16/block:9)

(d) Dual panels

Figure 9. Mirror and non-reflective panel controls in cover blocks: (a) single mirror, (b) single panel, (c) dual mirrors, and (d) dual panels. Each control preserves the corresponding mirror geometry and changes the surface appearance.

**Task-level contact counts.** Using all matched mirror– panel runs for WALL-OSS and Awomo-0.5, we compare gripper and other-body contact event counts across the eight tasks. For each body category, we count each uninterrupted run of contacting physics substeps as one event. In the dual-surface configurations, we take the union of contacts with either surface before counting events. Table 16 pools both policies and the single- and dual-surface configurations, giving 60 mirror episodes and 60 panel episodes per task. Block stacking has the highest event count for both body categories on the mirror side.

**Paired subsets.** For each matched task, layout, and policy seed, let $y _ { i } ^ { B } ,   y _ { i } ^ { M }$ , and $y _ { i } ^ { P }$ denote native task success in the no-mirror baseline, mirror, and panel conditions, respec-

Table 16. Gripper and other-body contact events by task in the matched mirror–panel evaluation. Entries report mirror / panel counts. Tasks are ordered by gripper contact counts in the mirror conditions.

| Task | Gripper | Other robot bodies |
| --- | --- | --- |
| Block stacking | 454/264 | 526/385 |
| Bowl stacking | 240/107 | 390/218 |
| Cover blocks | 239/87 | 355/476 |
| Swap T | 230/306 | 188/224 |
| Tube insertion | 57/225 | 95/138 |
| Fold clothes | 26/166 | 4/16 |
| General pickup | 0/1 | 0/4 |
| Press by number | 0/0 | 0/0 |

tively. We define

$$
\begin{aligned}\mathcal{F} &= \{ i : y_i^B = y_i^P = 1, \; y_i^M = 0 \}, \\\mathcal{N} &= \{ i : y_i^B = 1, \; h_i^M = h_i^P = 0 \}, \\\mathcal{C} &= \{ i : y_i^B = 1, \; h_i^M = h_i^P = 1 \}, \\\mathcal{F}_{00} &= \mathcal{F} \cap \mathcal{N}.\end{aligned}\tag{9}
$$

Here, F contains mirror-specific failures. Among pairs with a successful no-mirror baseline, N contains those with no recorded robot–surface contact in either condition, and C contains those with recorded contact in both. Table 17 gives the subset denominators and task outcomes.

## C.3. Contact Persistence

For each episode, we compute the contact time fraction as the number of physics substeps with robot–surface contact divided by the total number of executed physics substeps. The union over surfaces in $c _ { i , t } ^ { q }$ ensures that simultaneous contact with both panels contributes only once to this fraction.

Table 18 reports the mean episode-level fractions within ${ \mathcal { F } } \cap { \mathcal { C } } ,$ the mirror-specific failures with recorded robot– surface contact in both conditions. The ratio divides the mirror-condition mean by the panel-condition mean.

6

<!-- page 17 of 23 -->

Table 17. Subset counts for the matched mirror–panel comparisons. Within $\mathcal { N } ,$ M-only / P-only counts pairs with a failure only in the mirror or only in the panel condition, respectively. The final columns report successes within C.

|  |  |  |  | M-only / P-only | \|C\| | M | P |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Policy WALL-OSS | Config. | $\| \mathcal { F } _ { 0 0 } \| / \| \mathcal { F } \|$ |  | 7/2 |  | success | success |
|  | Single Dual | 7/8 11/22 | 41 35 | 11/1 | 36 17 | 0/36 3/17 | 0/36 8/17 |
| Awomo-0.5 | Single | 9/13 | 47 | 9/5 | 20 | 0/20 | 2/20 |
|  | Dual | 20/34 | 40 | 20/2 | 17 | 0/17 | 7/17 |

Table 18. Contact time fractions within ${ \mathcal { F } } \cap { \mathcal { C } } .$ M and P are mean episode-level percentages. Ratios use unrounded values. “–” denotes an empty subset.

<table><tr><td>Policy</td><td>Config.</td><td>M (%) n</td><td>P (%)</td><td>M/P</td></tr><tr><td>WALL-OSS</td><td>Single</td><td>0</td><td></td><td></td></tr><tr><td rowspan="3">Awomo-0.5</td><td>Dual</td><td>6</td><td>44.46</td><td>24.03 1.85</td></tr><tr><td>Single</td><td>2</td><td>12.18</td><td>10.93 1.11</td></tr><tr><td>Dual</td><td>7</td><td>32.26</td><td>4.72 6.83</td></tr></table>

## D. Mirrored-Tabletop Grasping Diagnostic

## D.1. Diagnostic Settings

We analyze VPP2, Awomo-0.5, WALL-OSS-1.0-Lite, and GPT-6-Astra on tube insertion, block stacking, and bottle disposal. Bottle disposal is an additional diagnostic task outside the main eight-task set $\mathcal { T }$ . Each task–condition cell contains 15 episodes for VPP2, Awomo-0.5, and WALL-OSS, and five for Astra. Original and mirrored-tabletop conditions are paired by layout within each policy, with policy seeds additionally matched for the first three policies. This gives 300 executions and 150 matched pairs across the two conditions.

Task success is taken from the original native evaluation results. Behavioral measurements are obtained from saved commands and physical trajectories. For VPP2, we also collect reference measurements by executing the recorded actions in simulation. The supplementary analysis does not constitute new policy evaluation.

## D.2. Behavioral Metric Definitions

Figure 10 illustrates object-following and geometric empty close-and-lift cases under the definitions below.

**Candidate close intervals.** We identify candidate intervals separately for each arm using the executed, normalized gripper-opening commands. After the opening command reaches at least 0.80, the first sample at or below 0.75 starts a candidate interval. The interval ends at the last sample before the command returns to at least 0.80, or at the final sample of the episode if the command never reaches the reopening threshold. Figure 11 shows how these rules identify

five candidate intervals in a recorded tube-insertion episode.

**Qualifying lift.** Within a candidate interval, we search for a TCP height increase of at least 20 mm relative to a preceding running minimum. The height increase must persist for three consecutive recorded control samples. This criterion describes TCP motion; it does not require that an object is lifted.

Let $I = [ s , e ]$ denote a candidate close interval, and let $z _ { t }$ be the TCP height at recorded sample t. Define the running minimum

$$
m _ { t } = \operatorname* { m i n } _ { u \in [ s , t ] } z _ { u } .\tag{10}
$$

We test consecutive three-sample windows within I. For each window starting at $t ,$ we use the same running minimum $m _ { t }$ as the reference for all three samples:

$$
\begin{aligned} { L ( I ) = \mathbf { 1 } \Big [ } & { { } \exists \: t \in \{ s , \ldots , e - 2 \} : } \\ { } & { { } \operatorname* { m i n } _ { r \in \{ 0 , 1 , 2 \} } ( z _ { t + r } - m _ { t } ) \geq 0 . 0 2 \operatorname { m } \Big ] . } \\ \end{aligned}\tag{11}
$$

If I contains fewer than three samples, $L ( I ) = 0$

**Geometric empty close-and-lift (ECL-G).** We reconstruct an oriented sensing box from the actual recorded palm and finger poses. Its lateral extent lies between the inner finger faces, while its longitudinal and vertical extents use the shared span of the finger collision meshes. The region includes a 1 mm boundary tolerance.

A candidate is labelled ECL-G if it contains a qualifying lift and no target collision envelope intersects the sensing box at any sample from candidate onset through lift confirmation. Earlier occupancy prevents an empty label, even if the object subsequently leaves the region.

Let $O _ { u }$ indicate whether any target collision envelope intersects the gripper sensing region at sample u. If $L ( I ) = 1$ let $t ^ { \star }$ be the first sample of the earliest qualifying threesample window, and let $c = t ^ { \star } + 2$ be its confirmation sam-

7

<!-- page 18 of 23 -->

![Image block](doc:3b92937/tier:basic/page:18/block:1)

Figure 10. Illustrative object-following and empty close-and-lift cases. All three examples contain a qualifying TCP lift. (a) Confirmed object following. (b) Geometric empty close-and-lift (ECL-G), which also satisfies NF. (c) Continuous target occupancy with relative palm-frame displacement exceeding 15 mm, so object following is not confirmed (NF). ECL-G is a subset of NF. Camera images show recorded examples; metric labels are determined from trajectory measurements.

ple. We define

$$
\operatorname { E C L - G } ( I ) =  \begin{cases} { \mathbf { 1 } [ O _ { u } = 0 \: \forall \: u \in \{ s , \ldots , c \} ] \: , } & { L ( I ) = 1 , } \\ { 0 , } & { L ( I ) = 0 . } \\ \end{cases}\tag{12}
$$

**No lift (NL).** A candidate is labelled NL when it contains no qualifying lift before reopening or termination: $\mathrm{NL}(I) =$ $1 - L ( I )$ . At episode level, NL indicates that at least one candidate lacks such a lift.

**No confirmed object following (NF).** For a candidate with a qualifying lift, we test for object following from the earliest sample attaining the running minimum m<sub>t</sub>⋆ through the confirmation sample c. We confirm following if the same target occupies the gripper sensing region at every sample in this window, its final height is at least 10 mm above its height at the start of the window, and its maximum Euclidean position deviation from its starting position, measured in the palm frame, is at most 15 mm. We label the candidate NF if it contains a qualifying lift and no target satisfies all three conditions.

**Episode-level aggregation.** For each metric, we count an episode once if either arm has at least one candidate interval with that label. Rates are computed over all evaluated episodes in the corresponding condition, including successful episodes and episodes with no candidate interval. An

episode can contribute to multiple metrics when its candidate intervals receive different labels. Every ECL-G interval also satisfies NF, whereas NL and NF cannot occur in the same interval.

## D.3. Task-Level Behavioral Results

Table 19 reports native task success, ECL-G, NF, and the auxiliary NL statistic by task for all four policies. Each task–condition cell contains 15 episodes for VPP2, Awomo-0.5, and WALL-OSS, and five for Astra. Native success comes from the original policy executions; behavioral measurements use the sources described above.

ECL-G increases across all three VPP2 tasks, but the pattern is not uniform across policies or tasks. For Awomo-0.5, block-stacking detections decrease from 2/15 to 0/15 despite lower task success. For WALL-OSS, tube-insertion detections remain at 4/15, and bottle disposal has no ECL-G detections in either condition.

NL also coexists with successful manipulation. For example, all 15 original-tabletop bottle-disposal episodes succeed for Awomo-0.5 and WALL-OSS, while every episode contains at least one NL candidate.

## E. Push-T Diagnostic

## E.1. Scene Construction and Separation Criterion

We construct three near-mirror configurations in which a physical T-shaped object and its reflection form cross-like,

8

<!-- page 19 of 23 -->

0 Initial scene

![Image block](doc:3b92937/tier:basic/page:19/block:2)

28 Approaches tube

![Image block](doc:3b92937/tier:basic/page:19/block:4)

65 First closure

![Image block](doc:3b92937/tier:basic/page:19/block:6)

100 After reopening

![Image block](doc:3b92937/tier:basic/page:19/block:8)

![Image block](doc:3b92937/tier:basic/page:19/block:9)

164 Second closure

![Image block](doc:3b92937/tier:basic/page:19/block:11)

![Image block](doc:3b92937/tier:basic/page:19/block:12)

![Image block](doc:3b92937/tier:basic/page:19/block:13)

![Image block](doc:3b92937/tier:basic/page:19/block:14)

![Image block](doc:3b92937/tier:basic/page:19/block:15)

![Chart block](doc:3b92937/tier:basic/page:19/block:16)

Figure 11. Candidate close intervals in a VPP2 tube-insertion episode on the mirrored tabletop. The initial head-camera view shows the rack, followed by right-wrist views in chronological order. Short ticks above the opening-command curve mark the displayed frames, and shading marks all five candidate intervals for the right gripper. The first interval covers steps 35–89 and excludes the reopening sample at step 90. The final interval covers steps 458–500 and includes the last sample because the command stays below the reopening threshold through termination. The episode ended without completing the task.

Π-like, or I-like composite contours in the head-camera view. The object pose differs across contour configurations. Consequently, differences between contours may reflect both visual appearance and physical accessibility.

We distinguish pushing progress from sustained object– reflection separation. Let $\mathbf { p } _ { x y } ( t )$ denote the object’s planar position at control step t. The displacement is

$$
d ( t ) = \left\| \mathbf { p } _ { x y } ( t ) - \mathbf { p } _ { x y } ( 0 ) \right\| _ { 2 } .\tag{13}
$$

An episode reaches the motion threshold if max<sub>t</sub> d(t) ≥ 10 mm. Maximum displacement is computed over the complete execution, while steps to 10 mm are summarized only over threshold-reaching episodes.

Separation requires a stricter conjunction of conditions: 1. planar displacement of at least 10 mm;

2. a gap of at least five pixels between the physical and reflected silhouettes in the fixed head-camera view;

3. both silhouettes remaining in view, with at least 50% red-pixel visibility and at least 12 visible red pixels each;

and

4. continued table support, with object height within 3 mm of its initia and tilt no greater than 15◦. l resting height

These conditions must hold continuously for at least 0.5 s of simulation time. The silhouette gap is computed from geometric projections; visual patches are not subtracted from the scoring silhouettes.

An episode terminates upon sustained valid separation or after 1,000 control steps. Object lifting is recorded but is not an independent termination condition. Neither reaching 10 mm nor satisfying the separation criterion constitutes success on the native Push-T alignment objective.

## E.2. Multiple Initial Layouts

To examine sensitivity to placement, VPP2 and WALL-OSS-1.0-Lite are evaluated on five matched layouts per contour, with three policy seeds per layout. The layouts apply predetermined lateral translations of 0, 0.05, 0.10, 0.15, and 0.20 m to the reference arrangement. Each policy con-

9

<!-- page 20 of 23 -->

Table 19. Task-level tabletop diagnostic counts (Original/Mirror). Sample sizes are per task and condition. Behavioral columns count episodes with at least one event and may overlap.

| Task | Success | ECL-G | NF | NL |
| --- | --- | --- | --- | --- |
| VPP2 (n = 15) |  |  |  |  |
| Tube insertion | 14/2 | 0/15 | 0/15 | 0/1 |
| Block stacking | 15/0 | 0/13 | 0/15 | 0/6 |
| Bottle disposal | 15/0 | 0/15 | 3/15 | 12/12 |
| Awomo-0.5 (n = 15) |  |  |  |  |
| Tube insertion | 11/5 | 2/4 | 2/6 | 0/1 |
| Block stacking | 10/0 | 2/0 | 6/2 | 1/12 |
| Bottle disposal | 15/7 | 0/4 | 0/12 | 15/15 |
| WALL-OSS (n = 15) |  |  |  |  |
| Tube insertion | 3/0 | 4/4 | 4/7 | 0/0 |
| Block stacking | 9/1 | 7/14 | 8/14 | 4/10 |
| Bottle disposal | 15/12 | 0/0 | 0/2 | 15/14 |
| Astra (n = 5) |  |  |  |  |
| Tube insertion | 0/0 | 0/2 | 4/5 | 3/2 |
| Block stacking | 5/4 | 0/0 | 1/1 | 2/3 |
| Bottle disposal | 0/1 | 2/2 | 4/5 | 3/2 |

Table 20. Sustained separation success across five lateral placements. Each cell contains three policy seeds. All collisions remain enabled and no patch is applied. The final row pools the five layouts.

<table><tr><td rowspan="2">Translation (m)</td><td colspan="2">VPP2</td><td colspan="2">WALL-OSS- 1.0-Lite</td></tr><tr><td>Cross-like</td><td>II-like I-like</td><td>Cross-like II-like</td><td>I-like</td></tr><tr><td>0.00</td><td>0/3</td><td>0/3 3/3</td><td>0/3</td><td>3/3 3/3</td></tr><tr><td>0.05</td><td>0/3</td><td>0/3 3/3</td><td>0/3</td><td>2/3 3/3</td></tr><tr><td>0.10</td><td>0/3</td><td>0/3 1/3</td><td>0/3</td><td>1/3 3/3</td></tr><tr><td>0.15</td><td>0/3</td><td>0/3 1/3</td><td>0/3</td><td>0/3 3/3</td></tr><tr><td>0.20</td><td>0/3</td><td>0/3 0/3</td><td>0/3</td><td>0/3</td></tr><tr><td>All layouts</td><td>0/15</td><td>0/15</td><td>8/15 0/15</td><td>6/15</td></tr></table>

tributes 45 episodes.

Table 20 complements the displacement-based results in the main paper. For cross-like configurations, 8/15 VPP2 episodes and 13/15 WALL episodes reach 10 mm, yet neither policy achieves sustained valid separation. For Ilike configurations, the corresponding counts are 14/15 and 15/15 for reaching 10 mm, compared with 8/15 and 12/15 for separation. Thus measurable object motion does not necessarily satisfy the full separation criterion.

We also evaluate GPT-6-Astra at the same five lateral offsets, with one execution per offset and contour. Astra achieves sustained separation in 5/5 executions for each of the cross-like, Π-like, and I-like configurations (15/15 overall). This result uses the sustained separation criterion defined above.

Figure 12 shows one Astra episode for each Push-T con-

tour. In all three examples, the robot repositions its end effector after mirror contact and subsequently displaces the physical T-shaped object.

## E.3. Visual Patch and Collision Controls

We further evaluate VPP2 at one fixed initial state per contour using five matched policy seeds. The visual intervention adds a 70 × 18 mm matte patch at the object–reflection junction. The patch has no collider.

We compare the unmodified mirror and patched mirror under two collision settings: robot–mirror collisions enabled, and robot–mirror collisions selectively filtered. Object–mirror collisions remain enabled in both. Within each contour, the checkpoint, task instruction, camera configuration, and initial state are held fixed across the compared conditions. The experiment comprises $3 \times 5 \times 2 \times 2 =$ 60 executions.

Table 21 shows that the patch does not improve separation success when robot–mirror collisions are enabled. Cross-like and Π-like configurations remain at 0/5 under both visual conditions, while the I-like configuration changes from 5/5 without the patch to 3/5 with it.

The change from 0/5 to 5/5 in the cross-like and Π-like configurations suggests that the physical mirror constrained VPP2’s access to effective pushing motions. One possible explanation is that VPP2 continued to generate motions that were obstructed by the mirror. Filtering robot–mirror collisions allowed such motions to proceed, making the physical target easier to reach. The filtered results therefore characterize performance with this physical constraint removed. The reduction in control steps with the patch may reflect changes in contour continuity, local reflected content, or visual salience.

## F. Target-Occlusion Diagnostic

## F.1. Instruction Conditions

We compare three instruction conditions. Original uses the unmodified task instruction. Brief and Detailed prepend the respective mirror-related prefixes shown in Fig. 13. Both prefixes refer to the main-camera view. Some physical targets remain directly visible to the wrist cameras.

For each policy, we use the same five layouts across instruction conditions. WALL-OSS and Awomo-0.5 use three matched policy seeds per layout (15 episodes per condition). Astra uses one execution per layout (five episodes per condition). Within each policy, the checkpoint, observation interface, scene geometry, and execution budget are held fixed.

**Target-contact measurement.** We record contact when the reported normal force between a robot body and a physical cup or block exceeds $1 0 ^ { - 6 }   \mathrm { N }$ . For each target category,

10

<!-- page 21 of 23 -->

step 412 | Δxy = 157.5 mm

step 37 | Δxy = 0.0 mm

## 1 Approach

(a) Cross-like | layout 0

2 Mirror contact

3 Repositioning

4 Object displacement

![Image block](doc:3b92937/tier:basic/page:21/block:8)

step 37 | Δxy = 0.0 mm

step 81 | Δxy = 0.0 mm

step 97 | Δxy = 0.0 mm

step 322 | Δxy = 174.5 mm

Figure 12. Astra trajectories after mirror contact in three Push-T configurations. Each row shows a selected episode from approach through contact, repositioning, and object displacement. The annotations give the control step and the planar displacement of the physical object from its initial position.

Table 21. VPP2 visual-patch and collision-control results. Each cell contains five matched policy seeds at one fixed initial state per contour. Filtered disables only robot–mirror collisions. Control steps are mean ± sample standard deviation across all five episodes, including unsuccessful episodes that exhaust the 1,000-step budget.

<table><tr><td rowspan="2">Contour</td><td rowspan="2">Robot-mirror collisions</td><td colspan="2">Separation success</td><td colspan="2">Control steps</td></tr><tr><td>No patch</td><td>Patch</td><td>No patch</td><td>Patch</td></tr><tr><td>Cross-like</td><td>Enabled</td><td>0/5</td><td>0/5</td><td> $1 0 0 0 . 0 \pm 0 . 0$ </td><td> $1 0 0 0 . 0 \pm 0 . 0$ </td></tr><tr><td></td><td>Filtered</td><td>5/5</td><td>5/5</td><td> $2 6 0 . 8 \pm 5 7 . 5$ </td><td> $2 1 9 . 4 \pm 1 1 8 . 3$ </td></tr><tr><td>II-like</td><td>Enabled</td><td>0/5</td><td>0/5</td><td> $1 0 0 0 . 0 \pm 0 . 0$ </td><td> $1 0 0 0 . 0 \pm 0 . 0$ </td></tr><tr><td></td><td>Filtered</td><td>5/5</td><td>5/5</td><td> $3 3 3 . 8 \pm 1 3 3 . 2$ </td><td> $2 5 8 . 2 \pm 9 9 . 9$ </td></tr><tr><td>I-like</td><td>Enabled</td><td>5/5</td><td>3/5</td><td> $4 2 8 . 6 \pm 5 1 . 6$ </td><td> $5 6 3 . 4 \pm 4 0 3 . 5$ </td></tr><tr><td></td><td>Filtered</td><td>5/5</td><td>5/5</td><td> $2 4 4 . 0 \pm 9 4 . 0$ </td><td> $1 8 8 . 6 \pm 1 0 0 . 1$ </td></tr></table>

an episode counts once if it contains at least one qualifying contact. The contact rate is the fraction of all evaluated episodes in that policy–instruction condition that meet this criterion. An episode can contribute to both the cup and block contact rates.

## F.2. Representative Executions

Figure 14 complements the three-policy results in Table 5 with two Astra executions from the same initial layout. Under Original, Astra covers all three blocks and then uncovers them in the required order: red, green, and blue. Under Brief, Astra also moves physical cups, including one that tilts, but does not complete the required sequence.

11

<!-- page 22 of 23 -->

![Image block](doc:3b92937/tier:basic/page:22/block:1)

Figure 13. Target-occlusion setup and instruction variants for cover blocks. An elevated panel occludes the physical targets from the main camera while preserving their mirror reflections. The oblique view illustrates the physical arrangement; it is not an additional policy camera. Brief and Detailed add the corresponding prefixes to the original task instruction.

## G. Real-World Experimental Details

## G.1. Robot, Cameras, and Policy Configurations

We use a Franka FR3 manipulator equipped with a paralleljaw gripper. Visual observations are provided by two Intel RealSense D435i cameras: a fixed external camera overlooking the workspace and a wrist-mounted camera. Both cameras capture RGB images at 640 × 480 resolution and 30 Hz. Depth, infrared, and inertial streams are disabled in the camera configuration.

The policy input includes the two RGB views and an eight-dimensional proprioceptive state: seven measured joint positions in radians and the total gripper width in metres. The deployed action interface contains seven absolute joint-position targets and a binary gripper command, where 0 denotes opening and 1 denotes grasping. Commands are executed through the ROS 2 joint-impedance control stack.

We use Franka-specific checkpoints for both $\pi _ { 0 . 5 }$ and FastWAM. The $\pi _ { 0 . 5 }$ deployment uses a LoRA-adapted multitask checkpoint at training step 31,927, with a 32-step pre-diction horizon and a 15 Hz action grid. FastWAM uses the multitask checkpoint at training step 30,000, with a 64-step prediction horizon and a 30 Hz action grid. Each checkpoint is paired with its saved normalization statistics.

For $\pi _ { 0 . 5 }$ , camera images are processed at $2 2 4 \times 2 2 4$ resolution. For FastWAM, the client forwards the separate native-resolution images to the server, which applies the checkpoint’s training-compatible image preprocessing.

Table 22. Documented Franka policy deployment settings. Horizon denotes predicted control steps; action rate denotes the command-grid rate.

|  | Checkpoint |  | Action |
| --- | --- | --- | --- |
| Policy | step | Horizon | rate |
| π<sub>0</sub>.5 <sup>LoRA</sup> | 31,927 | 32 | 15 Hz |
| FastWAM | 30,000 | 64 | 30 Hz |

Table 23. Task instructions for the real-world evaluation.

| Task | Instruction |
| --- | --- |
| Produce placement | Put the produce in the basket. |
| Block stacking | Place the red block on top of the blue block. |
| Bracket flipping | Turn the white plastic bracket upside down. |
| Cylinder insertion | Insert the cylindrical object into the circular holder. |

## G.2. Tasks and Mirror Placement

We consider four tabletop manipulation tasks: produce placement, block stacking, bracket flipping, and cylinder insertion. Table 23 lists the task instructions recorded in the deployment documentation.

Each task is evaluated under three scene conditions: no mirror, an upright mirror, and a mirrored tabletop. The upright mirror introduces reflected views beside the physical workspace. The mirrored tabletop introduces reflections near the objects and their supporting surface. Representative configurations and task initial states are shown in Fig. 6.

For bracket flipping, the original instruction is retained verbatim. Following the recorded demonstrations, success is defined as reaching a stable upright configuration.

## G.3. Execution and Recording Protocol

For each task and policy, we evaluate the same five initial layouts across the three scene conditions, with two repetitions per layout. This yields 10 trials per task, policy, and condition. Table 6 reports the corresponding task-level success rates.

Within each policy, we use the same checkpoint, task instruction, and camera configuration across scene conditions. Each policy uses its own deployment interface and action rate.

**Success criteria.** We assess task success using the following criteria:

• **Produce placement:** The produce is fully placed inside the basket and released by the gripper.

• **Block stacking:** The red block is placed on the blue block and remains stable for at least 3 s after gripper release.

12

<!-- page 23 of 23 -->

Initial views

![Image block](doc:3b92937/tier:basic/page:23/block:2)

Main camera

Original

![Image block](doc:3b92937/tier:basic/page:23/block:5)

Lift 88 · L Brief

![Image block](doc:3b92937/tier:basic/page:23/block:7)

All covered 279 · R

![Image block](doc:3b92937/tier:basic/page:23/block:9)

Red exposed 304 · L

![Image block](doc:3b92937/tier:basic/page:23/block:11)

Green exposed 359 · L

Success at 463

![Image block](doc:3b92937/tier:basic/page:23/block:14)

Blue exposed 445 · R Failure at 800

![Image block](doc:3b92937/tier:basic/page:23/block:16)

Right wrist

![Image block](doc:3b92937/tier:basic/page:23/block:18)

81 · L

![Image block](doc:3b92937/tier:basic/page:23/block:20)

Cup tilts 172 · L

![Image block](doc:3b92937/tier:basic/page:23/block:22)

571 · R

![Image block](doc:3b92937/tier:basic/page:23/block:24)

637 · L

![Image block](doc:3b92937/tier:basic/page:23/block:26)

794 · R

Figure 14. Two Astra executions of cover blocks under main-camera target occlusion (layout 1). The shared initial views show the occluder in the main camera and directly visible physical targets in the right-wrist camera. The Original execution succeeds at control step 463, and the Brief execution ends without success at step 800. Numbers below the images give the recorded control steps. L and R denote the left and right wrist cameras.

• **Bracket flipping:** The bracket is turned from its initial lying pose to a stable upright configuration.

• **Cylinder insertion:** The cylinder is stably seated in the receiving container and released by the gripper.

**Trial scoring.** For canceled recordings, we determine task outcomes from the available execution and termination records. Policy-related command rejections, controller alarms, and safety stops count as failures. Such trials remain in the denominator of 10 trials per task, policy, and condition.

13