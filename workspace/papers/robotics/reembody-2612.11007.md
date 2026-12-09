<!-- page 1 of 16 -->

arXiv:2612.11007v1 [cs.RO] 7 Dec 2026

北京大学1898 PEKING UNIVERSITY

![Image block](doc:dffe698/tier:basic/page:1/block:3)

# ReEmbody: Cross-Embodiment Robot Learning via Zero-Shot Data Transfer

[**Yichen Liu**](https://openreview.net/profile?id=~Yichen_Liu17)<sup>1</sup>, [**Guodong Lv**](https://openreview.net/profile?id=~Guodong_Lv1)<sup>1</sup>, [**Yintianrun Zhang**](https://openreview.net/profile?id=~Yintianrun_Zhang2)<sup>1</sup>, [**Quanwei Zhang**](https://openreview.net/profile?id=~Quanwei_Zhang1)<sup>1</sup>, [**Shilong Li**](https://openreview.net/profile?id=~Shilong_Li3)<sup>1</sup>, [**Hongyu Zhang**](https://openreview.net/profile?id=~Hongyu_Zhang6)<sup>1</sup>, [**Kewei Zhang**](https://openreview.net/profile?id=~Kewei_Zhang2)<sup>1</sup>, [**Zhengzhe Chen**](https://openreview.net/profile?id=~Zhengzhe_Chen1)1 [Jiaming Liu](https://openreview.net/profile?id=~Jiaming_Liu11)<sup>1</sup>, [**Leixing Wang**](https://openreview.net/profile?id=~Leixing_Wang1)<sup>1</sup>, [**Feixiang Ruan**](https://openreview.net/profile?id=~Feixiang_Ruan1)<sup>1</sup>, [**Daquan Zhou**](https://openreview.net/profile?id=~Daquan_Zhou1)<sup>1</sup>

<sup>1</sup>Peking University

## Abstract

Robot datasets continue to grow, yet a new embodiment can still lack training data for tasks already demonstrated on other robots. Differences in mechanics, action interfaces, and camera observations limit the transfer of these recordings, creating a gap between the availability of robot data and its usability across embodiments. We present ReEmbody, a framework for zero-shot cross-embodiment data transfer that converts source demonstrations into real-ready training data without collecting task-specific target demonstrations. To preserve task relations and interaction order across embodiments, ReEmbody binds predefined task-family relation contracts to reconstructed source objects and extracts contact and timing evidence through source replay. These cues guide an LLM agent to develop controllers with target-specific grasps and motions and refine them through measured task and physical feedback. Accepted executions are rendered in a target workspace model, producing synchronized target-camera observations paired with target actions for policy fine-tuning. Across three tasks on two differently configured real robots, policies fine-tuned on the transferred data achieve 78.3–85.0% mean success without further real-world training. Across 16 RoboTwin 2.0 task–body pairs, ReEmbody achieves 67.7% controller success and 51.8% learned-policy success, compared with 50.9% and 33.3% for our RoboTwin code-generation baseline.

**Project page:** [https://dagroup-pku.github.io/ReEmbody.github.io/](https://dagroup-pku.github.io/ReEmbody.github.io/).

## 1 Introduction

The growing supply of robot data should make it easier to deploy new robots. Large datasets [9, 10, 23] and generalist policies [1, 12, 19] have brought demonstrations from multiple platforms into shared training pipelines. Yet a new embodiment can still lack usable task data even when the same tasks have already been demonstrated elsewhere. Recorded actions depend on the source robot’s mechanics and control interface, while observations reflect its geometry and cameras. Turning these recordings into training data for another body therefore requires a cross-embodiment conversion. We study this problem as zero-shot data transfer: constructing target-specific training data from source demonstrations without collecting task demonstrations on the target robot.

Existing cross-embodiment methods transfer information at several levels. Paired demonstrations provide direct supervision across bodies [47], while automatic approaches transfer end-effector motion or interaction geometry [27, 32, 33, 43], object trajectories [31, 45], or policies with aligned observations [5, 6, 24]. X-Sim uses source object motion to construct simulation rewards [11], and RoboTwin 2.0 generates task programs

1

<!-- page 2 of 16 -->

![Image block](doc:dffe698/tier:basic/page:2/block:1)

Figure 1 One source for all with ReEmbody. Task relations guide target-specific execution, pairing actions with synchronized camera renderings for policy learning without target task demonstrations. Bars compare RoboTwin controller success for MimicGen-style transfer and ReEmbody. Body badges report real or simulated policy success.

through simulation feedback [7]. These approaches offer different routes to transferring task information. Our focus is the conversion from recorded source interactions to target actions and synchronized target-camera observations for policy learning. This requires preserving task requirements and useful source interaction cues while finding an execution compatible with the target body.

ReEmbody preserves task relations and interaction order across embodiments while generating target-specific grasps, motions, and camera observations. Opening a drawer, placing a block inside, and closing it define an interaction that different robots can realize through different motions. ReEmbody grounds these requirements through predefined relation contracts bound to reconstructed source objects. Source replay complements the contracts with grasp, contact, and timing evidence that guides target execution. The resulting representation connects what the task requires with how it was demonstrated, allowing a target controller to seek a physically feasible realization under the new robot’s mechanics (section 3).

We introduce ReEmbody, an integrated framework that supplies new embodiments with real-ready training data through zero-shot data transfer (Figs. 1 and 2). Given source episodes, robot descriptions, and a target workspace model, an LLM agent develops reusable target controllers using relation specifications and source replay evidence. The agent revises these controllers across scene variations using measured relations, contacts, clearance, and joint-limit margins. Executions passing task and physical checks provide target actions paired with observations from every target camera, including moving cameras. The resulting data support target-policy fine-tuning and deployment on the real robot.

We evaluate whether transferred data support learning and deployment on new embodiments, measuring controller execution and learned-policy success separately. Across three tasks on two differently configured real robots, policies fine-tuned only on generated target data achieve 78.3–85.0% mean success without further real-world training (table 1). Across 16 RoboTwin 2.0 task–body pairs [7], ReEmbody achieves 67.7% controller success and 51.8% learned-policy success, compared with 50.9% and 33.3% for our RoboTwin code-generation baseline (Fig. 4 and table 2). Together, these evaluations connect zero-shot data transfer to closed-loop policy deployment, showing how source demonstrations can be converted into training data for new embodiments.

2

<!-- page 3 of 16 -->

## 2 Related Work

**Motion and object transfer.** MimicGen and related generators expand seed data by transforming objectrelative motion [14, 21, 32, 46]. Retargeting transfers motion or interaction geometry [25, 27, 42, 43, 52], while object-centric methods transfer object-state trajectories [17, 22, 31, 45]. X-Sim [11] reconstructs human-video scenes, uses tracked object motion as reinforcement-learning rewards, and distills rendered rollouts into a visual policy. Related systems reuse reconstructed scenes through simulation and rendering [13, 15, 36, 48, 53]. AutoRSR [49] automates reconstruction and alignment, then retargets tracked object motion and augments trajectories. CBST [51] learns task-level semantic variables through human-video pretraining and robot supervision, selecting contextual dependencies to condition a world-action model. ReEmbody integrates supplied task-family specifications and replayed source contact and timing evidence with target-controller generation under physical constraints.

**Visual and policy transfer.** Generalist policies learn shared representations and embodiment-specific action interfaces from robot data [9, 12, 19, 28, 38, 54]. Mixing real and generated data broadens policy training distributions [20, 30, 34]. Latent Policy Steering [39, 40] learns optical-flow world models and adapts them using target demonstrations to steer policies. Particle-based world models [16] share interaction geometry, whereas LAC-WM [18] learns a shared latent action space. Moto [8] transfers video motion tokens through action-supervised fine-tuning, and Action-Intent Transfer [44] learns explicit and implicit intents shared by human and robot videos. Mirage [5] and RoVi-Aug [6] align observations or robot appearance across embodiments. CRAFT [4] combines retargeting with video generation. ReEmbody constructs target actions and synchronized target views, including moving cameras, by executing checked controllers in simulation.

**LLM agents for robot data.** RoboTwin 2.0 [7] generates task programs through simulation-in-the-loop refinement with hierarchical constraints and execution diagnostics, and supports policy learning with randomized synthetic rollouts. Other agents generate code or rewards [29, 37] and reconstruct simulations [3, 26]. DataFarm [50] compiles a data request and target-robot calibration episode into checked simulation rollouts, rendered by a video model for real-world policy learning. DexAgent [41] converts human videos into executions through a self-evolving skill and verifier library. Our system passes replayed robot-contact and timing records to a controller-generation agent, with task requirements specified separately by predefined relation templates.

## 3 Method

ReEmbody combines predefined task requirements with source interaction evidence to construct executions for a different body (Fig. 2). Its inputs are source observations and actions, source and target robot descriptions, a task-family relation template, and a target workspace model. It outputs target observations and actions for policy fine-tuning, realizing the specified relations through target-feasible contacts and motion. Algorithm 1 summarizes source grounding, controller revision, and synchronized rendering.

## 3.1 Grounding source interactions

A source episode $\xi _ { j } ^ { s }$ records observations, joint states, and actions. Known source kinematics provide hand poses; initial views and hand poses at gripper closure fit parametric cups, blocks, and an articulated cabinet. Action replay in this reconstruction produces object motion through simulated contact, exposing hand–object contacts, grasp/release events, and relative timing as evidence $E _ { j }$

The supplied task-family template $\Phi _ { 0 }$ fixes object roles, predicates, thresholds, event order, and terminal holding windows before controller generation. Scene binding gives $\Phi _ { j } = \mathrm { B i n d } ( \Phi _ { 0 } , S _ { j } )$ by assigning reconstructed objects to those roles; replay evidence $E _ { j }$ does not define the requirements. For Drawer, the block starts outside; normalized opening must reach $0 . 8$ before insertion and remain $\geq 0 . 8$ at insertion. Final containment allows 2 mm horizontally and $4 / 3$ mm below/above the interior; opening stays $\leq 0 . 1$ for the final 0.2 s, with support contact in $\geq 8 0 \%$ of that window. The block is released throughout the final 1 s with positional range norm $\leq 3$ mm. The supplement provides all three frozen contracts. For cup nesting and block stacking, base placement precedes upper-object support contact, with the base assigned to the left arm and the upper object to the right arm.

3

<!-- page 4 of 16 -->

![Image block](doc:dffe698/tier:basic/page:4/block:1)

Figure 2 ReEmbody overview. A predefined task-family template $\Phi _ { 0 }$ is bound to reconstructed objects as $\Phi _ { j } =$ $\operatorname { B i n d } ( \Phi _ { 0 } , S _ { j } ) ;$ source action replay separately supplies contact and timing evidence $E _ { j }$ . The agent generates a target controller and refines it with measured feedback. Admitted executions are rendered with synchronized target cameras for policy fine-tuning.

Replay provides candidate grasp and contact strategies together with relative timing references. For a drawer, the observed source handle grasp and hand motion provide an approach reference; target physics tests its feasibility and guides changes to satisfy the required opening and insertion events. The target controller may change grasp placement, joint trajectories, object paths, and execution duration within the prescribed relations and arm roles. Event checks retain required intermediate stages even when executions share the same final arrangement, while terminal holding windows require the completed relation to persist.

## 3.2 Generating target executions with measured feedback

The agent receives the bound contracts, source evidence, target robot description, and execution API. It generates one controller for a task and target body through the target’s inverse kinematics and servo interface. API queries supply current target object poses; $E _ { j }$ supplies source grasp, contact, and relative timing references. The contract determines the relations and event order used to check execution. The controller can revise these choices when source contacts or paths become unreachable or create interference on the target body.

Each candidate runs in physics and returns two complementary forms of feedback. Relation measurements identify unmet predicates, their margins, and the time at which the required order breaks. Physical diagnostics report gripper contacts, inter-arm clearance, joint-limit margins, and tracking errors. These reports distinguish missing task stages from mechanical violations and guide revisions of grasp, motion, and sequence.

An unmet insertion relation identifies the interaction still needed, while a clearance margin constrains the approach. The next physics execution tests the revised program on the same development scenes.

4

<!-- page 5 of 16 -->

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 ReEmbody for one task and target body.
Input: source episodes $\{ \xi _ { j } ^ { s } \} _ { j \leq J } ;$ bodies $B ^ { s } , B ^ { t }$ with target cameras $c ^ { t } ;$ predefined task-family template $\Phi _ { 0 } ;$ target
workspace $S ^ { t } ;$ development variations $\mathcal { V } _ { \mathrm { d e v } } ;$ generation ranges $\mathcal { V } ;$ revision budget R.
Output: admitted target demonstrations $\mathcal { D } .$
Ground the source interaction
1: for each source episode $\xi _ { j } ^ { s }$ do
2: Fit scene $S _ { j } ;$ replay source actions with $B ^ { s } .$
3: Set $\Phi _ { j } \leftarrow \dot { \operatorname { B i n d } } ( \Phi _ { 0 } , S _ { j } )$ using object roles.
4: Record grasp, contact, and relative timing evidence $E _ { j }$ from replay.
Develop a reusable target controller
5: Initialize controller $g _ { 0 }$ and feedback $m _ { 0 } .$
6: for $r = 1 , \ldots , R ,$ while development continues do
7: Generate $g _ { r }$ from $\{ \Phi _ { j } , E _ { j } \} ,   B ^ { t } ,   g _ { r - 1 }$ , and $m _ { r - 1 } .$
8: Execute $g _ { r }$ on $\mathcal { V } _ { \mathrm { d e v } } .$
9: Measure relations, contacts, clearance, joint-limit margins, and tracking errors to obtain $m _ { r } .$
10: Select $g ^ { t }$ by development admission.
Execute, verify, and render
11: ${ \mathcal { D } } \leftarrow \emptyset .$
12: for each scene $S _ { j }$ and variation $v \sim \mathcal { V }$ do
13: $( x , q , a ) \leftarrow g ^ { t } ( S _ { j } , v )$ in target physics.
14: if relations, physical constraints, independent replay, and trajectory filters pass then
15: Render $\begin{aligned} { o _ { t } = \mathcal { R } ( S ^ { t } , x _ { t } , c ^ { t } ( q _ { t } ) ) } \\ \end{aligned}$ for every camera and time step.
16: $\mathcal { D } \leftarrow \mathcal { D } \cup \{ ( o , q , a ) \}$
17: return $\mathcal { D } .$
</div>

The selected controller is reused across source scenes and variations in object placement, initial arm configuration, head pose, and table height. Each variation is executed and checked independently. Admission requires satisfaction of the relation contract and physical constraints, followed by reproduction of the outcome in an independent replay. Independent replay re-executes logged commands from reset under the same simulator, assets, and evaluator; independence refers to the execution state, not a second physics model. Trajectory filters additionally screen for missing or repeated grasps, state–action inconsistencies, insufficient arm clearance, and prolonged idle segments; the supplement defines the body-specific state distances and action tests. These checks screen execution validity and action-label consistency. Policy evaluation separately measures learned closed-loop behavior. Rendering converts the admitted traces into observations of the target workspace.

## 3.3 Rendering synchronized target observations

We construct a model of the target workspace from photographs, a walk-around video, and measured dimensions, then render admitted executions with Blender Cycles [2]. The model includes the table, task objects, surrounding geometry, materials, and lighting. Camera placement uses robot mount geometry, with orientation and unmeasured base poses fitted to table edges and robot silhouettes in reference images. The workspace is prepared once and reused across tasks and executions. A new task needs its template, object bindings, and source reconstruction; a new body needs its robot model, control interface, cameras, and controller development. Another workspace requires geometry, appearance, and camera fitting. This model connects target simulation to the policy’s deployment views.

At each time step, every view uses the admitted robot configuration and object poses. Head and wrist cameras follow the target kinematic chain, including torso motion, so changing actions and viewpoints remain tied to the same execution. Episode-wide lighting variation is shared across cameras and time. The resulting head/wrist observations, states, and action labels have synchronized target appearance and control interfaces.

## 4 Experiments

5

<!-- page 6 of 16 -->

Astribot S1

![Image block](doc:dffe698/tier:basic/page:6/block:2)

Figure 3 Interaction stages across embodiments. Each row shows six chronological frames of task execution on a real robot or a RoboTwin 2.0 target. Insets highlight object interactions.

## 4.1 Experimental setup

We separately evaluate checked controller execution, policies learned from generated data, and qualitative controller-development cases.

**Tasks and embodiments.** The real-source experiments transfer 150 dual-arm AgileX COBOT-Magic demonstrations to Franka and Astribot S1 in MuJoCo [35] and on hardware: 50 each for cup nesting, block stacking, and drawer opening–insertion–closure. This input count includes reconstruction failures; only admitted target demonstrations enter training. On RoboTwin 2.0 [7], we transfer from aloha-agilex to ARX-X5, Franka, UR5-WSG, and Piper on switch pressing, block handover, pot lifting, and bin emptying. Of 200 official source episodes (50 per task), 197 pass replay; source-expert recovery adds one, yielding 198

6

<!-- page 7 of 16 -->

![Chart block](doc:dffe698/tier:basic/page:7/block:1)

Figure 4 Cross-embodiment controller success on RoboTwin 2.0 (%). Each task–body pair uses 100 held-out seeds; means cover four tasks. RT: RoboTwin code generation. Source inputs and feedback differ between the compared workflows.

![Image block](doc:dffe698/tier:basic/page:7/block:3)

Figure 5 Qualitative controller-development cases. Selected traces without the contract and predicate feedback $\left( \mathrm { w } / \mathrm { o } \right.$ C), or additional mechanical reports $\left( \mathrm { w } / \mathrm { o } \mathrm { D } \right)$ , appear beside released successful references. Red boxes highlight object interactions.

7

<!-- page 8 of 16 -->

valid episodes. Source grasps and hand/object tracks provide interaction evidence. Both real targets have 7-DoF arms; Astribot S1 also articulates its waist and head.

**Target-body changes.** Astribot S1’s shoulders are approximately 30 cm apart, compared with 60 cm on the source, and about 40 cm higher above the table. Its grippers use six-joint linkages, and waist motion changes the arm and head-camera poses by about 13 cm during stacking. Franka provides a second dual-arm workspace and camera configuration, further changing reachability and inter-arm clearance.

**Workflow variants.** The real-source workflow uses reconstructed scenes and explicit relation contracts with event and holding-window checks. RoboTwin uses simulated scenes and the official task checker in place of these contracts. Both workflows generate target-specific actions and camera observations; the real-source study also exercises reconstruction and explicit temporal-relation checks.

**Controller generation.** We develop one reusable controller per task and body, selecting by development admission rate and favoring later revisions on ties. On RoboTwin, ReEmbody and RoboTwin code generation (RT) share GPT-6-Luna, the control API, and a budget of 12 rounds with 20 development layouts per round. Our RT baseline implementation receives task descriptions and success/error feedback; ReEmbody additionally receives source grasps and tracks, physical diagnostic reports, and kinematic previews for Handover and Bin development layouts. Development layouts are disjoint from evaluation; the supplement provides generation records.

**Policy training.** We fine-tune π<sub>0</sub>.5 [19] with 50-step action chunks. MuJoCo and real-hardware models use only ReEmbody data, one model per task and body predicting absolute joint targets at 30 Hz. RoboTwin uses one model per body and data source across four tasks, predicting relative end-effector poses and normalized gripper openings executed through target IK. We evaluate the final 20k-step checkpoints and directly transfer a policy trained on the 198 source episodes. ReEmbody and RT each use 174 demonstrations per task on Franka and 171 on UR5-WSG. ReEmbody trajectories additionally pass policy-interface IK replay, with affected controllers revised; RT trajectories are audited without filtering (supplement, IK-replay audit). ReEmbody uses 250 per task on ARX-X5 and Piper; the supplement gives RT counts and training details.

**Evaluation.** MuJoCo policies use online rendering and contract checks on 50 held-out scenes/task sampled from generation ranges. Real robots use 20 fixed placements/task, in the same order, without further training; intervention or an incomplete stage counts as failure. RoboTwin uses 100 shared held-out clean-setting seeds per task–body pair and the official checker; unstable scenes count as failures. Generated controllers and MimicGen-style transfer additionally require logged-command replay in a fresh environment, joint-limit excess ≤ 0.01 rad, robot–table penetration ≤ 1 cm, commanded joint speed $\leq 0 . 7 6 5   \mathrm { r a d / s } ,$ , and no inter-arm contact; target-body experts use only the official checker. No task-specific target demonstrations are collected.

Table 1 Simulated and real-robot success. MuJoCo: success (%) on 50 held-out scenes/task. Real: successes/20 placements/task. All: pooled success (%). Policies use only synthesized data; deployment requires no further training.

| Cups Body | Blocks | Drawer | All (%) |
| --- | --- | --- | --- |
| MuJoCo: success | (%) |  |  |
| 80 Astribot S1 | 82 | 90 | 84.0 |
| 84 Franka | 88 | 98 | 90.0 |
| Real robots: successes | 20 |  |  |
| 14/20 Astribot S1 | 15/20 | 18/20 | 78.3 |
| 16/20 Franka | 16/20 | 19/20 | 85.0 |

8

<!-- page 9 of 16 -->

## 4.2 Real-world results

Policies trained only on ReEmbody data complete 51 of 60 real trials on Franka and 47 of 60 on Astribot S1, achieving mean success rates of 85.0% and 78.3%, respectively (table 1). The drawer task reaches 19/20 on Franka and 18/20 on Astribot S1, with successful trials completing the full opening–insertion–closure sequence.

The policies complete containment, support, and articulated-object interactions from target-camera views (Fig. 3). Across the six task–body combinations, they complete 98 of 120 trials using data derived from the same source pool. Each policy executes body-specific joint commands from its own head and wrist observations. These deployments exercise the full perception–action interface and show that the generated data support closed-loop control across changes in kinematics, grippers, and camera motion.

Table 2 Policy success on RoboTwin 2.0 (%). Final 20k-step checkpoints; 100 held-out seeds per task–body pair. Source: direct source-policy transfer; RT: RoboTwin code generation. Bold marks the highest success for each task and body; unstable seeds count as failures.

| Task | A Source | RX-X5RT | Ours | Source | Franka RT | Ours | UR Source | 5-WSRT | G Ours | Source | Piper RT | Ours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| turn_switch | 36 | 76 | 60 | 11 | 42 | 65 | 1 | 55 | 53 | 1 | 61 | 68 |
| handover_block | 0 | 59 | 89 | 0 | 15 | 22 | 0 | 76 | 68 | 0 | 37 | 41 |
| lift_pot | 0 | 50 | 87 | 0 | 0 | 70 | 0 | 19 | 45 | 0 | 0 | 52 |
| dump_bin_bigbin | 6 | 0 | 34 | 0 | 17 | 28 | 0 | 25 | 43 | 0 | 0 | 4 |
| Mean | 10.5 | 46.3 | 67.5 | 2.8 | 18.5 | 46.3 | 0.3 | 43.8 | 52.3 | 0.3 | 24.5 | 41.3 |

## 4.3 Simulation results

**Cross-embodiment controllers.** We evaluate controller generation against RT, MimicGen-style trans fer [32], and target-body expert programs across 16 task–body combinations. Simulated sources isolate controller transfer from real-scene reconstruction. ReEmbody achieves 67.7% mean controller success, compared with 50.9% for RT, 32.3% for target-body experts, and 15.1% for MimicGen-style transfer (Fig. 4). It improves over RT by 16.8 percentage points and achieves higher success in 14 of the 16 combinations. These results compare the complete generation workflows defined in section 4.1, combining their respective inputs and revision feedback. On block handover, ReEmbody reaches 98% on Franka and 99% on UR5-WSG, while the corresponding target-body experts achieve 1% and 0%.

Across the eight Switch and Pot task–body combinations, the median first-round success is 17.5 of 20 development layouts for ReEmbody and 2.5 for RT. These are development results, separate from held-out evaluation.

**Learned policies.** In MuJoCo, policies trained only on ReEmbody data achieve 84.0% mean success on Astribot S1 and 90.0% on Franka (table 1). Across the 16 RoboTwin task–body combinations, ReEmbody policies achieve 51.8% mean success, compared with 33.3% for RT (table 2). The largest body-level improvement is on Franka, from RT’s 18.5% to 46.3%; ARX-X5 and Piper reach 67.5% and 41.3%. On UR5-WSG, ReEmbody achieves 52.3%, compared with RT’s 43.8%, a gain of 8.5 percentage points. The generated data yield higher mean policy success on all four bodies.

**From controller execution to policy learning.** Controller and policy measurements assess two stages of data reuse. For Franka handover, ReEmbody reaches 98% checked controller success and 22% learned-policy success. The controller acts on measured simulator state, while the policy predicts actions from target observations. We therefore evaluate both stages rather than using controller admission as a proxy for policy performance. The policy results assess the training data produced by each complete workflow, including the IK-replay and controller-revision procedures specified above and detailed in the supplement.

9

<!-- page 10 of 16 -->

## 4.4 Qualitative controller analysis

The w/o C condition removes both the relation contract and predicate feedback; w/o D withholds the additional mechanical reports while retaining physical admission checks. Both retain the task instruction, source evidence, online sensing, and control API. Complete task and physical criteria remain required at admission; incompatible native checks provide no admission claim. Fig. 5 compares selected traces with released successful references from different development histories.

**Task relations and execution order.** Without C, the Franka drawer controller omits opening and stops before block insertion. On Astribot S1, the cups controller lifts a cup by 99.5 mm but exhausts its planner-query budget before nesting. The references complete the required sequences. These cases illustrate omissions and planning stops relative to specified relations. Here, C supplies both the required relations and their predicate measurements during controller revision.

**Mechanical feasibility and diagnostics.** Without D, the Franka cups controller achieves nesting but exceeds a passive gripper joint limit by 32.8 mrad. On Astribot S1, the drawer controller reaches the handle, but its subsequent gripper-closing plan violates the joint-speed bound and is rejected. These cases distinguish semantic completion from physical admission: reaching the intended relation or interaction region still requires valid gripper and joint motion. The supplement provides further cases and records.

The two checks address complementary aspects of an interaction. C specifies what relations must hold and when, while D measures whether the target body can realize the attempted interaction within its physical bounds. For instance, nesting establishes the desired cup relation, yet the recorded joint-limit excess still prevents admission. Separate measurements identify the stage and physical quantity responsible for rejection.

**Reusing source experience.** Task-family contracts retain the required object relations and event order, while source replay records a concrete interaction strategy. The target controller develops commands for its own kinematics and grippers, and accepted executions are rendered from its camera mounts. This organization reuses source records and task templates across target bodies while allowing body-specific controller and workspace preparation (section 3.3). The supplement specifies the reused assets, preparation steps, data counts, and controller-development records.

## 5 Conclusion

We presented ReEmbody, a framework for carrying recorded robot experience across embodiments into real-world policy learning. It combines task-family relation contracts with replayed interaction evidence, develops target controllers through measured feedback, and renders synchronized observations paired with target action labels. The resulting data align execution, mechanics, and camera observations for the target body. Across three tasks on two differently configured real robots, policies trained only on these data achieve 78.3–85.0% mean success without further real-world training.

10

<!-- page 11 of 16 -->

## References

[1] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, et al. π0: A Vision-Language-Action Flow Model for General Robot Control. arXiv preprint arXiv:2410.24164, 2024.

[2] Blender Online Community. Blender – a 3D modelling and rendering package. [https://www.blender.org](https://www.blender.org), 2026.

[3] Guanxiong Chen, Qianjun Xia, Jiawei Peng, Heng Zhang, Pengyu Jing, Bole Ma, Justin Qian, Yixian Cheng, Ziyi Jiao, Bingyang Zhou, Yiduo Qu, Luoxin Ye, et al. Agentic Real2Sim: Physics-based World Modeling with Vision-Language Agents. arXiv preprint arXiv:2607.19190, 2026.

[4] Jason Chen, I-Chun Arthur Liu, Gaurav Sukhatme, and Daniel Seita. CRAFT: Video Diffusion for Bimanual Robot Data Generation. arXiv preprint arXiv:2604.03552, 2026.

[5] Lawrence Yunliang Chen, Kush Hari, Karthik Dharmarajan, Chenfeng Xu, Quan Vuong, and Ken Goldberg. Mirage: Cross-Embodiment Zero-Shot Policy Transfer with Cross-Painting. arXiv preprint arXiv:2402.19249, 2024.

[6] Lawrence Yunliang Chen, Chenfeng Xu, Karthik Dharmarajan, Muhammad Zubair Irshad, Richard Cheng, Kurt Keutzer, Masayoshi Tomizuka, Quan Vuong, and Ken Goldberg. RoVi-Aug: Robot and Viewpoint Augmentation for Cross-Embodiment Robot Learning. arXiv preprint arXiv:2409.03403, 2024.

[7] Tianxing Chen, Zanxin Chen, Baijun Chen, Zijian Cai, Yibin Liu, Zixuan Li, Qiwei Liang, Xianliang Lin, Yiheng Ge, Zhenyu Gu, Weiliang Deng, Yubin Guo, et al. RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation. arXiv preprint arXiv:2506.18088, 2025.

[8] Yi Chen, Yuying Ge, Weiliang Tang, Yizhuo Li, Yixiao Ge, Mingyu Ding, Ying Shan, and Xihui Liu. Moto: Latent Motion Token as the Bridging Language for Learning Robot Manipulation from Videos. In IEEE/CVF International Conference on Computer Vision, 2025.

[9] Open X-Embodiment Collaboration, Abby O’Neill, Abdul Rehman, Abhinav Gupta, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open X-Embodiment: Robotic Learning Datasets and RT-X Models. arXiv preprint arXiv:2310.08864, 2023.

[10] AgiBot World Contributors, Qingwen Bu, Jisong Cai, Li Chen, Xiuqi Cui, Yan Ding, Siyuan Feng, Shenyuan Gao, Xindong He, Xuan Hu, Xu Huang, Shu Jiang, et al. AgiBot World Colosseo: A Large-scale Manipulation Platform for Scalable and Intelligent Embodied Systems. arXiv preprint arXiv:2503.06669, 2025.

[11] Prithwish Dan, Kushal Kedia, Angela Chao, Edward Weiyi Duan, Maximus Adrian Pace, Wei-Chiu Ma, and Sanjiban Choudhury. X-Sim: Cross-Embodiment Learning via Real-to-Sim-to-Real. arXiv preprint arXiv:2505.07096, 2025.

[12] Ria Doshi, Homer Walke, Oier Mees, Sudeep Dasari, and Sergey Levine. Scaling Cross-Embodied Learning: One Policy for Manipulation, Navigation, Locomotion and Aviation. arXiv preprint arXiv:2408.11812, 2024.

[13] Yu Fang, Yue Yang, Xinghao Zhu, Kaiyuan Zheng, Gedas Bertasius, Daniel Szafir, and Mingyu Ding. ReBot: Scaling Robot Learning with Real-to-Sim-to-Real Robotic Video Synthesis. arXiv preprint arXiv:2503.14526, 2025.

[14] Caelan Garrett, Ajay Mandlekar, Bowen Wen, and Dieter Fox. SkillMimicGen: Automated Demonstration Generation for Efficient Skill Learning and Deployment. arXiv preprint arXiv:2410.18907, 2024.

[15] Xiaoshen Han, Junqiu Yu, Minghuan Liu, Yilun Chen, Xiaoyang Lyu, Yang Tian, Bolun Wang, Weinan Zhang, and Jiangmiao Pang. Re<sup>3</sup>Sim: Generating High-Fidelity Simulation Data via 3D-Photorealistic Real-to-Sim for Robotic Manipulation. arXiv preprint arXiv:2502.08645, 2025.

[16] Zihao He, Bo Ai, Tongzhou Mu, Yulin Liu, Weikang Wan, Jiawei Fu, Yilun Du, Henrik I. Christensen, and Hao Su. Scaling Cross-Embodiment World Models for Dexterous Manipulation. arXiv preprint arXiv:2511.01177, 2025.

[17] Cheng-Chun Hsu, Bowen Wen, Jie Xu, Yashraj Narang, Xiaolong Wang, Yuke Zhu, Joydeep Biswas, and Stan Birchfield. SPOT: SE(3) Pose Trajectory Diffusion for Object-Centric Manipulation. In IEEE International Conference on Robotics and Automation, 2025.

11

<!-- page 12 of 16 -->

[18] Huang Huang, Sriram Yenamandra, Arjun Majumdar, Elie Aljalbout, Tushar Nagarajan, Tsung-Yen Yang, Akshara Rai, Michael Rabbat, Li Fei-Fei, Jiajun Wu, Tingfan Wu, and Franziska Meier. Cross-Embodiment Robot Foundation World Models with Latent Actions. arXiv preprint arXiv:2610.10846, 2026.

[19] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Manuel Y. Galliker, Dibya Ghosh, et al. π0.5: a Vision-Language-Action Model with Open-World Generalization. arXiv preprint arXiv:2504.16054, 2025.

[20] Joel Jang, Seonghyeon Ye, Zongyu Lin, Jiannan Xiang, Johan Bjorck, Yu Fang, Fengyuan Hu, Spencer Huang, Kaushil Kundalia, Yen-Chen Lin, Loic Magne, Ajay Mandlekar, et al. DreamGen: Unlocking Generalization in Robot Learning through Video World Models. arXiv preprint arXiv:2505.12705, 2025.

[21] Zhenyu Jiang, Yuqi Xie, Kevin Lin, Zhenjia Xu, Weikang Wan, Ajay Mandlekar, Linxi Fan, and Yuke Zhu. DexMimicGen: Automated Data Generation for Bimanual Dexterous Manipulation via Imitation Learning. arXiv preprint arXiv:2410.24185, 2024.

[22] Nagasrikanth Kallakuri. Human Demonstrations as Post-Training Data for Any Robot Body: Retargeting the Object, Not the Hand. arXiv preprint arXiv:2610.20351, 2026.

[23] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, Peter David Fagan, Joey Hejna, et al. DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset. arXiv preprint arXiv:2403.12945, 2024.

[24] Marion Lepert, Ria Doshi, and Jeannette Bohg. Shadow: Leveraging Segmentation Masks for Cross-Embodiment Policy Transfer. arXiv preprint arXiv:2503.00774, 2025.

[25] Kailin Li, Puhao Li, Tengyu Liu, Yuyang Li, and Siyuan Huang. ManipTrans: Efficient Dexterous Bimanual Manipulation Transfer via Residual Learning. arXiv preprint arXiv:2503.21860, 2025.

[26] Yihan Li, Yating Feng, Shengjiu Sun, Jianing Chen, Hao Ren, Bowen Yang, Weisheng Xu, Qiwei Wu, Hui Cheng, and Renjing Xu. Agentic RSR: Real-to-Sim-to-Real through Scene Reconstruction and Execution-Grounded Robot Policies. arXiv preprint arXiv:2610.10479, 2026.

[27] Jiacheng Liu, Pengxiang Ding, Qihang Zhou, Yuxuan Wu, Da Huang, Zimian Peng, Wei Xiao, Weinan Zhang, Lixin Yang, Cewu Lu, and Donglin Wang. TrajBooster: Boosting Humanoid Whole-Body Manipulation via Trajectory-Centric Learning. arXiv preprint arXiv:2509.11839, 2025.

[28] Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, and Jun Zhu. RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation. arXiv preprint arXiv:2410.07864, 2024.

[29] Yecheng Jason Ma, William Liang, Guanzhi Wang, De-An Huang, Osbert Bastani, Dinesh Jayaraman, Yuke Zhu, Linxi Fan, and Anima Anandkumar. Eureka: Human-Level Reward Design via Coding Large Language Models. arXiv preprint arXiv:2310.12931, 2023.

[30] Abhiram Maddukuri, Zhenyu Jiang, Lawrence Yunliang Chen, Soroush Nasiriany, Yuqi Xie, Yu Fang, Wenqi Huang, Zu Wang, Zhenjia Xu, Nikita Chernyadev, Scott Reed, Ken Goldberg, et al. Sim-and-Real Co-Training: A Simple Recipe for Vision-Based Robotic Manipulation. arXiv preprint arXiv:2503.24361, 2025.

[31] Zhao Mandi, Yifan Hou, Dieter Fox, Yashraj Narang, Ajay Mandlekar, and Shuran Song. DexMachina: Functional Retargeting for Bimanual Dexterous Manipulation. In International Conference on Machine Learning, 2026.

[32] Ajay Mandlekar, Soroush Nasiriany, Bowen Wen, Iretiayo Akinola, Yashraj Narang, Linxi Fan, Yuke Zhu, and Dieter Fox. MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations. arXiv preprint arXiv:2310.17596, 2023.

[33] Chaoyi Pan, Changhao Wang, Haozhi Qi, Julen Urain, Zixi Liu, Homanga Bharadhwaj, Akash Sharma, Tingfan Wu, Guanya Shi, Jitendra Malik, and Francois Hogan. SPIDER: Scalable Physics-Informed Dexterous Retargeting. arXiv preprint arXiv:2511.09484, 2025.

[34] Yang Tian, Yuyin Yang, Yiman Xie, Zetao Cai, Xu Shi, Ning Gao, Hangxu Liu, Xuekun Jiang, Zherui Qiu, Feng Yuan, Yaping Li, Ping Wang, et al. InternData-A1: Pioneering High-Fidelity Synthetic Data for Pre-training Generalist Policy. arXiv preprint arXiv:2511.16651, 2025.

[35] Emanuel Todorov, Tom Erez, and Yuval Tassa. MuJoCo: A physics engine for model-based control. In IEEE/RSJ International Conference on Intelligent Robots and Systems, pages 5026–5033, 2012.

12

<!-- page 13 of 16 -->

[36] Marcel Torne, Anthony Simeonov, Zechu Li, April Chan, Tao Chen, Abhishek Gupta, and Pulkit Agrawal. Reconciling Reality through Simulation: A Real-to-Sim-to-Real Approach for Robust Manipulation. arXiv preprint arXiv:2403.03949, 2024.

[37] Lirui Wang, Yiyang Ling, Zhecheng Yuan, Mohit Shridhar, Chen Bao, Yuzhe Qin, Bailin Wang, Huazhe Xu, and Xiaolong Wang. GenSim: Generating Robotic Simulation Tasks via Large Language Models. arXiv preprint arXiv:2310.01361, 2023.

[38] Lirui Wang, Xinlei Chen, Jialiang Zhao, and Kaiming He. Scaling Proprioceptive-Visual Learning with Heterogeneous Pre-trained Transformers. arXiv preprint arXiv:2409.20537, 2024.

[39] Yiqi Wang, Mrinal Verghese, and Jeff Schneider. Latent Policy Steering with Embodiment-Agnostic Pretrained World Models. arXiv preprint arXiv:2507.13340, 2025.

[40] Yiqi Wang, Mrinal Verghese, and Jeff Schneider. Latent Policy Steering: An Efficient and Flexible Framework for Cross-Embodiment Transfer. arXiv preprint arXiv:2609.22521, 2026.

[41] Youhui Wang, Yunzhu Li, Li Fei-Fei, Jiajun Wu, and Huang Huang. DexAgent: An Agentic Human2Sim2Robot Framework for Dexterous Manipulation with Self-Evolving Tool Library. arXiv preprint arXiv:2609.35318, 2026.

[42] Zehao Wang, Fabien Despinoy, Sergey Zakharov, Tinne Tuytelaars, and Rahaf Aljundi. DemoBridge: A Simulationin-the-Loop Toolkit for Single-View Human Demonstration Retargeting. arXiv preprint arXiv:2607.09519, 2026.

[43] Tong Wu, Shoujie Li, Junhao Gong, Changqing Guo, Xingting Li, Shilong Mu, and Wenbo Ding. CEI: A Unified Interface for Cross-Embodiment Visuomotor Policy Learning in 3D Space. arXiv preprint arXiv:2601.09163, 2026.

[44] Zhiqian Xia, Lianyang Ma, Haifeng Xia, Siyu Xia, Wei Wang, and Xiaochun Cao. Action Intent as a Bridge: Transferring Manipulation Knowledge from Human-Centric Videos to Robots. arXiv preprint arXiv:2611.04522, 2026.

[45] Mengda Xu, Zhenjia Xu, Yinghao Xu, Cheng Chi, Gordon Wetzstein, Manuela Veloso, and Shuran Song. Flow as the Cross-Domain Manipulation Interface. In Conference on Robot Learning, 2024.

[46] Zhengrong Xue, Shuying Deng, Zhenyang Chen, Yixuan Wang, Zhecheng Yuan, and Huazhe Xu. DemoGen: Synthetic Demonstration Generation for Data-Efficient Visuomotor Policy Learning. arXiv preprint arXiv:2502.16932, 2025.

[47] Jonathan Yang, Chelsea Finn, and Dorsa Sadigh. Data Analogies Enable Efficient Cross-Embodiment Transfer. arXiv preprint arXiv:2603.06450, 2026.

[48] Justin Yu, Letian Fu, Huang Huang, Karim El-Refai, Rares Andrei Ambrus, Richard Cheng, Muhammad Zubair Irshad, and Ken Goldberg. Real2Render2Real: Scaling Robot Data Without Dynamics Simulation or Robot Hardware. arXiv preprint arXiv:2505.09601, 2025.

[49] Jiawei Zhang, Chang Liu, Litao Deng, Tao Zhang, and Qin Jin. AutoRSR: Automated Real-to-Sim-to-Real Data Generation for Scalable Robot Learning. arXiv preprint arXiv:2610.20336, 2026.

[50] Kewei Zhang, Juncheng Ma, Guodong Lv, Duomin Wang, Feixiang Ruan, Ruiyang Si, Chuanrui Zhang, Yuxuan Chen, Hao Chen, Yichen Liu, Yintianrun Zhang, Yufan Deng, Enze Xie, and Daquan Zhou. PyRUA-DataFarm: LLM Agent as a Cost-Efficient Teleoperator for Real-Ready Robot Data. arXiv preprint arXiv:2611.05320, 2026.

[51] Xingyu Zhang, Yingchao Li, Peizheng Guo, Jie Hu, Changwen Zheng, and Wenwen Qiang. Cross-Embodiment Causal Transfer from Human Videos to Robot Manipulation. arXiv preprint arXiv:2610.21798, 2026.

[52] Yuhong Zhang, Zihan Gao, Shengpeng Li, Ling-Hao Chen, Kaisheng Liu, Runqing Cheng, Xiao Lin, Junjia Liu, Zhuoheng Li, Jingyi Feng, Ziyan He, Jintian Lin, et al. RoboWheel: A Data Engine from Real-World Human Demonstrations for Cross-Embodiment Robotic Learning. arXiv preprint arXiv:2512.02729, 2025.

[53] Yujie Zhao, Hongwei Fan, Di Chen, Shengcong Chen, Liliang Chen, Xiaoqi Li, Guanghui Ren, and Hao Dong. Real2Edit2Real: Generating Robotic Demonstrations via a 3D Control Interface. arXiv preprint arXiv:2512.19402, 2025.

[54] Jinliang Zheng, Jianxiong Li, Zhihao Wang, Dongxiu Liu, Xirui Kang, Yuchun Feng, Yinan Zheng, Jiayin Zou, Yilun Chen, Jia Zeng, Ya-Qin Zhang, Jiangmiao Pang, et al. X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model. arXiv preprint arXiv:2510.10274, 2025.

13

<!-- page 14 of 16 -->

## Implementation and evaluation details

**Task contracts.** Each real-source task begins with 50 recorded COBOT-Magic demonstrations, including reconstruction failures. Task-family templates encode the required predicates, tolerances, event order, and holding windows; reconstruction grounds object roles, and replay contributes source actions, contacts, object motion, and timing. Table S1 specifies the frozen evaluator shared by Franka and Astribot S1. Cups and Blocks assign the base to the left hand and the upper object to the right; nine cup sources instead use one arm for both grasps. Target controllers choose grasp placement, approach, and motion under these bindings. Drawer predicates specify opening, insertion, and closure, with controller-defined arm assignment.

**Physical admission and replay.** MuJoCo allows at most 3 mm robot–table penetration and 2 mrad hinge/2 mm slide limit excess, without solver warnings. Astribot S1 additionally bounds waist/gripper coupling residuals by 1/2 mrad. Franka bounds measured arm speed by 2 rad/s and target tracking error by 0.3 rad. Filters reject missing required grasps or repeated object grasps, inter-arm clearance below 2 cm, and command-idle segments longer than 1 s. Independent replay resets physics and executes the stored commands: Franka checks identical state/con tact digests; Astribot S1 checks exact rollout arrays and every-step constraint traces.

**State–action consistency.** At 30 Hz, Franka compares frames more than 1 s apart with arm differences below 0.05 rad, gripper-width differences below 5 mm, and free-object coordinate differences below 1 cm. It rejects opposing command-minus-state residuals with norms above 0.004 rad and cosine below −0.5. Idle spans have every action-coordinate change below $1 0 ^ { - 4 }$ for over 1 s. Astribot S1 compares exported 32-joint states at least 0.5 s apart: if every coordinate differs by at most 0.5◦, a following 1 s action-chunk difference above 5◦is rejected.

**Controller selection.** Controllers are selected by development admission, favoring later revisions on ties. Historical released development ends when all variations pass or revision stops; RoboTwin stops after three non-improving rounds or 12 rounds.

**Policy interfaces and rendering.** All policies use 50-step action chunks. Real-source models are

task- and body-specific and predict absolute joint targets at 30 Hz. RoboTwin uses one four-task model per body and data source, predicts chunk-relative end-effector poses and normalized gripper opening, and executes through target IK. Source-policy transfer receives target head/wrist RGB and measured poses; world-frame translation offsets are added to query-time poses and relative rotations left-multiply reference orientations. Opening is clipped to [0, 1] and mapped to target gripper limits and couplings; up to 50 commands execute per query, with 15 simulator steps per command. Admitted episodes use three synchronized 224 × 224 views at 30 fps, target-mounted cameras, and episode-wide lighting variation; existing robot, object, and workspace assets are reused.

**Head-view alignment.** Workspace fitting improves head-view agreement on both target bodies (Table S2). Each pair uses the same real reference, camera pose, resolution, and scoring region. Fitting refines Astribot S1 workspace geometry and appearance and Franka materials and exposure. Franka scores the robot-masked workspace and Astribot S1 the full frame, using LPIPS-Alex at width 320 and luminance SSIM at the reference resolution.

**Evaluation.** Real policies share 20 marked placements per task; intervention or an incomplete stage is failure. The 19 successful Franka drawer evaluations complete all stages autonomously. MuJoCo uses 50 held-out scenes/task; RoboTwin uses seeds 100000–100099 and the official checker, retaining unstable seeds as failures. Reported RoboTwin policies use the final 20k-step checkpoint.

## B Reported RoboTwin comparison

**Inputs and generation.** The simulated source is aloha-agilex; targets are ARX-X5, Franka, UR5- WSG, and Piper. Of 200 source episodes (50/task), replay and one expert recovery retain 198. The compared workflows share GPT-6-Luna, robot API, scene setup, checker code, 20 development layouts/round, and a 12-round cap. The task-conditioned RT implementation and source-conditioned ReEmbody workflow follow the input and feedback settings in the main paper. The benchmark uses the official RoboTwin task checker.

**Admission and policy data.** Controllers pass task checking and independent command replay, jointlimit excess $\leq   0 . 0 1$ rad, table penetration ≤ 1 cm,

14

<!-- page 15 of 16 -->

Table S1 Real-source task contracts. Final relations use the last 0.2 s; stability and release use the last 1 s.

| Task | Relations and thresholds | Interaction events |
| --- | --- | --- |
| Cups | Base inside target region (2 mm horizontal tolerance); Each cup lifts $\mathrm { t i l t } \leq$ nesting radial tolerance 6 mm, depth ≥ 15 mm, $1 5 ^ { \circ } ,$ $\leq 0 . 5 \mathrm { m m }$ , floor penetration | $\geq ~ 2 5$ mm with assigned-hand contact. Base placement with table contact precedes qualifying nested contact. |
| Blocks | Base inside target region (2 mm tolerance); upper center Each block lifts $\geq$ 5 mm inside base footprint; upper bottom within contact. Base placement with table contact 5 mm of base top. | $\geq 2 5$ mm with assigned-hand precedes qualifying upper-base support contact. |
| Drawer | Block initially outside and finally inside; horizontal tol- Opening reaches 0.8 before first outside-to- $4 / 3$ erance 2 mm, lower/upper vertical allowances $\leq 0 . 1$ final normalized opening | $\geq 0 . 8$ mm; inside transition and remains at insertion; $0 . 2 \mathrm { s } .$ closure held for final |
| All | Required support contact in ≥ 80% of final 0.2 s; posi- Both hands release task objects throughout final $\leq 3$ tional range norm mm over final 1 s. | 1 s. |

Table S2 Head-view agreement before and after workspace fitting. Both settings use the same real reference for each robot.

<table><tr><td>Robot</td><td>Setting</td><td>LPIPS↓</td><td>SSIM↑</td></tr><tr><td rowspan="2">Franka</td><td>Initial</td><td>0.474</td><td>0.598</td></tr><tr><td>Fitted</td><td>0.379</td><td>0.750</td></tr><tr><td rowspan="2">Astribot S1</td><td>Initial</td><td>0.495</td><td>0.638</td></tr><tr><td>Fitted</td><td>0.428</td><td>0.663</td></tr></table>

Table S3 Historical RT data audit. IK-passing / training episodes; all episodes entered training.

| Task | Franka | UR5-WSG |
| --- | --- | --- |
| Switch | 158/174 | 171/171 |
| Handover | 165/174 | 163/171 |
| Pot | 174/174 | 171/171 |
| Bin | 163/174 | 171/171 |
| All | 660/696 | 676/684 |

commanded speed $\leq 0 . 7 6 5   \mathrm { r a d / s } ,$ no inter-arm contact, and one grasp per hand and object. Target experts use only the official checker. Policy-interface IK replay additionally requires arm tracking within 3 cm and $1 0 ^ { \circ }$ at every frame. This check followed initial policy results; five ReEmbody cells received further counted revisions, and RT controllers were reselected at the updated round counts. ReEmbody filters IK failures; historical RT retains them (Table S3). The reported controller comparison excludes this IK check.

**Training-data output.** Reported ReEmbody/RT training sets contain 174 episodes/task on Franka and 171 on UR5-WSG. Within the reported generation budget, the configured RT pipeline sup-

plies 250/250/250/0 usable training episodes on ARX-X5 and $2 5 0 / 2 5 0 / 1 / 0$ on Piper, in Switch/Han dover/Pot/Bin order; ReEmbody supplies 250 per task on both bodies. Zeros denote tasks for which this RT pipeline produced no usable training episodes. Production uses 450 layouts/task (432 for Bin). Unstable Bin scenes remain in the denominator. These historical results compare complete workflows; Sec tion D reports the selected-controller comparison with shared feedback and filters.

## C Additional controller-development cases

**Additional cases.** Supplementary cases cover Cups, Blocks, and Drawer on Franka and Astribot S1. Removing C withholds the contract and predicate feedback; removing D withholds additional mechanical reports while retaining admission checks. Component-removal traces appear beside released reference executions, following the main paper’s qualitative case format. The panels highlight task progression and physical constraint violations; the selected-controller replay ablations follow in Section D.

**Observed failures.** Franka w/o C Drawer omits opening and stops before insertion; its stacking traces infer ordering but stop during planning. S1 $\mathrm { w / o }$ C Cups lifts 99.5 mm before exhausting its planner budget. Franka $\mathrm { w / o }$ D Cups achieves nesting but exceeds a passive gripper limit by 32.8 mrad; S1 Drawer reaches the handle but its closing plan violates the joint-speed bound.

**Case visualization.** Images reuse recorded states and existing assets; Franka Drawer is rerendered from its recorded state through the original head camera.

15

<!-- page 16 of 16 -->

![Image block](doc:dffe698/tier:basic/page:16/block:1)

![Image block](doc:dffe698/tier:basic/page:16/block:2)

Figure S1 Additional component cases on Franka (left) and S1 (right). C: relation contract; D: physical diagnostics. Removal traces are paired with released successful references. Time is simulation time; r is the generation slot.

## D Selected-controller replay ablations

**Shared protocol.** Conditions share GPT-6-Luna, static scenes/source conventions, task specifications, target API, diagnostics, observations, previews, and admission/replay checks. Pot uses one 12-slot his tory per condition; Blocks uses five, with 20 common development layouts per slot and errors consuming slots. Select by development admission, favoring later revisions then lower history indices on ties. Each pair shares 100 held-out layouts and 450 Pot or 500 Blocks production layouts, disjoint from development. Policies use 150 jointly admitted layouts in frozen order, identical initialization, and final 20k-step checkpoints, evaluated on 100 common layouts.

Table S4 Franka Pot replay ablation. T/A: task/admission (%). Policy: success (%).

| Condition | (%) T/A | N Production | Policy (%) |
| --- | --- | --- | --- |
| RT+ | 28 28 | 150 249/450 | 0 |
| Full | 63 63 | 435/450 150 | 46 |

Fair RoboTwin comparison. With shared diagnostics, previews, and filters, Full improves Pot admission from 28% to 63% (Table S4). Using matched 150-episode datasets, its policy achieves 46% versus 0% for RT+.

Table S5 Franka Blocks replay ablation. T/A: task/full admission on 100 held-out layouts. Policy: physicalsuccess mean ± SD (%).

<table><tr><td colspan="2">Condition T/A (%) Production</td><td>N</td><td>Policy (%)  $mean  \pm \dot{ SD }$ </td></tr><tr><td>Full</td><td>91 / 75 406/500</td><td>150</td><td> $\mathbf { 2 1 . 3 \pm 8 . 1 }$ </td></tr><tr><td>Without</td><td>89  / 57 307/500</td><td>150</td><td> $\mu \in [ 4 . 6 , 5 . 4 ]$   $\mathrm { S D } \in \dot { [ } 0 . 5 , 1 . \dot { 2 } ]$ </td></tr></table>

**Real-source dynamic-replay ablation.** For real COBOT-Magic Blocks transfer to dual-arm Franka, Full receives the dynamic execution packet from four source episodes (0/17/32/49; 53 anchor frames); Without omits the packet and replay access. Full improves held-out admission by 18 percentage points and production yield by 19.8 points, with higher policy success from matched training sets (Table S5).

16