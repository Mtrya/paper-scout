<!-- page 1 of 17 -->

arXiv:2612.05284v1 [cs.RO] 3 Dec 2026

# Robots Should Not Start Over

**Zeyu Lou**<sup>1,2</sup> **Yanhong Zeng**<sup>2</sup> **Shaohan Yu**<sup>1</sup> **Yong Wang**<sup>2,3</sup> **Ken Li**<sup>1</sup> **Jiazhe Wei**<sup>1</sup> **Wende Tan**<sup>4</sup> **Yujun Shen**<sup>2</sup> **Yukang Cao**<sup>5</sup> **Chenyang Si**<sup>1†</sup>

<sup>1</sup>Nanjing University <sup>2</sup>Ant Group <sup>3</sup>Zhejiang University

<sup>4</sup>Imperial College London <sup>5</sup>Nanyang Technological University

[zeyu.lou.mail@gmail.com](mailto:zeyu.lou.mail@gmail.com) [chenyang.si@nju.edu.cn](mailto:chenyang.si@nju.edu.cn)

[https://robbyant-research.github.io/Agentic-SnowBall/](https://robbyant-research.github.io/Agentic-SnowBall/)

![Image block](doc:8509033/tier:basic/page:1/block:8)

![Image block](doc:8509033/tier:basic/page:1/block:9)

Figure 1. Overview of SNOWBALL . Our method applies a frozen VLM to control robots through an action-native harness, collecting experience from executed actions and observed outcomes. The upper panels illustrate direct control and the scope of experience, covering how motion affects perception and tool use, and how object interactions influence later steps. The lower panel shows how raw evidence becomes conditional cases and reusable knowledge, retaining applicability conditions and supporting sources. This memory guides future actions and evolves through new feedback, allowing robots to build on past attempts.

## Abstract

A new task episode is not always a new problem. Past attempts may already hold the key to the robot’s next success. Successes offer strategies to build on; failures, lessons to carry forward. Carrying these experiences into similar tasks lets the robot build on what came before, instead of starting over. We present SNOWBALL , a framework that turns past robot executions into reusable experience for a frozen vision-language model (VLM). A memory agent first turns execution records into conditional cases and reusable knowledge, supplying the VLM with applicability conditions and supporting evidence. Using this context, the VLM de termines how past experience applies to the current scene

and takes new measurements where needed to adapt its ac tions. Feedback from these actions then informs the memory agent’s revisions, closing a recursive loop in which experience guides execution and execution refines experience. Evaluations in simulation and on real robots demonstrate the value of carrying experience forward: SNOWBALL achieves an average success rate of 56.50% on RoboDojo, while fixed libraries raise task-averaged success on held-out settings from 27.3% to 35.5%. Further evaluations show fewer control decisions in later successful Franka trials and reuse across tasks and embodiments. Together, these results show why robots should not start over with every new task.

1

<!-- page 2 of 17 -->

## 1. Introduction

A robot execution produces more than a task outcome. It provides evidence about how actions unfold under specific conditions. Object pose, robot configuration, and action state shape the interaction, while observed responses reveal how the robot and objects actually move. Connecting these conditions, actions, and responses gives later decisions a concrete basis: the robot can examine what happened before and judge whether similar behavior can be expected now. Preserving this evidence allows deployment to become a process of building experience. Each new attempt can draw on earlier interactions while adding evidence that refines their interpretation.

Vision-language models (VLMs) offer a promising foundation for putting this experience to use. Their visual understanding and spatial reasoning help VLMs characterize a scene at multiple scales, from object parts and spatial re lations to visually grounded task steps [33, 34]. Together, these conditions support experience reuse: broader patterns help identify relevant cases, while finer details guide action adaptation. Recent systems bring VLMs into the robot control loop to select actions from ongoing observations [41] or revise proposed actions using predicted outcomes [10].

The next challenge is to make this feedback useful beyond current execution. Persistent memory provides a starting point by retaining interaction experience [40]. However, accumulating interaction experience does not by itself establish which parts of that experience apply under new conditions. A previously successful action may produce a different outcome when grasp configuration, contact geometry, or task context changes. Without accounting for these dependencies, memory reuse can introduce inappropriate actions into subsequent tasks.

Our insight is to couple experience reuse and refinement through explicit applicability conditions. Comparing these conditions with the current situation helps the model determine how a retrieved knowledge entry should guide its actions. Feedback from executing these actions can also reveal where the entry applies or requires revision, allowing the memory agent to refine its content and applicability conditions. As the revised entry guides further attempts, their outcomes provide new evidence for refinement, making experience reuse a recursive process.

Building upon this insight, we present SNOWBALL , an action-native harness that integrates conditional experience reuse and recursive refinement around a frozen execution VLM. A memory agent interprets execution records as conditional cases, preserving the actions, observed responses, and context of each interaction. It distills reusable knowledge with explicit applicability conditions and links to supporting evidence, giving the execution VLM a basis for judging its relevance. To use a retrieved entry, the VLM compares its conditions with the current situation, requests measurements

where needed, and adapts its actions accordingly. Feedback from checked execution returns to the memory agent, where it supports revision of the entry’s content and applicability conditions while preserving counterevidence. As revised knowledge guides subsequent attempts, new outcomes provide further evidence for refinement, closing the recursive loop between memory and execution.

We evaluate SNOWBALL in simulation and on real robots. On four RoboDojo tasks, libraries built from 20 settings per task and seed carry experience to held-out settings of the same tasks. Task-averaged success on these settings is 35.5% with the built libraries and 27.3% with empty libraries. A fixed library built on Piper also raises produce-sorting success from 11/20 to 14/20 on UR and from 7/20 to 9/20 on ARX. Experience can also keep a task moving when a planned motion is infeasible. In Stack Blocks by Language, the planner rejects two paths to the stack. The VLM draws on a recovery observed in Stack Blocks. It sets the block on the table, picks it up with the other arm, and completes the stack (Fig. 4A).

In summary, our contributions are threefold:

• We introduce SNOWBALL , an action-native harness that integrates experience reuse and recursive memory refinement around a frozen execution VLM.

• We develop a memory agent that organizes execution evidence into conditional cases and reusable knowledge, pre-serving applicability conditions and supporting sources to guide action adaptation and subsequent revision.

• We evaluate SNOWBALL in simulation and on real robots, comparing library conditions and examining experience reuse across scenes, tasks, and embodiments.

## 2. Related Work

**General-purpose models as robot controllers.** Language and vision–language models generate control programs [11, 24], select visual actions [28], or construct spatial and compositional representations [13, 15, 17, 34]. MOKA grounds actions through marked grasp and functional points and reuses its own successful executions as in-context examples [9]. VLMPC combines action-conditioned video prediction with VLM-guided model predictive control [45]. Programs can compose numerical motion with feedback: PyRUA-Lean combines checked primitives in code cells and requests observations selectively [31]. Show-Harness exposes view-relative translations and rotations with adjustable chunking [6], while Auriga admits numerical multi-stage motions after trajectory preview [35].

**Improving skills and harnesses.** ASPIRE accumulates skills combining applicability conditions, failure modes, and repair guidance with optional code [26]; EmbodiedEvo retains skills and lessons [23]. Practice can also produce compiled programs [14] or tested tools [12]. FCGraft reuses validated functions and their cached key–value states to com-

2

<!-- page 3 of 17 -->

pose and locally repair code policies [8]. Other methods revise skills, context-building code, or whole harnesses under acceptance rules [36, 38, 39]. Some systems couple these changes with policy learning [27, 37].

**Physical experience memory.** Reflexion reuses verbal reflections across trials of the same task [30], while ExpeL extracts insights from training-task experience for subsequent tasks [44]. Robot planners also use execution feedback for replanning and failure explanation [16, 25]. RAM retrieves affordances from a demonstration memory and transfers them to the current scene across objects, environments, and embodiments [20]. RoboMemory combines temporal, spatial, semantic, and episodic memories for planning, revises long-term entries, and reuses experience across real-robot attempts through a trained low-level executor [21]. PhysMem organizes physical experiences, hypotheses, and principles with supporting and opposing evidence, allowing active hy potheses and verified principles to inform reasoning [22]. RoboHarn-Evo maintains task and action knowledge with applicability conditions, source executions, and versioned evidence [1]. LEXP updates lessons with conditions, provenance, and limits during interaction and reuses them across attempts; its experience module supplies feedback to an actor issuing absolute Cartesian commands [42]. SNOWBALL also preserves conditions and evidence, while giving the execution VLM direct access to conditional cases, reusable knowledge, and episode history. These sources can include numerical references with explicit applicability conditions. The memory agent reviews source evidence when the execution VLM requests comparison or reinterpretation.

**Trained policies and corrections.** Visuomotor and VLA policies learn actions from robot data [2, 3, 7, 19]. MemER learns to retain task-relevant visual keyframes from the ongoing episode for a hierarchical VLM/VLA controller [32]. Dejavu first trains a residual feedback network with reinforcement learning, then grows a bank of successful executions at deployment while keeping the base VLA frozen [40]. Harness VLA wraps a frozen VLA as a contact primitive steered by a memory-guided planner [43]. In SNOWBALL , the frozen execution VLM selects end-effector commands and observation boundaries directly, using experience to adapt subsequent decisions.

## 3. Method

As illustrated in Figs. 1 and 2, SNOWBALL enables a frozen VLM to perform manipulation tasks by reusing past experience and refining it through new interactions. Given a task instruction and current observations, we first connect the VLM to an action-native interface that provides measurements, checks motion commands before execution, and records the resulting observations (Sec. 3.1). A memory agent then interprets these records as conditional cases and distills reusable knowledge with applicability conditions and

supporting evidence (Sec. 3.2). During subsequent decisions, the VLM retrieves relevant experience and compares its conditions with the current situation to guide measurements and adapt actions (Sec. 3.3). Feedback from these actions returns to the memory agent for review and revision, making the updated experience available to further attempts and closing the recursive loop (Sec. 3.4).

## 3.1. Action-native control and execution records

SNOWBALL uses a frozen VLM to control the robot through numerical action commands. Given a task instruction and observations, the execution VLM selects end-effector pose targets and gripper commands. The host uses the robot’s kinematic model and motion planner to convert the targets into joint commands. After execution, images and measured robot states return to the VLM as feedback for its next decision.

These operations share a structured request format. At step i, it selects a request based on the task instruction ℓ, current observations and measured robot state $x _ { i } = ( o _ { i } , s _ { i } )$ interaction history $h _ { i } ,$ and supplied experience $m _ { i } \colon$

$$
u _ { i } = ( \kappa _ { i } , p _ { i } ) \sim \pi _ { \theta } ( \cdot \mid \ell , x _ { i } , h _ { i } , m _ { i } ) ,\tag{1}
$$

where $\kappa _ { i }$ specifies the operation and $p _ { i }$ its arguments. The model parameters θ remain fixed across episodes.

**Perception and geometric measurement.** Alongside motion commands, the interface provides tools for geometric measurement and memory access. The VLM uses camera images and measured robot states to interpret the spatial configuration. With calibrated RGB-D input, the VLM can also query the 3D positions of selected image points in world and robot reference frames. These surface samples help determine motion targets, such as the position and orientation of a grasp. Note that the measurement requests can obtain this information without moving the robot.

**Single moves and staged motion plans.** The execution VLM chooses between a single bounded move and a staged motion plan (Fig. 2A). A move\_eef request executes a single move and returns feedback at its endpoint. For a staged motion plan, the VLM supplies a sequence of targets and specifies where it needs new observations using plan\_motion. The host caches the resulting joint commands and returns a preview of the motion and gripper events. After reviewing the preview, the VLM uses execute\_plan to approve execution up to the next observation boundary. It then uses the returned feedback to decide whether to continue or adjust the plan.

Both modes follow the same execution and recording process. Before each move or continuation, the host checks the robot’s measured starting state and configured motion constraints. A failed check or tracking anomaly returns control

3

<!-- page 4 of 17 -->

![Image block](doc:8509033/tier:basic/page:4/block:1)

Figure 2. SNOWBALL execution and experience management. (A) A single move returns feedback at its endpoint. For a staged motion plan, the execution VLM reviews the preview and approves motion up to the next observation boundary. The grasp-and-lift overlay illustrates the preview. (B) The gripper opens with slot entry unconfirmed. The slice tilts outward and is later seen outside the toaster. The memory agent links the conditional case as support for checking the lower edge before release. Dotted branches show alternatives for conflicting or insufficient evidence. (C) In Make Toast, the memory agent selects experience for the context prefix, reviews lever contact on request, and consolidates task-level knowledge after the trace closes.

to the VLM for recovery. After execution, the host returns images, measured state, and an execution receipt identifying the commands that ran. Linking the original request and receipt to the before-and-after observations preserves what was attempted and what happened. The memory agent uses these records to interpret the physical response.

## 3.2. Experience Representation

The records produced during execution connect each requested action to its observed outcome. The memory agent interprets these records to identify what can inform the later decision. Specifically, we organize the resulting library as $\mathcal { L } = ( \mathcal { E } , \mathcal { C } , \mathcal { K } )$ , containing raw evidence, conditional cases, and reusable knowledge. Raw evidence E preserves execution records and public configuration. A case in C describes a particular interaction or measurement, retaining the con-

ditions judged relevant, the action and response, and any unresolved details. Each case links to its original records so the execution VLM can inspect the observations behind that interpretation.

The memory agent draws on these records to derive reusable knowledge that answers recurring control questions. Each knowledge entry in K describes a physical relation or procedure, states its applicability conditions, and links to supporting evidence. One entry can describe where a held marker’s tip lies relative to the end effector, helping the VLM position the tip for writing. Another can identify a grasp that keeps an object’s opening accessible for a later insertion. An optional episode outline records the execution VLM’s interpretation of dependencies across steps and links them to spans of the execution trace. For example, it can point to how a handover sets the orientation for insertion. These

4

<!-- page 5 of 17 -->

links help the memory agent locate evidence for reusable knowledge about the task as a whole. During reuse, the VLM can inspect supporting cases and source records to assess whether an entry applies to the current situation.

## 3.3. Conditional Experience Reuse

Experience becomes useful when it addresses a decision the VLM needs to make. Before an episode begins, the memory agent selects relevant context using the task instruction and public configuration. It may also consolidate earlier evidence during preparation, subject to the update checks in Sec. 3.4. During execution, the VLM can ask a question about its next action. The host uses lexical and semantic retrieval to return relevant knowledge entries with their applicability conditions. When an entry provides insufficient detail, the VLM can inspect linked cases, episode records, and source images. Pending questions and detected planning or tracking anomalies can also trigger retrieval for the next decision.

The VLM then uses current observations to decide which parts of the experience to retain and which to adapt. Recorded numerical parameters can be reused when their reference frame, configuration dependencies, and relevant physical conditions still match. When an operation remains applicable but the geometry differs, the VLM selects new parameters from current measurements. For example, an earlier case recorded how regrasping and lifting removed a plate tilted on a peg. When a ring later appeared in a similar position, the VLM retrieved this case and followed the same recovery strategy. It selected the grasp location from the ring’s current geometry, and the returned image showed that the ring had cleared the peg. The VLM can attach a case or knowledge entry ID to its motion request to indicate which experience it used, and the host checks whether the cited experience was presented and records the reference alongside the action.

## 3.4. Recursive Experience Refinement

The reference recorded with an action allows the memory agent to compare its outcome with the experience used to select it. Following a review request from the VLM, new observations can provide additional support for a knowledge entry or motivate a revision to its content or applicability conditions. A revised entry retains both supporting and conflicting evidence and can guide later actions once it passes the host’s source and consistency checks. In Make Toast (Fig. 2B), slot entry was unconfirmed when the gripper opened. The slice tilted outward and was later observed outside the toaster. The memory agent recorded this response in a conditional case and linked the case as support for checking the slice’s lower edge before release. When evidence supports only a local observation, the agent can retain it as a conditional case. Conflicting evidence can prompt a review of the entry’s applicability.

![Image block](doc:8509033/tier:basic/page:5/block:7)

Figure 3. Franka Research 3 setup. Two fixed ZED 2i cameras view the worktable. A wrist-mounted ZED Mini captures close-up views near the Robotiq 2F-85 gripper.

Beyond individual actions, the memory agent can review the full action sequence after an episode ends to examine how earlier choices affected later steps. For example, a grasp may successfully lift an object but block an opening needed for subsequent insertion. At episode close, the execution VLM can submit this outline for the host to archive with the trace. The memory agent uses the recorded observations and actions to consolidate task-level knowledge. Figure 2C illustrates how management fits into a Make Toast attempt. The memory agent selects relevant experience for the initial context, and reviews lever contact on request when the lever remains high. At episode close, the agent can consolidate the resulting task-level knowledge for later attempts.

## 4. Experiments

We assess whether retained experience improves later decisions. In RoboDojo, we measure benchmark performance and reuse on held-out settings, trace knowledge across tasks, and ablate the control interface, memory structure, and revision. On real robots, we measure task success and the cost of later successful trials, then test reuse across embodiments.

## 4.1. RoboDojo Evaluation

We evaluate SNOWBALL over 50 rounds of 42 RoboDojo tasks [5], starting each round with an empty shared library. Episodes use calibrated RGB-D, RoboDojo’s task-specific environment step limits, and up to 150 execution VLM calls and 100 memory-agent calls. The execution VLM requests trace closure when its observations indicate completion. Privileged simulator information and benchmark evaluator outputs stay outside both models’ inputs and the experience library.

We average episodes within tasks and tasks within dimensions, then weight all five dimensions equally. This gives a Score of 62.91 and a success rate of 56.50% (Tab. 1). Pooled

5

<!-- page 6 of 17 -->

Table 1. RoboDojo simulation results. For SNOWBALL , SR (%) is the fraction of all episodes whose first native terminal verdict is success. Score (0–100) is the evaluator’s grade at trace closure. Leaderboard results use their reported protocols [29]. Bold and underlining mark first and second, respectively.

<table><tr><td></td><td></td><td colspan="2">Average</td><td colspan="2">Generalization</td><td colspan="2">Precision</td><td colspan="2">Long-Horizon</td><td colspan="2">Memory</td><td colspan="2">Open</td></tr><tr><td>Method</td><td>Type</td><td>Score</td><td>SR</td><td>Score</td><td>SR</td><td>Score</td><td>SR</td><td>Score</td><td>SR</td><td>Score</td><td>SR</td><td>Score</td><td>SR</td></tr><tr><td colspan="10">Methods with a learned action policy</td><td></td><td></td><td></td><td></td></tr><tr><td>Pi-05</td><td>VLA</td><td>11.44</td><td>6.93</td><td>13.38</td><td>8.17</td><td>12.40</td><td>5.50</td><td>23.54</td><td>14.67</td><td>5.89</td><td>4.67</td><td>1.98</td><td>1.67</td></tr><tr><td>InternW0-∆</td><td>WAM</td><td>30.77</td><td>23.91</td><td>30.09</td><td>22.78</td><td>31.98</td><td>23.25</td><td>46.29</td><td>29.33</td><td>34.67</td><td>34.00</td><td>10.84</td><td>10.17</td></tr><tr><td>HWM-0 Preview</td><td>VLM + WAM</td><td>32.81</td><td>27.17</td><td>26.99</td><td>21.11</td><td>37.60</td><td>29.92</td><td>46.02</td><td>32.08</td><td>46.91</td><td>46.67</td><td>6.55</td><td>6.08</td></tr><tr><td>VPP2</td><td>WAM</td><td>39.26</td><td>32.26</td><td>36.38</td><td>29.50</td><td>43.03</td><td>35.17</td><td>56.28</td><td>37.00</td><td>56.01</td><td>55.56</td><td>4.61</td><td>4.08</td></tr><tr><td>WALL-OSS-1.0-lite</td><td>VLA</td><td>42.59</td><td>34.97</td><td>46.66</td><td>37.94</td><td>38.16</td><td>29.08</td><td>49.94</td><td>32.25</td><td>57.42</td><td>56.00</td><td>20.76</td><td>19.58</td></tr><tr><td>WorldScape-R²SI</td><td>Agent + WAM</td><td>46.58</td><td>39.35</td><td>42.95</td><td>35.83</td><td>23.51</td><td>15.50</td><td>51.48</td><td>34.25</td><td>65.78</td><td>63.67</td><td>49.16</td><td>47.50</td></tr><tr><td>GO-3 Nano Preview</td><td>Agent + WAM</td><td>61.90</td><td>56.42</td><td>36.45</td><td>33.66</td><td>78.65</td><td>76.00</td><td>68.21</td><td>53.50</td><td>64.50</td><td>63.67</td><td>61.71</td><td>55.25</td></tr><tr><td colspan="10">Agent methods</td><td colspan="3"></td><td colspan="2"></td></tr><tr><td>GPT-6-Astra</td><td>Agent</td><td>28.97</td><td>22.48</td><td>33.36</td><td>30.50</td><td>12.65</td><td>4.00</td><td>21.45</td><td>8.25</td><td>43.04</td><td>38.67</td><td>34.36</td><td>31.00</td></tr><tr><td>EmbodiedEvo</td><td>Agent</td><td>45.08</td><td>38.95</td><td>35.22</td><td>30.83</td><td>25.15</td><td>16.25</td><td>33.83</td><td>21.75</td><td>79.40</td><td>76.67</td><td>51.81</td><td>49.25</td></tr><tr><td>HexaShell-Preview</td><td>Agent</td><td>53.18</td><td>46.85</td><td>39.22</td><td>34.50</td><td>41.25</td><td>32.00</td><td>42.91</td><td>31.50</td><td>84.53</td><td>81.00</td><td>57.97</td><td>55.25</td></tr><tr><td>PyRUA-Lean</td><td>Agent</td><td>55.26</td><td>50.35</td><td>48.27</td><td>43.17</td><td>44.77</td><td>38.25</td><td>54.30</td><td>43.75</td><td>68.40</td><td>68.33</td><td>60.56</td><td>58.25</td></tr><tr><td>SnowBall</td><td>Agent</td><td>62.91</td><td>56.50</td><td>63.91</td><td>59.83</td><td>45.35</td><td>39.50</td><td>50.40</td><td>36.25</td><td>89.83</td><td>82.67</td><td>65.05</td><td>64.25</td></tr></table>

![Image block](doc:8509033/tier:basic/page:6/block:3)

Figure 4. Cross-task experience reuse in RoboDojo. We retain one library across two rounds of 42 tasks. Large nodes are knowledge entries, and small nodes are conditional cases. Support links grow from 862 after Round 1 to 1,800 after Round 2. Orange marks new or revised entries and new links. Rings mark inherited entries cited in actions executed in Round 2. Image pairs show source and target tasks. (A) Knowledge from Round 1 is revised and reused in Round 2. (B) Reuse within Round 1. (C) Reuse from Round 1 to Round 2. Circles mark wrist-camera depth samples.

success is 1,167/2,100 (55.57%).

## 4.1.1. Experience Reuse on Held-out Settings

For each task and seed, we build a task-specific library from 20 randomly sampled public settings, using only standard settings for Make Toast. Both the task-specific library and an empty library are evaluated once on each remaining setting per seed: 35 for Play Stacking Toy, 50 for Make Toast, 40 for Deposit Coin, and 35 for Fill Pen Holder. Both libraries

remain fixed, with the same VLM, control interface, and call budgets.

Across three seeds, the task-specific libraries yield more successes on all four tasks (Fig. 7). Task-averaged success rises from 27.3% to 35.5%, with pooled successes increasing from 133/480 to 171/480.

6

<!-- page 7 of 17 -->

(a) Tasks

![Image block](doc:8509033/tier:basic/page:7/block:2)

![Chart block](doc:8509033/tier:basic/page:7/block:3)

![Chart block](doc:8509033/tier:basic/page:7/block:4)

Figure 5. Franka tasks and evaluation. (a) Example frames for the four tasks. (b) VLM control decisions and total tokens for the first ten successful trials per task. Tokens sum both models’ inputs and outputs for each success, including its library update. Failed attempts are excluded. (c) Success rates and counts over ten trials per VLM agent and twenty per DROID policy per task. SnowBall starts each task with an empty library. Updates are limited to successes in (b) and can follow either outcome in (c).

![Image block](doc:8509033/tier:basic/page:7/block:6)

Figure 6. Transferring a Piper experience library to UR and ARX. Left shows side views of the three platforms. Right shows overhead views of produce sorting and successes out of 20 trials per target and condition. Both targets use the same read-only library from five Piper sorting episodes or an empty library.

![Chart block](doc:8509033/tier:basic/page:7/block:8)

Figure 7. Experience reuse on held-out RoboDojo settings. For each task and seed, both fixed-library conditions share the settings held out from the 20 used to build the task-specific library. Bars show success rates pooled over three seeds, with exact counts.

## 4.1.2. Tracking Experience Across Tasks

In a separate run, one library carries over across two rounds of 42 RoboDojo tasks. Actions executed in Round 2 cite inherited knowledge in 27 knowledge–task pairs across 19 tasks, including two pairs that draw on experience from a different task. During Round 2, knowledge entries grow from 97 to 164 and support links from 862 to 1,800 (Fig. 4).

In Fig. 4(A), after two paths were rejected, the VLM reused an earlier recovery strategy, setting the block down and regrasping it with the other arm to complete the stack. For button pressing (B), a procedure from an earlier task guided inspection under load and after withdrawal. In (C), prior evidence that the held hammer could shift prompted the VLM to remeasure it after rotation before selecting a placement pose.

7

<!-- page 8 of 17 -->

Table 2. Control-interface ablations. Each condition runs 42 settings per seed over three seeds.

| Configuration | Successes / Episodes | SR (%) |
| --- | --- | --- |
| Full system | 66/126 | 52.4 |
| Without geometric tools | 37/126 | 29.4 |
| Single-step execution only | 61/126 | 48.4 |

## 4.1.3. Component Ablations

**Control interface.** We compare the full system with two variants. One removes depth, camera calibration, and geometric estimation. The other disables staged planning and preview, allowing only single bounded moves. Each condition runs on 42 randomly sampled settings per seed over three seeds. The library updates within each seed and resets between seeds. Pooled success falls from 52.4% for the full system to 29.4% without geometric tools and 48.4% with single moves (Tab. 2).

**Experience representation and revision.** We compare the full library with a two-layer variant that omits conditional cases and retains revision, and a three-layer append-only variant that keeps existing knowledge fixed. Each variant accumulates experience over 50 settings in each of four tasks and three seeds, with a separate library per task and seed. Settings, their order, the VLM, interfaces, and call budgets are matched across variants. The full library achieves the most successes on every task and 34.7% pooled success, compared with 32.3% for two layers and 31.3% for append-only memory (Tab. 3). It uses 17.9% fewer tokens per episode than the two-layer library and 8.6% more than the append-only library.

Table 3. Experience library ablations. Token counts include both models’ inputs and outputs.

<table><tr><td>Task</td><td>SNOWBALL</td><td>Two layers</td><td>Append-only</td></tr><tr><td colspan="2">Success rate (successes / episodes)</td><td></td><td></td></tr><tr><td colspan="2">Play Stacking Toy 54.0% (81/150) 50.7% (76/150) 48.0% (72/150)</td><td></td><td></td></tr><tr><td>Make Toast Deposit Coin</td><td>38.7% (58/150)37.3% (56/150)38.0% (57/150) 26.7% (40/150) 24.7% (37/150) 23.3% (35/150)</td><td></td><td></td></tr><tr><td>Fili Pen Holder</td><td>19.3% (29/150)16.7% (25/150)16.0% (24/150)</td><td></td><td></td></tr><tr><td colspan="2">Mean tokens per episode (millions)</td><td></td><td></td></tr><tr><td colspan="2">16.8053 Play Stacking Toy</td><td>20.7364</td><td>15.2367</td></tr><tr><td>Make Toast</td><td>18.2263</td><td>22.3106</td><td>16.9378</td></tr><tr><td>Deposit Coin</td><td>3.6591</td><td>4.6743</td><td>3.1784</td></tr><tr><td>Fill Pen Holder</td><td>17.9808</td><td>21.3268</td><td>16.8347</td></tr><tr><td></td><td></td><td></td><td></td></tr></table>

## 4.2. Real-robot Evaluation

**Franka Setup** We use a Franka Research 3 with a Robotiq 2F-85 gripper (Fig. 3) for four tasks: placing a duck in a paper box, pushing an apple onto a white-paper region, writing

a digit, and pouring water into a bottle (Fig. 5a). The respective budgets are 30, 30, 80, and 100 VLM control decisions. We randomize object positions before each agent’s attempt and count a trial as failed when its budget is exhausted or autonomous execution can no longer continue.

**Main comparisons.** Native Codex uses the base Codex loop with built-in history management and context compaction [4]. Both harnesses use frozen GPT-6-astra for execution with high reasoning effort and share the RGB-D cameras, low-level control stack, and task-specific decision budgets. In the ten trials for each task, SNOWBALL starts with an empty library and carries it across trials, with up dates allowed after either outcome. It succeeds in 30/40 trials (75%), compared with 17/40 (42.5%) for Native Codex, with more successes on every task (Fig. 5c).

As off-the-shelf policy references, we evaluate the DROID-trained $\pi _ { 0 . 5 }$ and $\pi _ { 0 }$ checkpoints [2, 3, 18] on the same robot and tasks, with the same success criteria and 20 trials per task. They achieve 19/20 and 18/20 duck placements, respectively. $\pi _ { 0 . 5 }$ also completes two apple pushes, the only DROID successes on the other three tasks (Fig. 5c).

**Experience accumulation during continual interaction.** In a separate run for each task, SNOWBALL starts with an empty library and updates it only after successful trials. We record the first ten successes with model weights fixed. From the first to the tenth success, VLM control decisions fall from 16 to 9 for duck placement, 20 to 10 for apple pushing, 44 to 26 for writing, and 67 to 39 for pouring (Fig. 5b). Total tokens fall by 52–63% over the same interval, with intervening increases in both measures on all four tasks.

**Experience reuse across embodiments.** We collect a library from five produce-sorting episodes on dual-arm Piper and test it on UR and ARX (Fig. 6, left). Each target runs 20 trials with the read-only Piper library and 20 with an empty library, allowing up to 100 VLM calls and 50 memory-agent calls for read-only access per trial. With the transferred library, UR succeeds in 14/20 trials and ARX in 9/20, compared with 11/20 and 7/20 using empty libraries (Fig. 6, right).

## 5. Conclusion

We presented SNOWBALL , a framework that allows a frozen VLM to build on experience from past robot interactions. By connecting actions and observed responses to explicit conditions, the memory agent turns execution records into guidance that the VLM can assess and adapt to the current scene. New outcomes provide evidence for revising that guidance, forming a recursive loop in which experience shapes execution and execution refines experience. Across

8

<!-- page 9 of 17 -->

our evaluations, our proposed library successfully turns past interactions into a lasting resource for robot control, improving task performance through experience that can be continually revisited and refined, and carrying its benefits across tasks and embodiments. Matched ablations further support the value of conditional cases and knowledge revision. Together, these findings show how past attempts can inform future actions without changing model weights: a new episode begins, but the robot need not start over.

## References

[1] Shifeng Bao, Fanding Huang, Yihan Lin, Youhe Feng, Guanlin Li, Chen Zhao, Yang Li, Jiawei He, Cheng Chi, and Jing Zhang. RoboHarn-Evo: Evolving Hierarchical Physical Knowledge for Self-Improving Robotic Manipulation. arXiv:2609.37583v2, 2026. 3

[2] Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Robert Equi, Chelsea Finn, Niccolo Fusai, Manuel Y. Galliker, Dibya Ghosh, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Devin LeBlanc, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Allen Z. Ren, Lucy Xiaoyang Shi, Laura Smith, Jost Tobias Springenberg, Kyle Stachowicz, James Tanner, Quan Vuong, Homer Walke, Anna Walling, Haohuan Wang, Lili Yu, and Ury Zhilinsky. π0.5: a Vision-Language-Action Model with Open-World Generalization. In Proceedings of The 9th Conference on Robot Learning, pages 17–40, 2025. 3, 8

[3] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Robert Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi, Laura Smith, James Tanner, Quan Vuong, Anna Walling, Haohuan Wang, and Ury Zhilinsky. π0: A Vision-Language-Action Flow Model for General Robot Control. In Proceedings of Robotics: Science and Systems, 2025. 3, 8

[4] Michael Bolin. Unrolling the Codex agent loop. OpenAI Engineering, 2026. 8

[5] Tianxing Chen, Yue Chen, Zixuan Li, Junyuan Tang, Kailun Su, Weijie Wan, Baijun Chen, Haoran Lu, Haowen Yan, Honghao Su, Zhiyang Dou, Kaixuan Wang, Dandan Zhang, Yunze Liu, Yan Qin, Qiwei Liang, Qiwei Wu, Zijian Lin, Wenwei Lin, Yuran Wang, Minghua He, Tianshu Wu, Ruihai Wu, Jingquan Zhou, Kai-Chong Lei, Haibao Yu, Yuanfeng Ji, Weiyang Jin, Guanyu Lin, Xiaofan Li, Qi Xiong, Renjing Xu, Zhongyu Li, Wenhao Chai, Enze Xie, Ziwei Wang, Yao Mu, Hao Dong, Wojciech Matusik, Mingyu Ding, Wenbo Ding, Ping Luo, and Masayoshi Tomizuka. RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies. arXiv:2607.04434v1, 2026. 5

[6] Yanzhe Chen, Zechen Bai, Zhijun Cao, Wenzheng Zeng, Kevin Qinghong Lin, Yiqi Lin, Guoqiang Liang, Kevin Yuchen Ma, Qiming Huang, and Mike Zheng Shou. Show-Harness: Just a VLM Agent Can Play Robots. arXiv:2609.10522v1, 2026. 2

[7] Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin CM Burchfiel, and Shuran Song. Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. In Proceedings of Robotics: Science and Systems, 2023. 3

[8] Saehun Chun, Wonje Choi, Sera Choi, Sanghyun Ahn, and Honguk Woo. Functional Cache Grafting: Robust and Rapid Code-Policy Synthesis for Embodied Agents. In Proceedings of the 43rd International Conference on Machine Learning, pages 20799–20839, 2026. 3

[9] Kuan Fang, Fangchen Liu, Pieter Abbeel, and Sergey Levine. MOKA: Open-World Robotic Manipulation through Mark-Based Visual Prompting. In Proceedings of Robotics: Science and Systems, 2024. 2

[10] Yunhai Feng, Jiaming Han, Zhuoran Yang, Xiangyu Yue, Sergey Levine, and Jianlan Luo. Reflective Planning: Vision-Language Models for Multi-Stage Long-Horizon Robotic Manipulation. In Proceedings of The 9th Conference on Robot Learning, pages 2038–2062. PMLR, 2025. 2

[11] Letian Fu, Justin Yu, Karim El-Refai, Ethan Kou, Haoru Xue, Huang Huang, Wenli Xiao, Fei-Fei Li, Guanya Shi, Jiajun Wu, S. Shankar Sastry, Yuke Zhu, Ken Goldberg, and Linxi Fan. CaP-X: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation. In Proceedings of the 43rd International Conference on Machine Learning, pages 32155–32212. PMLR, 2026. 2

[12] Hongcheng Gao, Alex Zhou, Jay Zhu, Zelin Zheng, Shijia Ge, Xiping Li, Di Wu, Yazhe Wang, Jianshu Zeng, Xuan Shangguan, Yongli Wang, Yexing Wan, Lingyu He, Zhiqi Jia, Sihang Wu, and Xiao He. HexaShell: A Thin Harness for Exploring the Limits of VLM Agents as Robot Coding Agents. arXiv:2610.23479v2, 2026. 2

[13] Haoxu Huang, Fanqi Lin, Yingdong Hu, Shengjie Wang, and Yang Gao. CoPa: General Robotic Manipulation through Spatial Constraints of Parts with Foundation Models. In IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 9488–9495, 2024. 2

[14] Runhan Huang, Xiangcheng Zhang, Haoyu Chen, Yitong Li, Yen-Jen Wang, Bohan Lyu, Haotian Ye, Chuye Hong, Yixuan Wang, Chloe Su, Haoyu Xiong, Yangzhen Wu, Enze Xie, Travis Manderson, Stefano Ermon, Pieter Abbeel, Antonio Torralba, Dawn Song, Weirui Ye, and Yilun Du. Scaling Online Exploration for Robot Agents. arXiv:2610.22496v1, 2026. 2

[15] Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, and Li Fei-Fei. VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models. In Proceedings of the 7th Conference on Robot Learning, pages 540–562, 2023. 2

[16] Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, Pierre Sermanet, Tomas Jackson, Noah Brown, Linda Luu, Sergey Levine, Karol Hausman, and Brian Ichter. Inner Monologue: Embodied Reasoning through Planning with Language Models. In Proceedings of the 6th Conference on Robot Learning, pages 1769–1782, 2023. Conference held in 2022; proceedings published in 2023. 3

9

<!-- page 10 of 17 -->

[17] Wenlong Huang, Chen Wang, Yunzhu Li, Ruohan Zhang, and Li Fei-Fei. ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation. In Proceedings of the 8th Conference on Robot Learning, pages 4573–4602, 2025. Conference held in 2024; proceedings published in 2025. 2

[18] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, Peter David Fagan, Joey Hejna, Masha Itkina, Marion Lepert, Yecheng Jason Ma, Patrick Tree Miller, Jimmy Wu, Suneel Belkhale, Shivin Dass, Huy Ha, Arhan Jain, Abraham Lee, Youngwoon Lee, Marius Memmel, Sungjae Park, Ilija Radosavovic, Kaiyuan Wang, Albert Zhan, Kevin Black, Cheng Chi, Kyle Beltran Hatch, Shan Lin, Jingpei Lu, Jean Mercat, Abdul Rehman, Pannag R Sanketi, Archit Sharma, Cody Simpson, Quan Vuong, Homer Rich Walke, Blake Wulfe, Ted Xiao, Jonathan Heewon Yang, Arefeh Yavary, Tony Z. Zhao, Christopher Agia, Rohan Baijal, Mateo Guaman Castro, Daphne Chen, Qiuyu Chen, Trinity Chung, Jaimyn Drake, Ethan Paul Foster, Jensen Gao, David Antonio Herrera, Minho Heo, Kyle Hsu, Jiaheng Hu, Donovon Jackson, Charlotte Le, Yunshuang Li, Roy Lin, Zehan Ma, Abhiram Maddukuri, Suvir Mirchandani, Daniel Morton, Tony Nguyen, Abigail O’Neill, Rosario Scalise, Derick Seale, Victor Son, Stephen Tian, Emi Tran, Andrew E. Wang, Yilin Wu, Annie Xie, Jingyun Yang, Patrick Yin, Yunchu Zhang, Osbert Bastani, Glen Berseth, Jeannette Bohg, Ken Goldberg, Abhinav Gupta, Abhishek Gupta, Dinesh Jayaraman, Joseph J Lim, Jitendra Malik, Roberto Martín-Martín, Subramanian Ramamoorthy, Dorsa Sadigh, Shuran Song, Jiajun Wu, Michael C. Yip, Yuke Zhu, Thomas Kollar, Sergey Levine, and Chelsea Finn. DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset. In Proceedings of Robotics: Science and Systems, 2024. 8

[19] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan P Foster, Pannag R Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, and Chelsea Finn. OpenVLA: An Open-Source Vision-Language-Action Model. In Proceedings of the 8th Conference on Robot Learning, pages 2679–2713, 2025. Conference held in 2024; proceedings published in 2025. 3

[20] Yuxuan Kuang, Junjie Ye, Haoran Geng, Jiageng Mao, Congyue Deng, Leonidas Guibas, He Wang, and Yue Wang. RAM: Retrieval-Based Affordance Transfer for Generalizable Zero-Shot Robotic Manipulation. In Proceedings of The 8th Conference on Robot Learning, pages 547–565, 2025. Conference held in 2024; proceedings published in 2025. 3

[21] Mingcong Lei, Honghao Cai, Yuyuan Yang, Yimou Wu, Jinke Ren, Zezhou Cui, Liangchen Tan, Junkun Hong, Gehan Hu, Shuangyu Zhu, Shaohan Jiang, Ge Wang, Junyuan Tan, Zhenglin Wan, Zhongkai Xue, Zheng Li, Zhen Li, Shuguang Cui, Yiming Zhao, and Yatong Han. RoboMemory: A Braininspired Multi-memory Agentic Framework for Interactive Environmental Learning in Physical Embodied Systems. In Conference on Robot Learning (CoRL), 2026. Accepted conference paper. 3

[22] Haoyang Li, Yang You, Hao Su, and Leonidas Guibas. Phys-Mem: Scaling Test-Time Memory for Embodied Physical Reasoning. arXiv:2602.20323v6, 2026. 3

[23] Wenyi Li, Yizhe Chi, Youjie Zheng, Chunyu Liu, Xiaoqiu Wang, Mingju Gao, Zheng Jiang, Deyao Hong, Calvin Xiao, Kaisen Yang, and Qinhuai Na. EmbodiedEvo: Self-Evolving Coding Agent For Physical Intelligence. arXiv:2610.18867v2, 2026. 2

[24] Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, and Andy Zeng. Code as Policies: Language Model Programs for Embodied Control. In IEEE International Conference on Robotics and Automation (ICRA), pages 9493–9500, 2023. 2

[25] Zeyi Liu, Arpit Bahety, and Shuran Song. REFLECT: Summarizing Robot Experiences for Failure Explanation and Correction. In Proceedings of the 7th Conference on Robot Learning, pages 3468–3484, 2023. 3

[26] Runyu Lu, Yubo Wu, Ethan Kou, Haotian Lin, Letian Fu, Wenli Xiao, Ajay Mandlekar, Yinzhen Xu, Guanya Shi, Ken Goldberg, Ang Chen, Mosharaf Chowdhury, Jan Kautz, Yuke Zhu, Linxi "Jim" Fan, and Guanzhi Wang. ASPIRE: Agentic /Skills Discovery for Robotics. arXiv:2607.00272v2, 2026. 2

[27] Manifold AI Team. R<sup>2</sup>SI: Recursive Robot Self-Improvement via a Bi-Level Agentic System with Agent–Model Co-Evolution. Technical report, 2026. 3

[28] Soroush Nasiriany, Fei Xia, Wenhao Yu, Ted Xiao, Jacky Liang, Ishita Dasgupta, Annie Xie, Danny Driess, Ayzaan Wahid, Zhuo Xu, Quan Vuong, Tingnan Zhang, Tsang-Wei Edward Lee, Kuang-Huei Lee, Peng Xu, Sean Kirmani, Yuke Zhu, Andy Zeng, Karol Hausman, Nicolas Heess, Chelsea Finn, Sergey Levine, and Brian Ichter. PIVOT: Iterative visual prompting elicits actionable knowledge for VLMs. In Proceedings of the 41st International Conference on Machine Learning, pages 37321–37341, 2024. 2

[29] RoboDojo Team. RoboDojo-Sim Leaderboard. [https: / / robodojo - benchmark . com / leaderboard ? bench=sim](https://robodojo-benchmark.com/leaderboard?bench=sim), 2026. Accessed November 10, 2026. 6

[30] Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao. Reflexion: Language Agents with Verbal Reinforcement Learning. In Advances in Neural Information Processing Systems, 2023. 3

[31] Ruiyang Si, Jianxin Bi, Shunyu Yang, Rui Ni, Wenbo Huang, Qiang Wang, Shulong Jiang, Yintianrun Zhang, Feixiang Ruan, Kewei Zhang, Duomin Wang, Xiuyu Li, Haiwen Feng, Zhen Dong, and Daquan Zhou. Fewer Tokens, Better Action: GPT-6 Astra Robot Agents with 14% Higher Success Rate but 65% Fewer Tokens. arXiv:2610.01939v2, 2026. 2

[32] Ajay Sridhar, Jennifer Pan, Satvik Sharma, and Chelsea Finn. Scaling up Memory for Robotic Control via Experience Retrieval. In International Conference on Learning Representations, pages 97142–97166, 2026. 3

[33] Huajie Tan, Peterson Co, Yijie Xu, Shanyu Rong, Yuheng Ji, Cheng Chi, Xiansheng Chen, Zhongxia Zhao, Pengwei Wang, Zhongyuan Wang, and Shanghang Zhang. Action-Sketcher: From Reasoning to Action via Visual Sketches for Robotic Manipulation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 22433–22444, 2026. 2

10

<!-- page 11 of 17 -->

[34] Weiliang Tang, Jialin Gao, Jia-Hui Pan, Gang Wang, Li Erran Li, Yun-Hui Liu, Mingyu Ding, Pheng-Ann Heng, and Chi Wing Fu. Rethinking Intermediate Representation for VLM-based Robot Manipulation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 29652–29662, 2026. 2

[35] Chengcheng Wang, Yuheng Shi, Siyu Xu, Yutong Wang, Jinjing Zhao, Chenghao Xia, Jinqi Liao, Jiankun Peng, Ligong Bi, Yuechuan Ma, Jiaqi Liu, Wenbo Wang, Zijian Wang, Yuemin Wu, Minjing Dong, Xiu Su, Tao Huang, Jianyuan Guo, Chengbin Du, Yunke Wang, and Chang Xu. Auriga Technical Report: A Task-Agnostic Agent Harness for Zero-Shot Embodied Manipulation. arXiv:2611.01112v1, 2026. 2

[36] Peidong Wang, Zhiming Ma, Ying Chang, Xufang Luo, Yiqun Zhang, Zihan Wang, Xiaocui Yang, Shi Feng, Yuqing Yang, and Dongsheng Li. Self-Evolving Embodied Agents via Skill-Harness Evolution. arXiv:2608.11350v2, 2026. 3

[37] Xinyi Wang, Bangzheng Li, Hanyu Wang, Lin Zhang, Andrea Yaoyun Cui, Zhenggang Tang, Shyamal Buch, and Dejia Xu. SEAR: Self-Evolving Agentic Robotics. arXiv:2610.18792v1, 2026. 3

[38] Zhijie Wei, Ferris Tan, Jinghui Wang, and Hao Zhou. Scale and Selection: What Makes Automatic Harness Evolution Work for Visual-Interface Robot Agents. arXiv:2609.39304v4, 2026. 3

[39] Shengguang Wu, Suning Huang, Cherie Ho, Ria Doshi, Hao Zhu, and Serena Yeung-Levy. RoboArchitect: Automating the Design of Robotic Agents with Persistent Memory. arXiv:2610.42141v1, 2026. 3

[40] Shaokai Wu, Yanbiao Ji, Qiuchang Li, Zhiyi Zhang, Qichen He, Wenyuan Xie, Guodong Zhang, Bayram Bayramli, Yue Ding, and Hongtao Lu. Dejavu: Towards Experience Feedback Learning for Embodied Intelligence. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 29578–29587, 2026. 2, 3

[41] Peiran Xu, Jiaqi Zheng, and Yadong Mu. RoboAgent: Chaining Basic Capabilities for Embodied Task Planning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 15276–15290, 2026. 2

[42] Yihan Zeng, Yisu Li, Kaixin Huang, Marc WuDunn, Amelia Kovacs, Mikael Harseno, Kimmy Lin, Porter Hunley, Fred Shentu, Philipp Wu, Zhongyu Li, and Zike Yan. Learning from Physical Experience:Context-Space Adaptation for Robotic Manipulation. arXiv:2610.41320v1, 2026. 3

[43] Yixian Zhang, Huanming Zhang, Feng Gao, Xiao Li, Zhihao Liu, Yi Nie, Chunyang Zhu, Jiaxing Qiu, Yuchen Yan, Jiyuan Liu, Wenhao Tang, Jiaji Rao, Zhengru Fang, Changxu Wei, Yu Wang, Wenbo Ding, and Chao Yu. Harness VLA: Steering Frozen VLAs into Reliable Manipulation Primitives via Memory-Guided Agents. arXiv:2607.08448v5, 2026. 3

[44] Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu Lin, Yong-Jin Liu, and Gao Huang. ExpeL: LLM Agents Are Experiential Learners. Proceedings of the AAAI Conference on Artificial Intelligence, 38(17):19632–19642, 2024. 3

[45] Wentao Zhao, Jiaming Chen, Ziyu Meng, Donghui Mao, Ran Song, and Wei Zhang. VLMPC: Vision-Language Model

Predictive Control for Robotic Manipulation. In Proceedings of Robotics: Science and Systems, 2024. 2

11

<!-- page 12 of 17 -->

## Appendix

## A. Action-native control and embodiment geometry

The execution VLM supplies end-effector (EEF) pose targets and gripper commands. The host uses the robot model and planner to turn these requests into joint commands and binds each result to the observation from which the request was made. Table A1 lists the principal interfaces in the simulation profile.

Table A1. Principal interfaces. Measurements and previews leave the robot at its current state. A motion receipt records what ran and the measured state at return.

| Request | Arguments and return |
| --- | --- |
| inspect_surface | Camera and selected pixel coordinates; calibrated 3D samples in declared frames. |
| move_eef | Arm poses and jaw commands; feedback after one bounded move. |
| plan_motion | Ordered targets and observation boundaries; cached preview and plan identifier. |
| execute_plan | Exact plan or continuation identifier; receipt, measured state, and images. |
| query_experience | A decision question or specific record; qualified knowledge, case detail, or episode history. |
| manage_memory | A focused question or learning request; an evidence-qualified answer and any committed updates. |

## A.1. From an image point to a motion target

The calibrated RGB-D profile provides color images, aligned optical depth, camera calibration, and measured robot state. The execution VLM chooses a pixel for an object feature such as a rim or a tool tip. For homogeneous image coordinates $\tilde { p } = ( u , v , 1 ) ^ { \top }$ and optical depth z, the surface query returns the world point

$$
x _ { w } = R _ { w c } \big ( z K _ { c } ^ { - 1 } \tilde { p } \big ) + t _ { w c } ,\tag{2}
$$

where $K _ { c }$ is the camera intrinsic matrix and $( R _ { w c } , t _ { w c } )$ maps optical-camera coordinates into the world frame. A sample retains its camera, observation reference, units, and frame. Several samples can locate the points the model needs to choose a target, for example opposite edges of an opening.

Known robot geometry and measured joints relate flange, grasp, and world frames. For a functional point $p _ { g }$ in a grasp frame with pose $( R _ { w g } , t _ { w g } )$ , the world position is

$$
p _ { w } = R _ { w g } p _ { g } + t _ { w g } .\tag{3}
$$

To place a held marker tip at $p _ { w } ^ { \star }$ with grasp orientation $R _ { w g } ^ { \star } ,$ the corresponding grasp translation is $t _ { w g } ^ { \star } = p _ { w } ^ { \star } - R _ { w g } ^ { \star } \overset { \circ } { p _ { g } } .$ The offset is specific to the current grasp. After a regrasp, the VLM can remeasure the offset while retaining the same geometric relation. This distinction also matters for tools that move inside the jaws during manipulation.

In the RGB control ablation, the VLM receives images and measured proprioception. Depth, camera calibration, and geometric estimation are removed together. The library follows that observation profile, so the model uses physical relations supported by the available inputs.

## A.2. Motion granularity and observation boundaries

A single move\_eef request runs one bounded motion and returns actual feedback. This is useful when a short movement can resolve what to do next, for example whether a slice follows the fingers during a diagnostic lift. If the next targets can already be specified, the execution VLM can provide up to four ordered stages with plan\_motion. Each stage specifies its arm targets, jaw events, and whether execution should pause for a new observation. The host plans from measured state at entry and from nominal endpoints within the cached plan.

The preview reports the nominal robot path, gripper events, and observation boundaries. When a source image and calibration are available, the host can project the planned grasp-frame path into that image. The execution VLM reviews the preview and approves its identifier with execute\_plan. An approved window ends at the next planned observation boundary or an earlier execution stop. At a normal boundary, the model receives the latest images and measured state and can approve the remaining commands through the returned continuation identifier. The host checks the entry state and execution constraints before dis patch. A deviation or interrupted execution invalidates that continuation, and the next request starts from measured state.

The receipt ties the requested motion to the portion that ran, its measured endpoints, and the reason control returned. An image after withdrawal can confirm that a slice remains supported in a slot. The EEF path and jaw commands identify the motion that preceded that image. Together these records supply the evidence for a conditional case. In simu lation, admitted motion and explicit waits advance physics. On hardware, the host checks state freshness and drift before dispatch in addition to the platform’s motion constraints.

## B. Reading and updating the experience library

Raw evidence, conditional cases, and reusable knowledge answer different questions about an interaction (Tab. B1). To assess a fresh grasp, a model can read a reusable relation and its conditions. To understand why a source object appeared to follow the gripper, it can open a case and inspect the

12

<!-- page 13 of 17 -->

recorded endpoints. The host retains those endpoints when the library’s interpretation changes.

Table B1. Contents of each library layer. Cases link to exact evidence, and knowledge entries retain the versions of the records that qualify them.

| Layer | Record fields |
| --- | --- |
| Raw evidence E | Public configuration, image and state records, measurement requests and results, motion requests, execution receipts. |
| Conditional cases | Relevant conditions, operation or |
| C | measurement, observed response, unknowns, and exact sources. |
| Reusable | Decision question, physical relation or |
| knowledge K | procedure, applicability conditions, feedback to check, dependencies, and evidence links. |

**Qualifying a result.** An interaction case links the observation before the action, the execution receipt, and the corresponding observation afterward. The receipt distinguishes the issued command from measured coverage. A visual case cites images actually read during the management request. For a geometric relation based on telemetry, the agent uses the measured state and declared frame of the exact source. An episode outline can point the manager to relevant trace intervals, for example a handover that sets up an insertion. The manager opens the relevant observations and receipts when forming a physical claim.

**Retrieving experience at the point of use.** At episode start, the manager selects reusable knowledge and task-level context from the task instruction and public configuration. During control, the VLM can query a particular decision. In the simulation profile, the search ranks visible knowledge by lexical match and by similarity to an embedding of the question and declared physical conditions. It takes up to 20 candidates from each ranking, alternates lexical and semantic candidates by rank, and deduplicates by entry and revision. The embedding model is frozen Qwen3-Embedding-0.6B. A knowledge statement is delivered with its conditions; the model can open case or episode details, or request original views when they are available. A continuation keeps the selected versions and order fixed. The VLM uses current observations to check applicability and to set any scenespecific targets. An optional experience\_basis lists exact record identifiers and revisions that the VLM declares it used. The host verifies that those versions were delivered in the episode.

**Publishing a case or a knowledge revision.** The execution VLM calls manage\_memory to compare evidence or

organize a new interaction. The manager can return a qualified answer, retain a case while its broader relevance is unresolved, or propose a knowledge update. append\_refs links new support or counterevidence while preserving the statement and its conditions. A change to the statement, its scope, or an existing evidence link uses an explicit revision. Revision requires reading the retained case references at their recorded versions. In publish\_materials, an independent group contains the new cases and the edits that depend on them. The host checks source access, record versions, and configuration dependencies before committing that group. Those checks establish record consistency. Physical interpretation comes from the evidence examined by the models.

**Closing an episode.** When the execution VLM requests completion with finish\_task, the host checks the required fields and current observation reference. A call or environment limit can also end control. The host archives the executed prefix and any episode outline. With a writable library and remaining manager allowance, the memory agent can consolidate task-level knowledge and record a question whose answer depends on a later observation. This ques tion remains pending until reviewed against new evidence. The simulator’s native evaluator supplies the benchmark verdict, which is withheld from both models and the experience library.

## C. Prompt excerpts and evaluation settings

Listings C1 and C2 show excerpts from the execution and memory-management prompts used in the RoboDojo experiments. The simulation profile uses GPT-6-astra for execution and GPT-6.1-Sol for memory management. The host assembles the episode-specific task, public robot and sensor configuration, observations, measured state, tool results, and selected experience around these role instructions. Tool schemas specify the request fields separately. The memory agent receives a mode instruction and the sources visible to that request.

Listing C1. Execution VLM. Excerpts from the episode instructions.

```txt
Before committing an uncertain interaction, query if
historical body relations or responses could
change the action, chunk size or next
observation. Do not repeat a query for facts
already supplied.
End a plan where the next action depends on an
unconfirmed visual premise. A closing command
may be followed by a bounded diagnostic lift
before reviewing RGB; measured finger intervals
cannot certify holding.
When every required public goal is sufficiently
supported, use finish_task with the current
evidence and uncertainty.
```

13

<!-- page 14 of 17 -->

Table C1. Evaluation settings by study. The unit and update rule describe the library available during the reported trials.

| Study | Trial design | Library initialization and update rule |
| --- | --- | --- |
| RoboDojo suite | 50 rounds of 42 tasks. Up to 150 execution calls and 100 manager calls per episode, with the benchmark's task-specific environment step limits. | Empty at the start of each round. The 42 tasks share the library within that round. The execution model requests closure from its observations. Benchmark evaluation stays separate from both models. |
| Held-out layouts | Three seeds per task, with 35, 50, 40, and 35 test settings per seed for Play Stacking Toy, Make Toast, Deposit Coin, and Fill Pen Holder. | Each seed builds its own library on 20 randomly sampled settings (standard settings for Make Toast). The empty and populated libraries stay fixed and see the same remaining settings once each. |
| Control and library ablations | Three seeds. The control study uses 42 settings per seed; the library study uses 50 settings for each task and seed. | Each seed starts separately. Experience accumulates within each seed, and in the library study each task has a separate library. Library variants share the setting order and control configuration. |
| Franka fixed-budget trials | 10 trials per VLM agent and task, with 30/30/80/100 decisions for duck placement, apple pushing, writing, and pouring. | Empty at the start of each task. SNOwBALL can update after either outcome and carries its library across that task's trials. Native Codex shares the RGB-D cameras and low-level control. |
| Franka continual interaction | The first 10 successes per task, in order. Per-success token totals include both models' inputs and outputs and that trial's update. | Empty at the start of each task. Only successful attempts update the library. |
| Piper to UR and ARX | Five Piper sorting episodes. Each target to 100 execution and 50 manager calls per trial. | The empty library and Piper library are read-only on both runs 20 trials per condition, allowing up targets. The memory agent is available in both conditions. |

Listing C2. Memory agent. Excerpts from preparation, review, and episode-end consolidation, in that order.

```txt
Read complete statement views to select up to 12
useful knowledge IDs, most useful first; at most
two are inlined.
Answer the one consequential uncertainty. Start with
qualified statement views; detail is for a
specific missing provenance question or an
intended write requiring full-source permission.
Consolidate this ended episode from registered public
evidence before private evaluation. A
completion claim or resource boundary says why
execution stopped; neither certifies success.
```

The first instruction lets preparation supply a compact context prefix while leaving additional material available for targeted reads. Review starts from the pending decision. At closure, the manager scans the executed trace and opens the records that bear on any relation it proposes to retain.

Table C1 gives the library boundaries for the studies. In simulation, observation and memory requests count toward the execution-model call allowance. Each manager invocation can use several manager calls under the same episode allowance.

The held-out comparison measures the effect of supplying a task-specific library. The library ablations compare record structures and update rules as separate libraries accumulate

experience on matched sequences. The 50-round suite uses a library shared within each round and a macro-average over five RoboDojo dimensions. Leaderboard entries report the results of their respective evaluation protocols.

## D. Worked example: Make Toast

The instruction is “Pick up two slices of bread, place them into the toaster, and press the lever down.” We follow an illustrative rollout from the initial view to trace closure (Fig. D1). The rollout uses calibrated RGB-D, GPT-6-astra for execution, and GPT-6.1-Sol for memory management. The lever position is harder to judge while the hand is in contact, so withdrawal provides an additional view of the result.

**From the rack to the slots.** At preparation, the memory agent selects a knowledge entry about grasping the exposed thickness of an upright slice, lifting it, and checking support after withdrawal. The lever entry remains available for retrieval. The host supplies the full grasp-and-release entry in the initial context. The VLM requests a staged approach, closure, and diagnostic lift. It checks the preview, approves the cached plan, and receives a receipt for all 13 commands in that execution window. The returned wrist view shows the slice between the fingers after the lift. The execution VLM uses current images and measurements to guide insertion.

14

<!-- page 15 of 17 -->

Lever remains high (c) Separate release at the slot

(a) Make Toast rollout

![Image block](doc:8509033/tier:basic/page:15/block:3)

Initial scene

![Image block](doc:8509033/tier:basic/page:15/block:5)

Slice after lift

![Image block](doc:8509033/tier:basic/page:15/block:7)

Slot approach

![Image block](doc:8509033/tier:basic/page:15/block:9)

Final observation

(b) Testing and recovering the lever press

![Image block](doc:8509033/tier:basic/page:15/block:12)

![Image block](doc:8509033/tier:basic/page:15/block:13)

Lever lowered

![Image block](doc:8509033/tier:basic/page:15/block:15)

After clearance

![Image block](doc:8509033/tier:basic/page:15/block:17)

Before release

![Image block](doc:8509033/tier:basic/page:15/block:19)

Outward tilt

![Image block](doc:8509033/tier:basic/page:15/block:21)

Slice outside

Figure D1. Make Toast observations. (a) Head and wrist views from the worked example, from the starting scene through extraction, slot approach, and the final observation. (b) Wrist views in the same rollout after a press that left the lever high, during the later press, and after withdrawal. (c) A separate rollout shows a release with unconfirmed slot entry, outward tilt, and the slice later outside the toaster.

After it opens the gripper and withdraws, it checks that the toaster supports the slice. The execution trace contains a corresponding withdrawal observation for each slice.

**Consulting a source at the lever.** When the lever is still high after a press, the VLM queries which contact geometry previously produced displacement that persisted after withdrawal. It opens a selected conditional case and requests its head and wrist images from before and after the source interval. The source depicts a steeper, tilted closed-tip press. The VLM cites that observation in its action note and tries a steeper tilt in the current scene. All 12 commands in that move run, but the returned view shows that the lever remains high. The receipt records completion of the move, and the camera records the separate lever response.

**Reviewing the contact and checking the result.** The execution VLM asks the memory agent to compare successful prior presses with the current attempts. The manager suggests testing contact on the projecting lever with clearance from the casing and comparing the lever movement with the observed hand motion. The contact is obscured, so possible interference remains unresolved. The VLM evaluates lever position under load and after withdrawal. An open-jaw at-

tempt lowers the lever under load, and the lever returns near its earlier position after clearance. A later press approaches the exposed lever with closed fingertips and a nearly horizontal tool orientation. The execution VLM inspects the lowered lever, waits briefly, then withdraws and checks the lever again after separation (Fig. D1b).

**Closing the trace and revising knowledge.** The execution VLM submits a completion request grounded in its last view. The host records a final observation and archives the trace for consolidation. The benchmark evaluator records success for this rollout. The new evidence changes how the library describes the press. The original entry described tilted, wristforward contact that had displaced the lever in earlier scenes. The revised entry retains this precedent and adds the tilted press that left the lever high as counterevidence. It records the later successful contact as another observed configuration and retains the check after hand separation. The revised procedure checks the lever position after withdrawal to assess persistence and treats angle and dwell as properties of the observed press. The manager also updates the loading entry with the observed release into the second slot. A query about acquiring a slice retrieves this revision in the next rollout. Table D1 summarizes the decisions and evidence.

15

<!-- page 16 of 17 -->

Table D1. Selected decisions and evidence from the Make Toast example.

| Stage | Action or evidence read | Recorded output |
| --- | --- | --- |
| Preview and lift | Read the loading entry and approve the motion preview. | Full loading entry delivered, preview approved, 13 commands executed, slice lifted. |
| Slot support | Inspect each slice after release and withdrawal. | Views after release and withdrawal for the first and second slices. |
| Source inspection | Retrieve a conditional case and its before-and-after images. | Historical query, case selection, and delivered source views. |
| Lever response | Execute a tilted press and ask the memory agent to review the response. | Action informed by the source, measured execution, high lever, and manager review. |
| Final press and closure | Press with closed fingertips and inspect the lever Press and withdrawal, model closure request, final after withdrawal. | observation, and archived trace. |
| Knowledge revision | Review the retained evidence and consolidate the episode. | Updated lever and loading knowledge, followed by completed consolidation. |

The separate rollout in Fig. D1c illustrates how a case can extend the evidence for an existing check. The gripper was opened before the lower edge of the slice could be confirmed inside the slot. It tilted outward and was later seen outside the toaster. The manager added the resulting cases as evidence for an existing check of lower-edge entry, preserving the entry’s statement and conditions. The added evidence qualifies when to confirm the lower edge at the slot rim and when to inspect the slice after withdrawal.

## E. Reuse across control decisions

## E.1. Revising a button-press procedure across tasks

In Swap Blocks, the left arm pressed an orange button with empty, closed fingertips. The wrist views show the press and the open space between the hand and the button after withdrawal (Fig. E1a). The manager opened the corresponding records at episode end and published a reusable procedure for inspecting the button during the press and again after withdrawal. The initial statement covers the observed leftarm press on the orange button.

Press by Number asks for a sequence of red presses followed by a blue confirmation press. The manager selected the existing procedure at preparation. The execution VLM cited its exact revision when sending the first red press, with an observation under load before withdrawal. At consolidation, the memory agent opened the registered red and blue press and withdrawal views, their motion receipts, and selected depth measurements. It revised the same entry. The revision retained the orange-button evidence and extended the stated scope to the observed left-arm red presses and right-arm blue presses. The task instructions determine the sequence and number of presses. The reusable procedure describes how to inspect the physical response.

The same revision was later retrieved during Classify Objects by Language. The execution VLM judged it inapplicable to a thin wrapped chocolate bar and proposed an

open-jaw approach across the wrapper’s width. The planner rejected the first paired-arm path. The VLM then requested a right-arm-only approach. In the target press task, the record is an explicit basis for a motion. In the sorting task, the record is delivered and considered, while the current grasp is chosen from the object geometry.

## E.2. Adapting a recovery to the current geometry

When a perforated plate remained tilted high on a peg after release, the VLM regrasped an accessible edge along the incline and lifted the plate free. In a later layout, a ring remained tilted high on a peg under a similar configuration. The VLM retrieved the plate case and referred to it in choosing to regrasp and lift. It set the grasp using the ring’s current geometry, leveled the ring after clearing the peg, and remeasured the hole and peg before reinsertion. The ring remained seated after release and withdrawal. The shared prerequisite is an accessible edge on an object that remains tilted high after release.

A related recovery in Stack Blocks by Language involved a different physical constraint. After two rejected paths to the stack, the VLM reused a procedure from Stack Blocks. It placed the block on the table, regrasped it with the other arm, and completed the stack (Fig. E2a). Staging the object makes a new grasp available for the next attempt.

## E.3. Remeasuring a held tool after rotation

Store Tools in Toolbox supplied evidence that a held hammer can shift inside the gripper. In Pack Objects into Box, the VLM used this knowledge to remeasure the tool after rotation, then chose a placement pose using the new measurement (Fig. E2b). The change in the tool’s pose relative to the gripper is the transferable dependency. The current grasp establishes the offset used for placement, as in Eq. (3).

16

<!-- page 17 of 17 -->

**(a) Swap Blocks**

![Image block](doc:8509033/tier:basic/page:17/block:2)

Orange: approach

![Image block](doc:8509033/tier:basic/page:17/block:4)

Press

![Image block](doc:8509033/tier:basic/page:17/block:6)

After withdrawal

(b) Press by Number

![Image block](doc:8509033/tier:basic/page:17/block:9)

Left arm: red press

![Image block](doc:8509033/tier:basic/page:17/block:11)

After withdrawal

![Image block](doc:8509033/tier:basic/page:17/block:13)

Right arm: blue press

![Image block](doc:8509033/tier:basic/page:17/block:15)

After withdrawal

Figure E1. **Evidence for the button-press revision.** (a) The orange-button approach, contact, and withdrawal in Swap Blocks. (b) Press and withdrawal views for the red and blue buttons in Press by Number. The first red press uses the existing procedure. At episode end, the manager reads the new contact and withdrawal observations and revises the procedure.

## (a) Recovery by changing arms

![Image block](doc:8509033/tier:basic/page:17/block:19)

Block staged

![Image block](doc:8509033/tier:basic/page:17/block:21)

(b) Rechecking a held tool

Opposite-arm grasp

![Image block](doc:8509033/tier:basic/page:17/block:24)

Completed stack

![Image block](doc:8509033/tier:basic/page:17/block:26)

Source task

![Image block](doc:8509033/tier:basic/page:17/block:28)

Source wrist view

![Image block](doc:8509033/tier:basic/page:17/block:30)

Target task

![Image block](doc:8509033/tier:basic/page:17/block:32)

Target wrist view

Figure E2. **Decisions guided by earlier tasks.** (a) After staging a block on the table, the other arm can pick it up and complete the stack. (b) An interaction in Store Tools in Toolbox informed the decision to remeasure the held hammer after rotation in Pack Objects into Box. Head and wrist views show the grasp and the surrounding geometry in their respective tasks.

17