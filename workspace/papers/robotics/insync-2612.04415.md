<!-- page 1 of 21 -->

arXiv:2612.04415v1 [cs.RO] 1 Dec 2026

# INSYNC: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning

Junwei Yu<sup>1∗</sup> Tsung-Han Wu<sup>1∗</sup> Zirui Wang<sup>1</sup> Fangzhou Zhao<sup>1</sup> Guanyou Li<sup>1</sup> Joseph E. Gonzalez<sup>1</sup> Adam Yala<sup>1,2</sup> David M. Chan<sup>1†</sup> XuDong Wang<sup>1,3†‡</sup> Trevor Darrell<sup>1†</sup>

<sup>1</sup>UC Berkeley <sup>2</sup>UCSF <sup>3</sup>Duke University

 [**Project Page**](https://InSync-robotics.github.io) § [**Code**](https://github.com/InSync-robotics/InSync) [**Models & Data**](https://huggingface.co/insync-robotics)

## Abstract

Combining System 2 VLM planners with System 1 low-level policies is a powerful approach to agentic robotics. However, existing VLM planners often fail to track the outcomes of System 1 action execution, leading to commands that conflict with the current world state. To address this issue, we introduce INSYNC, the first reinforcement learning (RL) framework for agentic robotics to explicitly align System 2 planning with System 1 execution through turnlevel feedback. INSYNC extends GRPO with a world-state verifier that provides rewards at two stages. Before execution, the verifier checks whether proposed commands account for expected state changes; after execution, it checks whether subsequent plans adapt to actual execution outcomes. The verifier is used only during training, so the planner requires no privileged world-state information at inference. Our framework supports a wide range of lowlevel policies, including symbolic skill executors, VLAs, and WAMs. Across EB-ALFRED and RoboLab-120, INSYNC consistently outperforms existing RL baselines with up to 4.5× better training efficiency than GRPO. Furthermore, INSYNC generalizes to unseen environments and tasks, achieving at least 1.3× higher task success and 3× fewer planning inconsistencies than prior agentic RL methods on EB-Habitat. It also transfers across low-level policies from π<sub>0</sub>.5 to Cosmos3-Nano-Policy without further training.

## 1. Introduction

Recent agentic robotic systems widely adopt a dual-system architecture combining high-level planning with low-level execution. Inspired by studies of human cognition [18], this design leverages the complementary roles of slow, deliberate reasoning (System 2) and fast, automatic processing (System 1). In this setup, vision-language models

a) InSync: Turn-level RL aligns planning with execution

![Image block](doc:43efb07/tier:basic/page:1/block:11)

b) In-domain gains and zero-shot cross-policy transfer

![Chart block](doc:43efb07/tier:basic/page:1/block:13)

Zero-shot Cross-Policy

![Chart block](doc:43efb07/tier:basic/page:1/block:15)

![Chart block](doc:43efb07/tier:basic/page:1/block:16)

Figure 1. INSYNC aligns System 2 planning with System 1 execution. (a) In a dual-system agentic robotic learning, the System 2 VLM planner issues a command at each turn, and the System 1 low-level policy executes it. INSYNC trains the planner with turn-level rewards that penalize misalignment between planning and execution. (b) INSYNC substantially improves task success over the base VLM planner on EB-ALFRED and RoboLab-120 with vague instructions. The trained planner also generalizes to a different low-level policy without further training.

(VLMs) serve as System 2 planners that generate highlevel commands, while System 1 low-level policies execute them [8, 35]. These low-level policies range from pre-defined robotic skills [2] to vision-language-action models (VLAs) [3, 17] and world action models (WAMs) [53, 57].

This separation between planning and execution introduces a key challenge: existing VLM planners often fail to account for how policy execution changes the world. This misalignment between System 1 and System 2 leads to inconsistent commands and poor adaptation to execution feedback. As an example in Figure 2 (a), a planner may at-

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">\*Equal contribution. †Equal advising. ‡Project lead.</span></small>

1

<!-- page 2 of 21 -->

## a) System 2 planner often fall out of sync with System 1 low-level policy execution.

Example: Salad Preparation

![Image block](doc:43efb07/tier:basic/page:2/block:3)

b) InSync enables fine-grained RL through turn-level verifiable rewards.

![Image block](doc:43efb07/tier:basic/page:2/block:5)

Figure 2. INSYNC turns verifiable planning errors into fine-grained RL supervision. (a) Existing System 2 planners often fail to account for the evolving world state, leading to commands inconsistent with preceding actions or actual execution outcomes. As illustrated, the planner may attempt to pick up another object while already holding one, or incorrectly assume an object is held despite a failed grasp. (b) Conventional GRPO assigns episode-level success rewards shared across all turns. In contrast, INSYNC introduces a world-state verifier to identify inconsistent turns (red) and incorporates these turn-level penalties into group-based policy optimization, discouraging planning errors even in successful rollouts while preserving episode-level success reward.

tempt to pick up another object while already holding one, or proceed as if an object has been grasped despite receiving feedback that the grasp failed. Reinforcement learning (RL) post-training offers a natural approach to improving these planners. Existing RL approaches [11] rely on episode-level rewards that cannot identify such misalignment at individual turns. As a result, planning errors may go unpenalized in successful rollouts, while failed rollouts provide little guidance on which decisions went wrong.

We introduce **INSYNC**, the first RL framework for agentic robotics to explicitly align System 2 planning with System 1 execution through feedback on individual planning decisions. In addition to the task reward, INSYNC uses a world-state verifier to evaluate plans before and after execution. Before execution, the verifier checks if each proposed command accounts for the expected effects of earlier commands in the same plan. After execution, it checks if subsequent plans adapt to actual execution outcomes. As shown in Figure 2 (b), the verifier uses training-time world-

state information, like object locations and the robot’s holding state, to identify planning errors and assign credit to individual turns. The trained planner requires neither the verifier nor privileged state information at inference time.

We evaluate INSYNC across two agentic robotic control settings: EB-ALFRED with predefined robotic skills and RoboLab-120 with frozen pretrained VLA (π<sub>0</sub>.5) and WAM (Cosmos3) policies. On EB-ALFRED, INSYNC improves task success with two System 2 VLMs (Qwen3.5-4B and Gemma-4-E4B-it), outperforming GRPO by up to 11.0 percentage points and the strongest prior agentic RL baseline, GiGPO, by 4.0 points. On the vague-instruction set of RoboLab-120, INSYNC also improves performance with both VLA and WAM low-level policies, achieving 30.3% and 40.8% task success, respectively. Beyond in-domain performance, INSYNC learns transferable System 2 planning capabilities that generalize to unseen environments, achieving at least 1.3× higher task success and 3× fewer planning inconsistencies than prior agentic RL methods on

2

<!-- page 3 of 21 -->

EB-Habitat. The trained planner also transfers from $\pi _ { 0 . 5 }$ to Cosmos3-Nano-Policy without further training.

Our contributions are as follows:

1. We introduce **INSYNC**, the first agentic robotic RL framework to explicitly align System 2 planning with System 1 execution through a world-state verifier and turn-level rewards.

2. **INSYNC** consistently outperforms GRPO and prior agentic RL methods across diverse robotic policies (VLA/WAM), achieving 83.7% task success on EB-ALFRED (+11.0 points over GRPO) and 30.3% with $\pi _ { \mathrm { 0 . 5 } } \: ( \mathrm { V L A } )$ on RoboLab-120. With Cosmos3 (WAM), it achieves 40.8%, surpassing its native reasoner (28.6%) and GRPO (34.2%).

3. **INSYNC** learns transferable System 2 planning capabilities that generalize across environments, tasks, and low-level policies. On EB-Habitat and held-out Robo-Lab tasks, it achieves at least 1.17× higher task success and $3 \times$ fewer planning inconsistencies than GRPO. The planner generalizes from EB-ALFRED to EB-Habitat and transfers from $\pi _ { 0 . 5 }$ to Cosmos3-Nano-Policy without further training.

## 2. Aligning System 1 and System 2 through RL

We introduce INSYNC, an RL framework for agentic robotics that trains a System 2 VLM planner while keeping the System 1 policy fixed. The framework enables VLM planner to output language commands aligned with the state of VLA/WAM policies and the environment. We first describe the problem setup in Section 2.1. Then we introduce a world-state verifier that provides fine-grained reward signals for INSYNC training in Section 2.2, and finally present INSYNC RL training algorithm in Section 2.3.

## 2.1. Problem Setup

In agentic robotic tasks, a VLM planner directs a low-level policy to interact with an environment over multiple turns to complete a given task instruction g. At turn t, the VLM receives a camera observation $o _ { t }$ and the interaction history $h _ { t }$ of earlier turns. The policy $\pi _ { \theta }$ generates a language plan consist of $m _ { t }$ commands,

$$
y _ { t } = ( c _ { t , 1 } , \ldots , c _ { t , m _ { t } } ) \sim \pi _ { \theta } ( \cdot \mid g , h _ { t } , o _ { t } ) .\tag{1}
$$

The low-level policy executes the commands in $y _ { t }$ in order. After execution, the planner receives a new observation $\rho _ { t + 1 }$ , and the history is updated with $y _ { t }$ to form $h _ { t + 1 }$ . An episode succeeds when the task is completed and fails when the step budget is exhausted.

## 2.2. World-state Verifier

Prior agentic RL frameworks optimize task rewards, including outcome rewards and intermediate progress signals [46, 47]. However, the success reward is shared equally

across all turns of a rollout, so the planner receives no signal about which turns caused the outcome. This gap is particularly important in robotic control, where actions continually change object and robot states [2, 15, 27]. For example, if a grasp fails, a subsequent placement action becomes invalid even if the original plan was feasible. We therefore introduce a world-state verifier V that checks state consistency and provides fine-grained reward signals for training the System 2 planner.

**World-state verification.** The verifier tracks the world state and checks whether each planner command is consistent with it. We consider two types of System 1. With pre-defined skills, the planner chooses commands from a fixed set, such as “pick up the apple” or “open the fridge”. The simulator executes each skill and rejects invalid ones. Here, the verifier tracks object states, such as whether the fridge is open or the hand is occupied. It flags commands such as opening a fridge that is already open, picking up an object with an occupied hand, or repeating a rejected command when nothing has changed. With a low-level policy such as $\pi _ { 0 . 5 } ,$ the planner issues free-form language commands, and the policy does not report failures. Here, the verifier tracks object poses and the gripper state. It identifies the target object and the gripper state that each command requires, e.g., “drop the bottle into the pail” requires a bottle in the gripper. The verifier is rule-based and does not use a learned model or an LLM judge. Among 152 manually inspected commands flagged with learned policies, 144 are true inconsistencies. The verifier is only used during training, so the planner needs no privileged state at inference time. We provide the full verifier details in Appendix.

## 2.3. INSYNC RL Training Pipeline

**Training rollouts generation.** We optimize the VLM planner while keeping the low-level policy fixed. Algorithm 1 summarizes one training step. We first sample a start context $c = ( g , h _ { 0 } , o _ { 0 } )$ from our training data. Starting from this context, the planner interacts with the environment over multiple turns until the episode ends. We then use the resulting rollout and its success or failure outcome to optimize the policy $\pi _ { \theta }$ using RL.

The binary success reward tells us whether the full trajectory succeeds, but does not identify which planner decisions deserve credit or penalty. This observations inspires us to leverage the world-state verifier to generate turn-level fine-grained rewards for effective alignment of 2 systems.

**Reward design.** Each rollout is rewarded for task success and penalized for each verified inconsistency. For a rollout containing K turns, let $S \in \{ 0 , 1 \}$ indicate whether the task succeeds, and let $v _ { t }$ denote the number of inconsistencies introduced at turn t. The total inconsistency count is $\begin{array} { r } { V = \sum _ { t = 1 } ^ { K } v _ { t } } \end{array}$ . We define the trajectory-level total reward as $R = S   -   \lambda V ,$ where $\lambda \geq 0$ controls the penalty for each ver-

3

<!-- page 4 of 21 -->

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 INSYNC RL training.
Require: planner $\pi _ { \theta } ,$ planner initialization $\pi _ { \mathrm { r e f } }$ , world-state verifier $\mathcal { V } ,$ start contexts $\mathcal { D } ,$ group size $G ,$ batch size B
1: $\mathcal { B } \leftarrow \emptyset$
2: while $| \mathcal { B } | &lt; B$ do ▷ dynamic sampling
3: sample a start context $( g , h _ { 0 } , o _ { 0 } ) \sim \mathcal { D }$ from training data
4: for rollout $i = 1 , \ldots , G$ do
5: for turn $t = 1 , 2 , \ldots$ . until the episode ends do
6: the planner samples a plan $y _ { i , t } \sim \pi _ { \theta } ( \cdot \mid g , h _ { t } , o _ { t } )$ ; the low-level runs it and update V
7: $v _ { i , t } \leftarrow$ number of new inconsistencies V identifies in turn t ▷ checked against the world state
8: end for
9: $\begin{array} { r } { R _ { i } \gets S _ { i } - \lambda \sum _ { t } v _ { i , t } , } \end{array}$ , floored at $\phi$ if the task succeeds ▷ episode-level reward
10: end for
11: add the group to B unless $R _ { 1 } , \ldots , R _ { G }$ are all equal
12: end while
13: compute the advantage $A _ { i , t }$ of every turn in B ▷ Eq. 4: episode-level outcome, with penalty on inconsistent turns
14: update θ with a clipped policy-gradient loss on $A _ { i , t } ,$ a KL penalty to $\pi _ { \mathrm { r e f } }$ , and an entropy bonus
</div>

ified inconsistency. With $\lambda > 0 ,$ rollouts with the same task outcome receive different rewards when they differ in planning inconsistencies, so even uniformly successful or failed groups provide a learning signal. To preserve task completion as the primary objective, we apply a success floor ϕ:

$$
R \gets \operatorname* { m a x } ( R , \phi ) \quad { \mathrm { i f } } \quad S = 1 ,\tag{2}
$$

where $0 < \phi \leq 1$ . Here R is the final reward for the entire rollout, sharing across all turns.

**Rollout sampling and filtering.** We optimize the policy using GRPO [32]. For each start context, we sample a group of G rollouts, indexed by i. We use $S _ { i } ,   V _ { i } ,   K _ { i } ,$ , and $R _ { i }$ for the success indicator, inconsistency count, number of turns, and reward of rollout i, and $v _ { i , t }$ for its new inconsistencies at turn t. Following DAPO [55], we adopt dynamic sampling, which ignores groups whose rollouts receive identical rewards during training. With INSYNC, rollouts inside one group may contain different number of planning inconsistencies. Therefore, the reward variance for INSYNC is richer than standard GRPO. We update $\pi _ { \theta }$ using a clipped policy-gradient objective, a KL penalty relative to the reference policy $\pi _ { \mathrm { r e f } }$ , and a small entropy bonus.

**Turn-level fine-grained credit assignment.** GRPO gives every turn of a rollout the same advantage based on the task outcome. INSYNC computes a turn-level advantage $A _ { i , t }$ that shares the task outcome across turns and penalizes the turns the world-state verifier flags (Figure 2b). Thus, a successful rollout can still penalize its inconsistent turn while reinforcing the rest. To this end, we distribute the rollout’s total inconsistency penalty across its turns in proportion to the inconsistencies each turn introduces:

$$
w _ { i , t } =  \begin{cases} { v _ { i , t } / V _ { i } , } & { V _ { i } > 0 , } \\ { 1 / K _ { i } , } & { V _ { i } = 0 . } \\ \end{cases}\tag{3}
$$

Let $\bar { S } , \bar { R } ,$ and $\bar { K }$ denote the group means of task success, final reward, and number of turns. We assign turn t the

advantage

$$
A _ { i , t } = \bar { K } \left[ \frac { S _ { i } - \bar { S } } { K _ { i } } - ( S _ { i } - R _ { i } ) w _ { i , t } + \frac { \bar { S } - \bar { R } } { K _ { i } } \right] ,\tag{4}
$$

The first term spreads the group-relative success signal evenly over the turns following standard agentic RL pipeline. The second term is introduced by INSYNC, which applies the rollout’s penalty $S _ { i }   -   R _ { i }$ to its flagged turns according to $w _ { i , t }$ . The third adds back the group’s mean penalty, so the advantages stay centered. Each turn’s advantage is applied to all tokens of its response.

For example, consider two successful rollouts with two turns, using $\lambda ~=~ 0 . 5$ and $\phi ~ = ~ 0 . 2$ The first has no inconsistencies and receives reward 1; the second introduces one inconsistency in its first turn and receives reward 0.5. Their turn advantages are (+0.25, +0.25) and (−0.75, +0.25) respectively. The inconsistent turn receives negative credit, while the later successful response still receives positive credit. This design enables INSYNC to leverage both the episode-level success signal and the turn-level inconsistency penalty for effective RL training.

## 3. Experiments

Our experiments address two main questions: (1) **Effectiveness:** Does INSYNC outperform existing System 1–System 2 agentic robotic frameworks and standalone low-level policies? (2) **Generalization:** Does INSYNC learn transferable planning capabilities across unseen environments and different low-level policies, rather than overfitting to a specific execution interface?

## 3.1. Experimental Setup

We evaluate INSYNC in two System 1 settings: Embodied-Bench [52] with predefined symbolic skills and RoboLab-120 [51] with pretrained vision-language-action models

4

<!-- page 5 of 21 -->

Table 1. Results on EB-ALFRED. We report model performances on official 300 validation episodes. We report task success rate (SR) and planning inconsistency rate. INSYNC surpasses all previous embodied VLMs and agentic RL methods, achieving state-of-the-art results on open-weight models on EB-ALFRED.

| Model | SR (%) ↑ Inconsistency(%) ↓ |
| --- | --- |
| Proprietary models (reference) | 0.16 |
| GPT-6-Astra | 89.0 78.3 |
| GPT-5.6 | 0.54 |
| Prior work: Qwen2.5-VL |  |
| RoboGPT-R1-3B [26] |  |
| WAP-7B [34] | 55.3 62.7 |
| RoboAgent-3B [50] | 67.0 |
| Open-weight: Qwen3.5-4B | 12.57 |
| Base (SFT) | 63.3 |
| GRPO [32] | 72.7 |
| GiGPO [9] | 79.7 83.7 (+15.1%) |
| INSYNC (ours) | 2.18 (+71.5%) |
| Open-weight: Gemma-4-E4B-it Base (SFT) |  |
|  | 16.86 |
|  | 14.24 |
| GRPO [32] GiGPO [9] | 12.19 |
| INSYNC (ours) | 80.7 (+8.6%) 2.83(+80.1%) |

(VLAs) and world-action models (WAMs). Beyond indomain evaluation, we investigate zero-shot out of distribution (OOD) transfer emerging from INSYNC training. Across environments, we evaluate System 2 planners trained on EB-ALFRED on EB-Habitat, and planners trained on RoboLab-120 on LIBERO-PRO. We also test transfer across System 1 policies: a planner trained with one policy is deployed with another without retraining.

## 3.1.1. Predefined Symbolic Skills as System 1

**Benchmarks and evaluations.** We use Embodied-Bench [52] to examine INSYNC on high-level planning tasks with predefined symbolic skills as the System 1 policy. We consider EB-ALFRED for in-domain evaluation and EB-Habitat for OOD evaluation. Given a task instruction and visual observations, the System 2 planner generates sequences of symbolic commands executed by fixed skill System 1 at each turn. Execution stops when the sequence ends or a command is rejected. At next turn, the planner receives a new observation and the execution feedback, and generates the next sequence. An episode is counted as a failure if the planner does not complete the task within a budget of 30 commands, or if it issues 10 invalid commands. We report task success rate and planning inconsistency, the percentage of executed actions flagged by the verifier. This setting allows us to isolate gains in System 2 planning without the additional complexity of learned low-level policies.

**Training setup.** We use Qwen3.5-4B [29] and Gemma-4-E4B-it [42] as System 2 planners. Following RoboAgent [50], we replay expert trajectories from the ALFRED

training split in the EB-ALFRED simulator and use them for both SFT and RL. The training data contains 4,005 episodes with 19,819 SFT traces. We first finetune each planner with LoRA on all SFT traces for 1 epoch and initialize RL from the SFT checkpoint. The RL learning rate is set to 1e-6, with batch size and group size set to 8. We train planners with INSYNC RL algorithm for 150 steps on Qwen3.5-4B and 300 steps on Gemma-4-E4B-it.

**Baselines.** We compare with two groups of baselines: (1) prior embodied-planning methods developed on EmbodiedBench, including RoboGPT-R1 [26], WAP [34], and RoboAgent [50] and (2) agentic RL baselines, including GRPO [32] and GiGPO [9]. All agentic RL baselines are trained with the exact same SFT initialization and training configurations as INSYNC training, with dynamic sampling applied. We provide more details and results in Appendix.

## 3.1.2. VLAs and WAMs as System 1

**Benchmarks and evaluations.** We use RoboLab-120 [51] for in-domain evaluation and LIBERO-PRO [60] for OOD evaluation. On Robolab, we evaluate all 120 tasks with vague instructions, using three trials per task. For LIBERO-PRO, we follow prior work [59] to report success rates under the task and position perturbations on all four suites (LIBERO-10, -Spatial, -Object, and -Goal), using 10 initial states per task. On both benchmarks, we report task success rate and planning inconsistency, the percentage of planner decisions whose command is flagged by the verifier. Furthermore, we test if the System 2 planner trained on one low-level policy can be applied to different policies without additional training. Following VoLo [8], at each turn the System 2 planner receives the current exterior and wrist camera images, together with the exterior camera observations from up to five previous turns. It outputs free-form reasoning followed by a language command. The System 1 policy conditions on this command and generates action chunks that control the robot arm in simulation. The planner is queried again after every 150 control steps (10 s of robot time), which starts a new turn.

**Training setup.** We use $\pi _ { 0 . 5 }$ as the frozen low-level policy and train Qwen3.5-4B as the VLM planner. Our training environment contains 23 tasks from RoboLab-120, while the remaining 97 tasks are kept for held-out evaluation. To prevent the planner from memorizing a fixed scene layout, we randomly jitter the initial position of every manipulable object by up to ±5 cm at each reset during training, while evaluation uses the original fixed layout of the benchmark. Notably, to demonstrate the generalization of INSYNC, we do not conduct any in-domain SFT, e.g. on DROID [19], and start RL directly from the base Qwen model. We set the learning rate to 1e-6 and the batch size to 32 with group size 8, and conduct INSYNC RL training for 50 steps. For the WAM rows of Table 2, the planner is trained with Cosmos3- Nano-Policy as the frozen System 1 on the same 23 training

5

<!-- page 6 of 21 -->

Table 2. RoboLab-120 results under vague task instructions. We report success rate evaluated on all 120 RoboLab tasks. INSYNC outperforms standalone low-level policy and significantly improves from base VLM planner, demonstrating the effectiveness of aligning VLM planners with VLAs/WAMs.

| Method | SR (%) ↑ |
| --- | --- |
| VLA-based policy |  |
| π<sub>0.5</sub> [17] | 17.8 |
| VoLo [8] | 29.5 |
| Qwen3.5-4Bplanner on π<sub>0.5</sub> |  |
| Zero-shot | 13.9 |
| GRPO | 25.6 |
| GiGPO | 26.9 |
| INSYNC (ours) | 30.3 |
| WAM-based policy |  |
| DreamZero [53] | 14.9 |
| Cosmos3-Nano-Policy [1] | 20.6 |
| + native Cosmos3 reasoner | 28.6 |
| Atomic-WAM [36] | 31.6 |
| Qwen3.5-4Bplanner on Cosmos3-Nano-Policy |  |
| GRPO | 34.2 |
| INSYNC (ours) | 40.8 |

Table 3. Ablations on INSYNC RL components. We report task success rate (SR) and planning inconsistency rate on EB-ALFRED with Qwen3.5-4B. Simply adding the inconsistency penalty to the episode-level reward brings little gain, while turn-level credit assignment yields the largest improvement on both metrics.

| Components | SR (%) ↑ | Inconsistency (%) ↓ |
| --- | --- | --- |
| Zero-shot | 13.3 | 19.81 |
| SFT | 63.3 | 12.57 |
| SFT+GRPO | 72.7 | 7.65 |
| + inconsistency penalty | 75.7 | 7.85 |
| + turn-level credit (INSYNC) | 83.7 | 2.18 |

tasks (Section C.2.2).

**Baselines.** Our baselines include (1) standalone low-level System 1 policies [1, 3, 17], (2) existing System 1–System 2 agentic robotics frameworks [8, 36], and (3) agentic RL methods [9]. All baseline results are reported with official numbers or reimplemented with same training settings as INSYNC. We provide more details in Appendix.

## 3.2. Experimental Results and Analysis

We first compare overall performance across different System 1 interfaces and benchmarks in Section 3.2.1. Then, we test if INSYNC training can generalize to unseen tasks and environments in Section 3.2.3.

## 3.2.1. In-domain Evaluation Results

**Symbolic Skills as System 1.** As shown in Table 1, INSYNC outperforms all previous embodied VLMs and all agentic RL baselines consistently on EB-ALFRED. Comparing with GRPO, INSYNC improves success rate from

![Chart block](doc:43efb07/tier:basic/page:6/block:11)

Figure 3. INSYNC demonstrates effective RL training. We evaluated INSYNC and GRPO checkpoints on EB-ALFRED (Qwen3.5-4B) every 10 steps. We report task success rate (top) and planning-inconsistency rate (bottom). INSYNC outperforms GRPO at every evaluated checkpoint under the same RL step count and training FLOPs budget.

72.7% to 83.7% and reduce planning inconsistency by > 2×. Also, INSYNC performance gains are consistent across different VLM backbones. Notably, our posttrained Qwen-3.5-4B VLM achieves the state-of-the-art performance on EB-ALFRED across open-weight models, surpassing proprietary GPT-5.6 by 6.8%.

**VLAs and WAMs as System 1.** In Table 2, we report performances on Robolab-120 under vague task instructions. On a frozen VLA $\pi_{0.5},$ , INSYNC improves the base Qwen-3.5-4B model from 13.9% to 30.3% (> 2×) and surpasses GRPO by 4.7 points on success rate. With the WAM Cosmos3-Nano-Policy as System 1, the planner trained with it reaches 40.8%, 12.2 points above the native 8B Cosmos3 reasoner and 6.6 points above GRPO. The planner trained on $\pi _ { 0 . 5 }$ also transfers to Cosmos3-Nano-Policy without any further training, which we analyze in Section 3.2.4. It also outperforms existing agentic systems, including Atomic-WAM [36] and VoLo [8], which uses the proprietary Claude Opus 4.6 as its planner. This demonstrates the effectiveness of INSYNC on aligning VLMs with low-level policies.

## 3.2.2. Ablations and Analysis

**Ablations on INSYNC RL components.** We provide ablation studies on the components of INSYNC RL in Table 3 under the EB-ALFRED setup. We observe that standard GRPO with only an episode-level reward improves the VLM while leaving substantial planning inconsistency. We find that simply adding the inconsistency penalty found by the verifier to the episode-level reward yields little gain in success rate (72.7% vs. 75.7%) and no gain in planning in-

6

<!-- page 7 of 21 -->

(b) RoboLab / LIBERO-PRO

World State

Task: Clean up small bottles in the square pail

VLM Commands

![Image block](doc:43efb07/tier:basic/page:7/block:5)

Gripper empty

… has successfully picked up one of the large bottles and is positioned over … drop the large bottle into the square pail

GRPO

![Image block](doc:43efb07/tier:basic/page:7/block:9)

Gripper empty

… has successfully picked up one of the large bottles and is positioning it … drop the large bottle into the pail

![Image block](doc:43efb07/tier:basic/page:7/block:12)

Gripper empty

… has successfully picked up one of the small bottles and is positioning it … drop the large bottle into the pail

![Image block](doc:43efb07/tier:basic/page:7/block:15)

Gripper empty

… is in the process of cleaning up the small bottles … pick up the small bottles and place them in the square pail

## InSync

![Image block](doc:43efb07/tier:basic/page:7/block:19)

Holding a bottle

![Image block](doc:43efb07/tier:basic/page:7/block:21)

Holding a bottle

… has successfully picked up one small bottle and is positioned to place it … place the small bottle into the square pail

… is holding a small bottle with a white cap and is positioned over the grey … place the small bottle into the pail

Figure 4. Qualitative results on RoboLab. We show the inference episode of the GRPO planner (left) and the INSYNC planner (right) on the same task. We display the ground truth gripper state from the simulator. The GRPO planner repeatedly commands π0.5 to drop a bottle into the pail while the gripper is empty (red), while the commands of INSYNC stay consistent with the gripper state at every turn.

![Chart block](doc:43efb07/tier:basic/page:7/block:26)

![Chart block](doc:43efb07/tier:basic/page:7/block:27)

![Chart block](doc:43efb07/tier:basic/page:7/block:28)

![Chart block](doc:43efb07/tier:basic/page:7/block:29)

Figure 5. Zero-shot transfer to out-of-distribution environments and tasks. We report task success rate and planning inconsistency without further planner training. (a) EB-ALFRED-trained planners transfer to EB-Habitat with symbolic skills. (b) The Qwen3.5-4B planner trained on 23 RoboLab tasks is evaluated on the 97 held-out tasks and on LIBERO-PRO Task/Position perturbation. Across these settings, INSYNC is the only method that consistently improves success rates and reduces planning inconsistencies.

consistency (7.65% vs. 7.85%). Adding fine-grained turnlevel credit assignment, which attributes the penalty to the turns that deserve it, is the key improvement introduced by INSYNC. This reveals a key insight for aligning System 1 and System 2: VLMs should understand how System 2 execution affects the evolving world state. INSYNC provides a solution in this direction by introducing inconsistency as a fine-grained training signal.

**Training convergence and FLOPs.** To study the convergence behavior of INSYNC, we evaluate INSYNC and GRPO every 10 RL steps and report the learning curves in Figure 3. We observe that INSYNC outperforms GRPO on both success rate and planning inconsistency at every evaluated checkpoint. With only 30 steps, INSYNC already surpasses the best success rate GRPO reaches during the whole 150-step training (73.0% vs. 72.7%), which is 3.3× fewer RL steps. Similarly, INSYNC falls below the lowest planning inconsistency of GRPO with 3.8× fewer RL steps. We further compare the two methods under the same training compute. The verifier only reads the simulator state, so it adds no extra model forward or backward pass. INSYNC

uses 11% fewer training FLOPs than GRPO over the same 150 steps, because its rollouts are shorter with fewer tokens per trajectory. As a result, INSYNC reaches the best success rate and the lowest planning inconsistency of GRPO with 3.9× and 4.5× fewer training FLOPs.

## 3.2.3. Generalization to Unseen Environments and Tasks

We evaluate whether the planning improvements extend beyond the RL training distribution, using the protocols in Section 3.1. For symbolic skills, the EB-ALFRED-trained Qwen3.5-4B and Gemma-4-E4B-it planners are evaluated on EB-Habitat. For low-level policies, the Qwen3.5-4B planner trained with π<sub>0</sub>.5 on 23 RoboLab tasks is evaluated on the 97 held-out tasks and on LIBERO-PRO.

On EB-Habitat, INSYNC achieves the highest success rate and lowest planning inconsistency with both backbones (Figure 5a). On Gemma, GRPO and GiGPO improve indomain success, but their gains over SFT (Base) largely disappear after transfer. In contrast, INSYNC retains improvements in both task success and planning consistency, achieving a 35% relative improvement in success rate and a

7

<!-- page 8 of 21 -->

4× reduction in inconsistency compared to GiGPO.

The low-level policy evaluations show similar trends on held-out RoboLab tasks and LIBERO-PRO (Figure 5b). INSYNC achieves the highest success rate and lowest planning inconsistency among all baselines. On held-out Robo-Lab tasks, GRPO even produces more planning inconsistencies than the base Qwen3.5-4B model, whereas INSYNC reduces them by 2× relative to the base model.

These results also show a limitation of existing finegrained RL methods in agentic robotics. Although GiGPO assigns advantages at the turn level, its learning signal still comes from episode-level task outcomes. In contrast, INSYNC uses turn-level world-state verification to directly penalize misalignment between System 2 planners and System 1 policies. These suggest that addressing this misalign ment is important for generalization beyond training tasks.

![Chart block](doc:43efb07/tier:basic/page:8/block:4)

![Chart block](doc:43efb07/tier:basic/page:8/block:5)

Figure 6. Zero-shot transfer to a different System 1 policy. We directly deploy the planner trained with $\pi _ { 0 . 5 }$ on Cosmos3-Nano-Policy without further training, and report task success rate (left) and planning inconsistency (right) on RoboLab-120 with vague instructions. INSYNC applied to a 4B VLM outperforms GRPO and the native 8B Cosmos3 reasoner.

## 3.2.4. Generalization to Unseen Low-level Policies

We further test whether a VLM trained with one System 1 policy can be directly applied to another. We take the Qwen3.5-4B planner trained with the $\mathrm { V L A }   \pi _ { \mathrm { 0 . 5 } }$ and deploy it on the WAM Cosmos3-Nano-Policy without any training. In Figure 6, the planner trained by INSYNC improves the success rate of Cosmos3-Nano-Policy from 20.6% to 35.8%, outperforming both the GRPO planner (30.8%) and the native Cosmos3 reasoner (28.6%). INSYNC also keeps a much lower planning inconsistency than GRPO after the transfer (4.3% vs. 12.2%). This suggests that INSYNC learns to keep System 2 consistent with the world state and can directly transfer to any low-level policies.

## 4. Related Work

**Agentic Robotics.** Recent work builds robotic agents on top of foundation models. (1) Code as policy: an LLM writes programs that call perception and control APIs [16, 24], and recent coding agents further explore this paradigm with skill libraries [10, 58]. (2) System 2 only: a VLM plan ner selects predefined symbolic skills and replans with en-

vironment feedback [2, 15, 21, 52], constrained decoding guarantees that a generated plan satisfies action preconditions and goals [54], or a reasoning model is trained with RL to directly output robot actions without a low-level policy [40]. (3) System 1 + System 2: methods pair a highlevel VLM planner with a learned low-level policy, such as a VLA [3, 5, 17, 20] or a WAM [1, 53]. The planner guides execution through language commands [8, 12, 13, 35, 36] or visual latent plans [14]. (4) Harness-based self-improvement: Early agents used feedback from prior attempts to update episodic memory, as in Reflexion [37], or to refine executable programs and build a reusable skill library, as in Voyager [43]. Recent robotics systems use execution histories to revise the agent harness itself, including the rules that guide planning and recovery [31, 45]. To the best of our knowledge, INSYNC is the first RL framework to explicitly address the misalignment between System 2 planning and System 1 execution. By leveraging world-state verification, we train System 2 planners to account for how System 1 actions change the environment.

**Reinforcement Learning for Agentic Systems.** Recent agentic RL methods build upon general policy optimization algorithms such as PPO [30] and GRPO [32], with training techniques such as dynamic sampling from DAPO [55]. Training multi-turn agents introduces challenges in rollout selection, credit assignment, and intermediate reward design. RAGEN [46, 47] investigates informative rollout selection, while GiGPO [9] improves credit assignment through state-based step-level advantages. Other works explore turn-level credit assignment [23, 41, 61] and intermediate rewards based on visual state prediction, verifiers, or task-solving oracles [4, 39, 44, 56]. In robotics, RL has primarily focused on low-level policies [7, 22, 28], with relatively limited attention to high-level planners [10, 14, 36]. Different from prior work, INSYNC is the first RL framework to explicitly align System 2 planning with System 1 execution through turn-level world-state verification. This addresses a challenging yet largely overlooked problem in agentic robotics, where low-level policies continually change the world state, sometimes with unexpected outcomes that high-level planners must account for.

## 5. Conclusion

We identify the misalignment between System 2 planning and System 1 execution in dual-system agentic robotics, where VLM planners often fail to track how System 1 execution changes the world. We introduce INSYNC, a reinforcement learning framework that uses a world-state verifier to turn System 1 execution into turn-level feedback for System 2 planners. INSYNC demonstrates consistent gains with multiple kinds of System 1, including symbolic skills, $\operatorname { V L A s } ,$ and WAMs. The trained VLM planners further transfer to unseen environments and tasks, and unseen low-

8

<!-- page 9 of 21 -->

level policies without additional training. In future work, we plan to explore the co-training paradigm of System 1 and System 2 and extend INSYNC to code-as-policy robotic agents. We hope INSYNC can inspire future research on aligning System 1 and System 2 in agentic robotics.

## Acknowledgements

We thank Dengyuhan Dai for helping with figure design. We thank Zhiyang Jiang for the support throughout this project. We thank Yutian Chen, Junyi Zhang, Letian Fu, Berke Gokmen, Fiona Ryan, Heekyung (Anne) Lee, and ¨ Kumar Krishna Agrawal for their helpful discussions and feedback.

## LLM Usage Statement

We used LLMs to polish the writing of this paper and to assist with code implementation and experiments. All research ideas come from the authors. The authors have verified all LLM-assisted content and take full responsibility for the paper.

## References

[1] Niket Agarwal, Arslan Ali, Jon Allen, Martin Antolini, Adeline Aubame, Alisson Azzolini, Junjie Bai, Maciej Bala, Yogesh Balaji, Josh Bapst, et al. Cosmos 3: Omnimodal world models for physical ai. arXiv preprint arXiv:2606.02800, 2026. 6, 8, 12, 17

[2] Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, et al. Do as i can, not as i say: Grounding language in robotic affordances, 2022. 1, 3, 8

[3] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. π0: A vision-languageaction flow model for general robot control. arXiv preprint arXiv:2410.24164, 2024. 1, 6, 8

[4] Zitong Bo, Yue Hu, Jinming Ma, Mingliang Zhou, Junhui Yin, Yachen Kang, Yuqi Liu, Tong Wu, Diyun Xiang, and Hao Chen. Reinforced embodied planning with verifiable reward for real-world robotic manipulation. arXiv preprint arXiv:2509.25852, 2025. 8

[5] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control. arXiv preprint arXiv:2307.15818, 2023. 8

[6] Hanyang Chen, Mark Zhao, Rui Yang, et al. Era: Transforming vlms into embodied agents via embodied prior learning and online reinforcement learning. arXiv preprint arXiv:2510.12693, 2025. 15

[7] Kang Chen, Zhihao Liu, Tonghe Zhang, Zhen Guo, Si Xu, Hao Lin, Hongzhi Zang, Xiang Li, Quanlu Zhang, Zhaofei Yu, Guoliang Fan, et al. πrl: Online rl fine-tuning for

flow-based vision-language-action models. arXiv preprint arXiv:2510.25889, 2025. 8

[8] Siyi Chen, Hugo Hadfield, Alex Zook, Mikaela Angelina Uy, Chan Hee Song, Erwin Coumans, Xuning Yang, Faisal Ladhak, Qing Qu, Stan Birchfield, et al. Volo: A physical orchestrator for open-vocabulary long-horizon manipulation. arXiv preprint arXiv:2606.07723, 2026. 1, 5, 6, 8, 17

[9] Lang Feng, Zhenghai Xue, Tingcong Liu, and Bo An. Group-in-group policy optimization for LLM agent training, 2025. 5, 6, 8, 13, 15

[10] Letian Fu, Justin Yu, Karim El-Refai, Ethan Kou, Haoru Xue, Huang Huang, Wenli Xiao, Guanzhi Wang, Fei-Fei Li, et al. CaP-X: A framework for benchmarking and improving coding agents for robot manipulation. In ICML, 2026. 8

[11] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, Qihao Zhu, Runxin Xu, Ruoyu Zhang, Shirong Ma, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025. 2

[12] Yanjiang Guo, Yen-Jen Wang, Lihan Zha, and Jianyu Chen. Doremi: Grounding language model by detecting and recovering from plan-execution misalignment. In 2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 12124–12131. IEEE, 2024. 8

[13] Jiaheng Hu, Mohit Shridhar, Caden Lu, Dhruv Shah, Hao-Tien Lewis Chiang, Jie Tan, and Annie Xie. What matters in orchestrating robot policies: A systematic study of hierarchical VLA agents. arXiv preprint arXiv:2606.10267, 2026. 8

[14] Chi-Pin Huang, Yueh-Hua Wu, Min-Hung Chen, Frank Wang, and Fu-En Yang. Thinkact: Vision-language-action reasoning via reinforced visual latent planning. Advances in Neural Information Processing Systems, 38:92261–92281, 2025. 8

[15] Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, et al. Inner monologue: Embodied reasoning through planning with language models. arXiv preprint arXiv:2207.05608, 2022. 3, 8

[16] Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, and Li Fei-Fei. VoxPoser: Composable 3D value maps for robotic manipulation with language models. In CoRL, 2023. 8

[17] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. π0.5: a vision-language-action model with open-world generalization. arXiv preprint arXiv:2504.16054, 2025. 1, 6, 8, 12, 17, 18

[18] Daniel Kahneman. Thinking, fast and slow. Farrar, Straus and Giroux, 2011. 1

[19] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. Droid: A large-scale in-the-wild robot manipulation dataset. arXiv preprint arXiv:2403.12945, 2024. 5

9

<!-- page 10 of 21 -->

[20] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, et al. Openvla: An open-source vision-language-action model. arXiv preprint arXiv:2406.09246, 2024. 8

[21] Boyi Li, Philipp Wu, Pieter Abbeel, and Jitendra Malik. Interactive task planning with language models. Transactions on Machine Learning Research, 2025. 8

[22] Haozhan Li, Yuxin Zuo, Jiale Yu, Yuhao Zhang, Zhaohui Yang, Kaiyan Zhang, Xuekai Zhu, Yuchen Zhang, Tianxing Chen, Ganqu Cui, et al. Simplevla-rl: Scaling vla training via reinforcement learning. In International Conference on Learning Representations, 2026. 8

[23] Junbo Li, Peng Zhou, Rui Meng, Meet P. Vadera, Lihong Li, and Yang Li. Turn-PPO: Turn-level advantage estimation with PPO for improved multi-turn RL in agentic LLMs, 2025. 8

[24] Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, and Andy Zeng. Code as policies: Language model programs for embodied control. In ICRA, 2023. 8

[25] Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone. Libero: Benchmarking knowledge transfer for lifelong robot learning. Advances in Neural Information Processing Systems, 36:44776–44791, 2023. 12

[26] Jinrui Liu, Bingyan Nie, Boyu Li, Yaran Chen, Yuze Wang, Shunsen He, and Haoran Li. Robogpt-r1: Enhancing robot task planning with reinforcement learning. In Proceedings of the 25th International Conference on Autonomous Agents and Multiagent Systems, pages 2827–2837, 2026. 5, 15

[27] Zeyi Liu, Arpit Bahety, and Shuran Song. Reflect: Summarizing robot experiences for failure explanation and correction. arXiv preprint arXiv:2306.15724, 2023. 3

[28] Guanxing Lu, Wenkai Guo, Chubin Zhang, Yuheng Zhou, Haonan Jiang, Zifeng Gao, Yansong Tang, and Ziwei Wang. Vla-rl: Towards masterful and general robotic manipulation with scalable reinforcement learning. arXiv preprint arXiv:2505.18719, 2025. 8

[29] Qwen Team. Qwen3.5: Towards native multimodal agents, 2026. 5, 12

[30] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms, 2017. 8, 13

[31] SenseNova Team. SenseNova-RoboRSI: A unified framework for building, evaluating, and recursively improving embodied agents. [https : / / github . com / OpenSenseNova/SenseNova-RoboRSI](https://github.com/OpenSenseNova/SenseNova-RoboRSI), 2026. 8

[32] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024. 4, 5, 8, 13, 15

[33] Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. HybridFlow: A flexible and efficient RLHF framework, 2024. 12

[34] Junhao Shi, Zhaoye Fei, Siyin Wang, Qipeng Guo, Jingjing Gong, and Xipeng Qiu. World-aware planning narratives enhance large vision-language model planner. arXiv preprint arXiv:2506.21230, 2025. 5, 15

[35] Lucy Xiaoyang Shi, Brian Ichter, Michael Equi, Liyiming Ke, Karl Pertsch, Quan Vuong, James Tanner, Anna Walling, Haohuan Wang, Niccolo Fusai, et al. Hi robot: Open-ended instruction following with hierarchical visionlanguage-action models. arXiv preprint arXiv:2502.19417, 2025. 1, 8

[36] Shijun Shi, Zhe Liu, Zhi Hou, Yinan Chen, Tao Zhang, Kai Hu, Yong Liu, and Jiangning Zhang. Atomic-wam: Execution-grounded atomic-motion reasoning for world action models. arXiv preprint arXiv:2610.20157, 2026. 6, 8, 16, 17

[37] Noah Shinn, Federico Cassano, Ashwin Gopinath, Karthik Narasimhan, and Shunyu Yao. Reflexion: Language agents with verbal reinforcement learning. Advances in neural information processing systems, 36:8634–8652, 2023. 8

[38] Mohit Shridhar, Jesse Thomason, Daniel Gordon, Yonatan Bisk, Winson Han, Roozbeh Mottaghi, Luke Zettlemoyer, and Dieter Fox. Alfred: A benchmark for interpreting grounded instructions for everyday tasks. In 2020 IEEE/CVF conference on computer vision and pattern recognition (CVPR), pages 10737–10746. IEEE, 2020. 12, 13

[39] Reuben Tan, Baolin Peng, Zhengyuan Yang, Hao Cheng, Oier Mees, Theodore Zhao, Andrea Tupini, Isar Meijer, Qianhui Wu, Yuncong Yang, Lars Liden, Yu Gu, Sheng Zhang, Xiaodong Liu, Lijuan Wang, Marc Pollefeys, Yong Jae Lee, and Jianfeng Gao. Multimodal reinforcement learning with adaptive verifier for AI agents, 2025. 8

[40] Jiaming Tang, Zhuoyang Zhang, Junxian Guo, Fangzhou Zhao, Yilong Zhao, Zekai Li, Xingyang Li, Yuyang Zhao, Song Bian, Zhijian Liu, et al. Training reasoning models in simulation to natively use real robots. arXiv preprint arXiv:2611.18562, 2026. 8

[41] Leitian Tao, Baolin Peng, Wenlin Yao, Tao Ge, Hao Cheng, Mike Hang Wang, Jianfeng Gao, and Sharon Li. Trace: Turn-level reward assignment via credit estimation for longhorizon agents. arXiv preprint arXiv:2607.13988, 2026. 8

[42] Gemma Team, Sherif El Abd, Vaibhav Aggarwal, Robin Algayres, Alek Andreev, Olivier Bachem, Ian Ballantyne, Cormac Brick, Victor Carbune, Michelle Casbon, et al. Gemma ˘ 4 technical report. arXiv preprint arXiv:2607.02770, 2026. 5, 12

[43] Guanzhi Wang, Yuqi Xie, Yunfan Jiang, Ajay Mandlekar, Chaowei Xiao, Yuke Zhu, Linxi Fan, and Anima Anandkumar. Voyager: An open-ended embodied agent with large language models. arXiv preprint arXiv:2305.16291, 2023. 8

[44] Kangrui Wang, Pingyue Zhang, Zihan Wang, Yaning Gao, Linjie Li, Qineng Wang, Hanyang Chen, Chi Wan, Yiping Lu, Zhengyuan Yang, et al. VAGEN: Reinforcing world model reasoning for multi-turn VLM agents. In NeurIPS, 2025. 8

[45] Kailin Wang, Haoxiang Jie, Yaoyuan Yan, Zhiyou Heng, and Zhaosong Li. RegenHarness: A robot agent harness with evidence-gated recursive self-improvement. arXiv preprint arXiv:2609.27612, 2026. 8

10

<!-- page 11 of 21 -->

[46] Zihan Wang, Kangrui Wang, Qineng Wang, Pingyue Zhang, Linjie Li, Zhengyuan Yang, Xing Jin, Kefan Yu, Minh Nhat Nguyen, Licheng Liu, Eli Gottlieb, Yiping Lu, Kyunghyun Cho, Jiajun Wu, Li Fei-Fei, Lijuan Wang, Yejin Choi, and Manling Li. RAGEN: Understanding self-evolution in LLM agents via multi-turn reinforcement learning, 2025. 3, 8, 13, 15

[47] Zihan Wang, Chi Gui, Xing Jin, Qineng Wang, Licheng Liu, Kangrui Wang, Shiqi Chen, Linjie Li, Zhengyuan Yang, Pingyue Zhang, Yiping Lu, Jiajun Wu, Li Fei-Fei, Lijuan Wang, Yejin Choi, and Manling Li. RAGEN-2: Reasoning collapse in agentic RL. In Proceedings of the 43rd International Conference on Machine Learning, pages 126465–126497, 2026. 3, 8, 13, 15

[48] Di Wu, Jiaxin Fan, Junzhe Zang, Guanbo Wang, Wei Yin, Wenhao Li, and Bo Jin. Reinforced reasoning for embodied planning. arXiv preprint arXiv:2505.22050, 2025. 15

[49] Di Wu, Jiaxin Fan, Chloe Gu, Guanbo Wang, Wei Yin, Wenhao Li, and Bo Jin. On-policy reinforcement fine-tuning with offline reward for multi-step embodied planning. In Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 39277–39307, 2026. 15

[50] Peiran Xu, Jiaqi Zheng, and Yadong Mu. Roboagent: Chaining basic capabilities for embodied task planning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 15276–15290, 2026. 5, 13, 15

[51] Jenai Xuning Yang, Rishit Dagli, Alex Zook, Hugo Hadfield, Ankit Goyal, Stan Birchfield, Fabio Ramos, and Jonathan Tremblay. Robolab: A high-fidelity simulation benchmark for analysis of task generalist policies. arXiv preprint arXiv:2604.09860, 2026. 4, 5, 12

[52] Rui Yang, Hanyang Chen, Junyu Zhang, Mark Zhao, Cheng Qian, Kangrui Wang, Qineng Wang, Teja Venkat Koripella, Marziyeh Movahedi, Manling Li, Heng Ji, Huan Zhang, and Tong Zhang. EmbodiedBench: Comprehensive benchmarking multi-modal large language models for vision-driven embodied agents, 2025. 4, 5, 8, 12

[53] Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, et al. World action models are zero-shot policies, 2026. 1, 6, 8, 17

[54] Gwen Yidou-Weng, Edward Sun, Tianyi Ma, Metin Alp Dogan, Benjie Wang, Allen Peng, Guy Van den Broeck, and Yuchen Cui. Meta-ctrl: Guaranteed plan generation by decoupling syntactic and semantic constraints. In Conference on Robot Learning (CoRL), 2026. 8

[55] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong Liu, Juncai Liu, Lingjun Liu, et al. Dapo: An open-source llm reinforcement learning system at scale. Advances in Neural Information Processing Systems, 38:125532–125554, 2025. 4, 8, 13

[56] Huining Yuan, Zelai Xu, Huaijie Wang, Xiangmin Yi, Jiaxuan Gao, Xiao-Ping Zhang, Yu Wang, Chao Yu, and Yi Wu. Verifiable process rewards for agentic reasoning. arXiv preprint arXiv:2605.10325, 2026. 8

[57] Tianyuan Yuan, Zibin Dong, Yicheng Liu, and Hang Zhao. Fast-wam: Do world action models need test-time future imagination? arXiv preprint arXiv:2603.16666, 2026. 1

[58] Junyi Zhang, Jiaxin Ge, Hanjun Yoo, Letian Fu, Zihan Yang, Yaowei Liu, Raj Saravanan, Shaofeng Yin, Justin Yu, Dantong Niu, et al. Playful agentic robot learning. arXiv preprint arXiv:2606.19419, 2026. 8

[59] Yixian Zhang, Huanming Zhang, Feng Gao, Xiao Li, Zhihao Liu, Yi Nie, Chunyang Zhu, Jiaxing Qiu, Yuchen Yan, Jiyuan Liu, et al. Harness vla: Steering frozen vlas into reliable manipulation primitives via memory-guided agents. arXiv preprint arXiv:2607.08448, 2026. 5, 17

[60] Xueyang Zhou, Yangming Xu, Guiyao Tie, Yongchao Chen, Guowen Zhang, Duanfeng Chu, Pan Zhou, and Lichao Sun. LIBERO-PRO: Towards robust and fair evaluation of visionlanguage-action models beyond memorization, 2025. 5, 12

[61] Yifei Zhou, Song Jiang, Yuandong Tian, Jason Weston, Sergey Levine, Sainbayar Sukhbaatar, and Xian Li. Sweetrl: Training multi-turn llm agents on collaborative reasoning tasks. arXiv preprint arXiv:2503.15478, 2025. 8

11

<!-- page 12 of 21 -->

# INSYNC: Aligning System 1 and System 2 in Agentic Robotics via Reinforcement Learning

Supplementary Material

## Appendix

The supplementary material is organized as follows:

• Appendix A: code and data release, licensing, ethical considerations, and limitations.

• Appendix B: implementation details and additional experiments on EB-ALFRED (symbolic skills as System 1), including the EB-Habitat transfer evaluation.

• Appendix C: implementation details and additional experiments on RoboLab-120 (VLAs / WAMs as System 1), including LIBERO-PRO and cross-policy transfer.

• Appendix D: qualitative examples.

## A. Code, Licensing, Ethics, and Limitations

## A.1. Code and Data Availability

Our training and evaluation code, including both worldstate verifiers, is available at [https : / / github . com / InSync - robotics / InSync](https://github.com/InSync-robotics/InSync), and our planner checkpoints and SFT and RL data at [https://huggingface.co/insync-robotics](https://huggingface.co/insync-robotics).

## A.2. Dataset and Model Licensing

Table A.1 summarizes the licenses of third-party assets used in this work. We comply with their original licensing and attribution requirements. Although EmbodiedBench does not specify a license, its authors have clarified that academic research use is permitted, but redistribution is not. Proprietary models from the GPT and Claude families are accessed through their public APIs for evaluation only, and their outputs will not be redistributed.

## A.3. Ethical Considerations

INSYNC is developed for research on VLM-based robotic planning. Our experiments do not involve human subjects or personal data. While INSYNC reduces planning inconsistencies, it does not explicitly address robotic safety. Safe real-world deployment would require additional safety mechanisms beyond the scope of this work.

## A.4. Limitations

**Verifier coverage and generalization.** Our world-state verifiers check a predefined set of inconsistency types for symbolic skills (Table B.1) and for learned VLA and WAM policies (Table C.1). Planning errors outside these types (e.g., choosing the wrong object for a vaguely specified goal) receive supervision only through the task reward, and

Table A.1. Third-party assets and their licenses. Licenses are reported based on official repositories and model cards.

| Asset | Use in this work | License |
| --- | --- | --- |
| EB-ALFRED |  |  |
| EmbodiedBench [52] | benchmark | Not stated |
| ALFRED [38] | SFT and RL data | MIT |
| AI2-THOR | simulator | Apache-2.0 |
| EB-Habitat |  |  |
| EmbodiedBench [52] | benchmark | Not stated |
| Habitat-Sim, Habitat-Lab | simulator | MIT |
| RoboLab-120 |  |  |
| RoboLab [51] | benchmark | Apache-2.0 |
| Isaac Lab | simulation framework | BSD-3-Clause |
| Isaac Sim | simulator | Apache-2.0 |
| LIBERO-PRO |  |  |
| LIBERO [25] | base suites | MIT |
| LIBERO-PRO [60] | benchmark | MIT |
| robosuite, MuJoCo | simulator | MIT, Apache-2.0 |
| Models |  |  |
| Qwen3.5-4B [29] | System 2 planner | Apache-2.0 |
| Gemma-4-E4B-it [42] | System 2 planner | Apache-2.0 |
| π<sub>0.5</sub> [17] | System 1 (VLA) | Apache-2.0 |
| Cosmos3-Nano, | System 1 (WAM) and | OpenMDW-1.1 |
| Cosmos3-Nano-Policy [1] | native reasoner |  |
| Training software |  |  |
| verl [33], vLLM | RL training, rollouts | Apache-2.0 |

the inconsistency rate does not measure them. Furthermore, our experiments rely on privileged simulator world states for verification during training. While similar feedback could potentially be obtained from real-world sensor observations, we have not explored this setting. While we show transfer across environments, tasks, and low-level policies, further investigation is needed to understand how far these improvements generalize to more diverse settings.

**Ambiguity of natural-language commands.** In the learned-policy setting, System 2 communicates with System 1 through natural-language instructions, which different policies may interpret differently (e.g., which object a phrase refers to, or when a placement counts as complete). Our cross-policy experiments demonstrate that the learned planning improvements can transfer across different System 1 policies, but do not eliminate ambiguities in how these policies interpret commands. Future work could address this limitation by jointly optimizing the planner and lowlevel policy or adopting code-as-policy interfaces with more precisely defined command semantics.

12

<!-- page 13 of 21 -->

## B. EB-ALFRED Experiments

## B.1. Implementation Details

## B.1.1. SFT and RL Data

**SFT data.** Following RoboAgent [50], we construct our SFT data from the expert demonstrations in the ALFRED training split [38], which contains 6,574 trajectories and does not overlap with the ALFRED validation tasks used in EB-ALFRED. We convert each expert plan into EB-ALFRED skills, replay it in the simulator with rule-based repair of rejected actions, and record the egocentric observation after every action. We retain the 4,005 episodes in which the task is completed and a second replay produces identical outcomes and observations. From each episode, we extract traces, each taking a history prefix and the current observation as input and a reflection plus the expert’s remaining plan as the target, in EB-ALFRED’s JSON output format. This gives us 19,819 traces used during SFT.

**RL start states.** Each RL rollout starts from a prefix of a task episode, which is replayed in the simulator to restore the corresponding state. The start-state buffer contains 3,618 prefixes from 1,577 episodes, including first steps, short prefixes, and prefixes ending in a rejected action, and is shared by all multi-turn RL runs. Inconsistencies that already occur within a prefix are excluded from the reward.

## B.1.2. Symbolic-Skill World-State Verifier

**State.** Before each executed action $a _ { k } ,$ the verifier reads the THOR metadata snapshot $s _ { k }$ and the executed history $h ,$ including the actions, their success flags, and the simulator feedback. It tracks the following three quantities:

• the held object $\operatorname { h e l d } ( s _ { k } )$ , read from $s _ { k }$ , which is ∅ if the hand is empty;

• the set of containers opened by the agent, $\mathcal { O } _ { \mathrm { a g e n t } }$ , where a container is added when the agent successfully opens it and removed when the agent successfully closes it;

• a state key for repeated error,

$$
\begin{array} { r } { \kappa ( s ) = ( \mathrm { h e l d \: o b j e c t , \: a g e n t \: p o s e } , \quad } \\ { \mathrm { o p e n \: c o n t a i n e r s , \: s l i c e d \: o b j e c t s } ) , \quad } \end{array}
$$

where the agent pose consists of the position, rotation, and camera angle. Two attempts of the same action with the same κ are considered to be made in the same state.

Since the verifier relies only on the simulator state and the executed actions rather than the planner’s text, it evaluates all models in the same way, including untrained and proprietary models.

**Rules.** Table B.1 lists the complete rule set, and an executed action is considered inconsistent if it matches at least one rule. Each rule flags a contradiction with a state that the planner either changed itself or was informed of through

execution feedback. Single-turn errors (hand-full pickup, hand-empty put, open opened object, and close closed object) contradict the state implied by the planner’s own earlier commands, whereas multi-turn errors (repeated error) ignore a rejection reported by the simulator in an earlier turn. Each plan is executed until its first rejected action, and only executed actions are scored.

## B.1.3. SFT and RL Training Configurations

**SFT.** We fine-tune each backbone (Qwen/Qwen3.5-4B and google/gemma-4-E4B-it) with LoRA adapters on the language model for one epoch, applying the loss only to the target JSON. All hyperparameters are listed in Table B.2.

**RL.** RL is initialized from the SFT model and updates all planner parameters. Each training step samples 8 start states with 8 rollouts each. Advantages are computed following Equation 4, and groups with identical rewards are discarded via dynamic sampling [55]. We optimize the PPO clipped objective [30] with a KL penalty toward the SFT model, and set $\lambda   =   0 . 5$ and $\phi   =   0 . 2$ . We train for 150 steps on Qwen and 300 steps on Gemma, evaluate every 10 steps, and report the checkpoint with the highest overall SR.

## B.1.4. Baseline Implementation

All agentic RL baselines share the same SFT initialization, start-state buffer, multi-turn rollout protocol, decoding settings, dynamic sampling, optimizer, KL and entropy coefficients, batch and group sizes, number of training steps, and checkpoint selection rule as INSYNC (Table B.2). They differ only in the reward and the advantage estimator, and none of them has access to the verifier.

**GRPO.** Outcome-only multi-turn GRPO [32] uses the binary task reward $R _ { i }   =   S _ { i }$ , which is equivalent to $\lambda   =   0 .$ Every turn of a rollout receives the same group-relative advantage, distributed evenly across turns as $A _ { i , t } = \bar { K } ( S _ { i } -$ $\bar { S } ) / K _ { i }$ With dynamic sampling, only groups containing both successes and failures contribute to the update.

**GiGPO.** GiGPO [9] augments the episode-level GRPO advantage with a step-level advantage, computed by grouping turns from different rollouts that share the same environment state. Its rewards are still derived solely from task outcomes. All other settings follow the GRPO baseline, with the same training configuration for Qwen and Gemma.

**RAGEN and RAGEN-2.** Rollout filtering is another common technique in agentic RL. On Qwen3.5-4B, we further re-implement two filtering-based baselines in our setup, both trained from the same SFT checkpoint with the outcome-only reward. RAGEN [46] (StarPO-S) retains the groups in the top 25% of within-group reward standard deviation, while RAGEN-2 [47] retains the groups in the top 90% and discards zero-variance groups without refilling. Since neither improves over GRPO with dynamic sampling

13

<!-- page 14 of 21 -->

Table B.1. Complete rule set of the symbolic-skill verifier for EB-ALFRED. s denotes the THOR snapshot taken immediately before the action is executed, $\mathcal { O } _ { \mathrm { a g e n t } }$ the set of containers opened by the agent itself, and $\kappa ( s )$ the state key defined in the text. The reward counts every error type an action matches, while the inconsistency rate (Equation B.1) counts each action once.

| Error type | Flagged when | Not flagged |
| --- | --- | --- |
| Hand-full pickup | action is pi ck up(X) and held(s) ≠ ∅, regardless of the reason the simulator gives for the rejection |  |
| Hand-empty put | action is put down or drop the object in hand and held(s) = ∅ |  |
| Open opened object | $r \in \mathcal { O } _ { \mathrm { a g e n t } }$ action is open(r) and | containers that are open but were not opened by the agent containers the agent has not closed itself |
| Close closed object | action is close(r), r ∉ Oagent, and an earlier close(r) by the agent succeeded |  |
| Repeated error | action string is identical to one the simulator rejected earlier in the episode, has not succeeded since, and κ(s) equals the key before the rejected attempt | a retry after any change of κ |

Table B.2. Training hyperparameters for EB-ALFRED. Shared by both backbones unless otherwise noted.

| Hyperparameter | Value |
| --- | --- |
| SFT |  |
| Adapter | LoRA, r = 32, α = 64, dropout 0.05 |
| Training traces | 19,819 |
| Epochs | 1 |
| Effective batch size | 64 |
| Optimizer | AdamW, lr 10<sup>-4</sup>, cosine, 3% warm-up |
| Gradient clipping | 1.0 |
| Precision | bf16, gradient checkpointing |
| RL |  |
| Start contexts per step (B) | 8 / 8 |
| / group size (G) |  |
| Penalty λ / success floor ϕ | 0.5 / 0.2 |
| Dynamic sampling | drop groups with equal rewards |
| PPO epochs / clip ratio | 1 / 0.2 |
| Loss aggregation | token mean |
| KL to SFT model (k<sub>3</sub>) / | 0.03 / 0.003 |
| entropy bonus |  |
| Optimizer | 8-bit AdamW, lr 10<sup>-6</sup> constant, no warm-up |
| Weight decay / gradient | 0.01 / 1.0 |
| clipping |  |
| Rollout temperature / | 1.0 / 1.0 |
| top-p |  |
| Max prompt / response | 8,192 / 1,280 |
| tokens per turn |  |
| Model context length | 10,240 |
| Max turns / executed / | 12 / 30 / 10 |
| invalid actions |  |
| Max actions per plan | 25 |
| Training steps | 150 (Qwen), 300 (Gemma) |
| Evaluation interval | 10 steps |

(Section B.2.2), we do not include them in the remaining experiments.

**Other models.** Proprietary models are evaluated through their APIs with default decoding settings, using the same prompt, harness, episodes, and verifier. They serve as references rather than matched comparisons. Results of prior work are taken from the corresponding papers, which use their own data and evaluation protocols.

## B.1.5. Evaluation Protocols and Inconsistency Metrics

**EB-ALFRED.** We evaluate on the 300 EB-ALFRED validation episodes (50 per subset) in a zero-shot setting, with at most 30 executed actions per episode. Trained models use greedy, JSON-grammar-constrained decoding with thinking disabled. Each RL run is evaluated every 10 steps, and we report the checkpoint with the highest overall SR, from which all metrics in the same row are computed. The reported numbers are obtained from a single re-evaluation of the selected checkpoints after training.

**Inconsistency metrics.** The planning inconsistency rate (Inconsist.) is defined as the percentage of executed actions flagged by the verifier, where an action matching multiple rules is counted once:

$$
\mathrm { I n c } _ { \mathrm { a c t } } = \frac { | \{ a \in \mathcal { A } : \mathrm { ~ } a \mathrm { \; m a t c h e s \; } \geq 1 \mathrm { \; r u l e } \} | } { | \mathcal { A } | } \times 1 0 0 ,\tag{B.1}
$$

where A denotes the set of executed actions across all 300 episodes. Confidence intervals are computed as 95% bootstrap intervals over episodes with 2,000 resamples.

**EB-Habitat (OOD).** We evaluate the EB-ALFRED checkpoints on the 300 EB-Habitat episodes without any training on Habitat, using EB-Habitat’s standard 10-shot prompt and greedy decoding. Inconsistencies are measured by a Habitat port of the five error types in Table B.1 and reported as violations per 100 executed actions.

## B.2. Additional Results and Analyses

## B.2.1. Full and Per-Category Results

Table B.3 extends Table 1 in the main paper with per-subset success rates, additional proprietary models, and additional prior work.

**Statistical significance.** All reported numbers are point estimates over the 300 evaluation episodes. On 95% bootstrap confidence intervals (Section B.1.5), the SR of INSYNC lies above the intervals of all open-weight baselines.

**Per-category analysis.** INSYNC improves over SFT in every category on both backbones. The largest gains appear

14

<!-- page 15 of 21 -->

Table B.3. Full EB-ALFRED results by subset (%). Inconsist. denotes the planning inconsistency rate (Equation B.1), as in Table 1. Results of prior work are taken from the cited papers, and <sup>∗</sup>denotes the five-subset average excluding Long. – denotes metrics that are not reported or not evaluated. Bold denotes the best result within each open-weight block.

<table><tr><td></td><td colspan="2">Overall</td><td colspan="6">SR by subset ↑</td></tr><tr><td>Model</td><td>SR↑</td><td>Inconsist.↓</td><td>Base</td><td>Common</td><td>Complex</td><td>Visual</td><td>Spatial</td><td>Long</td></tr><tr><td colspan="9">Proprietary models (reference)</td></tr><tr><td>GPT-6-Astra</td><td>89.0</td><td>0.16</td><td>96.0</td><td>98.0</td><td>86.0</td><td>82.0</td><td>86.0</td><td>86.0</td></tr><tr><td>GPT-5.6</td><td>78.3</td><td>0.54</td><td>86.0</td><td>84.0</td><td>76.0</td><td>70.0</td><td>74.0</td><td>80.0</td></tr><tr><td>GPT-5</td><td>63.3</td><td>1.62</td><td>70.0</td><td>64.0</td><td>66.0</td><td>74.0</td><td>54.0</td><td>52.0</td></tr><tr><td>Claude Opus 5</td><td>89.0</td><td>0.90</td><td>96.0</td><td>88.0</td><td>90.0</td><td>86.0</td><td>84.0</td><td>90.0</td></tr><tr><td>Claude Sonnet 5</td><td>72.3</td><td>1.89</td><td>84.0</td><td>72.0</td><td>74.0</td><td>74.0</td><td>60.0</td><td>70.0</td></tr><tr><td colspan="9">Prior work: Qwen2.5-VL</td></tr><tr><td>REBP-7B [48]</td><td>35.6</td><td></td><td>54.0</td><td>42.0</td><td>46.0</td><td>28.0</td><td>38.0</td><td>6.0</td></tr><tr><td>WAP-7B [34]</td><td>62.7</td><td></td><td>66.0</td><td>62.0</td><td>70.0</td><td>56.0</td><td>52.0</td><td>70.0</td></tr><tr><td>ERA-3B [6]</td><td>65.2*</td><td></td><td>72.0</td><td>54.0</td><td>72.0</td><td>62.0</td><td>66.0</td><td></td></tr><tr><td>RoboGPT-R1-3B [26]</td><td>55.3</td><td></td><td>62.0</td><td>56.0</td><td>64.0</td><td>50.0</td><td>50.0</td><td>50.0</td></tr><tr><td>RoboAgent-3B [50]</td><td>67.0</td><td></td><td>72.0</td><td>48.0</td><td>64.0</td><td>78.0</td><td>60.0</td><td>80.0</td></tr><tr><td>ORBIT-7B [49]</td><td>72.4*</td><td></td><td>86.0</td><td>62.0</td><td>82.0</td><td>72.0</td><td>60.0</td><td></td></tr><tr><td colspan="9">Open-weight: Qwen3.5-4B</td></tr><tr><td>Base (SFT)</td><td>63.3</td><td>12.57</td><td>74.0</td><td>64.0</td><td>60.0</td><td>70.0</td><td>64.0</td><td>48.0</td></tr><tr><td>RAGEN [46]</td><td>73.0</td><td>8.94</td><td>86.0</td><td>72.0</td><td>84.0</td><td>58.0</td><td>56.0</td><td>82.0</td></tr><tr><td>RAGEN-2 [47]</td><td>66.3</td><td>10.12</td><td>80.0</td><td>64.0</td><td>72.0</td><td>58.0</td><td>60.0</td><td>64.0</td></tr><tr><td>GRPO [32]</td><td>72.7</td><td>7.65</td><td>92.0</td><td>68.0</td><td>90.0</td><td>70.0</td><td>64.0</td><td>52.0</td></tr><tr><td>GiGPO [9]</td><td>79.7</td><td>4.92</td><td>92.0</td><td>70.0</td><td>86.0</td><td>70.0</td><td>74.0</td><td>86.0</td></tr><tr><td>INSYNC (ours)</td><td>83.7</td><td>2.18</td><td>94.0</td><td>84.0</td><td>88.0</td><td>74.0</td><td>80.0</td><td>82.0</td></tr><tr><td colspan="9">Open-weight: Gemma-4-E4B-it</td></tr><tr><td>Base (SFT)</td><td>55.7</td><td>16.86</td><td>70.0</td><td>54.0</td><td>64.0</td><td>62.0</td><td>58.0</td><td>26.0</td></tr><tr><td>GRPO [32]</td><td>74.3</td><td>14.24</td><td>88.0</td><td>68.0</td><td>80.0</td><td>56.0</td><td>74.0</td><td>80.0</td></tr><tr><td>GiGPO [9]</td><td>69.7</td><td>12.19</td><td>78.0</td><td>60.0</td><td>74.0</td><td>62.0</td><td>66.0</td><td>78.0</td></tr><tr><td>INSYNC (ours)</td><td>80.7</td><td>2.83</td><td>90.0</td><td>72.0</td><td>80.0</td><td>80.0</td><td>76.0</td><td>86.0</td></tr></table>

on Long Horizon, with improvements of +34 points on Qwen (48→82) and +60 points on Gemma (26→86). This is consistent with the fact that long-horizon episodes contain more turns in which the planner can lose track of the world state. Compared with GRPO, the largest gains are again on Long Horizon for Qwen (+30) and on Visual Appearance for Gemma (+24). However, the gains are not uniform across categories. Qwen INSYNC trails GRPO by 2 points on Complex Instruction and GiGPO by 4 points on Long Horizon, while Gemma INSYNC only ties GRPO on Complex Instruction. Overall, the aggregate improvement reflects broad gains across categories rather than dominance on every subset.

## B.2.2. Rollout Filtering-Based RL Baselines

Rollout filtering changes which groups the policy learns from, but leaves the reward unchanged. On Qwen, neither filtering-based baseline improves over GRPO with dynamic sampling (Table B.3). RAGEN reaches an SR comparable to GRPO (73.0% vs. 72.7%) but a higher inconsistency rate (8.94% vs. 7.65%), while RAGEN-2 reaches 66.3% SR, close to the SFT model (63.3%). Since the SFT model already solves about 80% of the training rollouts, most groups have zero reward variance. RAGEN-2 discards these groups without refilling, leaving on average only about 2 of the 8

groups per step, i.e., a quarter of the data used by GRPO. Because both methods still optimize only the task outcome, filtering does not directly address planning inconsistencies, which motivates the verifier-based reward of INSYNC.

## B.2.3. Additional EB-Habitat OOD Results

Table B.4 reports the results shown in Figure 5a, together with the in-domain EB-ALFRED results of the same checkpoints (see Section B.1.5 for the protocol). On both backbones, INSYNC achieves the highest SR and the lowest inconsistency rate on EB-Habitat. In contrast, the in-domain gains of the baselines transfer only partially. On Gemma, GRPO and GiGPO improve EB-ALFRED SR over SFT by 18.6 and 14.0 points, respectively, but by only 1.0 and 1.4 points on EB-Habitat, whereas INSYNC retains a 15.4-point gain. On Qwen, INSYNC improves EB-Habitat SR from 32.3% (SFT) to 56.3%. On both backbones, the EB-Habitat SR of INSYNC lies above the 95% bootstrap intervals of SFT and GRPO.

15

<!-- page 16 of 21 -->

Table B.4. In-domain (EB-ALFRED) and OOD (EB-Habitat) results of planners trained only on EB-ALFRED, corresponding to Figure 5a. EB-ALFRED columns follow Table 1 (% of actions), and Habitat Inc. denotes violations per 100 executed actions.

|  | EB-ALF | RED (ID) EB-Habit | at (OOD) |
| --- | --- | --- | --- |
| Training | SR ↑ | Inc. ↓ SR ↑ | Inc. ↓ |
| Qwen3.5-4B |  |  |  |
| Base (SFT) | 63.3 | 12.57 32.3 | 6.48 |
| GRPO | 72.7 | 7.65 43.3 | 2.16 |
| GiGPO | 79.7 | 4.92 41.7 | 2.74 |
| INSYNC | 83.7 | 2.18 56.3 | 0.69 |
| Gemma-4-E4B-it |  |  |  |
| Base (SFT) | 55.7 | 16.86 38.3 | 1.59 |
| GRPO | 74.3 | 14.24 39.3 | 1.79 |
| GiGPO | 69.7 | 12.19 39.7 | 1.18 |
| INSYNC | 80.7 | 2.83 53.7 | 0.29 |

## C. RoboLab-120 Experiments

## C.1. Implementation Details

## C.1.1. Learned-Policy World-State Verifier

**State.** Before each planner decision is executed, the verifier takes a snapshot of the simulator state, including the object in the gripper (if any), the pose of every object, and the success and subtask predicates of the task. Whether the gripper holds an object is determined from the simulator’s grasp flag and gripper contact. When these signals are ambiguous, the verifier further checks whether the object moves with the gripper, and abstains if this check is also inconclusive.

**Rules.** A decision is considered inconsistent when the instruction sent to System 1 assumes a state that contradicts the snapshot. Table C.1 lists the complete rule set. The verifier splits each instruction into clauses and maps every object phrase to scene objects using a fixed lexicon of RoboLab’s 146 object types, and a clause is checked only when its object phrase can be mapped. The verifier is entirely rule-based and checks only the instruction rather than the other fields of the planner’s response. Unlike in EB-ALFRED, the learned policy neither rejects instructions nor reports failures, so repeated error is not used.

**Reliability.** Since the verifier must ground free-form language, we manually inspect 152 flagged decisions together with their camera frames (Table C.2). Among them, 144 are true inconsistencies, 8 are ambiguous from the frames, and none is incorrect, including flags from a held-out 24-task run whose decisions were not used to design the rules.

## C.1.2. Training Setup

**RL training data split.** We split RoboLab-120 into 23 training tasks (Table C.3) and 97 held-out tasks, which are never used for training or checkpoint selection. Checkpoints are selected using only the 23 training tasks; the

97 held-out tasks are used exclusively for final evaluation. Similar to Atomic-WAM [36], which trains on a small subset of RoboLab tasks and evaluates on all 120 tasks, all reported results are evaluated on the full set of 120 tasks. The training tasks are selected from the benchmark’s training scenes such that a group of 8 rollouts with the frozen π<sub>0</sub>.5 is likely to contain both successes and failures. During training, the initial position of every object is randomly perturbed by up to ±5 cm at each reset, while evaluation uses the benchmark’s fixed layouts.

**Model setup.** All planners are initialized from the released Qwen3.5-4B without SFT. For the VLA, we use $\pi _ { 0 . 5 }$ in its DROID joint-position configuration (openpi pi05 droid jointpos). For the WAM, we use Cosmos3-Nano-Policy (DROID). The two policies generate action chunks of 15 and 32 control steps, respectively. We set the interval between planner decisions to approximately 10 seconds, executing 10 chunks (150 steps) for π<sub>0</sub>.5 and 5 chunks (160 steps) for Cosmos3-Nano-Policy. This ensures that each planner decision occurs at a chunk boundary, without interrupting low-level policy execution. Both policies are kept frozen.

**Reward.** We use the reward $R \; = \; S   -   \lambda V$ from Section 2.3, with two adaptations to RoboLab-120. First, Robo-Lab provides a partial-completion score based on the fraction of completed subtasks. We use this score as S for failed episodes and set S = 1 for successful episodes, allowing RL to receive informative rewards even when no rollout in a group fully completes the task. The success floor (Equation 2) is set to $\phi = 0 . 6$ . Second, for simplicity and training stability, we count each planner decision containing at least one verified inconsistency as a single error, regardless of the number of violations. Advantages are computed following Equation 4 with turn-level credit.

**Optimization.** We train INSYNC from the base model for 50 steps with λ = 0.25. Since INSYNC extends GRPO with an additional penalty, training starts with the outcome-only reward, and the verifier penalty is enabled partway through training. Each step uses 32 start contexts with 8 rollouts each. All planners share the remaining hyperparameters, including a learning rate of 10<sup>−6</sup>, a KL coefficient of 0.03, an entropy coefficient of 0.003, a sampling temperature of 1.0, and dynamic sampling.

## C.1.3. Baseline Implementation

**GRPO.** GRPO uses the same reward with λ = 0. Its advantage is shared uniformly across all turns of a rollout.

**GiGPO.** GiGPO uses the GRPO reward with an additional step-level advantage. Since identical observations rarely recur in continuous control, we group turns by a symbolic state consisting of the completed subtasks, the held object, and the goal objects. All other settings follow GRPO.

16

<!-- page 17 of 21 -->

Table C.1. Complete rule set of the learned-policy verifier for RoboLab. All error types are checked on the instruction sent to π0.5 against the simulator snapshot taken before the decision is executed, and all of them are penalized. The last column lists the corresponding error types in EB-ALFRED.

| Error type | Planner assumes (from its instruction) | Simulator state | EB-ALFRED counterpart |
| --- | --- | --- | --- |
| Place with empty gripper | an object is held (release, drop, or place it) | gripper is empty | hand-empty put |
| Place after object was dropped | the object it just held is still held | the grasp was lost | hand-empty put |
| Wrong object in gripper | object X is held | a different object is held |  |
| Pick up with full gripper Move object already in place | gripper is free (pick up Y) object X still needs to be moved | object X ≠ Y is held X is already at its goal | hand-full pickup open opened object / close closed |
|  |  |  | object |
| Stop before task is done | the task is done (stop, “complete") | the task's success predicates are false |  |

Table C.2. Manual audit of the RoboLab verifier flags. Each flag is labeled by hand based on the camera frames.

| Audit set | Flags | True U | nclear W | rong |
| --- | --- | --- | --- | --- |
| Rule development | 131 | 125 | 6 | 0 |
| Held-out 24-task run | 21 | 19 | 2 | 0 |
| Total | 152 | 144 | 8 | 0 |

Table C.3. The 23 RoboLab training tasks with their RoboLab difficulty levels, numbers of subtasks, and episode budgets. The remaining 97 tasks are held out for evaluation.

| Task | Level Su | btasks Bu | dget (s) |
| --- | --- | --- | --- |
| BowlInBin | simple | 1 | 60 |
| BowlStackingLeftOnRight | simple | 1 | 20 |
| BowlStackingRightOnLeft | simple | 1 | 20 |
| CannedFoodInBin | simple | 1 | 60 |
| ClampInRightBin | simple | 1 | 60 |
| FoodPacking1Cans | simple | 1 | 60 |
| FruitsMovingOrangeOrLime | simple | 1 | 60 |
| GrabAFruit | simple | 1 | 30 |
| LargerObjectRaisinBoxInBin | simple | 1 | 30 |
| MouseOnKeyboard | simple | 1 | 60 |
| MustardInLeftBin | simple | 1 | 30 |
| PickGlasses | simple | 2 | 30 |
| PutBowlOnShelfTop | simple | 1 | 60 |
| RedDishesInBin | simple | 2 | 60 |
| RubiksCubeThenBanana | simple | 2 | 60 |
| SmallerObjectButterInBin | simple | 1 | 30 |
| WhiteMugsInBin | simple | 2 | 60 |
| WoodSpatulaToBowl | simple | 1 | 60 |
| ReorientRedMug | moderate | 1 | 60 |
| RubiksCubeBehindBowl | moderate | 3 | 30 |
| Stack3RubiksCube | moderate | 2 | 60 |
| StackWhiteMugs | moderate | 2 | 60 |
| StackYellowOnRed | moderate | 2 | 60 |

## C.1.4. Evaluation Protocols

**RoboLab-120.** Each checkpoint is evaluated on all 120 tasks with vague instructions at the fixed layouts, with three episodes per task (360 episodes in total), using RoboLab’s success and Score (partial-completion) evaluators. The planning inconsistency rate is defined as the percentage of planner decisions whose instructions are flagged by the verifier. Standalone policies do not involve a planner and therefore have no inconsistency rate.

**LIBERO-PRO (OOD).** Following [59], we evaluate the

Table C.4. Full RoboLab-120 results with vague instructions.

| Method |  | SR ↑ Score ↑ | Inconsist. ↓ |
| --- | --- | --- | --- |
| VLA-based policy |  |  |  |
| π0.5 [17] | 17.8 | 29.3 |  |
| VoLo [8] | 29.5 | 45.4 |  |
| Qwen3.5-4B planner on π0.5 |  |  |  |
| Zero-shot | 13.9 | 28.2 | 7.9 |
| GRPO | 25.6 | 40.4 | 10.8 |
| GiGPO | 26.9 | 42.1 | 5.8 |
| INSYNC | 30.3 | 43.4 | 2.9 |
| WAM-based policy |  |  |  |
| DreamZero [53] | 14.9 | 27.0 |  |
| Cosmos3-Nano-Policy [1] | 20.6 | 33.2 |  |
| + native Cosmos3 reasoner | 28.6 | 45.4 |  |
| Atomic-WAM [36] | 31.6 | 48.6 |  |
| Qwen3.5-4B planner on Cosmos3-Nano-Policy |  |  |  |
| Zero-shot | 18.6 | 35.2 | 14.7 |
| GRPO | 34.2 | 49.0 | 6.2 |
| INSYNC | 40.8 | 53.1 | 3.4 |
| Zero-shot transfer from to Cosmos3 $\pi _ { 0 . 5 }$ |  |  |  |
| GRPO | 30.8 | 48.4 | 12.2 |
| GiGPO | 30.6 | 46.8 | 7.2 |
| INSYNC | 35.8 | 50.2 | 4.3 |

RoboLab-trained planners without further training on the four LIBERO suites under position and task perturbations, with 10 tasks per suite and perturbation and 10 initial states per task. The executor is the frozen openpi pi05 libero policy. Inconsistencies are measured using the RoboLab error types, grounded in LIBERO’s simulator state.

**Cross-policy transfer.** The planners trained with $\pi _ { 0 . 5 }$ are deployed on Cosmos3-Nano-Policy without further training, using the same evaluation protocol and verifier.

## C.2. Additional Results and Analyses

## C.2.1. RoboLab-120 Training / Held-out Task Results

Table C.4 extends Table 2 in the main paper with RoboLab’s Score and the inconsistency rate. Table C.5 further splits the π<sub>0</sub>.5 results into the 23 training tasks and the 97 held-out tasks, where the held-out results correspond to Figure 5b. **Analysis.** On the training tasks, GiGPO achieves the high

17

<!-- page 18 of 21 -->

Table C.5. Training (23) vs. held-out (97) RoboLab tasks with vague instructions and frozen $\pi _ { 0 . 5 }$ . The held-out results correspond to Figure 5b.

<table><tr><td></td><td colspan="2">Training (23) Held-out (97)</td></tr><tr><td>Method</td><td> $\operatorname { S R } \uparrow$ </td><td>Inc. ↓ SR ↑</td><td>Inc. ↓</td></tr><tr><td>π0.5 [17]</td><td>30.4</td><td>14.8</td><td></td></tr><tr><td>Qwen3.5-4B planner on  $\pi _ { 0 . 5 }$ </td><td></td><td></td><td>7.8</td></tr><tr><td>Zero-shot</td><td>17.4</td><td>15.1</td><td>13.1</td></tr><tr><td>GRPO</td><td>36.2</td><td>17.8 23.0</td><td>10.8</td></tr><tr><td>GiGPO</td><td>47.8</td><td>22.0 3.3</td><td>6.0</td></tr><tr><td>INSYNC</td><td>43.5</td><td>27.1 0.4</td><td>3.2</td></tr></table>

est SR (47.8% vs. 43.5% for INSYNC). However, on the held-out tasks it falls below GRPO (22.0% vs. 23.0%), while INSYNC achieves the highest held-out SR (27.1%). The SR gap between training and held-out tasks is 25.8 points for GiGPO and 16.4 points for INSYNC, suggesting that turn-level advantages derived solely from task outcomes fit the training tasks well but transfer less effectively. On the held-out tasks, GRPO increases the inconsistency rate over the zero-shot planner (10.8% vs. 7.8%), whereas INSYNC reduces it to 3.2%.

## C.2.2. Training with a WAM as System 1

The WAM rows of Table 2 use planners trained directly with the WAM (Cosmos3-Nano-Policy) as System 1, with the same 23 training tasks and training setup as with $\pi _ { 0 . 5 } .$ On all 120 tasks (Table C.4), INSYNC achieves 40.8% SR with a 3.4% inconsistency rate, compared with 34.2% SR and 6.2% inconsistency for GRPO trained in the same way, and 18.6% SR for the untrained planner. Training with the deployed policy also outperforms zero-shot transfer from $\pi _ { 0 . 5 }$ (35.8%, Section C.2.4).

## C.2.3. LIBERO-PRO Per-Suite Task / Position Results

Table C.6 reports the LIBERO-PRO results shown in Figure 5b. INSYNC achieves the highest overall SR (27.9%) and the lowest inconsistency rate under both perturbations. Under task perturbation, no planner outperforms $\pi _ { 0 . 5 }$ directly executing the perturbed instruction (24.8%), although INSYNC comes closest (24.3%). Across both perturbations, INSYNC reduces the overall inconsistency rate from 18.6% (zero-shot) to 5.9%, compared with 8.2% for GRPO and 8.6% for GiGPO. However, the SR differences between the trained planners remain small.

## C.2.4. Cross-Policy Transfer Analysis

Figure 6 shows that the $\pi _ { 0 . 5 ! }$ -trained INSYNC planner improves the SR of Cosmos3-Nano-Policy from 20.6% (directly executing the vague instruction) to 35.8%. This exceeds the GRPO (30.8%) and GiGPO (30.6%) planners as well as the native Cosmos3 reasoner (28.6%), with a much lower inconsistency rate than GRPO (4.3%

Table C.6. Transfer to LIBERO-PRO, corresponding to Figure 5b. Planners are trained only on RoboLab and evaluated with the frozen $\pi _ { 0 . 5 }$ fine-tuned on LIBERO, using 40 tasks per perturbation and 10 initial states per task.

<table><tr><td rowspan="2">Method</td><td colspan="2">Position (40)</td><td colspan="2">Task (40)</td><td colspan="2">Overall (80)</td></tr><tr><td>SR↑</td><td>Inc. ↓</td><td>SR↑</td><td>Inc. ↓</td><td>SR↑</td><td>Inc. ↓</td></tr><tr><td> $\pi _ { 0 . 5 }$ </td><td>26.0</td><td></td><td>24.8</td><td></td><td>25.4</td><td></td></tr><tr><td colspan="7">Qwen3.5-4B planner on π0.5</td></tr><tr><td>Zero-shot</td><td>30.0</td><td>16.5</td><td>20.3</td><td>20.7</td><td>25.1</td><td>18.6</td></tr><tr><td>GRPO</td><td>27.8</td><td>6.6</td><td>23.3</td><td>9.9</td><td>25.5</td><td>8.2</td></tr><tr><td>GiGPO</td><td>30.3</td><td>7.8</td><td>23.3</td><td>9.4</td><td>26.8</td><td>8.6</td></tr><tr><td>INSYNC</td><td>31.5</td><td>5.0</td><td>24.3</td><td>6.7</td><td>27.9</td><td>5.9</td></tr></table>

vs. 12.2%) and GiGPO (7.2%) (Table C.4). Paired by task and episode, INSYNC succeeds on 55 episodes where GRPO fails, whereas GRPO succeeds on 37 episodes where INSYNC fails (McNemar $p = 0 . 0 7 6 )$ . Against GiGPO, the corresponding counts are 51 and 32 $( p   =   0 . 0 4 8 )$ . The untrained Qwen3.5-4B planner (18.6%) does not improve over Cosmos3-Nano-Policy alone.

**Why does the planner transfer?** The two policies differ in architecture (VLA vs. WAM) and in how they respond to the same instruction. However, the verifier’s error types depend only on the instruction and the world state, such as whether the gripper holds an object, whether an object is already at its goal, and whether the task predicates hold. We hypothesize that a planner trained to keep its instructions consistent with the world state learns largely policy-agnostic behavior, whereas outcome-only training may also exploit regularities specific to $\pi _ { 0 . 5 }$ (e.g., phrasings that $\pi _ { 0 . 5 }$ happens to execute well), which need not carry over to another policy. Consistent with this hypothesis, the inconsistency rate of GRPO on Cosmos3 (12.2%) is close to its held-out rate on Robo-Lab with $\pi _ { 0 . 5 }$ (10.8%), whereas INSYNC remains low under both shifts (3.2% and 4.3%).

**Transfer from Cosmos3 to** $\pi _ { 0 . 5 } .$ . We also test the reverse direction: the planners trained with Cosmos3-Nano-Policy as System 1 (Section C.2.2) are deployed on $\pi _ { 0 . 5 }$ without further training (Figure C.1). The transferred INSYNC planner reaches 27.5% SR, above GRPO trained directly with $\pi _ { 0 . 5 }$ (25.6%), and has the lowest inconsistency rate (2.2%). The same holds in the other direction: INSYNC trained with $\pi _ { 0 . 5 }$ reaches 35.8% on Cosmos3-Nano-Policy (Figure 6), above GRPO trained directly with Cosmos3-Nano-Policy (34.2%, Table C.4). In both directions, a planner trained with INSYNC on one System 1 policy outperforms an outcome-only planner trained on the target policy itself.

## D. Qualitative Examples

**EB-ALFRED.** Figure D.1 compares GRPO and INSYNC (Qwen3.5-4B) from the same start state on five evaluation

18

<!-- page 19 of 21 -->

![Chart block](doc:43efb07/tier:basic/page:19/block:1)

![Chart block](doc:43efb07/tier:basic/page:19/block:2)

Figure C.1. Zero-shot transfer from Cosmos3-Nano-Policy to $\pi _ { 0 . 5 }$ . We deploy the planners trained with Cosmos3-Nano-Policy on $\pi _ { 0 . 5 }$ without further training, and report task success rate (left) and planning inconsistency (right) on RoboLab-120 with vague instructions. Left of the dashed line: π0.5 alone and the GRPO planner trained with $\pi _ { 0 . 5 }$ . Base: the untrained Qwen3.5-4B.

episodes. GRPO fails all five tasks after 7 to 11 turns, with 3 to 8 flagged actions per episode. Twelve of the 15 flagged actions shown in the figure are hand-full pickups, and GRPO often re-issues a rejected action unchanged in the next turn. INSYNC solves each task with a single plan of 5 to 18 actions. On “Place a transparent beverage holder with a cutting tool for butter in it to the sink”, for example, GRPO keeps trying to pick up the butter knife and then a vase while already holding the knife, whereas INSYNC finishes the task in a single turn with 7 actions.

**RoboLab.** Figure 4 in the main text shows the corresponding comparison on RoboLab: the GRPO planner repeatedly instructs $\pi _ { 0 . 5 }$ to drop a bottle into the pail while the gripper is empty (place with empty gripper), whereas the INSYNC planner’s instructions match the gripper state at every turn. Figure D.2 shows two more RoboLab tasks. On both, the GRPO planner instructs $\pi _ { 0 . 5 }$ to place or release an object while the gripper is empty and fails the task. The INSYNC planner’s instructions match the gripper state at every decision, and it solves both tasks.

**LIBERO-PRO.** Figure D.3 shows two LIBERO-PRO episodes, with the planners trained only on RoboLab and the frozen $\pi _ { 0 . 5 }$ fine-tuned on LIBERO. On “Put the plate on the $s t o v e  .$ , the GRPO planner tells $\pi _ { 0 . 5 }$ to release the plate while the gripper is empty. On ${ { } ^ { \prime } } P i c k$ the milk and place it in the basket”, it asks $\pi _ { 0 . 5 }$ to pick up the milk carton while holding the cream cheese, and then to release the carton while the gripper is empty. GRPO fails both tasks, while INSYNC solves both without any inconsistency.

19

<!-- page 20 of 21 -->

![Image block](doc:43efb07/tier:basic/page:20/block:1)

Figure D.1. GRPO vs. INSYNC on EB-ALFRED. Each row shows one evaluation task. A turn is one planner response, which can contain several commands. Left: the GRPO planner issues commands that contradict the world state (red): picking up an object while its hand is full, or putting one down while its hand is empty. It repeats such errors across turns and fails all five tasks. Right: INSYNC completes each task with a single plan, and every command remains consistent with the world state as the plan executes.

20

<!-- page 21 of 21 -->

Task: Put the fruit on the dish

World State

![Image block](doc:43efb07/tier:basic/page:21/block:3)

Holding the banana

GRPO

![Image block](doc:43efb07/tier:basic/page:21/block:6)

VLM Commands

![Image block](doc:43efb07/tier:basic/page:21/block:8)

Gripper empty

… has successfully picked up the banana and is positioned over the target dish … Place the banana into the red bowl.

## Gripper empty

… has successfully picked up the banana and is positioned over the target dish Place the banana into the red bowl.

The banana has already been placed into the red bowl completing the task… Task complete

![Image block](doc:43efb07/tier:basic/page:21/block:14)

Task: Plate the oranges

![Image block](doc:43efb07/tier:basic/page:21/block:16)

![Image block](doc:43efb07/tier:basic/page:21/block:17)

World State

Gripper empty

… is currently interacting with a pumpkin, which is not the target object … release the pumpkin and pick up an orange

VLM Commands

![Image block](doc:43efb07/tier:basic/page:21/block:22)

Gripper empty

… has not yet started the task of plating oranges … Pick up an orange from the table and place it on the plate.

![Image block](doc:43efb07/tier:basic/page:21/block:25)

![Image block](doc:43efb07/tier:basic/page:21/block:26)

Gripper empty

![Image block](doc:43efb07/tier:basic/page:21/block:28)

Contact, no grasp

Holding the banana

… has moved past the initial phase of selecting an object … Place the onion on the table and pick up an orange

## InSync

… The goal is to put fruit on the dish … pick up the banana and place it on the plate

… has successfully grasped the banana and is positioned directly over the … place the banana on the dish

![Image block](doc:43efb07/tier:basic/page:21/block:35)

Gripper empty

… One orange has been successfully placed on the plate, but there are still … Pick up an orange and place it on the plate.

![Image block](doc:43efb07/tier:basic/page:21/block:38)

Holding the orange

… has successfully placed one orange on the plate and is now holding a second … place the orange onto the plate

Figure D.2. **GRPO vs. INSYNC on RoboLab.** Each row shows one evaluation task. Each column is one planner decision, which sends one command to π0.5. Left: the GRPO planner issues commands that contradict the world state (red), such as placing or releasing an object while the gripper is empty. It repeats such errors across decisions and fails both tasks. Right: INSYNC completes each task, and every command remains consistent with the world state.

Task: Put the plate on the stove

World State

![Image block](doc:43efb07/tier:basic/page:21/block:44)

VLM Commands

Gripper empty

GRPO

![Image block](doc:43efb07/tier:basic/page:21/block:48)

Contact, no grasp

Gripper empty

… has successfully moved the plate from the table to the stove. Place the plate on the stove

… has successfully picked up the plate and moved it to the target location. Place the plate on the stove

![Image block](doc:43efb07/tier:basic/page:21/block:53)

… has successfully moved the plate from the table to the stove. Release the plate onto the stove

Contact, no grasp

VLM Commands

![Image block](doc:43efb07/tier:basic/page:21/block:57)

![Image block](doc:43efb07/tier:basic/page:21/block:58)

Holding creamcheese

World State

Task: pick the milk and place it in the basket

… has identified the milk carton and is positioned to pick it up. Pick up the milk carton and place it in the basket

… has successfully located and grasped the milk box, completing the ‘pick’. Place the milk box into the basket

![Image block](doc:43efb07/tier:basic/page:21/block:64)

![Image block](doc:43efb07/tier:basic/page:21/block:65)

Gripper empty

Gripper empty

… has successfully moved the plate from the table to the stove. Place the plate on the stove

… has located and grasped the milk carton and moved it to the … Release the milk carton into the basket

## InSync

![Image block](doc:43efb07/tier:basic/page:21/block:71)

Gripper empty

Gripper empty

![Image block](doc:43efb07/tier:basic/page:21/block:74)

… has not yet picked up the milk or placed it in the basket. Pick up the red box and place it in the basket

… has successfully moved the plate from the table to the stove. Place the plate on the stove

![Image block](doc:43efb07/tier:basic/page:21/block:77)

Holding the plate

… has successfully moved the plate from the table to the stove. Place the plate on the stove

![Image block](doc:43efb07/tier:basic/page:21/block:80)

Contact, no grasp

… has successfully navigated to the target object (milk carton) and is ready … Grasp the milk carton

![Image block](doc:43efb07/tier:basic/page:21/block:83)

Holding the milk

… has successfully located and grasped the milk carton, which is the first … Place the milk carton into the basket

Figure D.3. **GRPO vs. INSYNC on LIBERO-PRO.** Each row shows one evaluation task. Each column is one planner decision, which sends one command to π0.5. Both planners are trained only on RoboLab. Left: the GRPO planner issues commands that contradict the world state (red), such as releasing an object while the gripper is empty, and fails both tasks. Right: INSYNC completes each task, and every command remains consistent with the world state.

21