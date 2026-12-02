                                            CALVIN-MAX: When Does a Mid-Execution Change Hurt a Robot Policy?

                                                                                                       Sajjad Pakdamansavoji
                                                                                                             Forall Labs
                                                                                              sj.pakdaman.edu@gmail.com
                                                                                       https://forall-labs.github.io/CALVIN-MAX




                                           Perceptual                         5 changes      Physical                   3 changes       Three arms per case                            Main results
arXiv:2611.31868v1 [cs.RO] 24 Nov 2026




                                                                                                                                        identical until the affected instruction       Affected instruction (%)

                                                                                                                                        Base




                                                                                                                                                                                   10 policies
                                                                                                                                                                   no change

                                                                                                                                                                                                                                    Base
                                                                                                                                                                                                                                    Pre
                                                                                                                                                                                                                                    Mid
                                              original     camera shift      sensor noise        original             target moved                                                                  40         60         80           100

                                                                                                                                                                                       Timing effect, Mid−Pre (pp)
                                                                                                                                        Pre                  change in place
                                                                                                                                                               from the start                    perceptual                         +5.4
                                                                                                                                                                                                   physical             −0.6
                                                                                                                                                                                                          −5        0      5

                                                                                                                                                                                       Rewind check, rewindable set (pp)
                                            illumination   visual theme       distractors   receptacle moved      obstacle inserted
                                                                                                                                                                                                  Mid−Pre                       +4.5
                                                                                                                                        Mid                   change arrives
                                                                                                                                                                while moving        rewound−Pre                         −2.8
                                           Embodiment                         2 changes      Intent & control              3 types
                                                                                                                                                                                                          −5        0      5
                                                                                            original
                                                                                            “grasp and lift the blue block”                                                            Next instruction, after success (%)

                                                                                               null nothing changes




                                                                                                                                                                                   10 policies
                                                                                               “grasp and lift the blue block”
                                                                                               transient block moved, then put back
                                                                                               “grasp and lift the blue block”             change (here: target block moved)
                                                                                                                                                                                                                                    Base
                                                                                               revised new goal                         Pre−Base: cost of the changed world
                                              original      arm push          grasp loss                                                                                                                                            Mid
                                                                                               “grasp and lift the red block”           Mid−Pre: effect of the timing
                                                                                                                                                                                                     60       70    80         90      100


                                         Figure 1. CALVIN-MAX asks when a change during execution hurts a policy, not only whether it does. On the left, each family
                                         of change is applied to the same moment of a Base run, beside the unchanged original. In the intent and control card only the revised
                                         instruction gives the robot a new goal, while the null and transient controls keep it, changing nothing or moving a block and putting it
                                         back. In the middle, each case is run three times, identically until the affected instruction begins: without the change (Base), with it in
                                         place from that moment (Pre), and with it arriving while the robot is moving (Mid). Pre against Base gives the cost of the changed world,
                                         and Mid against Pre the effect of its timing. On the right, held-out results for ten policies (Sec. 4) show, from top to bottom, success on
                                         the affected instruction in each run; the timing effect, positive for perceptual changes and not detectable for physical ones (which here
                                         include the changes to the robot); the perceptual timing effect on the cases where the robot can be rewound, where returning the arm and the
                                         policy’s memory to the start of the instruction removes the benefit; and success on the next instruction among cases in which the affected one
                                         succeeded in both runs.

                                                                          Abstract                                                instruction begins: one without the change, one with it in
                                                                                                                                  place from that moment, and one in which it arrives while the
                                                                                                                                  robot is moving. The second run against the first gives the
                                         Robots must often keep working after the world changes, as                               cost of the changed world, and the third against the second
                                         when a block moves or the camera shifts while the robot still                            the effect of meeting it mid-motion. On 1,526 held-out cases
                                         acts on what it saw before. Recent work showed that one                                  per policy, with hypotheses fixed in advance, each of ten
                                         change during a task lowers success for every policy tested,                             released policies loses 4.4 to 9.9 percentage points on the
                                         but did not separate the effect of its timing from the cost of                           affected instruction over the eight core changes. Whether
                                         the changed world, or measure what it costs afterwards. We                               timing matters depends on the change: one that alters what
                                         introduce CALVIN-MAX, a benchmark of 7,828 cases on                                      the robot sees costs 5.4 points less mid-motion than from the
                                         CALVIN’s five-instruction chains, each with one change to                                start, whereas a change to the scene itself or to the robot
                                         the objects, the camera, the robot, or the instruction. Each                             shows no detectable effect. Rewinding the robot to the start
                                         case compares three runs that are identical until the affected

                                                                                                                              1
of the instruction removes the benefit for every policy; the             its metrics, adapted to CALVIN.
stricter test we fixed in advance, that the rewound run then                 CALVIN-MAX specifies 7,828 cases on CALVIN’s of-
matches the second run, passes for three. The cost also                  ficial evaluation chains, each fixed before any policy is run.
outlasts the affected instruction: the change stays in place,            To LIBERO-MAX’s changes to the objects and the cam-
and a policy that still completes that instruction is 5.0 to             era’s view it adds changes to the robot (a push on the arm,
16.8 points less likely to complete the next one.                        a block slipping from the gripper) and to the instruction (a
                                                                         revised goal), and it varies when in the motion a change ar-
1. Introduction                                                          rives. Smaller exploratory sets outside these cases vary how
                                                                         strong a change is and undo a change a moment later, and
A manipulation policy rarely acts in a world that holds still.
                                                                         two diagnostic runs discard the policy’s queued actions or
A block may be nudged while the gripper approaches it, the
                                                                         rewind the robot to the start of the instruction. We evaluate
camera may be bumped, the lights may change, or the arm it-
                                                                         ten released policies spanning vision-language-action (VLA)
self may be pushed. In each case the policy has already acted
                                                                         models, diffusion policies and models that predict from a
on observations that no longer describe the scene. Simula-
                                                                         history of frames. Our hypotheses were formed on 672 cases
tion benchmarks give controlled and repeatable tests of robot
                                                                         and frozen before we ran the 1,526 held-out cases per policy
policies [11, 13, 22, 25, 41], and their robustness variants per-
                                                                         behind our headline numbers.
turb the scene, the camera, or the instruction [10, 29, 36, 47].
Almost all of them set the perturbation before the first action.             Every policy completes the affected instruction less of-
They test whether a policy can operate in a changed world,               ten once the world changes, by 4.4 to 9.9 points (Fig. 2a),
not whether it can keep going when the world changes.                    but whether timing matters depends on what changes. A
    LIBERO-MAX [43] recently addressed this directly. It                 perceptual change, which alters what the robot sees (the
runs every task twice with identical actions up to a point just          camera, sensor noise, lighting, textures or distractors), costs
before the grasp, then changes the scene in the second run               5.4 points less when it arrives mid-motion than when it is in
and lets the policy continue. All fourteen of its policies lose          place from the start, and the estimate is positive for all ten
11 to 26 points of success. This establishes that a change               policies. A physical change, which moves the target or the
during execution hurts, but not when or why. A change that               receptacle, blocks the path or, in the grouping we fixed in
arrives mid-motion differs from the same change present                  advance, disturbs the robot, shows no detectable effect of
from the start in two opposing ways. The policy is committed             timing (−0.6 [−2.2, +0.9]). The difference between the two,
to the old world: actions are queued, the arm is moving, and             our primary test, is +6.0 points [+4.1, +7.9] (Fig. 2b,c), and
its memory holds a scene that no longer exists. Yet it has               it is significant for four of the policies individually. Rewind-
also made progress, which may carry it to the goal regardless.           ing removes the benefit: when we return the arm and the
A comparison with an undisturbed run mixes both with the                 policy’s memory to the start of the instruction and leave
plain cost of acting in a changed scene. LIBERO-MAX did                  the world changed, the rewound run does worse than Mid
compare a camera shift at reset and mid-task, and found it               for every policy. A stricter test, that the rewound run then
less harmful mid-task, but a change at reset alters the whole            matches Pre, passes for three policies, and an exploratory
trajectory, so the two runs no longer share a history. Its tasks         check attributes most of the remaining gap to the steps lost in
are also single instructions, so nothing follows the change.             rewinding. Finally, the cost outlasts the affected instruction.
    We introduce CALVIN-MAX, which separates these                       The change stays in place, and among cases in which a pol-
effects with a third run. Each case is run three times, and              icy completes that instruction with and without the change,
the three runs, which we call arms, share every action until             it is 5.0 to 16.8 points less likely to complete the next one.
the affected instruction begins (Fig. 1). Base continues                 An exploratory comparison with Pre suggests that this cost
undisturbed. Mid follows Base until the robot is moving                  is about the same whether the change arrived mid-motion or
and then receives the change, as in LIBERO-MAX. Pre                      was there from the start.
receives the identical change at the moment the affected                 In summary, our contributions are:
instruction begins, after the same history and from the same            (1) A three-arm paired protocol on chains of instructions.
robot state. Pre and Mid thus receive the same change                         CALVIN-MAX adds a third arm, Pre, to the paired
and differ in when it arrives: Pre against Base gives the                     protocol of LIBERO-MAX. Pre shares with Mid the
cost of the changed world, and Mid against Pre the net                        history before the affected instruction and the change
effect of its timing. We build on CALVIN [25], whose                          itself, so the loss on that instruction is the sum of a cost
tasks are chains of five instructions and whose simulator                     of the changed world and an effect of its timing (Eq. (1)).
reports the full state of the scene, so we can follow a change                The 7,828 cases also vary the moment of a change and
beyond the instruction it interrupts and observe how the robot                include changes to the robot and the instruction; we eval-
responds, not only whether it succeeds. We keep LIBERO-                       uate a held-out third of the core and embodiment cases
MAX’s eight changes, the moment at which they arrive and                      on ten policies and treat the other tracks as exploratory


                                                                    2
                                    (a) Success by run                                              (b) Timing effect, Mid − Pre        (c) Perceptual − physical
                       FLOWER            Base (no change)                                             Perceptual
                                         Pre (change from the start)                                  Physical
                         X-VLA           Mid (change mid-motion)
        VLA                  π0.5
                        UniVLA
                 OpenVLA-OFT
                          MoDE
    Diffusion
                3D Diffuser Actor
                           GR-1
   Predictive
                      Seer-Large
 VLM+LSTM         RoboFlamingo
                          All ten

                                    30        40        50         60   70       80          90       −10            0             10       0           10          20
                                               Success on the affected instruction (%)                         pp, 95% interval                 pp, 95% interval

Figure 2. Results on the held-out cases for each policy and for all ten together. Panel (a) shows success on the affected instruction over the
eight core changes and all assigned cases when nothing changes (Base, open circles), when the change is already in place as the instruction
begins (Pre, red squares), and when it arrives while the robot is moving (Mid, blue diamonds). Panel (b) shows the timing effect, Mid −Pre,
on realized cases for perceptual and physical changes (the latter include the two changes to the robot), and panel (c) the gap between the two,
with 95% intervals. For a perceptual change the estimate is positive for every policy and its interval excludes zero for nine of the ten; for a
physical change no policy’s interval excludes zero. The gap in (c) is significant after correction for four policies.


    (Secs. 3 and 4.1).                                                                        to its past, however, because the arm is already in motion
(2) A timing effect that depends on the kind of change. On                                    and the policy may remember earlier frames. Our ten poli-
    held-out cases, a perceptual change costs 5.4 points less                                 cies span chunks of 1 to 30 actions and include models with
    when it arrives mid-motion and a physical change shows                                    such a memory, which lets us ask, for each policy, where the
    no detectable effect; the difference, fixed in advance                                    benefit is held.
    as our primary test, is +6.0 points [+4.1, +7.9] and is
                                                                                              Benchmarks and robustness.             Manipulation policies
    significant for four policies individually. Rewinding the
                                                                                              are mostly compared on simulation benchmarks, which
    robot removes the benefit for every policy, and the stricter
                                                                                              have grown from collections of tabletop skills to language-
    check that the rewound run matches Pre holds for three
                                                                                              conditioned tasks in household scenes [11, 13, 22, 26, 27,
    (Secs. 4.3 and 4.4).
                                                                                              41]. CALVIN [25] stands out among them because it asks
(3) A cost that outlasts the affected instruction. Among                                      for five instructions in a row, so that each one starts from
    cases in which the affected instruction is completed with                                 wherever the previous one left the robot and the scene. A
    and without the change, every policy is 5.0 to 16.8 points                                second line of work asks whether performance survives con-
    less likely to complete the next one. An exploratory                                      ditions unseen in training. LIBERO-Plus, LIBERO-PRO and
    comparison with Pre finds about the same cost when the                                    LIBERO-X perturb the camera, the lighting, the layout of
    change was there from the start (Sec. 4.5).                                               the objects and the wording of the instruction [10, 36, 47],
                                                                                              and other stress tests vary the scene, the distractors and the
2. Related Work                                                                               robot [18, 29, 30, 37, 42, 44]. Corruption benchmarks for
                                                                                              image classifiers further showed the value of grading each
Manipulation policies and action chunking. Vision-
                                                                                              perturbation by severity [12], a practice we adopt when we
language-action models map camera images and a language
                                                                                              vary the strength of a change. In all of these benchmarks the
instruction directly to robot actions [2, 3, 5, 15, 34, 46, 48].
                                                                                              perturbation is fixed before the episode begins, so a policy is
Other designs generate actions by diffusion [32, 33], rea-
                                                                                              never asked to revise a motion it has already started.
son over a 3D representation of the scene [14], or draw
on a history of frames, through a recurrent head [19] or                                      Changes during execution. Fewer works change the world
by predicting the frames that come next [35, 38]. Most of                                     while the robot is acting. DynamicVLA and DOMINO [9,
these policies predict a short sequence of actions, called a                                  39] study objects that are themselves in motion and reward
chunk, and execute several of them before looking at the                                      fast, reactive control, so that motion is the task itself and not
scene again [7, 45], which delays their reaction to anything                                  an interruption of it, and SwitchVLA and ReSteer [6, 17]
that happens in between. Later methods therefore adapt                                        switch the instruction during a task. LIBERO-MAX [43],
the chunk length during execution [21] or replan more often                                   the closest work to ours, instead interrupts an ordinary task
while keeping consecutive chunks consistent [4, 23]. Queued                                   with one abrupt change, and introduced the paired compari-
actions are only one of the ways in which a policy is tied                                    son with an undisturbed run that we build on. It found that


                                                                                         3
policies of very different design are vulnerable to the same           and the timing effect ∆timing is the additional cost, or ben-
changes, and that observing the scene more often does not              efit, of meeting it mid-motion. A negative ∆timing means
remove the loss. Its paired comparison has only the undis-             that commitment to the old world hurts, a positive one that
turbed run as a reference, however, so the cost of acting in           earlier progress helps. The split is exact on any common set
a changed world and the cost of meeting the change mid-                of cases, but ∆timing is a net contrast: it includes both the
motion remain mixed, its one test of timing covers a single            progress made before the change and the shorter time that
change and three policies, and its single-instruction tasks            remains after it. We report all three in percentage points (pp).
leave open what a change costs later. CALVIN-MAX ad-                   Section 4.4 divides ∆timing with two diagnostic arms.
dresses these points with a third matched run and chains of
instructions (Tab. 1).
                                                                       3.2. Changes and onsets
                                                                       Changes. The eight core changes keep the names and pur-
3. The CALVIN-MAX Benchmark                                            pose of those in LIBERO-MAX (Fig. 1, left), and we group
CALVIN [25] evaluates a policy on chains of five language              them by the channel through which they affect the policy.
instructions carried out in sequence in one scene. Each                Five are perceptual and change what the policy sees but not
instruction, which CALVIN calls a subtask, has a limit of 360          the geometry of the task: a camera shift, sensor noise, an
steps. The policy’s internal state is reset when an instruction        illumination switch, a visual-theme switch and a burst of
begins, and the chain ends at the first instruction that fails.        distractors. Three are physical and change where the robot
CALVIN-MAX introduces one change into one instruction                  must go: relocation of the target or of the receptacle, and
of a chain, the affected instruction, and measures its effect          insertion of an obstacle. Each core change has two fixed
by comparing runs that are identical up to that point.                 variants that differ in strength or appearance, such as a relo-
                                                                       cation by 6 or by 12 cm. CALVIN-MAX adds embodiment
3.1. Three-arm paired evaluation                                       changes, which act on the robot through a push on its arm
A case specifies a chain, the position k ∈ {1, . . . , 5} of the       or a grasp loss, in which a held block slips from the gripper,
affected instruction, a change with fixed parameters, and an           and an intent change, which revises the instruction so that
onset rule that selects the step ton of instruction k at which         success is judged on a new goal. Two controls complete the
the change occurs. For a given policy and seed, every case             set. A null control replays the run to the onset and changes
is evaluated in three runs, or arms (Fig. 1). Base runs the            nothing, which measures the noise floor of each policy. A
chain with no change, and one Base rollout per chain serves            transient relocation moves a block and returns it a few steps
all cases on that chain. Mid replays the actions of Base from          later, whereas the core changes persist to the end of the chain
the initial state up to ton , applies the change, and returns          and the embodiment changes act once. Table S2 lists all
control to the policy with its internal state intact, including        parameters and Sec. B.6 shows examples.
any queued actions and remembered observations, as in the              Onsets. An onset is computed from the Base run using the
Dynamic run of LIBERO-MAX [43]. Pre replays Base                       simulator’s privileged state, which the policy never observes,
only to the start of instruction k, where the policy is reset as       and never from an outcome, so the moment of a change is not
usual, and applies there exactly the change that Mid receives,         chosen by whether the policy succeeds. Our default is the
for example the same final pose of a relocated block.                  pre-grasp onset of LIBERO-MAX, the first step at which
    The three arms therefore share the instructions, the initial       the gripper comes within a radius r of the object that the
state, the policy seed and every action through instruction            instruction refers to. We calibrate r = 6 cm on development
k−1, and Pre and Mid also receive the same change. Un-                 chains, which places the median onset near the middle of the
like a change applied at the initial reset, as in the camera           instruction, and insert obstacles earlier, during the approach,
control of LIBERO-MAX, Pre leaves the trajectory before                so that they lie on the robot’s path. To vary this moment, we
the affected instruction untouched, so these two arms differ           add onsets at the start of the instruction and at its approach,
only in whether the change was present when the policy                 contact, transport and place phases (Tab. S3).
began instruction k or arrived after it had started to act. Let
YiB , YiP and YiM ∈ {0, 1} denote success on the affected
                                                                       3.3. Benchmark construction
instruction of case i in each arm, and let a bar denote the            Tracks. We build on CALVIN’s 1,000 evaluation chains,
mean over a set of cases. The total effect of a change then            in the standard setting where policies are trained on scenes
splits exactly as                                                      A, B and C and tested on the unseen scene D (ABC→D).
         YM −YB = YP −YB + YM −YP .                         (1)        All cases are fixed before any policy is run and chosen with-
         | {z }   | {z }   | {z }                                      out reference to policy outcomes, and a disjoint set of 200
            ∆total          ∆config         ∆timing
                                                                       chains is used only for calibration. The full benchmark, Max,
The configuration effect ∆config is the cost of the changed            contains 7,828 cases on 999 chains in five tracks (Fig. S1
world when it is in place from the start of the instruction,           and Tab. S1). The core track crosses the eight core changes


                                                                   4
Table 1. Scope of CALVIN-MAX and related benchmarks. A                            Base run never meets the onset, for example because the
check marks a property that a benchmark’s cases cover, a circle                   chain has already failed, is unreached. Neither is discarded:
one covered only in part, and a cross one that is not covered. Chain              as in LIBERO-MAX, such a case keeps its Base outcome
means tasks of several instructions, Online a change during execu-
                                                                                  in Pre and Mid and counts in every success rate. We call all
tion, Prefix identical actions up to the change, Pre/Mid the same
change before and during the motion, Onset a varied moment of
                                                                                  other cases realized. Runs that fail for technical reasons are
change, Emb./int. changes to the robot and the instruction, Be-                   rerun, never dropped (Secs. B.4 and K.1).
hav. measures of how the robot responds, and Units the scored                     Lite and Max-A. For rapid iteration, Lite is a fixed subset
variants, episodes or cases. This paper evaluates held-out core and               of 672 Max cases, six for every combination of change, vari-
embodiment cases of CALVIN-MAX on all ten policies (Sec. 4.1).                    ant, and position or onset, drawn from the case descriptions
                                                                                  alone. An exploratory set repeats selected Lite cases at five
Benchmark          Chain Online Prefix Pre/Mid Onset Emb./int. Behav. Units       strengths. Because Lite shaped our hypotheses, we fixed
CALVIN [25]         ✓      ✗      ✗      ✗      ✗       ✗       ✗     1,000       them and the analysis code before running Max-A, the first
LIBERO-Plus [10]    ✗      ✗      ✗      ✗      ✗       ✗       ✗    10,030
LIBERO-PRO [47]     ✗      ✗      ✗      ✗      ✗       ✗       ✗    10,000
                                                                                  third of the cases, in chain order, for every change, variant
LIBERO-MAX [43]     ✗      ✓      ✓      ◦      ✗       ✗       ◦     8,000       and position of the core and embodiment tracks. Without its
CALVIN-MAX          ✓      ✓      ✓      ✓      ✓       ✓       ✓     7,828       Lite cases, Max-A has 1,526 cases per policy on 385 chains.
                                                                                  It is our confirmatory set, and each test is also reported on
                                                                                  the union of Lite and Max-A (Secs. C and K.2).
and their two variants with the five positions on 60 chains
each, which gives 4,680 cases because receptacle relocation
                                                                                  4. Results
has none at the first position, where nothing is held yet. The
phase track places four changes at up to six onsets (2,100                        4.1. Experimental setup
cases), the embodiment track holds the arm push and grasp
loss (450), the intent track the instruction revisions (298)                      Policies. We evaluate ten released checkpoints trained
and the null track the null controls (300). Table 1 compares                      for CALVIN ABC→D. Five are VLAs (FLOWER [34], X-
this scope with related benchmarks.                                               VLA [46], π0.5 [2], UniVLA [5] and OpenVLA-OFT [16]),
                                                                                  two are diffusion policies (MoDE [33] and 3D Diffuser Ac-
Per-policy realization. The scene at instruction k depends                        tor [14], the only policy with depth input), two are predictive
on what the policy did in the earlier instructions, so the exact                  models that plan again at every step from ten past frames
result of a change, such as the pose of a relocated block,                        (GR-1 [38] and Seer-Large [35]), and RoboFlamingo [19]
cannot be fixed in advance. A case therefore fixes only                           is a vision-language model with a recurrent memory. We
what is independent of the policy: the chain, the position,                       run each policy with its reference inference code and com-
the change and its variant parameters, the onset rule and a                       pare its no-change score with the published one (Sec. D.2).
random seed. The concrete change is computed from each                            Every policy uses CALVIN’s limit of 360 steps per instruc-
policy’s Base run at the onset and applied in Pre and Mid.                        tion, which lowers the scores of three policies published
Cases are specified identically across policies, and Pre and                      with longer limits, 3D Diffuser Actor most of all. LIBERO-
Mid of a policy receive the same concrete change.                                 MAX also evaluated X-VLA and π0.5 .
Validity. Two properties of CALVIN require care. First,                           Protocol. We formed six hypotheses on Lite (H1 to H6,
its simulator holds state outside the observations, and restor-                   Tab. 3) and fixed them, together with the analysis code, be-
ing a saved state drifts by up to 1 cm. Every arm therefore                       fore running Max-A (Sec. K.2). All headline numbers come
replays its actions from the initial reset in a fresh simulator                   from the 1,526 held-out Max-A cases per policy, of which
process, and each policy must pass a null-control check be-                       1,377 are core cases, and the diagnostic arms of Sec. 4.4 run
fore evaluation: of 293 null runs, 283 reproduce Base bit for                     on its 887 perceptual core cases. We report success on the
bit and 290 keep the outcome of every instruction (Sec. D.3).                     affected instruction over all assigned cases, together with
Second, CALVIN judges an instruction against the scene                            the differences of Eq. (1). The change is realized in 45 to
at its start, so moving an object can by itself complete or                       81% of a policy’s core cases and the others keep their Base
break a task. For changes that move an object or the robot,                       outcome, so these differences average over cases in which
we update the moved object’s pose in this reference scene                         nothing changed. Comparisons of the timing effect between
and require that the verdict stay unchanged while the robot                       channels use only realized cases, which are the same for
holds still for 30 steps. Each case is also replayed to its                       Pre and Mid, and count the two embodiment changes as
onset to confirm that the change can be applied and leaves                        physical, as the frozen analysis code does (Sec. K.2). Unless
the task feasible. In a human audit of 400 realized cases of                      noted, intervals are 95% bootstrap intervals that resample
one policy, an author who saw the change but not the out-                         whole chains, because the cases on a chain share one Base
come judged none infeasible and two unclear (Sec. B.5). A                         rollout, and estimates pooled over policies weight each pol-
case that fails these checks is unrealizable, and a case whose                    icy equally. Tests on single policies are Holm-corrected


                                                                              5
                        Pre − Base (pp)             Mid − Pre (pp)
                                                                                          detect no such benefit. Their pooled ∆timing is −0.6 [−2.2,
                                                                         Physical
    Target relocation                                                    Perceptual       +0.9]: the estimate lies inside the ±1-point band that we
Receptacle relocation
                                                                                          fixed in advance and its interval includes zero, so we report
                                                                                          no detectable timing effect for physical changes in either
   Obstacle insertion
                                                                                          direction (H2 in Tab. 3), although the interval does not rule
        Camera shift                                                                      out a cost of up to 2.2 points.
  Sensor-noise onset                                                                          Our primary test (H1) is the difference between the two
  Illumination switch                                                                     channels. Pooled over the policies it is +6.0 [+4.1, +7.9]
                                                                                          points (p < 0.001; Fig. 2c), and it remains when 3D Diffuser
 Visual-theme switch
                                                                                          Actor is left out and when the Lite cases are added (Tab. 3).
     Distractor burst
                                                                                          The difference is positive for every policy, from +1.3 to +12.8
                            −30   −20     −10   0    −5     0        5   10      15       points, but after correction it is significant for only four of
                                                                                          them (X-VLA, Seer-Large, UniVLA and 3D Diffuser Actor).
Figure 3. The cost of the changed world (Pre −Base, left) and
                                                                                          The design anticipated this, with a power of about 0.25 to
the effect of timing (Mid −Pre, right) for each core change on the
held-out cases. Each open circle is one policy, and the diamond,                          detect a 5-point effect in one policy, and three training seeds
shading and thin line give the median, middle half and full range.                        of MoDE differ on Lite by about 4 points (Sec. D.3). We
For physical changes, at the top, the median timing effect is near or                     therefore read the result as a property of these policies as a
below zero, with policies on both sides, while perceptual changes                         group and not as a ranking among them.
mostly gain mid-motion.                                                                       Figure 3 shows which changes are responsible. Sensor
                                                                                          noise and distractors carry most of the perceptual benefit,
for the ten comparisons, and we claim no effect that lies                                 with a positive timing effect for all ten policies, and the
within the noise a policy shows under the null control, in                                illumination and visual-theme switches add a smaller one.
which Mid reproduces Base on all 30 Lite cases for every                                  Target relocation, receptacle relocation and obstacle insertion
policy (Secs. D.1 and D.3). The analyses of strength, onset                               have timing effects near or below zero for most policies.
phase and instruction revision lie outside Max-A and are
exploratory.                                                                              4.4. Rewinding the robot removes the benefit
                                                                                          Why should a policy cope better with a corrupted view that
4.2. Every policy loses success after a change
                                                                                          arrives mid-motion? At the moment of the change, Mid
Every policy completes the affected instruction less often                                differs from Pre in two ways: the policy may hold a queue
once the world changes (Fig. 2a, Tab. 2). The total effect                                of actions planned from the clean view, and its arm and
∆total ranges from −4.4 to −9.9 points, and between 5.4 and                               memory are already part of the way through the motion.
25.7% of the affected instructions that a policy solves in                                Two diagnostic arms remove these one at a time. Mid-flush
Base fail in Mid (Tab. S9). These losses are smaller than in                              applies the change as Mid does but discards the queued
LIBERO-MAX, but the two are not directly comparable,                                      actions, so that the policy must plan again from the changed
since CALVIN scores each short instruction separately and                                 view. Mid-rewind also returns the arm and the policy’s
unrealized cases keep their Base outcome.                                                 memory to their state at the start of the instruction, while the
   For every policy the configuration effect ∆config (−6.0 to                             world stays changed. If nothing else separates Mid from Pre,
−13.1 points) is larger in magnitude than the total effect,                               a rewound run should then succeed as often as Pre. The
so the changed world costs more when it is in place from                                  rewind is not applied when the robot touches an object at
the start of the instruction than when it arrives mid-motion.                             the onset, so cases with a held block drop out (Sec. F.1). We
LIBERO-MAX observed this under a camera shift with                                        run the rewind on every policy and the flush on the six that
a control applied at reset; for X-VLA it recurs here with a                               execute more than one action per query (H3).
control that shares the history of the run (Base 82.8, Pre                                    Rewinding removes the benefit for every policy. Mid
49.4, Mid 63.8%). Which change costs most differs between                                 succeeds more often than the rewound run for every policy,
policies (Fig. 3, Sec. E.2).                                                              by +3.0 to +20.4 points, and each difference is significant
                                                                                          after correction (Fig. 4a). This is what we would expect if the
4.3. The timing effect depends on the channel                                             benefit lay in where the robot is when the change arrives: a
Whether timing matters depends on the channel of the change                               policy that is part of the way through the motion has less left
(Fig. 2b). When a perceptual change arrives mid-motion,                                   to do from the corrupted view. The stricter question, which
policies do better than when the same change is present from                              decides H3, is whether the rewound run then matches Pre.
the start: ∆timing is positive for every policy, from +1.6 to                             It does, to within the ±3 points that we fixed in advance,
+7.8 points, and +5.4 [+4.3, +6.4] when pooled. For physical                              for three policies (MoDE, X-VLA and Seer-Large), the only
changes, which here include the two changes to the robot, we                              ones for which our rule confirms that the benefit comes from


                                                                                      6
Table 2. Results for each policy on the held-out cases. H/Q gives the actions a policy predicts and executes per query, and Chain the
instructions it completes on average with no change. Success is how often the affected instruction is completed in each run, over all 1,377
assigned core cases, and the paired differences split the total loss into the cost of the changed world and the effect of timing. The last three
columns give the timing effect by channel on realized cases, where physical also includes the two embodiment changes, and the difference
between channels, with 95% intervals; the difference is significant after correction for X-VLA, UniVLA, 3D Diffuser Actor and Seer-Large.
Each policy runs with its released settings, so rows compare released policies, not designs.

                                                        Success (%) ↑         Paired difference (pp)                                  ∆timing by channel (pp)
Family         Policy              H/Q Chain↑
                                                    Base Pre Mid ∆total ↑ ∆config ↑ ∆timing                      Perceptual                    Physical                    Difference
VLA            FLOWER              10/10     4.53    92.7    84.6   88.2     −4.6      −8.1      +3.6        +5.1 [ +3.3,     +6.9]     +2.3 [ −0.5,      +5.1]      +2.7 [ −0.4, +6.1]
               X-VLA               30/20     4.10    81.8    69.6   73.2     −8.6      −12.2     +3.6        +6.8 [ +4.4,     +9.3]     +1.0 [ −2.7,      +4.7]      +5.8 [ +1.3, +10.3]
               π0.5                 5/5      3.73    75.0    69.0   70.0     −5.0      −6.0      +1.0        +1.6 [ −0.5,     +3.9]     +0.3 [ −3.1,      +3.8]      +1.3 [ −2.8, +5.4]
               UniVLA              12/12     3.73    71.5    59.8   61.7     −9.8      −11.7     +1.9        +5.0 [ +1.7,     +8.3]     −2.9 [ −7.5,      +1.6]      +7.9 [ +2.5, +13.4]
               OpenVLA-OFT          1/1      2.85    57.2    45.2   47.5     −9.7      −12.0     +2.3        +5.6 [ +1.7,     +9.4]     +1.0 [ −4.0,      +6.1]      +4.6 [ −1.9, +11.0]
Diffusion      MoDE              10/10       4.05    79.3    71.2 73.6       −5.7       −8.1     +2.5        +5.1 [ +2.8, +7.6]         −1.0 [ −5.7,      +3.5]      +6.1 [ +1.1, +11.2]
               3D Diffuser Actor 19/19       1.93    38.2    30.6 32.1       −6.1       −7.6     +1.5        +7.8 [ +2.9, +12.8]        −5.0 [−12.2,      +2.1]     +12.8 [ +5.0, +20.6]
Predictive     GR-1                  1/1     3.20    66.5    53.4 56.6       −9.9      −13.1     +3.2        +6.6 [ +3.8,     +9.4]     +1.0 [ −3.3,      +5.4]      +5.6 [ +0.4, +10.8]
               Seer-Large            1/1     4.27    85.1    77.3 79.6       −5.5      −7.8      +2.3        +4.4 [ +2.6,     +6.3]     −1.9 [ −4.9,      +1.1]      +6.4 [ +2.8, +10.0]
VLM+LSTM RoboFlamingo                1/1     2.48    51.4    44.7 47.0       −4.4       −6.7     +2.3        +5.5 [ +1.9,     +9.1]     −1.0 [ −5.7,      +3.7]      +6.6 [ +0.7, +12.4]
All ten policies, equal weight               3.49    69.9    60.5 63.0       −6.9       −9.3     +2.4        +5.4 [ +4.3,     +6.4]     −0.6 [ −2.2,      +0.9]      +6.0 [ +4.1,       +7.9]



Table 3. The hypotheses we fixed before running the held-out cases                                                   (a) Rewinding removes the benefit (b) What rewind leaves
and how each test came out. Estimates are in pp with 95% intervals,                                        All ten
or ranges over the ten policies for per-policy tests, and significance                                  FLOWER                            Mid − Pre               rewind − Pre
                                                                                                                                          Mid − rewind            same budget
is Holm-corrected over the policies (Tab. S24). H4 and H5 need                                            X-VLA                                                                           ✓
sweeps that the held-out set does not contain; they were set aside                                            π0.5
as exploratory before it was run (Sec. 4.6).
                                                                                                         UniVLA
                                                                                                 OpenVLA-OFT
Test                                    Estimate (pp)               Result
                                                                                                           MoDE                                                                           ✓
H1 timing helps perceptual more than physical changes                                           3D Diffuser Actor
 all ten policies                     +6.0 [+4.1, +7.9]             holds
 without 3D Diffuser Actor            +5.2 [+3.4, +7.0]             holds                                   GR-1
 with the Lite cases added            +6.8 [+5.2, +8.4]             holds                               Seer-Large                                                                        ✓
 each policy                          +1.3 to +12.8                 4/10 significant              RoboFlamingo
H2 physical changes show no timing effect
                                                                                                                       0         10         20                       −10          0
 all ten policies                     −0.6 [−2.2, +0.9]             no effect seen
                                                                                                                            pp, 95% interval                pp, 90% interval; band ±3
H3 rewinding removes the perceptual benefit
 Mid minus rewound run               +3.0 to +20.4                  10/10 significant          Figure 4. Panel (a) compares Mid with Pre and with a rewound
 rewound run minus Pre               −12.4 to +0.7                  3/10 within ±3
                                                                                               run, whose arm and memory return to the start of the instruction
H4 benefit grows with the damage        not run on held-out cases exploratory                  while the world stays changed, on the realized perceptual cases in
H5 loss comes before contact            not run on held-out cases exploratory
                                                                                               which the robot can be rewound, with 95% intervals. Mid beats
H6 a change still hurts the next instruction                                                   the rewound run for every policy, so rewinding removes the benefit.
 Mid minus Base                           −16.8 to −5.0             10/10 significant          Panel (b) shows what remains, the rewound run minus Pre, as run
                                                                                               and with Pre given the same remaining steps, with 90% intervals;
                                                                                               a check marks each policy inside the shaded ±3 band. The top row
motion already under way (Sec. K.2). FLOWER and GR-1
                                                                                               pools the ten policies (descriptive).
miss this margin by less than a point, and for the other five
the rewound run falls below Pre (Fig. 4b). Most of that
shortfall arises because a rewound run restarts the instruction                                and this differs between the released checkpoints. X-VLA,
with only the steps that Mid had left, a median of 28 to 66                                    which executes 20 of its 30 predicted actions before it looks
fewer than the 360 that Pre receives. When Pre is held to                                      again, holds most of it in its queue (+4.7 of the +6.2 points
the same number of steps (an exploratory check), the gap for                                   by which Mid beats its rewound run). FLOWER, MoDE
3D Diffuser Actor, which the 360-step limit constrains most,                                   and UniVLA hold it in the state of the robot and the policy’s
shrinks from −12.4 to −1.3 points, and every gap except                                        memory (+4.1, +3.0 and +7.1 points). These splits are a
that of UniVLA (−4.3 [−7.3, −1.3]) is within 1.8 points of                                     few points wide, about the spread between training seeds
zero.                                                                                          (Sec. D.3), so we read them as descriptive. The four policies
   The flush arm indicates where a policy holds the benefit,                                   that plan again at every step have no queue and still beat


                                                                                          7
                     Success on the next instruction           Difference   Odds ratio
                                                                                               4.6. Changes to the robot, and exploratory analyses
                         Base       Mid                        Mid−Base     k+1 k+2. . 5
        FLOWER                                                    −6.7      2.44   2.27        Max-A also covers the two embodiment changes for all ten
          X-VLA                                                   −8.8      2.32   1.96        policies (Tab. S21). A push on the arm changes success
             π0.5                                                 −6.3      1.89   1.74
                                                                 −16.8      3.13   2.41
                                                                                               on the affected instruction by −4.2 [−6.5, −2.2] points on
         UniVLA
  OpenVLA-OFT                                                    −12.7      1.87   1.47        average over all assigned cases (−5.6 [−8.8, −2.7] where
           MoDE                                                   −7.0      1.85   1.51        it is realized), and it shows no timing effect (−0.3 [−3.4,
 3D Diffuser Actor                                                −6.8      1.32   1.04
                                                                                               +2.8]). A block slipping from the gripper applies only when
            GR-1                                                 −10.8      1.99   1.62
       Seer-Large                                                 −5.0      1.89   1.97        a block is held at the onset, in 11 to 26 of the 49 cases per
   RoboFlamingo                                                   −7.2      1.44   1.10        policy; where it occurs it costs 4.9 points on average [−8.5,
                          60      70      80       90                                          −1.7] (−1.6 [−2.9, −0.4] over all assigned cases).
                 %, affected instruction solved in both runs                                       Three further analyses lie outside Max-A, use small sam-
                                                                                               ples and are exploratory. Under sensor noise at four times
Figure 5. Success on the next instruction with no change (Base)
                                                                                               the default strength (60 Lite cases per policy), Mid recovers
and after a change (Mid), among held-out cases in which both runs
completed the affected instruction. The comparison is conditional
                                                                                               53 to 67% of the loss in Pre for five policies and 8 to 13%
on that success and is not a causal estimate over all cases. The                               for four (H4; Sec. G.1). When the onset of sensor noise is
columns give the difference in points and how much higher the                                  moved through the instruction for three policies, the loss
odds of failing are after the change, on the next instruction (k+1)                            falls mostly before contact (H5; Sec. G.2). A revised in-
and on each later one.                                                                         struction is the only change whose pooled timing effect is
                                                                                               negative, −9.4 [−16.4, −3.6] points over 230 Lite cases,
the rewound run by +4.0 to +8.1 points, so a queue is not                                      with no single policy significant (Sec. J.2).
required.                                                                                      Limitations. All results come from one simulator and from
   The same progress does not help when an object moves                                        released checkpoints with one training seed each on the held-
(Max-A, exploratory; Tab. S19). After a target relocation, the                                 out cases, run under a common limit of 360 steps, so we
tool centre turns toward the block’s new pose within a few                                     report effects for the ten policies as a group and do not rank
steps in the runs that fail as in those that succeed, and only                                 them. No policy is run on all 7,828 cases: the confirmatory
27 of the 150 failures across the ten policies pass through                                    results use a held-out third of the core and embodiment
the block’s old pose, so most failures do not reach for the                                    tracks, whose cases are disjoint from Lite’s but share chains
old pose.                                                                                      with them, and the analyses of strength, onset phase and
4.5. The cost extends to the next instruction                                                  revised instructions use small sets outside it. Comparisons
                                                                                               between channels use realized cases, so they are conditional
Because CALVIN’s tasks are chains, we can ask what a                                           on each policy’s own Base trajectory. The rewound run has
change costs after the policy has dealt with it. Where the                                     fewer steps than Pre and leaves out cases with a held block.
affected instruction succeeded in both Base and Mid, we                                        Our hypotheses were fixed in a dated internal record before
compare success on the next instruction, with the change                                       the held-out runs, not in a public registry.
still in place. It is lower after the change for all ten policies,
by 5.0 to 16.8 points, and significantly so for each of them in                                5. Conclusion
a one-sided test after correction (H6; Fig. 5, Tab. S18). This
comparison is conditional on success in both arms.                                             We introduced CALVIN-MAX, a benchmark that measures
    Every core change stays in place to the end of the chain,                                  not only whether a change during execution hurts a robot
so this cost could come from the changed world or from                                         policy, but also when it hurts and what it costs afterwards. Its
having met the change mid-motion. The Pre arm helps to                                         three arms share every action before the affected instruction,
tell them apart (exploratory; Sec. H). Where all three arms                                    so each loss divides into the cost of acting in a changed
complete the affected instruction, success on the next one                                     world and the effect of meeting the change mid-motion. On
falls from 85.5% in Base to 78.0% in Pre and 77.5% in                                          held-out cases, ten released policies as a group lose less to a
Mid, and Mid differs from Pre by only −0.5 [−1.6, +0.5]                                        perceptual change when it arrives mid-motion, a benefit that
points (−2.2 [−4.0, −0.3] for physical changes alone). The                                     rewinding the robot removes, and show no detectable effect
cost is thus about the same whenever the change arrived,                                       of timing for a physical change. A policy that copes with a
which is consistent with a cost of the changed world that a                                    change still fails the next instruction more often while the
policy pays again on the next instruction. The three arms                                      change stays in place. The benchmark makes it possible to
also end the affected instruction in different states, which                                   test whether a response to change can be selective, keeping
this comparison does not separate. In an exploratory hazard                                    progress under a corrupted view and dropping it once an
model the odds of failing stay 1.67 [1.52, 1.85] times higher                                  object has moved. We will release the cases, the runner, the
on each later instruction.                                                                     per-case results and the analysis code.


                                                                                           8
LLM Usage Statement                                                           Danfei Xu. ReSteer: Quantifying and refining the steerability
                                                                              of multitask robot policies. arXiv preprint arXiv:2603.17300,
The authors conceived the study, designed the benchmark                       2026. 3
and the evaluation protocol, decided what to run, how
                                                                          [7] Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric
to analyse it and what to conclude, and carried out the
                                                                              Cousineau, Benjamin Burchfiel, and Shuran Song. Diffu-
human feasibility audit. An AI coding agent (Claude,
                                                                              sion policy: Visuomotor policy learning via action diffusion.
Anthropic) worked under their supervision on four parts
                                                                              In Robotics: Science and Systems (RSS), 2023. 3, 12
of the paper. It wrote and tested the code to the authors’
specifications, including the scripts that build the benchmark            [8] Rongxu Cui, Zongzheng Zhang, Jingrui Pang, Haohan Chi,
cases. It launched and monitored the experiments and                          Jinbang Guo, Saining Zhang, Shaoxuan Xie, Xin Jin, Yao Mu,
the analysis scripts that the authors designed. It produced                   Jiaolong Yang, Guocai Yao, Xianyuan Zhan, Ya-Qin Zhang,
the figures from the results. It drafted and edited the                       and Hao Zhao. LIBERO-Safety: A comprehensive benchmark
text to the authors’ outline. Three AI tools (Claude                          for physical and semantic safety in vision-language-action
Fable 5.2, Anthropic, and GPT 6 Astra, OpenAI, both                           models. arXiv preprint arXiv:2606.23686, 2026. 12
at high reasoning effort; Deep Review, Google) also                       [9] Heng Fang, Shangru Li, Shuhan Wang, Xuanyang Xi,
reviewed a draft, and the authors decided which of their                      Dingkang Liang, and Xiang Bai. Towards generalizable
suggestions to adopt. The authors reviewed and approved                       robotic manipulation in dynamic environments. arXiv
the code and the text and are responsible for all content.                    preprint arXiv:2603.15620, 2026. 3
                                                                         [10] Senyu Fei, Siyin Wang, Junhao Shi, Zihao Dai, Jikun Cai,
                                                                              Pengfang Qian, Li Ji, Xinzhe He, Shiduo Zhang, Zhaoye Fei,
References                                                                    Jinlan Fu, Jingjing Gong, and Xipeng Qiu. LIBERO-Plus: In-
                                                                              depth robustness analysis of vision-language-action models.
 [1] Ossama Ahmed, Frederik Träuble, Anirudh Goyal, Alexan-                  arXiv preprint arXiv:2510.13626, 2025. 2, 3, 5
     der Neitz, Yoshua Bengio, Bernhard Schölkopf, Manuel               [11] Jiayuan Gu, Fanbo Xiang, Xuanlin Li, Zhan Ling, Xiqiang
     Wüthrich, and Stefan Bauer. CausalWorld: A robotic manip-               Liu, Tongzhou Mu, Yihe Tang, Stone Tao, Xinyue Wei, Yun-
     ulation benchmark for causal structure and transfer learning.            chao Yao, et al. ManiSkill2: A unified benchmark for general-
     arXiv preprint arXiv:2010.04296, 2020. 12                                izable manipulation skills. arXiv preprint arXiv:2302.04659,
 [2] Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia,                2023. 2, 3
     Danny Driess, Adnan Esmail, Michael Robert Equi, Chelsea            [12] Dan Hendrycks and Thomas Dietterich. Benchmarking neural
     Finn, Niccolo Fusai, Manuel Y. Galliker, Dibya Ghosh, Lachy              network robustness to common corruptions and perturbations.
     Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak,                    In International Conference on Learning Representations
     Tim Jones, Liyiming Ke, Devin LeBlanc, Sergey Levine,                    (ICLR), 2019. 3
     Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch,
                                                                         [13] Stephen James, Zicong Ma, David Rovick Arrojo, and An-
     Allen Z. Ren, Lucy Xiaoyang Shi, Laura Smith, Jost Tobias
                                                                              drew J Davison. RLBench: The robot learning benchmark &
     Springenberg, Kyle Stachowicz, James Tanner, Quan Vuong,
                                                                              learning environment. IEEE Robotics and Automation Letters,
     Homer Walke, Anna Walling, Haohuan Wang, Lili Yu, and
                                                                              5(2):3019–3026, 2020. 2, 3
     Ury Zhilinsky. π0.5 : A vision-language-action model with
     open-world generalization. In Conference on Robot Learning          [14] Tsung-Wei Ke, Nikolaos Gkanatsios, and Katerina Fragki-
     (CoRL), 2025. 3, 5                                                       adaki. 3D diffuser actor: Policy diffusion with 3D scene
                                                                              representations. In Conference on Robot Learning (CoRL),
 [3] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail,
                                                                              2024. 3, 5, 12
     Michael Robert Equi, Chelsea Finn, Niccolo Fusai, Lachy
     Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak,               [15] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao,
     Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, Mo-               Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Fos-
     hith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi,             ter, Grace Lam, Pannag R. Sanketi, Quan Vuong, Thomas
     Laura Smith, James Tanner, Quan Vuong, Anna Walling, Hao-                Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh,
     huan Wang, and Ury Zhilinsky. π0 : A vision-language-action              Sergey Levine, Percy Liang, and Chelsea Finn. OpenVLA:
     flow model for general robot control. In Robotics: Science               An open-source vision-language-action model. In Conference
     and Systems (RSS), 2025. 3                                               on Robot Learning (CoRL), 2024. 3
 [4] Kevin Black, Manuel Y. Galliker, and Sergey Levine. Real-           [16] Moo Jin Kim, Chelsea Finn, and Percy Liang. Fine-tuning
     time execution of action chunking flow policies. In Advances             vision-language-action models: Optimizing speed and suc-
     in Neural Information Processing Systems (NeurIPS), 2025.                cess. In Robotics: Science and Systems (RSS), 2025. 5
     3, 12                                                               [17] Meng Li, Zhen Zhao, Zhengping Che, Fei Liao, Kun Wu,
 [5] Qingwen Bu, Yanting Yang, Jisong Cai, Shenyuan Gao,                      Zhiyuan Xu, Pei Ren, Zhao Jin, Ning Liu, and Jian Tang.
     Guanghui Ren, Maoqing Yao, Ping Luo, and Hongyang Li.                    SwitchVLA: Execution-aware task switching for vision-
     UniVLA: Learning to act anywhere with task-centric latent                language-action models. arXiv preprint arXiv:2506.03574,
     actions. In Robotics: Science and Systems (RSS), 2025. 3, 5,             2025. 3
     12                                                                  [18] Xuanlin Li, Kyle Hsu, Jiayuan Gu, Karl Pertsch, Oier Mees,
 [6] Zhenyang Chen, Alan Tian, Liquan Wang, Benjamin Joffe,                   Homer Rich Walke, Chuyuan Fu, Ishikaa Lunawat, Isabel
     Yingyan Celine Lin, Yuxiao Chen, Siddharth Karamcheti, and               Sieh, Sean Kirmani, Sergey Levine, Jiajun Wu, Chelsea Finn,


                                                                     9
     Hao Su, Quan Vuong, and Ted Xiao. Evaluating real-world                    ulation. In Robotics: Science and Systems (RSS), 2024. 2,
     robot manipulation policies in simulation. arXiv preprint                  3
     arXiv:2405.05941, 2024. 3                                             [30] Amir Rasouli, Montgomery Alban, Sajjad Pakdamansavoji,
[19] Xinghang Li, Minghuan Liu, Hanbo Zhang, Cunjun Yu, Jie                     Zhiyuan Li, Zhanguang Zhang, Aaron Wu, and Xuan Zhao.
     Xu, Hongtao Wu, Chilam Cheang, Ya Jing, Weinan Zhang,                      Distracted robot: How visual clutter undermine robotic ma-
     Huaping Liu, Hang Li, and Tao Kong. Vision-language foun-                  nipulation. In IEEE International Conference on Robotics
     dation models as effective robot imitators. In International               and Automation (ICRA), 2026. 3
     Conference on Learning Representations (ICLR), 2024. 3, 5,            [31] Amir Rasouli, Yangzheng Wu, Zhiyuan Li, Rui Heng
     12                                                                         Yang, Xuan Zhao, Charles Eret, and Sajjad Pakdamansavoji.
[20] Xinghang Li, Peiyan Li, Long Qian, Minghuan Liu, Dong                      How VLAs (really) work in open-world environments. In
     Wang, Jirong Liu, Bingyi Kang, Xiao Ma, Xinlong Wang, Di                   IEEE/RSJ International Conference on Intelligent Robots and
     Guo, Tao Kong, Hanbo Zhang, and Huaping Liu. What mat-                     Systems (IROS), 2026. 12
     ters in building vision–language–action models for generalist         [32] Moritz Reuss, Ömer Erdinç Yağmurlu, Fabian Wenzel, and
     robots. Nature Machine Intelligence, 8(2):158–172, 2026. 12                Rudolf Lioutikov. Multimodal diffusion transformer: Learn-
[21] Yuanchang Liang, Xiaobo Wang, Kai Wang, Shuo Wang,                         ing versatile behavior from multimodal goals. In Robotics:
     Xiaojiang Peng, Haoyu Chen, David Kim Huat Chua, and                       Science and Systems (RSS), 2024. 3, 12
     Prahlad Vadakkepat. Adaptive action chunking at inference-            [33] Moritz Reuss, Jyothish Pari, Pulkit Agrawal, and Rudolf Li-
     time for vision-language-action models. In IEEE/CVF Con-                   outikov. Efficient diffusion transformer policies with mixture
     ference on Computer Vision and Pattern Recognition (CVPR),                 of expert denoisers for multitask learning. In International
     pages 20802–20811, 2026. 3, 12                                             Conference on Learning Representations (ICLR), 2025. 3, 5,
[22] Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu,                   12
     Yuke Zhu, and Peter Stone. LIBERO: Benchmarking knowl-                [34] Moritz Reuss, Hongyi Zhou, Marcel Rühle, Ömer Erdinç
     edge transfer for lifelong robot learning. In Advances in                  Yağmurlu, Fabian Otto, and Rudolf Lioutikov. FLOWER:
     Neural Information Processing Systems (NeurIPS), 2023. 2,                  Democratizing generalist robot policies with efficient vision-
     3                                                                          language-flow models. In Conference on Robot Learning
                                                                                (CoRL), 2025. 3, 5, 12
[23] Yuejiang Liu, Jubayer Ibn Hamid, Annie Xie, Yoonho Lee,
                                                                           [35] Yang Tian, Sizhe Yang, Jia Zeng, Ping Wang, Dahua Lin,
     Maximilian Du, and Chelsea Finn. Bidirectional decoding:
                                                                                Hao Dong, and Jiangmiao Pang. Predictive inverse dynamics
     Improving action chunking via guided test-time sampling.
                                                                                models are scalable learners for robotic manipulation. In In-
     In International Conference on Learning Representations
                                                                                ternational Conference on Learning Representations (ICLR),
     (ICLR), 2025. 3, 12
                                                                                2025. 3, 5, 12
[24] Oier Mees, Lukas Hermann, and Wolfram Burgard. What mat-
                                                                           [36] Guodong Wang, Chenkai Zhang, Qingjie Liu, Jinjin Zhang,
     ters in language conditioned robotic imitation learning over
                                                                                Jiancheng Cai, Junjie Liu, and Xinmin Liu. LIBERO-X:
     unstructured data. IEEE Robotics and Automation Letters, 7
                                                                                Robustness litmus for vision-language-action models. In
     (4):11205–11212, 2022. 12
                                                                                Robotics: Science and Systems (RSS), 2026. 2, 3
[25] Oier Mees, Lukas Hermann, Erick Rosete-Beas, and Wolfram              [37] Zhijie Wang, Zhehua Zhou, Jiayang Song, Yuheng Huang,
     Burgard. CALVIN: A benchmark for language-conditioned                      Zhan Shu, and Lei Ma. VLATest: Testing and evaluating
     policy learning for long-horizon robot manipulation tasks.                 vision-language-action models for robotic manipulation. Pro-
     IEEE Robotics and Automation Letters, 7(3):7327–7334,                      ceedings of the ACM on Software Engineering, 2(FSE):1615–
     2022. 2, 3, 4, 5, 12                                                       1638, 2025. 3
[26] Tongzhou Mu, Zhan Ling, Fanbo Xiang, Derek Yang, Xu-                  [38] Hongtao Wu, Ya Jing, Chilam Cheang, Guangzeng Chen,
     anlin Li, Stone Tao, Zhiao Huang, Zhiwei Jia, and Hao Su.                  Jiafeng Xu, Xinghang Li, Minghuan Liu, Hang Li, and Tao
     ManiSkill: Generalizable manipulation skill benchmark with                 Kong. Unleashing large-scale video generative pre-training
     large-scale demonstrations. arXiv preprint arXiv:2107.14483,               for visual robot manipulation. In International Conference
     2021. 3                                                                    on Learning Representations (ICLR), 2024. 3, 5, 12
[27] Soroush Nasiriany, Abhiram Maddukuri, Lance Zhang, Adeet              [39] Haozhe Xie, Beichen Wen, Jiarui Zheng, Zhaoxi Chen,
     Parikh, Aaron Lo, Abhishek Joshi, Ajay Mandlekar, and Yuke                 Fangzhou Hong, Haiwen Diao, and Ziwei Liu. DynamicVLA:
     Zhu. RoboCasa: Large-scale simulation of household tasks                   A vision-language-action model for dynamic object manipu-
     for generalist robots. In Robotics: Science and Systems (RSS),             lation. arXiv preprint arXiv:2601.22153, 2026. 3
     2024. 3, 12                                                           [40] Chao Yu, Yuanqing Wang, Zhen Guo, Hao Lin, Si Xu,
[28] Sajjad Pakdamansavoji, Mozhgan Pourkeshavarz, Adam Si-                     Hongzhi Zang, Quanlu Zhang, Yongji Wu, Chunyang Zhu,
     gal, Zhiyuan Li, Rui Heng Yang, and Amir Rasouli. Improv-                  Junhao Hu, Zixiao Huang, Mingjie Wei, Yuqing Xie, Ke Yang,
     ing robotic manipulation robustness via NICE scene surgery.                Bo Dai, Zhexuan Xu, Jiakun Du, Xiangyuan Wang, Xu Fu,
     In IEEE International Conference on Robotics and Automa-                   Letong Shi, Zhihao Liu, Kang Chen, Weilin Liu, Gang Liu,
     tion (ICRA), 2026. 34                                                      Boxun Li, Jianlei Yang, Zhi Yang, Guohao Dai, and Yu Wang.
[29] Wilbert Pumacay, Ishika Singh, Jiafei Duan, Ranjay Krishna,                RLinf: Flexible and efficient large-scale reinforcement learn-
     Jesse Thomason, and Dieter Fox. THE COLOSSEUM: A                           ing via macro-to-micro flow transformation. arXiv preprint
     benchmark for evaluating generalization for robotic manip-                 arXiv:2509.15965, 2025. 21


                                                                      10
[41] Tianhe Yu, Deirdre Quillen, Zhanpeng He, Ryan Julian, Karol
     Hausman, Chelsea Finn, and Sergey Levine. Meta-World: A
     benchmark and evaluation for multi-task and meta reinforce-
     ment learning. In Conference on Robot Learning (CoRL),
     pages 1094–1100. PMLR, 2020. 2, 3
[42] Shiduo Zhang, Zhe Xu, Peiju Liu, Xiaopeng Yu, Yuan Li,
     Qinghui Gao, Zhaoye Fei, Zhangyue Yin, Zuxuan Wu, Yu-
     Gang Jiang, et al. VLABench: A large-scale benchmark
     for language-conditioned robotics manipulation with long-
     horizon reasoning tasks. arXiv preprint arXiv:2412.18194,
     2024. 3
[43] Yunbei Zhang, Zijian Jin, Yuanzhe Liu, Janet Wang,
     Xilun Zhang, Yuyou Zhang, Zhenyu Zhang, Daoan Zhang,
     Shuaicheng Niu, Gen Li, Jianfei Yang, Jihun Hamm, Ismini
     Lourentzou, Weirui Ye, Bo Liu, Peter Stone, and Marco
     Pavone. LIBERO-MAX: Do robot policies adapt when the
     world changes? arXiv preprint arXiv:2609.36518, 2026. 2, 3,
     4, 5, 12
[44] Zhanguang Zhang, Zhiyuan Li, Behnam Rahmati, Rui Heng
     Yang, Yintao Ma, Amir Rasouli, Sajjad Pakdamansavoji,
     Yangzheng Wu, Lingfeng Zhang, Tongtong Cao, Feng Wen,
     Xinyu Wang, Xingyue Quan, and Yingxue Zhang. Do world
     action models generalize better than VLAs? A robustness
     study. arXiv preprint arXiv:2603.22078, 2026. 3
[45] Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea
     Finn. Learning fine-grained bimanual manipulation with low-
     cost hardware. In Robotics: Science and Systems (RSS), 2023.
     3, 12
[46] Jinliang Zheng, Jianxiong Li, Zhihao Wang, Dongxiu Liu,
     Xirui Kang, Yuchun Feng, Yinan Zheng, Jiayin Zou, Yilun
     Chen, Jia Zeng, Tai Wang, Ya-Qin Zhang, Jingjing Liu, and
     Xianyuan Zhan. X-VLA: Soft-prompted transformer as scal-
     able cross-embodiment vision-language-action model. In In-
     ternational Conference on Learning Representations (ICLR),
     2026. 3, 5
[47] Xueyang Zhou, Yangming Xu, Guiyao Tie, Yongchao Chen,
     Guowen Zhang, Duanfeng Chu, Pan Zhou, and Lichao Sun.
     LIBERO-PRO: Towards robust and fair evaluation of vision-
     language-action models beyond memorization. arXiv preprint
     arXiv:2510.03827, 2025. 2, 3, 5
[48] Brianna Zitkovich, Tianhe Yu, Sichun Xu, Peng Xu, Ted
     Xiao, Fei Xia, Jialin Wu, Paul Wohlhart, Stefan Welker,
     Ayzaan Wahid, Quan Vuong, Vincent Vanhoucke, Huong T.
     Tran, Radu Soricut, Anikait Singh, Jaspiar Singh, Pierre Ser-
     manet, Pannag R. Sanketi, Grecia Salazar, Michael S. Ryoo,
     Krista Reymann, Kanishka Rao, Karl Pertsch, Igor Mor-
     datch, Henryk Michalewski, Yao Lu, Sergey Levine, Lisa
     Lee, Tsang-Wei Edward Lee, Isabel Leal, Yuheng Kuang,
     Dmitry Kalashnikov, Ryan Julian, Nikhil J. Joshi, Alex Ir-
     pan, Brian Ichter, Jasmine Hsu, Alexander Herzog, Karol
     Hausman, Keerthana Gopalakrishnan, Chuyuan Fu, Pete Flo-
     rence, Chelsea Finn, Kumar Avinava Dubey, Danny Driess,
     Tianli Ding, Krzysztof Marcin Choromanski, Xi Chen, Yev-
     gen Chebotar, Justice Carbajal, Noah Brown, Anthony Bro-
     han, Montserrat Gonzalez Arenas, and Kehang Han. RT-2:
     Vision-language-action models transfer web knowledge to
     robotic control. In Conference on Robot Learning (CoRL),
     pages 2165–2183, 2023. 3


                                                                     11
     CALVIN-MAX: When Does a Mid-Execution Change Hurt a Robot Policy?
                                                   Supplementary Material
                             Contents                                A. Additional Related Work
A         Additional Related Work                          12        A.1. Benchmarks and mid-execution changes
    A.1      Benchmarks and mid-execution changes          12
                                                                     Beyond the benchmarks in Sec. 2, household, biman-
    A.2      Language-conditioned policies on CALVIN       12
                                                                     ual and safety-oriented suites broaden scenes and failure
    A.3      Action chunking and replanning                12
                                                                     types [8, 27], an analysis of long-horizon household tasks
B         Benchmark Construction and Examples              12        argues that success rates alone can hide unsafe behaviour
    B.1      Design requirements                           12        and overstate performance [31], and causal and intervention-
    B.2      Chain selection and allocation                13        based environments vary physical factors in a controlled
    B.3      Changes, onsets and parameters                13        way [1]. Most measure success under conditions fixed at the
    B.4      Validity and treatment of failures            13        start. LIBERO-MAX [43] is the first we know of to pair
    B.5      Human feasibility audit                       15        rollouts around a single change applied after an identical
    B.6      Qualitative intervention examples             15        executed prefix; CALVIN-MAX adopts that unit and adds
C         CALVIN-MAX Lite                                  15        the arms, tracks and measurements described in Sec. 3.
    C.1     Outcome-independent subset                     15
                                                                     A.2. Language-conditioned policies on CALVIN
    C.2     Agreement with Max-A                           15
                                                                     CALVIN was introduced with play-data baselines [25] and
D       Evaluation Protocol and Policy Details             15
                                                                     hierarchical latent-plan policies [24]. Diffusion transformers
    D.1    Metrics and statistical comparisons             15
                                                                     conditioned on multimodal goals [32], mixture-of-experts
    D.2    Released checkpoints and reproduction           21
                                                                     denoisers [33] and flow-matching VLAs [34] now approach
    D.3    Noise floor and training seeds                  21
                                                                     saturation of the ABC→D average chain length. Vision-
E         Paired Outcomes and Breakdowns                   22        language backbones with recurrent heads [19, 20], video-
    E.1       Paired outcomes and coverage                 22        pretrained GPT policies [38], predictive inverse-dynamics
    E.2       Results for each change                      23        models [35], latent-action VLAs [5] and 3D policies [14]
    E.3       Effects by chain position                    23        represent other design choices. High Base success makes
F         Timing Mechanism                                 25        the paired loss on the affected instruction interpretable: a
    F.1      Diagnostic arms                               25        policy that already fails cannot lose.
    F.2      Strong sensor noise                           26
    F.3      Changes that are undone                       26
                                                                     A.3. Action chunking and replanning
G       Strength and Onset Phase                           27        Action chunking [45] and diffusion policies [7] execute sev-
    G.1     Strength of the change                         27        eral actions open loop. Bidirectional decoding [23], real-
    G.2     Onset phase                                    27        time chunking [4] and adaptive chunk lengths [21] trade off
                                                                     consistency and reactivity. Our flush, rewind and gate arms
H         Consequences Down the Chain                      28
                                                                     (Secs. F and I.2) measure how the timing effect changes
I         Behaviour and Queue-Level Responses              29        when the queued actions are discarded or the robot and pol-
    I.1      Behaviour metrics                             29        icy are returned to the start of the instruction.
    I.2      Oracle flush and disagreement gate            30
J       Changes to the Robot and the Instruction           30        B. Benchmark Construction and Examples
    J.1    Changes to the robot                            30
                                                                     B.1. Design requirements
    J.2    Revised instructions                            30
K       Audit Trail and Pre-specified Analysis Plan        30
                                                                     Five requirements define the comparison. Temporal place-
    K.1    Corrections found by audit                      30
                                                                     ment: the change occurs after the policy has begun the af-
    K.2    Confirmatory hypotheses for Max                 30
                                                                     fected instruction. Shared history: all arms share the in-
                                                                     structions, initial state, seed and executed prefix through
L         Discussion and Future Directions                 33        instruction k−1. Same change: Pre and Mid receive the
    L.1      Interpreting progress on the benchmark        33        same concrete change. Every case counts: unreached and
    L.2      Scope and limitations                         33        unrealizable cases stay in every success rate. Blind to out-
    L.3      Learning and evaluating responses to change   34        comes: the cases, the onsets and the concrete changes are all
    L.4      Compute and release                           34        chosen without reference to policy outcomes.


                                                                12
Table S1. Number of cases in each track of Max and of Lite. Every          blocks, and must remain visible.
case shares its chain’s Base rollout and receives a Pre and a Mid
                                                                           The same change in Pre. The concrete change is computed
rollout, except phase cases, which receive only Mid. Lite takes six
cases per combination, drawn with seed 20261029.                           once, from the Base state at the onset, and Pre applies that
                                                                           same change at the start of the instruction. A relocated block
Track        Changes              Onsets                 Max Lite          or joint is set to the same final pose. A grasp loss places the
                                                                           block on the surface at the point below where it was held
Core       8 core changes, 2      pre-grasp (obstacle:   4,680 468
           variants, k=1..5       approach)                                at the onset, since nothing is held yet when the instruction
Phase      target, receptacle,    up to six onsets       2,100 126         begins. An arm push displaces the arm by the same vector
           camera, arm push                                                from its pose at the start. A case is therefore realized, or not,
Embodiment arm push, grasp loss   pre-grasp, transport    450   18         for both arms together. For the two changes to the robot, Pre
Intent     instruction revision   pre-grasp               298   30
Null       null control           pre-grasp               300   30         thus meets a related but not identical change: a block already
                                                                           lying at the drop point, a relocation rather than a lost grasp,
Total                                                    7,828 672
                                                                           and the same displacement applied to a different arm pose.
                                                                           The split ∆total = ∆config + ∆timing holds on any common
                                                                           set of cases regardless, but for these changes ∆timing also
B.2. Chain selection and allocation
                                                                           contains this difference. In both arms the order is the same:
Figure S1 shows how the benchmark is built from CALVIN’s                   Base’s actions are replayed from the initial reset in a fresh
evaluation chains, and Tab. S1 gives the Max allocation. In                process up to the branch point; the policy is reset (Pre) or
the core track, every combination of a change, a variant and               its state at the onset restored (Mid); the change is applied,
a position has 60 chains, except receptacle relocation at the              followed by a collision pass; the reference scene is recorded
first position, which has none because nothing is held at                  (Sec. B.4); and the run continues from a new observation,
the start of a chain (4,680 cases rather than 4,800). Chains               Mid first executing any actions left in its queue.
are drawn independently for each combination with seed
20261028 from the 1,000 frozen evaluation chains, whose                    B.4. Validity and treatment of failures
list is fixed once because CALVIN’s sampler depends on                     Exact replay. Hidden simulator state (joint and object
process scheduling; one chain is drawn by no combination,                  velocities, button logic, the controller’s target pose) is not in
so Max covers 999. The phase track places target relocation                CALVIN’s observations, and restoring a saved state within a
at four onsets (not transport or place, when the target is                 process drifts by up to 1 cm. Every arm replays actions from
already held), receptacle relocation at five (not transport),              the initial reset in a fresh process, rendered or not. Each
and camera shift and arm push at all six, with 100 cases                   policy seeds its sampling noise per query from the case, so a
per onset, and runs only Mid. The embodiment track has                     replayed run draws the same actions. The policy’s internal
150 cases for each arm-push variant at the pre-grasp onset                 state (queued actions, histories, buffers of robot state) is
and 150 grasp losses at transport. The intent track has 298                saved at the onset. Each policy runs a null-control check
cases because two of its 300 drawn chains admit no feasible                before evaluation: 283 of 293 null runs reproduce Base
revision.                                                                  bit for bit and 290 keep the outcome of every instruction
                                                                           (Sec. D.3). MoDE’s 12 null runs were spread over three
B.3. Changes, onsets and parameters
                                                                           copies of its policy server and are all bit-identical, so copies
Table S2 lists every change, its channel and its two fixed                 of a server keep the pairing exact.
variants; Tab. S3 gives the onset rules. All onsets are com-               Updating the reference scene. CALVIN’s task checker
puted from the Base run using the simulator’s privileged                   reports every task that is satisfied between a reference state,
state. The pre-grasp radius (r=6 cm, measured from the tool                recorded at the start of the instruction, and the current state.
centre point to the axis-aligned bounding box of the object)               Moving an object can therefore satisfy a push task by itself
was calibrated on 944 development instructions so that the                 (a 6 cm move can register as a push), or break a lift. In Mid
median onset falls in the middle of the instruction (46%). An              the reference stays the state at the start of the instruction
onset whose condition first holds only at the final action of              except for what the change moved, which takes its state just
an instruction would land at the start of the next instruction,            after the change and a collision pass: the pose and contacts
so such a case counts as unreached (Sec. K.1).                             of a relocated or dropped block, or of a block riding in a
Magnitude of each change. Magnitudes are set by their                      moved drawer or slider, and the joint state of that drawer
effect, not raw units. The static camera is about 4 m from                 or slider. A block carried by the gripper during an arm
the table with a 10◦ field of view, so camera shifts are orbits            push keeps its reference contacts instead, and its reference
about the look-at point calibrated by image displacement                   position is shifted by the arm’s achieved displacement, so
(10–20 pixels for variant A). Block relocations are sampled                that lift progress made before the push still counts (first row
on the block’s own support surface, at least 6 cm from other               of Tab. S23). Every other object is still judged against the


                                                                      13
             CALVIN                                                 Five tracks of changes
                                                each case adds one change to one chain, chosen before any policy is run
                                                                                                                                                 CALVIN-MAX
  1,000 chains of 5 instructions
                                                                                                                                                7,828 cases on 999 chains
                                         Core                8 changes × 2 variants × 5 positions                          4,680

                                         Phase               4 changes at up to 6 onsets                           2,100                                              Intent & control 598
                                         Embodiment          arm pushed or object dropped                   450                                                       Embodiment 1,050

                                         Intent              instruction revised during the motion          298                                                       Physical 2,580

                                         Null                replayed, nothing changes                      300                                                       Perceptual 3,600

      trained on scenes A, B, C                       perceptual      physical      embodiment         intent & control            each case is run as Base, Pre and Mid (phase: Base and Mid)
    tested on the unseen scene D


Figure S1. From CALVIN’s chains to the five tracks of CALVIN-MAX. CALVIN’s 1,000 test chains each run five instructions in a scene
the policies never saw during training. Every case adds one change to one chain at one moment, and the cases fall into five tracks, drawn
as bars sized by their number of cases and coloured by family of change. The right panel counts cases by family across all tracks, so its
embodiment count includes the 600 arm pushes of the phase track. Each case is run three ways as in Fig. 1, except that phase cases run only
Base and Mid, and the cases are specified identically for every policy.
Table S2. Every change and how it is realized in CALVIN. The core changes share names and purpose with LIBERO-MAX, and each
has two fixed variants, A and B. The channel is how we expect timing to matter. The track column says where a change is reported: the
core changes enter the headline numbers, and the embodiment and intent changes and the null control are reported separately, with the
embodiment changes also counted as physical in the comparison between channels. Each transient relocation is paired with a Lite relocation
case and lies outside the five tracks.

Change                     Channel       CALVIN realization (variant A / B)                                                                            Onset                    Track
Target relocation          Physical      Block moved 6 / 12 cm on the table (B also rotated 45◦ ); drawer or slider jumped to                          pre-grasp                core
                                         30 / 60% of its travel
Receptacle relocation Physical           Stack-base block moved 6 / 12 cm; drawer or slider shifted 20 / 40% while still                               pre-grasp                core
                                         receiving the block
Obstacle insertion         Physical      4 cm cube / 3×3×10 cm post placed in the approach corridor                                                    approach                 core
Camera shift               Perceptual    Static camera rotated by 0.7◦ yaw and 0.35◦ pitch / by 1.4◦ and 0.7◦ with a 1.4 cm                            pre-grasp                core
                                         lift and a 1◦ wider field of view
Sensor-noise onset         Perceptual    Gaussian noise (σ=0.05) and 10% occlusion on the static camera / on both cameras                              pre-grasp                core
Illumination switch        Perceptual    Light direction, colour, ambient and diffuse terms changed (neutral / warm)                                   pre-grasp                core
Visual-theme switch        Perceptual    Table and furniture recoloured (beige / slate)                                                                pre-grasp                core
Distractor burst           Perceptual    Five neutral-coloured objects (3 / 5 cm) dropped on free table space                                          pre-grasp                core
Transient relocation       Transient  Target or receptacle moved as above, returned after 2–20 steps                                                   pre-grasp         exploratory
Arm push                   Embodiment End effector displaced 5 / 10 cm in a seeded horizontal direction, held block carried                            pre-grasp, phases embodiment
                                      along
Grasp loss                 Embodiment Held block released onto the table below the gripper                                                             transport                embodiment
Instruction revision       Intent     Goal of the instruction swapped to a different feasible task in the same scene;                                  pre-grasp                intent
                                      success judged on the new goal
Null control               Control    Replay to the onset, change nothing                                                                              pre-grasp                null



start of the instruction. In Pre the reference is the whole                                          (at least 6 pixels in the static camera), the change must create
scene just after the change. A transient relocation restores                                         no new contact with the robot, and every object not held
the block’s reference when the block returns, and a revised                                          must move less than 5 mm while the robot holds still for 20
instruction swaps the task that is checked at the onset. We                                          steps. The other changes are not replayed before evaluation.
verified the update once, on a 12 cm relocation, where the                                           Feasibility is not tested in simulation: it rests on how the
unchanged reference reports a false push and the updated                                             changes are sampled (Sec. B.3) and is audited by hand on a
one reports nothing while the robot holds still for 30 steps;                                        sample of accepted cases (Sec. B.5). A case that fails a check,
this hold is not repeated for every case.                                                            or for which no valid change can be found, is unrealizable;
                                                                                                     a case whose chain fails before instruction k, or whose onset
Checks before evaluation. Cases of the changes that place                                            rule never fires within it, is unreached. Both keep their Base
or move an object (target and receptacle relocation, obstacle                                        outcome and stay in every success rate, and coverage reports
insertion, distractor burst and the transient relocations) are                                       how often (Sec. E.1). Technical failures are rerun, never
replayed to their onset in a fresh process and the change                                            dropped. The distractors are light boxes (50 g) with collision
applied, followed by a collision pass. The change must alter                                         shapes: the checks exclude contact with the robot at the
at least one camera image, a target block must stay visible                                          onset, but a later contact with the robot or another object


                                                                                           14
Table S3. The six onset rules, each computed from the Base run.                       Table S4. Human feasibility audit of 400 realized held-out
The approach and pre-grasp rules fire no earlier than 10 steps into                   FLOWER cases. The feasible share is taken over the cases judged
the instruction, and a pre-grasp onset whose tool centre starts inside                feasible or infeasible, so the two unclear cases are left out of it,
r fires after exactly 10 steps.                                                       with a 95% Wilson interval. No case was judged infeasible.

Onset             Definition                                                          Change                       n Feasible Infeasible Unclear Feasible share (%)

Instruction start First step of instruction k, the time point of Pre; the             Target relocation           80       79         0        1    100 [95.4, 100]
                                                                                      Receptacle relocation       80       79         0        1    100 [95.4, 100]
                  policy is reset there as in Pre, so this Mid starts from the        Obstacle insertion          80       80         0        0    100 [95.4, 100]
                  same robot and policy state and step budget                         Arm push                    54       54         0        0    100 [93.4, 100]
Approach          Distance from the tool centre to the object’s bounding              Grasp loss                  26       26         0        0    100 [87.1, 100]
                  box down by 25% from its value at the start                         Perceptual (five changes)   80       80         0        0    100 [95.4, 100]
Pre-grasp         Tool centre first within r=6 cm of the object’s bounding            All                         400     398         0        2    100 [99.0, 100]
                  box (of the receptacle for place and stack tasks; the rule
                  of LIBERO-MAX)
Contact           First contact between the robot and the object
Transport         Held block more than 3 cm above its height at the start             at the onset, immediately before and after the change; Pre is
Place             After transport, held block within 6 cm of its receptacle           shown at the start of instruction k, where the same changed
                                                                                      world is present from the first observation.

is neither prevented nor analysed, so the distractor burst is                         C. CALVIN-MAX Lite
perceptual by design rather than isolated from the physics.
                                                                                      C.1. Outcome-independent subset
B.5. Human feasibility audit
                                                                                      Lite is a fixed set of 672 Max cases: six per combination,
We drew 400 realized held-out FLOWER cases from Max-A                                 selected from the list of cases with seed 20261029 using
with a fixed seed: 80 each for target relocation, receptacle                          only the change, variant, position and track (Tab. S1). The
relocation and obstacle insertion, 54 arm pushes, all 26 re-                          headline Lite analyses use the 486 core and embodiment
alized grasp losses, and 16 for each perceptual change. For                           cases; every policy runs the same cases, at about one tenth
each case we re-rendered the static and gripper cameras just                          of Max’s rollouts. Because Lite informed the hypotheses in
before and just after the change from the stored Base actions,                        Sec. K.2, Max-A excludes its cases.
with no policy in the loop. One author judged every case
on a labeling page that shows the instruction and the change                          C.2. Agreement with Max-A
but no outcome, answering whether a competent robot could                             Table S5 compares Lite with the held-out Max-A cases on
still complete the instruction from the state after the change                        every policy, as LIBERO-MAX does for its 800-pair Lite
(feasible, infeasible or unclear). Of the 400 cases, 398 were                         track. The two sets share no case. Base and Mid success
judged feasible, none infeasible and two unclear (Tab. S4);                           agree within about five points. The difference in ∆timing
counting the unclear ones as infeasible gives a feasible share                        between channels keeps its sign for every policy, but it is
of 99.5% [98.2, 99.9]. In the two unclear cases, a block was                          smaller on Max-A for nine of the ten (equal for GR-1): the
moved deep onto the slider inside the cabinet, and the drawer                         Lite estimates that shaped the hypotheses were inflated, as
was partly closed while a block was carried to it; FLOWER                             expected when hypotheses are chosen on the same cases.
completed both in Pre and Mid. One case, an illumination                              Averaged over the ten policies, this difference is 9.3 points
switch, was judged without its instruction text because of a                          on Lite (8.9 over the nine whose Lite runs had finished by
page error, and its answer was kept. The audit has one rater                          the freeze, all but OpenVLA-OFT) and 6.0 on Max-A, and
and one policy, covers only cases that the automated checks                           on both sets it is smallest for π0.5 and largest for 3D Diffuser
accepted, and judges physical feasibility from the state just                         Actor (Fig. S8). The two sets do share chains: 204 of the 385
after the change in both cameras, not what a policy that sees                         Max-A chains also carry a Lite case. On the Max-A cases
one camera can observe. The case selection, the rendered                              of the other 181 chains (exploratory), the pooled difference
frames, the answers and the labeling page will be released                            between channels is +4.8 [+2.0, +7.6] points, against +6.0
with the benchmark for reproducibility.                                               [+4.1, +7.9] on all Max-A cases, and the physical ∆timing is
                                                                                      +0.4 [−2.1, +2.7].
B.6. Qualitative intervention examples
Figures S2 and S3 show both variants of every core change                             D. Evaluation Protocol and Policy Details
and the two changes to the robot in the static and gripper
cameras, just before and just after the change. Figures S4                            D.1. Metrics and statistical comparisons
and S5 show the three arms of one case per change from                                The primary outcome is success on the affected instruction.
CALVIN’s static and gripper cameras, and Figs. S6 and S7                              We report Base, Pre and Mid success over all assigned
follow two of them after the onset. Base and Mid are shown                            cases and the three differences of Eq. (1); LIBERO-MAX’s


                                                                                 15
           Camera shift A             Sensor noise A              Illumination A              Visual theme A               Distractors A
          rotate blue block left        unstack block            push pink block left        lift red block (table)        move slider left
static
gripper




            Camera shift B            Sensor noise B              Illumination B              Visual theme B               Distractors B
            place in drawer             turn off LED           lift pink block (drawer)       turn on lightbulb          push red block left
static
gripper




Figure S2. Every perceptual change, in both variants. Each panel shows the static camera (top) and the gripper camera (bottom) just before
(left) and just after (right) the change, with the instruction under its title. Frames are re-rendered from the stored Base actions of held-out
FLOWER cases from the human audit (Sec. B.5), with no policy in the loop, and were chosen to show each change clearly, without reference
to any outcome. The camera shift moves only the static camera, and sensor-noise variant A corrupts only the static camera, B both. The
gripper camera has 84×84 pixels and is shown enlarged.



           Target, block A            Target, block B            Target, drawer A         Receptacle, stack base B     Receptacle, drawer A
          push pink block right     rotate pink block right         open drawer                  stack block              place in drawer
static
gripper




          Obstacle A (cube)          Obstacle B (post)             Arm push A                   Arm push B                  Grasp loss
          lift blue block (table)    lift red block (table)         turn on LED             lift pink block (slider)    lift pink block (table)
static
gripper




Figure S3. Every physical and embodiment change, with layout and selection as in Fig. S2. Target relocation moves a block by 6 cm (A) or
by 12 cm with a rotation (B), or moves a drawer along its travel; receptacle relocation moves the stack base from under a held block (B) or
shifts the drawer while a block is carried to it (A); obstacle insertion places a cube (A) or a post (B) in the approach corridor; an arm push
displaces the end effector by 5 (A) or 10 cm (B); a grasp loss releases the held block.



                                                                       16
         static
      Base         Camera shift       Sensor-noise onset       Illumination switch       Visual-theme switch       Distractor burst




                                  ✓                        ✓                         ✓                         ✓                      ✓
         gripper
         static




                                  ✓                        ✗                         ✗                         ✓                      ✗
      Pre
         gripper
         static




                                  ✓                        ✓                         ✓                         ✓                      ✓
      Mid
         gripper




Figure S4. The three arms of one case for each perceptual change. Each arm shows the static camera above the gripper camera; Base and
Mid are shown at the onset, and Pre at the start of instruction k in the same changed world. The task and scene geometry are unchanged.
Frames are re-rendered from the stored actions of held-out FLOWER cases with variant A in which Base completed the affected instruction.
Where one exists, the case shown has Mid completing and Pre failing the affected instruction, so the panels illustrate the timing benefit
rather than typical outcomes. The mark in each frame gives that arm’s outcome on the affected instruction.




                                                                    17
                   Target relocation       Receptacle relocation       Obstacle insertion       Arm push            Grasp loss
         static
      Base




                                       ✓                       ✓                            ✓              ✓                       ✓
         gripper
         static




                                       ✗                       ✓                            ✓              ✓                       ✓
      Pre
         gripper
         static




                                       ✗                           ✗                        ✓              ✗                       ✓
      Mid
         gripper




Figure S5. The three arms of one case for each physical and embodiment change, with the layout of Fig. S4. The instruction is fixed while
the object, the path or the state of the robot changes. Cases are chosen and rendered as in Fig. S4, except that, where one exists, the case
shown has Mid failing the affected instruction.




                                                                           18
                                                        Sensor-noise onset, turn off the LED
                      t0                      +15                      +30                       +60                     +100
         static
      Base
         gripper
         static
      Pre
         gripper
         static
      Mid
         gripper




Figure S6. What each arm does after a perceptual change, in one held-out FLOWER case. Each arm shows the static camera above the
gripper camera, t steps after t0 , which is the Mid onset for Base and Mid and the start of the instruction for Pre. Mid, already at the switch
when the view is corrupted, turns the LED off within 15 steps; Pre, starting the instruction in the corrupted view, has not turned it off after
100 steps and fails the instruction.




                                                                      19
                                                       Receptacle relocation, stack the block
                      t0                      +15                      +30                      +60                      +100
         static
      Base
         gripper
         static
      Pre
         gripper
         static
      Mid
         gripper




Figure S7. What each arm does after a physical change, in one held-out FLOWER case, with the layout of Fig. S6. Mid sets the held block
down beside the moved receptacle; Pre, which sees the receptacle’s new position from the start, carries the block to it and stacks it. The case
was chosen, as in Fig. S5, for a Mid failure and is not typical: FLOWER completes 86% of its 50 block-receptacle Mid arms and reaches the
old pose in 2 of them (Tab. S19).




                                                                      20
                                         Base         Mid      Max-A (upper row)         Lite (lower row)                        Δtotal           Channel difference
                                                                                                                          Max-A           Lite     Max-A      Lite
                       FLOWER                                                                                             −4.6            −4.7     +2.7       +8.9
                         X-VLA                                                                                            −8.6            −11.1    +5.8      +11.0
         VLA                 π0.5                                                                                         −5.0            −3.8     +1.3       +2.8
                        UniVLA                                                                                            −9.8            −8.5     +7.9       +9.7
                 OpenVLA-OFT                                                                                              −9.7            −6.8     +4.6      +12.9
                          MoDE                                                                                            −5.7            −3.0     +6.1       +8.6
   Diffusion
                3D Diffuser Actor                                                                                         −6.1            −6.4     +12.8     +14.6
                           GR-1                                                                                           −9.9            −7.9     +5.6       +5.6
   Predictive
                       Seer-Large                                                                                         −5.5            −3.2     +6.4       +7.5
VLM+LSTM            RoboFlamingo                                                                                          −4.4            −7.5     +6.6      +11.6
                                    30           40           50            60             70               80       90
                                                Success on the affected instruction (%), eight core changes pooled                 Paired differences (pp)

Figure S8. Success on Lite and on the held-out cases for each policy. Each policy has an upper row for the held-out Max-A cases and a
lower row for Lite; open circles are Base and squares Mid, and the two sets share no case. The columns on the right give ∆total and the
difference in ∆timing between channels on each set, in pp. Lite reproduces the losses on the held-out cases but overstates the difference
between channels.


Table S5. Lite and the held-out cases, policy by policy. For the                          policies within each hypothesis, with no correction across
held-out Max-A cases and for Lite, the table gives success (%)                            hypotheses. Two tables use exact two-sided McNemar tests
on the affected instruction over the core changes, ∆total , and the                       instead, which treat cases as independent: the bold cells of
difference in ∆timing between channels (Diff., pp).
                                                                                          Tab. S11, Holm-corrected over the eight changes of a policy,
                                                                                          and the revised instructions of Tab. S22, uncorrected.
                              Max-A                            Lite
Policy              Base Mid ∆total         Diff. Base Mid ∆total           Diff.          D.2. Released checkpoints and reproduction
FLOWER               92.7 88.2      −4.6 +2.7         91.9 87.2 −4.7 +8.9
X-VLA                81.8 73.2      −8.6 +5.8         81.6 70.5 −11.1 +11.0               Each policy is served by an adapter that reproduces its refer-
π0.5                 75.0 70.0      −5.0 +1.3         72.2 68.4 −3.8 +2.8                 ence evaluation code: preprocessing, action space (relative
UniVLA               71.5 61.7      −9.8 +7.9         71.2 62.6 −8.5 +9.7                 or absolute end-effector actions), chunk length and sampling
OpenVLA-OFT          57.2 47.5      −9.7 +4.6         59.4 52.6 −6.8 +12.9                steps. A policy is admitted when its Base average chain
MoDE                 79.3 73.6      −5.7 +6.1         80.6 77.6 −3.0 +8.6
3D Diffuser Actor    38.2 32.1      −6.1 +12.8        40.2 33.8 −6.4 +14.6                length on the 1,000 chains is close to its published ABC→D
GR-1                 66.5 56.6      −9.9 +5.6         65.2 57.3 −7.9 +5.6                 value; we treat a gap under 0.1 as a match and report larger
Seer-Large           85.1 79.6      −5.5 +6.4         84.4 81.2 −3.2 +7.5                 gaps in Tab. S6. GR-1 exceeds its published value by 0.14
RoboFlamingo         51.4 47.0      −4.4 +6.6         54.1 46.6 −7.5 +11.6
                                                                                          under its reference protocol. All policies use CALVIN’s
                                                                                          limit of 360 steps per instruction. Three published values
                                                                                          use longer limits: X-VLA (720), π0.5 (480; its RLinf [40]
metrics (paired transitions, conditional regression, trigger                              checkpoint) and 3D Diffuser Actor (1,200). At its native
and response coverage) are computed for Mid against Base.                                 1,200 steps our 3D Diffuser Actor adapter reaches 3.62 on
Coverage is the share of assigned cases in which the change                               the first 100 chains (standard error about 0.15), against the
was realized. Comparisons of ∆timing between channels use                                 published 3.27, so most of its lower score here comes from
realized cases. Down the chain we report the position pro-                                the step limit; this check covers 100 chains and is not the
file, paired chain length and the cost to the next instruction:                           published evaluation, so it cannot attribute the whole gap.
success on instruction k+1 among cases in which the af-                                   MoDE’s published value is from its checkpoint’s own eval-
fected instruction was completed in both Base and Mid.                                    uation log. OpenVLA-OFT, RLinf’s CALVIN checkpoint
Intervals are 95% intervals from a bootstrap that resamples                               trained on ABC, has no published ABC→D value, so it is
whole chains (a chain-cluster bootstrap), because cases on                                admitted on its own Base. H is the number of actions re-
one chain share a Base rollout; pooled estimates weight poli-                             turned by one query and Q the number executed before the
cies equally and resample chains jointly, since policies share                            next observation; every policy keeps its released settings.
chains. Intervals are percentiles of this bootstrap with seed 0:
5,000 draws for pooled estimates and the confirmatory tests,                               D.3. Noise floor and training seeds
2,000 for each policy’s per-change summaries and 1,000 for
the hazard model. The confirmatory tests (Sec. K.2) use the                                Null control. Replaying to the onset and changing nothing
same draws: a one-sided p is the share of draws on the wrong                               must reproduce Base. Table S7 gives two checks. All ten
side of zero, so the smallest value it can show is below 1 in                              policies ran Lite’s 30 null-control cases. Base, Pre and
5,000, and per-policy tests are Holm-corrected over the ten                                Mid agree on every case for nine of them, and Mid agrees


                                                                                    21
Table S6. The evaluated checkpoints. In the input column, s is                    Table S7. The null control, which replays the run to the onset
the static camera and g the gripper camera. H is the number of                    and changes nothing. The left columns give Base, Pre and Mid
actions returned by one query and Q the number executed before                    success (%) on the 30 Lite null-control cases and ∆total (pp). The
the next observation. A ‡ marks a published value obtained with                   right columns give the check each policy passed before admission:
a longer step limit per instruction, given in parentheses, and – a                the null runs that are bit-identical to Base over the whole chain
policy with no published ABC→D value. Ours is the Base average                    (Identical) and those that keep the outcome of every instruction
chain length on the 1,000 chains at 360 steps.                                    (Outcomes), out of the runs in each policy’s check. Mid reproduces
                                                                                  Base on the Lite cases for all ten policies.
Policy              Input                     H Q       Published Ours
                                                                                                                Lite null track               Null check
FLOWER              RGB s+g                   10   10         4.53   4.531
X-VLA               RGB s+g                   30   20 4.22‡ (720)    4.099            Policy               n Base/ Pre/ Mid ∆total Identical Outcomes
π0.5                RGB s+g, state             5    5 3.84‡ (480)    3.734
                                                                                      FLOWER            30 96.7 / 96.7 / 96.7       +0.0       8/8        8/8
UniVLA              RGB s                     12   12         3.80   3.729            X-VLA             30 86.7 / 86.7 / 86.7       +0.0       8/8        8/8
OpenVLA-OFT         RGB s                      1    1            –   2.845            π0.5              30 83.3 / 83.3 / 83.3       +0.0     37/38      38/38
MoDE                RGB s+g                   10   10         4.05   4.048            UniVLA            30 83.3 / 86.7 / 83.3       +0.0     37/40      39/40
3D Diffuser Actor   RGB-D s+g                 19   19 3.27‡ (1200)   1.928            OpenVLA-OFT 30 66.7 / 66.7 / 66.7             +0.0     37/38      38/38
GR-1                RGB s+g, 10-frame hist.    1    1         3.06   3.204            MoDE              30 90.0 / 90.0 / 90.0       +0.0     12/12      12/12
Seer-Large          RGB s+g, 10-frame hist.    1    1         4.30   4.274            3D Diffuser Actor 30 46.7 / 46.7 / 46.7       +0.0     32/34      34/34
RoboFlamingo        RGB s+g, 12-step hist.     1    1         2.48   2.481            GR-1              30 70.0 / 70.0 / 70.0       +0.0     35/38      36/38
                                                                                      Seer-Large        30 96.7 / 96.7 / 96.7       +0.0     39/39      39/39
                                                                                      RoboFlamingo      30 50.0 / 50.0 / 50.0       +0.0     38/38      38/38


                                                                                  Table S8. The timing effect ∆timing by channel for each of MoDE’s
with Base for all ten (∆=0). For UniVLA one Pre run                               three released training seeds on Lite, in pp with 95% intervals. The
completes the affected instruction that Base and Mid fail,                        perceptual effect and the difference between channels are positive
so on its 30 cases Pre −Base is +3.3 points and Mid −Pre                          for every seed.
−3.3. Of the 478 null Pre and Mid runs that reached the
onset across the ten policies (the other cases count with                         Seed            Perceptual              Physical              Difference
their Base outcome), this is the only one whose affected-                         1            +9.4 [ +5.1, +13.9]   +0.9 [ −7.2,    +9.0] +8.6 [ −0.6, +18.0]
instruction outcome differs from Base. It describes replay                        2            +6.8 [ +3.0, +10.8]   −0.9 [ −7.7,    +6.2] +7.7 [ −0.0, +15.3]
                                                                                  3            +6.2 [ +2.5, +10.0]   −5.7 [−13.4,    +2.0] +11.8 [ +3.1, +20.5]
discrepancies on these cases, not a bound on the error of
runs in which something changes. Every policy also passed                         Pooled       +7.5 [ +4.7, +10.4]   −1.9 [ −5.8,    +2.0]   +9.4 [ +4.4, +14.5]

a null-control check before admission: null Mid runs that
resume in the middle of a chunk and null Pre runs that
resume at the start of an instruction, each compared with                         E. Paired Outcomes and Breakdowns
Base on the simulator state at every step and on the outcome
                                                                                  E.1. Paired outcomes and coverage
of every instruction. These checks were run at onboarding
and differ in size, from 8 to 40 runs per policy. Of 293                          Figure S9 partitions the core cases of each policy into the
such runs, 283 are bit-identical and 290 keep the outcome of                      four paired outcomes of Mid against Base, and Tab. S9 gives
every instruction. The other ten diverge after the collision-                     the counts. Figure S10 adds three per-policy diagnostics: the
detection pass that follows every change in Pre and Mid;                          retained ratio (Mid success divided by Base success, includ-
repeated without the pass, all ten are bit-identical. The pass                    ing change-associated successes), conditional regression (the
belongs to the single code path that applies every change,                        share of Base successes that fail in Mid), and coverage (the
the null control included, because contacts are recomputed                        share of assigned cases in which the change was realized).
only by such a pass. It runs in both arms that receive the                        Unreached and unrealizable cases count toward every suc-
change, though at different moments, so it need not cancel                        cess rate. 3D Diffuser Actor’s low coverage reflects its low
exactly in Mid −Pre, and it adds a small perturbation to Pre                      Base success at 360 steps: chains that fail before instruction
−Base and Mid −Base.                                                              k never reach the onset. Pooled over the ten policies’ held-
                                                                                  out core cases, 73.6% of the 8,870 assigned perceptual cases
Training seeds. MoDE’s three released training seeds run                          and 52.1% of the 4,900 physical ones are realized. In both
the same 486 Lite cases (Tab. S8). The perceptual tim-                            channels the chain fails before instruction k in about a fifth
ing effect and the difference between channels are positive                       of the cases (19.8 and 20.1%; 4 to 47% by policy), and the
for every seed and vary by 3 to 4 points between seeds,                           onset rule never fires in 6.0 and 7.6%. The channels differ in
about half the effect; the physical timing effect ranges from                     unrealizable cases: 0.5% of perceptual cases against 20.3%
+0.9 to −5.7 points, and every seed’s interval includes zero.                     of physical ones, where 15.8% of all physical cases have no
LIBERO-MAX reports one seed per policy.                                           valid change, mostly target relocations and obstacle inser-


                                                                             22
                    Preserved                         Change-associated                         E.2. Results for each change
                    success (1,1)                     success (0,1)
       FLOWER                                                                                   Table S11 reports every change for every policy on the held-
         X-VLA
             π0.5
                                                                                                out core cases (142 to 180 per change and policy, all assigned
        UniVLA                                                                                  cases). Bold ∆total cells have an exact McNemar test of Mid
 OpenVLA-OFT                                                                                    against Base below 0.05 after Holm correction over the eight
          MoDE
3D Diffuser Actor                                                                               changes of the policy. Conditional regression is the share
            GR-1                                                                                of Base successes lost in Mid. Profiles differ by policy.
      Seer-Large
  RoboFlamingo                                                                                  X-VLA loses most under camera shift (Base 82.8, Pre
                    0      25       50     75         0        1         2        3             49.4, Mid 63.8), as it did in LIBERO-MAX; OpenVLA-
                    Change-associated                 Persistent                                OFT, which sees only the static camera, loses most under
                    regression (1,0)                  failure (0,0)
                                                                                                an illumination switch (59.0 → 36.5 under Pre), as does
       FLOWER
         X-VLA
                                                                                                UniVLA; GR-1 under a visual-theme switch (72.8 → 35.0);
             π0.5                                                                               FLOWER and Seer-Large are nearly unaffected by camera
        UniVLA
 OpenVLA-OFT
                                                                                                and lighting but lose under sensor noise and theme changes,
          MoDE                                                                                  and sensor noise is the largest configuration cost for MoDE,
3D Diffuser Actor
            GR-1
                                                                                                3D Diffuser Actor and RoboFlamingo. Table S10 splits
      Seer-Large                                                                                ∆total by parameter variant. The two variants of a change
  RoboFlamingo
                                                                                                have nearly the same number of assigned cases (grasp loss
                    0           5         10          0            20        40       60        has one variant) and are realized about equally often, except
                             Share of the same core cases per policy (%)                        target relocation (66% of variant-A cases against 36% of
                                                                                                variant B, pooled over the policies) and arm push (78 against
Figure S9. How the core cases of each policy split into the four                                70%); since ∆total counts unrealized cases at their Base
paired outcomes of Mid against Base, on the held-out cases (1,377                               outcome, a variant realized less often has more of its cases
per policy). The split separates change-associated regression (event-
                                                                                                fixed at zero difference. The variants shift the loss by up
associated regression in LIBERO-MAX) from low Base suc-
                                                                                                to tens of points for one policy, most for the visual-theme
cess. The panels use separate horizontal scales so that rare change-
associated successes (0, 1) remain visible.                                                     switch, sensor noise and camera shift, where variant B is
                                                                                                stronger on average; as in LIBERO-MAX, a benchmark’s
                                                                                                choice of parameters matters, and every estimate keeps both
                                                                                                variants.
tions, and 4.5% fail a check. Comparisons between channels
therefore rest on a physical subset selected by these rules                                     Table S10. The total effect ∆total for each parameter variant on the
                                                                                                held-out core and embodiment cases, in pp and averaged over the
as well as by each policy’s Base run. Trigger and response
                                                                                                ten policies, with the range of the per-policy difference between
coverage are shown separately in Fig. S10c; they differ by at
                                                                                                A and B. The variants shift the loss most for the visual-theme
most 4 points (X-VLA, whose 20-action chunks can finish                                         switch, sensor noise and camera shift, where variant B is stronger
the instruction before the next query).                                                         on average.

                                                                                                     Change                    A       B A−B across policies
Table S9. Paired outcomes of Base and Mid on the eight core
changes, on the held-out cases. Cov. is the share of cases in which                                  Target relocation     −13.4 −10.6        −7.6 to +6.5
the change was realized, the next four columns count the cases with                                  Receptacle relocation −3.9 −0.7         −12.5 to +2.9
                                                                                                     Obstacle insertion     −6.8 −13.0        −4.0 to +15.1
each pair of outcomes (Base, Mid), and Cond. regr. is the share of
                                                                                                     Camera shift           −1.7 −8.5         −3.4 to +28.4
Base successes that fail in Mid.                                                                     Sensor-noise onset     −4.9 −15.2        −2.0 to +28.1
                                                                                                     Illumination switch    −4.3 −5.5         −5.6 to +6.7
Policy                    n Cov. % (1,1) (1,0) (0,1) (0,0) Cond. regr. %                             Visual-theme switch    −1.3 −14.9        +1.0 to +60.5
                                                                                                     Distractor burst       −1.6 −2.0         −3.4 to +8.0
FLOWER            1377              80.5 1208    69        6        94         5.4
                                                                                                     Arm push               −3.2 −5.2         −6.0 to +10.0
X-VLA             1377              74.7 997    129       11       240        11.5
π0.5              1377              69.8 944     89       20       324         8.6
UniVLA            1377              67.9 825    160       25       367        16.2
OpenVLA-OFT 1377                    55.7 624    163       30       560        20.7              E.3. Effects by chain position
MoDE              1377              73.3 980    112       34       251        10.3
3D Diffuser Actor 1377              44.6 391    135       51       800        25.7              Figure S11 and Tab. S12 break the Max-A effects down by
GR-1              1377              59.8 767    149       13       448        16.3
Seer-Large        1377              77.9 1082    90       14       191         7.7
                                                                                                the position of the change (exploratory). A change at the
RoboFlamingo      1377              55.3 596    112       51       618        15.8              first instruction has the largest configuration effect and costs
                                                                                                the most chain length, and the perceptual timing benefit is
                                                                                                largest there; the physical timing effect is slightly negative


                                                                                           23
Table S11. Every core change for every policy on the held-out cases. Success and conditional regression are in % and differences in pp, over
all assigned cases, each with ± one standard error from the bootstrap over chains (a 95% interval is about ±2 standard errors). A bold total
effect has an exact McNemar test of Mid against Base below 0.05 after Holm correction over the eight changes; this test treats cases as
independent. Differences are computed before rounding, so a total can differ from the sum of its parts by 0.1. The sensitivity to each change
varies across policies.

                                                                        OpenVLA-                  3D Diffuser                Seer-       Robo-
Change                  FLOWER      X-VLA         π0.5      UniVLA        OFT         MoDE          Actor        GR-1        Large      Flamingo
Base success on the affected instruction (%)
Target relocation       94.3 ±2.0   79.9 ±3.3   77.6 ±3.9   70.1 ±3.9    63.8 ±4.1    86.8 ±2.8    40.2 ±4.2    70.1 ±3.9   83.3 ±3.2   46.6 ±4.4
Receptacle relocation   93.7 ±2.4   82.4 ±4.1   76.1 ±4.4   47.9 ±5.1    42.3 ±5.0    64.1 ±5.1    31.7 ±4.8    62.0 ±5.1   83.1 ±3.9   38.7 ±4.9
Obstacle insertion      94.8 ±1.6   86.2 ±2.8   75.3 ±3.5   71.8 ±4.0    55.7 ±4.2    82.2 ±3.1    40.8 ±4.2    67.2 ±3.9   83.9 ±3.0   64.9 ±4.2
Camera shift            94.8 ±1.8   82.8 ±3.1   73.6 ±3.6   79.9 ±3.3    62.1 ±3.7    84.5 ±2.8    36.2 ±3.8    67.8 ±3.9   89.7 ±2.4   56.9 ±3.9
Sensor-noise onset      90.5 ±2.2   76.5 ±3.6   76.0 ±3.6   78.8 ±3.2    55.3 ±4.2    79.9 ±3.4    39.7 ±4.1    68.7 ±3.9   91.1 ±2.3   53.6 ±4.1
Illumination switch     91.0 ±2.3   83.7 ±3.1   74.2 ±3.4   74.7 ±3.6    59.0 ±4.1    79.2 ±3.3    39.3 ±4.1    61.8 ±4.1   85.4 ±3.0   52.2 ±4.1
Visual-theme switch     91.7 ±2.0   81.7 ±2.9   72.2 ±3.9   68.3 ±3.8    61.1 ±3.9    77.8 ±3.2    38.3 ±3.6    72.8 ±3.6   85.0 ±2.9   51.7 ±4.0
Distractor burst        91.5 ±2.2   81.2 ±3.3   75.6 ±3.7   76.1 ±3.6    55.1 ±4.1    77.3 ±3.6    38.1 ±3.9    60.8 ±4.4   79.0 ±3.6   44.3 ±4.3
Configuration effect, Pre − Base (pp)
Target relocation     −10.9 ±2.6 −16.1 ±3.0 −14.4 ±3.2 −12.6 ±2.8       −11.5 ±3.3 −15.5 ±3.1 −8.0 ±2.6 −12.1 ±3.1 −12.6 ±2.6 −7.5 ±2.8
Receptacle relocation −4.2 ±1.9 −6.3 ±3.5 −0.7 ±1.2 +4.9 ±3.8            −4.9 ±2.8  +6.3 ±3.3 −2.8 ±1.9 −0.7 ±1.8 −1.4 ±3.0 −4.2 ±3.3
Obstacle insertion     −8.0 ±2.1 −19.5 ±3.4 −5.2 ±2.4 −9.8 ±3.1          −5.7 ±2.6 −8.0 ±2.6 −8.0 ±2.6 −10.9 ±2.8 −9.8 ±2.5 −16.1 ±2.9
Camera shift           −1.1 ±0.8 −33.3 ±3.7 +2.3 ±1.6 −12.6 ±2.6        −22.4 ±3.2 −1.1 ±1.1 −5.2 ±3.2 −5.7 ±2.0 −2.3 ±1.1 +2.9 ±2.5
Sensor-noise onset    −12.8 ±2.7 −9.5 ±2.6 −14.0 ±3.1 −19.6 ±3.4        −21.2 ±3.5 −17.9 ±3.0 −23.5 ±3.4 −17.3 ±3.0 −10.6 ±2.4 −18.4 ±3.8
Illumination switch    −2.2 ±1.1 −1.1 ±1.1 −2.8 ±2.0 −21.9 ±3.3         −22.5 ±3.5 −4.5 ±2.1 −3.4 ±2.3 −9.6 ±2.4 −4.5 ±1.7 −5.6 ±2.9
Visual-theme switch −13.3 ±2.7 −2.8 ±1.2 −6.7 ±2.2 −7.8 ±2.4             −5.0 ±2.3 −14.4 ±3.1 −1.7 ±2.8 −37.8 ±3.8 −12.2 ±2.9 −2.8 ±3.3
Distractor burst      −11.4 ±2.5 −8.5 ±2.1 −5.7 ±2.0 −10.8 ±2.7          −1.1 ±2.5 −6.8 ±2.6 −6.8 ±3.0 −7.4 ±2.3 −8.0 ±2.3 −1.1 ±2.8
Timing effect, Mid − Pre (pp)
Target relocation      +1.7 ±1.3 −0.6 ±2.6      +0.6 ±1.9   −1.1 ±2.3    +1.7 ±1.9   −0.6 ±2.2     −2.3 ±2.6    +1.1 ±2.0   +0.0 ±1.4   +0.0 ±1.4
Receptacle relocation +0.0 ±2.7 +2.1 ±2.3       −2.1 ±1.8   −1.4 ±2.7    +2.1 ±2.3   −1.4 ±2.9     −6.3 ±2.6    −0.7 ±2.1   −0.7 ±2.1   −0.7 ±2.2
Obstacle insertion     +3.4 ±1.8 −1.1 ±2.5      +2.9 ±2.4   −2.3 ±2.9    −2.9 ±2.5    +0.0 ±2.8    −1.7 ±2.3    +2.3 ±2.4   −0.6 ±2.0   +1.1 ±2.7
Camera shift           +0.6 ±1.0 +14.4 ±3.4     −2.9 ±1.5   +5.2 ±2.6    +5.7 ±3.2    +1.7 ±1.7    +2.9 ±3.0    +0.0 ±1.8   +0.6 ±1.0   −1.1 ±2.1
Sensor-noise onset     +8.9 ±2.4 +5.0 ±2.4      +5.0 ±2.7   +2.8 ±3.2    +5.6 ±2.4   +10.6 ±2.9    +9.5 ±3.0    +6.7 ±2.4   +3.9 ±2.1   +6.7 ±2.8
Illumination switch    +1.1 ±0.8 +0.6 ±1.0      +0.0 ±2.0   +4.5 ±3.5    +9.0 ±3.3    +1.7 ±1.8    +3.4 ±2.7    +2.8 ±2.5   +2.8 ±1.2   +3.4 ±2.2
Visual-theme switch    +1.7 ±1.9 +2.8 ±1.2      +1.7 ±1.5   +0.6 ±2.1    −3.3 ±1.9    +1.7 ±2.3    −2.8 ±2.8    +8.3 ±2.2   +4.4 ±2.2   +7.2 ±2.5
Distractor burst      +10.2 ±2.5 +5.7 ±2.2      +2.3 ±2.1   +6.2 ±2.7    +0.6 ±2.0    +5.1 ±2.2    +7.4 ±2.8    +4.0 ±2.0   +7.4 ±2.0   +0.6 ±2.6
Total effect, Mid − Base (pp)
Target relocation     −9.2 ±2.3 −16.7 ±3.2 −13.8 ±3.0 −13.8 ±2.7 −9.8 ±3.0 −16.1 ±3.1 −10.3 ±2.7 −10.9 ±2.9 −12.6 ±2.7 −7.5 ±2.6
Receptacle relocation −4.2 ±2.4 −4.2 ±2.9 −2.8 ±1.4 +3.5 ±2.9 −2.8 ±2.9     +4.9 ±3.7 −9.2 ±3.0 −1.4 ±2.2 −2.1 ±2.9 −4.9 ±3.5
Obstacle insertion    −4.6 ±1.6 −20.7 ±3.4 −2.3 ±2.1 −12.1 ±3.3 −8.6 ±2.4 −8.0 ±2.9 −9.8 ±2.8 −8.6 ±2.6 −10.3 ±2.4 −14.9 ±2.9
Camera shift          −0.6 ±0.6 −19.0 ±2.9 −0.6 ±1.5 −7.5 ±2.1 −16.7 ±3.4   +0.6 ±1.3 −2.3 ±3.2 −5.7 ±1.9 −1.7 ±1.0 +1.7 ±2.2
Sensor-noise onset    −3.9 ±1.8 −4.5 ±1.9 −8.9 ±2.4 −16.8 ±3.1 −15.6 ±3.1 −7.3 ±2.6 −14.0 ±3.2 −10.6 ±2.5 −6.7 ±1.9 −11.7 ±3.1
Illumination switch   −1.1 ±0.8 −0.6 ±1.0 −2.8 ±1.8 −17.4 ±3.0 −13.5 ±2.9 −2.8 ±1.5    +0.0 ±2.6 −6.7 ±2.0 −1.7 ±1.2 −2.2 ±2.5
Visual-theme switch −11.7 ±2.5 +0.0 ±1.1 −5.0 ±1.9 −7.2 ±2.1 −8.3 ±2.4 −12.8 ±2.9 −4.4 ±2.5 −29.4 ±3.6 −7.8 ±2.2 +4.4 ±2.2
Distractor burst      −1.1 ±1.1 −2.8 ±1.2 −3.4 ±1.6 −4.5 ±1.9 −0.6 ±2.0 −1.7 ±1.3      +0.6 ±2.1 −3.4 ±1.6 −0.6 ±1.5 −0.6 ±1.9
Conditional regression (%)
Target relocation       10.4 ±2.3   21.6 ±3.7   20.0 ±3.4   20.5 ±3.6    19.8 ±3.8    19.9 ±3.3    28.6 ±5.8    17.2 ±3.5   16.6 ±3.0   21.0 ±4.4
Receptacle relocation    6.0 ±2.0    8.5 ±2.7    3.7 ±1.8    7.4 ±3.2    13.3 ±4.7     9.9 ±3.5    33.3 ±6.9     5.7 ±2.9    6.8 ±2.5   25.5 ±6.0
Obstacle insertion       4.8 ±1.7   24.7 ±3.7    6.9 ±2.1   20.0 ±4.0    17.5 ±3.7    13.3 ±2.8    29.6 ±5.7    16.2 ±3.3   13.0 ±2.7   23.9 ±4.2
Camera shift             0.6 ±0.6   22.9 ±3.4    3.1 ±1.5   10.1 ±2.4    31.5 ±4.6     1.4 ±1.0    27.0 ±5.8     9.3 ±2.6    1.9 ±1.1    7.1 ±2.5
Sensor-noise onset       5.6 ±1.7    7.3 ±2.2   14.0 ±2.9   24.1 ±3.5    30.3 ±4.8    11.9 ±2.7    42.3 ±5.7    16.3 ±3.4    7.4 ±2.1   27.1 ±4.7
Illumination switch      1.2 ±0.9    1.3 ±1.0    6.1 ±2.0   24.8 ±3.5    25.7 ±4.1     4.3 ±1.7    14.3 ±4.2    10.9 ±3.1    2.6 ±1.3   11.8 ±3.5
Visual-theme switch     12.7 ±2.7    1.4 ±1.0    8.5 ±2.4   11.4 ±2.9    16.4 ±3.2    17.9 ±3.3    23.2 ±5.2    41.2 ±4.5   10.5 ±2.4    4.3 ±2.1
Distractor burst         1.9 ±1.1    3.5 ±1.5    5.3 ±1.9    7.5 ±2.3     7.2 ±2.6     2.9 ±1.5     9.0 ±3.6     6.5 ±2.4    2.9 ±1.4    7.7 ±3.0




                                                                        24
                                        (a) Retained ratio, Mid / Base (%)               (b) Conditional regression (%)          (c) Coverage, trigger / response (%)

                           FLOWER                                            95.1                                         5.4                                           80.5 / 79.4
                              X-VLA                                          89.5                                         11.5                                          74.7 / 70.9
          VLA                    π0.5                                        93.3                                         8.6                                           69.8 / 69.4
                              UniVLA                                         86.3                                         16.2                                          67.9 / 66.7
                     OpenVLA-OFT                                             83.1                                         20.7                                          55.7 / 55.7
                               MoDE                                          92.9                                         10.3                                          73.3 / 73.1
   Diffusion
                    3D Diffuser Actor                                        84.0                                         25.7                                          44.6 / 44.4
                                GR-1                                         85.2                                         16.3                                          59.8 / 59.8
   Predictive
                          Seer-Large                                         93.5                                         7.7                                           77.9 / 77.9
VLM+LSTM              RoboFlamingo                                           91.4                                         15.8                                          55.3 / 55.2

                                               85              90       95                        10            20                      50      60       70      80


Figure S10. Three diagnostics for each policy on the held-out core cases. Panel (a) gives the retained ratio, Mid success over Base success,
and panel (b) the conditional regression, the share of Base successes that fail in Mid. Panel (c) gives the trigger coverage, the share of
assigned cases in which the change was realized (filled), and the response coverage, the share in which the policy was also queried at least
once after the onset within the affected instruction (hollow). The panels use separate horizontal scales. Most of each policy’s Base successes
survive the change, but the share lost varies almost fivefold.


      (a) Configuration, Pre − Base (pp)                   (b) Timing, perceptual (pp)             F. Timing Mechanism
  0                                                  10
 −5                                                                                                F.1. Diagnostic arms
                                                      5
−10
                                                                                                   Mid-flush is Mid with the policy’s action queue emptied at
−15                                                   0                                            the onset, so the first action after the change comes from a
−20                                                                                                fresh query on the changed observation. Mid-rewind applies
                                                                                                   the change at the onset and then restores the robot to its joint
      1         2         3       4        5               1        2    3     4         5
                                                                                                   configuration at the start of instruction k (zero velocity) and
      (c) Timing, physical (pp)                            (d) Chain length, Mid − Base            resets the policy, so the policy restarts the instruction in the
                                                     0.0                                           changed world, as in Pre, but after the world has evolved for
  0                                                                                                the steps before the onset. The residual rewind−Pre should
                                                    −0.5                                           therefore be near zero; a large residual indicates that some-
                                                                                                   thing other than the motion already under way differs, such
 −5
                                                                                                   as a held block that cannot be rewound. One such difference
                                                    −1.0
                                                                                                   is by design: rewind is a Mid variant and keeps Mid’s re-
−10                                                                                                maining step budget, 360 − (onset − instruction start), while
      1         2         3       4        5               1        2    3     4         5         Pre has the full 360, a median of 28 (OpenVLA-OFT) to 66
                          Position k of the affected instruction                                   (3D Diffuser Actor) steps more. Flush and rewind differ only
                                                                                                   in the robot (joint configuration, velocity and gripper) and
Figure S11. Effects by the position k of the affected instruction, on                              in the policy’s internal state other than its queue, such as a
the held-out core and embodiment cases. Thin lines show one policy                                 proprioceptive input or a history of frames, which rewind re-
each and the thick line the mean over the ten policies. Panel (a)                                  turns to the start of the instruction; both keep the world as it
gives the cost of the changed world, ∆config ; panels (b) and (c) the                              evolved before the onset and Mid’s step budget. State is thus
timing effect ∆timing for perceptual and physical changes; and panel                               an operational contrast between two arms, not a measure
(d) the difference in chain length, Mid −Base, in instructions.                                    of physical progress alone. The budget-matched residual of
                                                                                                   Tab. S13 counts a Pre success as a failure when it took more
                                                                                                   steps than rewind had (exploratory). Rewind is not applied if
at the first instruction and near zero later. Part of the chain-                                   the robot touches a movable object at the onset, so cases with
length profile is mechanical, since a change at instruction k                                      a held block drop out. GR-1, Seer-Large, OpenVLA-OFT
can cost at most 6−k instructions. All effects here are over                                       and RoboFlamingo execute one action per query (Q=1):
all assigned cases, with unrealized cases at zero difference,                                      they hold no queue at the onset, so flush equals Mid and Mo-
so the timing effects are smaller than the realized-case com-                                      tion is not split. Table S14 repeats the split on Lite for both
parisons between channels and also reflect each position’s                                         channels and three policies. For physical changes no Queue
coverage. Positions differ in task mix and Base success, so                                        or State interval excludes zero; MoDE’s residual interval
the profile is descriptive.                                                                        does.


                                                                                             25
Table S12. Effects by the position k of the affected instruction, on the held-out cases, as the mean over the ten policies with its 95% interval,
resampling chains jointly across policies. Effects are in pp and chain length in instructions. A change at the first instruction has the largest
cost of the changed world and costs the most chain length.

 Measure                                k=1                      k=2                       k=3                      k=4                       k=5
 Pre − Base (pp)            −13.2 [−15.6, −10.9] −10.1 [−12.4, −8.0] −7.4 [ −9.1, −5.8] −7.5 [ −9.2, −6.0] −6.0 [ −7.5, −4.5]
 Mid − Pre, perceptual (pp)  +5.2 [ +3.5, +6.9]   +4.5 [ +2.4, +6.7]   +2.9 [ +1.2, +4.5]   +4.0 [ +2.5, +5.6]   +2.7 [ +1.2, +4.3]
 Mid − Pre, physical (pp)    −2.6 [ −5.0, −0.3] −0.4 [ −2.0, +1.2] −0.1 [ −2.1, +1.9]       +0.6 [ −1.1, +2.2]   +0.6 [ −0.6, +1.9]
 ∆ chain length             −0.80 [−0.92, −0.69] −0.42 [−0.50, −0.34] −0.23 [−0.28, −0.19] −0.13 [−0.16, −0.10] −0.04 [−0.05, −0.03]


Table S13. How the perceptual timing effect splits (H3), on the realized held-out perceptual core cases with Pre, Mid and rewind. Values are
in pp with 95% intervals except where noted. Of the 887 assigned perceptual core cases per policy, n counts those realized with Pre, Mid
and rewind; rewind is not applied when the robot touches a movable object at the onset, so ∆timing differs slightly from the realized-case
value of Tab. 2. Motion is Mid −rewind and is significant after Holm correction for every policy. For policies that execute a queue it splits
into Queue, Mid −flush, and State, flush−rewind; – marks a policy that executes one action per query (Q=1) and so has no queue to flush.
Residual is rewind−Pre with the 90% interval of the equivalence test, and Matched is the same residual with Pre held to rewind’s remaining
step budget (exploratory), also with its 90% interval. The H3 column reads yes where both parts of the criterion hold, a Holm-significant
Motion and a residual whose 90% interval lies inside ±3 points without correction over policies, and gain only where only Motion holds.
Holm-correcting the equivalence tests as well leaves only X-VLA (Sec. K.2).

Policy             n         ∆timing             Motion                Queue                State               Residual            Matched         H3
FLOWER            654   +4.1 [ +2.3, +6.1] +5.7 [ +3.5, +7.9] +1.5 [ +0.3, +2.8] +4.1 [ +1.8, +6.5] −1.5 [ −3.5, +0.3] −1.1 [ −2.9, +0.8] gain only
X-VLA             597   +6.2 [ +3.7, +8.7] +6.2 [ +3.7, +8.8] +4.7 [ +2.4, +7.1] +1.5 [ −0.5, +3.6] +0.0 [ −1.7, +1.6] +0.0 [ −1.7, +1.7] yes
π0.5              566   +0.2 [ −2.1, +2.5] +3.0 [ +0.2, +5.9] −0.5 [ −3.0, +2.2] +3.5 [ +0.7, +6.3] −2.8 [ −5.2, −0.5] −1.8 [ −4.1, +0.6] gain only
UniVLA            564   +4.4 [ +1.1, +7.8] +9.2 [ +5.0, +13.4] +2.1 [ −1.0, +5.2] +7.1 [ +3.2, +11.0] −4.8 [ −7.7, −1.9] −4.3 [ −7.3, −1.3] gain only
OpenVLA-OFT 476         +3.8 [ +0.0, +7.9] +6.5 [ +2.5, +10.6]            –                     –            −2.7 [ −6.1, +0.7] −1.3 [ −4.7, +2.1] gain only
MoDE              593   +3.9 [ +1.5, +6.3] +3.2 [ +0.8, +5.5] +0.2 [ −1.6, +1.9] +3.0 [ +0.9, +5.2] +0.7 [ −1.2, +2.4] +1.4 [ −0.5, +3.1] yes
3D Diffuser Actor 372   +8.1 [ +2.7, +13.9] +20.4 [ +15.0, +26.0] +5.1 [ −0.3, +10.3] +15.3 [ +10.2, +20.3] −12.4 [−16.8, −7.8] −1.3 [ −5.5, +2.9] gain only
GR-1              498   +5.4 [ +2.2, +8.6] +6.6 [ +3.5, +9.7]             –                     –            −1.2 [ −3.6, +1.2] +0.6 [ −1.8, +3.0] gain only
Seer-Large        627   +3.2 [ +1.4, +5.0] +4.0 [ +2.1, +5.9]             –                     –            −0.8 [ −2.2, +0.6] −0.5 [ −2.0, +1.1] yes
RoboFlamingo      467   +5.6 [ +1.8, +9.4] +8.1 [ +4.4, +11.8]            –                     –            −2.6 [ −5.6, +0.5] −1.5 [ −4.7, +1.7] gain only


Table S14. The same split on Lite for both channels, for FLOWER, MoDE and X-VLA, on realized cases with all four arms. Queue is Mid
−flush, State flush−rewind and Residual rewind−Pre, in pp with 95% intervals. For physical changes no Queue or State term is separated
from zero.

            Policy        Channel        n           ∆timing                   Queue                    State                  Residual
            FLOWER        perceptual 224      +5.8 [ +2.2, +9.7]       +0.4 [ −1.8, +2.8]        +8.9 [ +5.4, +12.7] −3.6 [ −7.6, +0.4]
            FLOWER        physical    79      −2.5 [−10.3, +5.1]       −1.3 [ −9.0, +6.4]        −1.3 [ −7.1, +3.8]   +0.0 [ −6.2, +6.3]
            MoDE          perceptual 210      +6.7 [ +2.3, +11.4]      +3.8 [ +1.0, +6.8]        +2.9 [ −1.4, +7.3]   +0.0 [ −4.3, +4.2]
            MoDE          physical    67      −3.0 [−12.1, +6.1]       +3.0 [ −4.6, +11.9]       +7.5 [ −2.9, +17.9] −13.4 [−23.5, −4.3]
            X-VLA         perceptual 214      +7.9 [ +3.8, +12.2]      +6.5 [ +1.9, +11.2]       +3.3 [ −0.5, +7.2] −1.9 [ −5.7, +1.9]
            X-VLA         physical    69      −5.8 [−14.5, +3.0]       −5.8 [−16.4, +4.4]        +5.8 [ −5.8, +17.1] −5.8 [−16.2, +4.4]



F.2. Strong sensor noise                                                          pairs have smaller benefits with wide intervals (FLOWER at
                                                                                  2× +16.3, State +7.0, Queue +4.7; MoDE at 2× +12.2; X-
We repeated the split of Tab. S14 at 2× and 4× sensor noise                       VLA at 4× +4.5). Under milder corruption queued actions
on the Lite cases of the strength sweep (exploratory). It uses                    carry part of the benefit, as for X-VLA at the default strength
the 41 to 44 cases per policy and level realized with all four                    (Sec. 4.4). These sweeps cover three policies on Lite only;
arms, fewer than the realized cases of Tab. S16, so its Mid                       Max-A does not repeat them.
−Pre differs from the values there. Where the benefit is
large, most of it is State: at 4×, FLOWER’s Mid −Pre of
                                                                                  F.3. Changes that are undone
+37.2 [+20.9, +53.5] splits into State +30.2 [+14.3, +45.2]                       Each Lite block relocation has a transient counterpart in
and Queue +11.6 [+2.4, +21.4], and MoDE’s +36.6 [+20.9,                           which the block returns to its original pose after a delay.
+52.5] into State +41.5 [+25.0, +58.5] and Queue +7.3 [0.0,                       If the robot is touching the block at that step, the return is
+15.0]; at 2×, X-VLA’s +13.6 [+2.3, +25.6] is State +11.4                         skipped and not retried, and the case is kept with the block
[+2.3, +20.9] with Queue 0.0 [−11.1, +11.4]. The other three                      where it was moved, so every mean below includes blocked


                                                                             26
returns. Table S15 gives the counterparts with a 10-step                                                      moves on X-VLA and large moves on FLOWER, and only
delay. For FLOWER a briefly moved block costs 0.0 [−6.2,                                                      29 to 41 of the 60 cases are realized at 9 and 12 cm.
+6.2] points, and +2.2 / −2.2 / 0.0 / 0.0 across delays of 2, 5,                                              4× sensor noise on every policy.         To test whether the
10 and 20 steps. For X-VLA most of the cost comes from                                                        largest benefit generalizes beyond the three policies of the
the change staying; the undone change is estimated at −11.6                                                   sweep, the other policies ran the strongest sensor noise (4×
[−23.8, 0.0] at a 10-step delay, but at −2.4 / +4.8 / −11.6                                                   variant A, the same 60 cases; exploratory). Figure S13
/ −4.8 across the four delays, so the 10-step value is not a                                                  shows the success rates, and Tab. S17 reports both differ-
trend. Each delay has 42 to 48 cases per policy; a return                                                     ences on realized cases, so the share of the loss that Mid
is blocked in at most 3 of them up to 10 steps and in 7 to                                                    recovers has one denominator. The point estimates of five
10 at 20 steps. MoDE is the only one of the three whose                                                       policies (FLOWER, MoDE, π0.5 , Seer-Large, 3D Diffuser
undone-change cost grows with exposure (−4.4 / −4.4 /                                                         Actor) recover 53–67% of the loss. Four (X-VLA, UniVLA,
−8.9 / −15.6), carried by its 13 receptacle cases (−38.5 at                                                   OpenVLA-OFT, RoboFlamingo) lose 58–81 points and re-
20 steps). Undoing the change recovers +18.6 points for                                                       cover 8–13%. GR-1 is barely affected (−9), too little for a
X-VLA [+2.4, +34.9], the only interval that excludes zero;                                                    recovery share. The noise corrupts only the static camera:
for FLOWER (+4.2) and MoDE (+6.7) it includes zero. The                                                       UniVLA and OpenVLA-OFT see nothing else and fall to
number of cases n is small, so these results are exploratory.                                                 5% under Pre, while X-VLA and RoboFlamingo also have
                                                                                                              the gripper camera yet recover little. A larger loss thus does
   G. Strength and Onset Phase                                                                                not by itself imply a larger benefit across policies. Within
                                                                                                              FLOWER and MoDE it does (Fig. S12). X-VLA’s noise
   G.1. Strength of the change
                                                                                                              benefit peaks at 2× (+16) and falls to +6 at 4×.

                                     40                                                                                            Success under 4× sensor noise                      Recovered
                                              FLOWER, MoDE camera shift (not hurt)
                                                                                                                                       Base        Pre        Mid                     of Pre loss
                                              FLOWER, sensor noise
Mid-motion benefit: Mid − Pre (pp)




                                                                                                                      FLOWER                                                            65%
                                              MoDE, sensor noise
                                     30                                                                                 X-VLA                                                            8%
                                              X-VLA, sensor noise                                                           π0.5                                                        56%
                                              X-VLA, camera shift                                                      UniVLA                                                            8%
                                                                                                                OpenVLA-OFT                                                             13%
                                     20                                                                                  MoDE                                                           67%
                                                                                                               3D Diffuser Actor                                                        53%
                                                                                                                           GR-1                                                           –
                                     10                                                                              Seer-Large                                                         58%
                                                                                                                 RoboFlamingo                                                           11%

                                                                                                                                   0          20         40         60         80
                                      0                                                                                                 %, affected instruction, all assigned cases

                                                                                                              Figure S13. Success on the affected instruction under sensor noise
                                          0         −10     −20      −30      −40      −50         −60        at four times the default strength, for all ten policies (Lite, ex-
                                               Loss when present from the start: Pre − Base (pp)              ploratory). The column on the right gives the share of the loss in
                                                                                                              Pre that Mid recovers on realized cases; GR-1 loses too little for a
  Figure S12. The benefit of a mid-motion arrival against the damage                                          share.
  a change does, at five strengths (exploratory). Larger markers
  are stronger, and each pair of policy and change has 60 assigned
  cases per level, the Lite cases of that change. Pre −Base uses all                                          G.2. Onset phase
  assigned cases and Mid −Pre realized cases, and both contain Pre,                                           We apply variant-A sensor noise at six onsets, 100 cases
  so the relation is descriptive. For FLOWER and MoDE the benefit                                             per onset, on the 600 camera-shift cases of the phase track,
  grows with the damage, and a change that does not hurt a policy                                             with the noise in place of the camera shift, which barely
  (grey) gives no benefit.
                                                                                                              affects FLOWER and MoDE (Tab. S16), and only Mid run
     For the camera shift and sensor noise the levels are 0.25,                                               (Fig. S14). The three policies lose 6 to 15 points when it
  0.5, 1, 2 and 4 times variant A: the yaw and pitch of the                                                   begins at the start of the instruction, where Mid starts from
  shift, and both the σ and the occluded area of the noise                                                    the same state as Pre (Tab. S3), and 4 to 10 just before the
  (from 0.0125 and 2.5% to 0.2 and 40%). Target relocation                                                    grasp, but at most 3 after contact. Restricted to block tasks,
  uses moves of 2, 4, 6, 9 and 12 cm. Pre and Mid run at                                                      the profile is the same (FLOWER −6.8 / +3.1 / −6.7 / −2.4
  every level on the Lite cases of each change (60 assigned                                                   / 0.0; MoDE −22.7 / 0.0 / −11.1 / −2.4 / +1.0; X-VLA
  cases per level; the realized count is lower and differs by                                                 −25.0 / −3.1 / −8.9 / −4.8 / −2.0 from the start of the
  policy). Table S16 lists the values plotted in Fig. S12 and                                                 instruction to transport; the place onset has only place and
  those for target relocation, which the figure leaves out. Target                                            stack tasks, which are not block tasks, so it has no value here).
  relocation differs: a mid-motion arrival adds cost for small                                                Onsets differ in task mix and chain set, only Mid is run, so


                                                                                                         27
 Table S15. Relocations that are undone after 10 steps, on Lite (exploratory). n counts the cases, with blocked returns in parentheses, which
 stay in every mean, and values are in pp with 95% intervals. The last column gives what undoing the change recovers in Mid, the transient
 minus the persistent effect.

                                            Policy         n          Persistent Mid −Base           Transient Mid −Base     Trans.−pers. (Mid)
                                            FLOWER         48 (2)      −4.2 [−12.2, +4.2]             +0.0 [ −6.2,   +6.2]    +4.2 [ −4.3, +12.2]
                                            MoDE           45 (1)     −15.6 [−31.1, +0.0]             −8.9 [−22.7,   +4.5]    +6.7 [−10.6, +22.7]
                                            X-VLA          43 (3)     −30.2 [−45.2, −14.3]           −11.6 [−23.8,   +0.0]   +18.6 [ +2.4, +34.9]



 Table S16. The values plotted in Fig. S12 and those for target                                           sweep covers three policies; Max-A fixes the onset of each
 relocation, on Lite: Pre −Base on all assigned cases and Mid                                             case and does not repeat it.
 −Pre on realized cases, in pp. The levels are 0.25, 0.5, 1, 2 and 4
 times variant A for the camera shift and sensor noise, and 2, 4, 6, 9
 and 12 cm for target relocation.                                                                         H. Consequences Down the Chain
                                                                                                          Among realized Mid cases in which the affected instruction
 Policy, change                   Pre −Base                       Mid −Pre
                                                                                                          was completed in both Base and Mid, Tab. S18 compares
 X-VLA, camera 0 / −10 / −27 / −55 / −63 −4 / +10 / +14 / +20 / +20                                       success on instruction k+1 on the held-out cases (H6). In-
 FLOWER, camera −2 / 0 / −2 / −2 / −3     +4 / −2 / +2 / 0 / +2
                                                                                                          tervals resample whole chains; p is the one-sided bootstrap
 MoDE, camera   +3 / 0 / +3 / +2 / −5     −4 / +2 / −2 / 0 / +4
 FLOWER, noise +2 / −2 / −5 / −15 / −52 −2 / +2 / +7 / +12 / +39                                          p for Mid <Base, with Holm correction over the policies.
 MoDE, noise    −2 / −7 / −13 / −18 / −45 +4 / +2 / +14 / +14 / +35                                       This is a conditional paired analysis, not a population causal
 X-VLA, noise   −2 / −7 / −10 / −40 / −62 −2 / 0 / +2 / +16 / +6                                          effect. The cases are core and embodiment changes at posi-
 X-VLA, target  +2 / −3 / −17 / −15 / −3 −8 / −9 / 0 / −3 / −7
 FLOWER, target −3 / −2 / −5 / −13 / −5 +2 / +2 / 0 / −5 / −10
                                                                                                          tions 1 to 4; the changes to the robot, which act once rather
 MoDE, target   +2 / −2 / 0 / −13 / −10   −2 / +2 / −4 / +2 / +9                                          than persist, are 679 of the 6,518 cases over the ten policies.
                                                                                                          On core changes alone (exploratory) the cost is −18.4 to
                                                                                                          −5.3 points and Holm-significant for every policy. Figure 5
                            FLOWER, noise    MoDE, noise       X-VLA, noise          X-VLA, camera
                    5
                                                                                                          in the main text shows it per policy, with the odds ratios.
                                                                     after contact
                                                                                                          Changed world or timing. Every core change stays in
                    0
                                                                                                          place to the end of the chain (the embodiment changes, which
                  −5
Mid − Base (pp)




                                                                                                          act once, are included too), so the difference above could
                  −10                                                                                     be the cost of the changed world on instruction k+1 or
                                                                                                          a trace of having met the change mid-motion. Pre helps
                  −15
                                                                                                          to tell them apart (exploratory, not among the hypotheses
                  −20                                                                                     fixed in advance). We keep the cases in which the affected
                  −25                                                                                     instruction was completed in Base, Pre and Mid (266 to
                                                                                                          859 per policy) and compare success on instruction k+1
                  −30
                                                                                                          across the three arms, as an equal-weight mean over the ten
                        Instruction Approach Pre-grasp     Contact    Transport        Place
                           start                                                                          policies with chains resampled jointly. It is 85.5% in Base,
                                                                                                          78.0% in Pre and 77.5% in Mid, so Pre −Base is −7.4
 Figure S14. The total effect Mid −Base when sensor noise begins                                          [−8.8, −6.1] points and Mid −Pre is −0.5 [−1.6, +0.5].
 at each of six onsets, for three policies (exploratory). Each onset                                      For perceptual changes Pre −Base is −9.7 [−11.5, −7.9]
 has 100 cases, all assigned, with 95% intervals that resample whole
                                                                                                          and Mid −Pre +0.3 [−1.0, +1.7]; for physical changes they
 chains. Three curves use the camera-shift cases of the phase track
                                                                                                          are −3.0 [−5.0, −1.0] and −2.2 [−4.0, −0.3]. The cost
 with sensor noise in place of the shift, and one shows X-VLA under
 the camera shift itself. Of the 100 cases per onset, 49 to 96 are                                        on the next instruction is thus about the same in Pre and
 realized, fewest at transport, and the others count at their Base                                        Mid, which is consistent with a cost of the changed world
 outcome. Onsets differ in task mix, and a later onset leaves fewer                                       that a policy pays again after coping with the change once,
 steps under the changed view, so the profile is descriptive. Most of                                     with a small additional cost of timing for physical changes.
 the loss falls before contact.                                                                           The three arms end instruction k in different robot and scene
                                                                                                          states, which this comparison does not separate from the
 these are total effects, and a later onset leaves fewer steps                                            change that persists.
 under the corrupted view, so differences between phases                                                  Hazard over the rest of the chain. To ask whether the cost
 are descriptive. Sweeps for target relocation, receptacle                                                stops at the next instruction, we fit a discrete-time hazard
 relocation and arm push are flat or uniformly negative (target                                           model (exploratory) on the H6 cases of Tab. S18, in which
 relocation −6 to −9 at every phase for FLOWER). The                                                      Base and Mid both completed instruction k, not on the


                                                                                                     28
Table S17. Sensor noise at four times the default strength on every policy (Lite cases, exploratory). Real. gives the realized and assigned
cases. Success (%) is over all assigned cases, and Pre −Base and Mid −Pre (pp) over realized cases. Rec. is the share of the loss that Mid
recovers (%), shown where Pre loses at least 10 points and – otherwise. Every value has its 95% bootstrap interval over chains. The point
estimates of five policies recover more than half of the loss.

Policy               Real.      Base                   Pre                 Mid             Pre −Base               Mid −Pre              Rec.
FLOWER               51/60   88 [   80,   95]   37 [   25,   49]    70 [   58,   81]   −60.8 [−74.5, −47.2]   +39.2 [ +25.0, +54.0]   65 [ 46, 82]
X-VLA                51/60   85 [   75,   93]   23 [   13,   34]    28 [   17,   41]   −72.5 [−84.6, −58.8]    +5.9 [ −4.0, +15.7]     8 [ −6, 22]
π0.5                 46/60   78 [   67,   88]   48 [   36,   61]    65 [   53,   77]   −39.1 [−53.3, −25.0]   +21.7 [ +8.7, +35.6]    56 [ 27, 80]
UniVLA               47/60   68 [   56,   80]    5[     0,   11]    10 [    3,   18]   −80.9 [−91.5, −69.6]    +6.4 [ +0.0, +14.3]     8 [ 0, 18]
OpenVLA-OFT          38/60   55 [   43,   67]    5[     0,   12]    12 [    5,   20]   −78.9 [−92.1, −65.8]   +10.5 [ +0.0, +23.7]    13 [ 0, 29]
MoDE                 51/60   80 [   69,   90]   35 [   23,   47]    65 [   53,   77]   −52.9 [−67.9, −37.3]   +35.3 [ +20.0, +50.0]   67 [ 46, 84]
3D Diffuser Actor    34/60   43 [   31,   56]   18 [   10,   29]    32 [   20,   44]   −44.1 [−63.6, −21.2]   +23.5 [ +0.0, +45.7]    53 [ 0, 92]
GR-1                 35/60   63 [   51,   75]   58 [   46,   70]    58 [   46,   70]    −8.6 [−18.9, +0.0]     +0.0 [−17.1, +16.2]          –
Seer-Large           51/60   87 [   78,   95]   67 [   55,   78]    78 [   68,   88]   −23.5 [−36.0, −11.5]   +13.7 [ +2.0, +25.5]    58 [ 11, 100]
RoboFlamingo         33/60   48 [   36,   61]   17 [    8,   27]    20 [   10,   31]   −57.6 [−75.8, −39.3]    +6.1 [ −9.1, +21.2]    11 [−21, 37]



three-arm cases above. Each instruction j = k+1..5 that                          I. Behaviour and Queue-Level Responses
the Base or Mid arm reaches is one observation, failing it
is the outcome, and logit h = αj−k + βnext Mid [j=k+1] +                         I.1. Behaviour metrics
βlater Mid [j>k+1], where Mid is 1 for the Mid arm and 0
for Base and a bracket is 1 when its condition holds and                         All metrics use privileged state after the onset, on realized
0 otherwise. Pooled, α is specific to the policy and the lag                     Mid arms, and are exploratory. Retargeting latency: steps
j−k, and the two β are shared. The analysis plan named                           from the onset to the first of m=5 consecutive steps in which
a chain random effect; we resample whole chains instead                          the tool centre moves more than 1 mm and its displacement
(1,000 draws), which gives intervals that are robust to the                      projects more onto the unit vector from the tool centre to-
same within-chain dependence. Pooled, the odds of failing                        ward the object’s new position than onto the one toward
are 1.95 [1.77, 2.15] times higher on the next instruction                       its old position; an arm that never meets this within the in-
and 1.67 [1.52, 1.85] times higher on each later instruction.                    struction has no latency. Ghost reach: the tool centre comes
Per policy, the next-instruction odds ratio is 1.32 to 3.13,                     within 3 cm of the object’s old position, defined when the
every interval above 1, and the interval of the later odds ratio                 old and new positions are at least 6 cm apart. Stale com-
excludes 1 for every policy except 3D Diffuser Actor (1.04                       mitment: path length travelled toward the old pose before
[0.73, 1.47]) and RoboFlamingo (1.10 [0.85, 1.42]). This is                      retargeting. Response class, in order of precedence: wrong
consistent with a cost that persists down the chain, not only                    task (fails while CALVIN’s task checker reports another task
on the next instruction. The position profile is in Sec. E.3.                    completed); frozen (tool path under 2 cm); among successes,
                                                                                 stale-then-recovered (ghost reach), late-recovered (latency
                                                                                 over 30 steps) or adapted; every other failure is failed after
                                                                                 moving. Table S19 reports target and receptacle relocation
Table S18. Success (%) on the next instruction, k+1, among held-                 on the held-out cases for all ten policies. Every arm, failed
out cases in which both Base and Mid completed instruction k (H6).               or successful, meets the latency criterion within the instruc-
∆ is Mid −Base in pp, with its 95% interval and its one-sided
                                                                                 tion, and no arm is frozen; ghost reach is about as common
bootstrap p after Holm correction over the ten policies. Success is
lower after the change for every policy.
                                                                                 among failures (27 of 150) as among successes (61 of 463),
                                                                                 so most losses are not a policy reaching for the old pose.
Policy              Cases Mid Base          ∆     95% CI           pHolm
                                                                                 A latency of 0 means that the criterion holds from the first
                                                                                 step after the onset, which can happen by geometry when
FLOWER               915 88.1   94.8 −6.7 [ −8.7, −4.8] <0.001
X-VLA                760 83.2   92.0 −8.8 [−11.5, −6.0] <0.001
                                                                                 the new pose lies ahead of the motion, so the latency de-
π0.5                 743 85.3   91.7 −6.3 [ −9.1, −3.6] <0.001                   scribes the path and is not a measure of detection. Under
UniVLA               648 72.2   89.0 −16.8 [−20.1, −13.4] <0.001                 receptacle relocation, which moves the stack base while the
OpenVLA-OFT          481 64.9   77.5 −12.7 [−18.0, −7.5] <0.001                  policy carries a block toward it, every Mid arm also retargets,
MoDE                 753 83.0   90.0 −7.0 [ −9.7, −4.4] <0.001
3D Diffuser Actor    336 54.2   61.0 −6.8 [−13.3, +0.0] 0.026                    within a median of 0–8 steps (3D Diffuser Actor 17). Here,
GR-1                 565 74.5   85.3 −10.8 [−14.1, −7.4] <0.001                  unlike for the target, ghost reach is more common among
Seer-Large           816 88.6   93.6 −5.0 [ −7.2, −2.9] <0.001                   failures (18 of 122) than among successes (11 of 273), and
RoboFlamingo         501 69.1   76.2 −7.2 [−11.7, −2.8] 0.001                    41 of the 395 arms complete another task instead, most often
                                                                                 for MoDE and OpenVLA-OFT (8 each). Side-effect tasks,
                                                                                 another CALVIN task completed during the affected instruc-


                                                                            29
tion, occur in 2–10% of Mid arms and 3–12% of Pre arms                   J.2. Revised instructions
on the core changes, with no consistent difference between
                                                                         Instruction revision swaps the goal of the instruction for an-
the two. The other changes relocate no target or receptacle,
                                                                         other task feasible in the same scene, chosen with CALVIN’s
so they have no old and new pose for these metrics. Contacts
                                                                         symbolic conditions. Success is judged on the new task.
with objects other than the target are not analysed here.
                                                                         All ten policies ran Lite’s 30 revision cases (Tab. S22; ex-
                                                                         ploratory). Given from the start of the instruction, the new
I.2. Oracle flush and disagreement gate                                  task is completed in 77–100% of cases. Given mid-motion,
Design. The flush arm of Sec. F.1 is an oracle, because it               it is completed 9.4 points less often on average (Mid −Pre
empties the queue at the true moment of the change. The                  of −9.4 [−16.4, −3.6]), and the cost is uneven: six policies
gate must decide by itself when to do so. Every two steps                stay within 9 points of Pre, while 3D Diffuser Actor, GR-1,
the policy is queried again on the current observation. If the           Seer-Large and UniVLA lose 14 to 25. With 13 to 29 real-
first five actions of the fresh chunk differ from the queued             ized cases per policy, no single policy’s exact McNemar test
ones by more than τ (mean L2 over the arm dimensions),                   falls below 0.05. The case-bootstrap intervals of Seer-Large
the queue is replaced. τ =0.872 is the 99th percentile of the            and UniVLA exclude zero while their exact two-sided tests
disagreement on 9,759 probes without a change, so the gate               give p = 0.0625 and 0.125: all of their 5 and 4 discordant
fires on about 1% of probes when nothing changes. It does                cases go the same way, and an approximate percentile inter-
not use any flag that marks the change. This is a policy-                val on so few discordant pairs need not agree with an exact
side version of the latent-disagreement gate LIBERO-MAX                  test. The 30 revision cases lie on 29 chains, so resampling
proposes.                                                                cases is nearly the same as resampling chains. The pooled
                                                                         interval places Mid below Pre. Other pooled timing effects
Effects. Table S20 gives FLOWER’s recovery over the                      have negative point estimates too, and the physical one at the
unmodified Mid. On 200 Base chains, the average chain                    first position also has an interval below zero (Tab. S12). The
length is 4.550 with the gate against 4.545 without it, so these         losses are rarely a policy carrying on with the old task: the
chains show no cost in success, though this comparison is                original task is completed in 9 of the 230 Mid runs, but in 5
not a test of equivalence; wall time is about five times higher          of them the policy then completes the new task as well, and
because of the extra queries. The interval of the flush is               only 4 of the 38 failed Mid runs finish the old task instead.
wide, so the quarter of the physical loss it recovers is a point
estimate, not a ceiling for replanning. FLOWER also holds                K. Audit Trail and Pre-specified Analysis Plan
little of its timing effect in its queue (Tab. S13), which limits
what this test can show.                                                 K.1. Corrections found by audit
                                                                         We audited our own pipeline repeatedly, and every correction
J. Changes to the Robot and the Instruction                              was logged with its date and quantified (Tab. S23). The first
                                                                         six corrections predate the freeze of the analysis plan on
J.1. Changes to the robot                                                2026-11-04 (Sec. K.2), so the frozen tests already include
Arm push physically displaces the arm: joints are reset to the           them; the last two, on 2026-11-08, corrected exploratory
inverse kinematics of the displaced pose with zero velocity,             Lite results after Max-A had run. Runs affected by the first
the relative controller’s hold point moves with it, and a held           two were rerun. The 16 cases of the third, all run before
block is carried along. This makes the push act on policies              Max-A, keep the validity decided when they ran, as recorded
that output absolute poses as well. Grasp loss releases a held           at the time; excluding FLOWER’s six core cases among
block during transport. Table S21 gives both changes on                  them moves its Lite difference between channels from +8.9
Max-A for every policy. Arm push changes success by −4.2                 to +9.9 points. The largest artifact was a −63-point arm-
[−6.5, −2.2] points on average over the ten policies, with               push loss at the transport onset, which disappeared once the
chains resampled jointly, and its ∆timing over all assigned              reference scene was updated correctly.
cases is −0.3 [−3.4, +2.8]: Mid is within 11 points of Base
for every policy, and ∆timing is at most 6 points either way.
                                                                         K.2. Confirmatory hypotheses for Max
Grasp loss is realized only when a block is held at the onset            The hypotheses, tests and analysis code were fixed in a
(11–26 of 49 cases per policy; the rest count with their Base            dated internal record on 2026-11-04, before the first Max-A
outcome), and no policy loses more than 6.1 points over its              case ran (Tab. S25); the record is not a public registration. It
assigned cases (−1.6 [−2.9, −0.4] on average). On realized               names the ten policies, OpenVLA-OFT included, whose Lite
cases only, arm push costs −5.6 [−8.8, −2.7] points and                  run finished the next day. Max-A is the first third of Max
grasp loss −4.9 [−8.5, −1.7], with timing effects of −0.2                in each combination of track, change, variant and position,
[−4.6, +4.0] and −1.4 [−6.1, +2.7] (equal-weight means                   in the order of the case list (ascending chain number, itself
over the ten policies, chains resampled jointly; exploratory).           a random draw), without the Lite cases: per policy, 1,526


                                                                    30
Table S19. How Mid responds when a block is relocated, on the realized held-out cases (exploratory). Target relocation moves the block to
be grasped, and receptacle relocation moves the stack-base block as the policy brings a block to it; drawer and slider relocations, as targets or
receptacles, have no single pose and are left out. Succ. is the success rate, Lat. the median steps to retarget, Ghost the share of cases that
reach the old pose, and Stale the median path toward the old pose before retargeting (cm). The last four columns count the response classes:
Adapt. for adapted, Recov. for stale-then-recovered and late-recovered together, Failed for failed after moving, and Other for a wrong task or
a frozen arm; no arm was frozen.

                   Family            Policy                n    Succ. %      Lat.    Ghost %   Stale   Adapt.   Recov.   Failed   Other
                   Target relocation
                   VLA               FLOWER               77          94.8      3       15.6     1.8      62       11        4        0
                                     X-VLA                67          77.6      3       17.9     1.6      43        9       11        4
                                     π0.5                 65          81.5      0        6.2     0.0      50        3       10        2
                                     UniVLA               62          64.5      6       17.7     2.8      35        5       18        4
                                     OpenVLA-OFT          56          67.9      0        3.6     0.0      35        3       15        3
                   Diffusion         MoDE                 73          75.3       3      13.7     1.2      49        6       13        5
                                     3D Diffuser Actor    38          52.6      16      34.2     3.6      12        8       14        4
                   Predictive        GR-1                 57          73.7      3        8.8     1.0      37        5        8        7
                                     Seer-Large           72          83.3      3       15.3     1.2      52        8       10        2
                   VLM+LSTM          RoboFlamingo         46          65.2       2      17.4     0.5      25        5       13        3
                   Receptacle relocation (block receptacles)
                   VLA               FLOWER               50          86.0      4        4.0     1.2      40        3        6        1
                                     X-VLA                45          75.6      8       17.8     1.6      30        4        7        4
                                     π0.5                 49          87.8      0        4.1     0.0      41        2        3        3
                                     UniVLA               34          61.8      2        2.9     0.2      21        0       10        3
                                     OpenVLA-OFT          29          58.6      0        6.9     0.0      16        1        4        8
                   Diffusion         MoDE                 51          66.7       2       9.8     0.5      33        1        9        8
                                     3D Diffuser Actor    25          28.0      17      16.0     2.8       5        2       14        4
                   Predictive        GR-1                 30          76.7      2        0.0     0.7      23        0        4        3
                                     Seer-Large           48          77.1      4        6.2     0.8      36        1        9        2
                   VLM+LSTM          RoboFlamingo         34          41.2       2       5.9     0.3      14        0       15        5



Table S20. The oracle flush and the disagreement gate for FLOWER                     the same bootstrap (Sec. D.1); it has not changed since.
on Lite. Recovery is the success of each variant minus that of the                   The plan also reports H3 and H6 on the union, which we
unmodified Mid, in pp with 95% intervals.                                            computed for this supplement with the same code. On the
                                                                                     union, H6 holds for all ten policies (−16.0 to −5.3 points,
Channel     n Base Mid            Oracle flush                 Gate
                                                                                     Holm-adjusted p ≤ 0.005). H3 has Lite rewind arms only
Physical   130   97.7 89.2      +2.3 [ −2.3,   +7.1]   +1.5 [ −2.4,     +5.6]
Perceptual 272   95.2 91.2      +0.0 [ −2.3,   +2.3]   −1.8 [ −3.8,     +0.0]
                                                                                     for FLOWER, MoDE and X-VLA, and the union keeps their
                                                                                     held-out verdicts (90% intervals of the residual [−3.8, −0.3],
                                                                                     [−1.1, +2.2] and [−2.0, +1.0]). The held-out result is the one
held-out cases, 1,377 core and 149 embodiment; 887 of the                            p confirms. Power
                                                                                     that                √ uses the Lite standard error divided by
                                                                                        Max-A/Lite ≈ 3.1 with one-sided α=0.05: about 0.8
core cases are perceptual and also receive the rewind arm.                           per policy for a 9-point difference between channels and 0.25
As the frozen code does, H1 and H2 count five changes as                             for 5 points. H4 and H5 need the sweeps over strength and
physical: target relocation, receptacle relocation, obstacle                         onset phase, which Max-A does not run; they were moved to
insertion, arm push and grasp loss. On the core changes                              exploratory at the freeze and are reported on Lite. Results are
alone (exploratory), the physical ∆timing is −0.8 [−2.5, +0.9]                       in Tab. 3 and Tab. S24. The plan states the equivalence part
and the difference between channels +6.2 [+4.2, +8.1].                               of H3 for each policy as a 90% interval of the residual inside
   The frozen code computes H1 and H2 on the held-out                                ±3 points, a TOST at α=0.05, and separately asks for Holm
cases, on them without 3D Diffuser Actor, and on the union                           correction within each family of per-policy tests without
of Lite and Max-A, and the per-policy rows of H3 and H6.                             saying whether the equivalence tests form such a family.
A reporting script, written on 2026-11-07 after the freeze,                          The reporting script Holm-corrects the positive gain over the
while Max-A was still running and once interim results for                           ten policies and reads the equivalence from the uncorrected
eight policies were in, adds the Holm-adjusted per-policy                            90% interval, which gives MoDE, X-VLA and Seer-Large;
p for H1, H3 and H6 and the H3 equivalence test, from


                                                                                31
Table S21. The two changes to the robot on the held-out cases, over all assigned cases. Real. gives the cases with the change realized out of
those assigned; success is in %, and ∆timing , Mid −Pre, in pp with its 95% bootstrap interval over chains; an interval of [0, 0] means that no
case changed outcome between Pre and Mid. Under an arm push, Mid is within 11 points of Base for every policy.

                                                          Arm push                                                              Grasp loss
Policy                       Real.         Base         Pre     Mid             ∆timing               Real.      Base       Pre      Mid               ∆timing
FLOWER                      85/100           89          86      87      +1.0 [ −4.1, +6.1]          26/49          94       94        94       +0.0 [ +0.0, +0.0]
X-VLA                       87/100           87          85      87      +2.0 [ −3.2, +7.3]          22/49          73       69        73       +4.1 [ +0.0, +10.4]
π0.5                        79/100           82          77      76      −1.0 [ −7.0, +4.7]          19/49          63       63        61       −2.0 [ −6.4, +0.0]
UniVLA                      73/100           74          73      72      −1.0 [ −7.1, +5.1]          21/49          71       71        69       −2.0 [ −8.3, +4.2]
OpenVLA-OFT                 65/100           66          57      58      +1.0 [ −7.1, +9.1]          13/49          47       45        47       +2.0 [ +0.0, +6.4]
MoDE                        84/100           85          81      81      +0.0 [ −6.1, +6.1]          23/49          84       80        78       −2.0 [−10.6, +6.1]
3D Diffuser Actor           55/100           41          38      44      +6.0 [ −2.0, +13.0]         11/49          33       31        29       −2.0 [ −9.8, +4.2]
GR-1                        63/100           67          61      60      −1.0 [ −7.6, +5.9]          13/49          67       67        65       −2.0 [ −6.0, +0.0]
Seer-Large                  85/100           87          82      76      −6.0 [−14.4, +2.9]          22/49          82       82        82       +0.0 [ +0.0, +0.0]
RoboFlamingo                64/100           52          51      47      −4.0 [−10.8, +3.0]          12/49          43       43        43       +0.0 [ +0.0, +0.0]



Table S22. Revised instructions on Lite (exploratory). n counts                           Table S23. Corrections found by auditing our own pipeline, with
the cases realized in both arms. Success (%) is on the revised task,                      the date each was logged (2026). The first six predate the freeze on
and Mid −Pre (pp) comes with its 95% case bootstrap interval; the                         Nov. 4; the last two corrected exploratory Lite results after Max-A.
bottom row is the equal-weight mean over the policies, resampling
cases jointly across them, and its n and Orig. are sums. Orig.                            Date    Issue                              Effect after correction
counts the runs that also complete the original task, in Pre and Mid.
                                                                                          Oct. 30 Reference scene not updated for Affected runs rerun; physical
Pooled over the policies, Mid completes the revised task less often                               some moved objects                 ∆timing roughly halved;
than Pre.                                                                                                                            FLOWER arm push at transport
                                                                                                                                     −63 → −1
Family         Policy                 n     Pre Mid           Mid −Pre       Orig.        Oct. 30 Onset on the final action of an Such cases count as unreached;
                                                                                                  instruction                        affected runs rescored with the
VLA            FLOWER                29     96.6 93.1 −3.4 [−10.7, +0.0]     0/0
               X-VLA                 28     89.3 89.3 +0.0 [−10.4, +10.3]    0/0
                                                                                                                                     reruns above
               π0.5                  24     95.8 91.7 −4.2 [−19.0, +8.7]     0/0          Oct. 30 Checks before evaluation read 13 of 867 accepted FLOWER, 1
               UniVLA                23     95.7 78.3 −17.4 [−33.3, −4.2]    0/0                  contacts before a collision pass of 186 MoDE and 2 of 190
               OpenVLA-OFT           23     82.6 73.9 −8.7 [−26.1, +8.3]     0/0                                                     X-VLA cases, all run before
                                                                                                                                     Max-A, would be rejected; they
Diffusion      MoDE                  28     92.9 89.3 −3.6 [−18.5, +11.5] 0 / 1
               3D Diffuser Actor     14     92.9 78.6 −14.3 [−36.4, +0.0] 0 / 0                                                      keep their run-time validity, and
                                                                                                                                     Max-A uses the corrected check
Predictive     GR-1                  20 95.0 70.0 −25.0 [−47.8, +0.0] 1 / 2               Oct. 30 A resumed run could skip a         Failures made final: the case is
               Seer-Large            28 100.0 82.1 −17.9 [−33.3, −4.0] 1 / 5
                                                                                                  failed check                       unrealizable with its Base
VLM+LSTM RoboFlamingo                 13    76.9 76.9    +0.0 [−21.4, +22.2] 1 / 1                                                   outcome, and arms it completed
All ten policies, equal weight       230                 −9.4 [−16.4, −3.6] 3 / 9                                                    are not used
                                                                                          Oct. 30 Missing Base outcomes in early Recovered from saved
                                                                                                  result files                       summaries with checksums
                                                                                          Oct. 30 Intervals for the next-instruction Bootstrap resamples whole
                                                                                                  cost resampled cases, not chains chains, as in the frozen test
Holm-correcting the equivalence p-values as well leaves                                   Nov. 8 Gate table read results computed FLOWER flush recovery +3.0
only X-VLA. The budget-matched residual (Sec. F.1) is a                                           before the reruns with the         of 12.1 → +2.3 of 8.5 points
post-hoc check and does not change any verdict.                                                   corrected reference scene
                                                                                          Nov. 8 Behaviour class “stale-failed” X-VLA (Lite) 15 → 5 of 16
Decision rules. If H1 fails pooled, the paper is reported                                         counted every failure after        failures reach the old pose; class
as a benchmark and measurement study, with H3–H6 as                                               moving, not only reaches to the renamed
                                                                                                  old pose
properties of the policies tested. If H1 holds pooled but
fails for a policy, that policy is reported as an exception
with its profile across changes. If the H3 residual is not
within ±3 points for a policy, the reading that the benefit                               profiles across changes (Tab. S11) and no claim of generality
comes from motion already under way does not hold for that                                is made per policy. With the uncorrected interval, the H3
policy. If H1 holds pooled only with 3D Diffuser Actor, this                              residual passes the ±3-point equivalence test only for X-
is reported as such. On Max-A, H1 holds pooled, at +6.0                                   VLA, MoDE and Seer-Large, so under the rule above the
[+4.1, +7.9] held out, +5.2 [+3.4, +7.0] without 3D Diffuser                              reading is confirmed for these three (for X-VLA alone under
Actor and +6.8 [+5.2, +8.4] on the union; per policy it is                                the stricter reading above). For the other seven, the first half
significant only for X-VLA, Seer-Large, UniVLA and 3D                                     of H3 holds, since rewinding removes the benefit for all ten,
Diffuser Actor, so the other policies are reported with their                             but the rewound run falls short of Pre by as much as 12.4


                                                                                     32
Table S24. Each test fixed in advance, policy by policy, on the held-out cases. For H1 the table gives the timing effect by channel, their
difference (pp) and the one-sided p for the difference after Holm correction. For H3 it gives the verdict on the perceptual core from Tab. S13:
yes where both parts of the criterion hold and gain only where only Mid −rewind > 0 does. For H6 it gives the cost to the next instruction,
∆ (pp), and its p after Holm correction. Effects come with their 95% bootstrap intervals over chains.

                                                                H1                                            H3                     H6
Policy                        Perc.                     Phys.                     Difference        pHolm                        ∆              pHolm
FLOWER                 +5.1 [ +3.3, +6.9]       +2.3 [ −0.5,     +5.1]    +2.7 [ −0.4, +6.1]        0.139   gain only    −6.7 [ −8.7, −4.8]    <0.001
X-VLA                  +6.8 [ +4.4, +9.3]       +1.0 [ −2.7,     +4.7]    +5.8 [ +1.3, +10.3]       0.032      yes       −8.8 [−11.5, −6.0]    <0.001
π0.5                   +1.6 [ −0.5, +3.9]       +0.3 [ −3.1,     +3.8]    +1.3 [ −2.8, +5.4]        0.272   gain only    −6.3 [ −9.1, −3.6]    <0.001
UniVLA                 +5.0 [ +1.7, +8.3]       −2.9 [ −7.5,     +1.6]    +7.9 [ +2.5, +13.4]       0.021   gain only   −16.8 [−20.1, −13.4]   <0.001
OpenVLA-OFT            +5.6 [ +1.7, +9.4]       +1.0 [ −4.0,     +6.1]    +4.6 [ −1.9, +11.0]       0.165   gain only   −12.7 [−18.0, −7.5]    <0.001
MoDE                   +5.1 [ +2.8, +7.6]       −1.0 [ −5.7,     +3.5]    +6.1 [ +1.1, +11.2]       0.052      yes       −7.0 [ −9.7, −4.4]    <0.001
3D Diffuser Actor      +7.8 [ +2.9, +12.8]      −5.0 [−12.2,     +2.1]   +12.8 [ +5.0, +20.6]       0.004   gain only    −6.8 [−13.3, +0.0]     0.026
GR-1                   +6.6 [ +3.8, +9.4]       +1.0 [ −3.3,     +5.4]    +5.6 [ +0.4, +10.8]       0.076   gain only   −10.8 [−14.1, −7.4]    <0.001
Seer-Large             +4.4 [ +2.6, +6.3]       −1.9 [ −4.9,     +1.1]    +6.4 [ +2.8, +10.0]      <0.001      yes       −5.0 [ −7.2, −2.9]    <0.001
RoboFlamingo           +5.5 [ +1.9, +9.1]       −1.0 [ −5.7,     +3.7]    +6.6 [ +0.7, +12.4]       0.076   gain only    −7.2 [−11.7, −2.8]     0.001



Table S25. The confirmatory hypotheses for Max, as worded at the                    above, and the hazard model, which resamples chains instead
freeze. H1 is primary. In H4 the axis Pre −Base is signed, so a                     of fitting the planned chain random effect (Sec. H).
benefit that grows with the damage is a negative slope on it, and
the frozen wording, kept here, has the opposite sign to its heading.
H4 and H5 were set aside as exploratory at the freeze, and neither                  L. Discussion and Future Directions
is tested on Max-A.
                                                                                    L.1. Interpreting progress on the benchmark
#   Hypothesis and test                                                             A policy can improve on CALVIN-MAX by losing less in
H1 A mid-motion arrival helps perceptual changes more than physical ones:           the changed world (∆config ), by turning the motion already
   pooled difference between channels > 0; per policy with Holm correction.         under way into an advantage for perceptual changes, or by
H2 Physical ∆timing alone, two-sided; sign reported whatever it is; within ±1       abandoning it quickly for physical ones (∆timing ). These are
   point is reported as no detectable effect.
                                                                                    different abilities, and a single gap would conflate them. A
H3 The perceptual benefit comes from motion already under way: Mid
   −rewind > 0 and the residual within ±3 points, per policy.                       response method should be judged on all three arms and on
H4 The benefit tracks degradation: positive slope of Mid −Pre on Pre −Base          Base, since a method that replans often may protect against
   across strengths.                                                                physical changes and give up the perceptual benefit.
H5 Perceptual loss occurs before contact: mean Mid −Base over start,
   approach and pre-grasp below the mean over contact, transport and place.
H6 Cost to the next instruction: success on the next instruction is lower after
                                                                                    L.2. Scope and limitations
   the change, given that the affected instruction was completed in both arms.
                                                                                    CALVIN-MAX is a simulation benchmark with CALVIN’s
                                                                                    rendering, contact model and task set. The channel grouping
                                                                                    is a design choice; obstacle insertion, for example, is both
points. The main text therefore states that reading only for                        visible and physical. Comparisons between channels use
the three, and reports the rewind result for the other seven                        cases realized in both arms, which depend on each policy’s
as an observation. The step-budget check of Sec. F.1, which                         Base trajectory and on checks that reject far more physical
brings every residual except UniVLA’s within 1.8 points                             than perceptual cases (Sec. E.1), so they are conditional on
of zero, is post hoc and does not change any verdict. For                           realization rather than a pure causal isolation of onset time.
H2, the pooled physical ∆timing is −0.6 [−2.2, +0.9]. Its                           Comparisons between phases and between positions differ in
point estimate lies inside ±1 point, which the plan reports                         task mix. The rewind decomposition and the analyses of the
as no detectable physical timing effect; the interval does not                      next-instruction cost, hazard, position and behaviour cover
establish equivalence within ±1 point. Without 3D Diffuser                          all ten policies on Max-A, but the sweeps over strength and
Actor it is −0.1 [−1.7, +1.4], and on the union −1.0 [−2.4,                         onset phase, the decomposition for physical changes and the
+0.3], just outside the band before rounding (−1.01). No                            disagreement gate cover three policies (one for the gate) on
single policy has a physical interval that excludes zero. H6                        sets outside Max-A and are exploratory, as are the revised-
holds for all ten policies after Holm correction, with costs                        instruction and null-control cases, which run on Lite. The
from −16.8 to −5.0 points. Any change to these tests after                          policies differ in training data, scale and serving protocol, so
the first Max result is dated, and results are reported under                       family comparisons describe released checkpoints. We eval-
both versions. Two analyses depart from the plan without                            uate one training seed per policy on Max-A; MoDE’s three
replacing a confirmatory test: the reporting script described                       released seeds also run Lite. No policy is run on all 7,828


                                                                            33
cases: the confirmatory results use Max-A, and the rest of
Max is released for future evaluation. A human audit of 400
realized FLOWER cases from Max-A, drawn mostly from
the physical changes most likely to block a task, judged
398 feasible and none infeasible from the state just after
the change (feasible share 100%, 95% interval 99.0–100%,
over the 398 definite judgments); two cases were unclear
because CALVIN’s instructions do not say what contact be-
tween objects is allowed (Sec. B.5). The audit covers one
policy’s onset states and cases already accepted by the auto-
mated checks, and the annotator saw both cameras, whereas
UniVLA and OpenVLA-OFT see only the static one. The
held-out cases share no case with Lite, but 204 of their 385
chains also carry Lite cases; on the other 181, the difference
between channels is smaller, with an interval still above zero
(Sec. C.2).
L.3. Learning and evaluating responses to change
The results suggest testing a selective response: keep the
progress made before the change through a corrupted view,
and drop it when the world has really moved. A gate that
conditions on whether a change is task-relevant, rather than
on raw disagreement, is the natural next method, evaluated
against the oracle flush and rewind arms measured here.
Training on generated trajectories with changes, as scene
editing already does for static distractors [28], compound
and recurrent changes, and transfer to real robots remain
open.

L.4. Compute and release
All runs use NVIDIA L4 GPUs on Google Colab. We will
release the cases, the onset calibration, the policy adapters,
the runner, the per-case results and the analysis code.




                                                                 34
