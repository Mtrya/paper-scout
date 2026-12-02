                                                      PoolBot: A Humanoid Robot for Playing Complete Racks of Pool

                                                                          Haotian Meng Ting Huang Mingju Gao Hao Tang†
                                                                              School of Computer Science, Peking University
                                                                                     †
                                                                                         Corresponding author: bjdxtanghao@gmail.com.
arXiv:2612.01696v1 [cs.RO] 1 Dec 2026




                                        Figure 1. PoolBot plays a complete game. A Unitree G1 humanoid with a cue mounted on its right forearm walks between strikes and
                                        pots all eight object balls in nine strikes. Seven of its eight called pots go in, and the safety shot at strike 7 also pots a ball. (a) The whole
                                        game. Numbered discs on the floor mark the robot’s stance at each strike, and the orange line is the pelvis path, light to dark over time.
                                        Each ball’s path on the cloth is drawn in its colour. The cue ball is drawn where it lay at each strike, numbered by strike and faded for
                                        strikes 2–9. The robot is drawn solid at strike 1 and faded at strikes 2, 5, 6 and 8. (b) Strike 1, a called pot of ball 4: the backswing (faded),
                                        the robot at contact, and the cue ball and ball 4 until ball 4 drops into the pocket, fainter at earlier times. Both panels are composited from
                                        frames rendered offline from the recorded simulation states; the clamp that joins the cue to the forearm is drawn by the renderer.

                                                                    Abstract                                        policy, trained as an RL residual on a scripted stroke, exe-
                                                                                                                    cutes the commanded launch with a forearm-mounted cue.
                                        Humanoid robots have made rapid progress in locomotion                      On a simulated Unitree G1, the striking policy achieves
                                        and whole-body control, but still struggle with tasks that                  median launch errors of 0.10◦ in direction and 5 mm/s in
                                        combine moving around a scene with precise tool use. Pool                   speed, and the full system clears all eight object balls in
                                        is one such task: a small error in the cue ball’s launch direc-             79.1% of 512 held-out random layouts. To our knowledge,
                                        tion makes the object ball miss the pocket, and before each                 this is the first system in which a humanoid robot plays com-
                                        shot the robot must walk to a spot from which it can strike                 plete games of pool, walking between shots. Code.
                                        without the cue touching the table or other balls. To address
                                        these challenges, we present PoolBot, a hierarchical frame-
                                        work that integrates an execution-aware shot planner with                   1. Introduction
                                        reinforcement learning (RL) policies for walking and strik-
                                        ing. The planner determines the next shot, specified by the                 Humanoid robots have made fast progress in learned lo-
                                        launch direction and speed of the cue ball, together with                   comotion [34], general motion tracking [4, 22, 41] and
                                        the base pose from which the robot plays it. It keeps only                  whole-body teleoperation [14], and they now play table ten-
                                        shots that pass a kinematic feasibility check and ranks them                nis [17, 32, 38], badminton [3, 23] and soccer [13, 44]. In
                                        by Monte Carlo simulation under launch errors larger than                   these sports, the hard part is reaching the ball in time, and a
                                        those of the striking policy. A goal-conditioned walking pol-               moderate error in the return direction is tolerated.
                                        icy moves the robot to the planned base pose, and a striking                   Pool is the opposite. The ball lies still and the player
has time to walk around the table and aim, but the shot             it is the first system in which a humanoid robot plays com-
must be precise. For a humanoid, this raises three chal-            plete games of pool, walking between shots.
lenges. (a) Precision from a floating base. Even a small          • We train the striking policy as a residual on a scripted
error in the cue ball’s launch direction can send the object        stroke, which makes a reward on the cue ball’s launch
ball wide of the pocket. A humanoid must strike this ac-            learnable. The policy launches the cue ball with median
curately while keeping its balance on two legs. (b) Tightly         errors of 0.10◦ in direction and 5 mm/s in speed over
constrained strokes. The cue must pass over the rails with-         0.2–0.8 m/s. In ablations, a policy trained without the
out touching the table surface or any ball other than the cue       scripted stroke never learns to strike, and removing the
ball. When the cue ball lies near a cushion or another ball,        feed-forward torques of the script lowers the precision on
these limits rule out many cue angles and standing spots.           every seed.
As each shot changes the ball layout, the robot must choose       • The robot clears all eight object balls in 79.1% of 512
a feasible shot and a suitable stance repeatedly to clear all       held-out random layouts. Against ideal launches it loses
eight object balls. (c) Reward design for learning to strike        14 points, and its launch errors explain almost none of
from scratch. When the stroke is trained with reinforcement         this gap.
learning (RL), the reward should score its outcome, that is,
the direction and speed of the cue ball after it is struck. To    2. Related Work
produce this outcome, the robot must raise the cue, bring it
down next to the ball, aim, draw it back and push it forward,     Robotic and computational billiards. Pool-playing robots
ending with the cue tip hitting the cue ball accurately. Early    have been built on gantry platforms with overhead cam-
in training, the policy seldom completes this sequence and        eras [12] and as dual-arm robots on a wheeled base [27–
so receives little reward. Meanwhile, the cue moves close         29]. Computational billiards studies shot selection under
to the table, where a small error is enough for it to touch the   execution noise with physics simulators [2, 21], and Fragki-
table surface or move the cue ball, and both are penalized.       adaki et al. [11] learned to predict billiard-ball motion from
As a result, the policy learns to keep the cue away from the      images. Our planner follows this line and scores shots by
ball.                                                             Monte Carlo simulation under a noise model, here set some-
                                                                  what larger than the errors of a learned humanoid striker.
    To address these challenges, we propose PoolBot, a hi-        Unlike these robots, which reach the table from a fixed or
erarchical framework that couples a model-based shot plan-        wheeled base, a legged humanoid must walk to every shot
ner with RL policies for whole-body control. At the high          and keep its balance while it strikes, so our planner also de-
level, the planner selects the next shot and the base pose        cides where the robot stands.
from which the robot plays it. At the low level, a goal-          Humanoid whole-body control and sports. Learning-
conditioned walking policy brings the robot to this pose,         based humanoid control builds on massively parallel sim-
and a striking policy executes the stroke. For (a), the strik-    ulation [25, 34] and motion imitation [30], and policies
ing policy is rewarded on the direction and speed of the cue      now track diverse human motions [4, 5, 14, 22, 41]. Ball
ball at launch, and the planner scores each candidate shot        sports have become a demanding test for such controllers.
by simulating it under launch errors larger than those of         HITTER [38] combines a model-based planner with an RL
the striking policy. For (b), the planner is execution-aware:     whole-body controller to play table tennis on a Unitree G1;
it keeps only shots whose stroke passes a kinematic check         PACE [17] and SMASH [32] learn whole-body table ten-
from a reachable base pose, including the clearance of the        nis end to end; humanoid badminton has been learned with
cue over the table edges and around the other balls. It re-       and without human motion [3, 23]; and learned soccer skills
checks the shot from the pose the robot actually reaches,         range from agile bipedal play [13] to G1 shooting [44].
replans after every shot, and plays a safety shot when no         Legged manipulators play badminton [24], and fixed-base
pot is likely to succeed. For (c), the striking policy learns     arms play table tennis [26] at an amateur human level [7, 8].
a residual [20, 37] on a scripted stroke that already brings      We follow HITTER’s split between a model-based planner
the cue to the ball and onto the shot line, so the launch re-     and a learned controller. Our task asks something differ-
ward is obtained from the start of training and RL only has       ent of the controller: precision and long sequences of shots
to correct the remaining error.                                   rather than fast reactions.
    We evaluate PoolBot on a simulated Unitree G1 hu-             Residual learning. Residual policy learning improves a
manoid that plays complete games from random layouts in           hand-designed controller with a learned correction [20, 37].
a single physics scene, without resets between shots. Our         In manipulation, residual policies have been trained on
contributions are:                                                top of classical controllers for industrial insertion [35], of
• We propose PoolBot, a hierarchical framework that inte-         movement primitives learned from demonstration [9] and
   grates an execution-aware shot planner with RL policies        of behaviour-cloned policies for precise assembly [1]. Toss-
   for whole-body walking and striking. To our knowledge,         ingBot [42] learns a residual on the release velocity of a bal-
Figure 2. System overview. (a) The execution-aware planner lists pots and safety shots, keeps those the robot can play from a reachable
stance, and picks the best under simulated launch errors; the top view, to scale, shows a planned pot. Planner outputs are orange and
simulator states green. (b) The walking policy brings the robot to the base target. (c) The striking policy adds an RL residual to a scripted
stroke, while the legs follow a frozen walking policy with a small residual. (d) The simulated scene, with a side view of the cue path at
contact.
listic throwing controller, and in legged locomotion a policy            when it is within 2 cm and 2◦ of the target and has remained
can modulate and correct a trajectory generator [19]. On hu-             nearly still for 1 s. The shot is then checked again from
manoids, residual policies adapt a general motion tracker to             the actual pelvis pose and is either passed to the striking
object interaction [43] and keep a tray level while a walk-              policy or returned to the planner. In the strike phase, the
ing controller moves the robot [18], and ASAP [16] learns                striking policy plays a single stroke and returns the robot to
a residual action model to align simulated with real-world               its standing posture. A game ends once all eight object balls
dynamics. We apply residual learning to a whole-body                     are potted. It ends early if the robot scratches by pocketing
stroke built from inverse kinematics and a minimum-jerk                  the cue ball or sending it off the table, if the planner finds
profile [10].                                                            no playable shot, or if the robot falls. We also stop a game
                                                                         after 40 strikes, 480 s, or three consecutive replans.
3. Methodology
                                                                         3.2. Execution-Aware Shot Planner
3.1. System Overview
                                                                         The planner runs whenever the balls come to rest. It reads
PoolBot combines a model-based shot planner with two                     the ball positions from the simulator, as perception is out-
learned policies, one for walking and one for striking                   side the scope of this work, and returns a base target to-
(Fig. 2). We simulate a Unitree G1 humanoid with 29 ac-                  gether with a shot: either a pot, which calls an object ball
tuated joints [39] in Isaac Lab [25], with PhysX stepping at             and a pocket, or a safety shot, which does not try to pot a
200 Hz. Both policies run at 50 Hz and output joint position             ball and is played when no pot is good enough.
targets that are tracked by PD controllers. We mount a rigid
cue, 1.45 m long with a 9 mm radius, on the right forearm,               3.2.1. Candidate Shots
7.4 cm off the forearm axis. The cue is positioned by seven              For every pair of object ball and pocket, the planner places
joints: the three waist joints, the three shoulder joints and            the ghost ball, the cue ball’s position at contact, 2R behind
the elbow. We refer to these joints as the chain.                        the object ball on the line from the centre of the pocket
   During a game, the robot cycles through a stand phase,                mouth through the object ball, where R is the ball radius.
a walk phase and a strike phase. In the stand phase, the                 The pair becomes a candidate if the cut angle between the
walking policy keeps the robot standing still. Once all balls            cue ball’s path to the ghost ball and the object ball’s path to
have come to rest, the planner selects a shot together with a            the pocket is at most 75◦ , nothing blocks either path, the ob-
base target, the pelvis position and heading from which the              ject ball can reach the pocket, and the cue can pass over the
shot is to be played. In the walk phase, the walking policy              rail behind the cue ball at an elevation of at most 15◦ , within
moves the robot to the base target. The robot has arrived                the striker’s range of 7–25◦ . The lowest cue elevation above
the cloth that clears the rail by m = 1 cm is                         then plays the stroke from where the robot stands. The
                                                                      walking policy is rewarded for arriving far more precisely
                             hrail − R + rcue + m
            emin = arctan                         ,            (1)    than the 2 cm and 2◦ arrival check requires. The strik-
                                     d−R                              ing policy is trained from the states in which the walking
where hrail is the rail height, rcue the cue radius and d the         policy actually arrives. Both policies are trained in Isaac
distance from the cue ball’s centre to that cushion.                  Lab [25] with PPO [36], and their critics receive noise-free
   The planner also keeps only the shots that the robot can           and privileged observations, as in asymmetric actor-critic
play. It places base targets so that the cue ball lies 1.04–          training [31]. Actors and critics are MLPs with hidden lay-
1.22 m ahead of the pelvis and 0.14–0.35 m to its right, with         ers of 512, 256 and 128 units.
the launch direction within ±8◦ of the heading, a little in-          3.3.1. Walking Policy
side the range the striker was trained on. It tries up to six
                                                                      Task. The walking policy controls the 12 leg joints and the
base targets per shot and keeps the shot if one of them passes
                                                                      3 waist joints. The arms carry the cue and are held at a
the striker’s kinematic check (Sec. 3.3.2).
                                                                      fixed posture. As in goal-reaching locomotion [15, 33], the
3.2.2. Scoring Under the Striker’s Errors                             policy is given a target pose to walk to. Since the table often
The planner prefers shots that still succeed when the stroke          lies between the robot and the target, the policy follows the
is slightly off. It scores each candidate by the fraction of 64       shortest path around the table and always heads for a point
simulated shots that succeed, each with a small random er-            0.8 m ahead on that path, as in pure pursuit [6]. The velocity
ror added to the commanded launch. A shot succeeds when               command slows down as the robot nears the target. The
the cue ball hits the called ball first, the called ball is potted,   actor observes its proprioceptive state, the lookahead point,
and the cue ball stops on the table at least 4 cm from every          the target heading, the velocity command and a gait phase
cushion. The last condition keeps the next stroke playable:           over five frames.
from a cue ball close to a cushion, the cue must rise steeply         Reward. The main terms reward reaching the target pose.
to pass over the rail, and many stroke directions are ruled           With d the remaining distance along the route and ε the
out. The direction error is Gaussian with standard devia-             heading error, the arrival reward is
tion 0.6◦ and the speed error with 0.02 m/s. Both are larger                    3
                                                                                X             d                    4
                                                                                                                     X               ε 
than those of the final striking policy, which leaves a safety         rarr =         wk κk         + 1[d < 0.5 m]         wk′ κk           ,
margin.                                                                                       σk                                     σk′
                                                                                k=1                                  k=1
    Only the six candidates ranked highest by a closed-                                                                              (2)
form pot probability (supplementary Sec. B.1) are simu-               where κ1 (x) = 1/(1+x2 ), κk (x) = 1−tanh |x| for k > 1,
lated. Each is simulated at three launch speeds of the cue            σ1 > σ2 > σ3 and σ1′ > · · · > σ4′ . The indicator 1[·] is
ball, 0.3, 0.4 and 0.5 m/s, which is the speed the striker is         1 when its condition holds and 0 otherwise, so the heading
commanded to give the cue ball, and the planner keeps the             terms count only within 0.5 m of the target. The first dis-
speed with the highest score. All candidates and speeds use           tance term decays slowly and guides the robot from across
the same 64 errors, so their scores can be compared directly.         the table. Unlike a Gaussian, a tanh kernel keeps a slope
The best candidate and speed are scored again with 128 er-            of 1/σ down to zero error, so the terms with the smallest σ
rors and played unless the score is below 0.4 (Sec. 3.2.3).           still reward the last millimetre and the last tenth of a degree,
                                                                      well inside the arrival check. Close to the target, the policy
3.2.3. Safety Shots                                                   is also rewarded for standing still in its nominal posture. We
When no pot is good enough, the planner plays a safety                keep these standing terms positive, because as penalties they
shot, which passes the same kinematic check as a pot. It              made standing near the target cost more than staying away
prefers shots in which the cue ball meets an object ball first        from it. The other terms are standard velocity-tracking, gait
and a ball then reaches a cushion or a pocket. Such a shot is         and smoothness terms [40], together with penalties for com-
accepted if it does so in at least 75% of the simulated shots         ing too close to the table. Supplementary Tab. S2 lists all
and neither pots the cue ball nor leaves it within 4 cm of a          terms, widths and weights. An episode ends when the robot
cushion. Among the accepted shots, those that leave a pot             falls or when a body other than the feet makes contact.
for the next turn come first. The planner also gives up a pot         Curriculum. We train the walking policy in stages, each
whose score is below 0.4 for such a shot that leaves a pot,           warm-started from the best checkpoint of the previous one.
but at most twice in a row.                                           Starting from walking to a target pose, the stages add the
                                                                      route around the table, then targets all around the table, and
3.3. Learning-Based Controllers                                       finally more targets close to the rails. Each stage begins
PoolBot uses two learned policies. The walking policy                 with 50 iterations that train only the critic, so that the actor is
brings the robot from wherever the last shot left it to the           not updated through a value function that has not yet learned
base target chosen by the planner, and the striking policy            the new reward terms. Within a stage, 55% of the episodes
start at a random position 0.6 to 2.0 m from the table with a       the cue ball leaves the cue:
random heading, which covers the states in which a stroke                              3                       3
                                                                                       X           2   2       X            2   2
can leave the robot during a game. The other episodes start                rlaunch =         ai e−eψ /σψ,i +         bi e−ev /σv,i ,   (3)
far from the target, near it or already at it, in 20%, 15%                             i=1                     i=1
and 10% of the episodes, so that every batch contains the
final approach and standing still. Episodes last 25 s. We           where eψ and ev are the azimuth and speed errors of the
randomize friction, torso mass and PD gains, and push the           launch, ai and bi are weights, σψ,1 > σψ,2 > σψ,3 and
robot every 4–6 s.                                                  σv,1 > σv,2 > σv,3 . As in the arrival reward of the walking
                                                                    policy, the widest kernel still changes when the azimuth er-
                                                                    ror is several degrees, and the narrowest keeps rising as the
3.3.2. Striking Policy                                              error shrinks to a fraction of a degree. This reward scores
                                                                    the launch itself, so the policy is free to move away from
The striking policy receives a shot as the launch azimuth           the script wherever that gives a better launch. Double hits,
ψ and speed v of the cue ball, together with the cue ball’s         moving the ball before contact and missing it are penalized.
position relative to the pelvis, and plays one stroke.              Body terms penalize foot slip, pelvis motion and unwanted
Scripted stroke. For each shot, a script produces chain tar-        contacts, and keep the actions smooth. A final bonus re-
gets along a fixed timeline. The robot brings the cue above         wards ending in a posture from which the walking policy
the ball, lowers it behind the ball and aims, draws it back,        can take over. An episode ends when the robot falls or
strikes and follows through, and then returns to its stand-         makes an unwanted contact.
ing posture. The whole stroke takes about 6.7 s. The cue is         Start states and curriculum. Each episode is one stroke.
tilted upward so that it passes over the rail, and tilted fur-      It starts from a state recorded at the end of a real walk of the
ther when it crosses the rail at an angle. We call this rail-       walking policy, so the striking policy trains on the arrival
aware elevation. The forward stroke follows a minimum-              errors, postures and leg states that it will meet in play. From
jerk profile [10], and the cue tip is fastest at contact, at the    each start state, we only use shots that pass the kinematic
speed that sends the cue ball off at the commanded speed            check, since the planner only sends such shots in play. All
v. While the cue is near the ball, the joint targets come           environments start training at the same moment, so their
from damped least-squares inverse kinematics of the cue tip         strokes would stay in step. We therefore delay the stroke in
and axis. The script also sends joint velocity targets and          each environment’s first episode by a random time of up to a
feed-forward torques that compensate for gravity and iner-          few seconds, so that each PPO batch covers all phases of the
tia. Before a shot is played, a kinematic check runs the            stroke. Three curriculum levels gradually widen the range
script through its key poses. The shot passes if the inverse        of cue-ball positions relative to the pelvis, launch azimuths
kinematics converges, the cue stays clear of the table, the         and launch speeds, up to ±10◦ and 0.2–0.8 m/s at the top
balls and the robot’s body, and the joints do not need to           level. Three quarters of the environments train at the current
move faster than a set limit at contact. The planner only           level and the rest at an easier one, so that the policy keeps
proposes shots that pass this check.                                what it learned earlier. The policy moves to the next level
                                                                    once half of its recent episodes at the current level hit the
Residual actions. The scripted stroke alone is not precise          ball within 1◦ and 0.05 m/s of the command.
enough. The PD controllers lag behind their targets, the            Two-stage training. We train with 4096 environments for
pelvis moves under the reaction of the arm, and a small error       3000 iterations per stage. The first stage is meant to ex-
in the cue’s direction at contact sends the ball noticeably off     plore from a stroke that already reaches the ball. It begins
line. The policy therefore adds a small residual to the chain       at the easiest level, with the last layer of the actor initialized
targets of the script, and another to the leg targets of a frozen   to zero, so the untrained policy adds no residual and plays
walking policy that keeps the robot standing in place. The          the scripted stroke exactly. The policy reached the top level
actor observes the robot’s recent motion, the tracking errors       within 250 iterations. By the end of this stage, most of the
of the joints and the cue, the cue ball relative to the cue tip,    remaining error in the launch direction came from the cue
the timing of the stroke and the command.                           tip moving sideways at contact. The second stage therefore
Reward. The reward has four parts, listed in supplementary          begins at the top level from the best first-stage checkpoint
Tab. S4. While the cue is near the ball, tracking terms re-         and adds a reward for a tip that moves straight along the shot
ward keeping the cue tip at its scripted position and the cue       line when it meets the ball. It also makes small changes to
pointing in its scripted direction. During the approach and         the scripted stroke and the table model, listed in the sup-
the return, they reward following the scripted joint angles         plementary material. We deploy the second-stage policy at
of the chain. Where the script is already right, they keep the      iteration 2500.
residual small, so the stroke stays close to one that passed        Switching between the policies. When the striking policy
the kinematic check. The launch reward is given once, when          takes over, it controls the waist and the right arm and adds
a small residual to the legs, which stay under the frozen          Table 1. Striking policy on the 4096 test start states, averaged over
walking policy, now commanded to hold the robot where              three evaluations at iterations 2.8–3k of stage 1 and 2.4–2.6k of
it stopped. This is the same leg controller the striker was        stage 2. Valid: one clean hit within 9 mm of the ball centre. ≤1◦ :
                                                                   valid hits with |eψ | ≤ 1◦ and |ev | ≤ 0.05 m/s whose episode did
trained with. The only setting that changes on the robot is
                                                                   not end early. Errors are over valid hits. Ended: episodes ended
the gains of the waist roll and pitch joints, which switch         early by a fall or an unwanted contact. Upper body: residual on
from the walking policy’s values to the striker’s. The striker     the waist and arm joints; +legs: also on the leg joints. † Deployed.
acts deterministically on noise-free observations. Because
                                                                                                 Valid ≤1◦      |eψ | (◦ )      |ev |      Ended
the walking policy keeps running through the stroke, its ob-         Policy              Iter.
                                                                                                 (%)     (%) med. p90 (mm/s)                (%)
servation history is up to date when it takes back control, so
neither policy sees a sudden change in its inputs.                   Scripted only       0       11.0    1.5   1.27 3.58        20.5       70.75
                                                                     Stage 1, upper body 3k      98.3   95.5   0.11      0.33   4.3         0.37
4. Experiments                                                       Stage 1, +legs      3k      98.0   95.1   0.12      0.39   5.6         0.24
                                                                     Stage 2, upper body +2.5k   97.8   96.1   0.11      0.31   4.1         0.12
We test each policy on its own, then let the full system play        Stage 2, +legs†     +2.5k   98.5   96.6   0.10      0.31   5.2         0.11
complete games, remove parts of the planner one at a time,         Table 2. Training design of the striking policy. Each version is
and trace where the remaining games are lost.                      trained from scratch in one stage. Values average the last three
                                                                   evaluations (iterations 3.8–4k) over seeds, with the range over
4.1. Experimental Setup
                                                                   seeds in brackets. ≤0.5◦ : valid hits within 0.5◦ and 0.03 m/s
Games. Each game starts from a random layout. The cue              whose episode did not end early. Top level: seeds that reached
ball and the eight object balls are placed uniformly on the        the widest range of shots, and when. Other columns as in Tab. 1.
cloth, at least 5 mm apart and from the cushions and pock-                               Valid ≤1◦         ≤0.5◦          Ended            Top
ets, and the robot starts 0.6–2.0 m from the table’s outer rails   Version (seeds)        (%) (%)           (%)            (%)            level
with a random heading. We simplify the rules of 8-ball.            Ours (4)              98.1 96.5 94.0 [93.3, 95.0] 0.13               4/4, 0.25k
There is no break shot, and the object balls may be pot-           w/o feed-forward (4) 72.7 54.3       37.9 [0, 54.4]     14.6 3/4, 2.25–2.5k
ted in any order. A scratch ends the game, since the robot         w/o scripted stroke (2) 0  0               0            5.6        0/2
cannot place the cue ball by hand; other fouls do not. We          w/o launch reward (2) 99.3 44.9 1.5 [1.3, 1.7]    0.07          2/2, 1.1–1.8k
developed the system on layouts 0–511, the development             Widest terms only (2) 98.6 96.7 84.0 [81.9, 86.1] 0.04            2/2, 0.3k
layouts, and report all game results on layouts 512–1023,
the held-out layouts, on which no model was trained and no         and median errors of 0.11–0.12◦ and 4–6 mm/s. The second
parameter was tuned.                                               stage removes most of the remaining failures and cuts early
Metrics. A game is cleared when the robot pots all eight ob-       endings from 0.24–0.37% to 0.11–0.12%. The leg residual
ject balls without potting the cue ball. We report the clear       does not change the precision. Slow strokes are less precise
rate, the share of games cleared. In each ablation, we re-         in direction, with a median error of 0.20◦ at 0.2–0.3 m/s
move or change one part of PoolBot and let both versions           against 0.08◦ at 0.7–0.8 m/s, while the median speed er-
play the same 512 layouts with the same trained policies.          ror stays at 4–6 mm/s in every speed range (supplementary
We report the change in clear rate with a 95% interval ob-         Fig. S3). This precision carries over to complete games: of
tained by resampling the layouts (supplementary Sec. C.3).         the 3438 pot attempts on the held-out layouts, 97.1% were
Policy evaluation. We test the striking policy on 4096 start       valid hits, with median errors of 0.12◦ and 5.5 mm/s.
states that were not used in training. Each pairs a robot
pose recorded at the end of a walk with a shot from the full
                                                                   4.3. Training Design of the Striking Policy
training range, and the policy plays one stroke from each,         Setup. We retrain the striking policy from scratch in one
without exploration noise and with exact observations from         stage with the stage-2 task and change one thing at a time.
the simulator. A hit is valid if the cue touches the cue ball      Each run starts at the easiest of the three curriculum lev-
once without staying on it, and the cue’s centre line passes       els of Sec. 3.3.2, and moves up a level once half of its last
within 9 mm of the ball’s centre. For valid hits, eψ and ev        2048 episodes at the current level launch the cue ball within
are the errors in launch direction and speed against the com-      1◦ and 0.05 m/s of the command. The top level covers the
mand. We test the walking policy in the same way on 4096           full range of shots, up to ±10◦ and 0.2–0.8 m/s. Without
walks.                                                             feed-forward, the script sends only its joint position tar-
                                                                   gets. Without the scripted stroke, the reward and obser-
4.2. Striking Policy                                               vations stay the same, but the script sends no targets: the
Precision. The scripted stroke alone produces a valid hit in       policy’s output is added to the standing posture to give the
only 11.0% of strokes (Tab. 1), and 70.8% of its episodes          waist and arm targets, scaled ten times larger than our resid-
end early, mostly because the cue touches something other          ual so that it can reach every pose of the scripted stroke.
than the cue ball. The first stage ends with 98% valid hits        Without launch reward, Eq. (3) is dropped. With the widest
                1.0                                                  Table 3. Arrival reward of the walking policy. The first stage of
                                                                     the walking policy is retrained with the same seed and only Eq. (2)
within 1° and


                          Ours
  0.05 m/s


                          w/o feed-forward
                                                                     changed, and evaluated at iterations 2.5k, 2.75k and 3k. Arrived:
                0.5       w/o scripted stroke                        episodes that pass the arrival check. Position and heading: median
                                                                     final errors.
                                                                                                              Arrived      Position   Heading
                0.0                                                             Reward                         (%)          (mm)        (◦ )
                L2                                                              Ours                           99.7         1.11        0.107
training
  level




                L1                                                              Widest terms only              0.04         25.1         5.66
                                                                                Gaussian narrow terms          99.8         2.00        0.147
                L0
                      0   1000       2000        3000       4000     Table 4. Full games on the 512 held-out layouts. Cleared: share
                                 PPO iteration                       of games cleared. Scratch: games that ended with the cue ball
Figure 3. Learning curves of the training-design versions, one       pocketed or off the table. ∆: clear rate minus that of PoolBot on
line per seed. Top: held-out strokes that are valid hits within 1◦   the same layouts, with 95% interval. Bottom: the planner plays
and 0.05 m/s without termination (evaluated every 100 iterations).   without the robot; each planned launch is set on the cue ball di-
Bottom: curriculum level during training, slightly offset per ver-   rectly.
sion.                                                                    Method                   Cleared (%)      Scratch            ∆ (points)
                                                                         PoolBot (full)               79.1            99                    –
terms only, each launch error keeps only its widest term in
Eq. (3), weighted by the sum of all three, so that a perfect             w/o kinematic check          55.7            79       −23.4 [−28.7, −18.0]
                                                                         w/o 4 cm clearancea          64.8            161      −14.3 [−19.7, −8.8]
launch earns the same reward.
                                                                         w/o rail-aware elev.         67.2            140      −11.9 [−17.4, −6.6]
The scripted stroke makes the launch reward reachable.                   Scored w/o errors            78.7             97        −0.4 [−5.5, 4.5]
With our recipe, all four seeds reach the top level within               Ideal launch                 93.2            26           +14.1 [10.0, 18.2]
250 iterations and end as precise as the deployed two-stage                + robot’s errorsb          92.6            31           +13.5 [9.4, 17.8]
policy (Tab. 2 and Fig. 3). Without the scripted stroke, the               + assumed errors           79.3            87           +0.2 [−4.7, 5.1]
policy never exceeds 0.2% valid hits. After its first swings         a
                                                                      Added after the first results of the other removals. b Except strokes played into a
into the table, it holds the cue tip a median of 24 cm be-           nearby cushion.
hind the ball. The launch reward is paid only at contact, so         walks stopped within 3.0 mm and 0.42◦ of the target. The
this policy never receives it, while keeping still avoids ev-        narrow tanh terms of Eq. (2) make this possible (Tab. 3).
ery penalty. The feed-forward torques then keep the stroke           With only the widest distance and heading terms, the robot
where that reward is paid. Without them, the arm sags un-            stops several centimetres short and almost never passes the
der gravity, and after 500 iterations 99.5% of the strokes           arrival check. With a Gaussian in place of the tanh, it still
still end with the cue on the table. Three of four seeds learn       arrives, but its median position error nearly doubles.
to compensate, but reach the top level about ten times later
and end far less precise, with 6–15% of episodes ending              4.5. Full Games
early and launches 0.03–0.05 m/s too slow at 0.7–0.8 m/s.
                                                                     Main results. PoolBot clears 405 of the 512 held-out games
The fourth never leaves the easiest level.
                                                                     (79.1%) and pots 7.42 of the eight object balls per game
The launch reward moves the stroke off the script. With-             on average (Tab. 4). A cleared game takes a median of 15
out it, the tracking terms still teach a clean stroke with           strikes and 179 s of simulated time, with a walk before every
99.3% valid hits, but the policy keeps the script’s own bias,        strike. Of the 3438 pot attempts, 90.8% potted the called
launching 0.65–0.68◦ to the robot’s right and 3–7 cm/s too           ball without a scratch, and only three games ended in a fall.
slow on average, so only 1.5% of its strokes land within 0.5◦        Of the 107 games it does not clear, 99 end in a scratch,
and 0.03 m/s. The narrow terms supply the last fraction of           none after three replans in a row, and the other eight with
a degree. With the widest terms only, the policy is as good          no playable shot, at a limit or in a fall. Fig. 1 shows one
within 1◦ and 0.05 m/s (96.7% against 96.5%), but a mean             cleared game.
bias of 0.17–0.22◦ remains, and 9–12 points fewer strokes
                                                                     Planner components. Running the kinematic check during
land within 0.5◦ and 0.03 m/s than with our reward on the
                                                                     planning matters most. Without it, the shot is still checked
same seeds.
                                                                     once the robot arrives, but the planner now sends the robot
                                                                     to shots it cannot play: the check after arrival rejects 23.9%
4.4. Walking Policy
                                                                     of shots instead of 8.1%, 134 games end after three replans
Arrival. The walking policy arrives within 2 cm and 2◦               in a row, and 120 fewer games are cleared. The two rules
in 99.68% of the 4096 test walks, with median final errors           that keep the cue clear of the rails come next. When a pot
of 1.1 mm and 0.08◦ . In the held-out games, 8439 of the             no longer has to leave the cue ball 4 cm from every cushion,
8445 walks arrived within the time limit, and 99% of the             the cue ball more often stops against a cushion, where many
strokes cannot pass over the rail, and 73 fewer games are                         (a)                          (b)
cleared. Without rail-aware elevation (Sec. 3.3.2), the check                             out of
                                                                                  40    reach →




                                                                  cue elevation
rejects strokes that cross a nearby rail at an angle, so the




                                                                   needed (°)
robot more often has to play the cue ball into a cushion less                     30
than 8 cm away, 262 times instead of 177, and 61 fewer                            20
games are cleared.                                                                                 striker's
                                                                                  10                 range
   Scoring under launch errors leaves the clear rate un-
changed and makes the robot’s pots more reliable. When                             0
each candidate is scored by a single simulation of its                                  0    10    20     30
planned launch, with no error added, the planner clears                                 stroke angle θ (°)
78.7% of the games but picks harder pots: 82.0% of its 3686
                                                                  Figure 4. Strokes from a cue ball resting against a cushion. (a)
pot attempts go in without a scratch, against 90.8% of 3438
                                                                  The cue elevation that keeps the cue 15 mm above the rail, as a
for PoolBot. Since a missed ball is simply played again, this     function of the angle θ between the stroke and the cushion. (b)
costs strikes rather than games, and a cleared game takes a       The last stroke of a held-out game. The robot strikes the cue ball
median of 17 strikes instead of 15 (supplementary Tab. S7).       into the cushion at 60◦ , and the cue ball runs along the cushion
                                                                  into the middle pocket. The robot is shown at contact and the cue
4.6. Where Games Are Lost                                         ball every 10 cm along its path.
To separate execution from planning, we replay the held-out
layouts with the same planner but without the robot, setting
each planned launch directly on the cue ball (Tab. 4, bot-        the centre of the cue ball. Third, our game relaxes the rules
tom). With these ideal launches, the planner clears 93.2%         of 8-ball: there is no break shot, balls may be potted in
of the games, 14.1 points more than with the robot. The           any order, and cue-ball-only strokes are allowed as a last
robot’s launch errors explain little of this gap. We recorded     resort. Finally, about half of the uncleared games end on
the direction and speed errors of 7511 strokes that the robot     a cue ball frozen against a cushion; training the striker on
played on 512 other layouts and added one of them, drawn          such states, and using the planner’s simulations to propose
at random, to each ideal launch. The clear rate drops only        strokes rather than only to rank them, are natural next steps.
to 92.6%, three games fewer: more pots miss, but with no
opponent, a missed ball is simply played again.                   6. Conclusion
    Strokes that play the cue ball into a nearby cushion end
56 of the 107 games that PoolBot does not clear. Usually the      We presented PoolBot, to our knowledge the first system
cue ball rests against that cushion, and a stroke away from       with which a humanoid robot plays complete games of pool,
it has to rise steeply to clear the rail. It needs about 11◦ of   walking to every shot and striking with its whole body. Its
elevation at 5◦ off the cushion line and 20◦ at 10◦ , and be-     parts are built around one requirement, that every planned
yond 12.5◦ it needs more than the striker’s maximum of 25◦        shot be one the robot can actually play. The planner chooses
(Fig. 4a). Most strokes from such a cue ball are therefore        the stance and the shot together, keeps only strokes that
played into the cushion. The planner expects the cue ball to      pass the kinematic check, and scores them under launch
rebound, but the cue pins the ball against the cushion and        errors larger than the robot’s. The walking policy stops
the ball leaves along it, often into the next pocket (Fig. 4b).   within millimetres of its target, and the residual striking pol-
The robot loses the cue ball on 31% of these strokes and          icy launches the cue ball with median errors of 0.10◦ and
on 0.6% of all others. The error replay misses these losses       5 mm/s over 0.2–0.8 m/s. A simulated Unitree G1 clears
because it sets each launch directly on the cue ball, which       79.1% of 512 held-out games with no reset between shots.
then rebounds off the cushion. The planner’s assumed er-          We expect the same approach, a planner that reasons about
rors give a similar clear rate, 79.3%, only because they are      what the body can execute together with a residual policy
pessimistic on ordinary shots: 79.8% of called balls drop         on a scripted motion, to carry over to other tasks in which
under them, against 91% for the robot.                            a humanoid walks to a spot and then uses a tool with preci-
                                                                  sion.
5. Limitations and Future Work
                                                                  LLM Usage Statement
Several limitations remain. First, all results are in simula-
tion, and the planner reads the ball positions from the sim-      We used Claude Code to help write the code for our exper-
ulator; a real G1 will need to perceive the balls and its own     iments, run and analyze them, and to draft and edit parts
pose, and the striker must keep its precision on real hard-       of the manuscript. The authors directed the work, checked
ware. Second, the cue is mounted on the forearm rather            the results and the text, and take full responsibility for the
than held with a hand and a bridge, and the robot hits only       content of this paper.
References                                                               Andrea Huber, Nicole Hurley, Francesco Nori, Raia Hadsell,
                                                                         and Nicolas Heess. Learning agile soccer skills for a bipedal
 [1] Lars Ankile, Anthony Simeonov, Idan Shenfeld, Marcel                robot with deep reinforcement learning. Science Robotics, 9
     Torne, and Pulkit Agrawal. From imitation to refinement             (89):eadi8022, 2024. 1, 2
     – residual RL for precise assembly. In IEEE International
                                                                    [14] T. He, Z. Luo, X. He, W. Xiao, C. Zhang, W. Zhang, K. M.
     Conference on Robotics and Automation (ICRA), 2025. 2
                                                                         Kitani, C. Liu, and G. Shi. OmniH2O: Universal and dex-
 [2] Christopher Archibald, Alon Altman, Michael Greenspan,
                                                                         terous human-to-humanoid whole-body teleoperation and
     and Yoav Shoham. Computational pool: A new challenge for
                                                                         learning. In Proceedings of the 8th Conference on Robot
     game theory pragmatics. AI Magazine, 31(4):33–41, 2010.
                                                                         Learning (CoRL), pages 1516–1540, 2024. 1, 2
     2
                                                                    [15] Tairan He, Chong Zhang, Wenli Xiao, Guanqi He, Changliu
 [3] Yeke Chen, Shihao Dong, Xiaoyu Ji, Jingkai Sun, Zeren
                                                                         Liu, and Guanya Shi. Agile but safe: Learning collision-
     Luo, Liu Zhao, Jiahui Zhang, Wanyue Li, Ji Ma, Bowen Xu,
                                                                         free high-speed legged locomotion. In Robotics: Science
     Yimin Han, Xuanyi Li, Yudong Zhao, Liyun Li, and Peng
                                                                         and Systems (RSS), 2024. 4
     Lu. Learning human-like badminton skills for humanoid
     robots. arXiv preprint arXiv:2602.08370, 2026. 1, 2            [16] Tairan He, Jiawei Gao, Wenli Xiao, Yuanhang Zhang, Zi
                                                                         Wang, Jiashun Wang, Zhengyi Luo, Guanqi He, Nikhil
 [4] Z. Chen, M. Ji, X. Cheng, X. Peng, X. B. Peng, and X. Wang.
                                                                         Sobanbabu, Chaoyi Pan, Zeji Yi, Guannan Qu, Kris Kitani,
     GMT: General motion tracking for humanoid whole-body
                                                                         Jessica Hodgins, Linxi Fan, Yuke Zhu, Changliu Liu, and
     control. arXiv preprint arXiv:2506.14770, 2025. 1, 2
                                                                         Guanya Shi. ASAP: Aligning simulation and real-world
 [5] X. Cheng, Y. Ji, J. Chen, R. Yang, G. Yang, and X. Wang.
                                                                         physics for learning agile humanoid whole-body skills. In
     Expressive whole-body control for humanoid robots. In
                                                                         Robotics: Science and Systems (RSS), 2025. 3
     Robotics: Science and Systems (RSS), 2024. 2
                                                                    [17] Muqun Hu, Wenxi Chen, Wenjing Li, Falak Mandali, Zijian
 [6] R. Craig Coulter. Implementation of the pure pursuit path
                                                                         He, Renhong Zhang, Praveen Krisna, Katherine Christian,
     tracking algorithm. Technical Report CMU-RI-TR-92-01,
                                                                         Leo Benaharon, Dizhi Ma, Karthik Ramani, and Yan Gu.
     Carnegie Mellon University, Robotics Institute, 1992. 4
                                                                         PACE: Physics augmentation for coordinated end-to-end re-
 [7] D. B. D’Ambrosio, N. Jaitly, V. Sindhwani, K. Oslund, P.
                                                                         inforcement learning toward versatile humanoid table tennis.
     Xu, N. Lazic, A. Shankar, T. Ding, J. Abelian, E. Coumans,
                                                                         In IEEE International Conference on Robotics and Automa-
     et al. Robotic table tennis: A case study into a high speed
                                                                         tion (ICRA), pages 5597–5604, 2026. 1, 2
     learning system. In Robotics: Science and Systems (RSS),
     Daegu, Republic of Korea, 2023. 2                              [18] Anlun Huang, Zhenyu Wu, Soofiyan Atar, Yuheng Zhi, and
                                                                         Michael Yip. SteadyTray: Learning object balancing tasks in
 [8] D. B. D’Ambrosio, S. Abeyruwan, L. Graesser, A. Iscen,
                                                                         humanoid tray transport via residual reinforcement learning.
     H. B. Amor, A. Bewley, B. J. Reed, K. Reymann, L.
                                                                         In IEEE/RSJ International Conference on Intelligent Robots
     Takayama, Y. Tassa, et al. Achieving human level competi-
                                                                         and Systems (IROS), 2026. 3
     tive robot table tennis. In IEEE International Conference on
     Robotics and Automation (ICRA), pages 74–82, 2025. 2           [19] Atil Iscen, Ken Caluwaerts, Jie Tan, Tingnan Zhang, Er-
 [9] Todor Davchev, Kevin Sebastian Luck, Michael Burke,                 win Coumans, Vikas Sindhwani, and Vincent Vanhoucke.
     Franziska Meier, Stefan Schaal, and Subramanian Ra-                 Policies modulating trajectory generators. In Conference on
     mamoorthy. Residual learning from demonstration: Adapt-             Robot Learning (CoRL), pages 916–926, 2018. 3
     ing DMPs for contact-rich manipulation. IEEE Robotics and      [20] Tobias Johannink, Shikhar Bahl, Ashvin Nair, Jianlan Luo,
     Automation Letters, 7(2):4488–4495, 2022. 2                         Avinash Kumar, Matthias Loskyll, Juan Aparicio Ojea, Eu-
[10] Tamar Flash and Neville Hogan. The coordination of                  gen Solowjow, and Sergey Levine. Residual reinforcement
     arm movements: An experimentally confirmed mathemati-               learning for robot control. In IEEE International Confer-
     cal model. Journal of Neuroscience, 5(7):1688–1703, 1985.           ence on Robotics and Automation (ICRA), pages 6023–6029,
     3, 5                                                                2019. 2
[11] Katerina Fragkiadaki, Pulkit Agrawal, Sergey Levine, and       [21] Will Leckie and Michael Greenspan. An event-based pool
     Jitendra Malik. Learning visual predictive models of physics        physics simulator. In Advances in Computer Games (ACG
     for playing billiards. In International Conference on Learn-        2005), pages 247–262. Springer, Berlin, Heidelberg, 2006. 2
     ing Representations (ICLR), 2016. 2                            [22] Q. Liao, T. E. Truong, X. Huang, Y. Gao, G. Tevet, K.
[12] Michael Greenspan, Joseph Lam, Marc Godard, Imran Zaidi,            Sreenath, and C. K. Liu. BeyondMimic: From motion track-
     Sam Jordan, Will Leckie, Ken Anderson, and Donna Dupuis.            ing to versatile humanoid control via guided diffusion. Sci-
     Toward a competitive pool-playing robot. Computer, 41(1):           ence Robotics, 11(117):eadx8924, 2026. 1, 2
     46–53, 2008. 2                                                 [23] Chenhao Liu, Leyun Jiang, Ningyuan Tian, Yibo Wang,
[13] Tuomas Haarnoja, Ben Moran, Guy Lever, Sandy H.                     Jincheng Fu, Kairan Yao, and Xiaoyu Ren. Humanoid
     Huang, Dhruva Tirumala, Jan Humplik, Markus Wulfmeier,              whole-body badminton via an annealed reinforcement learn-
     Saran Tunyasuvunakool, Noah Y. Siegel, Roland Hafner,               ing curriculum. arXiv preprint arXiv:2511.11218, 2025. 1,
     Michael Bloesch, Kristian Hartikainen, Arunkumar Byra-              2
     van, Leonard Hasenclever, Yuval Tassa, Fereshteh Sadeghi,      [24] Y. Ma, A. Cramariuc, F. Farshidian, and M. Hutter. Learning
     Nathan Batchelor, Federico Casarini, Stefano Saliceti,              coordinated badminton skills for legged manipulators. Sci-
     Charles Game, Neil Sreendra, Kushal Patel, Marlon Gwira,            ence Robotics, 10(102):eadu3922, 2025. 2
[25] M. Mittal, C. Yu, Q. Yu, J. Liu, N. Rudin, D. Hoeller,         [38] Zhi Su, Bike Zhang, Nima Rahmanian, Yuman Gao, Qiayuan
     J. L. Yuan, R. Singh, Y. Guo, H. Mazhar, A. Mandlekar, B.           Liao, Caitlin Regan, Koushil Sreenath, and S. Shankar Sas-
     Babich, G. State, M. Hutter, and A. Garg. Orbit: A unified          try. HITTER: A HumanoId table TEnnis robot via hierarchi-
     simulation framework for interactive robot learning environ-        cal planning and learning. In IEEE International Conference
     ments. IEEE Robotics and Automation Letters, 8(6):3740–             on Robotics and Automation (ICRA), pages 15804–15811,
     3747, 2023. 2, 3, 4                                                 2026. 1, 2
[26] K. Mülling, J. Kober, O. Kroemer, and J. Peters. Learning      [39] Unitree Robotics. Unitree G1 humanoid robot. https:
     to select and generalize striking movements in robot table          //www.unitree.com/g1, 2025. 3
     tennis. The International Journal of Robotics Research, 32     [40] Unitree Robotics. unitree_rl_lab. https://github.
     (3):263–279, 2013. 2                                                com/unitreerobotics/unitree_rl_lab, 2025. 4
[27] Thomas Nierhoff, Omiros Kourakos, and Sandra Hirche.           [41] Y. Ze, Z. Chen, J. P. Araújo, Z.-a. Cao, X. B. Peng, J. Wu, and
     Playing pool with a dual-armed robot. In IEEE Inter-                C. K. Liu. TWIST: Teleoperated whole-body imitation sys-
     national Conference on Robotics and Automation (ICRA),              tem. In Proceedings of the 9th Conference on Robot Learn-
     pages 3445–3446, 2011. 2                                            ing (CoRL), pages 2143–2154, 2025. 1, 2
[28] Thomas Nierhoff, Kerstin Heunisch, and Sandra Hirche.          [42] Andy Zeng, Shuran Song, Johnny Lee, Alberto Rodriguez,
     Strategic play for a pool-playing robot. In IEEE Workshop           and Thomas Funkhouser. TossingBot: Learning to throw
     on Advanced Robotics and its Social Impacts (ARSO), pages           arbitrary objects with residual physics. IEEE Transactions
     72–78, 2012.                                                        on Robotics, 36(4):1307–1319, 2020. 2
[29] Thomas Nierhoff, Konrad Leibrandt, Tamara Lorenz, and          [43] Siheng Zhao, Yanjie Ze, Yue Wang, C. Karen Liu, Pieter
     Sandra Hirche. Robotic billiards: Understanding humans in           Abbeel, Guanya Shi, and Rocky Duan.                 ResMimic:
     order to counter them. IEEE Transactions on Cybernetics,            From general motion tracking to humanoid whole-body
     46(8):1889–1899, 2016. 2                                            loco-manipulation via residual learning. arXiv preprint
[30] X. B. Peng, P. Abbeel, S. Levine, and M. van de Panne.              arXiv:2510.05070, 2025. 3
     DeepMimic: Example-guided deep reinforcement learning          [44] Yichao Zhong, Yidan Lu, Yuhang Lu, Tianyang Tang,
     of physics-based character skills. ACM Transactions on              Haoguang Mai, Yixuan Pan, Tianyu Li, Li Chen, Jingbo
     Graphics, 37(4):1–14, 2018. 2                                       Wang, Zhongyu Li, Peng Lu, and Hongyang Li. RoboNaldo:
[31] L. Pinto, M. Andrychowicz, P. Welinder, W. Zaremba, and             Accurate, stable and powerful humanoid soccer shooting via
     P. Abbeel. Asymmetric actor critic for image-based robot            motion-guided curriculum reinforcement learning. In Con-
     learning. In Robotics: Science and Systems (RSS), 2018. 4           ference on Robot Learning (CoRL), 2026. 1, 2
[32] Junli Ren, Yinghui Li, Kai Zhang, Penglin Fu, Haoran Jiang,
     Yixuan Pan, Guangjun Zeng, Tao Huang, Weizhong Guo,
     Peng Lu, Tianyu Li, Jingbo Wang, Li Chen, Hongyang Li,
     and Ping Luo. SMASH: Mastering scalable whole-body
     skills for humanoid ping-pong with egocentric vision. IEEE
     Transactions on Robotics, 2026. 1, 2
[33] Nikita Rudin, David Hoeller, Marko Bjelonic, and Marco
     Hutter. Advanced skills by learning locomotion and local
     navigation end-to-end. In IEEE/RSJ International Confer-
     ence on Intelligent Robots and Systems (IROS), pages 2497–
     2503, 2022. 4
[34] Nikita Rudin, David Hoeller, Philipp Reist, and Marco Hut-
     ter. Learning to walk in minutes using massively parallel
     deep reinforcement learning. In Proceedings of the 5th Con-
     ference on Robot Learning (CoRL), pages 91–100, 2022. 1,
     2
[35] Gerrit Schoettler, Ashvin Nair, Jianlan Luo, Shikhar Bahl,
     Juan Aparicio Ojea, Eugen Solowjow, and Sergey Levine.
     Deep reinforcement learning for industrial insertion tasks
     with visual inputs and natural rewards. In IEEE/RSJ Interna-
     tional Conference on Intelligent Robots and Systems (IROS),
     pages 5548–5555, 2020. 2
[36] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O.
     Klimov. Proximal policy optimization algorithms. arXiv
     preprint arXiv:1707.06347, 2017. 4
[37] Tom Silver, Kelsey Allen, Josh Tenenbaum, and Leslie
     Kaelbling.     Residual policy learning.      arXiv preprint
     arXiv:1812.06298, 2018. 2
            PoolBot: A Humanoid Robot for Playing Complete Racks of Pool
                                               Supplementary Material
    This supplementary material follows the order of the                           Table S1. Planner parameters.
main paper. Sec. A describes the simulation. Sec. B gives              Parameter                                                Value
further details of the methodology in Sec. 3: the shot plan-           Ball model
ner (Sec. B.1), the walking policy and striking after an im-           Sliding / rolling deceleration             0.197 / 0.0525 m/s2
precise arrival (Sec. B.2), and the striking policy (Sec. B.3).        Ball–ball restitution                                     0.93
                                                                                                              5                2
                                                                       Cue ball after a hit rolls at            new velocity +   spin
Sec. C gives further details of the experiments in Sec. 4: the         Cushion: normal / tangential factor
                                                                                                              7                7
                                                                                                               0.536 − 0.156κ / 0.93
training-design ablation of the striking policy (Sec. C.1), the
                                                                       Candidates
full games (Sec. C.2), and our statistical protocol (Sec. C.3).        Maximum cut angle                                          75◦
                                                                       Max. elevation (Eq. (1)), margin m                   15◦ , 1 cm
                                                                       Cue ball ahead / right of pelvis (m)     1.04–1.22 / 0.14–0.35
                                                                       Launch direction about the heading                        ±8◦
                                                                       Base targets checked per shot                           up to 6
A. Simulation                                                          Pot speeds                                    0.3, 0.4, 0.5 m/s
                                                                       Safety-shot speeds                                    ≤0.5 m/s
Software and hardware. We use Isaac Lab 2.1.1 on Isaac                 Scoring
Sim 4.5, with GPU PhysX stepping at 200 Hz and four                    Azimuth noise σaz                                          0.6◦
physics steps per control step, and train with rsl_rl 2.3.3.           Edge hits pedge , deflection                 0.09, U (5◦ , 12◦ )
                                                                       Speed noise                                            0.02 m/s
Each policy trains on a single NVIDIA RTX 4090 or RTX                  MC shots, draws, re-scoring draws                    6, 64, 128
5090 GPU, and each evaluation job plays 128 games in par-              Cue ball left inside cushions by                           4 cm
allel on one GPU.                                                      Safety shots
                                                                       Minimum success rate                                       0.75
Robot and cue. The PD gains (stiffness in N m/rad, damp-               Defer a pot below / at most in a row                     0.4 / 2
ing in N m s/rad) are 200/5 for the waist, 40/10 for the arm
joints, and 100/2, 150/4 and 40/2 for the hip, knee and an-
kle joints. While walking, the waist roll and pitch joints        B. Methodology Details
use the walking policy’s gains (stiffness 40, effort limit
25 N m); when the striking policy takes over they switch          B.1. Execution-Aware Shot Planner
to the striker’s (200 and 50 N m). The cue is a separate rigid    Tab. S1 lists the planner’s parameters. We set the azimuth
body of 0.55 kg, attached by a fixed joint to the right fore-     spread and the edge-hit rate of the error model from the
arm, to which we add 0.12 kg for the mount. Collisions            launches of an earlier version of the striker (9–10% edge
between the robot’s own links are disabled; the cue collides      hits) and kept them for the final striker, whose errors are
with the table, the balls and every robot link except the fore-   several times smaller, so that the planner keeps a margin.
arm that carries it.                                              Every candidate, including safety shots, is checked with the
                                                                  striker’s kinematic check before it is scored.
Balls. All nine balls share one material: static and dynamic
friction 0.035 and 0.02, restitution 0.92 and angular damp-       B.2. Walking Policy
ing 0.02. Since PhysX has no rolling resistance, a rolling
ball on the cloth is slowed at 0.0525 m/s2 by updating its        Commands and observations. The policy outputs position
velocity at every physics step. A ball is at rest when it is      targets for the 12 leg and 3 waist joints, at 0.25 rad per unit
slower than 1 cm/s for 0.5 s.                                     action around the nominal pose. The far-field velocity law
                                                                  has a gain of 0.8 and limits of 0.6 m/s and 0.8 rad/s; the near-
Repeatability. PhysX runs with GPU dynamics and with-             field law limits the command to 0.4 m/s forward, 0.3 m/s
out enhanced determinism, so two runs of the same layouts         sideways and 0.6 rad/s, and the two are blended between 0.7
are not identical. In two development runs on layouts 0–          and 0.3 m from the target. The actor observes five stacked
383 whose planners made identical first decisions, the ball       frames (455 dimensions; the carrot is clipped to 2.5 m). The
states after the first strike agreed within 0.1 mm in all 383     critic additionally receives the root height, foot contacts and
games in which both played it, yet in 370 games the states        placement, and the distance, heading error, route length and
diverged later while the decisions were still identical (at a     table clearance (104 dimensions).
median of the third decision). We therefore treat the out-        Rewards, starts and randomization. Table S2 lists the
come of each game as random and compare versions with             reward terms. Episodes start holding at the target (within
paired tests over many layouts (Sec. C.3).                        3 cm and 3◦ ; probability 0.10), near it (3–50 cm; 0.15), far
Table S2. Rewards of the walking policy. Cauchy: 1/(1 + (e/σ)2 ); tanh: 1 − tanh(|e|/σ); see Sec. 3.3.1 for why both are used. d:
remaining route distance; ε: heading error; efeet : mean planar distance of the feet from the nominal stance; c: pelvis clearance to the outer
rails; dcue : distance from the cue to the table. Dense terms are multiplied by the control period (0.02 s); the termination penalty is paid
once.
                 Term                            Error or condition                                        σi                                     wi
                 Position                        d; Cauchy, tanh, tanh                                     0.5, 0.1, 0.02 m                 1, 1, 1.5
                 Heading                         ε if d < 0.5 m; Cauchy, tanh, tanh, tanh                  0.5, 0.2, 0.03, 0.005 rad       1, .5, 1, 1
                 Foot placement                  efeet if d < 0.2 m; tanh                                  0.03 m                                    1
                 Feet down∗                      fraction of feet in contact                                                                       0.5
                 Standing still∗                 exp(−(v            2
                                                          Pxy /σ1 ) − (ωz /σ2 ) )
                                                                                  2                        0.1 m/s, 0.3 rad/s                     0.5
                 Standing pose∗                  exp(− |q − qnom |/σ)                                      1 rad                                   0.5
                 Velocity tracking               exp(−∥vxy − vxy    cmd ∥2 /σ 2 )                          0.5 m/s                                   1
                 Yaw-rate tracking               exp(−(ωz − ωzcmd )2 /σ 2 )                                0.5 rad/s                              0.5
                 Gait                            feet matching  a 0.8 s two-phase clock (command > 0.1)                                            0.5
                                                 exp(− feet (z − 0.1 m)2 tanh(2∥vxy ∥)/0.05)
                                                          P
                 Foot clearance                                                                                                                      1
                 Alive                           not terminated                                                                                  0.15
                 Table keep-out                  ((0.2 m − c)+ /0.2 m)2                                                                           −5
                 Overspeed                       (∥vxy ∥ − 1.2 m/s)2+                                                                             −4
                 Cue margin                      min((0.02 m − dcue )+ /0.02 m, 1)                                                                −2
                 Termination                     fall, non-foot contact >10 N, or cue slip in the hand                                            −5
                 Vertical velocity               vz2                                                                                            −2
                 Roll and pitch rate             ∥ωxy ∥2                                                                                     −0.05
                 Tilt                            ∥gxy ∥2 (gravity in the pelvis frame)                                                          −5
                 Pelvis height                   (z − 0.78 m)2                                                                                 −10
                 Joint velocity                  ∥q̇∥2                                                                                      −10−3
                 Joint acceleration              ∥q̈∥2                                                                                 −2.5 × 10−7
                 Action rate                     ∥at − at−1 ∥2                                                                               −0.05
                 Joint limits                    distance beyond the soft limits                                                                −5
                                                                                                                                        −2 × 10−5
                                                 P
                 Energy                          P |τ q̇|
                 Waist, hip roll, hip yaw        P |q − qnom |                                                                         −1, −1, −0.5
                 Foot slip                           feet ∥vxy ∥ in contact                                                                    −0.2
                 Other contacts                  bodies other than the feet above 1 N                                                           −1
∗
    Paid only in the arrive zone, within 10 cm and 0.15 rad of the target.



from it (0.5–2.0 m; 0.20), or on a ring 0.6–2.0 m from the                                 0.4 points, and a turn of up to 5◦ never lowers it by more
table with a random heading (0.55). Targets are base targets                               than 0.1 point. The 95% intervals of all these changes in-
for random cue-ball positions 0.15–0.5 m from a cushion.                                   clude zero. Precision drops only when the robot is shifted
We randomize friction (0.3–1.0), torso mass (−1 to +3 kg)                                  by 5 cm, by 1.7 points, or by 1.2 points with a 5◦ turn added,
and PD gains (±10%), push the robot with velocity changes                                  and 0.8% of these strokes end in a fall. The walking policy
of 0.5 m/s every 4–6 s, and add observation noise.                                         stops within 3 mm and 0.42◦ in 99% of its walks, well in-
Training. We use 4096 environments, a discount of 0.99,                                    side these offsets. A displaced robot loses shots more than
an entropy coefficient of 0.01 and an initial action noise of                              precision: at 2 cm and 2◦ , a quarter of the shots fail the kine-
1.0. The policy was trained in four consecutive runs, each                                 matic check, mostly because the cue ball leaves the range
warm-started from the previous one, for 5250 iterations in                                 the striker was trained on, and the planner chooses again.
total; the frozen walking policy that the striker uses as its
leg base is the checkpoint after 4000 of these iterations.                                 B.3. Striking Policy
We evaluate checkpoints on 4096 walks without exploration                                  Scripted stroke. The timeline is: hold (0.2 s); joint-space
noise, pushes or observation noise, and deploy the best of                                 approach to a hover pose 5 cm above the address point
nine evaluated checkpoints of the last run; at the neighbour-                              (1.2 s); lowering to the address point (0.6 s); aiming (0.4 s);
ing checkpoints, the arrival rates were 99.46% and 99.15%,                                 backswing (0.5 s); pause (0.2 s); forward stroke and follow-
against 99.68% for the deployed checkpoint.                                                through; hold (0.3 s); lift (0.3 s); retreat along the line while
Striking after an imprecise arrival. Before the stroke, we                                 rising to 10 cm (0.4 s); joint-space return to the standing
shift the robot, turn it, or both, check the shot again from                               posture (1.0 s); and a still phase (0.8 s). The elevation is
the new pose, and replay the 4096 test strokes of the strik-                               e = max(emin + 1◦ , 7◦ ), at most 25◦ , where emin keeps
ing policy (Fig. S1). The arrival check lets the robot stop                                the bottom of the shaft 2 cm above the rail at the cushion
up to 2 cm and 2◦ from its target. With both offsets at this                               face. With rail-aware elevation, e is then raised in steps
limit, the share of strokes within 1◦ and 0.05 m/s falls by                                of 0.25◦ until the shaft’s 3D distance to the rail is at least
  (a) Change in strokes within 1° and 0.05 m/s                                 Table S3. Observations of the striking policy (per frame, with
                                                                               leg residuals).
           1                                                 exact
                                                             pose                    Observation                          Dim.   Actor   Critic
           0
points




         −1                                                                          Base linear and angular velocity       6     ✓       ✓
         −2                                                                          Projected gravity                      3     ✓       ✓
         −3                                                                          Chain error q − q ∗ , q̇, q̇ ∗        21     ✓       ✓
                                                                                     Chain reference offset q ∗ − qhome     7     ✓       ✓
                                                                                     Leg error q − qW and leg velocity     24     ✓       ✓
  (b) Shots that still pass the kinematic check                                      Tip target error (yaw frame)           3     ✓       ✓
                                                        exact pose                   Cue axis × shot line                  3      ✓       ✓
         100               88
                                                  81                 76              Line velocity − tip velocity          3      ✓       ✓
                                  70
                                                        54                           Cue ball − tip                        3      ✓       ✓
                                                                          47
%




          50                                                                         Stroke phase (one-hot)                13     ✓       ✓
                                                                                     Time to contact, time to end           2     ✓       ✓
                                                                                     Commanded speed v                     1      ✓       ✓
           0
               0.5     1   2      5    0.5    1   2     5            2    5          Shot direction                         3     ✓       ✓
                                                                                     Previous action                       19     ✓       ✓
                     shift (cm)              turn (°)           shift + turn
                                                                                     Cue-ball velocity                     3      –       ✓
                     offsets the arrival check allows (up to 2 cm and 2°)
                                                                                     Launched and first-contact flags      2      –       ✓
Figure S1. Striking after an imprecise arrival. Before the                           Foot slip, pelvis drift               4      –       ✓
stroke, the robot is shifted by 0.5–5 cm, turned by 0.5–5◦ , or both.                Pelvis height offset                  1      –       ✓
(a) Change in the share of the 4096 test strokes that land within 1◦                 Foot contacts                         2      –       ✓
and 0.05 m/s, against the same strokes from the exact pose, with                     Curriculum level                      1      –       ✓
                                                                                     Tip height above the rail             1      –       ✓
95% intervals. (b) Share of shots that still pass the kinematic check
from the displaced pose; all of them pass from the exact pose.                       Total per frame                             111      125



15.5 mm. The forward stroke covers twice the backswing                         more than 100 N, the cue’s mount drifts by more than 2 mm,
distance sb = max(0.24 s · vc , 0.06 m), where vc is the                       or any body other than the feet receives more than 10 N (for
tip speed at contact, so that it lasts 1.875 sb /vc ; the follow-              the cue, excluding its contact with the cue ball).
through is the decelerating half of a 0.25 s profile. The in-                  Curriculum and randomization. At the top curriculum
verse kinematics uses a damping of 10−5 and a null-space                       level, 12,178 of 24,402 sampled training shots and 4,086 of
gain of 0.1, and the feed-forward torque is capped at 60%                      8,134 evaluation shots pass the kinematic check. A level is
of each joint’s limit.                                                         promoted when half of 2048 episodes are valid hits within
Kinematic check. At the key poses of the timeline, a shot                      1◦ and 0.05 m/s without a termination. We randomize fric-
passes when the inverse kinematics error is below 0.2 mm                       tion (0.3–1.0), torso mass (−1 to +3 kg) and leg PD gains
and 0.05◦ ; the cue clears the rails by 1.5 cm, the cloth by                   (±10%), add observation noise and do not push the robot.
1.2 cm and the cue ball before contact by 1 cm; the cue                        The episode clocks are desynchronized by up to 4 s at the
clears the torso and right upper arm by 2 cm (cylinder ap-                     first reset.
proximations); the joint-space approach and return clear the                   Training. Each stage runs 3000 iterations of 24 steps in
table by 1 cm; and the joint speed needed at contact is at                     4096 environments, with a learning rate of 3×10−4 adapted
most 4 rad/s.                                                                  to a KL target of 0.01, a discount of 0.995, GAE λ = 0.95,
Actions and observations. Actions are clipped to ±4. The                       clipping at 0.2, an entropy coefficient of 0.002, 5 epochs
upper-body-only version leaves the legs to the frozen walk-                    of 4 mini-batches and an initial action noise of 0.3. A 25-
ing policy. Tab. S3 lists the observations: the actor receives                 iteration warm-up trains only the critic (learning rate 10−3 ).
the last three frames with noise (333 dimensions with leg                      With leg residuals, stage 1 took 6.9 h on an RTX 4090 and
residuals, 297 without), and the critic the current noise-free                 stage 2 4.0 h on an RTX 5090, including evaluation jobs that
frame and privileged terms (125 and 113 dimensions).                           shared the GPUs.
Rewards and terminations. Tab. S4 lists the reward terms.                      Changes in stage 2. Besides the straight-stroke reward,
An edge hit is a contact at which the cue’s centre line passes                 stage 2 changes three things. The lowest cue elevation rises
more than 9 mm from the ball centre. The exit bonus re-                        from 4◦ to 7◦ : in stage 1, strokes at 4–7◦ ended with the
quires the chain to be within 0.05 rad of its starting posture                 cue on the cloth or a rail more often than strokes at 7–10◦ .
and slower than 0.2 rad/s, the cue tip 2 cm above the rail,                    The retreat after the stroke ends 10 cm instead of 5 cm above
the feet within 2 cm and the pelvis within 3 cm of where                       the address point, and the kinematic check covers the return
they started, and the pelvis slower than 5 cm/s. An episode                    from there. The cloth is modelled with the same collision
terminates when the pelvis drops below 0.55 m, the upright-                    shapes as in the full games.
ness falls below 0.65, the pelvis, torso or a knee receives                    Checkpoint selection. Every 100 iterations, we run the
Table S4. Rewards of the striking policy. Kernel terms pay i wi exp(−e2 /σi2 ); dense terms are multiplied by the control period
                                                                 P
(0.02 s). Launch terms are paid once and multiplied by 0.3 for an edge hit.
                            Term                 Error or condition                                                            σi                         wi
                            Tip position         ∥ptip − p∗ ∥ (Cartesian phases)                                               10, 3 mm                   1, 1
                            Cue axis             ∠(acue , a∗ ) (Cartesian phases)                                              3, 1, 0.3◦          .25, .5, .5
                            Chain joints         ∥q − q ∗ ∥ (joint phases)                                                     0.05 rad                   0.5
                            Launch azimuth       eψ                                                                            3, 1, 0.25◦            3, 6, 6
                            Launch speed         ev                                                                            .15, .05, .02 m/s      2, 3, 3
                            Straight stroke‡     tip sweep at contact                                                          2◦                            3
                            Still posture        ∥q − qstart ∥ (still phase)                                                   0.05 rad                      1
                            Double hit or push   replaces the launch terms                                                                               −3
                            Ball disturbed       moved >2 mm before contact                                                                              −5
                            Miss                 no contact 0.3 s after tc                                                                               −5
                            Termination          see text                                                                                               −10
                            Exit                 exit conditions hold at the end                                                                          3
                            Cue contact          cue force >1 N (not the cue ball)
                                                 P                                                                                                      −2
                            Foot slip               feet min(vfoot /0.02 m/s, 5)                                                                        −1
                            Foot in air          feet without contact                                                                                   −2
                            Pelvis drift         min(d/0.02 m, 5)                                                                                       −1
                            Pelvis rotation      ∥ωbase ∥2                                                                                             −0.5
                            Still residual       ∥achain ∥2 (still phase)                                                                               −1
                            Action rate          ∥at − at−1 ∥2                                                                                         −0.1
                            Action magnitude     ∥a∥2
                                                 P                                                                                                    −0.05
                            Torque                   max(|τ |/τmax − 0.9, 0)                                                                            −1
‡
    Stage 2 only.



evaluation of Sec. 4.1 and keep the checkpoint with the                                                                        residual on chain + legs          residual on chain only
highest rate within 1◦ and 0.05 m/s minus the termination
rate. The deployed checkpoint (stage 2, iteration 2500) was
                                                                                                within 1° and 0.05 m/s




                                                                                                                                         Stage 1                    Stage 2
chosen this way, so its row in Tab. 1 is slightly optimistic.                                                            1.0
The last three evaluations of the same run (iterations 2800–
                                                                                                                                                                        deployed
3000) are as precise: 96.8% within 1◦ and 0.05 m/s, me-                                                                                                                 (iteration 2500)
                                                                                                                         0.5
dian errors of 0.11◦ and 4.7 mm/s, and 0.07% terminations                                                                           scripted stroke
(Tab. S5). Fig. S2 shows the learning curves.                                                                                       alone

                                                                                                                         0.0
C. Experiment Details                                                                                                          0      1000     2000     3000 0   1000    2000     3000
                                                                           terminated (fraction)




                                                                                                                         100
C.1. Training Design of the Striking Policy
                                                                                                               10−1
Versions. All runs use the stage-2 task, rewards, observa-
                                                                                                               10−2
tions, start-state banks and PPO settings of Sec. B.3, start
from a zero-initialized output layer at level L0 and train for                                                 10−3
4000 iterations, about the training history of the deployed                                                    10−4
policy (1400 + 2500 iterations); only the chain command                                                                        0      1000     2000     3000 0   1000    2000     3000
differs. With feed-forward (ours), the chain receives the                                                                            PPO iteration               PPO iteration
scripted position and velocity targets and the feed-forward               Figure S2. Striker learning curves on the held-out start states
torques, plus 0.05 a. Without feed-forward, the velocity tar-             (4096 strokes each). Top: valid hits within 1◦ and 0.05 m/s without
gets and torques are zero. Without the scripted stroke, the               termination. Bottom: terminations (log scale). Stage 1 starts from
                                                                          the scripted stroke (iteration 0); stage 2 starts from the best stage-1
chain targets are the standing posture plus 0.5 a, with ac-
                                                                          checkpoints. Gaps are evaluations missing from our records.
tions clipped to ±4, or ±2 rad, and then to the joints’ soft
limits; the scripted stroke moves the shoulder pitch and the
elbow up to 1.29 rad from the standing posture, and the
arm sags by about 0.1–0.2 rad without feed-forward, so this               dom seed are those of Sec. 4.1. Each run took 5.0–8.3 h on
range covers the stroke. In every version, the legs follow the            one RTX 4090 or 5090.
frozen walking policy plus 0.05 a. The seeds 20261030–                    Criteria fixed before the runs. We fixed three criteria
20261033 set the network initialization, the randomization                on the block means over iterations 3.8–4k: (1) without the
and the shot sampling; the held-out start states and their ran-           scripted stroke, the policy stays below the 11% valid hits of
Table S5. All striker evaluations on held-out start states (each row averages three evaluations of 4096 strokes; one evaluation at 0 and
0.1k). ≤0.5◦ : valid hits with |eψ | ≤ 0.5◦ and |ev | ≤ 0.03 m/s and no termination. Cue contact: the cue touches anything but the cue ball.
Exit: the exit conditions hold at the end of the stroke. Other columns as in Tab. 1.
                                                                                          Valid   ≤1◦     ≤0.5◦    |eψ | (◦ )     |ev | med.    Term.     Cue contact     Exit
                                    Policy                                    Iter.        (%)    (%)      (%)    med.     p90     (mm/s)        (%)           (%)        (%)
                                    Scripted stroke only                      0            11.0    1.5     0.5    1.27     3.58        20.5     70.75          79.35      13.5
                                    Stage 1, +legs                            0.1k         80.0   63.6    24.7    0.63     1.22        19.6     4.83           6.52       76.7
                                    Stage 1, chain                            0.1k         89.1   74.7    42.9    0.45     1.12        17.1     3.56           4.96       79.2
                                    Stage 1, +legs                            2.8–3k       98.0   95.1    90.8    0.12     0.39         5.6     0.24           0.22       95.9
                                    Stage 1, chain                            2.8–3k       98.3   95.5    92.2    0.11     0.33         4.3     0.37           0.40       96.8
                                    Stage 2, +legs†                           +2.4–2.6k    98.5   96.6    94.0    0.10     0.31        5.2      0.11           0.07       97.1
                                    Stage 2, chain                            +2.4–2.6k    97.8   96.1    93.7    0.11     0.31         4.1     0.12           0.07       97.5
                                    Stage 2, +legs                            +2.8–3k      98.4   96.8    94.2    0.11     0.31         4.7     0.07           0.07       97.4
                                    Stage 2, chain                            +2.8–3k      98.2   96.4    94.0    0.11     0.32         4.0     0.11           0.06       97.6
†
       Deployed (iteration 2500).



                                 interquartile range                           median         90th pct.           Table S6. Training-design runs per seed (block means over iter-
                                                                                                                  ations 3.8–4k, 12,288 held-out strokes per run). Exit: the exit con-
                                                                                                                  ditions hold at the end of the stroke. ev : median signed speed error
                                                       |speed error| (mm/s)




                                                                              15                                  of valid hits commanded at 0.7–0.8 m/s. L1, L2: first logged iter-
|azimuth error| (°)




                      0.4                                                                                         ation at that level (logged every 25 iterations). FF: feed-forward.
                                                                              10                                  Other columns as in Tab. 2.
                                                                                                                                       Valid ≤1◦ ≤0.5◦ Term. Exit ev
                      0.2                                                                                           Version       Seed (%) (%) (%) (%) (%) (mm/s) L1                     L2
                                                                               5
                                                                                                                    Ours           1     98.9   97.3    95.0    0.08   97.2     −4   250 250
                                                                                                                                   2     98.1   96.4    93.8    0.17   97.6     −3   225 250
                      0.0                                                      0
                                                                                                                                   3     97.4   96.4    93.3    0.01   97.7     −3   225 250
                            .25 .35 .45 .55 .65 .75                                .25 .35 .45 .55 .65 .75
                               commanded cue-ball speed, bin centre (m/s)                                                          4     98.0   95.9    93.7    0.24   96.2     −5   250 250
Figure S3. Precision across commanded speeds (deployed                                                              w/o FF         1     94.0   77.9 54.4 5.59 84.9 −37 2125 2450
striker, 12,288 strokes): absolute azimuth error (left) and speed                                                                  2      7.6    0.0 0.0 28.58 68.0 −515   –    –
error (right) of valid hits. Bars: interquartile range; circles: me-                                                               3     95.5   67.9 48.4 15.16 74.6 −28 1925 2250
dian; ticks: 90th percentile.                                                                                                      4     93.6   71.3 48.8 8.90 85.9 −51 1900 2525
                                                                                                                    w/o script     1      0.0   0.0     0.0     11.26 0.0     −−     –    –
                                                                                                                                   2      0.0   0.0     0.0      0.02 0.0     −−     –    –
the scripted stroke alone; (2) on every seed, removing feed-
forward lowers the share of strokes within 0.5◦ and 0.03 m/s
by at least 0.20 against the same seed with feed-forward;                                                         Outcomes. Tab. S7 lists how the games ended for every
(3) with feed-forward, this share is at least 0.90 on every                                                       version. For the full system on the held-out layouts, the
seed. All three held: (1) 0% on both seeds; (2) differences                                                       3438 pot attempts were played at 0.5 m/s (2118), 0.4 m/s
of 0.41, 0.94, 0.45 and 0.45; (3) 0.93–0.95. Table S6 lists                                                       (1061) and 0.3 m/s (259). Of the 99 games that ended in a
every run. Of the 186 terminations in the last evaluation                                                         scratch, 56 ended on a stroke into a cushion less than 8 cm
of the first seed without feed-forward, 88 were cue contacts                                                      from the cue ball, 31 on a safety shot and 12 on a pot.
with the cloth during the follow-through.                                                                         Cue ball against a cushion. With our 3.3 cm rails, a stroke
                                                                                                                  away from a cue ball resting against a cushion keeps the
C.2. Full Games                                                                                                   shaft 15 mm from the rail at the minimum elevation of 7◦
                                                                                                                  only within about 2.5◦ of the cushion line. At 5◦ off the
Time limits. A walk lasts at most 25 s; a robot that is then
                                                                                                                  line it needs about 11◦ , at 10◦ about 20◦ , and beyond about
within 5 cm and 5◦ of its target still goes on to the kine-
                                                                                                                  12.5◦ more than the striker’s maximum of 25◦ . Most strokes
matic check from where it stands, and any other robot re-
                                                                                                                  from such a cue ball are therefore played into that cushion,
plans. A stroke lasts at most 12 s, and the balls must come
                                                                                                                  a case the striker never saw in training.
to rest within 20 s. After each arrival, the shot is checked
again from the actual pelvis pose. On the held-out layouts,
                                                                                                                  C.3. Statistical Protocol
8444 walks reached this check, 8439 of them within the
time limit, and 8.1% failed it, mostly in the inverse kine-                                                       Two versions are compared on the same layouts with a two-
matics; the planner then chose again from where the robot                                                         sided exact McNemar test on the layouts that only one of
stood.                                                                                                            them cleared, and the difference in clear rate with a 95%
Table S7. Game outcomes per version (512 games each). Replans: games stopped after three replans in a row. Other: games with no
playable shot, ended by a fall, or stopped at the strike or time limit. Strikes and time: medians over cleared games.
                       Version                            Cleared       Scratch      Replans      Other       Strikes    Time (s)
                       Held-out layouts 512–1023
                       PoolBot (full)                       405           99            0           8           15            179
                       w/o kinematic check in planning      285           79           134         14           15            182
                       w/o 4 cm clearance                   332          161            2          17           15            180
                       w/o rail-aware elevation             344          140            10         18           14            175
                       Scored w/o launch errors             403           97            2          10           17            208
                       Development layouts 0–511
                       PoolBot (full)                       398          103           1           10           15            179


Table S8. Paired comparisons with PoolBot on the same 512 held-out layouts: games cleared by both, by PoolBot only, by the other
version only, and by neither; the difference in clear rate (other version minus PoolBot, in points) with a 95% bootstrap interval; and p, the
chance of a split this uneven if both versions cleared games equally often (two-sided exact McNemar test). Ideal launch: no robot; each
planned launch is set on the cue ball directly.
             Version                            Both     PoolBot only     Other only    Neither         ∆ (points) [95% CI]            p
             w/o kinematic check in planning     235         170               50            57     −23.4 [−28.7, −18.0]            2×10−16
             w/o 4 cm clearance                  262         143               70            37     −14.3 [−19.7, −8.8]             6×10−7
             w/o rail-aware elevation            272         133               72            35     −11.9 [−17.4, −6.6]             2×10−5
             Scored w/o launch errors            319          86               84            23       −0.4 [−5.5, 4.5]                0.94
             Ideal launch                        377         28                100            7         +14.1 [10.0, 18.2]          1×10−10
               + robot’s launch errors           374         31                100            7         +13.5 [9.4, 17.8]           1×10−9
               + planner’s assumed errors        322         83                 84           23         +0.2 [−4.7, 5.1]              1.0



bootstrap interval over layouts (20,000 resamples). Before
running each comparison, we wrote down the comparison,
its test and how we would read the result. This holds for
every game comparison in Tab. 4, for the training-design
and reward runs of the striking policy, for the arrival-reward
runs of the walking policy and for the arrival offsets. The
one exception is the removal of the 4 cm clearance, which
we added after the first results of the kinematic-check re-
moval and test on its own. The removals of the kinematic
check and rail-aware elevation were planned in one group
of three tests, and so were the three ideal-launch replays;
within each group, we correct the p-values for three tests
with the Holm method, and every conclusion in the main
text holds after this correction. Tab. S8 lists the paired com-
parisons.
