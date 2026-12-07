                                              Neural Deformable Optimizer

                             Jingyu Zhou∗                                     Chenyang Zhou∗
                     Dalian University of Technology                   Dalian University of Technology
                     zhoujingyu04@mail.dlut.edu.cn                          cyzhou@mail.dlut.edu.cn

                   Junjie Cao†                                  Miles Macklin                      Anka He Chen†
         Dalian University of Technology                          NVIDIA                             NVIDIA
                    jjcao@dlut.edu.cn                      mmacklin@nvidia.com                 ankachan92@gmail.com
                                                                                                 ankac@nvidia.com




       Training Set                                                       Generalization

Figure 1. Our method learns single-layer garment dynamics driven by human motion without supervision (left) and generalizes to diverse
unseen scenes (right) while guaranteeing efficient, robust, and penetration-free simulation.


                            Abstract                                      NeDO is trained fully unsupervised, without a teacher
                                                                      solver or simulation data: the incremental potential itself
We introduce Neural Deformable Optimizer (NeDO), a                    is the training loss. Compared with traditional numerical
learned iterative solver for cloth simulation. It is capable          solvers, NeDO reaches a residual two orders of magnitude
of iteratively minimizing the incremental potential of im-            lower than VBD and four orders lower than Newton in the
plicit Euler, so numerical techniques such as penetration             same wall-clock time, and runs faster than real-time on a
truncation can be interleaved with the learned iterations to          two-layer outfit with 45K triangles on a single commod-
achieve robust and penetration-free simulation. NeDO is               ity GPU. In our tests, NeDO is also far less sensitive than
built on a graph neural network that takes the simplest in-           traditional solvers to high mesh resolution, stiffness ratio,
formation, the current gradient of the potential and a short          and mass ratio, and is stable under extreme deformation.
history of previous gradients and updates, and outputs the            Unlike learned one-shot simulators, which cannot be iter-
vertex position update of one optimization step.                      ated to convergence and accumulate hundreds to thousands
                                                                      of intersections per frame, NeDO completes the same se-
   ∗ Equal contribution.   † Corresponding author.




                                                                  1
                                                                        enough iterations, the residual keeps decreasing and the
                                                                        solver converges (Fig. 24). Because every iterate is an ordi-
                                                                        nary optimization state, the truncation of Divide and Trun-
                                                                        cate (DAT) [11] can be applied after every step, keeping the
                                                                        cloth penetration-free without locking it (Fig. 3). The iter-
                                                                        ation budget is set at run time, and the network is trained
                                                                        without a teacher solver or simulation data: the incremental
   ContourCraft             SENC              NeDO (ours)               potential is the loss.
Figure 2. Comparison of ContourCraft [19], SENC [33], and                   The only physical properties NeDO reads from the scene
NeDO under violent motion. ContourCraft and SENC, both                  are gradients of the incremental potential of the current
learning-based cloth simulators, exhibit noticeable interpenetra-
                                                                        and previous iterations. No other physical properties such
tion artifacts, whereas NeDO effectively avoids such artifacts.
                                                                        as mass, material, positions, deformation or Hessians are
                                                                        passed to the neural network. This not only greatly reduces
quences with zero intersections. Since every iterate is an              the complexity of the network (with only 113,574 learnable
ordinary optimization state, more iterations buy more ac-               parameters) but also gives us a unique advantage: the en-
curacy: a small budget runs fast, and a sufficient budget               ergy and force formulations that are not visible in the net-
reaches numerical convergence.                                          work can be directly supported without changing or retrain-
                                                                        ing it. Nor is the network tied to the size or type of the
   With only around 110K parameters, NeDO is trained
                                                                        discretization: gradients live on vertices, so the same net-
only on a small amount of single-layer garment data, and
                                                                        work runs on any mesh, of triangles or tetrahedra. The right
takes less than 2 hours on a single commodity GPU to con-
                                                                        of Fig. 1 shows our network can extend to fundamentally
verge. NeDO generalizes to multi-layer garments and di-
                                                                        new energy formulas (such as stitching, plasticity, even vol-
verse unseen scenarios, including new energy formulations,
                                                                        umetric elastic bodies) and new assets and scenes it was
volumetric objects and robotic manipulation tasks, while re-
                                                                        never trained on.
maining penetration-free.
                                                                            NeDO behaves like a real iterative solver rather than a
                                                                        surrogate. It minimizes the same objective as traditional
                                                                        primal solvers for implicit Euler, such as Newton’s method
1. Introduction                                                         or VBD [9], so the usual notions of residual and conver-
Learned cloth simulators have been a popular topic in phys-             gence apply to it unchanged. In the same wall-clock time
ical AI, with applications in virtual try-on [46, 47], body-            it reaches a residual two orders of magnitude lower than
driven garment animation [18, 19, 33, 48], and robotic cloth            VBD and four orders lower than Newton-CG (Fig. 24); at
manipulation [13, 34, 58, 59]. Despite these successes, they            the same time step it runs several times faster than VBD and
still have shortcomings: they are neither accurate nor ro-              two orders of magnitude faster than GIPC (Tab. 1). Tra-
bust in contact. Trained networks predict the next frame di-            ditional solvers each have a characteristic weakness: local
rectly [18, 19, 33, 45], and the result drifts from the physical        solvers converge slowly at high mesh resolution due to slow
solution, penetrates the body and itself, and breaks down on            information propagation, global solvers are expensive per
long or violent motion, as shown in Fig. 2.                             iteration and prone to numerical instability under extreme
    The cause is the one-shot formulation. It has no way to             deformation, primal solvers struggle with high stiffness ra-
spend more compute for more accuracy. Numerical safe-                   tios, and dual solvers with high mass ratios. In our tests,
guards that keep classical solvers stable, which usually in-            NeDO is far less sensitive to these factors (Sec. 4.5), and
terleave with solver iterations, have nowhere to attach. In             it recovers from extreme deformation such as a fully flat-
those methods, penetration-prevention is either handled by              tened mesh (Fig. 18). NeDO is, to our knowledge, the first
intersection loss [19, 33] without a penetration-free guaran-           learned optimizer that remains penetration-free under body
tee, or bolted on afterwards, as a post-process of continuous           and self contact: prior learned optimizers [12, 53] target
collision detection (CCD) based collision filtering [59], and           smooth energies on regular grids, where contact is at most
in our tests all those methods still leak intersections or fail         a soft repulsion term, whereas cloth contact brings a non-
outright on challenging scenes (Tab. 1, Fig. 21).                       smooth energy, an active set that changes every iteration,
    We make the learned solver an iterative optimizer in-               and a hard penetration-free requirement.
stead. Neural Deformable Optimizer (NeDO) is a graph                        Our contributions are:
neural network that, given gradients of the incremental po-             • a learned iterative solver for cloth that converges to the
tential of implicit Euler and the previous update, predicts                implicit Euler solution, matching Newton’s method at a
one update of the vertex positions; the update is applied                  fraction of the cost;
and the network is called again on the updated state. With              • penetration-free simulation by interleaving DAT trunca-

                                                                    2
  tion with the learned iterations;
• a network that reads only gradients and the previous up-
  date, so new forces such as stitching, plasticity and volu-         w/ CCD
  metric elasticity energies enter through the gradient with-
  out changing the architecture or retraining;
• generalization from single-layer training garments to
  multi-layer garments, unseen materials, cloth–object in-
  teraction, robotic manipulation, and volumetric elastic
  bodies;                                                             w/ DAT
• robustness, in our tests, to the characteristic weaknesses
  of traditional solvers: high mesh resolution, stiffness ra-
  tio, mass ratio, and extreme deformation.                                    ContourCraft [19]     VBD [9]         NeDO (ours)

                                                                      Figure 3. Comparison of ContourCraft [19], VBD [9], and NeDO
2. Related Work                                                       integrated with CCD and DAT [11]. ContourCraft is a mesh-based
Solvers for implicit Euler. Implicit Euler steps cloth by             one-shot simulator and VBD is a traditional primal solver.
minimizing an incremental potential [4, 7, 35]. Solvers are
primal (updating positions) or dual (constraint forces), and
                                                                      penetration-free.
global (a system over the whole mesh) or local (one ver-
                                                                      Penetration-free contact.         Traditional methods stay
tex or constraint at a time). Global primal solvers include
                                                                      penetration-free by filtering every solver iteration, with
Newton’s method, IPC [23, 30, 31], projective dynamics [7]
                                                                      CCD and impact zones [8], barrier potentials [30, 31],
and L-BFGS [35]; local primal solvers include Jacobi and
                                                                      conservative displacement bounds [10, 26, 27, 56, 57], or
Chebyshev-accelerated gradient descent [54, 55] and block
                                                                      DAT truncation [11], so the solver continues from the fil-
coordinate descent [9, 28]. Global dual solvers are common
                                                                      tered state. One-shot simulators cannot do this: there is
in rigid-body dynamics [3, 16, 39, 52]; local dual solvers
                                                                      no solver iteration to filter. They treat collision as a train-
include position-based dynamics [38, 42]. Primal/dual de-
                                                                      ing loss [5, 18, 19, 33, 48] or correct the prediction after-
scent [40] and AVBD [15] mix primal and dual updates.
                                                                      wards [51, 59, 60], which reduces intersections but does not
Surrogate models. A first family of learned simulators
                                                                      eliminate them (Tab. 1). A geometric filter can also be ap-
amortizes the solution for one object. Pose-conditioned
                                                                      plied once to a one-shot prediction, but the displacement it
garment models learn the deformation of a specific gar-
                                                                      removes is never recovered: the cloth locks where the filter
ment [5, 6, 43, 48], neural fields are fitted to a single scene
                                                                      stopped it (Fig. 3).
or instance [24, 60], and neural subspace methods learn the
                                                                         NeDO truncates after every iteration and the next itera-
reduced dynamics of a given asset [14, 20]. Their inputs and
                                                                      tion starts from the truncated state, so the cloth keeps mov-
outputs are tied to the dimensionality of the training asset,
                                                                      ing toward the solution without locking.
so a new garment or mesh requires retraining.
Mesh-based one-shot simulators. Graph networks and                    3. Methodology
transformers that operate on the mesh itself are not tied to a
single garment, trained either on simulated trajectories [32,         We represent cloth as a triangular mesh M = (V, E, T ). At
45, 59] or with physics-based self-supervision [18, 19, 33].          time step t, the vertex positions and velocities are denoted
They still predict the frame in one pass. Once trained, their         by Xt , Vt ∈ R3×N , respectively, where N = |V| is the
accuracy cannot be improved at inference: there is no resid-          number of vertices. We formulate cloth dynamics as the
ual to monitor, and more compute does not buy a better so-            minimization of an incremental potential:
lution.
Learned optimizers. A network can instead keep the solver                   Xt+1 = arg min G(X)
                                                                                        X
loop and learn only its update rule [1]. For PDEs, learned                                                                     (1)
                                                                                              1         2
components have been inserted into classical solvers [17,                        = arg min       ∥X − Y∥M + E(X) ,
                                                                                        X    2h2
21, 25] or trained to drive physics-informed optimiza-
tion [29]. Metamizer [53] predicts updates from the gra-              where h is the simulation time step size, Y = Xt + hVt +
dient history for several physical systems, including cloth           h2 ag is the inertial prediction with gravitational accelera-
on a regular grid, and FNOPT [12] iterates on cloth ac-               tion ag , ∥ · ∥M denotes the mass-weighted norm, and E(X)
celerations with a Fourier neural operator on rectangular             includes the stable Neo-Hookean energy [50] without the
grids. All of them optimize smooth energies without con-              logarithmic term for triangle elasticity, a hinge-angle-based
tact or a penetration-free guarantee. NeDO operates on ir-            bending energy, and contact and friction terms defined in
regular meshes with inter-object and self contact, and stays          Sec. 3.2.


                                                                  3
                                                 Node features                             N (i) Aggregation
            Gradient                                                                                                Direction Head                      Proposal




                                                                                 MLP
                                           (k)
                                                 / RMS g(k)
                                                           
                                       gi                                                                                                                                           DAT Truncation
      (k)               (k)                                                                                         (k)          (k)           (k)       (k)
                              
  g         = ∇X G X                   (k−1)
                                      gi          / RMS g     (k)
                                                                  
                                                                                                        (k)        di = MLP     vi            ∆xi = s(k) di
                                                                                                       vi
                                                     ..
                                                      .                   khis
                                      (k−khis )
                                                   / RMS g(k)
                                                                      
                                  gi
                                             (k−1)
               node-wise               ∆xi               / s(k−1)                  Global Mean Pooling               Scale Head                   Scale Update                               Update
                                                    ..
               global                                                     khis                    P (k)
                                                     .                               v̄ (k) = |V|
                                                                                               1
                                                                                                                   l(k) = MLP v̄ (k)                                            X(k+1) = X(k) + T ∆X(k)
                                                                                                                                                                                                         
                                                                                                                                                                         l(k)
                                                                                                   i vi
                                                                                                                                                  (k)        (k−1)
                                            (k−khis )                                                                                         s         =s           e
                                      ∆xi                 / s(k−1)



Figure 4. Schematic overview of applying our Neural Deformable Optimizer. Besides the current gradient, the network reads the gradients
and the applied updates of the last khis iterations.


3.1. Neural Deformable Optimizer                                                                                      We update the node representations by aggregating fea-
We present Neural Deformable Optimizer, hereafter re-                                                              tures from neighboring nodes:
ferred to as NeDO. It predicts nodal displacements, which                                                                                                          
are then used to update the cloth iteratively:                                                                        t,(k)    t,(k)                1     X t,(k)
                                                                                                                     vi     = vi     + MLPN →v                vj  , (5)
                                                                                                                                                 |N (i)|
                         Xt,(k+1) = Xt,(k) + ∆Xt,(k) .                                               (2)                                                                           j∈N (i)


Each time step starts from Xt,(0) given by the adaptive ini-                                                       where N (i) is the neighborhood of node i.
tialization of VBD [9], which scales the gravity term of the                                                          We decompose the displacement in Eq. (2) into a scale
inertial prediction per vertex by how much that vertex accel-                                                      and a direction:
erated along gravity in the previous step. After K iterations,                                                                                          t,(k)                   t,(k)
we set Xt+1 = Xt,(K) and advance to the next time step.                                                                                      ∆xi                = st,(k) · di           ,                  (6)
See Fig. 4 for an overview.
                                                                                                                   and predict them separately.
3.1.1. Gradients are All You Need                                                                                     The direction head predicts an update direction for each
NeDO builds on graph neural networks. Consider the cloth                                                           node:
mesh M as a graph with nodes V and edges E. The network
                                                                                                                                  t,(k)                                                     t,(k)
reads the current gradient together with a history window of                                                                    di         = MLPv→d (LayerNorm(vi                                   )).    (7)
the last khis iterations. We define node features as
                                                                                                                     The scale head uses mean pooling over node features to
          t,(k)        t,(k)   t,(k−1)            t,(k−khis )
         fi      = gi , gi             , . . . , gi           ,                                                    predict a multiplicative adjustment to the scale from the pre-
                             |              {z             }                                                       vious iteration:
                                                              previous gradients
                                                                                                    (3)                                                          !
                                    t,(k−1)             t,(k−khis )
                                  ∆xi       , . . . , ∆xi                                      ,                                  t,(k)             1 X t,(k)
                                  |                            {z                      }                                        l       = MLPv→l            vi       ,
                                                    previous updates
                                                                                                                                                   |V|                        (8)
                                                                                                                                                        i∈V
                                                                                                                                                           
where gi
              t,(k)
               = ∇xi G(Xt,(k) ) is the gradient of the incre-                                                                  st,(k) = st,(k−1) exp lt,(k) .
                           t,(k−j)
mental potential and ∆xi           is the update displacement
applied j iterations ago. The gradient is the only physical                                                        At the first time step, s0,(−1) = 10−4 and all history entries
                                                                                                                                0,(−j)         0,(−j)
information we read from the scene. The history length khis                                                        are zero, gi         = ∆xi         = 0 for j = 1, . . . , khis ;
is a hyperparameter of the network: each additional itera-                                                         later time steps carry these over from the previous one. The
tion of history adds six input channels and changes only the                                                       resulting candidate displacement update for nodes is given
first layer. We use khis = 3 (Sec. 4.6). We normalize all                                                          by
gradients in the window with the same root-mean-square                                                                                 ∆Xt,(k) = st,(k) dt,(k) .              (9)
(RMS) value of the current gradient over the entire mesh,
preserving the relative magnitudes of current and previous                                                         3.2. Collision Handling
gradients, and divide all previous updates by the previous                                                         We handle collisions using a cubic contact energy defined
scale st,(k−1) defined below. A shared multilayer percep-                                                          over vertex–triangle and edge–edge pairs. For each contact
tron (MLP) maps each node feature vector to a latent repre-                                                        pair p, the energy is given by
sentation:
                   t,(k)                t,(k)
                  vi     = MLPf →v (fi ).                 (4)                                                                              Ep = kc (max(rc − dp , 0))3 ,                                  (10)


                                                                                                               4
where dp denotes the distance between the two primitives,             4. Results
rc is the contact activation distance, and kc is the penalty
                                                                      Implementation. We implement the network in Py-
weight. For friction, we take the normal load Np =
                                                                      Torch [2] and use NVIDIA Warp [37] for GPU-accelerated
|∂Ep /∂dp | and use a smoothed Coulomb potential Ef,p
                                                                      gradient computation, collision detection, and DAT trun-
with details provided in the appendix. The total contact and
                                                                      cation. The network has 113,574 learnable parameters.
friction energies, Ec and Ef , are obtained by summing over
                                                                      We set the history length to khis = 3 (Sec. 4.6). Un-
all active pairs.
                                                                      less otherwise specified, the simulation time step is set to
Divide and Truncate. Starting from a penetration-free
                                                                      1/300 s. We report the effective frame rate at a 60 FPS tar-
state Xt,(k) , we employ the planar truncation from Divide
                                                                      get: the number of 1/60 s frames simulated per second of
and Truncate (DAT) [11] to make sure the updated state is
                                                                      wall-clock time. Network hyperparameters, inference ac-
penetration-free as well:
                                                                      celeration, and per-scene simulation parameters are given
                                                                      in the appendix. Training takes 98 minutes on a single
             Xt,(k+1) = Xt,(k) + T(∆Xt,(k) ).             (11)
                                                                      NVIDIA RTX 4090 GPU, and every experiment in this pa-
                                                                      per—whatever the simulation scenario—shares this single
Animated Body. DAT truncation of cloth updates prevents
                                                                      training run, with no retraining or fine-tuning.
cloth–cloth intersections, but does not prevent an animated
body from penetrating the cloth as it moves. To handle such           4.1. Garment Animation Results
cases, we optionally model the body as a deformable sur-
face driven toward its prescribed animated target. The body              ( hesubfigure) Dance
objective comprises an inertial term, membrane and bend-
ing energies defined with respect to the target geometry, and
spring energies that attract body vertices toward their tar-
get positions. Contact energies couple the cloth and body
through their gradients. We use the same network to predict
updates for both surfaces and apply DAT truncation to the
joint update to prevent intersections.                                   (b) Kick

3.3. Training
We train NeDO without ground-truth cloth simulation tra-
jectories: the incremental potential evaluated after each
learned update is the loss. Our training data is composed
of 56 human body motion sequences and 15 single-layer
garment assets, see Fig. 1, more details can be found in the          Figure 5. Two of the ten garment animation sequences simulated
appendix.                                                             with NeDO. All remain penetration-free.
   At each training step, we sample a batch B of simulation
instances and perform one optimization iteration for each,                We evaluate NeDO on ten challenging character anima-
using the incremental potential at the updated configuration          tion sequences, two of which are highlighted here (Figs. 5a
as the training objective:                                            and 5b). Some of our multi-layer garment assets are
                                                                      from LayersNet [49] and C-IPC [31]. The first sequence
                       1 X                                            (Fig. 5a), a dance with a collared sweater tucked into over-
           Ltrain =        Gb (Xb + ∆Xb (θ)) ,            (12)
                      |B|                                             alls, repeatedly compresses the tightly layered garments
                         b∈B
                                                                      at the armpits, elbows and knees, yet NeDO keeps them
where θ denotes the network parameters and Gb is the in-              penetration-free. The second sequence (Fig. 5b), a martial
cremental potential for instance b.                                   arts kick with a multi-layer skirt, couples the layers through
   We do not apply DAT truncation during training, since it           a stitching energy, and NeDO keeps the whole stack stable
requires a penetration-free state to start from; training from        and penetration-free. The remaining eight sequences ex-
intersecting states is possible because the cubic contact en-         hibit the same robustness. Figures 33 to 42 in the appendix
ergy (Eq. (10)) remains finite and differentiable under pen-          show all ten sequences, and Tab. 4 gives their simulation
etration. It does not, however, produce a correct contact             parameters.
force for cloth–cloth pairs that are already intersecting; such
states are simply tolerated during training. The instance
                                                                      4.2. Generalization
pool, sampling ranges, curricula, and gradient normaliza-             Trained only on single-layer garments discretized with tri-
tion are described in the appendix.                                   angular meshes and driven by human motion, NeDO gener-


                                                                  5
                                                                      Figure 7. Can crush. A plate crushes a can with 14,592 vertices
                                                                      and 29,180 triangles and is then lifted; the can keeps its crushed
                                                                      shape. NeDO runs this example at 21.2 FPS.

                                                                                   NeDO 5 iter.      NeDO 10 iter.      NeDO 15 iter.



     µf = 0.1             µf = 0.5             µf = 1.0
                                                                                    VBD 5 iter.       VBD 10 iter.       VBD 15 iter.
Figure 6. Friction sweep on the Ballet sequence (a two-layer
shawl-over-dress outfit) with NeDO. The cloth–cloth and cloth–
body friction coefficients µf are set to the same value.
                                                                      Figure 8. Twisted bar. A volumetric elastic bar, a mesh type never
                                                                      seen in training, is twisted and solved with NeDO (top) and VBD
alizes without retraining to increasingly different settings.         (bottom) at 5, 10 and 15 iterations per time step. Dashed lines
    Material parameters and garment configurations.                   show the converged reference, which NeDO reaches within 10 it-
The network produces distinct fold and wrinkle patterns as            erations.
bending stiffness and membrane parameters vary (Fig. 19).
Of these values, only kb = 0.001 and µ, λ = 10 lie within
the training range; kb = 0.01, 0.1 and µ, λ = 100, 1000
were never seen in training. Multi-layer, tightly fitted and
stitched garments also go beyond the training configurations
(Sec. 4.1).                                                           Figure 9. Recovery from random vertex positions. A teapot
    Friction. Figure 6 shows the Ballet sequence (a two-              (100 kPa) starts with every vertex at a random position; NeDO
layer outfit consisting of a shawl over a dress) at the same          with 30 iterations per time step restores its rest shape. Time runs
frame with the cloth–cloth and cloth–body friction coeffi-            from left to right.
cients µf set to 0.1, 0.5, and 1.0. At 0.1 the shawl slides
down to the waist, at 0.5 it slips off the shoulders onto the
upper arms, and at 1.0 it stays on the shoulders. The net-                Figure 8 compares NeDO and VBD at 5, 10, and 15 it-
work is the same in all three runs; only the friction term of         erations against the converged reference (black dashed out-
the incremental potential changes.                                    line). NeDO already matches the reference at 10 iterations,
    Interactions and energy terms. Although trained only              whereas VBD still deviates at the same budget and needs 15
with human-body interactions, the same network handles                iterations—each costing 6.6× as much as a NeDO iteration
a twisted sheet without an interaction partner (Fig. 13), a           (measured on the garments of Fig. 24)—to catch up.
passive rotating sphere beneath five stacked layers (Fig. 14),            In Fig. 9, every vertex of a teapot starts at a random po-
and an actively manipulating Franka arm (Fig. 15). It also            sition, and NeDO restores the rest shape. In Fig. 10, an ar-
accommodates the unseen stitching energy in Fig. 5b using             madillo clamped at its head and feet is pulled to three times
only its gradient.                                                    its rest height and stays close to the converged reference.
    Plastic deformation. Despite the evolving rest shape,                 Fracture. In a fracture simulation, the mesh topology
NeDO continues to solve throughout the simulation, allow-             changes during the run. As a proof of concept, we test
ing a sheet to retain the shape of a cup it is pressed into and       NeDO on two such examples. The network is not trained
the creases of a crumpled ball (Fig. 16). Figure 7 shows              again, and its training set has no fracture. In Fig. 11, a sheet
an additional plastic example: a plate crushes a can, which           with 23,987 vertices tears along its mesh edges. We cut an
keeps its crushed shape after the plate is lifted.                    edge when the stretch across it is larger than a threshold. In
    Volumetric bodies. Remarkably, the same network                   Fig. 12, a cup with 10,109 vertices and 39,070 tetrahedra
also transfers from triangular surface meshes to tetrahedral          breaks along the faces between its tetrahedra. A face breaks
meshes with stable Neo-Hookean elasticity, remaining sta-             when the tensile stress across it is larger than its strength.
ble under collision-intensive volume deformation at a scale           NeDO uses 30 iterations for each time step. The glass ex-
far beyond the training garments (Fig. 17). The tests in              ample uses a Young’s modulus of 400 MPa and a time step
Sec. 4.5 also use volumetric meshes.                                  of 25 µs.


                                                                  6
NeDO
Reference




                                                                         Figure 12. Glass shatter. Top: the cup hits the floor. Bottom: a
                                                                         ball hits the cup. Time runs from left to right.
Figure 10. Extreme stretch. An armadillo (10 kPa), clamped at its
head and feet, is pulled to three times its rest height; NeDO uses
30 iterations per time step. Top: NeDO. Bottom: converged refer-
ence. The root-mean-square distance between the two is 0.6 mm
at 0.87 s and 2.4 mm at 4 s. Time runs from left to right.




                                                                         Figure 13. Cloth twisting with NeDO: four configurations under
                                                                         increasing twist.




                                                                         Figure 14. Multi-layer cloth drops onto a sphere, then the sphere
                                                                         spins. The cloth rests in contact with the sphere and then rotates
                                                                         with it, showcasing the fidelity of friction.




Figure 11. Cloth tearing. Top: a ball goes through the sheet. Mid-
dle: two grips pull the bottom edge apart. Bottom: the sheet moves
down onto a fixed spike and then sideways. Time runs from left to
right.


   Although trained without DAT, NeDO continues to re-
duce the residual after DAT modifies its iterates (Eq. (11)),
showing that it is not tied to the exact update trajectory seen
during training (Fig. 24).

4.3. Comparison with Existing Methods
                                                                         Figure 15. Four stages of robotic garment folding with a Franka
Figure 21 and Tab. 1 compare NeDO against Contour-                       arm.
Craft [19], SENC [33], ClothTransformer [59], VBD [9],
and GIPC [22] on the two-layer outfit and breakdancing se-
quences. For a fair comparison, we retrain ContourCraft                  ulators (ContourCraft, SENC) produce hundreds to thou-
and SENC at NeDO’s time step (1/300 s) and report both                   sands of intersections per frame and visibly broken gar-
original and retrained models; ClothTransformer uses its re-             ments on both sequences; the only exception is Contour-
leased checkpoint (1/60 s).                                              Craft on the two-layer outfit, which is nearly intersection-
   With their original time step (1/30 s), the one-shot sim-             free. Retraining at 1/300 s does not remove the intersec-


                                                                     7
                                                                                                   8000
                                                                                                              SENC
                                                                                                              ContourCraft
                                                                                                   6000




                                                                                   Intersections
                                                                                                              NeDO (Ours)

Figure 16. Plastic deformation of sheets. Top: Cup forming. Bot-                                   4000
tom: Crumpling.
                                                                                                   2000


                                                                                                      0
                                                                                                          0       200        400     600   800   1000
                                                                                                                                   Frame


                                                                                     Figure 20. Intersecting triangle pairs over the Breakdancing se-
                                                                                     quence, with representative poses above the plot. The curves show
                                                                                     SENC, ContourCraft, and NeDO.
Figure 17. Squishy ball. A volumetric elastic ball (76K vertices,
181K tetrahedra) is dropped and bounces under intense contact
and large compression.                                                               ClothTransformer fails on both sequences. VBD avoids
                                                                                     cloth–cloth intersections but penetrates the body, with 5 it-
                                                                                     erations lets the two-layer outfit slide down after 8.8 s, and
                                                                                     fails on breakdancing. GIPC remains penetration-free but
                                                                                     takes seconds per frame.
                                                                                         In contrast, NeDO has zero intersections in every run it
                         t = 0s         0.01 s          0.033 s        4s            completes. On the two-layer outfit, just 5 iterations make
                                                                                     it the fastest method, faster than real-time, and already re-
Figure 18. Recovery from a flattened state. A teapot (10 kPa) starts
fully flattened, with every tetrahedron degenerate; NeDO with 30
                                                                                     solve friction well enough to hold both garments in place,
iterations per time step restores its rest shape.                                    where VBD at the same budget lets them slide down. A
                                                                                     friction sweep for our method is shown in Fig. 6. On the
                             kb = 0.1            kb = 0.01        kb = 0.001         breakdancing sequence, 5 iterations are insufficient to track
                                                                                     the rapid inverted motion: the cloth locks and the simulation
µ, λ = 10




                                                                                     eventually diverges. Increasing the budget to 20 iterations
                                                                                     completes the sequence penetration-free and without lock-
                                                                                     ing, while remaining two orders of magnitude faster than
                                                                                     GIPC. This flexibility to trade computation for robustness
                                                                                     is unavailable to any of the one-shot methods.
µ, λ = 1000 µ, λ = 100




                                                                                         Figure 20 further tracks intersections frame by frame on
                                                                                     Breakdancing (Fig. 21, bottom), with NeDO using 20 iter-
                                                                                     ations. All methods start penetration-free, but SENC ac-
                                                                                     cumulates intersections from the first frames and Contour-
                                                                                     Craft after about a hundred. Neither recovers even after the
                                                                                     character returns to a standing pose, whereas NeDO main-
                                                                                     tains zero intersections throughout.
                                                                                     ClothTransformer.        Figure 22 compares ClothTrans-
                                                                                     former [59] with NeDO at 1 and 2 iterations per time step on
Figure 19. Generalization to different material parameters. The
                                                                                     a T-shirt. The ClothTransformer result has a noisy surface.
same trained NeDO network produces distinct folds and wrinkle
patterns under varying bending stiffness kb and membrane param-
                                                                                     NeDO with 1 iteration is also noisy, and with 2 iterations
eters µ and λ.                                                                       the surface is smooth.
                                                                                     Filtering a one-shot prediction. Figure 23 shows the full
                                                                                     sequence of the DAT comparison in Fig. 3, at one-second
tions, and on the two-layer outfit both retrained models also                        intervals. With DAT applied to its one-shot prediction,
let the garments slide down the body, after 1.1 s and 8.9 s                          ContourCraft locks: the garments stop following the body,
(Fig. 21); the retrained SENC is in addition 8–9× slower.                            stretch, and by t = 7 s have come off it. VBD and NeDO,


                                                                               8
                  ContourCraft   ContourCraft           SENC              SENC          ClothTransformer     VBD              VBD              GIPC      NeDO (ours)      NeDO (ours)
                    1/30 s        1/300 s               1/30 s           1/300 s             1/60 s      1/300 s, 5 iter. 1/300 s, 20 iter.   1/300 s   1/300 s, 5 iter. 1/300 s, 20 iter.
   Two layers




                                 Slides off after                    Slides off after        Fails at     Slides off after
                                  t = 1.13 s                          t = 8.90 s           t = 0.73 s      t = 8.83 s
 Breakdancing
 t = 26.33 s




                                                                                           OOM after         NaN after         NaN after                   NaN after
                                                                                          t = 13.02 s       t = 7.10 s       t = 11.60 s                 t = 11.63 s

                Figure 21. Comparisons on Two layers (top) and Breakdancing (bottom, t = 26.33 s). Failing runs are shown at their failure time.


Table 1. Intersection and performance results. Iself , Ilayer , and
Ibody are the average numbers of intersecting triangle pairs per
frame for cloth self-contact, inter-layer contact, and cloth–body
contact.

    Method                                          Iself ↓   Ilayer ↓ Ibody ↓ Eff. FPS↑
                                       Two layers (Fig. 21, top)
    ContourCraft (1/300 s)           1343.35     1.18                       7.51         0.252
    ContourCraft (1/30 s)               0.78     0.12                       4.54        11.648
    SENC (1/300 s)                   4284.11    75.69                     187.84         1.594
    SENC (1/30 s)                    1218.14   309.18                      47.92        12.620
    ClothTransformer (1/60 s)       20091.10 23946.45                     171.82         53.58
    VBD (1/300 s; 5 iter.)                 0        0                     294.18         12.12
    VBD (1/300 s; 20 iter.)                0        0                       2.28          4.67              ClothTransformer               NeDO (1 iter.)         NeDO (2 iter.)
    GIPC (1/300 s)                         0        0                          0         0.282
    NeDO (ours) (1/300 s; 5 iter.)         0        0                          0         64.98             Figure 22. ClothTransformer [59] and NeDO with 1 and 2 itera-
    NeDO (ours) (1/300 s; 20 iter.)        0        0                          0         28.40
                                                                                                           tions per time step on a T-shirt.
                                   Breakdancing (Fig. 21, bottom)
    ContourCraft (1/300 s)                       544.17        317.50     728.20         0.288
    ContourCraft (1/30 s)                       1712.97        332.97    1573.95         1.070
    SENC (1/300 s)                              4600.44        978.39     894.31         2.220             frame rate is smaller (Tab. 1), since VBD uses the same col-
    SENC (1/30 s)                               1460.06       1223.63     868.79        19.546
    ClothTransformer (1/60 s)                     Failed        Failed     Failed        Failed            lision detection as NeDO, a cost both methods pay equally.
    VBD (1/300 s; 5 iter.)                        Failed        Failed     Failed        Failed
    VBD (1/300 s; 20 iter.)                       Failed        Failed     Failed        Failed            Iteration sweep. Figure 25 illustrates the trade-off between
    GIPC (1/300 s)                                     0             0          0        0.134             visual quality and simulation speed on the two-layer outfit.
    NeDO (ours) (1/300 s; 5 iter.)                Failed        Failed     Failed        Failed
    NeDO (ours) (1/300 s; 20 iter.)                    0             0          0        21.55             Increasing the iteration budget produces progressively more
                                                                                                           natural garment deformation and friction, while reducing
                                                                                                           the frame rate from 71.25 FPS with 4 iterations to 20.63 FPS
which continue iterating from the truncated state, keep both                                               with 32 iterations. This allows the iteration budget to be
garments on the body throughout.                                                                           adjusted to balance visual fidelity and computational cost.

4.4. Convergence and Iteration Analysis                                                                    4.5. Robustness to Resolution, Stiffness Ratio, Mass
We compare NeDO with Block-Jacobi, L-BFGS, Newton-                                                               Ratio, and Extreme Deformation
CG and VBD [9] across a few representative scenes includ-                                                  Traditional solvers each have their characteristic draw-
ing single-layer and multi-layer settings shown on the left                                                backs; we test NeDO against each of them below.
side of Fig. 24. The plots report the average relative residu-                                             Mesh resolution. Local solvers propagate information a
als against iteration count and mean time.                                                                 fixed distance per iteration, so at a fixed budget their error
   Per iteration, NeDO converges comparably to Newton-                                                     grows as the mesh is refined. Figure 26 hangs a beam under
CG. Each iteration takes only 0.37 ms, while a VBD iter-                                                   gravity at three resolutions, from 225 to 501K vertices, with
ation takes 2.43 ms, 6.6× longer. Consequently, at equal                                                   10 iterations per time step. On the finest mesh VBD’s beam
wall-clock time, NeDO reaches a residual two orders of                                                     is about 160% longer than the reference, while NeDO’s is
magnitude lower than VBD, three orders lower than L-                                                       about 12% longer. Like VBD, NeDO’s per-vertex update
BFGS, and four orders lower than Newton-CG. The gap in                                                     reads only the one-ring neighborhood (plus one global step


                                                                                                      9
        ContourCraft




                   VBD




                   NeDO




                              t = 0s                           t = 1s       t = 2s          t = 3s            t = 4s        t = 5s        t = 6s          t = 7s

Figure 23. Full sequence of the comparison with DAT in Fig. 3: ContourCraft, VBD, and NeDO, each combined with DAT, at one-second
intervals.

                                                     100
                                                                                                     NeDO (Ours)
                                Relative Residual




                                                                                                     Block-Jacobi
                                                    10฀1                                             L-BFGS
                                                                                                     Newton
                                                                                                     VBD
                                                    10฀2


                                                    10฀3


                                                    10฀4
                                                           0     25      50        75       100      125            150 0     20         40          60       80      100
                                                                               Iterations                                                 Time (ms)

Figure 24. Average convergence curves (right) for scenes with single-layer and multi-layer garments (left). All methods run with DAT.
Line search is enabled for all methods except NeDO and VBD, which do not require it; the others fail to converge without it.


                                                                                                                                                             NeDO
                                                                                                                                     225 vertices
                                                                                                                                                             VBD

                                                                                                                                                            gravity
                                                                                                                                     11K vertices



                                                                                                                                     501K vertices




 4 iter., 71 FPS     8 iter., 51 FPS                  16 iter., 33 FPS   32 iter., 21 FPS
                                                                                                  Figure 26. Mesh resolution. A beam fixed at its left end and pulled
                                                                                                  by gravity (arrow), at t = 2 s, solved with 10 iterations per time
Figure 25. Effect of iteration budget on the two-layer outfit. From                               step at three resolutions. Dashed outline: reference.
left to right: 4, 8, 16, and 32 iterations per time step.


                                                                                                  converges much faster at high resolution.
scale) in each iteration, yet it has learned an update that                                       Stiffness ratio. Primal solvers slow down when stiff and


                                                                                            10
        (a)          NeDO, 5 iter.          NeDO, 10 iter.        NeDO, 15 iter.
                         5.7 mm                  3.1 mm                1.0 mm




                      VBD, 5 iter.           VBD, 10 iter.          VBD, 15 iter.              t = 0s               0.003 s            0.03 s             4s
                       160.1 mm                133.4 mm               110.2 mm
                                                                                          Figure 28. Recovery from a flattened state. An armadillo
                                                                                          (100 kPa) starts fully flattened, with every tetrahedron degenerate;
       10 kPa                                                                             NeDO with 30 iterations per time step restores its rest shape.
       1 MPa

 (b)      10 kg/m3     1,000 kg/m3                                                               Table 2. Ablation study. Failed denotes divergence.

                                                                                                                                                 ∥∇X G(K) ∥2
                                                                                               Variant                          G ↓ ∥∇X G∥2 ↓                ↓
                                                                                                                                                 ∥∇X G(0) ∥2
                                                                                               Our Selection                  3.284      0.658           0.046
                                                                                               w/o iteration                  4.258     25.652           0.634
                                                                                               w/o current gradient           Failed    Failed           Failed
                     NeDO                                           XPBD
                                                                                               w/o previous gradient          3.282     1.447            0.091
         5 iter.     10 iter.    15 iter.        5 iter.     10 iter.     15 iter.             w/o previous displacement      3.315     1.702            0.198
                                                                                               History length khis = 0        Failed    Failed           Failed
Figure 27. Testing robustness to stiffness and mass ratio, at 5, 10                            History length khis = 2        3.293     0.892            0.047
                                                                                               History length khis = 3        3.293     0.607            0.044
and 15 iterations per time step. (a) An elastic beam sagging with                              History length khis = 5        3.296     0.677            0.048
one side pinned, with segments of 10 kPa and 1 MPa: NeDO (top)
                                                                                               w/ edge                        3.289      0.564           0.036
and VBD (bottom), with mean errors. (b) A hanging beam with
segments of 10 and 1,000 kg/m3 : NeDO (left) and XPBD (right).                                 Context window (0)             3.291      0.728           0.056
                                                                                               Context window (3)             3.290      0.662           0.042
Dashed: converged Newton reference.                                                            Context window (5)             3.284      0.793           0.043
                                                                                               Hinge edges                    3.285      1.365           0.060
                                                                                               w/o scale                      3.398     1.914            0.155
                                                                                               Global scale                   3.282     2.782            0.314
soft materials are mixed. Figure 27a bends a cantilever                                        Per-node scale                 Failed    Failed           Failed
beam whose segments alternate between two stiffnesses a                                        + contact force                3.283      0.631           0.047
factor of a hundred apart. With 15 iterations NeDO is                                          + current position             3.290      0.642           0.043
within 1.0 mm of the converged solution, while VBD is still                                    Material via FiLM              3.287      1.419           0.053
                                                                                               + built-in cloth state         3.298      0.806           0.046
110 mm away.                                                                                   + gradient magnitude input     3.284      0.988           0.069
Mass ratio. Dual solvers converge slowly when heavy and
light parts are coupled. On a hanging beam with a density
ratio of 100 (Fig. 27b), NeDO, trained only on garments, is                               Inputs. Each of the three inputs matters: without the cur-
within 0.5 mm of the converged solution after 5 iterations,                               rent gradient the solver diverges, and removing the previous
where XPBD [38] is 57 mm away.                                                            gradient or the previous displacement raises the ratio from
Extreme deformation. Global solvers are prone to numer-                                   0.046 to 0.091 and 0.198.
ical instability when elements degenerate. NeDO recovers                                  History length. The reference model in Tab. 2 reads one
a volumetric mesh from a fully flattened state, in which ev-                              earlier iteration (khis = 1). With no history (khis = 0)
ery tetrahedron is degenerate (Fig. 18); a Newton solve fails                             the solver diverges, so one iteration of history is necessary.
outright in this case. Figure 28 repeats the flattened-state re-                          A longer window gives a further, smaller gain: khis = 3
covery test of Fig. 18 on an armadillo that is ten times stiffer                          lowers the gradient norm from 0.658 to 0.607 and the ratio
(100 kPa).                                                                                from 0.046 to 0.044 at 1% more parameters, while khis = 2
                                                                                          and 5 show no consistent gain. We use khis = 3.
4.6. Ablations
                                                                                          Message passing. Edge-based message passing [45] lowers
Table 2 reports the objective, the gradient norm, and the                                 the ratio slightly (0.036) at 3× the cost, and adding hinge
ratio of final to initial gradient norm, averaged over four                               edges to the graph hurts. Context window (n) applies the
validation sequences. Except for the history length rows, all                             aggregation of Eq. (5) n times with shared weights, so each
variants, including our selection, are trained with khis = 1.                             vertex reads its n-ring neighborhood: n = 3 or 5 does not
More ablation results can be found in the appendix.                                       help consistently, and to our surprise, n = 0 is only 22%
Iteration. Predicting the time step in a single pass (w/o it-                             worse than the baseline. This means the network is bene-
eration) barely reduces the gradient (ratio 0.634 vs. 0.046).                             fiting more from the gradient and the historical information


                                                                                     11
than from message passing. We keep a single step of mean               at about 1 on a garment with body contact (23,059 vertices)
aggregation over mesh edges (n = 1), which lowers the                  and between 0.7 and 1.1 on the sheet.
ratio from 0.056 to 0.046 at little extra cost.                            We also measured how the step length of a vertex
Scale. The global scale carried across iterations matters:             changes from one iteration to the next. The step shrinks
removing it or predicting it anew at every iteration raises            by a factor of 0.73 when the gradient of the vertex flips, and
the gradient norm three to four times, and a per-node scale            grows by 1.14 to 1.23 when the gradient keeps its direction.
diverges.                                                              The only curvature information available to the network is
Extra inputs. Adding contact forces, current positions,                the change of the gradient after its previous step.
FiLM-based material parameters [44], the cloth state, or the           Momentum. To isolate momentum, we use a quadratic en-
gradient magnitude as inputs helps only marginally or hurts.           ergy on the sheet mesh with Hessian I + kL, where L is the
We keep the simplest option.                                           graph Laplacian. All vertices have the same curvature (ex-
                                                                       cept those on the boundary, which have fewer neighbors), so
5. Why NeDO Works So Well as an Optimizer:                             a Jacobi preconditioner does not help. For condition num-
    Our Take                                                           bers from 102 to 104 , NeDO and CG leave the same energy
                                                                       within a factor of 1.5, more than three orders of magnitude
Per iteration, NeDO converges like Jacobi-preconditioned               below GD (Fig. 29d). For smaller condition numbers, CG
conjugate gradient (PCG), while using one gradient evalu-              is faster.
ation per iteration and no Hessian. We measured what the               Direction. The preconditioner and the momentum give
trained network computes and found the three components                NeDO the convergence of PCG. This does not mean that
of such a solver, all learned from training: a per-vertex step         NeDO takes the same steps as PCG. We compare the steps
length that scales inversely with the curvature of the ver-            of the two methods directly.
tex, which acts as the preconditioner; momentum with the                   The test uses the sheet of Fig. 29a. We first run NeDO
convergence rate of conjugate gradient (CG); and a global              for one time step and record the vertex positions after each
scale that places each step at the energy minimum along the            iteration. Each set of recorded positions is one test state.
update, which acts as the line search.                                 At each test state, each method computes its next step. All
Convergence. Figure 29b compares NeDO with PCG, CG                     methods thus start from the same positions. We then mea-
and gradient descent (GD) on one time step of a hanging                sure how much of the remaining energy the step removes.
sheet (Fig. 29a) with a condition number of 709. The refer-            The remaining energy is the energy above the converged
ence minimum is computed with Newton’s method in dou-                  solution. A value of 1 means that the step reaches the mini-
ble precision. After 30 iterations, NeDO leaves 9.7 × 10−6             mum. An exact Newton step gives 1.
of the initial energy gap, PCG 8.0 × 10−6 , CG 7.1 × 10−5                  One NeDO update removes 0.34 of the remaining en-
and GD 0.14. The three baselines use Hessian-vector prod-              ergy. One PCG step removes 0.32. One GD step with an
ucts and exact line searches. On the garments of Fig. 24, a            exact line search removes 0.20. The NeDO update is thus
NeDO iteration takes 0.37 ms and a VBD iteration 2.43 ms.              slightly better than the PCG step.
Preconditioner. GD moves vertex i by a step of length
                                                                           The NeDO update is also a different direction. The co-
a ∥gi ∥, where gi is the gradient of the vertex and a is the
                                                                       sine between the NeDO update and the PCG step is 0.75,
same for all vertices. A Jacobi preconditioner divides the
                                                                       with the Hessian as the metric. This is an angle of about
gradient by the curvature ci of the vertex, given by its 3 × 3
                                                                       41◦ . A PCG step is a combination of two vectors: the Ja-
Hessian block. The step length is then a ∥gi ∥/ci . One for-
                                                                       cobi direction and the previous update. The Jacobi direction
mula covers the two methods:
                                                                       is the gradient of each vertex divided by the curvature of the
                                  ∥gi ∥                                vertex. These two vectors explain 72% of the NeDO update.
                     ∥∆xi ∥ = a         ,                 (13)         A PCG step cannot produce the other 28%.
                                   ciq
                                                                           To find where the two steps differ, we divide the remain-
where the exponent q states how strongly the step length               ing energy among the deformation modes of the sheet. The
depends on the curvature. With q = 0, the step length does             modes are the eigenvectors of the Hessian at the converged
not depend on the curvature; this is GD. With q = 1, the               solution. The eigenvalue λj of mode j is the stiffness of the
step length is inversely proportional to the curvature; this is        mode. Near the converged solution, the remaining energy
a Jacobi preconditioner.                                               is approximately the sum of the energies of the modes. The
   NeDO receives no Hessian, so its q is not known. We                 energy of mode j is 12 λj zj2 , where zj is the amplitude of the
measure it. At each iteration, we take the step length, the            mode, measured from the converged solution.
gradient and the curvature of every vertex. We then find the               We sort the modes by stiffness and divide them into six
value of q for which Eq. (13) agrees best with these values.           bands, from the softest modes (band 1) to the stiffest modes
Figure 29c shows this value. It settles within four iterations,        (band 6). For each band, Tab. 3 gives the fraction of the en-


                                                                  12
                                                                                                                                                                    100




                                energy above minimum
                                                        100




                                                                                                                                                                                                      best step / step taken
                                                                                                                                                                                                                               20




                                                                                                                                          energy after 30 iter.
                                                                                                                           exact Jacobi
                                                                                                         1                                                                                                                     10




                                                                                           exponent q
                                                       10−2                                                                                                       10−4
                                                                                                                                                                                                                                5
                                                                    GD                                  0.5
                                                                                                                             sheet
                                                       10−4         CG
                                                                                                                             garment                              10−8                  GD                                      2
                                                                    Jacobi-PCG                                                                                                          CG                                                  exact line search
                                                                    NeDO                                 0                                                                              NeDO                                    1
                                                                                                                       gradient descent
                                                       10−6                                                                                                       10−12                                                        0.5
                                                              0      10        20   30                        0       10      20                                       101      102   103       104                                  0     10       20
                                                                        iteration                                     iteration                                              condition number                                               iteration
      (a) Test time step                                          (b) Convergence                                 (c) Preconditioner                                          (d) Momentum                                               (e) Line search


Figure 29. Evidence for the three learned components. (a) The test time step: a sheet with 1,024 vertices and two held corners. The grey
outline shows the flat state at the start. The sheet falls from this state for 0.33 s. (b) Energy above the converged solution of this time step,
relative to the start. (c) Exponent q of Eq. (13), fitted over all vertices at each iteration. (d) Energy left after 30 iterations on a quadratic
energy with Hessian I + kL, relative to the start. (e) Step length that minimizes the energy along the update, divided by the step length
taken, on the sheet.


Table 3. Fraction of the energy in each stiffness band that one step
removes. Band 1 has the softest modes and band 6 the stiffest. The
first row gives the percentage of band energy in the total remaining
energy.

   Band                     1                            2          3          4     5                   6
   Band energy (%)          6                           58         14          7     9                   5
   NeDO                    0.26                        0.32       0.36       0.36   0.35                0.33
   PCG                     0.25                        0.27       0.28       0.32   0.39                0.22



ergy in the band that one step removes. A value of 1 means
that the step removes all of the energy in the band. The first
                                                                                                                           Figure 30. Average relative residual over all time steps on the two-
row of the table gives the percentage of band energy in the
                                                                                                                           layer outfit, comparing NeDO with and without line search.
total remaining energy.
   Table 3 leads to two conclusions. First, NeDO reduces
the energy at a similar rate in soft modes and in stiff modes:                                                             sheet; on the garment with body contact it is 0.71. This fol-
one update removes about one third of the energy in every                                                                  lows from the training loss in Eq. (12): the loss is the energy
band. Second, NeDO surpasses PCG in the soft modes and                                                                     after one update, and its derivative with respect to the scale
is on par with PCG in the stiff modes. In bands 1 to 3,                                                                    vanishes at the minimum along the update. In the first itera-
NeDO removes up to 1.3 times as much energy as PCG.                                                                        tions of a time step the scale is too small, which explains the
These bands hold 78% of the remaining energy. In bands                                                                     slower start in Fig. 29b. Line search is a standard safeguard
4 to 6, NeDO is ahead of PCG in two bands and behind                                                                       in Newton-type solvers for implicit time integration, as it
in one. This agrees with the total result above, where one                                                                 enforces a sufficient decrease at every iteration. Figure 30
NeDO update removes more of the remaining energy than                                                                      shows that NeDO does not need it. Averaged over all time
one PCG step (0.34 against 0.32).                                                                                          steps on the two-layer outfit, adding line search speeds up
   The two methods take different steps, but they arrive at                                                                early convergence and avoids the initial residual increase,
the same state. We also run PCG alone from the same start                                                                  but the residual stagnates after approximately 25 iterations.
state. After 10 iterations, the cosine between the total dis-                                                              Without line search, NeDO keeps reducing the residual and
placement of NeDO and the total displacement of PCG is                                                                     reaches a final residual roughly 3× lower.
0.984. After 20 iterations, it is 0.9996.
Line search. Along the direction of an update, one step                                                                    6. Conclusion
length gives the lowest energy. We call it the best step
length. Figure 29e shows the ratio of the best step length to                                                              We have presented NeDO, a neural iterative solver for cloth:
the step length that NeDO takes. An exact line search gives                                                                a graph network with only 110K parameters reads only the
a ratio of 1. From iteration 4, the median is 0.97 on the                                                                  gradient and displacement history of the incremental poten-


                                                                                                                      13
tial and returns one update of the vertex positions, truncated            [8] Robert Bridson, Ronald Fedkiw, and John Anderson. Robust
after every iteration. It behaves like a real iterative solver                treatment of collisions, contact and friction for cloth anima-
rather than a surrogate: it reaches a residual two orders of                  tion. ACM Transactions on Graphics, 21(3):594–603, 2002.
magnitude lower than VBD in the same wall-clock time,                         3
stays penetration-free where one-shot simulators accumu-                  [9] Anka He Chen, Ziheng Liu, Yin Yang, and Cem Yuksel. Ver-
                                                                              tex block descent. ACM Transactions on Graphics (TOG), 43
late thousands of intersections, and accepts new energies,
                                                                              (4), 2024. 2, 3, 4, 7, 9, 22
meshes and scenes without retraining.
                                                                         [10] Anka He Chen, Jerry Hsu, Ziheng Liu, Miles Macklin, Yin
Limitations. Collision detection and truncation, not
                                                                              Yang, and Cem Yuksel. Offset geometric contact. ACM
the network, dominate the running time, and when
                                                                              Transactions on Graphics, 44(4), 2025. 3
truncation blocks the prescribed body motion, the
                                                                         [11] Anka He Chen, Jerry Hsu, Youssef Ayman, and Miles Mack-
body departs from its animation for that step. Train-
                                                                              lin. Divide and truncate: A penetration and inversion free
ing with truncation in the loop, so that the network
                                                                              framework for coupled multi-physics system. In ACM SIG-
learns to cooperate with the filter, is a natural next step.
                                                                              GRAPH 2026 Conference Papers, New York, NY, USA,
                                                                              2026. Association for Computing Machinery. 2, 3, 5, 17
                                                                         [12] Ruochen Chen, Thuy Tran, and Shaifali Parashar. FNOPT:
References                                                                    Resolution-agnostic, self-supervised cloth simulation using
 [1] Marcin Andrychowicz, Misha Denil, Sergio Gómez,                         meta-optimization with fourier neural operators. In Proceed-
     Matthew W. Hoffman, David Pfau, Tom Schaul, Brendan                      ings of the IEEE/CVF Winter Conference on Applications of
     Shillingford, and Nando de Freitas. Learning to learn by                 Computer Vision, pages 7116–7125, 2026. 2, 3
     gradient descent by gradient descent. In Advances in Neural         [13] Wei Chen, Kelin Li, Dongmyoung Lee, Xiaoshuai Chen, Rui
     Information Processing Systems, 2016. 3                                  Zong, and Petar Kormushev. GraphGarment: Learning gar-
 [2] Jason Ansel, Edward Yang, Horace He, Natalia Gimelshein,                 ment dynamics for bimanual cloth manipulation tasks. arXiv
     Animesh Jain, Michael Voznesensky, Bin Bao, Peter Bell,                  preprint arXiv:2503.05817, 2025. 2
     David Berard, Evgeni Burovski, Geeta Chauhan, An-                   [14] Lawson Fulton, Vismay Modi, David Duvenaud, David I. W.
     jali Chourdia, Will Constable, Alban Desmaison, Zachary                  Levin, and Alec Jacobson. Latent-space dynamics for re-
     DeVito, Elias Ellison, Will Feng, Jiong Gong, Michael                    duced deformable simulation. Computer Graphics Forum,
     Gschwind, Brian Hirsh, Sherlock Huang, Kshiteej Kalam-                   38(2):379–391, 2019. 3
     barkar, Laurent Kirsch, Michael Lazos, Mario Lezcano,               [15] Chris Giles, Elie Diaz, and Cem Yuksel. Augmented vertex
     Yanbo Liang, Jason Liang, Yinghai Lu, CK Luk, Bert Ma-                   block descent. ACM Transactions on Graphics, 44(4), 2025.
     her, Yunjie Pan, Christian Puhrsch, Matthias Reso, Mark                  3
     Saroufim, Marcos Yukio Siraichi, Helen Suk, Michael Suo,            [16] Rony Goldenthal, David Harmon, Raanan Fattal, Michel
     Phil Tillet, Eikan Wang, Xiaodong Wang, William Wen,                     Bercovier, and Eitan Grinspun. Efficient simulation of in-
     Shunting Zhang, Xu Zhao, Keren Zhou, Richard Zou, Ajit                   extensible cloth. ACM Transactions on Graphics, 26(3):49,
     Mathews, Gregory Chanan, Peng Wu, and Soumith Chin-                      2007. 3
     tala. PyTorch 2: Faster Machine Learning Through Dynamic            [17] Daniel Greenfeld, Meirav Galun, Ronen Basri, Irad Yavneh,
     Python Bytecode Transformation and Graph Compilation. In                 and Ron Kimmel. Learning to optimize multigrid PDE
     29th ACM International Conference on Architectural Sup-                  solvers. In Proceedings of the International Conference on
     port for Programming Languages and Operating Systems,                    Machine Learning, pages 2415–2423, 2019. 3
     Volume 2 (ASPLOS ’24). ACM, 2024. 5, 16                             [18] Artur Grigorev, Michael J Black, and Otmar Hilliges. Hood:
 [3] David Baraff. Linear-time dynamics using Lagrange mul-                   Hierarchical graphs for generalized modelling of clothing
     tipliers. In Proceedings of the 23rd Annual Conference                   dynamics. In Proceedings of the IEEE/CVF Conference
     on Computer Graphics and Interactive Techniques (SIG-                    on Computer Vision and Pattern Recognition, pages 16965–
     GRAPH), pages 137–146, 1996. 3                                           16974, 2023. 2, 3, 16
 [4] David Baraff and Andrew Witkin. Large steps in cloth sim-           [19] Artur Grigorev, Giorgio Becherini, Michael Black, Otmar
     ulation. In Proceedings of SIGGRAPH, pages 43–54, 1998.                  Hilliges, and Bernhard Thomaszewski. Contourcraft: Learn-
     3                                                                        ing to resolve intersections in neural multi-garment simula-
 [5] Hugo Bertiche, Meysam Madadi, and Sergio Escalera.                       tions. In ACM SIGGRAPH 2024 Conference Papers, pages
     PBNS: Physically based neural simulation for unsupervised                1–10, 2024. 2, 3, 7, 16
     garment pose space deformation. ACM Transactions on                 [20] Daniel Holden, Bang Chi Duong, Sayantan Datta, and Derek
     Graphics, 40(6):1–14, 2021. 3                                            Nowrouzezahrai. Subspace neural physics: Fast data-driven
 [6] Hugo Bertiche, Meysam Madadi, and Sergio Escalera. Neu-                  interactive simulation. In Proceedings of the ACM SIG-
     ral cloth simulation. ACM Transactions on Graphics, 41(6):               GRAPH/Eurographics Symposium on Computer Animation,
     1–14, 2022. 3                                                            2019. 3
 [7] Sofien Bouaziz, Sebastian Martin, Tiantian Liu, Ladislav Ka-        [21] Jun-Ting Hsieh, Shengjia Zhao, Stephan Eismann, Lucia
     van, and Mark Pauly. Projective dynamics: Fusing constraint              Mirabella, and Stefano Ermon. Learning neural PDE solvers
     projections for fast simulation. ACM Transactions on Graph-              with convergence guarantees. In International Conference
     ics, 33(4), 2014. 3                                                      on Learning Representations, 2019. 3


                                                                    14
[22] Kemeng Huang, Floyd M. Chitalu, Huancheng Lin, and Taku               [37] Miles Macklin. Warp: A High-performance Python Frame-
     Komura. Gipc: Fast and stable gauss-newton optimization                    work for GPU Simulation and Graphics, 2022. NVIDIA
     of ipc barrier energy. ACM Transactions on Graphics, 43(2),                GPU Technology Conference (GTC). 5, 16
     2024. 7                                                               [38] Miles Macklin, Matthias Müller, and Nuttapong Chentanez.
[23] Kemeng Huang, Xinyu Lu, Huancheng Lin, Taku Komura,                        XPBD: Position-based simulation of compliant constrained
     and Minchen Li. StiffGIPC: Advancing GPU IPC for stiff                     dynamics. In Proceedings of Motion in Games, pages 49–
     affine-deformable simulation. ACM Transactions on Graph-                   54, 2016. 3, 11
     ics, 44(3), 2025. 3                                                   [39] Miles Macklin, Kenny Erleben, Matthias Müller, Nuttapong
[24] Navami Kairanda, Marc Habermann, Christian Theobalt,                       Chentanez, Stefan Jeschke, and Viktor Makoviychuk. Non-
     and Vladislav Golyanik. NeuralClothSim: Neural deforma-                    smooth Newton methods for deformable multi-body dynam-
     tion fields meet the thin shell theory. In Advances in Neural              ics. ACM Transactions on Graphics, 38(5):1–20, 2019. 3
     Information Processing Systems, 2024. 3                               [40] Miles Macklin, Kenny Erleben, Matthias Müller, Nuttapong
[25] Ayano Kaneda, Osman Akar, Jingyu Chen, Victoria Ali-                       Chentanez, Stefan Jeschke, and Tae-Yong Kim. Primal/dual
     cia Trevino Kala, David Hyde, and Joseph Teran. A deep                     descent methods for dynamics. Computer Graphics Forum,
     conjugate direction method for iteratively solving linear sys-             39(8):89–100, 2020. 3
     tems. In Proceedings of the International Conference on Ma-           [41] Naureen Mahmood, Nima Ghorbani, Nikolaus F. Troje, Ger-
     chine Learning, pages 15720–15736, 2023. 3                                 ard Pons-Moll, and Michael J. Black. AMASS: Archive of
[26] Tomoyo Kikuchi and Takashi Kanai. Convex collision-free                    motion capture as surface shapes. In International Confer-
     regions. arXiv preprint arXiv:2607.26901, 2026. 3                          ence on Computer Vision, pages 5442–5451, 2019. 16
[27] Lei Lan, Guanqun Ma, Yin Yang, Changxi Zheng, Minchen                 [42] Matthias Müller, Bruno Heidelberger, Marcus Hennix, and
     Li, and Chenfanfu Jiang. Penetration-free projective dynam-                John Ratcliff. Position based dynamics. Journal of Visual
     ics on the GPU. ACM Transactions on Graphics, 41(4),                       Communication and Image Representation, 18(2):109–118,
     2022. 3                                                                    2007. 3
[28] Lei Lan, Zixuan Lu, Chun Yuan, Weiwei Xu, Hao Su,
                                                                           [43] Chaitanya Patel, Zhouyingcheng Liao, and Gerard Pons-
     Huamin Wang, Chenfanfu Jiang, and Yin Yang. JGS2: Near
                                                                                Moll. TailorNet: Predicting clothing in 3D as a function
     second-order converging Jacobi/Gauss-Seidel for GPU elas-
                                                                                of human pose, shape and garment style. In Proceedings of
     todynamics. ACM Transactions on Graphics, 2025. 3
                                                                                the IEEE/CVF Conference on Computer Vision and Pattern
[29] Lise Le Boudec, Emmanuel de Bézenac, Louis Serrano, Ra-                   Recognition, 2020. 3
     mon Daniel Regueiro-Espino, Yuan Yin, and Patrick Galli-
                                                                           [44] Ethan Perez, Florian Strub, Harm de Vries, Vincent Du-
     nari. Learning a neural solver for parametric PDEs to en-
                                                                                moulin, and Aaron Courville. FiLM: Visual reasoning with
     hance physics-informed methods. In International Confer-
                                                                                a general conditioning layer. In Proceedings of the AAAI
     ence on Learning Representations, 2025. 3
                                                                                Conference on Artificial Intelligence, 2018. 12
[30] Minchen Li, Zachary Ferguson, Teseo Schneider, Timothy
                                                                           [45] Tobias Pfaff, Meire Fortunato, Alvaro Sanchez-Gonzalez,
     Langlois, Denis Zorin, Daniele Panozzo, Chenfanfu Jiang,
                                                                                and Peter W. Battaglia. Learning mesh-based simulation
     and Danny M. Kaufman. Incremental potential contact:
                                                                                with graph networks. In International Conference on Learn-
     Intersection- and inversion-free large deformation dynamics.
                                                                                ing Representations, 2021. 2, 3, 11
     ACM Transactions on Graphics, 39(4), 2020. 3
[31] Minchen Li, Danny M. Kaufman, and Chenfanfu Jiang.                    [46] Igor Santesteban, Miguel A. Otaduy, and Dan Casas.
     Codimensional incremental potential contact. ACM Trans-                    Learning-Based Animation of Clothing for Virtual Try-On.
     actions on Graphics, 40(4), 2021. 3, 5                                     Computer Graphics Forum (Proc. Eurographics), 2019. 2
[32] Peizhuo Li, Tuanfeng Y. Wang, Timur Levent Kesdogan,                  [47] Igor Santesteban, Nils Thuerey, Miguel A Otaduy, and Dan
     Duygu Ceylan, and Olga Sorkine-Hornung. Neural gar-                        Casas. Self-Supervised Collision Handling via Generative
     ment dynamics via manifold-aware transformers. Computer                    3D Garment Models for Virtual Try-On. IEEE/CVF Confer-
     Graphics Forum, 43(2), 2024. 3                                             ence on Computer Vision and Pattern Recognition (CVPR),
[33] Zhouyingcheng Liao, Sinan Wang, and Taku Komura. Senc:                     2021. 2, 16
     Handling self-collision in neural cloth simulation. In Eu-            [48] Igor Santesteban, Miguel A. Otaduy, and Dan Casas. SNUG:
     ropean Conference on Computer Vision, pages 385–402.                       Self-supervised neural dynamic garments. In Proceedings of
     Springer, 2024. 2, 3, 7                                                    the IEEE/CVF Conference on Computer Vision and Pattern
[34] Xingyu Lin, Yufei Wang, Zixuan Huang, and David Held.                      Recognition, pages 8130–8140, 2022. 2, 3
     Learning visible connectivity dynamics for cloth smoothing.           [49] Yidi Shao, Chen Change Loy, and Bo Dai. Towards multi-
     In CoRL, pages 256–266, 2021. 2                                            layered 3D garments animation. In Proceedings of the
[35] Tiantian Liu, Sofien Bouaziz, and Ladislav Kavan. Quasi-                   IEEE/CVF International Conference on Computer Vision,
     newton methods for real-time simulation of hyperelastic ma-                pages 14315–14324, 2023. 5
     terials. ACM Transactions on Graphics, 36(3), 2017. 3                 [50] Breannan Smith, Fernando de Goes, and Theodore Kim. Sta-
[36] Matthew Loper, Naureen Mahmood, Javier Romero, Gerard                      ble neo-hookean flesh simulation. ACM Transactions on
     Pons-Moll, and Michael J. Black. SMPL: A skinned multi-                    Graphics (TOG), 37(2):1–15, 2018. 3
     person linear model. ACM Transactions on Graphics, 34(6):             [51] Qingyang Tan, Yi Zhou, Tuanfeng Wang, Duygu Ceylan,
     248:1–248:16, 2015. 16                                                     Xin Sun, and Dinesh Manocha. A repulsive force unit for


                                                                      15
     garment collision handling in neural networks. In European             the number of time steps to simulate. The initial configura-
     Conference on Computer Vision, 2022. 3                                 tion may contain cloth–cloth and cloth–body intersections,
[52] Maxime Tournier, Matthieu Nesme, Benjamin Gilles, and                  which we leave unresolved.
     François Faure. Stable constrained dynamics. ACM Trans-               Training cycle. At each training step, we randomly sam-
     actions on Graphics, 34(4):132:1–132:10, 2015. 3                       ple a batch B of instances from the pool and perform one
[53] Nils Wandel, Stefan Schulz, and Reinhard Klein. Metamizer:             optimization iteration for each. For instance b, the network
     a versatile neural optimizer for fast and accurate physics sim-        predicts a displacement ∆Xb (θ) from the current gradient
     ulations. In International Conference on Learning Represen-            and the history of previous gradients and updates. We eval-
     tations (ICLR), 2025. 2, 3
                                                                            uate the incremental potential at the updated configuration
[54] Huamin Wang. A Chebyshev semi-iterative approach for
                                                                            and use it as the training objective, as given in the main
     accelerating projective and position-based dynamics. ACM
                                                                            text. We backpropagate through the current optimization it-
     Transactions on Graphics, 34(6), 2015. 3
                                                                            eration only. To balance the learning signal across instances
[55] Huamin Wang and Yin Yang. Descent methods for elastic
     body simulation on the GPU. ACM Transactions on Graph-
                                                                            at different stages of optimization, we normalize the back-
     ics, 35(6), 2016. 3                                                    ward gradients independently for each instance. The result-
[56] Tianyu Wang, Jiong Chen, Dongping Li, Xiaowei Liu,                     ing parameter gradients are averaged across the sampled in-
     Huamin Wang, and Kun Zhou. Fast GPU-based two-way                      stances, and the updated instances are returned to the pool.
     continuous collision handling. ACM Transactions on Graph-                  Each time an instance is sampled, it advances by one
     ics, 42(5), 2023. 3                                                    optimization iteration. After the prescribed number of iter-
[57] Longhua Wu, Botao Wu, Yin Yang, and Huamin Wang. A                     ations, we commit the candidate configuration as the new
     safe and fast repulsion method for GPU-based cloth self col-           simulation state and advance to the next physical time step.
     lisions. ACM Transactions on Graphics, 40(1), 2020. 3                  The optimization iteration budget per time step is sampled
[58] Kaifeng Zhang, Baoyu Li, Kris Hauser, and Yunzhu Li.                   at initialization and remains fixed throughout the instance.
     Adaptigraph: Material-adaptive graph-based neural dynam-               An instance is reinitialized when it has simulated its number
     ics for robotic manipulation. In RSS, 2024. 2                          of substeps or becomes numerically unstable.
[59] Yu Zhang, Yidi Shao, Wenqi Ouyang, Yushi Lan, Zhexin                   Sampling ranges. For each training instance, we sam-
     Liang, Chengrui Wu, Xudong Xu, and Xingang Pan. Cloth-                 ple cloth density ρ ∈ [0.1, 1.0], membrane parameters
     transformer: Unified latent-space transformers for scalable            µ ∈ [5, 25] and λ ∈ [10, 50], bending stiffness kb ∈
     cloth simulation. In Advances in Neural Information Pro-
                                                                            [10−6 , 0.005], and friction coefficient µf ∈ [0.1, 1.5].
     cessing Systems, 2026. 2, 3, 7, 8, 9
                                                                            Body-shape parameters are sampled within [−3, 3]. The
[60] Chengfeng Zhao, Junbo Qi, Yulou Liu, Zhiyang Dou,
                                                                            iteration budget is randomly selected from {10, 20, 30} at
     Minchen Li, Taku Komura, Ziwei Liu, Wenping Wang,
     and Yuan Liu. UNIC: Neural garment deformation field                   initialization and remains fixed throughout the instance.
     for real-time clothed character animation. arXiv preprint              Curriculum. To stabilize early training, we use a cur-
     arXiv:2603.25580, 2026. 3                                              riculum over the rollout horizon (the number of physical
                                                                            time steps simulated before an instance is reinitialized),
                                                                            drawn from {1, 2, 4, 8, 16, 32, 64, 128}. Training begins
A. Training Details                                                         with only horizon 1 enabled and unlocks the next longer
                                                                            horizon every 5,000 training steps, maintaining a sliding
Training set. We use 56 CMU MoCap sequences from
                                                                            window of at most the 6 longest unlocked horizons (yield-
AMASS [41], represented as SMPL [36] parameters and
                                                                            ing {4, 8, 16, 32, 64, 128} after 35,000 steps).
resampled to 1/300 s using quaternion SLERP (≈4 min
in total). The 15 single-layer garment templates (7 from
HOOD [18], 8 from ContourCraft [19]; Fig. 31) have
                                                                            B. Implementation Details
971–12,146 vertices (mean 5,185) and 1,758–23,949 tri-                      Simulation and toolchain. We implement the network
angles (mean 10,183). We initialize garments on posed                       in PyTorch [2] and use NVIDIA Warp [37] for GPU-
SMPL bodies using linear blend skinning (LBS), follow-                      accelerated gradient computation, collision detection, and
ing HOOD [18], which adopts the diffused body model of                      DAT truncation. Collision detection is triggered dynami-
Santesteban et al. [47]. No simulated cloth trajectories are                cally whenever the accumulated displacement of any point
used for supervision, and multi-layer outfits are reserved for              reaches half of 85% of the collision query radius (see
evaluation.                                                                 Tab. 4). Unless otherwise specified, the simulation time step
Training pool. We maintain a pool of P simulation in-                       is set to 1/300 s.
stances during training. To initialize an instance, we ran-                 Friction. For each contact pair p with normal load Np =
domly select a motion sequence and a garment, place the                     |∂Ep /∂dp |, the smoothed Coulomb potential is
garment on the posed body with LBS, and sample material
parameters, a friction coefficient, an iteration budget, and                                 Ef,p = µf Np ψ(∥up ∥) ,                (14)


                                                                       16
Figure 31. Our training set. The figure shows all garments in our training set and a selection of representative human body poses. The
garments are deformed using Linear Blend Skinning (LBS).


where µf is the friction coefficient, up is the relative tan-         Inference acceleration. During inference, cloth states and
gential displacement of the pair over the time step, and ψ is         gradients are stored in FP32, while the network runs in
a smooth approximation of the norm near zero. Specifically,           FP16. We compile the network with torch.compile
we use                                                                and capture the iterative solver in a CUDA Graph to reduce
                 (                                                    kernel-launch overhead. Performance statistics, simulation
                   s2 /ϵ − s3 /(3ϵ2 ), 0 ≤ s < ϵ,
          ψ(s) =                                         (15)         parameters, and solver iteration budgets are summarized in
                   s − ϵ/3,             s ≥ ϵ,                        Tab. 4.
where ϵ = hvϵ is the smoothing displacement threshold, h              Inference pipeline with DAT. Algorithm 1 presents the in-
is the time step, and vϵ is the friction-smoothing velocity.          ference pipeline for one simulation time step with DAT [11].
Plasticity. The plastic examples (Fig. 16) use an elastoplas-         We apply DAT to both the initial inertial prediction and the
tic bending energy. For each hinge with dihedral angle θ,             displacement predicted by the network at each optimization
the incremental elastoplastic potential is                            iteration. Collision detection is performed dynamically dur-
              hk                                                      ing optimization. After DAT truncation of each predicted
                 θ                  2    kθ H             2           displacement, we correct the predicted scale and update the
    Φ = min        (θ − pn − ∆p) +            (αn + |∆p|)
          ∆p    2                         2                           optimization history using the actual displacement rather
                              i
                + kθ θy |∆p| ,                                        than the predicted one.
                                                                      Multi-object simulation with DAT. Collision detection
                                                          (16)
                                                                      and the evaluation of contact and friction energies are per-
where the three terms are the elastic bending energy, the
                                                                      formed on the combined mesh, coupling the objects through
hardening energy, and the plastic dissipation. Here pn is
                                                                      contact gradients. NeDO’s computation of the global scale
the plastic rest angle and αn the accumulated plastic rota-
                                                                      st,(k) is applied independently to each object with shared
tion at the previous time step, ∆p is the incremental plastic
                                                                      network weights. The predicted displacements are concate-
rotation, kθ is the bending stiffness weight, H is the linear
                                                                      nated and jointly truncated by DAT. The truncated displace-
isotropic hardening coefficient, and θy is the initial yield
                                                                      ments are then split into per-object displacements for scale
angle.
                                                                      correction and history updates.
Network and training. The network uses 96-dimensional
latent features and has 113,574 learnable parameters. The
                                                                      C. Profiling
encoder and output heads are two-layer MLPs, and the ag-
gregation block uses LayerNorm with a 4×-expanded two-                Figure 32 presents the computation time breakdown per
layer MLP. We train the network for 5 × 105 steps using               simulation step during the inference phase on the Two lay-
Muon with cosine learning-rate decay from 10−4 to 10−7 .              ers scene of the main text, with 10 iterations per time step.
Training with a batch size of 8 and a pool of 12 simulation           The chart reveals that traditional components such as colli-
instances takes 98 minutes. We conduct all experiments on             sion detection (53.5%) and the Divide and Truncate (DAT)
a single NVIDIA RTX 4090 GPU.                                         step (11.4%) constitute the primary computational cost. No-


                                                                 17
          Table 4. Simulation parameters and performance results for NeDO (ours). Effective FPS uses a 60 Hz rendering target.

                                 Number of            Stiffness Cloth contact Body–cloth contact Simulation                       Time per step Eff.
Experiment                       Vert. Tri./Tet.      λ     µ kc µf rc (mm) kc µf rc (mm) h (s)          Iter.            rq (mm) avg./max. (ms) FPS
Two layers (Fig. 21, top)        23.1K   45.4K        25    15   1e3   0.8   2           2e3   0.7    5   1/300   5       7       3.08/4.74      64.98
Two layers (Fig. 21, top)        23.1K   45.4K        25    15   1e3   0.8   2           2e3   0.7    5   1/300   20      7       7.04/10.81     28.40
Breakdancing (Fig. 21, bottom)   14.0K   27.4K        20    10   1e3   0.6   2           1e3   0.6    3   1/300   5       7       4.80/70.93     –
Breakdancing (Fig. 21, bottom)   14.0K   27.4K        20    10   1e3   0.6   2           1e3   0.6    3   1/300   20      7       9.28/17.22     21.55
Dance (Fig. 5a)                  16.3K   31.7K        21    11   1e3   0.6   2           1e3   0.6    2   1/300   10      8       3.57/8.94      55.94
Basketball (Fig. 33)             21.0K   41.1K        20    10   1e3   0.6   2           1e3   0.6    2   1/300   15      7       10.36/16.53    19.30
Hanging (Fig. 37)                38.2K   75.4K        100   60   1e3   0.8   2           2e3   0.6    2   1/300   8       7       7.02/31.67     28.47
Cartwheel (Fig. 35)              7.8K    15.5K        30    20   1e3   0.6   2           3e3   0.35   5   1/300   5       7       1.63/3.11      122.90
Ballet (Fig. 3)                  20.8K   40.9K        22    12   1e3   0.8   2           1e3   0.8    4   1/300   5       7       3.41/13.19     58.67
Jump (Fig. 38)                   8.4K    16.5K        20    12   1e3   0.5   2           2e3   0.3    8   1/300   5       10      1.53/3.92      130.78
Franka (Fig. 15)                 6.4K    12.7K        40    25   3e2   0.3   2           1e3   0.8    5   1/300   5       7       1.49/4.70      134.04
Kick (Fig. 5b)                   30.5K   58.7K        42    22   1e3   0.6   2           1e3   0.6    2   1/300   15      10      14.68/30.43    13.62
Rumba (Fig. 41)                  15.7K   29.5K        25    12   1e3   0.6   1           2e3   0.5    5   1/300   5       6       2.61/5.44      76.68
Twist (Fig. 13)                  2.5K    4.8K         50    50   1e3   0.2   1.5         –     –      –   1/300   5       2       1.39/2.72      143.96
Sphere (Fig. 14)                 13.0K   25.0K        40    20   1e3   0.6   2           1e3   0.6    2   1/300   15      12      2.99/5.46      66.81
Cup forming (Fig. 16, top)       1.7K    3.2K         60    30   1e3   0.4   2           3e3   0.05   5   1/300   25      6       3.48/34.54     57.54
Crumple drop (Fig. 16, bottom)   3.7K    7.2K         60    30   1e3   0.6   1           3e3   0      6   1/300   10∼75   6       6.31/87.14     31.70
Squishy ball (Fig. 17)           76.3K   181.0K tet   143   36   1e3   0.6   2           1e3   0.6    2   1/300   15∼30   3.5     28.00/137.67   7.14



                                                                                        placement by the previous scale and the gradients by the
                 10.7%                                                                  RMS of the current gradient over the mesh. RMS displace-
                                                Collision Detection                     ment norm. divides the previous displacement by its RMS
         11.4%
                                                Gradients                               over the mesh instead, and diverges. Per-node gradient
                                                Network Forward                         norm. divides the gradient of each vertex by its own mag-
                             53.5%
        15.8%                                   Divide and Truncate                     nitude. It reduces the gradient norm (0.490 vs. 0.658), but
                                                Others                                  nearly doubles the median gradient norm over the validation
                8.5%
                                                                                        sequences (0.121 vs. 0.062).
                                                                                        Scale. The per-node scale of the main text diverges. Per-
                                                                                        node scale, k-ring context predicts the scale of a vertex from
Figure 32. Computation time breakdown per simulation step on                            the mean feature of its k-ring neighborhood, for k from 1 to
the Two layers scene.                                                                   32, and also diverges.
                                                                                        Latent width. Latent width is the dimension of the latent
                                                                                        features; our selection uses 96. Narrower networks (16 to
tably, the network forward pass accounts for only 15.8% of                              64) raise the gradient norm (0.795–1.263 vs. 0.658). Wider
the total time, with gradients and other operations consum-                             networks do not improve consistently: a width of 192 low-
ing 8.5% and 10.7% respectively. This distribution demon-                               ers the gradient norm to 0.520, while 128 and 256 raise it to
strates that the network inference imposes a moderate and                               0.770 and 0.829. A wider network also makes every itera-
manageable overhead, effectively integrating into the simu-                             tion more expensive, so we keep 96.
lation pipeline without becoming a performance bottleneck.

D. More Ablations
Table 5 reports variants that are not in the ablation table of
the main text, with the same metrics, averaged over the four
validation sequences. No converged variant dominates our
selection: variants with a marginally lower objective (by
less than 1%) incur substantially higher gradient norms and
ratios.
Message passing. Attention replaces the mean over the one-
ring neighbors with attention over the same neighbors. It
gives a similar ratio (0.043 vs. 0.046) and a slightly higher
gradient norm (0.699 vs. 0.658).
Network inputs. Our selection divides the previous dis-


                                                                                   18
Figure 33. Basketball. A hooded jacket over a top and a skirt during crouches, turns and lunges. Time runs from left to right.




       Figure 34. Breakdancing. A hoodie over a top and shorts through tumbling, an inverted pose and the landing.




            Figure 35. Cartwheel. A jumpsuit through a cartwheel with fully inverted poses, followed by a leap.




                   Figure 36. Ballet. A shawl over a long dress during a dance with high kicks and leaps.




                                                             19
Figure 37. Hanging. A long open robe hanging loosely over a dress while the character leans back, recovers and hangs.




                            Figure 38. Jump. A sleeveless dress during a run with leaps.




         Figure 39. Dance. A sweater tucked into trousers held by suspenders, through crouches and jumps.




             Figure 40. Kick. Differently colored fabric panels are joined by an unseen stitching energy.




                                                         20
Figure 41. Rumba. Differently colored fabric panels are joined by an unseen stitching energy.




 Figure 42. Two layers. A jacket over a dress while the character walks up and down stairs.




                                             21
 ALGORITHM 1: One Time Step of NeDO with
 DAT for Multiple Interacting Deformable Objects
     Input: {Mb , XtbP    , Vbt , Hb }M
                                      b=1 : meshes, states, and histories;
            G(X) =          b Gb (Xb ) + Ec (X) + Ef (X): combined
            potential;
            θ: shared NeDO parameters;
            ag : gravitational acceleration;
            h: time-step size; K: iteration budget;
            rc , rq , γ: contact/query radii; DAT relaxation ratio.
     Output: {Xt+1 b    , Vbt+1 , Hb }Mb=1 : accepted states and updated
              histories.
     // Concatenate states
       t                  M        t
 1 X ← Concatb=1 (Xb )
       t                  M        t
 2 V ← Concatb=1 (Vb )
               t           t              2
 3 Y ← X + hV + adaptive(h ag ) [9]
   // The positions at the previous collision detection, used for the
     maximum-displacement truncation of DAT.
                 t
 4 Xanchor ← X
                                                                                                    Table 5. Ablation study. Failed denotes divergence.
    // M is the concatenated topology, M = ConcatM b=1 (Mb )
 5 (Cvt , Cee ) ← CollisionDetection(Xanchor , M, rq )
       t,(0)                                                                                                                                       ∥∇X G(K) ∥2
 6 X         ← DATProject(Y, Xt , Xanchor , Cvt , Cee , rq , γ)                                  Variant                          G ↓ ∥∇X G∥2 ↓                ↓
                                                                                                                                                   ∥∇X G(0) ∥2
 7 for k = 0, . . . , K − 1 do
             // When a vertex moves out of its maximum allowance, redo                           Our selection                  3.284      0.658           0.046
               collision detection.
                           t,(k)
                                                                                                 Attention                      3.301      0.699           0.043
 8         if maxi ∥Xi         − Xanchor,i ∥2 ≥ rq γ/2 then
 9                Xanchor ← Xt,(k)                                                               RMS displacement norm.         Failed    Failed           Failed
10                (Cvt , Cee ) ← CollisionDetection(Xanchor , M, rq )                            Per-node gradient norm.        3.290     0.490            0.052
11         end                                                                                   Per-node scale, k-ring context Failed    Failed           Failed
12         gt,(k) ← ∇X G(Xt,(k) ; Y, Xt , M, Cvt , Cee , rc )
                                                                                                 Latent width 16                3.260      1.066           0.065
            // Independent inference with shared weights
                                                                                                 Latent width 24                3.255      1.125           0.066
13         for b = 1, . . . , M do
                        t,(k)    t,(k)                                                           Latent width 32                3.277      0.795           0.050
14                (∆Xb        , sb     )←                                                        Latent width 64                3.279      1.263           0.055
                    NeDOθ (Sliceb (gt,(k) ), Hb ; Mb )                                           Latent width 128               3.285      0.770           0.043
15         end                                                                                   Latent width 192               3.285      0.520           0.039
                                                  t,(k)                                          Latent width 256               3.285      0.829           0.048
16         ∆Xt,(k) ← ConcatM
                           b=1 (∆Xb                       )
            // Combine truncation and per-body updates
17         Xt,(k+1) ← DATProject(Xt,(k) +
              ∆Xt,(k) , Xt,(k) , Xanchor , Cvt , Cee , rq , γ)
18         for b = 1, . . . , M do
                     t,(k)
19               δXb         ← Sliceb (Xt,(k+1) − Xt,(k) )
                     t,(k)             t,(k)       t,(k)          t,(k)
20                  sb   ← Πs (sb              , ∆Xb          , δXb       )
21                  Hb ←
                                                                      t,(k)     t,(k)
                     UpdateHistory(Sliceb (gt,(k) ), δXb                      , sb      )
22         end
23 end
       t+1          t,(K)
24 X      ←X
25 for b = 1, . . . , M do
26         Xt+1
            b   ← Sliceb (Xt+1 )
            t+1
27         Vb   ← (Xt+1
                     b    − Xtb )/h
28 end
                   t+1
29 return {Xb            , Vbt+1 , Hb }M
                                       b=1




                                                                                            22
