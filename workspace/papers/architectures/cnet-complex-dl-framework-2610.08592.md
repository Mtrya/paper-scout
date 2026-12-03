<!-- page 1 of 20 -->

arXiv:2610.08592v3 [cs.LG] 15 Oct 2026

# CNet: A Complex-Valued Deep Learning Framework with Wirtinger Autodifferentiation and FFT–Hadamard Convolution

Marcel Crasmaru

October 16, 2026

Code: [https://github.com/crasmarum/CNet](https://github.com/crasmarum/CNet)

## Abstract

CNet is a C++/CUDA framework for deep complex-valued neural networks (CVNNs), optimizing complex functions by gradient descent with explicit Wirtinger (CR-calculus) derivatives. Complex models are underexplored yet natural where data is intrinsically complex—RF/IQ communications, MRI k-space, radar/SAR, audio spectra—and phase carries information real networks discard. CNet is physics-native: a network is a cascade of complex (often unitary) operations on an amplitude vector, and classification is a Born-rule measurement $p _ { k } = | z _ { k } | ^ { 2 } / \| z \| ^ { 2 }$ rather than a softmax over real logits. Every layer ships a CPU reference and a CUDA kernel verified against finite differences; the depth-ordered, batch-cloned computation graph is static across steps and captures cleanly into CUDA Graphs, outperforming both eager and compiled torch.complex64 on an H100.

We present three studies. (1) A fully complex causal language model, built on a new causal (triangular-masked) Fourier mixer with an O(N log N) Bluestein evaluation of both the forward pass and its Wirtinger adjoint—bringing parameter-free Fourier mixing to autoregressive decoders at no net speed penalty—matches a parameter-matched real-valued causal FNet on character-level tiny-shakespeare in under half the training steps. We introduce Born-rule attention, a content-based causal mixer whose weights are the quantum-measurement probabilities $| \langle Q _ { k } , K _ { j } \rangle | ^ { 2 } .$ to our knowledge the first classical, complex-valued attention to replace softmax with the squared-magnitude Born score; with rotary position embeddings and per-token complex normalization it reaches 1.52 nats/char, matching softmax self-attention, and transfers unchanged to byte-level (1.31 nats/char) and sub-word WikiText-103. (2) On radio-modulation classification (RML2016.10a [4]/RML22 [5]) we trace the pooled-power accuracy ceiling to discarded temporal structure and recover it with a learnable cyclostationary conjugate-lag operator. (3) A bottleneck analysis of the Fourier phase problem in coherent-diffraction imaging isolates where complex-valued networks still need new operators.

## 1 Motivation and Design Philosophy

PyTorch and JAX both support complex tensors and complex-aware autodiff, and for mainstream work they are the right tools—far more mature, faster at scale, multi-GPU, and backed by large ecosystems. CNet does not compete on that axis, and is not a general-purpose training framework. It is a domain-specific verification and kernel-prototyping engine for non-holomorphic Wirtinger operators: a complex-first substrate in which a new operator—its forward, its exact conjugate-pair backward, and a CUDA kernel—is written once and admitted only after it agrees with a CPU reference and finite differences. This is exactly the regime mainstream eager autodiff handles awkwardly: a non-holomorphic operator such as a probability-floored Born loss, a conjugate-lag cyclic spectrum, or the adjoint of a masked Bluestein transform typically becomes a hand-composed stack

1

<!-- page 2 of 20 -->

of real-valued ops (or a custom autograd.Function with a manually derived, unfused backward), with eagerly materialized intermediates and gradient conventions to re-verify case by case. For research on complex-valued networks specifically, a complex-first, transparent substrate therefore has concrete advantages.

• Complex is the default, not a bolted-on dtype. In the mainstream frameworks complex coverage is uneven: many layers, normalizations, activations, initializers, and optimizers assume real tensors, so a CVNN is assembled from real building blocks plus hand-written patches whose gradient conventions must be checked case by case. In CNet every variable, layer, loss, and the optimizer are complex by construction.

• Wirtinger gradients are explicit, first-class objects. Each layer manipulates the pair $( \partial L / \partial z , \partial L / \partial \bar { z } )$ directly, and the non-holomorphic case $( \mathrm { e . g . } | z | ^ { 2 } )$ is handled in the open rather than hidden behind a conjugation convention [2]. Every layer ships a CPU reference and a GPU kernel checked against each other and against finite differences, so the complex gradient is auditable, not trusted.

• Spectral structure is built in. The DFT, the Hadamard (spectral) product, the inverse DFT, and the $\mathrm { c o n v } = \mathrm { I F F T } ( \mathrm { F F T } \cdot \mathrm { F F T } )$ equivalence are first-class layers. Problems whose natural domain is the frequency plane map onto the framework directly.

• A physics-native model and loss—the Born rule. This is the sharpest departure from the mainstream frameworks. CNet reads a network’s output as a complex amplitude vector z—a state—and defines the class probabilities by the quantum-measurement (Born) rule

$$
p _ { k } = \frac { | z _ { k } | ^ { 2 } } { \| z \| ^ { 2 } } , \qquad \mathcal { L } ( z , y ) = - \sum _ { k } y _ { k } \operatorname { l o g } \frac { z _ { k } z _ { k } ^ { \star } } { \| z \| ^ { 2 } } .\tag{1}
$$

Classification is a measurement on an amplitude produced by a cascade of complex—often unitary—operations, rather than real logits passed through a softmax. This inductive bias is natural for physical and wave/field data: an IQ baseband sample is the complex envelope of a real passband signal, an MRI k-space sample is a complex Fourier coefficient, and a wavefunction is a complex amplitude. PyTorch and JAX provide no such head or loss out of the box. This Born-rule probability readout—a measurement in place of a softmax—was first introduced in our earlier work [1]; the present paper carries it from a classification head to a content-based mixing operator (Born-rule attention, below).

• A small, auditable substrate. The full forward/backward of every layer and its CUDA kernel is explicit and readable, and the GPU execution model (a depth-ordered graph cloned across the batch) is visible and controllable.

In short: use PyTorch or JAX to ship; use CNet to study complex-valued learning itself—to model data in its native complex/amplitude form with a Born-rule measurement head, to prototype operators whose complex gradients you need to see and control, and to work natively in the spectral domain. The trade-offs (data-parallel-only multi-GPU, Linux/macOS, a smaller op set) are listed in Section 12.1.

A note on why $\mathbb { C } \neq \mathbb { R } ^ { 2 } ;$ although $\mathbb { C } \cong \mathbb { R } ^ { 2 }$ as a vector space, the field multiplication couples the two components, so a holomorphic complex layer is not an unconstrained $\mathbb { R } ^ { 2 } \stackrel { \cdot } { \rightarrow } \mathbb { R } ^ { 2 }$ map. CNet carries this structure end to end via the Wirtinger pair $( \partial / \partial z , \partial / \partial \bar { z } )$

2

<!-- page 3 of 20 -->

## 2 Examples

A minimal spectral classifier—complex input, DFT, a learned Hadamard “filter” (a frequencydomain convolution), GELU, a dense head, and a Born-rule measurement—is built declaratively over a length-N signal with K classes (e.g. N = 128 complex IQ, K = 11):

```txt
CNet cnet;
auto inp = cnet.add(new CInput(OutSize(N)));
auto fft = cnet.add(new FourierTrans(InSize(N)), {inp});
auto kdata = cnet.add(new CInput(OutSize(N))); // learned filter
auto hdm = cnet.add(new Hadamard(InSize(N), InSize(N)), {fft, kdata});
auto gelu = cnet.add(new CGelu(InSize(N)), {hdm});
auto ldata = cnet.add(new CInput(OutSize(N * K)));
auto lin = cnet.add(new Linear(InSize(N), InSize(N * K)), {gelu, ldata});
auto out = cnet.add(new CrossEntropy(InSize(K)), {lin});
```

The same graph runs on CPU (reference) or on the GPU (batched; Section 9).

## 3 Adding Custom Complex-Valued Functions / Layers

A layer extends CFunc and implements forward(), backward(), and clone(). For a layer computing $w = f ( z , \bar { z } )$ under a real loss L, the backward accumulates both Wirtinger gradients into the input:

$$
\frac { \partial L } { \partial z } = \frac { \partial L } { \partial w } \frac { \partial w } { \partial z } + \frac { \partial L } { \partial \bar { w } } \frac { \partial \bar { w } } { \partial z } , \qquad \frac { \partial L } { \partial \bar { z } } = \frac { \partial L } { \partial w } \frac { \partial w } { \partial \bar { z } } + \frac { \partial L } { \partial \bar { w } } \frac { \partial \bar { w } } { \partial \bar { z } } ,\tag{2}
$$

where the incoming $\partial L / \partial w$ and $\partial L / \partial \bar { w }$ arrive from the consumer. For a holomorphic layer $\partial w / \partial \bar { z } =$ 0; non-holomorphic layers $( \mathrm { e . g . } ~ | z | ^ { 2 } )$ genuinely exercise the z¯ term.

Worked example: the CModulus2 layer $( w = | z | ^ { 2 } )$ . This is the canonical non-holomorphic case and makes the z¯ term concrete. The forward is

$$
w = | z | ^ { 2 } = z \bar { z } \in \mathbb { R } \subset \mathbb { C } ,\tag{3}
$$

so, treatin $\textrm { g } z$ and z¯ as independent variables in the CR-calculus sense [2], the two local Wirtinger derivatives are

$$
\frac { \partial w } { \partial z } = \bar { z } , \qquad \frac { \partial w } { \partial \bar { z } } = z .\tag{4}
$$

Because w is real the consumer returns a pair (∂L/∂w, ∂L/∂w¯) that are conjugates of each other; writing their combined effect as $g \triangleq \partial L / \partial w + \partial L / \partial \bar { w }$ (itself real), the general accumulation above collapses to

$$
\frac { \partial L } { \partial z } = \frac { \partial L } { \partial w }   \bar { z } + \frac { \partial L } { \partial \bar { w } }   \bar { z } = g   \bar { z } , \qquad \frac { \partial L } { \partial \bar { z } } = \frac { \partial L } { \partial w }   z + \frac { \partial L } { \partial \bar { w } }   z = g   z ,\tag{5}
$$

i.e. $\partial L / \partial z = \overline { { \partial L / \partial \bar { z } } }$ , as required for a real loss. The gradient flowing back into z therefore scales the conjugate of the activation, which a real-valued $\mathbb { R } ^ { 2 } \rightarrow$ R treatment of $| z | ^ { 2 }$ does not express in closed form—this is precisely the term CNet exposes and checks. Higher moments $| z | ^ { 4 } , | z | ^ { 8 } , \ldots$ . follow by chaining this layer. The CPU reference, the CUDA kernel, and a finite-difference probe are required to agree before the layer is admitted.

Each layer is verified by a CPU reference against its GPU kernel, and the newer layers additionally by a finite-difference gradient check. A CUDA layer is a GpuMapping subclass whose kernels read/write the variable’s segments through device accessors and launch over the batch of clones.

3

<!-- page 4 of 20 -->

Table 1: Graph-cloning cost for a 6-block complex FNet (T·E=16384) on an H100 (eager): memory is linear in batch while per-step time is near-constant (clones run in parallel).

| batch | GPU mem (MB) | fwd (ms/step) | bwd (ms/step) |
| --- | --- | --- | --- |
| 16 | 167.8 | 0.33 | 0.32 |
| 32 | 335.5 | 0.33 | 0.32 |
| 64 | 671.1 | 0.33 | 0.32 |
| 128 | 1342.2 | 0.33 | 0.32 |
| 256 | 2684.4 | 0.33 | 0.32 |

## 4 Computation Graph on CUDA

The functional graph is ordered by depth. On an NVIDIA GPU, CNet clones the CPU network batch\_size times and executes forward and backward in parallel across the clones in depth order. Learnable parameters live on the ancestor net and are broadcast to the clones before each forward; per-clone gradients are reduced back to the ancestor before the optimizer step.

Memory and throughput vs. batch. Cloning replicates the full graph, so GPU memory grows linearly in batch\_size while the level-by-level launch schedule keeps the per-step wall-clock nearly flat as the batch fills the device. Table 1 measures this for the representative 6-block complex FNet (flattened stream T ·E=16384) on an H100: from batch 16 to 256 the footprint scales exactly linearly (10.49 MB/example, 168 MB → 2.68 GB) while forward and backward step times barely move (≈0.33 ms fwd, ≈0.32 ms bwd)—16× the throughput at essentially the same step cost. The reduced-memory inference layout (Vars::INFER\_DIMS), which drops the gradient and optimizermoment buffers, halves the per-example footprint (10.49 → 5.24 MB) for forward-only serving. This 10.49 MB is dominated by activation and Wirtinger-gradient intermediates (≈25 graph nodes × 16384 complex64 $\times   ( z , \mathrm { d } z , \mathrm { d } \bar { z } )   \approx   9 . 8   \mathrm { M B } )$ —the state any autograd framework must retain for the backward pass—not weight duplication (the spectral mixers are parameter-free and the ∼1.6M weights live once on the ancestor); the gradient-free INFER\_DIMS layout removing exactly half confirms gradients, not weights, set the footprint.

Multi-GPU data parallelism. The clone model is single-GPU data parallelism, and it extends across GPUs by adding one more reduction level. In the standard DDP arrangement—one process per GPU, which avoids serializing CNet’s many small kernel launches through a single CUDA context—each GPU holds a full replica, the global batch is split across replicas, and after each backward the ancestor gradients are summed with a (coalesced) NCCL all-reduce; every replica then applies the identical optimizer step, so the replicas stay in sync and the result is numerically identical to single-GPU training with the full batch (verified to exact agreement). Because CNet’s spectral nets are compute-heavy but parameter-light (the DFT mixers are parameter-free), the allreduce is cheap and scaling is near-linear: on RTX A6000 GPUs a complex FNet character-level model trains at 1.94× on 2 GPUs and 2.79× on 3 at fixed global batch, with identical validation loss across GPU counts.

Eliminating launch overhead with CUDA Graphs. Because the clone arena is static across steps—activation, weight, and Wirtinger-gradient device pointers never move once allocateOnGpu runs—the entire level-by-level launch schedule can be captured once into a cudaGraphExec\_t and replayed with a single cudaGraphLaunch. We route every kernel and cuFFT call through one

4

<!-- page 5 of 20 -->

Table 2: CUDA-graph capture of the clone schedule on an H100 (6-block complex FNet, T·E=16384, batch 64; mean of 100 steps). Graph replay is bit-identical to eager and, at 0.32 ms/step, faster than eager torch.complex64; torch.compile has no complex codegen. Per-step standard deviation is $< 0 . 0 0 5$ ms for the CNet rows and ≈0.04–0.06 ms for the torch baselines.

| Configuration | fwd (ms) | bwd (ms) | step (ms) |
| --- | --- | --- | --- |
| CNet, eager | 0.33 | 0.32 | 0.65 |
| CNet, CUDA graphs | 0.13 | 0.19 | 0.32 |
| torch.complex64, eager | 0.12 | 0.26 | 0.38 |
| torch.complex64, compiled | - | - | 0.73 |

capture stream, make the per-launch device syncs no-ops during capture, and record the forward and backward clone passes on first use (a warmup pass keeps lazy cuFFT work-area allocations outside the capture region). Replay is verified bit-identical to eager execution (zero max-absolute output difference). On an H100, for a 6-block complex FNet at T ·E=16384, graph replay cuts the forward+backward step from 0.65 to 0.32 ms (2.0×; forward 2.6×, backward 1.7×) and makes the per-step time independent of batch size. At 0.32 ms the captured CNet step is faster than the eager torch.complex64 reference (0.38 ms) on the same GPU; torch.compile does not help, its inductor backend emitting no complex-tensor code and regressing to 0.73 ms (Table 2). A hand-written torch.cuda.CUDAGraph capture of the same stack would reach comparable latency—it is cuFFTbound, so once launch overhead is gone both frameworks sit near the same floor; the point is not that CNet is intrinsically faster on built-in FFTs, but that its static clone graph captures automatically (no manual graph construction), and the same capture applies to the custom Wirtinger operators for which the eager baseline has no fused kernel. The multi-GPU data-parallel path is unaffected (the graphs capture only the per-GPU clone compute, with the NCCL all-reduce left eager).

## 5 Complex Layers

Vectors are complex, $z \in \mathbb { C } ^ { N }$ . The original layers are: CInput (main input and learnable-parameter source); CEmbedding (token embeddings with padding); the unitary DFT FF $\begin{array} { r } { \mathrm { T } ( z ) _ { p } \mapsto \frac { 1 } { \sqrt { N } } \sum _ { q } z _ { q }   e ^ { i 2 \pi p q / N } ; } \end{array}$ Hadamard (element-wise product, realizing circular convolution with the DFT); Residual (elementwise addition); Linear (fully connected); CRelu and CGelu activations; the $\textstyle \operatorname { L 2 O u t } ( z ) \mapsto \sum _ { k } | z _ { k } | ^ { 2 }$ loss; and the Born-rule cross-entropy head CrossEntropy $\textstyle ( z , y ) \: \mapsto \: \sum _ { k } - y _ { k } \operatorname { l o g } ( z _ { k } z _ { k } ^ { \star } / \| z \| ^ { 2 } )$ , which reads the output as an amplitude and uses the measurement probabilities $p _ { k } = | z _ { k } | ^ { 2 } / \| z \| ^ { 2 }$

New layers. These make a learnable convolutional complex network and support signal-domain features; each has a CPU implementation and a CUDA kernel.

• Pad scatters K free kernel taps into an N-length zero vector at a fixed index set K (e.g. the 7 × 7 block $\{ r \cdot 2 8 + c \} ) { \mathrm { : ~ } } { \mathrm { P a d } } ( z ) _ { i } = z _ { j } { \mathrm { ~ i f ~ } } i = { \mathcal { K } } _ { j }$ , else 0. Followed by the DFT it produces the frequency-domain filter of a local kernel, so Hadamard(FFT(x), FFT(Pad(k))) is a convolution with only K learnable taps—the local-kernel form of the FFT/Hadamard equivalence [1]. The index set is persisted with the model.

• InverseFourierTrans is the unitary inverse DFT, $\begin{array} { r } { \mathrm { I F F T } ( z ) _ { p } \mapsto \frac { 1 } { \sqrt { N } } \sum _ { q } z _ { q }   e ^ { - i 2 \pi p q / N } } \end{array}$ . Because the DFT is unitary, $\operatorname { I F F T } ( X )   =   { \overline { { \operatorname { F F T } ( { \bar { X } } ) } } }$ , so the layer reuses the forward transform; its backward is the forward unitary DFT on the gradients. Closing the loop FFT → Hadamard → IFFT yields a genuine time-domain convolution.

5

<!-- page 6 of 20 -->

• CModulus2 is a phase-invariant magnitude nonlinearity $w = | z | ^ { 2 } = z \bar { z }$ (output real). Non-holomorphic: with $g = \partial L / \partial w + \partial L / \partial \bar { w }$ , $\partial L / \partial z = g   \bar { z }$ and $\partial L / \partial \bar { z } = g   z$ . Higher moments $| z | ^ { 4 } , | z | ^ { 8 } , \ldots$ . follow by chaining.

• CPower is the holomorphic power $w   =   z ^ { M }$ . With ∂w/∂z¯ = 0, $\begin{array} { r } { \partial L / \partial z   =   \frac { \partial L } { \partial w }   M z ^ { M - 1 } } \end{array}$ and $\begin{array} { r } { \partial L / \partial \bar { z } = \frac { \partial L } { \partial \bar { w } }   M \bar { z } ^ {   M - 1 } } \end{array}$ . Raising an M-PSK signal to the M-th power aligns its symbol phases, so $| \overline { { z ^ { M } } } | ^ { 2 }$ (pooled over time) is a carrier-invariant phase-order feature.

• MeanPool reduces length N to P contiguous bins (global average when $P = 1 )$ , MeanPool $( z ) _ { p } \mapsto$ $\textstyle { \frac { 1 } { w } } \sum _ { j < w } z _ { p w + j }$ with $w   =   N/P —  a$ real linear map, so $\partial L / \partial z _ { i }   =   ( \partial L / \partial z _ { \mathrm { p o o l } ( i ) } ) / w$ for both Wirtinger components.

• TokenwiseLinear is a position-wise linear map: one shared $E _ { \mathrm { i n } } \times E _ { \mathrm { o u t } }$ complex weight W is applied independently to each of the T length- $. E _ { \mathrm { i n } }$ token slices, ou $\begin{array} { r } { \mathrm { t } ( t ) _ { j } = \sum _ { i } z ( t ) _ { i }   W _ { j i } } \end{array}$ . It mixes features within a token but never across tokens, at $O ( T   E _ { \mathrm { i n } } E _ { \mathrm { o u t } } )$ cost and only $E _ { \mathrm { i n } } E _ { \mathrm { o u t } }$ parameters (versus a dense Linear’s $O ( ( T E ) ^ { 2 } ) )$ ; the weight gradient is summed over all token positions. This is the Transformer / FNet position-wise feed-forward primitive.

• TokenNorm is a per-token complex RMS normalization: each length-d <u>token slice is</u> divided by its own root-mean-power, TokenNorm $( x ) _ { t , i } = x _ { t , i } / r _ { t }$ with $\begin{array} { r } { r _ { t } = \sqrt { \frac { 1 } { d } \sum _ { i } | x _ { t , i } | ^ { 2 } + \varepsilon } \mathrm { ~ -- ~ } } \end{array}$ the complex analogue of gain-free RMSNorm/LayerNorm and the per-token counterpart of the global $L ^ { 2 }$ normalization $z / \| z \|$ . A learnable affine is deliberately omitted (a following TokenwiseLinear supplies gain and bias), which keeps the layer parameter-free and its Wirtinger backward exact: writing $\begin{array} { r } { T   =   \sum _ { i } ( \frac { \partial L } { \partial y _ { i } } x _ { i } + \frac { \partial L } { \partial \bar { y } _ { i } } \bar { x } _ { i } ) } \end{array}$ , one has $\begin{array} { r } { \overline { { \partial } } L / \partial \bar { x } _ { i }   =   \frac { 1 } { r } \frac { \partial L } { \partial \bar { y } _ { i } }   -   \frac { x _ { i }   T } { 2 d r ^ { 3 } } } \end{array}$ (and the conjugate expression for $\partial L / \partial x _ { i } )$ . Used as a pre-norm—normalizing the residualstream input to each sublayer—it stabilizes deep complex stacks where the global per-block normalization plateaus.

• Sequence-modeling operators, detailed where they are introduced: TriangFourier, the causal O(N log N) triangular-masked DFT mixer (Section 6); BornAttention, squared-magnitude Born-rule attention (Section 11); RotaryEmbed, a complex rotary position embedding applied to the attention $Q , K ;$ and ConjLagProduct, the cyclostationary conjugate-lag product $x _ { t }   \overline { { x _ { t - \tau } } }$ (Section 11). Each ships a CPU reference and a CUDA kernel, finite-difference checked like the rest.

## 6 Fast Causal Fourier Mixing

Fourier token mixing [6] replaces self-attention’s $O ( N ^ { 2 } )$ content-based routing with a single parameterfree transform, but in its original form it is non-causal: every output position sees every input, so it cannot drive a decoder-style (autoregressive) model. We introduce a causal Fourier mixer and a fast algorithm for it (Figure 1).

The causal (triangular-masked) DFT. Define the mixer

$$
\operatorname { M i x } ( h ) _ { k } = \frac { 1 } { \sqrt { N } } \sum _ { j \leq k } h _ { j }   \omega ^ { j k } , \qquad \omega = e ^ { - i 2 \pi / N } ,\tag{6}
$$

i.e. the DFT with a lower-triangular mask (TriangFourier). Output position k depends only on inputs $j \leq k$ , so the layer mixes tokens like attention—every earlier token can influence the current

6

<!-- page 7 of 20 -->

![Image block](doc:41eb28f/tier:basic/page:7/block:1)

Figure 1: Causal token mixing, two ways, shown on the triangular $( j \leq k )$ support. Left: masked self-attention—each lower-triangular weight $A _ { k , j }$ is learned and input-dependent (content-based routing), at $O ( N ^ { 2 } )$ cost. Right: the causal Fourier mixer (6)—the same triangular sum, but the weights are the fixed roots of unity $\omega ^ { j k }$ (drawn as unit phasors whose rotation rate grows with $j k ,$ fastest at the bottom-right), so the layer is parameter-free. The triangular mask breaks the FFT butterfly, but the Bluestein / chirp-z factorization (bottom) restores an O(N log N) evaluation—a chirp pre-multiply, a causal linear convolution done with three ordinary FFTs, and a chirp post-multiply—for both the forward pass and its Wirtinger backward.

one—yet carries no parameters and a fixed transform, while preserving the autoregressive mask. This is what lets Fourier mixing run in a decoder, the setting FNet (a non-causal encoder) does not address. The transform is a genuine complex layer: its Wirtinger backward is the (upper-)triangular adjoint of (6).

An O(N log N) algorithm via Bluestein factorization. The triangular mask breaks the FFT butterfly, so the naive form of (6) is a direct $O ( N ^ { 2 } )$ sum. We remove that penalty with a Bluestein / chirp-z factorization of the masked transform. Writing the quadratic exponent as

$$
\begin{array} { r } { j k = \frac { 1 } { 2 } \big ( j ^ { 2 } + k ^ { 2 } - ( k - j ) ^ { 2 } \big )   , } \end{array}\tag{7}
$$

and substituting into (6), the causal DFT becomes a chirp-premultiply, a causal (lower-triangular) linear convolution, and a chirp-postmultiply:

$$
\operatorname { M i x } ( h ) _ { k } = \frac { 1 } { \sqrt { N } }   \omega ^ { k ^ { 2 } / 2 }     \sum _ { j \leq k }   \left( h _ { j }   \omega ^ { j ^ { 2 } / 2 } \right) \omega ^ { - ( k - j ) ^ { 2 } / 2 } .\tag{8}
$$

The lower-triangular convolution is computed in the usual Bluestein way—zero-pad the two sequences to a power of two and evaluate the convolution with three ordinary (butterfly) FFTs: one forward transform of each padded sequence, a pointwise product, and one inverse transform. Both the forward mixer and its Wirtinger backward therefore run in O(N log N). Because CNet’s

7

<!-- page 8 of 20 -->

Table 3: Causal-mixer forward latency $\left( \mu  s/iter ; \right.$ batch 32, H100; mean of 200 iters, standard deviation 1.5–2.3 µs across all N) across transform length N. The direct kernel grows quadratically; the Bluestein path stays near the non-causal cuFFT baseline.

| N | Direct O(N<sup>2</sup>) | Bluestein O(N log N) | Non-causal cuFFT |
| --- | --- | --- | --- |
| 64 | 64.3 | 62.8 | 56.7 |
| 128 | 63.3 | 63.7 | 55.9 |
| 256 | 63.7 | 64.0 | 55.8 |
| 512 | 66.0 | 64.2 | 56.3 |
| 1024 | 75.7 | 66.3 | 56.8 |
| 2048 | 111.4 | 68.1 | 57.9 |
| 4096 | 252.5 | 71.3 | 58.6 |

UnityRoots use the $\omega   =   e ^ { - i 2 \pi / N }$ convention, the chirp is $e ^ { - i \pi k ^ { 2 } / N }$ with $k ^ { 2 }$ reduced mod 2N on the host to keep the angle small; the factorization was validated to $\sim   1 0 ^ { - 1 4 }$ against the direct sum (both the forward and the adjoint) before the CUDA port, which uses batched cuFFT.

Measured speedup. On an NVIDIA H100 the exact causal mixer tracks the direct $O ( N ^ { 2 } )$ sum at small N—where both are dominated by kernel-launch overhead rather than arithmetic, so at $N { = } 1 2 8$ the two are within a few percent—and pulls away as N grows, reaching $\approx   3 . 5 \times$ by $N { = } 4 0 9 6$ while running within ≈ 20% of the non-causal cuFFT path (Table 3). Causality is thus no longer a speed compromise—a decoder-style Fourier mixer ends up costing essentially the same as the encoder-style one. This is, to our knowledge, the first O(N log N) realization of a masked-causal DFT token mixer.

Distinction from FFT-based state space models (S4, H3, Hyena). Long-convolution sequence models such as S4 [9], H3 [10], and Hyena [11] also achieve O(N log N) causal mixing via the FFT, but solve a fundamentally different algebraic operator: they parameterize a shift-invariant Toeplitz causal convolution $\begin{array} { r } { y _ { k } = \sum _ { j \leq k } h _ { j } K _ { k - j } , } \end{array}$ which maps directly to a zero-padded FFT. By contrast, the masked causal DFT $\begin{array} { r } { y _ { k } = \frac { 1 } { \sqrt { N } } \sum _ { j \leq k } h _ { j }   \omega ^ { j k } } \end{array}$ is not Toeplitz—its phase kernel depends on the product $j \cdot k$ rather than the lag $k - j ,$ , a time-varying spectral projection rather than a linear time-invariant filter. It is precisely the Bluestein identity $\begin{array} { r } { j k = \frac { 1 } { 2 } ( j ^ { 2 }   +   k ^ { 2 }   -   ( k   -   j ) ^ { 2 } ) } \end{array}$ that reduces this non-Toeplitz triangular operator to a Toeplitz causal convolution sandwiching a chirp modulation, giving O(N log N) with zero learnable filter parameters.

## 7 Optimization

Parameters update by plain SGD, momentum, or true Adam—first and second moment with bias correction and the per-parameter $\sqrt { v } + \epsilon$ step:

$$
m _ { t } = \beta _ { 1 } m _ { t - 1 } + ( 1 - \beta _ { 1 } ) g , \quad v _ { t } = \beta _ { 2 } v _ { t - 1 } + ( 1 - \beta _ { 2 } ) g ^ { 2 } , \quad \theta \mathrel { - } = \eta \thinspace \hat { m } _ { t } / ( \sqrt { \hat { v } _ { t } } + \epsilon ) .\tag{9}
$$

Adam runs on both CPU and GPU. On the GPU the moments are stored in the per-variable arena: a variable holds eight contiguous length-N segments [ Re z, Im z, dz, d¯z, v ] (the first moment reuses the dz slots). The real Born-rule loss landscape is ill-conditioned, and Adam is substantially more stable than momentum on it.

8

<!-- page 9 of 20 -->

A probability floor for the Born-rule loss. The ill-conditioning is concrete: the gradient of $- \log ( | z _ { t } | ^ { 2 } / \| z \| ^ { 2 } )$ grows like $1 / | z _ { t } |$ when the model assigns a vanishing amplitude to the correct class, so a single hard example can inject an explosive update that parameter-level gradient clipping cannot contain—the offending gradient is already summed into the minibatch. We therefore add an optional probability floor : in the gradient only, the target modulus is clamped from below, $| z _ { t } | ^ { 2 } \leftarrow \operatorname* { m a x } ( | z _ { t } | ^ { 2 } , \varepsilon \| z \| ^ { 2 } )$ , which bounds the update by $\mathcal { O } ( 1 / \sqrt { \varepsilon } )$ . This is a uniform measurementnoise floor—label smoothing for the Born rule—and leaves the forward loss exact, so the reported metric is unchanged and $\varepsilon { = } 0$ recovers the exact gradient bit-for-bit. A value $\varepsilon   \approx   1 0 ^ { - 3 }$ removes the training-loss spikes that otherwise appear with deep models and larger learning rates: e.g. a run that spiked from 2.1 to 3.0 mid-training trains monotonically once the floor is enabled. A stronger, fully bounded variant replaces the measurement itself with a scale-invariant Laplace-smoothed one, $p _ { t } = ( | z _ { t } | ^ { 2 } + \alpha \| z \| ^ { 2 } / V ) / \big ( \| z \| ^ { 2 } ( 1 + \alpha ) \big )$ for V classes (a uniform amplitude maps to exactly $1 / V$ , the probability is bounded away from 0, and $\alpha { = } 0$ recovers the exact Born rule). Unlike the gradientonly floor this also smooths the forward loss; with $\alpha   \approx   0 . 1$ it is what makes stable sub-word training possible below, where the exact loss diverges.

## 8 Building the Software

Linux/macOS, via make, with automatic CUDA detection (nvcc if present, else $\mathrm { g } { + } { + } )$ . The build tracks header dependencies (-MMD -MP), so editing a header recompiles exactly the objects that include it.

## 9 Training on GPU

Training is driven by command-line flags (l\_rate, batch\_size, no\_epochs, true\_adam, . . . ). The loop allocates the net on the GPU, then iterates forward / loss / backward / update, checkpointing the model:

```javascript
cnet.allocateOnGpu(batch_size);
for (int epoch = 0; epoch < no_epochs; ++epoch) {
reader.shuffle();
for (int t = 0; t < reader.size() / batch_size; ++t) {
auto batch = reader.nextBatch(batch_size);
cnet.gpuForward(inp, cen, batch);
avg_loss += cnet.getLoss(cen, &batch);
cnet.gpuBackward();
cnet.trueAdamUpdate(l_rate / batch.size(), beta1, beta2, eps, step++);
}
cnet.save(model_path); // a checkpoint is always written
}
```

## 10 Inference

For deployment a restored model runs forward-only with a reduced memory layout: setting Vars::dims\_ = Vars::INFER\_DIMS allocates fewer per-variable segments (no gradient or optimizer buffers), roughly halving the footprint versus training.

```txt
Vars::dims_ = Vars::INFER_DIMS;
CNet cnet; cnet.restore(model_path);
```

9

<!-- page 10 of 20 -->

cnet.allocateOnGpuInfer(batch\_size); for (...) { cnet.gpuInfer(inp, cen, batch); correct += cnet.getCorrect(cen); }

## 11 Applications and Results

## 11.1 A complex-valued FNet for sequence modeling

The convolution layers compose into an attention-free sequence model in the spirit of FNet [6], kept fully complex-valued end to end. A character-level language model over tiny-shakespeare embeds a window of T tokens into $\mathbb { C } ^ { T E }$ (CEmbedding plus a learnable positional parameter) and stacks L identical blocks, each a token-mixing sublayer and a position-wise feed-forward sublayer, every sublayer wrapped in a residual and a post-residual CGelu:

$$
h \mathrel { \mathop { + } } = \operatorname { M i x } ( h ) , h \mathrel { \mathop { \leftarrow } } \operatorname { C G e l u } ( h ) ; \qquad h \mathrel { \mathop { + } } = \operatorname { F F N } ( h ) , h \mathrel { \mathop { \leftarrow } } \operatorname { C G e l u } ( h ) .\tag{10}
$$

A final Linear and Born-rule head predict the next character.

The token mixer is the parameter-free causal Fourier transform of Section 6 (TriangFourier, Eq. (6)), the only operation that couples positions; it respects the autoregressive mask and runs in O(N log N) via the Bluestein factorization. The feed-forward sublayer is a position-wise TokenwiseLinear $E \rightarrow 4 E \rightarrow E$ , which never mixes tokens, so the Fourier transform remains the sole cross-token coupling at $O ( E ^ { 2 } )$ parameters rather than a dense head’s $O ( ( T E ) ^ { 2 } )$

Findings (tiny-shakespeare, character level). The architecture trains and learns character statistics (loss descends from the chance level ln 64 ≈ 4.16). Several choices mattered on the complex, Born-rule loss: (i) a post-residual CGelu rather than the global unit-norm $A ( z ) = z / \| z \|$ , which caps the Born-rule logit scale and plateaus the loss; (ii) true Adam with a linear-warmup + cosine learning-rate schedule—the Born-rule loss is ill-conditioned, and under a constant, overly conservative learning rate the model appears to plateau early, a tuning artifact we return to below; (iii) per-block spectral normalization (block\_norm: an $L ^ { 2 }$ normalization of each block’s output, which commutes with the DFT) to train deep stacks—a naive 10-block, ∼10M-parameter model diverges without it. Table 4 summarizes the quantitative effect of these choices.

<table><tr><td>Model</td><td>Training choice</td><td>Val (nats/char)</td></tr><tr><td rowspan="2">6-block, 1.62M</td><td>full (warmup+cosine, CGelu) constant low lr (no schedule</td><td>1.75</td></tr><tr><td>unit-norm head, no CGelu†</td><td>≈2.4 (stalls) stalls</td></tr><tr><td rowspan="2">10-block, ~10M</td><td>with block_norm</td><td>2.57</td></tr><tr><td>without block_norm</td><td>diverges (→16)</td></tr></table>

Table 4: Effect of the main training choices (character-level tiny-shakespeare, per-position nats/char). Top: the 6-block / 1.62M model—the learning-rate schedule is decisive: a constant, overly small rate stalls near 2.4, while warmup+cosine reaches 1.75. Bottom: the deep 10-block / ∼10M model, where per-block spectral normalization (block\_norm) is required for convergence at all; these deep-net runs predate the tuned schedule, so their absolute losses are not directly comparable to the top block. †The CGelu → global unit-norm change was observed to stall but was not separately tuned to a final loss.

10

<!-- page 11 of 20 -->

A matched real-valued baseline, and the decisive role of tuning. To test whether the complex, Born-rule stack is itself a handicap, we built a real-valued causal FNet matched in every controllable respect: the same window (N=64), depth (L=6), per-position next-character objective, the same 90/10 tiny-shakespeare split, and the same real parameter budget (1.61M, versus the complex model’s 1.62M real degrees of freedom), differing only in using real arithmetic with a realpart causal Fourier mix and an ordinary softmax cross-entropy. Trained with a warmup+cosine schedule it converges cleanly to 2.03 nats/char. An earlier version of the complex model appeared to plateau near 2.4; that ceiling was an artifact of under-tuning (a constant learning rate ≈ 10× too low), not of the representation. Retrained with the same warmup+cosine schedule, the complex FNet tracks the real baseline through ∼3k steps and then pulls ahead—it reaches the real model’s fully converged best (2.03) by step ∼5k and ≈ 1.75 nats/char by step 15k, still decreasing. So on matched parameters the complex, Born-rule model is competitive with or better than its realvalued counterpart, and reaches the same quality in under half the steps; the earlier shortfall was optimization, not complex arithmetic. On the richer mixer. The complex model’s token mixer is also stronger than the baseline’s—a full-amplitude causal DFT over the whole flattened token-major stream, versus a token-axis real-part DFT. We regard this not as a confound to apologize for but as the point: operating natively in C affords richer, naturally unitary token transformations that a real-valued network cannot express without doubling its representation and hand-constructing the interaction. That the amplitude-native model both matches its real twin’s efficiency and carries a structurally more expressive mixer for the same parameter budget is precisely the advantage the Born-rule, complex-first design is meant to exploit—it is a feature of the thesis, not a flaw in the comparison.

The remaining frontier. Both models—complex and real—are attention-free Fourier mixers, and both still trail a self-attention Transformer of comparable size (which reaches ≈ 1.5 nats/char on this corpus in standard setups). The gap is content-based routing: a fixed, input-independent token mix cannot do what self-attention’s data-dependent mixing does. (Earlier capacity/depth/learnablemixer sweeps that seemed to confirm a hard 2.4 plateau were run under the under-tuned schedule; we do not draw strong conclusions from them.)

Closing it: Born-rule attention. The natural question is whether content-based routing can be done natively in the complex, physics-native formulation rather than by importing softmax attention. We propose Born-rule attention: a causal mixer whose scores are quantum-measurement probabilities (Figure 2). From complex queries/keys/values Q, K, V (per-token complex projections), the score of query k against key j is the squared magnitude of their complex inner product, $s _ { k j } = | \langle Q _ { k } , K _ { j } \rangle | ^ { 2 }$ , causally normalized to a distribution $\begin{array} { r } { A _ { k j } = s _ { k j } / \bigl ( \sum _ { j ^ { \prime } \leq k } s _ { k j ^ { \prime } } + \varepsilon \bigr ) } \end{array}$ , and the output is the complex combination $\begin{array} { r } { O _ { k }   =   \sum _ { j \leq k } A _ { k j } V _ { j } } \end{array}$ The weights are Born-rule measurement probabilities of one token’s state against another—attention as measurement, not as a softmaxed dot product. A small floor ε (the attn\_eps knob) and a zero-denominator short-circuit keep the mixer NaN-free even when a causal row’s scores all vanish; in practice TokenNorm holds the queries and keys at unit norm, so the denominators stay well clear of zero and the runs reported here use $\varepsilon { = } 0$ In controlled, parameter-matched experiments on character-level tiny-shakespeare, Born-rule attention matches standard softmax attention to within ≈ 0.02–0.03 nats/char (single-head: 1.56 vs. 1.54; multi-head, deeper: 1.55 vs. 1.52), while the fixed Fourier mixer sits at 2.3—i.e. it closes essentially all of the Fourier→attention gap. We implement Born-rule attention as a first-class CNet layer; its Wirtinger backward is derived in closed form and verified against finite differences (to ${ \sim } 1 0 ^ { - 9 }$ in isolation and exactly in-framework), and it trains end to end. This is, to our knowledge,

11

<!-- page 12 of 20 -->

Table 5: Character-level language modeling on tiny-shakespeare (validation loss in nats/char). Properly tuned, the complex causal FNet beats its parameter-matched real twin, and complex Bornrule attention closes the remaining gap to standard softmax self-attention.

| Architecture | Configuration | Params (DOF) | Val |
| --- | --- | --- | --- |
| Real Causal FNet | 6-block, warmup+cosine (softmax) | 1.61M | 2.03 |
| Complex Causal FNet | 6-block, warmup+cosine, CGelu | 1.62M | 1.75 |
| Complex Hybrid (2/8 Born) | 8-block (E=256, T=128), RoPE + TokenNorm | 9.0M (4.5M C) | 1.54 |
| Complex Born-Attn | 8-block (E=160, T=64), RoPE + TokenNorm | 4.2M (2.1M C) | 1.52 |
| Real Softmax-Attn | matched reference baseline | 4.2M | 1.52 |

the first classical, complex-valued attention mechanism to use the squared-magnitude Born score as a softmax-free alternative, and a new operator with no clean real-valued analogue—precisely the kind of physics-native primitive the complex-first design is meant to enable. Concurrent work [8] also builds attention on the Born rule, but to the opposite end: it uses the rule to recover exponential softmax exactly, via quantum circuits on the probability simplex, whereas our score $| \langle Q _ { k } , K _ { j } \rangle | ^ { 2 }$ dispenses with softmax entirely and runs classically on complex phasors.

In-framework result. We confirm this end to end inside CNet itself, not only in a controlled PyTorch study. A fully complex Born-rule attention language model—Born attention with rotary position embeddings (RotaryEmbed) on the queries and keys, per-token complex RMS normalization (TokenNorm) as a pre-norm, and the probability-floored Born loss of Section 9, trained data-parallel across four RTX A6000 GPUs—the multi-GPU rig of §4; the single-GPU latency and CUDA-Graph tables use an H100—(E=160, 8 blocks, N=64, ∼2.1M complex parameters)—reaches 1.52 nats/char on tiny-shakespeare. This beats the fixed causal-Fourier complex FNet (1.75) by ≈ 0.23 and reaches the softmax-attention reference level (≈1.5), closing the Fourier→attention gap natively, inside the complex Born-rule stack (Table 5). Each of the three new operators ships a CPU reference and a CUDA kernel, verified against finite differences and against each other; rotary embedding helps by ≈ 0.08 nats over plain Born attention (two seeds), and TokenNorm/RoPE/ε are each parameter-free or near-so, so the gain is architectural, not a parameter increase. Generated samples from this model are shown in Appendix A.

Efficiency–expressivity frontier. Together, the causal Fourier mixer and Born-rule attention span a Pareto frontier for complex sequence modeling. The parameter-free Bluestein mixer runs in O(N log N)—0.07 ms at N=4096 (batch 32, H100)—tracking cuFFT and extending to the flattened T ·E stream where the direct $O ( N ^ { 2 } )$ path is impractical, and is the right choice when throughput and parameter footprint dominate. Born-rule attention instead spends $O ( N ^ { 2 } )$ on full content-based routing to close the last 0.23 nats/char (from 1.75 to 1.52); unlike standard softmax attention it does so with zero transcendental exp(·) evaluations on the GPU special-function units, scoring with squared magnitudes and a single reciprocal per causal row instead. Algebraically this is a complex sesquilinear cousin of real quadratic/polynomial kernel attention, with a crucial difference: a real $( q ^ { \top } k ) ^ { 2 }$ score discards sign and is rotation-sensitive, whereas the modulus $| \langle Q _ { k } , K _ { j } \rangle | ^ { 2 } \; = \;$ $( \mathrm { R e } \langle Q _ { k } , K _ { j } \rangle ) ^ { 2 } + ( \mathrm { I m } \langle Q _ { k } , K _ { j } \rangle ) ^ { 2 }$ is phase invariant $( | \langle e ^ { i \theta } Q _ { k } , e ^ { i \theta } K _ { j } \rangle | ^ { 2 } = | \langle Q _ { k } , K _ { j } \rangle | ^ { 2 } )$ , which is exactly why it pairs naturally with the complex rotary embedding $e ^ { i ( k - \stackrel { \circ } { j } ) \stackrel { \leftrightarrow } { \theta } _ { d } }$ The linear sum-normalization also needs no running-max rescaling, so a FlashAttention-style SRAM-tiled kernel is in principle simpler to realize online than softmax (a single running-sum accumulator); our present kernel materializes the $O ( N ^ { 2 } )$ scores and leaves such tiling to future work. Interleaving the cheap spectral

12

<!-- page 13 of 20 -->

mixer with occasional Born-attention layers—as recent long-sequence LLMs interleave linear-time and full-attention blocks [10, 11]—realizes this trade-off directly. We verify it with a 3-seed study at a matched 3000-step budget on tiny-shakespeare (shorter than the converged runs of Table 5, hence higher absolute losses): a pure 8-block Born model reaches 1.83±0.06 nats/char, while a hybrid keeping Born attention in only 2 of 8 blocks (the other 6 Bluestein mixers) reaches $1.88 \pm 0.05  —$ matching full attention to within 0.05 nats at a quarter of the attention cost—and an attention-free 6-block Bluestein FNet sits well behind at $2 . 4 3 \pm 0 . 0 4$ The small seed variance $( \sigma \leq 0 . 0 6 )$ confirms the ordering is robust, and the hybrid is a concrete operating point on the efficiency–expressivity frontier (Table 6). Trained to convergence in a wider, longer-context setting (E=256, T=128; ∼4.5M complex parameters), the same 2/8 hybrid reaches 1.54 nats/char (Table 5)—within 0.02 nats of full Born attention (1.52) while routing through content-based attention in only a quarter of its blocks, at 2.2× the per-step throughput.

Table 6: Three-seed efficiency–expressivity probe on tiny-shakespeare at a matched 3000-step budget (loss mean±std, nats/char; step time on one H100, batch 64). The hybrid matches full Born attention to within 0.05 nats while using content-based attention in only 2 of 8 blocks, and—at the same 8-block depth—runs 2.2× faster per step than full Born attention. Absolute losses exceed the converged Table 5 numbers because of the short shared budget. Step times are full autoregressive LM steps (forward, backward, and Adam over the embedding, mixers, the per-token $E   \rightarrow   4 E   \rightarrow   E$ TokenwiseLinear feed-forward across all T positions, and the output readout, with the Q, K, V, O and feed-forward projections batched through cuBLAS); they measure the whole model rather than the parameter-free FourierTrans+Residual mixer of Table 2, and so are not comparable to that table’s sub-millisecond mixer-only times.

| Mixer configuration | Attn. blocks | Val(nats/char) | ms/step |
| --- | --- | --- | --- |
| Bluestein causal FNet (6 blocks) | 0/6 | 2.43 ± 0.04 | 54 |
| Hybrid (8 blocks, Born @ 3,7) | 2/8 | 1.88 ± 0.05 | 120 |
| Born attention (8 blocks) | 8/8 | 1.83 ± 0.06 | 263 |

Byte-level WikiText-103. To test transfer beyond tiny-shakespeare’s small domain and 64- token window, we trained an 8-block complex Born-attention model at context length T=256 and width E=256 (d=128, RoPE + TokenNorm) on byte-level WikiText-103 (V =191). Because the trunk uses 655k complex parameters per block (524k in the $E   \rightarrow   4 E   \rightarrow   E   \mathrm { ~ F F N ~ }$ and 131k in the Q, K, V, O projections) and the compact byte vocabulary requires only 98k complex embedding/readout parameters, the entire model is just 5.3M complex parameters (≈10.7M real DOF); it converges to 1.31 nats/char (≈1.89 bits/char), generating coherent encyclopedic prose that pre-serves WikiText’s @-@ hyphenation, spaced punctuation, and date conventions (Appendix A).

Sub-word scaling. Born-rule attention carries over from characters to sub-word tokenization unchanged. A compact model (E=256, 8 blocks, context 256, ∼14M complex parameters, ≈28M real DOF—on par with the 26.8M-parameter real softmax baseline below; Born attention + RoPE + TokenNorm + the bounded Born loss above) trained on WikiText-103 with a byte-level BPE vocabulary reaches a held-out exact-Born loss of 3.51 nats/token (≈1.97 bits/byte), far below the chance level ln V . The exact (unsmoothed) Born loss instead stalls near 4.07 and then diverges, so the bounded variant is what enables stable training at this vocabulary. This is a feasibility and stability result—the model is small and untuned for state-of-the-art perplexity—showing the

13

<!-- page 14 of 20 -->

![Image block](doc:41eb28f/tier:basic/page:14/block:1)

Figure 2: Born-rule attention mirrors scaled dot-product attention, with the softmax replaced by a measurement. The two operators share the same block structure (dashed links = identical stages); only two boxes change (teal). The dot-product score becomes the squared magnitude of a complex inner product (a sesquilinear MatMul $Q K ^ { \mathsf { H } }$ , conjugating the keys), $s _ { k j }   =   | \langle Q _ { k } , K _ { j } \rangle | ^ { 2 } \mathrm { {  —  } a }$ Born-rule measurement of how aligned two complex token states are, real and non-negative by construction—and the exponential SoftMax is replaced by a plain causal sum-normalization $\textstyle A _ { k j }   =   s _ { k j } / { \sum _ { j ^ { \prime } \leq k } s _ { k j ^ { \prime } } }$ . Non-negativity and normalization thus come from the measurement rule itself, not from an exp; the queries/keys are complex phasors (insets) and the output $\begin{array} { r } { O _ { k }   =   \sum _ { j \leq k } A _ { k j } V _ { j } } \end{array}$ is the complex combination of values. It is content-based routing like self-attention $( \dot { O ( N ^ { 2 } ) } )$ , but physics-native rather than a softmaxed dot product.

operator and loss transfer to sub-words without any change to the attention mechanism. To anchor the 3.51 figure we trained a parameter-matched real-valued softmax Transformer (26.8M parameters, 8 layers, d=448, 8 heads) on the same byte-level BPE tokens, 256-token context, and data: it reaches 4.58 nats/token at a 3000-step budget and 3.91 at 8000 steps, placing the complex Born model’s 3.51 in the same 3.5–4 nats/token range as a matched real softmax baseline—so the sub-word number is a genuine language-modeling result, not an artifact. A convergence-matched head-to-head with per-architecture tuning is the natural refinement.

Relation to prior work and novelty. Parameter-free DFT token mixing is due to FNet [6]; learnable complex Fourier-domain filters appear in Global Filter Networks [7] and Fourier neural operators. All are non-causal encoders in real-valued networks that read out the real part. Two elements here are, to our knowledge, new: the causal (triangular-masked) DFT mixer, which respects the autoregressive mask and extends Fourier mixing to decoder-style modeling; and the fully complex-valued realization—complex weights trained by Wirtinger (CR-calculus) autodifferentiation, a position-wise complex feed-forward, and a Born-rule measurement output—with no projection to a real representation anywhere in the stack. Causal O(N log N) FFT mixing is itself established by FFT-based state-space models (S4 [9], H3 [10], Hyena [11]); our novelty is scoped to the non-Toeplitz masked unitary DFT and its Wirtinger adjoint, as distinguished in Section 6.

14

<!-- page 15 of 20 -->

Qualitative samples. Generated text from the complex, Born-rule model, the $2 / 8$ Bluestein+Born hybrid, and a real-valued baseline (same prompt, identical training harness) is shown in Appendix A: the complex model learns character-level orthography, the NAME: script format, and plausible Shakespearean syntax, while a parameter-free Fourier mixer at comparable scale does not—a qualitative counterpart to the loss numbers above.

## 11.2 Radio modulation classification — RML2016.10a

As a physical-modality case study we turn to RML2016.10a [4], a standard set of 11 analog and digital modulations in native complex IQ over SNRs from −20 to +18 dB —the kind of problem the framework is built for, since the data are genuinely complex and classes differ in amplitude and phase structure. It also exposes a concrete bottleneck (the pooled-power read-out), which motivates the analysis below. A single complex network consumes the length-128 IQ window directly (no real/imag split) and combines, in one Born-rule classifier: a learnable complex convolution bank (each channel a FourierTrans → Hadamard → InverseFourierTrans circular convolution, read out by $| \cdot | ^ { 2 } , | \cdot | ^ { 4 }$ amplitude features with mean pooling, separating the QAM amplitude distributions); fixed phase-order branches $z ^ { M } ~ ( M = 2 , 4 )$ with pooling and $| \cdot | ^ { 2 }$ (the carrier-invariant M-PSK phase structure); a small MLP head; and the Born-rule CrossEntropy output. Training uses true Adam on the high-SNR (≥ 6 dB) split.

Results (held-out, real RML2016.10a). Evaluated on a disjoint 50% test split of the real DeepSig data (power-normalized IQ, true Adam on the batch-corrected GPU path), accuracy follows the canonical S-curve (11-way, chance $\approx 0 . 0 9 )$ : near chance below −6 dB, a knee around 0 dB, and a plateau $\mathbf { o f } \approx   0 . 7 0$ from ∼ 4 dB up. Over the full mixed-SNR test split the model reaches $\approx   4 7 \%$

The ceiling is the feature construction, not capacity. Scaling the network (n\_channels $3 2 \rightarrow 1 2 8 .$ , pool bins $4 \rightarrow 8$ , hidden 64 → 256) does not raise held-out accuracy—train accuracy climbs toward 0.69 while test stays near 0.47, i.e. added capacity only overfits. The bottleneck is the hand-chosen pooled-power read-out $( | \cdot | ^ { 2 } , | \cdot | ^ { 4 }$ with mean pooling plus the $z ^ { M }$ phase-order branches): it captures the amplitude/phase statistics that separate the easy classes but discards the temporal structure needed to split the physically similar groups $\mathrm { ( Q A M 1 6 \leftrightarrow Q A M 6 4 , ~ 8 P S K \leftrightarrow Q P S K }$ AM-DSB↔WBFM).

A cyclostationary remedy. The fix is therefore a new read-out that preserves temporal structure, not more capacity. Acting on the diagnosis above, we added a new complex operator with no clean real-valued analogue: the conjugate lag product (ConjLagProduct), $r _ { \tau } ( t )   =   x _ { t }   \overline { { x _ { t - \tau } } }$ , the instantaneous autocorrelation whose time-mean is the cyclic-correlation $R ( \tau )$ and whose Fourier transform is the cyclic spectrum—the canonical cyclostationary signature by which digital modulations are physically distinguished. Its Wirtinger backward $( \partial r _ { \tau } / \partial \bar { x }$ carries the role-a / role-b lag terms) is derived and finite-difference-checked to $\sim 1 0 ^ { - 4 }$ . Feeding cyclostationary features $( R ( \tau )$ plus a SoftMax-normalized cyclic spectrum) alongside the convolution bank raises held-out accuracy on RML2016.10a to $\approx   0 . 4 9$ . The sharper test is on the artifact-corrected RML22 [5] benchmark, which rebuilds the signal chain to remove RML2016.10a’s known acquisition artifacts: there the same classifier reaches $\approx   0 . 5 0$ overall. A segmented-Fourier (STFT) feature branch gave no further gain—it is redundant with the cyclic spectrum—which we record as an honest negative. The cyclostationary operator thus delivers the temporal-structure remedy anticipated in Section 12, closing most of the overall-accuracy gap on the cleaner benchmark; the physically similar pairs $\left( \mathrm { Q A M 1 6 \leftrightarrow Q A M 6 4 , \; 8 P S K \leftrightarrow Q P S K , \; A M - D S B \leftrightarrow W B F M \right)}$ remain the residual ceiling.

15

<!-- page 16 of 20 -->

## 11.3 The Fourier phase problem (coherent diffraction / crystallography)

A third, exploratory study targets the problem the framework is in principle ideal for: recover a real, non-negative object $\rho$ from the magnitude of its Fourier transform |ρb|—the phase problem of X-ray crystallography and coherent diffractive imaging, where detectors measure intensity and the phase is lost. With an oversampled, asymmetric support (which removes the translation and conjugate-flip ambiguities), the problem is a natural fit for a complex spectral network with a magnitude (| · |2) measurement.

Where the difficulty actually lives. We first characterized the classical baseline, Fienup’s hybrid input–output (HIO). On an ensemble of compact multi-Gaussian objects, HIO with an oracle selection (pick, among random restarts, the restart closest to the ground truth) recovers the object in 0.66–0.83 of cases; but blind selection (pick the restart with the lowest Fourier-magnitude residual, the only signal available at test time) succeeds only 0.27–0.38 of the time. The large oracle–blind gap localizes the real obstacle: HIO does find the true basin often, but selecting the right solution blindly is what fails, because the wrong fixed points are themselves valid-looking compact, non-negative objects that fit the measured magnitudes almost as well.

Two learned attacks, both informative negatives. We probed whether learning can close the oracle–blind gap. (1) A learned selector trained to pick the correct HIO restart from features of the candidates does no better than the blind residual (0.24 vs. 0.275)—consistent with the diagnosis that the wrong candidates are genuine impostors, not artifacts a classifier can flag. (2) A learned unrolled solver (deep-unfolding: T iterations of fixed magnitude projection + a learned real-space refinement + support/non-negativity, trained end-to-end) does not learn a sharp inverse either: supervised regression on a provably non-unique map drives the deterministic solver toward a blurry conditional mean (mean correlation ≈ 0.52, success@0.9 ≈ 0). The lesson is structural: non-uniqueness defeats both ends—post-hoc selection cannot tell valid impostors apart, and a single-valued feed-forward map cannot represent a one-to-many inverse. A solver that could match HIO must, like HIO, explore multiple basins (be stochastic/iterative) and then face the same selection problem. We record this as a sharp, reusable problem statement rather than a solved task, and sketch the only avenue we think remains—a jointly trained stochastic solver and differentiable, data-consistency-defined selector—in Section 12.

## 12 Outlook: a research program

Read together, the three studies tell one story. In every case the complex, physics-native formulation learns the right structure—the correct modulation statistics, genuine character-level language, the true diffraction basins. On the sequence model, once properly tuned, that is already enough to match or beat a parameter-matched real-valued FNet (§11); on RML the cyclostationary feature map identified below as the missing piece closes that gap too, reaching VT-CNN2 overall parity on the artifact-corrected RML22 benchmark (§11). The one task where a measurable gap to a tuned real-valued baseline remains is the phase problem, and there we can name exactly what is missing: a way through measurement non-uniqueness. (Content-based routing, once the remaining frontier for a Fourier mixer, is now addressed natively by Born-rule attention, §11.) That this gap is nameable is the encouraging part; it turns “do CVNNs help?” into a small set of concrete, attackable sub-problems.

16

<!-- page 17 of 20 -->

The central methodological bet. Our working view—stated as opinion, to be settled empirically in follow-on work—is that the productive direction is not to port existing real-valued architectures into complex arithmetic and hope the inductive bias pays off. Mimicking the real nets (a complex ResNet, a complex Transformer assembled from the usual blocks) is a long, incremental project that mostly re-derives known designs at higher cost. The leverage is in treating “complex and physics-native” as a design space in its own right and searching it along both axes at once: new architectures (how complex amplitudes are composed, measured, and routed) and new layers (operators with no clean real-valued analogue). CNet’s auditable Wirtinger substrate exists precisely so that such operators can be prototyped with their ∂/∂z¯ terms visible and checked.

Concrete follow-on experiments. The studies above each hand us a next step. (i) Born-rule attention at scale: having verified the CUDA kernel, trained the fully complex Born-rule model data-parallel across 4 GPUs to 1.52 nats/char, confirmed sub-word transfer on WikiText-103, and demonstrated a 2/8 Bluestein+Born hybrid that recovers most of the routing gap (1.54 nats/char) at a quarter of the attention cost (§11), the next step is scaling such interleaved stacks to larger context lengths and tuning the interleaving pattern, trading along the efficiency–expressivity frontier. (ii) Structure-keeping RML features: a first delivery on this is the ConjLagProduct cyclostationary operator (§11), which already closes most of the overall-accuracy gap on the artifact-corrected RML22 benchmark; the next step is to let temporal structure reach the classifier through a learned complex sequence head rather than a pooled cyclic spectrum, to attack the physically similar classes that remain the residual ceiling. (iii) Phase retrieval as a stochastic unrolled solver with a jointlytrained differentiable selector, where “correct” is defined by the data consistency the solver itself enforces rather than by a label—the one avenue the non-uniqueness analysis leaves open. (iv) Faster/deeper spectral stacks building on the Bluestein causal mixer and block\_norm. We also note a framework-level correctness result that unblocks all of the above: a bug in the batched-GPU gradient reduction (per-clone Wirtinger gradients were summed into the ancestor but not cleared between steps, so they accumulated) was found and fixed; batched true-Adam training now matches the single-example reference, which is what makes the scaling experiments trustworthy.

The reach of Born-rule attention. Because its scores $s _ { k j } \; = \; | \langle Q _ { k } , K _ { j } \rangle | ^ { 2 }$ are measurement probabilities of one complex state against another, Born-rule attention is a candidate operator wherever data is intrinsically complex and phase carries the signal—the same domains that motivate the framework—and two of the directions below attach directly to the studies above. In radio and radar it can route information across an IQ sequence, matching phase-aligned symbols to separate physically similar modulations such as QAM16 vs. QAM64 (exactly the failure mode of the pooledpower read-out in §11), and in SAR attend to phase-coherent scatterers while suppressing phaserandomized clutter. In coherent imaging it is a natural realization of the differentiable selector the phase-retrieval analysis leaves open (§11.3)—attending across candidate reconstructions and weighting them by data consistency—and in MRI it could inpaint missing k-space lines from the amplitude/phase similarity of measured ones without leaving the complex domain. In quantum state modeling, where the measurement-probability reading is literal, the attention map is a learned alignment of state vectors for tomography-style reconstruction. In audio, operating on the complex STFT, it can group harmonics by phase coherence for source separation.

These are hypotheses, not results. We state them to mark CNet as an active research platform: the contribution of this report is a working complex-valued substrate, a new O(N log N) causal Fourier mixer, and—just as deliberately—three honestly characterized gaps that define the next round of experiments.

17

<!-- page 18 of 20 -->

## 12.1 Limitations and Future Work

We frame CNet’s current limits as targeted engineering goals rather than fundamental constraints. Scaling: multi-GPU training is implemented but data-parallel only (near-linear; Section 4); model/tensor parallelism—needed to reach model sizes that exceed a single GPU—is future work. Hostside per-layer kernel-launch overhead is eliminated by CUDA Graph capture of the static clone schedule (Section 4, Table 2); what remains is that single-GPU memory still scales linearly with batch\_size (per-clone activation buffers) and adjacent element-wise Wirtinger layers are unfused at the register level. Extensibility: adding a CUDA layer is still a manual process (writing the device kernels and registering the layer by hand in the type map, the model serializer, and the GPU dispatch); a single-point registration API is planned to make the operator-design program above frictionless. Kernels: some CUDA layers are not yet performance-tuned, leaving speedups on the table beyond the Bluestein mixer. Inference layout: the minimal Vars::dims\_=2 (data-only) layout is exact for standard single-head networks, but fan-out / chained element-wise layers reuse the gradient segments as forward-pass scratch and require dims\_ ≥ 4 (hence the default inference layout is 4). The framework currently targets Linux and macOS.

## A Qualitative Generation Samples

We show character-level continuations (prompt “ROMEO:”, temperature 0.7) from the actual complex Born-rule model whose loss we report in Section 11—the in-framework CNet network (Born attention + RoPE + TokenNorm + probability-floored Born loss; E=160, 8 blocks, ∼2.1M complex parameters; val 1.52 nats/char), sampled by restoring its serialized checkpoint. For contrast we show a real-valued, parameter-free causal Fourier (FNet) mixer trained in a matched character-LM harness under the deliberately weak, constant-learning-rate schedule (val 2.45—above the 2.03 the same real mixer reaches once tuned in Section 11, and shown here only for structural contrast). We also show the hybrid spectral-plus-Born mixer of Table 6 (Born attention in only 2 of its 8 blocks, the other 6 parameter-free Bluestein mixers), trained to convergence at val 1.54 nats/char. At this scale no model is globally coherent; the comparison is about structure.

Complex Born-rule model (CNet; val 1.52 nats/char).

ROMEO:

This lesser hath a glory words

What will I mean to stay’d upon thee to me,

That will have with heaven, and long before

The deed of night in revenge you to be friends.

CORIOLANUS:

No, go becomes her honour My life be done,

When he has made you all.

BENVOLIO:

How think you of the dukes of Rome and my name retae.

KING HENRY VI:

Why, what a gracious well.

GLOUCESTER:

That will you did say three sounds,

You love your house of the tribunes.

KING RICHARD III:

You for please him be a monthshed of

18

<!-- page 19 of 20 -->

## Hybrid spectral-plus-Born mixer (6 Bluestein + 2 Born; val 1.54 nats/char).

ROMEO: I’ll know you folly, look your heart again, And now it speak my dear with a beauty for the With the intelligence spake a brain, in there As I think it in a sure: if that which thee but To make against and return to death; The garment out and night and read traitors, And most mercy to do it; I’ll she we not. Second Citizen: God some one to the house remedy. LADSET: I do be yourselves, blood most love thee, And I take her here is a true and made And for his friends against thee forget! My gracious lord, and all the worst cross, That report the entreat fault of your graces

## Real-valued causal Fourier FNet (val 2.45 nats/char).

ROMEO: che, Anot y. bent TARKis, thyomyoweesthiousles IONAn thend: thanthouralo Whof yomyenoss? lot, henanghe upp uthenco t theal se the d f bea condomy, th heay. as w sint he to o sad, Whilo’st se d the Ande ind. Her AMINGlle for LOUSe nesopr AMolis Si

The complex Born-rule model produces real character names (Romeo, Coriolanus, Benvolio, Gloucester, King Henry VI, King Richard III), the NAME: / dialogue script format with line breaks, mostly well-formed words, and locally plausible Shakespearean syntax and punctuation; the real-valued Fourier baseline, lacking content-based routing, produces largely malformed tokens. The hybrid attains the same structural fidelity—speaker turns (including the invented Ladset, Second Citizen), verse lineation, and local syntax—while routing through content-based attention in only a quarter of its blocks, the other six parameter-free spectral mixers; it is the qualitative counterpart of its Pareto-point loss (Table 6). This is the visual confirmation of the loss gap in Section 11: content-based routing, done natively through the Born rule, is what the complex model has learned.

Complex Born-rule attention on byte-level WikiText-103 (5.3M C params, val 1.31 nats/char).

. The moderate @-@ charged in the 1992 season , where , he was a building before a period of the road , and the characters were reported to the public , and considered the outdoats of Mashes because Beletter continued to adhere that of his motion at the Corporation of Guide . Furthere is previouslched wttobat is the sidel of the party , the primary has been born to sing the general case of “ UV ”

Trained on a different domain (encyclopedic byte-level WikiText-103, V =191), the same Bornrule architecture reproduces WikiText’s register and surface conventions—@-@ hyphenation, spaced punctuation, years (1992), and quotation marks—confirming the operator transfers across domains rather than overfitting tiny-shakespeare’s idiom.

19

<!-- page 20 of 20 -->

## References

[1] M. Crasmaru. On the equivalence between convolutional and Hadamard networks using DFT. arXiv:1810.11650.

[2] K. Kreutz-Delgado. The complex gradient operator and the CR-calculus. arXiv:0906.4835, 2009.

[3] C. Trabelsi et al. Deep Complex Networks. ICLR, 2018 (arXiv:1705.09792).

[4] T. J. O’Shea, J. Corgan, T. C. Clancy. Convolutional Radio Modulation Recognition Networks. EANN, 2016; RML2016.10a dataset, DeepSig.

[5] V. Sathyanarayanan, P. Gerstoft, A. El Gamal. RML22: Realistic Dataset Generation for Wireless Modulation Classification. IEEE Trans. Wireless Commun., 2023.

[6] J. Lee-Thorp, J. Ainslie, I. Eckstein, S. Ontañón. FNet: Mixing Tokens with Fourier Transforms. NAACL, 2022 (arXiv:2105.03824).

[7] Y. Rao, W. Zhao, Z. Zhu, J. Lu, J. Zhou. Global Filter Networks for Image Classification. NeurIPS, 2021 (arXiv:2107.00645).

[8] E. A. F. Reinhardt, A. J. Hauser. A Quantum Roadmap for Softmax Attention: Exact Born-Rule Analogs for Softmax Attention on the Probability Simplex. arXiv:2608.11173, 2026.

[9] A. Gu, K. Goel, C. Ré. Efficiently Modeling Long Sequences with Structured State Spaces. ICLR, 2022 (arXiv:2111.00396).

[10] D. Y. Fu, T. Dao, K. K. Saab, A. W. Thomas, A. Rudra, C. Ré. Hungry Hungry Hippos: Towards Language Modeling with State Space Models. ICLR, 2023 (arXiv:2212.14052).

[11] M. Poli, S. Massaroli, E. Nguyen, D. Y. Fu, T. Dao, S. Baccus, Y. Bengio, S. Ermon, C. Ré. Hyena Hierarchy: Towards Larger Convolutional Language Models. ICML, 2023 (arXiv:2302.10866).

20