<!-- arXiv:2510.27258v3 Higher-order Linear Attention (HLA), Zhang/Qin/Wang/Gu.
     HTML 文本抽取（数学式有损），原文: https://arxiv.org/html/2510.27258v3 ；承重点: 二阶常数状态前缀统计与 associative-scan 训练。 -->
Higher-order Linear Attention
Skip to main content
Report GitHub Issue
×
Title:
Content selection saved. Describe the issue below:
Description:
Submit without GitHub
Submit in GitHub
Why HTML?
Report Issue
Back to Abstract
Download PDF
Contents
Reading mode
Colour theme
Abstract
1 Introduction
2 Background
2.1 Scaled dot-product attention
2.2 Linear attention
3 Higher-order Linear Attention
3.1 Causal masking via extended summaries
4 Chunk-parallel training via associative scans
4.1 Unmasked monoid
4.2 Masked semidirect product
4.3 Adding decay and regularization
5 Implementation details and complexity
5.1 Pseudocode
5.2 Implementation considerations
6 Asymmetric Higher-order Linear Attention
6.1 Definition and masked streaming identity
6.2 Chunk-parallel scans for AHLA
6.3 Pseudocode
7 Third-Order Linear Attention
7.1 Streaming form of Causal HLA
7.2 Pseudocode
7.3 Chunk-parallel algorithm for third-order HLA
8 Related Work
9 Conclusion
References
License: CC BY 4.0
arXiv:2510.27258v3 [cs.LG] 14 May 2026
\setlist
[itemize]leftmargin=*,topsep=1pt,itemsep=1pt
\setlist [enumerate]leftmargin=*,topsep=1pt,itemsep=1pt
\usetikzlibrary positioning, calc, shapes.geometric, arrows.meta, backgrounds, fit, matrix, decorations.pathreplacing, shadows.blur
\definecolor appleBlueRGB0, 122, 255
\definecolor appleLightBlueRGB235, 245, 255
\definecolor appleRedRGB255, 59, 48
\definecolor appleLightRedRGB255, 235, 235
\definecolor appleGreenRGB52, 199, 89
\definecolor appleLightGreenRGB235, 255, 235
\definecolor appleGrayRGB142, 142, 147
\definecolor appleLightGrayRGB242, 242, 247
\definecolor appleDarkGrayRGB44, 44, 46
\definecolor appleDarkRGB28, 28, 30
\definecolor applePurpleRGB175, 82, 222
\definecolor appleLightPurpleRGB243, 233, 255
\definecolor appleOrangeRGB255, 149, 0
\definecolor appleLightOrangeRGB255, 235, 205
\definecolor appleTealRGB48, 176, 199
\definecolor appleLightTealRGB213, 240, 245
Higher-order Linear Attention
Yifan Zhang 1   Zhen Qin   Mengdi Wang 1   Quanquan Gu 2
1 Princeton University   2 University of California
Los Angeles
yifzhang@princeton.edu
Abstract
The quadratic cost of scaled dot-product attention is a central obstacle to scaling autoregressive language models to long contexts. Linear-time attention and State Space Models (SSMs) provide scalable alternatives but are typically restricted to first-order or kernel-based approximations, which can limit expressivity. We introduce Higher-order Linear Attention ( HLA ), a causal, streaming mechanism that realizes higher interactions via compact prefix sufficient statistics. In the second-order case, HLA maintains a constant-size state and computes per-token outputs in linear time without materializing any n × n n{\times}n matrices. We give closed-form streaming identities, a strictly causal masked variant using two additional summaries, and a chunk-parallel training scheme based on associative scans that reproduces the activations of a serial recurrence exactly. We also give the masked third-order streaming kernel and its exact chunk-parallel scan, which uses additional segment maps to compose third-order corrected states. Collectively, these results position HLA as a principled, scalable building block that combines attention-like, data-dependent mixing with the efficiency of modern recurrent architectures.
Project Page : \url https://github.com/yifanzhang-pro/HLA
1 Introduction
The Transformer architecture  ( Vaswani et al., 2017 ) , powered by scaled dot-product attention, underpins modern large language models (LLMs). Yet the O ⁡ ( n 2 ) O(n^{2}) computational and memory complexity in sequence length n n constrains long-context use. A rich line of work therefore explores more efficient attention mechanisms (e.g., Linear Attention  ( Katharopoulos et al., 2020 ; Wang et al., 2020 ; Choromanski et al., 2020 ; Schlag et al., 2021 ; Sun et al., 2023 ; Qin et al., 2023 ; Yang et al., 2023 ; Qin et al., 2024 ; Yang et al., 2024b ; von Oswald et al., 2025 ) ), Modern Recurrent Neural Networks (RNNs)  ( Peng et al., 2023 ; Peng et al., 2024 ; Sun et al., 2024 ; Peng et al., 2025 ) , Fast Weight Programmers (Delta Networks, Schlag et al. (2021) ), State Space Models (SSMs) ( Gu et al., 2021 ; Gu and Dao, 2023 ; Dao and Gu, 2024 ) and Memory Networks  ( Behrouz et al., 2024 ; Behrouz et al., 2025a ; Behrouz et al., 2025b ) , which admit O ⁡ ( 1 ) O(1) per-token state updates at inference.
We propose Higher-order Linear Attention ( HLA ), generalizing linear attention by incorporating higher interactions through compact prefix summaries (sufficient statistics). The key observation is that higher attention-like operators admit factorized forms in terms of low-order moments (e.g., sums of key outer products), enabling exact causal streaming without constructing attention matrices. In the second-order case, HLA maintains an constant-size state per head and produces outputs in linear time per token ( O ⁡ ( d 2 + d ​ d v ) O(d^{2}{+}d\,d_{v}) , here d d is the query/key dimension and d v d_{v} the value dimension, independent to the sequence length).
We address two central challenges: (i) enforcing strict autoregressive causality at second-order without sacrificing streaming updates or introducing any n × n n{\times}n intermediates; and (ii) enabling chunk-parallel training that exactly matches the activations of a serial recurrence. First, we derive an exact masked formulation that enforces strict autoregressive causality by augmenting the state with two additional summaries; the resulting algorithm remains streaming and efficient. Second, we present a chunk-parallel training scheme based on an associative (monoid/semidirect-product) operator that yields the same activations as a serial loop while exploiting intra- and inter-chunk parallelism.
Our contributions are summarized as follows:
1.
Exact masked streaming at second order. We give a complete algebra of extended summaries that yields strictly causal second-order HLA with per-token constant cost, together with formal statements and proofs establishing masked streaming identities and online updates. The unnormalized HLA is the default operator; the ratio-normalized variant is an option built from the same summaries.
2.
Associative scans that match serial activations. We define an associative (semidirect-product) operator for unmasked and masked settings (with and without exponential decay) and prove that a standard exclusive scan produces forward activations identical to those of a serial recurrence. We also state the reverse-mode algebra.
3.
Third-order extension. We present the full masked third-order state and online updates, a strictly causal streaming kernel, and an exact chunk-parallel algorithm. The third-order scan augments the corrected state with segment-level linear maps; its associative composition reproduces the serial recurrence exactly.
HLA is intended as a drop-in, attention-like mixer for long-context models. It provides (i) attention-style, data-dependent weighting; (ii) strictly causal streaming with O ⁡ ( 1 ) O(1) per-token update memory independent of sequence length; and (iii) parallel training via scans without resorting to approximate backpropagation through time. We deliberately focus on algorithmic structure and implementation.
2 Background
Notations.
We use bold lowercase for vectors and bold uppercase for matrices/tensors. Token index t t denotes the current time; d d is the query/key dimension; d v d_{v} is the value dimension. Unless otherwise stated, HLA outputs are in the default unnormalized form, which avoids length-dependent renormalization. We adopt row-vector outputs 𝐨 t ∈ \RR 1 × d v \mathbf{o}_{t}\in\RR^{1\times d_{v}} ; a ratio-normalized (row-normalized) variant divides by a masked scalar denominator built from the same summaries for scale control and comparability with linear attention. Throughout, prefix summaries are statistics computable in streaming fashion with O ⁡ ( 1 ) O(1) memory per token and per head.
2.1 Scaled dot-product attention
Given queries 𝐐 ∈ \RR n × d \mathbf{Q}\in\RR^{n\times d} , keys 𝐊 ∈ \RR n × d \mathbf{K}\in\RR^{n\times d} , and values 𝐕 ∈ \RR n × d v \mathbf{V}\in\RR^{n\times d_{v}} , scaled dot-product attention  ( Vaswani et al., 2017 ) is
Attn ⁡ ( 𝐐 , 𝐊 , 𝐕 ) = softmax ⁡ ( 𝐐𝐊 ⊤ d + 𝚲 ) ​ 𝐕 , \mathrm{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V})=\mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d}}+\boldsymbol{\Lambda}\right)\mathbf{V},
where 𝚲 ∈ \RR n × n \boldsymbol{\Lambda}\in\RR^{n\times n} is the additive causal mask (zeros on and below the diagonal; − ∞ -\infty above). For algebraic manipulations outside the softmax (e.g., Section  3.1 ), we use the Hadamard product ⊙ \odot with a binary causal mask, denoted by 𝐋 \mathbf{L} (ones on and below the diagonal; zeros above), to mask bilinear forms consistently.
2.2 Linear attention
Linear attentions  ( Wang et al., 2020 ; Katharopoulos et al., 2020 ; Choromanski et al., 2020 ) approximate the softmax kernel by a feature map ϕ : ℝ d → ℝ r \phi:\mathbb{R}^{d}\!\to\!\mathbb{R}^{r} (maybe unnormalized):
Attn ​ ( 𝐐 , 𝐊 , 𝐕 ) i ≈ ϕ ​ ( 𝐪 i ) ⊤ ​ ( ∑ j ϕ ⁡ ( 𝐤 j ) ​ 𝐯 j ⊤ ) ϕ ​ ( 𝐪 i ) ⊤ ​ ( ∑ j ϕ ⁡ ( 𝐤 j ) ) . \mathrm{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V})_{i}\approx\frac{\phi(\mathbf{q}_{i})^{\top}\big(\sum_{j}\phi(\mathbf{k}_{j})\mathbf{v}_{j}^{\top}\big)}{\phi(\mathbf{q}_{i})^{\top}\big(\sum_{j}\phi(\mathbf{k}_{j})\big)}.
Maintaining the running sums ∑ j ϕ ⁡ ( 𝐤 j ) ​ 𝐯 j ⊤ \sum_{j}\phi(\mathbf{k}_{j})\mathbf{v}_{j}^{\top} and ∑ j ϕ ⁡ ( 𝐤 j ) \sum_{j}\phi(\mathbf{k}_{j}) yields O ⁡ ( n ​ r ​ ( d + d v ) ) O(n\,r(d{+}d_{v})) time and O ⁡ ( r ​ d v ) O(r\,d_{v}) memory complexity.
3 Higher-order Linear Attention
time → \rightarrow ( 𝐒 0 K , 𝐂 0 Q ​ V CLOSE , \bigl(\mathbf{S}^{K}_{0},\mathbf{C}^{QV}_{0}, OPEN 𝐦 0 Q , 𝐆 0 , 𝐡 0 ) \mathbf{m}^{Q}_{0},\mathbf{G}_{0},\mathbf{h}_{0}\bigr) ( 𝐒 1 K , 𝐂 1 Q ​ V CLOSE , \bigl(\mathbf{S}^{K}_{1},\mathbf{C}^{QV}_{1}, OPEN 𝐦 1 Q , 𝐆 1 , 𝐡 1 ) \mathbf{m}^{Q}_{1},\mathbf{G}_{1},\mathbf{h}_{1}\bigr) ( 𝐒 2 K , 𝐂 2 Q ​ V CLOSE , \bigl(\mathbf{S}^{K}_{2},\mathbf{C}^{QV}_{2}, OPEN 𝐦 2 Q , 𝐆 2 , 𝐡 2 ) \mathbf{m}^{Q}_{2},\mathbf{G}_{2},\mathbf{h}_{2}\bigr) ⋯ \cdots ( 𝐒 t K , 𝐂 t Q ​ V CLOSE , \bigl(\mathbf{S}^{K}_{t},\mathbf{C}^{QV}_{t}, OPEN 𝐦 t Q , 𝐆 t , 𝐡 t ) \mathbf{m}^{Q}_{t},\mathbf{G}_{t},\mathbf{h}_{t}\bigr) 𝐪 1 \mathbf{q}_{1} 𝐤 1 \mathbf{k}_{1} 𝐯 1 \mathbf{v}_{1} 𝐪 2 \mathbf{q}_{2} 𝐤 2 \mathbf{k}_{2} 𝐯 2 \mathbf{v}_{2} 𝐪 t \mathbf{q}_{t} 𝐤 t \mathbf{k}_{t} 𝐯 t \mathbf{v}_{t} write outer products + + cross-term 𝐤 s ​ ( 𝐤 s ⊤ ​ 𝐂 s − 1 Q ​ V ) \mathbf{k}_{s}(\mathbf{k}_{s}^{\!\top}\mathbf{C}^{QV}_{s-1}) 𝐪 t \mathbf{q}_{t} 𝐨 t \mathbf{o}_{t} read q t ⊤ ​ ( S t K ​ C t Q ​ V − G t ) \mathbf{q}_{t}^{\!\top}(\mathbf{S}^{K}_{t}\mathbf{C}^{QV}_{t}{-}\mathbf{G}_{t}) 𝐒 t K = 𝐒 t − 1 K + 𝐤 t ​ 𝐤 t ⊤ , 𝐂 t Q ​ V = 𝐂 t − 1 Q ​ V + 𝐪 t ​ 𝐯 t ⊤ , 𝐦 t Q = 𝐦 t − 1 Q + 𝐪 t 𝐆 t = 𝐆 t − 1 + 𝐤 t ​ ( 𝐤 t ⊤ ​ 𝐂 t − 1 Q ​ V ) , 𝐡 t = 𝐡 t − 1 + 𝐤 t ​ ( 𝐤 t ⊤ ​ 𝐦 t − 1 Q ) 𝐨 t = 𝐪 t ⊤ ​ ( 𝐒 t K ​ 𝐂 t Q ​ V − 𝐆 t ) \displaystyle\begin{aligned} \mathbf{S}^{K}_{t}&=\mathbf{S}^{K}_{t-1}+\mathbf{k}_{t}\mathbf{k}_{t}^{\!\top},\quad\mathbf{C}^{QV}_{t}=\mathbf{C}^{QV}_{t-1}+\mathbf{q}_{t}\mathbf{v}_{t}^{\!\top},\quad\mathbf{m}^{Q}_{t}=\mathbf{m}^{Q}_{t-1}+\mathbf{q}_{t}\\[2.0pt]
\mathbf{G}_{t}&=\mathbf{G}_{t-1}+\mathbf{k}_{t}\bigl(\mathbf{k}_{t}^{\!\top}\mathbf{C}^{QV}_{t-1}\bigr),\quad\mathbf{h}_{t}=\mathbf{h}_{t-1}+\mathbf{k}_{t}\bigl(\mathbf{k}_{t}^{\!\top}\mathbf{m}^{Q}_{t-1}\bigr)\\[2.0pt]
\mathbf{o}_{t}&=\mathbf{q}_{t}^{\!\top}\!\bigl(\mathbf{S}^{K}_{t}\mathbf{C}^{QV}_{t}-\mathbf{G}_{t}\bigr)\end{aligned} 𝒪 ⁡ ( N ⁡ ( d 2 + d ​ d v ) ) \mathcal{O}(N(d^{2}{+}d\,d_{v})) time 𝒪 ⁡ ( d 2 + d ​ d v ) \mathcal{O}(d^{2}{+}d\,d_{v}) state at inference ≡ \equiv exact equality for zero-initialised state :
𝐒 t K = ∑ i ≤ t 𝐤 i ​ 𝐤 i ⊤ , 𝐂 t Q ​ V = ∑ i ≤ t 𝐪 i ​ 𝐯 i ⊤ , 𝐆 t = ∑ i ≤ t 𝐤 i ​ 𝐤 i ⊤ ​ 𝐂 i − 1 Q ​ V \displaystyle\mathbf{S}^{K}_{t}=\!\!\sum_{i\leq t}\!\mathbf{k}_{i}\mathbf{k}_{i}^{\!\top},\;\mathbf{C}^{QV}_{t}=\!\!\sum_{i\leq t}\!\mathbf{q}_{i}\mathbf{v}_{i}^{\!\top},\;\mathbf{G}_{t}=\!\!\sum_{i\leq t}\!\mathbf{k}_{i}\mathbf{k}_{i}^{\!\top}\mathbf{C}^{QV}_{i-1} ⟹ 𝐨 t = ∑ j ≤ t ( ∑ i ≤ j ( 𝐪 t ⊤ 𝐤 i ) ( 𝐪 j ⊤ 𝐤 i ) ) 𝐯 j ⊤ = [ ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) ⊤ ⊙ 𝐋 ] t , : 𝐕 \displaystyle\Longrightarrow\;\mathbf{o}_{t}=\sum_{j\leq t}\!\Bigl(\sum_{i\leq j}(\mathbf{q}_{t}^{\!\top}\mathbf{k}_{i})(\mathbf{q}_{j}^{\!\top}\mathbf{k}_{i})\Bigr)\mathbf{v}_{j}^{\!\top}\;=\;\bigl[(\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\!\top})(\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\!\top})^{\!\top}\!\odot\mathbf{L}\bigr]_{t,:}\mathbf{V} 𝐐 \mathbf{Q} N × d N\!\times\!d × \times 𝐊 ⊤ \mathbf{K}^{\!\top} d × N d\!\times\!N = = 𝐋 ⊙ 𝐐𝐊 ⊤ \mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\!\top} ≕ 𝐖 \eqqcolon\mathbf{W} N × N N\!\times\!N × \times 𝐖 ⊤ \mathbf{W}^{\!\top} N × N N\!\times\!N = = 𝐓 2 = 𝐖𝐖 ⊤ \mathbf{T}_{2}{=}\mathbf{W}\mathbf{W}^{\!\top} ⊙ 𝐋 \odot\,\mathbf{L} N × N N\!\times\!N (causal) × \times 𝐕 \mathbf{V} N × d v N\!\times\!d_{v} = = 𝐎 \mathbf{O} N × d v N\!\times\!d_{v} 𝐎 = [ ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) ​ ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) ⊤ ⊙ 𝐋 ] ​ 𝐕 ≡ 𝐨 t = ∑ j ≤ t ∑ i ≤ j ( 𝐪 t ⊤ ​ 𝐤 i ) ​ ( 𝐪 j ⊤ ​ 𝐤 i ) ​ 𝐯 j ⊤ \displaystyle\mathbf{O}\;=\;\bigl[\bigl(\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\!\top}\bigr)\bigl(\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\!\top}\bigr)^{\!\top}\odot\,\mathbf{L}\bigr]\,\mathbf{V}\;\;\equiv\;\;\mathbf{o}_{t}=\sum_{j\leq t}\sum_{i\leq j}(\mathbf{q}_{t}^{\!\top}\mathbf{k}_{i})(\mathbf{q}_{j}^{\!\top}\mathbf{k}_{i})\,\mathbf{v}_{j}^{\!\top} 𝒪 ⁡ ( N 2 ​ ( d + d v ) ) \mathcal{O}(N^{2}(d{+}d_{v})) time fully parallel over t t ≡ \equiv regroup tokens into M M chunks of size C C ,  N = M ​ C N=MC , associative scan with semidirect product over chunks : ( ⋅ ) A ⊕ ( ⋅ ) B = ( CLOSE 𝐒 A K + 𝐒 B K , 𝐂 A Q ​ V + 𝐂 B Q ​ V , 𝐦 A Q + 𝐦 B Q , OPEN 𝐆 A + 𝐆 B + 𝐒 B K ​ 𝐂 A Q ​ V , 𝐡 A + 𝐡 B + 𝐒 B K ​ 𝐦 A Q ) \displaystyle\begin{aligned} (\cdot)_{A}\,\oplus\,(\cdot)_{B}\;=\;\Bigl(&\mathbf{S}^{K}_{A}{+}\mathbf{S}^{K}_{B},\;\;\mathbf{C}^{QV}_{A}{+}\mathbf{C}^{QV}_{B},\;\;\mathbf{m}^{Q}_{A}{+}\mathbf{m}^{Q}_{B},\\
&\mathbf{G}_{A}{+}\mathbf{G}_{B}+\,\boxed{\mathbf{S}^{K}_{B}\mathbf{C}^{QV}_{A}}\,,\;\;\mathbf{h}_{A}{+}\mathbf{h}_{B}+\,\boxed{\mathbf{S}^{K}_{B}\mathbf{m}^{Q}_{A}}\Bigr)\end{aligned} 𝒮 ( 0 ) \mathcal{S}^{(0)} Chunk 1 𝐐 ( 1 ) \mathbf{Q}^{(1)} 𝐊 ( 1 ) ⊤ \mathbf{K}^{(1)\!\top} 𝐕 ( 1 ) \mathbf{V}^{(1)} 𝒮 ( 1 ) \mathcal{S}^{(1)} Chunk 2 𝐐 ( 2 ) \mathbf{Q}^{(2)} 𝐊 ( 2 ) ⊤ \mathbf{K}^{(2)\!\top} 𝐕 ( 2 ) \mathbf{V}^{(2)} 𝒮 ( 2 ) \mathcal{S}^{(2)} ⋯ \cdots Chunk M M 𝐐 ( M ) \mathbf{Q}^{(M)} 𝐊 ( M ) ⊤ \mathbf{K}^{(M)\!\top} 𝐕 ( M ) \mathbf{V}^{(M)} 𝒮 ( M ) \mathcal{S}^{(M)} cross-term S B K ​ C A Q ​ V \mathbf{S}^{K}_{B}\,\mathbf{C}^{QV}_{A} (and S B K ​ m A Q \mathbf{S}^{K}_{B}\,\mathbf{m}^{Q}_{A} ) 𝐎 ( 1 ) \mathbf{O}^{(1)} 𝐎 ( 2 ) \mathbf{O}^{(2)} 𝐎 ( M ) \mathbf{O}^{(M)} 𝒮 ( k ) = 𝒮 ( k − 1 ) ⊕ 𝒯 ( k ) (state tuple  ​ 𝒮 = ( 𝐒 K , 𝐂 Q ​ V , 𝐦 Q , 𝐆 , 𝐡 ) ​ ) 𝐎 t ( k ) = 𝐪 t ⊤ ​ ( 𝐒 K , ( k − 1 ) ​ 𝐂 Q ​ V , ( k − 1 ) − 𝐆 ( k − 1 ) ) ⏟ cross-chunk (carry from  ​ 𝒮 ( k − 1 ) ​ ) + [ ( 𝐋 ⊙ 𝐐 ( k ) 𝐊 ( k ) ⊤ ) ( 𝐋 ⊙ 𝐐 ( k ) 𝐊 ( k ) ⊤ ) ⊤ ⊙ 𝐋 ] t , : 𝐕 ( k ) ⏟ intra-chunk (parallel masked 2nd-order) \displaystyle\begin{aligned} \mathcal{S}^{(k)}&=\mathcal{S}^{(k-1)}\,\oplus\,\mathcal{T}^{(k)}\qquad\text{(state tuple }\mathcal{S}=(\mathbf{S}^{K},\mathbf{C}^{QV},\mathbf{m}^{Q},\mathbf{G},\mathbf{h})\text{)}\\[2.0pt]
\mathbf{O}^{(k)}_{t}&=\underbrace{\mathbf{q}_{t}^{\!\top}\!\bigl(\mathbf{S}^{K,(k-1)}\mathbf{C}^{QV,(k-1)}-\mathbf{G}^{(k-1)}\bigr)}_{\text{cross-chunk (carry from }\mathcal{S}^{(k-1)}\text{)}}\;+\;\underbrace{\bigl[(\mathbf{L}\odot\mathbf{Q}^{(k)}\mathbf{K}^{(k)\!\top})(\mathbf{L}\odot\mathbf{Q}^{(k)}\mathbf{K}^{(k)\!\top})^{\!\top}\!\odot\mathbf{L}\bigr]_{t,:}\mathbf{V}^{(k)}}_{\text{intra-chunk (parallel masked 2nd-order)}}\end{aligned} 𝒪 ⁡ ( N ​ C ​ ( d + d v ) + M ⁡ ( d 2 + d ​ d v ) ) \mathcal{O}\!\bigl(NC(d{+}d_{v}){+}M(d^{2}{+}d\,d_{v})\bigr) time M = N / C M=N/C sequential chunk steps A. Recurrent Form (causal HLA scan) B. Parallel Form (masked 2nd-order tensor attention) C. Chunk-wise Parallel Form (associative scan w/ semidirect product)
Figure 1: Three equivalent views of Higher-order Linear Attention (HLA, second order).
(A) The recurrent form maintains a constant-size state tuple
𝒮 t = ( 𝐒 t K , 𝐂 t Q ​ V , 𝐦 t Q , 𝐆 t , 𝐡 t ) \mathcal{S}_{t}=(\mathbf{S}^{K}_{t},\mathbf{C}^{QV}_{t},\mathbf{m}^{Q}_{t},\mathbf{G}_{t},\mathbf{h}_{t}) ,
with two additional cross-summaries 𝐆 t , 𝐡 t \mathbf{G}_{t},\mathbf{h}_{t} that enforce strict causality at second order.
(C) The chunk-wise parallel form interpolates between (A) and (B): the sequence is split into M M chunks of size C C , intra-chunk computation evaluates the masked second-order form in parallel.
In this section, we will introduce Higher-order Linear Attention ( HLA ). We begin with second-order linear attention as a warm-up, and present its extension to third-order linear attention in Section  7 .
Second-order tensor attention mechanism.
Second-order tensor attention can be written as
𝐓 2 := ( 𝐐𝐊 ⊤ ) ​ ( 𝐐𝐊 ⊤ ) ⊤ = 𝐐 ⁡ ( 𝐊 ⊤ ​ 𝐊 ) ​ 𝐐 ⊤ ∈ \RR n × n , \mathbf{T}_{2}:=(\mathbf{Q}\mathbf{K}^{\top})(\mathbf{Q}\mathbf{K}^{\top})^{\top}=\mathbf{Q}(\mathbf{K}^{\top}\mathbf{K})\mathbf{Q}^{\top}\in\RR^{n\times n},
HLA 2 ⁡ ( \Qb , \Kb , \Vb ) = 𝐓 2 ​ \Vb ∈ \RR n × d , \operatorname{HLA}_{2}(\Qb,\Kb,\Vb)=\mathbf{T}_{2}\Vb\in\RR^{n\times d},
so that [ 𝐓 2 ] i ​ j = 𝐪 i ⊤ ​ ( 𝐊 ⊤ ​ 𝐊 ) ​ 𝐪 j [\mathbf{T}_{2}]_{ij}=\mathbf{q}_{i}^{\top}(\mathbf{K}^{\top}\mathbf{K})\mathbf{q}_{j} . The right-hand side shows a dependence on the second moment 𝐊 ⊤ ​ 𝐊 ∈ ℝ d × d \mathbf{K}^{\top}\mathbf{K}\in\mathbb{R}^{d\times d} , suggesting streaming implementations via prefix moments.
We maintain prefix summaries at time t t :
𝐒 t K \displaystyle\mathbf{S}_{t}^{K}
≔ ∑ i ≤ t 𝐤 i ​ 𝐤 i ⊤ ∈ \RR d × d , \displaystyle\coloneqq\sum_{i\leq t}\mathbf{k}_{i}\mathbf{k}_{i}^{\top}\in\RR^{d\times d},
𝐂 t Q ​ V \displaystyle\mathbf{C}_{t}^{QV}
≔ ∑ i ≤ t 𝐪 i ​ 𝐯 i ⊤ ∈ \RR d × d v , \displaystyle\coloneqq\sum_{i\leq t}\mathbf{q}_{i}\mathbf{v}_{i}^{\top}\in\RR^{d\times d_{v}},
𝐦 t Q \displaystyle\mathbf{m}_{t}^{Q}
≔ ∑ i ≤ t 𝐪 i ∈ \RR d . \displaystyle\coloneqq\sum_{i\leq t}\mathbf{q}_{i}\in\RR^{d}.
All the above prefix summaries can be updated in a streaming fashion. In particular, the updates of 𝐒 t K \mathbf{S}_{t}^{K} and 𝐂 t Q ​ V \mathbf{C}_{t}^{QV} cost O ⁡ ( d 2 ) O(d^{2}) and O ⁡ ( d ​ d v ) O(d\,d_{v}) time per token, respectively.
Unnormalized HLA.
The output of second-order HLA at time t t is the numerator-style bilinear form built from prefix moments:
𝐨 t ≔ 𝐪 t ⊤ ​ 𝐒 t K ​ 𝐂 t Q ​ V . \mathbf{o}_{t}\;\coloneqq\;\mathbf{q}_{t}^{\top}\mathbf{S}_{t}^{K}\mathbf{C}_{t}^{QV}.
(1)
This choice avoids length-dependent renormalization while preserving streaming updates and the same state as the normalized variant.
Normalized HLA.
In order to define the normalized output of HLA, we define the numerator and denominator at t t as follows:
num t = 𝐪 t ⊤ ​ 𝐒 t K ​ 𝐂 t Q ​ V , den t = 𝐪 t ⊤ ​ 𝐒 t K ​ 𝐦 t Q , \text{num}_{t}=\mathbf{q}_{t}^{\top}\mathbf{S}_{t}^{K}\mathbf{C}_{t}^{QV},\qquad\text{den}_{t}=\mathbf{q}_{t}^{\top}\mathbf{S}_{t}^{K}\mathbf{m}_{t}^{Q},
and the normalized output of HLA is given by
𝐨 t = num t den t + ε = 𝐪 t ⊤ ​ 𝐒 t K ​ 𝐂 t Q ​ V 𝐪 t ⊤ ​ 𝐒 t K ​ 𝐦 t Q + ε , \mathbf{o}_{t}=\frac{\text{num}_{t}}{\text{den}_{t}+\varepsilon}=\frac{\mathbf{q}_{t}^{\top}\mathbf{S}_{t}^{K}\mathbf{C}_{t}^{QV}}{\mathbf{q}_{t}^{\top}\mathbf{S}_{t}^{K}\mathbf{m}_{t}^{Q}+\varepsilon},
(2)
where ε > 0 \varepsilon>0 is a small constant added for numerical stability.
Notably, 𝐒 t K \mathbf{S}_{t}^{K} acts as a learned, data-dependent metric on query space; 𝐂 t Q ​ V \mathbf{C}_{t}^{QV} is a value accumulator modulated by past queries; and 𝐦 t Q \mathbf{m}_{t}^{Q} provides a query mass for optional scale control. This mirrors a second-order polynomial kernel in ( 𝐪 , 𝐤 ) (\mathbf{q},\mathbf{k}) while remaining strictly streaming and causal once masked (Section  3.1 ).
Connection with linear attention.
Setting 𝐒 t K = 𝐈 \mathbf{S}_{t}^{K}=\mathbf{I} yields
num t = 𝐪 t ⊤ ​ 𝐂 t Q ​ V = ∑ i ≤ t ( 𝐪 t ⊤ ​ 𝐪 i ) ​ 𝐯 i ⊤ , den t = 𝐪 t ⊤ ​ 𝐦 t Q = ∑ i ≤ t 𝐪 t ⊤ ​ 𝐪 i , \text{num}_{t}=\mathbf{q}_{t}^{\top}\mathbf{C}_{t}^{QV}=\sum_{i\leq t}(\mathbf{q}_{t}^{\top}\mathbf{q}_{i})\,\mathbf{v}_{i}^{\top},\qquad\text{den}_{t}=\mathbf{q}_{t}^{\top}\mathbf{m}_{t}^{Q}=\sum_{i\leq t}\mathbf{q}_{t}^{\top}\mathbf{q}_{i},
So the normalized output reduces to a linear-attention form with kernel K ⁡ ( 𝐪 t , 𝐪 i ) = 𝐪 t ⊤ ​ 𝐪 i K(\mathbf{q}_{t},\mathbf{q}_{i})=\mathbf{q}_{t}^{\top}\mathbf{q}_{i} . When queries and keys are tied ( 𝐪 i ≡ 𝐤 i \mathbf{q}_{i}\equiv\mathbf{k}_{i} ), this coincides with linear attention using the identity feature map ϕ ⁡ ( x ) = x \phi(x)=x . In general, second-order HLA implements the data-adaptive degree-2 polynomial kernel
K t ​ ( 𝐪 , 𝐪 ′ ) = 𝐪 ⊤ ​ 𝐒 t K ​ 𝐪 ′ K_{t}(\mathbf{q},\mathbf{q}^{\prime})=\mathbf{q}^{\top}\mathbf{S}_{t}^{K}\mathbf{q}^{\prime}
whose metric 𝐒 t K = ∑ i ≤ t 𝐤 i ​ 𝐤 i ⊤ \mathbf{S}_{t}^{K}=\sum_{i\leq t}\mathbf{k}_{i}\mathbf{k}_{i}^{\top} depends on the past keys, strictly enriching first-order linearizations while retaining streaming. Absent tying 𝐪 ≡ 𝐤 \mathbf{q}\equiv\mathbf{k} , this differs from identity-feature linear attention.
3.1 Causal masking via extended summaries
Let 𝐋 \mathbf{L} denote the binary causal mask (lower-triangular, including the diagonal). For the masked second-order matrix,
[ ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) ​ ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) ⊤ ] t , j = ∑ i ≤ min ⁡ ( t , j ) ( 𝐪 t ⊤ ​ 𝐤 i ) ​ ( 𝐪 j ⊤ ​ 𝐤 i ) = 𝐪 t ⊤ ​ 𝐒 min ⁡ ( t , j ) K ​ 𝐪 j . \big[(\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\top})(\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\top})^{\top}\big]_{t,j}=\sum_{i\leq\min(t,j)}(\mathbf{q}_{t}^{\top}\mathbf{k}_{i})(\mathbf{q}_{j}^{\top}\mathbf{k}_{i})=\mathbf{q}_{t}^{\top}\mathbf{S}_{\min(t,j)}^{K}\mathbf{q}_{j}.
Equivalently, the strictly causal second-order output at time t t can be written in matrix form by masking on the right before applying values:
𝐨 t = ( [ ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) ⊤ ] ⊙ 𝐋 ) t , : 𝐕 . \mathbf{o}_{t}=\Big(\big[(\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\top})(\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\top})^{\top}\big]\odot\mathbf{L}\Big)_{t,:}\,\mathbf{V}.
This row-wise ⊙ 𝐋 \odot\mathbf{L} enforces the restriction j ≤ t j\leq t when multiplying by 𝐕 \mathbf{V} .
Define two additional prefix summaries
𝐆 t \displaystyle\mathbf{G}_{t}
≔ ∑ i ≤ t ( 𝐤 i ​ 𝐤 i ⊤ ) ​ 𝐂 i − 1 Q ​ V ∈ \RR d × d v , \displaystyle\coloneqq\sum_{i\leq t}\left(\mathbf{k}_{i}\mathbf{k}_{i}^{\top}\right)\mathbf{C}_{i-1}^{QV}\in\RR^{d\times d_{v}},
𝐡 t \displaystyle\mathbf{h}_{t}
≔ ∑ i ≤ t ( 𝐤 i ​ 𝐤 i ⊤ ) ​ 𝐦 i − 1 Q ∈ \RR d . \displaystyle\coloneqq\sum_{i\leq t}\left(\mathbf{k}_{i}\mathbf{k}_{i}^{\top}\right)\mathbf{m}_{i-1}^{Q}\in\RR^{d}.
We have the following theorem, which gives the unnormalized and normalized outputs of HLA with a causal mask.
Theorem 3.1 (Masked streaming identity for second order) .
For each t t , let
num t mask = 𝐪 t ⊤ ​ ( 𝐒 t K ​ 𝐂 t Q ​ V − 𝐆 t ) , den t mask = 𝐪 t ⊤ ​ ( 𝐒 t K ​ 𝐦 t Q − 𝐡 t ) . \text{num}_{t}^{\mathrm{mask}}=\mathbf{q}_{t}^{\top}\!\left(\mathbf{S}_{t}^{K}\mathbf{C}_{t}^{QV}-\mathbf{G}_{t}\right),\qquad\text{den}_{t}^{\mathrm{mask}}=\mathbf{q}_{t}^{\top}\!\left(\mathbf{S}_{t}^{K}\mathbf{m}_{t}^{Q}-\mathbf{h}_{t}\right).
Consequently, the strictly causal, masked default unnormalized output is
𝐨 t = 𝐪 t ⊤ ​ ( 𝐒 t K ​ 𝐂 t Q ​ V − 𝐆 t ) . \mathbf{o}_{t}\;=\;\mathbf{q}_{t}^{\top}\!\left(\mathbf{S}_{t}^{K}\mathbf{C}_{t}^{QV}-\mathbf{G}_{t}\right).
(3)
An optional linear normalization divides by the masked denominator,
𝐨 t = 𝐪 t ⊤ ​ ( 𝐒 t K ​ 𝐂 t Q ​ V − 𝐆 t ) 𝐪 t ⊤ ​ ( 𝐒 t K ​ 𝐦 t Q − 𝐡 t ) + ε , \mathbf{o}_{t}=\frac{\mathbf{q}_{t}^{\top}\!\left(\mathbf{S}_{t}^{K}\mathbf{C}_{t}^{QV}-\mathbf{G}_{t}\right)}{\mathbf{q}_{t}^{\top}\!\left(\mathbf{S}_{t}^{K}\mathbf{m}_{t}^{Q}-\mathbf{h}_{t}\right)+\varepsilon},
(4)
where ε > 0 \varepsilon>0 is a small constant added for numerical stability.
Proof 3.2 .
Let 𝐖 = 𝐋 ⊙ ( 𝐐𝐊 ⊤ ) \mathbf{W}=\mathbf{L}\odot(\mathbf{Q}\mathbf{K}^{\top}) with 𝐋 \mathbf{L} lower-triangular including the diagonal. For the second-order weight matrix, we have
𝐖𝐖 ⊤ \mathbf{W}\mathbf{W}^{\top} with entries
( 𝐖𝐖 ⊤ ) t , j = ∑ i ≤ min ⁡ ( t , j ) ( 𝐪 t ⊤ ​ 𝐤 i ) ​ ( 𝐪 j ⊤ ​ 𝐤 i ) (\mathbf{W}\mathbf{W}^{\top})_{t,j}=\sum_{i\leq\min(t,j)}(\mathbf{q}_{t}^{\top}\mathbf{k}_{i})(\mathbf{q}_{j}^{\top}\mathbf{k}_{i}) .
Then the masked, unnormalized numerator at time t t is
num t mask = ∑ j ≤ t ( 𝐖𝐖 ⊤ ) t , j ​ 𝐯 j ⊤ = ∑ j ≤ t ( ∑ i ≤ j 𝐪 t ⊤ ​ 𝐤 i ​ 𝐤 i ⊤ ​ 𝐪 j ) ​ 𝐯 j ⊤ = 𝐪 t ⊤ ​ ∑ j ≤ t ( ∑ i ≤ j 𝐤 i ​ 𝐤 i ⊤ ) ​ 𝐪 j ​ 𝐯 j ⊤ , \text{num}_{t}^{\mathrm{mask}}=\sum_{j\leq t}(\mathbf{W}\mathbf{W}^{\top})_{t,j}\,\mathbf{v}_{j}^{\top}\,=\,\sum_{j\leq t}\Big(\sum_{i\leq j}\mathbf{q}_{t}^{\top}\mathbf{k}_{i}\,\mathbf{k}_{i}^{\top}\mathbf{q}_{j}\Big)\mathbf{v}_{j}^{\top}=\mathbf{q}_{t}^{\top}\sum_{j\leq t}\!\Big(\sum_{i\leq j}\mathbf{k}_{i}\mathbf{k}_{i}^{\top}\Big)\mathbf{q}_{j}\mathbf{v}_{j}^{\top},
where the second equality uses the fact that min ⁡ ( t , j ) = j \min(t,j)=j when j ≤ t j\leq t .
Interchanging finite sums yields
∑ j ≤ t ( ∑ i ≤ j 𝐤 i ​ 𝐤 i ⊤ ) ​ 𝐪 j ​ 𝐯 j ⊤ = ∑ j ≤ t 𝐒 j K ​ 𝐪 j ​ 𝐯 j ⊤ = ∑ j ≤ t 𝐒 t K ​ 𝐪 j ​ 𝐯 j ⊤ ⏟ I 1 − ∑ j ≤ t ( ∑ j < i ≤ t 𝐤 i ​ 𝐤 i ⊤ ) ​ 𝐪 j ​ 𝐯 j ⊤ ⏟ I 2 , \displaystyle\sum_{j\leq t}\!\Big(\sum_{i\leq j}\mathbf{k}_{i}\mathbf{k}_{i}^{\top}\Big)\mathbf{q}_{j}\mathbf{v}_{j}^{\top}=\sum_{j\leq t}\mathbf{S}_{j}^{K}\,\mathbf{q}_{j}\mathbf{v}_{j}^{\top}=\underbrace{\sum_{j\leq t}\mathbf{S}_{t}^{K}\,\mathbf{q}_{j}\mathbf{v}_{j}^{\top}}_{I_{1}}-\underbrace{\sum_{j\leq t}\Big(\sum_{j<i\leq t}\mathbf{k}_{i}\mathbf{k}_{i}^{\top}\Big)\mathbf{q}_{j}\mathbf{v}_{j}^{\top}}_{I_{2}},
(5)
where the last equality holds due to 𝐒 j K = 𝐒 t K − ∑ j < i ≤ t 𝐤 i ​ 𝐤 i ⊤ \mathbf{S}_{j}^{K}=\mathbf{S}_{t}^{K}-\sum_{j<i\leq t}\mathbf{k}_{i}\mathbf{k}_{i}^{\top} .
In Eq. ( 5 ), the first term I 1 I_{1} equals 𝐒 t K ​ 𝐂 t Q ​ V \mathbf{S}_{t}^{K}\mathbf{C}_{t}^{QV} . For the second term I 2 I_{2} , swap the order of summation:
∑ j ≤ t ∑ i > j ( ⋅ ) = ∑ i ≤ t ∑ j < i ( ⋅ ) \sum_{j\leq t}\sum_{i>j}(\cdot)=\sum_{i\leq t}\sum_{j<i}(\cdot) , we can obtain
I 2 = ∑ i ≤ t ( 𝐤 i ​ 𝐤 i ⊤ ) ​ ( ∑ j < i 𝐪 j ​ 𝐯 j ⊤ ) = 𝐆 t I_{2}=\sum_{i\leq t}\left(\mathbf{k}_{i}\mathbf{k}_{i}^{\top}\right)\!\!\left(\sum_{j<i}\mathbf{q}_{j}\mathbf{v}_{j}^{\top}\right)=\mathbf{G}_{t} .
This proves the numerator identity. The proof for the denominator is analogous with 𝐯 j \mathbf{v}_{j} replaced by 1 1 (i.e., 𝐪 j \mathbf{q}_{j} replaced by 1 1 -summaries), yielding
𝐒 t K ​ 𝐦 t Q − 𝐡 t \mathbf{S}_{t}^{K}\mathbf{m}_{t}^{Q}-\mathbf{h}_{t} . Finally, the division by den t mask + ε \text{den}_{t}^{\mathrm{mask}}+\varepsilon gives Eq. ( 4 ).
Online updates.
Using the fact that ( 𝐤𝐤 ⊤ ) ​ X = 𝐤 ⁡ ( 𝐤 ⊤ ​ X ) (\mathbf{k}\mathbf{k}^{\top})X=\mathbf{k}(\mathbf{k}^{\top}X) , we have
𝐒 t K \displaystyle\mathbf{S}_{t}^{K}
= 𝐒 t − 1 K + 𝐤 t ​ 𝐤 t ⊤ , \displaystyle=\mathbf{S}_{t-1}^{K}+\mathbf{k}_{t}\mathbf{k}_{t}^{\top},
𝐂 t Q ​ V \displaystyle\mathbf{C}_{t}^{QV}
= 𝐂 t − 1 Q ​ V + 𝐪 t ​ 𝐯 t ⊤ , \displaystyle=\mathbf{C}_{t-1}^{QV}+\mathbf{q}_{t}\mathbf{v}_{t}^{\top},
𝐦 t Q \displaystyle\mathbf{m}_{t}^{Q}
= 𝐦 t − 1 Q + 𝐪 t , \displaystyle=\mathbf{m}_{t-1}^{Q}+\mathbf{q}_{t},
𝐆 t \displaystyle\mathbf{G}_{t}
= 𝐆 t − 1 + 𝐤 t ​ ( 𝐤 t ⊤ ​ 𝐂 t − 1 Q ​ V ) , \displaystyle=\mathbf{G}_{t-1}+\mathbf{k}_{t}(\mathbf{k}_{t}^{\top}\mathbf{C}_{t-1}^{QV}),
𝐡 t \displaystyle\mathbf{h}_{t}
= 𝐡 t − 1 + 𝐤 t ​ ( 𝐤 t ⊤ ​ 𝐦 t − 1 Q ) . \displaystyle=\mathbf{h}_{t-1}+\mathbf{k}_{t}(\mathbf{k}_{t}^{\top}\mathbf{m}_{t-1}^{Q}).
Therefore, the per-token cost remains O ⁡ ( d 2 + d ​ d v ) O(d^{2}{+}d\,d_{v}) in total.
4 Chunk-parallel training via associative scans
In Section 3.1 , we have presented the recurrent form for second-order HLA. As we know, training a purely recurrent model is inefficient on GPUs. We adopt within-chunk scans with width w w and inter-chunk scans across B B chunks  ( Blelloch, 1990 ) . A similar technique has been widely used in the literature of linear attention  ( Yang et al., 2023 ; Qin et al., 2024 ) .
We write B c B_{c} for the number of chunks to avoid overloading B B elsewhere; thus, inter-chunk scans are across B c B_{c} chunks.
4.1 Unmasked monoid
Let 𝒮 = ( 𝐒 , 𝐂 , 𝐦 ) \mathcal{S}=(\mathbf{S},\mathbf{C},\mathbf{m}) with token “deltas” Δ ​ 𝐒 t = 𝐤 t ​ 𝐤 t ⊤ \Delta\mathbf{S}_{t}=\mathbf{k}_{t}\mathbf{k}_{t}^{\top} , Δ ​ 𝐂 t = 𝐪 t ​ 𝐯 t ⊤ \Delta\mathbf{C}_{t}=\mathbf{q}_{t}\mathbf{v}_{t}^{\top} , Δ ​ 𝐦 t = 𝐪 t \Delta\mathbf{m}_{t}=\mathbf{q}_{t} . Define elementary segments 𝒯 t = ( Δ ​ 𝐒 t , Δ ​ 𝐂 t , Δ ​ 𝐦 t ) \mathcal{T}_{t}=(\Delta\mathbf{S}_{t},\Delta\mathbf{C}_{t},\Delta\mathbf{m}_{t}) and the additive monoid
( 𝐒 A , 𝐂 A , 𝐦 A ) ⊕ ( 𝐒 B , 𝐂 B , 𝐦 B ) = ( 𝐒 A + 𝐒 B , 𝐂 A + 𝐂 B , 𝐦 A + 𝐦 B ) . (\mathbf{S}_{A},\mathbf{C}_{A},\mathbf{m}_{A})\oplus(\mathbf{S}_{B},\mathbf{C}_{B},\mathbf{m}_{B})=(\mathbf{S}_{A}{+}\mathbf{S}_{B},\,\mathbf{C}_{A}{+}\mathbf{C}_{B},\,\mathbf{m}_{A}{+}\mathbf{m}_{B}).
An exclusive Blelloch scan on { 𝒯 1 , … , 𝒯 w } \{\mathcal{T}_{1},\ldots,\mathcal{T}_{w}\} yields per-token prefixes 𝒫 t = ⨁ i < t 𝒯 i \mathcal{P}_{t}=\bigoplus_{i<t}\mathcal{T}_{i} , from which the inclusive state at t t is obtained locally by adding 𝒯 t \mathcal{T}_{t} . Here and below, A A then B B denotes adjacent segments in time (all indices in A A precede those in B B ).
4.2 Masked semidirect product
For the masked case use 𝒮 = ( 𝐒 , 𝐂 , 𝐦 , 𝐆 , 𝐡 ) \mathcal{S}=(\mathbf{S},\mathbf{C},\mathbf{m},\mathbf{G},\mathbf{h}) . For a single-token segment, 𝐆 = 𝐡 = 𝟎 \mathbf{G}=\mathbf{h}=\mathbf{0} . Concatenation is
( 𝐒 A , \displaystyle(\mathbf{S}_{A},
OPEN 𝐂 A , 𝐦 A , 𝐆 A , 𝐡 A ) ⊕ ( 𝐒 B , 𝐂 B , 𝐦 B , 𝐆 B , 𝐡 B ) = \displaystyle\mathbf{C}_{A},\mathbf{m}_{A},\mathbf{G}_{A},\mathbf{h}_{A})\oplus(\mathbf{S}_{B},\mathbf{C}_{B},\mathbf{m}_{B},\mathbf{G}_{B},\mathbf{h}_{B})=
(6)
( 𝐒 A + 𝐒 B , 𝐂 A + 𝐂 B , 𝐦 A + 𝐦 B , 𝐆 A + 𝐆 B + 𝐒 B ​ 𝐂 A , 𝐡 A + 𝐡 B + 𝐒 B ​ 𝐦 A ) , \displaystyle\big(\mathbf{S}_{A}{+}\mathbf{S}_{B},\;\mathbf{C}_{A}{+}\mathbf{C}_{B},\;\mathbf{m}_{A}{+}\mathbf{m}_{B},\;\mathbf{G}_{A}{+}\mathbf{G}_{B}+\mathbf{S}_{B}\mathbf{C}_{A},\;\mathbf{h}_{A}{+}\mathbf{h}_{B}+\mathbf{S}_{B}\mathbf{m}_{A}\big),
which is associative (direct expansion). Perform the same exclusive scan; per-token inclusive states follow by adding the local deltas and the cross-terms Δ ​ 𝐒 t ​ 𝐂 t − 1 \Delta\mathbf{S}_{t}\mathbf{C}_{t-1} and Δ ​ 𝐒 t ​ 𝐦 t − 1 \Delta\mathbf{S}_{t}\mathbf{m}_{t-1} .
Decay-aware monoid.
Let γ ∈ ( 0 , 1 ) \gamma\in(0,1) be a fixed exponential decay and let a segment 𝒳 \mathcal{X} carry its length ℓ ⁡ ( 𝒳 ) \ell(\mathcal{X}) and attenuation ρ ⁡ ( 𝒳 ) ≔ γ ℓ ⁡ ( 𝒳 ) \rho(\mathcal{X})\coloneqq\gamma^{\ell(\mathcal{X})} . For the unmasked triple 𝒮 = ( 𝐒 , 𝐂 , 𝐦 ) \mathcal{S}=(\mathbf{S},\mathbf{C},\mathbf{m}) the decayed concatenation is
( 𝐒 A , 𝐂 A , 𝐦 A , ρ A ) ⊕ γ ( 𝐒 B , 𝐂 B , 𝐦 B , ρ B ) = ( ρ B 𝐒 A + 𝐒 B , ρ B 𝐂 A + 𝐂 B , ρ B 𝐦 A + 𝐦 B , ρ A ρ B ) , (\mathbf{S}_{A},\mathbf{C}_{A},\mathbf{m}_{A},\rho_{A})\oplus_{\gamma}(\mathbf{S}_{B},\mathbf{C}_{B},\mathbf{m}_{B},\rho_{B})=\big(\rho_{B}\mathbf{S}_{A}{+}\mathbf{S}_{B},\;\rho_{B}\mathbf{C}_{A}{+}\mathbf{C}_{B},\;\rho_{B}\mathbf{m}_{A}{+}\mathbf{m}_{B},\;\rho_{A}\rho_{B}\big),
and analogously for the masked ( 𝐒 , 𝐂 , 𝐦 , 𝐆 , 𝐡 ) (\mathbf{S},\mathbf{C},\mathbf{m},\mathbf{G},\mathbf{h}) state:
( 𝐒 A , \displaystyle(\mathbf{S}_{A},
𝐂 A , 𝐦 A , 𝐆 A , 𝐡 A , ρ A ) ⊕ γ ( 𝐒 B , 𝐂 B , 𝐦 B , 𝐆 B , 𝐡 B , ρ B ) = \displaystyle\mathbf{C}_{A},\mathbf{m}_{A},\mathbf{G}_{A},\mathbf{h}_{A},\rho_{A})\oplus_{\gamma}(\mathbf{S}_{B},\mathbf{C}_{B},\mathbf{m}_{B},\mathbf{G}_{B},\mathbf{h}_{B},\rho_{B})=
( ρ B 𝐒 A + 𝐒 B , ρ B 𝐂 A + 𝐂 B , ρ B 𝐦 A + 𝐦 B , \displaystyle\Big(\rho_{B}\mathbf{S}_{A}{+}\mathbf{S}_{B},\;\rho_{B}\mathbf{C}_{A}{+}\mathbf{C}_{B},\;\rho_{B}\mathbf{m}_{A}{+}\mathbf{m}_{B},
OPEN ρ B ​ 𝐆 A + 𝐆 B + 𝐒 B ​ ( ρ B ​ 𝐂 A ) , ρ B ​ 𝐡 A + 𝐡 B + 𝐒 B ​ ( ρ B ​ 𝐦 A ) , ρ A ​ ρ B ) . \displaystyle\rho_{B}\mathbf{G}_{A}{+}\mathbf{G}_{B}+\mathbf{S}_{B}(\rho_{B}\mathbf{C}_{A}),\;\rho_{B}\mathbf{h}_{A}{+}\mathbf{h}_{B}+\mathbf{S}_{B}(\rho_{B}\mathbf{m}_{A}),\;\rho_{A}\rho_{B}\Big).
Associativity follows from bilinearity and ρ \rho -multiplicativity.
Theorem 4.1 (Scan equivalence: serial vs. (decayed) associative scans) .
Consider a sequence of token segments { 𝒯 1 , … , 𝒯 n } \{\mathcal{T}_{1},\ldots,\mathcal{T}_{n}\} and either ⊕ \oplus (no decay) or ⊕ γ \oplus_{\gamma} (with decay). Let 𝒫 t \mathcal{P}_{t} be the exclusive prefix obtained by a Blelloch scan under the chosen operator. For each t t , the inclusive state computed locally from 𝒫 t \mathcal{P}_{t} and 𝒯 t \mathcal{T}_{t} equals the state produced by a serial left-to-right recurrence on tokens 1 : t 1{:}t . Consequently, the per-token masked outputs are identical to those of the serial algorithm.
Proof 4.2 .
We prove for the masked, decayed case; the other cases are specializations. Define the serial recurrence
𝒳 t = Φ γ ​ ( 𝒳 t − 1 , 𝒯 t ) \mathcal{X}_{t}=\Phi_{\gamma}(\mathcal{X}_{t-1},\mathcal{T}_{t}) given by the online updates in Section  3.1 with decay γ \gamma . By construction,
Φ γ \Phi_{\gamma} coincides with the binary map f γ ( 𝒳 , 𝒴 ) ≔ 𝒳 ⊕ γ 𝒴 f_{\gamma}(\mathcal{X},\mathcal{Y})\coloneqq\mathcal{X}\oplus_{\gamma}\mathcal{Y} when 𝒴 \mathcal{Y} is a single-token segment. Because ⊕ γ \oplus_{\gamma} is associative with identity the zero-length segment ℰ \mathcal{E} (all-zero summaries, ρ = 1 \rho=1 ), the Blelloch scan yields
𝒫 t = ℰ ⊕ γ 𝒯 1 ⊕ γ ⋯ ⊕ γ 𝒯 t − 1 \mathcal{P}_{t}=\mathcal{E}\oplus_{\gamma}\mathcal{T}_{1}\oplus_{\gamma}\cdots\oplus_{\gamma}\mathcal{T}_{t-1} . The local inclusive update computes 𝒫 t ⊕ γ 𝒯 t \mathcal{P}_{t}\oplus_{\gamma}\mathcal{T}_{t} , which equals 𝒳 t \mathcal{X}_{t} by associativity and the definition of Φ γ \Phi_{\gamma} . The masked outputs are functions only of the inclusive state (Theorem  3.1 ), hence coincide with the serial outputs.
Backward for gradients.
Let ⊕ ∗ \oplus^{\ast} denote the vector-Jacobian adjoint of ⊕ \oplus evaluated at the forward states. A reverse (decayed) scan applying ⊕ γ ∗ \oplus_{\gamma}^{\ast} with checkpointing at tile boundaries yields gradients that match those of the serial recurrence, by Theorem  4.1 and the chain rule.
Remark 4.3 (Inclusive vs. exclusive scans) .
Given segments ( 𝒯 1 , … , 𝒯 w ) (\mathcal{T}_{1},\ldots,\mathcal{T}_{w}) and an associative operator ⊕ \oplus with identity ℰ \mathcal{E} , the exclusive scan returns prefixes
𝒫 t = ℰ ⊕ 𝒯 1 ⊕ ⋯ ⊕ 𝒯 t − 1 \mathcal{P}_{t}=\mathcal{E}\oplus\mathcal{T}_{1}\oplus\cdots\oplus\mathcal{T}_{t-1} ,
while the inclusive scan returns
ℐ t = 𝒫 t ⊕ 𝒯 t \mathcal{I}_{t}=\mathcal{P}_{t}\oplus\mathcal{T}_{t} .
Our forward algorithms compute 𝒫 t \mathcal{P}_{t} via an exclusive Blelloch scan and then form the inclusive state locally by combining 𝒫 t \mathcal{P}_{t} with the token’s deltas (and required cross-terms). This choice exposes maximal parallelism and ensures exact equality to the serial recurrence by Theorem  4.1 . With decay, the identity is the zero-length segment ( 𝟎 , … , 𝟎 , ρ = 1 ) (\mathbf{0},\ldots,\mathbf{0},\rho{=}1) ; the exclusive/inclusive distinction is unchanged.
Intra-chunk parallelism. Within a chunk of width w w , an exclusive Blelloch scan over { 𝒯 1 , … , 𝒯 w } \{\mathcal{T}_{1},\ldots,\mathcal{T}_{w}\} under ⊕ \oplus (or ⊕ γ \oplus_{\gamma} ) yields 𝒫 t \mathcal{P}_{t} for all t t in O ⁡ ( log ⁡ w ) O(\log w) span and O ⁡ ( 1 ) O(1) auxiliary memory per position. The per-token inclusive states are then computed independently as ℐ t = 𝒫 t ⊕ 𝒯 t \mathcal{I}_{t}=\mathcal{P}_{t}\oplus\mathcal{T}_{t} .
Inter-chunk parallelism. For B c B_{c} chunks, each chunk c c produces a single summary 𝒮 ( c ) = ⨁ t ∈ chunk  ​ c 𝒯 t \mathcal{S}^{(c)}=\bigoplus_{t\in\text{chunk }c}\mathcal{T}_{t} . An exclusive scan across the B c B_{c} summaries gives carry-in prefixes 𝒫 ^ ( c ) \widehat{\mathcal{P}}^{(c)} for every chunk. Each position t t in chunk c c then uses the merged prefix 𝒫 ^ ( c ) ⊕ 𝒫 t \widehat{\mathcal{P}}^{(c)}\oplus\mathcal{P}_{t} before adding its local 𝒯 t \mathcal{T}_{t} to obtain the inclusive state. This is the same parallel skeleton widely used in modern linear-attention and recurrent networks that maintain streaming sufficient statistics  ( Sun et al., 2023 ; Qin et al., 2023 ; Yang et al., 2023 ; Qin et al., 2024 ; Yang et al., 2024b ) .
Connection to linear attention. First-order linear attentions and related modern RNN kernels scan additive/decayed summaries (e.g., ∑ ϕ ⁡ ( 𝐤 ) ​ 𝐯 ⊤ \sum\phi(\mathbf{k})\mathbf{v}^{\top} and denominators) using exactly this intra-/inter-chunk pattern. HLA plugs into the same infrastructure: only the state tuple and cross-terms change (e.g., ( 𝐒 , 𝐂 , 𝐦 , 𝐆 , 𝐡 ) (\mathbf{S},\mathbf{C},\mathbf{m},\mathbf{G},\mathbf{h}) for second order), while the exclusive/inclusive logic and two-level scan strategy remain identical. Thus, HLA inherits the throughput characteristics of these systems with strictly higher expressivity.
4.3 Adding decay and regularization
Decayed states.
Introduce a time decay γ ∈ ( 0 , 1 ) \gamma\in(0,1) :
𝐒 t K = γ ​ 𝐒 t − 1 K + 𝐤 t ​ 𝐤 t ⊤ , 𝐂 t Q ​ V = γ ​ 𝐂 t − 1 Q ​ V + 𝐪 t ​ 𝐯 t ⊤ , 𝐦 t Q = γ ​ 𝐦 t − 1 Q + 𝐪 t , \mathbf{S}_{t}^{K}=\gamma\mathbf{S}_{t-1}^{K}+\mathbf{k}_{t}\mathbf{k}_{t}^{\top},\quad\mathbf{C}_{t}^{QV}=\gamma\mathbf{C}_{t-1}^{QV}+\mathbf{q}_{t}\mathbf{v}_{t}^{\top},\quad\mathbf{m}_{t}^{Q}=\gamma\mathbf{m}_{t-1}^{Q}+\mathbf{q}_{t},
and the cross-summaries obey
𝐆 t = γ ​ 𝐆 t − 1 + 𝐤 t ​ ( 𝐤 t ⊤ ​ 𝐂 t − 1 Q ​ V ) , 𝐡 t = γ ​ 𝐡 t − 1 + 𝐤 t ​ ( 𝐤 t ⊤ ​ 𝐦 t − 1 Q ) , \mathbf{G}_{t}=\gamma\mathbf{G}_{t-1}+\mathbf{k}_{t}\big(\mathbf{k}_{t}^{\top}\mathbf{C}_{t-1}^{QV}\big),\qquad\mathbf{h}_{t}=\gamma\mathbf{h}_{t-1}+\mathbf{k}_{t}\big(\mathbf{k}_{t}^{\top}\mathbf{m}_{t-1}^{Q}\big),
which are the decayed analogues of the online updates in Section  3.1 . Decay controls spectral growth and improves recency bias while maintaining associativity (with respect to segment-local normalization)  ( Peng et al., 2023 ; Sun et al., 2023 ; Qin et al., 2023 ; Yang et al., 2023 ; Yang et al., 2024a ; Peng et al., 2024 ; Behrouz et al., 2024 ; Peng et al., 2025 ; Behrouz et al., 2025a ; Behrouz et al., 2025b ) .
5 Implementation details and complexity
In this section, we discuss the implementation details and provide a complexity analysis.
Recall that for each token and each head (second order), we have
•
State: 𝐒 t K ∈ \RR d × d \mathbf{S}_{t}^{K}\in\RR^{d\times d} , 𝐂 t Q ​ V ∈ \RR d × d v \mathbf{C}_{t}^{QV}\in\RR^{d\times d_{v}} , 𝐦 t Q ∈ \RR d \mathbf{m}_{t}^{Q}\in\RR^{d} (and masked 𝐆 t ∈ \RR d × d v \mathbf{G}_{t}\in\RR^{d\times d_{v}} , 𝐡 t ∈ \RR d \mathbf{h}_{t}\in\RR^{d} ).
•
Compute: evaluate 𝐮 t = 𝐪 t ⊤ ​ 𝐒 t K \mathbf{u}_{t}=\mathbf{q}_{t}^{\top}\mathbf{S}_{t}^{K} (mat–vec) and then 𝐮 t ​ 𝐂 t Q ​ V \mathbf{u}_{t}\mathbf{C}_{t}^{QV} (row–matrix), with masked corrections − 𝐪 t ⊤ ​ 𝐆 t -\mathbf{q}_{t}^{\top}\mathbf{G}_{t} ; the denominator uses 𝐮 t ​ 𝐦 t Q − 𝐪 t ⊤ ​ 𝐡 t \mathbf{u}_{t}\mathbf{m}_{t}^{Q}-\mathbf{q}_{t}^{\top}\mathbf{h}_{t} . This avoids forming 𝐒 t K ​ 𝐂 t Q ​ V \mathbf{S}_{t}^{K}\mathbf{C}_{t}^{QV} explicitly; masked cross-terms still use 𝐤 t ⊤ ​ X \mathbf{k}_{t}^{\top}X to avoid cubic cost.
•
Parallelism: within-chunk Blelloch scans (span O ⁡ ( log ⁡ w ) O(\log w) ) and inter-chunk exclusive scans across B c B_{c} chunks, both using the same ⊕ \oplus .
Algorithm 1 Masked (Second Order) HLA with Within-Chunk Scan
1:
Chunk tokens ( 𝐪 [ 1 : w ] , 𝐤 [ 1 : w ] , 𝐯 [ 1 : w ] ) (\mathbf{q}[1{:}w],\mathbf{k}[1{:}w],\mathbf{v}[1{:}w]) , ε \varepsilon , optional ridge λ \lambda , optional decay γ \gamma , optional flag normalize
2:
Token segments: for t = 1 . . w t=1..w , set Δ ​ 𝐒 t ← 𝐤 t ​ 𝐤 t ⊤ \Delta\mathbf{S}_{t}\leftarrow\mathbf{k}_{t}\mathbf{k}_{t}^{\top} , Δ ​ 𝐂 t ← 𝐪 t ​ 𝐯 t ⊤ \Delta\mathbf{C}_{t}\leftarrow\mathbf{q}_{t}\mathbf{v}_{t}^{\top} , Δ ​ 𝐦 t ← 𝐪 t \Delta\mathbf{m}_{t}\leftarrow\mathbf{q}_{t} , and initialize 𝐆 t = 𝟎 \mathbf{G}_{t}{=}\mathbf{0} , 𝐡 t = 𝟎 \mathbf{h}_{t}{=}\mathbf{0} .
3:
Exclusive scan over { ( Δ ​ 𝐒 t , Δ ​ 𝐂 t , Δ ​ 𝐦 t , 𝟎 , 𝟎 ) } t = 1 w \{(\Delta\mathbf{S}_{t},\Delta\mathbf{C}_{t},\Delta\mathbf{m}_{t},\mathbf{0},\mathbf{0})\}_{t=1}^{w} using ⊕ \oplus in Eq. ( 6 ) (with decay if used) to obtain prefixes 𝒫 t = ( 𝐒 t − 1 , 𝐂 t − 1 , 𝐦 t − 1 , 𝐆 t − 1 , 𝐡 t − 1 ) \mathcal{P}_{t}=(\mathbf{S}_{t-1},\mathbf{C}_{t-1},\mathbf{m}_{t-1},\mathbf{G}_{t-1},\mathbf{h}_{t-1}) .
4:
for t = 1 t=1 to w w in parallel do
5:
Inclusive state:
6:
𝐒 t ← γ ​ 𝐒 t − 1 + Δ ​ 𝐒 t \mathbf{S}_{t}\leftarrow\gamma\mathbf{S}_{t-1}+\Delta\mathbf{S}_{t} ;  𝐂 t ← γ ​ 𝐂 t − 1 + Δ ​ 𝐂 t \mathbf{C}_{t}\leftarrow\gamma\mathbf{C}_{t-1}+\Delta\mathbf{C}_{t} ;  𝐦 t ← γ ​ 𝐦 t − 1 + Δ ​ 𝐦 t \mathbf{m}_{t}\leftarrow\gamma\mathbf{m}_{t-1}+\Delta\mathbf{m}_{t}
7:
𝐆 t ← γ ​ 𝐆 t − 1 + Δ ​ 𝐒 t ​ 𝐂 t − 1 \mathbf{G}_{t}\leftarrow\gamma\mathbf{G}_{t-1}+\Delta\mathbf{S}_{t}\,\mathbf{C}_{t-1} ;  𝐡 t ← γ ​ 𝐡 t − 1 + Δ ​ 𝐒 t ​ 𝐦 t − 1 \mathbf{h}_{t}\leftarrow\gamma\mathbf{h}_{t-1}+\Delta\mathbf{S}_{t}\,\mathbf{m}_{t-1}
8:
Effective 𝐒 \mathbf{S} : 𝐒 t eff ← 𝐒 t + λ ​ 𝐈 \mathbf{S}_{t}^{\mathrm{eff}}\leftarrow\mathbf{S}_{t}+\lambda\mathbf{I} ⊳ \triangleright optional ridge for stability
9:
Default masked unnormalized output:
10:
𝐮 ← 𝐪 t ⊤ ​ 𝐒 t eff \mathbf{u}\leftarrow\mathbf{q}_{t}^{\top}\mathbf{S}_{t}^{\mathrm{eff}} ⊳ \triangleright O ⁡ ( d 2 ) O(d^{2}) matvec
11:
num ← 𝐮 ​ 𝐂 t − 𝐪 t ⊤ ​ 𝐆 t \text{num}\leftarrow\mathbf{u}\,\mathbf{C}_{t}-\mathbf{q}_{t}^{\top}\mathbf{G}_{t} ⊳ \triangleright O ⁡ ( d ​ d v ) O(d\,d_{v})
12:
𝐨 t hla ← num \mathbf{o}_{t}^{\mathrm{hla}}\leftarrow\text{num}
13:
Optional normalization:
14:
if normalize then
15:
den ← 𝐮 ​ 𝐦 t − 𝐪 t ⊤ ​ 𝐡 t + ε \text{den}\leftarrow\mathbf{u}\,\mathbf{m}_{t}-\mathbf{q}_{t}^{\top}\mathbf{h}_{t}+\varepsilon
16:
𝐨 t hla ← 𝐨 t hla / den \mathbf{o}_{t}^{\mathrm{hla}}\leftarrow\mathbf{o}_{t}^{\mathrm{hla}}/\text{den}
17:
end if
18:
end for
19:
return { 𝐨 t hla } t = 1 w \{\mathbf{o}_{t}^{\mathrm{hla}}\}_{t=1}^{w}
5.1 Pseudocode
We present a PyTorch-like reference for masked second-order HLA with a within-chunk exclusive scan. Unmasked and/or diagonal-regularized variants follow by removing ( 𝐆 , 𝐡 ) (\mathbf{G},\mathbf{h}) . Normalization is optional; by default, the implementation returns the unnormalized output and may divide by the masked denominator if requested.
Remark. Adding λ ​ 𝐈 \lambda\mathbf{I} yields a stabilized causal variant of the masked operator; it does not correspond to the exact masked bilinear form of ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) (\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\top}) .
5.2 Implementation considerations
HLA only replaces the standard attention sublayer in the transformer block, while the feed-forward sublayer and normalization sublayers remain unchanged. Drop-in replacement requires only swapping the kernel while keeping positional encodings and masking identical to the baseline. Multi-query keys/values (sharing 𝐊 , 𝐕 \mathbf{K},\mathbf{V} across heads) reduce state from O ⁡ ( h ​ d 2 ) O(h\,d^{2}) to O ⁡ ( d 2 + h ​ d ​ d v ) O(d^{2}{+}h\,d\,d_{v}) while preserving the algebra.
The summaries ( 𝐒 , 𝐂 , 𝐦 , 𝐆 , 𝐡 ) (\mathbf{S},\mathbf{C},\mathbf{m},\mathbf{G},\mathbf{h}) are per head. With multi-query ( 𝐊 , 𝐕 \mathbf{K},\mathbf{V} shared across heads), the key moment 𝐒 t K \mathbf{S}_{t}^{K} is shared and stored once per layer ( O ⁡ ( d 2 ) O(d^{2}) ), while ( 𝐂 t Q ​ V , 𝐦 t Q , 𝐆 t , 𝐡 t ) (\mathbf{C}_{t}^{QV},\mathbf{m}_{t}^{Q},\mathbf{G}_{t},\mathbf{h}_{t}) remain per-head ( O ⁡ ( h ​ d ​ d v + h ​ d ) O(h\,d\,d_{v}{+}h\,d) ). This yields a total memory of O ⁡ ( d 2 + h ​ d ​ d v ) O(d^{2}{+}h\,d\,d_{v}) instead of O ⁡ ( h ​ d 2 + h ​ d ​ d v ) O(h\,d^{2}{+}h\,d\,d_{v}) when each head maintains its own 𝐒 t K \mathbf{S}_{t}^{K} .
For throughput, maintain 𝐒 t K \mathbf{S}_{t}^{K} in a packed symmetric layout (store only the upper triangle, 1 2 ​ d ​ ( d + 1 ) \tfrac{1}{2}d(d{+}1) entries) to reduce bandwidth without changing the algebra. Within a chunk of width w w , use an exclusive Blelloch scan to obtain prefixes in O ⁡ ( log ⁡ w ) O(\log w) span and constant extra memory per position; inter-chunk scans use the same operator across B c B_{c} chunks.
6 Asymmetric Higher-order Linear Attention
time → \rightarrow ( 𝐏 0 K ​ V , 𝐦 0 K CLOSE , \bigl(\mathbf{P}^{KV}_{0},\mathbf{m}^{K}_{0}, OPEN 𝐄 0 , 𝐧 0 ) \mathbf{E}_{0},\mathbf{n}_{0}\bigr) ( 𝐏 1 K ​ V , 𝐦 1 K CLOSE , \bigl(\mathbf{P}^{KV}_{1},\mathbf{m}^{K}_{1}, OPEN 𝐄 1 , 𝐧 1 ) \mathbf{E}_{1},\mathbf{n}_{1}\bigr) ( 𝐏 2 K ​ V , 𝐦 2 K CLOSE , \bigl(\mathbf{P}^{KV}_{2},\mathbf{m}^{K}_{2}, OPEN 𝐄 2 , 𝐧 2 ) \mathbf{E}_{2},\mathbf{n}_{2}\bigr) ⋯ \cdots ( 𝐏 t K ​ V , 𝐦 t K CLOSE , \bigl(\mathbf{P}^{KV}_{t},\mathbf{m}^{K}_{t}, OPEN 𝐄 t , 𝐧 t ) \mathbf{E}_{t},\mathbf{n}_{t}\bigr) 𝐪 1 \mathbf{q}_{1} 𝐤 1 \mathbf{k}_{1} 𝐯 1 \mathbf{v}_{1} 𝐪 2 \mathbf{q}_{2} 𝐤 2 \mathbf{k}_{2} 𝐯 2 \mathbf{v}_{2} 𝐪 t \mathbf{q}_{t} 𝐤 t \mathbf{k}_{t} 𝐯 t \mathbf{v}_{t} write outer products + + routed term 𝐤 t ​ ( 𝐪 t ⊤ ​ 𝐏 t K ​ V ) \mathbf{k}_{t}(\mathbf{q}_{t}^{\!\top}\mathbf{P}^{KV}_{t}) 𝐪 t \mathbf{q}_{t} 𝐨 t \mathbf{o}_{t} read q t ⊤ ​ E t \mathbf{q}_{t}^{\!\top}\mathbf{E}_{t} 𝐏 t K ​ V = 𝐏 t − 1 K ​ V + 𝐤 t ​ 𝐯 t ⊤ , 𝐦 t K = 𝐦 t − 1 K + 𝐤 t 𝐄 t = 𝐄 t − 1 + 𝐤 t ​ ( 𝐪 t ⊤ ​ 𝐏 t K ​ V ) , 𝐧 t = 𝐧 t − 1 + 𝐤 t ​ ( 𝐪 t ⊤ ​ 𝐦 t K ) 𝐨 t = 𝐪 t ⊤ 𝐄 t (optional norm: divide by  𝐪 t ⊤ 𝐧 t + ε ) \displaystyle\begin{aligned} \mathbf{P}^{KV}_{t}&=\mathbf{P}^{KV}_{t-1}+\mathbf{k}_{t}\mathbf{v}_{t}^{\!\top},\qquad\mathbf{m}^{K}_{t}=\mathbf{m}^{K}_{t-1}+\mathbf{k}_{t}\\[2.0pt]
\mathbf{E}_{t}&=\mathbf{E}_{t-1}+\mathbf{k}_{t}\bigl(\mathbf{q}_{t}^{\!\top}\mathbf{P}^{KV}_{t}\bigr),\quad\mathbf{n}_{t}=\mathbf{n}_{t-1}+\mathbf{k}_{t}\bigl(\mathbf{q}_{t}^{\!\top}\mathbf{m}^{K}_{t}\bigr)\\[2.0pt]
\mathbf{o}_{t}&=\mathbf{q}_{t}^{\!\top}\,\mathbf{E}_{t}\qquad\text{(optional norm: divide by }\mathbf{q}_{t}^{\!\top}\mathbf{n}_{t}+\varepsilon\text{)}\end{aligned} 𝒪 ⁡ ( N ​ d ​ d v ) \mathcal{O}(N\,d\,d_{v}) time 𝒪 ⁡ ( d ​ d v ) \mathcal{O}(d\,d_{v}) state at inference ≡ \equiv exact equality for zero-initialised state :
𝐏 t K ​ V = ∑ j ≤ t 𝐤 j ​ 𝐯 j ⊤ , 𝐄 t = ∑ i ≤ t 𝐤 i ​ ( 𝐪 i ⊤ ​ 𝐏 i K ​ V ) \displaystyle\mathbf{P}^{KV}_{t}=\!\!\sum_{j\leq t}\!\mathbf{k}_{j}\mathbf{v}_{j}^{\!\top},\;\;\mathbf{E}_{t}=\!\!\sum_{i\leq t}\!\mathbf{k}_{i}\bigl(\mathbf{q}_{i}^{\!\top}\mathbf{P}^{KV}_{i}\bigr) ⟹ 𝐨 t = 𝐪 t ⊤ 𝐄 t = ∑ j ≤ t ∑ i = j t ( 𝐪 t ⊤ 𝐤 i ) ( 𝐪 i ⊤ 𝐤 j ) 𝐯 j ⊤ = [ ( 𝐀𝐀 ) ⊙ 𝐋 ] t , : 𝐕 \displaystyle\Longrightarrow\;\mathbf{o}_{t}\,=\,\mathbf{q}_{t}^{\!\top}\mathbf{E}_{t}\,=\,\sum_{j\leq t}\sum_{i=j}^{t}(\mathbf{q}_{t}^{\!\top}\mathbf{k}_{i})(\mathbf{q}_{i}^{\!\top}\mathbf{k}_{j})\,\mathbf{v}_{j}^{\!\top}\,=\,\bigl[(\mathbf{A}\mathbf{A})\odot\mathbf{L}\bigr]_{t,:}\mathbf{V} 𝐐 \mathbf{Q} N × d N\!\times\!d × \times 𝐊 ⊤ \mathbf{K}^{\!\top} d × N d\!\times\!N = = 𝐋 ⊙ 𝐐𝐊 ⊤ \mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\!\top} ≕ 𝐀 \eqqcolon\mathbf{A} N × N N\!\times\!N × \times 𝐀 \mathbf{A} N × N N\!\times\!N = = 𝐀𝐀 \mathbf{A}\mathbf{A} ⊙ 𝐋 \odot\,\mathbf{L} N × N N\!\times\!N (causal) × \times 𝐕 \mathbf{V} N × d v N\!\times\!d_{v} = = 𝐎 \mathbf{O} N × d v N\!\times\!d_{v} 𝐎 = [ ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) ​ ( 𝐋 ⊙ 𝐐𝐊 ⊤ ) ⊙ 𝐋 ] ​ 𝐕 ≡ 𝐨 t = ∑ j ≤ t ∑ i = j t ( 𝐪 t ⊤ ​ 𝐤 i ) ​ ( 𝐪 i ⊤ ​ 𝐤 j ) ​ 𝐯 j ⊤ \displaystyle\mathbf{O}\;=\;\bigl[\bigl(\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\!\top}\bigr)\bigl(\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\!\top}\bigr)\odot\,\mathbf{L}\bigr]\,\mathbf{V}\;\;\equiv\;\;\mathbf{o}_{t}=\sum_{j\leq t}\sum_{i=j}^{t}(\mathbf{q}_{t}^{\!\top}\mathbf{k}_{i})(\mathbf{q}_{i}^{\!\top}\mathbf{k}_{j})\,\mathbf{v}_{j}^{\!\top} 𝒪 ⁡ ( N 2 ​ ( d + d v ) ) \mathcal{O}(N^{2}(d{+}d_{v})) time fully parallel over t t ≡ \equiv regroup tokens into M M chunks of size C C ,  N = M ​ C N=MC , associative scan with semidirect product over chunks (adds segment-level key–query moment R K ​ Q = ∑ i k i ​ q i ⊤ \mathbf{R}^{KQ}=\sum_{i}\mathbf{k}_{i}\mathbf{q}_{i}^{\!\top} ) : ( ⋅ ) A ⊕ AHLA ( ⋅ ) B = ( 𝐑 A K ​ Q + 𝐑 B K ​ Q , 𝐏 A K ​ V + 𝐏 B K ​ V , 𝐦 A K + 𝐦 B K , OPEN 𝐄 A + 𝐄 B + 𝐑 B K ​ Q ​ 𝐏 A K ​ V , 𝐧 A + 𝐧 B + 𝐑 B K ​ Q ​ 𝐦 A K ) \displaystyle\begin{aligned} (\cdot)_{A}\,\oplus_{\textsc{AHLA}}\,(\cdot)_{B}\;=\;\Bigl(&\mathbf{R}^{KQ}_{A}{+}\mathbf{R}^{KQ}_{B},\;\;\mathbf{P}^{KV}_{A}{+}\mathbf{P}^{KV}_{B},\;\;\mathbf{m}^{K}_{A}{+}\mathbf{m}^{K}_{B},\\
&\mathbf{E}_{A}{+}\mathbf{E}_{B}+\,\boxed{\mathbf{R}^{KQ}_{B}\,\mathbf{P}^{KV}_{A}}\,,\;\;\mathbf{n}_{A}{+}\mathbf{n}_{B}+\,\boxed{\mathbf{R}^{KQ}_{B}\,\mathbf{m}^{K}_{A}}\Bigr)\end{aligned} 𝒮 ( 0 ) \mathcal{S}^{(0)} Chunk 1 𝐐 ( 1 ) \mathbf{Q}^{(1)} 𝐊 ( 1 ) ⊤ \mathbf{K}^{(1)\!\top} 𝐕 ( 1 ) \mathbf{V}^{(1)} 𝒮 ( 1 ) \mathcal{S}^{(1)} Chunk 2 𝐐 ( 2 ) \mathbf{Q}^{(2)} 𝐊 ( 2 ) ⊤ \mathbf{K}^{(2)\!\top} 𝐕 ( 2 ) \mathbf{V}^{(2)} 𝒮 ( 2 ) \mathcal{S}^{(2)} ⋯ \cdots Chunk M M 𝐐 ( M ) \mathbf{Q}^{(M)} 𝐊 ( M ) ⊤ \mathbf{K}^{(M)\!\top} 𝐕 ( M ) \mathbf{V}^{(M)} 𝒮 ( M ) \mathcal{S}^{(M)} cross-term 𝐑 B K ​ Q ​ 𝐏 A K ​ V \mathbf{R}^{KQ}_{B}\,\mathbf{P}^{KV}_{A} (and 𝐑 B K ​ Q ​ 𝐦 A K \mathbf{R}^{KQ}_{B}\,\mathbf{m}^{K}_{A} ) 𝐎 ( 1 ) \mathbf{O}^{(1)} 𝐎 ( 2 ) \mathbf{O}^{(2)} 𝐎 ( M ) \mathbf{O}^{(M)} 𝒮 ( k ) = 𝒮 ( k − 1 ) ⊕ AHLA 𝒯 ( k ) state tuple  𝒮 = ( 𝐑 K ​ Q , 𝐏 K ​ V , 𝐦 K , 𝐄 , 𝐧 ) 𝐎 t ( k ) = 𝐪 t ⊤ ​ ( 𝐄 ( k − 1 ) + 𝐑 < t K ​ Q , ( k ) ​ 𝐏 K ​ V , ( k − 1 ) ) ⏟ cross-chunk (carry from  ​ 𝒮 ( k − 1 ) ​ ) + [ ( 𝐀 ( k ) 𝐀 ( k ) ) ⊙ 𝐋 ] t , : 𝐕 ( k ) ⏟ intra-chunk (parallel masked AAV) \displaystyle\begin{aligned} \mathcal{S}^{(k)}&=\mathcal{S}^{(k-1)}\,\oplus_{\textsc{AHLA}}\,\mathcal{T}^{(k)}\qquad\text{state tuple }\mathcal{S}=(\mathbf{R}^{KQ},\mathbf{P}^{KV},\mathbf{m}^{K},\mathbf{E},\mathbf{n})\\[2.0pt]
\mathbf{O}^{(k)}_{t}&=\underbrace{\mathbf{q}_{t}^{\!\top}\!\bigl(\mathbf{E}^{(k-1)}+\mathbf{R}^{KQ,(k)}_{<t}\,\mathbf{P}^{KV,(k-1)}\bigr)}_{\text{cross-chunk (carry from }\mathcal{S}^{(k-1)}\text{)}}\;+\;\underbrace{\bigl[(\mathbf{A}^{(k)}\mathbf{A}^{(k)})\odot\mathbf{L}\bigr]_{t,:}\mathbf{V}^{(k)}}_{\text{intra-chunk (parallel masked AAV)}}\end{aligned} 𝒪 ⁡ ( N ​ C ​ ( d + d v ) + M ⁡ ( d 2 + d ​ d v ) ) \mathcal{O}\!\bigl(NC(d{+}d_{v}){+}M(d^{2}{+}d\,d_{v})\bigr) time M = N / C M=N/C sequential chunk steps A. Recurrent Form (causal AHLA streaming) B. Parallel Form (masked asymmetric AAV \mathbf{A}\mathbf{A}\mathbf{V} ) C. Chunk-wise Parallel Form (associative scan w/ semidirect product)
Figure 2: Three equivalent views of Asymmetric Higher-order Linear Attention ( AHLA ).
(A) The recurrent form maintains a constant-size state tuple
𝒮 t = ( 𝐏 t K ​ V , 𝐦 t K , 𝐄 t , 𝐧 t ) \mathcal{S}_{t}=(\mathbf{P}^{KV}_{t},\mathbf{m}^{K}_{t},\mathbf{E}_{t},\mathbf{n}_{t}) .
(B) The parallel form materializes the asymmetric causal weight ( 𝐀𝐀 ) ⊙ 𝐋 (\mathbf{A}\mathbf{A})\odot\mathbf{L} with 𝐀 = 𝐋 ⊙ 𝐐𝐊 ⊤ \mathbf{A}=\mathbf{L}\odot\mathbf{Q}\mathbf{K}^{\!\top} and applies it to 𝐕 \mathbf{V} .
(C) The chunk-wise parallel form interpolates between (A) and (B) via an associative scan over the augmented tuple 𝒮 = ( 𝐑 K ​ Q , 𝐏 K ​ V , 𝐦 K , 𝐄 , 𝐧 ) \mathcal{S}=(\mathbf{R}^{KQ},\mathbf{P}^{KV},\mathbf{m}^{K},\mathbf{E},\mathbf{n}) .
Motivation. The second-order HLA in Section  3 realizes the symmetric triple product 𝐀𝐀 ⊤ ​ 𝐕 \mathbf{AA}^{\!\top}\!\mathbf{V} with 𝐀 = 𝐐𝐊 ⊤ \mathbf{A}=\mathbf{Q}\mathbf{K}^{\top} (masked later). We introduce a complementary asymmetric variant that uses the left-cascaded product
AHLA ⁡ ( \Qb , \Kb , \Vb ) := 𝐀𝐀𝐕 = 𝐐 ⁡ ( 𝐊 ⊤ ​ 𝐐 ) ​ ( 𝐊 ⊤ ​ 𝐕 ) , \mathrm{AHLA}(\Qb,\Kb,\Vb):=\mathbf{A}\mathbf{A}\mathbf{V}\;=\;\mathbf{Q}\,(\mathbf{K}^{\top}\mathbf{Q})\,(\mathbf{K}^{\top}\mathbf{V}),
and show it admits strictly causal streaming with O ⁡ ( d 2 + d ​ d v ) O(d^{2}{+}d\,d_{v}) per-token cost. We call this operator AHLA ( Asymmetric Higher-order Linear Attention ).
6.1 Definition and masked streaming identity
Let 𝐀 = 𝐋 ⊙ ( 𝐐𝐊 ⊤ ) \mathbf{A}=\mathbf{L}\odot(\mathbf{Q}\mathbf{K}^{\top}) be the causally masked affinity, where 𝐋 \mathbf{L} is the binary lower-triangular mask (including the diagonal). The AAV weights are
( 𝐀𝐀 ) t , j = ∑ i = j t ( 𝐪 t ⊤ ​ 𝐤 i ) ​ ( 𝐪 i ⊤ ​ 𝐤 j ) , j ≤ t . (\mathbf{A}\mathbf{A})_{t,j}=\sum_{i=j}^{t}(\mathbf{q}_{t}^{\top}\mathbf{k}_{i})\,(\mathbf{q}_{i}^{\top}\mathbf{k}_{j}),\qquad j\leq t.
To obtain strictly causal outputs when applying to values, interpret the final multiplication as
( ( 𝐀𝐀 ) ⊙ 𝐋 ) ​ 𝐕 \big((\mathbf{A}\mathbf{A})\odot\mathbf{L}\big)\mathbf{V} ; the streaming identity in Theorem  6.1 implements exactly this row-wise masking.
Consequently, the (unnormalized) output is
𝐨 t AHLA = ∑ j ≤ t ∑ i = j t ( 𝐪 t ⊤ ​ 𝐤 i ) ​ ( 𝐪 i ⊤ ​ 𝐤 j ) ​ 𝐯 j ⊤ . \mathbf{o}_{t}^{\textsc{AHLA}}=\sum_{j\leq t}\sum_{i=j}^{t}(\mathbf{q}_{t}^{\top}\mathbf{k}_{i})(\mathbf{q}_{i}^{\top}\mathbf{k}_{j})\,\mathbf{v}_{j}^{\top}.
(7)
Introduce the streaming prefix summaries
𝐏 t K ​ V \displaystyle\mathbf{P}_{t}^{KV}
≔ ∑ j ≤ t 𝐤 j ​ 𝐯 j ⊤ ∈ \RR d × d v , \displaystyle\coloneqq\sum_{j\leq t}\mathbf{k}_{j}\mathbf{v}_{j}^{\top}\in\RR^{d\times d_{v}},
𝐦 t K \displaystyle\mathbf{m}_{t}^{K}
≔ ∑ j ≤ t 𝐤 j ∈ \RR d , \displaystyle\coloneqq\sum_{j\leq t}\mathbf{k}_{j}\in\RR^{d},
𝐄 t \displaystyle\mathbf{E}_{t}
≔ ∑ i ≤ t 𝐤 i ​ ( 𝐪 i ⊤ ​ 𝐏 i K ​ V ) ∈ \RR d × d v , \displaystyle\coloneqq\sum_{i\leq t}\mathbf{k}_{i}\big(\mathbf{q}_{i}^{\top}\mathbf{P}_{i}^{KV}\big)\in\RR^{d\times d_{v}},
𝐧 t \displaystyle\mathbf{n}_{t}
≔ ∑ i ≤ t 𝐤 i ​ ( 𝐪 i ⊤ ​ 𝐦 i K ) ∈ \RR d . \displaystyle\coloneqq\sum_{i\leq t}\mathbf{k}_{i}\big(\mathbf{q}_{i}^{\top}\mathbf{m}_{i}^{K}\big)\in\RR^{d}.
Note. For chunk-parallel scans used in training, we additionally introduce a segment-level cross moment 𝐑 K ​ Q \mathbf{R}^{KQ} ; see Section  6.2 for its definition and role in the concatenation operator.
Theorem 6.1 (Masked streaming identity for AHLA ) .
With the above definitions,
𝐨 t AHLA = 𝐪 t ⊤ ​ 𝐄 t and 𝐨 ^ t AHLA = 𝐪 t ⊤ ​ 𝐄 t 𝐪 t ⊤ ​ 𝐧 t + ε , \mathbf{o}_{t}^{\textsc{AHLA}}\;=\;\mathbf{q}_{t}^{\top}\mathbf{E}_{t}\qquad\text{and}\qquad\widehat{\mathbf{o}}_{t}^{\textsc{AHLA}}\;=\;\frac{\mathbf{q}_{t}^{\top}\mathbf{E}_{t}}{\mathbf{q}_{t}^{\top}\mathbf{n}_{t}+\varepsilon},
where the second expression is an optional linear normalization using the masked denominator. The online (strictly causal) updates are
𝐏 t K ​ V \displaystyle\mathbf{P}_{t}^{KV}
= 𝐏 t − 1 K ​ V + 𝐤 t ​ 𝐯 t ⊤ , \displaystyle=\mathbf{P}_{t-1}^{KV}+\mathbf{k}_{t}\mathbf{v}_{t}^{\top},
𝐦 t K \displaystyle\mathbf{m}_{t}^{K}
= 𝐦 t − 1 K + 𝐤 t , \displaystyle=\mathbf{m}_{t-1}^{K}+\mathbf{k}_{t},
𝐄 t \displaystyle\mathbf{E}_{t}
= 𝐄 t − 1 + 𝐤 t ​ ( 𝐪 t ⊤ ​ 𝐏 t K ​ V ) , \displaystyle=\mathbf{E}_{t-1}+\mathbf{k}_{t}\big(\mathbf{q}_{t}^{\top}\mathbf{P}_{t}^{KV}\big),
𝐧 t \displaystyle\mathbf{n}_{t}
= 𝐧 t − 1 + 𝐤 t ​ ( 𝐪 t ⊤ ​ 𝐦 t K ) . \displaystyle=\mathbf{n}_{t-1}+\mathbf{k}_{t}\big(\mathbf{q}_{t}^{\top}\mathbf{m}_{t}^{K}\big).
Proof 6.2 .
From Eq. ( 7 ), fix i i and sum over j ≤ i j\leq i :
∑ j ≤ i ( 𝐪 i ⊤ ​ 𝐤 j ) ​ 𝐯 j ⊤ = 𝐪 i ⊤ ​ 𝐏 i K ​ V \sum_{j\leq i}(\mathbf{q}_{i}^{\top}\mathbf{k}_{j})\,\mathbf{v}_{j}^{\top}=\mathbf{q}_{i}^{\top}\mathbf{P}_{i}^{KV} .
Then 𝐨 t AHLA = ∑ i ≤ t ( 𝐪 t ⊤ ​ 𝐤 i ) ​ ( 𝐪 i ⊤ ​ 𝐏 i K ​ V ) = 𝐪 t ⊤ ​ ( ∑ i ≤ t 𝐤 i ​ ( 𝐪 i ⊤ ​ 𝐏 i K ​ V ) ) = 𝐪 t ⊤ ​ 𝐄 t \mathbf{o}_{t}^{\textsc{AHLA}}=\sum_{i\leq t}(\mathbf{q}_{t}^{\top}\mathbf{k}_{i})\big(\mathbf{q}_{i}^{\top}\mathbf{P}_{i}^{KV}\big)=\mathbf{q}_{t}^{\top}\!\left(\sum_{i\leq t}\mathbf{k}_{i}(\mathbf{q}_{i}^{\top}\mathbf{P}_{i}^{KV})\right)=\mathbf{q}_{t}^{\top}\mathbf{E}_{t} . Replacing 𝐯 j \mathbf{v}_{j} by 1 1 gives the denominator with 𝐦 i K \mathbf{m}_{i}^{K} , hence 𝐧 t \mathbf{n}_{t} . The stated updates follow by isolating index i = t i{=}t and using that 𝐏 t K ​ V = 𝐏 t − 1 K ​ V + 𝐤 t ​ 𝐯 t ⊤ \mathbf{P}_{t}^{KV}=\mathbf{P}_{t-1}^{KV}+\mathbf{k}_{t}\mathbf{v}_{t}^{\top} and 𝐦 t K = 𝐦 t − 1 K + 𝐤 t \mathbf{m}_{t}^{K}=\mathbf{m}_{t-1}^{K}+\mathbf{k}_{t} .
Cost. For streaming/serial inference, the dominant work is forming 𝐪 t ⊤ ​ 𝐏 t K ​ V ∈ \RR 1 × d v \mathbf{q}_{t}^{\top}\mathbf{P}_{t}^{KV}\in\RR^{1\times d_{v}} and the outer product 𝐤 t ​ ( ⋅ ) \mathbf{k}_{t}(\cdot) ; the total is O ⁡ ( d ​ d v ) O(d\,d_{v}) time and O ⁡ ( d ​ d v + d ) O(d\,d_{v}{+}d) state per head (for 𝐏 , 𝐄 , 𝐦 , 𝐧 \mathbf{P},\mathbf{E},\mathbf{m},\mathbf{n} ). For chunk-parallel scans used in training, an additional block statistic 𝐑 K ​ Q \mathbf{R}^{KQ} appears only inside the concatenation operator (Section  6.2 ), contributing O ⁡ ( d 2 ) O(d^{2}) memory per chunk summary but not to the streaming path.
Decay mechanism. With exponential decay γ ∈ ( 0 , 1 ) \gamma\in(0,1) ,
𝐏 t K ​ V \displaystyle\mathbf{P}_{t}^{KV}
= γ ​ 𝐏 t − 1 K ​ V + 𝐤 t ​ 𝐯 t ⊤ , \displaystyle=\gamma\mathbf{P}_{t-1}^{KV}+\mathbf{k}_{t}\mathbf{v}_{t}^{\top},
𝐦 t K \displaystyle\mathbf{m}_{t}^{K}
= γ ​ 𝐦 t − 1 K + 𝐤 t , \displaystyle=\gamma\mathbf{m}_{t-1}^{K}+\mathbf{k}_{t},
𝐄 t \displaystyle\mathbf{E}_{t}
= γ ​ 𝐄 t − 1 + 𝐤 t ​ ( 𝐪 t ⊤ ​ 𝐏 t K ​ V ) , \displaystyle=\gamma\mathbf{E}_{t-1}+\mathbf{k}_{t}\big(\mathbf{q}_{t}^{\top}\mathbf{P}_{t}^{KV}\big),
𝐧 t \displaystyle\mathbf{n}_{t}
= γ ​ 𝐧 t − 1 + 𝐤 t ​ ( 𝐪 t ⊤ ​ 𝐦 t K ) , \displaystyle=\gamma\mathbf{n}_{t-1}+\mathbf{k}_{t}\big(\mathbf{q}_{t}^{\top}\mathbf{m}_{t}^{K}\big),
which preserves associativity of the scan operator below.
6.2 Chunk-parallel scans for AHLA
Unmasked/masked concatenation. For segment A A followed by B B , consider the augmented state
𝒮 = ( 𝐑 K ​ Q , 𝐏 K ​ V , 𝐦 K , 𝐄 , 𝐧 ) . \mathcal{S}=(\mathbf{R}^{KQ},\mathbf{P}^{KV},\mathbf{m}^{K},\mathbf{E},\mathbf{n}).
Here 𝐑 K ​ Q \mathbf{R}^{KQ} is the segment-level key–query cross moment, defined by
𝐑 K ​ Q ≔ ∑ i ∈ segment 𝐤 i ​ 𝐪 i ⊤ ∈ \RR d × d . \mathbf{R}^{KQ}\;\coloneqq\;\sum_{i\in\text{segment}}\mathbf{k}_{i}\mathbf{q}_{i}^{\top}\;\in\;\RR^{d\times d}.
It is used only during chunk concatenation to form the cross terms
𝐑 B ​ 𝐏 A \mathbf{R}_{B}\mathbf{P}_{A} and 𝐑 B ​ 𝐦 A \mathbf{R}_{B}\mathbf{m}_{A} in Eq. ( 8 );
It is not required by the serial/streaming forward path in Algorithm  2 . With exponential decay, the segment’s 𝐑 K ​ Q \mathbf{R}^{KQ} attenuates as ρ B ​ 𝐑 A + 𝐑 B \rho_{B}\mathbf{R}_{A}{+}\mathbf{R}_{B} in the decayed concatenation.
The undecayed associative concatenation is
( 𝐑 A , 𝐏 A , 𝐦 A , 𝐄 A , 𝐧 A ) ⊕ AHLA ( 𝐑 B , 𝐏 B , 𝐦 B , 𝐄 B , 𝐧 B ) = \displaystyle(\mathbf{R}_{A},\mathbf{P}_{A},\mathbf{m}_{A},\mathbf{E}_{A},\mathbf{n}_{A})\oplus_{\textsc{AHLA}}(\mathbf{R}_{B},\mathbf{P}_{B},\mathbf{m}_{B},\mathbf{E}_{B},\mathbf{n}_{B})=
( 𝐑 A + 𝐑 B , 𝐏 A + 𝐏 B , 𝐦 A + 𝐦 B , 𝐄 A + 𝐄 B + 𝐑 B ​ 𝐏 A , 𝐧 A + 𝐧 B + 𝐑 B ​ 𝐦 A ) , \displaystyle\Big(\mathbf{R}_{A}{+}\mathbf{R}_{B},\;\mathbf{P}_{A}{+}\mathbf{P}_{B},\;\mathbf{m}_{A}{+}\mathbf{m}_{B},\;\mathbf{E}_{A}{+}\mathbf{E}_{B}{+}\mathbf{R}_{B}\mathbf{P}_{A},\;\mathbf{n}_{A}{+}\mathbf{n}_{B}{+}\mathbf{R}_{B}\mathbf{m}_{A}\Big),
(8)
which is associative by direct expansion of ∑ i ∈ A ∪ B 𝐤 i ​ ( 𝐪 i ⊤ ​ 𝐏 ≤ i ) \sum_{i\in A\cup B}\mathbf{k}_{i}(\mathbf{q}_{i}^{\top}\mathbf{P}_{\leq i}) and the observation that for i ∈ B i\in B the missing cross-prefix equals 𝐑 B ​ 𝐏 A \mathbf{R}_{B}\mathbf{P}_{A} (and analogously for 𝐧 \mathbf{n} ).
Decay-aware concatenation. Let each segment carry its attenuation ρ ⁡ ( ⋅ ) = γ ℓ ⁡ ( ⋅ ) \rho(\cdot)=\gamma^{\ell(\cdot)} . Then
( 𝐑 , 𝐏 , 𝐦 , 𝐄 , 𝐧 , ρ ) \displaystyle(\mathbf{R},\mathbf{P},\mathbf{m},\mathbf{E},\mathbf{n},\rho)
= ( ρ B 𝐑 A + 𝐑 B , ρ B 𝐏 A + 𝐏 B , ρ B 𝐦 A + 𝐦 B , \displaystyle=(\rho_{B}\mathbf{R}_{A}{+}\mathbf{R}_{B},\;\rho_{B}\mathbf{P}_{A}{+}\mathbf{P}_{B},\;\rho_{B}\mathbf{m}_{A}{+}\mathbf{m}_{B},
OPEN ρ B ​ 𝐄 A + 𝐄 B + 𝐑 B ​ ( ρ B ​ 𝐏 A ) , ρ B ​ 𝐧 A + 𝐧 B + 𝐑 B ​ ( ρ B ​ 𝐦 A ) , ρ A ​ ρ B ) , \displaystyle\rho_{B}\mathbf{E}_{A}{+}\mathbf{E}_{B}{+}\mathbf{R}_{B}(\rho_{B}\mathbf{P}_{A}),\;\rho_{B}\mathbf{n}_{A}{+}\mathbf{n}_{B}{+}\mathbf{R}_{B}(\rho_{B}\mathbf{m}_{A}),\;\rho_{A}\rho_{B}),
which is associative by bilinearity and multiplicativity of ρ \rho .
Scan equivalence. An exclusive Blelloch scan under ⊕ AHLA \oplus_{\textsc{AHLA}} (or its decayed form) followed by local inclusion reproduces exactly the activations of the serial recurrence given above.
6.3 Pseudocode
Algorithm 2 AHLA (Second-order) streaming with causal mask and optional decay
1:
{ 𝐪 t , 𝐤 t , 𝐯 t } t = 1 n \{\mathbf{q}_{t},\mathbf{k}_{t},\mathbf{v}_{t}\}_{t=1}^{n} , decay γ ∈ ( 0 , 1 ] \gamma\in(0,1] , stability ε > 0 \varepsilon>0 , flag normalize
2:
Init: 𝐏 = 𝟎 d × d v \mathbf{P}\!=\!\mathbf{0}_{d\times d_{v}} , 𝐦 = 𝟎 d \mathbf{m}\!=\!\mathbf{0}_{d} , 𝐄 = 𝟎 d × d v \mathbf{E}\!=\!\mathbf{0}_{d\times d_{v}} , 𝐧 = 𝟎 d \mathbf{n}\!=\!\mathbf{0}_{d}
3:
for t = 1 t=1 to n n do
4:
𝐏 ← γ ​ 𝐏 + 𝐤 t ​ 𝐯 t ⊤ \mathbf{P}\leftarrow\gamma\mathbf{P}+\mathbf{k}_{t}\mathbf{v}_{t}^{\top} ;  𝐦 ← γ ​ 𝐦 + 𝐤 t \mathbf{m}\leftarrow\gamma\mathbf{m}+\mathbf{k}_{t}
5:
r ← 𝐪 t ⊤ ​ 𝐏 r\leftarrow\mathbf{q}_{t}^{\top}\mathbf{P} ⊳ \triangleright 1 × d v 1{\times}d_{v}
6:
s ← 𝐪 t ⊤ ​ 𝐦 s\leftarrow\mathbf{q}_{t}^{\top}\mathbf{m} ⊳ \triangleright scalar
7:
𝐄 ← γ ​ 𝐄 + 𝐤 t ​ r \mathbf{E}\leftarrow\gamma\mathbf{E}+\mathbf{k}_{t}\,r ;  𝐧 ← γ ​ 𝐧 + s ​ 𝐤 t \mathbf{n}\leftarrow\gamma\mathbf{n}+s\,\mathbf{k}_{t}
8:
𝐨 t ← 𝐪 t ⊤ ​ 𝐄 \mathbf{o}_{t}\leftarrow\mathbf{q}_{t}^{\top}\mathbf{E}
9:
if normalize then
10:
den ← 𝐪 t ⊤ ​ 𝐧 + ε \text{den}\leftarrow\mathbf{q}_{t}^{\top}\mathbf{n}+\varepsilon ;  𝐨 t ← 𝐨 t / den \mathbf{o}_{t}\leftarrow\mathbf{o}_{t}/\text{den}
11:
end if
12:
end for
13:
return { 𝐨 t } t = 1 n \{\mathbf{o}_{t}\}_{t=1}^{n}
Relation to 𝐀𝐀 ⊤ ​ 𝐕 \mathbf{AA}^{\!\top}\mathbf{V} . AHLA emphasizes a matrix power of 𝐀 \mathbf{A} , weighting each value 𝐯 j \mathbf{v}_{j} through a single pass 𝐪 i ⊤ ​ 𝐤 j \mathbf{q}_{i}^{\top}\mathbf{k}_{j} routed by an intermediate key index i i . In contrast, the symmetric 𝐀𝐀 ⊤ ​ 𝐕 \mathbf{AA}^{\!\top}\mathbf{V} aggregates via the metric 𝐒 K \mathbf{S}^{K} and query summaries. Both are second-order, strictly causal, and stream with identical asymptotic costs but induce different inductive biases.
7 Third-Order Linear Attention
In this section, we will introduce third-order HLA.
7.1 Streaming form of Causal HLA
Third-order tensor attention mechanism.
Let 𝐀 = 𝐐𝐊 ⊤ ∈ \RR n × n \mathbf{A}=\mathbf{Q}\mathbf{K}^{\top}\in\RR^{n\times n} and 𝐋 \mathbf{L} be the binary causal mask. Unmasked third-order tensor attention uses the matrix 𝐀𝐀 ⊤ ​ 𝐀 \mathbf{A}\mathbf{A}^{\top}\mathbf{A} . Its ( t , j ) (t,j) -entry is
[ ( 𝐀𝐀 ⊤ ​ 𝐀 ) ] t , j = ∑ u ≤ n ( ∑ i ≤ n ( 𝐪 t ⊤ ​ 𝐤 i ) ​ ( 𝐪 u ⊤ ​ 𝐤 i ) ) ​ ( 𝐪 u ⊤ ​ 𝐤 j ) = 𝐪 t ⊤ ​ ( 𝐊 ⊤ ​ 𝐊 ) ​ ( ∑ u 𝐪 u ​ 𝐪 u ⊤ ) ​ 𝐤 j , [(\mathbf{A}\mathbf{A}^{\top}\mathbf{A})]_{t,j}=\sum_{u\leq n}\!\left(\sum_{i\leq n}(\mathbf{q}_{t}^{\top}\mathbf{k}_{i})(\mathbf{q}_{u}^{\top}\mathbf{k}_{i})\right)(\mathbf{q}_{u}^{\top}\mathbf{k}_{j})=\mathbf{q}_{t}^{\top}(\mathbf{K}^{\top}\mathbf{K})\left(\sum_{u}\mathbf{q}_{u}\mathbf{q}_{u}^{\top}\right)\mathbf{k}_{j},
which immediately yields a streaming factorization through prefix moments. Then the third-order HLA is defined as
HLA 3 ​ ( \Qb , \Kb , \Vb ) = [ ( 𝐀𝐀 ⊤ ​ 𝐀 ) ] ​ \Vb . \mathrm{HLA}_{3}(\Qb,\Kb,\Vb)=[(\mathbf{A}\mathbf{A}^{\top}\mathbf{A})]\Vb.
Unmasked factorization.
Define prefix summaries
𝐒 t K = ∑ i ≤ t 𝐤 i ​ 𝐤 i ⊤ ∈ \RR d × d \mathbf{S}_{t}^{K}=\sum_{i\leq t}\mathbf{k}_{i}\mathbf{k}_{i}^{\top}\in\RR^{d\times d} ,
𝐒 t Q = ∑ i ≤ t 𝐪 i ​ 𝐪 i ⊤ ∈ \RR d × d \mathbf{S}_{t}^{Q}=\sum_{i\leq t}\mathbf{q}_{i}\mathbf{q}_{i}^{\top}\in\RR^{d\times d} ,
𝐏 t K ​ V = ∑ i ≤ t 𝐤 i ​ 𝐯 i ⊤ ∈ \RR d × d v \mathbf{P}_{t}^{KV}=\sum_{i\leq t}\mathbf{k}_{i}\mathbf{v}_{i}^{\top}\in\RR^{d\times d_{v}} ,
𝐦 t K = ∑ i ≤ t 𝐤 i ∈ \RR d \mathbf{m}_{t}^{K}=\sum_{i\leq t}\mathbf{k}_{i}\in\RR^{d} .
The default (unnormalized) third-order operator is
𝐨 t ( 3 ) = 𝐪 t ⊤ ​ 𝐒 t K ​ 𝐒 t Q ​ 𝐏 t K ​ V . \mathbf{o}_{t}^{(3)}=\mathbf{q}_{t}^{\top}\mathbf{S}_{t}^{K}\mathbf{S}_{t}^{Q}\mathbf{P}_{t}^{KV}.
An optional normalization divides by 𝐪 t ⊤ ​ 𝐒 t K ​ 𝐒 t Q ​ 𝐦 t K + ε \mathbf{q}_{t}^{\top}\mathbf{S}_{t}^{K}\mathbf{S}_{t}^{Q}\mathbf{m}_{t}^{K}{+}\varepsilon if desired.
Masked streaming summaries.
To impose strict causality, we introduce cross-summaries:
𝐆 t ( 1 ) \displaystyle\mathbf{G}^{(1)}_{t}
≔ ∑ i ≤ t ( 𝐤 i ​ 𝐤 i ⊤ ) ​ 𝐒 i − 1 Q ​ 𝐏 i − 1 K ​ V ∈ \RR d × d v , \displaystyle\coloneqq\sum_{i\leq t}(\mathbf{k}_{i}\mathbf{k}_{i}^{\top})\mathbf{S}_{i-1}^{Q}\mathbf{P}_{i-1}^{KV}\in\RR^{d\times d_{v}},
𝐡 t ( 1 ) \displaystyle\mathbf{h}^{(1)}_{t}
≔ ∑ i ≤ t ( 𝐤 i ​ 𝐤 i ⊤ ) ​ 𝐒 i − 1 Q ​ 𝐦 i − 1 K ∈ \RR d , \displaystyle\coloneqq\sum_{i\leq t}(\mathbf{k}_{i}\mathbf{k}_{i}^{\top})\mathbf{S}_{i-1}^{Q}\mathbf{m}_{i-1}^{K}\in\RR^{d},
𝐆 t ( 2 ) \displaystyle\mathbf{G}^{(2)}_{t}
≔ ∑ i ≤ t 𝐒 i − 1 K ​ ( 𝐪 i ​ 𝐪 i ⊤ ) ​ 𝐏 i − 1 K ​ V ∈ \RR d × d v , \displaystyle\coloneqq\sum_{i\leq t}\mathbf{S}_{i-1}^{K}(\mathbf{q}_{i}\mathbf{q}_{i}^{\top})\mathbf{P}_{i-1}^{KV}\in\RR^{d\times d_{v}},
𝐡 t ( 2 ) \displaystyle\mathbf{h}^{(2)}_{t}
≔ ∑ i ≤ t 𝐒 i − 1 K ​ ( 𝐪 i ​ 𝐪 i ⊤ ) ​ 𝐦 i − 1 K ∈ \RR d , \displaystyle\coloneqq\sum_{i\leq t}\mathbf{S}_{i-1}^{K}(\mathbf{q}_{i}\mathbf{q}_{i}^{\top})\mathbf{m}_{i-1}^{K}\in\RR^{d},
𝐆 t ( 3 ) \displaystyle\mathbf{G}^{(3)}_{t}
≔ ∑ i ≤ t 𝐒 i − 1 K ​ 𝐒 i − 1 Q ​ ( 𝐤 i ​ 𝐯 i ⊤ ) ∈ \RR d × d v , \displaystyle\coloneqq\sum_{i\leq t}\mathbf{S}_{i-1}^{K}\mathbf{S}_{i-1}^{Q}(\mathbf{k}_{i}\mathbf{v}_{i}^{\top})\in\RR^{d\times d_{v}},
𝐡 t ( 3 ) \displaystyle\mathbf{h}^{(3)}_{t}
≔ ∑ i ≤ t 𝐒 i − 1 K ​ 𝐒 i − 1 Q ​ 𝐤 i ∈ \RR d . \displaystyle\coloneqq\sum_{i\leq t}\mathbf{S}_{i-1}^{K}\mathbf{S}_{i-1}^{Q}\mathbf{k}_{i}\in\RR^{d}.
Then the masked, unnormalized quantities are defined as follows:
num t ( 3 ) ​ mask = 𝐪 t ⊤ ​ ( 𝐒 t K ​ 𝐒 t Q ​ 𝐏 t K ​ V − 𝐆 t ( 1 ) − 𝐆 t ( 2 ) − 𝐆 t ( 3 ) ) , \text{num}_{t}^{(3)\mathrm{mask}}=\mathbf{q}_{t}^{\top}\!\left(\mathbf{S}_{t}^{K}\mathbf{S}_{t}^{Q}\mathbf{P}_{t}^{KV}-\mathbf{G}^{(1)}_{t}-\mathbf{G}^{(2)}_{t}-\mathbf{G}^{(3)}_{t}\right),
den t ( 3 ) ​ mask = 𝐪 t ⊤ ​ ( 𝐒 t K ​ 𝐒 t Q ​ 𝐦 t K − 𝐡 t ( 1 ) − 𝐡 t ( 2 ) − 𝐡 t ( 3 ) ) . \text{den}_{t}^{(3)\mathrm{mask}}=\mathbf{q}_{t}^{\top}\!\left(\mathbf{S}_{t}^{K}\mathbf{S}_{t}^{Q}\mathbf{m}_{t}^{K}-\mathbf{h}^{(1)}_{t}-\mathbf{h}^{(2)}_{t}-\mathbf{h}^{(3)}_{t}\right).
The following theorem shows that the (normalized) output of third-order HLA can be computed based on num t ( 3 ) ​ mask \text{num}_{t}^{(3)\mathrm{mask}} and den t ( 3 ) ​ mask \text{den}_{t}^{(3)\mathrm{mask}} .
Theorem 7.1 (Masked streaming identity for third order) .
For each t t , the strictly causal third-order output in the default (unnormalized) form is
𝐨 t ( 3 ) = num t ( 3 ) ​ mask . \mathbf{o}_{t}^{(3)}=\text{num}_{t}^{(3)\mathrm{mask}}.
An optional normalized variant divides by the masked denominator,
𝐨 t ( 3 ) = num t ( 3 ) ​ mask den t ( 3 ) ​ mask + ε . \mathbf{o}_{t}^{(3)}=\frac{\text{num}_{t}^{(3)\mathrm{mask}}}{\text{den}_{t}^{(3)\mathrm{mask}}+\varepsilon}.
and the online updates are
𝐒 t K \displaystyle\mathbf{S}_{t}^{K}
= 𝐒 t − 1 K + 𝐤 t ​ 𝐤 t ⊤ , \displaystyle=\mathbf{S}_{t-1}^{K}+\mathbf{k}_{t}\mathbf{k}_{t}^{\top},
𝐒 t Q \displaystyle\mathbf{S}_{t}^{Q}
= 𝐒 t − 1 Q + 𝐪 t ​ 𝐪 t ⊤ , \displaystyle=\mathbf{S}_{t-1}^{Q}+\mathbf{q}_{t}\mathbf{q}_{t}^{\top},
𝐏 t K ​ V \displaystyle\mathbf{P}_{t}^{KV}
= 𝐏 t − 1 K ​ V + 𝐤 t ​ 𝐯 t ⊤ , \displaystyle=\mathbf{P}_{t-1}^{KV}+\mathbf{k}_{t}\mathbf{v}_{t}^{\top},
𝐦 t K \displaystyle\mathbf{m}_{t}^{K}
= 𝐦 t − 1 K + 𝐤 t . \displaystyle=\mathbf{m}_{t-1}^{K}+\mathbf{k}_{t}.
(9)
𝐆 t ( 1 ) \displaystyle\mathbf{G}^{(1)}_{t}
= 𝐆 t − 1 ( 1 ) + ( 𝐤 t ​ 𝐤 t ⊤ ) ​ 𝐒 t − 1 Q ​ 𝐏 t − 1 K ​ V , \displaystyle=\mathbf{G}^{(1)}_{t-1}+(\mathbf{k}_{t}\mathbf{k}_{t}^{\top})\mathbf{S}_{t-1}^{Q}\mathbf{P}_{t-1}^{KV},
𝐆 t ( 2 ) \displaystyle\mathbf{G}^{(2)}_{t}
= 𝐆 t − 1 ( 2 ) + 𝐒 t − 1 K ​ ( 𝐪 t ​ 𝐪 t ⊤ ) ​ 𝐏 t − 1 K ​ V , \displaystyle=\mathbf{G}^{(2)}_{t-1}+\mathbf{S}_{t-1}^{K}(\mathbf{q}_{t}\mathbf{q}_{t}^{\top})\mathbf{P}_{t-1}^{KV},
𝐆 t ( 3 ) \displaystyle\mathbf{G}^{(3)}_{t}
= 𝐆 t − 1 ( 3 ) + 𝐒 t − 1 K ​ 𝐒 t − 1 Q ​ ( 𝐤 t ​ 𝐯 t ⊤ ) . \displaystyle=\mathbf{G}^{(3)}_{t-1}+\mathbf{S}_{t-1}^{K}\mathbf{S}_{t-1}^{Q}(\mathbf{k}_{t}\mathbf{v}_{t}^{\top}).
(10)
𝐡 t ( 1 ) \displaystyle\mathbf{h}^{(1)}_{t}
= 𝐡 t − 1 ( 1 ) + ( 𝐤 t ​ 𝐤 t ⊤ ) ​ 𝐒 t − 1 Q ​ 𝐦 t − 1 K , \displaystyle=\mathbf{h}^{(1)}_{t-1}+(\mathbf{k}_{t}\mathbf{k}_{t}^{\top})\mathbf{S}_{t-1}^{Q}\mathbf{m}_{t-1}^{K},
𝐡 t ( 2 ) \displaystyle\mathbf{h}^{(2)}_{t}
= 𝐡 t − 1 ( 2 ) + 𝐒 t − 1 K ​ ( 𝐪 t ​ 𝐪 t ⊤ ) ​ 𝐦 t − 1 K , \displaystyle=\mathbf{h}^{(2)}_{t-1}+\mathbf{S}_{t-1}^{K}(\mathbf{q}_{t}\mathbf{q}_{t}^{\top})\mathbf{m}_{t-1}^{K},
𝐡 t ( 3 ) \displaystyle\mathbf{h}^{(3)}_{t}
= 𝐡 t − 1 ( 3 ) + 𝐒 t − 1 K ​ 𝐒 t − 1 Q ​ 𝐤 t . \displaystyle=\mathbf{h}^{(3)}_{t-1}+\mathbf{S}_{t-1}^{K}\mathbf{S}_{t-1}^{Q}\mathbf{k}_{t}.
(11)
Proof 7.2 .
Let 𝐖 = 𝐋 ⊙ ( 𝐐𝐊 ⊤ ) \mathbf{W}=\mathbf{L}\odot(\mathbf{Q}\mathbf{K}^{\top}) and consider ( 𝐖𝐖 ⊤ ​ 𝐖 ) ​ 𝐕 (\mathbf{W}\mathbf{W}^{\top}\mathbf{W})\mathbf{V} . The t t -th row applied to 𝐕 \mathbf{V} is
∑ j ≤ t ( ∑ u ≤ t ( 𝐖𝐖 ⊤ ) t , u ​ 𝐖 u , j ) ​ 𝐯 j ⊤ = 𝐪 t ⊤ ​ ∑ j ≤ t ( ∑ u ≤ t 𝐒 u K ​ 𝐪 u ​ 𝐪 u ⊤ ) ​ 𝐤 j ​ 𝐯 j ⊤ . \sum_{j\leq t}\!\left(\sum_{u\leq t}(\mathbf{W}\mathbf{W}^{\top})_{t,u}\,\mathbf{W}_{u,j}\right)\mathbf{v}_{j}^{\top}\,=\,\mathbf{q}_{t}^{\top}\sum_{j\leq t}\!\left(\sum_{u\leq t}\mathbf{S}_{u}^{K}\,\mathbf{q}_{u}\mathbf{q}_{u}^{\top}\right)\mathbf{k}_{j}\mathbf{v}_{j}^{\top}.
Using ∑ u ≤ t 𝐒 u K = 𝐒 t K + ∑ u ≤ t − 1 ( 𝐒 u K ) \sum_{u\leq t}\mathbf{S}_{u}^{K}=\mathbf{S}_{t}^{K}+\sum_{u\leq t-1}(\mathbf{S}_{u}^{K}) and repeatedly applying
∑ i ≤ u = ∑ i ≤ t − ∑ u < i ≤ t \sum_{i\leq u}=\sum_{i\leq t}-\sum_{u<i\leq t} to peel off the dependence on future indices relative to each summation boundary yields
∑ j ≤ t 𝐒 t K ​ 𝐒 t Q ​ 𝐤 j ​ 𝐯 j ⊤ − ∑ i ≤ t ( 𝐤 i ​ 𝐤 i ⊤ ) ​ 𝐒 i − 1 Q ​ 𝐏 i − 1 K ​ V − ∑ i ≤ t 𝐒 i − 1 K ​ ( 𝐪 i ​ 𝐪 i ⊤ ) ​ 𝐏 i − 1 K ​ V − ∑ i ≤ t 𝐒 i − 1 K ​ 𝐒 i − 1 Q ​ ( 𝐤 i ​ 𝐯 i ⊤ ) , \sum_{j\leq t}\mathbf{S}_{t}^{K}\mathbf{S}_{t}^{Q}\,\mathbf{k}_{j}\mathbf{v}_{j}^{\top}-\sum_{i\leq t}(\mathbf{k}_{i}\mathbf{k}_{i}^{\top})\mathbf{S}_{i-1}^{Q}\mathbf{P}_{i-1}^{KV}-\sum_{i\leq t}\mathbf{S}_{i-1}^{K}(\mathbf{q}_{i}\mathbf{q}_{i}^{\top})\mathbf{P}_{i-1}^{KV}-\sum_{i\leq t}\mathbf{S}_{i-1}^{K}\mathbf{S}_{i-1}^{Q}(\mathbf{k}_{i}\mathbf{v}_{i}^{\top}),
which is precisely 𝐒 t K ​ 𝐒 t Q ​ 𝐏 t K ​ V − 𝐆 t ( 1 ) − 𝐆 t ( 2 ) − 𝐆 t ( 3 ) \mathbf{S}_{t}^{K}\mathbf{S}_{t}^{Q}\mathbf{P}_{t}^{KV}-\mathbf{G}_{t}^{(1)}-\mathbf{G}_{t}^{(2)}-\mathbf{G}_{t}^{(3)} . Left-multiplication by 𝐪 t ⊤ \mathbf{q}_{t}^{\top} gives the masked numerator, and replacing 𝐯 j \mathbf{v}_{j} by 1 1 yields the denominator. Online updates follow by isolating the i = t i=t contributions and using ( 𝐤𝐤 ⊤ ) ​ X = 𝐤 ⁡ ( 𝐤 ⊤ ​ X ) (\mathbf{k}\mathbf{k}^{\top})X=\mathbf{k}(\mathbf{k}^{\top}X) .
7.2 Pseudocode
We present explicit pseudocode for masked third-order HLA in two parts: (i) a strictly causal streaming kernel for inference, and (ii) the associative scan operator used for chunk-parallel training. All operations are per head; shapes follow Section  7.1 .
Algorithm 3 Masked (Third Order) HLA Streaming Kernel
1:
Sequences { 𝐪 t , 𝐤 t , 𝐯 t } t = 1 n \{\mathbf{q}_{t},\mathbf{k}_{t},\mathbf{v}_{t}\}_{t=1}^{n} , decay γ ∈ ( 0 , 1 ] \gamma\in(0,1] , stability ε > 0 \varepsilon>0 , flag normalize
2:
Init: 𝐒 K = 𝟎 d × d \mathbf{S}^{K}\!=\!\mathbf{0}_{d\times d} , 𝐒 Q = 𝟎 d × d \mathbf{S}^{Q}\!=\!\mathbf{0}_{d\times d} , 𝐏 K ​ V = 𝟎 d × d v \mathbf{P}^{KV}\!=\!\mathbf{0}_{d\times d_{v}} , 𝐦 K = 𝟎 d \mathbf{m}^{K}\!=\!\mathbf{0}_{d}
3:
𝐆 ( 1 ) = 𝟎 d × d v \mathbf{G}^{(1)}{=}\mathbf{0}_{d\times d_{v}} , 𝐆 ( 2 ) = 𝟎 d × d v \mathbf{G}^{(2)}{=}\mathbf{0}_{d\times d_{v}} , 𝐆 ( 3 ) = 𝟎 d × d v \mathbf{G}^{(3)}{=}\mathbf{0}_{d\times d_{v}} , 𝐡 ( 1 ) = 𝟎 d \mathbf{h}^{(1)}{=}\mathbf{0}_{d} , 𝐡 ( 2 ) = 𝟎 d \mathbf{h}^{(2)}{=}\mathbf{0}_{d} , 𝐡 ( 3 ) = 𝟎 d \mathbf{h}^{(3)}{=}\mathbf{0}_{d}
4:
for t = 1 t=1 to n n do
5:
𝐒 prev K ← 𝐒 K \mathbf{S}^{K}_{\text{prev}}\!\leftarrow\!\mathbf{S}^{K} ;  𝐒 prev Q ← 𝐒 Q \mathbf{S}^{Q}_{\text{prev}}\!\leftarrow\!\mathbf{S}^{Q} ;  𝐏 prev ← 𝐏 K ​ V \mathbf{P}_{\text{prev}}\!\leftarrow\!\mathbf{P}^{KV} ;  𝐦 prev ← 𝐦 K \mathbf{m}_{\text{prev}}\!\leftarrow\!\mathbf{m}^{K}
6:
Inclusive first-order updates (with decay):
7:
𝐒 K ← γ ​ 𝐒 prev K + 𝐤 t ​ 𝐤 t ⊤ \mathbf{S}^{K}\leftarrow\gamma\mathbf{S}^{K}_{\text{prev}}+\mathbf{k}_{t}\mathbf{k}_{t}^{\top} ;  𝐒 Q ← γ ​ 𝐒 prev Q + 𝐪 t ​ 𝐪 t ⊤ \mathbf{S}^{Q}\leftarrow\gamma\mathbf{S}^{Q}_{\text{prev}}+\mathbf{q}_{t}\mathbf{q}_{t}^{\top}
8:
𝐏 K ​ V ← γ ​ 𝐏 prev + 𝐤 t ​ 𝐯 t ⊤ \mathbf{P}^{KV}\leftarrow\gamma\mathbf{P}_{\text{prev}}+\mathbf{k}_{t}\mathbf{v}_{t}^{\top} ;  𝐦 K ← γ ​ 𝐦 prev + 𝐤 t \mathbf{m}^{K}\leftarrow\gamma\mathbf{m}_{\text{prev}}+\mathbf{k}_{t}
9:
Cross-summaries (matvec/outer-product forms):
10:
u 1 ← 𝐒 prev Q ​ 𝐤 t u_{1}\leftarrow\mathbf{S}^{Q}_{\text{prev}}\,\mathbf{k}_{t} ;  𝐆 ( 1 ) ← γ ​ 𝐆 ( 1 ) + 𝐤 t ​ ( u 1 ⊤ ​ 𝐏 prev ) \mathbf{G}^{(1)}\leftarrow\gamma\mathbf{G}^{(1)}+\mathbf{k}_{t}\big(u_{1}^{\top}\mathbf{P}_{\text{prev}}\big) ;  𝐡 ( 1 ) ← γ ​ 𝐡 ( 1 ) + 𝐤 t ​ ( u 1 ⊤ ​ 𝐦 prev ) \mathbf{h}^{(1)}\leftarrow\gamma\mathbf{h}^{(1)}+\mathbf{k}_{t}\big(u_{1}^{\top}\mathbf{m}_{\text{prev}}\big)
11:
a 2 ← 𝐒 prev K ​ 𝐪 t a_{2}\leftarrow\mathbf{S}^{K}_{\text{prev}}\,\mathbf{q}_{t} ;  𝐆 ( 2 ) ← γ ​ 𝐆 ( 2 ) + a 2 ​ ( 𝐪 t ⊤ ​ 𝐏 prev ) \mathbf{G}^{(2)}\leftarrow\gamma\mathbf{G}^{(2)}+a_{2}\big(\mathbf{q}_{t}^{\top}\mathbf{P}_{\text{prev}}\big) ;  𝐡 ( 2 ) ← γ ​ 𝐡 ( 2 ) + a 2 ​ ( 𝐪 t ⊤ ​ 𝐦 prev ) \mathbf{h}^{(2)}\leftarrow\gamma\mathbf{h}^{(2)}+a_{2}\big(\mathbf{q}_{t}^{\top}\mathbf{m}_{\text{prev}}\big)
12:
u 3 ← 𝐒 prev Q ​ 𝐤 t u_{3}\leftarrow\mathbf{S}^{Q}_{\text{prev}}\,\mathbf{k}_{t} ;  a 3 ← 𝐒 prev K ​ u 3 a_{3}\leftarrow\mathbf{S}^{K}_{\text{prev}}\,u_{3} ;  𝐆 ( 3 ) ← γ ​ 𝐆 ( 3 ) + a 3 ​ 𝐯 t ⊤ \mathbf{G}^{(3)}\leftarrow\gamma\mathbf{G}^{(3)}+a_{3}\mathbf{v}_{t}^{\top} ;  𝐡 ( 3 ) ← γ ​ 𝐡 ( 3 ) + a 3 \mathbf{h}^{(3)}\leftarrow\gamma\mathbf{h}^{(3)}+a_{3}
13:
Output (unnormalized by default):
14:
y ← 𝐒 K ​ 𝐪 t y\leftarrow\mathbf{S}^{K}\,\mathbf{q}_{t} ;  z ← 𝐒 Q ​ y z\leftarrow\mathbf{S}^{Q}\,y ;
termA ← z ⊤ ​ 𝐏 K ​ V \text{termA}\leftarrow z^{\top}\mathbf{P}^{KV} ;
termB ← 𝐪 t ⊤ ​ 𝐆 ( 1 ) \text{termB}\leftarrow\mathbf{q}_{t}^{\top}\mathbf{G}^{(1)} ;
termC ← 𝐪 t ⊤ ​ 𝐆 ( 2 ) \text{termC}\leftarrow\mathbf{q}_{t}^{\top}\mathbf{G}^{(2)} ;
termD ← 𝐪 t ⊤ ​ 𝐆 ( 3 ) \text{termD}\leftarrow\mathbf{q}_{t}^{\top}\mathbf{G}^{(3)}
15:
𝐨 t ← termA − termB − termC − termD \mathbf{o}_{t}\leftarrow\text{termA}-\text{termB}-\text{termC}-\text{termD}
16:
if normalize then
17:
denvec ← 𝐒 K ​ ( 𝐒 Q ​ 𝐦 K ) − 𝐡 ( 1 ) − 𝐡 ( 2 ) − 𝐡 ( 3 ) \text{denvec}\leftarrow\mathbf{S}^{K}\,(\mathbf{S}^{Q}\mathbf{m}^{K})-\mathbf{h}^{(1)}-\mathbf{h}^{(2)}-\mathbf{h}^{(3)}
18:
den ← 𝐪 t ⊤ ​ denvec + ε \text{den}\leftarrow\mathbf{q}_{t}^{\top}\text{denvec}+\varepsilon ;  𝐨 t ← 𝐨 t / den \mathbf{o}_{t}\leftarrow\mathbf{o}_{t}/\text{den}
19:
end if
20:
end for
21:
return { 𝐨 t } t = 1 n \{\mathbf{o}_{t}\}_{t=1}^{n}
7.3 Chunk-parallel algorithm for third-order HLA
For chunk-parallel training it is convenient to scan a corrected third-order state rather than the three raw correction tensors separately. Define
𝐅 t \displaystyle\mathbf{F}_{t}
≔ 𝐒 t K ​ 𝐒 t Q ​ 𝐏 t K ​ V − 𝐆 t ( 1 ) − 𝐆 t ( 2 ) − 𝐆 t ( 3 ) ∈ \RR d × d v , \displaystyle\coloneqq\mathbf{S}_{t}^{K}\mathbf{S}_{t}^{Q}\mathbf{P}_{t}^{KV}-\mathbf{G}^{(1)}_{t}-\mathbf{G}^{(2)}_{t}-\mathbf{G}^{(3)}_{t}\in\RR^{d\times d_{v}},
𝜼 t \displaystyle\boldsymbol{\eta}_{t}
≔ 𝐒 t K ​ 𝐒 t Q ​ 𝐦 t K − 𝐡 t ( 1 ) − 𝐡 t ( 2 ) − 𝐡 t ( 3 ) ∈ \RR d . \displaystyle\coloneqq\mathbf{S}_{t}^{K}\mathbf{S}_{t}^{Q}\mathbf{m}_{t}^{K}-\mathbf{h}^{(1)}_{t}-\mathbf{h}^{(2)}_{t}-\mathbf{h}^{(3)}_{t}\in\RR^{d}.
(12)
Then the masked numerator and denominator are simply
num t ( 3 ) ​ mask = 𝐪 t ⊤ ​ 𝐅 t , den t ( 3 ) ​ mask = 𝐪 t ⊤ ​ 𝜼 t . \text{num}_{t}^{(3)\mathrm{mask}}=\mathbf{q}_{t}^{\top}\mathbf{F}_{t},\qquad\text{den}_{t}^{(3)\mathrm{mask}}=\mathbf{q}_{t}^{\top}\boldsymbol{\eta}_{t}.
Let the token-level increments be
𝐃 t K = 𝐤 t ​ 𝐤 t ⊤ , 𝐃 t Q = 𝐪 t ​ 𝐪 t ⊤ , 𝐃 t P = 𝐤 t ​ 𝐯 t ⊤ , 𝐝 t m = 𝐤 t . \mathbf{D}^{K}_{t}=\mathbf{k}_{t}\mathbf{k}_{t}^{\top},\qquad\mathbf{D}^{Q}_{t}=\mathbf{q}_{t}\mathbf{q}_{t}^{\top},\qquad\mathbf{D}^{P}_{t}=\mathbf{k}_{t}\mathbf{v}_{t}^{\top},\qquad\mathbf{d}^{m}_{t}=\mathbf{k}_{t}.
From Eq. ( 12 ) and the online updates in Theorem  7.1 , the corrected state obeys the recurrence
𝐅 t \displaystyle\mathbf{F}_{t}
= 𝐅 t − 1 + 𝐒 t − 1 K ​ 𝐃 t Q ​ 𝐃 t P + 𝐃 t K ​ 𝐒 t − 1 Q ​ 𝐃 t P + 𝐃 t K ​ 𝐃 t Q ​ 𝐏 t − 1 K ​ V + 𝐃 t K ​ 𝐃 t Q ​ 𝐃 t P , \displaystyle=\mathbf{F}_{t-1}+\mathbf{S}_{t-1}^{K}\mathbf{D}^{Q}_{t}\mathbf{D}^{P}_{t}+\mathbf{D}^{K}_{t}\mathbf{S}_{t-1}^{Q}\mathbf{D}^{P}_{t}+\mathbf{D}^{K}_{t}\mathbf{D}^{Q}_{t}\mathbf{P}_{t-1}^{KV}+\mathbf{D}^{K}_{t}\mathbf{D}^{Q}_{t}\mathbf{D}^{P}_{t},
𝜼 t \displaystyle\boldsymbol{\eta}_{t}
= 𝜼 t − 1 + 𝐒 t − 1 K ​ 𝐃 t Q ​ 𝐝 t m + 𝐃 t K ​ 𝐒 t − 1 Q ​ 𝐝 t m + 𝐃 t K ​ 𝐃 t Q ​ 𝐦 t − 1 K + 𝐃 t K ​ 𝐃 t Q ​ 𝐝 t m . \displaystyle=\boldsymbol{\eta}_{t-1}+\mathbf{S}_{t-1}^{K}\mathbf{D}^{Q}_{t}\mathbf{d}^{m}_{t}+\mathbf{D}^{K}_{t}\mathbf{S}_{t-1}^{Q}\mathbf{d}^{m}_{t}+\mathbf{D}^{K}_{t}\mathbf{D}^{Q}_{t}\mathbf{m}_{t-1}^{K}+\mathbf{D}^{K}_{t}\mathbf{D}^{Q}_{t}\mathbf{d}^{m}_{t}.
(13)
For a contiguous segment X X , define its scan state
𝒳 = ( 𝐒 X K , 𝐒 X Q , 𝐏 X K ​ V , 𝐦 X K , 𝐅 X , 𝜼 X , 𝐑 X Q ​ P , 𝐫 X Q ​ m , 𝐔 X K ​ Q , ℳ X K ​ Q ​ P , ℳ X K ​ Q ​ m ) , \mathcal{X}=\big(\mathbf{S}_{X}^{K},\mathbf{S}_{X}^{Q},\mathbf{P}_{X}^{KV},\mathbf{m}_{X}^{K},\mathbf{F}_{X},\boldsymbol{\eta}_{X},\mathbf{R}_{X}^{QP},\mathbf{r}_{X}^{Qm},\mathbf{U}_{X}^{KQ},\mathcal{M}_{X}^{KQP},\mathcal{M}_{X}^{KQm}\big),
where the additional segment summaries are
𝐑 X Q ​ P \displaystyle\mathbf{R}_{X}^{QP}
≔ ∑ t ∈ X 𝐃 t Q ​ 𝐃 t P ∈ \RR d × d v , \displaystyle\coloneqq\sum_{t\in X}\mathbf{D}^{Q}_{t}\mathbf{D}^{P}_{t}\in\RR^{d\times d_{v}},
𝐫 X Q ​ m \displaystyle\mathbf{r}_{X}^{Qm}
≔ ∑ t ∈ X 𝐃 t Q ​ 𝐝 t m ∈ \RR d , \displaystyle\coloneqq\sum_{t\in X}\mathbf{D}^{Q}_{t}\mathbf{d}^{m}_{t}\in\RR^{d},
𝐔 X K ​ Q \displaystyle\mathbf{U}_{X}^{KQ}
≔ ∑ t ∈ X 𝐃 t K ​ 𝐃 t Q ∈ \RR d × d , \displaystyle\coloneqq\sum_{t\in X}\mathbf{D}^{K}_{t}\mathbf{D}^{Q}_{t}\in\RR^{d\times d},
and ℳ X K ​ Q ​ P \mathcal{M}_{X}^{KQP} and ℳ X K ​ Q ​ m \mathcal{M}_{X}^{KQm} are linear maps acting on a matrix 𝐙 ∈ \RR d × d \mathbf{Z}\in\RR^{d\times d} :
ℳ X K ​ Q ​ P ​ [ 𝐙 ] ≔ ∑ t ∈ X 𝐃 t K ​ 𝐙𝐃 t P ∈ \RR d × d v , ℳ X K ​ Q ​ m ​ [ 𝐙 ] ≔ ∑ t ∈ X 𝐃 t K ​ 𝐙𝐝 t m ∈ \RR d . \mathcal{M}_{X}^{KQP}[\mathbf{Z}]\coloneqq\sum_{t\in X}\mathbf{D}^{K}_{t}\mathbf{Z}\mathbf{D}^{P}_{t}\in\RR^{d\times d_{v}},\qquad\mathcal{M}_{X}^{KQm}[\mathbf{Z}]\coloneqq\sum_{t\in X}\mathbf{D}^{K}_{t}\mathbf{Z}\mathbf{d}^{m}_{t}\in\RR^{d}.
These maps are the only additional objects required at third order: they account for cross terms in which a whole previous segment contributes the middle query moment 𝐒 Q \mathbf{S}^{Q} .
Associative third-order concatenation.
For adjacent segments A A followed by B B , define 𝒳 A ​ B = 𝒳 A ⊗ 3 𝒳 B \mathcal{X}_{AB}=\mathcal{X}_{A}\otimes_{3}\mathcal{X}_{B} by
𝐒 A ​ B K \displaystyle\mathbf{S}_{AB}^{K}
= 𝐒 A K + 𝐒 B K , \displaystyle=\mathbf{S}_{A}^{K}+\mathbf{S}_{B}^{K},
𝐒 A ​ B Q \displaystyle\mathbf{S}_{AB}^{Q}
= 𝐒 A Q + 𝐒 B Q , \displaystyle=\mathbf{S}_{A}^{Q}+\mathbf{S}_{B}^{Q},
𝐏 A ​ B K ​ V \displaystyle\mathbf{P}_{AB}^{KV}
= 𝐏 A K ​ V + 𝐏 B K ​ V , \displaystyle=\mathbf{P}_{A}^{KV}+\mathbf{P}_{B}^{KV},
𝐦 A ​ B K \displaystyle\mathbf{m}_{AB}^{K}
= 𝐦 A K + 𝐦 B K , \displaystyle=\mathbf{m}_{A}^{K}+\mathbf{m}_{B}^{K},
𝐑 A ​ B Q ​ P \displaystyle\mathbf{R}_{AB}^{QP}
= 𝐑 A Q ​ P + 𝐑 B Q ​ P , \displaystyle=\mathbf{R}_{A}^{QP}+\mathbf{R}_{B}^{QP},
𝐫 A ​ B Q ​ m \displaystyle\mathbf{r}_{AB}^{Qm}
= 𝐫 A Q ​ m + 𝐫 B Q ​ m , \displaystyle=\mathbf{r}_{A}^{Qm}+\mathbf{r}_{B}^{Qm},
𝐔 A ​ B K ​ Q \displaystyle\mathbf{U}_{AB}^{KQ}
= 𝐔 A K ​ Q + 𝐔 B K ​ Q , \displaystyle=\mathbf{U}_{A}^{KQ}+\mathbf{U}_{B}^{KQ},
ℳ A ​ B K ​ Q ​ P \displaystyle\mathcal{M}_{AB}^{KQP}
= ℳ A K ​ Q ​ P + ℳ B K ​ Q ​ P , \displaystyle=\mathcal{M}_{A}^{KQP}+\mathcal{M}_{B}^{KQP},
ℳ A ​ B K ​ Q ​ m \displaystyle\mathcal{M}_{AB}^{KQm}
= ℳ A K ​ Q ​ m + ℳ B K ​ Q ​ m , \displaystyle=\mathcal{M}_{A}^{KQm}+\mathcal{M}_{B}^{KQm},
(14)
and
𝐅 A ​ B \displaystyle\mathbf{F}_{AB}
= 𝐅 A + 𝐅 B + 𝐒 A K ​ 𝐑 B Q ​ P + ℳ B K ​ Q ​ P ​ [ 𝐒 A Q ] + 𝐔 B K ​ Q ​ 𝐏 A K ​ V , \displaystyle=\mathbf{F}_{A}+\mathbf{F}_{B}+\mathbf{S}_{A}^{K}\mathbf{R}_{B}^{QP}+\mathcal{M}_{B}^{KQP}[\mathbf{S}_{A}^{Q}]+\mathbf{U}_{B}^{KQ}\mathbf{P}_{A}^{KV},
𝜼 A ​ B \displaystyle\boldsymbol{\eta}_{AB}
= 𝜼 A + 𝜼 B + 𝐒 A K ​ 𝐫 B Q ​ m + ℳ B K ​ Q ​ m ​ [ 𝐒 A Q ] + 𝐔 B K ​ Q ​ 𝐦 A K . \displaystyle=\boldsymbol{\eta}_{A}+\boldsymbol{\eta}_{B}+\mathbf{S}_{A}^{K}\mathbf{r}_{B}^{Qm}+\mathcal{M}_{B}^{KQm}[\mathbf{S}_{A}^{Q}]+\mathbf{U}_{B}^{KQ}\mathbf{m}_{A}^{K}.
(15)
The identity element is the all-zero segment, with both linear maps equal to the zero map.
Theorem 7.3 (Third-order chunk-scan equivalence) .
The operator ⊗ 3 \otimes_{3} in Eqs. ( 14 )–( 15 ) is associative. An exclusive scan under ⊗ 3 \otimes_{3} , followed by local inclusion of the current token segment, produces the same corrected states ( 𝐅 t , 𝛈 t ) (\mathbf{F}_{t},\boldsymbol{\eta}_{t}) as the serial recurrence in Eq. ( 13 ). Consequently, the resulting third-order HLA outputs match Algorithm  3 for γ = 1 \gamma=1 .
Proof 7.4 .
The additive summaries in Eq. ( 14 ) are immediate. For the corrected numerator, run the recurrence in Eq. ( 13 ) on segment B B with a carry-in state from segment A A . The terms depending only on local prefixes in B B give 𝐅 B \mathbf{F}_{B} . The three carry-dependent terms are
𝐒 A K ​ ∑ t ∈ B 𝐃 t Q ​ 𝐃 t P , ∑ t ∈ B 𝐃 t K ​ 𝐒 A Q ​ 𝐃 t P , ∑ t ∈ B 𝐃 t K ​ 𝐃 t Q ​ 𝐏 A K ​ V , \mathbf{S}_{A}^{K}\sum_{t\in B}\mathbf{D}^{Q}_{t}\mathbf{D}^{P}_{t},\qquad\sum_{t\in B}\mathbf{D}^{K}_{t}\mathbf{S}_{A}^{Q}\mathbf{D}^{P}_{t},\qquad\sum_{t\in B}\mathbf{D}^{K}_{t}\mathbf{D}^{Q}_{t}\mathbf{P}_{A}^{KV},
which are exactly
𝐒 A K ​ 𝐑 B Q ​ P \mathbf{S}_{A}^{K}\mathbf{R}_{B}^{QP} ,
ℳ B K ​ Q ​ P ​ [ 𝐒 A Q ] \mathcal{M}_{B}^{KQP}[\mathbf{S}_{A}^{Q}] , and
𝐔 B K ​ Q ​ 𝐏 A K ​ V \mathbf{U}_{B}^{KQ}\mathbf{P}_{A}^{KV} .
The denominator proof is identical with 𝐃 t P \mathbf{D}^{P}_{t} replaced by 𝐝 t m \mathbf{d}^{m}_{t} .
Thus 𝒳 A ⊗ 3 𝒳 B \mathcal{X}_{A}\otimes_{3}\mathcal{X}_{B} is precisely the summary of the concatenated segment A ​ B AB . Since concatenation of contiguous segments is associative, ⊗ 3 \otimes_{3} is associative. The scan statement then follows from the standard exclusive-scan argument used in Theorem  4.1 .
Algorithm 4 Chunk-Parallel Masked (Third Order) HLA via Associative Scan
1:
Sequence split into chunks; tokens ( 𝐪 t , 𝐤 t , 𝐯 t ) (\mathbf{q}_{t},\mathbf{k}_{t},\mathbf{v}_{t}) ; stability ε \varepsilon ; flag normalize
2:
Token segments: for every token t t , form
𝐃 t K = 𝐤 t ​ 𝐤 t ⊤ , 𝐃 t Q = 𝐪 t ​ 𝐪 t ⊤ , 𝐃 t P = 𝐤 t ​ 𝐯 t ⊤ , 𝐝 t m = 𝐤 t . \mathbf{D}^{K}_{t}=\mathbf{k}_{t}\mathbf{k}_{t}^{\top},\hskip 9.24994pt\mathbf{D}^{Q}_{t}=\mathbf{q}_{t}\mathbf{q}_{t}^{\top},\hskip 9.24994pt\mathbf{D}^{P}_{t}=\mathbf{k}_{t}\mathbf{v}_{t}^{\top},\hskip 9.24994pt\mathbf{d}^{m}_{t}=\mathbf{k}_{t}.
3:
Initialize the single-token segment 𝒯 t \mathcal{T}_{t} by
𝐒 K = 𝐃 K t , 𝐒 Q = 𝐃 Q t , 𝐏 K ​ V = 𝐃 P t , 𝐦 K = 𝐝 m t , 𝐅 = 𝐃 K t 𝐃 Q t 𝐃 P t , 𝜼 = 𝐃 K t 𝐃 Q t 𝐝 m t , 𝐑 Q ​ P = 𝐃 Q t 𝐃 P t , 𝐫 Q ​ m = 𝐃 Q t 𝐝 m t , 𝐔 K ​ Q = 𝐃 K t 𝐃 Q t , ℳ K ​ Q ​ P [ 𝐙 ] = 𝐃 K t 𝐙𝐃 P t , ℳ K ​ Q ​ m [ 𝐙 ] = 𝐃 K t 𝐙𝐝 m t . \begin{gathered}\mathbf{S}^{K}=\mathbf{D}^{K}_{t},\hskip 9.24994pt\mathbf{S}^{Q}=\mathbf{D}^{Q}_{t},\hskip 9.24994pt\mathbf{P}^{KV}=\mathbf{D}^{P}_{t},\hskip 9.24994pt\mathbf{m}^{K}=\mathbf{d}^{m}_{t},\\
\mathbf{F}=\mathbf{D}^{K}_{t}\mathbf{D}^{Q}_{t}\mathbf{D}^{P}_{t},\hskip 9.24994pt\boldsymbol{\eta}=\mathbf{D}^{K}_{t}\mathbf{D}^{Q}_{t}\mathbf{d}^{m}_{t},\hskip 9.24994pt\mathbf{R}^{QP}=\mathbf{D}^{Q}_{t}\mathbf{D}^{P}_{t},\hskip 9.24994pt\mathbf{r}^{Qm}=\mathbf{D}^{Q}_{t}\mathbf{d}^{m}_{t},\hskip 9.24994pt\mathbf{U}^{KQ}=\mathbf{D}^{K}_{t}\mathbf{D}^{Q}_{t},\\
\mathcal{M}^{KQP}[\mathbf{Z}]=\mathbf{D}^{K}_{t}\mathbf{Z}\mathbf{D}^{P}_{t},\hskip 18.49988pt\mathcal{M}^{KQm}[\mathbf{Z}]=\mathbf{D}^{K}_{t}\mathbf{Z}\mathbf{d}^{m}_{t}.\end{gathered}
4:
Within each chunk: run an exclusive Blelloch scan over the token segments using ⊗ 3 \otimes_{3} to obtain local prefixes 𝒫 t loc \mathcal{P}^{\mathrm{loc}}_{t} and the chunk summary 𝒞 ( b ) \mathcal{C}^{(b)} .
5:
Across chunks: run an exclusive Blelloch scan over { 𝒞 ( b ) } \{\mathcal{C}^{(b)}\} using ⊗ 3 \otimes_{3} to obtain carry-in summaries 𝒫 ^ ( b ) \widehat{\mathcal{P}}^{(b)} .
6:
for each token t t in chunk b b in parallel do
7:
ℐ t ← 𝒫 ^ ( b ) ⊗ 3 𝒫 loc t ⊗ 3 𝒯 t \mathcal{I}_{t}\leftarrow\widehat{\mathcal{P}}^{(b)}\otimes_{3}\mathcal{P}^{\mathrm{loc}}_{t}\otimes_{3}\mathcal{T}_{t} ⊳ \triangleright inclusive corrected state
8:
𝐨 t ← 𝐪 t ⊤ ​ 𝐅 ​ ( ℐ t ) \mathbf{o}_{t}\leftarrow\mathbf{q}_{t}^{\top}\mathbf{F}(\mathcal{I}_{t})
9:
if normalize then
10:
den ← 𝐪 t ⊤ ​ 𝜼 ​ ( ℐ t ) + ε \text{den}\leftarrow\mathbf{q}_{t}^{\top}\boldsymbol{\eta}(\mathcal{I}_{t})+\varepsilon ;  𝐨 t ← 𝐨 t / den \mathbf{o}_{t}\leftarrow\mathbf{o}_{t}/\text{den}
11:
end if
12:
end for
13:
return { 𝐨 t } t = 1 n \{\mathbf{o}_{t}\}_{t=1}^{n}
Complexity of the third-order scan state.
The streaming kernel in Algorithm  3 uses only the compact corrected state in Eq. ( 12 ) together with the prefix moments. The exact chunk-parallel scan additionally stores the segment maps ℳ K ​ Q ​ P \mathcal{M}^{KQP} and ℳ K ​ Q ​ m \mathcal{M}^{KQm} . If materialized densely, these maps require O ⁡ ( d 3 ​ d v ) O(d^{3}d_{v}) and O ⁡ ( d 3 ) O(d^{3}) entries per segment summary, respectively; equivalently, they may be applied by tensor contractions. This cost is independent of sequence length and is the price of exact third-order chunk composition. The algorithm above is stated for γ = 1 \gamma=1 ; exponential decay is incorporated by adjoining the usual segment attenuation ρ = γ ℓ \rho=\gamma^{\ell} and applying the same carry-scaling convention as in the second-order decayed scan.
8 Related Work
The literature on subquadratic sequence modeling spans (i) fast-weight style dynamic-parameter models, (ii) kernel/feature-map linearizations of attention, and (iii) recurrent/state-space approaches. HLA belongs to a complementary class: it preserves attention-style, data-dependent mixing but realizes higher interactions through compact prefix moments with exact causal masking and scan-parallel training.
Fast weights and fast weight programmers (FWPs).
Fast weights, dating to early connectionist memory models  ( Hinton and Plaut, 1987 ) , implement short-term, input-dependent synaptic changes. Schmidhuber’s fast weight programmers  ( Schmidhuber, 1992 ) introduced differentiable controllers that program a separate fast-weight matrix; later, Ba et al. (2016) revived this idea to attend to the recent past. A series of works made the connection to modern attention explicit: Schlag et al. (2021) showed a formal equivalence between linearized self-attention and FWPs, where outer-product updates Δ ​ W t ∝ 𝐤 t ​ 𝐯 t ⊤ \Delta W_{t}\propto\mathbf{k}_{t}\mathbf{v}_{t}^{\top} accumulate an associative memory queried by 𝐪 t \mathbf{q}_{t} ; Irie et al. (2021) extended FWPs with recurrence in the programmer and the fast net. Yang et al. (2024b) utilizes WY Transformations  ( Bischof and Van Loan, 1987 ) to implement chunkwise parallel training of Delta Network  ( Schlag et al., 2021 ) . Parallel lines explore higher or preconditioned mixing by maintaining or inverting second-moment matrices. In our formulation, 𝐒 t K \mathbf{S}_{t}^{K} plays the role of a learned kernel; working directly with 𝐒 t K \mathbf{S}_{t}^{K} avoids explicit matrix inversion and preserves streaming updates, whereas inverse-based methods typically require heavier linear algebra  ( Behrouz et al., 2025a ; Behrouz et al., 2025b ; von Oswald et al., 2025 ) .
Linear Attention Mechanisms.
A common route is to replace the softmax kernel by explicit features ϕ \phi to enable streaming via running sums. Representative examples include Linear Transformers  ( Katharopoulos et al., 2020 ) , Performer’s FAVOR + random features  ( Choromanski et al., 2020 ) , and Random Feature Attention  ( Peng et al., 2021 ) . Earlier work also proposed multiplicative rearrangements that yield linear-complexity-efficient attention  ( Shen et al., 2021 ) . These methods achieve O ⁡ ( n ​ d ​ r ) O(ndr) time with r r feature dimension but are typically first-order in the sense that they maintain only ∑ ϕ ⁡ ( 𝐤 ) ​ 𝐯 ⊤ \sum\phi(\mathbf{k})\mathbf{v}^{\top} and (optionally) a scalar denominator. By contrast, second-order HLA maintains the full key moment 𝐒 t K = ∑ i ≤ t 𝐤 i ​ 𝐤 i ⊤ \mathbf{S}_{t}^{K}=\sum_{i\leq t}\mathbf{k}_{i}\mathbf{k}_{i}^{\top} together with query-value and query mass summaries and their masked cross-summaries, yielding strictly causal higher interactions while remaining streaming. Recent linear attention variants include Sun et al. (2023) ; Qin et al. (2023) ; Yang et al. (2023) ; Qin et al. (2024) ; Yang et al. (2024b) ; von Oswald et al. (2025) .
State Space Models.
SSMs (e.g., S4)  ( Gu et al., 2021 ) and selective SSMs (e.g., Mamba)  ( Gu and Dao, 2023 ; Dao and Gu, 2024 ) realize O ⁡ ( 1 ) O(1) per-token state updates via linear recurrences and convolutions. These architectures excel at long-range dependencies but express data-dependent mixing differently from attention. HLA sits in between: it is attention-like (data-dependent queries/keys) yet streams via compact prefix statistics like recurrent models.
Modern RNNs.
Recent modern RNN designs emphasize gating, decays, and associative scan–friendly recurrences that enable parallel training while preserving strictly constant per-token state at inference. Examples include gated linear mixers and decay-aware updates  ( Yang et al., 2023 ; Yang et al., 2024a ) , efficient gradient routing and training strategies for long sequences  ( Qin et al., 2024 ; Peng et al., 2024 ; Sun et al., 2024 ) , and RWKV-style architectures that replace attention with learned decays and elementwise gating  ( Peng et al., 2025 ) . These methods typically maintain first-order sufficient statistics and rely on fixed linear dynamics. In contrast, HLA retains attention-style, data-dependent metrics via 𝐒 t K \mathbf{S}_{t}^{K} and higher cross-summaries while keeping the same O ⁡ ( 1 ) O(1) per-token state update paradigm, offering a complementary inductive bias to RNNs and SSMs.
Test Time Training and Memory Networks.
Test-time adaptation and explicit long-term memory are emerging tools for extending context without quadratic cost. Test-time training variants adapt parameters from recent tokens to improve local coherence  ( Sun et al., 2024 ) , whereas memory networks maintain external stores addressable by content keys  ( Behrouz et al., 2024 ; Behrouz et al., 2025a ; Behrouz et al., 2025b ) . The HLA view is orthogonal: it encodes higher interactions in compact prefix moments that are sufficient for exact masked streaming and scan-parallel training.
Associative memory and Hopfield views.
Modern Hopfield networks show that transformer attention is a single-step retrieval in an energy-based associative memory  ( Ramsauer et al., 2020 ; Zhong et al., 2025 ) . While this perspective clarifies why attention uses content-addressable memory, standard Hopfield-style layers remain first-order in their sufficient statistics. HLA complements this view by providing explicit higher sufficient statistics with strict causality.
9 Conclusion
We introduced Higher-order Linear Attention ( HLA ), a causal higher attention mechanism with exact streaming updates, a strictly causal masked formulation via extended summaries, and associative scans for parallel training that provably match serial recurrences. At second order, HLA maintains O ⁡ ( d 2 ) O(d^{2}) state per head and computes each token in O ⁡ ( d 2 ) O(d^{2}) time, with optional normalization and decay that preserve associativity. We further developed an asymmetric variant ( AHLA ) and a complete third-order masked algebra with streaming formulas and an exact chunk-parallel scan based on augmented segment maps.
References
Ba et al. (2016)
J. Ba, G. E. Hinton, V. Mnih, J. Z. Leibo, and C. Ionescu
Using fast weights to attend to the recent past .
Advances in neural information processing systems 29 .
Cited by: §8 .
Behrouz et al. (2025a)
A. Behrouz, Z. Li, P. Kacham, M. Daliri, Y. Deng, P. Zhong, M. Razaviyayn, and V. Mirrokni
Atlas: learning to optimally memorize the context at test time .
arXiv preprint arXiv:2505.23735 .
Cited by: §1 ,
§4.3 ,
§8 ,
§8 .
Behrouz et al. (2025b)
A. Behrouz, M. Razaviyayn, P. Zhong, and V. Mirrokni
It’s all connected: a journey through test-time memorization, attentional bias, retention, and online optimization .
arXiv preprint arXiv:2504.13173 .
Cited by: §1 ,
§4.3 ,
§8 ,
§8 .
Behrouz et al. (2024)
A. Behrouz, P. Zhong, and V. Mirrokni
Titans: learning to memorize at test time .
arXiv preprint arXiv:2501.00663 .
Cited by: §1 ,
§4.3 ,
§8 .
Bischof and Van Loan (1987)
C. Bischof and C. Van Loan
The wy representation for products of householder matrices .
SIAM Journal on Scientific and Statistical Computing 8 ( 1 ), pp. s2–s13 .
Cited by: §8 .
Blelloch (1990)
G. E. Blelloch
Prefix sums and their applications .
School of Computer Science, Carnegie Mellon University Pittsburgh, PA, USA .
Cited by: §4 .
Choromanski et al. (2020)
K. Choromanski, V. Likhosherstov, D. Dohan, X. Song, A. Gane, T. Sarlos, P. Hawkins, J. Davis, A. Mohiuddin, L. Kaiser, et al.
Rethinking attention with performers .
arXiv preprint arXiv:2009.14794 .
Cited by: §1 ,
§2.2 ,
§8 .
Dao and Gu (2024)
T. Dao and A. Gu
Transformers are ssms: generalized models and efficient algorithms through structured state space duality .
arXiv preprint arXiv:2405.21060 .
Cited by: §1 ,
§8 .
Gu and Dao (2023)
A. Gu and T. Dao
Mamba: linear-time sequence modeling with selective state spaces .
arXiv preprint arXiv:2312.00752 .
Cited by: §1 ,
§8 .
Gu et al. (2021)
A. Gu, K. Goel, and C. Ré
Efficiently modeling long sequences with structured state spaces .
arXiv preprint arXiv:2111.00396 .
Cited by: §1 ,
§8 .
Hinton and Plaut (1987)
G. E. Hinton and D. C. Plaut
Using fast weights to deblur old memories .
In Proceedings of the ninth annual conference of the Cognitive Science Society ,
pp. 177–186 .
Cited by: §8 .
Irie et al. (2021)
K. Irie, I. Schlag, R. Csordás, and J. Schmidhuber
Going beyond linear transformers with recurrent fast weight programmers .
Advances in neural information processing systems 34 , pp. 7703–7717 .
Cited by: §8 .
Katharopoulos et al. (2020)
A. Katharopoulos, A. Vyas, N. Pappas, and F. Fleuret
Transformers are rnns: fast autoregressive transformers with linear attention .
In International conference on machine learning ,
pp. 5156–5165 .
Cited by: §1 ,
§2.2 ,
§8 .
Peng et al. (2023)
B. Peng, E. Alcaide, Q. Anthony, A. Albalak, S. Arcadinho, S. Biderman, H. Cao, X. Cheng, M. Chung, M. Grella, et al.
Rwkv: reinventing rnns for the transformer era .
arXiv preprint arXiv:2305.13048 .
Cited by: §1 ,
§4.3 .
Peng et al. (2024)
B. Peng, D. Goldstein, Q. Anthony, A. Albalak, E. Alcaide, S. Biderman, E. Cheah, X. Du, T. Ferdinan, H. Hou, et al.
Eagle and finch: rwkv with matrix-valued states and dynamic recurrence .
arXiv preprint arXiv:2404.05892 .
Cited by: §1 ,
§4.3 ,
§8 .
Peng et al. (2025)
B. Peng, R. Zhang, D. Goldstein, E. Alcaide, X. Du, H. Hou, J. Lin, J. Liu, J. Lu, W. Merrill, et al.
Rwkv-7” goose” with expressive dynamic state evolution .
arXiv preprint arXiv:2503.14456 .
Cited by: §1 ,
§4.3 ,
§8 .
Peng et al. (2021)
H. Peng, N. Pappas, D. Yogatama, R. Schwartz, N. A. Smith, and L. Kong
Random feature attention .
arXiv preprint arXiv:2103.02143 .
Cited by: §8 .
Qin et al. (2023)
Z. Qin, D. Li, W. Sun, W. Sun, X. Shen, X. Han, Y. Wei, B. Lv, X. Luo, Y. Qiao, et al.
Transnormerllm: a faster and better large language model with improved transnormer .
arXiv preprint arXiv:2307.14995 .
Cited by: §1 ,
§4.3 ,
Remark 4.3 ,
§8 .
Qin et al. (2024)
Z. Qin, W. Sun, D. Li, X. Shen, W. Sun, and Y. Zhong
Lightning attention-2: a free lunch for handling unlimited sequence lengths in large language models .
arXiv preprint arXiv:2401.04658 .
Cited by: §1 ,
Remark 4.3 ,
§4 ,
§8 ,
§8 .
Ramsauer et al. (2020)
H. Ramsauer, B. Schäfl, J. Lehner, P. Seidl, M. Widrich, T. Adler, L. Gruber, M. Holzleitner, M. Pavlović, G. K. Sandve, et al.
Hopfield networks is all you need .
arXiv preprint arXiv:2008.02217 .
Cited by: §8 .
Schlag et al. (2021)
I. Schlag, K. Irie, and J. Schmidhuber
Linear transformers are secretly fast weight programmers .
In International conference on machine learning ,
pp. 9355–9366 .
Cited by: §1 ,
§8 .
Schmidhuber (1992)
J. Schmidhuber
Learning to control fast-weight memories: an alternative to dynamic recurrent networks .
Neural Computation 4 ( 1 ), pp. 131–139 .
Cited by: §8 .
Shen et al. (2021)
Z. Shen, M. Zhang, H. Zhao, S. Yi, and H. Li
Efficient attention: attention with linear complexities .
In Proceedings of the IEEE/CVF winter conference on applications of computer vision ,
pp. 3531–3539 .
Cited by: §8 .
Sun et al. (2024)
Y. Sun, X. Li, K. Dalal, J. Xu, A. Vikram, G. Zhang, Y. Dubois, X. Chen, X. Wang, S. Koyejo, et al.
Learning to (learn at test time): rnns with expressive hidden states .
arXiv preprint arXiv:2407.04620 .
Cited by: §1 ,
§8 ,
§8 .
Sun et al. (2023)
Y. Sun, L. Dong, S. Huang, S. Ma, Y. Xia, J. Xue, J. Wang, and F. Wei
Retentive network: a successor to transformer for large language models .
arXiv preprint arXiv:2307.08621 .
Cited by: §1 ,
§4.3 ,
Remark 4.3 ,
§8 .
Vaswani et al. (2017)
A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin
Attention is all you need .
Advances in neural information processing systems 30 .
Cited by: §1 ,
§2.1 .
von Oswald et al. (2025)
J. von Oswald, N. Scherrer, S. Kobayashi, L. Versari, S. Yang, M. Schlegel, K. Maile, Y. Schimpf, O. Sieberling, A. Meulemans, et al.
MesaNet: sequence modeling by locally optimal test-time training .
arXiv preprint arXiv:2506.05233 .
Cited by: §1 ,
§8 ,
§8 .
Wang et al. (2020)
S. Wang, B. Z. Li, M. Khabsa, H. Fang, and H. Ma
Linformer: self-attention with linear complexity .
arXiv preprint arXiv:2006.04768 .
Cited by: §1 ,
§2.2 .
Yang et al. (2024a)
S. Yang, J. Kautz, and A. Hatamizadeh
Gated delta networks: improving mamba2 with delta rule .
arXiv preprint arXiv:2412.06464 .
Cited by: §4.3 ,
§8 .
Yang et al. (2023)
S. Yang, B. Wang, Y. Shen, R. Panda, and Y. Kim
Gated linear attention transformers with hardware-efficient training .
arXiv preprint arXiv:2312.06635 .
Cited by: §1 ,
§4.3 ,
Remark 4.3 ,
§4 ,
§8 ,
§8 .
Yang et al. (2024b)
S. Yang, B. Wang, Y. Zhang, Y. Shen, and Y. Kim
Parallelizing linear transformers with the delta rule over sequence length .
arXiv preprint arXiv:2406.06484 .
Cited by: §1 ,
Remark 4.3 ,
§8 ,
§8 .
Zhong et al. (2025)
S. Zhong, M. Xu, T. Ao, and G. Shi
Understanding transformer from the perspective of associative memory .
arXiv preprint arXiv:2505.19488 .
Cited by: §8 .
Experimental support, please
view the build logs
for errors. Generated by
L
A
T
E
xml
.
Instructions for reporting errors
We are continuing to improve HTML versions of papers, and your feedback helps enhance accessibility and mobile
support. To report errors in the HTML that will help us improve conversion and rendering, choose any of the
methods listed below:
Click the "Report Issue" (
) button, located in the page header.
Tip: You can select the relevant text first, to include it in your report.
Our team has already identified the following issues . We appreciate your time reviewing and reporting rendering errors we
may not have found yet. Your efforts will help us improve the HTML versions for all readers, because disability
should not be a barrier to accessing research. Thank you for your continued support in championing open access for
all.
Have a free development cycle? Help support accessibility at arXiv! Our collaborators at LaTeXML maintain a list of packages that need conversion , and welcome developer contributions .
We gratefully acknowledge support from our major funders ,
member institutions , ,
and all contributors.
About ·
Help ·
Contact ·
Subscribe ·
Copyright ·
Privacy ·
Accessibility ·
Operational Status (opens in new tab)