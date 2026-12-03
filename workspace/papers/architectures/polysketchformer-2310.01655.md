<!-- arXiv:2310.01655v3 (ICML 2024) PolySketchFormer: Fast Transformers via Sketching Polynomial Kernels, Kacham/Mirrokni/Zhong.
     HTML 文本抽取（数学式有损），原文: https://arxiv.org/html/2310.01655v3 ；承重点: 附录E Table 2/3 的 degree-2 退化证据。 -->
PolySketchFormer: Fast Transformers via Sketching Polynomial Kernels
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
1.1 Our Contributions
Polynomial similarity kernel function of high degree.
Approximate feature mapping for polynomial kernel.
Block-based lower triangular multiplication for handling causal masks.
Empirical studies.
1.2 Other Notation
2 Polynomial Attention and Approximation
2.1 Softmax versus Normalized Polynomial
2.2 Random Sketches for Polynomial Attention with Theoretical Gaurantees
Proof of Theorem  .
2.3 Learnable Sketches for Polynomial Attention
3 Dealing with Causal Masks
3.1 Fast Lower Triangular Multiplication
3.2 Applying Exact Attention Locally
4 Experiments
Synthetic tasks.
Models.
Attention Mechanisms.
Hyper-parameters.
Pre-training metrics measurements (perplexities) over different context lengths.
Downstream tasks of language models.
5 Acknowledgements
References
A Conclusion and Future Work
B Discussion of the error bound of Theorem
C Proof of Theorem
D Replacing Random Projections with Learnable Transformations
E Perplexity Results on PG-19 and Wiki-40B
E.1 Training Latency Comparison
F Experiments with Synthetic Tasks
F.1 Selective Copying
F.2 Induction heads
G Experiments on Downstream Tasks
Additional training details.
Additional results.
G.1 Scaling with Model Sizes
H Model Sizes for Each Attention Mechanism
H.1 Small scale models
H.2 Medium scale models
H.3 Large scale models
I Reciepe of Transformer++
License: arXiv.org perpetual non-exclusive license
arXiv:2310.01655v3 [cs.LG] 17 Mar 2024
PolySketchFormer: Fast Transformers via Sketching Polynomial Kernels
Praneeth Kacham
Affiliation:  Carnegie Mellon University
Correspondence to: pkacham@cs.cmu.edu
Vahab Mirrokni
Affiliation:  Google Research
Correspondence to: mirrokni@google.com
Peilin Zhong
Affiliation:  Google Research
Correspondence to: peilinz@google.com
Abstract
The quadratic time and memory complexity inherent to self-attention mechanisms, with respect to sequence length, presents a critical computational bottleneck in the training and deployment of large-scale Transformer-based language models. Recent theoretical results indicate the intractability of sub-quadratic softmax attention approximation under reasonable complexity assumptions. This paper addresses this challenge by first demonstrating that polynomial attention with high degree can effectively replace softmax without sacrificing model quality. Next, we develop polynomial sketching techniques from numerical linear algebra to achieve linear-time polynomial attention with approximation guarantees. Crucially, our approach achieves this speedup without requiring the sparsification of attention matrices. We also present a block-based algorithm to apply causal masking efficiently. Combining these techniques, we provide PolySketchFormer , a practical linear-time Transformer architecture for language modeling that offers provable guarantees.
We validate PolySketchFormer empirically by training language models capable of handling long contexts. These experiments utilize both synthetic and real-world datasets (PG19, Wikipedia and C4) on Google Cloud TPUs. For context lengths of 32k and GPT-2 style models, our model achieves 2x speedup in training compared to FlashAttention of the fastest configuration, with no observed degradation in quality across our experiments. 1 1
1
Our implementation is available at {https://github.com/google-research/google-research/tree/master/polysketchformer}
Keywords:  Linear Time Attention, Polynomial Kernels, Causal Masking
1 Introduction
Transformer-based models  ( Vaswani et al., 2017 ) are state-of-the-art for many natural language tasks, leading to breakthroughs in machine translation, language understanding ( Devlin et al., 2019 ) , and language modeling ( Brown et al., 2020 ; Chowdhery et al., 2022 ; OpenAI, 2023 ; Anil et al., 2023 ) . However, the quadratic time and space complexity of the attention mechanism limits scalability for long context lengths. Numerous “efficient transformers” have been proposed to address this issue ( Wang et al., 2020 ; Katharopoulos et al., 2020 ; Choromanski et al., 2020 ; Han et al., 2023 ) . These variants approximate 2 2
2
“Approximation” is used informally here, since some “efficient transformers” deviate significantly from the vanilla model. the standard attention mechanism. A survey by Tay et al. (2022) provides a broad overview of these techniques. While many efficient transformer constructions achieve linear theoretical training complexity, the survey observes that practical training speedups are often less significant, with potential losses in model quality. This explains the continued dominance of vanilla transformers.
In this work, we focus on improving training latency for transformer models in decoding-only tasks, specifically language modeling trained via next-word prediction. Our techniques are generalizable to encoding-only and encoder-decoder transformers, with potential applications beyond language modeling. We will first briefly discuss existing approaches to make training of transformer models faster and then place our contributions in context.
Figure 1 : Train step latency per token in µs/token of GPT-2 small style models with softmax attention (FlashAttention) v.s. ours. Each model is trained with 1M tokens batches. Vanilla softmax attention goes out-of-memory (OOM) for context lengths > 8k.
Memory efficient and I/O aware approach.
Recent work by ( Dao et al., 2022 ; Dao, 2023 ) on FlashAttention and FlashAttention-2 seeks to enable vanilla transformer training on long contexts. This is achieved through I/O-aware optimizations like blocking/tiling and rematerialization, significantly improving memory efficiency. While this reduces the O ⁡ ( n 2 ) O(n^{2}) 3 3
3
n n denotes the context length – the number of input tokens. HBM (High-Bandwidth Memory) requirements of accelerators (GPUs/TPUs), enabling training on thousands of tokens, the computational cost per step remains O ⁡ ( n 2 CLOSE O(n^{2} ) (see Figure  1 ), and this remains a barrier to further scaling the context length.
Approximate softmax attention via sparsification.
Another line of work tries to approximate softmax attention and avoid n × n n\times n attention matrix computation by focusing on a smaller set of pairs of query and key vectors. Techniques include utilizing locality/positional information ( Child et al., 2019 ; Beltagy et al., 2020 ; Xiao et al., 2023 ; Zaheer et al., 2020 ; Roy et al., 2021 ; Ding et al., 2023 ) , hashing/bucketing  ( Kitaev et al., 2020 ; Sun et al., 2021 ; Han et al., 2023 ) , low-rank projection  ( Wang et al., 2020 ) , or other sparsification methods. In these cases, there is usually some trade-off between model quality and sparsity, i.e., denser attentions improve quality but decrease speed. Hence, an efficient high-quality n × n n\times n attention mechanism may potentially improve on these sparsification-based techniques.
Efficient n × n n\times n attention by kernel-based methods.
The kernel-based view of attention was taken by a series of earlier works ( Tsai et al., 2019 ; Katharopoulos et al., 2020 ; Choromanski et al., 2020 ; Peng et al., 2021 ) .
In particular, let { 𝐪 i ∈ ℝ h } i ∈ [ n ] , { 𝐤 i ∈ ℝ h } i ∈ [ n ] , { 𝐯 i ∈ ℝ h } i ∈ [ n ] \{\mathbf{q}_{i}\in\mathbb{R}^{h}\}_{i\in[n]},\{\mathbf{k}_{i}\in\mathbb{R}^{h}\}_{i\in[n]},\{\mathbf{v}_{i}\in\mathbb{R}^{h}\}_{i\in[n]} be sets of query , key and value vectors respectively, the output of the attention mechanism for query 𝐪 i \mathbf{q}_{i} is computed as
Attn ​ ( 𝐪 i , { 𝐤 j } , { 𝐯 j } ) = ∑ j ∈ [ n ] σ ⁡ ( 𝐪 i , 𝐤 j ) ∑ j ′ ∈ [ n ] σ ⁡ ( 𝐪 i , 𝐤 j ′ ) ⋅ 𝐯 j ⊤ . \textsf{Attn}(\mathbf{q}_{i},\{\mathbf{k}_{j}\},\{\mathbf{v}_{j}\})=\sum_{j\in[n]}\frac{\sigma(\mathbf{q}_{i},\mathbf{k}_{j})}{\sum_{j^{\prime}\in[n]}\sigma(\mathbf{q}_{i},\mathbf{k}_{j^{\prime}})}\cdot\mathbf{v}_{j}^{\top}.
When the similarity kernel function σ ⁡ ( 𝐱 , 𝐲 ) := exp ⁡ ( ⟨ 𝐱 , 𝐲 ⟩ ) \sigma({\mathbf{x}},\mathbf{y}):=\exp(\langle{\mathbf{x}},\mathbf{y}\rangle) , the above attention is exactly the softmax attention 4 4
4
In standard softmax attention, σ ⁡ ( 𝐱 , 𝐲 ) := exp ⁡ ( ⟨ 𝐱 , 𝐲 ⟩ / h ) \sigma({\mathbf{x}},\mathbf{y}):=\exp(\langle{\mathbf{x}},\mathbf{y}\rangle/\sqrt{h}) . We omit h \sqrt{h} here for simplicity of the presentation. .
If there exists a feature map ϕ \phi such that σ ⁡ ( 𝐱 , 𝐲 ) ≡ ⟨ ϕ ⁡ ( 𝐱 ) , ϕ ⁡ ( 𝐲 ) ⟩ \sigma({\mathbf{x}},\mathbf{y})\equiv\langle\phi({\mathbf{x}}),\phi(\mathbf{y})\rangle ,
the attention output for query 𝐪 i \mathbf{q}_{i} can be rewritten as:
Attn ​ ( 𝐪 i , { 𝐤 j } , { 𝐯 j } ) \displaystyle\textsf{Attn}(\mathbf{q}_{i},\{\mathbf{k}_{j}\},\{\mathbf{v}_{j}\})
= ∑ j ∈ [ n ] ϕ ​ ( 𝐪 i ) ⊤ ⋅ ϕ ⁡ ( 𝐤 j ) ∑ j ′ ∈ [ n ] ϕ ​ ( 𝐪 i ) ⊤ ⋅ ϕ ⁡ ( 𝐤 j ′ ) ⋅ 𝐯 j ⊤ \displaystyle=\sum_{j\in[n]}\frac{\phi(\mathbf{q}_{i})^{\top}\cdot\phi(\mathbf{k}_{j})}{\sum_{j^{\prime}\in[n]}\phi(\mathbf{q}_{i})^{\top}\cdot\phi(\mathbf{k}_{j^{\prime}})}\cdot\mathbf{v}_{j}^{\top}
= ϕ ​ ( 𝐪 i ) ⊤ ⋅ ∑ j ∈ [ n ] ϕ ⁡ ( 𝐤 j ) ⋅ 𝐯 j ⊤ ϕ ​ ( 𝐪 i ) ⊤ ⋅ ∑ j ′ ∈ [ n ] ϕ ⁡ ( 𝐤 j ′ ) . \displaystyle=\frac{\phi(\mathbf{q}_{i})^{\top}\cdot\sum_{j\in[n]}\phi(\mathbf{k}_{j})\cdot\mathbf{v}_{j}^{\top}}{\phi(\mathbf{q}_{i})^{\top}\cdot\sum_{j^{\prime}\in[n]}\phi(\mathbf{k}_{j^{\prime}})}.
If ϕ ⁡ ( ⋅ ) \phi(\cdot) has a finite dimension h ′ h^{\prime} , one can first compute ∑ j ′ ∈ [ n ] ϕ ⁡ ( 𝐤 j ′ ) \sum_{j^{\prime}\in[n]}\phi(\mathbf{k}_{j^{\prime}}) and ∑ j ∈ [ n ] ϕ ⁡ ( 𝐤 j ) ⋅ 𝐯 j ⊤ \sum_{j\in[n]}\phi(\mathbf{k}_{j})\cdot\mathbf{v}_{j}^{\top} in O ⁡ ( n ​ h ​ h ′ ) O(nhh^{\prime}) time, and then compute Attn ​ ( 𝐪 i , { 𝐤 j } , { 𝐯 j } ) \textsf{Attn}(\mathbf{q}_{i},\{\mathbf{k}_{j}\},\{\mathbf{v}_{j}\}) for all i ∈ [ n ] i\in[n] in another O ⁡ ( n ​ h ​ h ′ ) O(nhh^{\prime}) time, which is linear in the context length n n .
Most of existing works such as  ( Katharopoulos et al., 2020 ; Bolya et al., 2022 ; Tsai et al., 2019 ; Babiloni et al., 2023 ; Yang et al., 2023 ; Kasai et al., 2021 ) only considers similarity functions σ ⁡ ( 𝐱 , 𝐲 ) \sigma({\mathbf{x}},\mathbf{y}) with low dimensional feature mapping (e.g., σ ⁡ ( 𝐱 , 𝐲 ) = ⟨ 𝐱 , 𝐲 ⟩ \sigma({\mathbf{x}},\mathbf{y})=\langle{\mathbf{x}},\mathbf{y}\rangle , ⟨ 𝐱 , 𝐲 ⟩ 2 \langle{\mathbf{x}},\mathbf{y}\rangle^{2} , ⟨ elu ⁡ ( 𝐱 ) + 𝟏 , elu ⁡ ( 𝐲 ) + 𝟏 ⟩ \langle\mathrm{elu}({\mathbf{x}})+\mathbf{1},\mathrm{elu}(\mathbf{y})+\mathbf{1}\rangle , etc.).
Hua et al. (2022) proposed to use a mixed strategy based on the positions of the tokens: If positions i , j ∈ [ n ] i,j\in[n] are close enough, they use σ ⁡ ( 𝐪 i , 𝐤 j ) = relu 2 ​ ( ⟨ 𝐪 i , 𝐤 j ⟩ ) \sigma(\mathbf{q}_{i},\mathbf{k}_{j})=\mathrm{relu}^{2}(\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle) . Otherwise, they use σ ⁡ ( 𝐪 i , 𝐤 j ) = ⟨ 𝐪 i , 𝐤 j ⟩ \sigma(\mathbf{q}_{i},\mathbf{k}_{j})=\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle , which again has a low dimensional feature mapping.
These simple similarity kernel functions σ ⁡ ( ⋅ ) \sigma(\cdot) either suffer from some loss of model quality  ( Katharopoulos et al., 2020 ) or require additional tweaks of network structures (e.g., significantly increasing the number of attention layers  ( Hua et al., 2022 ) , introducing decay factors for earlier tokens  ( Yang et al., 2023 ) ) to achieve comparable model quality as softmax attention.
Some other previous works try to approximate the regular softmax attention via approximate feature mappings for the exponential similarity function.
Random Feature Attention  ( Peng et al., 2021 ) uses random Fourier features to produce an approximate feature mapping but without provable approximation guarantees.
Performer ( Choromanski et al., 2020 ) provides a low dimensional approximate non-negative feature mapping ϕ ′ ​ ( ⋅ ) \phi^{\prime}(\cdot) via positive orthogonal random features.
It has provable approximation to the pairwise similarities, i.e., the maximum error
max i , j ∈ [ n ] ⁡ | ⟨ ϕ ′ ​ ( 𝐪 i ) , ϕ ′ ​ ( 𝐤 j ) ⟩ − exp ⁡ ( ⟨ 𝐪 i , 𝐤 j ⟩ ) | \max_{i,j\in[n]}\left|\langle\phi^{\prime}(\mathbf{q}_{i}),\phi^{\prime}(\mathbf{k}_{j})\rangle-\exp(\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle)\right|
is small.
However, the dimension of their feature mapping has to grow exponentially in ‖ 𝐪 i ‖ 2 2 \|\mathbf{q}_{i}\|_{2}^{2} and ‖ 𝐤 j ‖ 2 2 \|\mathbf{k}_{j}\|_{2}^{2} to have a small error. In other words, consider a single query 𝐪 i \mathbf{q}_{i} and two keys 𝐤 j \mathbf{k}_{j} and 𝐤 j ′ \mathbf{k}_{j^{\prime}} such that all ‖ 𝐪 i ‖ 2 , ‖ 𝐤 j ‖ 2 , ‖ 𝐤 j ′ ‖ 2 ≤ R \|\mathbf{q}_{i}\|_{2},\|\mathbf{k}_{j}\|_{2},\|\mathbf{k}_{j^{\prime}}\|_{2}\leq R , then exp ⁡ ( ⟨ 𝐪 i , 𝐤 j ⟩ ) / exp ⁡ ( ⟨ 𝐪 i , 𝐤 j ′ ⟩ ) ≤ exp ⁡ ( 2 ​ R 2 ) \exp(\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle)/\exp(\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle)\leq\exp(2R^{2}) . Thus, the maximum relative probability masses that can be assigned while guaranteeing the approximation factor is limited by the dimension of the feature mapping used.
In fact, a recent work  ( Alman & Song, 2023 ) implies that it is actually impossible to get above approximation for pairwise exponential similarity under Strong Exponential Time Hypothesis (SETH  ( Impagliazzo et al., 2001 ) ) when the query and key vectors have large entries. Furthermore, it was observed empirically  ( Choromanski et al., 2020 ; Hua et al., 2022 ) (also see Figure  2 ) that there is a clear model quality drop in comparison with the exact softmax attention.
Given barriers above, a natural question arises: Does there exist a similarity kernel function that achieves similar model quality as softmax attention while also admitting proper approximation by a low-dimensional feature mapping?
1.1 Our Contributions
Polynomial similarity kernel function of high degree.
To tackle the first part of the above question, we explore the power of the polynomial kernel function σ ⁡ ( 𝐱 , 𝐲 ) = ⟨ 𝐱 , 𝐲 ⟩ p \sigma({\mathbf{x}},\mathbf{y})=\langle{\mathbf{x}},\mathbf{y}\rangle^{p} for large even degrees p ≥ 4 p\geq 4 empirically for language modelling tasks.
In particular, we look at the standard GPT-2  ( Radford et al., 2019 ) architecture (from the small size to the large size) and the strongest known Transformer recipe (a.k.a. Transformer++) which is a common baseline model studied in many previous works as well  ( Hua et al., 2022 ; Gu & Dao, 2023 ; Yang et al., 2023 ) .
We compare the models with vanilla softmax attention to the models that simply replace the attention mechanism with degree- p p polynomial attention.
We consider context lengths ranging from 512 to 32k.
As shown in Figure  2 and our other empirical studies (see Section  4 and Appendix), for all synthetic tasks (including tasks for measuring content aware reasoning and memorization capabilities, see Appendix  F ), autoregressive pre-training metrics (perplexity) and few-shot evaluations that we studied, the models with degree- p p polynomial attention ( p ≥ 4 p\geq 4 ) achieve comparable performance as the models with the vanilla softmax attention.
In addition, we discuss the behavioral similarities between softmax attention and polynomial attention in Section   2.1 to provide more intuitions why they had similar empirical outcomes.
Approximate feature mapping for polynomial kernel.
Unlike exponential kernel whose exact feature mapping has infinite dimension, the feature mapping of degree- p p polynomial kernel over ℝ h \mathbb{R}^{h} has a finite feature mapping of dimension h p h^{p} (see e.g.,  ( Avron et al., 2014 ) ).
In practice, the head size h h is usually 64 64 , 128 128 or even 256 256   ( Chowdhery et al., 2023 ) .
Therefore, computing the exact feature mapping for p ≥ 4 p\geq 4 is still expensive.
To address this issue, we apply the sketching technique from the numerical linear algebra literature to compute a low-dimensional approximate feature mapping ϕ ′ \phi^{\prime} such that ⟨ ϕ ′ ​ ( 𝐱 ) , ϕ ′ ​ ( 𝐲 ) ⟩ ≈ ⟨ 𝐱 , 𝐲 ⟩ p \langle\phi^{\prime}({\mathbf{x}}),\phi^{\prime}(\mathbf{y})\rangle\approx\langle{\mathbf{x}},\mathbf{y}\rangle^{p} . Sketching polynomial kernels  ( Avron et al., 2014 ; Ahle et al., 2020 ; Song et al., 2021 ; Meister et al., 2019 ) has been extensively studied in the literature, and the techniques are used in many applications such as kernel regression  ( Song et al., 2021 ) , kernel PCA  ( Avron et al., 2014 ) , evaluating element-wise matrix functions  ( Han et al., 2020 ) , and etc.
However, though ⟨ 𝐱 , 𝐲 ⟩ p \langle{\mathbf{x}},\mathbf{y}\rangle^{p} is guaranteed to be non-negative for even integer p p , none of the approximate feature mappings provided by previous work guarantees ⟨ ϕ ′ ​ ( 𝐱 ) , ϕ ′ ​ ( 𝐲 ) ⟩ ≥ 0 \langle\phi^{\prime}({\mathbf{x}}),\phi^{\prime}(\mathbf{y})\rangle\geq 0 .
This is undesired in practice since the original normalized attention weights ⟨ 𝐪 i , 𝐤 1 ⟩ p ∑ j ∈ [ n ] ⟨ 𝐪 i , 𝐤 j ⟩ p , ⟨ 𝐪 i , 𝐤 2 ⟩ p ∑ j ∈ [ n ] ⟨ 𝐪 i , 𝐤 j ⟩ p , ⋯ , ⟨ 𝐪 i , 𝐤 n ⟩ p ∑ j ∈ [ n ] ⟨ 𝐪 i , 𝐤 j ⟩ p \frac{\langle\mathbf{q}_{i},\mathbf{k}_{1}\rangle^{p}}{\sum_{j\in[n]}\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle^{p}},\frac{\langle\mathbf{q}_{i},\mathbf{k}_{2}\rangle^{p}}{\sum_{j\in[n]}\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle^{p}},\cdots,\frac{\langle\mathbf{q}_{i},\mathbf{k}_{n}\rangle^{p}}{\sum_{j\in[n]}\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle^{p}} naturally represent a probability distribution, but the property does not hold when there exists some negative attention weight ⟨ ϕ ′ ​ ( 𝐪 i ) , ϕ ′ ​ ( 𝐤 j ) ⟩ \langle\phi^{\prime}(\mathbf{q}_{i}),\phi^{\prime}(\mathbf{k}_{j})\rangle .
More importantly, previous work  ( Choromanski et al., 2020 ; Katharopoulos et al., 2020 ) found that negative attention weights make the training process unstable, potentially causing non-convergence.
To address this issue, we open the construction of  ( Ahle et al., 2020 ) and develop an approximate feature mapping with desired non-negativity property.
Theorem 1.1 .
Let p ≥ 2 p\geq 2 be an even integer, ε ∈ ( 0 , 0.5 ) \varepsilon\in(0,0.5) be an error parameter. Let h h be the dimension of the vectors to be mapped. There is a randomized feature mapping ϕ ′ : ℝ h → ℝ r 2 \phi^{\prime}:\mathbb{R}^{h}\rightarrow\mathbb{R}^{r^{2}} for r = Θ ⁡ ( p ​ ε − 2 ​ log ⁡ 1 / δ ) r=\Theta(p\varepsilon^{-2}\log 1/\delta) , such that given any set of vectors { 𝐪 i ∈ ℝ h } i ∈ [ n ] , { 𝐤 j ∈ ℝ h } i ∈ [ n ] \{\mathbf{q}_{i}\in\mathbb{R}^{h}\}_{i\in[n]},\{\mathbf{k}_{j}\in\mathbb{R}^{h}\}_{i\in[n]} :
1.
∀ i , j ∈ [ n ] , ⟨ ϕ ′ ​ ( 𝐪 i ) , ϕ ′ ​ ( 𝐤 j ) ⟩ ≥ 0 \forall i,j\in[n],\langle\phi^{\prime}(\mathbf{q}_{i}),\phi^{\prime}(\mathbf{k}_{j})\rangle\geq 0 .
2.
∑ i , j ​ | ⟨ ϕ ′ ​ ( 𝐪 i ) , ϕ ′ ​ ( 𝐤 j ) ⟩ − ⟨ 𝐪 i , 𝐤 j ⟩ p | 2 ≤ ε 2 ​ ∑ i , j ​ ‖ 𝐪 i ‖ 2 2 ​ p ​ ‖ 𝐤 j ‖ 2 2 ​ p \underset{i,j}{\sum}|\langle\phi^{\prime}(\mathbf{q}_{i}),\phi^{\prime}(\mathbf{k}_{j})\rangle-\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle^{p}|^{2}\leq\varepsilon^{2}\underset{i,j}{\sum}\|\mathbf{q}_{i}\|_{2}^{2p}\|\mathbf{k}_{j}\|_{2}^{2p} holds with probability 1 − δ 1-\delta .
3.
Computing ϕ ′ ​ ( 𝐱 ) \phi^{\prime}({\mathbf{x}}) only requires p / 2 p/2 matrix-vector multiplications of matrix size h × r h\times r , ( p / 2 − 2 ) (p/2-2) matrix-vector multiplications of matrix size r × r r\times r , ( p / 2 − 1 ) (p/2-1) Hadamard products of r r -dimensional vectors, and 1 1 self-Kronecker product of an r r -dimensional vector.
The first property above is the desired non-negativity property that we discussed earlier.
We achieve this property by providing a “self-tensoring” technique stated in Theorem  2.4 .
The second property states our error bound.
Unlike the approximation guarantee of  ( Choromanski et al., 2020 ) , though our error bound is still in terms of ℓ 2 \ell_{2} norms query and key vectors, it allows a larger ratio between attention weights due to the difference between exponential kernel and polynomial kernel (See more discussions in Appendix  B ).
The third property implies that the computation of ϕ ′ ​ ( ⋅ ) \phi^{\prime}(\cdot) only requires a small number of standard matrix/vector operations which can be implemented to run quickly on accelerators (GPUs/TPUs).
Inspired by the literature of learned sketches  ( Hsu et al., 2019 ; Aamand et al., 2019 ) , we also propose a heuristic which replaces each random projection matrix used in ϕ ′ ​ ( ⋅ ) \phi^{\prime}(\cdot) constructed in Theorem  1.1 with a comparable size learnable multi-layer dense network.
Since each random matrix used in ϕ ′ ​ ( ⋅ ) \phi^{\prime}(\cdot) has size only h × r h\times r or r × r r\times r , the number of parameters that we add to the model is negligible in comparison with the model size.
We observe significant model quality improvements (see Figure  2 ) by learning the sketches through training instead of using randomly sampled sketches.
Block-based lower triangular multiplication for handling causal masks.
Another bottleneck in applying attention linearization techniques in training transformer models with causal masking on long contexts is to handle a huge number of sequential gradients update due to RNN-style sequential state updates  ( Hua et al., 2022 ) .
When causal masking is applied, the attention between the query 𝐪 i \mathbf{q}_{i} and the key 𝐤 j \mathbf{k}_{j} is masked out when j > i j>i (i.e., the j j -th token appears later).
More precisely, Attn ​ ( 𝐪 i , { 𝐤 j } , { 𝐯 j } ) = \textsf{Attn}(\mathbf{q}_{i},\{\mathbf{k}_{j}\},\{\mathbf{v}_{j}\})=
∑ j ∈ [ i ] σ ⁡ ( 𝐪 i , 𝐤 j ) ∑ j ′ ∈ [ i ] σ ⁡ ( 𝐪 i , 𝐤 j ′ ) ⋅ 𝐯 j ⊤ = ϕ ​ ( 𝐪 i ) ⊤ ⋅ ∑ j ∈ [ i ] ϕ ⁡ ( 𝐤 j ) ⋅ 𝐯 j ⊤ ϕ ​ ( 𝐪 i ) ⊤ ⋅ ∑ j ′ ∈ [ i ] ϕ ⁡ ( 𝐤 j ′ ) . \displaystyle\sum_{j\in[i]}\frac{\sigma(\mathbf{q}_{i},\mathbf{k}_{j})}{\sum_{j^{\prime}\in[i]}\sigma(\mathbf{q}_{i},\mathbf{k}_{j^{\prime}})}\cdot\mathbf{v}_{j}^{\top}=\frac{\phi(\mathbf{q}_{i})^{\top}\cdot\sum_{j\in[i]}\phi(\mathbf{k}_{j})\cdot\mathbf{v}_{j}^{\top}}{\phi(\mathbf{q}_{i})^{\top}\cdot\sum_{j^{\prime}\in[i]}\phi(\mathbf{k}_{j^{\prime}})}.
During the training, to compute the output of the attention mechanism in time linear in context length, one has to compute the prefix sums ∑ j ∈ [ i ] ϕ ⁡ ( 𝐤 j ) ⋅ 𝐯 j 𝖳 \sum_{j\in[i]}\phi(\mathbf{k}_{j})\cdot\mathbf{v}_{j}^{\mathsf{T}} for all i i and then multiply the i i -th prefix sum with the corresponding vector ϕ ​ ( 𝐪 i ) 𝖳 \phi(\mathbf{q}_{i})^{\mathsf{T}} . This RNN-style sequential state updates make the training process fail in fully utilizing the parallelism strength of modern accelerators.
To resolve above issue, we propose a general block-based approach to compute lt                 ​ ( 𝐀 ⋅ 𝐁 𝖳 ) ⋅ 𝐂 \textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\mathbf{A}\cdot\mathbf{B}^{\mathsf{T}})\cdot\mathbf{C} 5 5
5
lt                 ​ ( 𝐌 ) \textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\mathbf{M}) denotes the matrix obtained by only keeping the lower triangular entries of 𝐌 \mathbf{M} and zeroing the rest of the entries. for arbitrary matrices 𝐀 , 𝐁 , 𝐂 \mathbf{A},\mathbf{B},\mathbf{C} without materializing 𝐀 ⋅ 𝐁 𝖳 \mathbf{A}\cdot\mathbf{B}^{\mathsf{T}} , and it only requires a small number of prefix updates.
By working more carefully with our block-based approach, we observe that instead of using the approximate polynomial attention weight via approximate feature mapping, we are able to compute the exact polynomial attention weight between 𝐪 i \mathbf{q}_{i} and 𝐤 j \mathbf{k}_{j} if the i i -th token and the j j -th token are close in position.
After applying exact polynomial attention weight for local tokens, we see improvements in model qualities (see Figure  2 , Section  4 and other empirical results in Appendix).
Empirical studies.
We empirically evaluate all our approaches.
The models equipped with high degree polynomial attention and sketched polynomial attention achieve comparable or better quality on all our evaluation metrics in comparison with models equipped with vanilla softmax attention, and achieve significantly better quality than models with approximate softmax attention provided by Performer  ( Choromanski et al., 2020 ) .
For GPT-2 style small size models, the models with sketched polynomial attention achieve 2x speedup in comparison with FlashAttention  ( Dao et al., 2022 ; Dao, 2023 ) of the fastest configuration for 32k context length.
Notice that we achieve such speed-up without applying any advanced I/O aware optimization techniques.
We believe that our running time can be further reduced by optimizing the implementation in a more careful manner.
1.2 Other Notation
[ n ] [n] denotes the set { 1 , 2 , 3 , ⋯ , n } \{1,2,3,\cdots,n\} .
Given a matrix 𝐌 ∈ ℝ n × m \mathbf{M}\in\mathbb{R}^{n\times m} , we use 𝐦 i ∈ ℝ m \mathbf{m}_{i}\in\mathbb{R}^{m} to denote the i i -th row of 𝐌 \mathbf{M} .
We also abuse the notation to use 𝐌 \mathbf{M} to indicate the set of vectors { 𝐦 1 , 𝐦 2 , ⋯ , 𝐦 n } \{\mathbf{m}_{1},\mathbf{m}_{2},\cdots,\mathbf{m}_{n}\} .
We use 𝐌 i , j \mathbf{M}_{i,j} to denote the entry at the i i -th row and j j -th column of 𝐌 \mathbf{M} .
We use 𝐌 p \mathbf{M}^{p} to indicate raising each entry of 𝐌 \mathbf{M} to the power p p .
Let f : ℝ m → ℝ k f:\mathbb{R}^{m}\rightarrow\mathbb{R}^{k} be an arbitrary function over vectors, we use f ⁡ ( 𝐌 ) ∈ ℝ n × k f(\mathbf{M})\in\mathbb{R}^{n\times k} to denote the matrix obtained by replacing the i i -th row of 𝐌 \mathbf{M} with f ⁡ ( 𝐦 i ) f(\mathbf{m}_{i}) .
‖ 𝐱 ‖ 2 \|{\mathbf{x}}\|_{2} denotes the ℓ 2 \ell_{2} norm of 𝐱 {\mathbf{x}} , i.e., ⟨ 𝐱 , 𝐱 ⟩ \sqrt{\langle{\mathbf{x}},{\mathbf{x}}\rangle} .
‖ 𝐌 ‖ 𝖥 \|\mathbf{M}\|_{\mathsf{F}} denotes the Frobenius norm of 𝐌 \mathbf{M} , i.e., ∑ i , j 𝐌 i , j 2 \sqrt{\sum_{i,j}\mathbf{M}_{i,j}^{2}} .
Given vectors 𝐚 = ( a 1 , a 2 , ⋯ , a m ) \mathbf{a}=(a_{1},a_{2},\cdots,a_{m}) and 𝐛 = ( b 1 , b 2 , ⋯ , b m ) \mathbf{b}=(b_{1},b_{2},\cdots,b_{m}) , 𝐚 ∗ 𝐛 = ( a 1 ​ b 1 , a 2 ​ b 2 , ⋯ , a m ​ b m ) \mathbf{a}*\mathbf{b}=(a_{1}b_{1},a_{2}b_{2},\cdots,a_{m}b_{m}) denotes the entrywise product (Hadamard product), and 𝐚 ⊗ 𝐛 = ( a 1 ​ b 1 , a 1 ​ b 2 , ⋯ , a 1 ​ b m , a 2 ​ b 1 , a 2 ​ b 2 , ⋯ , a 2 ​ b m , ⋯ , a m ​ b m ) \mathbf{a}\otimes\mathbf{b}=(a_{1}b_{1},a_{1}b_{2},\cdots,a_{1}b_{m},a_{2}b_{1},a_{2}b_{2},\cdots,a_{2}b_{m},\cdots,a_{m}b_{m}) denotes the Kronecker product.
diag ⁡ ( 𝐚 ) \operatorname{diag}(\mathbf{a}) denotes a diagonal matrix where the i i -th diagnoal entry is a i a_{i} .
𝐀 ∗ 𝐁 \mathbf{A}*\mathbf{B} denotes the entrywise product between matrices 𝐀 \mathbf{A} and 𝐁 \mathbf{B} .
We define “self-tensoring” 𝐚 ⊗ p := 𝐚 ⊗ 𝐚 ⊗ ( p − 1 ) ∈ ℝ m p \mathbf{a}^{\otimes p}:=\mathbf{a}\otimes\mathbf{a}^{\otimes(p-1)}\in\mathbb{R}^{m^{p}} where 𝐚 ⊗ 1 := 𝐚 \mathbf{a}^{\otimes 1}:=\mathbf{a} .
𝐀 ⊗ p \mathbf{A}^{\otimes p} indicates replacing each row 𝐚 i \mathbf{a}_{i} of 𝐀 \mathbf{A} with 𝐚 i ⊗ p \mathbf{a}_{i}^{\otimes p} .
lt                 ​ ( 𝐌 ) \textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\mathbf{M}) denotes the matrix obtained by only keeping the lower-triangular entries of 𝐌 \mathbf{M} and zeroing the remaining.
𝟏 m ∈ ℝ m \mathbf{1}_{m}\in\mathbb{R}^{m} denotes an all-one vector.
Figure 2 : Pre-training metric (perplexities). Lower is better. GPT-2 small style models with various attention mechanisms are trained on PG-19 and Wiki-40B datasets at different context lengths up to 32k.
Each batch contains 1M tokens in total.
Polynomial attention with p ≥ 4 p\geq 4 has comparable model quality as softmax attention but OOM’ed when context length >8k.
Polysketch attention (equipped with learned sketches (Section  2.3 ) + local exact polynomial attention (Section  3.2 )) consistently outperforms all other mechanisms.
The parameter r r denotes the sketch size (see formal definition in Section  2.2 ). See Tables  2 and 3 in the Appendix for a full list of perplexity values.
2 Polynomial Attention and Approximation
We discuss the polynomial attention in more detail in Section 2.1 and introduce the sketching techniques (Section 2.2 , 2.3 ) for efficiently approximating the polynomial attention.
We ignore causal masking in this section, and present how to efficiently handle causal masking in Section  3 .
2.1 Softmax versus Normalized Polynomial
Let us revisit the softmax attention.
Given sets of query, key vectors 𝐐 = { 𝐪 i } i ∈ [ n ] , 𝐊 = { 𝐤 i } i ∈ [ n ] ⊂ ℝ h \mathbf{Q}=\{\mathbf{q}_{i}\}_{i\in[n]},\mathbf{K}=\{\mathbf{k}_{i}\}_{i\in[n]}\subset\mathbb{R}^{h} , and scaling parameter β > 0 \beta>0 , bias parameter α ∈ ℝ \alpha\in\mathbb{R} , the normalized softmax attention weight between 𝐪 i \mathbf{q}_{i} and 𝐤 j \mathbf{k}_{j} is:
𝐀 i , j = exp ⁡ ( ⟨ 𝐪 i , 𝐤 j ⟩ / β − α ) ∑ j ′ ∈ [ n ] exp ⁡ ( ⟨ 𝐪 i , 𝐤 j ′ ⟩ / β − α ) . \displaystyle\mathbf{A}_{i,j}=\frac{\exp\left(\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle/\beta-\alpha\right)}{\sum_{j^{\prime}\in[n]}\exp\left(\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle/\beta-\alpha\right)}.
Note 𝐀 i , j \mathbf{A}_{i,j} is invariant in α \alpha .
In practice, α \alpha is usually chosen to be max j ′ ∈ [ n ] ⁡ ⟨ 𝐪 i , 𝐤 j ′ ⟩ / β \max_{j^{\prime}\in[n]}\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle/\beta to make the computation of both numerator and denominator numerically stable.
β \beta is a smoothness factor.
When β → ∞ \beta\rightarrow\infty , then 𝐀 i , j → 1 / n \mathbf{A}_{i,j}\rightarrow 1/n , i.e., the i i -th row of 𝐀 \mathbf{A} indicates a uniform distribution over all j ∈ [ n ] j\in[n] .
When β → 0 \beta\rightarrow 0 , then 𝐀 i , j → { 0 ⟨ 𝐪 i , 𝐤 j ⟩ ≠ max j ′ ∈ [ n ] ⁡ ⟨ 𝐪 i , 𝐤 j ′ ⟩ 1 / a ⟨ 𝐪 i , 𝐤 j ⟩ = max j ′ ∈ [ n ] ⁡ ⟨ 𝐪 i , 𝐤 j ′ ⟩ \mathbf{A}_{i,j}\rightarrow\left\{\begin{array}[]{ll}0&\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle\not=\max_{j^{\prime}\in[n]}\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle\\
1~/~a&\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle=\max_{j^{\prime}\in[n]}\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle\end{array}\right. where a a is the number of j j satisfying ⟨ 𝐪 i , 𝐤 j ⟩ = max j ′ ∈ [ n ] ⁡ ⟨ 𝐪 i , 𝐤 j ′ ⟩ \langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle=\max_{j^{\prime}\in[n]}\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle , i.e., the i i -th row of 𝐀 \mathbf{A} indicates a uniform distribution only over j j that provides the maximum inner product.
The standard β \beta is chosen to be h \sqrt{h}   ( Vaswani et al., 2017 ) .
Interestingly, normalized polynomial function has a similar behavior of the interpolation nature between the uniform distribution and the argmax distribution discussed above.
In particular, let p p be an even integer and consider the following normalized weight computed between 𝐪 i \mathbf{q}_{i} and 𝐤 j \mathbf{k}_{j} :
( ( ⟨ 𝐪 i , 𝐤 j ⟩ + α ) / β ) p ∑ j ′ ∈ [ n ] ( ( ⟨ 𝐪 i , 𝐤 j ′ ⟩ + α ) / β ) p . \displaystyle\frac{\left((\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle+\alpha)/\beta\right)^{p}}{\sum_{j^{\prime}\in[n]}\left((\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle+\alpha)/\beta\right)^{p}}.
(1)
It is clear the weight is invariant for different β \beta .
Choosing a proper β \beta can make both numerator and denominator fall in a reasonable range and make the computation numerically stable.
When α → ∞ \alpha\rightarrow\infty , the weight is close to 1 / n 1/n , i.e., these weights provide a uniform distribution.
When α ≥ − min j ′ ∈ [ n ] ⁡ ⟨ 𝐪 i , 𝐤 j ′ ⟩ \alpha\geq-\min_{j^{\prime}\in[n]}\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle and p → ∞ p\rightarrow\infty , the weight is close to 0 0 if ⟨ 𝐪 i , 𝐤 j ⟩ \langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle does not provide the maximum inner product, and the weight is close to 1 / a 1/a otherwise, where a a is the number of 𝐤 j \mathbf{k}_{j} that provides the maximum inner product.
Observe that if ⟨ 𝐪 i , 𝟏 h ⟩ = ⟨ 𝐤 j , 𝟏 h ⟩ = 0 \langle\mathbf{q}_{i},\mathbf{1}_{h}\rangle=\langle\mathbf{k}_{j},\mathbf{1}_{h}\rangle=0 for all i , j ∈ [ n ] i,j\in[n] , i.e., entries of 𝐪 i , 𝐤 j \mathbf{q}_{i},\mathbf{k}_{j} always have mean 0 0 , then we have ∀ i , j ∈ [ n ] , \forall i,j\in[n],
( ⟨ 𝐪 i , 𝐤 j ⟩ + α ) / β = ⟨ 𝐪 i ′ , 𝐤 j ′ ⟩ (\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle+\alpha)/\beta=\left\langle\mathbf{q}^{\prime}_{i},\mathbf{k}^{\prime}_{j}\right\rangle ,
where 𝐪 i ′ = 𝐪 i / β + α / ( β ​ h ) ⋅ 𝟏 h \mathbf{q}^{\prime}_{i}=\mathbf{q}_{i}/\sqrt{\beta}+\sqrt{\alpha/(\beta h)}\cdot\mathbf{1}_{h} , and 𝐤 j ′ = 𝐤 j / β + α / ( β ​ h ) ⋅ 𝟏 h \mathbf{k}^{\prime}_{j}=\mathbf{k}_{j}/\sqrt{\beta}+\sqrt{\alpha/(\beta h)}\cdot\mathbf{1}_{h} , i.e., 𝐪 i ′ \mathbf{q}^{\prime}_{i} and 𝐤 j ′ \mathbf{k}^{\prime}_{j} are obtained by applying the same rescaling and bias to 𝐪 i \mathbf{q}_{i} and 𝐤 j \mathbf{k}_{j} respectively.
Motivated by the above observation, we slightly tweak Equation  1 by applying an additional layer normalization 6 6
6
Layer normalization shifts the entries of the input vector to make them have mean 0 0 and learns a suitable bias during training.   ( Ba et al., 2016 ) to { 𝐪 i } , { 𝐤 j } \{\mathbf{q}_{i}\},\{\mathbf{k}_{j}\} , this gives the normalized degree- p p polynomial attention weight matrix 𝐀 ( p ) \mathbf{A}^{(p)} considered in this paper:
𝐀 i , j ( p ) = ⟨ 𝐪 i ′ , 𝐤 j ′ ⟩ p 1 + ∑ j ′ ∈ [ n ] ⟨ 𝐪 i ′ , 𝐤 j ′ ′ ⟩ p \displaystyle\mathbf{A}^{(p)}_{i,j}=\frac{\langle\mathbf{q}^{\prime}_{i},\mathbf{k}^{\prime}_{j}\rangle^{p}}{1+\sum_{j^{\prime}\in[n]}\langle\mathbf{q}^{\prime}_{i},\mathbf{k}^{\prime}_{j^{\prime}}\rangle^{p}}
where 𝐪 i ′ , 𝐤 j ′ \mathbf{q}^{\prime}_{i},\mathbf{k}^{\prime}_{j} are obtained by applying the layer normalization layer to 𝐪 i , 𝐤 j \mathbf{q}_{i},\mathbf{k}_{j} respectively.
Unlike softmax attention matrix, it is possible that the term ∑ j ′ ∈ [ n ] ⟨ 𝐪 i ′ , 𝐤 j ′ ′ ⟩ p \sum_{j^{\prime}\in[n]}\langle\mathbf{q}^{\prime}_{i},\mathbf{k}^{\prime}_{j^{\prime}}\rangle^{p} is (close to) 0 0 .
We add 1 1 to the denominator to avoid dividing by zero. Given value vectors 𝐕 = { 𝐯 i } i ∈ [ n ] ⊂ ℝ h \mathbf{V}=\{\mathbf{v}_{i}\}_{i\in[n]}\subset\mathbb{R}^{h} , the full degree- p p polynomial attention Attn ( p ) ​ ( 𝐐 , 𝐊 , 𝐕 ) = 𝐀 ( p ) ⋅ 𝐕 = 𝐃 − 1 ⋅ ( 𝐐 ′ ​ 𝐊 ′ ⊤ ) p ⋅ 𝐕 \textsf{Attn}^{(p)}(\mathbf{Q},\mathbf{K},\mathbf{V})=\mathbf{A}^{(p)}\cdot\mathbf{V}=\mathbf{D}^{-1}\cdot(\mathbf{Q}^{\prime}{\mathbf{K}^{\prime}}^{\top})^{p}\cdot\mathbf{V} , where 𝐃 = diag ⁡ ( 𝟏 n + ( 𝐐 ′ ​ 𝐊 ′ ⊤ ) p ​ 𝟏 n ) \mathbf{D}=\operatorname{diag}(\mathbf{1}_{n}+(\mathbf{Q}^{\prime}{\mathbf{K}^{\prime}}^{\top})^{p}\mathbf{1}_{n}) .
In the rest of the paper, we abuse notation between 𝐐 , 𝐊 \mathbf{Q},\mathbf{K} and 𝐐 ′ , 𝐊 ′ \mathbf{Q}^{\prime},\mathbf{K}^{\prime} , and only consider 𝐐 , 𝐊 \mathbf{Q},\mathbf{K} after layer normalization.
As presented in Figure  2 and other experiments in Section  4 and Appendix, the models with the degree- p p polynomial attention described above achieve comparable model quality as vanilla softmax attention on all metrics as long as p ≥ 4 p\geq 4 . To test the long range learning capabilities and in-context learning capabilities of attention mechanisms, we study the synthetic tasks of Selective Copying ( Gu & Dao, 2023 ) and Induction heads ( Olsson et al., 2022 ) .
The models with polynomial attention for p ≥ 4 p\geq 4 perform as well as models with softmax attention (see Appendix  F for more details).
2.2 Random Sketches for Polynomial Attention with Theoretical Gaurantees
To compute Attn ( p ) ​ ( 𝐐 , 𝐊 , 𝐕 ) \textsf{Attn}^{(p)}(\mathbf{Q},\mathbf{K},\mathbf{V}) , we only need to compute ( 𝐐𝐊 ⊤ ) p ⋅ 𝐕 (\mathbf{Q}\mathbf{K}^{\top})^{p}\cdot\mathbf{V} and ( 𝐐𝐊 ⊤ ) p ⋅ 𝟏 n (\mathbf{Q}\mathbf{K}^{\top})^{p}\cdot\mathbf{1}_{n} .
Let us only focus on computing ( 𝐐𝐊 ⊤ ) p ⋅ 𝐕 (\mathbf{Q}\mathbf{K}^{\top})^{p}\cdot\mathbf{V} since we can handle ( 𝐐𝐊 ⊤ ) p ⋅ 𝟏 n (\mathbf{Q}\mathbf{K}^{\top})^{p}\cdot\mathbf{1}_{n} in the same way.
Due to a well-known fact ∀ 𝐱 , 𝐲 , ⟨ 𝐱 , 𝐲 ⟩ p = ⟨ 𝐱 ⊗ p , 𝐲 ⊗ p ⟩ \forall{\mathbf{x}},\mathbf{y},\langle{\mathbf{x}},\mathbf{y}\rangle^{p}=\langle{\mathbf{x}}^{\otimes p},\mathbf{y}^{\otimes p}\rangle , we have ( 𝐐𝐊 ⊤ ) p ​ 𝐕 = 𝐐 ⊗ p ​ ( 𝐊 ⊗ p ) ⊤ ⋅ 𝐕 (\mathbf{Q}\mathbf{K}^{\top})^{p}\mathbf{V}=\mathbf{Q}^{\otimes p}(\mathbf{K}^{\otimes p})^{\top}\cdot\mathbf{V} .
If we reorder the computation and compute ( 𝐊 ⊗ p ) ⊤ ⋅ 𝐕 (\mathbf{K}^{\otimes p})^{\top}\cdot\mathbf{V} first, we are able to compute 𝐐 ⊗ p ⋅ ( 𝐊 ⊗ p ) ⊤ ⋅ 𝐕 \mathbf{Q}^{\otimes p}\cdot(\mathbf{K}^{\otimes p})^{\top}\cdot\mathbf{V} in O ⁡ ( n ​ h p + 1 ) O(nh^{p+1}) time which is linear in the context length n n .
However h p + 1 h^{p+1} dependence is still expensive as we explained in Section  1.1 .
Thus, we resort to approximating 𝐐 ⊗ p ​ ( 𝐊 ⊗ p ) ⊤ \mathbf{Q}^{\otimes p}(\mathbf{K}^{\otimes p})^{\top} using sketching techniques, which we formally describe ahead. We first state the definition of a sketch that has the “Approximate Matrix Multiplication (AMM)” guarantee.
Definition 2.1 (Approximate Matrix Multiplication  ( Woodruff et al., 2014 ) ) .
Given parameters n n , h h and p p , a randomized sketching matrix 𝐒 ∈ ℝ h p × r \mathbf{S}\in\mathbb{R}^{h^{p}\times r} has the ( ε , p ) (\varepsilon,p) -AMM property if given any two n × h n\times h matrices 𝐀 \mathbf{A} and 𝐁 \mathbf{B} , with probability ≥ 9 / 10 \geq 9/10 over the randomized sketching matrix 𝐒 \mathbf{S} , we have that
‖ ( 𝐀 ⊗ p ​ 𝐒 ) ​ ( 𝐁 ⊗ p ​ 𝐒 ) 𝖳 − 𝐀 ⊗ p ​ ( 𝐁 ⊗ p ) 𝖳 ‖ 𝖥 ≤ ε ​ ‖ 𝐀 ⊗ p ‖ 𝖥 ​ ‖ 𝐁 ⊗ p ‖ 𝖥 . \|(\mathbf{A}^{\otimes p}\mathbf{S})(\mathbf{B}^{\otimes p}\mathbf{S})^{\mathsf{T}}-\mathbf{A}^{\otimes p}(\mathbf{B}^{\otimes p})^{\mathsf{T}}\|_{\mathsf{F}}\leq\varepsilon\|\mathbf{A}^{\otimes p}\|_{\mathsf{F}}\|\mathbf{B}^{\otimes p}\|_{\mathsf{F}}.
The parameter r r above is referred to as the sketch size .
Two important properties of a sketching distribution are (i) the sketch size r r as a function of the accuracy parameter ε \varepsilon and (ii) the time required to compute 𝐀 ⊗ p ​ 𝐒 \mathbf{A}^{\otimes p}\mathbf{S} given an arbitrary matrix 𝐀 \mathbf{A} . Ideally, we want the matrix 𝐒 \mathbf{S} to have a structure such that 𝐀 ⊗ p ​ 𝐒 \mathbf{A}^{\otimes p}\mathbf{S} can be computed without realizing the large matrix 𝐀 ⊗ p \mathbf{A}^{\otimes p} . Ahle et al. (2020) gave constructions of different sketches that have both the properties that the sketch size r r is small and the matrix 𝐀 ⊗ p ​ 𝐒 \mathbf{A}^{\otimes p}\mathbf{S} can be computed quickly. We describe the main properties of one of their sketches below and explain how to compute 𝐀 ⊗ p ​ 𝐒 \mathbf{A}^{\otimes p}\mathbf{S} .
Theorem 2.2 ( ( Ahle et al., 2020 ) ) .
Given p p and ε \varepsilon , there is a sketching matrix 𝐒 \mathbf{S} with r = Θ ⁡ ( p / ε 2 ) r=\Theta(p/\varepsilon^{2}) columns such that 𝐒 \mathbf{S} satisfies the ( ε , p ) (\varepsilon,p) -AMM property (Definition  2.1 ). Given an arbitrary vector 𝐚 ∈ ℝ h \mathbf{a}\in\mathbb{R}^{h} , computing ( 𝐚 ⊗ p ) ⊤ ​ 𝐒 (\mathbf{a}^{\otimes p})^{\top}\mathbf{S} only requires p p matrix-vector multiplications of matrix size h × r h\times r , ( p − 2 ) (p-2) matrix-vector multiplications of matrix size r × r r\times r , and ( p − 1 ) (p-1) Hadamard products of r r -dimensional vectors.
To compute 𝐀 ⊗ p ​ 𝐒 \mathbf{A}^{\otimes p}\mathbf{S} , we only need to compute ( 𝐚 i ⊗ p ) ⊤ ​ 𝐒 (\mathbf{a}_{i}^{\otimes p})^{\top}\mathbf{S} for each row 𝐚 i \mathbf{a}_{i} of 𝐀 \mathbf{A} . The number of matrix-vector multiplications and Hadamard products scales linearly in n n .
Let us focus on the construction of the sketch described in Theorem  2.2 .
We now explain how the sketch computation works for p = 2 p=2 and how it is extended to general values of p p that are powers of 2 2 .
Let 𝐆 1 ∈ ℝ h × r \mathbf{G}_{1}\in\mathbb{R}^{h\times r} and 𝐆 2 ∈ ℝ h × r \mathbf{G}_{2}\in\mathbb{R}^{h\times r} denote two independently sampled random Gaussian matrices, i.e., each entry is drawn indepenently from a standard Gaussian distribution.
Then the outcome of applying the sketch on 𝐀 ⊗ 2 \mathbf{A}^{\otimes 2} is 𝐀 ⊗ 2 ​ 𝐒 = 1 / r ⋅ [ ( 𝐀𝐆 1 ) ∗ ( 𝐀𝐆 2 ) ] \mathbf{A}^{\otimes 2}\mathbf{S}=\sqrt{1/r}\cdot[(\mathbf{A}\mathbf{G}_{1})*(\mathbf{A}\mathbf{G}_{2})] .
The construction extends to all p p that are powers of 2 2 in a recursive way. PolySketchWithNegativity ​ ( 𝐀 , r , p ) \textsc{PolySketchWithNegativity}(\mathbf{A},r,p) (Algorithm  1 ) shows how to compute 𝐀 ⊗ p ​ 𝐒 \mathbf{A}^{\otimes p}\mathbf{S} in general.
Algorithm 1 Polynomial Sketches
function PolySketchWithNegativity ( 𝐀 ∈ ℝ k × m , r , p ) (\mathbf{A}\in\mathbb{R}^{k\times m},r,p)
// Implementation of Theorem  2.2   ( Ahle et al., 2020 ) .
// The output computes 𝐀 ⊗ p ​ 𝐒 \mathbf{A}^{\otimes p}\mathbf{S} .
If p = 1 p=1 , return 𝐀 \mathbf{A}
𝐌 1 \mathbf{M}_{1} = PolySketchWithNegativity ( 𝐀 , r , p / 2 ) (\mathbf{A},r,p/2)
𝐌 2 \mathbf{M}_{2} = PolySketchWithNegativity ( 𝐀 , r , p / 2 ) (\mathbf{A},r,p/2)
Sample Gaussian matrices 𝐆 1 , 𝐆 2 \mathbf{G}_{1},\mathbf{G}_{2} , each of r r columns
Return 1 / r ⋅ [ ( 𝐌 1 ​ 𝐆 1 ) ∗ ( 𝐌 2 ​ 𝐆 2 ) ] ∈ ℝ k × r \sqrt{1/r}\cdot[(\mathbf{M}_{1}\mathbf{G}_{1})*(\mathbf{M}_{2}\mathbf{G}_{2})]\in\mathbb{R}^{k\times r}
end function
function PolySketchNonNegative ( 𝐀 ∈ ℝ k × m , r , p ) (\mathbf{A}\in\mathbb{R}^{k\times m},r,p)
// Our approach based on Theorem  2.4 .
// The output computes ϕ ′ ​ ( 𝐀 ) = ( 𝐀 ⊗ ( p / 2 ) ​ 𝐒 ) ⊗ 2 \phi^{\prime}(\mathbf{A})=(\mathbf{A}^{\otimes(p/2)}\mathbf{S})^{\otimes 2} where ϕ ′ ​ ( ⋅ ) \phi^{\prime}(\cdot) is the same mapping as mentioned in Theorem  1.1 .
𝐌 \mathbf{M} = PolySketchWithNegativity ( 𝐀 , r , p / 2 ) (\mathbf{A},r,p/2)
Return 𝐌 ⊗ 2 ∈ ℝ k × r 2 \mathbf{M}^{\otimes 2}\in\mathbb{R}^{k\times r^{2}} .
end function
The polynomial sketch described above can be used to approximate the matrix ( 𝐐𝐊 𝖳 ) p = 𝐐 ⊗ p ​ ( 𝐊 ⊗ p ) 𝖳 (\mathbf{Q}\mathbf{K}^{\mathsf{T}})^{p}=\mathbf{Q}^{\otimes p}(\mathbf{K}^{\otimes p})^{\mathsf{T}} with ( 𝐐 ⊗ p ​ 𝐒 ) ​ ( 𝐊 ⊗ p ​ 𝐒 ) 𝖳 (\mathbf{Q}^{\otimes p}\mathbf{S})(\mathbf{K}^{\otimes p}\mathbf{S})^{\mathsf{T}} .
However one issue is that they do not preserve nonnegativity: while for even p p , the entries of the matrix ( 𝐐𝐊 𝖳 ) p (\mathbf{Q}\mathbf{K}^{\mathsf{T}})^{p} are nonnegative, the entries of the matrix ( 𝐐 ⊗ p ​ 𝐒 ) ​ ( 𝐊 ⊗ p ​ 𝐒 ) 𝖳 (\mathbf{Q}^{\otimes p}\mathbf{S})(\mathbf{K}^{\otimes p}\mathbf{S})^{\mathsf{T}} can be negative.
This is not desired as discussed in Section  1.1 .
In the following, we propose a novel but simple approach to address this negativity issue.
Consider two arbitrary vectors 𝐚 , 𝐛 \mathbf{a},\mathbf{b} , we can see that the dot product ⟨ 𝐚 ⊗ 2 , 𝐛 ⊗ 2 ⟩ = ⟨ 𝐚 , 𝐛 ⟩ 2 ≥ 0 \langle\mathbf{a}^{\otimes 2},\mathbf{b}^{\otimes 2}\rangle=\langle\mathbf{a},\mathbf{b}\rangle^{2}\geq 0 . Thus, given matrices 𝐐 ⊗ ( p / 2 ) ​ 𝐒 \mathbf{Q}^{\otimes(p/2)}\mathbf{S} and 𝐊 ⊗ ( p / 2 ) ​ 𝐒 \mathbf{K}^{\otimes(p/2)}\mathbf{S} , consider the matrix ( 𝐐 ⊗ ( p / 2 ) ​ 𝐒 ) ⊗ 2 ​ ( ( 𝐊 ⊗ ( p / 2 ) ​ 𝐒 ) ⊗ 2 ) 𝖳 (\mathbf{Q}^{\otimes(p/2)}\mathbf{S})^{\otimes 2}((\mathbf{K}^{\otimes(p/2)}\mathbf{S})^{\otimes 2})^{\mathsf{T}} . Since all the entries of the matrix are of the form ⟨ 𝐚 ⊗ 2 , 𝐛 ⊗ 2 ⟩ \langle\mathbf{a}^{\otimes 2},\mathbf{b}^{\otimes 2}\rangle for some vectors 𝐚 \mathbf{a} , 𝐛 \mathbf{b} , all the entries of the matrix ( 𝐐 ⊗ ( p / 2 ) ​ 𝐒 ) ⊗ 2 ​ ( ( 𝐊 ⊗ ( p / 2 ) ​ 𝐒 ) ⊗ 2 ) 𝖳 (\mathbf{Q}^{\otimes(p/2)}\mathbf{S})^{\otimes 2}((\mathbf{K}^{\otimes(p/2)}\mathbf{S})^{\otimes 2})^{\mathsf{T}} are nonnegative as well. The “self-tensoring” trick ensures that all the entries in the approximate attention matrix are nonnegative at the cost of squaring the sketch size r r .
Although ( 𝐐 ⊗ ( p / 2 ) ​ 𝐒 ) ⊗ 2 ​ ( ( 𝐊 ⊗ ( p / 2 ) ​ 𝐒 ) ⊗ 2 ) 𝖳 (\mathbf{Q}^{\otimes(p/2)}\mathbf{S})^{\otimes 2}((\mathbf{K}^{\otimes(p/2)}\mathbf{S})^{\otimes 2})^{\mathsf{T}} guarantees non-negative property, it is not clear whether it is still a good approximation to ( 𝐐𝐊 ⊤ ) p (\mathbf{Q}\mathbf{K}^{\top})^{p} given that 𝐒 \mathbf{S} is a polynomial sketch for degree p / 2 p/2 .
One of our technical contributions is to provide a non-trivial analysis to show that it still provides a good approximation when the sketching matrix 𝐒 \mathbf{S} is constructed as in ( Ahle et al., 2020 ) .
The key is Theorem  2.4 which shows that a degree p / 2 p/2 polynomial sketch followed by “self-tensoring” gives a degree p p polynomial sketch.
To state Theorem  2.4 properly, we need to briefly introduce following concepts.
The ( ε , δ , t ) (\varepsilon,\delta,t) -JL moment property is defined as follows.
Given a scalar random variable 𝐗 \mathbf{X} and t ≥ 1 t\geq 1 , ‖ 𝐗 ‖ L t \|\mathbf{X}\|_{L^{t}} is defined to be 𝐄 [ | 𝐗 | t ] 1 / t \mathop{\bf E\/}[|\mathbf{X}|^{t}]^{1/t} . ∥ ⋅ ∥ L t \|\cdot\|_{L^{t}} defines a norm over random variables defined over the same sample space and in particular satisfies ‖ 𝐗 + 𝐘 ‖ L t ≤ ‖ 𝐗 ‖ L t + ‖ 𝐘 ‖ L t \|\mathbf{X}+\mathbf{Y}\|_{L^{t}}\leq\|\mathbf{X}\|_{L^{t}}+\|\mathbf{Y}\|_{L^{t}} .
Definition 2.3 (JL-moment property  ( Woodruff et al., 2014 ) ) .
Given ε , δ ≥ 0 , t ≥ 1 \varepsilon,\delta\geq 0,t\geq 1 , a random matrix 𝐒 m × r \mathbf{S}^{m\times r} has the ( ε , δ , t ) (\varepsilon,\delta,t) -JL moment property if for any 𝐱 ∈ ℝ m {\mathbf{x}}\in\mathbb{R}^{m} with ‖ 𝐱 ‖ 2 = 1 \|{\mathbf{x}}\|_{2}=1 ,
‖ ‖ 𝐱 𝖳 ​ 𝐒 ‖ 2 2 − 1 ‖ L t ≤ ε ⋅ δ 1 / t . \left\|\|{\mathbf{x}}^{\mathsf{T}}\mathbf{S}\|_{2}^{2}-1\right\|_{L^{t}}\leq\varepsilon\cdot\delta^{1/t}.
Theorem 2.4 .
Let 𝐒 ∈ ℝ h p / 2 × r \mathbf{S}\in\mathbb{R}^{h^{p/2}\times r} be a random sketch satisfying the ( ε , δ , t ) (\varepsilon,\delta,t) -JL moment and ( ε , δ , 2 ​ t ) (\varepsilon,\delta,2t) -JL moment properties for some even integer t t . Given matrices 𝐂 , 𝐃 \mathbf{C},\mathbf{D} with h p / 2 h^{p/2} columns,
‖ ( 𝐂𝐒 ) ⊗ 2 ​ ( ( 𝐃𝐒 ) ⊗ 2 ) 𝖳 − 𝐂 ⊗ 2 ​ ( 𝐃 ⊗ 2 ) 𝖳 ‖ 𝖥 ≤ 5 ​ ε ​ ‖ 𝐂 ⊗ 2 ‖ 𝖥 ​ ‖ 𝐃 ⊗ 2 ‖ 𝖥 \|(\mathbf{C}\mathbf{S})^{\otimes 2}((\mathbf{D}\mathbf{S})^{\otimes 2})^{\mathsf{T}}-\mathbf{C}^{\otimes 2}(\mathbf{D}^{\otimes 2})^{\mathsf{T}}\|_{\mathsf{F}}\leq\sqrt{5}\varepsilon\|\mathbf{C}^{\otimes 2}\|_{\mathsf{F}}\|\mathbf{D}^{\otimes 2}\|_{\mathsf{F}}
holds with probability ≥ 1 − δ \geq 1-\delta ,
Due to the page limit, we defer the proof to Appendix  C .
Proof of Theorem  1.1 .
Results from Section 4 of ( Ahle et al., 2020 ) implies that the polynomial sketch 𝐒 \mathbf{S} as mentioned in Theorem  2.2 for degree p / 2 p/2 with sketch size r = Θ ⁡ ( p / ε 2 ) r=\Theta(p/\varepsilon^{2}) satisfies the requirements of Theorem  2.4 .
By plugging 𝐐 ⊗ ( p / 2 ) \mathbf{Q}^{\otimes(p/2)} , 𝐊 ⊗ ( p / 2 ) \mathbf{K}^{\otimes(p/2)} into 𝐂 , 𝐃 \mathbf{C},\mathbf{D} of Theorem  2.4 respectively and scaling ε \varepsilon properly, we obtain ‖ ( 𝐐 ⊗ ( p / 2 ) ​ 𝐒 ) ⊗ 2 ​ ( ( 𝐊 ⊗ ( p / 2 ) ​ 𝐒 ) ⊗ 2 ) 𝖳 − ( 𝐐𝐊 ⊤ ) p ‖ 𝖥 ≤ ε ​ ‖ 𝐐 ⊗ p ‖ 𝖥 ​ ‖ 𝐊 ⊗ p ‖ 𝖥 \|(\mathbf{Q}^{\otimes(p/2)}\mathbf{S})^{\otimes 2}((\mathbf{K}^{\otimes(p/2)}\mathbf{S})^{\otimes 2})^{\mathsf{T}}-(\mathbf{Q}\mathbf{K}^{\top})^{p}\|_{\mathsf{F}}\leq\varepsilon\|\mathbf{Q}^{\otimes p}\|_{\mathsf{F}}\|\mathbf{K}^{\otimes p}\|_{\mathsf{F}} which concludes Theorem  1.1 , i.e., the approximate feature mapping ϕ ′ ​ ( 𝐱 ) = ( ( 𝐱 ⊗ ( p / 2 ) ) ⊤ ​ 𝐒 ) ⊗ 2 ∈ ℝ r 2 \phi^{\prime}({\mathbf{x}})=(({\mathbf{x}}^{\otimes(p/2)})^{\top}\mathbf{S})^{\otimes 2}\in\mathbb{R}^{r^{2}} and ϕ ′ ​ ( 𝐐 ) , ϕ ′ ​ ( 𝐊 ) \phi^{\prime}(\mathbf{Q}),\phi^{\prime}(\mathbf{K}) can be efficiently computed using PolySketchNonNegative ( ⋅ , r , p ) (\cdot,r,p) (see Algorithm  1 ).
Using ϕ ′ ​ ( ⋅ ) \phi^{\prime}(\cdot) ,
we get the following approximate polynomial attention Attn ~ ( p ) ​ ( 𝐐 , 𝐊 , 𝐕 ) = 𝐃 ~ − 1 ​ ϕ ′ ​ ( 𝐐 ) ​ ϕ ′ ​ ( 𝐊 ) ⊤ ​ 𝐕 \widetilde{\textsf{Attn}}^{(p)}(\mathbf{Q},\mathbf{K},\mathbf{V})=\tilde{\mathbf{D}}^{-1}\phi^{\prime}(\mathbf{Q})\phi^{\prime}(\mathbf{K})^{\top}\mathbf{V} , where 𝐃 ~ = diag ⁡ ( 𝟏 n + ϕ ′ ​ ( 𝐐 ) ​ ϕ ′ ​ ( 𝐊 ) ⊤ ​ 𝟏 n ) \tilde{\mathbf{D}}=\operatorname{diag}(\mathbf{1}_{n}+\phi^{\prime}(\mathbf{Q})\phi^{\prime}(\mathbf{K})^{\top}\mathbf{1}_{n}) .
We call this attention mechanism Polysketch attention.
2.3 Learnable Sketches for Polynomial Attention
There are only ( p − 2 ) (p-2) random projections where each is introduced by a matrix multiplication with a small Gaussian matrix ( 𝐆 1 , 𝐆 2 \mathbf{G}_{1},\mathbf{G}_{2} in each recursion call in Algorithm  1 ) of size either h × r h\times r or r × r r\times r during the recursive computation of ϕ ′ ​ ( 𝐗 ) \phi^{\prime}(\mathbf{X}) = PolySketchNonNegative ( 𝐗 , r , p ) (\mathbf{X},r,p) (Algorithm  1 ) for 𝐗 ∈ ℝ n × h \mathbf{X}\in\mathbb{R}^{n\times h} .
Inspired by the literature of learned sketches  ( Hsu et al., 2019 ; Aamand et al., 2019 ) , a natural idea is to replace each random matrix 𝐆 1 \mathbf{G}_{1} , 𝐆 2 \mathbf{G}_{2} in Algorithm  1 with learnable parameters.
In practice, we found that replacing each of these random projections with a learnable non-linear transformation introduced by a dense neural network with size comparable to 𝐆 1 , 𝐆 2 \mathbf{G}_{1},\mathbf{G}_{2} achieves a better model quality.
We describe more details of our network structure for the learnable non-linear transformation in Appendix  D .
We also evaluate models with Polysketch attention with learned sketches on induction heads and selective copying synthetic tasks. We find that the models perform as well as models with softmax attention (See Appendix  F ).
3 Dealing with Causal Masks
When considering causal masks, the Polysketch attention with respect to 𝐪 i \mathbf{q}_{i} is
∑ j ≤ i ​ ⟨ ϕ ′ ​ ( 𝐪 i ) , ϕ ′ ​ ( 𝐤 j ) ⟩ 1 + ∑ j ′ ≤ i ⟨ ϕ ′ ​ ( 𝐪 i ) , ϕ ′ ​ ( 𝐤 j ′ ) ⟩ ⋅ 𝐯 j ⊤ . \underset{j\leq i}{\sum}\frac{\langle\phi^{\prime}(\mathbf{q}_{i}),\phi^{\prime}(\mathbf{k}_{j})\rangle}{1+\sum_{j^{\prime}\leq i}\langle\phi^{\prime}(\mathbf{q}_{i}),\phi^{\prime}(\mathbf{k}_{j^{\prime}})\rangle}\cdot\mathbf{v}_{j}^{\top}.
In this causal case, the full Polysketch attention can be written as
Attn ~ ( p ) ​ ( 𝐐 , 𝐊 , 𝐕 ) = 𝐃 ~ − 1 ⋅ lt                 ​ ( ϕ ′ ​ ( 𝐐 ) ​ ϕ ′ ​ ( 𝐊 ) ⊤ ) ⋅ 𝐕 \widetilde{\textsf{Attn}}^{(p)}(\mathbf{Q},\mathbf{K},\mathbf{V})=\tilde{\mathbf{D}}^{-1}\cdot\textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\phi^{\prime}(\mathbf{Q})\phi^{\prime}(\mathbf{K})^{\top})\cdot\mathbf{V} where 𝐃 ~ = diag ⁡ ( 𝟏 n + lt                 ​ ( ϕ ′ ​ ( 𝐐 ) ​ ϕ ′ ​ ( 𝐊 ) ⊤ ) ⋅ 𝟏 n ) \tilde{\mathbf{D}}=\operatorname{diag}(\mathbf{1}_{n}+\textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\phi^{\prime}(\mathbf{Q})\phi^{\prime}(\mathbf{K})^{\top})\cdot\mathbf{1}_{n}) .
Therefore, it is crucial to efficiently compute lt                 ​ ( ϕ ′ ​ ( 𝐐 ) ​ ϕ ′ ​ ( 𝐊 ) ⊤ ) ⋅ 𝐗 \textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\phi^{\prime}(\mathbf{Q})\phi^{\prime}(\mathbf{K})^{\top})\cdot\mathbf{X} for 𝐗 ∈ { 𝟏 n , 𝐕 } \mathbf{X}\in\{\mathbf{1}_{n},\mathbf{V}\} .
In the next subsection, we present a block based algorithm to compute lt                 ​ ( 𝐀 ⋅ 𝐁 ) ⋅ 𝐂 \textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\mathbf{A}\cdot\mathbf{B})\cdot\mathbf{C} for arbitrary matrices 𝐀 , 𝐁 ∈ ℝ n × m , 𝐂 ∈ ℝ n × k \mathbf{A},\mathbf{B}\in\mathbb{R}^{n\times m},\mathbf{C}\in\mathbb{R}^{n\times k} in time linear in n n , while the number of sequentially dependent steps is small.
3.1 Fast Lower Triangular Multiplication
Figure 3 :
Block wise Lower Triangular Multiplication. 𝐀 l \mathbf{A}_{l} , 𝐁 l \mathbf{B}_{l} , 𝐂 l \mathbf{C}_{l} are blocks of 𝐀 \mathbf{A} , 𝐁 \mathbf{B} , 𝐂 \mathbf{C} . Each block has b = n / t b=n/t rows.
Let b b be the block size and t = n / b t=n/b be the number of blocks where each block B l B_{l} ( l ∈ [ t ] ) (l\in[t]) contains indices { ( l − 1 ) ​ b + 1 , ( l − 1 ) ​ b + 2 , ⋯ , l ⋅ b } \{(l-1)b+1,(l-1)b+2,\cdots,l\cdot b\} .
Let 𝐚 i , 𝐛 i , 𝐜 i \mathbf{a}_{i},\mathbf{b}_{i},\mathbf{c}_{i} denote the i i -th row vector of 𝐀 , 𝐁 , 𝐂 \mathbf{A},\mathbf{B},\mathbf{C} respectively.
For each l ∈ [ t ] l\in[t] , let the rows of 𝐀 l ∈ ℝ b × m \mathbf{A}_{l}\in\mathbb{R}^{b\times m} consist of 𝐚 i \mathbf{a}_{i} where i ∈ B l i\in B_{l} .
We define sub-matrices 𝐁 l , 𝐂 l \mathbf{B}_{l},\mathbf{C}_{l} of 𝐁 , 𝐂 \mathbf{B},\mathbf{C} respectively in a similar way.
For l ∈ [ t ] l\in[t] , let us compute 𝐇 l = ∑ i ∈ B l 𝐛 i ​ 𝐜 i ⊤ \mathbf{H}_{l}=\sum_{i\in B_{l}}\mathbf{b}_{i}\mathbf{c}_{i}^{\top} .
Let 𝐙 l \mathbf{Z}_{l} indicates the prefix sum: 𝐙 l = ∑ j < l 𝐇 j \mathbf{Z}_{l}=\sum_{j<l}\mathbf{H}_{j} .
In addition, let us compute 𝐏 l = lt                 ​ ( 𝐀 l ​ 𝐁 l ⊤ ) ​ 𝐂 l \mathbf{P}_{l}=\textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\mathbf{A}_{l}\mathbf{B}_{l}^{\top})\mathbf{C}_{l} for each l ∈ [ t ] l\in[t] in the direct way.
For any l ∈ [ t ] l\in[t] , and any i ∈ B l i\in B_{l} , if i i is the i ′ i^{\prime} -th index within the block B l B_{l} , it is easy to verify that the i i -th row of lt                 ​ ( 𝐀𝐁 ⊤ ) ​ 𝐂 \textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\mathbf{A}\mathbf{B}^{\top})\mathbf{C} can be obtained by 𝐩 + 𝐚 i ⊤ ​ 𝐙 l \mathbf{p}+\mathbf{a}_{i}^{\top}\mathbf{Z}_{l} where 𝐩 \mathbf{p} is the i ′ i^{\prime} -th row of 𝐏 l \mathbf{P}_{l} .
Figure  3 justifies the correctness of the above algorithm.
Since the prefix sum 𝐙 t \mathbf{Z}_{t} is over t t matrices, the number of sequentially dependent steps is t t . We can further reduce the number of sequential steps by using a parallel prefix sum algorithm ( Blelloch, 1990 ) to exploit the parallelism. In our implementation, we only use the sequential prefix sum algorithm.
Computing all 𝐏 l \mathbf{P}_{l} requires O ​ ( t ⋅ b 2 ​ ( m + k ) ) O(t\cdot b^{2}(m+k)) time.
Computing all 𝐇 l , 𝐙 l \mathbf{H}_{l},\mathbf{Z}_{l} requires O ⁡ ( t ⋅ b ​ m ​ k ) O(t\cdot bmk) time.
Computing all 𝐀 l ​ 𝐙 l + 𝐏 l \mathbf{A}_{l}\mathbf{Z}_{l}+\mathbf{P}_{l} requires O ⁡ ( t ⋅ b ​ m ​ k ) O(t\cdot bmk) time.
Therefore, the overall running time is O ⁡ ( n ​ b ​ ( m + k ) ) O(nb(m+k)) .
When we set b b as a constant, the running time is linear in n n .
If we directly plugging ϕ ′ ​ ( 𝐐 ) , ϕ ′ ​ ( 𝐊 ) , 𝐕 \phi^{\prime}(\mathbf{Q}),\phi^{\prime}(\mathbf{K}),\mathbf{V} (or 𝟏 n \mathbf{1}_{n} ) into 𝐀 , 𝐁 , 𝐂 \mathbf{A},\mathbf{B},\mathbf{C} above respectively, we compute causal Polysketch attention in time linear in the context length, n n .
Let us take another look using the above process to compute Polysketch attention, the matrix 𝐏 l \mathbf{P}_{l} actually corresponds to lt                 ​ ( ϕ ′ ​ ( 𝐐 ) l ​ ϕ ′ ​ ( 𝐊 ) l ⊤ ) ​ 𝐗 l \textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\phi^{\prime}(\mathbf{Q})_{l}\phi^{\prime}(\mathbf{K})_{l}^{\top})\mathbf{X}_{l} where 𝐗 l ∈ { 𝐕 l , 𝟏 b } \mathbf{X}_{l}\in\{\mathbf{V}_{l},\mathbf{1}_{b}\} .
ϕ ′ ​ ( 𝐐 ) l \phi^{\prime}(\mathbf{Q})_{l} , ϕ ′ ​ ( 𝐊 ) l \phi^{\prime}(\mathbf{K})_{l} corresponds to approximate feature mapped query and key vectors within the block B l B_{l} , and 𝐕 l \mathbf{V}_{l} corresponds to the value vectors in B l B_{l} .
Let 𝐐 l , 𝐊 l \mathbf{Q}_{l},\mathbf{K}_{l} be the corresponding original query and key vectors in B l B_{l} .
One observation is that ϕ ′ ​ ( 𝐐 ) l ​ ϕ ′ ​ ( 𝐊 ) l ⊤ = 𝐋 ⊗ 2 ​ ( 𝐑 ⊗ 2 ) ⊤ = ( 𝐋𝐑 ⊤ ) 2 \phi^{\prime}(\mathbf{Q})_{l}\phi^{\prime}(\mathbf{K})_{l}^{\top}=\mathbf{L}^{\otimes 2}(\mathbf{R}^{\otimes 2})^{\top}=\left(\mathbf{L}\mathbf{R}^{\top}\right)^{2} where 𝐋 = PolySketchWithNegativity ​ ( 𝐐 l , r , p / 2 ) ∈ ℝ b × r \mathbf{L}=\textsc{PolySketchWithNegativity}(\mathbf{Q}_{l},r,p/2)\in\mathbb{R}^{b\times r} and 𝐑 = PolySketchWithNegativity ​ ( 𝐊 l , r , p / 2 ) ∈ ℝ b × r \mathbf{R}=\textsc{PolySketchWithNegativity}(\mathbf{K}_{l},r,p/2)\in\mathbb{R}^{b\times r} (recall Algorithm  1 ).
Therefore lt                 ​ ( ϕ ′ ​ ( 𝐐 ) l ​ ϕ ′ ​ ( 𝐊 ) l ⊤ ) \textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}(\phi^{\prime}(\mathbf{Q})_{l}\phi^{\prime}(\mathbf{K})_{l}^{\top}) only takes O ⁡ ( b 2 ​ r ) O(b^{2}r) time instead of O ⁡ ( b 2 ​ r 2 ) O(b^{2}r^{2}) time.
The total time to compute Polysketch attention is O ⁡ ( n ​ b ​ ( r + h ) + n ​ r 2 ​ h ) . O(nb(r+h)+nr^{2}h).
3.2 Applying Exact Attention Locally
We further observe that ϕ ′ ​ ( 𝐐 ) l ​ ϕ ′ ​ ( 𝐊 ) l ⊤ \phi^{\prime}(\mathbf{Q})_{l}\phi^{\prime}(\mathbf{K})_{l}^{\top} is used to approximate ( 𝐐 l ​ 𝐊 l ⊤ ) p (\mathbf{Q}_{l}\mathbf{K}_{l}^{\top})^{p} .
We can actually compute 𝐏 l \mathbf{P}_{l} as lt                 ​ ( ( 𝐐 l ​ 𝐊 l ⊤ ) p ) ​ 𝐗 l \textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}\left((\mathbf{Q}_{l}\mathbf{K}_{l}^{\top})^{p}\right)\mathbf{X}_{l} .
This means that when token i i and j j are within the same local block, we can use their exact polynomial attention weight instead of using the approximation.
The time to compute lt                 ​ ( ( 𝐐 l ​ 𝐊 l ⊤ ) p ) ​ 𝐗 l \textsf{lt}_{\,\hbox to3.41pt{\vbox to3.41pt{\pgfpicture\makeatletter\hbox{\hskip 0.2pt\lower-0.2pt\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} \lxSVG@begingroup@{stroke=#000000} \lxSVG@begingroup@{fill=#000000} \lxSVG@setlinewidth{\the\pgflinewidth}\lxSVG@begingroup@{stroke-width=0.4pt} \lx@inpgf@ignorespaces\nullfont\hbox to0.0pt{\lxSVG@begingroup@{_scopebegin=1} {}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 0 L 0 4.17}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 0 4.17 L 4.17 0}{fill:none} \lx@inpgf@ignorespaces
{\lx@inpgf@ignorespaces}{{}}{}
{\lx@inpgf@ignorespaces}{}{}\lxSVG@stroke\lxSVG@drawpath@unclipped{M 4.17 0 L 0 0}{fill:none} \lx@inpgf@ignorespaces
\lxSVG@closescope {\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}{\lx@inpgf@ignorespaces}\hss}\lxSVG@discardpath\lxSVG@closescope \hss}}\lxSVG@closescope\endpgfpicture}}}\left((\mathbf{Q}_{l}\mathbf{K}_{l}^{\top})^{p}\right)\mathbf{X}_{l} is at most O ⁡ ( b 2 ​ h ) O(b^{2}h) .
In this case, the total time to compute our Polysketch attention is at most O ⁡ ( n ​ h ​ ( b + r 2 ) ) O(nh(b+r^{2})) .
When b ≤ r 2 b\leq r^{2} , the running time is O ⁡ ( n ​ h ​ r 2 ) O(nhr^{2}) .
As observed by our empirical studies (see Figure  2 , Section  4 and other experiments in the appendix), using exact polynomial attention weights inside each local block further improves the model quality.
4 Experiments
To evaluate the effectiveness of the polynomial attention and Polysketch attention mechanisms, we train language models of various sizes with different attention mechanisms and look at both pre-training metrics and the performances on downstream tasks.
Our implementations of all models are written in JAX.
In our experiments, we use a Pallas implementation ( JAX authors, 2023 ) of FlashAttention and a JAX implementation of Performer open-sourced by the authors ( Choromanski et al., 2020 ) . All the experiments are conducted on 32 Google Cloud TPUs.
C4
HellaSwag
PIQA
Physics
Perplexity ↓ \downarrow
0-shot ↑ \uparrow
5-shot ↑ \uparrow
0-shot ↑ \uparrow
5-shot ↑ \uparrow
0-shot ↑ \uparrow
5-shot ↑ \uparrow
GPT-2 Small style, 100M-scale, 12 layers default, Context Length 8192, 125k training steps
Softmax
17.81
30.2
27.8
64.6
63.2
27.5
27.5
Polynomial (degree 4)
18.18
28.6
28.4
64.2
65.0
27.5
31.0
Polynomial (degree 8)
17.77
29.8
29.8
62.2
64.0
23.1
26.2
Polysketch (learned, r = 64)
18.79
29.6
28.6
60.0
60.0
24.8
30.5
Polysketch (learned, 13 layers, r = 64)
18.47
28.4
29.4
62.0
62.6
27.5
31.8
Polysketch (learned + local, r = 64)
17.98
29.8
30.6
62.4
63.6
30.1
32.3
Polysketch (learned + local, 13 layers, r = 64)
17.68
29.0
29.0
62.6
64.2
20.5
27.0
Polysketch (learned, r = 32)
19.09
28.0
28.4
60.6
62.0
28.3
27.5
Polysketch (learned, 13 layers, r = 32)
19.50
28.4
29.0
61.6
64.6
27.9
33.1
Polysketch (learned + local, r = 32)
18.04
29.0
29.2
63.4
62.8
26.6
35.8
Polysketch (learned + local, 13 layers, r = 32)
17.72
31.2
30.4
64.8
64.6
27.9
31.8
GPT-2 Medium style, 300M-scale, 24 layers default, Context Length 8192, 125k training steps
Softmax
13.98
35.8
36.6
67.0
67.2
30.5
25.7
Polynomial (degree 4)
14.29
35.8
36.0
65.8
67.6
27.5
28.8
Polynomial (degree 8)
14.14
37.0
36.6
65.4
65.6
33.1
27.5
Polysketch (learned, r = 64)
14.64
34.6
33.4
63.2
65.4
31.0
26.2
Polysketch (learned, 26 layers, r = 64)
14.49
34.8
34.4
65.2
66.6
28.4
24.9
Polysketch (learned + local, r = 64)
14.16
35.0
35.0
65.8
68.6
29.6
34.5
Polysketch (learned + local, 26 layers, r = 64)
13.98
35.8
35.4
66.4
68.6
27.0
33.6
Polysketch (learned, r = 32)
14.94
32.2
33.8
65.6
67.6
32.7
33.6
Polysketch (learned, 26 layers, r = 32)
14.73
32.8
35.2
65.0
65.2
28.3
31.8
Polysketch (learned + local, r = 32)
14.15
36.0
35.8
65.2
67.6
27.5
27.9
Polysketch (learned + local, 26 layers, r = 32)
14.00
37.2
35.4
68.0
67.6
23.1
29.6
GPT-2 Large style, 700M-scale, 36 layers default, Context Length 2048, 125k training steps
Softmax
12.71
40.2
40.2
68.8
71.4
34.4
24.4
Polynomial (degree 4)
12.82
40.0
40.6
67.8
66.6
31.8
31.4
Polynomial (degree 8)
12.85
40.0
39.8
66.8
70.4
34.4
29.6
Polysketch (learned, 39 layers, r = 64)
12.83
41.0
39.4
68.6
68.8
33.6
36.6
Polysketch (learned + local, 39 layers, r = 64)
12.70
40.6
40.0
69.0
69.0
38.4
37.1
Polysketch (learned, 39 layers, r = 32)
12.98
39.4
40.4
68.6
67.6
33.6
27.0
Polysketch (learned + local, 39 layers, r = 32)
12.74
39.6
40.6
66.8
69.4
35.3
31.8
Table 1: We compare the accuracies(%, higher the better) of different models on three different Q/A tasks. HellaSwag and Physics tasks have 4 choices and PIQA task has 2 choices. We also report the perplexities (lower the better) on the validation split of C4 dataset.
Bolding indicates the best model in the task, underlining indicates beating softmax attention.
Synthetic tasks.
Selective Copying and Induction Heads are two well-known downstream synthetic tasks for measuring content aware reasoning capabilities and the memorization abilities of the models (see Gu & Dao (2023) for more discussions).
We conduct both experiments and see both polynomial and Polysketch have similar performance as softmax attention. We include more details in Appendix  F .
Figure 4 : Training speed of models on PG-19 and Wiki-40B for different context lengths.
Softmax and polynomial attentions OOM’ed when context length >8k.
Models.
For real world datasets, we train decoder-only models (only contain causal masked attention layers) of three different scales, mirroring the GPT-2 family  ( Radford et al., 2019 ) : Small, Medium and Large. For small scale models, we train models using context lengths from 512 to 32k.
For medium scale models, we only train using context length 8k.
For large scale models, we only train using context length 2k.
The reason that we did not train longer context length for medium and large scale models is that non-kernel based attention mechanisms (softmax, polynomial) are too slow or go out of memory (OOM).
The detailed descriptions of model sizes can be found in Appendix  H .
We take the recipe of Transformer++ (see ( Hua et al., 2022 ; Yang et al., 2023 ; Gu & Dao, 2023 ) as well).
We refer readers to Appendix  I for a detailed description of the Transformer++ used by us.
If not specified otherwise, we use 10k warmup steps, 125k total training steps and a linear learning rate schedule.
Depending on the original model scale, we also train kernel based attention models (Polysketch and Performer) with 0 − 3 0-3 additional layers, since these models are significantly faster than non-kernel based attention models so we can afford to train larger models compared to vanilla softmax. It only slightly increases model sizes.
Attention Mechanisms.
We train models with the following 4 4 categories of attention mechanisms: (i) Softmax, (ii) Polynomial ( p = 2 , 4 , 8 p=2,4,8 ), (iii) Polysketch (approximating polynomial attention of p = 4 p=4 ) with variants enabling learned sketches (Section  2.3 ) or local exact polynomial attention (Section  3.2 ) or both, and (iv) Performer equipped with our lower triangular multiplication approach (Section  3.1 ) for handling causal masks.
For both Performer and Polysketch, all attention heads share the same ϕ ′ \phi^{\prime} within the same attention layer.
Hyper-parameters.
For FlashAttention, we try both block size 256 256 and 512 512 7 7
7
We find a speed-up increasing the default 128 128 block size to 256 256 and 512 512 under our experimental setting. When increasing the block size to 1024 1024 , FlashAttention ran out of memory under our empirical setup. .
For our fast lower triangular multiplication approach, we use b = 1024 b=1024 for both Polysketch and Performer.
We test both sketch sizes r = 32 r=32 and r = 64 r=64 for our Polysketch attention.
We use 2048 features for Performer 8 8
8
When using 4096 features, Performer ran out of memory in our experiments. .
Pre-training metrics measurements (perplexities) over different context lengths.
We train GPT-2 style small scale models equipped with different attention mechanisms on the Wiki-40B ( Guo et al., 2020 ) and PG-19 ( Rae et al., 2019 ) datasets with context length from 512 to 32k where each training batch contains 1M tokens.
For all kernel based attentions (Performer and Polysketch), we use 13 layers instead of 12.
More training details are mentioned in Appendix  E .
The perplexity results are shown in Figure  2 and training latencies are shown in Figure  4 .
Due to the space limit, we put all exact numbers in Appendix  E including a detailed discussion.
We observe that in the setting of 32k context length, Polysketch (learned + local, r=32) achieves 2x speed-up in comparison with FlashAttention of the fastest setup. As shown in Table  2 and Table  3 in Appendix  E , when we increase the sketch size r r from 32 32 to 64 64 , we further reduce the perplexities.
In addition, as shown in Table  4 , Polysketch (learned + local, r=64) still keeps ∼ 10 % \sim 10\% speed-up in comparison with FlashAttention of the fastest setup.
In addition, we observed that every kernel-based attention approach (Performer and Polysketch) with fast lower triangular matrix multiplication method almost keeps the same speed across different context lengths given that we use same number of training tokens per step.
See more discussions in Appendix  E .
Downstream tasks of language models.
We train our models at different scales on the C4 dataset where each training batch contains 0.5M tokens.
The training details can be found in Appendix  G .
In Table  1 , we report the perplexity on the validation split of C4 dataset and 0-shot and 5-shot accuracies on a random sample of 500 examples of HellaSwag ( Zellers et al., 2019 ) , 500 examples of PIQA ( Bisk et al., 2020 ) and on the full Physics question answering dataset ( Wang & Wang, ) .
In addition to training models using 125k steps, we also train models with 30k steps to observe how the performance of attention mechanisms evolve with increasing number of total tokens trained on.
The results for 30k steps can be found in Appendix  G .
As observed from Table  1 , Polysketch attention has a comparable performance and sometimes outperforms softmax attention.
In addition, the model quality improved with increasing model sizes.
We leave more discussions in Appendix  G .
5 Acknowledgements
We would like to thank Zeyuan Allen-Zhu, Krzysztof Choromanski, Insu Han, Yanping Huang, Weizhe Hua, Rajesh Jayaram, Zhipeng Jia, Amin Karbasi, Tamas Sarlos, and David P. Woodruff for helpful discussions and comments for improving the detailed implementations and presentations.
We would like to also thank many other contributors in the JAX/Flax community for suggestions on additional implementation details.
References
Aamand et al. (2019)
Aamand, A., Indyk, P., and Vakilian, A.
(learned) frequency estimation algorithms under zipfian distribution.
arXiv preprint arXiv:1908.05198 , 2019.
Ahle et al. (2020)
Ahle, T. D., Kapralov, M., Knudsen, J. B., Pagh, R., Velingker, A., Woodruff, D. P., and Zandieh, A.
Oblivious sketching of high-degree polynomial kernels.
In Proceedings of the Fourteenth Annual ACM-SIAM Symposium on Discrete Algorithms , pp. 141–160. SIAM, 2020.
Alman & Song (2023)
Alman, J. and Song, Z.
Fast attention requires bounded entries.
arXiv preprint arXiv:2302.13214 , 2023.
Anil et al. (2023)
Anil, R., Dai, A. M., Firat, O., Johnson, M., Lepikhin, D., Passos, A., Shakeri, S., Taropa, E., Bailey, P., Chen, Z., et al.
Palm 2 technical report.
arXiv preprint arXiv:2305.10403 , 2023.
Avron et al. (2014)
Avron, H., Nguyen, H., and Woodruff, D.
Subspace embeddings for the polynomial kernel.
Advances in neural information processing systems , 27, 2014.
Ba et al. (2016)
Ba, J. L., Kiros, J. R., and Hinton, G. E.
Layer normalization.
arXiv preprint arXiv:1607.06450 , 2016.
Babiloni et al. (2023)
Babiloni, F., Marras, I., Deng, J., Kokkinos, F., Maggioni, M., Chrysos, G., Torr, P., and Zafeiriou, S.
Linear complexity self-attention with 3rd order polynomials.
IEEE Transactions on Pattern Analysis and Machine Intelligence , 2023.
Beltagy et al. (2020)
Beltagy, I., Peters, M. E., and Cohan, A.
Longformer: The long-document transformer.
arXiv preprint arXiv:2004.05150 , 2020.
Bisk et al. (2020)
Bisk, Y., Zellers, R., Bras, R. L., Gao, J., and Choi, Y.
PIQA: reasoning about physical commonsense in natural language.
In AAAI , pp. 7432–7439. AAAI Press, 2020.
Blelloch (1990)
Blelloch, G. E.
Prefix sums and their applications.
1990.
Bolya et al. (2022)
Bolya, D., Fu, C.-Y., Dai, X., Zhang, P., and Hoffman, J.
Hydra attention: Efficient attention with many heads.
In European Conference on Computer Vision , pp. 35–49. Springer, 2022.
Brown et al. (2020)
Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al.
Language models are few-shot learners.
Advances in neural information processing systems , 33:1877–1901, 2020.
Child et al. (2019)
Child, R., Gray, S., Radford, A., and Sutskever, I.
Generating long sequences with sparse transformers.
arXiv preprint arXiv:1904.10509 , 2019.
Choromanski et al. (2020)
Choromanski, K., Likhosherstov, V., Dohan, D., Song, X., Gane, A., Sarlos, T., Hawkins, P., Davis, J., Mohiuddin, A., Kaiser, L., et al.
Rethinking attention with performers.
arXiv preprint arXiv:2009.14794 , 2020.
JAX implementation of Performer is available at https://github.com/google-research/google-research/blob/master/performer/fast_attention/jax/fast_attention.py .
Chowdhery et al. (2022)
Chowdhery, A., Narang, S., Devlin, J., Bosma, M., Mishra, G., Roberts, A., Barham, P., Chung, H. W., Sutton, C., Gehrmann, S., et al.
Palm: Scaling language modeling with pathways.
arXiv preprint arXiv:2204.02311 , 2022.
Chowdhery et al. (2023)
Chowdhery, A., Narang, S., Devlin, J., Bosma, M., Mishra, G., Roberts, A., Barham, P., Chung, H. W., Sutton, C., Gehrmann, S., et al.
Palm: Scaling language modeling with pathways.
Journal of Machine Learning Research , 24(240):1–113, 2023.
Dao (2023)
Dao, T.
Flashattention-2: Faster attention with better parallelism and work partitioning.
arXiv preprint arXiv:2307.08691 , 2023.
Dao et al. (2022)
Dao, T., Fu, D., Ermon, S., Rudra, A., and Ré, C.
Flashattention: Fast and memory-efficient exact attention with io-awareness.
Advances in Neural Information Processing Systems , 35:16344–16359, 2022.
Dauphin et al. (2017)
Dauphin, Y. N., Fan, A., Auli, M., and Grangier, D.
Language modeling with gated convolutional networks.
In International conference on machine learning , pp. 933–941. PMLR, 2017.
Devlin et al. (2019)
Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K.
BERT: Pre-training of deep bidirectional transformers for language understanding.
In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers) , 2019.
Ding et al. (2023)
Ding, J., Ma, S., Dong, L., Zhang, X., Huang, S., Wang, W., Zheng, N., and Wei, F.
Longnet: Scaling transformers to 1,000,000,000 tokens.
arXiv preprint arXiv:2307.02486 , 2023.
Gu & Dao (2023)
Gu, A. and Dao, T.
Mamba: Linear-time sequence modeling with selective state spaces.
arXiv preprint arXiv:2312.00752 , 2023.
Guo et al. (2020)
Guo, M., Dai, Z., Vrandečić, D., and Al-Rfou, R.
Wiki-40b: Multilingual language model dataset.
In Proceedings of the Twelfth Language Resources and Evaluation Conference , pp. 2440–2452, 2020.
Han et al. (2020)
Han, I., Avron, H., and Shin, J.
Polynomial tensor sketch for element-wise function of low-rank matrix.
In International Conference on Machine Learning , pp. 3984–3993. PMLR, 2020.
Han et al. (2023)
Han, I., Jayaram, R., Karbasi, A., Mirrokni, V., Woodruff, D. P., and Zandieh, A.
Hyperattention: Long-context attention in near-linear time.
arXiv preprint arXiv:2310.05869 , 2023.
Hsu et al. (2019)
Hsu, C.-Y., Indyk, P., Katabi, D., and Vakilian, A.
Learning-based frequency estimation algorithms.
In International Conference on Learning Representations , 2019.
Hua et al. (2022)
Hua, W., Dai, Z., Liu, H., and Le, Q.
Transformer quality in linear time.
In International Conference on Machine Learning , pp. 9099–9117. PMLR, 2022.
Impagliazzo et al. (2001)
Impagliazzo, R., Paturi, R., and Zane, F.
Which problems have strongly exponential complexity?
Journal of Computer and System Sciences , 63(4):512–530, 2001.
JAX authors (2023)
JAX authors.
Implementation of FlashAttention in Pallas.
https://github.com/google/jax/blob/main/jax/experimental/pallas/ops/attention.py , 2023.
Kasai et al. (2021)
Kasai, J., Peng, H., Zhang, Y., Yogatama, D., Ilharco, G., Pappas, N., Mao, Y., Chen, W., and Smith, N. A.
Finetuning pretrained transformers into rnns.
arXiv preprint arXiv:2103.13076 , 2021.
Katharopoulos et al. (2020)
Katharopoulos, A., Vyas, A., Pappas, N., and Fleuret, F.
Transformers are rnns: Fast autoregressive transformers with linear attention.
In International conference on machine learning , pp. 5156–5165. PMLR, 2020.
Kitaev et al. (2020)
Kitaev, N., Kaiser, Ł., and Levskaya, A.
Reformer: The efficient transformer.
arXiv preprint arXiv:2001.04451 , 2020.
Meister et al. (2019)
Meister, M., Sarlos, T., and Woodruff, D.
Tight dimensionality reduction for sketching low degree polynomial kernels.
Advances in Neural Information Processing Systems , 32, 2019.
Olsson et al. (2022)
Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., et al.
In-context learning and induction heads.
arXiv preprint arXiv:2209.11895 , 2022.
OpenAI (2023)
OpenAI.
Gpt-4 technical report, 2023.
Peng et al. (2021)
Peng, H., Pappas, N., Yogatama, D., Schwartz, R., Smith, N. A., and Kong, L.
Random feature attention.
arXiv preprint arXiv:2103.02143 , 2021.
Radford et al. (2019)
Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., Sutskever, I., et al.
Language models are unsupervised multitask learners.
OpenAI blog , 1(8):9, 2019.
Rae et al. (2019)
Rae, J. W., Potapenko, A., Jayakumar, S. M., Hillier, C., and Lillicrap, T. P.
Compressive transformers for long-range sequence modelling.
arXiv preprint , 2019.
URL https://arxiv.org/abs/1911.05507 .
Roy et al. (2021)
Roy, A., Saffar, M., Vaswani, A., and Grangier, D.
Efficient content-based sparse attention with routing transformers.
Transactions of the Association for Computational Linguistics , 9:53–68, 2021.
Shazeer (2020)
Shazeer, N.
Glu variants improve transformer.
arXiv preprint arXiv:2002.05202 , 2020.
Song et al. (2021)
Song, Z., Woodruff, D., Yu, Z., and Zhang, L.
Fast sketching of polynomial kernels of polynomial degree.
In International Conference on Machine Learning , pp. 9812–9823. PMLR, 2021.
Su et al. (2021)
Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y.
Roformer: Enhanced transformer with rotary position embedding.
arXiv preprint arXiv:2104.09864 , 2021.
Sun et al. (2021)
Sun, Z., Yang, Y., and Yoo, S.
Sparse attention with learning to hash.
In International Conference on Learning Representations , 2021.
Tay et al. (2022)
Tay, Y., Dehghani, M., Bahri, D., and Metzler, D.
Efficient transformers: A survey.
arXiv preprint arXiv:2009.06732 , 2022.
Tsai et al. (2019)
Tsai, Y.-H. H., Bai, S., Yamada, M., Morency, L.-P., and Salakhutdinov, R.
Transformer dissection: a unified understanding of transformer’s attention via the lens of kernel.
arXiv preprint arXiv:1908.11775 , 2019.
Vaswani et al. (2017)
Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., and Polosukhin, I.
Attention is all you need.
In Advances in Neural Information Processing Systems , 2017.
(47)
Wang, G. and Wang, Z.
Physics Multiple Choice.
URL https://github.com/google/BIG-bench/tree/main/bigbench/benchmark_tasks/physics .
Wang et al. (2020)
Wang, S., Li, B. Z., Khabsa, M., Fang, H., and Ma, H.
Linformer: Self-attention with linear complexity.
arXiv preprint arXiv:2006.04768 , 2020.
Woodruff et al. (2014)
Woodruff, D. P. et al.
Sketching as a tool for numerical linear algebra.
Foundations and Trends® in Theoretical Computer Science , 10(1–2):1–157, 2014.
Xiao et al. (2023)
Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M.
Efficient streaming language models with attention sinks.
arXiv preprint arXiv:2309.17453 , 2023.
Yang et al. (2023)
Yang, S., Wang, B., Shen, Y., Panda, R., and Kim, Y.
Gated linear attention transformers with hardware-efficient training.
arXiv preprint arXiv:2312.06635 , 2023.
Zaheer et al. (2020)
Zaheer, M., Guruganesh, G., Dubey, K. A., Ainslie, J., Alberti, C., Ontanon, S., Pham, P., Ravula, A., Wang, Q., Yang, L., et al.
Big bird: Transformers for longer sequences.
Advances in neural information processing systems , 33:17283–17297, 2020.
Zellers et al. (2019)
Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., and Choi, Y.
Hellaswag: Can a machine really finish your sentence?
arXiv preprint arXiv:1905.07830 , 2019.
Appendix A Conclusion and Future Work
In this work, we empirically studied the performance of using high degree polynomial attention instead of softmax attention in training decoder-only models for language modeling tasks.
Our empirical study shows that the polynomial attention can achieve a similar model quality as the vanilla softmax attention when degree p ≥ 4 p\geq 4 .
Then we developed an efficient approximate polynomial attention via polynomial sketching techniques which can be computed in linear time of context length with provable approximation guarantees.
In addition, we presented a fast block based lower triangular matrix multiplication algorithm which can significantly boost the training time of any kernel based attention in the decoder based models.
There are several potential directions for future works.
(1) Although we only empirically studied the performance of decoder-only models with polynomial attention for language modeling tasks, it is interesting to explore the potentials of encoder models with polynomial attention, and to understand whether it can be used in other fields such as vision.
(2) In this work, empirically we mainly focus on reducing the training latency. The benefits of linear transformers also transfer to inference as the KV cache sizes are independent of the context length. The exact inference improvements using linear transformers have to be explored more thoroughly.
(3) Polysketch attention is a kernel based method which can compute dense attention in linear time. It is interesting to see whether it can be combined with sparsification based efficient attention techniques such as HyperAttention proposed by  ( Han et al., 2023 ) recently.
Appendix B Discussion of the error bound of Theorem  1.1
Let us look closely to the error bound stated in Theorem  1.1 .
Our error only has polynomial dependence in the ℓ 2 \ell_{2} norm bounds of { 𝐪 i } \{\mathbf{q}_{i}\} and { 𝐤 j } \{\mathbf{k}_{j}\} .
In other word, to keep the same error, our sketching dimension r r only has polynomial dependence in the ℓ 2 \ell_{2} norm bounds of { 𝐪 i } \{\mathbf{q}_{i}\} and { 𝐤 j } \{\mathbf{k}_{j}\} .
In contrast, to approximate the exponential kernel, the sketching dimension of Performer  ( Choromanski et al., 2020 ) grows exponentially in the ℓ 2 \ell_{2} norm bounds of { 𝐪 i } \{\mathbf{q}_{i}\} and { 𝐤 j } \{\mathbf{k}_{j}\} .
Suppose the ℓ 2 \ell_{2} norm of query and key vectors is bounded, i.e., max i ⁡ max ⁡ ( ‖ 𝐪 i ‖ 2 , ‖ 𝐤 i ‖ 2 ) ≤ C \max_{i}\max(\|\mathbf{q}_{i}\|_{2},\|\mathbf{k}_{i}\|_{2})\leq C .
In the softmax attention, the ratio between two attention weights can be at most exp ⁡ ( ⟨ 𝐪 i , 𝐤 j ⟩ ) / exp ⁡ ( ⟨ 𝐪 i , 𝐤 j ′ ⟩ ) ≤ exp ⁡ ( C 2 ) / exp ⁡ ( − C 2 ) = exp ⁡ ( 2 ​ C 2 ) \exp(\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle)/\exp(\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle)\leq\exp(C^{2})/\exp(-C^{2})=\exp(2C^{2}) which is bounded.
In contrast, ⟨ 𝐪 i , 𝐤 j ⟩ p / ⟨ 𝐪 i , 𝐤 j ′ ⟩ p \langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle^{p}/\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle^{p} can be arbitrarily large since ⟨ 𝐪 i , 𝐤 j ′ ⟩ \langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle can be close to 0 0 .
Therefore, in this bounded norm situation, polynomial attention is more capable for the operation of "taking the max".
Another difference between the approximation provided by Performer and ours is that Performer provides entry-wise approximation guarantee while we provide an approximation guarantee in average.
Consider an example that all query and key vectors have ℓ 2 \ell_{2} norm at most 1 1 .
By Markov inequality, we know 90 % 90\% of pairs ( i , j ) ∈ [ n ] × [ n ] (i,j)\in[n]\times[n] satisfies | ⟨ ϕ ′ ​ ( 𝐪 i ) , ϕ ′ ​ ( 𝐤 j ) ⟩ − ⟨ 𝐪 i , 𝐤 j ⟩ 2 | ≤ ε ′ \left|\langle\phi^{\prime}(\mathbf{q}_{i}),\phi^{\prime}(\mathbf{k}_{j})\rangle-\langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle^{2}\right|\leq\varepsilon^{\prime} , where ε ′ = 10 ​ ε \varepsilon^{\prime}=10\varepsilon .
As long as both ⟨ 𝐪 i , 𝐤 j ⟩ p , ⟨ 𝐪 i , 𝐤 j ′ ⟩ p ∈ ( ε ′ / ε ′′ , 1 ] \langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle^{p},\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle^{p}\in(\varepsilon^{\prime}/\varepsilon^{\prime\prime},1] for some arbitrary ε ′′ > ε ′ \varepsilon^{\prime\prime}>\varepsilon^{\prime} , ⟨ ϕ ′ ​ ( 𝐪 i ) , ϕ ′ ​ ( 𝐤 j ) ⟩ / ⟨ ϕ ′ ​ ( 𝐪 i ) , ϕ ′ ​ ( 𝐤 j ′ ) ⟩ \langle\phi^{\prime}(\mathbf{q}_{i}),\phi^{\prime}(\mathbf{k}_{j})\rangle/\langle\phi^{\prime}(\mathbf{q}_{i}),\phi^{\prime}(\mathbf{k}_{j^{\prime}})\rangle is a ( 1 ± O ⁡ ( ε ′′ ) ) (1\pm O(\varepsilon^{\prime\prime})) -approximation to ⟨ 𝐪 i , 𝐤 j ⟩ p / ⟨ 𝐪 i , 𝐤 j ′ ⟩ p \langle\mathbf{q}_{i},\mathbf{k}_{j}\rangle^{p}/\langle\mathbf{q}_{i},\mathbf{k}_{j^{\prime}}\rangle^{p} .
Appendix C Proof of Theorem  2.4
We first note the following fact: If 𝐒 \mathbf{S} has ( ε , δ , t ) (\varepsilon,\delta,t) -JL moment property, then for any two arbitrary vectors 𝐱 {\mathbf{x}} and 𝐲 \mathbf{y} , we have that ‖ ⟨ 𝐒 𝖳 ​ 𝐱 , 𝐒 𝖳 ​ 𝐲 ⟩ − ⟨ 𝐱 , 𝐲 ⟩ ‖ L t ≤ ε ​ δ 1 / t ​ ‖ 𝐱 ‖ 2 ​ ‖ 𝐲 ‖ 2 \|\langle\mathbf{S}^{\mathsf{T}}{\mathbf{x}},\mathbf{S}^{\mathsf{T}}\mathbf{y}\rangle-\langle{\mathbf{x}},\mathbf{y}\rangle\|_{L^{t}}\leq\varepsilon\delta^{1/t}\|{\mathbf{x}}\|_{2}\|\mathbf{y}\|_{2} . For a proof see Lemma 9 from ( Ahle et al., 2020 ) .
Proof of Theorem  2.4 .
Let 𝐜 i \mathbf{c}_{i} denote the i i -th row of 𝐂 \mathbf{C} and 𝐝 j \mathbf{d}_{j} denote the j j -th row of 𝐃 \mathbf{D} . Then the ( i , j ) (i,j) -th entry of the matrix 𝐂 ⊗ 2 ​ ( 𝐃 ⊗ 2 ) 𝖳 \mathbf{C}^{\otimes 2}(\mathbf{D}^{\otimes 2})^{\mathsf{T}} is equal to ⟨ 𝐜 i , 𝐝 j ⟩ 2 \langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2} . Similarly, the ( i , j ) (i,j) -th coordinate of the matrix ( 𝐂𝐒 ) ⊗ 2 ​ ( ( 𝐃𝐒 ) ⊗ 2 ) 𝖳 (\mathbf{C}\mathbf{S})^{\otimes 2}((\mathbf{D}\mathbf{S})^{\otimes 2})^{\mathsf{T}} is equal to ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ 2 \langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle^{2} and therefore
‖ ( 𝐂𝐒 ) ⊗ 2 ​ ( ( 𝐃𝐒 ) ⊗ 2 ) 𝖳 − 𝐂 ⊗ 2 ​ ( 𝐃 ⊗ 2 ) 𝖳 ‖ 𝖥 2 = ∑ i , j ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ 2 − ⟨ 𝐜 i , 𝐝 j ⟩ 2 ) 2 . \displaystyle\|(\mathbf{C}\mathbf{S})^{\otimes 2}((\mathbf{D}\mathbf{S})^{\otimes 2})^{\mathsf{T}}-\mathbf{C}^{\otimes 2}(\mathbf{D}^{\otimes 2})^{\mathsf{T}}\|_{\mathsf{F}}^{2}=\sum_{i,j}(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle^{2}-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2})^{2}.
Recall that given an integer t ≥ 1 t\geq 1 , for a random variable 𝐗 \mathbf{X} , we define ‖ 𝐗 ‖ L t \|\mathbf{X}\|_{L^{t}} as 𝐄 [ | 𝐗 | t ] 1 / t \mathop{\bf E\/}[|\mathbf{X}|^{t}]^{1/t} . Also note that ‖ 𝐗 ‖ L t \|\mathbf{X}\|_{L^{t}} is a norm over the random variables and in-particular satisfies the triangle inequality. Now,
‖ ‖ ( 𝐂𝐒 ) ⊗ 2 ​ ( ( 𝐃𝐒 ) ⊗ 2 ) 𝖳 − 𝐂 ⊗ 2 ​ ( 𝐃 ⊗ 2 ) 𝖳 ‖ 𝖥 ‖ L t \displaystyle\|\|(\mathbf{C}\mathbf{S})^{\otimes 2}((\mathbf{D}\mathbf{S})^{\otimes 2})^{\mathsf{T}}-\mathbf{C}^{\otimes 2}(\mathbf{D}^{\otimes 2})^{\mathsf{T}}\|_{\mathsf{F}}\|_{L^{t}}
= ‖ ‖ ( 𝐂𝐒 ) ⊗ 2 ​ ( ( 𝐃𝐒 ) ⊗ 2 ) 𝖳 − 𝐂 ⊗ 2 ​ ( 𝐃 ⊗ 2 ) 𝖳 ‖ 𝖥 2 ‖ L t / 2 1 / 2 \displaystyle=\|\|(\mathbf{C}\mathbf{S})^{\otimes 2}((\mathbf{D}\mathbf{S})^{\otimes 2})^{\mathsf{T}}-\mathbf{C}^{\otimes 2}(\mathbf{D}^{\otimes 2})^{\mathsf{T}}\|_{\mathsf{F}}^{2}\|_{L^{t/2}}^{1/2}
= ‖ ∑ i , j ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ 2 − ⟨ 𝐜 i , 𝐝 j ⟩ 2 ) 2 ‖ L t / 2 1 / 2 \displaystyle=\|\sum_{i,j}(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle^{2}-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2})^{2}\|_{L^{t/2}}^{1/2}
≤ ( ∑ i , j ‖ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ 2 − ⟨ 𝐜 i , 𝐝 j ⟩ 2 ) 2 ‖ L t / 2 ) 1 / 2 \displaystyle\leq({\sum_{i,j}\|(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle^{2}-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2})^{2}\|_{L^{t/2}}})^{1/2}
where we used the triangle inequality of ∥ ⋅ ∥ L t \|\cdot\|_{L^{t}} in the last inequality. Now consider a single term ‖ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ 2 − ⟨ 𝐜 i , 𝐝 j ⟩ 2 ) 2 ‖ L t / 2 \|(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle^{2}-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2})^{2}\|_{L^{t/2}} . First, we have
( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ 2 − ⟨ 𝐜 i , 𝐝 j ⟩ 2 ) 2 \displaystyle(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle^{2}-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2})^{2}
= ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ + ⟨ 𝐜 i , 𝐝 j ⟩ ) 2 ​ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ ) 2 \displaystyle=(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle+\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle)^{2}(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle)^{2}
= ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ + 2 ​ ⟨ 𝐜 i , 𝐝 j ⟩ ) 2 ​ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ ) 2 \displaystyle=(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle+2\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle)^{2}(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle)^{2}
≤ ( 1 + C ) ​ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ ) 4 + 4 ​ ( 1 + 1 / C ) ​ ⟨ 𝐜 i , 𝐝 j ⟩ 2 ​ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ ) 2 \displaystyle\leq(1+C)(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle)^{4}+4(1+1/C)\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2}(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle)^{2}
with probability 1 1 for any C ≥ 1 C\geq 1 . Since both LHS and RHS are non-negative random variables, we obtain that
‖ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ 2 − ⟨ 𝐜 i , 𝐝 j ⟩ 2 ) 2 ‖ L t / 2 \displaystyle\|(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle^{2}-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2})^{2}\|_{L^{t/2}}
≤ ( 1 + C ) ​ ‖ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ ) 4 ‖ L t / 2 + 4 ​ ( 1 + 1 / C ) ​ ⟨ 𝐜 i , 𝐝 j ⟩ 2 ​ ‖ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ ) 2 ‖ L t / 2 . \displaystyle\leq(1+C)\|(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle)^{4}\|_{L^{t/2}}+4(1+1/C)\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2}\|(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle)^{2}\|_{L^{t/2}}.
Now,
‖ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ ) 4 ‖ L t / 2 \displaystyle\|(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle)^{4}\|_{L^{t/2}}
= ‖ ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ ‖ L 2 ​ t 4 \displaystyle=\|\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle\|_{L^{2t}}^{4}
≤ ε 4 ​ δ 2 / t ​ ‖ 𝐜 i ‖ 2 4 ​ ‖ 𝐝 j ‖ 2 4 \displaystyle\leq\varepsilon^{4}\delta^{2/t}\|\mathbf{c}_{i}\|_{2}^{4}\|\mathbf{d}_{j}\|_{2}^{4}
assuming that S S has ( ε , δ , 2 ​ t ) (\varepsilon,\delta,2t) -JL moment property. We also have
‖ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ ) 2 ‖ L t / 2 \displaystyle\|(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle)^{2}\|_{L^{t/2}}
= ‖ ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ − ⟨ 𝐜 i , 𝐝 j ⟩ ‖ L t 2 \displaystyle=\|\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle\|_{L^{t}}^{2}
≤ ε 2 ​ δ 2 / t ​ ‖ 𝐜 i ‖ 2 2 ​ ‖ 𝐝 j ‖ 2 2 \displaystyle\leq\varepsilon^{2}\delta^{2/t}\|\mathbf{c}_{i}\|_{2}^{2}\|\mathbf{d}_{j}\|_{2}^{2}
assuming that 𝐒 \mathbf{S} has ( ε , δ , t ) (\varepsilon,\delta,t) -JL moment property. Overall, we get
‖ ( ⟨ 𝐒 𝖳 ​ 𝐜 i , 𝐒 𝖳 ​ 𝐝 j ⟩ 2 − ⟨ 𝐜 i , 𝐝 j ⟩ 2 ) 2 ‖ L t / 2 \displaystyle\|(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i},\mathbf{S}^{\mathsf{T}}\mathbf{d}_{j}\rangle^{2}-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2})^{2}\|_{L^{t/2}}
≤ ( 1 + C ) ​ ε 4 ​ δ 2 / t ​ ‖ 𝐜 i ‖ 2 4 ​ ‖ 𝐝 j ‖ 2 4 + 4 ​ ( 1 + 1 / C ) ​ ⟨ 𝐜 i , 𝐝 j ⟩ 2 ​ ε 2 ​ δ 2 / t ​ ‖ 𝐜 i ‖ 2 2 ​ ‖ 𝐝 j ‖ 2 2 . \displaystyle\leq(1+C)\varepsilon^{4}\delta^{2/t}\|\mathbf{c}_{i}\|_{2}^{4}\|\mathbf{d}_{j}\|_{2}^{4}+4(1+1/C)\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2}\varepsilon^{2}\delta^{2/t}\|\mathbf{c}_{i}\|_{2}^{2}\|\mathbf{d}_{j}\|_{2}^{2}.
Picking C = 1 / ε C=1/\varepsilon and assuming ε ≤ 1 / 5 \varepsilon\leq 1/5 , we get that
‖ ( ⟨ 𝐒 𝖳 ​ 𝐜 i ⟩ 2 − ⟨ 𝐜 i , 𝐝 j ⟩ 2 ) 2 ‖ L t / 2 ≤ 5 ​ ε 2 ​ δ 2 / t ​ ‖ 𝐜 i ‖ 2 4 ​ ‖ 𝐝 j ‖ 2 4 . \displaystyle\|(\langle\mathbf{S}^{\mathsf{T}}\mathbf{c}_{i}\rangle^{2}-\langle\mathbf{c}_{i},\mathbf{d}_{j}\rangle^{2})^{2}\|_{L^{t/2}}\leq 5\varepsilon^{2}\delta^{2/t}\|\mathbf{c}_{i}\|_{2}^{4}\|\mathbf{d}_{j}\|_{2}^{4}.
Thus, we have
‖ ‖ ( 𝐂𝐒 ) ⊗ 2 ​ ( ( 𝐃𝐒 ) ⊗ 2 ) 𝖳 − 𝐂 ⊗ 2 ​ ( 𝐃 ⊗ 2 ) 𝖳 ‖ 𝖥 ‖ L t \displaystyle\|\|(\mathbf{C}\mathbf{S})^{\otimes 2}((\mathbf{D}\mathbf{S})^{\otimes 2})^{\mathsf{T}}-\mathbf{C}^{\otimes 2}(\mathbf{D}^{\otimes 2})^{\mathsf{T}}\|_{\mathsf{F}}\|_{L^{t}}
≤ 5 ​ ε ​ δ 1 / t ​ ∑ i , j ‖ 𝐜 i ‖ 2 4 ​ ‖ 𝐝 j ‖ 2 4 \displaystyle\leq\sqrt{5}\varepsilon\delta^{1/t}\sqrt{\sum_{i,j}\|\mathbf{c}_{i}\|_{2}^{4}\|\mathbf{d}_{j}\|_{2}^{4}}
≤ 5 ​ ε ​ δ 1 / t ​ ‖ 𝐂 ⊗ 2 ‖ 𝖥 ​ ‖ 𝐃 ⊗ 2 ‖ 𝖥 . \displaystyle\leq\sqrt{5}\varepsilon\delta^{1/t}\|\mathbf{C}^{\otimes 2}\|_{\mathsf{F}}\|\mathbf{D}^{\otimes 2}\|_{\mathsf{F}}.
By using Markov’s inequality, we obtain that with probability ≥ 1 − δ \geq 1-\delta ,
‖ ( 𝐂𝐒 ) ⊗ 2 ​ ( ( 𝐃𝐒 ) ⊗ 2 ) 𝖳 − 𝐂 ⊗ 2 ​ ( 𝐃 ⊗ 2 ) 𝖳 ‖ 𝖥 ≤ 5 ​ ε ​ ‖ 𝐂 ⊗ 2 ‖ 𝖥 ​ ‖ 𝐃 ⊗ 2 ‖ 𝖥 . \displaystyle\|(\mathbf{C}\mathbf{S})^{\otimes 2}((\mathbf{D}\mathbf{S})^{\otimes 2})^{\mathsf{T}}-\mathbf{C}^{\otimes 2}(\mathbf{D}^{\otimes 2})^{\mathsf{T}}\|_{\mathsf{F}}\leq\sqrt{5}\varepsilon\|\mathbf{C}^{\otimes 2}\|_{\mathsf{F}}\|\mathbf{D}^{\otimes 2}\|_{\mathsf{F}}.
Appendix D Replacing Random Projections with Learnable Transformations
Our learnable polynomial sketch algorithm is stated in Algorithm  2 .
It has a similar structure as our randomized polynomial sketch stated in Algorithm  1 .
The only differences are (1) we replace random projections 𝐌 1 ​ 𝐆 1 \mathbf{M}_{1}\mathbf{G}_{1} and 𝐌 2 ​ 𝐆 2 \mathbf{M}_{2}\mathbf{G}_{2} with f 1 ​ ( 𝐌 1 ) f_{1}(\mathbf{M}_{1}) and f 2 ​ ( 𝐌 2 ) f_{2}(\mathbf{M}_{2}) respectively.
(2) We apply a tanh ⁡ ( ⋅ ) \tanh(\cdot) trick to each entry of 1 / r ⋅ [ f 1 ​ ( 𝐌 1 ) ∗ f 2 ​ ( 𝐌 2 ) ] \sqrt{1/r}\cdot[f_{1}(\mathbf{M}_{1})*f_{2}(\mathbf{M}_{2})] to make the output within a reasonable range and thus make the optimization process stable and converge.
Algorithm 2 Learnable Polynomial Sketches
function LearnablePolysketchWithNegativity ( 𝐀 ∈ ℝ k × m , r , p ) (\mathbf{A}\in\mathbb{R}^{k\times m},r,p)
// Analog of PolysketchWithNegativity .
If p = 1 p=1 , return 𝐀 \mathbf{A}
𝐌 1 \mathbf{M}_{1} = LearnablePolysketchWithNegativity ( 𝐀 , r , p / 2 ) (\mathbf{A},r,p/2)
𝐌 2 \mathbf{M}_{2} = LearnablePolysketchWithNegativity ( 𝐀 , r , p / 2 ) (\mathbf{A},r,p/2)
Return r ⋅ tanh ⁡ ( 1 / r ⋅ [ f 1 ​ ( 𝐌 1 ) ∗ f 2 ​ ( 𝐌 2 ) ] ) ∈ ℝ k × r \sqrt{r}\cdot\tanh\left(\sqrt{1/r}\cdot[f_{1}(\mathbf{M}_{1})*f_{2}(\mathbf{M}_{2})]\right)\in\mathbb{R}^{k\times r}
end function
function LearnablePolysketchNonNegative ( 𝐀 ∈ ℝ k × m , r , p ) (\mathbf{A}\in\mathbb{R}^{k\times m},r,p)
// Analog of PolysketchNonNegative .
𝐌 \mathbf{M} = LearnablePolysketchWithNegativity ( 𝐀 , r , p / 2 ) (\mathbf{A},r,p/2)
Return 𝐌 ⊗ 2 ∈ ℝ k × r 2 \mathbf{M}^{\otimes 2}\in\mathbb{R}^{k\times r^{2}} .
end function
Each f 1 ​ ( ⋅ ) , f 2 ​ ( ⋅ ) f_{1}(\cdot),f_{2}(\cdot) has the same dense network structure but different learnable parameters.
The network has output dimension r r and 3 3 hidden layers with size [ 8 ​ r , r , 8 ​ r ] [8r,r,8r] .
We apply an activation function gelu ⁡ ( ⋅ ) \mathrm{gelu}(\cdot) after the first and the third hidden layer.
We apply an layer normalization before the input and the second hidden layer.
Therefore, each network only has roughly 8 ​ h ​ r + 24 ​ r 2 8hr+24r^{2} or 32 ​ r 2 32r^{2} number of parameters.
The entire learnable polynomial sketch only contains p − 2 p-2 learnable networks.
Since all attention heads share the same learnable polynomial sketch within an attention layer, the number of increased learnable parameters is negeligible in comparison with the entire model.
Note that we did not take much time to optimize the network structure.
It is likely that better network structures exist.
We leave the question of finding a better network structure as a future work.
Appendix E Perplexity Results on PG-19 and Wiki-40B
We train GPT-2 small scale models on PG-19 and Wiki-40B datasets at various context lengths. We use the same training recipe that we described in Section  4 and train the models for 125k steps with a batch size of 1M tokens. For each of PG-19 and Wiki-40B datasets, we obtain a SentencePiece vocabulary of size 32k and train the models using the respective tokenizer.
We measure test perplexities of each of the models in Tables  2 and 3 . We can see that the Polysketch attention model (learned + local) equipped with one additional layer beats the softmax attention models at all context lengths. We also note that Polysketch attention models, even without local attention, also achieve perplexities close to that of softmax models at all context lengths. These experiments show that our attention mechanism can scale to large context lengths without significant model quality loss.
The training latencies are shown in Table  4 .
As we observed that all kernel based approaches equipped with our fast lower triangular multiplication approach are significantly faster than non-kernel based methods.
Notably, Polysketch (learned + local, r=64) achieves 1.1x speed up in comparison with the FlashAttention (block size 512) on 32k context length, and Polysketch (learned + local, r=32) achieves 2x speed up in comparison with the FlashAttention (block size 512) on 32k context length.
Both Polysketch (learned + local, r=32) and Polysketch (learned + local, r=64) have lower perplexity than the softmax attention.
Polysketch (learned + local, r=64) has the lowest test perplexity.
512
1k
2k
4k
8k
16k
32k
Non-kernel based methods, 12 layers
Softmax (using FlashAttention)
13.57
12.75
12.23
11.88
11.65
11.57
11.55
Polynomial (deg=2)
13.84
13.10
12.75
12.61
12.72
OOM
OOM
Polynomial (deg=4)
13.58
12.76
12.26
12.00
11.85
OOM
OOM
Polynomial (deg=8)
13.56
12.71
12.16
11.86
11.64
OOM
OOM
Kernel based methods, 13 layers
Polysketch (random, r = 32)
14.31
13.74
13.40
13.26
13.41
13.79
14.75
Polysketch (random, r = 64)
14.00
13.35
13.03
12.84
12.92
13.18
13.66
Polysketch (learned, r = 32)
13.49
12.74
12.34
12.16
12.21
12.40
12.79
Polysketch (learned, r = 64)
13.33
12.60
12.10
11.90
11.86
11.94
12.19
Polysketch (random + local, r = 32)
13.37
12.58
12.23
12.01
11.95
11.90
12.16
Polysketch (random + local, r = 64)
13.37
12.58
12.24
11.98
11.93
11.96
11.91
Polysketch (learned + local, r = 32)
13.37
12.58
12.09
11.75
11.55
11.46
11.47
Polysketch (learned + local, r = 64)
13.37
12.58
12.03
11.69
11.44
11.38
11.34
Performer (2048 features)
14.30
13.68
13.56
13.50
13.49
13.73
14.17
Table 2 : Perplexities on the test split of PG19 when the models are trained on PG19 dataset
512
1k
2k
4k
8k
16k
32k
Non-kernel based methods, 12 layers
Softmax (using FlashAttention)
15.82
15.04
14.61
14.40
14.35
14.34
14.35
Polynomial (p=2)
16.24
15.58
15.38
15.41
15.60
OOM
OOM
Polynomial (p=4)
15.85
15.11
14.75
14.59
14.59
OOM
OOM
Polynomial (p=8)
15.81
15.00
14.56
14.36
14.32
OOM
OOM
Kernel based methods, 13 layers
Polysketch (random, r = 32)
16.84
16.35
16.20
16.28
16.52
17.05
17.84
Polysketch (random, r = 64)
16.32
15.73
15.72
15.88
16.01
16.44
17.45
Polysketch (learned, r = 32)
15.84
15.20
14.95
14.91
15.06
15.52
15.93
Polysketch (learned, r = 64)
15.65
14.96
14.62
14.58
14.70
14.95
15.35
Polysketch (random + local, r = 32)
15.63
14.86
14.60
14.50
14.52
14.65
14.68
Polysketch (random + local, r = 64)
15.63
14.86
14.58
14.52
14.43
14.62
14.54
Polysketch (learned + local, r = 32)
15.63
14.86
14.46
14.28
14.24
14.23
14.32
Polysketch (learned + local, r = 64)
15.63
14.86
14.43
14.26
14.18
14.24
14.29
Performer (2048 features)
16.75
16.18
16.14
16.37
16.64
17.16
18.40
Table 3 : Perplexities on the test split of Wiki-40B when the models are trained on Wiki-40B dataset
512
1k
2k
4k
8k
16k
32k
Softmax
6.00
4.95
3.65
1.95
1.19
OOM
OOM
FlashAttention
(Block size 256 x 256)
4.78
4.09
3.25
2.31
1.47
0.85
0.45
FlashAttention
(Block size 512 x 512)
5.46
5.0
4.4
3.65
2.7
1.8
1.03
Polynomial
(p=2, 4, 8)
5.74
4.74
3.55
2.16
1.20
OOM
OOM
Polysketch
(random, 13 layers, r = 32)
5.25
4.31
3.66
3.54
3.39
3.25
2.56
Polysketch
(random, 13 layers, r = 64)
5.06
4.20
2.50
2.23
2.06
1.95
1.55
Polysketch
(learned, 13 layers, r = 32)
3.16
2.82
2.45
2.40
2.33
2.26
2.00
Polysketch
(learned, 13 layers, r = 64)
2.17
1.97
1.37
1.35
1.33
1.29
1.13
Polysketch
(random + local, 13 layers, r = 32)
5.35
4.40
3.24
3.2
3.14
3.11
2.71
Polysketch
(random + local, 13 layers, r = 64)
5.35
4.40
2.09
2.00
1.91
1.82
1.60
Polysketch
(learned + local, 13 layers, r = 32)
5.35
4.40
2.27
2.27
2.20
2.19
1.98
Polysketch
(learned + local, 13 layers, r = 64)
5.35
4.40
1.31
1.31
1.30
1.26
1.12
Performer
(2k features
+ Fast lower triangular multiplications)
2.21
1.58
1.39
1.36
1.33
1.32
1.18
Performer
(256 features (default)
without Fast lower triangular multiplications)
0.44
0.40
0.36
0.29
0.21
0.14
0.08
Table 4 : Training steps/sec of different attention mechanisms at various context lengths ( higher is faster ). For context lengths 512 and 1k, we compute the full attention matrix in Polysketch and Performer attention without using the linearization technique. These models are all GPT-2-like small scale models. Each batch contains 1M tokens in total.
E.1 Training Latency Comparison
The main advantage of linear transformers is that their training latency remains the same across different context lengths given that we use the same “batch size” (tokens per training step) for all the context lengths. To show that it is the case, we report the training latencies (in terms of steps/sec) of our models and other attention mechanisms in Table  4 . Using the same batch size across different context lengths, we note that the steps/sec of linear transformers such as Polysketch and Performer remain almost constant whereas the steps/sec of quadratic-time transformers decreases with increasing context lengths. The results show that, depending on the model structure, models using our Polysketch attention mechanism are significantly faster to train than models using a quadratic attention mechanism such as softmax (implemented via FlashAttention) at long context lengths .
Appendix F Experiments with Synthetic Tasks
For both synthetic experiments, We train a small 2-layer transformer.
Each attention layer contains 8 attention heads where each has head size 16.
For Polysketch attention, we choose r=32 and the block size b = 1024 b=1024 for fast lower triangular multiplication (Section  3.1 ).
F.1 Selective Copying
Recently, Gu & Dao (2023) have used selective copying task as a yard stick for measuring content aware reasoning capabilities and the memorization abilities of the models. In this task, the model is required to memorize colored blocks that appear in the context and the model needs to output the colored blocks in the same order at the end. See ( Gu & Dao, 2023 ) for a more detailed description of this task.
We generate 64k random examples used for training.
Each batch has 64 examples.
We train for 400k steps in total without otherwise specified.
Using a similar training recipe as in their paper, we train small two layer models using different attention mechanisms to solve these tasks at context lengths 4k, 16k, and 32k. We report our results in Table  5 . We see that polynomial and Polysketch attention manage to learn to solve the selective copying task though the accuracy of Polysketch is a bit worse at 16k context length with the same training recipe as other models. We found that with a different learning rate schedule, Polysketch attention also manages to solve the selective copying task at a context length 16k with an accuracy of 99.44% thus showing that there may not be any loss in matching the reasoning capabilities of the softmax attention mechanism. This suggests that Polysketch attention may require different learning rate schedules to obtain the optimal performance as compared to softmax transformers.
We also find that at a context length of 32k, Polysketch attention learns to solve 95.29% of test examples after 800k steps of training. In all our experiments, we observe sudden spike in the accuracies of the models indicating the point where the model learns to solve the task, see e.g., Figure  5 .
4k
16k
32k
Softmax
99.73 %
98.17%
0%
Polynomial (degree=4)
99.90%
97.97%
0%
Polynomial (degree=8)
99.90%
97.65%
0%
Polysketch (learned + local)
99.16%
92.75%
0%
Polysketch (learned + local)
(different learning rate schedule)
-
99.44%
87.16%
Table 5 : % of 4096 examples on which the models succeeded to perfectly output the colored blocks in the context in the same order.
Figure 5 : The test accuracy during training Polysketch (learned + local) on the selective copying task of 32k context length.
The x-axis is the number of steps trained and the y-axis is the test accuracy.
We observe that the model suddenly learns the pattern at some point during the training.
F.2 Induction heads
Olsson et al. (2022) have proposed induction heads task as a way to identify and explain the in-context learning capabilities of language models. This task requires the model to output the token that appears immediately after a special token that appears in the context exactly once at an arbitrary position.
We generate 64k random examples used for training.
Each batch contains 64 examples.
Each position is a random token from a vocabulary of size 16.
We replace a random position except the last 3 tokens with a special token.
We replace the second to the last token with a special token.
We replace the last token with the token appeared directly after the first special token.
The total number of training steps is 400k.
We consider context lengths 128 and 256. We observe that all the models (softmax, degree 4 polynomial, degree 8 polynomial and Polysketch with sketch size 16 and 32) are able to solve (accuracy > 99.95%) the task at a context length of 128 and all of them fail to solve (accuracy around 1/16, i.e., random guessing) the task at a context length 256 under the same optimization configuration.
C4
HellaSwag
PIQA
Physics
Perplexity ↓ \downarrow
0-shot ↑ \uparrow
5-shot ↑ \uparrow
0-shot ↑ \uparrow
5-shot ↑ \uparrow
0-shot ↑ \uparrow
5-shot ↑ \uparrow
GPT-2 Small style, 100M-scale, 12 layers default, Context Length 8192, 30k training steps
Softmax
20.11
28.0
28.8
61.8
62.8
20.5
30.1
Polynomial (degree 4)
20.66
28.4
28.6
60.4
61.0
24.4
30.1
Polynomial (degree 8)
20.05
27.6
27.4
59.8
60.0
20.5
23.1
Polysketch (learned, r = 64)
21.16
27.8
28.0
60.4
61.2
29.6
33.6
Polysketch (learned, 13 layers, r = 64)
20.93
28.6
28.2
62.0
61.8
30.1
35.8
Polysketch (learned + local, r = 64)
20.30
28.4
27.8
61.6
62.8
27.9
34.9
Polysketch (learned + local, 13 layers, r = 64)
19.91
28.4
27.6
61.2
61.0
31.0
30.5
Polysketch (learned, r = 32)
22.31
27.0
26.6
59.8
61.8
35.3
34.4
Polysketch (learned, 13 layers, r = 32)
22.15
28.8
28.2
59.8
60.0
32.3
31.0
Polysketch (learned + local, r = 32)
20.28
28.4
28.4
59.6
61.4
29.6
31.4
Polysketch (learned + local, 13 layers, r = 32)
19.94
28.6
28.2
60.4
61.2
29.2
30.5
GPT-2 Medium style, 300M-scale, 24 layers default, Context Length 8192, 30k training steps
Softmax
15.97
32.0
31.6
61.8
63.4
25.3
29.2
Polynomial (degree 4)
16.46
29.2
29.8
63.2
64.4
30.5
33.6
Polynomial (degree 8)
16.12
31.4
31.4
64.2
64.0
27.0
28.3
Polysketch (learned)
17.18
29.2
30.0
62.8
64.0
27.0
31.0
Polysketch (learned, 26 layers, r = 64)
17.06
29.8
31.0
64.8
64.6
28.3
30.1
Polysketch (learned + local, r = 64)
16.14
31.6
32.6
64.6
64.4
27.9
31.4
Polysketch (learned + local, 26 layers, r = 64)
15.95
31.8
31.4
63.8
66.0
20.0
27.9
Polysketch (learned, r = 32)
17.81
30.4
30.4
60.2
61.6
34.4
34.0
Polysketch (learned, 26 layers, r = 32)
17.47
29.2
30.2
61.6
62.0
28.3
31.4
Polysketch (learned + local, r = 32)
16.20
31.6
33.0
65.8
65.8
31.8
28.8
Polysketch (learned + local, 26 layers, r = 32)
16.02
31.8
31.8
64.4
65.0
27.5
31.4
Table 6 : We compare the accuracies(%, higher the better) of different models (all trained for 30k training steps) on three different Q/A tasks. HellaSwag and Physics tasks have 4 choices and PIQA task has 2 choices. We also report the perplexities (lower the better) on the validation split of C4 dataset.
Bolding indicates the best model in the task, underlining indicates beating softmax attention.
Appendix G Experiments on Downstream Tasks
Additional training details.
We train all models from scratch on the C4 dataset using a SentencePiece tokenizer trained on C4 with a vocabulary size of 32,000. We use a batch size of 0.5M tokens per training step and a peak learning rate of 3e-4. We use a linear learning rate schedule to warmup the learning rate for the first 10% of iterations and then again use a linear learning rate schedule to decay the learning rate. We use Adam optimizer with weight decay parameters ( β 1 = 0.95 , β 2 = 0.98 ) (\beta_{1}=0.95,\beta_{2}=0.98) in all our experiments.
The training latencies of small scale models on 8k context length are:
1.
Softmax (without FlashAttention): 2.40 step/sec.
2.
Polynomial (p=4,8): 2.65 step/sec.
3.
Polysketch (learned, r=64, 12 layers): 2.71 step/sec.
4.
Polysketch (learned, r=32, 12 layers): 4.68 step/sec.
5.
Polysketch (learned, r=64, 13 layers): 2.49 step/sec.
6.
Polysketch (learned, r=32, 13 layers): 4.34 step/sec.
7.
Polysketch (learned + local, r=64, 12 layers): 2.70 step/sec.
8.
Polysketch (learned + local, r=32, 12 layers): 4.42 step/sec.
9.
Polysketch (learned + local, r=64, 13 layers): 2.48 step/sec.
10.
Polysketch (learned + local, r=32, 13 layers): 4.12 step/sec.
Note that the difference between above training latencies and those presented in Table  4 is due to the different number of tokens per batch (0.5M vs 1M).
The training latencies of medium scale models on 8k context length are reported as follows:
1.
Softmax (without FlashAttention): 0.87 step/sec.
2.
Polynomial (p=4,8): 0.89 step/sec.
3.
Polysketch (learned, r=64, 24 layers): 0.99 step/sec.
4.
Polysketch (learned, r=32, 24 layers): 1.62 step/sec.
5.
Polysketch (learned, r=64, 26 layers): 0.92 step/sec.
6.
Polysketch (learned, r=32, 26 layers): 1.52 step/sec.
7.
Polysketch (learned + local, r=64, 24 layers): 0.98 step/sec.
8.
Polysketch (learned + local, r=32, 24 layers): 1.59 step/sec.
9.
Polysketch (learned + local, r=64, 26 layers): 0.91 step/sec.
10.
Polysketch (learned + local, r=32, 26 layers): 1.46 step/sec.
For large scale models, since the context length is only 2k (recall that as we mentioned earlier, non-kernel based methods are either too slow or facing OOM issues for longer context length for the large-scale), the running time of kernel based methods do not take advantage from linearization.
The purpose is to compare the model quality only.
So we omit the training latencies of large scale models here.
Additional results.
The results similar to Table  1 but for the models trained on only 30k steps is shown in Table  6 .
G.1 Scaling with Model Sizes
From the results in Table  1 and Table  6 , we have the following main observations: (i) Polysketch attention (learned + local) closely matches the performance and sometimes outperforms models trained with softmax attention.
(ii) Models trained with Polysketch attention improve with increasing model sizes showing promise to be a replacement for softmax even in the largest models to achieve lower training latencies without significant performance issues .
(iii) Strong performance of learned Polysketch attention, without relying on local attention , shows the capability of our proposed attention mechanism and that the results that we obtain with learned+local Polysketch attention are not just due to using exact polynomial attention within the blocks .
Appendix H Model Sizes for Each Attention Mechanism
In this section, we include the sizes of all models that we trained.
H.1 Small scale models
The default configuration has 12 layers, 12 attention heads per layer, each attention head has head size 64.
The number of parameters of each model is stated as the following.
12 layer models:
1.
Softmax, Polynomial (degree = 2, 4 & 8): 110M
2.
Polysketch (learned, sketch size = 64, 12 layers), Polysketch (learned + local, sketch size = 64, 12 layers): 113M
3.
Polysketch (learned, sketch size = 32, 12 layers), Polysketch (learned + local, sketch size = 32, 12 layers): 111M
13 layer models:
1.
Polysketch (learned, sketch size = 64, 13 layers), Polysketch (learned + local, sketch size = 64, 13 layers): 120M
2.
Polysketch (learned, sketch size = 32, 13 layers), Polysketch (learned + local, sketch size = 32, 13 layers): 118M
3.
Polysketch (random, sketch size = 32, 64, 13 layers), Polysketch (random + local, sketch size = 32, 64, 13 layers), Performer (2k features): 117M
H.2 Medium scale models
The default configuration has 24 layers, 16 attention heads per layer, each attention head has head size 64.
The number of parameters of each model is stated as the following.
24 layer models:
1.
Softmax, Polynomial (degree = 4, 8): 337M
2.
Polysketch (learned, sketch size = 64, 24 layers), Polysketch (learned + local, sketch size = 64, 24 layers): 341M
3.
Polysketch (learned, sketch size = 32, 24 layers), Polysketch (learned + local, sketch size = 32, 24 layers): 337M
26 layer models:
1.
Polysketch (learned, sketch size = 64, 26 layers), Polysketch (learned + local, sketch size = 64, 26 layers): 367M
2.
Polysketch (learned, sketch size = 32, 26 layers), Polysketch (learned + local, sketch size = 32, 26 layers): 362M
H.3 Large scale models
The default configuration has 36 layers, 20 attention heads per layer, each attention head has head size 64.
The number of parameters of each model is stated as the following.
36 layer models:
1.
Softmax, Polynomial (degree = 4, 8): 748M
39 layer models:
1.
Polysketch (learned, sketch size = 64, 39 layers), Polysketch (learned + local, sketch size = 64, 39 layers): 817M
2.
Polysketch (learned, sketch size = 32, 39 layers), Polysketch (learned + local, sketch size = 32, 39 layers): 811M
Appendix I Reciepe of Transformer++
We add sinusoidal position embeddings  ( Vaswani et al., 2017 ) to the input embeddings and use Rotary Position Embeddings (RoPE)  ( Su et al., 2021 ) at all attention heads.
We use Gated Linear Units ( Dauphin et al., 2017 ; Shazeer, 2020 ) with an expansion factor of 4 as the FeedForward layer in the network.
We use GELU as the non-linearity.
All models are trained using Adam optimizer with weight decay and a peak learning rate of 7e-4.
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