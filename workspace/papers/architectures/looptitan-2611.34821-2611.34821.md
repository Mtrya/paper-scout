<!-- page 1 of 45 -->

arXiv:2611.34821v1 [cs.LG] 25 Nov 2026

LoopTitan

上海人工智能实验室Shanghai Artificial Intelligence Laboratory

# LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Zichen Tian<sup>1,2</sup> †, Yudong Lu<sup>1</sup>, Xuansheng Wu<sup>1</sup>, Na Zou<sup>1</sup>, Xia Hu<sup>1</sup>, Guanchu Wang<sup>1\*</sup>, Qianru Sun<sup>2 1</sup>Shanghai Artificial Intelligence Laboratory <sup>2</sup>Singapore Management University

[Homepage](https://datamllab.github.io/LoopTitan/) [Hugging Face](https://huggingface.co/NaturalScale) [GitHub](https://github.com/datamllab/LoopTitan)

## ABSTRACT

Looped Mixture-of-Experts (MoE) architectures revisit layer parameters across depths. This design increases effective depth without adding parameters. Recent looped MoE studies report substantial gains over the standard MoE at matched budgets (parameters, FLOPs and KV cache). However, the reported gains still confound parameter revisit with other design choices, e.g., network shape and residual scale. We ask, **what does parameter revisit itself buy?**

Using matched non-revisit controls, we find that **parameter revisit itself buys almost nothing**. We argue that **revisit only offers a freedom an MoE already has**, i.e., trading experts for depth (more layers, fewer experts each) at fixed parameters. First, at matched budgets, we decompose the stateof-the-art looped recipe into key design choices, with revisit last. **A non-revisit control retains all the gain.** Most of the gain comes from network shape (a deeper, narrower stack with finer experts), and the rest from residual scale. We prove this scale acts as a lower learning rate on revisited layers. This helps under AdamW’s uneven layer step sizes, but disappears under the Muon optimizer, which keeps them nearly equal. Second, beyond matched budgets, we evaluate revisit by adding compute at fixed parameters. One extra visit gains more than doubling the experts. Yet without revisit, a deeper standard MoE at equal parameters and compute obtains **90.2%** of that gain under Muon.

Overall, the gains come from network shape, the optimizer and added compute, which a standard MoE can adopt. Accordingly, we propose **LoopTitan-Base** as a stronger MoE baseline for evaluating looped architectures. Under Muon, it matches the state-of-the-art looped recipe without revisit or residual scale.

We open-source our infrastructure **LoopTitan** for budget-matched looped MoE research and release 17 pretrained models (including **LoopTitan-Base** and the non-revisit control). Our full experiment record is public as GitHub issues, with predictions pre-registered and the full exploration history kept. This is our Phase 1 technical report, laying the foundation for follow-up studies.

## 1 Introduction

Mixture-of-Experts (MoE) architectures [14, 38] power leading language models [11, 43]. By activating only a few experts per token, MoEs scale stored parameters at nearly constant compute (expert

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">† Work done during an internship at Shanghai Artificial Intelligence Laboratory.</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">Corresponding author: Guanchu Wang.</span></small>

1

<!-- page 2 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

![Chart block](doc:b9f1bf2/tier:basic/page:2/block:2)

Figure 1 At matched budgets, all of the looped recipe’s gain precedes parameter revisit, arising from network shape and, under AdamW, residual scaling. Each row cumulatively applies the next component of the recipe to the model above at matched budgets, with each bar starting where the previous row ends. Bars report three-seed mean changes in test loss (mBPB, 0.001 bits per byte), where negative values denote gains and gray bars mark costs. The non-revisit control matches the looped MoE’s computed depth using independent parameters (Fig. B2 decomposes each grouped row into individual steps). Shaded bands on the revisit row span ±2.1 (AdamW) and ±1.0 mBPB (Muon) around the non-revisit control (two standard errors). All models have 1.3B stored parameters and train on 5B tokens

scaling) [1]. Conversely, looped Transformers [16, 36, 50] revisit layer parameters across depths [12, 28], scaling effective depth and compute without adding stored parameters. Combining both designs, a growing line of work develops looped MoEs [7, 8, 10, 15, 17, 18, 22, 26, 27, 30, 40, 41] and treats visits (passes over revisited layers) as a new scaling axis [8, 17, 27, 41].

Recent studies report substantial gains for looped MoEs over standard MoEs even at matched stored parameters and compute [7, 22, 26]. The state-of-the-art recipes further match the KV cache [18, 40] and retain revisit gains across sparsity levels and scales up to 54B non-embedding parameters. However, these reported gains still confound parameter revisit with accompanying design choices (Fig. 1), i.e., matching budgets force network shape into a deeper, narrower stack with finer experts. They also apply residual scaling (by 1/2 [40] or learned [18]). We therefore ask, **what does parameter revisit itself buy an MoE?**

Using matched non-revisit controls both at matched budgets and with added compute, we find that **parameter revisit itself buys almost nothing**. We argue that **revisit offers a freedom an MoE already has**: unlike dense models where revisit decouples per-token compute and stored parameters [25], MoE already decouples the two [1], allowing an MoE to trade experts for depth (more layers, fewer experts each) at fixed stored parameters.

First, at matched budgets (stored parameters, compute and KV cache), we decompose the state-of-the-art looped recipe from a standard MoE into sequential key design choices, i.e., the network shape change, expert layout, residual scaling, and parameter revisit last (Fig. 1). The model just before revisit is our non-revisit control. It matches the looped MoE in computed layers, residual scaling and budgets, but every layer has its own parameters, so each of its 12 middle layers holds half the experts. As Fig. 1 shows, **the non-revisit control retains all of the recipe’s gain**. Under AdamW [34], the looped MoE lowers test loss by 6.3 mBPB over the standard MoE and the non-revisit control lowers it by 7.0 mBPB, whereas adding revisit slightly raises loss (+**0.7 mBPB**, within the ±2.1 mBPB noise band). Most of the gain comes from the shape change (4.5 mBPB), and the expert layout and residual scaling add 2.6 mBPB. Across training lengths (5B to 20B tokens) and model sizes (1.3B to 3.0B stored parameters), the shape change remains the largest contributor (3.8 to 6.9 mBPB), and revisit stays within noise up to 24B tokens (Tab. 1).

2

<!-- page 3 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

To explain the remaining gain, we prove that residual scaling is equivalent to an optimizer setting (a joint rescaling of initialization, learning rate and weight decay, details in Proposition 1), an instance of a known parametrization symmetry [5, 45]. Consequently, residual scaling does not need parameter revisit, e.g., Even on the non-revisit control, it lowers the loss by 3.6 mBPB under AdamW (Fig. 3a). Because AdamW normalizes updates entrywise [4], a single global learning rate induces uneven layer step sizes (Tab. C3), which a lower effective learning rate on the scaled layers can offset. By contrast, the Muon optimizer [23, 33] normalizes whole-matrix updates and equalizes step sizes across layers, so we hypothesize that it needs no per-layer rescaling. As Fig. 1 confirms, under Muon, residual scaling’s gain disappears and the recipe’s total gain drops from 6.3 to 3.2 mBPB, all of which the non-revisit control still retains (revisit itself, +0.6 mBPB). Moreover, switching the standard MoE from AdamW to Muon alone outperforms the entire looped recipe under AdamW by **3.7 times** (23.6 against 6.3 mBPB). These findings hold across our tested scales up to 3.0B stored parameters and 24B tokens.

Second, beyond matched budgets, we evaluate revisit by adding compute at fixed stored parameters. Applying one extra visit to a standard MoE’s middle layers (+31% compute) gains more under Muon than doubling the experts at fixed compute (11.5 against 9.3 mBPB). Yet without revisit, a deeper control at equal parameters and compute obtains **90.2%** of that gain (10.4 mBPB, Fig. 4). Like the non-revisit control, the deeper control uses independent parameters and trades experts per layer (42 instead of 64) for additional layers, leaving revisit itself with only 1.1 mBPB (about one-tenth of the gain).

Overall, the gains come from network shape, the optimizer and added compute, all of which a standard MoE can adopt. Accordingly, we propose **LoopTitan-Base** as a stronger MoE baseline for evaluating looped architectures (Fig. 5). Without revisit or residual scaling, **LoopTitan-Base** already matches the state-of-the-art looped MoE under Muon (0.2 mBPB difference).

We open-source our infrastructure **LoopTitan** for budget-matched looped MoE research and release 17 pretrained models, including **LoopTitan-Base** and the non-revisit control. **LoopTitan** unifies nine published looped recipes as configurations of a single model and verifies parameter, compute and KV-cache budgets before training (details in Section 7 and Appendix E). Future looped designs can thus be specified as one configuration and benchmarked directly against **LoopTitan-Base** and a matched non-revisit control. Alongside the codebase, we publish our full experiment record (482 runs, 12 studies) as GitHub issues from an auditable collaboration of researchers and AI agents, with pre-registered criteria and the full exploration history, including failed hypotheses (details in Appendix E.3). This is our Phase 1 technical report, establishing the controlled baseline and open infrastructure for our follow-up studies.

## 2 Isolating revisit

The loss difference between a looped model and its non-revisit control measures the value of revisit. Beyond matched budgets, where revisit adds compute, we construct a non-revisit deeper control at equal parameters and compute. All models are configurations of **LoopTitan**, our open looped-MoE infrastructure (details in Section 7).

3

<!-- page 4 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

## a Matched budgets

![Image block](doc:b9f1bf2/tier:basic/page:4/block:3)

b Compute scaling

![Image block](doc:b9f1bf2/tier:basic/page:4/block:5)

Figure 2 Matched non-revisit controls remove parameter revisit by trading experts per layer for independent layers, both at matched budgets (a) and with added compute (b). a At matched budgets, the non-revisit control matches the looped MoE in resources, computed depth and residual scaling, using independent parameters. b With added compute, the deeper control matches an extra visit’s compute via additional layers with independent parameters, fewer experts each and no residual scaling. Bars depict layers (height indicates hidden width), and each dot represents eight experts. ×2 denotes revisit and ×1/2 denotes residual scaling. Resource changes (stored parameters, compute and inference cache) are reported relative to MoE-12.

## 2.1 The looped recipe

A looped MoE computes its middle layers repeatedly with the same parameters (parameter revisit). Each pass is a visit. A standard MoE computes each layer once with independent parameters. In both models, each layer adds attention and MoE branches to the residual stream h,

$$
h \gets h + a   \mathrm { A t t n } \big ( \mathrm { N o r m } ( h ) \big ) , \qquad h \gets h + a   \mathrm { M o E } \big ( \mathrm { N o r m } ( h ) \big ) ,\tag{1}
$$

with residual scale a = 1 by default. Each branch ends in an output projection.

Matched budgets keep stored parameters, compute and inference cache each within 5% of the standard MoE at the same scale. Stored parameters exclude the embedding and output head and count once across visits. We measure compute as training FLOPs and inference cache as KV cache, both per token. Like SMELT [40], we match all three resources (Appendix A.2). A revisited layer counts toward compute and cache at each visit. Revisit therefore saves only stored parameters, and extra visits cost compute.

Extra visits increase depth, and the state-of-the-art recipe chooses its depth by ablation [40]. The recipe narrows the model to match compute and restores stored parameters with finer experts (more in total, each smaller). Our looped MoE applies this recipe to MoE-12, a 12-layer standard MoE of width 1280 with 64 experts of width 432 per layer (Tab. A1). SMELT [40] trains a standard MoE at 85% sparsity with 0.2B active parameters per token. MoE-12 matches that model in layers, width, expert count, top-k and stored parameters (Tab. A3). The recipe also sets residual scale a = 1/2 on revisited layers at every visit (residual scaling). Following the Loop-µP analysis, the recipe uses this scale to keep shared layers’ correlated outputs from inflating the residual stream [39, 40]. Comparing directly with MoE-12 therefore cannot separate revisit from the shape change and residual scaling.

## 2.2 A non-revisit control

At matched budgets, we apply the recipe to MoE-12 in five steps, with revisit last (Tab. A1). The first two steps form the shape change (finer experts and a deeper, narrower stack). They yield MoE-18 (18 layers of width 1056, each with 58 experts of width 384). The third step gives MoE-18 the recipe’s expert layout (more experts in the outer layers than in the middle ones), with six outer layers of 88 experts and 12 middle layers of 44. The fourth adds residual scaling to these middle layers. The

4

<!-- page 5 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

fifth, revisit, replaces them with six 88-expert layers computed twice. The model before revisit is the non-revisit control.

The non-revisit control matches the looped MoE in resources and computed layers, but uses inde pendent parameters (Fig. 2a). The Foil study names such a control as missing [41]. The looped MoE and the non-revisit control compute 18 layers of width 1056 with identical attention, expert width, top-8 routing, residual scaling and training. They differ in whether middle layers share parameters. Without revisit, the same stored experts span twice as many middle layers, so each holds 44 experts instead of 88. The looped MoE reaches this depth by revisit and the non-revisit control by spreading experts over more layers. Therefore, the looped MoE’s loss minus the non-revisit control’s measures revisit itself. Six extra attention blocks give the non-revisit control 1.1% more parameters, favoring it.

## 2.3 A deeper control for added compute

MoE-12 + 1 visit computes the middle six layers of MoE-12 twice with residual scaling (Fig. 2b). The extra visit adds +31% compute and +50% KV cache at fixed stored parameters. The deeper control matches this compute and cache without revisit, using 18 layers of width 1280 with independent parameters. Each layer holds 42 experts instead of $6 4 ,$ so stored parameters stay fixed. Unlike the non-revisit control, the deeper control has neither the recipe’s expert layout nor residual scaling. Doubling the experts is the reference for expert scaling. MoE-12 + 2× experts doubles experts per layer, with +97% stored parameters at fixed compute and cache.

## 2.4 Training and how to read a difference

**Optimizers and learning rates.** We run every matched-budget comparison under both AdamW [34] and Muon [23, 33]. Muon runs optimize attention and expert matrices with Muon and other param eters with AdamW (Tab. A2). Grid searches over full 5B-token runs of MoE-12 and the looped MoE calibrate one peak learning rate per optimizer (Appendix B.2). The searches on both models select 1.2e−3 under AdamW and 1.7e−3 under Muon. All other models (including the non-revisit control and **LoopTitan-Base**) reuse these rates without search (one exception, Appendix B.10), so any tuning advantage favors MoE-12 and the looped MoE. The 10B and 20B runs keep these rates. The larger 3.0B model uses 1.7e−3 under both optimizers (Appendices A.3 and B.2).

**Main setting.** The main setting uses 1.3B stored parameters (0.2B active) and 5B tokens. For longer training, we continue the 5B runs of MoE-12, MoE-18, the non-revisit control and the looped MoE to 10B and 20B tokens. The larger model (3.0B stored parameters, 0.5B active) trains separately on 12B tokens (Tab. 1). All runs share data (DCLM-baseline [31]), tokenizer (Qwen3 [43]), batch size and schedule shape (Tab. A2).

**Reading a difference.** We report test loss in bits per byte (BPB) at the last update, using the validation split only to select learning rates. A gain is a test-loss reduction and a cost an increase, in mBPB (0.001 BPB). A difference A − B is negative when A has lower loss. MoE-12 with AdamW reaches 0.9995 BPB (seed 42), so 1 mBPB is about 0.1% of the loss.

All models use seed 42. In the main setting, nine models also use seeds 43 and 44 (Appendix B.1). Between two of these models, we report differences of three-seed means. Other differences use seed 42 for both models unless stated. A difference below two standard errors $( 2 \sqrt { s _ { A } ^ { 2 } / n _ { A } + s _ { B } ^ { 2 } / n _ { B } }$ for $n _ { A }$ and $n _ { B }$ seeds) is within noise, and we say the two models match. Otherwise, the difference is beyond noise. Here $s _ { A }$ and $s _ { B }$ are the run-to-run standard deviations under each model’s optimizer, 1.31 mBPB for AdamW and 0.62 for Muon. We estimate them separately because they differ by a

5

<!-- page 6 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

factor of two (Appendix B.1). With one or three seeds each, two standard errors are therefore 3.7 or 2.1 mBPB under AdamW and 1.7 or 1.0 under Muon.

## 3 Revisit at matched budgets

At matched budgets, parameter revisit itself contributes almost nothing. The recipe’s gain comes from the shape change and, under AdamW, residual scaling.

Table 1 Across longer training horizons and a larger 3.0B model, gains continue to arise primarily from network shape rather than parameter revisit. Entries report test-loss changes in mBPB (negative values denote gains) at each optimizer’s calibrated learning rate. Step columns correspond to the rows of Fig. 1. Total reports the looped MoE minus the standard MoE, from unrounded values. At 24B tokens, MoE-18 was not trained, so the merged cell gives the non-revisit control minus the standard MoE.

| Stored parameters | Tokens | Optimizer | Shape change | Layout + residual scaling | Revisit | Total |
| --- | --- | --- | --- | --- | --- | --- |
| 1.3B | 5B | AdamW | $- 4 . 5 \pm 1 . 1$ | $- 2 . 6 \pm 1 . 1$ | $+ 0 . 7 \pm 1 . 1$ | $- 6 . 3 \pm 1 . 1$ |
|  |  | Muon | $- 3 . 0 \pm 0 . 5$ | $- 0 . 8 \pm 0 . 5$ | $+ 0 . 6 \pm 0 . 5$ | $- 3 . 2 \pm 0 . 5$ |
|  | 10B | AdamW | -6.9 | -2.4 | +0.1 | -9.2 |
|  |  | Muon | -5.1 | +0.8 | -0.4 | -4.6 |
|  | 20B | AdamW | -6.2 | -3.0 | +1.0 | -8.2 |
|  |  | Muon | -5.2 | +0.6 | -0.4 | -5.0 |
| 3.0B | 12B | AdamW | -6.0 | -1.6 | +0.3 | -7.4 |
|  |  | Muon | -3.8 | -0.2 | -1.3 | -5.3 |
|  | 24B | AdamW |  |  | +0.8 | -6.8 |
|  |  | Muon | -4.5 |  | -1.1 | -5.7 |

At 1.3B, the shape change yields MoE-18. At 3.0B, it turns 16 layers of width 2048 into 24 of width 1672. Layout and residual scaling yield the non-revisit control (4 + 16 + 4 outer, middle and outer layers at 3.0B). Revisit yields the looped MoE. The 10B and 20B runs continue the 5B runs, and 3.0B runs train separately (learning rates in Section 2.4). In the 5B rows, cells give differences of three-seed means ± one standard error (each optimizer’s own s). Other rows use seed 42.

**The non-revisit control retains all of the recipe’s gain.** As in prior work [40], the looped MoE has substantially lower test loss than MoE-12, by 6.3 mBPB under AdamW and 3.2 mBPB under Muon (Fig. 1). The non-revisit control (without revisit) matches the looped MoE. The non-revisit control’s three-seed mean loss is lower by 0.7 mBPB under AdamW and 0.6 under Muon (Tab. 1). Both differ ences lie within two standard errors and change sign across seeds (Tab. B2). Revisit adds only this small cost (Fig. 1), so the non-revisit control retains all of the recipe’s gain. Yet the trained looped MoE uses its second visit (Appendix D.2).

**Most of the gain comes from the shape change.** At matched budgets, the shape change turns MoE-12 into MoE-18 (a deeper, narrower standard MoE with finer experts). This change gains 4.5 mBPB under AdamW (70.1% of the recipe’s gain) and 3.0 mBPB under Muon (almost all of it, Fig. 1). Under Muon, most of this gain comes from the deeper, narrower stack (seed 42, Fig. B2). Across four depths (12 to 36 layers, one seed each), 18 layers give the lowest loss under both optimizers (Fig. B3).

In SMELT’s depth sweep at MoE-12’s scale, the 18-layer standard MoE has 0.5% higher validation loss than the 12-layer model, whereas the looped model is best with 18 computed layers [40]. SMELT proposes that shared layers may be easier to optimize than an equally deep independent stack [40] (our curvature measurements in Fig. D4). Over three seeds, MoE-18 has 4.5 mBPB lower loss than MoE-12 under AdamW and 3.0 under Muon (the shape change in Tab. 1). The sweeps differ in data, learning-rate schedule and training length (up to about 1,000 tokens per active parameter in SMELT, against 24.6 for MoE-12 in ours). Why a standard MoE’s best depth differs is open.

6

<!-- page 7 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

**Under AdamW, the remaining gain comes from residual scaling.** Adding the recipe’s expert layout and residual scaling to MoE-18 yields the non-revisit control (Fig. 1). Together they gain 2.6 mBPB under AdamW (beyond noise) and 0.8 under Muon (within noise). We separate both steps with seed 42 (Fig. B2). Residual scaling gains 3.6 mBPB under AdamW and nothing under Muon (Section 4).

**With longer training and a larger model, the result holds.** Across all settings and both optimizers, the shape change gains 3.0 to 6.9 mBPB, more than any other group of steps (Tabs. 1 and B6). In the 10B-token, 20B-token and both 3.0B settings (one seed each), the revisit step lies between +1.0 and −1.3 mBPB, within two standard errors (Tab. 1). The −1.3 mBPB step comes from the larger model under Muon, where the non-revisit control obtains most of the recipe’s gain (75.3%). Doubling the 3.0B model’s training from 12B to 24B tokens leaves the revisit step within noise under both optimizers (−1.1 under Muon and +0.8 mBPB under AdamW), and the non-revisit control still obtains all of the recipe’s gain under AdamW and 80% under Muon. Whether the revisit step grows at larger model scales is open (Section 9).

## 4 Residual scaling as an optimizer setting

We prove residual scaling equivalent to an optimizer setting for the scaled layers’ output projections, so it requires no loop. In Eq. (1), each branch ends in an output projection $( W _ { \mathrm { a t t } }$ for attention, $W _ { 2 , j }$ for expert j) without bias or normalization after it, so scaling a branch’s output scales its output projections.

**Proposition 1** (Residual scaling is an optimizer setting). For $a > 0 ,$ training with either tuple below gives the same network function after every update.

$$
\underbrace { \left( a ; \; W _ { 0 } , \; \eta _ { t } , \; \lambda \right) } _ { \mathrm { r e s i d u a l \: s c a l i n g } } \quad \Longleftrightarrow \quad \underbrace { \left( 1 ; \; a W _ { 0 } , \; a   \eta _ { t } , \; \lambda / a \right) } _ { \mathrm { o p t i m i z e r \: s e t t i n g } }
$$

Each tuple lists a layer’s residual scale and its output projections’ initial value, learning rate and decoupled weight-decay coefficient. After t updates, the projections $W _ { t }$ (left) and $V _ { t }$ (right) satisfy $V _ { t } = a W _ { t }$ . The equivalence holds on the same batches, with all other settings equal and no gradientnorm clipping. Under Muon, it holds while the lower bound in Muon’s normalization is not reached. Under AdamW, it holds when the optimizer setting replaces 𝜀 with $\varepsilon / a .$

**Proof sketch.** The network depends on a and an output projection W only through $V = a W ,$ so the gradient for W is a times that for V. Both optimizers remove this factor from the update direction, except for AdamW’s 𝜀 (Lemma C.2). At learning rate $a   \eta _ { t } ,   V$ then receives a times $W ^ { \flat } \mathbf { s }$ update at $\eta _ { t } ,$ matching aW. The coefficient λ/a keeps the decay per update $( \eta _ { t } \lambda )$ unchanged.

Proposition 1 instantiates a known parametrization symmetry that equates a weight multiplier with rescaling that weight’s initialization and learning rate [5, 45]. Tensor Programs V states this symmetry for Adam without 𝜀 or weight decay [45]. We extend it to AdamW with decoupled weight decay and to Muon (Proposition C.3). Residual scaling changes how the scaled output projections are trained, not what the model can represent. Our runs do not replace AdamW’s 𝜀 with 𝜀/a. The two tuples’ updates then differ by a relative amount that vanishes as $\varepsilon   \to   0$ (Corollary C.4). Our gradient-norm clipping also breaks exact equivalence (Appendix C.3).

**Residual scaling requires no loop.** When every visit uses the same scale, Proposition 1 holds whether or not a layer is revisited. The non-revisit control revisits no layer, and residual scaling lowers its

7

<!-- page 8 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

## a Residual scaling without a loop

b Looped MoE − MoE-12, by learning rate

![Chart block](doc:b9f1bf2/tier:basic/page:8/block:4)

![Chart block](doc:b9f1bf2/tier:basic/page:8/block:5)

Figure 3 Even without revisit, residual scaling reduces test loss under AdamW yet remains within noise under Muon (a), while the looped recipe’s gain varies with the shared peak learning rate, especially under AdamW (b). a Test-loss change relative to each unmodified model under the same optimizer. The top row applies residual scaling to the non-revisit control’s 12 middle layers, and the lower rows modify the middle six layers or all layers of MoE-12. b Test-loss difference between the looped MoE and MoE-12 across shared peak learning rates (one seed per point, with rings marking calibrated rates). Tab. B3 includes 3.4e−3, where MoE-12’s loss rises sharply under AdamW. Both panels report test mBPB at 1.3B stored parameters and 5B tokens. Filled and hollow dots denote differences beyond and within noise (two standard errors for each difference’s seeds, Appendix B.1).

loss by **3.6 mBPB** under AdamW (three seeds, Fig. 3a). On MoE-12, where the scale covers six layers, the change is 1.4 mBPB and within noise.

**Muon equalizes step sizes across layers, and AdamW does not.** Proposition 1 holds under both optimizers, so it cannot explain a gain under only one. The two optimizers differ in step size (how far an update moves a weight matrix in spectral norm). Adam normalizes each update entry, whereas Muon orthogonalizes each matrix’s update, bounding its spectral norm [4, 33, 46]. We prove that under Muon the ratio of a matrix’s step size to the learning rate lies in an interval set by shape alone. Under AdamW, this ratio depends on the gradient (Lemma C.5). We measure both in training (Tab. C3). Under Muon, every output projection takes nearly the same step per unit learning rate (the 90th percentile is at most 1.06 times the 10th). Under AdamW, the step differs by up to a factor of two across matrices of one type and between types. With residual scaling, AdamW’s step on the scaled layers keeps its size, so the scale halves what each update contributes, as Proposition 1 states.

We hypothesize that one global learning rate cannot suit layers with uneven step sizes, so AdamW gains from a lower effective rate on the scaled layers, whereas Muon’s uniform steps require no such rescaling (Fig. 3a, Appendix B.6). On MoE-12 under AdamW, halving the learning rate of the middle layers’ output projections alone, with their weight-decay coefficient doubled as in Proposition 1, does not raise the loss (−0.8 mBPB, within noise). Halving the whole model’s learning rate, with the weight-decay coefficient kept, raises the loss by 7.2 mBPB. These layers therefore tolerate a smaller step, whereas the whole model does not.

Under both optimizers, the recipe’s overall gain depends on the common learning rate of the looped MoE and MoE-12 (Fig. 3b). At every rate, the recipe gains less under Muon (3.7 against 9.0 mBPB at calibrated rates, seed 42).

**Under Muon, the gain of residual scaling disappears.** Under Muon, residual scaling changes the non-revisit control’s loss by −0.9 mBPB and MoE-12’s by +0.6 mBPB, both within noise (Fig. 3a). We recorded our Muon predictions publicly before these runs (Appendix E.5). By Proposition 1, the gain of residual scaling comes from an optimizer setting, not revisit.

8

<!-- page 9 of 45 -->

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

![Chart block](doc:b9f1bf2/tier:basic/page:9/block:2)

Figure 4 Under Muon, one extra visit outperforms doubling the experts, yet a non-revisit deeper control at equal parameters and compute captures 90.2% of that gain. Each row scales MoE-12 (1.3B stored parameters, 5B tokens) and reports added stored parameters, training compute and KV cache. Points show test-loss changes in mBPB (negative values denote gains) relative to MoE-12 under the same optimizer. The bottom row allocates the extra visit’s compute to additional training tokens, with interpolated points (Tab. B7). The deeper control is trained under Muon only, and only MoE-12 + 1 visit uses residual scaling. Filled Muon points report three-seed means, and all other points use seed 42. The shaded band spans ±1.0 mBPB around the extra visit’s Muon mean (two standard errors, three seeds each), and the deeper control lies just outside it.

## 5 Trading experts for depth

We argue that revisit adds so little at matched budgets because an MoE can already trade experts for depth (spread experts over more layers at fixed stored parameters). If so, a deeper standard MoE without revisit should capture the gain of an extra visit at equal added compute.

**An MoE can already trade experts for depth.** In a dense model, every token uses every parameter, so compute grows with stored parameters [1, 25]. Revisit decouples the two by adding compute without adding stored parameters. In an MoE, sparsity already decouples them [1], so holding fewer experts per layer frees parameters for more layers. At SMELT’s matched budgets, narrowing the looped MoE offsets the extra visit’s compute. Sparsity then lets the looped MoE restore stored parameters with more experts [40].

The non-revisit control trades experts for depth (Section 2.2, Fig. 2a). Therefore, an MoE can reach a looped MoE’s depth without revisit. This trade needs enough experts per layer. Each middle layer of the non-revisit control still holds 44 experts for top-8 routing.

**One extra visit outperforms doubling the experts.** We test this argument with three models starting from MoE-12 (Section 2.3, Fig. 2b). MoE-12 + 1 visit adds compute by revisit, and the deeper control adds equal compute by trading experts for depth. MoE-12 + 2× experts is the expert-scaling reference.

MoE-12 + 2× experts gains 9.3 mBPB over MoE-12 under Muon and 14.3 under AdamW (Fig. 4). MoE-12 + 1 visit gains 11.5 mBPB under Muon and 14.8 under AdamW. Under Muon, one extra visit outperforms doubling the experts (beyond noise). Under AdamW, the two gains match (one seed each). MoE-12 + 1 visit also has residual scaling. Residual scaling alone changes MoE-12’s loss within noise under both optimizers (Fig. 3a). With the visit’s added compute, MoE-12 can train on 1.31 times the tokens. Under Muon, this longer training would gain at least as much as the visit (13.4 mBPB interpolated, seed 42, Fig. 4 and Tab. B7).

**Under Muon, the deeper control captures most of the extra visit’s gain.** The deeper control gains 10.4 mBPB over MoE-12, 90.2% of the visit’s gain (Fig. 4). Besides having no revisit, the deeper control has 42 experts per layer (64 in MoE-12 + 1 visit) and no residual scaling. Over three seeds, the loss of MoE-12 + 1 visit is 1.1 mBPB below the deeper control’s and lower in every seed (Tab. B2). This difference is beyond noise, about a tenth of the visit’s gain. With added compute, most of the gain therefore requires no revisit (Appendix B.7).

9

<!-- page 10 of 45 -->

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

![Chart block](doc:b9f1bf2/tier:basic/page:10/block:3)

b Nine published looped recipes under Muon

![Chart block](doc:b9f1bf2/tier:basic/page:10/block:5)

Figure 5 Switching a standard MoE from AdamW to Muon yields a larger gain than the entire looped recipe under AdamW (a), and under Muon, LoopTitan-Base matches the state-of-the-art looped MoE without revisit or residual scaling (b). a Test-loss changes for each model under AdamW and Muon, relative to MoE-12 under AdamW. b Nine published looped designs implemented in LoopTitan, adapted to matched scale and budgets (Tab. B9) and evaluated relative to LoopTitan-Base under Muon (reflecting our unified adaptations rather than each paper’s original setting). Values report test mBPB at calibrated learning rates (1.3B stored parameters, 5B tokens), using three-seed means for MoE-12, MoE-18 (LoopTitan-Base) and the looped MoE, and one seed for the remaining eight designs. Shaded bands around zero span two standard errors, ±2.1 mBPB in panel a (AdamW points, three-seed model against MoE-12 under AdamW) and ±1.4 mBPB in panel b (one-seed recipe against three-seed LoopTitan-Base).

## 6 LoopTitan-Base

**LoopTitan-Base** combines the recipe’s network shape with Muon into a stronger MoE baseline for evaluating looped architectures. Under Muon, **LoopTitan-Base** matches the state-of-the-art looped MoE without revisit or residual scaling.

**LoopTitan-Base** is MoE-18 (no loop or residual scaling) trained with Muon at learning rate 1.7e−3 (Tabs. A1 and A2). This baseline is at matched budgets with MoE-12. At matched compute, MoE-18 takes longer to train than MoE-12 (GPU hours in Tab. B5). We release 17 pretrained models, including **LoopTitan-Base** and the non-revisit control, with their **LoopTitan** configurations (Appendix E and Tab. E1).

**Switching to Muon outperforms the entire looped recipe.** In the main setting, switching MoE-12 from AdamW to Muon (at calibrated learning rates) gains 23.6 mBPB, 3.7 times the recipe’s gain under AdamW (Fig. 5a). In every setting, switching the standard MoE to Muon gains more than the recipe under AdamW. This margin shrinks with longer training. At 20B tokens (our longest 1.3B runs), Muon still gains 12.8 mBPB on MoE-12, 1.6 times the recipe’s gain under AdamW (Tab. B8). By interpolation, Muon is worth about 1.5 times the training tokens at 5B and 1.4 times at 20B (seed 42, Tab. B7). In dense models, gains from matrix optimizers such as Muon over fully tuned AdamW shrink with model size [42]. Architectural gains also shrink when the baseline is well trained [24, 35].

**Under Muon, LoopTitan-Base matches the looped MoE.** Our looped MoE follows SMELT [40], the state-of-the-art recipe. Fig. 5b shows the nine published designs that **LoopTitan** implements, each adapted and trained under one protocol (Appendix B.10). These runs record the present state of our implementations, not the designs in their original settings.

Under Muon, the looped MoE minus **LoopTitan-Base** is −0.2 mBPB in the main setting (three seeds each, Fig. 5b, Appendix B.1). In the larger model, this difference is −1.6 mBPB (one seed each). Both are within two standard errors (1.0 and 1.7 mBPB), as are the differences at 10B and 20B tokens (Tab. B8). Under AdamW, the looped MoE gains 1.9 mBPB over MoE-18 (within noise). The non-revisit

10

<!-- page 11 of 45 -->

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

<table><tr><td></td><td></td><td colspan="2">READ AND COMBINE</td><td colspan="3">JUDGE</td><td colspan="3">TRAIN AT SCALE</td><td colspan="3">DELIVER AND RECORD</td></tr><tr><td>Paper</td><td></td><td>Looped MoE</td><td>Several methods in one</td><td>Costs before training</td><td>Matched on all</td><td>Benchmark</td><td>Muon-type Multi-</td><td></td><td>Exact resume,</td><td>HF export or</td><td>Tests and</td><td>Runs checked against</td></tr><tr><td></td><td>public code</td><td></td><td>model</td><td>PFK</td><td>three</td><td>rules</td><td>optimizer</td><td>GPU</td><td>tested</td><td>weights</td><td>docs</td><td>a design</td></tr><tr><td>LoopTitan</td><td>this paper</td><td>●</td><td>●</td><td>• •</td><td>●</td><td>●</td><td>●</td><td>●</td><td>●</td><td>●</td><td>● 100</td><td>●</td></tr><tr><td>Huginn</td><td>seal-rg/recurrent-pretraining</td><td></td><td></td><td></td><td></td><td></td><td>●</td><td>●</td><td>0</td><td>●</td><td>00</td><td>0</td></tr><tr><td>Mixture-of-Recursions</td><td>raymin0223/mixture_of_recursions</td><td></td><td>●</td><td></td><td></td><td></td><td></td><td>●</td><td>0</td><td>0</td><td>0</td><td>0</td></tr><tr><td>MoEUT</td><td>RobertCsordas/moeut (+ training code)</td><td>●</td><td>●</td><td>0</td><td></td><td></td><td></td><td>●</td><td>0</td><td>0</td><td>0</td><td>0</td></tr><tr><td>Foil</td><td>SR-A-W/how-to-loop-moe</td><td>●</td><td>●</td><td>• •</td><td>0</td><td></td><td></td><td>●</td><td>0</td><td>●</td><td>00</td><td>●</td></tr><tr><td>Expert Tying</td><td>epfml/looped-moe</td><td>C</td><td>●</td><td></td><td></td><td></td><td></td><td>●</td><td>0</td><td></td><td>00</td><td>0</td></tr><tr><td>LOOM</td><td>hed-ucas/LOOM</td><td>●</td><td></td><td></td><td></td><td></td><td></td><td>●</td><td>0</td><td></td><td>00</td><td>0</td></tr><tr><td>Sandwich</td><td>ifm-ai/xllm-loop</td><td>●</td><td>●</td><td>• ●</td><td>0</td><td>0</td><td></td><td>●</td><td>●</td><td>0</td><td>● 34</td><td>0</td></tr><tr><td>LatentLoop Sparse Layers</td><td>lcqysl/LatentLoop</td><td>● ●</td><td>●</td><td></td><td></td><td></td><td></td><td>●</td><td>0 0</td><td>0 ●</td><td>0 0</td><td>0</td></tr><tr><td></td><td>ml-ryanlee/looped-moe-scaling</td><td></td><td></td><td>● ●</td><td>0</td><td></td><td></td><td>C</td><td>●</td><td>2</td><td>0 ● 351</td><td>0</td></tr><tr><td>Loop the Loopies!</td><td>zitian-gao/Megatron-LM (+ 2 forks)</td><td>C</td><td>0</td><td>0</td><td></td><td></td><td>C</td><td></td><td></td><td></td><td></td><td>0</td></tr></table>

LoopTitan trains on TorchTitan, Loop the Loopies! takes its Muon, multi-GPU, resume and most tests from Megatron-LM, and Sandwich its resume test and its tests from xLLM. yes partly no ? unclear P stored parameters, F training FLOPs, K KV cache. Number beside a Tests mark: test files. Read on 11 November 2026.

Figure 6 LoopTitan unifies looped-MoE configuration, pre-run budget verification, scalable training and reproducible release in one codebase. Rows compare LoopTitan with the ten related papers that provide public training code (six additional papers provide none), based on repositories inspected on 11 November 2026 (commits in Tab. E3). Marks evaluate publicly released code as of that date rather than the papers’ experiments (Appendix E.6). LoopTitan and two other codebases build on larger frameworks, credited under the matrix.

control (without revisit) gains 2.6 mBPB over MoE-18 (beyond noise), so the looped MoE’s gain does not come from revisit.

## 7 LoopTitan: one model, many configurations

One model class implements every configuration in this paper, including both controls, **LoopTitan-Base** and the nine published looped recipes (Appendix B.10). **LoopTitan** computes each configuration’s stored parameters, compute and KV cache before training (Appendix E.1). A checker compares each run’s recorded configuration with its declared design and flags undeclared differences (Appendix E.4). Fig. 6 compares **LoopTitan** with the public training code of related papers as inspected on 11 November 2026, not with the papers’ experiments. The rows below **LoopTitan** show the ten related papers with public training code (six more have none). Of the nine recipes we implement, five come from these ten and four from the other six. Every study, run and decision is a public issue or record in the **LoopTitan** repository (Appendix E.3).

## 8 Related work

**Looped Transformers.** In dense models, gains from looping come from extra compute, not parameter sharing. Looped Transformers apply one block repeatedly [12, 16, 28, 50]. At equal parameters, more visits help [20, 25, 36]. At equal compute, unshared models (storing more parameters) achieve lower loss [3, 9, 25, 37]. SMELT [40] notes that the looped model in one such study [37] may underperform due to having fewer parameters rather than looping.

**Looped MoEs.** Besides SMELT [40], looped MoEs share layer groups [10], share experts across layers [19, 22] or flatten experts [41]. Flattening halves the number of expert layers and doubles both experts per layer and visits. Expert parameters and compute stay fixed [41]. Foil finds gains of the same order from doubling either visits or experts per layer [41]. Foil states that its study has no

11

<!-- page 12 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

non-looped control at equal parameters and compute. As Foil notes, in its setting this control would activate half of each layer’s experts, confounding sharing with sparsity [41]. We train such controls at matched budgets. Top-8 routing activates 8 of 44 experts in the non-revisit control’s middle layers and 8 of 42 in the deeper control (Section 2.2 and Section 5).

At matched parameters, MoEUT and Expert Tying find gains over unshared MoEs [10, 22]. LoopMoE and Dreamer report gains at matched parameters and FLOPs [7, 26], and LatentLoop reports them at four matched budgets [18]. Concurrently, GLM-5.4 loops part of a pre-trained base and reports gains at equal parameters with about 10% more training compute [49]. The GLM-5.4 authors note that looped models trained from scratch still underperform unshared models at equal pre-training compute.

**Residual scaling and optimizers.** Depth-µP and related work propose a $1 / \sqrt { L }$ residual scale for L-layer unshared networks, so that learning rates transfer across depth [6, 47]. For N visits to shared weights, Loop-µP derives a 1/N residual scale, which SMELT adopts [39, 40]. Prior work establishes the symmetry behind Proposition 1 [5, 44, 45]. This symmetry holds under Adam when 𝜀 is negligible or set per layer [13]. Most looped MoEs train with AdamW [8, 10, 17, 40, 41], whereas Expert Tying uses Muon [22, 23, 33].

## 9 Discussion

Parameter revisit adds depth at fixed stored parameters, yet an MoE can already achieve this depth by trading experts for layers. At equal stored parameters and compute, both routes yield nearly identical loss.

Therefore, revisit offers an MoE a freedom the MoE already has. Across the revisit column of Tab. 1 and the deeper control of Fig. 4, the two routes differ by at most 1.3 mBPB. No difference exceeds a quarter of the recipe’s or the visit’s gain. An MoE gains from the shape change, the optimizer and added compute. We measure each on a standard MoE (MoE-18 for the shape change, MoE-12 for the optimizer and the deeper control under Muon for added compute).

**Recommendations.** We recommend three practices for testing a new looped design. First, build a non-revisit control with the same resources. The looped model’s loss minus the non-revisit control’s measures revisit itself (Section 2.2). Second, test under more than one optimizer, because apparent architectural gains can stem from an optimizer setting (Section 4). Third, evaluate against a welltuned standard MoE baseline, because switching from AdamW to Muon alone outperforms the entire looped recipe under AdamW (Section 6). **LoopTitan-Base** is such a baseline and matches the looped MoE under Muon.

**Limitations.** Our conclusions hold for MoEs with a fixed visit count. We train from scratch on one dataset and compare models by test loss. Our comparisons with a non-revisit control span two scales (1.3B stored parameters with 5B to 20B tokens, and 3.0B with 12B tokens), from 24.1 tokens per active parameter (the larger model) to 98.3 (MoE-12 at 20B tokens). We build the non-revisit control only for the state-of-the-art recipe. In compute scaling, we test one extra visit and one doubling of the experts. The deeper control trains with Muon only.

Only nine models have more than one seed. All nine are in the main setting (Section 2.4). Every other result rests on seed 42.

**Open questions.** Whether parameter revisit helps at larger scales remains open. Under Muon, the revisit step is +0.6 mBPB in the main setting and negative in every other comparison. At one seed each, it is −0.4 (10B tokens), −0.4 (20B) and −1.3 (the larger model). In the larger model, the looped

12

<!-- page 13 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

MoE matches the non-revisit control (Tab. 1). With added compute, MoE-12 + 1 visit keeps a small advantage over the deeper control (beyond noise, about a tenth of the visit’s gain, Section 5). These two comparisons use more training compute than the main setting.

SMELT reports that its looped MoE’s compute saving grows with training compute [40]. Every run we compare with a non-revisit control stays below 10<sup>20</sup> training FLOPs (at most $8 . 0 \times 1 0 ^ { 1 9 } )$ , the smallest budget at which this saving is reported [40]. From 5B to 20B tokens, the recipe’s gain under Muon grows from 3.7 to 5.0 mBPB (seed 42), whereas the revisit step stays within noise (Fig. B1 and Tab. 1).

Trading experts for depth needs enough experts per layer. Whether revisit matters more in layers with few experts is open. Our matched-budget runs test one sparsity level (about 85% of stored parameters inactive per token). Prior work finds that greater sparsity favors more visits [8]. We leave open the value of revisit for converting trained models into looped ones, for sharing the KV cache across visits and for downstream tasks.

## 10 Conclusion

Across matched budgets and compute scaling, parameter revisit itself buys an MoE almost nothing, offering only a depth-for-experts freedom that MoE sparsity already provides. Instead, gains come from network shape, the optimizer and added compute, all of which a standard MoE can adopt. We propose **LoopTitan-Base** as a stronger MoE baseline that matches the state-of-the-art looped recipe under Muon without revisit or residual scaling, and open-source **LoopTitan** alongside 17 pretrained models and our full experiment record to support rigorous evaluation against **LoopTitan-Base** and matched non-revisit controls.

## Acknowledgements

This study stands on the work that it examines. The authors of the looped recipes that we reimplemented published their designs, their ablations and their own open questions, and several of them named the confounds that we separate here. We thank them, and we regard every difference between their measurements and ours as a question for further work. Our code builds on TorchTitan [32], and every run uses the Qwen3 tokenizer [43], the DCLM-baseline data [31] and, for half of the runs, Muon [23, 33].

## References

[1] Samira Abnar, Harshay Shah, Dan Busbridge, et al. Parameters vs FLOPs: Scaling laws for optimal sparsity for mixture-of-experts language models. In International Conference on Machine Learning, 2025. [arXiv:2501.12370](https://arxiv.org/abs/2501.12370).

[2] Sangmin Bae, Adam Fisch, Hrayr Harutyunyan, Ziwei Ji, Seungyeon Kim, and Tal Schuster. Relaxed recursive transformers: Effective parameter sharing with layer-wise LoRA. In International Conference on Learning Representations, 2025. [arXiv:2410.20672](https://arxiv.org/abs/2410.20672).

[3] Sangmin Bae, Yujin Kim, Reza Bayat, et al. Mixture-of-recursions: Learning dynamic recursive depths for adaptive token-level computation. In Advances in Neural Information Processing Systems, 2025. [arXiv:2507.10524](https://arxiv.org/abs/2507.10524).

[4] Jeremy Bernstein and Laker Newhouse. Old optimizer, new norm: An anthology. [arXiv:2409.20325](https://arxiv.org/abs/2409.20325), 2024.

[5] Charlie Blake, Constantin Eichenberg, Josef Dean, Lukas Balles, Luke Y. Prince, Björn Deiseroth, et al. u-µP: The unit-scaled maximal update parametrization. [arXiv:2407.17465](https://arxiv.org/abs/2407.17465), 2024.

[6] Blake Bordelon, Lorenzo Noci, Mufan Li, Boris Hanin, and Cengiz Pehlevan. Depthwise hyperparameter transfer in residual networks: Dynamics and scaling limit. In International Conference on Learning Representations, 2024. [arXiv:2309.16620](https://arxiv.org/abs/2309.16620).

13

<!-- page 14 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

[7] Wenkai Chen, Tianshu Li, Wenyong Huang, Yichun Yin, Lifeng Shang, and Chengwei Qin. LoopMoE: Unifying iterative computation with mixture-of-experts for language modeling. In Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2026. [doi:10.48550/arXiv.2606.04438](https://doi.org/10.48550/arXiv.2606.04438).

[8] Yan-Bei Chen, Anirudh Goyal, and Raghuraman Krishnamoorthi. Scaling laws for looped mixture of experts. [arXiv:2609.40316](https://arxiv.org/abs/2609.40316), 2026.

[9] Zi-Xi Chen, Akshay Vegesna, Samip Dahal, and Andrew Gordon Wilson. How model growth, recursion, and boundary operators influence scaling exponents. [arXiv:2609.19107](https://arxiv.org/abs/2609.19107), 2026.

[10] Róbert Csordás, Kazuki Irie, Jürgen Schmidhuber, Christopher Potts, and Christopher D. Manning. MoEUT: Mixture-of-experts universal transformers. In Advances in Neural Information Processing Systems, 2024. [arXiv:2405.16039](https://arxiv.org/abs/2405.16039).

[11] DeepSeek-AI. DeepSeek-V3 technical report. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437), 2024.

[12] Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, and Łukasz Kaiser. Universal transformers. In International Conference on Learning Representations, 2019. [arXiv:1807.03819](https://arxiv.org/abs/1807.03819).

[13] Katie Everett, Lechao Xiao, Mitchell Wortsman, Alexander A. Alemi, Roman Novak, Peter J. Liu, Izzeddin Gur, Jascha Sohl-Dickstein, Leslie Pack Kaelbling, Jaehoon Lee, and Jeffrey Pennington. Scaling exponents across parameterizations and optimizers. In International Conference on Machine Learning, 2024. [arXiv:2407.05872](https://arxiv.org/abs/2407.05872).

[14] William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. Journal of Machine Learning Research, 23(120):1–39, 2022.

[15] Zitian Gao, Yilong Chen, Yihao Xiao, Xinyu Yang, Ran Tao, Joey Zhou, and Bryan Dai. Loop the loopies! arXiv preprint arXiv:2607.16051, 2026. [doi:10.48550/arXiv.2607.16051](https://doi.org/10.48550/arXiv.2607.16051).

[16] Jonas Geiping, Sean McLeish, Neel Jain, et al. Scaling up test-time compute with latent reasoning: A recurrent depth approach. In Advances in Neural Information Processing Systems, 2025. [arXiv:2502.05171](https://arxiv.org/abs/2502.05171).

[17] Di He, Peng-Xiang Li, Da Chang, et al. Looping beyond twice: A scalable recipe for looped mixture-of-experts. [arXiv:2610.01153](https://arxiv.org/abs/2610.01153), 2026.

[18] Ze-Feng He, Yun-Kai Chai, Xiao-Yang Chen, et al. LatentLoop: Scaling looped MoE models with asymmetric compute allocation. [arXiv:2610.19975](https://arxiv.org/abs/2610.19975), 2026.

[19] Er-Mo Hua, Xiang-Yu Hong, Bai-Ting Wu, et al. Meta expert: Cross-layer expert sharing for storage- and retrieval-efficient MoE. [arXiv:2610.27598](https://arxiv.org/abs/2610.27598), 2026.

[20] Benhao Huang, Chu-Fan Shi, Jun-Lin Chen, et al. Towards looped models done right, part II: Rethinking at fixed points. [arXiv:2610.06833](https://arxiv.org/abs/2610.06833), 2026.

[21] Benhao Huang, Chu-Fan Shi, Jun-Lin Chen, et al. Towards looped models done right, part I: Topology, input injection, recurrent-state design. [arXiv:2610.23036](https://arxiv.org/abs/2610.23036), 2026.

[22] Martin Jaggi. Tying the loop – tied expert layers in mixture-of-experts language models. [arXiv:2606.16825](https://arxiv.org/abs/2606.16825), 2026.

[23] Keller Jordan et al. Muon: An optimizer for hidden layers in neural networks. [https://kellerjordan.github.io/posts/muon/](https://kellerjordan.github.io/posts/muon/), 2024.

[24] Jean Kaddour, Oscar Key, Piotr Nawrot, Pasquale Minervini, and Matt J. Kusner. No train no gain: Revisiting efficient training algorithms for transformer-based language models. In Advances in Neural Information Processing Systems, 2023. [arXiv:2307.06440](https://arxiv.org/abs/2307.06440).

[25] Jared Kaplan, Sam McCandlish, Tom Henighan, et al. Scaling laws for neural language models. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361), 2020.

[26] Jonas Knupp, Jan Hendrik Metzen, Jeremias Bohn, Georg Groh, and Kristian Kersting. Depth-recurrent attention mixture (Dreamer): Giving latent reasoning the attention it deserves, 2026. [arXiv:2601.21582](https://arxiv.org/abs/2601.21582).

[27] Faisal Ladhak, Shantanu Acharya, Santiago Akle Serano, Simeng Sun, Boris Ginsburg, and Krishna C. Puvvada. One model to loop them all: Elastic latent recurrence for language models. [arXiv:2610.12582](https://arxiv.org/abs/2610.12582), 2026.

[28] Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, and Radu Soricut. ALBERT: A lite BERT for self-supervised learning of language representations. In International Conference on Learning Representations, 2020. [arXiv:1909.11942](https://arxiv.org/abs/1909.11942).

[29] Rafał Latała. Some estimates of norms of random matrices. Proceedings of the American Mathematical Society, 133(5):1273–1282, 2005. [doi:10.1090/S0002-9939-04-07800-1](https://doi.org/10.1090/S0002-9939-04-07800-1).

14

<!-- page 15 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

[30] Ryan Lee, Jacob Biloki, Edward J. Hu, and Jonathan May. Sparse layers are critical to scaling looped language models. arXiv preprint arXiv:2605.09165, 2026. [doi:10.48550/arXiv.2605.09165](https://doi.org/10.48550/arXiv.2605.09165).

[31] Jeffrey Li, Alex Fang, Georgios Smyrnis, et al. DataComp-LM: In search of the next generation of training sets for language models. In Advances in Neural Information Processing Systems, 2024. [arXiv:2406.11794](https://arxiv.org/abs/2406.11794).

[32] Wanchao Liang, Tianyu Liu, Less Wright, et al. TorchTitan: One-stop PyTorch native solution for production ready LLM pre-training. In International Conference on Learning Representations, 2025. [arXiv:2410.06511](https://arxiv.org/abs/2410.06511).

[33] Jingyuan Liu, Jianlin Su, Xingcheng Yao, et al. Muon is scalable for LLM training. [arXiv:2502.16982](https://arxiv.org/abs/2502.16982), 2025.

[34] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In International Conference on Learning Representations, 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).

[35] Gábor Melis, Chris Dyer, and Phil Blunsom. On the state of the art of evaluation in neural language models. In International Conference on Learning Representations, 2018. [arXiv:1707.05589](https://arxiv.org/abs/1707.05589).

[36] Hayden Prairie, Zachary Novack, Taylor Berg-Kirkpatrick, and Daniel Y. Fu. Parcae: Scaling laws for stable looped language models. [arXiv:2604.12946](https://arxiv.org/abs/2604.12946), 2026.

[37] Kristian Schwethelm, Daniel Rueckert, and Georgios Kaissis. How much is one recurrence worth? Iso-Depth scaling laws for looped language models. [arXiv:2604.21106](https://arxiv.org/abs/2604.21106), 2026.

[38] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc V. Le, Geoffrey E. Hinton, and Jeff Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. In International Conference on Learning Representations, 2017.

[39] Shaowen Wang, Bing-Rui Li, Tan-Sheng Zhu, Ge Zhang, et al. Loop-µP: Residual scaling and hyperparameter transfer in looped transformers. [arXiv:2606.18524](https://arxiv.org/abs/2606.18524), 2026.

[40] Shaowen Wang, Ge Zhang, Kai-Rong Luo, et al. SMELT: Scaling laws for compute-matched MoE looped transformers. [arXiv:2609.01343](https://arxiv.org/abs/2609.01343), 2026.

[41] Shouren Wang, Chuan Ma, Mohsen Hariri, et al. How to loop MoE: Flatten the experts, untie the attention. [arXiv:2609.35751](https://arxiv.org/abs/2609.35751), 2026.

[42] Kaiyue Wen, David Hall, Tengyu Ma, and Percy Liang. Fantastic pretraining optimizers and where to find them. In International Conference on Learning Representations, 2026. [arXiv:2509.02046](https://arxiv.org/abs/2509.02046).

[43] An Yang et al. Qwen3 technical report. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388), 2025.

[44] Greg Yang and Edward J. Hu. Tensor programs IV: Feature learning in infinite-width neural networks. In International Conference on Machine Learning, 2021. [arXiv:2011.14522](https://arxiv.org/abs/2011.14522).

[45] Greg Yang, Edward J. Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, et al. Tensor programs V: Tuning large neural networks via zero-shot hyperparameter transfer. In Advances in Neural Information Processing Systems, 2021. [arXiv:2203.03466](https://arxiv.org/abs/2203.03466).

[46] Greg Yang, James B. Simon, and Jeremy Bernstein. A spectral condition for feature learning. [arXiv:2310.17813](https://arxiv.org/abs/2310.17813), 2023.

[47] Greg Yang, Dingli Yu, Chen Zhu, and Soufiane Hayou. Tensor programs VI: Feature learning in infinite-depth neural networks. [arXiv:2310.02244](https://arxiv.org/abs/2310.02244), 2023.

[48] Y.-Q. Yin, Z.-D. Bai, and P. R. Krishnaiah. On the limit of the largest eigenvalue of the large dimensional sample covariance matrix. Probability Theory and Related Fields, 78:509–521, 1988. [doi:10.1007/BF00353874](https://doi.org/10.1007/BF00353874).

[49] Z.ai. GLM-5.4: Toward generalized coding with our first loop transformer. [https://z.ai/blog/glm-5.4](https://z.ai/blog/glm-5.4), 2026.

[50] Rui-Jie Zhu, Zi-Xuan Wang, Kai Hua, et al. Scaling latent reasoning via looped language models. [arXiv:2510.25741](https://arxiv.org/abs/2510.25741), 2025.

15

<!-- page 16 of 45 -->

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

## Appendix

Where each part of the main text is supported.

| In the main text | In the appendix |
| --- | --- |
| Matched budgets, with the configuration and the three resources ofevery model | Appendices A.1 and A.2 |
| (Sections 2.1 to 2.3) |  |
| Training, evaluation, data and the learning rates (Section 2.4) | Appendices A.3 and B.2 |
| MoE-12 matches SMELT's standard MoE in configuration (Section 2.1) | Appendix A.4 |
| Within noise and beyond noise, from the seed runs (Section 2.4) | Appendix B.1 |
| Every model at every training length and scale (Tab. 1) | Appendices B.3 and B.4 |
| Most ofthe gain comes from the shape change (Section 3) | Appendix B.5 |
| The trained looped MoE uses its second visit (Section 3) | Appendices D.1 and D.2 |
| Whether shared layers are easier to optimize than independent ones (Section 3) | Appendix D.3 |
| Residual scaling is an optimizer setting, with the proofs and the step size ofone | Appendix C |
| update, proved and measured (Section 4) |  |
| Residual scaling measured, and the predictions registered before the runs | Appendices B.6 and E.5 |
| (Section 4) |  |
| One more visit, the deeper control and the same compute spent on tokens | Appendices B.7 and B.8 |
| (Section 5) |  |
| LoopTitan-Base and nine published recipes under one protocol (Section 6) | Appendices B.9, B.10 and E.2 |
| One model for every recipe, the checker and the capability matrix (Section 7) | Appendices E.1, E.4 and E.6 |
| The collaboration ofresearchers and AI agents (Section 1) | Appendix E.3 |

## A Implementation details

One model class implements every configuration (Section 7).

## A.1 Configurations and resources

Matched budgets keep each resource within 5% of the same-scale standard MoE (Section 2.1). Every model of Tab. A1 compared at matched budgets stays within 3.125%, with the largest difference in KV cache (6,336 against 6,144 bytes per token in the main setting, Appendix A.2). Configurations of published looped recipes stay within 5% (Tab. B9). The three compute-scaling and expert-scaling models leave one or two resources unmatched by design (Section 2.3).

**Architecture.** Every model uses Eq. (1) with RMSNorm before each branch, rotary position embeddings and bias-free attention and expert projections. A linear router scores each layer’s SwiGLU experts and mixes the top-k outputs with renormalized softmax weights, without shared experts or dropped tokens. Attention is multi-query in every model, so each layer’s query heads share one key–value head. This head’s dimension shrinks with depth to match the KV cache, except in MoE-12 + 1 visit and the deeper control, which keep 128 (Tab. A1). All models omit QK-norm and use one default initialization standard deviation for all matrices (Tab. A2 names the one exception).

**Active parameters.** Active parameters are the non-embedding parameters applied per token (attention, router, norms and top-k experts in every computed layer, plus the final norm). Revisited parameters count once per visit, so a model with revisit applies more parameters per token than it holds distinct ones. Per token, the looped MoE applies 220M parameters (147M distinct) and MoE-12 + 1 visit applies 305M (204M distinct).

**Deeper models and the 3.0B setting.** Relative to MoE-12 + 1 visit, the deeper control differs by +0.13% in stored parameters and −0.07% in FLOPs per token, with equal KV cache. MoE-24 and MoE-36

16

<!-- page 17 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Table A1 Every model compared at matched budgets stays within 3.125% of its standard MoE per resource. Steps 1 and 2 are the shape change, 3 the recipe’s expert layout, 4 residual scaling and 5 revisit (Section 2.2). Layers are prefix + core × visits + suffix, heads are query heads × head dimension and experts are per layer (prefix / core / suffix). Resources are relative to each scale’s reference row, and bold marks resources unmatched by design.

<table><tr><td colspan="5"></td><td>Expert</td><td>Active</td><td></td><td colspan="3">Resources, relative (%)</td></tr><tr><td colspan="2">Model</td><td>Layers</td><td>Width Heads</td><td></td><td>Experts</td><td>width a</td><td>(M)</td><td>Stored</td><td>FLOPs</td><td>KV</td></tr><tr><td colspan="9">The five steps, 1.3B stored (0.2B active)</td><td></td></tr><tr><td>MoE-12</td><td>12</td><td></td><td> $1 2 8 0 1 0 \times 1 2 8 6 4$ </td><td></td><td>432 1</td><td></td><td>204</td><td>reference</td><td></td></tr><tr><td>1 MoE-12 with finer experts</td><td>12</td><td></td><td></td><td> $1280\ 10 \times 128\ 72\ (top-9)$ </td><td>384 1</td><td></td><td>204</td><td>+0.01 +0.02</td><td>0.00</td></tr><tr><td>2 MoE-18 (LoopTitan-Base with Muon) 18</td><td></td><td></td><td> $1 0 5 6 1 2 \times 8 8 5 8$ </td><td></td><td>384 1</td><td></td><td>-0.27 220</td><td>+2.33</td><td>+3.12</td></tr><tr><td>3 MoE-18 with the recipe&#x27;s expert layout</td><td> $3 + 1 2 + 3$ </td><td>1056 12×88</td><td></td><td>88/44/88</td><td>384 1</td><td></td><td>220 +0.83</td><td>+2.33</td><td>+3.12</td></tr><tr><td>4 Non-revisit control</td><td> $3 + 1 2 + 3$ </td><td>1056</td><td>12×88</td><td>88/44/88</td><td>384 1/2</td><td></td><td>220</td><td>+0.83 +2.33</td><td>+3.12</td></tr><tr><td>Looped MoE 5</td><td> $3 + 6 \times 2 + 3$ </td><td>1056</td><td> $1 2 \times 8 8$ </td><td>88</td><td>384 1/2</td><td></td><td>220</td><td>-0.27 +2.44</td><td>+3.12</td></tr><tr><td colspan="10">Variants of the looped MoE</td></tr><tr><td>Experts revisited</td><td> $3 + 6 \times 2 + 3$ </td><td></td><td>1056 12×88</td><td>88</td><td>3841/2</td><td></td><td>220</td><td>+0.88 +2.44</td><td>+3.12</td></tr><tr><td>Experts and router revisited</td><td> $3 + 6 \times 2 + 3$ </td><td>1056 12×88</td><td></td><td>88</td><td>3841/2</td><td></td><td>220 +0.83</td><td>+2.44</td><td>+3.12</td></tr><tr><td>3 visits</td><td> $3 + 4 \times 3 + 3$ </td><td>105612×88</td><td></td><td>88/134/88</td><td>384 1/3</td><td></td><td>+0.11 221</td><td>+2.55</td><td>+3.12</td></tr><tr><td>4 visits</td><td> $3 + 3 \times 4 + 3$ </td><td>105612×88</td><td></td><td>88/179/88</td><td>3841/4</td><td></td><td>222 +0.01</td><td>+2.66</td><td>+3.12</td></tr><tr><td colspan="10">Residual scaling on MoE-12, and standard MoEs of 24 and 36 layers</td></tr><tr><td>MoE-12 with residual scaling</td><td> $3 + 6 + 3$ </td><td></td><td>1280 10×128 64</td><td></td><td>4321/2</td><td></td><td>204</td><td>0.00 0.00</td><td>0.00</td></tr><tr><td>MoE-24</td><td>24</td><td>896</td><td> $1 4 \times 6 4$ </td><td>62</td><td>3201</td><td></td><td>+0.33 208</td><td>-0.69</td><td>0.00</td></tr><tr><td>MoE-36</td><td>36</td><td>704 16×44</td><td></td><td>66</td><td>2561</td><td></td><td>195 +0.45</td><td>-2.63</td><td>+3.12</td></tr><tr><td colspan="10">Compute scaling and expert scaling</td></tr><tr><td>MoE-12 + 1 visit</td><td> $3 + 6 \times 2 + 3$ </td><td></td><td>128010×128 64</td><td></td><td>4321/2</td><td></td><td>305</td><td> $0 . 0 0 + 3 1 . 4 6 + 5 0 . 0 0$ </td><td></td></tr><tr><td>Deeper control</td><td>18</td><td></td><td> $1 2 8 0 1 0 \times 1 2 8 4 2$ </td><td></td><td>432 1</td><td></td><td>305 +0.13</td><td></td><td>+31.36 +50.00</td></tr><tr><td>MoE-12 + 2× experts</td><td>12</td><td></td><td>1280 10×128 128</td><td></td><td>432 1</td><td></td><td>205 +96.72</td><td>+0.19</td><td>0.00</td></tr><tr><td colspan="10">The 3.0B setting (0.5B active)</td></tr><tr><td>Standard MoE, 16 layers</td><td>16</td><td></td><td>2048 16×128 64</td><td></td><td>448 1</td><td></td><td>497</td><td>reference</td><td></td></tr><tr><td>Standard MoE, 24 layers</td><td>24</td><td></td><td> $1 6 7 2 1 9 \times 8 8 6 0$ </td><td></td><td>392 1</td><td></td><td>521 +0.40</td><td>+2.55</td><td>+3.12</td></tr><tr><td>Non-revisit control</td><td> $4 + 1 6 + 4$ </td><td>1672 19×88 1672</td><td></td><td>92/46/92</td><td>3921/2</td><td></td><td>521 +2.52 +0.93</td><td>+2.55</td><td>+3.12</td></tr><tr><td>Looped MoE</td><td> $4 + 8 \times 2 + 4$ </td><td></td><td>19×88</td><td>92</td><td>392 1/2</td><td></td><td>523</td><td>+2.67</td><td>+3.12</td></tr></table>

Residual scale a applies to the core. Routing is top-8 unless marked, and top-9 in step 1 preserves evaluated expert width per token (9 × 384 = 8 × 432). Active counts parameters applied per token. MoE-12 has 1,318,288,640 stored parameters, 3,140,728,320 training FLOPs per token and 6,144 bytes of KV cache per token, and the 16-layer standard MoE has 2,963,343,360, 6,456,471,552 and 8,192. In the two partial-revisit variants, unshared core parameters have separate copies per visit (Appendix D.1). Residual scaling’s two parts use MoE-12 (a = 1) and modify output projections in its middle six layers. The learning-rate part halves their learning rate and doubles their weight-decay coefficient, and the initialization part halves their initial standard deviation with the same random draws (Appendix B.6). In the 3.0B setting, LoopTitan-Base is the 24-layer standard MoE under Muon (Section 6). Run-record names are in Tab. E1.

17

<!-- page 18 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

trade width for depth at MoE-12’s resources. Smaller head dimensions keep their KV cache within budget, and their ratio of expert to model width stays near MoE-18’s. In the 3.0B setting (3.0B stored parameters), the 16-layer standard MoE stores 2.2 times MoE-12’s parameters, and the 24-layer standard MoE corresponds to MoE-18. Relative to the 16-layer standard MoE, this setting’s looped MoE keeps the main-setting proportions (width ratio 0.82, head dimension 88 and 1.4 times the experts at 0.9 times expert width).

## A.2 How the three resources are counted

Stored parameters exclude the input embedding and output head. Training FLOPs per token equal three times the forward matrix FLOPs per position (one forward pass plus a backward pass charged at twice the forward), giving

$$
F _ { \mathrm { t r a i n } } \; = \; 3   \Big [   \sum _ { \ell   \in   \mathrm { c o m p u t e d \; l a y e r s } } \Big ( 2 P _ { \ell } ^ { \mathrm { a t t n } } + 4 w L + 2 w m _ { \ell } + 6 w f _ { \ell } k _ { \ell } \Big ) \; + \; 2 w n _ { \mathrm { v o c } } \Big ] .\tag{2}
$$

Here w is model width, $P _ { \ell } ^ { \mathrm { a t t a } }$ the parameter count of the four attention projections, $L = 4 0 9 6$ the keys charged per position (full sequence length) and $n _ { \mathrm { v o c } }$ the vocabulary size. Layer 𝓁’s router scores $m _ { \ell }$ experts and evaluates $k _ { \ell }$ of hidden width $f _ { \ell }$ . The sum runs over computed layers, so revisited layers count once per visit. The output head is charged once. We exclude normalization, position embeddings, softmax, expert selection and the optimizer. Forward terms sum to 1,046,909,440 for MoE-12.

Each computed layer caches one key and one value vector of its head dimension per context token (2 bytes per element). Each visit uses its own cache slot, because revisiting parameters does not merge cache entries. MoE-12 caches $1 2 \times 2 \times 1 2 8 \times 2 = 6 ,$ ,144 bytes per token and the looped MoE $18 \times 2 \times 88 \times 2 = 6,336\ (3.125\%$ more).

## A.3 Training and evaluation

All models of one scale share one training and evaluation protocol (Tab. A2). The seed alone fixes the initial weights, drawn on CPU in a fixed parameter order, and the data order. A model’s first training loss matches in every printed digit across its learning-rate grid. We calibrate one peak learning rate per optimizer and scale. Two cases depart from the protocol by design. The two parts of residual scaling change the learning rate and weight decay, or the initialization, of six layers (Tab. A1). One configuration of a published recipe trains at 3e−4 under AdamW (Appendix B.10).

**Learning rates.** In the main setting, full 5B-token grid runs on MoE-12 and the looped MoE select the peak learning rate minimizing validation BPB, with ties to the smaller rate (Tab. B3). The 3.0B setting takes its rate from a sweep at one eighth of the length of its 12B-token runs. Under AdamW it keeps the sweep’s best rate, because it treats AdamW’s optimum as independent of training length. Under Muon it multiplies the fitted optimum (the vertex of a parabola in log learning rate fitted to validation BPB) by $8 ^ { - 1 / 8 } \approx 0 . 7 7 1$ . We adopted this rule from main-setting fitted optima at 0.625B to 5B tokens (Appendix B.2).

The sweep trains the 16-layer standard MoE on 1.5B tokens, one eighth of the 12B-token runs (Tab. B3). Under AdamW, validation BPB is lowest at 1.7e−3, which the rule keeps. Under Muon, validation BPB is lowest at 2.4e−3, with fitted optimum 2.23e−3. Multiplying by 0.771 gives 1.72e−3, rounded to the nearest grid point, 1.7e−3. Every model in the 3.0B setting therefore trains at 1.7e−3 under both optimizers.

**Training lengths.** Longer or shorter training lengths use a fork (a run branching from a checkpoint with only the schedule’s end changed). The 20B run branches from the 5B run’s constant phase

18

<!-- page 19 of 45 -->

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Table A2 All models of one scale share one training and evaluation protocol. In the 3.0B setting, only the listed rows change. Token counts are target tokens scored by the loss. Exceptions are residual scaling’s two parts (Tab. A1) and one published recipe under AdamW (Appendix B.10).

<table><tr><td colspan="2">Data</td></tr><tr><td>Source</td><td>DCLM-baseline 1.0 [31], 19,624,997 documents scanned, 10,762 duplicates removed by document identifier and by the hash of the exact content</td></tr><tr><td>Splits</td><td>the first 8 bytes of the content hash modulo 100 assign a document to test (0), validation (1) or training (2</td></tr><tr><td>Training split</td><td>to 99), so no document text is shared between splits 24,000,067,249 tokens, of which a 5B run uses 5.0B</td></tr><tr><td>Validation split</td><td>10,001,497 tokens in 44,351,437 bytes, for learning-rate selection</td></tr><tr><td>Test split</td><td>10,009,889 tokens in 44,371,521 bytes, for every reported BPB</td></tr><tr><td>Tokenizer</td><td></td></tr><tr><td></td><td>Qwen3, vocabulary 151,669, with one token as beginning, end and padding</td></tr><tr><td>Sequences</td><td>4096 tokens of packed documents, each wrapped in begin and end tokens, with attention masked to the token&#x27;s document and positions restarting in each document</td></tr><tr><td></td><td></td></tr><tr><td colspan="2">Training in the main setting, 1.3B stored (0.2B active) 256 sequences, 1,048,576 tokens per update</td></tr><tr><td>Batch</td><td></td></tr><tr><td>Training length</td><td>4,769 updates (5.0B tokens), continued to 9,540 updates (10.0B) and 19,080 updates (20.0B)</td></tr><tr><td>Schedule</td><td>linear warm-up over 95 updates, constant, linear decay to 0 over the last 20%</td></tr><tr><td>Peak learning rate</td><td>1.2e-3 under AdamW, 1.7e-3 under Muon</td></tr><tr><td>AdamW</td><td> $1 0 ^ { - 8 }$  betas 0.9 and 0.95, epsilon , weight decay 0.1 with none on norms, embedding, head and routers, gradient clipping at norm 1.0</td></tr><tr><td>Muon</td><td>momentum 0.95 with Nesterov, 5 Newton-Schulz iterations, weight decay 0.1, learning rate multiplied by</td></tr><tr><td>Muon acts on</td><td>0.2√max(p, q) for a p × q matrix to match the root-mean-square update of AdamW attention projections and expert matrices, each expert orthogonalized separately, with AdamW as above</td></tr><tr><td></td><td>on embedding, head, routers and norms</td></tr><tr><td>Attention</td><td>one key-value head, no QK-norm, head dimension as in Tab. A1</td></tr><tr><td>Initialization</td><td>normal with standard deviation 0.02 for every matrix, output projections, routers, embedding and head</td></tr><tr><td></td><td>included, with no depth-dependent rescaling and norm scales 1</td></tr><tr><td>Loss</td><td>cross-entropy on the final output plus 0.01 times the router load-balance loss, no router z-loss</td></tr><tr><td>Precision</td><td>bfloat16 computation, float32 master weights, float32 router softmax</td></tr><tr><td>Seed</td><td>42 for every model, and also 43 and 44 for the main-setting models of Tab. B1</td></tr><tr><td>Hardware</td><td>8 H200 GPUs per run, gradient accumulation 2 (GPU hours in Tab. B5)</td></tr><tr><td colspan="2">Training in the 3.0B setting (0.5B active)</td></tr><tr><td>Training length</td><td>11,440 updates (12.0B tokens), in runs that branch from runs of 22,888 updates (24.0B tokens, one pass),</td></tr><tr><td></td><td>with shorter branches ending at 1,430, 2,860 and 5,720 updates</td></tr><tr><td>Schedule</td><td>linear warm-up over 458 updates, constant, linear decay to 0 over the last 20% of each run</td></tr><tr><td>Peak learning rate</td><td>1.7e-3 under both optimizers, from a sweep of shorter runs (Appendix A.3)</td></tr><tr><td>Hardware</td><td>16 H200 GPUs per run, no accumulation</td></tr><tr><td>Evaluation</td><td></td></tr><tr><td>Reported metric</td><td>BPB on the complete test split from the final checkpoint, at the trained number of visits, in batches of 4 sequences of 4096 tokens with document-masked attention</td></tr><tr><td>BPB</td><td>summed cross-entropy over ln 2 times the number of bytes of the target tokens, with special tokens excluded from both</td></tr><tr><td>Learning-rate selection</td><td>lowest validation BPB on the complete validation split, with ties to the smaller learning rate</td></tr></table>

19

<!-- page 20 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

at update 3,339, holds the peak rate to update 15,264 and decays over 3,816 updates. The 10B run branches from update 7,632 of the 20B run, decaying over 1,908 updates. Every other fork (mainsetting runs below 5B tokens and 3.0B-setting runs up to 12B) branches from the constant phase and decays over its last 20% of updates. A fork is accepted only if it changes solely the learning-rate schedule and matches its parent’s schedule through the branch point.

## A.4 Relation to SMELT’s recipe

The looped MoE keeps SMELT’s loop, sharing and residual scale [40] (Tab. A3). Its 88 experts of width 384 per layer match the three budgets, against 96 experts in the published model. We compare at SMELT’s ablation scale (0.2B active parameters).

Table A3 MoE-12 matches SMELT’s standard MoE in configuration, and the looped MoE keeps SMELT’s loop with 88 experts per layer instead of 96. Published values are from Wang et al. [40] at 0.2B active parameters.

<table><tr><td></td><td>As published [40]</td><td>This paper</td></tr><tr><td colspan="3">Standard MoE, in this paper MoE-12</td></tr><tr><td>Layers×width</td><td>12×1280</td><td>12×1280</td></tr><tr><td>Experts per layer</td><td>64, top-8</td><td>64, top-8</td></tr><tr><td>Stored parameters</td><td>1.32B</td><td>1.318B</td></tr><tr><td>Active parameters</td><td>0.207B (sparsity about 85%)</td><td>0.204B</td></tr><tr><td>Expert width</td><td>not reported</td><td>432</td></tr><tr><td>Attention</td><td>not reported</td><td>10 query heads of dimension 128</td></tr><tr><td colspan="3">Looped MoE</td></tr><tr><td>Layers computed twice</td><td>middle half of the stored layers</td><td>middle 6 of 12 (18 computed layers)</td></tr><tr><td>Shared between visits</td><td>all core parameters</td><td>attention, router, norms and experts</td></tr><tr><td>Residual scale</td><td>1/2 on both core branches, 1 outside</td><td>the same</td></tr><tr><td>Visits</td><td>fixed number, gradients through both</td><td>the same</td></tr><tr><td>Loss</td><td>cross-entropy on the final output</td><td>the same</td></tr><tr><td>Experts per layer</td><td>96</td><td>88 of width 384, at which the three budgets match</td></tr></table>

## B Further results

Unless stated otherwise, values use seed 42 in the main setting (1.3B stored parameters, 0.2B active, 5B tokens, 4,769 updates) with AdamW at 1.2e−3 or Muon at 1.7e−3. The main text reports three-seed means for nine models (Appendix B.1), and Tabs. B1 and B5 give seed-42 values and three-seed means. Values are last-update bits per byte on the complete held-out validation and test splits. Differences A − B are in test mBPB unless stated otherwise. They come from unrounded values, so they can differ by 0.1 from differences of rounded entries. Two standard errors, below which a difference is within noise, are 3.7 mBPB under AdamW and 1.7 under Muon with one seed each, and 2.1 and 1.0 with three seeds each (Appendix B.1).

## B.1 Seed repeats and run-to-run variation

We judge each difference by its optimizer’s run-to-run standard deviation s, 1.31 mBPB under AdamW and 0.62 under Muon (Tab. B1). We first repeated four main-setting models with seeds 43 and 44, which gives six model and optimizer pairs of three runs each. These six groups are the non-revisit control and the looped MoE under both optimizers, plus MoE-12 + 1 visit and the deeper control under Muon. We then repeated MoE-12 and MoE-18 under both optimizers, MoE-12 + 2× experts under Muon, and MoE-18 with the recipe’s expert layout and MoE-12 with residual scaling under

20

<!-- page 21 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

AdamW, nine models in all. The seed sets initialization and document order, with every other setting as in the seed-42 run. Each optimizer’s s pools all of its three-run groups, six under AdamW (12 degrees of freedom) and seven under Muon (14).

Within noise and beyond noise. Each optimizer’s s pools its three-run groups via $\begin{array} { r } { s ^ { 2 } = \sum _ { g } \sum _ { i } ( x _ { g i } - } \end{array}$ $\bar { x } _ { g } ) ^ { 2 } / ( 2 G )$ , for test BPB $x _ { g i }$ of seed i in group g across G groups (six under AdamW, seven under Muon). For models with $n _ { A }$ **and** $n _ { B }$ seeds (seed 42 alone has $n = 1 )$ , a difference has standard error $\sqrt { s _ { A } ^ { 2 } / n _ { A } + s _ { B } ^ { 2 } / n _ { B } }$ with the s of each model’s optimizer. A difference below two standard errors is within noise, and we say the two models match. Otherwise, the difference is beyond noise. Two standard errors are 3.7 mBPB under AdamW and 1.7 under Muon (one seed each), or 2.1 and 1.0 (three seeds each).

We registered one pooled s (1.03 mBPB). The two optimizers’ spreads differ (1.31 against 0.62 mBPB), so every verdict in this paper uses the s of the difference’s optimizer, and Tab. B2 gives the registered verdict beside it. The registered value was fixed before the results and pools the six groups of the first repeats. It lies between the two optimizers’ $S _ { z }$ so for a difference within one optimizer the registered verdict can differ in two ways only. It can place beyond noise a difference that is within noise under AdamW, and within noise a difference that is beyond noise under Muon. For example, the looped MoE minus MoE-18 under AdamW (1.9 mBPB, three seeds each) is within noise with AdamW’s s (two standard errors 2.1) and beyond noise with pooled s (1.7). Under Muon, MoE-12 + 1 visit minus the deeper control is beyond noise (within noise as registered).

## B.2 Learning-rate calibration

Across complete 5B-token grid runs, MoE-12 and the looped MoE select the same peak learning rate, 1.2e−3 under AdamW and 1.7e−3 under Muon (Tab. B3). Each rate minimizes validation BPB at an interior grid point. Muon’s optimum is flat and AdamW’s is narrow for MoE-12. From 1.2e−3 to 3.4e−3, either model’s test BPB changes by at most 2.0 mBPB under Muon. Under AdamW, MoE-12’s loss changes by +8.2 mBPB at 2.4e−3 (twice the selected rate) and +135.9 mBPB at 3.4e−3.

**Shared learning rate.** The recipe’s gain depends on the shared learning rate (Tab. B3, Fig. 3b). At 3e−4 (a quarter of AdamW’s calibrated rate), the two models match, 0.6 mBPB apart under AdamW and 0.1 mBPB under Muon. At twice the calibrated rate under AdamW, the looped MoE is 10.7 mBPB lower because MoE-12’s loss rises faster. At 3.4e−3 under AdamW, MoE-12 reaches 1.135 test BPB and the looped MoE is 131.1 mBPB lower.

**Training length and the 3.0B setting.** The optimum also depends on training length (Tab. B4). Shorter runs branch from the grid runs during the peak-rate phase and decay over their final 20% of updates. The fitted optimum is the vertex of a parabola in log learning rate fitted to validation BPB. Under AdamW, it stays between 1.27e−3 and 1.46e−3 at every length, inside one grid step (1.2e−3 to 1.7e−3), and under Muon it falls. By the rule in Appendix A.3, a run one eighth as long predicts the 5B optimum within a factor of $\sqrt { 2 }$ (one grid step). In the 3.0B setting, the 16-layer standard MoE at 1.5B tokens has its minimum at 1.7e−3 under AdamW and at 2.4e−3 under Muon, where the fitted optimum is 2.23e−3 (Tab. B3). From these values, every model of the 3.0B setting uses 1.7e−3 under both optimizers (Appendix A.3).

## B.3 Every model at 5B tokens

Every model trained with both optimizers has lower loss under Muon than under AdamW (Tab. B5). Between three-seed means, Muon lowers MoE-12’s loss by 23.6 mBPB (Tab. B8).

21

<!-- page 22 of 45 -->

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Table B1 The run-to-run standard deviation is 1.31 mBPB under AdamW and 0.62 under Muon. Test BPB in the main setting. SD is each row’s three-run standard deviation, pooled by optimizer in the tinted rows.

| Model | Optimizer | Seed 42 | Seed 43 | Seed 44 | Mean | SD (mBPB) |
| --- | --- | --- | --- | --- | --- | --- |
| Looped MoE | AdamW | 0.9905 | 0.9925 | 0.9904 | 0.9912 | 1.20 |
| Non-revisit control | AdamW | 0.9906 | 0.9923 | 0.9886 | 0.9905 | 1.85 |
| MoE-12 | AdamW | 0.9995 | 0.9971 | 0.9959 | 0.9975 | 1.86 |
| MoE-18 | AdamW | 0.9926 | 0.9935 | 0.9930 | 0.9930 | 0.46 |
| MoE-18 with the recipe's expert layout | AdamW | 0.9936 | 0.9955 | 0.9931 | 0.9941 | 1.25 |
| MoE-12 with residual scaling | AdamW | 0.9955 | 0.9966 | 0.9962 | 0.9961 | 0.52 |
| s under AdamW, six groups |  |  |  |  |  | 1.31 |
| Looped MoE | Muon | 0.9707 | 0.9704 | 0.9710 | 0.9707 | 0.28 |
| Non-revisit control | Muon | 0.9710 | 0.9701 | 0.9691 | 0.9701 | 0.96 |
| MoE-12+1 visit | Muon | 0.9621 | 0.9631 | 0.9619 | 0.9624 | 0.62 |
| Deeper control | Muon | 0.9639 | 0.9633 | 0.9633 | 0.9635 | 0.36 |
| MoE-12 | Muon | 0.9744 | 0.9740 | 0.9734 | 0.9739 | 0.49 |
| MoE-18 | Muon | 0.9702 | 0.9713 | 0.9712 | 0.9709 | 0.65 |
| MoE-12+2× experts | Muon | 0.9645 | 0.9640 | 0.9654 | 0.9647 | 0.69 |
| s under Muon, seven groups |  |  |  |  |  | 0.62 |
| Registered s, the first six groups |  |  |  |  |  | 1.03 |

Table B2 Over three seeds, the looped MoE matches the non-revisit control under both optimizers, and MoE-12 + 1 visit is 1.1 mBPB below the deeper control (beyond noise, lower in every seed). Differences A − B of seed means in test mBPB, with one standard error and per-seed values in tinted rows. Seeds gives $n _ { A }$ vs $n _ { B } .$ Verdict is within noise when Mean (not a single seed) is below two standard errors with its optimizer’s s, and beyond noise otherwise. Registered uses the pooled s and is bold where it differs.

<table><tr><td rowspan="2">Difference A - B (mBPB)</td><td colspan="2">Seed</td><td rowspan="2"></td><td rowspan="2"></td><td rowspan="2"></td><td rowspan="2"></td><td rowspan="2">Registered</td></tr><tr><td>42</td><td>43 44 Mean</td></tr><tr><td>Under AdamW</td><td></td><td></td><td></td><td></td><td></td><td>SE Seeds Verdict</td><td></td><td></td></tr><tr><td>Looped MoE - non-revisit control</td><td></td><td>-0.1 +0.3 +1.8</td><td></td><td>+0.7 1.07</td><td></td><td></td><td>3 vs 3 within noise</td><td>within noise</td></tr><tr><td>Looped MoE - MoE-18</td><td>-2.1</td><td></td><td></td><td>-1.91.07</td><td></td><td></td><td>3 vs 3 within noise</td><td>beyond noise</td></tr><tr><td>Non-revisit control – MoE-18</td><td>-2.0</td><td></td><td></td><td>-2.61.07</td><td></td><td></td><td>3 vs 3 beyond noise</td><td>beyond noise</td></tr><tr><td>Non-revisit control – MoE-18 with the recipe&#x27;s expert layout</td><td></td><td>-3.0 -3.3 -4.6</td><td></td><td>-3.6 1.07</td><td></td><td></td><td>3 vs 3 beyond noise</td><td>beyond noise</td></tr><tr><td>MoE-12 with residual scaling – MoE-12</td><td>-4.0</td><td></td><td></td><td>-1.4 1.07</td><td></td><td></td><td>3 vs 3 within noise</td><td>within noise</td></tr><tr><td>MoE-18 - MoE-12</td><td>-6.9</td><td></td><td></td><td>-4.51.07</td><td></td><td></td><td>3 vs 3 beyond noise beyond noise</td><td></td></tr><tr><td>Looped MoE - MoE-12</td><td>-9.0</td><td></td><td></td><td>-6.3 1.07</td><td></td><td></td><td>3 vs 3 beyond noise beyond noise</td><td></td></tr><tr><td colspan="9">Under Muon</td></tr><tr><td>Looped MoE - non-revisit control</td><td>-0.4 +0.3 +1.8</td><td></td><td></td><td>+0.6 0.50</td><td></td><td>3 vs 3 within noise</td><td></td><td>within noise</td></tr><tr><td>Looped MoE - MoE-18</td><td>+0.5</td><td></td><td></td><td>-0.2 0.50</td><td></td><td></td><td>3 vs 3 within noise</td><td>within noise</td></tr><tr><td>Non-revisit control – MoE-18</td><td>+0.9</td><td></td><td></td><td></td><td></td><td></td><td>-0.8 0.50 3 vs 3 within noise</td><td>within noise</td></tr><tr><td>Non-revisit control – MoE-18 with the recipe&#x27;s expert layout</td><td>+0.0</td><td></td><td></td><td>-0.90.71</td><td></td><td></td><td>3 vs 1 within noise</td><td>within noise</td></tr><tr><td>MoE-18 - MoE-12</td><td>-4.2</td><td></td><td></td><td>-3.00.50</td><td></td><td></td><td>3 vs 3 beyond noise beyond noise</td><td></td></tr><tr><td>Looped MoE - MoE-12</td><td>-3.7</td><td></td><td></td><td>-3.2 0.50</td><td></td><td></td><td></td><td>3 vs 3 beyond noise beyond noise</td></tr><tr><td>MoE-12 + 1 visit – deeper control</td><td>-1.8 -0.2 -1.4</td><td></td><td></td><td>-1.1 0.50</td><td></td><td></td><td>3 vs 3 beyond noise within noise</td><td></td></tr><tr><td>MoE-12 + 1 visit − MoE-12 + 2× experts</td><td>-2.4</td><td></td><td></td><td>-2.3 0.50</td><td></td><td></td><td>3 vs 3 beyond noise beyond noise</td><td></td></tr><tr><td>MoE-12 + 1 visit - MoE-12</td><td>-12.2</td><td></td><td></td><td>-11.50.50</td><td></td><td></td><td></td><td>3 vs 3 beyond noise beyond noise</td></tr><tr><td>Deeper control – MoE-12</td><td>-10.4</td><td></td><td></td><td></td><td></td><td></td><td></td><td>-10.4 0.50 3 vs 3 beyond noise beyond noise</td></tr><tr><td colspan="9">Difference of two differences, with two standard errors of 2.57 mBPB</td></tr><tr><td>Residual-scaling step under Muon – under AdamW</td><td>+3.0</td><td></td><td></td><td>+2.7</td><td></td><td></td><td>beyond noise within noise</td><td></td></tr></table>

Tinted rows list each seed’s difference, and other rows list seed 42 and the mean. For 1 vs 1, 3 vs 1 and 3 vs 3 seeds, two standard errors are 3.7, 3.0 and 2.1 mBPB under AdamW, 1.7, 1.4 and 1.0 under Muon, and 2.9, 2.4 and 1.7 with pooled s. Under Muon, MoE-18 with the recipe’s expert layout has seed 42 only. The residual-scaling step (Section 4) is the non-revisit control minus MoE-18 with the recipe’s expert layout. The last row combines both optimizers’ s (two standard errors 2.9 mBPB with pooled s), with three seeds against one for the Muon step and three seeds each for the AdamW step.

22

<!-- page 23 of 45 -->

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Table B3 MoE-12 and the looped MoE select the same learning rate under each optimizer, with interior minima. Upper blocks use complete 5B-token runs, and their tinted rows mark the lowest validation BPB. The lower block sweeps the 16-layer standard MoE (width 2048, 3.0B stored parameters) for 1.5B tokens (constant to update 1,144, decay over 286 updates). There, bold marks the lowest validation BPB, and the tinted row gives the long-run rate under both optimizers.

| Main setting, 5B tokens | Mo | E-12 | Loope | d MoE | Looped MoE - MoE-12 |
| --- | --- | --- | --- | --- | --- |
| Peak learning rate | Val. BPB | Test BPB | Val. BPB | Test BPB | Test (mBPB) |
| AdamW |  |  |  |  |  |
| 1.5e-4 | 1.0837 | 1.0814 | 1.0857 | 1.0837 | +2.29 |
| 3e-4 | 1.0320 | 1.0299 | 1.0311 | 1.0293 | -0.63 |
| 6e-4 | 1.0064 | 1.0047 | 1.0037 | 1.0018 | -2.81 |
| 1.2e-3 | 1.0013 | 0.9995 | 0.9922 | 0.9905 | -8.99 |
| 1.7e-3 | 1.0014 | 0.9998 | 0.9940 | 0.9920 | -7.78 |
| 2.4e-3 | 1.0095 | 1.0077 | 0.9988 | 0.9970 | -10.70 |
| 3.4e-3 | 1.1384 | 1.1354 | 1.0061 | 1.0044 | -131.05 |
| Muon |  |  |  |  |  |
| 3e-4 | 1.0080 | 1.0064 | 1.0081 | 1.0063 | -0.07 |
| 6e-4 | 0.9854 | 0.9837 | 0.9837 | 0.9820 | -1.64 |
| 1.2e-3 | 0.9770 | 0.9755 | 0.9737 | 0.9719 | -3.64 |
| 1.7e-3 | 0.9761 | 0.9744 | 0.9724 | 0.9707 | -3.70 |
| 2.4e-3 | 0.9763 | 0.9747 | 0.9725 | 0.9707 | -4.02 |
| 3.4e-3 | 0.9782 | 0.9764 | 0.9732 | 0.9714 | -4.97 |

| 3.0B setting, 1.5B tokens | Standard M | oE, AdamW | Standard | MoE, Muon |
| --- | --- | --- | --- | --- |
| Peak learning rate | Val. BPB | Test BPB | Val. BPB | Test BPB |
| 6e-4 | 1.1041 | 1.1013 | 1.0743 | 1.0718 |
| 8.5e-4 | 1.0918 | 1.0890 | 1.0613 | 1.0587 |
| 1.2e-3 | 1.0841 | 1.0813 | 1.0519 | 1.0496 |
| 1.7e-3 | 1.0823 | 1.0797 | 1.0476 | 1.0452 |
| 2.4e-3 | 1.0945 | 1.0916 | 1.0466 | 1.0443 |
| 3.4e-3 | - | - | 1.0492 | 1.0466 |

Table B4 With longer training, the fitted learning-rate optimum falls under Muon and moves by less than one grid step under AdamW. Parabola vertex in log learning rate fitted to main-setting validation BPB.

<table><tr><td rowspan="2">Training tokens</td><td colspan="2">AdamW</td><td colspan="2">Muon</td></tr><tr><td>MoE-12</td><td>Looped MoE</td><td>MoE-12</td><td>Looped MoE</td></tr><tr><td>0.625B</td><td>1.46e-3</td><td>1.41e-3</td><td>2.55e-3</td><td>3.0e-3</td></tr><tr><td>1.25B</td><td>1.45e-3</td><td>1.35e-3</td><td>2.25e-3</td><td>2.86e-3</td></tr><tr><td>2.5B</td><td>1.45e-3</td><td>1.32e-3</td><td>2.07e-3</td><td>2.40e-3</td></tr><tr><td>5B</td><td>1.43e-3</td><td>1.27e-3</td><td>1.90e-3</td><td>1.97e-3</td></tr></table>

## B.4 Longer training and the 3.0B setting

Beyond 5B tokens and in the 3.0B setting, runs use one seed, and verdicts use the main setting’s s (Tab. B6 and Appendix B.1). The 20B run branches from the 5B run before decay (update 3,339), and the 10B run branches from the 20B run, all at the same peak learning rate (Appendix A.3). In the 3.0B setting, each 12B run branches from a peak-rate run and decays linearly to zero over its final 20%. In every setting, the looped MoE minus the non-revisit control lies between +1.0 and −1.3 mBPB, within noise under both optimizers.

**Training length.** The recipe’s gain also depends on training length (Fig. B1). At calibrated learning rates and 0.625B tokens, the looped MoE has higher loss than MoE-12 by 3.4 mBPB under AdamW

23

<!-- page 24 of 45 -->

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Table B5 Every model trained with both optimizers is lower under Muon than under AdamW, by 19.6 to 32.8 mBPB (last column). Test BPB and GPU hours at seed 42. ∆ and 3 seeds give test mBPB relative to MoE-12 under the same optimizer, at seed 42 and between three-seed means. The last column gives test mBPB under Muon minus under AdamW at seed 42.

<table><tr><td rowspan="2">Model</td><td colspan="4">AdamW</td><td colspan="4">Muon</td><td rowspan="2">Muon - AdamW</td></tr><tr><td>Test</td><td>Δ</td><td>3 seeds</td><td>GPU h</td><td>Test</td><td>Δ</td><td>3 seeds</td><td>GPU h</td></tr><tr><td>The five steps</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>MoE-12</td><td>0.9995</td><td>0</td><td>0</td><td>35.4</td><td>0.9744</td><td>0</td><td>0</td><td>35.6</td><td>-25.16</td></tr><tr><td>MoE-12 with finer experts</td><td>0.9953</td><td>-4.22</td><td></td><td>37.7</td><td>0.9735</td><td>-0.86</td><td></td><td>36.5</td><td>-21.79</td></tr><tr><td>MoE-18</td><td>0.9926</td><td>-6.91</td><td>-4.5</td><td>40.2</td><td>0.9702</td><td>-4.21</td><td>-3.0</td><td>38.8</td><td>-22.45</td></tr><tr><td>MoE-18 with the recipe&#x27;s expert layout</td><td>0.9936</td><td>-5.91</td><td></td><td>38.9</td><td>0.9710</td><td>-3.36</td><td></td><td>38.7</td><td>-22.61</td></tr><tr><td>Non-revisit control</td><td>0.9906</td><td>-8.89</td><td>-7.0</td><td>40.5</td><td>0.9710</td><td>-3.33</td><td>-3.8</td><td>40.4</td><td>-19.60</td></tr><tr><td>Looped MoE</td><td>0.9905</td><td>-8.99</td><td>-6.3</td><td>40.9</td><td>0.9707</td><td>-3.70</td><td>-3.2</td><td>39.0</td><td>-19.87</td></tr><tr><td>Variants of the looped MoE</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Experts revisited</td><td>0.9942</td><td>-5.34</td><td></td><td>41.0</td><td>0.9712</td><td>-3.19</td><td></td><td>39.2</td><td>-23.00</td></tr><tr><td>Experts and router revisited</td><td>0.9903</td><td>-9.20</td><td></td><td>40.9</td><td>0.9695</td><td>-4.88</td><td></td><td>39.2</td><td>-20.83</td></tr><tr><td>Looped MoE, 3 visits</td><td>0.9927</td><td>-6.83</td><td></td><td>41.5</td><td>0.9709</td><td>-3.52</td><td></td><td>41.5</td><td>-21.84</td></tr><tr><td>Looped MoE, 4 visits</td><td>0.9925</td><td>-7.08</td><td></td><td>41.7</td><td>0.9726</td><td>-1.73</td><td></td><td>41.7</td><td>-19.81</td></tr><tr><td colspan="2">Residual scaling on the middle six layers of MoE-12</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>MoE-12 with residual scaling</td><td>0.9955</td><td>-4.01</td><td>-1.4</td><td>42.0</td><td>0.9745</td><td>+0.10</td><td></td><td>42.0</td><td>-21.05</td></tr><tr><td>MoE-12, learning-rate part</td><td>0.9967</td><td>-2.85</td><td></td><td>35.5</td><td>0.9753</td><td>+0.96</td><td></td><td>37.3</td><td>-21.35</td></tr><tr><td>MoE-12, initialization part</td><td>0.9972</td><td>-2.30</td><td></td><td>35.4</td><td>0.9735</td><td>-0.91</td><td></td><td>37.6</td><td>-23.77</td></tr><tr><td>Standard MoEs of 24 and 36 layers</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>MoE-24</td><td>0.9974</td><td>-2.18</td><td></td><td>63.4</td><td>0.9729</td><td>-1.53</td><td></td><td>62.1</td><td>-24.50</td></tr><tr><td>MoE-36</td><td>1.0099</td><td>+10.40</td><td></td><td>55.9</td><td>0.9772</td><td>+2.78</td><td></td><td>53.9</td><td>-32.78</td></tr><tr><td colspan="10">Compute scaling and expert scaling, not at matched budgets (Section 2.3)</td></tr><tr><td>MoE-12 +1 visit</td><td>0.9847</td><td>-14.80</td><td></td><td>45.6</td><td>0.9621</td><td>-12.24</td><td>-11.5</td><td>44.5</td><td>-22.60</td></tr><tr><td>Deeper control</td><td></td><td></td><td></td><td></td><td>0.9639</td><td>-10.43</td><td>-10.4</td><td>51.3</td><td></td></tr><tr><td>MoE-12 + 2× experts</td><td>0.9852</td><td>-14.29</td><td></td><td>38.6</td><td>0.9645</td><td>-9.85</td><td>-9.3</td><td>36.8</td><td>-20.72</td></tr></table>

Blank cells in 3 seeds have seed 42 only, except MoE-18 with the recipe’s expert layout under AdamW (three seeds in Tab. B1), and the deeper control trains with Muon only. GPU hours are those of the run that completed, and MoE-12 + 1 visit, MoE-24, MoE-36 and the deeper control train with activation checkpointing.

Table B6 Beyond 5B tokens and in the 3.0B setting, the looped MoE still matches the non-revisit control under both optimizers (last column). Test BPB at seed 42, and the looped MoE minus the non-revisit control in test mBPB. Adjacent test-BPB columns differ by one step of Tab. 1. The shape change yields MoE-18 (1.3B stored parameters) and the 24-layer standard MoE of width 1672 (3.0B).

<table><tr><td colspan="5">After the</td><td rowspan="2">Non-revisit</td><td colspan="2">Looped MoE -</td></tr><tr><td>Stored</td><td>Tokens</td><td>Optimizer</td><td>Standard MoE</td><td>shape change</td><td>control Looped MoE</td><td>non-revisit control (mBPB)</td></tr><tr><td>1.3B</td><td>10B</td><td>AdamW</td><td>0.9583</td><td>0.9514</td><td>0.9490</td><td>0.9491</td><td>+0.1</td></tr><tr><td></td><td></td><td>Muon</td><td>0.9403</td><td>0.9353</td><td>0.9361</td><td>0.9357</td><td>-0.4</td></tr><tr><td></td><td>20B</td><td>AdamW</td><td>0.9263</td><td>0.9201</td><td>0.9171</td><td>0.9181</td><td>+1.0</td></tr><tr><td></td><td></td><td>Muon</td><td>0.9135</td><td>0.9083</td><td>0.9090</td><td>0.9085</td><td>-0.4</td></tr><tr><td>3.0B</td><td>12B</td><td>AdamW</td><td>0.9143</td><td>0.9083</td><td>0.9067</td><td>0.9070</td><td>+0.3</td></tr><tr><td></td><td></td><td>Muon</td><td>0.9003</td><td>0.8966</td><td>0.8963</td><td>0.8950</td><td>-1.3</td></tr><tr><td></td><td>24B</td><td>AdamW</td><td>0.8839</td><td></td><td>0.8763</td><td>0.8771</td><td>+0.8</td></tr><tr><td></td><td></td><td>Muon</td><td>0.8734</td><td></td><td>0.8689</td><td>0.8678</td><td>-1.1</td></tr></table>

(within noise, two standard errors 3.7) and 5.7 under Muon (beyond noise). Under AdamW, the looped MoE is lower from 1.25B tokens. Under Muon, the two match at 1.25B tokens, and the looped MoE is lower from 2.5B. In the 3.0B setting, the looped MoE has lower loss than the 16-layer standard MoE at every length from 1.5B tokens under both optimizers. At 24B tokens, the 3.0B setting compares

24

<!-- page 25 of 45 -->

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

the standard MoE, the non-revisit control and the looped MoE (Tab. B6). In both panels, the runs of one curve share their early training, so its points are not independent.

## a 1.3B stored parameters

![Chart block](doc:b9f1bf2/tier:basic/page:25/block:5)

![Chart block](doc:b9f1bf2/tier:basic/page:25/block:6)

Figure B1 The looped recipe has no gain at 0.625B tokens (a). Its gain appears with longer training and, under Muon, grows with length at both scales (a, b). Looped MoE minus standard MoE in test mBPB under the same optimizer (learning rates in Appendix B.2, one seed per point). Points on one curve share early training. Filled dots are beyond noise and hollow dots within noise (two standard errors of a one-seed difference, 3.7 mBPB under AdamW and 1.7 under Muon, Appendix B.1).

## B.5 The shape change, step by step and by depth

**Single steps.** At seed 42, the shape change’s two steps gain differently across optimizers (Fig. B2, models in Tab. A1). Finer experts gain 4.2 mBPB under AdamW and 0.9 under Muon, and the deeper, narrower stack gains 2.7 and 3.4. Under AdamW, finer experts alone are beyond noise (two standard errors 3.7 mBPB), and the deeper, narrower stack is within noise. Under Muon, the deeper, narrower stack alone is beyond noise, and finer experts are within noise. The recipe’s expert layout changes loss by +1.0 and +0.8 mBPB (within noise). Residual scaling changes it by −3.0 under AdamW (within noise, and −3.6 over three seeds each, beyond noise) and +0.03 under Muon (within noise). Revisit gains 0.1 and 0.4 mBPB at seed 42 and costs 0.7 and 0.6 over three seeds, within noise under both optimizers (Tab. B2).

**Four depths.** Among four standard MoEs at matched budgets (seed 42), MoE-18 has the lowest loss under both optimizers (Fig. B3, Tab. A1). MoE-24 is 4.7 mBPB higher under AdamW and 2.7 under Muon, and MoE-36 is 17.3 and 7.0 mBPB higher. These four differences are beyond noise.

## B.6 Residual scaling, its two parts and the learning rate

On MoE-12, residual scaling and its two parts change only the middle six layers (Fig. 3a, raw losses in Tab. B5). The learning-rate part halves their output projections’ learning rate and doubles the weight-decay coefficient, so decay per update stays unchanged. The initialization part halves those projections’ initialization. In the recipe, residual scaling lowers the non-revisit control’s loss by 3.6 mBPB under AdamW over three seeds each (beyond noise, Tab. B2). On MoE-12 under AdamW, it changes the loss by −1.4 mBPB between three-seed means (within noise). Its two parts have seed 42 only and change MoE-12’s loss by −0.8 and −0.3 mBPB against its three-seed mean, each within noise. Under Muon, residual scaling changes the non-revisit control’s loss by −0.9 mBPB and MoE-12’s by +0.6, and its two parts change MoE-12’s by +1.42 and −0.45 mBPB, each with seed 42 against three-seed means. Each is within noise, and the learning-rate part only just (two standard errors 1.42 mBPB).

25

<!-- page 26 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

![Chart block](doc:b9f1bf2/tier:basic/page:26/block:2)

Figure B2 The shape change is beyond noise as a whole under both optimizers. Of its two steps alone, finer experts are beyond noise under AdamW and the deeper, narrower stack under Muon. Bars use seed 42, with total recipe change −9.0 (AdamW) and −3.7 mBPB (Muon), versus −6.3 and −3.2 between three-seed means (Fig. 1). Gray bars raise loss, and schematics follow Fig. 2. The revisit band marks two standard errors around the non-revisit control.

![Chart block](doc:b9f1bf2/tier:basic/page:26/block:4)

Figure B3 Of four depths at matched budgets, 18 layers give the lowest loss under both optimizers. Standard MoEs of 12, 18, 24 and 36 layers in test mBPB relative to MoE-12 under the same optimizer (seed 42).

Under AdamW, halving the whole model’s learning rate gives the 6e−4 grid point (Tab. B3). The weight-decay coefficient is unchanged, so decay per update halves in every layer. Global halving (seed 42) raises MoE-12’s loss by 7.2 mBPB against its three-seed mean (beyond noise) and the looped MoE’s by 11.3 mBPB against its seed-42 run. On MoE-12, the learning-rate part and global halving differ by 8.0 mBPB (beyond noise). Muon’s grid has no point at half the calibrated rate. Its two neighbors change MoE-12’s seed-42 loss by +1.1 mBPB at 1.2e−3 (within noise) and +9.3 mBPB at 6e−4.

## B.7 Adding compute

Under Muon, the deeper control obtains 90.2% of one more visit’s gain over three seeds and 85.2% with seed 42 alone (Tab. B2). The loss of MoE-12 + 1 visit is 1.1 mBPB below the deeper control’s, lower in every seed and beyond noise (two standard errors 1.0 mBPB). This difference is about a tenth of the visit’s gain. The two models also differ in experts per layer (64 against 42) and residual scaling. Under AdamW, MoE-12 + 1 visit and MoE-12 + 2× experts match, 0.5 mBPB apart with one seed each.

MoE-12 + 1 visit has residual scaling, which alone changes MoE-12’s loss by −1.4 mBPB under AdamW (three seeds each, within noise) and +0.6 under Muon (seed 42 against three seeds, within noise,

26

<!-- page 27 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Appendix B.6). With seed 42, one more visit gains 14.8 mBPB over MoE-12 under AdamW and 12.2 under Muon. Against MoE-12 with that residual scaling, the visit gains 10.8 and 12.3 mBPB. We did not train the visit without residual scaling.

## B.8 Gains as training tokens

We convert each gain into equivalent training tokens on MoE-12 (Tab. B7). We interpolate MoE-12’s test loss linearly in log training tokens between the 5B, 10B and 20B endpoints (one seed each) and never extrapolate. The three runs share early training (Appendix B.4), so the three points are not independent.

Table B7 By interpolation, Muon is worth about 1.5 times MoE-12’s training tokens at 5B. Under Muon, spending one more visit’s compute on training tokens would gain at least as much as the visit. Every gain uses seed 42 at 5B tokens. Tokens is the multiple of 5B tokens where MoE-12 reaches that test loss under the same optimizer. The lower block compares the two optimizers on MoE-12 at equal test loss.

|  | AdamW |  | Muon |  |
| --- | --- | --- | --- | --- |
| Model | Gain (mBPB) | Tokens (×) | Gain (mBPB) | Tokens (×) |
| MoE-18 (shape change) | 6.9 | 1.12 | 4.2 | 1.09 |
| Non-revisit control | 8.9 | 1.16 | 3.3 | 1.07 |
| Looped MoE (the recipe) | 9.0 | 1.16 | 3.7 | 1.08 |
| MoE-12+1 visit | 14.8 | 1.28 | 12.2 | 1.28 |
| Deeper control | - | - | 10.4 | 1.24 |
| MoE-12+2× experts | 14.3 | 1.27 | 9.9 | 1.22 |
| MoE-12 on 1.31 times the tokens | 16.3 | 1.31 | 13.4 | 1.31 |

| MoE-12 at equal test loss Token | s under Muon Tokens under | AdamW (× Muon's) |
| --- | --- | --- |
| At Muon's 5B loss (a gain of25.2mBPB over AdamW) | 5B | 1.53 |
| At AdamW's 10B loss | 6.9B | 1.44 |
| At AdamW's 20B loss | 14.4B | 1.39 |

At 1.31 times the tokens (MoE-12 at the training FLOPs of MoE-12 + 1 visit), the gain is an interpolated estimate, not a run. A quadratic in log tokens changes each multiple by at most 0.03 and gives 17.4 and 14.3 mBPB for that row.

## B.9 The optimizer and LoopTitan-Base in every setting

Muon lowers every model’s loss in every setting (Tabs. B5 and B6). On the standard MoE, Muon’s gain shrinks with training length and exceeds the recipe’s gain under AdamW in every setting (Tab. B8). Under Muon, the looped MoE is within 1.6 mBPB of **LoopTitan-Base** in every setting. Every difference is within noise (two standard errors 1.0 mBPB for three seeds each at 5B tokens, 1.7 for one seed each elsewhere).

**Training time.** At matched compute and 5B tokens, MoE-18 took 38.8 GPU hours under Muon and 40.2 under AdamW, against 35.6 and 35.4 for MoE-12 (+9.0% and +13.7%, every model in Tab. B5). These GPU hours come from training runs on 8 H200 GPUs, not a controlled timing benchmark. Two seeds of one model can differ by up to 11% (40.9 and 45.4 hours for the looped MoE under AdamW), so only the difference under AdamW exceeds between-seed spread.

## B.10 Nine published looped recipes under one protocol

**LoopTitan** implements nine published looped recipes as twelve configurations of one model under our training setup (Tab. B9). The looped MoE recipe [40] has four configurations (two, three and

27

<!-- page 28 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Table B8 In every setting, changing the optimizer gains more than the looped recipe gains under AdamW. Differences A − B in test mBPB at calibrated learning rates. Ratio divides the first difference by the second. In the 3.0B setting, the standard MoE has 16 layers of width 2048, and LoopTitan-Base is the 24-layer standard MoE of width 1672 trained with Muon.

<table><tr><td colspan="3">Muon - AdamW,</td><td rowspan="2">Looped MoE - standard MoE, both with AdamW</td><td rowspan="2">Ratio</td><td rowspan="2">MoE with AdamW</td><td rowspan="2">LoopTitan-Base - standard Looped MoE - LoopTitan-Base, both with Muon</td></tr><tr><td></td><td>Stored Tokens</td><td>standard MoE</td></tr><tr><td rowspan="3">1.3B</td><td>5B</td><td>-23.6</td><td>-6.3</td><td>3.7</td><td>-26.6</td><td>-0.2</td></tr><tr><td>10B</td><td>-17.9</td><td>-9.2</td><td>2.0</td><td>-23.0</td><td>+0.4</td></tr><tr><td>20B</td><td>-12.8</td><td>-8.2</td><td>1.6</td><td>-18.0</td><td>+0.2</td></tr><tr><td>3.0B</td><td>12B</td><td>-14.0</td><td>-7.4</td><td>1.9</td><td>-17.8</td><td>-1.6</td></tr></table>

The 5B row gives differences of three-seed means (Tab. 1), and other rows use seed 42.

Table B9 Under Muon, LoopTitan-Base matches three of the looped MoE’s four configurations. Rows are the twelve configurations of the nine published designs that LoopTitan implements today, each our adaptation under one protocol, not the design in its original setting. Seed 42 at 5B tokens, with AdamW at 1.2e−3 and Muon at 1.7e−3 unless noted. The last three columns give test mBPB minus MoE-12 under the same optimizer and minus LoopTitan-Base under Muon. Fig. 5b subtracts the three-seed mean of LoopTitan-Base instead of its seed 42, which lowers every one-seed value by the same amount, and gives the looped MoE between three-seed means (−0.2 mBPB, Tab. B2).

<table><tr><td rowspan="2">Design</td><td colspan="2"></td><td colspan="2">Budgets (%)</td><td colspan="2">vs MoE-12</td><td>vs LoopTitan-Base</td></tr><tr><td>Source</td><td>Layers</td><td>Stored FLOPs</td><td>KV</td><td>AdamW</td><td>Muon</td><td>Muon</td></tr><tr><td>Middle half run twice (the looped MoE)</td><td>[40]</td><td>3+6×2+3</td><td>-0.3</td><td>+3.1 +2.4</td><td>-8.99</td><td>-3.70</td><td>+0.51</td></tr><tr><td>All core parameters shared, core residuals ×1/2 three visits</td><td></td><td>3+4×3+3</td><td>+0.1</td><td>+2.5 +3.1</td><td>-6.83</td><td>-3.52</td><td>+0.69</td></tr><tr><td>Core residuals×1/3, 18 executed layers</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>four visits Core residuals × 1/4</td><td></td><td>3+3×4+3</td><td>0.0</td><td>+2.7</td><td>+3.1</td><td>-7.08 -1.73</td><td>+2.48</td></tr><tr><td>per-visit residual split</td><td>[18]</td><td>3+6×2+3</td><td>-0.3</td><td>+2.4 +3.1</td><td></td><td>-7.51 -4.09</td><td>+0.12</td></tr><tr><td colspan="8">Residual scales (0.25, 1) in place of (0.5, 0.5), not the complete method of its source Double-expert core visited twice [41] 2+4×2+2 0.0 +0.1</td></tr><tr><td>Core with twice the experts and half the layers, attention per visit, shared experts, router and norms Short middle loop, four visits 0.0</td><td>[8]</td><td>2+2×4+2</td><td>-0.1</td><td>+0.2</td><td>0.0 +2.72</td><td>-2.29 -0.83</td><td>+3.38</td></tr><tr><td colspan="8">+8.09 +3.88 Independent prelude and coda around a shared middle loop, fixed depth, full backpropagation through time</td></tr><tr><td>All layers twice, LoRA per visit Layers shared cyclically, zero-initialized LoRA of rank 160 on the attention projections, experts not adapted</td><td>6×2 [2]</td><td></td><td>+0.3</td><td>+3.1</td><td>0.0 -2.19</td><td>+3.93</td><td>+8.14</td></tr><tr><td colspan="8">Experts shared by four layers</td></tr><tr><td>Consecutive layers share their experts only, with attention, router and norms per layer and expert learning rate × 0.5</td><td>[22]</td><td>3 groups× 4</td><td>+0.2</td><td>+0.6</td><td>0.0 +4.42</td><td>+8.07</td><td>+12.29</td></tr><tr><td colspan="8">[16] Sampled depth, random start</td></tr><tr><td>Depth sampled per micro-batch with mean 4, gradient through the last 2 visits, evaluated at depth 4</td><td></td><td>1+2×4+1</td><td>0.0</td><td></td><td></td><td>-0.1 +4.2 +435.61 +10.68</td><td>+14.89</td></tr><tr><td colspan="8">with AdamW at 3e-4</td></tr><tr><td>Tied core ×8, input injected</td><td>[21]</td><td>2+1×8+2</td><td>-0.3</td><td>+2.4 0.0</td><td>+49.57</td><td>+15.90 +16.33</td><td>+20.54</td></tr><tr><td colspan="8">Prelude and coda around the core, the state decays and the input is injected before each pass, top-2 routing</td></tr><tr><td>Loop with two EMA memories</td><td>[17] 4×3</td><td></td><td>0.0</td><td>+0.4 0.0</td><td></td><td>+7.96 +17.47</td><td></td></tr><tr><td colspan="8">+21.68 Two exponential-moving-average (EMA) memories, written then read, per-visit routers, the embedding re-injected</td></tr><tr><td colspan="8"></td></tr><tr><td colspan="8">[50] 4×3 Loop with a learned exit gate -0.1 0.0 0.0 +33.75 +39.26</td></tr><tr><td colspan="8">Stage l, a shared exit gate trained with the expected per-token loss minus an entropy term, all visits executed, width halved to 640</td></tr></table>

Rows follow Fig. 5b, with retained mechanisms in gray. Layers are prefix + core × visits + suffix. Budgets are stored parameters, training FLOPs per token and KV cache relative to MoE-12, with expected FLOPs over depth for sampled depth. Reference test BPB is 0.9995 (MoE-12 with AdamW), 0.9744 (MoE-12 with Muon) and 0.9702 (LoopTitan-Base). The three-seed mean of LoopTitan-Base in Fig. 5b changes no verdict on the nine recipes.

28

<!-- page 29 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

four visits, plus another paper’s per-visit residual split [18]), and the other eight recipes have one each. These runs record the present state of our implementations, not the designs in their original settings.

**The looped MoE’s four configurations.** Under Muon, **LoopTitan-Base** matches the two-visit, three visit and residual-split configurations of the looped MoE at seed 42. The four-visit configuration is 2.5 mBPB above **LoopTitan-Base** (beyond noise). The per-visit residual-split variant matches the looped MoE under both optimizers (1.5 and 0.4 mBPB apart). The two-visit, three-visit and residual split configurations are also below MoE-12 under both optimizers, each beyond noise. With four visits, this holds under AdamW only, and under Muon the 1.73 mBPB gain is just within noise (two standard errors 1.74).

**Adaptation.** Each configuration keeps its source’s mechanism, adapting depth, width and layout to stay within 5% of MoE-12 on the three budgets. Where a source uses a dense or pretrained model, we apply its loop mechanism to an MoE trained from scratch. Beyond the summaries in Tab. B9, the repository lists every adaptation in full. We evaluate each configuration at its inference depth. This comparison tests whole recipes under one protocol and does not rank loop mechanisms.

**Learning rate.** We calibrate learning rates once per optimizer on MoE-12 and the looped MoE, and other configurations inherit them (Appendix B.2). The one exception is our adaptation of the sampled-depth design [16] under AdamW. At our protocol’s AdamW rate (1.2e−3), this adaptation does not train (435.6 mBPB above MoE-12). Checking four learning rates selects $3 e { - } 4 ,$ , 49.6 mBPB above MoE-12.

## C Proofs

We prove Proposition 1 for the two implemented update rules, with every condition the proof uses. We also prove Lemma C.5 on the size of one update under each optimizer (Section 4) and measure that size in training (Appendix C.5).

## C.1 Setting and update rules

**Model.** Let ℬ be the set of layers that carry the residual scale $a > 0$ . One visit of a layer $\ell \in \mathcal { B }$ maps the residual stream h to $h ^ { \prime \prime }$ by

$$
h ^ { \prime } = h + a   W _ { \mathrm { a t t } } ^ { \ell }   c _ { \ell } ( x ; \omega ) ,\tag{3}
$$

$$
h ^ { \prime \prime } = h ^ { \prime } + a \sum _ { j \in \mathcal { T } _ { \ell } ( y ; \omega ) } p _ { \ell , j } ( y ; \omega ) W _ { 2 , j } ^ { \ell } \left( \mathrm { S i L U } ( W _ { 1 , j } ^ { \ell } y ) \odot W _ { 3 , j } ^ { \ell } y \right) ,\tag{4}
$$

with the normalized inputs $x = \mathrm{Norm}(h)$ and $y = \mathrm{Norm}(h')$ . Here $c _ { \ell }$ is the concatenated output of the attention heads, $\mathcal { T } _ { \ell }$ is the set of experts that the router selects (those with the largest router probabilities), and $p _ { \ell , j }$ are these probabilities renormalized over $\mathcal { T } _ { \ell }$ . No bias and no normalization follows $W _ { \mathrm { a t t } } ^ { \ell }$ or $W _ { 2 , j } ^ { \ell }$ . A layer may be visited several times in one forward pass, as the revisited layers of a looped MoE are, and every visit uses the same a. Layers outside ℬ have the same form with $a = 1$

We split the parameters into $( W , \omega )$ . The tuple W collects the output projections of the layers in ℬ, that is, every $W _ { \mathrm { a t t } } ^ { \ell }$ and every $W _ { 2 , j } ^ { \ell }$ with $\ell \in \mathcal { B }$ . Everything else is ω, namely the embedding, the head, the routers, the normalization scales, the query, key and value projections, the expert matrices $W _ { 1 , j }$ and $W _ { 3 , j } ,$ , and all parameters of the layers outside ℬ. Let $L _ { t } ( a , W , \omega )$ be the training objective on the batch of update t (the cross-entropy plus the router balance term). In (3) and (4) the scale a and an

29

<!-- page 30 of 45 -->

30

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

output projection occur only as a product, and nothing else in the network depends on a. Hence, for every $a > 0$ ,

$$
L _ { t } ( a , W , \omega ) = L _ { t } ( 1 , a W , \omega ) ,\tag{5}
$$

and the same identity holds for the function that the network computes on any input.

**Update rules.** Both optimizers update a parameter Θ from its own gradients $G _ { 1 } , \ldots , G _ { t }$ and have the form

$$
\Theta _ { t } = ( 1 - \eta _ { t } \lambda )   \Theta _ { t - 1 } - \eta _ { t }   U _ { t } ,\tag{6}
$$

where $\eta _ { t }$ is the scheduled learning rate, λ the coefficient of the decoupled weight decay, and $U _ { t }$ a direction that depends on $G _ { 1 } , \ldots , G _ { t }$ only. Optimizer states start at zero. AdamW [34] has $m _ { 0 } = \nu _ { 0 } = 0$ and, with all operations elementwise,

$$
m _ { t } = \beta _ { 1 } m _ { t - 1 } + \left( 1 - \beta _ { 1 } \right) G _ { t } , \quad \nu _ { t } = \beta _ { 2 } \nu _ { t - 1 } + \left( 1 - \beta _ { 2 } \right) G _ { t } ^ { 2 } , \quad U _ { t } ^ { \mathrm { A } } ( \varepsilon ) = \frac { m _ { t } / ( 1 - \beta _ { 1 } ^ { t } ) } { \sqrt { \nu _ { t } / ( 1 - \beta _ { 2 } ^ { t } ) } + \varepsilon } .\tag{7}
$$

Our runs use $\beta _ { 1 } = 0 . 9 , \beta _ { 2 } = 0 . 9 5 , \varepsilon = 1 0 ^ { - 8 }$ and $\lambda = 0 . 1$

Muon [23], in the distributed implementation of TorchTitan [32], updates a matrix $\Theta \in \mathbb { R } ^ { p \times q }$ with $B _ { 0 } = 0$ by

$$
B _ { t } = \mu B _ { t - 1 } + \left( 1 - \mu \right) G _ { t } , \qquad N _ { t } = \left( 1 - \mu \right) G _ { t } + \mu B _ { t } ,\tag{8}
$$

$$
X _ { 0 } = \frac { N _ { t } } { \operatorname* { m a x } ( \| N _ { t } \| _ { \mathbb { F } } , \varepsilon _ { \mathbb { M } } ) } , \qquad X _ { j + 1 } = c _ { 1 } X _ { j } + \Big ( c _ { 2 }   X _ { j } X _ { j } ^ { \top } + c _ { 3 }   ( X _ { j } X _ { j } ^ { \top } ) ^ { 2 } \Big ) X _ { j } ,\tag{9}
$$

$$
U _ { t } ^ { \mathrm { M } } = \rho   X _ { J } , \qquad \rho = 0 . 2 \sqrt { \operatorname* { m a x } ( p , q ) } .\tag{10}
$$

$N _ { t }$ is the Nesterov momentum and $X _ { J }$ is the result of J Newton–Schulz iterations, which approximate the orthogonal polar factor of $N _ { t } .$ The normalization and the iteration run in 16-bit floating point, on the transpose when $p \geq q .$ Our runs use $\mu = 0 . 9 5 , J = 5 ,   ( c _ { 1 } , c _ { 2 } , c _ { 3 } ) = ( 3 . 4 4 4 5 , - 4 . 7 7 5 , 2 . 0 3 1 5 ) ,   \varepsilon _ { \mathrm { M } } = 1 0 ^ { - 7 }$ and $\lambda = 0 . 1$ . The factor $\rho$ depends on the shape of Θ only, and the decay in (6) uses $\eta _ { t }$ without it. A bank of experts is updated one expert matrix at a time, so each $W _ { 2 , j }$ has its own norm in (9) and its own iteration.

## C.2 The equivalence

The statements here hold in exact arithmetic (Appendix C.3 covers floating point).

**Lemma C.1** (Gradients). Let $V = a W$ . The gradients of the two sides of (5) satisfy

$$
\nabla _ { W } L _ { t } ( a , W , \omega ) = a   \nabla _ { V } L _ { t } ( 1 , V , \omega ) , \qquad \nabla _ { \omega } L _ { t } ( a , W , \omega ) = \nabla _ { \omega } L _ { t } ( 1 , V , \omega ) .
$$

Proof. Apply the chain rule to $W \mapsto L _ { t } ( 1 , a W , \omega )$ . Two details of the implementation do not affect the identity. First, an output projection that is used at several visits receives the sum of the gradients of its visits. This sum is the total derivative, to which the chain rule applies. Second, the selection $\mathcal { T } _ { \ell }$ is piecewise constant, and backpropagation treats it as a constant. The two forward passes have identical activations by (5), so they select the same experts, and the identity holds for the gradients that are actually computed. □

**Lemma C.2** (Rescaled gradients). Let $\gamma > 0$ . Write $U _ { t } [ G ]$ for the direction computed from the history $G = ( G _ { 1 } , \ldots , G _ { t } )$ with optimizer states that start at zero, and $\gamma G$ for the history $( \gamma G _ { 1 } , \dots , \gamma G _ { t } )$

(a) The AdamW direction of $\gamma G$ with 𝜀 is the direction of G with $\varepsilon / \gamma ,$ that is, $U _ { t } ^ { \mathrm { A } } ( \varepsilon ) [ \gamma G ] = U _ { t } ^ { \mathrm { A } } ( \varepsilon / \gamma ) [ G ]$

<!-- page 31 of 45 -->

31

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

(b) The Muon direction does not change, $U _ { t } ^ { \mathrm { M } } [ \gamma G ] = U _ { t } ^ { \mathrm { M } } [ G ]$ , if $N _ { t } = 0$ or if min $( 1 , \gamma )   \| N _ { t } \| _ { \mathrm { F } } \geq \varepsilon _ { \mathrm { M } }$ , where $N _ { t }$ <sup>is</sup> the momentum of the history G. The second condition says that neither $\| N _ { t } \| _ { \mathrm { F } }$ nor $\| \gamma N _ { t } \| _ { \mathrm { F } }$ is below $\varepsilon _ { \mathrm { M } }$

Proof. (a) The recursions in (7) are linear in G and in $G ^ { 2 }$ , so $m _ { t }$ becomes $\gamma m _ { t }$ and $\nu _ { t }$ becomes $\gamma ^ { 2 } \nu _ { t }$ With $\hat { m } _ { t } = m _ { t } / ( 1 - \beta _ { 1 } ^ { t } )$ and $\hat { \nu } _ { t } = \nu _ { t } / ( 1 - \beta _ { 2 } ^ { t } )$ 2 ),

$$
\frac { \gamma   \hat { m } _ { t } } { \gamma \sqrt { \hat { \nu } _ { t } } + \varepsilon } = \frac { \hat { m } _ { t } } { \sqrt { \hat { \nu } _ { t } } + \varepsilon / \gamma } .
$$

(b) The recursions in (8) are linear, so $N _ { t }$ becomes $\gamma N _ { t }$ . If $N _ { t } = 0$ , both directions are zero. Otherwise the condition says that the maximum in (9) is attained by the norm for $N _ { t }$ and for $\gamma N _ { t } ,$ , so $X _ { 0 } = N _ { t } / \| N _ { t } \| _ { \mathrm { F } }$ in both cases, and the iteration and (10) depend on $X _ { 0 }$ only. □

**Proposition C.3** (Full statement of Proposition 1). Let $a > 0$ . Consider two training runs on the same sequence of batches.

(R) Residual scaling, the tuple $( a ;   W _ { 0 } ,   \eta _ { t } ,   \lambda )$ . The layers in ℬ have residual scale a. The output projections start at $W _ { 0 }$ and follow (6) with learning rate $\eta _ { t }$ and weight-decay coefficient λ.

(P) The optimizer setting, the tuple $( 1 ;   a W _ { 0 } ,   a   \eta _ { t } ,   \lambda / a )$ . The layers in ℬ have residual scale 1. The output projections start at $V _ { 0 } = a W _ { 0 }$ and follow (6) with learning rate $a   \eta _ { t }$ and weight-decay coefficient $\lambda / a .$

The other parameters start at the same $\omega _ { 0 }$ and have the same optimizer and hyperparameters in both runs. Assume the following three conditions.

(A1) The gradients that reach the optimizers are the backpropagated gradients of $L _ { t } ,$ without gradientnorm clipping.

(A2) The output projections are updated either by Muon in both runs, with $N _ { t } = 0$ or min $( 1 , a )   \| N _ { t } \| _ { \mathrm { F } } \geq \varepsilon _ { \mathrm { M } }$ for every output projection of run (P) and every t, or by AdamW with 𝜀 in (R) and 𝜀/a in (P).

(A3) All optimizer states start at zero.

Then, in exact arithmetic, $V _ { t } = a   W _ { t }$ and $\omega _ { t } ^ { \mathrm { P } } = \omega _ { t } ^ { \mathrm { R } }$ for every $t \geq 0$ . Consequently the two runs compute the same function after every update, have the same training loss at every update, and have the same loss on any evaluation set.

Proof. Write $G _ { r } ^ { W }$ and $G _ { r } ^ { V }$ for the gradients of the output projections at update r in runs (R) and (P), and $\left[ G _ { r } ^ { \omega , \mathrm { R } } \right.$ and $\dot { G } _ { r } ^ { \omega , \mathrm { P } }$ for those of the other parameters. By induction on t we show the statement $H _ { t } ,$ namely that $V _ { t } = a W _ { t } ,$ that $\omega _ { t } ^ { \mathrm { P } } = \omega _ { t } ^ { \mathrm { R } }$ , and that $G _ { r } ^ { W } = a   G _ { r } ^ { V }$ and $G _ { r } ^ { \omega , \mathrm { R } } = G _ { r } ^ { \omega , \mathrm { P } }$ for every $r \leq t .   H _ { 0 }$ holds by the choice of the initial values, and there are no gradients yet.

Assume $H _ { t - 1 }$ . The gradients of update t are taken at $( W _ { t - 1 } , \omega _ { t - 1 } )$ in (R) and at $( V _ { t - 1 } , \omega _ { t - 1 } ) = ( a W _ { t - 1 } , \omega _ { t - 1 } )$ in (P). By Lemma C.1, $G _ { t } ^ { W }   =   a   \dot { G } _ { t } ^ { V }$ and $G _ { t } ^ { \omega , \mathrm { R } }   =   G _ { t } ^ { \omega , \mathrm { P } }$ , and by (A1) these are the gradients that the optimizers receive.

Other parameters. Each parameter in ω is updated by the same rule with the same hyperparameters, from the same value $\omega _ { t - 1 }$ , the same initial state by (A3) and the same gradient history in both runs. Hence $\omega _ { t } ^ { \mathrm { P } } = \omega _ { t } ^ { \mathrm { R } }$

Output projections. Let $U _ { t } ^ { \mathrm { R } }$ and $U _ { t } ^ { \mathrm { P } }$ be the directions of an output projection in the two runs. The gradient history of (R) is a times that of (P), and the states start at zero by (A3), as Lemma C.2 assumes. Under AdamW, Lemma C.2(a) with $\gamma = a$ gives $U _ { t } ^ { \mathbb { R } } = U _ { t } ^ { \mathbb { A } } ( \varepsilon ) [ a G ^ { V } ] = U _ { t } ^ { \mathbb { A } } ( \varepsilon / a ) [ G ^ { V } ] = U _ { t } ^ { \mathbb { P } }$ . Under Muon, Lemma C.2(b) with $\gamma = a$ and (A2) give $U _ { t } ^ { \mathrm { R } } = U _ { t } ^ { \mathrm { P } }$ . Multiplying the update (6) of run (R) by $a ,$

$$
a   W _ { t } = ( 1 - \eta _ { t } \lambda )   a W _ { t - 1 } - a   \eta _ { t }   U _ { t } ^ { \mathrm { R } } = \Bigl ( 1 - ( a   \eta _ { t } )   \frac { \lambda } { a } \Bigr ) V _ { t - 1 } - ( a   \eta _ { t } )   U _ { t } ^ { \mathrm { P } } = V _ { t } ,
$$

<!-- page 32 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

where the last equality is the update (6) of run (P). This proves $H _ { t }$ . The consequences follow from (5). □

Prior work equates a weight multiplier with rescaling that weight’s initial value and learning rate [5, 45]. Yang et al. [45] state this symmetry for Adam without 𝜀 or weight decay. Proposition C.3 extends it to AdamW with decoupled weight decay and to Muon, introducing $\lambda / a$ and condition (A2). Weight decay is decoupled, so it acts through the product $\eta _ { t } \lambda$ . Rescaling leaves this product unchanged, changing the weight-decay coefficient in (P) and not the decay per update. A residual scale is therefore not additional weight decay.

The learning-rate schedule, weight sharing across visits and the remaining architecture play no role. With a separate scale $a _ { \ell }$ per layer, the same proof gives equivalence layer by layer. Under (A1) to (A3), a looped MoE with k visits and residual scale $1 / k$ is thus equivalent to the same model without the scale, whose revisited output projections start at $W _ { 0 } / k$ and train with learning rate $\eta _ { t } / k$ and weight-decay coefficient kλ. Under Muon, (A2) constrains the momentum along the run, so it can be checked only during training (Appendix C.3).

**Corollary C.4** (One AdamW update with the same $\varepsilon )$ . In the setting of Proposition C.3 with (A1) and (A3), let both runs update the output projections by AdamW with the same $\varepsilon > 0$ . Let the two runs be equivalent before update t. That is, $V _ { t - 1 } = a   W _ { t - 1 }$ and $\omega _ { t - 1 } ^ { \mathrm { P } } = \omega _ { t - } ^ { \mathrm { R } }$ R−1, and at every earlier update the gradient of each output projection in run (R) was a times its gradient in run (P) and the gradients of the other parameters agreed. Then $\omega _ { t } ^ { \mathrm { P } } = \omega _ { t } ^ { \mathrm { R } }$ , and every coordinate i of every output projection satisfies

$$
\left| ( V _ { t } - a W _ { t } ) _ { i } \right| \leq \left| ( V _ { t } - ( 1 - \eta _ { t } \lambda ) V _ { t - 1 } ) _ { i } \right| \cdot \min \left( | 1 - a | , \left| \frac { 1 } { a } - 1 \right| \frac { \varepsilon } { \sqrt { \hat { \nu } _ { t , i } } } \right) ,
$$

where $\hat { \nu } _ { t }$ is the bias-corrected second moment of run (P). The relative difference of the two updates vanishes as $\varepsilon \to 0$ in every coordinate with $\hat { \nu } _ { t , i } > 0$ , and a coordinate with $\hat { v } _ { t , i } = 0$ is not moved by the direction in either run.

Proof. The hypothesis is the statement $H _ { t - 1 }$ of the proof of Proposition C.3. As there, the gradients of update t satisfy $G _ { t } ^ { W } = a   G _ { t } ^ { V }$ and agree for $\omega ,$ which gives $\omega _ { t } ^ { \mathrm { P } } = \omega _ { t } ^ { \hat { \mathrm { R } } }$ . Write m̂ and v̂ for the bias-corrected moments of one coordinate in run (P). By Lemma C.2(a) the update of that coordinate, in the variable V and without the decay, is $- a   \eta _ { t }   \hat { m } / ( \sqrt { \hat { \nu } } + \varepsilon / a )$ in run (R) and $- a   \eta _ { t }   \hat { m } / ( \sqrt { \hat { \nu } } + \varepsilon )$ in run (P). The decay factors agree. The difference of the two is the update of run (P) times 𝜀 $: ( 1 / a - 1 ) / ( \sqrt { \hat { \nu } } + \varepsilon / a )$ , whose absolute value is at most $| 1 - a |$ and at most $| 1 / a - 1 |   \varepsilon / \sqrt { \hat { \nu } } .$ If v̂ = 0 then m̂ = 0 and both updates are zero. □

For $a \; = \; { \frac { 1 } { 2 } }$ , the factor is min $\left( \frac { 1 } { 2 } ,   \varepsilon / \sqrt { \hat { \nu } _ { t , i } } \right)$ , so one update has a small relative difference in every coordinate with root-mean-square gradient large against 𝜀. The initial values satisfy the corollary’s hypothesis at the first update. Once the two runs differ, the hypothesis fails, so the corollary bounds one update from equivalent states, not the distance between two runs (Appendix C.3).

## C.3 What breaks exactness

The proof of Proposition C.3 uses each condition named here, and without it the two runs (R) and (P) can differ.

**Optimizer.** Under AdamW, residual scaling is exactly the optimizer setting with $\varepsilon / a .$ . With the same $\varepsilon > 0$ in both runs, $a \neq 1$ and $\eta _ { t } > 0 ,$ , one update from equivalent states already differs in every coordinate with nonzero first moment $\hat { m } _ { t , i }$ (proof of Corollary C.4). Under Muon with $a \neq 1$ , the two

32

<!-- page 33 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

runs start the Newton–Schulz iteration from different matrices if $0 < \min(1, a) \|N_t\|_{\mathrm{F}} < \varepsilon_{\mathrm{M}}$ for some output projection, with $N _ { t }$ the momentum in (P). With $\varepsilon _ { \mathrm { M } } = 1 0 ^ { - 7 }$ , this requires nonzero momentum with Frobenius norm below $\varepsilon_{\mathrm{M}} / \min(1, a)$ . An expert never selected has $N _ { t } = 0$ , which the proposition covers. An expert that stops being selected receives zero gradients, so its momentum $B _ { t }$ shrinks by the factor $\mu$ each update and can enter this range.

Lemma C.2 uses (A3), zero initial optimizer states. From nonzero states, such as a checkpoint of run (R) continued as run (P), its proof requires rescaling output-projection states like the gradients (m and B divided by $a ,$ v divided by $a ^ { 2 } )$ . The proof of the proposition also uses decoupled weight decay, which enters (6) only through the factor $1   -   \eta _ { t } \lambda$ common to both runs.

**Gradient clipping.** Our runs clip the global gradient norm $g _ { t }$ at $\tau = 1 . 0 ,$ multiplying all gradients by min $( 1 , \tau / g _ { t } )$ . At equivalent states, Lemma C.1 gives

$$
\left( g _ { t } ^ { \mathbb { R } } \right) ^ { 2 } = \| G _ { t } ^ { \omega } \| ^ { 2 } + a ^ { 2 }   \| G _ { t } ^ { V } \| ^ { 2 } , \qquad \left( g _ { t } ^ { \mathbb { P } } \right) ^ { 2 } = \| G _ { t } ^ { \omega } \| ^ { 2 } + \| G _ { t } ^ { V } \| ^ { 2 } ,
$$

where $G _ { t } ^ { \omega }$ is the common gradient of ω. For a $\neq 1$ and $G _ { t } ^ { V } \neq 0 ,$ , the two runs therefore clip by different factors whenever either clips, whether run (P) uses 𝜀 or $\varepsilon / a$ . Neither optimizer is invariant to a factor that varies across updates. The proposition holds for runs where clipping never activates. In our runs, clipping activates in a small share of updates with or without residual scaling (Tab. C1).

Table C1 With residual scaling (upper rows), clipping activates in 0.75 to 0.86% of updates under AdamW and 1.87 to 2.16% under Muon. Without it (lower rows), the share is also small. Gradient-norm clipping counts and shares of the 4,769 updates in seed-42 main-setting runs (5B tokens).

<table><tbody><tr><td colspan="3">AdamW</td><td colspan="2">Muon</td></tr><tr><td>Run</td><td>Updates</td><td>Share (%)</td><td>Updates</td><td>Share (%)</td></tr><tr><td>MoE-12 with residual scaling</td><td>41</td><td>0.86</td><td>103</td><td>2.16</td></tr><tr><td>Non-revisit control</td><td>36</td><td>0.75</td><td>89</td><td>1.87</td></tr><tr><td>Looped MoE</td><td>39</td><td>0.82</td><td>91</td><td>1.91</td></tr><tr><td>MoE-12, learning-rate part</td><td>44</td><td>0.92</td><td>110</td><td>2.31</td></tr><tr><td>MoE-12, initialization part</td><td>46</td><td>0.96</td><td>108</td><td>2.26</td></tr><tr><td>MoE-18 with the recipe's expert layout</td><td>39</td><td>0.82</td><td>93</td><td>1.95</td></tr></tbody></table>

**Model and arithmetic.** Branch linearity fails if normalization sits between the output projection and the residual stream, or if a low-rank adapter is added to the projection without being rescaled. For the proof to apply, any bias after the output projection must enter W with the same rescaling of initial value, learning rate and weight-decay coefficient (and $\varepsilon / a$ in (P) where AdamW updates it). Linearity also fails if a shared projection uses different scales across visits, because no single V then represents it. None of these occurs in the models of Sections 3 to 5 with residual scaling. The per-visit residual split in Tab. B9 scales its two visits differently, and the proposition therefore does not apply to it.

When a is a power of two, multiplying by a is exact in binary floating point unless it overflows or underflows. Under (A1) to (A3) with computed norms in (A2), $V _ { t } = a W _ { t }$ then holds bit for bit when both runs otherwise perform identical operations in the same order, including in the reduced-precision Newton–Schulz iteration. For other $a ,$ the two runs round differently. One update from equivalent states then agrees up to rounding while both select the same experts, and nothing here bounds the difference over a run.

**Numerical check.** Two checks on small models train (R) and (P) with $a = { \frac { 1 } { 2 } }$ for 30 updates (Tab. C2). The first compares logits and tests the AdamW case of Proposition C.3 and the same-𝜀 setting of

33

<!-- page 34 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Table C2 Runs (R) and (P) agree bit for bit under the conditions of Proposition C.3, and dropping a condition ends the agreement. Both checks train (R) and (P) with $a = { \frac { 1 } { 2 } }$ for 30 updates. The second runs without clipping except in its last two rows.

<table><tr><td>Runs compared</td><td>Optimizer Difference</td><td></td></tr><tr><td colspan="3">First check, maximum logit difference after 30 updates (four layers, middle two scaled, width 32, 8 experts, top-2 routing)</td></tr><tr><td>ε in (R), ε/a in (P), no clipping</td><td>AdamW</td><td>none, bit for bit at all 30 updates</td></tr><tr><td> $\varepsilon = { 1 0 } ^ { - 8 }$  in (R) and (P) The same</td><td>AdamW</td><td> $7 . 6 \times { { 1 0 } ^ { - 7 } }$ </td></tr><tr><td>Weight-decay coefficient left unscaled</td><td>AdamW</td><td> $7 . 4 \times { { 1 0 } ^ { - 4 } }$ </td></tr><tr><td>Initial values left unscaled</td><td>AdamW</td><td>0.28</td></tr><tr><td>ε/a in (P), clipping at norm 1.0</td><td>AdamW</td><td>none until the first update where only (P) clips</td></tr><tr><td colspan="3">Second check, training-loss difference over 30 updates (three layers, middle one scaled, width 64, 4 experts, top-2 routing)</td></tr><tr><td>(R) against (P)</td><td>Muon</td><td>none, bit for bit</td></tr><tr><td> $\varepsilon = { 1 0 } ^ { - 8 }$  The same in (R) and (P)</td><td>AdamW</td><td> $\mathsf { l a r g e s t }   3 . 5 \times 1 0 ^ { ^ { - 4 } }$  nats</td></tr><tr><td>Learning-rate part (with λ/a) or initialization part alone, against (R)</td><td>both</td><td> $0 . 1 0 3   \mathrm { t o }   0 . 1 9 4$  nats</td></tr><tr><td>(R) against (P), clipping at norm 1.0 active at every update</td><td>AdamW</td><td> $\mathsf { a b o u t }   8 \times 1 0 ^ { - 3 }$  nats</td></tr><tr><td></td><td>Muon</td><td> $\mathsf { a b o u t 2 } \times 1 0 ^ { - 2 }$  nats</td></tr></table>

Corollary C.4, on CPU with our training code’s model class, objective and optimizer. The second compares training loss and tests Muon and the two parts of residual scaling, with optimizers and model built by our training code and 64-bit floating-point parameters. Under the proposition’s conditions, the runs of the first check agree bit for bit in 32-bit and 64-bit floating point across three AdamW implementations (the power-of-two case above). With the same 𝜀 in both runs, they differ from the first update, and after 30 updates the relative difference on the scaled output projections is $2 . 3 \times 1 0 ^ { - 4 }$ . The corollary does not bound these measured distances. Leaving the weight-decay coefficient or the initial values unscaled changes the logits, so the check can fail. In the second check, Muon’s bound was not reached. We did not run the first check on GPU, in our runs’ 16-bit mixed precision, or for a not a power of two.

## C.4 The step size of one matrix under the two optimizers

We measure one update of a matrix $\Theta \in \mathbb { R } ^ { p \times q }$ by the spectral norm $\| U _ { t } \| _ { 2 }$ of its direction in (6), that is, by the size of the update per unit learning rate. Let $f ( x ) = c _ { 1 } x + c _ { 2 } x ^ { 3 } + c _ { 3 } x ^ { 5 }$ be the Newton–Schulz polynomial of (9) with the coefficients of our runs. On (0, ∞) its derivative vanishes at $x _ { a } \approx 0 . 5 5 4 5$ and $x _ { b } \approx 1 . 0 5 0 1$ , and we write

$$
M _ { * } = f ( x _ { a } ) \approx 1 . 2 0 2 4 , \qquad m _ { * } = f ( x _ { b } ) \approx 0 . 6 8 1 8 , \qquad C = \frac { 1 - \beta _ { 1 } } { \sqrt { ( 1 - \beta _ { 2 } ) \left( 1 - \beta _ { 1 } ^ { 2 } / \beta _ { 2 } \right) } } \approx 1 . 1 6 5 ,
$$

where the value of C is for our $\beta _ { 1 } = 0 . 9$ and $\beta _ { 2 } = 0 . 9 5$

**Lemma C.5** (Size of one update). Let $\Theta \in \mathbb { R } ^ { p \times q }$ and let $U _ { t }$ be its direction at update t.

(a) Muon. Let $\| N _ { t } \| _ { \mathrm { F } } \geq \varepsilon _ { \mathrm { M } } , J = 5$ and min $( p , q ) \leq 2 . 7 \times 1 0 ^ { 5 }$ . Then, in exact arithmetic,

$$
m _ { * }   \rho \; \leq \; \| U _ { t } ^ { \mathrm { M } } \| _ { 2 } \; \leq \; M _ { * }   \rho , \qquad \rho = 0 . 2 \sqrt { \operatorname* { m a x } ( p , q ) } ,
$$

whatever the gradients $G _ { 1 } , \ldots , G _ { t } .$

(b) AdamW, any gradient. Let $\beta _ { 1 } ^ { 2 } < \beta _ { 2 }$ , as in our settings. Every entry satisfies $| ( U _ { t } ^ { \mathrm { A } } ) _ { i j } | \leq C ,$ so $\| U _ { t } ^ { \mathrm { A } } \| _ { 2 } \leq$ $C { \sqrt { p q } } . \operatorname { I f } G _ { r } = \xi _ { r }   u \nu ^ { \top }$ for $r \leq t ,$ with $\xi _ { r } > 0$ and no zero entry in u or v, then $\| U _ { t } ^ { \mathrm { A } } \| _ { 2 } \xrightarrow { \cdot } \kappa _ { t } \sqrt { p q } \; \mathrm { a s } \; \varepsilon \rightarrow 0$ for some $\kappa _ { t } \in ( 0 , C ]$ , and $\kappa _ { t } = 1$ when $\xi _ { r }$ is constant.

34

<!-- page 35 of 45 -->

35

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

(c) AdamW, incoherent gradient. Let the histories $( G _ { 1 , i j } , \dots , G _ { t , i j } )$ of the entries be independent and identically distributed across $( i , j )$ , and let each have the same law as its negative. Let $\tilde { \varsigma ^ { 2 } } = \mathbb { E }   ( U _ { t } ^ { \mathrm { A } } ) _ { i j } ^ { 2 } >$ 0 and $n = \max(p, q)$ . Then, with a universal constant $K _ { 1 }$

$$
\frac { \varsigma \sqrt { n } } { \sqrt { 1 + C ^ { 2 } / ( \varsigma ^ { 2 } n ) } } \; \leq \; \mathbb { E }   \| U _ { t } ^ { \mathrm { A } } \| _ { 2 } \; \leq \; K \sqrt { C \varsigma }   \Big ( \sqrt { p } + \sqrt { q } \Big ) .
$$

If the law of a history does not change with p and $q ,$ then $| | U _ { t } ^ { \mathrm { A } } | | _ { 2 } / \big ( \varsigma ( \sqrt { p } + \sqrt { q } ) \big ) \rightarrow 1$ almost surely as $p , q \to \infty$ with p/q fixed.

Proof. (a) By (9) and $\| N _ { t } \| _ { \mathrm { F } } \geq \varepsilon _ { \mathrm { M } } ,   X _ { 0 } = N _ { t } / \| N _ { t } \| _ { \mathrm { F } } .$ . Its nonzero singular values $\sigma _ { 1 } \geq \sigma _ { 2 } \geq . . .$ lie in $( 0 , 1 ]$ and their squares sum to 1, so $\sigma_{1} \geq 1 / \sqrt{\min(p, q)} . \mathrm{If} X = Q_{1} \Sigma Q_{2}^{\top}$ is a singular value decomposition, then $( X X ^ { \top } ) X = \bar { Q _ { 1 } } \Sigma ^ { 3 } Q _ { 2 } ^ { \top }$ , so one iteration maps $X$ to $Q _ { 1 } f ( \Sigma ) Q _ { 2 } ^ { \top }$ ⊤, an d $X _ { J } = Q _ { 1 } f ^ { J } ( \Sigma ) Q _ { 2 } ^ { \top }$ . Running the iteration on the transpose changes nothing. The quadratic $c _ { 1 } + c _ { 2 } y + c _ { 3 } y ^ { 2 }$ in $y = x ^ { 2 }$ has no real root, because $c_{2}^{2} < 4c_{1}c_{3}, \mathrm{so} f(x) = x(c_{1} + c_{2}x^{2} + c_{3}x^{4}) > 0$ on $( 0 , \infty )$ and $\| X _ { J } \| _ { 2 } = \operatorname* { m a x } _ { i } f ^ { J } ( \sigma _ { i } )$

The function f increases on $[ 0 , x _ { a } ]$ , decreases on $[ x _ { a } , x _ { b } ]$ and increases after $x _ { b }$ . Two intervals are invariant. On $[ 0 , M _ { * } ]$ , this monotonicity gives $f \leq$ max $i ( f ( x _ { a } ) , f ( M _ { * } ) ) = M _ { * } .$ , because $f ( x _ { a } ) = M _ { * }$ and $f ( M _ { * } ) \approx 0 . 9 4 6 5 .$ On $[ m _ { * } , M _ { * } ] , f \geq m _ { * }$ , because $m _ { * } > x _ { a }$ and f attains its minimum over $[ x _ { a } , \infty )$ at $x _ { b }$ Every $\sigma _ { i } \leq 1 < M _ { * } ,$ , so $\| X _ { J } \| _ { 2 } \leq M _ { * }$ .

For the lower bound, let $x _ { * }   \approx   0 . 2 1 0 7$ be the point of $[ 0 , x _ { a } ]$ with $f ( x _ { * } )   =   m _ { * }$ . On $[ 0 , x _ { * } ]$ the ratio $f ( x ) / x = c _ { 1 } + c _ { 2 } x ^ { 2 } + c _ { 3 } x ^ { 4 }$ decreases, because $x ^ { 2 } < - c _ { 2 } / ( 2 c _ { 3 } ) ,   \mathrm { s o }   f ( x ) \geq$ αx with $\alpha = m _ { * } / x _ { * } \approx 3 . 2 3 7$ . On $[ x _ { * } , M _ { * } ] , f \geq m _ { * }$ . Hence the iterates $x _ { j } = f ^ { j } ( \sigma _ { 1 } )$ grow at least by the factor α while they are below $x _ { * } ,$ and from the first iterate at or above $x _ { * }$ on, every later iterate lies in $[ m _ { * } , M _ { * } ]$ . Therefore $x _ { J } \geq m _ { * }$ whenever $\alpha ^ { J - 1 } \sigma _ { 1 } \geq x _ { * }$ . For $J = 5$ this holds if $\sigma _ { \mathrm { 1 } } \geq 0 . 0 0 1 9 2$ , which $\sigma _ { 1 } \geq 1 / \sqrt { \operatorname* { m i n } ( p , q ) }$ guarantees for min $. ( p , q ) \leq 2 . 7 \times 1 0 ^ { 5 }$ . Thus $\| X _ { J } \| _ { 2 } \geq f ^ { J } ( \sigma _ { 1 } ) \geq m _ { * } ,$ and (10) multiplies both bounds by $\rho ,$

(b) Fix an entry with gradients $g _ { 1 } , \ldots , g _ { t }$ . By $\begin{array} { r } { ( 7 ) ,   m _ { t } = ( 1 - \beta _ { 1 } ) \sum _ { r \leq t } \beta _ { 1 } ^ { t - r } g _ { r } } \end{array}$ and $\begin{array} { r } { \nu _ { t } = ( 1 - \beta _ { 2 } ) \sum _ { r \leq t } \beta _ { 2 } ^ { t - r } g _ { r } ^ { 2 } } \end{array}$ . If $\nu _ { t } = 0$ , every $g _ { r }$ is zero and so is the entry of $U _ { t }$ . Otherwise, write $\beta _ { 1 } ^ { t - r } = b ^ { ( t - r ) / 2 }   \beta _ { 2 } ^ { ( t - r ) / 2 }$ with $b = \beta _ { 1 } ^ { 2 } / \beta _ { 2 } < 1$ The Cauchy–Schwarz inequality gives

$$
| m _ { t } | \leq ( 1 - \beta _ { 1 } ) \sqrt { \frac { 1 - b ^ { t } } { 1 - b } }   \sqrt { \frac { \nu _ { t } } { 1 - \beta _ { 2 } } } , \qquad \mathrm { s o } \qquad | ( U _ { t } ^ { \mathrm { A } } ) _ { i j } | \leq \frac { | m _ { t } |   \sqrt { 1 - \beta _ { 2 } ^ { t } } } { ( 1 - \beta _ { 1 } ^ { t } ) \sqrt { \nu _ { t } } } \leq C \frac { \sqrt { ( 1 - \beta _ { 2 } ^ { t } ) ( 1 - b ^ { t } ) } } { 1 - \beta _ { 1 } ^ { t } } .
$$

The product of $\beta _ { 2 } ^ { t }$ and $b ^ { t }$ is $\beta _ { 1 } ^ { 2 t }$ , so their sum is at least $2 \beta _ { 1 } ^ { t }$ , and $( 1 - \beta _ { 2 } ^ { t } ) ( 1 - b ^ { t } ) \leq ( 1 - \beta _ { 1 } ^ { t } ) ^ { 2 }$ . Hence every entry is at most C in absolute value, and $\| U \| _ { 2 } \leq \| U \| _ { \mathrm { F } } \leq C { \sqrt { p q } }$ . For $G _ { r } = \xi _ { r }   u \nu ^ { \top }$ the entry $( i , j )$ has gradients $u _ { i } \nu _ { j } \xi _ { r }$ . Its first moment is $u _ { i } \nu _ { j }$ times that of $( \xi _ { r } )$ , and its second moment is $u _ { i } ^ { 2 } \nu _ { j } ^ { 2 }$ times that of $\left( \xi _ { r } \right)$ . As $\varepsilon \to 0$ , the entry therefore tends to sign $( u _ { i } \nu _ { j } )   \kappa _ { t } ,$ , where $\kappa _ { t }$ is the ratio for the scalar history $( \xi _ { r } )$ , which is positive and at most $C .$ The limit is $\kappa _ { t }   \mathrm { s i g n } ( u )$ sign $( \nu ) ^ { \top }$ , with spectral norm $\kappa _ { t } \sqrt { p q } . \mathrm { ~ A ~ }$ constant $\xi _ { r } = \xi$ has bias-corrected moments $\xi$ and $\xi ^ { 2 } ,$ , so $\kappa _ { t } = 1$

(c) Each entry of $U _ { t } ^ { \mathrm { A } }$ is the same function of its own history. The function is odd, because $m _ { t }$ is odd and $\nu _ { t }$ is even in the history. The entries are therefore independent, identically distributed, centered and bounded by $C ,$ with variance $\varsigma ^ { 2 } .$ , and $\mathbb { E } ( U _ { t } ^ { \mathrm { A } } ) _ { i j } ^ { 4 } \leq C ^ { 2 } \varsigma ^ { 2 }$ . By the theorem of Latała [29], $\mathbb { E } \| U \| _ { 2 }$ <sup>is</sup> at most a universal constant times $\varsigma \sqrt { q } + \varsigma \sqrt { p } + ( p q   C ^ { 2 } \varsigma ^ { 2 } ) ^ { 1 / 4 }$ . Since $( p q ) ^ { 1 / 4 } \leq ( \sqrt { p } + \sqrt { q } ) / 2$ and $\varsigma \leq \sqrt { C \varsigma } ,$ , this gives the upper bound. For the lower bound, $\| U \| _ { 2 }$ <sup>is</sup> at least the norm of one column or one row. Let Y be the squared norm of a column or row of length n. Then $\mathbb { E } Y = n \varsigma ^ { 2 }$ and $\mathbb { E } Y ^ { 2 } \leq n ^ { 2 } \varsigma ^ { 4 } + n C ^ { 2 } \varsigma ^ { 2 }$ Hölder’s inequality gives $\mathbb { E } Y \leq ( \mathbb { E } \sqrt { Y } ) ^ { 2 / 3 } ( \mathbb { E } Y ^ { 2 } ) ^ { 1 / 3 } ,   \mathrm { s o }   \mathbb { E } \sqrt { Y } \geq ( \mathbb { E } Y ) ^ { 3 / 2 } / ( \mathbb { E } Y ^ { 2 } ) ^ { 1 / 2 }$ , which is the lower bound. The limit is the theorem of Yin et al. [48] on the largest singular value of a matrix with independent, identically distributed, centered entries of finite fourth moment. □

<!-- page 36 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

![Chart block](doc:b9f1bf2/tier:basic/page:36/block:2)

Spectral norm of one update per unit learning rate (log scale)

Figure C1 Under Muon, the size of one update stays in a narrow interval fixed by matrix shape. Under AdamW, it spans a factor of 58 to 79 across gradients. Spectral norm of update direction $U _ { t }$ after 300 updates for both output-projection shapes in MoE-12. The band shows the interval of Lemma $C.5(a)$ . Rows are ordered by stable rank of Nesterov momentum $N _ { t }$ (for $1 2 8 0 \times 4 3 2 )$

Under the conditions of (a), in particular $\| N _ { t } \| _ { \mathrm { F } } \geq \varepsilon _ { \mathrm { M } } ,$ , Muon therefore gives every matrix of one shape and learning rate a step whose spectral norm lies within the factor $M _ { * } / m _ { * } \approx 1 . 7 6$ , whatever its gradients. Under AdamW, (b) gives the upper bound $C \sqrt { p q }$ for any gradient. No lower bound growing with shape holds for all gradients, because gradients nonzero in only one fixed entry give $\| U _ { t } ^ { \mathrm { A } } \| _ { 2 } \leq C .$ A constant rank-one gradient without zero entries gives $\sqrt { p q }$ as $\varepsilon \rightarrow 0 ,$ , and incoherent gradients in (c) give $\varsigma ( \sqrt { p } + \sqrt { q } )$ in the large-matrix limit. At fixed $\varsigma ,$ their ratio grows like min $( { \sqrt { p } } , { \sqrt { q } } )$ . For Gaussian gradients independent across entries and updates, $\varsigma \approx 0 . 2 2 6$ numerically at large $t ,$ so the incoherent limit is about $0 . 2 3 ( \sqrt { p } + \sqrt { q } )$ . The lemma concerns step size alone, not which size is best (Section 4 addresses this by experiment). It also does not say which matrices of our models receive coherent gradients (Appendix C.5 measures the step in training).

**Numerical check.** Output projections in MoE-12 have two shapes, expert $W _ { 2 , j }$ (1280×432) and attention $W _ { \mathrm { a t t } } \left( 1 2 8 0 \times 1 2 8 0 \right)$ , both with $\rho \approx 7 . 1 5 5$ . We computed $\| U _ { t } \| _ { 2 }$ <sup>for</sup> both shapes after 300 updates under our optimizer settings across six gradient types (Fig. C1). These include independent Gaussian noise and linear-layer gradients (mean of $\delta z ^ { \top }$ over 64 tokens with Gaussian z and $\delta ,$ isotropic or with covariance eigenvalues inversely proportional to index). The remaining cases add a weak or strong fixed rank-one matrix to the anisotropic gradient, or use that rank-one matrix alone. Under Muon, five types give 8.14 to 8.61 and the constant rank-one gradient gives $f ^ { 5 } ( 1 )   \rho \approx 4 . 9 8$ . All lie in $[ m _ { * } \rho , M _ { * } \rho ] = [ 4 . 8 8 , 8 . 6 0 ]$ , except that the 16-bit rounding of the iteration, which the check imitates, puts six of the twelve values up to about 0.1% above the upper end. Under AdamW, values span a factor of 58 for $W _ { 2 , j }$ and 79 for $W _ { \mathrm { a t t } } ,$ , staying below $C { \sqrt { p q } }$ from (b) (866 and 1491). Independent noise gives $0 . 2 2 6 ( \sqrt { p } + \sqrt { \overline { { q } } } )$ and constant rank-one gradients give $\sqrt { p q }$ , matching the lemma.

## C.5 The step size measured in training

We measure $\| U _ { t } \| _ { 2 }$ of Appendix C.4 on the output projections of MoE-12 during training (Tab. C3). From the saved state of a seed-42 run after 477, 954, 1,908 and $^ { 3 , 3 3 9 }$ of its $4 { , } 7 6 9$ updates, we replay the optimizer step on eight consecutive training batches, remove the weight-decay term and divide by the learning rate. A replayed Muon update equals the training update up to 16-bit nondeterminism.

Under Muon, the median step is 8.61 for attention and 8.14 to 8.56 for expert output projections, and the 90th percentile is at most 1.06 times the 10th. The largest value over all matrices that Muon

36

<!-- page 37 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Table C3 Under Muon, every output projection takes nearly the same step per unit learning rate. Under AdamW, the step varies across matrices and between the two types. Spectral norm ‖U<sub>t</sub>‖2 of one training update per unit learning rate in MoE-12 (seed 42), mean over eight batches. Median and P90/P10 (90th over 10th percentile) are over the matrices of a type. Middle is the median over the middle six layers divided by the median over all layers.

<table><tr><td rowspan="2">After update</td><td colspan="3">AdamW</td><td colspan="3">Muon</td></tr><tr><td>Median</td><td>P90/P10</td><td>Middle</td><td>Median</td><td>P90/P10</td><td>Middle</td></tr><tr><td colspan="7">Attention output projections (12 matrices, 1280 × 1280)</td></tr><tr><td>477</td><td>95.0</td><td>1.56</td><td>1.01</td><td>8.61</td><td>1.00</td><td>1.00</td></tr><tr><td>954</td><td>54.7</td><td>1.20</td><td>0.99</td><td>8.61</td><td>1.00</td><td>1.00</td></tr><tr><td>1,908</td><td>56.7</td><td>1.26</td><td>1.02</td><td>8.61</td><td>1.00</td><td>1.00</td></tr><tr><td>3,339</td><td>56.4</td><td>1.25</td><td>0.94</td><td>8.61</td><td>1.00</td><td>1.00</td></tr><tr><td colspan="7">Expert output projections (768 matrices, 1280 × 432)</td></tr><tr><td>477</td><td>35.9</td><td>2.03</td><td>0.94</td><td>8.56</td><td>1.06</td><td>0.97</td></tr><tr><td>954</td><td>31.6</td><td>1.64</td><td>0.96</td><td>8.14</td><td>1.06</td><td>1.00</td></tr><tr><td>1,908</td><td>30.0</td><td>1.65</td><td>0.96</td><td>8.14</td><td>1.06</td><td>1.00</td></tr><tr><td>3,339</td><td>29.1</td><td>1.69</td><td>0.95</td><td>8.14</td><td>1.05</td><td>1.00</td></tr></table>

updates is 8.63, against the upper end 8.60 of Lemma C.5(a) in exact arithmetic. Under AdamW, the median step is 54.7 to 95.0 for attention and 29.1 to 35.9 for expert output projections, and the 90th percentile is 1.20 to 2.03 times the 10th. The step of the middle six layers is 0.94 to 1.02 times the median over all layers under AdamW and 0.97 to 1.00 under Muon, so these layers are not singled out. With residual scaling on the middle six layers under AdamW, the median step of their expert output projections stays within 5% of the step without it at all four checkpoints (33.9 against 33.8 after update 477, 28.0 against 27.8 after update 3,339). This agrees with Lemma C.2(a), by which rescaling the gradients leaves AdamW’s direction unchanged up to 𝜀.

## D Further observations

Unless stated, models store 1.3B parameters and train on 5B tokens with seed 42 at calibrated learning rates. Differences are in test mBPB. A one-seed difference is within noise below two standard errors, which are 3.7 mBPB under AdamW and 1.7 under Muon (Section 2.4).

## D.1 Revisit taken apart

The revisit step shares experts, router and attention with norms between the two visits. At 5B tokens, its three parts nearly cancel. Two models between the non-revisit control and the looped MoE add sharing step by step. With experts revisited, visits keep separate attention, routers and norms. With experts and router revisited, visits keep only separate attention and norms. Both compute the same 18 layers at matched budgets (Tab. A1).

**At 5B tokens.** Under AdamW, revisiting the experts alone costs 3.55 mBPB, adding router revisit gains 3.87, and adding attention and norm revisit costs 0.21 (Tab. D1). Against the threshold of 3.71, the router part is beyond noise and the other two are within noise. Under Muon, each part is within noise, led by the router part (1.69 against the threshold of 1.74). Under each optimizer, they sum to the seed-42 revisit step (three seeds in Tab. 1). The model with experts and router revisited matches the non-revisit control under both optimizers. Under Muon, this model has 0.67 mBPB lower loss than MoE-18 (**LoopTitan-Base**), also within noise.

**During training.** Runs of 0.625B, 1.25B and 2.5B tokens branch from the 5B runs’ constant phase and decay the learning rate to zero over their last 20% (Fig. D1). At 0.625B tokens, the looped MoE’s

37

<!-- page 38 of 45 -->

within noise

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Table D1 At 5B tokens, the three parts of revisit nearly cancel under both optimizers. Later minus earlier model in test mBPB (negative is a gain), seed 42. Raw values are in Tab. B5.

| Step | AdamW | Muon |
| --- | --- | --- |
| Revisit the experts (non-revisit control to experts revisited) | +3.55 | +0.15 |
| Revisit the router (to experts and router revisited) | -3.87 | -1.69 |
| Revisit attention and norms (to the looped MoE) | +0.21 | +1.18 |
| Sum (looped MoE - non-revisit control) | -0.10 | -0.37 |
| Experts and routerrevisited, against two models |  |  |
| Minus the non-revisit control | -0.32 | -1.55 |
| Minus MoE-18 (LoopTitan-Base under Muon) | -2.29 | -0.67 |

## a AdamW

![Chart block](doc:b9f1bf2/tier:basic/page:38/block:6)

b Muon

![Chart block](doc:b9f1bf2/tier:basic/page:38/block:8)

Figure D1 At 0.625B tokens, revisit costs 7.5 mBPB under AdamW and 2.0 under Muon. From 1.25B on, it is at most 0.7 from zero. Thin lines show the three parts and the thick line their sum (looped MoE minus non-revisit control), in test mBPB with seed 42 (log token axis). Filled dots of the sum are beyond noise and hollow dots within noise (two standard errors of a one-seed difference, 3.7 mBPB under AdamW and 1.7 under Muon, Appendix B.1). Three-seed 5B sums are in Tab. 1.

loss exceeds the non-revisit control’s by 7.5 mBPB under AdamW and 2.0 under Muon (against the threshold of 1.7), both beyond noise. From 1.25B tokens on, the sum is at most 0.7 mBPB from zero under both optimizers. Under AdamW, the router part is +4.5 mBPB at 0.625B tokens against −3.87 at 5B, and the expert part −0.5 against +3.55. Under Muon, no part exceeds 1.69 mBPB at any length. At 0.625B tokens under Muon, the looped MoE’s loss exceeds MoE-12’s by 5.7 mBPB, with 3.7 from the four steps to the non-revisit control and 2.0 from revisit.

## D.2 The second visit at inference

The trained looped MoE uses its second visit. A fixed-visit model is best at its trained count.

**Visit readouts.** We freeze the trained looped MoE and the models with experts revisited and with experts and router revisited (Appendix D.1), and compare test-split readouts (Fig. D2). Reading out after the first visit (straight to the last three layers and output head) costs the looped MoE 98.2 mBPB under AdamW and 120.9 under Muon. It costs the other two models, whose visits keep separate attention, 188.0 to 274.3 mBPB. Therefore, the second visit carries a large part of the computation, and more when attention is not revisited. Mixing the states after the first three layers and each visit (three scalar weights fitted on validation sequences) puts weight 0.89 to 0.91 on the final state. This mixture is 0.35 to 0.71 mBPB worse than a comparison readout that uses the final state alone and is fitted the same way. The 20% of tokens that gain most hold 64 to 95% of the second visit’s gain. The second visit’s residual update has 1.76 to 2.61 times the norm of the first’s.

38

<!-- page 39 of 45 -->

LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

## a Two other readouts

![Chart block](doc:b9f1bf2/tier:basic/page:39/block:3)

b Where the second visit gains

Figure D2 Reading out after the first visit costs 98.2 to 274.3 mBPB, and mixing visits does not beat the final state. a Test mBPB above the final-visit readout (log axis) for a mixture of all visits and for the first visit alone, by model and optimizer. The mixture is compared with a fitted readout of the final state alone. b Share of the second visit’s gain in the top 20% of tokens, against an even spread (dashed).

![Chart block](doc:b9f1bf2/tier:basic/page:39/block:6)

Figure D3 Fixed-visit models are best at their trained visit count and degrade on both sides. Validation mBPB at each inference visit count minus loss at the trained count (ring), on a square-root axis. All models train with Muon. Gray lines show our adaptations (Appendix B.10) of two designs, a loop with a learned exit gate [50] and sampled depth from a random start [16]. The second is referenced to four visits.

**Other visit counts.** Trained with three visits at matched budgets and the same 18 computed layers, the looped MoE matches its two-visit form (+2.2 mBPB under AdamW, +0.2 under Muon). With four trained visits, loss rises by 1.9 mBPB under AdamW (within noise) and 2.0 under Muon (beyond noise, Tab. B9). At inference, we run five Muon-trained models at 1, 2, 3, 4, 6 and 8 visits and report loss on the full validation split (Fig. D3). Every fixed-visit model is best at its trained count and degrades on both sides. The two-visit looped MoE is 121.2 mBPB worse at one visit and 21.4 worse at three. Our adaptation of sampled depth from a random start [16] instead trains with a sampled visit count. From three visits on, it stays within 3.1 mBPB of its four-visit loss, but its best loss exceeds the two-visit looped MoE’s by 13.1 mBPB. In these runs, adjustable inference depth is not a by-product of revisit.

39

<!-- page 40 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

![Chart block](doc:b9f1bf2/tier:basic/page:40/block:2)

Figure D4 Curvature rises under AdamW and stays in one range under Muon, in looped and standard models alike. Top Hessian eigenvalue of training loss (20 power iterations on 64 validation sequences of 4096 tokens). Each band spans five models (MoE-12, the non-revisit control, experts revisited, experts and router revisited and the looped MoE), with a thick mean line. Thin lines mark the non-revisit control (dashed, rings) and the looped MoE (dots).

## D.3 Gradients and curvature

We measure gradients and curvature in five models (MoE-12 and the four 18-layer models from the non-revisit control to the looped MoE) under both optimizers at five checkpoints, each on 64 validation sequences of 4096 tokens.

**Gradients of the two visits.** The two visits’ gradients on revisited parameters point the same way. On revisited experts, their cosine is positive at every checkpoint and falls during training, from 0.633 to 0.317 in the looped MoE under AdamW and 0.495 to 0.143 under Muon. With separate routers per visit (experts revisited), this cosine is 0.023 to 0.062, nearly orthogonal. Adding the two gradients does not reduce noise. The summed gradient’s signal-to-noise ratio exceeds both single-visit ratios in 22 of 70 combinations of model, optimizer, checkpoint and revisited component, never by more than 5%. The median ratio of summed to single-visit signal-to-noise is 0.993.

**Top Hessian eigenvalue.** Training-loss curvature rises during training under AdamW and stays in one range under Muon, in all five models (Fig. D4). Under Muon, the top eigenvalue stays between 5.52 and 9.29 across all five models and checkpoints. Under AdamW, it starts between 6.99 and 9.36 at 0.5B tokens and reaches 15.80 to 28.12 at 5B. At 0.5B tokens, the four 18-layer models, including the non-revisit control, are flatter than MoE-12 (6.99 to 7.26 against 9.36 under AdamW, 6.03 to 7.17 against 7.61 under Muon). By 5B tokens, no ordering between looped and standard models remains. Whether shared layers are easier to optimize than an equally deep independent stack, as SMELT proposes [40], remains an open question (Section 3).

## E LoopTitan: protocol, records and released models

We release the **LoopTitan** code base, seventeen trained models and the record of every study and run in this paper.

## E.1 One model for every recipe

One model class expresses every architecture in this paper, so two recipes differ only in configuration keys (Fig. E1).

40

<!-- page 41 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

**Configurations.** Each weight block is stored once. Between prefix and suffix, core blocks are visited several times, as a whole core (A B, A B) or block by block (A A, B B). Per visit, a key sets whether attention, router and norms are revisited or stored anew. Each of the nine published recipes (Appendix B.10) and LatentLoop’s residual split is built by a constructor, a function that returns its configuration and records the paper version, implemented sections and every adaptation. A new recipe is one configuration file, built by a constructor. Six conformance checks test it, among them that the parameter and call counts behind its computed resources equal those of an executed forward pass and that cached decoding equals recomputation. Ten of the twelve configurations in Appendix B.10 were added in one change without model-code changes.

| Design (our adaptation) Standard MoE (MoE-12) | WHAT IS REVISITED Source (arXiv) Experts Router Attention Norms | WHERE AND Prefix, Laye suffix by lay | HOW OFTEN r Sampled Exit er Visits depth gate | HOW THE VISITS DIFFER Residual LoRA rank Input scale per visit injected | BUDGET Largest deviation reference |
| --- | --- | --- | --- | --- | --- |
| Non-revisit control Middle half run twice (looped Mo 3 visits 4 visits | E) 2609.01343 | 3+33+33+33+3 | 234 | ½½⅓¼ | +3.1% KV +3.1% KV +3.1% KV +3.1% KV |
| with a per-visit residual split | 2610.19975 | 3+3 | 2 | ¼, 1 | +3.1% KV |
| Double-expert core visited twice | 2609.35751 | 2+2 | 2 |  | +0.1% FLOPs |
| Short middle loop, four visits | 2609.40316 | 2+2 | 4 |  | +0.2% FLOPs |
| All layers twice, LoRA per visit | 2410.20672 |  | 2 | 160 | +3.1% FLOPs |
| Experts shared by four layers | 2606.16825 |  | 4 |  | +0.6% FLOPs |
| Sampled depth, random start | 2502.05171 | 1+1 | 4 | linear | +4.2% KV |
| Tied core ×8, input injected | 2610.23036 | 2+2 | 8 | decay | +2.4% FLOPs |
| Loop with two EMA memories | 2610.01153 |  | 3 | 1⁄12 EMA | +0.4% FLOPs |
| Loop with a learned exit gate | 2510.25741 |  | 3 |  | -0.1% params |

The per-visit residual split takes only the residual scales of its source, ¼ then 1. The exit gate is trained on the expected loss − 0.1 × entropy, and evaluation runs all 3 visits. Also set. Sampled depth back-propagates through its last 2 visits, and experts shared by four layers take half the learning rate. The EMA update re-injects the input. set by this configuration part of the source's mechanism as in the standard MoE

**Figure E1** Each published looped recipe is a configuration of one model. Rows show MoE-12, the non-revisit control and the twelve configurations of the nine published recipes, named by design as in Fig. 5b with sources in gray (looped MoE tinted). Filled dots mark keys changed from MoE-12, and half dots mark partial use of a source mechanism. The last column shows the largest of the three resource deviations from MoE-12 (every configuration is within 5% on all three).

**Resources.** Before training, one **LoopTitan** function computes a configuration’s stored parameters, training FLOPs and KV cache on CPU. A second, compare\_recipes, labels each resource between two configurations as matched, controlled, measured different or unknown (which never counts as matched). Sweeping a recipe’s widths, expert counts and structural settings finds shapes within 5% of a reference on all three resources (12 of 17,850 in the repository’s recorded sweep). The repository also holds a benchmark protocol under which a new looped design is admitted and ranked. It admits only submissions within 5% of their reference on all three resources and ranks only runs that complete their schedule.

**Training. LoopTitan** trains on TorchTitan [32] with AdamW or distributed Muon. The optimizer groups parameters by the block that stores them, so each revisited parameter receives one update per step from its gradient sum across visits. The model has a plain implementation, and training uses native GPU kernels for attention and experts. The plain implementation agrees with the official Transformers Qwen3-MoE modules in logits, loss and gradients on the attention settings the runs use. The native kernels agree with the plain implementation in routing, logits, loss and gradients on the same settings.

41

<!-- page 42 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

## E.2 Released models and how to reproduce a result

We release seventeen trained models on Hugging Face (Tab. E1). They are the six models of the five steps, MoE-12 + 1 visit and MoE-12 + 2× experts, each trained on 5B tokens with AdamW and with Muon, and the deeper control with Muon. Each is the seed-42 run from Tab. B5, whereas the main text reports three-seed means for the main setting. The evaluation files of each model reproduce its test BPB in the repository’s results file to six decimals (Tab. B5 prints four). Each model is a standalone export that bundles its model code, loads via the Transformers auto classes (trust\_remote\_code=True) without the repository and decodes with an exact per-visit KV cache.

Table E1 Paper, record and Hugging Face names for the seventeen released models. All are seed-42 runs in the NaturalScale organization. Released names encode design, stored parameters, active parameters per token (A, counting revisited layers at every visit) and optimizer. Code U denotes MoE-18, and the non-revisit control is released as Unrolled.

| Model | Code in the record | Released model |
| --- | --- | --- |
| MoE-12 | M0 | LoopTitan-MoE12-1.3B-A0.2B-{AdamW,Muon} |
| MoE-12 with finer experts | G | LoopTitan-MoE12-FineExperts-1.3B-A0.2B-{AdamW,Muon} |
| MoE-18 | U | LoopTitan-MoE18-1.3B-A0.2B-AdamW |
| LoopTitan-Base (MoE-18 with Muon) | U | LoopTitan-Base-1.3B-A0.2B |
| MoE-18 with the recipe's expert layout | R | LoopTitan-MoE18-Layout-1.3B-A0.2B-{AdamW,Muon} |
| Non-revisit control | M4 | LoopTitan-Unrolled-1.3B-A0.2B-{AdamW,Muon} |
| Looped MoE | M3 | LoopTitan-Looped-1.3B-A0.2B-{AdamW,Muon} |
| MoE-12+1 visit | M0-Loop | LoopTitan-MoE12-Revisit-1.3B-A0.3B-{AdamW,Muon} |
| MoE-12+2× experts | M0-2E | LoopTitan-MoE12-2xExperts-2.6B-A0.2B-{AdamW,Muon} |
| Deeper control | M0-Deep | LoopTitan-MoE12-Deep-1.3B-A0.3B-Muon |
| Not released (configurations in Tab.A1) |  |  |
| Experts revisited | M7 |  |
| Experts and router revisited | M5 |  |
| Looped MoE with 3 visits | V3 |  |
| Looped MoE with 4 visits | V4 |  |
| MoE-12 with residual scaling | M0R |  |
| its learning-rate part | M0LR | an optimizer setting on MoE-12 (that table's note) |
| its initialization part | M0I | an initialization setting on MoE-12 (that table's note) |
| MoE-24 | D24 |  |
| MoE-36 | D36 |  |

Codes identify models across run records, configurations and study specs. In the 3.0B setting, the four models carry the codes of their main-setting counterparts.

**LoopTitan-Base and the non-revisit control. LoopTitan-Base** is the released MoE-18 trained with Muon, and the non-revisit control is released as Unrolled with either optimizer. The repository stores both models’ frozen configurations, learning rates and results, so a comparison with **LoopTitan-Base** needs no retraining of it. For a new looped design, a researcher writes its configuration and that of a non-revisit control built for it, checks the three resources before training (Appendix E.1) and trains in the main setting (Tab. A2) at the optimizer’s learning rate.

**Rerunning a study.** The record holds each batch of a study’s runs as one GitHub issue, which lists the runs, one command per line, and the commit from which they launch. To rerun them, check out that commit and install the locked environment. The first command launches one line and records the run, and the second reads the study’s spec, prints the results table and checks the runs against the spec (Appendix E.4).

42

<!-- page 43 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

A checkpoint holds the model, the optimizer, the scheduler, the random state of every rank and the data cursor, so a run resumes exactly. In a 16-rank resume test on 22 October 2026, 4 steps plus 4 resumed steps reproduced every model weight and every optimizer state of 8 uninterrupted steps (maximum absolute error 0 across all 103 model and all 309 optimizer tensors). Under Muon, resumption reproduces the next 32 updates’ losses bit for bit.

## E.3 An auditable collaboration with agents

Researchers and AI agents conducted this work in the issues of one GitHub repository, whose record is released with this paper (Fig. E2). The researchers posed the questions and wrote or approved each study’s spec. A spec names the compared models and their sole differences, the settings every run shares (each with a reason) and the settings that may vary (each with a rule). It also fixes the criteria for an answer and a GPU-hour budget. Eleven of the 12 studies also registered predictions before results.

![Image block](doc:b9f1bf2/tier:basic/page:43/block:5)

Figure E2 Researchers pose the questions, write or approve each spec and decide at four gates. Agents work within the spec, with changes and runs recorded and checked against it. Researchers decide above the line (numbered circles mark the four gates) and agents work below it. Gate 3 stands at the launch because used GPU hours are summed before each launch, and the researchers decide only when a launch would exceed the budget. The dashed arrow marks an agent rule and the solid arrow a code-enforced check. Spec lines come from the study of the shape change (Section 3).

**Four gates.** Four decisions rest with the researchers, who took or delegated each one. The first approves new work and changes to approved work, including any change to what a study compares, holds fixed or lets vary. The second merges a change. An agent may merge only when the issue delegates it, the newest review passes the latest commit and no protected path changes. Every other merge waits for the researchers. Configurations, data, evaluation and the rules themselves are protected. The third approves a batch of runs exceeding its budget, with used GPU hours (including failed runs) summed before each launch. The fourth concludes a study. An agent stops at each gate and at any deviation outside the spec, such as a controlled setting unattainable without changing the comparison. It then returns the question to the researchers with evidence, at most three options and a recommendation.

**Agents within the spec.** Within each spec, agents wrote code, reviewed changes and ran experiments. A guard rejects changes touching paths outside their issue’s scope. Changes are reviewed against the spec in a fresh session that receives only the change, and a checker tests every run’s own record (Appendix E.4).

43

<!-- page 44 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

**The record.** Every result in this paper traces to a public record of its study, its runs and the decisions that released them. Decisions are recorded as issue comments with their reasons, and every run leaves a record. Each run record is created before waiting for GPUs. It fixes the commit, working-tree state, resolved configuration and hashes of environment and data, and its parameters cannot be changed afterwards. Started runs are never stopped to save budget, failed runs remain recorded and runs repeat only after infrastructure failures, never because a result looks wrong. Failed predictions also stay recorded.

The released record spans 12 studies and 482 run records over 36 days, including 31 failed or killed runs. Its issues and comments are in Chinese. The protocol, CVSM (Controlled-Variable State Machine), is independent of looped models and public at [https://github.com/doem97/cvsm](https://github.com/doem97/cvsm)(Apache-2.0 license).

## E.4 The checker

The checker matches each run to a spec model using the run’s own recorded configuration, commit and hashes of environment and data, never an agent’s report. It reports every undeclared difference between runs. It also reports unmet or unrecorded controlled values, runs matching no model or several and models without a run. It checks all runs of a study together, so each study is checked as one comparison.

The checker only reports, and agent-applied run rules govern the response. Before requesting GPUs, the agent checks CPU-generated configurations. Once the launched runs have recorded their configurations, the agent reruns the check and stops every run that violates a controlled value, omits a controlled key or matches no model or several. The agent returns undeclared differences to the researchers, first stopping the runs if results could be affected. Stopped runs stay recorded.

## E.5 One study and its registered predictions

In the study of the shape change (Section 3), every residual-scaling prediction was registered before the runs that test it, and the failed one stays recorded. The study spec and four predictions were published on 3 November 2026 at 10:28 UTC. Its eight configurations were merged on the researchers’ instruction, and by 13:42 UTC the eight runs were launched and checked against the spec. All eight finished with none failed, using 315.0 of the 640 budgeted GPU hours, and the checker printed “no deviation”. Two of those four predictions concern residual scaling (Section 4), as do three of the five added later (Tab. E2).

**Registered thresholds.** The study’s criteria fixed these thresholds before its runs, at 2 mBPB between two models and ${ \sqrt { 2 } } \times 2 \approx 3$ mBPB between optimizers. Both came from the seed spread of an earlier code base and configuration. Our seed runs later measured the spread of the current code, and the paper judges every difference by its own optimizer’s spread (Appendix B.1). Under that rule, the second row’s difference between optimizers is beyond noise, and every other difference in the last column of Tab. E2 is within noise. The first prediction held as registered at seed 42, yet over three seeds its difference is 1.4 mBPB and within noise (Appendix B.6).

## E.6 Sources of the capability matrix

For the capability matrix (Fig. 6), we surveyed sixteen related papers on 11 November 2026 and read each public repository at the commit in Tab. E3.

A mark is yes when the capability is present, partly when something narrower is present, no when the README, file tree and keyword searches find nothing, and unclear when public code is inconclusive.

44

<!-- page 45 of 45 -->

O LoopTitan: What Does Parameter Revisit Buy a Mixture-of-Experts?

Table E2 Of the five registered residual-scaling predictions in the study of the shape change, three held, one held in part and one failed. The first two were registered with the study and the last three after its first results, each before the runs that test it (dates in 2026). The registered tests use seed 42, and the Measured column also gives each difference with all seeds of its models. Signed values are test mBPB differences (negative is a gain). The last column judges the difference with all seeds by its optimizer’s own seed spread, with two standard errors in parentheses (Appendix B.1).

| Prediction, with its threshold | Registered | Measured | As registered | By seed spread |
| --- | --- | --- | --- | --- |
| Residual scaling on MoE-12 lowers | 3 Nov | -4.0 at seed 42, -1.4 over three seeds | held | within noise (2.1) |
| the loss by more than 2mBPB under |  |  |  |  |
| AdamW |  |  |  |  |
| The recipe's residual-scaling step | 3 Nov | Second largest at seed 42, after finer | held in part | beyond noise (2.6) |
| is the largest ofthe four steps from |  | experts (-3.0 against -4.2). Under |  |  |
| MoE-12 to the non-revisit control |  | Muon the gain is 3.01 smaller at seed |  |  |
| under AdamW, and its gain is at least |  | 42 and 2.7 smaller with all seeds |  |  |
| 3mBPB smaller under Muon |  |  |  |  |
| The learning-rate part alone lowers | 4 Nov | -2.9, and +1.2 from residual scaling, | held | within noise (3.0) |
| the loss by at least 2mBPB under |  | at seed 42, -0.8 against MoE-12's |  |  |
| AdamW and stays within 2mBPB of |  | three seeds |  |  |
| residual scaling |  |  |  |  |
| The initialization part alone stays | 4 Nov | -2.3 at seed 42, -0.3 against MoE-12's | failed | within noise (3.0) |
| within 2mBPB ofMoE-12 under |  | three seeds |  |  |
| AdamW |  |  |  |  |
| Each part alone stays within 2mBPB | 13 Nov | +1.0 (learning-rate part) and -0.9 | held | both within noise (1.4) |
| ofMoE-12 under Muon |  | (initialization part) at seed 42, +1.4 and -0.4 against MoE-12's three seeds |  |  |

The second row’s step goes from MoE-18 with the recipe’s expert layout to the non-revisit control. Over three seeds each, the step lowers the loss by 3.6 mBPB under AdamW, beyond noise (Section 4). Under Muon, MoE-18 with the recipe’s expert layout has seed 42 only. Tab. 1 merges this step with the layout step, so its column shows other differences. The third row’s verdict judges the difference from MoE-12.

Table E3 Repositories and commits of the ten public code bases in the capability matrix. MoEUT is graded across its model and training repositories, and Loop the Loopies! on its Megatron-LM fork with its Transformers and vLLM forks for the export column.

| Code base | Repository at commit |
| --- | --- |
| Huginn [16] | seal-rg/recurrent-pretraining@1ea7220 |
| Mixture-of-Recursions [3] | raymin0223/mixture_of_recursions@82c97f2 |
| MoEUT [10] | RobertCsordas/moeut@87f0497RobertCsordas/moeut_training_code@521093a |
| Foil [41] | SR-A-W/how-to-loop-moe@0f9cc73 |
| Expert Tying [22] | epfml/looped-moe@833fa17 |
| LOOM [17] | hed-ucas/LOOM@a2ee5a7 |
| Sandwich [21] | ifm-ai/xllm-loop@755c7b3 |
| LatentLoop [18] | lcqysl/LatentLoop@deef911 |
| Sparse Layers [30] | ml-ryanlee/looped-moe-scaling@426f632 |
| Loop the Loopies! [15] | zitian-gao/Megatron-LM@cb2daa2zitian-gao/transformers@90ce33bzitian-gao/vllm@9a9703d |

Marks grade public code on that date, not the papers or their experiments. Searches of arXiv, GitHub, the web, two curated lists and the Hugging Face Hub found no official training code for the other six papers, Ouro [50] (public weights and inference file), Relaxed Recursive Transformers [2], SMELT [40], scaling laws for looped MoE [8], LoopMoE [7] and ELR [27].

45