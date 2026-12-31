# CAL (Conformal Abstention Learning)

CAL on bioscan1m: results, the deferral frontier, and why it is not smooth.

## CAL (Conformal Abstention Learning)

`train_cal.py` + `src/model/cal.py`. Ensembles an image and a genetic *ProtoPNet* by a class-wise weighted average of logits, and uses split conformal prediction on a learned genetic-logit predictor to decide per sample whether genetics could change the image model's answer. If it could not, the model abstains and the sample counts as a success.

**`σ(m)` weights IMAGE here**, the opposite of ALP, and `m` is per *class* rather than per tree node. The paper uses both conventions in its two sections; flipping signs between them is required, not optional.

### Results on bioscan1m (test balanced accuracy)

| margin coeff | deployed | success | coverage @ a=0.05 |
|---|---|---|---|
| **0.01** | **0.8523** | **100.0%** | 0.9469 |
| 0.001 | 0.8497 | 99.8% | 0.9464 |
| 0 (modality 0 too) | 0.8501 | 99.8% | 0.9464 |
| CE only (margin 0, modality 0) | ~0.92 | 0.0% | - |

Inputs, both trained for this: image ProtoPNet resnet50 **0.8597** val, genetic ProtoPNet geneticcnn **0.9620** val. Both beat their ProtoTree counterparts (0.7777, 0.8958), so CAL starts from a stronger base than ALP -- and CAL at 0.8523/100% dominates ALP's best of 0.8442 at ~5% success.

**Conformal coverage is correct**: 0.9908 / 0.9469 / 0.8955 / 0.7948 against nominal 0.99 / 0.95 / 0.90 / 0.80, so the guarantee the abstention rests on holds even though the per-logit intervals are uncorrected for multiple testing, exactly as the paper predicts.

**CAL collapses to image-only, and `ℓ_margin` is why -- not `ℓ_modality`.** The obvious suspect is the modality term, which explicitly pushes σ(m) up. It is not: with λ₁ = 0, σ(m) still runs 0.51 → 0.97. Maximising the worst-case margin *is* achieved by sending σ(m) → 1, because that zeroes the genetic weight (1 - σ) and the perturbation with it. The margin loss and the abstention objective are the same quantity, so the method's own training signal drives it to the trivial solution where the fused model is the image model. Turning both off leaves CE, which prefers genetics (the stronger branch) and gives ~0.92 at 0% success. The frontier is traced by λ₂.

### The multimodal ProtoPNet frontier that actually works: confidence deferral

CAL asks whether the image model can *bound what the genetic model would say*. That is unanswerable here, so it has no dial. Asking instead whether the image model is confident *on this sample* is answerable from image features alone, and gives a smooth frontier that dominates CAL by ~8 points in the middle.

Success rate = fraction of specimens classified without querying the barcode. Deferred samples are answered by the **fused** ensemble at σ=0.35, which beats answering with the genetic model alone at every point.

| success | 100% | 95% | 90% | 85% | 80% | 70% | 50% | 0% |
|---|---|---|---|---|---|---|---|---|
| **deferral (maxprob → fused)** | 0.8513 | 0.8880 | 0.9132 | **0.9357** | 0.9506 | 0.9686 | 0.9765 | **0.9815** |
| CAL, best available | 0.8513 | - | - | 0.8588 | - | - | - | 0.9815 |
| oracle (defer exactly image's errors) | 0.8513 | 0.9060 | 0.9579 | 0.9862 | 0.9856 | 0.9854 | 0.9848 | 0.9815 |

Reference points (test): image ProtoPNet 0.8513, genetic ProtoPNet 0.9648, **fused σ=0.35 0.9815** -- the ensemble beats both unimodal models, and everything ALP produced (best 0.8442).

**Deferral rules, all measured at ~85% success:**

| rule | accuracy | note |
|---|---|---|
| maxprob | 0.9357 | |
| margin (top1-top2) | 0.9360 | |
| entropy | 0.9355 | |
| **conformal set size** | **0.9392** @ 84.1% | best, *and* carries a coverage guarantee |
| learned gate, 7 logit features | 0.9367 | no better than maxprob |
| MLP gate, 2530 prototype activations | 0.9207 | **worse** than maxprob |
| oracle | 0.9862 | |

**Conformal set-size deferral is the one to use.** Split-conformal on the image model alone (LAC score), defer when the prediction set at level α is not a singleton. α is the dial, coverage is nominal (0.9495 / 0.8991 / 0.7957 against 0.95 / 0.90 / 0.80), and it edges out maxprob. This is the question CAL should have asked.

**The oracle gap is irreducible from image features.** Seven hand-picked confidence statistics and a 64-unit MLP over the full 2530-dim prototype activation vector both fail to beat plain maxprob -- the MLP is 1.5 points worse. The image model's errors are confidently wrong and nothing in its internal state separates them, which reproduces the same finding from the ProtoTree deferral work.

Caveat, the same one that applies to per-sample deferral for ALP: this is a two-model cascade, not one multimodal model whose per-node modality you can read off. If interpretability of the modality choice is the point, CAL and ALP are the architectures; if the accuracy/cost frontier is the point, this dominates both by a wide margin.

### Which trunk to build the deferral frontier on (eight sweeps, 2026-12-21)

Both deferral frontiers sit on top of an *image* model, so its quality is the binding input. Eight 72 h sweeps -- ProtoPNet and ProtoTree over resnet34, resnet50, densenet161 and vgg16_bn on bioscan1m -- measured how much that input can be improved by changing the trunk. Best val, with trial counts:

| trunk | ProtoPNet | trials | ProtoTree | trials |
|---|---|---|---|---|
| **densenet161** | **0.8596** | 15 | 0.7659 | 6 |
| resnet50 | 0.8565 | 36 | 0.7567 | 13 |
| resnet34 | 0.8379 | 38 | **0.7689** | 16 |
| vgg16_bn | 0.7971 | 14 | 0.5081 | 7 |

**Changing the trunk buys nothing.** densenet161's 0.8596 ProtoPNet ties the 0.8597 resnet50 model the CAL and deferral work already used, so the best trunk of three families reproduces the number we had. The ProtoTrees top out at 0.7689, against the 0.7769 the resnet sweeps had already reached -- eight backbones now agree with the five in **Every way of improving the image ProtoTree**: the ProtoTree recipe, not the trunk, is the limit.

**vgg16_bn is genuinely the weak trunk, in both models.** 0.5081 looks like a guillotined sweep and is not: six of `pt_v16`'s seven trials completed all 76 epochs, and the 0.7971 in the ProtoPNet column is the worst of the four there as well. Two independent models agree, so this is the trunk, not the budget. (An earlier version of this note called the 0.5081 a budget artifact, on the strength of a `--trialtime` risk flagged at launch. Counting the epoch directories refuted it.)

One caveat does stand: trial counts differ by 2.5×, so densenet161's win over resnet50 in the ProtoPNet column is 15 trials against 36 and is not a meaningful gap.

### The same deferral frontier for ProtoTree -- and the signal it needs

Confidence deferral works for ProtoTrees too, but **only with a per-sample confidence signal**, and getting that right is the whole exercise.

| success | 100% | 95% | 90% | 85% | 80% | 70% | 50% | 0% |
|---|---|---|---|---|---|---|---|---|
| **soft maxprob → genetic** | 0.7777 | 0.8187 | 0.8494 | 0.8711 | 0.8894 | 0.9121 | **0.9256** | 0.9035 |
| leaf maxprob (hard-routed) | 0.7777 | 0.7843 | 0.7899 | 0.7985 | 0.8048 | 0.8142 | 0.8376 | 0.9035 |
| oracle | 0.7777 | 0.8284 | 0.8756 | 0.9221 | 0.9688 | 0.9620 | 0.9452 | 0.9035 |

The curve **peaks at 0.9256 at 50% success, above both unimodal models** (image 0.7777, genetic 0.9035) -- the image tree is better than genetic on the specimens it is confident about. This reproduces the earlier per-sample deferral numbers recorded further down.

**The confidence must come from soft routing, not the reached leaf.** A hard-routed ProtoTree answers from one leaf's distribution, and those distributions are nearly one-hot: across 11,651 test samples the leaf maxprob takes only **8 distinct values**. Every sample landing in a given leaf is therefore indistinguishable, maxprob and margin rank identically, and the frontier is almost flat (0.8376 at 50% success against 0.9256). The soft output -- the path-probability-weighted mixture the tree is *not* scored on -- takes 11,607 distinct values and is what makes deferral work. Use soft routing for the decision, hard routing for the prediction.

Path certainty (the product of the winning branch probability along the path) is a genuine per-sample signal but a much weaker one: 0.8698 at 50% success.

**Conformal set-size deferral does not transfer from ProtoPNet, and the reason is the soft output.** It was the best rule there -- 0.9392 at 84.1% success, with a coverage guarantee -- so it was worth testing here. Split-conformal LAC on the image tree's soft output, calibrated on val, deferring whenever the prediction set is not a singleton:

| α | 0.01 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| success | 0.0% | 0.3% | **46.2%** | 91.9% | 76.6% | 52.0% |
| accuracy | 0.9035 | 0.9049 | **0.9219** | 0.8362 | 0.8976 | 0.9250 |
| coverage | 0.9901 | 0.9494 | 0.9023 | 0.7971 | 0.7027 | 0.5018 |
| mean \|set\| | 335.1 | 28.1 | 3.1 | 1.0 | 0.8 | 0.5 |

**Coverage is nominal at every α**, so the conformal machinery is right; the rule is simply worse than soft maxprob, which gives 0.9256 at 50% success against 0.9219 at 46.2%. Two things make it unusable rather than merely worse. The mean set size collapses from 335 of 506 classes to 1.0 between α = 0.05 and 0.2, so there is no α with useful resolution -- the dial is not a dial. And past α = 0.2 the sets go **empty** (mean 0.8, then 0.5), which the rule counts as "not a singleton" and defers, so the apparently respectable 0.8976 at 76.6% is an artifact of empty sets rather than a confidence judgement.

The cause is that a ProtoTree's soft output is a path-probability-weighted mixture over 1024 leaves, not a calibrated posterior; ProtoPNet's logits go through a softmax and behave. **Use soft maxprob for ProtoTree deferral and conformal set size for ProtoPNet** -- the rules do not swap.

**No ensemble gain, unlike ProtoPNet.** Sweeping the leaf-distribution mixture on val picks σ = 0.0, i.e. pure genetic -- the image tree adds nothing to the genetic tree's answer, so "defer to fused" and "defer to genetic" are the same curve. For ProtoPNet the ensemble at σ=0.35 reached 0.9815, well above either branch. That difference, not the deferral rule, is why the ProtoPNet frontier is ~6 points higher everywhere.

### Why the CAL frontier is not smooth: δ, not the loss coefficients

A 49-trial Bayes sweep produced two clusters, not a curve -- 135 of 196 (trial, α) points at the extremes, 8 in the 5-40% success band. Three things were wrong, and the third is the real one.

**The sweep optimised the wrong knob.** `loss.margin` was swept as "the frontier knob". It is not: σ(m) does not determine the success rate (at σ 0.50-0.70, success ranges 0.0-94.9%), and α cannot trade accuracy for abstention either -- at σ 0.35, success is **0% at every α from 0.001 to 0.5**.

**Training destroys the ensemble.** The *untrained* fusion is far better than anything the sweep found:

| σ (weights image) | 0.20 | **0.35** | 0.50 | 0.70 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| fused accuracy | 0.9782 | **0.9815** | 0.9782 | 0.9260 | 0.8687 | 0.8513 |

σ=0 reproduces the genetic ProtoPNet exactly (0.9620) and σ=1 the image one (0.8597), so the fusion arithmetic is right -- and the midpoint beats both. The sweep's best was 0.8957, because training drives σ to 0.7-1.0 past the optimum. Note the logit scales differ sharply (image [-80, 79] std 4.3, genetic [-263, -130] std 15.4), so σ = 0.5 is already genetic-dominated.

**The real blocker is the conformal radius.** Abstention needs the fused top-2 margin to exceed the worst-case perturbation `(1 − σ)·δ`. Measured δ at α=0.05 is **49.8**, because h_hat plateaus at rmse ~19 against a genetic-logit std of 15.4 -- it barely beats predicting the mean. So nothing abstains until `(1 − σ) ≤ 0.05`, which is why all 44 grid points with any abstention sit in σ 0.95-1.00, and why the Pareto front jumps straight from 0.9815 at 0% success to 0.8588 at 85.7%.

Scaling δ down simulates a better h_hat and shows exactly what is needed:

| effective δ | σ=0.35 | σ=0.50 | σ=0.70 |
|---|---|---|---|
| 49.8 (measured) | 0% | 0% | 0% |
| 5.0 | 0% | 0% | **0.9242 @ 80.0%** |
| 1.5 | **0.9618 @ 41.5%** | **0.9242 @ 87.2%** | 0.8893 @ 93.6% |

**δ must fall ~10×, to about 5, before a useful frontier exists**, and ~33× for a smooth one. That means h_hat rmse ~2 against a logit std of 15.4, i.e. predicting the genetic model's output from image features with R^2 ~ 0.98 -- which is close to saying the genetic data is redundant. On this dataset it is not, so **CAL's abstention test is too conservative to trade off smoothly here**. The architecture is fine; the predictor is the bottleneck.

**The activation route does not rescue it either -- tested.** The reference's other mode predicts the genetic *prototype activations*, which are cosine similarities in [0, 1], so the interval can be clamped and the induced logit bound is tight by construction. Implemented (`ConformalAbstention.activation_bounds_to_logit_margins`, the reference's `v_star_all_with_logits` written out) and measured: activation h_hat reaches rmse 0.189, giving delta_act 0.24-0.56 on a target that lives in [0, 1]. The interval covers most of the range, so the clamp buys nothing, and the result is identical -- **0% success at every σ < 1.0 and every α in {0.01, 0.05, 0.1, 0.2}**.

So both parameterisations fail the same way, for the same reason: the genetic model's output is not predictable from image features (logits rmse 19 against std 15.4; activations rmse 0.19 on [0, 1]). The conformal bound is therefore vacuous and the only abstention available is the degenerate one, σ → 1, which discards genetics and returns the image model.

**Conclusion: CAL cannot produce a smooth accuracy/success frontier on this dataset.** Not a bug in the implementation -- the fusion is exact at both endpoints, coverage is nominal at every α, and the same result appears in two independent parameterisations. It is a property of the data: CAL's abstention test asks whether the image model can *bound what the genetic model would say*, and here it cannot. The useful operating points are the two endpoints -- 0.9815 fused at 0% success (σ 0.35), or 0.8513 at 100% (σ 1.0) -- with nothing in between.

### Two deviations from protopnext-image-genetic's `cal/`

- It copies `h^(I)`'s weights into the genetic-logit predictor as the paper specifies, then **immediately overwrites them with `kaiming_uniform_`** -- the copy is dead code and the init is random. We follow the paper.
- It calibrates once, but `h_hat` trains throughout, so the radius describes a predictor that no longer exists. We recalibrate every epoch, and calibrate on val while reporting coverage on test so the coverage check is honest rather than a restatement of the quantile.
