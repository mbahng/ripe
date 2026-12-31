# Multimodal ALP

The multimodal ProtoTree (ALP): the recipe, the loss, and the experiments on the t=0.9 ceiling.

## Multimodal (ALP)

`train_alp.py` fuses a trained image ProtoTree and a trained genetic ProtoTree into one tree whose every internal node routes on `σ(m_n)·s_n^(G) + (1 − σ(m_n))·s_n^(I)`.

- **`σ(m)` weights genetic here**, the opposite of `../protopnext-image-genetic`, whose `get_modality_weights` returns `img_weights = sigmoid(m)`. Same model under `m → −m`, but every initialisation sign flips: image is `−τ` here and `+10` there. Do not copy signs across without flipping them.
- **Measure leaf accuracy on val, not train.** The image tree scores 0.997 on the split it was fitted on against 0.777 on val, so a train-based threshold marks nearly every path image-sufficient (736/1023 image nodes vs 588/1023) and leaves the genetic modality nothing to do. The reference uses `val_loader`.
- The polarization loss must go through `logsigmoid`. The reference's clamp-and-log form returns `nan` once the weights are clipped, because in float32 `sigmoid(20)` rounds to exactly 1.0.
- The dataset runs in **image** mode, not dna: its batches already carry the paired barcode under `"gen"`, which is the pair ALP consumes.
- Both trees must share depth and class count -- the modality weight is per internal node, so the node sets have to correspond.

### Why the node-level threshold sweep is a step function

Sweeping `t` over {0, 0.2, 0.4, 0.6, 0.8, 1.0} on bioscan1m gives test hard balanced accuracy 0.7777 / 0.7780 / 0.7793 / 0.7791 / 0.7794 / 0.9035 -- flat at the image tree's level for every *trained* threshold, then a 12.6-point jump at the all-genetic endpoint. Four things were ruled out and one confirmed:

- **Not a bimodal `acc_l`.** 410 of 519 reached leaves have per-leaf accuracy strictly between 0 and 1, cleanly unimodal. The threshold sweeps smoothly.
- **Not the depth regulariser.** It works exactly as designed -- genetic nodes scale 0.6 / 1.9 / 4.4 / 8.7% with t, expected barcode queries stay at 0.001-0.039, image-only leaves rise to 1010/1024 -- and buys zero accuracy.
- **The endpoints were never trained.** t=0 and t=1 were run at `epochs: 0` as sanity checks, so they are initialisations; the interiors are 30-epoch runs that collapsed. Comparing them directly overstates the step.
- **Training overrides the initialisation.** t=0.8 *initialises* with more genetic nodes than t=0.2 yet *ends* with fewer (8.7% vs 20.0%).
- **`tau=10` saturates the modality weights.** `dσ/dm` is 4.5e-5 at m=10 against 4.5e-2 at m=3 -- a thousandfold -- so the weights barely move off whatever the threshold assigned, and `routing`/`modality_depth` gradients are scaled by the same factor. Initialise nearer the decision boundary (τ 2-3) if the weights are meant to be learned rather than assigned.

Two causes, one of which is fixable:

**The modality weight is per node, so one choice serves every sample.** With the top levels image (emergent from the threshold init -- a node is image if it lies on *any* high-accuracy path, and the root lies on all of them), every sample is image-routed through the consequential splits and no mixture helps.

**The modality weights drift off the threshold's assignment, and the assignment is where the accuracy lives.** ALP does not make either modality better; it *selects* which samples image can handle. The all-image paths are exactly the leaves whose val accuracy already cleared `t`, so routing those samples on image and everything else on genetic lifts accuracy without image improving at all. Anything that moves `m_n` away from the initial assignment destroys that selection. Ours moved for a reason that turned out to be a bug, found later and recorded under **The paper's loss** below: the polarization term had the wrong sign and ran at 0.1-1.0 with a modality lr of 1e-2, so it was actively pulling every weight to σ = 0.5 rather than holding it at the poles. The reference leaves polarization at 0.0 (click default) and trains only 50 epochs, so at σ(±10) -- gradient 4.5e-5 -- its weights are nominally trainable but practically frozen. Freezing them outright reproduces that regime. **The step-function numbers above were all measured with the broken term and are due a re-run.**

An earlier version of this note blamed "the frozen branch wins by default". That is wrong: groups A-C and D both collapse toward *image*, which is frozen in A-C and trainable in D, so frozenness is not the discriminator.

**Do not explain this by topology.** An earlier version of this note claimed the genetic prototypes could not reproduce "the image tree's splits" because the structure encoded image-derived decisions. That is false and was checked: two ProtoTrees of the same depth have *identical* structure -- same leaf set, same root-to-leaf paths, same `_out_map` -- because `_init_tree` is deterministic given depth. There is only one topology. The asymmetry is entirely about which branch is frozen and what the threshold measures.

**`base_modality: genetic` is NOT the method -- do not use it.** It exists, and it posts high accuracy (0.8993 val hard at t=0.9), but the headline number is meaningless: its **success rate is 0%**. Measured on all of t in {0, 0.5, 0.9, 0.95, 0.98, 0.99}, *not one test sample* is classified without genetic data. With genetic as the base the threshold keeps genetic where genetic is good, and since the root lies on all 1024 paths the root is always genetic, so every sample queries the barcode at depth 0. t=0.5 scoring exactly 0.9029 is the giveaway -- it *is* the genetic tree. Counting image-only *leaves* (552/1024 there) hides this; always report the fraction of **samples** whose hard path contains no genetic node.

The real method is image-base: σ(m) weights image, and the threshold measures the **image** tree's per-leaf val accuracy.

`base_modality` is a real flag, not just a config swap: `MultiModalProtoTree. forward` routes its first argument through `img_tree`, so exchanging the trees alone feeds a 3-channel image into the 4-channel DNA trunk. The flag swaps the batch tensors with them, and `leaf_accuracy` takes a matching `key`.

Endpoints still behave: because the topology is shared, `t=0` reproduces the base tree exactly and `t=1` the substituting tree exactly, in either direction.

### The reference ALP recipe (audited against protopnext-image-genetic)

`protopnet/train_multi_prototree.py`. Verified against the code, not the paper:

- **Only three things train**: the genetic add-on layers, the genetic prototype tensors, and the 1023 modality weights. **No backbone trains at all** -- `backbone_layers_override_lr=([], ...)` leaves the backbone param group empty (`models/prototree.py:646`), so even the genetic trunk is never updated. This is a bug in their code, not a choice, but it is what produced the results.
- **50 epochs total** (15 warm + 35 joint, `phase_multiplier` 1). No last-only, prune or project phase -- they are constructed and commented out of the list. LR milestones are disabled, so `lr_step_gamma` does nothing.
- `k_for_topk: 1`, batch size hard-coded 128 (`--batch-size` is ignored).
- Per-branch architecture is hard-coded and ignores the CLI: image `latent_dim_multiplier_exp 0` + **0** add-on layers; genetic `exp 2` (256 ch)
  + **3** add-on layers. Backbones `resnet50[pretraining=inaturalist]` and `genconv`.
- Coefficients, **click defaults** (these win for CLI runs and differ from the python signature): cluster -0.8, variability **-0.1**, orthogonality **1.0**, modality_polarization **0.0**. The sweep driver calls `run(**params)` directly and so gets the python defaults instead (0.0 / 0.0 / 0.01) -- check which path a number came from before trusting it.
- **Success rate** is computed post hoc, not during training: the fraction of test samples whose hard-routed path has **all 10** nodes with σ(m) > 0.5 (`analysis/leaf_accuracies.py:270-273`). The in-training `all_image_path_ratio` is dead code -- its guard tests a dict key that `ProtoPNet.forward` has already flattened away.
- `analysis/filter.py` reports a variable named `balanced_accuracy` that is **plain** accuracy (`total_correct / total_samples`), while `analysis/leaf_accuracies.py` uses sklearn's balanced accuracy. Numbers from the two are not comparable.

Two paper claims the code does not support: the split file `full_species_6_2_2_516_42` encodes *minimum per-species counts* 6/2/2 and reuses BIOSCAN-1M's own `split` column, so it is not a 60/20/20 re-split; and `analysis/leaf_accuracies.py:272` comments that the test set is 4478 samples, against the paper's 8,200.

### The paper's loss, where the code diverged from it (`Multimodal_ProtoTree.pdf`)

`ℓ_total = ℓ_CE + k₁ℓ_cluster + k₂ℓ_ortho + k₃ℓ_var + k₄ℓ_wd + k₅ℓ_routing`. `σ(m_n)` weights **genetic** in ALP (the paper's `s^(I+G)_n` equation), which is this repo's convention; the paper's *CAL* section uses the opposite (`σ(m_j)` weights image), which is where the reference code's `img_weights = sigmoid(m)` comes from. The `m_n = τ … m_n = τ` typo in the threshold rule is in the published paper. There is **no depth-dependent regulariser** in the paper -- `DepthWeightedModalityCost` was an idea of ours, it works exactly as designed, it buys zero accuracy, coefficient now 0.

**The loss functions compute the paper's equations verbatim. Their coefficient signs therefore do NOT match Table 10, and must not be copied from it.** The paper is internally inconsistent on exactly two terms: its equations for `ℓ_var` and `ℓ_routing` each carry a leading minus that the reference implementation does not have, while Table 10's ranges are written for the reference. Equation and table together point both terms the wrong way. We keep the equations and take the *intent* from the prose, which is unambiguous ("encourage diversity", "polarize towards ±∞"). Table 10's magnitudes still carry over; only the signs do not.

- **`ℓ_routing` was backwards, and this one was live.** `ℓ_routing = (1/P) Σ_n [σ log σ + (1 − σ) log(1 − σ)]` is *negative* entropy: -log 2 at σ = 0.5, rising to 0 at the poles. It is minimised at an even mixture, so **k₅ must be negative** to polarize. Table 10 fixes k₅ = +0.01, which anti-polarizes; the reference computes the same expression and its own comment ("lower, more negative entropy = more polarized") has the direction backwards. It never bit them -- their CLI default is 0. **Ours ran at +1.0**: a hundred times the magnitude, pointing the wrong way, pulling every modality weight toward σ = 0.5 and erasing the threshold assignment that is where ALP's accuracy comes from. Now -0.01. Verified by gradient: descent grows `|m|` at every m.
- **`ℓ_var` was the wrong quantity, and its sign is a trap.** The paper's variance is over the **P prototypes at one spatial location**, averaged over locations; this repo's trainer and the reference's `VariabilityLoss` both take variance across the **batch** per prototype. We now compute the paper's. Its equation is already negated, so **k₃ must be positive** (+0.414) to encourage diversity; Table 10's `[-1.5, 0]` would double-negate and suppress it. On the trained bioscan trees the un-negated variance is 2.9e-2 (image) and 8.9e-3 (genetic); a near-zero reading on an *untrained* tree is dead relu, not a bug.
- **Success rate was never computed during training.** It is the paper's headline number and the thing the method exists for. What was logged instead was a count of image-only *leaves*, which flatters the result -- a leaf can be image-only while sitting behind a genetic ancestor, so nothing reaches it without a barcode query. It now rides on `evaluate`'s existing forward pass and prints every epoch. Cross-check: init reports "all-image paths cover 75.54% of samples" and the measured val success rate comes out 74.7%, by different code paths.
- **Prototype projection was missing.** The paper projects at the end of training. `project_prototypes` pins the trained branch's prototypes to their strongest real patch; the run reports val/test before and after and writes `model_projected.pt` beside `model.pt`.

Table 10's other values, whose signs are not in dispute: cluster `[-1.5, 0]` (ours -0.8, and our `+max sim` convention matches), orthogonality `1e-5 .. 0.1`, weight decay `1e-5 .. 1.0` (searched, not off), backbone lr `1e-5 .. 1e-2`, prototype lr `1e-3 .. 0.1`, add-on lr `1e-4 .. 0.1`. No modality-weight lr is listed. Our orthogonality 0.16 sits just above their range and our weight decay is 0; both are our own trees' swept values, kept deliberately.

Also: `tau` defaults to 3, not 10, for the saturation reason in the step-function note above; and `k_for_topk` must stay at whatever the two trees were trained with (3 here) -- it is not an ALP-time knob.

### t=0.9 cannot reach 85%, and why (measured, not argued)

Target was ≥0.85 val hard balanced at t=0.9. Best achieved is **0.7951 val / 0.7946 test** hard balanced at 56.1% test success rate (`alpK_t0.9_reg`; 0.7987 at its best epoch, and projection costs nothing: 0.7949 / 0.7945). The limit is structural and the bound is tight enough to stop tuning against:

| | balanced |
|---|---|
| ALP as trained (fresh genetic, ortho 300, modality frozen) | 0.7919 |
| + optimal leaf relabelling, actual routing | 0.7988 |
| + perfect genetic routing, image frozen | **0.8371** ← ceiling |
| target | 0.8500 |

**The bottleneck is routing, not the leaves.** Relabelling every leaf optimally against the trained model's own routing buys 0.7 points. 536 leaves are reached covering 499 of 506 classes, so leaf capacity is not being wasted either.

**Why the ceiling exists.** Success rate counts samples whose whole path is image, so a nonzero success rate forces the root to be image -- the root lies on all 1024 paths. Image nodes therefore confine every sample to a subtree before any genetic node is consulted, and a subtree with L leaves can emit at most L classes. Walking each sample with image routing to its first genetic node, granting perfect genetic routing below and an optimal leaf assignment, caps t=0.9 at 0.8371. The confinement nodes form an antichain, so the subtrees are disjoint and that accounting is sound. By the same computation the ceiling is 0.8190 at t=0.8, 0.8439 at t=0.95, and only reaches 0.8500 at t=0.99, where success has fallen to 22.8%.

**A bound that looks much better is wrong.** Giving every genetic-touching sample its true label yields 0.9452, but that implicitly lets one leaf emit many classes. A leaf emits exactly one. Do not use it.

What was tried, all at t=0.9:

- **Fresh genetic branch** (random prototypes + add-on over the pretrained GeneticCNN trunk): 0.7928, against 0.7865 for the pretrained branch under the old config. Helps slightly. Flat from epoch 13 to 119 -- the full 120-epoch run moved 0.7928 → 0.7902 -- while train NLL kept falling 0.247 → 0.165. That is overfitting, not slow convergence: more epochs do not help, despite the standalone genetic tree having needed 480. Do not spend another long run on epochs here.
- **Pretrained genetic branch**, same everything else: 0.7875. Slightly worse.
- **Trainable image branch** (the only thing that can exceed 0.8371): 0.7800. Worse. Note the first attempt at this was invalid -- it applied the genetic tree's orthogonality coefficient of 300 to the image prototypes, which were trained at 0.163, roughly 1800× too strong. The 0.7800 is from the rerun with per-branch coefficients.
- **Freezing the modality weights** is worth ~1.4 points and should be the default when the threshold assignment is what you want to keep: released at epoch 20, genetic nodes drained 57.3% → 43.8%, success rose 55.3% → 71.3% and accuracy fell 0.7927 → 0.7789.
- **Weight decay + barcode augmentation**: 0.7951, the best of the lot. Both were simply absent -- `weight_decay` was 0 against the paper's 1e-5..1.0 search, and **this repo had no genetic augmentation at all**, so barcodes reached the prototype layer through a deterministic `encode_dna` and were memorised. `augment_dna` (insertion/deletion/substitution, a no-op when unconfigured) plus `weight_decay: 1e-3` raised accuracy while *raising* train NLL, which is what a genuine regularisation fix looks like. Pass rates via `gen_augmentation` in the ALP config; it merges into the dataset's augmentation dict rather than replacing it.
- **The image ProtoTree cannot be improved locally, by any of three routes.** It is overfit, not undertrained (train 0.955 / val 0.719 on resume), despite having had only 15 + 60 epochs against the genetic tree's 480. (a) *Resuming at full lr* drops it to 0.719. (b) *Fine-tuning with the missing regularisation* -- weight decay 1e-4, crop 0.8→0.7, jitter 0.1→0.2, lrs at a tenth -- degrades it monotonically, 0.7759 → 0.7704 → 0.7669. It sits at a local optimum; gentle training only walks away from it. (c) *Retraining the prototype layer from scratch* over the trunk collapses: `cluster` reaches 0.9999 and NLL pins at 6.2266 = ln(506), exactly uniform. The cluster term (coefficient -0.8) maximises max-similarity, and over a trunk whose geometry was already adapted to the old prototype layer it drives every prototype to match every patch. The `log.abandon` gate firing at epoch 14 is a symptom; the run is dead at epoch 1. The two failure modes box each other in: fixing the overfitting needs regularisation present from the start of prototype training, and that is the configuration that collapses. Improving the image tree therefore means a proper sweep on the cluster, not local tinkering.

**The trunk is recoverable from the tree.** `saved/backbones/bioscan1m_resnet34` was missing on this machine, but the 432 resnet34 tensors are inside the staged ProtoTree under the `backbone.` prefix; strip it and they load as a `backbone_checkpoint`. Extracted and staged with provenance in `source.json`.

**How good does the base tree have to be, and does such a tree exist?** Substituting the genetic tree (0.8965) into the frozen base role gives a t=0.9 ceiling of 0.9035, against 0.8371 for the image tree at 0.7759. (That row is a scaling probe, not a usable config -- its "success" is base-only path coverage, which for a genetic base means 0% *image* success.) Interpolating, the base tree needs roughly **0.81**, about 3 points, for 0.85 to become reachable.

**No such image tree exists.** Scanning every `prototree_resnet*_bioscan1m` sweep on the cluster, the best hard balanced accuracy ever reached is **0.7769** (resnet34), then 0.7768 (r101), 0.7578 (r152), 0.7483 (r50), 0.7097 (r18). The staged tree at 0.7759 is already within 0.001 of the best the project has produced, across five backbones and a full sweep budget. So the gap to 0.81 is not a tuning gap that another sweep would close -- that experiment has been run. 0.85 at t=0.9 needs a better image ProtoTree *recipe*, not more search.

- **Trainable image branch, tested twice.** 0.7800 without weight decay or barcode augmentation, 0.7947 with them -- against 0.7951 for the same recipe with image frozen. It is the only configuration not bound by 0.8371, and it does not exceed it; with small lrs the branch barely moves and with larger ones it degrades.

**Orthogonality is per branch and must match the branch.** The genetic tree was trained at 300 (1023 prototypes in 1024 dims, which collapse without it) and the image tree at 0.163 (1023 in 512). The ALP configs had been running the genetic branch at 0.16. `loss.orthogonality` applies to genetic, `loss.orthogonality_image` to image.

To actually reach 0.85 the image tree has to route better -- its own balanced accuracy on the samples it keeps is 0.5841. That means a stronger image ProtoTree, not more ALP tuning. Only the resnet34 one (0.7777) is staged.

### The leaf-keep rule does not rescue t=0.9 either

The threshold compares *plain* per-leaf accuracy against t while we report *balanced* accuracy, which looked like a real mismatch worth exploiting. Measured, with the capacity-respecting bound, it is not:

| leaf-keep rule | success | ceiling |
|---|---|---|
| `acc_l > 0.9` (the method) | 55.2% | 0.8371 |
| `acc_l > 0.95` | 39.4% | 0.8439 |
| image ≥ genetic at same leaf | 58.2% | 0.8224 |
| **balanced `acc_l` > anything in 0.5..0.9** | 15.9% | **0.8515** |
| `acc_l == 1.0` | 15.9% | 0.8515 |

Balanced per-leaf accuracy is degenerate as a selector: a leaf emits one class, so it scores 1.0 on a pure leaf and under 0.5 on any mixed one, with nothing in between. Every threshold from 0.5 to 0.9 therefore picks exactly the pure leaves and collapses onto `acc_l == 1.0`. Its 0.8515 is the best ceiling any rule reaches, clears 0.85 by 0.0015, and costs almost all image-only classification. Runs land ~4 points under their ceiling, so it delivers ~0.81.

### Best t=0.9 results, and the ~4.4-point gap that bounds them

Two operating points, both at t=0.9, differing only in how `acc_l` is measured:

| config | acc_l | success | val hard | test hard | ceiling |
|---|---|---|---|---|---|
| `alpK_t0.9_reg` | plain | 55.2% | 0.7951 | 0.7946 | 0.8371 |
| **`alpN_t0.9_balleaf`** | **balanced** | **17.0%** | **0.8077** | **0.8053** | 0.8515 |

A **fresh** genetic branch wins at both operating points: pretrained scores 0.7875 at the plain selector and 0.7850 at the balanced one, against 0.7946 and 0.8053 fresh. The plausible-sounding argument that pretrained prototypes should transfer better once genetic owns 69% of the nodes was tested and is wrong -- they stay anchored to the splits they made in their own tree regardless of how much of the fused tree is genetic. Always `random_init: true`.

`leaf_accuracy_metric: balanced` measures acc_l as mean per-class recall at the leaf -- the metric we actually report -- instead of plain accuracy. It keeps only near-pure leaves (97 of 519 reached), which puts 69.3% of nodes on the genetic branch and lets the strong modality do most of the routing. Worth +1.3 points, bought by dropping success from 55% to 17%.

**The genetic branch is not capacity-limited either.** On N's recipe, widening it to `proto_channels: 2048` gives test 0.8049 and adding a third add-on layer gives 0.8005, against 0.8053 unchanged. Capacity was decisive for the standalone genetic tree (0.3151 → 0.90), so this is worth knowing: inside the ALP it buys nothing.

**The cluster term is not gradient-starved**, though it looks like it should be. It is computed on the *combined* similarity, and at an image node that entry is pure frozen image with no gradient, so with 314 of 1023 nodes frozen the per-sample argmax might often land somewhere that teaches the genetic prototypes nothing. Measured: it lands on a frozen node for **0.1%** of samples. Not a defect; do not "fix" it.

**Depth 11 does not shrink the gap either, measured end to end.** The one cell previously argued from a bound rather than run: depth-11 trees with the balanced selector (`alpR_t0.9_d11_balleaf`) gives 0.8068 val / **0.8047 test** at 14.5% success, against a 0.8513 ceiling -- a 4.2-point gap, indistinguishable from the 4.4 at depth 10. Doubling the leaves moved neither the ceiling (0.8515 → 0.8513) nor the gap, so the gap is not leaf-capacity-bound. It also costs success rate (17.0% → 14.5%) for no accuracy, so depth 10 is the better operating point.

**A warm phase for the genetic trunk does not help, and the trunk was never being damaged.** The standalone genetic tree trained 30 warm + 470 joint, while the ALP trains backbone, add-on and prototypes jointly from epoch 0 -- so with `random_init` a random prototype layer backpropagates into a pretrained trunk from the first step. Plausible, and wrong: `genetic_warm_epochs: 20` gives 0.8035 test against N's 0.8053, and releasing the trunk at epoch 20 produces no jump at all (0.8004 → 0.7985 → 0.7999 → 0.8012). If joint training had been damaging the trunk, unfreezing would have shown it. The flag exists if needed; leave it at 0.

**Thirteen configurations converge to 0.800-0.809 test.** Across k_for_topk {1,3,5}, fresh and pretrained genetic init, frozen and trainable image branch, plain and balanced leaf selectors, two genetic widths, two add-on depths, both tree depths, with and without a genetic warm phase, and with and without weight decay and barcode augmentation. That is a plateau, not an unlucky search. The ~4.4-point gap to the ceiling is a property of fusing a 0.78 image tree with a 0.90 genetic tree under a per-node modality weight, not of any hyperparameter.

**`k_for_topk` does not matter for the ALP's genetic branch**, which is worth knowing because it is the decisive knob when training a ProtoTree standalone. On N's recipe with the branch freshly initialised, k = 1 / 3 / 5 give test 0.8035 / 0.8053 / 0.8039. The epoch-0 spread is enormous -- 0.7138 / 0.6122 / 0.5751 -- and converges away entirely by epoch 70. Use `model_override` on a `random_init` branch if you want to try architecture changes there; it refuses to apply to a loaded checkpoint, whose prototypes were trained under the original shape.

**Trained ALPs land ~4.4 points under their ceiling, at both operating points** (0.7951 vs 0.8371; 0.8077 vs 0.8515). That gap is stable across configurations that differ wildly in success rate and genetic-node fraction, so treat it as the planning constant: a configuration needs a ceiling near **0.89** to deliver 0.85, and the highest ceiling that exists anywhere in this design is 0.8515.

### In flight: does the image ProtoTree have the genetic tree's capacity bottleneck?

Launched 2026-12-28, three sweeps, 72 h allocations: `prototree_{resnet34,resnet50,densenet161}_bioscan1m_wide`, sweep ids `2ng2ejoi` / `mm6gxsfa` / `89nbgmpw`, manifest `setup/batch/wide_prototree.tsv`.

**The hypothesis.** Every attempt to improve the image ProtoTree so far re-tuned one architecture. That architecture has `proto_channels: 0` -- 1023 prototypes living in the trunk's own width, 512 for resnet34 -- pinned in the base config *and* in the sweep spec, so the search could never leave it. On the genetic side that exact knob was the whole story: `proto_channels` at the trunk width scored **0.3151**, and at 1024 it scored **0.8958**. Its orthogonality had to rise to 300 to match, because 1023 prototypes in 1024 dims collapse without it, while the image spec searches 0.05-1.5. So the configuration that fixed the genetic tree has never been reachable from the image spec at all, which is consistent with eight backbones agreeing at ~0.77: the trunk is not the lever and neither is the learning rate.

Searching `proto_channels {512, 1024, 2048}`, `orthogonality` log-uniform `0.05 .. 1000` (spanning both trees' values) and `num_addon_layers {1, 2}`, everything else as the narrow sweeps.

**Controls, from the narrow sweeps** (peak val hard): resnet34 0.7709, densenet161 0.7677, resnet50 0.7505.

**What would falsify it:** the wide trials landing at or below those, with the best orthogonality not clustering high. Widening is nearly free in memory -- dry-run peaks of 6.8 GB (r34 @128), 13.7 GB (r50 @128) and 8.8 GB (d161 @32) -- so a null result here costs only the allocation, and would say the 1023-prototype routing layer is not capacity-bound on image features the way it is on barcodes.

#### Correction, 2026-12-29: only the resnet34 arm tests the hypothesis

`proto_channels: 0` means D = the trunk's `backbone.out_channels`, and that number is **not the same across the three trunks**: resnet34 emits 512, resnet50 **2048**, densenet161 **2208**. One grid of `{512, 1024, 2048}` therefore means three different experiments:

| trunk | narrow D | wide searches | what it actually tests |
|---|---|---|---|
| resnet34 | **512** | 512, 1024, 2048 | genuinely widens (2x, 4x) -- **the only real test** |
| resnet50 | **2048** | 512, 1024, 2048 | max *equals* the control; the rest narrow it 2-4x |
| densenet161 | **2208** | 512, 1024, 2048 | every option is **below** the control |

Worse, the analogy does not even apply to the latter two. The genetic fix was 1023 prototypes in a **64**-dim trunk -- 16x over-complete, where near-orthogonality is geometrically impossible, which is why it needed `orthogonality: 300`. At 1023 prototypes in 2048 or 2208 dims those trunks are **under-complete**, so the bottleneck cannot exist there by construction. The resnet50 and densenet161 allocations were uninformative before they started, and their deficits below are the expected consequence of narrowing, not evidence about capacity. The spec was written by copying one grid across three trunks without resolving what the sentinel `0` meant for each -- see `check-sweep-spec`.

#### Results so far (2026-12-29, ~18 h in, sweeps still running)

Peak `val.hard_balanced_accuracy`, every trial, read off the epoch metrics:

| sweep | trunk | best | proto_channels | addon | k | orthogonality |
|---|---|---|---|---|---|---|
| `2ng2ejoi` | r34 | **0.7253** | 1024 | 1 | 3 | 46.0 |
| | | 0.7238 | 2048 | 1 | 3 | 31.0 |
| | | 0.6985 | 2048 | 2 | 1 | 5.1 |
| | | 0.6912 | 2048 | 2 | 3 | 38.9 |
| | | abandoned ep 4 | 2048 | 1 | 3 | 0.066 |
| `mm6gxsfa` | r50 | **0.6945** | 1024 | 2 | 5 | 839 |
| `89nbgmpw` | d161 | **0.7154** | 1024 | 2 | 3 | 0.20 |

**Compare best-of-first-5 against best-of-first-5, not against a finished sweep.** The controls ran 13-16 trials each, so quoting their final best against a 5-trial search measures budget, not architecture. Matched:

| trunk | narrow best-of-5 | wide best-of-5 | gap |
|---|---|---|---|
| r34 `sqhsmpo5` | 0.7693 | **0.7253** (5 trials) | -4.4 |
| r34 `lncyvzgf` | 0.7496 | | -2.4 |
| r50 `7zg2m7o5` | 0.7570 | **0.6945** (4) | -6.3 |
| r50 `i7h4i6n1` | 0.7243 | | -3.0 |
| d161 `7qearxdp` | 0.7528 | **0.7154** (2) | -3.7 |

The wide arm is below in all five pairings, so the budget objection shrinks the gap but does not remove it. **It does remove the claim that the gap is many times the noise floor.** The ~1-point figure under **What a difference has to be to be real** is the spread between two *finished* sweeps' best trials -- the variance of best-of-many -- and it does not bound best-of-5. The right yardstick is the two narrow r34 replicates at five trials: 0.7693 against 0.7496, a **2.0-point** spread. Against that, r34's 2.4-4.4 is 1.2-2.2x noise. Suggestive; not a result.

**The orthogonality half of the falsification criterion came out the other way.** The best trials chose 46 and 839 against a narrow ceiling of 1.5 -- **31x and 559x** above anything the narrow sweeps could reach, with 839 near the 1000 bound. By the ConvNeXt lesson under **VGG / DenseNet / ConvNeXt** (best trials clustering at an edge means widen the range), that argues the range is still too narrow, not that the knob is inert. The one low value, 0.20, is from the densenet161 sweep, which never widened anything.

**Status: do not conclude yet.** resnet34 needs ~10 more trials to match its control's budget and has time for roughly that. Nothing here should be written up as a null until it gets there.

**Why it matters:** the image tree needs ~0.81 for 0.85 at t=0.9 to be reachable, against a best-ever 0.7808. Nothing else in **Every way of improving the image ProtoTree** moved it more than 0.5 points.

### Every way of improving the image ProtoTree, measured

The image tree's routing quality is the binding constraint on t=0.9, and it needs ~0.81. Six attempts, including from the genuine cluster classifier backbone:

**The two headline numbers in this section are not the same quantity**, which is worth stating once because they get quoted side by side everywhere below. 0.7759 is the staged depth-10 tree's **test** hard balanced accuracy at its final epoch (its val there is 0.7694, its peak val 0.7766); 0.7808 is the depth-11 tree's **peak val** (its final epoch is 0.7733 val / 0.7744 test). The gap between them is inside run-to-run spread either way, and the ceilings below were computed from each tree's actual routing rather than from these labels, so nothing downstream changes -- but do not read the column as one metric. **The model registry** has the paired numbers.

| attempt | best reported |
|---|---|
| depth 11, genuine backbone, original recipe | **0.7808** (peak val) |
| staged tree (original recipe, depth 10) | 0.7759 (test) |
| fine-tune staged + weight decay & stronger aug | 0.7669 |
| depth 10, genuine backbone + weight decay & stronger aug | 0.7503 |
| resume staged at full lr | 0.7190 |
| fresh prototypes over a trunk extracted from a ProtoTree | never learned |

**Regularisation does not fix this tree.** Weight decay 1e-4 with crop 0.6 / jitter 0.3 left train at 0.9934 and took val *down* to 0.7503. It is overfit, but not in a way more decay or augmentation reaches -- the capacity is in the 1023-prototype routing layer, not the trunk. The one thing that did help was depth 11, worth +0.5 points.

Best image tree obtainable is 0.7808 against the ~0.81 needed, and that tree's own t=0.9 ceiling is 0.8481. Combined with the cluster sweeps topping out at 0.7769 across five backbones, the conclusion is that **0.85 at t=0.9 needs a different ProtoTree recipe, not a better-tuned one.**

### The complete t=0.9 grid: every ceiling converges on ~0.85

Both levers that raise the ceiling -- tree depth and the leaf-keep rule -- were measured against each other. They do not compose; the bound is an asymptote.

| leaf-keep rule | depth 10 | depth 11 |
|---|---|---|
| `acc_l > 0.9` (the method) | 0.8371 | 0.8481 |
| `acc_l > 0.95` | 0.8439 | 0.8508 |
| image ≥ genetic at same leaf | 0.8224 | 0.8295 |
| `acc_l == 1.0`, and balanced `acc_l` at any t | **0.8515** | 0.8513 |

The best ceiling anywhere is 0.8515, which beats the 0.85 target by 0.0015 and costs almost all image-only classification (13.8-15.9% success). Trained ALPs land about 4 points under their ceiling -- 0.7951 against 0.8371 -- so no cell in this grid delivers 0.85 in practice. Stop looking for a configuration; the limit is the image tree's routing quality, and that needs a better ProtoTree recipe, not a better ALP setting.

### Depth does not rescue t=0.9 either (depth 11 measured)

Depth is the one ProtoTree knob this file records as pinned (10) and never swept, and leaf capacity is genuinely part of the t=0.9 ceiling -- a sample confined to a subtree with L leaves can be given at most L classes. Holding the depth-10 confinement fixed and doubling L predicts a ceiling of 0.9367. **That prediction is wrong and the error is instructive.**

Trained both trees at depth 11 (they must share depth) and measured:

| | depth 10 | depth 11 |
|---|---|---|
| image tree, best reported | 0.7759 (test) | 0.7808 (peak val) |
| genetic tree val hard | 0.8958 (staged ep 480) | **0.8246** (peak val) |
| t=0.9 ceiling | 0.8371 | **0.8481** |

The ceiling rises only 1.1 points, not 10, because a deeper tree also puts *more image nodes on every path* before the first genetic one. Tighter confinement cancels most of the extra leaf capacity. The real trend is about +0.011 per level, so even depth 13 would only reach ~0.87 as a *bound*, while achieved accuracy runs ~4 points under the bound.

Worse, **the genetic tree degrades badly with depth**: 0.8958 → 0.8246. At 2047 prototypes in a 1024-dim latent it is over-complete, which is the same collapse pressure `orthogonality: 300` was tuned against at 1023.

Since 0.8481 is an *upper* bound granting perfect genetic routing and optimal leaf assignment, a depth-11 ALP cannot reach 0.85 at t=0.9. No run required.

Two diagnostic corrections worth keeping:

- **`cluster` → 1.0 within a few epochs is normal, not prototype collapse.** The genetic tree that reached 0.8916 hits 0.9989 by epoch 3; the image tree that reached 0.7072 hits 0.998 by epoch 1. The real "not learning" signature is `nll` pinned at **ln(506) = 6.2266**, i.e. still uniform. A healthy image tree is under 6 by epoch 1 and ~4.5 by epoch 3; the genetic tree legitimately sits at 6.22 for 10+ epochs, so do not apply the test to it.
- **A trunk extracted from a trained ProtoTree is not a usable backbone.** Prototypes trained fresh over it never learn (nll flat at ln(506) for 14 epochs). The genuine classifier checkpoints live on the cluster under `~/xt/ripe/saved/backbones/bioscan1m_resnet*`; fetch those instead.

### Training the ALP from scratch does not help (`train_alp_scratch.py`)

The thirteen plateaued runs all *inherit* a trained image ProtoTree and freeze it, which is what caps t=0.9 at 0.8515. Training both prototype layers inside the ALP removes that bound in principle, so it was worth one end-to-end run: both add-on stacks, both prototype layers, the leaves and the modality weights fresh, trunks loaded from the classifier checkpoints.

Result, three ways:

| from-scratch variant | test | success |
|---|---|---|
| genetic loss coefficients | 0.7771 | 14.4% |
| image-tree loss coefficients in phase A | 0.7679 | 13.7% |
| trunks frozen throughout (the literal "load and freeze") | 0.3626 | 2.5% |

against 0.8053 test for the inherited-and-frozen `alpN_t0.9_balleaf`. Removing the ceiling did not help, because what replaces the frozen branch is a *worse* image branch -- phase A caps at 0.750-0.755 against the reference tree's 0.7759. This is the third, fourth and fifth independent test of a trainable image side (0.7800 G, 0.7947 L), all below the frozen result.

**Phase A's loss coefficients do not matter**, which is worth recording because the mismatch looked exactly like the learning-rate one that did. Phase A is an image ProtoTree but was running the genetic tree's coefficients (variability 0.1 against 0.414) and weight decay 1e-3 against the image tree's 0. Giving it the image tree's own recipe moved phase A 0.7550 → 0.7504 and the final result 0.7771 → 0.7679. The learning rates mattered enormously (0.186 → 0.75); the loss coefficients do not.

**The trunks cannot be frozen, run end to end both ways.**

| from-scratch variant | test hard | success |
|---|---|---|
| trunks trained after a 15-epoch warm phase | 0.7771 | 14.4% |
| **trunks frozen throughout** | **0.3626** | **2.5%** |

Frozen throughout (`freeze_backbones: true`), phase A caps at 0.2086, only 2.06% of samples keep an all-image path, and the tree ends 85% genetic. Note `val_soft` reaches 0.70 while `val_hard` is 0.36 -- the soft mixture still classifies but hard routing collapses, because frozen-trunk image nodes make bad splits. Projection makes it worse again (0.3236), as prototypes not anchored in adapted features have nothing real to project onto.

A prototype layer over a frozen resnet34 caps at val_hard **0.195** and plateaus by epoch 6 (0.1816 → 0.1953 across epochs 6-24, NLL stuck at 3.48). Releasing the trunk takes the same run to 0.7491 within thirty epochs. The classifier trunk was trained for linear separability through `fc`, not for cosine- prototype routing, so ProtoTree's fine-tuning of it is most of where the accuracy comes from -- it is not a refinement. Any "freeze the backbone" plan for a ProtoTree should be costed against this.

Two things the driver needs that `train_alp.py` does not. The threshold has no trained image tree to read `acc_l` from, so training is two-phase: pin the modality weights to image (σ(-20) ~ 0 makes the model exactly an image-only ProtoTree), train, measure `acc_l`, apply the threshold, then train both branches. And each branch needs its own learning rates -- using the genetic tree's rates for the image warm phase left it at 0.186 by epoch 14, where the image tree's own warm rates (prototype 0.0101, 3× higher) reach 0.0387 by epoch 1 against 0.0083.

### The accuracy / success-rate frontier (`keep_top_leaves`)

Pinning t=0.9 pins the success rate near 17%, and *that* is what produced the 0.800-0.809 plateau across thirteen configurations -- not a limit of the method. Releasing it moves the result immediately. `keep_top_leaves: K` hands image only the K best leaves by `acc_l` instead of every leaf clearing a threshold, which is necessary because balanced `acc_l` is degenerate (1.0 on a pure leaf, under 0.5 on any mixed one) so no threshold selects a subset of the pure ones.

| configuration | test hard | success | test soft |
|---|---|---|---|
| K=97 (the t=0.9 balanced selector) | 0.8053 | 17.0% | 0.8262 |
| K=50 | 0.8180 | 8.7% | 0.8398 |
| **K=35** | **0.8400** | **5.5%** | 0.8622 |
| K=25 | 0.8241 | 5.4% | 0.8513 |
| K=15 | 0.8325 | 4.3% | 0.8527 |
| K=35, 260 epochs | 0.8256 | 7.1% | 0.8508 |
| K=35, pretrained genetic | 0.7939 | 6.6% | 0.8112 |

for reference: genetic tree alone 0.9029 at 0% success, image tree 0.7777 at 100%.

**The frontier peaks at K=35 and the lever is exhausted there.** Below 35 you give up almost no further success rate (5.5% → 4.3%) and gain no accuracy; K=25 and K=15 both land *under* K=35.

**More epochs do not help, and 0.8437 was partly luck.** K=35 at 260 epochs reaches 0.8256 test against 0.8400 for the same configuration at 80, while train NLL keeps falling 0.480 → 0.367. Overfitting, not undertraining, even with the genetic branch owning 85-87% of the nodes. Note also that the 260-epoch run peaked at 0.8332 val against its 80-epoch predecessor's 0.8437 on identical settings -- run-to-run spread at this operating point is worth about a point, so treat 0.84 as the value, not 0.8437.

**Pretrained genetic loses a third time** (0.7939). It has now been tested at 17%, 5.5% and the balanced-selector operating points; the prototypes stay anchored to the splits they made in their own tree no matter how much of the fused tree is genetic. Always `random_init: true`.

What still bounds this: the fused genetic branch reaches ~0.83 even owning 87% of the nodes, against 0.9029 for the same tree standing alone. Closing *that* gap is what another point of accuracy would require.

### Per-sample deferral: a frontier, but not ALP

Deferring *per sample* -- run the image tree, send the least-confident fraction to the genetic tree -- gives the smooth frontier the node-level sweep cannot: 0.7775 / 0.8498 / 0.8895 / 0.9256 / 0.9029 at query rates 0 / 10 / 20 / 50 / 100%. The peak **exceeds both unimodal models**, because the image tree beats genetic on specimens it is confident about.

Recorded as a negative result for ALP, not a solution: it is a two-model cascade, not a multimodal tree, and it abandons the property ALP exists for -- one tree whose per-node modality you can read off -- since a deferred specimen is explained by the genetic tree alone and a kept one by the image tree alone. (An earlier version of this note said `base_modality: genetic` superseded it. It does not -- that configuration has a 0% success rate, as the section above records. Nothing supersedes this; it remains the frontier we have not matched inside a single ALP tree.)

A learned gate does **not** beat plain `maxprob` here: logistic regression and gradient boosting over routing margins, per-leaf historical accuracy, entropy and margin all matched it and were worse at 50%. The oracle reaches 0.9687 at a 20% query rate, so ~7.8 points sit in the deferral decision, but the image tree's errors are confidently wrong and nothing in its internal state separates them.
