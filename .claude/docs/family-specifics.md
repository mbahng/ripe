# Per-family specifics

What each model family needs from its sweep and config, and what porting TesNet and Deformable ProtoPNet taught.

## Per-family specifics

### ResNet (`setup/sweep/resnet<N>_<dataset>.yml`)

- Sweep metric: `val.balanced_accuracy`.
- Searches `run.optimizer.all.{lr,momentum,weight_decay}` plus augmentation.
- **`CrossEntropy` reduces by `sum`**, so the gradient scales with batch size and the lr range is only valid at the config's batch size. Halve the bounds if you double the batch.
- `log.checkpoint.every: 1` — these runs are the source of the ProtoPNet and ProtoTree backbones, so losing the peak epoch loses the backbone. Setting it to 20 on the caninv sweeps cost 0.26–0.39 accuracy points on three backbones.
- ~1 h/trial; a 72 h sweep gets 60–80 trials.

### ProtoPNet (`setup/sweep/protopnet_resnet<N>_<dataset>.yml`)

- Sweep metric: `val.balanced_accuracy`.
- Initialised from a staged resnet backbone (see **Staging backbones** below) via `run.model.backbone_checkpoint`.
- Augmentation is **pinned, not swept** — to the winning values of the backbone's own run, so fine-tuning sees the input distribution the trunk was trained on.
- `log.abandon` at epoch 8 below 0.35.
- ~2–3 h/trial depending on prototypes per class.
- The resnet152 sweeps abandon heavily. The cause is `joint.backbone.lr`: every survivor was ≤1.33e-5, every abandoned trial 1.84e-5–4.97e-5, and r152 also starts slower than r50 (median epoch-8 0.55–0.59 vs 0.76–0.80). It is the search range, not a bug.

### TesNet and Deformable ProtoPNet (ported 2026-12-28)

Two more families from `../protopnext-image-genetic`, both wired the normal way -- a config under `setup/cfg/<family>/`, a model in `src/model/`, loss terms in `src/loss/regularization.py`, a `Trainer` subclass dispatched from `Trainer.__new__` -- rather than as a top-level driver script the way ALP and CAL were. `docs/references.md` records which reference files each came from; the `port-protopnet-model` skill records the procedure.

**Both are equivalent to the reference on the whole forward pass, and the checks prove it by running the reference's own modules.** `scripts/check_tesnet_equivalence.py` (12 checks) and `scripts/check_deformable_equivalence.py` (14 checks) build both arms from one seed with weights copied across, compare add-on output, prototype activations, every loss term and the logits, and both were verified to *fail* when a deviation is reintroduced -- dropping the `1 + 1e-5` (caught at 8.8e-6) and dropping the `(row, col) -> (x, y)` flip in `grid_sample` (caught at 0.498). Run them before touching either family; they need no backbone, dataset or GPU and take about a second.

| | TesNet | Deformable |
|---|---|---|
| what changes vs ProtoPNet | activation + two loss terms, no new layer | spatial prototypes, offset predictor, a fourth phase, one loss term |
| activation | reference cosine, `relu(cos)/(1+1e-5)` | same |
| `max_distance` | **1.0**, not 2.0 | **1.0**, not 2.0 |
| prototypes | `[P, 128, 1, 1]` | `[P, 128, 2, 2]` -- ph x pw *parts* |
| extra loss | `orthogonality`, `grassmannian_orthogonality` | `offset_l2` |
| phases | warm / joint / last-only | warm / **warm_pre_offset** / joint / last-only |
| optimizers | 3 | **4** |

**`max_distance` is 1.0 for both.** The ReLU puts the similarity in [0, 1), so `1 - similarity` is in (0, 1]. The cluster and separation costs invert a masked minimum against that bound; leaving it at ProtoPNet's 2.0 offsets both costs by a constant -- harmless to the gradient, wrong in the logs, and wrong in any comparison against a ProtoPNet row.

**The cosine is not the one `ProtoPNet.distances` computes**, and a family built with the reference's `lookup_activation("cosine")` must not be given it. `src/model/activations.py` holds the shared implementation; `ProtoTree.prototype_activations` is a second, inlined copy, kept because cluster sweeps depend on that file byte for byte, and the TesNet check pins the two together. Measured gap against `ProtoPNet.distances`' similarity: **0.94 overall** (the missing ReLU, on negative cosines) and **6.8e-5 where the reference is positive** (the epsilon placement and the `1 + 1e-5`).

**Deformable's prototypes have spatial extent but the comparison is still 1x1.** The parts are gathered by `grid_sample` at predicted locations, concatenated along the channel axis into one `D x ph x pw` vector, and compared against the prototype flattened the same way. That is why the family fits ProtoPNet's machinery at all. `push_patch_dim` and `unflatten_push_patch` are the two hooks that let `push` stay shared; the equivalence check asserts the round trip *and* that a pushed prototype scores the exact cosine its own patch implies (0.999944, not 1 -- the asymmetric epsilon), because inverting the reshape is necessary but not sufficient: a part-order mismatch inverts cleanly and still pairs each part with the wrong location.

#### Three reference defects, reproduced or refused on purpose

- **`OrthogonalityLoss` does not group by class.** It reshapes to `(num_prototypes_per_class, num_classes, ...)` where prototypes are laid out class-major (`j // per_class` is the class, which is what `prototype_class_identity` encodes and what push assumes), so its group k holds flat indices `{i*num_classes + k}` -- prototypes of *different* classes. `GrassmannianOrthogonalityLoss`, in the same reference file, reshapes the other way, so TesNet's two terms disagree with each other about the layout. Measured on one prototype tensor: **2.4807 the reference's way, 3.7670 grouped by class.** `run.loss.orthogonality_class_major` defaults to `false`, which reproduces the reference; `true` is the grouping the name claims and does **not** reproduce its runs.
- **`OffsetL2Cost` is fed a quantity that is not the offsets.** `_offsets_to_sample_locs` adds the latent grid index and divides by `H-1` **in place**, through a view that aliases the predictor's output, so what reaches the cost is a normalized sample *position*, minimised at the grid's top-left corner. Measured: the received tensor differs from the raw offsets by up to 3.39.
- **The offset-bias initialiser strides by the prototype height** where row-major indexing needs the width, so for `ph != pw` two parts share a bias slot. Square prototypes -- (2,2) and (3,3), the only shapes the reference itself uses -- are unaffected, so `src/model/deformable.py` refuses non-square with an explanatory error rather than reproducing the aliasing.

#### The one default that is deliberately not the reference's

**`offset_l2_target: deviation`.** Neither quantity the reference offers regularizes the deformation; both relocate the parts. The predictor's bias *is* the rigid grid (+-1 for a 2x2 at dilation 2), so penalizing the raw output drives it to zero, which puts every part on the **same centre** -- a 2x2 prototype degenerates into four copies of one vector. Measured in a 30% subsample run: the per-sample offset norm fell **19.799 -> 0.15** as soon as joint training released the offsets, *while validation accuracy rose*. That is why the term is logged every epoch: the failure makes the model a working ProtoPNet, so no accuracy metric can see it.

| `offset_l2_target` | penalizes | minimised by |
|---|---|---|
| **`deviation`** (default) | predictor output - rigid grid; **exactly 0 at init** | no deformation |
| `raw` | predictor output | every part on one centre |
| `reference` | the tensor the reference's cost receives | the grid's top-left corner |

#### The Grassmannian term needed rewriting to fit

At 506 classes it cost **12.4 GB of peak VRAM against ProtoPNet's 3.8 GB at the same batch** (resnet50, batch 32), and the reference's `mini_batch_size` does not fix that -- autograd retains every block's difference tensor, so the total retained is the same `K^2/2 x D^2` however the loop is chunked:

| method | `mini_batch_size` | peak (K=506, D=128, incl. backward) |
|---|---|---|
| `pairwise` (the reference's) | 32 | 8.46 GB |
| `pairwise` | 64 | 9.27 GB |
| `pairwise` | 128 | 11.65 GB |
| `pairwise` | None | **OOM** |
| **`gram`** (default here) | n/a | **0.16 GB** |

`gram` reaches the same Frobenius distances through `||A-B||^2 = ||A||^2 + ||B||^2 - 2<A,B>`, so it never builds a difference tensor: one `(K, K)` Gram matrix instead of a `(K, K, D^2)` one. Identical values, gradients agreeing to 1e-6 relative, both asserted in the check. Masked entries are set to 1 *before* the square root, because the diagonal is exactly zero and `sqrt'(0)` is infinite -- masking afterwards backpropagates `0 x inf = NaN`. TesNet is back to 3.8 GB -- to the *same* figure as ProtoPNet on the same trunk and batch, which is the right target: the term should cost nothing.

#### Measured: both families train, and the offset fix is worth ~9 test points

Four short local runs on `resnet50` trunks, 30% subsample, 2 warm + (2 warm_pre_offset) + 8 joint + 2 last-only epochs, batch 32. Not tuned and not comparable to the registry's full-budget numbers -- the question is only whether each family learns and whether the loss terms behave.

| family | dataset | best val | final val | final test | train CE |
|---|---|---|---|---|---|
| TesNet | bioscan1m | 0.4685 | 0.4678 | 0.4885 | 6.23 -> 1.84 |
| TesNet | caninv | 0.4203 | 0.3357 | 0.3500 | 6.20 -> 2.35 |
| **Deformable** | bioscan1m | **0.5611** | 0.5520 | **0.5768** | 6.23 -> 1.52 |
| **Deformable** | caninv | **0.4844** | 0.4272 | **0.4385** | 6.20 -> 1.93 |

Chance is 0.00198 (506 classes) and 0.00202 (494), so every run is 170-290x chance within a few epochs. **Read best-val against final-test as different epochs, not as a generalization gap** -- final val and final test agree within a point everywhere, which is the caveat **The model registry** states for every row in this file.

The `offset_l2_target` correction, same configs, same seed, nothing else changed:

| target | offset norm after joint | bioscan val / test | caninv val / test |
|---|---|---|---|
| `raw` (parts collapse to one centre) | 19.799 -> **0.15** | 0.5405 / 0.4881 | 0.4205 / 0.3519 |
| **`deviation`** | **0.000 -> 0.007-0.02** | **0.5611 / 0.5768** | **0.4844 / 0.4385** |

**+8.9 and +8.7 test points**, with train CE falling further too (2.55 -> 1.52 and 3.11 -> 1.93). Under `deviation` the term reads exactly 0.0000 through warm and warm_pre_offset, which is the check that the offsets really are frozen in those phases, then settles around 0.01 -- the parts deform slightly off the rigid grid instead of piling onto its centre.

Two behaviours in the logs that are correct and look alarming:

- **The orthogonality terms spike at exactly the push epochs** (TesNet: 0.70 -> 588 at the epoch-6 push). Push replaces prototypes with real latent patches, which are not orthogonal to each other. It recovers over the following epochs.
- **Both regularizers freeze during last-only**, reading identical values for the final epochs, because the prototypes no longer move. A constant there is the expected signature, not a stuck run.

### ProtoTree (`setup/sweep/prototree_resnet<N>_<dataset>.yml`)

- Sweep metric: `postpush_val.hard_balanced_accuracy`; convergence and abandon both key off `val.hard_balanced_accuracy`. **Always report hard-routed balanced accuracy** for ProtoTree — soft numbers are not comparable and are not what the model is for.
- `k_for_topk` is the decisive knob. All thirteen early manual runs used `k=1` and plateaued at 0.666; sweeping `{1, 3, 5}` is what broke past it.
- **`k=1` has never won a sweep and should come out of the search.** It is kept in `{1, 3, 5}` for the historical reason above, but pooled over all 63 trials of the five narrow bioscan sweeps (`sqhsmpo5`, `lncyvzgf`, `7zg2m7o5`, `i7h4i6n1`, `7qearxdp`), peak `val.hard_balanced_accuracy` by k is **k=1: n=11, mean 0.7160, best 0.7654; k=3: n=17, mean 0.7414, best 0.7766; k=5: n=35, mean 0.7464, best 0.7759.** k=1 is the worst arm in every one of the four sweeps that sampled it; k=3 and k=5 are indistinguishable and both should stay. It consumed 17% of narrow trials and **25% of the wide sweeps'** much scarcer ones. Searching `{3, 5}` buys roughly a fifth more trials for nothing.
- **Orthogonality's optimum is interior, so widening its range is not a lever.** Over the same 63 trials the best trial per sweep sat at 0.16 / 0.21 / 1.10 / 0.89 / 0.24 against a search range of 0.05-1.5 -- scattered through the middle, with no accumulation at the ceiling, and Spearman against score weak and inconsistent (+0.36, +0.10, +0.35, +0.24, -0.09). So the ConvNeXt edge-clustering rule does **not** fire here, and the very high values the wide trials chose (46, 839) are best read as the price of keeping 1023 prototypes apart in a larger latent, not as a benefit that the narrow range was cutting off. Checked specifically because the wide sweeps made it look like a missed lever; it is not.
- Backbone quality dominates everything else: the same recipe scored 0.5542 on a resnet18 trunk and 0.7062 on resnet50.
- Pinned: `warm_epochs: 15`, `joint_epochs: 60`, `depth: 10`.
- Per-dataset architecture — bioscan `proto_channels: 0` + 1 add-on layer, caninv `proto_channels: 128` + 2. Do not carry a caninv tuning result over to bioscan (orthogonality range, `proto_channels`, add-on layers and depth have each had to be un-generalised once).
- Batch 128 for r18/34/50, 64 for r101/152; `backbone_override.layers` is `layer4.1` for r18/34 and `layer4.2` otherwise.
- `push.every: 2` and `push.visualize_every: 10`. Pushing is evaluation-only — training continues from the unpushed prototypes.
- `log.abandon` at epoch 14 below 0.20 (raised from 0.08, which almost never fired).
- **ProtoTree is kernel-launch-bound, not compute-bound** — `tree_forward` makes 2047 Python module calls per batch. Raising the batch 32→128 gave 1.77× on train; with `push.every: 2` bioscan went 13.4 → ~7.5 min/epoch. Budget `--trialtime` from the *slowest* configuration, not the average: 9 h guillotined bioscan r18 at epoch 42/75, and 12 h killed all six bioscan r152 trials around epoch 60/76 with no test numbers at all.
- `F.nll_loss` reduces by **mean**, unlike the resnet CE. A larger batch does not call for a smaller lr; it means fewer updates per epoch, so if anything widen the range upward.

### VGG / DenseNet / ConvNeXt (`setup/sweep/{vgg*,densenet*,convnext*}_<dataset>.yml`)

Nine more classifier backbones alongside the five resnets, chosen to sit near resnet50's 23.5 M-parameter trunk: `vgg13_bn`/`vgg16_bn`/`vgg19_bn`, `densenet121`/`densenet161`/`densenet201`, `convnext_tiny`/`convnext_small`/ `convnext_base`. Same sweep metric (`val.balanced_accuracy`), same batch 64, same augmentation search as the resnets, so the families compare directly.

- **VGG uses the `_bn` variants.** The classifier sweep fine-tunes the whole trunk at lr up to 3e-3 under sum-reduced CE; plain VGG is unstable there.
- **ConvNeXt uses AdamW, not SGD.** Its spec drops `momentum` from the search (AdamW never reads it) and uses decoupled-decay-scale `weight_decay` (`0 .. 0.3`), not the SGD grid.
- **The first ConvNeXt lr range, `1e-7 .. 2e-5`, was too low.** It was derived, not measured -- a mean-reduced fine-tuning rate divided by batch 64 -- and the first sweeps put the optimum hard against the ceiling: convnext_small_bioscan1m peaked at lr 1.84e-5 and convnext_tiny_bioscan1m at 1.80e-5, both against a 2.0e-5 bound, with accuracy rising monotonically all the way up. Derive a bound if you must, but treat the first sweep as the measurement and widen it once the best trials cluster at an edge.
- **Batch stays 64 for all nine** so one lr range stays meaningful. Peak training memory at batch 64, as **live tensors** (`torch.cuda.max_memory_allocated`): VGG 7.4-8.6 GB, densenet121 7.9, densenet201 12.4, densenet161 ~14.7, convnext_tiny 6.8, convnext_small 10.8, convnext_base 14.3. These were measured on **mbarch, not on an A5000** -- see **Batch sizes**, which reproduces all of them to 0.1 GB on that card and gives the larger figure that actually decides whether a run fits.
- `diagnose.every` is 50, not the bioscan resnet configs' 1. Diagnostics do not affect training or the sweep metric, and dumping weights/gradients/samples every epoch across 18 sweeps is pure overhead.
- **ViT is deliberately absent.** Self-attention has no honest `conv_info()` -- after layer 1 every token sees the whole image -- so ProtoPNet's receptive field for visualization would be a fiction; its 14×14 token grid also quadruples the downstream prototype cost; and torchvision has no ViT-S, so a size-matched variant needs `timm`.

Do not port ConvNeXt from `protopnext-image-genetic`. Its `create_convnext()` builds `convnext_base` whatever variant it is asked for, then loads through the private `_load_from_state_dict(ckpt, "", {}, True, [], [], [])` with empty missing/unexpected/error lists, so every key mismatch is discarded silently: asking it for `convnext_small` returns a base model with partly random weights and no complaint. `src/model/convnext.py` builds on torchvision instead.
