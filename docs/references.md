# Reference material

The PDFs these describe are gitignored — they are large (9–85 MB, 116 MB together) and two of them are published elsewhere — but they are cited by name throughout `CLAUDE.md`, so this file records what is in each and what we took from it. Keep the PDFs in the repo root; this file is the index.

## `Multimodal_ProtoTree.pdf` — the paper this repo implements

**"What You See is (Usually) What You Get: Multimodal Prototype Networks that Abstain from Expensive Modalities."** Bahng, Berens, Chen, Donnelly, Chen (Maine), Rudin. 19 pages. **Muchang is co-first author**, so its claims are ours to defend, not just to cite.

Extends ProtoPNets to the multimodal, cost-aware setting for species identification: genetic barcodes classify far better than images but are expensive and often require capturing or killing the specimen, so the model should use image alone whenever image alone suffices. Prototypes from each modality are ensembled with a weight that says how much a prediction leans on each.

The two methods are the two things `train_alp.py` and `train_cal.py` implement:

- **ALP** (Abstention Learning ProtoTree): one fused ProtoTree whose every internal node routes on `σ(m_n)·s_n^(G) + (1 − σ(m_n))·s_n^(I)`. `σ(m)` weights **genetic** here. §3.2 and the `ℓ_total` equation.
- **CAL** (Conformal Abstention Learning): class-wise logit ensemble of two ProtoPNets plus split conformal prediction on a learned genetic-logit predictor, to decide per sample whether genetics could flip the answer. `σ(m_j)` weights **image** — the opposite convention, in the same paper. §3.1.

Everything we verified, contradicted or fixed against it is under **Multimodal (ALP)** and **CAL** in `.claude/docs/multimodal-alp.md` and `.claude/docs/cal.md`, including the two terms whose published equations and Table 10 ranges point opposite ways (`ℓ_var`, `ℓ_routing`), the `m_n = τ … m_n = τ` typo in the threshold rule, and two paper claims the reference code does not support (the split file is not a 60/20/20 re-split; the test set is 4478 samples, not 8,200). **Read `CLAUDE.md` before the paper** — the paper is the specification, but the deltas are where the work is.

## `2406.14675v1.pdf` — ProtoPNeXt

**"This Looks Better than That: Better Interpretable Models with ProtoPNeXt."** Willard, Moffett, Mokel, Donnelly, Guo, Yang, Kim, Barnett, Rudin (Duke). 21 pages, arXiv:2406.14675v1, June 2024. The framework `../protopnext-image-genetic` descends from, so it is the closest thing to an upstream for the reference code.

Its thesis is that prototypical-part models are hard to train and hypersensitive to hyperparameters, which obscures which published ideas actually help. It builds one framework in which components can be swapped, then searches them.

Four things in it that bear on this repo:

- **Cosine similarity beats Euclidean distance**, and that plus Bayesian tuning alone reaches state of the art on uncropped CUB-200 — deformable prototypes were not needed for the accuracy win. **We already do this**: `ProtoPNet.distances` is `1 − cos` over L2-normalised patches and prototypes, and ProtoTree routes on `relu(cos(x, p))`. Recorded so nobody proposes it again as an improvement.
- **Prototype-aware early stopping.** Projection decouples prototypes from their source images and *degrades* accuracy for a while, so ordinary patience on a validation metric stops a prototype model too early. They count patience in **projection epochs** (theirs is 3), not plain epochs. Ours counts plain epochs, which is why `CLAUDE.md` had to raise `convergence.patience` to 25 so a push dip would not read as a plateau — their formulation is the cleaner fix and is **not implemented here**.
- **Prototype sparsity**, a new interpretability metric: `(K + K·H'W') / (P + P·H_P·W_P/H'W')`, in [0, 1], 1 when a model has one prototype image and one prototypical part per class. They jointly optimise it with accuracy and get far better semantics for between +1.3% and −1.5% accuracy. We optimise accuracy alone.
- **Their setup matches ours closely enough to compare**: DenseNet-121/161, ResNet-34/50, VGG-16/19, Bayesian tuning, a single RTX A5000, 3 calendar days per construction. Their ResNet-50 is iNaturalist-pretrained, ours is swept from ImageNet on our own data.

## `supp_this_looks_like_that.pdf` — ProtoPNet supplementary

**"This Looks Like That: Deep Learning for Interpretable Image Recognition" (Supplementary Material).** Chen, Li, Tao, Barnett, Su, Rudin. 25 pages. The supplement to the original ProtoPNet paper, not the paper itself.

Mostly §S1, the proof of **Theorem 2.1**: the bound on how much accuracy the projection step can cost. For a correctly classified input, if each prototype's nearest latent patch is unchanged by projection and the projection moves each prototype by at most some amount, the prediction is preserved. This is the theoretical justification for pushing at all — the step that `push.every` controls and that `project_prototypes` applies at the end of an ALP run.

Worth having when arguing that a push is safe; not needed for day-to-day work.

## `../protopnext-image-genetic` — what we ported out of it, and when

The reference implementation ProtoPNeXt descends from. `.claude/docs/multimodal-alp.md` and `.claude/docs/cal.md` record the audits of its ALP and CAL code; this section records the *ports*: which of its model families now exist here, from which files, at which commit, and how the equivalence was established.

Every port follows the `port-protopnet-model` skill, so each one has a committed check that runs the reference's own modules side by side with ours. The reference's leaf modules (`activations`, `losses`, `prototype_layers`, `embedding`, `prediction_heads`) import directly in this repo's `.venv` with the checkout on `sys.path`; `protopnet.models.*` and `protopnet.train.*` do not, because they pull in `torchmetrics`. That is why every comparison is at component granularity and stops at the latent map — the trunk is the same torchvision code on both sides, so including it would test torchvision.

| family | ported from (commit `6a08b99`) | here | check |
|---|---|---|---|
| **TesNet** | `train_tesnet.py`, `models/vanilla_protopnet.py`, `losses.{OrthogonalityLoss,GrassmannianOrthogonalityLoss}` | `src/model/tesnet.py`, `src/trainer/tesnet.py` | `scripts/check_tesnet_equivalence.py` |
| **Deformable ProtoPNet** | `train_deformable.py`, `models/deformable_protopnet.py`, `prototype_layers.DeformablePrototypeLayer`, `activations.ConvolutionalSharedOffsetPred`, `losses.OffsetL2Cost` | `src/model/deformable.py`, `src/trainer/deformable.py` | `scripts/check_deformable_equivalence.py` |

Both were ported on 2026-12-28. Both checks compare the whole forward pass — add-on output, prototype activations and logits — against the reference stack with weights copied across, and both come out at or below float noise (logits `0.0` for TesNet, `1.2e-7` for deformable). Both were verified to *fail* when a deviation is reintroduced.

**Which defaults a ported number came from.** Every reference entrypoint declares each hyperparameter twice, as a `@click.option` and as a signature default, and they disagree; click wins for a CLI run and the signature wins for the `run(**params)` path the reference's own sweep drivers use. `.claude/skills/port-protopnet-model/scripts/reference_defaults.py` resolves this per entrypoint. The conflict counts at `6a08b99` are TesNet 3, ST-ProtoPNet 5, Deformable 5, ProtoTree 7, multi-ProtoTree 8. Both ports here take the **signature** path, which is the one the published numbers came through, except for `num_addon_layers` on deformable (CLI 1 rather than signature 0, because 0 removes the sigmoid and leaves the latent map unbounded) — recorded in each config next to the value.

**Three reference defects found by the checks**, all reproduced-or-refused deliberately rather than silently inherited; details in `.claude/docs/family-specifics.md` under **TesNet and Deformable ProtoPNet**.

**Still unported:** ST-ProtoPNet (`train_support_trivial.py`, `models/st_protopnet.py`) — two prototype banks over a shared trunk, plus `ClosenessLoss` and `DiscriminationLoss`. `.claude/skills/port-protopnet-model/references/families.md` costs it out.

## `gate_experiment.py` — the learned-deferral-gate probe

Not a driver, a one-off probe, kept because its **negative result is load-bearing**. It fits a small gate on richer per-sample state than a single confidence scalar — which leaf a sample reaches and that leaf's *known* validation accuracy, the routing margins along its path, and the usual posterior summaries — trained on val, evaluated on test.

The result, recorded under **Per-sample deferral** in `.claude/docs/multimodal-alp.md`: logistic regression and gradient boosting over those features all **match plain `maxprob` and are worse at a 50% query rate**. With the oracle at 0.9687 at a 20% query rate against 0.8895 achieved, ~7.8 points sit in the deferral decision, and nothing in the image tree's internal state reaches them — its errors are confidently wrong. The ProtoPNet study reproduced this independently: a 64-unit MLP over the full 2530-dim prototype activation vector came out 1.5 points *worse* than maxprob.

Keep it as the evidence that this avenue was tried properly, not waved away.
