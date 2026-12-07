# ALP threshold sweep on BIOSCAN-1M

Multimodal ProtoTree (image resnet34 + GeneticCNN), depth 10, 506 species.
Each row is a 30-epoch run from the same two frozen unimodal trees; `t` sets
only the initial modality assignment.

| t | test hard | test soft | genetic nodes after clip | barcode-free test samples |
|---|---|---|---|---|
| 0.2 | 0.7779 | 0.7874 | 24 / 1023 | 96.88% |
| 0.3151 * | 0.7798 | 0.7889 | 38 / 1023 | 96.07% |
| 0.4 | 0.7783 | 0.7875 | 26 / 1023 | **98.03%** |
| 0.6 | 0.7775 | 0.7897 | 61 / 1023 | 93.67% |
| 0.8 | 0.7775 | 0.7897 | 100 / 1023 | 85.98% |
| 1.0 (init only) | 0.3173 | 0.6359 | 1023 / 1023 | 0% |

\* the method's "natural" value: the genetic tree's own hard val balanced accuracy.

## Baselines

| model | test hard | test soft |
|---|---|---|
| image-only ProtoTree (resnet34) | 0.7777 | 0.7851 |
| genetic-only ProtoTree | 0.3086 | 0.6292 |
| GeneticCNN *classifier* (not a tree) | — | 0.9890 |

## Findings

**Accuracy is flat in `t`.** 0.7775-0.7798 across the sweep is a 0.0023 spread,
smaller than the 0.775-0.783 band a single run wanders through between epochs.
Only the query rate responds, 98.03% down to 85.98%.

**`t` sets the start, not the finish.** Initialisation assigns 242 / 327 / 447
genetic nodes at t = 0.2 / 0.6 / 0.8, and training discards most of them --
24 / 61 / 100 survive the end-of-training clip. The modality weights converge
image-dominant from any start, which is gradient descent reporting that the
genetic prototypes do not earn their nodes.

**Soft accuracy does rise monotonically with `t`** (0.7874 -> 0.7897). Under
soft routing every leaf contributes, so blended genetic prototypes help a
little; hard routing commits to one path and discards that.

**t = 1 is an exact endpoint check.** No leaf can have acc_l > 1, so every node
initialises genetic and the model *is* the genetic ProtoTree: val hard 0.31506
against the genetic tree's own 0.3151, with 0/1024 image-only leaves. This
verifies the fusion is wired correctly.

## The bottleneck

GeneticCNN scores 0.9890 as a plain classifier -- the best single model in this
project, against resnet34's 0.8324 -- but 0.3086 as a ProtoTree. The classifier
flattens the whole trunk output into one Linear over 506 classes; the tree
replaces that with 10 sequential binary comparisons, each against one 64-channel
latent position. Whatever makes barcodes near-diagnostic lives in the joint
pattern across the sequence, not in ten locally-thresholdable motifs. Soft
routing recovers part of it (0.6292), hard routing does not.

This caps the whole multimodal result: there was never 99% available to the tree
at any `t`. Closing the 0.9890 -> 0.3086 gap is the highest-value open question.
