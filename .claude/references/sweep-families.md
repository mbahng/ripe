# Sweep specifics for the prototype-model families

This branch's model-family details for the generic sweep skills (`launch-sweep`, `watch-sweeps`, `dry-run`, `clean-runs`) and the `check-sweep-spec` agent. Those live identically on `main`; everything here exists only on this branch. Each section belongs to one of them, which reads it when the section's situation comes up.

## launch-sweep

- **Checkpoint sizes.** A ProtoPNet trial with per-epoch optimizer checkpoints is ~19 GB versus ~0.3 GB without; a ProtoTree model is ~120 MB an epoch and its optimizer triple is 3× that. Five ProtoPNet sweeps with optimizer checkpoints is ~2.4 TB.
- **Trial-time casualties, the reason `--trialtime` comes from the slowest config.** 9 h cut bioscan resnet18 ProtoTree off at epoch 42/75, and 12 h killed all six bioscan resnet152 ProtoTree trials around epoch 60/76 with no test numbers. On the 2026-12-21 batch the densenet161 and vgg16_bn ProtoTrees ran 547 batches at batch 64 against resnet34's 274 at 128, ~2.2× the per-epoch cost: 12 h for `pt_v16` was right (six of seven trials finished all 76 epochs at ~11.8 h), while 18 h for `pt_d161` bought 6 trials where resnet34 got 16.
- **Verifying a launch:** each pane should also show `Loaded <N> backbone tensors` for a family that starts from a staged trunk.
- **Example manifest** from this branch, `setup/batch/frontier8.tsv`:
  ```
  # session  spec                                             trialtime
  pt_r34     setup/sweep/prototree_resnet34_bioscan1m.yml      12
  pt_d161    setup/sweep/prototree_densenet161_bioscan1m.yml   18
  ```

## watch-sweeps

- **ProtoTree is scored by hard-routed balanced accuracy only;** soft numbers are not comparable. The sweep metric is `postpush_val.hard_balanced_accuracy` while convergence and abandon key off `val.hard_balanced_accuracy`. A `-` under `BEST` for a `postpush_*` metric only means no push epoch has happened yet.
- **An abandon wave can be the search range:** on resnet152 ProtoPNet every survivor had `joint.backbone.lr` ≤ 1.33e-5 and every abandoned trial 1.84e-5–4.97e-5.
- **`nll` pinned at 6.2266 = ln(506)** is the never-learned signature for a 506-class model; a healthy image ProtoTree is under 6 by epoch 1. The genetic tree legitimately sits there for 10+ epochs, so don't apply the test to it.
- **`cluster` reaching 1.0 within a few epochs is normal**, not prototype collapse: the tree that reached 0.8916 hit 0.9989 by epoch 3.
- **`analysis/filter.py` in the protopnext reference repo reports a variable named `balanced_accuracy` that is plain accuracy.** Check which code produced a figure before comparing it with sklearn's balanced accuracy.

## dry-run

- **Phase overrides.** `cheapen()` sets `run.warm_epochs` and `run.warm_pre_offset_epochs` to 1, `run.joint_epochs` to at least 2, and `run.last_only_epochs` to 0, and forces `push_every: 2` with visualisation off. `push_every` must be 2, not 1: `ProtoPNetTrainer.run` spends a joint epoch on a push *instead of* training, so `push_every: 1` turned every joint epoch into a push and the family measured only its warm phase, understating peak VRAM 4.7× (resnet50 at batch 64: 1.5 GB reported, 7.0 GB real). A ProtoPNet-family dry run should report 4+ epochs.
- **Never visualise a push:** `_displayable` denormalises with 3-channel ImageNet statistics and crashes on a 4-channel DNA tensor.
- **Measured on mbarch:**

  | config | batch | peak | |
  |---|---|---|---|
  | ProtoTree resnet34 | 32 / 64 / 128 | 2.12 / 3.30 / 6.75 GB | fit `0.39 GB + 50.3 MiB/sample` |
  | ProtoTree densenet161 | 32 | 8.9 GB | fits |
  | ProtoTree densenet161 | **64** (the cluster's batch) | **14.88 GB** | **OOM here, fine on an A5000** |

  vgg13_bn reads 6.3 / 12.0 / 15.0 GB at batch 32 / 64 / 128 and really does train at 128, where its own 32-to-64 slope predicts 23 GB: the 15.0 is the card. `torch.cuda.max_memory_allocated` runs 1 GB below nvidia-smi on a resnet and 5 GB below on a VGG; `.claude/docs/batch-sizes.md` has both columns.
- **The staged backbone has to be on this machine.** `saved/backbones/` differs between mbarch and the cluster; a missing trunk fails at startup with `FileNotFoundError: saved/backbones/<dataset>_<arch>/model.pt` in 7 s. Fetch it (`scp dcc-cs-01:xt/ripe/saved/backbones/<name>/model.pt …`, one file per call), point `backbone_checkpoint` at one that is here, or pass `--random-trunk` for a memory-only measurement.
- **Near-chance readings are expected:** at 2% of the data, `hard_balanced_accuracy` 0.0 and `nll` 6.2266 are normal, not the never-learned signature.

## clean-runs

- **Ranking:** ProtoTree sweeps rank by `postpush_val.hard_balanced_accuracy` and the rest by `val.balanced_accuracy`. `postpush_val.*` exists only on push epochs, so a trial's rank comes from the push epochs alone.
- **Named runs cited throughout `.claude/docs/`** (`alpK_t0.9_reg`, `gpt_bio_I_1024`, `prototree_img_r34_d11`, …) must never be pruned.
- **Staged backbones:** staging copies rather than symlinks, so the artifact survives regardless, but keeping the source epoch named in `source.json` is what lets a staged score be re-derived.
- **Five legacy trunks under `saved/backbones/resnet*_506` are unreferenced** and their source trials are already pruned. They are not sweep output and the script won't touch them; deleting them is a separate, explicit decision.

## check-sweep-spec

- **Suppressed known-good paths on this branch:** `run.convergence.*` and `run.push_visualize_every` (read by the ProtoPNet trainers with defaults), alongside `log.abandon.*`.
- **Trunk memory on an A5000's 24 GB at batch 64:** VGG 7.4–8.6 GB, densenet121 7.9, densenet201 12.4, densenet161 ~14.7, convnext_tiny 6.8, convnext_small 10.8, convnext_base 14.3. ProtoTree runs batch 128 for resnet18/34/50 and 64 for resnet101/152 and for any of the wide trunks above; doubling densenet161 overruns the card.
- **ProtoTree's `backbone_override.layers` matches trunk submodules by substring.** A resnet name like `layer4.1` matches nothing on a densenet or vgg and silently freezes the whole trunk through warm-up. The analogues are `features.denseblock4.denselayer24` + `features.norm5` for densenet161 and `features.40` / `features.41` for vgg16_bn. The script errors on resnet names with a non-resnet backbone; for a new trunk, construct the model and count the matches.
- **Coupled fields:** `run.dataset.shape` must agree with `model.img_size`, and `prototype_shape[0]` must be a multiple of `num_classes`; `rank` / `min_samples` change the class count both encode. The script covers the first two.
- **The `proto_channels: 0` sentinel** means D = `backbone.out_channels`: 512 for resnet34, 2048 for resnet50, 2208 for densenet161. A `{512, 1024, 2048}` grid pasted across three wide-ProtoTree specs widened resnet34 by 2–4×, reproduced resnet50's control at its top value, and narrowed densenet161 at every value, so two of three 72 h allocations couldn't test their hypothesis.
- **An edge-of-range example:** ConvNeXt's first `1e-7 .. 2e-5` lr range put two sweeps' optima at 1.80e-5 and 1.84e-5, rising to the ceiling.
