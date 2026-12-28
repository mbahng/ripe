---
name: add-backbone
description: >-
  Add a new trunk architecture to this repo's ProtoPNet or ProtoTree sweep families, or stage a swept classifier checkpoint as a reusable backbone under saved/backbones/. Use when the user asks to add, port, support, or try a new backbone or architecture (convnext, efficientnet, a timm model, another densenet or vgg variant), to stage or restage a backbone, to check that backbones load correctly or consistently, to audit saved/backbones/, or asks what a new architecture needs before it can be swept. Not for launching the resulting sweep (use launch-sweep), not for validating an existing spec alone (use check-sweep-spec), and not for debugging a model that already trains (use debug).
---

# Adding a trunk architecture

A new architecture touches four places and each has a trap that fails silently rather than loudly. Work in this order; the two scripts make most of it mechanical.

| script | checks |
|---|---|
| `scripts/stage_backbone.py` | copies a swept checkpoint to `saved/backbones/<dataset>_<arch>/` with provenance, then verifies it loads |
| `scripts/audit_backbones.py` | walks every staged backbone and loads it through both models |

## Procedure

- [ ] 1. **The trunk comes from a plain classifier sweep on the same data,** never from elsewhere and never extracted from a trained ProtoTree — prototypes trained fresh over an extracted trunk never learn (NLL flat at `ln(506)` for 14 epochs). If no classifier sweep exists for this architecture, that sweep is the prerequisite.
- [ ] 2. **Stage the winner.** Only this script should write `source.json`; writing it by hand let three different schemas into `saved/backbones/`.
      ```bash
      python scripts/stage_backbone.py --sweep <id> --trial <id> --epoch 0045 \
        --dataset bioscan1m --arch densenet161
      ```
      It copies rather than symlinks, because sweep dirs get pruned — the original geneticcnn sweep dir is already gone, and only `source.json` records where that trunk came from.
- [ ] 3. **Add the architecture to both model constructors** if it isn't there: the `match backbone:` blocks in `src/model/protopnet.py` and `src/model/prototree.py`. The trunk class must expose `out_channels`, and ProtoPNet additionally needs `conv_info()`.
- [ ] 4. **Write the base config** by copying the nearest sibling in `setup/cfg/{protopnet,prototree}/`, then change exactly four things: `run.model.backbone`, `run.model.backbone_checkpoint`, the pinned augmentation, and — for ProtoTree — `backbone_override.layers` and the batch size. See **Gotchas**; three of those four have bitten.
- [ ] 5. **Write the sweep spec** by copying the sibling spec and renaming. Keep the search space identical so the families compare directly.
- [ ] 6. **Pre-flight before spending an allocation.** All three are cheap:
      ```bash
      python scripts/audit_backbones.py                                   # it loads, in both models
      uv run .claude/skills/check-sweep-spec/scripts/check_sweep_spec.py setup/sweep/<new>.yml
      ```
      Then construct the real config and run one forward pass, which is what catches a trunk whose feature map or width is not what the config assumes.
- [ ] 7. **Launch** with `launch-sweep`.

## Gotchas

- **`backbone_override.layers` matches trunk submodules by substring.** ProtoTree thaws the last block during warm-up; a resnet name like `layer4.1` matches *nothing* on a densenet or vgg, so instead of thawing one block it freezes the whole trunk, with no error. Confirm the count before launching:
  ```python
  sum(1 for k, _ in model.backbone.named_parameters() if any(s in k for s in layers))
  ```
  Known-good: `layer4.1` for resnet18/34, `layer4.2` for the deeper resnets, `features.denseblock4.denselayer24` + `features.norm5` for densenet161 (8 tensors), `features.40`/`features.41` for vgg16_bn (4 tensors).
- **Never size a trunk by scanning for its last `nn.Conv2d`.** Right for a resnet, wrong for a densenet, whose final conv emits `growth_rate` (32) channels while the block it sits in outputs the concatenation of everything before it. Ask `out_channels`: resnet18/34 and vgg16_bn 512, resnet50+ 2048, densenet161 2208, geneticcnn 64.
- **The classifier head is dropped by prefix on load** (`HEAD_PREFIXES` in `src/model/protopnet.py`), because the trunk is built with `num_classes=0` and `strict=True` would reject it. A trunk whose head is named something else needs adding there — `GeneticCNN2D` calls its head `fc1`, and until that was added it was the one trunk in the repo staged by hand instead of loading directly.
- **ProtoPNet needs `conv_info()`,** and it must be honest. This is why **ViT is deliberately absent**: after layer 1 every token sees the whole image, so the receptive field a prototype visualisation draws would be fiction.
- **Batch size is bounded by measured memory, not guessed.** On an A5000's 24 GB at batch 64 with the trunk training: VGG 7.4–8.6 GB, densenet121 7.9, densenet201 12.4, densenet161 ~14.7, convnext_tiny 6.8, convnext_small 10.8, convnext_base 14.3. ProtoTree runs batch 128 for resnet18/34/50 but **64** for resnet101/152 and for every wide trunk above.
- **ProtoPNet augmentation is pinned to the backbone's own winning classifier run,** not swept and not copied from a sibling, so fine-tuning sees the distribution the trunk was trained on. Read it from the staged `cfg.yml`.
- **ConvNeXt uses AdamW, not SGD** — its spec drops `momentum` (AdamW never reads it) and uses decoupled-decay-scale `weight_decay` (`0 .. 0.3`). Do not port ConvNeXt from `protopnext-image-genetic`: its `create_convnext()` builds `convnext_base` whatever variant it is asked for and loads through a private `_load_from_state_dict` with empty error lists, so every key mismatch is discarded in silence.
- **geneticcnn carries the barcode length in `img_size`,** not a square side, in both models — its input is `(4, 1, length)`. `push_visualize_every` must be 0, because `_displayable` denormalises with 3-channel ImageNet statistics and crashes on a 4-channel tensor.
