# Batch sizes and memory

Measured peak VRAM per trunk, batch size and family, and the batch sizes chosen from them.

## Batch sizes

Every batch size in `setup/cfg/` measured against what the hardware actually allows, on mbarch (RTX 5070 Ti, 15.4 GB usable after the desktop), one `scripts/dry_run.py --random-trunk` per point. Read the two paragraphs below before reading the table: both of them changed what the numbers mean.

### The measurements

`cfg` is what `setup/cfg/` configures today. Datasets are collapsed: bioscan1m and caninv agree within 0.5 GB everywhere except classifier resnet152 (0.9). `MiB/sample` is the slope through the two smallest uncensored points.

| family | trunk | cfg | measured peak, nvidia-smi (GB) | MiB/sample | fits 15.4 | fits 23.6 |
|---|---|---|---|---|---|---|
| classifier | convnext_base | 64 | 32: 9.6, 64: 15.0 OOM | - | ? | ? |
| classifier | convnext_small | 64 | 32: 7.1, 64: 12.8, 128: 14.9 OOM | 182 | 64 | 112 |
| classifier | convnext_tiny | 64 | 32: 4.7, 64: 7.8, 128: 14.8 | 99 | 128 | 200 |
| classifier | densenet121 | 64 | 32: 4.8, 64: 9.1, 128: 15.0 OOM | 138 | 96 | 152 |
| classifier | densenet161 | 64 | 32: 8.5, 64: 15.0 OOM | - | ? | ? |
| classifier | densenet201 | 64 | 32: 7.3, 64: 13.9, 128: 14.9 OOM | 211 | 64 | 96 |
| classifier | geneticcnn | 64 | 128: 0.4, 256: 0.5, 512: 0.6 | ~0 | >512 | >512 |
| classifier | resnet101 | 64 | 32: 5.1, 64: 10.0, 128: 15.0 OOM | 157 | 88 | 136 |
| classifier | resnet152 | 48 | 32: 6.8, 64: 13.7, 128: 15.0 OOM | 221 | 64 | 96 |
| classifier | resnet18 | 64 | 32: 1.6, 64: 2.4, 128: 4.8 | 26 | >512 | >512 |
| classifier | resnet34 | 64 | 32: 2.0, 64: 3.1, 128: 6.2 | 35 | 384 | >512 |
| classifier | resnet50 | 64 | 32: 3.7, 64: 6.8, 128: 12.8 | 99 | 136 | 208 |
| classifier | vgg13_bn | 64 | 32: 6.3, 64: 12.0, 128: 15.0 | 182 | 72 | 112 |
| classifier | vgg16_bn | 64 | 32: 6.5, 64: 12.9, 128: 14.8 OOM | 205 | 64 | 104 |
| classifier | vgg19_bn | 64 | 32: 7.0, 64: 13.3, 128: 14.8 OOM | 202 | 64 | 104 |
| protopnet | densenet161 | 32 | 16: 4.7, 32: 8.7, 64: 15.0 OOM | 256 | 48 | 80 |
| protopnet | geneticcnn | 64 | 16: 0.4, 32: 0.4, 64: 0.5 | ~0 | >512 | >512 |
| protopnet | resnet101 | 16 | 16: 3.2, 32: 5.2, 64: 9.8 | 128 | 104 | 160 |
| protopnet | resnet152 | 8 | 16: 4.2, 32: 7.0, 64: 13.2 | 179 | 72 | 112 |
| protopnet | resnet18 | 16 | 16: 1.0, 32: 1.6, 64: 2.4 | 38 | 360 | >512 |
| protopnet | resnet34 | 32 | 16: 1.3, 32: 2.0, 64: 3.1 | 45 | 304 | 472 |
| protopnet | resnet50 | 32 | 16: 2.3, 32: 3.8, 64: 7.0 | 96 | 136 | 216 |
| protopnet | vgg16_bn | 32 | 16: 3.6, 32: 6.6, 64: 12.6 | 192 | 72 | 104 |
| tesnet | resnet50 | 32 | 16: 2.3, 32: 3.8, 64: 7.0 | 96 | 136 | 216 |
| deformable | resnet50 | 32 | 16: 2.4, 32: 3.8, 64: 7.1 | 90 | 144 | 232 |
| prototree | densenet161 | 64 | 32: 9.2, 64: 15.0 OOM | - | ? | ? |
| prototree | geneticcnn | 128 | 128: 1.5, 256: 2.6, 512: 4.8 | 9 | >512 | >512 |
| prototree | resnet101 | 64 | 32: 6.0, 64: 10.8, 128: 15.0 OOM | 154 | 80 | 128 |
| prototree | resnet152 | 64 | 32: 7.7, 64: 14.9, 128: 15.0 OOM | - | ? | ? |
| prototree | resnet18 | 128 | 32: 1.9, 64: 3.0, 128: 6.0 | 35 | 384 | >512 |
| prototree | resnet34 | 128 | 32: 2.5, 64: 3.7, 128: 7.3 | 38 | 336 | >512 |
| prototree | resnet50 | 128 | 32: 4.4, 64: 7.9, 128: 14.7 | 112 | 120 | 184 |
| prototree | vgg16_bn | 64 | 32: 7.2, 64: 13.3, 128: 14.8 OOM | 195 | 64 | 104 |

**`fits 23.6` is a projection, not a measurement**, and rests on two assumptions this card cannot test: that the curve stays linear above 15.4 GB, and that an A5000 carries the same allocator overhead. Treat it as a starting point for a dry run on the node, not as a budget. A `?` means fewer than two uncensored points -- the trunk OOMs at the second rung here, so there is no slope.

Points at 14.7-15.0 GB are **capacity-limited, not demand-limited**: the allocator compresses and cuDNN picks frugal algorithms as the card fills, so the curve bends. vgg13_bn reads 6.3 / 12.0 / 15.0 at 32 / 64 / 128 and genuinely trains at 128, where the 32-to-64 slope predicts 23 GB. That is why the slope column uses only the two smallest clean points, and why a ceiling-pinned reading must never be extrapolated from.

### Memory is set by the trunk and the batch; the prototype head is free

At batch 64, every family on one trunk lands within a gigabyte:

| trunk | classifier | ProtoPNet | ProtoTree |
|---|---|---|---|
| resnet18 | 2.4 | 2.4 | 3.0 |
| resnet34 | 3.1 | 3.1 | 3.7 |
| resnet50 | 6.8 | 7.0 | 7.9 |
| resnet101 | 10.0 | 9.8 | 10.8 |
| resnet152 | 13.7 | 13.2 | 14.9 |
| vgg16_bn | 12.9 | 12.6 | 13.3 |
| densenet161 (b=32) | 8.5 | 8.7 | 9.2 |

ProtoPNet costs what the bare classifier costs; ProtoTree adds 0.4-1.2 GB for the 1023-prototype routing layer. **TesNet and Deformable are indistinguishable from ProtoPNet** -- 7.0 / 7.0 / 7.1 GB on resnet50 at batch 64 -- so neither family needs its own memory budget, and the 2x2 parts and the offset predictor cost nothing measurable. So a new config's batch can be read off its trunk's row; only a new *trunk* needs measuring.

### The ProtoPNet batch sizes are arbitrary, and several are far too small

| trunk | cfg batch | fits on an A5000 (projected) |
|---|---|---|
| resnet152 | **8** | ~112 |
| resnet101 | **16** | ~160 |
| resnet18 | **16** | >512 |
| resnet34 | 32 | ~472 |
| resnet50 | 32 | ~216 |
| vgg16_bn | 32 | ~104 |
| densenet161 | 32 | ~80 |

Nothing in the configs explains the ordering -- resnet18 runs at half resnet34's batch while needing a third of the memory, and resnet152 runs at 8 where its own measurement says a hundred-odd fits. **This is confirmed, not suspected**, and it is the finding this file previously carried as an open question about resnet18-at-16 versus resnet50-at-32; the r152 and r101 cases are much larger than that one.

**Raising them does not require touching the learning rates.** The reduction trap recorded under **ResNet** -- sum-reduced `CrossEntropy`, so the gradient scales with batch and an lr range is only valid at one batch size -- is a *classifier* property. `SupervisedTrainer` builds its loss with `init_loss`, whose `CrossEntropy` defaults to `reduction='sum'`; `ProtoPNetTrainer` calls `torch.nn.functional.cross_entropy` directly, which is mean-reduced, and TesNet and Deformable inherit that call. So the ProtoPNet-family lr ranges are batch-independent and a larger batch changes gradient noise and wall clock, not scale. It does make the result a different draw, so a raised batch is a re-run, not a continuation.
