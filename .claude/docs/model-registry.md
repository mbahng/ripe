# The model registry and every sweep's result

Best scores of every trained model and full-budget sweep, with spread.

## The model registry

Every trained model's best numbers, with the machine and path. Regenerate with `python scripts/model_registry.py --root saved --classes 506`, which reads `metrics.json` rather than this table. Paths are relative to the repo root on the machine named: **dcc** is `dcc-cs-01:~/xt/ripe/`, **local** is `~/Research/ripe/`.

Five things to know before reading a row:

- **val and test are the same epoch.** The trainer evaluates on test once, at the end of training, so a peak-val epoch usually has no test number at all. Pairing a peak val against a final test invents a val/test gap -- read naively, one ALP run looks like 0.9159 val against 0.7344 test. `peak` is the best val epoch, reported separately so the two are never confused.
- **ProtoTree rows are hard-routed balanced accuracy**, everything else plain balanced accuracy. ProtoTree sweeps *rank* by `postpush_val.hard_balanced_accuracy`, which tracks `val` to within a point (0.7681 against 0.7694 on the staged tree). There is no `postpush_test`, so every ProtoTree test number here is the **unpushed** tree.
- **Scores compare only within one class count.** Everything is bioscan1m at 506 species unless the row says caninv (494). A `min_samples=400` resnet18 scoring 0.9677 exists and is not comparable to anything here.
- **A staged checkpoint's score is its own epoch's**, not the run's. `bioscan1m_resnet34` is staged at epoch 45 (val 0.8324) out of a trial whose final epoch read 0.8265, and `prototree_gen_bioscan1m_1024` is staged at epoch 480, which has **no test pass at all** -- its 0.9029 comes from `D_t0.0`, the ALP at t=0 that reproduces the base tree, measured through `train_alp`'s own evaluate.
- **A multimodal row without a success rate says nothing.** `cal_ce_only` posts the highest test accuracy in the whole file (0.9184) at a 0% success rate: it is the genetic model, queried on every specimen.

### Classifier trunks (bioscan1m, 506 species)

Fourteen architectures swept; the staged eight are marked. `staged` is the epoch copied into `saved/backbones/`, and its val is that epoch's.

| trunk | val | test | peak | staged | sweep/trial | where |
|---|---|---|---|---|---|---|
| **densenet161** | 0.8604 | 0.8583 | **0.8647** | ep 45 ✓ | `saved/sweep-k03jfrpr/3l9ksido` | dcc |
| resnet152 | - | - | 0.8612 | ep 35 ✓ | `saved/sweep-zc2pzm7i/gzy25wsq` | dcc |
| densenet121 | 0.8499 | 0.8520 | 0.8566 | | `saved/sweep-bun23ckw/f1ayjqlm` | dcc |
| resnet50 | 0.8553 | 0.8512 | 0.8553 | ep 49 ✓ | `saved/sweep-vrqytzep/tli3q81e` | dcc |
| densenet201 | 0.8540 | 0.8528 | 0.8540 | | `saved/sweep-wn70hdo7/cf0p2te9` | dcc |
| resnet101 | 0.8509 | 0.8487 | 0.8540 | ep 40 ✓ | `saved/sweep-umftnxqm/ch185x0r` | dcc |
| vgg16_bn | 0.8398 | 0.8386 | 0.8420 | ep 48 ✓ | `saved/sweep-tq4d7yo6/8o0jria6` | dcc |
| vgg13_bn | 0.8305 | 0.8352 | 0.8390 | | `saved/sweep-8etqcngn/k903n5oi` | dcc |
| vgg19_bn | 0.8349 | 0.8291 | 0.8349 | | `saved/sweep-tqjcu6mr/d504mzte` | dcc |
| resnet34 | 0.8265 | 0.8344 | 0.8324 | ep 45 ✓ | `saved/sweep-b6w5kgz5/sbz5q6zv` | dcc |
| convnext_tiny | 0.8310 | 0.8289 | 0.8319 | | `saved/sweep-idhdey27/3cvcqa7i` | dcc |
| convnext_small | 0.8281 | 0.8347 | 0.8302 | | `saved/sweep-zk1nnj2r/x9smqyd1` | dcc |
| resnet18 | 0.8258 | 0.8214 | 0.8258 | ep 49 ✓ | `saved/sweep-bvsbits6/wwbop7p0` | dcc |
| **geneticcnn** (dna) | - | - | **0.9889** | ep 96 ✓ | sweep `g3swq76r/ds0artho`, **pruned** | dcc |

**Correction (2026-12-28):** `sweep-h7jtbqvc` was listed here as a second bioscan1m densenet161 sweep. It is `densenet161_caninv` -- its `sweep.yml` names that config and its trials carry `num_classes: 494` -- so it was a 494-class row sitting in a 506-class table, exactly the comparison the third caveat above forbids. Moved to the caninv line below (best val 0.8641).

caninv (494 classes), staged trunks only: densenet161 0.8641 (sweep `h7jtbqvc`), resnet152 0.8598 (ep 48), resnet50 0.8451 (ep 81), resnet101 0.8371 (ep 80, trial peak 0.8397), resnet34 0.8200 (ep 117), resnet18 0.8112 (ep 100, trial peak 0.8147), geneticcnn 0.9945 (ep 64).

### ProtoPNet (balanced accuracy)

| trunk | val | test | peak | path | where |
|---|---|---|---|---|---|
| **geneticcnn** (dna) | **0.9620** | **0.9648** | 0.9620 | `saved/protopnet_geneticcnn_bioscan1m/0095`, staged `saved/backbones/protopnet_gen_bioscan1m` | dcc |
| densenet161 | 0.8555 | 0.8524 | **0.8596** | `saved/sweep-vno759la/xv4q2y0w` | dcc |
| **resnet50** (the staged image model) | 0.8520 | 0.8511 | 0.8559 | `saved/sweep-fvf0r70j/4podkxnx`, staged `saved/backbones/protopnet_img_resnet50_bioscan1m` | dcc |
| resnet50 (2026-12-21 sweep) | 0.8468 | 0.8510 | 0.8503 | `saved/sweep-a16a81im/2rp8gk16` | dcc |
| resnet101 | 0.8407 | 0.8439 | 0.8471 | `saved/sweep-1kr00vdg/8ynywik6` | dcc |
| resnet34 | 0.8329 | 0.8372 | 0.8379 | `saved/sweep-ycm0ffpc/27dd9qgf` | dcc |
| vgg16_bn | 0.7869 | 0.7944 | 0.7928 | `saved/sweep-m2kn7mhu/51qhz88x` | dcc |

### ProtoTree (hard-routed balanced accuracy, depth 10 unless noted)

| trunk | val | test | peak | path | where |
|---|---|---|---|---|---|
| **geneticcnn** (dna, `proto_channels: 1024`) | 0.8916 | **0.8999** | 0.8969 | `saved/gpt_bio_I_1024` (ep 499) | local |
| geneticcnn, staged ep 480 | 0.8958 | 0.9029 | - | `saved/backbones/prototree_gen_bioscan1m_1024` | both |
| geneticcnn, depth 11 | 0.7989 | 0.8068 | 0.8246 | `saved/prototree_gen_d11` | local |
| resnet34, depth 11 | 0.7733 | 0.7744 | **0.7808** | `saved/prototree_img_r34_d11` | local |
| **resnet34** (the staged image tree) | 0.7694 | 0.7759 | 0.7766 | `saved/sweep-sqhsmpo5/wu8uisfw`, staged `saved/backbones/prototree_img_resnet34_bioscan1m` | dcc / local |
| resnet101 | 0.7740 | 0.7685 | 0.7768 | `saved/sweep-q333tkv1/yihacz5b` | dcc |
| resnet34 (2026-12-21 sweep) | 0.7672 | 0.7647 | 0.7709 | `saved/sweep-lncyvzgf/5mk1myfj` | dcc |
| densenet161 | 0.7599 | 0.7584 | 0.7677 | `saved/sweep-7qearxdp/jcitzamn` | dcc |
| resnet152 | - | - | 0.7578 | `saved/sweep-i2s9sibz/s115t73u` | dcc |
| resnet50 | 0.7488 | 0.7550 | 0.7505 | `saved/sweep-7zg2m7o5/ctm3sws5` | dcc |
| resnet18 | 0.6919 | 0.7065 | 0.7066 | `saved/sweep-c0n3g1n0/e8zhlvtu` | dcc |
| vgg16_bn | 0.5116 | 0.5086 | 0.5248 | `saved/sweep-by3193nt/fi6n8tup` | dcc |

### Multimodal (bioscan1m)

Success rate is the fraction of **samples** classified with no genetic node on their hard path, measured on val for ALP and on test for CAL. Accuracy without it is not a result.

| model | success | val | test | peak val | path | where |
|---|---|---|---|---|---|---|
| **ALP `alpY_hilr_s2`** (K=35, proto lr 0.01) | 6.6% | 0.8499 | **0.8484** | 0.8585 | `saved/alpY_hilr_s2` | local |
| ALP `alpW_top35_hilr` | 4.9% | 0.8490 | 0.8478 | 0.8525 | `saved/alpW_top35_hilr` | local |
| ALP `alpT_top35` (K=35) | 5.2% | 0.8404 | 0.8400 | 0.8437 | `saved/alpT_top35` | local |
| ALP `alpN_t0.9_balleaf` | 16.0% | 0.8054 | 0.8053 | 0.8077 | `saved/alpN_t0.9_balleaf` | local |
| ALP `alpR_t0.9_d11_balleaf` (depth 11) | 13.9% | 0.8068 | 0.8047 | 0.8089 | `saved/alpR_t0.9_d11_balleaf` | local |
| ALP `alpK_t0.9_reg` | 55.3% | 0.7951 | 0.7946 | 0.7987 | `saved/alpK_t0.9_reg` | local |
| CAL `cal_g1e4` | 92.1% | - | 0.8532 | - | `saved/cal_g1e4` | dcc |
| **CAL `cal_bioscan1m`** | **100.0%** | - | **0.8523** | - | `saved/cal_bioscan1m` | dcc |
| CAL `cal_ce_only` -- **degenerate** | **0.0%** | - | 0.9184 | - | `saved/cal_ce_only` | dcc |
| ALP t=1.0 / t=0.0 -- **degenerate** | 0% image | 0.8965 | 0.9035 | - | `saved/alp2_t1.0`, `saved/D_t0.0` | local |

The two degenerate rows are the genetic model under another name and must never be quoted as multimodal results. The deferral frontiers are not checkpoints -- they are post-hoc evaluations of an (image, genetic) pair -- so their curves live in their own sections above rather than here.

### Every full-budget sweep, with spread

All 55 sweeps that ran a full schedule, with the best trial and the spread among the trials that survived pruning. Regenerate with `scripts/sweep_stats.py` (on the cluster: `python3 scripts/sweep_stats.py saved`), which reads `metrics.json` and each sweep's own `metric.name`.

**The three `*_wide` sweeps are deliberately absent from this table.** They were still running when it was regenerated, and `sweep_stats.py` cannot tell a trial that finished from one that is mid-schedule -- it read in-flight trials as final and reported `2ng2ejoi` as `0.6396 +- 0.1427, worst 0.4748`, where the worst figure was a trial that had simply not got there yet. A running sweep has no place in a table of finished ones; **In flight** below carries their live numbers instead.

**`n kept` is not the number of trials run.** `clean-runs` keeps the top 3 by the sweep's metric, so the spread below is among the *survivors* and is a lower bound on the search's true spread -- it says how peaked the top of the search was, not how variable the config is. For that, use the replicate table above. Sweeps whose trials all died early (13 of them, 2-8 epochs: OOMs, bad lr ranges, the `run.optimizer.lr` key bug) are omitted.

| config | sweep | n kept | best | top-3 mean ± sd | worst kept | median ep |
|---|---|---|---|---|---|---|
| `convnext_small_bioscan1m` | `zk1nnj2r` | 3 | **0.8398** | 0.8326 ± 0.0064 | 0.8278 | 50 |
| `convnext_small_caninv` | `was7yql4` | 3 | **0.8533** | 0.8432 ± 0.0088 | 0.8371 | 120 |
| `convnext_tiny_bioscan1m` | `xcm9oohq` | 3 | **0.8236** | 0.8215 ± 0.0018 | 0.8202 | 50 |
| `convnext_tiny_caninv` | `idhdey27` | 3 | **0.8347** | 0.8329 ± 0.0016 | 0.8319 | 120 |
| `densenet121_bioscan1m` | `bun23ckw` | 3 | **0.8566** | 0.8546 ± 0.0018 | 0.8532 | 50 |
| `densenet121_caninv` | `v9mew5it` | 3 | **0.8486** | 0.8480 ± 0.0007 | 0.8473 | 120 |
| `densenet161_bioscan1m` | `k03jfrpr` | 3 | **0.8647** | 0.8636 ± 0.0011 | 0.8624 | 50 |
| `densenet161_caninv` | `h7jtbqvc` | 3 | **0.8641** | 0.8635 ± 0.0007 | 0.8627 | 120 |
| `densenet201_bioscan1m` | `wn70hdo7` | 4 | **0.8573** | 0.8570 ± 0.0003 | 0.8540 | 50 |
| `densenet201_caninv` | `lgvismdp` | 3 | **0.8532** | 0.8491 ± 0.0047 | 0.8440 | 120 |
| `resnet101_bioscan1m` | `umftnxqm` | 3 | **0.8540** | 0.8502 ± 0.0036 | 0.8468 | 50 |
| `resnet101_caninv` | `o9xerypc` | 3 | **0.8397** | 0.8371 ± 0.0023 | 0.8355 | 120 |
| `resnet152_bioscan1m` | `zc2pzm7i` | 3 | **0.8612** | 0.8484 ± 0.0110 | 0.8418 | 48 |
| `resnet152_caninv` | `56chxbas` | 3 | **0.8598** | 0.8498 ± 0.0089 | 0.8426 | 84 |
| `resnet18_bioscan1m` | `bvsbits6` | 3 | **0.8258** | 0.8251 ± 0.0012 | 0.8237 | 50 |
| `resnet18_caninv` | `p66tskdg` | 3 | **0.8147** | 0.8136 ± 0.0010 | 0.8128 | 120 |
| `resnet34_bioscan1m` | `b6w5kgz5` | 3 | **0.8324** | 0.8317 ± 0.0011 | 0.8305 | 50 |
| `resnet34_caninv` | `zv6y2za0` | 3 | **0.8200** | 0.8172 ± 0.0037 | 0.8130 | 120 |
| `resnet50_bioscan1m` | `vrqytzep` | 3 | **0.8553** | 0.8542 ± 0.0011 | 0.8532 | 50 |
| `resnet50_caninv` | `7ugw1cmw` | 3 | **0.8490** | 0.8481 ± 0.0008 | 0.8474 | 120 |
| `vgg13_bn_bioscan1m` | `8etqcngn` | 3 | **0.8390** | 0.8368 ± 0.0022 | 0.8347 | 50 |
| `vgg13_bn_caninv` | `gfveg885` | 3 | **0.8216** | 0.8184 ± 0.0047 | 0.8129 | 120 |
| `vgg16_bn_bioscan1m` | `tq4d7yo6` | 3 | **0.8420** | 0.8397 ± 0.0022 | 0.8377 | 50 |
| `vgg16_bn_caninv` | `szcxbbrg` | 3 | **0.8435** | 0.8383 ± 0.0045 | 0.8356 | 120 |
| `vgg19_bn_bioscan1m` | `tqjcu6mr` | 3 | **0.8349** | 0.8309 ± 0.0041 | 0.8267 | 50 |
| `vgg19_bn_caninv` | `o8uu3mjw` | 3 | **0.8244** | 0.8220 ± 0.0027 | 0.8190 | 120 |
| `protopnet_densenet161_bioscan1m` | `vno759la` | 3 | **0.8596** | 0.8523 ± 0.0064 | 0.8472 | 104 |
| `protopnet_resnet101_bioscan1m` | `1kr00vdg` | 3 | **0.8471** | 0.8441 ± 0.0027 | 0.8418 | 115 |
| `protopnet_resnet101_caninv` | `p3k22mpe` | 3 | **0.8305** | 0.8281 ± 0.0023 | 0.8260 | 115 |
| `protopnet_resnet152_caninv` | `e1gtj50b` | 3 | **0.8222** | 0.8201 ± 0.0023 | 0.8177 | 115 |
| `protopnet_resnet18_bioscan1m` | `f651doxx` | 3 | **0.8124** | 0.8102 ± 0.0021 | 0.8082 | 110 |
| `protopnet_resnet18_caninv` | `jiy466fi` | 3 | **0.7919** | 0.7909 ± 0.0011 | 0.7897 | 115 |
| `protopnet_resnet34_bioscan1m` | `ycm0ffpc` | 3 | **0.8379** | 0.8368 ± 0.0011 | 0.8357 | 115 |
| `protopnet_resnet34_bioscan1m` | `whcp7733` | 3 | **0.8375** | 0.8367 ± 0.0013 | 0.8352 | 115 |
| `protopnet_resnet34_caninv` | `qvs4h2qx` | 3 | **0.8132** | 0.8109 ± 0.0025 | 0.8083 | 115 |
| `protopnet_resnet50_bioscan1m` | `fvf0r70j` | 4 | **0.8597** | 0.8582 ± 0.0015 | 0.8559 | 115 |
| `protopnet_resnet50_bioscan1m` | `a16a81im` | 4 | **0.8565** | 0.8542 ± 0.0028 | 0.8503 | 115 |
| `protopnet_resnet50_caninv` | `f147pild` | 3 | **0.8299** | 0.8294 ± 0.0004 | 0.8291 | 115 |
| `protopnet_vgg16_bn_bioscan1m` | `m2kn7mhu` | 3 | **0.7971** | 0.7944 ± 0.0024 | 0.7928 | 115 |
| `prototree_densenet161_bioscan1m` | `7qearxdp` | 3 | **0.7659** | 0.7479 ± 0.0170 | 0.7321 | 76 |
| `prototree_resnet101_bioscan1m` | `q333tkv1` | 3 | **0.7768** | 0.7733 ± 0.0047 | 0.7680 | 76 |
| `prototree_resnet101_caninv` | `zyxjshz3` | 3 | **0.7183** | 0.7155 ± 0.0026 | 0.7130 | 76 |
| `prototree_resnet152_caninv` | `5q04z1rq` | 3 | **0.7179** | 0.7150 ± 0.0033 | 0.7114 | 76 |
| `prototree_resnet18_bioscan1m` | `c0n3g1n0` | 3 | **0.7084** | 0.7043 ± 0.0035 | 0.7018 | 76 |
| `prototree_resnet18_caninv` | `9nxsdwry` | 3 | **0.6318** | 0.6313 ± 0.0006 | 0.6306 | 76 |
| `prototree_resnet34_bioscan1m` | `sqhsmpo5` | 3 | **0.7769** | 0.7741 ± 0.0027 | 0.7717 | 76 |
| `prototree_resnet34_bioscan1m` | `lncyvzgf` | 3 | **0.7689** | 0.7675 ± 0.0022 | 0.7650 | 76 |
| `prototree_resnet34_caninv` | `j3xf9fc1` | 3 | **0.7135** | 0.7046 ± 0.0084 | 0.6968 | 76 |
| `prototree_resnet50_bioscan1m` | `7zg2m7o5` | 4 | **0.7567** | 0.7547 ± 0.0030 | 0.7477 | 76 |
| `prototree_resnet50_bioscan1m` | `i7h4i6n1` | 3 | **0.7470** | 0.7293 ± 0.0153 | 0.7200 | 76 |
| `prototree_resnet50_caninv` | `t5pl80vb` | 3 | **0.7055** | 0.7019 ± 0.0031 | 0.6997 | 76 |
| `prototree_resnet50_caninv` | `i4pt05cg` | 3 | **0.6997** | 0.6695 ± 0.0433 | 0.6199 | 76 |
| `prototree_vgg16_bn_bioscan1m` | `by3193nt` | 3 | **0.5081** | 0.5034 ± 0.0068 | 0.4956 | 76 |
