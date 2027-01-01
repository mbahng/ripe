# Prototype Models

   Interpretable "this looks like that" classifiers on BIOSCAN-1M (506 insect species): ProtoPNet, ProtoTree, TesNet and Deformable ProtoPNet, built on the classifier trunks from `main`, plus the multimodal image-and-DNA models (ALP, CAL) that fuse them.

   Each figure is `scripts/explain.py` run on the trained model: four val images spread evenly over the val set, each under its prediction (green when right, red when wrong), followed by the prototypes the prediction rests on. For each prototype, "this" is the image under that prototype's activation, and "looks like that" is the training image the prototype comes from, boxed at the region that defines it. ProtoPNet, TesNet and Deformable ProtoPNet show their three largest contributions to the predicted class (similarity x last-layer weight); ProtoTree shows the three nodes on the image's hard-routed path whose prototype it resembles most. The trunks (`saved/backbones/bioscan1m_resnet{34,50}`) are staged classifier checkpoints, not downloads; see `.claude/docs/cluster.md`, "Staging backbones".

### ProtoPNet on CUB-200

   All six backbones of the ProtoPNet paper's comparison table (Chen et al. 2019, Table 1) on bounding-box-cropped CUB-200-2011, trained with the paper's recipe: batch 80 (32 for ResNet-152 and DenseNet-161, which do not fit 16 GB at 80), 2000 prototypes of width 128, warm 5 epochs, cluster 0.8, separation -0.08, l1 1e-4, Adam with the paper's rates, push every 10 epochs, 20 last-layer epochs, and the paper's rotation / shear / skew / flip augmentation drawn online instead of 40 offline copies. Val is a stratified 10% of the published train split (the paper trains on all of it) and test is the published test split. The VGGs are the batch-norm variants, since those are the weights staged here; the paper's are plain. Each number is one seed, against the paper's mean over runs.

   Each gif is `explain_grid.png` over the epochs (thinned to 40 frames by `scripts/make_gif.py`): twelve val images spread evenly over the val set, the same twelve every frame, three per row. Every sample sits on a tile that is green when the prediction is right and red when wrong, and holds three panels: the image under its prediction, the image under the activation of the prototype that supports the prediction most (similarity x last-layer weight; "this"), and the training image that prototype was projected onto, boxed at the region that defines it ("looks like that"). Before the first push the last panel is the nearest image of a fixed 4000-image subset of train rather than a projection. The tables are the run's last epoch, the loss is the total training objective per sample, and the times were measured on an RTX 5070 Ti.

   | backbone | paper (test) | ours (test) |
   |---|---|---|
   | ResNet-34 | 79.2 | 80.1 |
   | VGG16-BN | 76.1 | 76.1 |
   | VGG19-BN | 78.0 | 76.6 |
   | DenseNet-121 | 80.2 | 78.1 |
   | ResNet-152 | 78.0 | 80.2 |
   | DenseNet-161 | 80.1 | 82.4 |

#### ResNet-34 on CUB-200

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_resnet34_cub200.yml
   ```
   ![image](saved/fig/protopnet_resnet34_cub200.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 1.0000 | 1.0000 | -0.0234 |
   | val | 0.7967 | 0.7967 | 0.9517 |
   | test | 0.8008 | 0.8029 | 0.9820 |

   Best val accuracy 0.8083 at epoch 60 (the run's last epoch is 125); total time 13 min 15 s on an RTX 5070 Ti.

#### VGG16-BN on CUB-200

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_vgg16_bn_cub200.yml
   ```
   ![image](saved/fig/protopnet_vgg16_bn_cub200.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.9996 | 0.9996 | 0.0239 |
   | val | 0.7833 | 0.7833 | 1.0671 |
   | test | 0.7613 | 0.7630 | 1.1232 |

   Best val accuracy 0.7867 at epoch 80 (the run's last epoch is 125); total time 41 min 36 s on an RTX 5070 Ti.

#### VGG19-BN on CUB-200

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_vgg19_bn_cub200.yml
   ```
   ![image](saved/fig/protopnet_vgg19_bn_cub200.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.9998 | 0.9998 | 0.0146 |
   | val | 0.7617 | 0.7617 | 1.0885 |
   | test | 0.7656 | 0.7681 | 1.1202 |

   Best val accuracy 0.7700 at epoch 54 (the run's last epoch is 125); total time 48 min 0 s on an RTX 5070 Ti.

#### DenseNet-121 on CUB-200

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_densenet121_cub200.yml
   ```
   ![image](saved/fig/protopnet_densenet121_cub200.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 1.0000 | 1.0000 | -0.0134 |
   | val | 0.7900 | 0.7900 | 0.9906 |
   | test | 0.7812 | 0.7830 | 1.0060 |

   Best val accuracy 0.7967 at epoch 54 (the run's last epoch is 125); total time 26 min 10 s on an RTX 5070 Ti.

#### ResNet-152 on CUB-200

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_resnet152_cub200.yml
   ```
   ![image](saved/fig/protopnet_resnet152_cub200.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 1.0000 | 1.0000 | -0.0307 |
   | val | 0.8000 | 0.8000 | 1.1258 |
   | test | 0.8020 | 0.8036 | 1.0973 |

   Best val accuracy 0.8183 at epoch 90 (the run's last epoch is 125); total time 44 min 49 s on an RTX 5070 Ti.

#### DenseNet-161 on CUB-200

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_densenet161_cub200.yml
   ```
   ![image](saved/fig/protopnet_densenet161_cub200.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 1.0000 | 1.0000 | -0.0340 |
   | val | 0.8300 | 0.8300 | 0.8674 |
   | test | 0.8243 | 0.8266 | 0.9271 |

   Best val accuracy 0.8333 at epoch 44 (the run's last epoch is 125); total time 50 min 21 s on an RTX 5070 Ti.

### ProtoPNet on BIOSCAN-1M

   The same six backbones on BIOSCAN-1M (506 species, 5 prototypes each), with the frames laid out as above. These are gif runs, not the staged models of the sweeps: the trunks start from ImageNet weights rather than a classifier trained on BIOSCAN, and the schedule is short (3 warm, 20 joint, 3 last-layer epochs, push at joint epoch 10), so their accuracy is far below the ResNet-50 teaser further down, and there is no paper number to compare with.

#### ResNet-34 on BIOSCAN-1M

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_resnet34_bioscan1m_gif.yml
   ```
   ![image](saved/fig/protopnet_resnet34_bioscan1m.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.6558 | 0.6558 | 1.5264 |
   | val | 0.5278 | 0.5617 | 1.9118 |
   | test | 0.5286 | 0.5683 | 1.9203 |

   Best val accuracy 0.5278 at epoch 26 (the run's last epoch is 26); total time 15 min 8 s on an RTX 5070 Ti.

#### VGG16-BN on BIOSCAN-1M

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_vgg16_bn_bioscan1m_gif.yml
   ```
   ![image](saved/fig/protopnet_vgg16_bn_bioscan1m.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.5814 | 0.5814 | 1.7810 |
   | val | 0.4462 | 0.4798 | 2.1604 |
   | test | 0.4449 | 0.4857 | 2.1608 |

   Best val accuracy 0.4462 at epoch 26 (the run's last epoch is 26); total time 56 min 3 s on an RTX 5070 Ti.

#### VGG19-BN on BIOSCAN-1M

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_vgg19_bn_bioscan1m_gif.yml
   ```
   ![image](saved/fig/protopnet_vgg19_bn_bioscan1m.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.5832 | 0.5831 | 1.7586 |
   | val | 0.4653 | 0.4992 | 2.1216 |
   | test | 0.4657 | 0.5030 | 2.1287 |

   Best val accuracy 0.4948 at epoch 25 (the run's last epoch is 26); total time 1 h 5 min on an RTX 5070 Ti.

#### DenseNet-121 on BIOSCAN-1M

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_densenet121_bioscan1m_gif.yml
   ```
   ![image](saved/fig/protopnet_densenet121_bioscan1m.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.7601 | 0.7601 | 1.2568 |
   | val | 0.5950 | 0.6287 | 1.7734 |
   | test | 0.5866 | 0.6307 | 1.7872 |

   Best val accuracy 0.6089 at epoch 25 (the run's last epoch is 26); total time 31 min 31 s on an RTX 5070 Ti.

#### ResNet-152 on BIOSCAN-1M

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_resnet152_bioscan1m_gif.yml
   ```
   ![image](saved/fig/protopnet_resnet152_bioscan1m.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.4397 | 0.4397 | 2.1635 |
   | val | 0.3448 | 0.3800 | 2.4405 |
   | test | 0.3461 | 0.3829 | 2.4595 |

   Best val accuracy 0.3721 at epoch 25 (the run's last epoch is 26); total time 1 h 0 min on an RTX 5070 Ti.

#### DenseNet-161 on BIOSCAN-1M

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_densenet161_bioscan1m_gif.yml
   ```
   ![image](saved/fig/protopnet_densenet161_bioscan1m.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.7223 | 0.7222 | 1.5733 |
   | val | 0.5523 | 0.6124 | 2.0831 |
   | test | 0.5478 | 0.6062 | 2.1023 |

   Best val accuracy 0.5705 at epoch 20 (the run's last epoch is 26); total time 1 h 8 min on an RTX 5070 Ti.

### ProtoPNet on Canadian invertebrates

   The same six backbones on Canadian invertebrates (494 species, 5 prototypes each), on the same short ImageNet-initialised schedule as BIOSCAN-1M above.

#### ResNet-34 on Canadian invertebrates

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_resnet34_caninv_gif.yml
   ```
   ![image](saved/fig/protopnet_resnet34_caninv.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.5019 | 0.5020 | 2.1149 |
   | val | 0.3739 | 0.4002 | 2.6676 |
   | test | 0.3746 | 0.4025 | 2.6470 |

   Best val accuracy 0.3765 at epoch 25 (the run's last epoch is 26); total time 9 min 17 s on an RTX 5070 Ti.

#### VGG16-BN on Canadian invertebrates

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_vgg16_bn_caninv_gif.yml
   ```
   ![image](saved/fig/protopnet_vgg16_bn_caninv.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.4267 | 0.4266 | 2.4626 |
   | val | 0.3178 | 0.3453 | 2.9317 |
   | test | 0.3248 | 0.3480 | 2.9126 |

   Best val accuracy 0.3179 at epoch 23 (the run's last epoch is 26); total time 34 min 11 s on an RTX 5070 Ti.

#### VGG19-BN on Canadian invertebrates

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_vgg19_bn_caninv_gif.yml
   ```
   ![image](saved/fig/protopnet_vgg19_bn_caninv.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.3987 | 0.3988 | 2.5682 |
   | val | 0.3150 | 0.3341 | 2.9744 |
   | test | 0.3072 | 0.3262 | 2.9658 |

   Best val accuracy 0.3150 at epoch 26 (the run's last epoch is 26); total time 39 min 43 s on an RTX 5070 Ti.

#### DenseNet-121 on Canadian invertebrates

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_densenet121_caninv_gif.yml
   ```
   ![image](saved/fig/protopnet_densenet121_caninv.gif)

   | split | accuracy | balanced accuracy | loss |
   |---|---|---|---|
   | train | 0.6893 | 0.6892 | 1.4365 |
   | val | 0.5196 | 0.5468 | 2.0999 |
   | test | 0.5169 | 0.5435 | 2.0807 |

   Best val accuracy 0.5196 at epoch 26 (the run's last epoch is 26); total time 19 min 18 s on an RTX 5070 Ti.

### ProtoPNet (ResNet-50)

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_resnet50_bioscan1m_best.yml
   python scripts/explain.py --run saved/<run>
   ```
   ![image](saved/fig/protopnet_resnet50_bioscan1m.png)

   | split | balanced accuracy | accuracy |
   |---|---|---|
   | val | 0.8598 | 0.8788 |
   | test | 0.8514 | 0.8749 |

   This is the staged model `saved/backbones/protopnet_img_resnet50_bioscan1m` (sweep `fvf0r70j`, trial `rrb89xfc`); the config is that trial's.

### ProtoTree (ResNet-34)

   ```
   python main.py --cfg setup/cfg/prototree/prototree_resnet34_bioscan1m_best.yml
   python scripts/explain.py --run saved/<run>
   ```
   ![image](saved/fig/prototree_resnet34_bioscan1m.png)

   | split | hard balanced accuracy | hard accuracy |
   |---|---|---|
   | val | 0.7762 | 0.8002 |
   | test | 0.7783 | 0.7985 |

   This is the staged model `saved/backbones/prototree_img_resnet34_bioscan1m` (sweep `sqhsmpo5`, trial `wu8uisfw`), scored with hard routing. Its prototypes were never projected (push is evaluation-only in ProtoTree training here), so "looks like that" is the training patch that activates each prototype most rather than its exact source. Several of its most activated nodes respond to the empty vial background, among them node 1, the root's left child, which three of the four images pass through.

### TesNet (ResNet-50)

   ```
   python main.py --cfg setup/cfg/tesnet/tesnet_resnet50_bioscan1m.yml
   python scripts/explain.py --run saved/<run>
   ```
   ![image](saved/fig/tesnet_resnet50_bioscan1m.png)

   | split | balanced accuracy | accuracy |
   |---|---|---|
   | train | 0.8849 | 0.8850 |
   | val | 0.7397 | 0.7357 |
   | test | 0.7428 | 0.7346 |

   Trained on the arch desktop with the committed config, whose base hyperparameters have not been swept. The table is the final epoch (63). The config checkpoints every 50 epochs, so the newest saved model, and the one `scripts/explain.py` draws, is epoch 50 (val balanced accuracy 0.6386), not the final one.

### Deformable ProtoPNet (ResNet-50)

   ```
   python main.py --cfg setup/cfg/deformable/deformable_resnet50_bioscan1m.yml
   python scripts/explain.py --run saved/<run>
   ```
   ![image](saved/fig/deformable_resnet50_bioscan1m.png)

   | split | balanced accuracy | accuracy |
   |---|---|---|
   | train | 0.9859 | 0.9860 |
   | val | 0.7860 | 0.8049 |
   | test | 0.7931 | 0.8095 |

   Trained on the arch desktop with the committed config, whose base hyperparameters have not been swept. The table is the final epoch (68). The config checkpoints every 50 epochs, so the newest saved model, and the one `scripts/explain.py` draws, is epoch 50 (val balanced accuracy 0.7530), not the final one.

# Setup

## Environment

   ```
   # create the environment and install the dependencies in requirements.txt
   uv venv --python=3.13
   uv pip install -r requirements.txt
   ```

## Config

   A run is described entirely by one YAML file. This is `setup/cfg/protopnet/protopnet_resnet50_bioscan1m.yml`, the ProtoPNet base config the sweeps start from:
   ```
   name: ''
   seed: 0
   n_gpus: 1
   run:
     dataset:
       name: bioscan1m
       shape:
       - 224
       - 224
       min_samples: 27
       rank: species
       normalize:
         mean:
         - 0.485
         - 0.456
         - 0.406
         std:
         - 0.229
         - 0.224
         - 0.225
       augmentation:
         crop: 1
         hflip: 0.5
         vflip: 0.5
         rotation: 180
         color_jitter: 0.0
       balance: true
       split:
       - 0.6
       - 0.2
       - 0.2
       train:
         subsample: 1.0
         batch_size: 32
         num_workers: 12
         pin_memory: true
         persistent_workers: true
         shuffle: true
       push:
         subsample: 1.0
         batch_size: 32
         num_workers: 8
         pin_memory: true
         persistent_workers: true
         shuffle: false
       val:
         subsample: 1.0
         batch_size: 32
         num_workers: 8
         persistent_workers: true
         pin_memory: true
       test:
         subsample: 1.0
         batch_size: 32
         num_workers: 8
         persistent_workers: true
         pin_memory: true
     epoch: 0
     warm_epochs: 3
     joint_epochs: 50
     push_every: 10
     last_only_epochs: 10
     model:
       name: protopnet
       checkpoint: ''
       backbone_checkpoint: saved/backbones/bioscan1m_resnet50/model.pt
       backbone: resnet50
       img_size: 224
       prototype_shape:
       - 2530
       - 128
       - 1
       - 1
       num_classes: 506
     loss:
       name: ce
       ce: 1.0
       cluster: 0.8
       separation: -0.08
       l1: 0.01
       label_smoothing: 0.1
     optimizer:
       warm:
         name: adam
         checkpoint: ''
         addon:
           lr: 0.003
           weight_decay: 0.001
         prototype:
           lr: 0.003
       joint:
         name: adam
         checkpoint: ''
         backbone:
           lr: 0.0001
           weight_decay: 0.01
         addon:
           lr: 0.003
           weight_decay: 0.01
         prototype:
           lr: 0.003
         scheduler:
           name: plateau
           metric: val.balanced_accuracy
           factor: 0.5
           patience: 10
           threshold: 0.01
           threshold_mode: abs
           cooldown: 10
           min_lr: 1.0e-08
       last_layer:
         name: adam
         checkpoint: ''
         lr: 0.0001
   log:
     savedir: ''
     track:
       every: 1
     checkpoint:
       every: 50
       model: true
       optimizer: false
     diagnose:
       every: 50
       weights: true
       gradients: true
     wandb:
       enabled: false
       entity: bahngmc-duke-university
       project: ripe-overfit-sweep
   ```

   **Top level**
   - `name`: the run directory under `saved/`. Empty means a timestamp is generated. A name that already exists is refused, so a run is never overwritten. `setup/cfg/__init__.py`: `Config.__init__`, `Config._create_name`.
   - `seed`: seeds `random`, NumPy and torch (CPU and CUDA), and is copied to `run.dataset.seed`, which seeds the stratified split and the label balancing. `setup/cfg/__init__.py`: `Config.set_seed`.
   - `n_gpus`: `0` runs on CPU, `1` on `cuda:0`. `>1` marks the run as distributed, which `main.py` does not implement. `main.py`: `main`; `setup/cfg/__init__.py`: `Config._set_distributed_status`.

   **`run.dataset`**: read by `src/dataset/__init__.py`: `init_dataset`, `init_dataloader`, and the dataset's factory (`src/dataset/bioscan.py`: `bioscan1m`, `_bioscan`).
   - `name`: which dataset factory to call (`bioscan1m`, `bioscan5m`, `caninv`, `cub200`, …). `init_dataset`.
   - `shape`: images are resized to this. It must match `model.img_size`; `scripts/check_sweep_spec.py` checks it. `_bioscan`.
   - `min_samples`: labels with fewer rows are dropped before splitting. Changing it changes the class count, so `model.num_classes` and `prototype_shape[0]` must follow. `_bioscan`.
   - `rank`: the taxonomic rank that is the label (`order`, `family`, `subfamily`, `genus`, `species`). Also changes the class count. `_bioscan`.
   - `normalize.mean`, `normalize.std`: per-channel statistics applied to every split after `ToTensor`; ImageNet's here, matching the pretrained trunk. `_bioscan`.
   - `augmentation`: online, train split only, redrawn every epoch; `0` disables a step. BIOSCAN takes `crop` (minimum `RandomResizedCrop` scale), `hflip` and `vflip` (probabilities), `rotation` (degrees), `perspective`, and `color_jitter` (kept mild: pigment is taxonomically informative). `src/dataset/bioscan.py`: `augmentations`.
   - `balance`: resample the training rows so every label is equally represented, keeping the split's size; val, test and push keep the real frequencies. `src/dataset/bioscan.py`: `balance_samples`.
   - `split`: train/val/test fractions. The benchmark's own partition columns are not used; the split is stratified by label from these ratios and the seed. `src/dataset/split.py`: `stratified_indices`.
   - `<split>.subsample`: fraction of train, val and test to keep, in `(0, 1]`. The push split is the train images seen without augmentation, so it is subsampled like train to keep its indices aligned: **`push.subsample` is not read.** `init_dataset`.
   - `<split>.batch_size`, `<split>.num_workers`, `<split>.pin_memory`, `<split>.persistent_workers`: per-split `DataLoader` settings, including `push`; without a `push` block the push loader uses train's. `init_dataloader`.
   - `train.shuffle`, `push.shuffle`: **not read.** Train is always shuffled; push, val and test never are, so a push-batch position maps back to a fixed image. `init_dataloader`.

   **`run.epoch` and the schedule**: read by `src/trainer/protopnet.py`: `ProtoPNetTrainer.__init__`, `ProtoPNetTrainer.run`.
   - `epoch`: the epoch to start from; `0` for a fresh run, and set from the checkpoint on `--resume`. `setup/cfg/__init__.py`: `Config._prepare_cfg_from_checkpoint`.
   - `warm_epochs`: stage 1 trains only the add-on layers and prototypes, with the trunk frozen.
   - `joint_epochs`: stage 2 trains trunk, add-on and prototypes together.
   - `push_every`: every Nth joint epoch is a push *instead of* a training epoch: each prototype is projected onto the latent patch of its own class that is closest to it. Training then continues from the pushed prototypes, and the model is pushed once more after the last joint epoch.
   - `last_only_epochs`: stage 3 trains only the last layer, on the final pushed prototypes.
   - `convergence` (optional; `metric`, `min_delta`, `patience`, `goal`): early stopping on a plateau. Absent, or patience 0, never fires. `src/trainer/base.py`: `Convergence`.
   - `push_visualize_every` (optional, default 1): draw prototype panels at every Nth push; they go to wandb only. `ProtoPNetTrainer.__init__`.

   **`run.model`**: read by `src/model/__init__.py`: `init_model`, which dispatches on `name`, and by `src/model/protopnet.py`: `ProtoPNet.__init__`. The same `name` picks the trainer (`src/trainer/base.py`: `Trainer.__new__`).
   - `name`: `protopnet` here; also `prototree`, `tesnet`, `deformable_protopnet`, and the plain classifiers.
   - `checkpoint`: path to a whole-model `model.pt` to load; empty to build fresh. `init_model`.
   - `backbone`: the trunk (`resnet18`…`resnet152`, `vgg*`, `densenet*`, `convnext_*`, `geneticcnn`), built with its ImageNet weights and no head. `ProtoPNet.__init__`.
   - `backbone_checkpoint`: a staged classifier trunk (`saved/backbones/<dataset>_<arch>/model.pt`) loaded over the ImageNet weights. Its classifier head is dropped and the remaining keys must match the trunk exactly, or construction fails. `ProtoPNet.__init__`.
   - `img_size`: the input size. **Not used by the model**; `scripts/check_sweep_spec.py` compares it with `run.dataset.shape`.
   - `prototype_shape`: `[P, D, 1, 1]`: P prototypes of D channels, each a single latent patch. P must be a multiple of `num_classes`; prototype j belongs to class ⌊j / (P / K)⌋. `ProtoPNet.__init__`.
   - `num_classes`: K, the number of labels after `min_samples` and `rank`. `ProtoPNet.__init__`.
   - `num_addon_layers` (default 2), `include_sigmoid` (default true): the 1×1 add-on stack between trunk and prototypes. `src/model/activations.py`: `build_addon_layers`.

   **`run.loss`**: the coefficients of `ce·CE + cluster·cluster_cost + separation·separation_cost + l1·l1_cost`. Read by `ProtoPNetTrainer.__init__` and applied in `ProtoPNetTrainer._train`.
   - `ce`: weight of the cross-entropy, computed with `F.cross_entropy` at the default mean reduction.
   - `cluster`: weight of the mean distance from each image to its nearest same-class prototype; positive pulls them together.
   - `separation`: weight of the mean distance to the nearest other-class prototype; negative pushes those apart.
   - `l1`: weight of the mean absolute last-layer weight to wrong-class prototypes. A mean rather than a sum, so one coefficient means the same at any prototype count.
   - `name`, `label_smoothing`: **no effect on the prototype models.** `init_loss` builds a `CrossEntropy` from them, but `ProtoPNetTrainer` never calls it; its cross-entropy has no label smoothing. They apply only to the plain classifiers. `src/loss/loss.py`: `init_loss`.

   **`run.optimizer`**: one optimizer per stage, each with a parameter group per part of the model. Read by `src/optimizer/__init__.py`: `init_optimizer`.
   - `warm`, `joint`, `last_layer`: the three stages. `name` is `adam` or `adamw`; `checkpoint` is the stage's optimizer file to restore, set automatically on `--resume`.
   - `<stage>.backbone`, `.addon`, `.prototype`: `lr` and `weight_decay` for that group (prototypes take no weight decay). `warm` has no `backbone` group: the trunk is frozen there. `last_layer` has one `lr`.
   - `joint.scheduler` (optional; `name: plateau | step | none`, `metric`, `factor`, `patience`, `threshold`, `threshold_mode`, `cooldown`, `min_lr`): lr decay for the joint stage only. Thresholds are absolute by default because ProtoPNet's val accuracy oscillates by about a point near convergence, which torch's relative default would read as constant improvement. `src/optimizer/scheduler.py`: `init_scheduler`.

   **`log`**: read by `src/logger.py`: `Logger`.
   - `savedir`: overwritten with `saved/<name>`; the value in the file is ignored. `setup/cfg/__init__.py`: `Config.__init__`.
   - Metrics are written to `<epoch>/metrics.json` (and wandb) every epoch; there is no key for it. `Logger.save`.
   - `checkpoint.every`, `checkpoint.model`, `checkpoint.optimizer`: save `model.pt` and, for the prototype models, `warm_optimizer.pt`, `joint_optimizer.pt` and `last_layer_optimizer.pt`, every N epochs. `--resume` only restarts from an epoch that has all four. `Logger.save`.
   - `save_best`: a list of `{metric: max}` or `{metric: min}` entries, one per flattened metric (`val.accuracy`, `val.average_loss`, ...) whose best epoch to keep. The direction is mandatory: a bare `val.accuracy` raises, because whether higher or lower is better is not something to guess. Whenever a metric strictly improves, `saved/<run>/best_<metric>` is repointed at that epoch (e.g. `best_val.accuracy -> 0004`), and that epoch gets a checkpoint (`model.pt`, plus `optimizer.pt` if `checkpoint.optimizer`) and every `visualize` figure, even where `checkpoint.every` or a figure's `every` would have skipped it. What was written only because the epoch was best is deleted once no `best_*` link points at it, so each metric costs at most one extra epoch; scheduled checkpoints and figures are never deleted, nor is the epoch a `--resume` started from. `--resume` reads the current bests back from the links. `Logger._update_best`.
   - `visualize.<name>.every`: draw the figure `<name>` every N epochs and save it as `<epoch>/<name>.png` (and to wandb when it is on). `<name>` is the trainer method that returns a matplotlib figure, so a trainer offers as many figures as it has such methods and each config chooses its own schedule for each. A classifier has `predict_batch`: 30 val images spread over the val set, the same ones every epoch, each tile bordered and tinted green when the prediction is right and red when wrong. Drawing a figure never changes the training that follows, because the random state is restored afterwards. `Logger._visualize`, `SupervisedTrainer.predict_batch`. The prototype models also have `explain_batch`: the "this looks like that" figure, saved as `explain_batch.png`; and ProtoPNet (with TesNet and Deformable ProtoPNet) has `explain_grid`, twelve val images, three per row, each on a green or red tile (right or wrong) as image / heat map of its top prototype / that prototype's boxed source patch (`ProtoPNetTrainer.explain_grid`).
   - `diagnose.every`: how often the weight and gradient histograms below are logged. `Logger.save`.
   - `diagnose.weights`, `diagnose.gradients`: per-parameter histograms, sent to wandb only. `Logger.save`, `_histogram`.
   - `abandon` (optional; `epoch`, `metric`, `below`): stop a run whose flattened metric is still below a threshold at a given epoch. Used by sweeps. `Logger.save`.
   - `wandb.enabled`, `wandb.entity`, `wandb.project`: log metrics to Weights & Biases. `Logger.__init__`.

### What the other families add

   - **ProtoTree** (`setup/cfg/prototree/`; `src/model/prototree.py`: `ProtoTree.__init__`, `src/trainer/prototree.py`: `ProtoTreeTrainer.__init__`). The model swaps `prototype_shape` for `depth` (a complete binary tree with 2^depth − 1 branches, one prototype each), `proto_channels` (the add-on width; `0` keeps the trunk's), `num_addon_layers` and `include_sigmoid: false`, `k_for_topk` (a prototype's similarity is the mean of its k strongest patches), `log_probabilities`, `pruning_threshold` and `disable_derivative_free_leaf_optim`. The loss is `nll`, `cluster`, `variability` and `orthogonality` (no `ce`, `separation` or `l1`). Push moves under a `push` block: `every`, `in_place` (false: pushes are evaluated on a projected copy and training continues from the unpushed prototypes), `prune`, `visualize`, `visualize_every`. Each optimizer stage adds `backbone_override` (`layers`, `lr`, `weight_decay`: trunk layers trained from the warm stage on), and `adamw` reads `eps` and a stage-wide `weight_decay`. `last_only_epochs` defaults to 0.
   - **TesNet** (`setup/cfg/tesnet/`; `src/trainer/tesnet.py`: `TesNetTrainer.__init__`). Adds `loss.orthogonality` and `loss.orthogonality_class_major`, and the Grassmannian separation term `loss.grassmannian_orthogonality`, `grassmannian_method`, `grassmannian_mini_batch`.
   - **Deformable ProtoPNet** (`setup/cfg/deformable/`; `src/trainer/deformable.py`: `DeformableTrainer.__init__`, `src/model/deformable.py`). Adds `model.prototype_dilation`, `loss.offset_l2` and `offset_l2_target` (the penalty on how far the parts move), an extra pre-joint stage `warm_pre_offset_epochs` with its own `optimizer.warm_pre_offset` block, and a `joint.offset` group for the offset predictor, which trains only in the joint stage.
   - **ALP** (`setup/cfg/alp/`, run by `train_alp.py`: `main`). Fuses a trained image tree and genetic tree: `image_tree` / `genetic_tree` (each a `config` and `checkpoint`), `base_modality`, `modality_threshold` (the leaf-accuracy threshold t that assigns each node a modality), `tau` (the magnitude the modality weights start at), `init_split`, `epochs`, `lr` per group, `loss` (`nll`, `cluster`, `variability`, `orthogonality`, `routing`, `modality_depth`), `project`, and `dataset_override` for the loaders.
   - **CAL** (`setup/cfg/cal/`, run by `train_cal.py`: `main`). Fuses an image and a genetic ProtoPNet: `image_model` / `genetic_model`, `modality_init`, `alpha` (the conformal level), `per_class_delta`, `epochs`, `lr`, `loss` (`modality`, `margin`, `predictor`), `report_alphas`, and `dataset_override`.
   - **`_best` configs.** `protopnet_resnet50_bioscan1m_best.yml` and `prototree_resnet34_bioscan1m_best.yml` are the base configs with only the values the sweeps sampled for the staged models; they are what the teaser commands train.

# Run

## A single run

   ```
   # train from scratch
   python main.py --cfg setup/cfg/protopnet/protopnet_resnet50_bioscan1m.yml

   # continue a run from its newest epoch that saved the model and every optimizer
   python main.py --cfg saved/<name>/cfg.yml --resume

   # print a CPU/GPU bottleneck report at the end
   python main.py --cfg setup/cfg/protopnet/protopnet_resnet50_bioscan1m.yml --profile

   # the "this looks like that" figure for a finished run or a staged model
   python scripts/explain.py --run saved/<name>

   # the multimodal models have their own drivers
   python train_alp.py --cfg setup/cfg/alp/alp_bioscan1m.yml
   python train_cal.py --cfg setup/cfg/cal/cal_bioscan1m.yml
   ```
   Each run writes `saved/<name>/`: the resolved `cfg.yml`, `stdout.txt`, and one directory per epoch with `metrics.json` and any checkpoints and figures. The prototype models need their trunk staged under `saved/backbones/` first; `scripts/stage_backbone.py` copies a finished classifier run there with its provenance.

## Dry runs

   Before a config costs a cluster allocation, run it on a local GPU for a few epochs on 2% of the data, with checkpoints, diagnostics and wandb off:
   ```
   python scripts/dry_run.py --cfg setup/cfg/protopnet/protopnet_resnet50_bioscan1m.yml
   python scripts/dry_run.py --cfg <cfg> --fit 32 64 128    # peak memory against batch size
   ```
   Exit 0 means it trained and logged a val metric. It answers "does this run and fit", not "is it accurate": at 2% of the data every metric is near chance.

## Debugging

   Set `num_workers: 0` on every split in your config when running under a debugger, since debugpy attaches a separate debug session to each forked DataLoader worker and breakpoints in dataset code only land when that code runs in the main process.

## Hyperparameter Sweeps

   `sweep.py` drives [W&B sweeps](https://docs.wandb.ai/guides/sweeps). `main.py` deliberately takes only `--cfg`, so rather than passing sampled hyperparameters as arguments, each trial gets its own generated config file. A sweep spec names a base config and a search space over dot paths into it: 
   ```
   name: protopnet_resnet50_bioscan1m   # sweep name; also the subdirectory trial configs land in
   base_config: setup/cfg/protopnet/protopnet_resnet50_bioscan1m.yml
   entity: "your-entity"
   project: "ripe"

   method: bayes                   # grid | random | bayes
   metric:
     name: val.balanced_accuracy   # see the note on metric names below
     goal: maximize

   parameters:                     # keys are dot paths into the trial config
     run.optimizer.joint.backbone.lr:
       distribution: log_uniform_values
       min: 1.0e-6
       max: 1.0e-4
     run.loss.cluster:
       values: [0.4, 0.8, 1.6]
   ```
   Put it in `setup/sweep/`, then create the sweep and run an agent in one go. You do not need the `wandb sweep` / `wandb agent` CLI; `sweep.py` calls the Python equivalents. 
   ```
   # create the sweep and run 10 trials
   python sweep.py --cfg setup/sweep/protopnet_resnet50_bioscan1m.yml --count 10

   # create it and print the id, without running anything
   python sweep.py --cfg setup/sweep/protopnet_resnet50_bioscan1m.yml

   # add another agent to an existing sweep (another terminal, or another machine)
   python sweep.py --cfg setup/sweep/protopnet_resnet50_bioscan1m.yml --id <sweep id> --count 10
   ```
   Trials run sequentially within one agent, so launch several agents against the same `--id` to parallelize.

### Time budgets

   Two flags bound a sweep by wall clock, both in fractional hours. W&B itself only caps the *number* of runs (`run_cap`), so these are enforced locally. 
   ```
   python sweep.py --cfg setup/sweep/resnet50_bioscan1m.yml --count 10 --trialtime 2
   ```
   - `--trialtime` stops each trial after N hours. The trial is sent SIGINT (then SIGKILL after a 60s grace period), so wandb still finalizes the run. Because `logger.save` writes metrics every epoch, every completed epoch survives; only the partial epoch is lost. A stopped trial reports success, so the agent keeps going.
   - `--walltime` stops the whole sweep after N hours. It is checked *between* trials, so the last trial can overrun by its own length — pair it with `--trialtime` to bound that.

   Either flag on its own is enough to start an agent; with `--count` as well, whichever limit is reached first wins.

### Running on one machine or many

   An *agent* is one `sweep.py` process that pulls configs from the sweep's queue and runs them one at a time. To parallelize, run more agents against the same sweep id. There are two ways to do that.

#### A. Create the sweep and run it right away (one agent)

   With any of `--count`, `--walltime` or `--trialtime`, `sweep.py` creates the sweep and starts an agent in the same command:
   ```
   # stop after 8 hours total, and cap each trial at 2 hours
   python sweep.py --cfg setup/sweep/resnet50_bioscan1m.yml --walltime 8 --trialtime 2

   # or bound it by number of trials instead
   python sweep.py --cfg setup/sweep/resnet50_bioscan1m.yml --count 10 --trialtime 2
   ```
   `--trialtime` on its own does not start an agent; it only sets the per-trial limit, so pair it with `--count` or `--walltime`. Use this form on a single GPU. It still prints the sweep id, so you can add more agents later with the commands in section B.

#### B. Create the sweep once, then run an agent on each of N nodes

   Use this when you have several interactive nodes, each with its own GPU (e.g. 6 nodes with one A5000 each).

   1. **Create the sweep once**, from any node or the login node. With no budget flag, this registers the sweep and prints its id without running anything:
      ```
      python sweep.py --cfg setup/sweep/resnet50_bioscan1m.yml
      # Created sweep: abc123xy
      ```
   2. **On each node**, run an agent against that id. Every node uses the same command:
      ```
      python sweep.py --cfg setup/sweep/resnet50_bioscan1m.yml --id abc123xy --walltime 8 --trialtime 2
      ```
      The agents pull different configs from W&B, so trials never overlap. Set `--walltime` to a little less than your node allocation so the agent stops cleanly before the node is reclaimed, and `--trialtime` so a single long trial can't run past it.

   Things to check for the multi-node case:
   - **`saved/` must be shared.** Every node writes into `saved/sweep-abc123xy/`, so the repo has to sit on a filesystem mounted on all nodes (here, `/usr/project/xtmp`). Trial directories are named by W&B run id, so nodes do not collide. Each agent re-copies the same `sweep.yml` and `base.yml` into the sweep directory, which is harmless because the contents are identical.
   - **One GPU per node.** Set `n_gpus: 1` in the base config. `main.py` then uses `cuda:0`, which is the node's only GPU.
   - **Several GPUs on one node.** Pin each agent to its own GPU with `CUDA_VISIBLE_DEVICES`, in a separate terminal or background job per GPU:
      ```
      CUDA_VISIBLE_DEVICES=0 python sweep.py --cfg ... --id abc123xy --walltime 8 &
      CUDA_VISIBLE_DEVICES=1 python sweep.py --cfg ... --id abc123xy --walltime 8 &
      ```
   - **Always pass `--id` on the extra nodes.** Without it, `sweep.py` creates a second, separate sweep.
   - **Budgets are per agent.** `--count` and `--walltime` bound one agent, not the whole sweep. Add `run_cap` to the spec to cap the total number of runs across all agents.
   - **Closing the sweep.** Agents ending does not close the sweep on the W&B side. Pass `--finish` to the last agent, or run `wandb sweep --stop <entity>/<project>/<id>`.

### Notes

   - **Metric names are flattened.** `trainer.metrics` is nested as `{"train": {...}, "val": {...}}`, but the wandb client preserves nesting rather than producing a single addressable key, so `Logger.save` flattens it to `train.accuracy`, `val.accuracy`, and so on. Your sweep's `metric.name` must match one of those flat keys.
   - **Trials always log to wandb.** `sweep.py` forces `log.wandb.enabled: True` and overwrites `entity`/`project` from the spec, since a sweep with no reported metric has nothing to optimize. `wandb login` must have been run.
   - **Where things land.** Everything a sweep produces is grouped under one directory, named for the wandb sweep id. Each trial is an ordinary run directory inside it, named for its wandb run id, so a run can be cross-referenced with the W&B UI by name.
   ```
   saved/sweep-<sweep id>/
     sweep.yml              copy of the spec this sweep was created from
     base.yml               copy of the base config it starts every trial from
     8cs782t4/              one per trial, laid out like any other run
       cfg.yml                this trial's resolved config
       stdout.txt
       0000/ 0001/ ...        metrics.json and checkpoints per epoch
       wandb/
     k2j9x1pq/
       ...
   ```
   A manual `--trial` invocation has no sweep id, so it falls back to `saved/sweep-<spec name>/` and still groups rather than scattering.
   - **Watch coupled parameters.** Do not sweep anything that another field has to agree with — `run.dataset.shape` must match `model.img_size`, `run.dataset.rank` / `min_samples` change the class count that `model.num_classes` encodes, and `model.prototype_shape[0]` must be a multiple of `num_classes`. `scripts/check_sweep_spec.py` (and the `check-sweep-spec` agent in `.claude/agents/`) checks these against the spec before anything launches; `main.py` itself only catches the prototype count.
   - **Reductions differ by family.** The plain classifiers' `CrossEntropy` reduces by sum, so their gradient scales with batch size and an lr range is only meaningful at a fixed `batch_size`. The prototype trainers compute their classification term with `F.cross_entropy` / `F.nll_loss` at the default mean reduction, so for them a larger batch means fewer updates per epoch, not larger ones.


### The cluster workflow

   Batches of sweeps on the Duke cluster go through the project skills and agent in `.claude/`: `check-sweep-spec` (an agent that validates a spec against its base config before launch), `launch-sweep`, `watch-sweeps`, `dry-run` and `clean-runs`. The scripts they drive (`launch_sweeps.sh`, `start_agents.sh`, `sweep_status.sh`, `best_metric.py`, `clean_runs.py`, `check_sweep_spec.py`) live in `scripts/`, so they reach the cluster checkout through the one central pull; batch manifests are in `setup/batch/`. `.claude/docs/cluster.md` records the operational details and `.claude/LESSONS.md` the mistakes that have cost runs.

# Design Choices

### *A batch is a dictionary, not a tuple.*

   Every dataset's collate returns `{"x": …, "y": …}`, plus extra keys for paired inputs (`"gen"` for a DNA barcode). Trainers read keys rather than tuple positions, so a dataset with one, two, or more inputs works without changing the trainer.

### *The model flattens its own input.*

   `torch.flatten(x, start_dim=1)` happens in the model's `forward`, not in the dataset or the trainer. The dataset then stays model-agnostic: the same MNIST loader feeds an MLP and a CNN.

### *The config file is the only interface.*

   `main.py` takes only `--cfg` (plus `--resume` and `--profile`), and every hyperparameter lives in the YAML. That is what lets `sweep.py` generate one config file per trial, and it makes every run reproducible from the `cfg.yml` saved in its run directory.

### *Every run starts and ends with an evaluation-only pass.*

   `main.py` calls `trainer.train(stage=Stage.EVAL)` before the first epoch and again before the test pass. EVAL runs the whole pipeline (data, forward, loss, logger) with no optimizer step and no epoch increment, so a broken config fails in seconds and epoch 0 records the untrained baseline. `train()` requires an explicit stage because a default once turned the "final evaluation" into an extra training epoch whose model was never saved.

### *Shuffling is decided by the split, not the config.*

   Train is always shuffled so batches are not correlated with dataset order. Val and test never are, so their metrics are reproducible and a batch position maps back to a fixed dataset index.

### *Validation is a stratified carve-out of train.*

   When a dataset publishes only a train/test partition, val is carved out of train stratified by label (`src/dataset/split.py`), seeded from the top-level `seed`. A plain random split skews small classes badly; Stanford Cars has about 40 images per class.

### *Input normalization is stated in every config.*

   Each config gives the `normalize` mean and std its model expects, and every image dataset applies it to every split. Changing to a backbone pretrained on other statistics is then a config edit, and the config can never silently disagree with what the data pipeline does.

### *Optimizer settings are one block per training stage.*

   A plain classifier trains one optimizer over every parameter, spelled `optimizer.all`. The prototype models train in stages with different parameter groups — warm (add-on and prototypes), joint (trunk, add-on and prototypes), last layer, plus Deformable ProtoPNet's pre-offset stage — so each stage is its own block under `optimizer`, named at the same level as `all` would be. The two shapes cannot be confused when reading or parsing a config, and `--resume` knows from the shape which optimizer files an epoch must hold.

### *A model with several parts is one module with a nested config.*

   A GAN's generator and discriminator live in one wrapper `nn.Module` (`GAN`, with `GAN.Generator` and `GAN.Discriminator` as nested classes), and the config nests the same way, as in the `gan` branch's `setup/cfg/gan_on_mnist.yml`:
   ```
   model:
     name: "gan"
     generator:
       dimensions: [128, 256, 784]
       normalizations: [True, True]
       activations: ["relu", "sigmoid"]
     discriminator:
       dimensions: [784, 256, 128, 1]
       normalizations: [False, True, False]
       activations: ["relu", "relu", ""]
   ```
   `init_model` then needs one `case`, which passes each nested section to its part's constructor, and the whole model saves and loads as one checkpoint.

### *Scalars are logged every epoch, tensors and figures periodically.*

   Losses and other scalar metrics go to `metrics.json` (and wandb) every epoch, so no epoch is ever missing from a curve. Weight and gradient histograms run every `log.diagnose.every` epochs, and each figure on its own `log.visualize.<name>.every`, because they are larger. All of it is done in the logger; figures are trainer methods that return a matplotlib figure, which the logger saves or uploads.

### *The head's input width is measured, not configured.*

   The CNN runs one dry forward pass of a zero tensor of shape `(1, in_channels, in_size, in_size)` through the conv stack and sizes its first head layer from the result. Editing the block list or the input size therefore cannot leave the head disagreeing with the conv stack. The probe runs in `eval()` mode so it does not fold itself into BatchNorm's running statistics.

### *A block keeps its spatial size; only pooling downsamples.*

   Every conv uses padding `kernel // 2`, so the output has the input's height and width, and the `pools` list alone decides the downsampling. The resolution at each block can be read straight off the config (32 → 16 → 8 here).

### *A conv followed by BatchNorm has no bias.*

   BatchNorm subtracts the batch mean of each channel, so a conv bias in front of it is cancelled exactly and only adds parameters. The conv is built with `bias=not normalize`.

### *Kaiming initialization, with BatchNorm starting as the identity.*

   Convs and linear layers use Kaiming-normal initialization for the ReLU-family activations, with zero biases, and every BatchNorm starts with weight 1 and bias 0. Activations then keep roughly unit scale through the stack at the start of training.

### *Every trunk exposes the same interface.*

   `ResNet`, `VGG` and `DenseNet` all provide `backbone()` (the feature extractor, a 7 × 7 map for a 224 px input), `out_channels`, `conv_info()` and `num_layers()`, and an optional `fc` head. A model built on top of a trunk, such as a prototype layer, then works with any of them, and reads the trunk's width from `out_channels` instead of scanning for the last convolution, which is wrong for a DenseNet (its last conv emits the growth rate, 32 channels, not the block's 1024).

### *Pretrained weights load strictly.*

   Loading a published checkpoint fails if any trunk weight is missing or left over; only the classifier head may stay unloaded. A lenient load hides key mismatches: the iNaturalist ResNet-50 checkpoint names its weights `backbone.*`, nothing matched, and every run "pretrained" on it was in fact trained from random initialization until this check went in. That checkpoint ends `layer4` in BBN's two parallel branches; the conventional-learning branch is loaded as `layer4.2` and the re-balancing branch is dropped, as ProtoTree does.

### *Similarity is a cosine, computed as a 1×1 convolution of L2-normalised patches and prototypes.*

   Once both sides are normalised along the channel axis, a 1×1 convolution *is* the cosine, so there is no (B, P, D, H, W) broadcast to materialise and no ‖x‖² + ‖p‖² − 2⟨x, p⟩ rewrite to be careful about. Normalising the prototypes rather than constraining them is what keeps push exact: a prototype set equal to a real patch scores cosine 1, whatever that patch's magnitude.

### *A prototype is a single latent patch.*

   `prototype_shape` must be `[P, D, 1, 1]`, and anything else is refused at construction. The cosine is taken over the channel dimension of one patch, so a prototype is a point in latent space, not a patch template, and its evidence in an image is one location. (Deformable ProtoPNet is the deliberate exception: its prototype is a small grid of parts whose positions are predicted per image.)

### *ProtoTree's add-on stack has no sigmoid.*

   A sigmoid puts every patch in the positive orthant, where all cosines crowd toward 1 and the routing probabilities lose their spread; the reference implementation refuses to build a tree with one. ProtoPNet keeps its sigmoid because its head is a learned linear layer, not a probability.

### *The last layer starts at +1 for a prototype's own class and −0.5 elsewhere.*

   `set_last_layer_incorrect_connection(-0.5)` runs at construction, and the initialisation is load-bearing: the source records that learning fails without it. The `l1` term then penalises the wrong-class weights for the rest of training.

### *ProtoPNet pushes onto its own class; ProtoTree pushes onto any patch, and only on a copy.*

   A ProtoPNet prototype belongs to a class, so it may only be projected onto images of that class, and the projected prototypes are what training continues from. A tree prototype belongs to a branch rather than a class, so it takes the strongest patch anywhere. And following the reference, ProtoTree never projects the model it is training: prototypes stay free vectors, and projection is an evaluation-time question about how much accuracy survives being pinned to real patches. `push.in_place` gives the destructive push instead.

### *Accuracy is reported balanced, and ProtoTree's is hard-routed.*

   BIOSCAN is long-tailed, so plain accuracy is dominated by the common labels; every trainer also reports balanced accuracy, the mean per-class recall, and the sweeps optimise it. A ProtoTree is read as an explanation by sending each image down one path to one leaf, so its headline number is hard-routed balanced accuracy; the soft mixture over all leaves is a different model and is not comparable.

### *Only the training split is rebalanced.*

   With `balance` on, train is resampled to a fixed quota per label — oversampling the tail, undersampling the head, at the split's original size — so the classifier cannot score well on raw frequencies while ignoring the tail. Val, test and push keep the real frequencies, so the metrics describe the actual distribution and push projects onto real images.

### *Trunks are staged with their provenance, and load only on an exact key match.*

   A prototype model starts from a classifier trained on the same data, copied (not symlinked: sweep directories get pruned) to `saved/backbones/<dataset>_<arch>/` with a `source.json` recording where it came from. `scripts/stage_backbone.py` is the only thing that writes it, because writing it by hand let three different schemas in; `scripts/audit_backbones.py` loads every staged trunk to keep it that way. On load the classifier head is dropped and the remaining keys must match the trunk exactly, so a mismatched checkpoint fails loudly instead of training on a half-random trunk.
