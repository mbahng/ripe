# ProtoPNet and ProtoTree

   Interpretable "this looks like that" classifiers on CUB-200: ProtoPNet and ProtoTree on a ResNet-34 trunk, built on `main`'s config, dataset, logging, checkpointing and sweep machinery. Both train in three stages (a warm-up with the trunk frozen, a joint stage, a last-layer stage) with a push step that moves each prototype onto the nearest patch of a real training image.

   Each figure is an animation of the `predict_batch.png` that a run saves into `saved/<run>/<epoch>/` (every epoch here, by `log.visualize`), from the untrained epoch 0 up to the epoch with the best val accuracy (tracked by `log.save_best`, which also links `saved/<run>/best_val.accuracy` to that epoch). The gif is assembled afterwards from those saved frames, and copied into `saved/fig/` so it lives in the repo; the code itself writes only the frames. Each frame is thirty val images spread evenly over the val set, the same ones every epoch, each tile showing the image with its predicted class underneath, bordered and tinted green when right and red when wrong. The table under it is that run's final epoch, which can come after the best one, so its val accuracy can sit a little below the best. Loss is the cross-entropy (the negative log likelihood, for ProtoTree) per sample, without the cluster, separation and L1 terms; the train numbers come from the closing evaluation pass over the train split, which is still augmented, so train accuracy can sit below val. Times are the wall clock of the whole `python main.py` call on an RTX 5070 Ti, data loading and startup included. Every run is on the GPU (`n_gpus: 1`), so a rerun varies by a few tenths of a point, because cuDNN's kernels are not deterministic. The runs are short (36 epochs), so the accuracies are far below what these models reach when trained for hundreds. ProtoTree is the weaker of the two here for a further reason: a depth-6 tree has 64 leaves for 200 species, so each leaf has to cover several of them (the reference uses depth 9 on CUB-200), and it is far from converged after 36 epochs.

### ProtoPNet (ResNet-34) on CUB-200

   ```
   python main.py --cfg setup/cfg/protopnet/protopnet_cub200.yml
   ```
   ![image](saved/fig/protopnet_cub200.gif)

   | split | accuracy | loss |
   |---|---|---|
   | train | 0.8999 | 0.3197 |
   | val | 0.6168 | 1.6524 |
   | test | 0.6167 | 1.6130 |

   Best val accuracy 0.6168 at epoch 36 (the run's last epoch is 36); total time 6 min 25 s on an RTX 5070 Ti.

### ProtoTree (ResNet-34, depth 6) on CUB-200

   ```
   python main.py --cfg setup/cfg/prototree/prototree_cub200.yml
   ```
   ![image](saved/fig/prototree_cub200.gif)

   | split | accuracy | loss |
   |---|---|---|
   | train | 0.0367 | 4.0233 |
   | val | 0.0187 | 4.1226 |
   | test | 0.0316 | 4.1169 |

   Best val accuracy 0.0247 at epoch 30 (the run's last epoch is 36); total time 4 min 40 s on an RTX 5070 Ti.

# Setup

## Environment

   ```
   # create the environment and install the dependencies in requirements.txt
   uv venv --python=3.13
   uv pip install -r requirements.txt
   ```

## Config

   A run is described entirely by one YAML file. This is `setup/cfg/mlp_mnist.yml`:
   ```
   name: ""
   seed: 0
   n_gpus: 1                           # 0 = cpu, 1 = cuda:0, >1 = multi-gpu

   run: 
     dataset: 
       name: "mnist"
       shape: [28, 28]                 # must match model.dimensions[0] = 28*28
       normalize:                      # MNIST is single-channel, so one value per key
         mean: [0.1307]
         std: [0.3081]
       augmentation:                   # online, train split only. 0 disables a step.
         rotation: 10                  # degrees
         translate: 0.1                # max shift, as a fraction of width/height
         scale: 0.1                    # zoom, +/- this fraction
         shear: 5                      # degrees
       split: [0.6, 0.2, 0.2]
       train: 
         subsample: 1.0
         batch_size: 32
         num_workers: 8
         persistent_workers: True
         pin_memory: True
       val: 
         subsample: 1.0
         batch_size: 32
         num_workers: 8
         persistent_workers: True
         pin_memory: True
       test: 
         subsample: 1.0
         batch_size: 32
         num_workers: 8
         persistent_workers: True
         pin_memory: True

     epoch: 0
     total_epochs: 10

     model:
       name: "mlp"
       checkpoint: ""
       dimensions: [784, 512, 256, 128, 64, 10] 
       normalizations: [True, False, True, False, True] # ambiguous whether batch or layer, but clear depending on CV or NLP
       activations: ["relu", "leaky_relu", "relu", "relu", "relu"]

     loss: 
       name: "ce"
       label_smoothing: 0.01

     optimizer: 
       all:
         name: "sgd"
         checkpoint: "" 
         lr: 1e-3
         momentum: 0.0
         betas: [0.9, 0.999]
         weight_decay: 0.0

   log:
     savedir: ""
     checkpoint: 
       every: 1
       model: True 
       optimizer: True
     save_best:                        # each entry states its direction: max or min
       - val.accuracy: max
     visualize:                        # one key per figure, named after the trainer method that draws it
       predict_batch:
         every: 1
     diagnose: 
       every: 1
       weights: True 
       gradients: True 
     wandb: 
       enabled: False 
       entity: "bahngmc-duke-university" 
       project: ""
   ```

   **Top level**
   - `name`: the run directory under `saved/`. Empty means a timestamp is generated. A name that already exists is refused, so a run is never overwritten. `setup/cfg/__init__.py`: `Config.__init__`, `Config._create_name`.
   - `seed`: seeds `random`, NumPy and torch (CPU and CUDA), and is copied to `run.dataset.seed`, which seeds the stratified train/val split. `setup/cfg/__init__.py`: `Config.set_seed`.
   - `n_gpus`: `0` runs on CPU, `1` on `cuda:0`. `>1` marks the run as distributed, which `main.py` does not implement. `main.py`: `main`; `setup/cfg/__init__.py`: `Config._set_distributed_status`.

   **`run.dataset`**: read by `src/dataset/__init__.py`: `init_dataset`, `init_dataloader`, and the dataset's own factory (`src/dataset/mnist.py`: `mnist`).
   - `name`: which dataset factory to call (`mnist`, `cifar10`, `bioscan1m`, …). `init_dataset`.
   - `shape`: images are resized to this. It must match what the model expects (`model.dimensions[0]` = 28 × 28 for this MLP); nothing checks it. `mnist`.
   - `normalize.mean`, `normalize.std`: per-channel statistics applied to every split after `ToTensor`. There are no hidden defaults. `mnist`.
   - `augmentation`: online, train split only, redrawn every epoch; `0` disables a step. The keys a dataset accepts are its own: MNIST takes `rotation` (degrees), `translate` and `scale` (fractions), `shear` (degrees). `src/dataset/mnist.py`: `augmentations`.
   - `split`: train/val/test fractions. MNIST has no published val split, so val is carved out of train, stratified by label. `src/dataset/split.py`: `stratified_indices`.
   - `<split>.subsample`: fraction of that split to keep, in `(0, 1]`. An extra split a dataset returns (BIOSCAN's `push`, a second view of the train images) is subsampled like train. `init_dataset`.
   - `<split>.batch_size`, `<split>.num_workers`: per-split `DataLoader` settings. `init_dataloader`.
   - `<split>.pin_memory`, `<split>.persistent_workers`: per-split `DataLoader` settings. `init_dataloader`.
   - There is no shuffle key: train is always shuffled and val/test never are. `init_dataloader`.

   **`run.epoch`, `run.total_epochs`**
   - `epoch`: the epoch to start from; `0` for a fresh run, and set from the checkpoint on `--resume`. `setup/cfg/__init__.py`: `Config._prepare_cfg_from_checkpoint`.
   - `total_epochs`: the run trains epochs `epoch + 1 … total_epochs − 1`, after an evaluation-only epoch 0 and before a final evaluation-only pass with the test set. `src/trainer/supervised.py`: `SupervisedTrainer.run`; `main.py`: `main`.

   **`run.model`**: read by `src/model/__init__.py`: `init_model`, which dispatches on `name`. Which trainer runs is chosen from the same `name` (`src/trainer/base.py`: `Trainer.__new__`).
   - `name`: `mlp`, `cnn`, `resnet18`/`34`/`50`/`101`/`152` (and `resnet50[pretraining=inaturalist]`), `vgg11`/`13`/`16`/`19` with or without `_bn`, or `densenet121`/`161`/`169`/`201`.
   - `checkpoint`: path to a `model.pt` to load before training; empty for random init. `init_model`.
   - `dimensions`: layer widths, input first and number of classes last. `src/model/mlp.py`: `MLP`.
   - `normalizations`: one flag per layer; `True` adds a `BatchNorm1d` after that layer's `Linear`. `MLP`.
   - `activations`: one per layer, by name (`relu`, `leaky_relu`, `""` for none, …). `MLP`; `src/utils.py`: `activation`.

   The CNN (`setup/cfg/cnn/cnn_cifar10.yml`) takes these keys instead:
   - `in_channels`, `in_size`: input channels and spatial size (3 and 32 for CIFAR-10). `in_size` is used only to measure the head's input width. `src/model/cnn.py`: `CNN.__init__`, `CNN._feature_width`.
   - `channels`: output channels of each conv block, one entry per block; its length is the number of blocks. `CNN.__init__`.
   - `kernel_sizes`: one per block. Padding is `kernel // 2`, so a block keeps the spatial size. `CNN.__init__`.
   - `normalizations`: one flag per block; `True` adds a `BatchNorm2d` and drops that conv's bias. `CNN.__init__`.
   - `activations`: one per block, by name (`relu`, `leaky_relu`, …). `CNN.__init__`; `src/utils.py`: `activation`.
   - `pools`: one per block; a value above 1 adds a `MaxPool2d` of that size, `0` or `1` adds none. Here 32 → 16 → 8. `CNN.__init__`.
   - `kernel_sizes`, `normalizations`, `activations` and `pools` must all have as many entries as `channels`; the constructor raises otherwise. `CNN.__init__`.
   - `dimensions`: widths of the MLP head after the conv stack, ending with the number of classes. Hidden layers use ReLU; the last layer outputs logits. `CNN.__init__`.
   - `dropout`: dropout probability after each hidden head layer; `0` adds none. `CNN.__init__`.

   The ResNet, VGG and DenseNet trunks (`setup/cfg/{resnet,vgg,densenet}/`) take only:
   - `num_classes`: width of the linear head on the pooled trunk features; `0` gives the bare trunk. `src/model/resnet.py`: `ResNet`; `src/model/vgg.py`: `VGG`; `src/model/densenet.py`: `DenseNet`.
   - Every trunk starts from published pretrained weights: ImageNet for all of them, and BBN's iNaturalist 2017 checkpoint for `resnet50[pretraining=inaturalist]`. They are downloaded to `src/model/pretrained/` on first use, and loading fails if any trunk weight is missing or left over. `checkpoint` then loads a `model.pt` of your own on top. `init_model` and each trunk's constructor.

   **`run.loss`**: read by `src/loss/loss.py`: `init_loss`.
   - `name`: `ce` (cross-entropy) or `mse`. Both reduce by **sum**, so the gradient scales with `batch_size`. `CrossEntropy`, `MSE`.
   - `label_smoothing`: passed to `F.cross_entropy`. `CrossEntropy`.

   **`run.optimizer.all`**: one optimizer over every parameter. Read by `src/optimizer/__init__.py`: `init_optimizer`.
   - `name`: `sgd` or `adam`.
   - `lr`, `weight_decay`: cast with `float()`, so `1e-3` works even though YAML reads it as a string.
   - `momentum`: SGD only.
   - `betas`: Adam only.
   - `checkpoint`: path to an `optimizer.pt` to restore; set automatically on `--resume`.

   **`log`**: read by `src/logger.py`: `Logger`.
   - `savedir`: overwritten with `saved/<name>`; the value in the file is ignored. `setup/cfg/__init__.py`: `Config.__init__`.
   - Metrics are written to `<epoch>/metrics.json` (and wandb) every epoch; there is no key for it. `Logger.save`.
   - `checkpoint.every`, `checkpoint.model`, `checkpoint.optimizer`: save `model.pt` / `optimizer.pt` every N epochs. Both must have been on for `--resume` to find an epoch to restart from. `Logger.save`.
   - `save_best`: a list of `{metric: max}` or `{metric: min}` entries, one per flattened metric (`val.accuracy`, `val.average_loss`, ...) whose best epoch to keep. The direction is mandatory: a bare `val.accuracy` raises, because whether higher or lower is better is not something to guess. Whenever a metric strictly improves, `saved/<run>/best_<metric>` is repointed at that epoch (e.g. `best_val.accuracy -> 0004`), and that epoch gets a checkpoint (`model.pt`, plus `optimizer.pt` if `checkpoint.optimizer`) and every `visualize` figure, even where `checkpoint.every` or a figure's `every` would have skipped it. What was written only because the epoch was best is deleted once no `best_*` link points at it, so each metric costs at most one extra epoch; scheduled checkpoints and figures are never deleted, nor is the epoch a `--resume` started from. `--resume` reads the current bests back from the links. `Logger._update_best`.
   - `visualize.<name>.every`: draw the figure `<name>` every N epochs and save it as `<epoch>/<name>.png` (and to wandb when it is on). `<name>` is the trainer method that returns a matplotlib figure, so a trainer offers as many figures as it has such methods and each config chooses its own schedule for each. A classifier has `predict_batch`: 30 val images spread over the val set, the same ones every epoch, each tile bordered and tinted green when the prediction is right and red when wrong. Drawing a figure never changes the training that follows, because the random state is restored afterwards. `Logger._visualize`, `SupervisedTrainer.predict_batch`.
   - `diagnose.every`: how often the weight and gradient histograms below are logged. `Logger.save`.
   - `diagnose.weights`, `diagnose.gradients`: per-parameter histograms, sent to wandb only. `Logger.save`, `_histogram`.
   - `abandon` (optional; `epoch`, `metric`, `below`): stop a run whose flattened metric (e.g. `val.accuracy`) is still below a threshold at a given epoch. Used by sweeps. `Logger.save`.
   - `wandb.enabled`, `wandb.entity`, `wandb.project`: log metrics to Weights & Biases. `Logger.__init__`.

### What this family adds

   ProtoPNet and ProtoTree (`setup/cfg/protopnet/`, `setup/cfg/prototree/`) train in three stages and read these keys on top of the ones above. The dataset must publish a push split (`cub200`, `bioscan1m` and `caninv` do); any other dataset raises when the trainer is built.

   **`run.epoch`, `run.warm_epochs`, `run.joint_epochs`, `run.last_only_epochs`, `run.push_every`, `run.push_visualize`** (instead of `total_epochs`). `src/trainer/protopnet.py`: `ProtoPNetTrainer.run`.
   - `warm_epochs`, `joint_epochs`, `last_only_epochs`: the three stage lengths. Warm trains the add-on layers, prototypes and last layer with the trunk frozen; joint trains everything; last-only trains the last layer after the final push. A run has `warm_epochs + joint_epochs + last_only_epochs` training epochs.
   - `push_every`: push before every N-th epoch of the joint stage (`0` = only the final push). A push is not an epoch: it adds no epoch directory, and the epoch that follows it is trained as usual.
   - `epoch`: the epoch to start from, which also decides the stage on `--resume`: stage boundaries are absolute epoch numbers, so a resumed run continues in whichever stage it stopped in.
   - `push_visualize`: send the first 64 prototypes' activation overlays to wandb at every push; needs `log.wandb.enabled`.
   - `dataset.push`: optional `batch_size`, `num_workers`, `pin_memory`, `persistent_workers` of the push loader; absent, it borrows `dataset.train`'s. The push split is the train images with the val/test pipeline, no augmentation. `src/dataset/__init__.py`: `init_dataloader`.

   **`run.model`** (`name: protopnet`; `src/model/protopnet.py`: `ProtoPNet`)
   - `backbone`: any trunk `init_model` builds with `num_classes: 0` that exposes `out_channels` and `conv_info()`, which today means `resnet18` … `resnet152`. Pretrained weights, loaded strictly, as for the classifiers.
   - `img_size`: the input side length; it sets the receptive-field geometry and must equal `run.dataset.shape`, which the trainer asserts.
   - `prototype_shape`: `[prototypes, dimension, 1, 1]`. The number of prototypes must be a multiple of `num_classes`; prototype `j` belongs to class `j // (prototypes / num_classes)`.
   - `incorrect_strength`: the initial last-layer weight from a prototype to every class but its own (its own class starts at `+1`).
   - `num_classes`: width of the last layer; it must match the dataset, which nothing checks.

   **`run.model`** (`name: prototree`; `src/model/prototree.py`: `ProtoTree`)
   - `backbone`, `img_size`, `num_classes`: as above.
   - `depth`: a complete binary tree with `2^depth − 1` branches, one prototype each, and `2^depth` leaves.
   - `hdim`: the prototype dimension.

   **`run.loss`**: `src/loss/loss.py`: `init_loss`.
   - `name: protopnet` returns the four terms of `ProtoPNetLoss`, weighted by `ce`, `cluster`, `separation` and `l1`; the objective is their weighted sum. The reference's `separation` is negative, so that term is maximised.
   - `name: nll` (ProtoTree): the negative log likelihood of the leaf mixture, weighted by `ce`.
   - Unlike the classifiers' `CrossEntropy`, these reduce by **mean** over the batch, so the learning rates are the reference's and do not scale with `batch_size`.

   **`run.optimizer`**: one optimizer per stage instead of `all`. `src/optimizer/__init__.py`: `init_optimizer`.
   - `warm.{addon,prototype}`, `joint.{backbone,addon,prototype}`: `lr` (and `weight_decay`, except for prototypes) of each parameter group. `warm` has no `backbone` group, since the trunk is frozen there. `last_layer.lr`: ProtoPNet's last layer, or ProtoTree's leaf distributions.
   - `<stage>.name` is `adam`. `<stage>.checkpoint`: that stage's optimizer file to restore, set automatically on `--resume`.

   **`log`**
   - `checkpoint.every`, `checkpoint.model`, `checkpoint.optimizer`: save `model.pt` and `warm_optimizer.pt`, `joint_optimizer.pt`, `last_layer_optimizer.pt` every N epochs. `--resume` only restarts from an epoch that has all four. `Logger._save_checkpoint`.
   - `visualize.predict_batch`: the classifiers' figure, drawn from the class scores. `ProtoPNetTrainer.predict_batch`.

# Run

## A single run

   ```
   # train from scratch
   python main.py --cfg setup/cfg/protopnet/protopnet_cub200.yml

   # continue a run from its newest epoch that saved both model.pt and optimizer.pt
   python main.py --cfg saved/<name>/cfg.yml --resume

   # print a CPU/GPU bottleneck report at the end
   python main.py --cfg setup/cfg/protopnet/protopnet_cub200.yml --profile
   ```
   Each run writes `saved/<name>/`: the resolved `cfg.yml`, `stdout.txt`, and one directory per epoch with `metrics.json` and any checkpoints and figures.

## Debugging

   Set `num_workers: 0` on every split in your config when running under a debugger, since debugpy attaches a separate debug session to each forked DataLoader worker and breakpoints in dataset code only land when that code runs in the main process.

## Hyperparameter Sweeps

   `sweep.py` drives [W&B sweeps](https://docs.wandb.ai/guides/sweeps). `main.py` deliberately takes only `--cfg`, so rather than passing sampled hyperparameters as arguments, each trial gets its own generated config file. A sweep spec names a base config and a search space over dot paths into it: 
   ```
   name: mlp_mnist_lr              # sweep name; also the subdirectory trial configs land in
   base_config: setup/cfg/mlp_mnist.yml
   entity: "your-entity"
   project: "ripe"

   method: bayes                   # grid | random | bayes
   metric:
     name: val.accuracy            # see the note on metric names below
     goal: maximize

   parameters:                     # keys are dot paths into the trial config
     run.optimizer.all.lr:
       distribution: log_uniform_values
       min: 1.0e-5
       max: 1.0e-2
     run.dataset.augmentation.rotation:
       values: [0, 10, 20]
   ```
   Put it in `setup/sweep/`, then create the sweep and run an agent in one go. You do not need the `wandb sweep` / `wandb agent` CLI; `sweep.py` calls the Python equivalents. 
   ```
   # create the sweep and run 10 trials
   python sweep.py --cfg setup/sweep/mlp_mnist_lr.yml --count 10

   # create it and print the id, without running anything
   python sweep.py --cfg setup/sweep/mlp_mnist_lr.yml

   # add another agent to an existing sweep (another terminal, or another machine)
   python sweep.py --cfg setup/sweep/mlp_mnist_lr.yml --id <sweep id> --count 10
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
   - **Watch coupled parameters.** Do not sweep anything that another field has to agree with — `run.dataset.shape` must match `model.in_size`, and `run.dataset.rank` / `min_samples` change the class count that `model.num_classes` (or `dimensions[-1]`) encodes. Nothing validates this, so the run will fail partway in.
   - **Losses reduce by sum.** `CrossEntropy` uses `reduction='sum'`, so the gradient scales with batch size and a learning-rate range is only meaningful for a fixed `batch_size`. Rescale the range if you change it.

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

### *Optimizer settings sit under an `all` key.*

   One optimizer over every parameter is `optimizer.all`. The extra level lets a model that trains parameter groups on separate schedules (ProtoPNet's warm, joint, and last-layer phases) name those groups at the same level, without the two shapes being ambiguous to read or to parse.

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

### *A prototype model trains in stages, each with its own optimizer.*

   Warm-up, joint and last-layer training freeze and thaw different parts of the model and want different learning rates, so each stage has its own optimizer over its own parameter groups (`run.optimizer.warm`, `joint`, `last_layer`) and its own checkpoint file, rather than one `all` optimizer with a schedule. The trainer's `Stage` enum has one member per stage plus `EVAL`, and `train(stage=…)` freezes what the stage does not train, picks its optimizer and takes its step.

### *A push is not an epoch.*

   Pushing moves each prototype onto the nearest latent patch of a real training image; it is not gradient descent and it costs accuracy for a while afterwards. It adds no epoch directory and does not advance the epoch counter, so epoch `n` is always the `n`-th training pass and the stage boundaries (absolute epoch numbers) stay valid after a `--resume`. The old branch spent a push in place of a joint epoch, which made the counter lag the loop by one per push and broke resuming.

### *The prototype losses reduce by mean.*

   The classifiers reduce by sum, which ties the learning-rate range to the batch size. ProtoPNet's learning rates and the reference's cluster, separation and L1 coefficients were tuned under mean reduction, and the cluster and separation terms are means over samples by construction, so the prototype losses are means too and the reference numbers carry over unchanged. Every reported number is a per-sample mean.

### *Prototypes are ordered by index, never by set iteration.*

   A ProtoTree owns a prototype per branch. The branch-to-prototype map and the registered node list are built in index order, because iterating a Python set orders objects by hash, which changes from run to run and would load a checkpoint's prototypes into different branches.
