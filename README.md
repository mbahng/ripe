# GAN

   An implementation of variants of GANs.

   Each figure is what the run writes to `saved/<run>/<epoch>/` at its last epoch (`log.visualize` asks for it every epoch in both configs): the `sample` grid for MNIST and the `distribution` plot (generated vs true samples, and the discriminator's D(x)) for moons.

### MNIST

   ```
   python main.py --cfg setup/cfg/gan_on_mnist.yml
   ```
   ![image](saved/fig/mnist.png)

   | split | discriminator loss | generator loss |
   |---|---|---|
   | train | 16.0285 | -6.8798 |
   | val | 6064.1453 | -5987.7839 |
   | test | 6003.8755 | -6022.3536 |

   Lowest val generator loss -5987.7839 at epoch 9 (the run's last epoch is 9); total time 42 s on an RTX 5070 Ti. Each loss is the sum of the per-batch losses over one pass, so it scales with the number of batches in the split: train, val and test are not comparable with each other, and the two losses of a GAN oppose each other, so neither says how good the samples are.

### Moons

   ```
   python main.py --cfg setup/cfg/gan_on_moons.yml
   ```
   ![image](saved/fig/moons.png)

   | split | discriminator loss | generator loss |
   |---|---|---|
   | train | 151.5089 | -38.4038 |
   | val | 114.8993 | -57.0169 |
   | test | 114.4322 | -57.1569 |

   Lowest val generator loss -67.2230 at epoch 0, the untrained generator (the run's last epoch is 9); total time 10 s on an RTX 5070 Ti. The criterion picks the untrained model because a GAN's losses do not rank epochs; the figure is the last epoch. Each loss is the sum of the per-batch losses over one pass, so it scales with the size of the split.

# Setup

## Environment

   ```
   # create the environment and install the dependencies in requirements.txt
   uv venv --python=3.13
   uv pip install -r requirements.txt
   ```

## Config

   A run is described entirely by one YAML file. This is `setup/cfg/gan_on_mnist.yml`:
   ```
   name: ""                          # run name, empty = timestamp
   n_gpus: 0                         # 0 = cpu, 1 = cuda:0, >1 = multi-gpu setup
   seed: 1

   run: 
     dataset: 
       name: "mnist"
       shape: [28, 28]                 # must match model.discriminator.dimensions[0] = 28*28 and the generator output
       normalize:                      # identity: the generator ends in a sigmoid, so the data stays in [0, 1]
         mean: [0.0]
         std: [1.0]
       augmentation:                   # online, train split only. 0 disables a step.
         rotation: 0
         translate: 0
         scale: 0
         shear: 0
       split: [0.6, 0.2, 0.2]          # train/val/test fractions; for datasets with a published test split only the first two are used, to carve val out of train
       train: 
         subsample: 1.0                # float in (0, 1], fraction of the split to use
         batch_size: 32
         num_workers: 1
         persistent_workers: True
         pin_memory: True
       val: 
         subsample: 1.0
         batch_size: 32
         num_workers: 1
         persistent_workers: True
         pin_memory: True
       test: 
         subsample: 1.0
         batch_size: 32
         num_workers: 1
         persistent_workers: True
         pin_memory: True

     epoch: 0
     total_epochs: 10
     n_critic: 1                     # discriminator steps per generator step

     model:                            # generator maps latent dimensions[0] to data space; discriminator maps data to a logit
       name: "gan"
       checkpoint: ""
       generator: 
         dimensions: [128, 256, 784]
         normalizations: [True, True] 
         activations: ["relu", "sigmoid"]
       discriminator: 
         dimensions: [784, 256, 128, 1]
         normalizations: [False, True, False] 
         activations: ["relu", "relu", ""]     # last layer is linear: the discriminator outputs a logit, the trainer applies logsigmoid

     loss: 
       name: "adversarial"             # the trainer computes the minimax losses inline; this entry is not used by GANTrainer

     optimizer: 
       all:                            # one Adam over both networks; toggle_grad picks which one a step updates
         name: "adam"                  # sgd, adam 
         checkpoint: ""                # checkpoint path to optimizer
         lr: 2.0e-4                    # learning rate
         momentum: 0.0                 # momentum, only relevant for SGD
         betas: [0.5, 0.999]           # betas, relevant only for Adam
         weight_decay: 0.0

   log:
     savedir: ""                       # dummy, will be overrided by saved/name 
     checkpoint: 
       every: 1
       model: True 
       optimizer: True
     save_best:                        # each entry states its direction: max or min
       - val.generator_loss: min
     visualize:                        # one key per figure, named after the trainer method that draws it
       sample:                         # grid of generated images (image datasets only)
         every: 1
     diagnose: 
       every: 1
       weights: True 
       gradients: True 
     wandb: 
       enabled: True
       entity: "bahngmc-duke-university" 
       project: ""
   ```

   `setup/cfg/gan_on_moons.yml` differs only in: `dataset.name: "moons"` with no `shape`, `normalize` or `augmentation` (the toy factory reads none of them), `n_critic: 2`, a generator `[64, 32, 16, 2]` ending linear and a discriminator `[2, 32, 16, 1]`, both without BatchNorm, `log.visualize` asking for `distribution` (generated vs true samples and the discriminator's D(x) heatmap, 2-D datasets only) instead of `sample`, and `wandb.project: "689"`.

   **Top level**
   - `name`: the run directory under `saved/`. Empty means a timestamp is generated. A name that already exists is refused, so a run is never overwritten. `setup/cfg/__init__.py`: `Config.__init__`, `Config._create_name`.
   - `seed`: seeds `random`, NumPy and torch (CPU and CUDA), and is copied to `run.dataset.seed`, which seeds the stratified train/val split. `setup/cfg/__init__.py`: `Config.set_seed`.
   - `n_gpus`: `0` runs on CPU, `1` on `cuda:0`. `>1` marks the run as distributed, which `main.py` does not implement. `main.py`: `main`; `setup/cfg/__init__.py`: `Config._set_distributed_status`.

   **`run.dataset`**: read by `src/dataset/__init__.py`: `init_dataset`, `init_dataloader`, and the dataset's own factory (`src/dataset/mnist.py`: `mnist`; `src/dataset/toy.py`: `moons`).
   - `name`: which dataset factory to call (`mnist`, `moons`, …). `init_dataset`.
   - `shape`: images are resized to this. It must match the discriminator's input `model.discriminator.dimensions[0]` (28 × 28) and the generator's output `model.generator.dimensions[-1]`; nothing checks it. `mnist`.
   - `normalize.mean`, `normalize.std`: per-channel statistics applied to every split after `ToTensor`. Here the identity (mean 0, std 1), because the generator ends in a sigmoid, so real images have to stay in [0, 1] to be comparable with generated ones. `mnist`.
   - `augmentation`: online, train split only, redrawn every epoch; `0` disables a step. MNIST takes `rotation` (degrees), `translate` and `scale` (fractions), `shear` (degrees); all are off here. `src/dataset/mnist.py`: `augmentations`.
   - `split`: train/val/test fractions. MNIST has no published val split, so val is carved out of train, stratified by label. `src/dataset/split.py`: `stratified_indices`. Moons is unlabeled, so it is split with `random_split` by the same fractions, reproducible through the global torch seed. `src/dataset/toy.py`: `_split`.
   - `<split>.subsample`: fraction of that split to keep, in `(0, 1]`. `init_dataset`.
   - `<split>.batch_size`, `<split>.num_workers`: per-split `DataLoader` settings. `init_dataloader`.
   - `<split>.pin_memory`, `<split>.persistent_workers`: per-split `DataLoader` settings. `init_dataloader`.
   - There is no shuffle key: train is always shuffled and val/test never are. `init_dataloader`.

   **`run.epoch`, `run.total_epochs`, `run.n_critic`**: read by `src/trainer/gan.py`: `GANTrainer`.
   - `epoch`: the epoch to start from; `0` for a fresh run, and set from the checkpoint on `--resume`. `setup/cfg/__init__.py`: `Config._prepare_cfg_from_checkpoint`.
   - `total_epochs`: the run trains epochs `epoch + 1 … total_epochs − 1`, after an evaluation-only epoch 0 and before a final evaluation-only pass with the test set; the README figures are from the last training epoch, 9. `GANTrainer.run`; `main.py`: `main`.
   - `n_critic`: discriminator steps per generator step. Within each run of `n_critic + 1` consecutive batches, the first trains the generator and the rest the discriminator. `GANTrainer._train`.

   **`run.model`**: read by `src/model/__init__.py`: `init_model` (`case "gan"`), which builds `src/model/gan.py`: `GAN`. Which trainer runs is chosen from the same `name` (`src/trainer/base.py`: `Trainer.__new__`).
   - `name`: `gan`.
   - `checkpoint`: path to a `model.pt` (both networks) to load before training; empty for random init. `init_model`.
   - `generator.dimensions`: layer widths, latent dimension first and data dimension last; `GAN.Generator.sample` draws `z ~ N(0, I)` of size `dimensions[0]` on the generator's own device. `GAN.Generator`.
   - `discriminator.dimensions`: layer widths, data dimension first and `1` last. The discriminator flattens its input in `forward`. `GAN.Discriminator`.
   - `generator.normalizations`, `discriminator.normalizations`: one flag per layer; `True` adds a `BatchNorm1d` after that layer's `Linear`. `GAN.Generator`, `GAN.Discriminator`.
   - `generator.activations`, `discriminator.activations`: one per layer, by name (`relu`, `sigmoid`, `""` for none, …). The discriminator's last one must be `""`: it outputs a logit, and the losses apply `logsigmoid` themselves. `src/utils.py`: `activation`.

   **`run.loss`**: read by `src/loss/loss.py`: `init_loss`.
   - `name`: `adversarial`, which `init_loss` builds as `MSE`. **`GANTrainer` never calls it**: the minimax losses are computed inline in `GANTrainer._train`, `val` and `test`, as `−mean(logsigmoid(D(x)) + logsigmoid(−D(G(z))))` for the discriminator and `mean(logsigmoid(−D(G(z))))` for the generator.

   **`run.optimizer.all`**: one Adam over the parameters of both networks. Read by `src/optimizer/__init__.py`: `init_optimizer`.
   - `name`: `sgd` or `adam`.
   - `lr`, `weight_decay`: cast with `float()`, so `1e-3` works even though YAML reads it as a string.
   - `momentum`: SGD only.
   - `betas`: Adam only; `[0.5, 0.999]` is the usual GAN setting.
   - `checkpoint`: path to an `optimizer.pt` to restore; set automatically on `--resume`.

   **`log`**: read by `src/logger.py`: `Logger`.
   - `savedir`: overwritten with `saved/<name>`; the value in the file is ignored. `setup/cfg/__init__.py`: `Config.__init__`.
   - Metrics are written to `<epoch>/metrics.json` (and wandb) every epoch; there is no key for it. `Logger.save`.
   - `checkpoint.every`, `checkpoint.model`, `checkpoint.optimizer`: save `model.pt` / `optimizer.pt` every N epochs. Both must have been on for `--resume` to find an epoch to restart from. `Logger.save`.
   - `save_best`: a list of `{metric: max}` or `{metric: min}` entries, one per flattened metric whose best epoch to keep. The direction is mandatory: a bare `val.generator_loss` raises. Whenever a metric strictly improves, `saved/<run>/best_<metric>` is repointed at that epoch, and that epoch gets a checkpoint and every `visualize` figure even where `checkpoint.every` or a figure's `every` would have skipped it; what was written only for being best is deleted once no `best_*` link points at it. `--resume` reads the current bests back from the links. Both configs track `val.generator_loss`, which is a placeholder: an adversarial loss is not a quality measure, and there is no better scalar here. `Logger._update_best`.
   - `visualize.<name>.every`: draw the figure `<name>`, a trainer method that returns a matplotlib figure, every N epochs and save it as `<epoch>/<name>.png`. `GANTrainer` has two. `sample`: a 3 × 4 grid of generated images (image datasets only). `distribution`: generated vs true samples beside a heatmap of the discriminator's D(x) (2-D datasets only). `Logger._visualize`.
   - `diagnose.every`: how often the weight and gradient histograms below are logged. `Logger.save`.
   - `diagnose.weights`, `diagnose.gradients`: per-parameter histograms, sent to wandb only. `Logger.save`, `_histogram`.
   - `abandon` (optional; `epoch`, `metric`, `below`): stop a run whose flattened metric is still below a threshold at a given epoch. Used by sweeps. `Logger.save`.
   - `wandb.enabled`, `wandb.entity`, `wandb.project`: log metrics to Weights & Biases. Both configs have it on, so run `wandb login` first, or set `WANDB_MODE=disabled`. `Logger.__init__`.

   Note that `GANTrainer.val` and `GANTrainer.test` currently iterate over the **train** loader, so the `val.*` and `test.*` losses are computed on training data.

# Run

## A single run

   ```
   # train from scratch
   python main.py --cfg setup/cfg/gan_on_mnist.yml

   # continue a run from its newest epoch that saved both model.pt and optimizer.pt
   python main.py --cfg saved/<name>/cfg.yml --resume

   # print a CPU/GPU bottleneck report at the end
   python main.py --cfg setup/cfg/gan_on_mnist.yml --profile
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

### *The discriminator outputs a logit, and the losses use `logsigmoid`.*

   The minimax objective needs `log D(x)` and `log(1 − D(G(z)))`. With a sigmoid output, `D` rounds to exactly 0 or 1 in float32 once the discriminator is confident, and the log becomes `±inf` (the MNIST test loss did). Keeping the logit `ℓ` and writing `log D = logsigmoid(ℓ)`, `log(1 − D) = logsigmoid(−ℓ)` is the same objective and finite everywhere. The heatmap applies the sigmoid itself.

### *One optimizer over both networks, with `toggle_grad` choosing which one a step trains.*

   The generator and discriminator are one `GAN` module, so they share one checkpoint and one `optimizer.all`. Before each step the trainer turns `requires_grad` on for the network being trained and off for the other, so the backward pass only computes the active network's gradients.

### *`n_critic` sets the ratio of discriminator to generator steps.*

   Within every `n_critic + 1` consecutive batches, one trains the generator and `n_critic` train the discriminator. `gan_on_mnist.yml` uses 1 and `gan_on_moons.yml` uses 2. Making it a config key rather than a constant in the trainer lets a sweep search it.

### *The MLP generator and discriminator stay shallow.*

   In the MLP, even adding one more fully connected layer caused mode collapse, and increasing the discriminator/generator ratio up to 50:1 together with other hyperparameter changes did not recover it.
