# GAN

   A GAN with MLP generator and discriminator (Goodfellow et al. 2014), on MNIST and on a 2-D moons density.

   Each figure is an animation of what a run saves into `saved/<run>/<epoch>/` (every epoch here, by `log.visualize`; the gifs keep every second epoch for MNIST and every sixth for moons): the `sample` grid for MNIST, and the `distribution` plot (generated against true samples, and the discriminator's D(x)) for moons. The MNIST grid is drawn from the same 30 latent vectors every epoch, so successive frames show one set of noise vectors through a generator that is improving. The gifs are assembled afterwards from those saved frames and copied into `saved/fig/`; the code itself writes only the frames. The table under each is that run's final epoch. Both losses are means over the batches of one pass, so the three splits are comparable; they are the discriminator's cross entropy (with the label smoothing below, for MNIST) and the generator's non-saturating loss. A GAN's losses do not say which epoch is best, so there is no best-epoch line: the last epoch is the result. Times are the wall clock of the whole `python main.py` call on an RTX 5070 Ti, data loading and startup included.

### MNIST

   A 5-layer generator (latent 128, widths 256, 512, 1024, BatchNorm and ReLU, a sigmoid onto [0, 1]) against a 3-layer discriminator (512, 256, LeakyReLU), Adam at 2e-4 with batch size 64 for 100 epochs. The discriminator is deliberately the smaller network: with 1024-512-256 the generator collapses onto one to four digits, and with this size a classifier trained on MNIST assigns 5,000 generated images to all ten classes (fractions 0.11, 0.21, 0.02, 0.07, 0.08, 0.05, 0.07, 0.14, 0.13, 0.13, entropy 2.16 of a possible 2.30).

   ```
   python main.py --cfg setup/cfg/gan_on_mnist.yml
   ```
   ![image](saved/fig/gan_on_mnist.gif)

   | split | discriminator loss | generator loss |
   |---|---|---|
   | train | 1.0497 | 1.8488 |
   | val | 1.1953 | 1.8524 |
   | test | 1.2085 | 1.8708 |

   Final epoch 100; total time 3 min 32 s on an RTX 5070 Ti.

### Moons

   A 3-layer generator (latent 64, widths 64, 64) against a 3-layer discriminator (64, 64), Adam at 1e-3 with batch size 32 and 2 discriminator steps per generator step, for 300 epochs. Both moons are matched and the discriminator is at D(x) = 0.5 across the data, which is the GAN equilibrium: the losses below are 2 ln 2 = 1.386 for the discriminator and ln 2 = 0.693 for the generator, to two digits, on all three splits.

   ```
   python main.py --cfg setup/cfg/gan_on_moons.yml
   ```
   ![image](saved/fig/gan_on_moons.gif)

   | split | discriminator loss | generator loss |
   |---|---|---|
   | train | 1.3756 | 0.6896 |
   | val | 1.3742 | 0.6967 |
   | test | 1.3792 | 0.6939 |

   Final epoch 300; total time 1 min 40 s on an RTX 5070 Ti.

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
   n_gpus: 1                         # 0 = cpu, 1 = cuda:0, >1 = multi-gpu setup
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
         batch_size: 64
         num_workers: 1
         persistent_workers: True
         pin_memory: True
       val: 
         subsample: 1.0
         batch_size: 64
         num_workers: 1
         persistent_workers: True
         pin_memory: True
       test: 
         subsample: 1.0
         batch_size: 64
         num_workers: 1
         persistent_workers: True
         pin_memory: True

     epoch: 0
     total_epochs: 101                # epoch 0 is the untrained baseline, so this trains 100 epochs
     n_critic: 1                     # discriminator steps per generator step

     model:                            # generator maps latent dimensions[0] to data space; discriminator maps data to a logit
       name: "gan"
       checkpoint: ""
       generator:                      # a deep generator (latent 128 -> 1024 -> 784, BatchNorm, ReLU, a sigmoid onto [0, 1])
         dimensions: [128, 256, 512, 1024, 784]
         normalizations: [True, True, True, False]
         activations: ["relu", "relu", "relu", "sigmoid"]
       discriminator:                  # smaller than the generator's last layers on purpose: with 1024-512-256 it wins, and the generator collapses onto one or two digits
         dimensions: [784, 512, 256, 1]
         normalizations: [False, False, False]
         activations: ["leaky_relu", "leaky_relu", ""]     # last layer is linear: the discriminator outputs a logit, the trainer applies logsigmoid

     loss: 
       name: "adversarial"             # GANLoss: the discriminator's cross entropy and the generator's non-saturating loss
       label_smoothing: 0.1            # the discriminator's target for a real sample is 1 - this, which keeps it from becoming over-confident

     optimizer: 
       all:                            # one Adam over both networks; a step moves only the network whose loss it backpropagated
         name: "adam"                  # sgd, adam 
         checkpoint: ""                # checkpoint path to optimizer
         lr: 2.0e-4                    # learning rate
         momentum: 0.0                 # momentum, only relevant for SGD
         betas: [0.5, 0.999]           # betas, relevant only for Adam
         weight_decay: 0.0

   log:
     savedir: ""                       # dummy, will be overrided by saved/name 
     checkpoint: 
       every: 50
       model: True 
       optimizer: True
     visualize:                        # one key per figure, named after the trainer method that draws it; saved as <epoch>/<key>.png
       sample:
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
   - `total_epochs`: the run trains epochs `epoch + 1 … total_epochs − 1`, after an evaluation-only epoch 0 and before a final evaluation-only pass with the test set; the README figures and tables are from the last training epoch, 100 for MNIST and 300 for moons. `GANTrainer.run`; `main.py`: `main`.
   - `n_critic`: discriminator steps per generator step. Within each run of `n_critic + 1` consecutive batches, the first trains the generator and the rest the discriminator. `GANTrainer._train`.

   **`run.model`**: read by `src/model/__init__.py`: `init_model` (`case "gan"`), which builds `src/model/gan.py`: `GAN`. Which trainer runs is chosen from the same `name` (`src/trainer/base.py`: `Trainer.__new__`).
   - `name`: `gan`.
   - `checkpoint`: path to a `model.pt` (both networks) to load before training; empty for random init. `init_model`.
   - `generator.dimensions`: layer widths, latent dimension first and data dimension last; `GAN.Generator.sample` draws `z ~ N(0, I)` of size `dimensions[0]` on the generator's own device. `GAN.Generator`.
   - `discriminator.dimensions`: layer widths, data dimension first and `1` last. The discriminator flattens its input in `forward`. `GAN.Discriminator`.
   - `generator.normalizations`, `discriminator.normalizations`: one flag per layer; `True` adds a `BatchNorm1d` after that layer's `Linear`. `GAN.Generator`, `GAN.Discriminator`.
   - `generator.activations`, `discriminator.activations`: one per layer, by name (`relu`, `leaky_relu`, `sigmoid`, `""` for none, …). The discriminator's last one must be `""`: it outputs a logit, and the losses apply `logsigmoid` themselves. `src/utils.py`: `activation`.

   **`run.loss`**: read by `src/loss/loss.py`: `init_loss`.
   - `name`: `adversarial`, which `init_loss` builds as `GANLoss` (`src/loss/loss.py`); the trainer calls its `discriminator` and `generator` methods. The discriminator's loss is `−mean(logsigmoid(D(x)) + logsigmoid(−D(G(z))))` (Eq 1 of the paper) and the generator's is the non-saturating `−mean(logsigmoid(D(G(z))))`, both written for the logit `D`. Both are batch means.
   - `label_smoothing`: the discriminator's target for a real sample is `1 − label_smoothing` (one-sided, Salimans et al. 2016); fake samples keep target 0. `0` is the plain loss. `GANLoss`.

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
   - `save_best`: (neither GAN config sets it: a GAN's losses do not rank epochs, and on moons the lowest val generator loss is the untrained model's.) A list of `{metric: max}` or `{metric: min}` entries, one per flattened metric whose best epoch to keep. The direction is mandatory: a bare `val.generator_loss` raises. Whenever a metric strictly improves, `saved/<run>/best_<metric>` is repointed at that epoch, and that epoch gets a checkpoint and every `visualize` figure even where `checkpoint.every` or a figure's `every` would have skipped it; what was written only for being best is deleted once no `best_*` link points at it. `--resume` reads the current bests back from the links. Both configs track `val.generator_loss`, which is a placeholder: an adversarial loss is not a quality measure, and there is no better scalar here. `Logger._update_best`.
   - `visualize.<name>.every`: draw the figure `<name>`, a trainer method that returns a matplotlib figure, every N epochs and save it as `<epoch>/<name>.png`. `GANTrainer` has two. `sample`: a 5 × 6 grid of images from 30 fixed latent vectors (image datasets only). `distribution`: generated vs true samples beside a heatmap of the discriminator's D(x) (2-D datasets only). `Logger._visualize`.
   - `diagnose.every`: how often the weight and gradient histograms below are logged. `Logger.save`.
   - `diagnose.weights`, `diagnose.gradients`: per-parameter histograms, sent to wandb only. `Logger.save`, `_histogram`.
   - `abandon` (optional; `epoch`, `metric`, `below`): stop a run whose flattened metric is still below a threshold at a given epoch. Used by sweeps. `Logger.save`.
   - `wandb.enabled`, `wandb.entity`, `wandb.project`: log metrics to Weights & Biases. Both configs have it off. `Logger.__init__`.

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

### *One optimizer over both networks, and every gradient cleared before each step.*

   The generator and discriminator are one `GAN` module, so they share one checkpoint and one `optimizer.all`. Before each step the trainer turns `requires_grad` on for the network being trained and off for the other, and clears every gradient (`optimizer.zero_grad()`) before `backward`, so the step moves only that network. The earlier trainer cleared only the network being trained, which left the other's gradient from its own last step in place, and Adam stepped it again with it: the generator moved by the learning rate on every discriminator step and the discriminator on every generator step (measured: a change of 2e-4 in both, on every step), and that alone kept the MNIST GAN at noise.

### *The generator minimises `−log D(G(z))`, not `log(1 − D(G(z)))`.*

   The minimax generator loss has a vanishing gradient exactly when the generator is bad and the discriminator confident, which is where the generator needs it. The non-saturating form has the same fixed point and a strong gradient there (Goodfellow et al. 2014, Section 3). `GANLoss.generator`.

### *`val` and `test` use their own loaders, and both losses are means.*

   They used to iterate over the train loader, so the reported val and test losses were train losses, on alternate batches, summed. Each split now runs both losses on every batch of its own loader and reports means over batches, so the three splits are comparable.

### *`n_critic` sets the ratio of discriminator to generator steps.*

   Within every `n_critic + 1` consecutive batches, one trains the generator and `n_critic` train the discriminator. `gan_on_mnist.yml` uses 1 and `gan_on_moons.yml` uses 2. Making it a config key rather than a constant in the trainer lets a sweep search it.

### *The discriminator is smaller than the generator.*

   Measured with a classifier trained on MNIST, on how many of the ten digits 5,000 generated images fall in (entropy of the class fractions, 2.30 if uniform): a 512-256 discriminator (LeakyReLU, no BatchNorm) against a 256-512-1024 generator reached 2.16 at epoch 50 and 2.17 at epoch 100 of a 150-epoch run, and 2.16 at epoch 100 of the run above. A 1024-512-256 discriminator against the same generator reached 1.2 to 1.4 (three to four digits) and, at a learning rate of 1e-4, 0 (all ones). A 256-512 generator against the 512-256 discriminator also collapsed onto ones, and BatchNorm in the discriminator made its eval-mode loss jump (train 0.03, val 6.6). One-sided label smoothing (0.1) made the samples crisper in the runs I compared but did not by itself restore coverage: with it, and a 1024-512-256 discriminator, each epoch still showed only three or four classes.
