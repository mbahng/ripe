# Diffusion

   Denoising diffusion probabilistic models (Ho et al. 2020) with a UNet noise predictor, trained on MNIST, FashionMNIST, CIFAR-10, Flowers102 and CelebA.

   Each figure is an animation of the `sample_across_time.png` grid (8 samples from the EMA model, denoised from t = 999 to 0) that a run saves into `saved/<run>/<epoch>/` (every epoch for MNIST, Fashion MNIST and CelebA, every 5 epochs and at the best epoch for CIFAR-10, every 25 epochs for Flowers102, by `log.visualize`), from the untrained epoch 0 up to the epoch with the lowest val loss (for Flowers102 and CelebA, up to the final epoch, see their teasers; tracked by `log.save_best`, which also links `saved/<run>/best_val.average_loss` to that epoch). The gif is assembled afterwards from those saved frames and copied into `saved/fig/` so it lives in the repo; the code itself writes only the frames. Sampling starts from fresh Gaussian noise, so a rerun shows different samples at the same quality, not the same images. The loss is the `average_loss` the trainer logs (the epoch's summed batch losses over the dataset size), so only its relative size means anything. Times are the wall clock of the whole `python main.py` call on an RTX 5070 Ti (the Flowers102 and CelebA runs were on an RTX A5000 on the Duke CS cluster), data loading, startup and the sampling grids included.

### MNIST

   ```
   python main.py --cfg setup/cfg/ddpm_mnist.yml
   ```
   ![image](saved/fig/mnist.gif)

   | split | loss |
   |---|---|
   | train | 2.51e-04 |
   | val | 2.58e-04 |
   | test | 2.53e-04 |

   Lowest val loss 2.58e-04 at epoch 5 (the run's last epoch is 5); total time 3 min 9 s on an RTX 5070 Ti.

### Fashion MNIST

   ```
   python main.py --cfg setup/cfg/ddpm_fashionmnist.yml
   ```
   ![image](saved/fig/fashionmnist.gif)

   | split | loss |
   |---|---|
   | train | 4.50e-04 |
   | val | 4.54e-04 |
   | test | 4.57e-04 |

   Lowest val loss 4.54e-04 at epoch 4 (the run's last epoch is 4); total time 3 min 47 s on an RTX 5070 Ti.

### CIFAR-10

   ```
   python main.py --cfg setup/cfg/ddpm_cifar10.yml
   ```
   ![image](saved/fig/cifar10.gif)

   | split | loss |
   |---|---|
   | train | 1.11e-04 |
   | val | 1.08e-04 |
   | test | 1.06e-04 |

   Lowest val loss 1.05e-04 at epoch 97 (the run's last epoch is 100); total time 59 min 19 s on an RTX 5070 Ti. The val loss is flat from about epoch 10 (1.2e-04) while the samples keep improving, so the loss does not say when to stop; 100 epochs is a time budget, not a convergence point, and the gif shows scenes that are recognisable but still blurry at 32 × 32. The grid is drawn every 5 epochs because one grid is 1000 denoising steps.

### Flowers102

   ```
   python main.py --cfg setup/cfg/ddpm_flowers.yml
   ```
   ![image](saved/fig/flowers.gif)

   | split | loss |
   |---|---|
   | train | 2.33e-04 |
   | val | 3.82e-04 |
   | test | 3.48e-04 |

   Lowest val loss 2.15e-04 at epoch 522 (the run's last epoch is 1000); total time 6 h 53 min on an RTX A5000 (Duke CS cluster). The gif runs to the final epoch, not to epoch 522: the val set is only 1,020 images, so from epoch 300 on the val loss just bounces between 2.15e-04 and 4.44e-04, and the lowest value is the luckiest draw, not the best model (`best_val.average_loss` still points at epoch 522). Batch 32 at 128 × 128 needs a 24 GB card (16.8 GB were in use on the A5000); on the 16 GB RTX 5070 Ti it runs out of memory.

### CelebA

   ```
   python main.py --cfg setup/cfg/ddpm_celeba.yml
   ```
   ![image](saved/fig/celeba.gif)

   | split | loss |
   |---|---|
   | train | 2.17e-04 |
   | val | 2.32e-04 |
   | test | 2.14e-04 |

   Lowest val loss 2.19e-04 at epoch 24 (the run's last epoch is 26); total time 20 h 27 min on an RTX A5000 (Duke CS cluster). An epoch is 162,770 training images, about 44 minutes. The gif runs to the final epoch, as for Flowers102; here the choice hardly matters, since the val set is 19,867 images and epoch 24's loss is only about 6% below epoch 26's. torchvision's Google Drive links for CelebA fail with a download-quota error, so the images and all five annotation files were fetched from the Hugging Face mirror `Yuehao/celeba` and checked against torchvision's MD5s.

# Setup

## Environment

   ```
   # create the environment and install the dependencies in requirements.txt
   uv venv --python=3.13
   uv pip install -r requirements.txt
   ```

## Config

   A run is described entirely by one YAML file. This is `setup/cfg/ddpm_mnist.yml`:
   ```
   name: ""
   seed: 0
   n_gpus: 1                         # 0 = cpu, 1 = cuda:0, >1 = multi-gpu setup

   run: 
     dataset: 
       name: "mnist"
       shape: [32, 32]                 # (height, width); the UNet needs it divisible by 2^(len(down_channels) - 1)
       pad: 2                          # zero-pad 28x28 -> 32x32 (the UNet halves the size 3 times)
       normalize:                      # (x - 0.5) / 0.5 maps [0, 1] pixels to [-1, 1], the range the DDPM noise schedule assumes
         mean: [0.5]
         std: [0.5]
       augmentation:                   # online, train split only. 0 disables a step.
         rotation: 0
         translate: 0
         scale: 0
         shear: 0
       split: [0.8, 0.1, 0.1]
       train: 
         subsample: 1.0
         batch_size: 128
         num_workers: 2
         persistent_workers: True
         pin_memory: True
       val: 
         subsample: 1.0
         batch_size: 128
         num_workers: 2
         persistent_workers: True
         pin_memory: True
       test: 
         subsample: 1.0
         batch_size: 128
         num_workers: 2
         persistent_workers: True
         pin_memory: True

     epoch: 0
     total_epochs: 6              # epoch 0 is the untrained baseline, so this trains 5 epochs and the last epoch's sample_across_time grid is the README figure. There is no lr schedule, so this is the same trajectory as the first 5 epochs of a longer run

     model:
       name: "ddpm"
       checkpoint: ""
       timesteps: 1000                 # T, the number of diffusion steps
       beta_scheduler: 
         name: "cosine"               # linear | cosine (cosine ignores start/end)
         start: 0.0001 
         end: 0.02

       noise_predictor: 
         name: "unet" 
         image_channels: 1
         down_channels: [32, 64, 128, 256]
         up_channels: [256, 128, 64, 32] 
         out_dim: 1
         time_emb_dim: 32
         dropout: 0.1

     loss: 
       name: "mse"                     # recorded only: DiffusionTrainer computes the mean-reduced noise MSE inline

     optimizer: 
       all:
         name: "adam"
         checkpoint: ""
         lr: 2.0e-4
         momentum: 0.0                 # unused by adam
         betas: [0.9, 0.99]
         weight_decay: 0.0

   log:
     savedir: ""
     checkpoint: 
       every: 10000
       model: True 
       optimizer: True
     save_best:                        # each entry states its direction: max or min
       - val.average_loss: min
     visualize:                        # one key per figure, named after the trainer method that draws it
       sample_across_time:
         every: 1
     diagnose: 
       every: 1
       weights: False
       gradients: False 
     wandb: 
       enabled: False
       entity: "bahngmc-duke-university" 
       project: ""
   ```

   The other configs differ only where noted below: `ddpm_fashionmnist.yml` (FashionMNIST, same model), and `ddpm_cifar10.yml`, `ddpm_flowers.yml`, `ddpm_celeba.yml` (3-channel, a five-level UNet, a linear noise schedule).

   **Top level**
   - `name`: the run directory under `saved/`. Empty means a timestamp is generated. A name that already exists is refused, so a run is never overwritten (`ddpm_celeba.yml` sets `ddpm_celeba`, so it runs once until the old run is renamed or moved). `setup/cfg/__init__.py`: `Config.__init__`, `Config._create_name`.
   - `seed`: seeds `random`, NumPy and torch (CPU and CUDA), and is copied to `run.dataset.seed`, which seeds the stratified train/val split. `setup/cfg/__init__.py`: `Config.set_seed`.
   - `n_gpus`: `0` runs on CPU, `1` on `cuda:0`. `>1` marks the run as distributed, which `main.py` does not implement. `main.py`: `main`; `setup/cfg/__init__.py`: `Config._set_distributed_status`.

   **`run.dataset`**: read by `src/dataset/__init__.py`: `init_dataset`, `init_dataloader`, and the dataset's own factory (`src/dataset/mnist.py`: `mnist`; likewise `fashion_mnist.py`, `cifar10.py`, `flowers102.py`, `celeba.py`).
   - `name`: which dataset factory to call (`mnist`, `fashion_mnist`, `cifar10`, `flowers102`, `celeba`). `init_dataset`.
   - `shape`: images are resized to this, after `pad` / `center_crop`. The UNet halves it once per level, so it must divide by 2^(levels − 1); nothing checks it. 32 × 32 for MNIST, FashionMNIST and CIFAR-10, 128 × 128 for Flowers and CelebA. `mnist`.
   - `pad` (MNIST and FashionMNIST only, optional): zero pixels added on each side before resizing; `2` takes 28 × 28 to 32 × 32 without interpolating the strokes. `src/dataset/mnist.py`: `geometry`.
   - `center_crop` (CelebA only, optional): keep the central square of this side length before resizing; `178` keeps the face. `src/dataset/celeba.py`: `geometry`.
   - `normalize.mean`, `normalize.std`: per-channel statistics applied to every split after `ToTensor`. Every DDPM config uses 0.5 / 0.5, which maps pixels from [0, 1] to [−1, 1]. `mnist`.
   - `augmentation`: online, train split only, redrawn every epoch; `0` disables a step. The keys a dataset accepts are its own (MNIST: `rotation`, `translate`, `scale`, `shear`; CIFAR-10 adds `hflip` and `color_jitter`; Flowers: `crop`, `hflip`, `vflip`, `rotation`, `color_jitter`). Everything is off except CIFAR-10's `hflip: 0.5`. `src/dataset/mnist.py`: `augmentations`.
   - `split`: train/val/test fractions. MNIST has no published val split, so val is carved out of train, stratified by label. Flowers and CelebA use their published splits and ignore this. `src/dataset/split.py`: `stratified_indices`.
   - `<split>.subsample`: fraction of that split to keep, in `(0, 1]`. `init_dataset`.
   - `<split>.batch_size`, `<split>.num_workers`: per-split `DataLoader` settings. Batch is 128 for MNIST, FashionMNIST and CIFAR-10, 32 for Flowers and 24 for CelebA, sized to fit at 128 px. Flowers at 32 needs a 24 GB card and runs out of memory on the 16 GB RTX 5070 Ti. `init_dataloader`.
   - `<split>.pin_memory`, `<split>.persistent_workers`: per-split `DataLoader` settings. `init_dataloader`.
   - There is no shuffle key: train is always shuffled and val/test never are. `init_dataloader`.

   **`run.epoch`, `run.total_epochs`**
   - `epoch`: the epoch to start from; `0` for a fresh run, and set from the checkpoint on `--resume`. `setup/cfg/__init__.py`: `Config._prepare_cfg_from_checkpoint`.
   - `total_epochs`: the run trains epochs `epoch + 1 … total_epochs − 1`, after an evaluation-only epoch 0 and before a final evaluation-only pass with the test set. Each config sets it so the last epoch is the one its README figure was taken at: 6 (MNIST, figure at epoch 5), 5 (FashionMNIST, 4), 27 (CelebA, 26), 1001 (Flowers, 1000), 101 (CIFAR-10, 100, a time budget; its figure is the best epoch, 97). `src/trainer/ddpm.py`: `DiffusionTrainer.run`; `main.py`: `main`.

   **`run.model`**: read by `src/model/__init__.py`: `init_model`, which dispatches on `name` to `src/model/ddpm.py`: `DDPM`. The trainer is chosen from the same `name` (`src/trainer/base.py`: `Trainer.__new__`).
   - `name`: `ddpm`.
   - `checkpoint`: path to a `model.pt` to load before training; empty for random init. `init_model`.
   - `timesteps`: T, the number of diffusion steps. Training draws t uniformly from `0 … T − 1`; sampling walks from `T − 1` down to 0. `DDPM.__init__`; `DiffusionTrainer._train`, `sample_across_time`.
   - `beta_scheduler.name`: the noise schedule β₁ … β_T. `linear` spaces β evenly from `start` to `end`; `cosine` is Nichol & Dhariwal's (offset s = 0.008, β clipped to [0.0001, 0.9999]). MNIST and FashionMNIST use `cosine`; CIFAR-10, Flowers and CelebA use `linear` with `end: 0.1`. `DDPM._set_schedule`.
   - `beta_scheduler.start`, `beta_scheduler.end`: the linear schedule's endpoints. **Ignored by `cosine`**, so they have no effect in this config. `DDPM._set_schedule`.
   - `noise_predictor.down_channels`: the UNet's channel widths per level. The first entry is the base width and each later entry divided by it becomes that level's multiplier (`[32, 64, 128, 256]` → width 32, multipliers 2, 4, 8). Four entries for MNIST and FashionMNIST, five for the 3-channel configs. `DDPM.__init__`; `Unet`.
   - `noise_predictor.image_channels`, `noise_predictor.out_dim`: input and output channels, 1 for grayscale and 3 for colour. `DDPM.__init__`.
   - `noise_predictor.dropout`: dropout inside the UNet's residual blocks. `DDPM.__init__`; `ResnetBlock`.
   - `noise_predictor.name`, `noise_predictor.up_channels`, `noise_predictor.time_emb_dim`: **not read.** The network is always `Unet`, its decoder mirrors `down_channels`, and its time embedding is 4 × the base width. `DDPM.__init__`.

   **`run.loss`**: read by `src/loss/loss.py`: `init_loss`.
   - `name`: `mse`. **It is built but never used**: `DiffusionTrainer` computes the noise-prediction loss inline as a mean-reduced `F.mse_loss`, where the configured `MSE` would reduce by sum. `DiffusionTrainer._train`.

   **`run.optimizer.all`**: one optimizer over every parameter. Read by `src/optimizer/__init__.py`: `init_optimizer`.
   - `name`: `sgd` or `adam`; every DDPM config uses `adam`.
   - `lr`, `weight_decay`: cast with `float()`. `lr` is 2e-4 for MNIST, FashionMNIST and CIFAR-10, 1e-4 for Flowers and CelebA.
   - `momentum`: SGD only, so **unused** here.
   - `betas`: Adam's (β₁, β₂).
   - `checkpoint`: path to an `optimizer.pt` to restore; set automatically on `--resume`.

   **`log`**: read by `src/logger.py`: `Logger`.
   - `savedir`: overwritten with `saved/<name>`; the value in the file is ignored. `setup/cfg/__init__.py`: `Config.__init__`.
   - Metrics are written to `<epoch>/metrics.json` (and wandb) every epoch; there is no key for it. `Logger.save`.
   - `checkpoint.every`, `checkpoint.model`, `checkpoint.optimizer`: save `model.pt` / `optimizer.pt` every N epochs. Every DDPM config except CIFAR-10 (`25`) sets `10000`, so apart from the best epoch that `save_best` keeps, **only epoch 0, the untrained model, is ever saved**, and `--resume` restarts from epoch 0 or the best epoch. The EMA copy used for sampling is never saved. `Logger.save`.
   - `save_best`: a list of `{metric: max}` or `{metric: min}` entries, one per flattened metric whose best epoch to keep. The direction is mandatory: a bare `val.average_loss` raises. Whenever a metric strictly improves, `saved/<run>/best_<metric>` is repointed at that epoch, and that epoch gets a checkpoint and every `visualize` figure even where `checkpoint.every` or a figure's `every` would have skipped it; what was written only for being best is deleted once no `best_*` link points at it. `--resume` reads the current bests back from the links. `Logger._update_best`.
   - `visualize.<name>.every`: draw the figure `<name>`, a trainer method that returns a matplotlib figure, every N epochs and save it as `<epoch>/<name>.png` (and to wandb when it is on). `sample_across_time` is the README figure: 8 samples from the EMA model at 10 timesteps from t = T − 1 down to 0. One grid is `timesteps` denoising steps, so the CIFAR-10 config draws it every 5 epochs and the Flowers config every 25, instead of every one. `DiffusionTrainer.sample_across_time`, `Logger._visualize`.
   - `diagnose.every`: how often the weight and gradient histograms below are logged. `Logger.save`.
   - `diagnose.weights`, `diagnose.gradients`: per-parameter histograms, sent to wandb only; off in every DDPM config. `Logger.save`, `_histogram`.
   - `wandb.enabled`, `wandb.entity`, `wandb.project`: log metrics to Weights & Biases. Every DDPM config has it off; turn it on only after `wandb login`. `Logger.__init__`.

# Run

## A single run

   ```
   # train from scratch
   python main.py --cfg setup/cfg/ddpm_mnist.yml

   # continue a run from its newest epoch that saved both model.pt and optimizer.pt
   python main.py --cfg saved/<name>/cfg.yml --resume

   # print a CPU/GPU bottleneck report at the end
   python main.py --cfg setup/cfg/ddpm_mnist.yml --profile
   ```
   Each run writes `saved/<name>/`: the resolved `cfg.yml`, `stdout.txt`, and one directory per epoch with `metrics.json`, any checkpoints, and `sample_across_time.png` on the epochs `log.visualize` asks for.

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

### *Samples come from an EMA copy of the model.*

   After every optimizer step the trainer updates an exponential moving average of the weights, θ_EMA ← 0.995 θ_EMA + 0.005 θ (`DiffusionTrainer.step_ema`), and `sample_across_time` denoises with that copy. Averaged weights give cleaner samples than the raw ones, which move from step to step. The loss is still computed with the raw model, so the loss curve and the figure describe different weights.

### *Images live in [−1, 1].*

   Every DDPM config normalizes with mean 0.5 and std 0.5. The forward process mixes the image with unit Gaussian noise, x_t = √ᾱ_t x₀ + √(1 − ᾱ_t) ε, so the data should be zero-centred at roughly the noise's scale; the plotting helper maps samples back with (x + 1) / 2.

### *MNIST is padded to 32 × 32, not resized.*

   The UNet halves the image once per level, so the side has to divide by a power of two. Zero-padding 28 × 28 by 2 pixels gets there without interpolating the strokes, which a resize to 32 would blur.

### *Each config ends at the epoch its figure was taken at.*

   `total_epochs` is set so the README figure is simply the last `sample_across_time.png` the command writes. There is no learning-rate schedule, so stopping at epoch N is the same trajectory as the first N epochs of a longer run.
