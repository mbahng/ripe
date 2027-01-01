# Normalizing Flows

   NICE, RealNVP and Glow trained by maximum likelihood on 2-D toy densities and on MNIST.

   Each figure is an animation of what a run saves into `saved/<run>/<epoch>/` (every epoch here, by `log.visualize`), from the untrained epoch 0 up to the epoch with the lowest val loss (tracked by `log.save_best`, which also links `saved/<run>/best_val.average_loss` to that epoch). That is the `distribution.png` plot (the val points, and the density the flow has learned) for the 2-D toy data, and the `sample.png` grid of 25 samples drawn from the flow for MNIST. The gifs are assembled afterwards from those saved frames and copied into `saved/fig/` so they live in the repo; the code itself writes only the frames. Loss is the negative log-likelihood per sample, so lower is better, and it is negative on MNIST because the dequantized pixels have a continuous density. Times are the wall clock of the whole `python main.py` call on an RTX 5070 Ti, data loading and startup included. Every run is on the GPU (`n_gpus: 1`) in Python 3.13.

### NICE on four Gaussians

   20 coupling layers, 8-hidden-layer MLPs, Adam. The density has started to split toward the four modes.

   ```
   python main.py --cfg setup/cfg/nice_4gauss.yml
   ```
   ![image](saved/fig/nice_4gauss.gif)

   | split | loss |
   |---|---|
   | train | 0.1026 |
   | val | 0.1026 |
   | test | 0.1022 |

   Lowest val loss 0.1026 at epoch 14 (the run's last epoch is 14); total time 30.5 s on an RTX 5070 Ti.

### NICE on moons

   The same model as above (20 coupling layers, 8-hidden-layer MLPs, Adam). The density follows both moons by epoch 10; after that the val loss wanders between about 0.105 and 0.12 without improving, so the gif stops at the best epoch.

   ```
   python main.py --cfg setup/cfg/nice_moons.yml
   ```
   ![image](saved/fig/nice_moons.gif)

   | split | loss |
   |---|---|
   | train | 0.1055 |
   | val | 0.1067 |
   | test | 0.1069 |

   Lowest val loss 0.1045 at epoch 10 (the run's last epoch is 49); total time 2 min 22 s on an RTX 5070 Ti, measured while a diffusion run was sharing the GPU.

### RealNVP on moons

   ```
   python main.py --cfg setup/cfg/realnvp_moons.yml
   ```
   ![image](saved/fig/realnvp_moons.gif)

   | split | loss |
   |---|---|
   | train | 0.1286 |
   | val | 0.1291 |
   | test | 0.1296 |

   Lowest val loss 0.1265 at epoch 48 (the run's last epoch is 49); total time 37.8 s on an RTX 5070 Ti.

### NICE on MNIST

   8 additive coupling layers, each a ReLU MLP with 5 hidden layers of 1000 units (the NICE paper's size), trained with Adam at 5e-4, batch size 128, 60 epochs. Going from the first teaser (2 layers of 784 units, SGD, 10 epochs; noise-like blobs) to this made the samples recognisable digits, with speckle left over from the logistic prior's tails. NICE's model was right (its log-determinant equals the Jacobian's and it inverts exactly, checked as for RealNVP), but its trainer had the dequantization defect described under RealNVP on MNIST: `x + u/256` clamped to `[0, 1]` left every white pixel at exactly 1 and val and test were not dequantized at all, so they were scored at the bin edges of a density trained on dequantized data. It now uses `(255 x + u) / 256` on every split with a fixed-seed generator for val and test. (Starting the coupling MLPs' output layers at zero, so every layer begins as the identity, changed nothing here, -1961 against -1955 nats per image, and made the four-Gaussians teaser worse, 0.170 against 0.103, so it is not kept.) The earlier numbers for this teaser (-1829 nats per image on val) were measured that way and cannot be compared with these. The train loss keeps falling after epoch 57 while the val loss does not, so the gif stops there.

   ```
   python main.py --cfg setup/cfg/nice_mnist.yml
   ```
   ![image](saved/fig/nice_mnist.gif)

   | split | loss | nats per image | bits per dimension |
   |---|---|---|---|
   | train | -17.2028 | -2202.0 | 3.948 |
   | val | -15.2456 | -1951.4 | 4.409 |
   | test | -15.4316 | -1975.2 | 4.365 |

   Lowest val loss -15.2767 (-1955.4 nats per image, 4.402 bits per dimension) at epoch 57 (the run's last epoch is 60); total time 3 min 41 s on an RTX 5070 Ti. The loss is the negative log-likelihood of the dequantized image in pixel space per image, divided by the batch size (128); the nats per image column undoes that, and bits per dimension is (nats per image + 784 ln 256) / (784 ln 2), so it is comparable with RealNVP's and Glow's (1.2 to 1.3), which model a logit transform of the pixels rather than the pixels themselves.

### RealNVP on MNIST

   3 scales of affine coupling layers, each coupling network a residual CNN with 64 channels and 4 blocks, Adam at 1e-3, batch size 64, 80 epochs. The earlier version of this teaser (2 scales of 8 channels, SGD) gave noise-like blobs, and a long series of larger and longer runs of the same code did not fix that, because the code was wrong, not the hyperparameters. Reading it against the RealNVP paper and its reference code found five defects, each checked numerically before it was changed:
   - the logit transform applied the `alpha` rescaling twice, so its reported log-determinant was not the Jacobian (54.4 against 48.6 on a small batch) and its inverse did not invert it (pure black came back as 0.05, gray);
   - dequantization was `x + u/256` clamped to `[0, 1]`, which left every white pixel at exactly 1.0, a point mass a flow can assign unbounded density to; it is now `(255 x + u) / 256`, as in the paper;
   - val and test were not dequantized at all, so they were scored at the bin edges of a density trained on dequantized data, which is what made the val loss jump by hundreds of nats between epochs and sit above the train loss;
   - BatchNorm's running statistics lag the weights, so the eval-mode network differed from the train-mode one; they are now recomputed from 100 train batches before each evaluation (`run.bn_recalibration_batches`);
   - the translation of each coupling layer was bounded by `tanh` like the log-scale (the reference bounds only the log-scale), its output layers started random instead of at the identity, and the bits-per-dimension correction used the wrong dimension count.

   The loss is now a valid negative log-likelihood (the old numbers, -66.5 and then -3492 nats per image, were not, and cannot be compared with these). The samples are clean strokes on a black background and most are recognisable digits (0, 2, 3, 4, 5, 7, 8, 9 among the 25 in the last frame); they are not all clean, and the val loss was still falling slowly at the last epoch (1.261 bits per dimension after 40 epochs, 1.201 after 80).

   ```
   python main.py --cfg setup/cfg/realnvp_mnist.yml
   ```
   ![image](saved/fig/realnvp_mnist.gif)

   | split | loss | nats per image | bits per dimension |
   |---|---|---|---|
   | train | 10.1161 | 647.4 | 1.191 |
   | val | 10.2002 | 652.8 | 1.201 |
   | test | 10.1956 | 652.5 | 1.201 |

   Lowest val loss 10.2002 (652.8 nats per image, 1.201 bits per dimension) at epoch 80 (the run's last epoch is 80); total time 1 h 24 min 47 s on an RTX 5070 Ti. The logged loss is the negative log-likelihood per image divided by the batch size (64), which is why the other two columns are there; bits per dimension is nats per image over 784 ln 2.

### Glow on MNIST

   2 scales (a 28 x 28 image allows two squeezes) of 10 steps each, a step being an ActNorm, an invertible 1 x 1 convolution and an affine coupling layer whose networks are residual CNNs with 64 channels and 4 blocks, Adam at 1e-3 with no weight decay, batch size 64, 60 epochs. The earlier version (3 steps per scale, 8 channels, 10 epochs) had the RealNVP code's defects (see RealNVP on MNIST above), which were fixed here in the same way: the logit transform, dequantization on every split, BatchNorm statistics recomputed before each evaluation, an unbounded translation, identity-initialised coupling layers and the discretization correction. Glow had two more:
   - ActNorm's data-dependent initialisation ran once, at construction, on a single random tensor, so it never saw data; it now runs on the first real batch, as in the Glow paper;
   - the config used Adam with `weight_decay: 1e-5` on weight-normalised convolutions, where the decay only shrinks the direction of channels that receive no gradient, down to norms near 1e-13, where weight norm's backward divides by zero and every gradient becomes NaN (it crashed the run after about 2,500 steps, found with autograd's anomaly detection); the weight decay is 0, as in RealNVP's config.

   The loss is a valid negative log-likelihood (the old values, -44.9 and the like, were not, and cannot be compared). The samples are clean, recognisable digits. Train is 0.06 bits per dimension below val, so it has started to overfit; the gif stops at the best val epoch.

   ```
   python main.py --cfg setup/cfg/glow_mnist.yml
   ```
   ![image](saved/fig/glow_mnist.gif)

   | split | loss | nats per image | bits per dimension |
   |---|---|---|---|
   | train | 10.4097 | 666.2 | 1.226 |
   | val | 10.8948 | 697.3 | 1.283 |
   | test | 10.9104 | 698.3 | 1.285 |

   Lowest val loss 10.8575 (694.9 nats per image, 1.279 bits per dimension) at epoch 57 (the run's last epoch is 60); total time 1 h 3 min 30 s on an RTX 5070 Ti. The logged loss is the negative log-likelihood per image divided by the batch size (64); bits per dimension is nats per image over 784 ln 2.

# Setup

## Environment

   ```
   # create the environment and install the dependencies in requirements.txt
   uv venv --python=3.13
   uv pip install -r requirements.txt
   ```

## Config

   A run is described entirely by one YAML file. This is `setup/cfg/nice_4gauss.yml`:
   ```
   name: ""                          # run name. If empty, then uses current timestamp
   n_gpus: 1                         # 0 = cpu, 1 = cuda:0, >1 = multi-gpu setup
   seed: 0


   run: 
     dataset: 
       name: "four_gaussians"                        # name of the dataset
       split: [0.6, 0.2, 0.2]          # train/val/test split. If the split is provided, then it ignores this. If there is already a train/test split, then we divide the train set into train/val split according to the ratio of the first two elements of the tuple. 
       train: 
         subsample: 1.0                # To speed up train runs for initial debugging. Either an int > 1 representing number of samples to truncate from, or float in [0, 1] representing portion of dataset to train on
         batch_size: 32
         num_workers: 1
         persistent_workers: True     # keep loader workers alive across epochs (needs num_workers > 0)
         pin_memory: True
         # augmentation: []              # potential augmentation 
       val: 
         subsample: 1.0
         batch_size: 32
         num_workers: 1
         persistent_workers: True     # keep loader workers alive across epochs (needs num_workers > 0)
         pin_memory: True
       test: 
         subsample: 1.0
         batch_size: 32
         num_workers: 1
         persistent_workers: True     # keep loader workers alive across epochs (needs num_workers > 0)
         pin_memory: True

     epoch: 0
     total_epochs: 15              # epoch 0 is the untrained baseline, so this trains 14 epochs and the last epoch's distribution plot is the README figure. There is no lr schedule, so this is the same trajectory as the first 14 epochs of a longer run
     dequantize: False

     model:
       name: "nice"
       checkpoint: "" 
       input_shape: [2]
       n_coupling_layers: 20
       scaling_layer: 

       coupling_layer: 
         mlp: 
           dimensions: [2, 50, 50, 50, 50, 50, 50, 50, 50, 2]
           normalizations: [False, False, False, False, False, False, False, False, False]
           activations: ["leaky_relu", "leaky_relu", "leaky_relu", "leaky_relu", "leaky_relu", "leaky_relu", "leaky_relu", "leaky_relu", ""]

     loss: 
       name: "ce"
       # add hyperparameters here

     optimizer: 
       all:                            # one optimizer over every parameter
         name: "adam"                        # sgd, adam 
         checkpoint: ""                  # checkpoint path to optimizer
         lr: 1e-3                        # learning rate
         momentum: 0.0                   # momentum, only relevant for SGD
         betas: [0.9, 0.999]             # betas, relevant only for Adam
         weight_decay: 0.0

   log:
     savedir: ""                       # dummy, will be overrided by saved/name 
     checkpoint: 
       every: 10000
       model: True 
       optimizer: True
     save_best:                        # each entry states its direction: max or min
       - val.average_loss: min
     visualize:                        # one key per figure, named after the trainer method that draws it
       distribution:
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
   - `seed`: seeds `random`, NumPy and torch (CPU and CUDA). For the toy datasets it fixes both the sampled points and their train/val/test split. `setup/cfg/__init__.py`: `Config.set_seed`.
   - `n_gpus`: `0` runs on CPU, `1` on `cuda:0`. `>1` marks the run as distributed, which `main.py` does not implement. `main.py`: `main`; `setup/cfg/__init__.py`: `Config._set_distributed_status`.

   **`run.dataset`**: read by `src/dataset/__init__.py`: `init_dataset`, `init_dataloader`, and the dataset's own factory (`src/dataset/toy.py`: `four_gaussians`).
   - `name`: which dataset factory to call: `four_gaussians`, `moons`, `two_gaussians`, `circles`, `s_curve` (2-D toy densities, `src/dataset/toy.py`) or `mnist`. `init_dataset`.
   - `split`: train/val/test fractions. The toy datasets have a fixed size set in code (8000 points for `four_gaussians`, 10000 for `moons`) and are split with `random_split`, seeded by `seed`. `src/dataset/toy.py`: `_split`.
   - `<split>.subsample`: fraction of that split to keep, in `(0, 1]`. `init_dataset`.
   - `<split>.batch_size`, `<split>.num_workers`, `<split>.pin_memory`, `<split>.persistent_workers`: per-split `DataLoader` settings. `init_dataloader`.
   - There is no shuffle key: train is always shuffled and val/test never are. `init_dataloader`.
   - The MNIST configs also set `shape`, `normalize` and `augmentation`, as on main (`src/dataset/mnist.py`: `mnist`). `normalize` is the identity (mean 0, std 1) so pixels stay in `[0, 1]`, the range dequantization and the logit transform assume, and `augmentation` is empty.

   **`run.epoch`, `run.total_epochs`, `run.dequantize`**
   - `epoch`: the epoch to start from; `0` for a fresh run, and set from the checkpoint on `--resume`. `setup/cfg/__init__.py`: `Config._prepare_cfg_from_checkpoint`.
   - `total_epochs`: the run trains epochs `epoch + 1 … total_epochs − 1`, after an evaluation-only epoch 0 and before a final evaluation-only pass with the test set. `src/trainer/nice.py`: `NICETrainer.run`; `main.py`: `main`.
   - `dequantize`: add `U(0, 1/256)` noise to each training batch and clamp to `[0, 1]`, so a flow fitted to 256-level pixels sees a continuous density. Train only; val and test are not dequantized. `NICETrainer._train`, `RealNVPTrainer._train`. **The Glow trainer always dequantizes and ignores this key** (`src/trainer/glow.py`: `GlowTrainer._train`).

   **`run.model`**: read by `src/model/__init__.py`: `init_model`, which dispatches on `name`. Which trainer runs is chosen from the same `name` (`src/trainer/base.py`: `Trainer.__new__`).
   - `name`: `nice`, `realnvp1d` (2-D data), `realnvp` (images) or `glow`.
   - `checkpoint`: path to a `model.pt` to load before training; empty for random init. `init_model`.
   - `input_shape`: the shape of one sample, `[2]` here and `[1, 28, 28]` for MNIST. `src/model/nice.py`: `NICE`.
   - `n_coupling_layers`: number of additive coupling layers; consecutive layers alternate which half of the coordinates they update. `NICE`.
   - `scaling_layer`: **not read.** `NICE` always ends with a learned diagonal scaling layer (`NICE.ScalingLayer`).
   - `coupling_layer.mlp.dimensions`, `.normalizations`, `.activations`: the MLP inside each coupling layer, in main's three-list form. `dimensions` must start and end at the input dimension (asserted). `NICE.CouplingLayer.MLP`; `src/utils.py`: `activation`.
   - RealNVP and Glow add: `n_scales` (number of scales; for `realnvp1d`, the number of coupling layers), `logit_transform.alpha` (maps `[0, 1]` to `[alpha, 1 − alpha]` before the logit, to avoid `log 0`), `affine_coupling_layer1d.mlp.{latent_channel, depth}` (the `realnvp1d` scale and shift MLPs), `affine_coupling_layer2d.resnet.*` (the residual CNN behind the image coupling layers: `latent_channel`, `n_blocks`, `use_skip`, and per-block `normalizations`, `activations`, `channels`, `kernel_sizes`, `strides`, `paddings`, `weight_norm`), and for Glow `flow_depth` (steps of flow per scale). `src/model/realnvp.py`: `RealNVP1d`, `RealNVP`; `src/model/glow.py`: `Glow`. The empty `squeeze`, `actnorm`, `invertible1x1conv` and `factorout` keys are **not read**.

   **`run.loss`**
   - `name`: built by `src/loss/loss.py`: `init_loss`, but **not used**: every flow trainer minimises the negative mean log-likelihood `−mean(log p(x))` it computes itself from the model's output. `NICETrainer._train`. The reported `average_loss` is the sum of per-batch means divided by the dataset size, so it is about `1/batch_size` of the mean NLL.

   **`run.optimizer.all`**: one optimizer over every parameter. Read by `src/optimizer/__init__.py`: `init_optimizer`.
   - `name`: `sgd` or `adam`.
   - `lr`, `weight_decay`: cast with `float()`, so `1e-3` works even though YAML reads it as a string.
   - `momentum`: SGD only.
   - `betas`: Adam only.
   - `checkpoint`: path to an `optimizer.pt` to restore; set automatically on `--resume`.
   - RealNVP and Glow clip the gradient norm to 1.0 before each step; this is fixed in `RealNVPTrainer._train` and `GlowTrainer._train`, not a key.

   **`log`**: read by `src/logger.py`: `Logger`.
   - `savedir`: overwritten with `saved/<name>`; the value in the file is ignored. `setup/cfg/__init__.py`: `Config.__init__`.
   - Metrics are written to `<epoch>/metrics.json` (and wandb) every epoch; there is no key for it. `Logger.save`.
   - `checkpoint.every`, `checkpoint.model`, `checkpoint.optimizer`: save `model.pt` / `optimizer.pt` every N epochs. Both must have been on for `--resume` to find an epoch to restart from. With `every: 10000`, as here, only epoch 0 is saved. `Logger.save`.
   - `save_best`: a list of `{metric: max}` or `{metric: min}` entries, one per flattened metric whose best epoch to keep. The direction is mandatory: a bare `val.average_loss` raises. Whenever a metric strictly improves, `saved/<run>/best_<metric>` is repointed at that epoch, and that epoch gets a checkpoint and every `visualize` figure even where `checkpoint.every` or a figure's `every` would have skipped it; what was written only for being best is deleted once no `best_*` link points at it. `--resume` reads the current bests back from the links. `Logger._update_best`.
   - `visualize.<name>.every`: draw the figure `<name>`, a trainer method that returns a matplotlib figure, every N epochs and save it as `<epoch>/<name>.png` (and to wandb when it is on). The flow trainers have two. `sample`: a 5 × 5 grid of samples from the flow (image configs only; `NICETrainer.sample`). `distribution`: the val points next to the learned density on `[−10, 10]²`, the teaser figures (2-D configs only; it raises otherwise; `NICETrainer.distribution`). `Logger._visualize`.
   - `diagnose.every`: how often the weight and gradient histograms below are logged. `Logger.save`.
   - `diagnose.weights`, `diagnose.gradients`: per-parameter histograms, sent to wandb only. `Logger.save`, `_histogram`.
   - `abandon` (optional; `epoch`, `metric`, `below`): stop a run whose flattened metric is still below a threshold at a given epoch. Used by sweeps. `Logger.save`.
   - `wandb.enabled`, `wandb.entity`, `wandb.project`: log metrics to Weights & Biases. Off in every flow config; turn it on only after `wandb login`. `Logger.__init__`.

# Run

## A single run

   ```
   # train from scratch
   python main.py --cfg setup/cfg/nice_4gauss.yml

   # continue a run from its newest epoch that saved both model.pt and optimizer.pt
   python main.py --cfg saved/<name>/cfg.yml --resume

   # print a CPU/GPU bottleneck report at the end
   python main.py --cfg setup/cfg/nice_4gauss.yml --profile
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

### *NICE uses 20 coupling layers with 8-hidden-layer MLPs, even for a 2-D density.*

   NICE uses a deep coupling stack and deep MLPs because a small one does not learn even four Gaussians: a 6-coupling-layer NICE with 3-hidden-layer MLPs trained with SGD stayed stuck on one centred Gaussian, while 20 coupling layers with 8-hidden-layer MLPs and Adam (`nice_4gauss.yml`) let the density split toward the four modes. At one point a dataset of 10000 points converged badly, and decreasing it to 1000 seemed to let the model escape the unimodal fit earlier; this did not turn out to be a problem.

### *Image flows see pixels in `[0, 1]`, dequantized during training.*

   The MNIST configs normalize with mean 0 and std 1, so pixels keep the `[0, 1]` range that the logit transform and dequantization assume. Adding `U(0, 1/256)` noise to the 256-level pixels turns them into a continuous density; without it a flow can put unbounded density on the discrete values.

### *The trainer computes the flow's loss itself.*

   A flow's objective is the negative log-likelihood that its own forward pass returns, `−mean(log p(x))`, so the trainer takes it from the model output rather than from `src/loss/`. The `loss` section is still built by `init_loss`, but nothing uses it.

