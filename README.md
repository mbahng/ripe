# Variational Autoencoders

   A VAE and a class-conditional VAE (CVAE) on MNIST, with fully connected encoders and decoders trained on the negative ELBO.

   Each figure is an animation of one of the four figures a run saves into `saved/<run>/<epoch>/` (every epoch here, by `log.visualize`), from the untrained epoch 0 up to the epoch with the lowest val loss (tracked by `log.save_best`, which also links `saved/<run>/best_val.average_loss` to that epoch). The gifs are assembled afterwards from those saved frames and copied into `saved/fig/` so they live in the repo; the code itself writes only the frames. The loss is the negative ELBO per sample, in nats, so lower is better. The table under each model is that run's final epoch, which can come after the best one. Times are the wall clock of the whole `python main.py` call on an RTX 5070 Ti, data loading and startup included. Every run is on the GPU (`n_gpus: 1`) in Python 3.13, so a rerun varies a little, because cuDNN's kernels are not deterministic.

### VAE on MNIST

   ```
   python main.py --cfg setup/cfg/vae_mnist.yml
   ```

   Samples from the prior (`sample_digits`):

   ![image](saved/fig/vae_mnist_sample_digits.gif)

   Reconstructions of val images, originals on the left and reconstructions on the right (`reconstruct`):

   ![image](saved/fig/vae_mnist_reconstruct.gif)

   Interpolations between class centroids in latent space (`interpolate`):

   ![image](saved/fig/vae_mnist_interpolate.gif)

   Posterior means of the val set in the 2-D latent space (`visualize_latent_space`):

   ![image](saved/fig/vae_mnist_visualize_latent_space.gif)

   | split | negative ELBO per sample |
   |---|---|
   | train | 109.8194 |
   | val | 115.4589 |
   | test | 115.7921 |

   Lowest val loss 115.1583 at epoch 48 (the run's last epoch is 49); total time 3 min 10 s on an RTX 5070 Ti.

### CVAE on MNIST

   ```
   python main.py --cfg setup/cfg/cvae_mnist.yml
   ```

   Samples from the prior (`sample_digits`):

   ![image](saved/fig/cvae_mnist_sample_digits.gif)

   Reconstructions of val images, originals on the left and reconstructions on the right (`reconstruct`):

   ![image](saved/fig/cvae_mnist_reconstruct.gif)

   Interpolations between class centroids in latent space (`interpolate`):

   ![image](saved/fig/cvae_mnist_interpolate.gif)

   Posterior means of the val set in the 2-D latent space (`visualize_latent_space`):

   ![image](saved/fig/cvae_mnist_visualize_latent_space.gif)

   | split | negative ELBO per sample |
   |---|---|
   | train | 103.9244 |
   | val | 108.5779 |
   | test | 108.6764 |

   Lowest val loss 108.4148 at epoch 44 (the run's last epoch is 49); total time 3 min 16 s on an RTX 5070 Ti.

# Setup

## Environment

   ```
   # create the environment and install the dependencies in requirements.txt
   uv venv --python=3.13
   uv pip install -r requirements.txt
   ```

## Config

   A run is described entirely by one YAML file. This is `setup/cfg/vae_mnist.yml`:
   ```
   name: ""                          # run name. If empty, then uses current timestamp
   seed: 0
   n_gpus: 1                         # 0 = cpu, 1 = cuda:0, >1 = multi-gpu setup

   run: 
     dataset: 
       name: "mnist"                        # name of the dataset
       shape: [28, 28]                 # must match model.input_shape[1:]
       normalize:                      # identity: the decoder ends in a sigmoid and the ELBO uses BCE, so pixels must stay in [0, 1]
         mean: [0.0]
         std: [1.0]
       augmentation:                   # online, train split only. 0 disables a step.
         rotation: 0                   # degrees
         translate: 0                  # max shift, as a fraction of width/height
         scale: 0                      # zoom, +/- this fraction
         shear: 0                      # degrees
       split: [0.6, 0.2, 0.2]          # train/val/test split. If the split is provided, then it ignores this. If there is already a train/test split, then we divide the train set into train/val split according to the ratio of the first two elements of the tuple. 
       train: 
         subsample: 1.0                # To speed up train runs for initial debugging. Either an int > 1 representing number of samples to truncate from, or float in [0, 1] representing portion of dataset to train on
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
     total_epochs: 50

     model:                              # each model has different hyperparameters, so case-by-case  
       name: "vae"    # determines the class it will instantiate 
       input_shape: [1, 28, 28]
       encoder: 
         name: 
         dimensions: [784, 400, 200, 20, 10] 
         activations: ["relu", "relu", "relu", ""] 
         normalizations: [False, False, False, False]
       decoder: 
         name: 
         dimensions: [10, 20, 200, 400, 784]
         activations: ["relu", "relu", "relu", "sigmoid"]
         normalizations: [False, False, False, False]
       checkpoint: ""

     loss: 
       name: "elbo"
       # add hyperparameters here

     optimizer: 
       all:
         name: "adam"                        # sgd, adam 
         checkpoint: ""                  # checkpoint path to optimizer
         lr: 1e-3                        # learning rate
         momentum: 0.0                   # momentum, only relevant for SGD
         betas: [0.9, 0.999]             # betas, relevant only for Adam
         weight_decay: 0.0

   log:
     savedir: ""                       # dummy, will be overrided by saved/name 
     checkpoint: 
       every: 5 
       model: True 
       optimizer: True
     save_best:                        # each entry states its direction: max or min
       - val.average_loss: min
     visualize:                        # one key per figure, named after the trainer method that draws it
       sample_digits:
         every: 1
       reconstruct:
         every: 1
       interpolate:
         every: 1
       visualize_latent_space:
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
   - `name`: which dataset factory to call. `init_dataset`.
   - `shape`: images are resized to this. It must match `model.input_shape[1:]`; nothing checks it. `mnist`.
   - `normalize.mean`, `normalize.std`: per-channel statistics applied to every split after `ToTensor`. Here they are the identity (mean 0, std 1), so pixels stay in [0, 1]; see Design Choices. `mnist`.
   - `augmentation`: online, train split only, redrawn every epoch; `0` disables a step. MNIST takes `rotation` (degrees), `translate` and `scale` (fractions), `shear` (degrees). All are off here. `src/dataset/mnist.py`: `augmentations`.
   - `split`: train/val/test fractions. MNIST has no published val split, so val is carved out of train, stratified by label. `src/dataset/split.py`: `stratified_indices`.
   - `<split>.subsample`: fraction of that split to keep, in `(0, 1]`. `init_dataset`.
   - `<split>.batch_size`, `<split>.num_workers`: per-split `DataLoader` settings. `init_dataloader`.
   - `<split>.pin_memory`, `<split>.persistent_workers`: per-split `DataLoader` settings. `init_dataloader`.
   - There is no shuffle key: train is always shuffled and val/test never are. `init_dataloader`.

   **`run.epoch`, `run.total_epochs`**
   - `epoch`: the epoch to start from; `0` for a fresh run, and set from the checkpoint on `--resume`. `setup/cfg/__init__.py`: `Config._prepare_cfg_from_checkpoint`.
   - `total_epochs`: the run trains epochs `epoch + 1 … total_epochs − 1`, after an evaluation-only epoch 0 and before a final evaluation-only pass with the test set. `src/trainer/vae.py`: `VAETrainer.run`; `main.py`: `main`.

   **`run.model`**: read by `src/model/__init__.py`: `init_model`, which dispatches on `name`. Which trainer runs is chosen from the same `name` (`src/trainer/base.py`: `Trainer.__new__`).
   - `name`: `vae` (`src/model/vae.py`: `VAE`, trained by `src/trainer/vae.py`: `VAETrainer`) or `cvae` (`src/model/cvae.py`: `CVAE`, trained by `src/trainer/cvae.py`: `CVAETrainer`).
   - `checkpoint`: path to a `model.pt` to load before training; empty for random init. `init_model`.
   - `input_shape`: the shape `VAE.sample` reshapes decoder outputs to. `VAE.__init__`, `VAE.sample`.
   - `encoder.dimensions`: input width first, latent dimension last. All but the last pair form the hidden stack; the last pair is the two heads that output the posterior mean `mu` and log-variance `logvar`. Here `784 → 400 → 200 → 20`, then `20 → 10` for each head, so the latent space is 10-dimensional. `VAE.Encoder`.
   - `encoder.activations`, `encoder.normalizations`: one entry per hidden layer (`""` for none, `True` for a `BatchNorm1d`). The last entry belongs to the `mu`/`logvar` heads, which have neither, so it is ignored. `VAE.Encoder`; `src/utils.py`: `activation`.
   - `decoder.dimensions`, `decoder.activations`, `decoder.normalizations`: the decoder MLP, latent dimension first and image width last; the final `sigmoid` keeps outputs in [0, 1] for the BCE term. `VAE.Decoder`.
   - `encoder.name`, `decoder.name`: empty and **not read**.

   **`run.loss`**: read by `src/loss/loss.py`: `init_loss`.
   - `name`: `elbo`, the negative ELBO: binary cross-entropy between the reconstruction and the input plus the KL divergence from the diagonal-Gaussian posterior to the standard normal prior, both summed over the batch (Kingma and Welling, Eq. 10). It takes no other keys. `ELBO`.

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
   - `save_best`: a list of `{metric: max}` or `{metric: min}` entries, one per flattened metric whose best epoch to keep. The direction is mandatory: a bare `val.average_loss` raises. Whenever a metric strictly improves, `saved/<run>/best_<metric>` is repointed at that epoch (e.g. `best_val.average_loss -> 0048`), and that epoch gets a checkpoint and every `visualize` figure even where `checkpoint.every` or a figure's `every` would have skipped it; what was written only for being best is deleted once no `best_*` link points at it. `--resume` reads the current bests back from the links. `Logger._update_best`.
   - `visualize.<name>.every`: draw the figure `<name>`, a trainer method that returns a matplotlib figure, every N epochs and save it as `<epoch>/<name>.png` (and to wandb when it is on). The VAE and CVAE trainers have four:
     - `sample_digits`: a 5 × 10 grid of digits decoded from latent samples drawn from the prior. `VAETrainer.sample_digits`.
     - `reconstruct`: val images next to their reconstructions. `VAETrainer.reconstruct`.
     - `interpolate`: decodes points on the line between two digit classes' latent centroids. `VAETrainer.interpolate`.
     - `visualize_latent_space`: a scatter of the val set's posterior means in the first two latent dimensions, coloured by digit. `VAETrainer.visualize_latent_space`.
   - `diagnose.every`: how often the weight and gradient histograms below are logged. `Logger.save`.
   - `diagnose.weights`, `diagnose.gradients`: per-parameter histograms, sent to wandb only. `Logger.save`, `_histogram`.
   - `abandon` (optional; `epoch`, `metric`, `below`): stop a run whose flattened metric is still below `below` at epoch `epoch`. Used by sweeps. It only suits metrics where higher is better, and this branch logs only losses, so neither config sets it. `Logger.save`.
   - `wandb.enabled`, `wandb.entity`, `wandb.project`: log metrics to Weights & Biases. `Logger.__init__`.

   **What `cvae_mnist.yml` changes.** `model.name: "cvae"`. Both the encoder and the decoder take `n_classes: 10` and concatenate a one-hot label to their input (`CVAE.Encoder.forward`, `CVAE.Decoder.forward`), so their first widths grow by 10: the encoder's input is `794 = 784 + 10`, and the decoder's is `20 = 10 + 10` (latent plus label). The encoder's hidden stack is otherwise the same. Everything else is identical to `vae_mnist.yml`.

# Run

## A single run

   ```
   # train from scratch
   python main.py --cfg setup/cfg/vae_mnist.yml

   # continue a run from its newest epoch that saved both model.pt and optimizer.pt
   python main.py --cfg saved/<name>/cfg.yml --resume

   # print a CPU/GPU bottleneck report at the end
   python main.py --cfg setup/cfg/vae_mnist.yml --profile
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

### *Pixels are left in [0, 1], with identity normalization.*

   Both configs set `normalize` to mean 0 and std 1. The decoder ends in a sigmoid and the reconstruction term is binary cross-entropy, which treats each pixel as a Bernoulli probability, so the inputs have to stay in [0, 1]. MNIST's usual mean/std normalization would push them outside it.

### *The loss is the negative ELBO, summed over the batch.*

   `ELBO` is Kingma and Welling's Eq. 10 as written: reconstruction BCE plus the closed-form KL divergence between the diagonal-Gaussian posterior and the standard normal prior, both with `reduction='sum'`. That keeps the two terms on the same per-batch scale, but it ties the learning rate to `batch_size`, as on main.

### *The encoder's last pair of widths are two heads, not a layer.*

   `encoder.dimensions` ends in the hidden width and the latent dimension, and that last pair becomes two parallel `Linear` layers, one for `mu` and one for `logvar`. The latent dimension is therefore read off the same list as the rest of the encoder, rather than from a separate key that could disagree with it.

### *The CVAE conditions by concatenating a one-hot label.*

   `CVAE.Encoder` and `CVAE.Decoder` each concatenate `one_hot(y)` to their input, which is why their first widths include `n_classes`. It is the simplest conditioning that lets `sample_digits` pick the digit it generates.

### *Diagnostics are four figures that show what a VAE has learned.*

   A VAE has no accuracy to report, so the logger saves four figures instead: samples from the prior (`sample_digits`), reconstructions of val images (`reconstruct`), interpolations between class centroids in latent space (`interpolate`), and the posterior means of the val set (`visualize_latent_space`). Each is a trainer method returning a matplotlib figure, so the logger stays model-agnostic.
