import torch
import torch.nn.functional as F
from enum import Enum, auto
from tqdm import tqdm
import sys, time
import numpy as np
from copy import deepcopy
from pprint import pprint
from .base import Trainer
from ..model.gan import GAN
from ..optimizer import init_optimizer
from ..loss import init_loss
from ..dataset import init_dataloader
from ..model import init_model
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class GANTrainer(Trainer):
  """Trainer for the GAN: alternates discriminator and generator steps, n_critic discriminator steps per generator step."""

  model: GAN

  class Stage(Enum):
    EVAL = auto()   # one pass over the train set with no optimizer step and no epoch increment
    TRAIN = auto()  # a normal epoch: alternating discriminator / generator steps

  def __init__(self, device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs):
    super().__init__(device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs)

    self.device = device

    dls = init_dataloader(dataset_cfg)
    self.train_dl, self.val_dl, self.test_dl = dls["train"], dls["val"], dls["test"]

    self.model = init_model(model_cfg).to(self.device)
    self.model.device = self.device

    self.loss = init_loss(loss_cfg)
    self.optimizer = init_optimizer(optimizer_cfg, self.model)

    self.epoch = epoch
    self.total_epochs = kwargs["total_epochs"]

    # the metrics to keep track of
    self._metrics = { 
      "discriminator_loss" : 0.0,  
      "generator_loss" : 0.0, 
      "total_loss" : 0.0, 
      "time" : 0.0
    }

    self.metrics = {
      "train" : deepcopy(self._metrics),
      "val" : deepcopy(self._metrics),
      "test" : deepcopy(self._metrics)
    }

    self.n_critic = kwargs.get("n_critic", 1)

    # the latents every sample figure is drawn from, fixed once, so that successive epochs show the same 30 noise vectors
    # through a generator that is improving: the figures are the frames of one animation
    generator = torch.Generator(device=self.device).manual_seed(0)
    self.fixed_z = torch.randn(30, self.model.generator.latent_dim, generator=generator, device=self.device)

  def run(self, logger):
    for epoch in range(self.epoch + 1, self.total_epochs):
      print(f"Epoch: {epoch}")
      self.train(stage=self.Stage.TRAIN)
      self.val()

      pprint(self.metrics)
      logger.save(self)

  def train(self, stage=None):
    if stage is None:
      raise ValueError(f"train() needs an explicit stage, one of {[s.name for s in self.Stage]}")
    with torch.set_grad_enabled(stage != self.Stage.EVAL):
      return self._train(stage)

  def _train(self, stage):
    update = stage != self.Stage.EVAL
    train_metrics = deepcopy(self._metrics)
    counts = {"discriminator_loss": 0, "generator_loss": 0}
    start = time.time()
    self.model.train()
    # Get the original terminal stdout if logger has redirected it
    tqdm_file = getattr(sys.stdout, 'terminal', sys.stdout)
    for i, batch in enumerate(tqdm(self.train_dl, leave=False, file=tqdm_file)): 
      x_true = batch["x"].to(self.device)
      z_gen = self.model.generator.sample(x_true.size(0))

      if i % (self.n_critic + 1) != 0: 
        # discriminator step: n_critic of them per generator step
        self.model.discriminator.toggle_grad(True)
        self.model.generator.toggle_grad(False)
        x_gen = self.model.generator(z_gen)
        loss = self.loss.discriminator(self.model.discriminator(x_true), self.model.discriminator(x_gen))
        name = "discriminator_loss"
      else: 
        # generator step
        self.model.discriminator.toggle_grad(False)
        self.model.generator.toggle_grad(True)
        loss = self.loss.generator(self.model.discriminator(self.model.generator(z_gen)))
        name = "generator_loss"

      if update: 
        # every gradient is cleared first, so the step below only moves the network whose loss this is; with one optimizer over both networks, clearing only this network's
        # gradients left the other's from its last step in place, and Adam stepped it again with them
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
      train_metrics[name] += loss.item()
      counts[name] += 1

    for name, n in counts.items():
      train_metrics[name] /= max(n, 1)
    train_metrics["time"] = time.time() - start
    train_metrics["total_loss"] = train_metrics["generator_loss"] + train_metrics["discriminator_loss"]
    self.metrics["train"] = train_metrics
    if update: self.epoch += 1 
    return train_metrics

  @torch.no_grad
  def _evaluate(self, loader):
    """Both losses on every batch of `loader`, each a mean over batches, so splits of different size can be compared."""
    metrics = deepcopy(self._metrics)
    start = time.time()
    self.model.eval()
    tqdm_file = getattr(sys.stdout, 'terminal', sys.stdout)
    n = 0
    for batch in tqdm(loader, leave=False, file=tqdm_file):
      x_true = batch["x"].to(self.device)
      x_gen = self.model.generator(self.model.generator.sample(x_true.size(0)))
      logit_true, logit_false = self.model.discriminator(x_true), self.model.discriminator(x_gen)
      metrics["discriminator_loss"] += self.loss.discriminator(logit_true, logit_false).item()
      metrics["generator_loss"] += self.loss.generator(logit_false).item()
      n += 1
    metrics["discriminator_loss"] /= max(n, 1)
    metrics["generator_loss"] /= max(n, 1)
    metrics["total_loss"] = metrics["generator_loss"] + metrics["discriminator_loss"]
    metrics["time"] = time.time() - start
    return metrics

  def val(self): 
    self.metrics["val"] = self._evaluate(self.val_dl)
    return self.metrics["val"]

  def test(self): 
    self.metrics["test"] = self._evaluate(self.test_dl)
    return self.metrics["test"]

  @torch.no_grad
  def sample(self, rows: int = 5, cols: int = 6):
    """rows * cols generated images from the fixed latents (see __init__), as a grid."""
    shape = next(iter(self.train_dl))["x"][0].shape
    x = self.model.generator(self.fixed_z[:rows * cols]).reshape(-1, *shape).cpu().numpy()

    fig, axes = plt.subplots(rows, cols, figsize=(1.7 * cols, 1.7 * rows))
    for i, ax in enumerate(axes.flatten()):
      ax.imshow(x[i, 0, :, :], cmap='gray', vmin=0, vmax=1)
      ax.axis('off')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, wspace=0.05, hspace=0.05)
    return fig

  def distribution(self):
    # 1. Create grid for decision boundary
    range_limit = 8 
    x = np.linspace(-range_limit, range_limit, 100)
    y = np.linspace(-range_limit, range_limit, 100)
    X, Y = np.meshgrid(x, y)
    grid = torch.tensor(np.stack([X.flatten(), Y.flatten()], axis=1), dtype=torch.float32)

    # Move to device
    device = next(self.model.parameters()).device
    grid = grid.to(device)

    # Get discriminator output
    with torch.no_grad():
      D_out = torch.sigmoid(self.model.discriminator(grid)).cpu().numpy().reshape(100, 100)

    # 2. Sample from generator for density
    z = self.model.generator.sample(10000).to(device)
    with torch.no_grad():
      G_out = self.model.generator(z).cpu().numpy()

    # Get true data samples
    true_samples = []
    current_count = 0
    for batch in self.train_dl:
      x = batch["x"]
      true_samples.append(x.numpy())
      current_count += x.size(0)
      if current_count >= 10000:
        break
    true_samples = np.concatenate(true_samples, axis=0)[:10000]

    # 3. Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # --- Plot 1: Samples ---
    ax = axes[0]
    
    # Generated samples scatter plot
    ax.scatter(true_samples[:, 0], true_samples[:, 1], c='red', alpha=0.1, s=5, label='True Data')
    ax.scatter(G_out[:, 0], G_out[:, 1], c='blue', alpha=0.1, s=5, label='Generated Data')
    
    ax.set_xlim([-range_limit, range_limit])
    ax.set_ylim([-range_limit, range_limit])
    ax.set_title(f"True vs Generated Samples (Epoch {self.epoch})")
    ax.legend()

    # --- Plot 2: Discriminator Output ---
    ax = axes[1]

    # Discriminator heatmap
    cont = ax.contourf(X, Y, D_out, levels=20, cmap='RdBu_r', alpha=0.8, vmin=0, vmax=1)
    fig.colorbar(cont, ax=ax, label='D(x) Probability')

    ax.set_xlim([-range_limit, range_limit])
    ax.set_ylim([-range_limit, range_limit])
    ax.set_title(f"Discriminator Probability (Epoch {self.epoch})")
    # ax.legend() # Removed as colorbar serves as legend

    return fig
