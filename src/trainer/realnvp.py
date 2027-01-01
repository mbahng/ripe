import torch
from enum import Enum, auto
from tqdm import tqdm
import sys
import time
from copy import deepcopy
from pprint import pprint
from .base import Trainer
import matplotlib.pyplot as plt
from ..optimizer import init_optimizer
from ..loss import init_loss
from ..dataset import init_dataloader
from ..model import init_model
from ..model.realnvp import RealNVP 

class RealNVPTrainer(Trainer):

  model: RealNVP

  class Stage(Enum):
    EVAL = auto()   # one pass over the train set with no optimizer step and no epoch increment
    TRAIN = auto()  # a normal epoch: forward, backward, step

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
      "total_loss" : 0.0, 
      "time" : 0.0
    }

    self.metrics = {
      "train" : deepcopy(self._metrics),
      "val" : deepcopy(self._metrics),
      "test" : deepcopy(self._metrics)
    }
    self.dequantize = kwargs["dequantize"]
    # 0 = evaluate with BatchNorm's running averages as they are, see _recalibrate_batchnorm
    self.bn_recalibration_batches = kwargs.get("bn_recalibration_batches", 0)

  def _eval_generator(self):
    """A fixed-seed generator, so val and test see the same dequantization noise every epoch and a change in their loss is the model's."""
    return torch.Generator(device=self.device).manual_seed(0)

  @torch.no_grad
  def _recalibrate_batchnorm(self):
    """
    Recompute every BatchNorm layer's running statistics from the first `bn_recalibration_batches`
    train batches, as a plain average over them, before evaluating. The default running average
    (momentum 0.1) is a window of about ten batches taken while the weights are still moving, so the
    statistics the eval-mode network normalises with are noisy and lag the weights; the coupling
    networks sit inside 16 invertible layers, which amplifies that, and val loss jumped by hundreds of
    nats between epochs while the train loss fell steadily.
    """
    if not self.bn_recalibration_batches:
      return
    norms = [m for m in self.model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in norms]
    for m in norms:
      m.reset_running_stats()
      m.momentum = None  # cumulative average over the batches seen
    self.model.train()
    for i, batch in enumerate(self.train_dl):
      if i >= self.bn_recalibration_batches:
        break
      self.model(self._dequantize(batch["x"].to(self.device)))
    for m, momentum in zip(norms, momenta):
      m.momentum = momentum

  def _dequantize(self, x, generator=None):
    """
    Map the 256 pixel levels k / 255 to a continuous density, x' = (255 x + u) / 256 with u ~ U[0, 1), which
    lies in [0, 1) and gives every level its own bin of width 1 / 256 (Dinh et al. 2017, Section 4.1).
    Adding u / 256 and clamping, as before, left every white pixel (x = 1) clamped to exactly 1 with no noise:
    a point mass, which a flow can assign unbounded density to. Applied to train, val and test alike, since a
    model trained on dequantized data is only scored fairly on dequantized data.
    """
    if not self.dequantize:
      return x
    u = torch.rand(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    return (x * 255. + u) / 256.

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
    start = time.time()
    if not update:
      self._recalibrate_batchnorm()
    self.model.train(update)
    # Get the original terminal stdout if logger has redirected it
    tqdm_file = getattr(sys.stdout, 'terminal', sys.stdout)
    for batch in tqdm(self.train_dl, leave=False, file=tqdm_file):
      x = batch["x"].to(self.device)

      x = self._dequantize(x)

      _, log_likelihood, _ = self.model(x)
      loss = -torch.mean(log_likelihood)

      if update: 
        self.model.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
      train_metrics["total_loss"] += loss.item() 
      train_metrics["average_loss"] = train_metrics["total_loss"] / len(self.train_dl.dataset) # type: ignore

    train_metrics["time"] = time.time() - start

    self.metrics["train"] = train_metrics
    if update: self.epoch += 1 
    return train_metrics

  @torch.no_grad
  def val(self):
    val_metrics = deepcopy(self._metrics)
    start = time.time()
    self._recalibrate_batchnorm()
    self.model.eval()
    generator = self._eval_generator()
    # Get the original terminal stdout if logger has redirected it
    tqdm_file = getattr(sys.stdout, 'terminal', sys.stdout)
    for batch in tqdm(self.val_dl, leave=False, file=tqdm_file):
      x = self._dequantize(batch["x"].to(self.device), generator)

      _, log_likelihood, _ = self.model(x)
      loss = -torch.mean(log_likelihood)
      val_metrics["total_loss"] += loss.item()
      val_metrics["average_loss"] = val_metrics["total_loss"] / len(self.val_dl.dataset) # type: ignore

    val_metrics["time"] = time.time() - start

    self.metrics["val"] = val_metrics
    return val_metrics

  @torch.no_grad
  def test(self): 
    test_metrics = deepcopy(self._metrics)
    start = time.time()
    self._recalibrate_batchnorm()
    self.model.eval()
    generator = self._eval_generator()
    # Get the original terminal stdout if logger has redirected it
    tqdm_file = getattr(sys.stdout, 'terminal', sys.stdout)
    for batch in tqdm(self.test_dl, leave=False, file=tqdm_file):
      x = self._dequantize(batch["x"].to(self.device), generator)

      _, log_likelihood, _ = self.model(x)
      loss = -torch.mean(log_likelihood)
      test_metrics["total_loss"] += loss.item()
      test_metrics["average_loss"] = test_metrics["total_loss"] / len(self.test_dl.dataset) # type: ignore

    test_metrics["time"] = time.time() - start

    self.metrics["test"] = test_metrics
    return test_metrics

  @torch.no_grad
  def sample(self): 
    # make sure to permute so that channel dimension is last
    img = self.model.sample(25).permute(0, 2, 3, 1).detach().cpu().numpy()
    fig, axes = plt.subplots(5, 5, figsize=(10, 10))
    for i, ax in enumerate(axes.flat):
      ax.imshow(img[i], cmap='gray'); ax.axis('off')

    plt.tight_layout()
    return fig

  @torch.no_grad
  def distribution(self):
    if self.model.idim != torch.Size([2]): 
      raise AttributeError("The dimension must be 2. ")

    ds = self.val_dl.dataset
    if hasattr(ds, "tensors"):
      data = ds.tensors[0]
    else:
      data = torch.stack([ds[i][0] for i in range(len(ds))])

    self.model.eval()
    # Create a grid of points
    x_range = torch.linspace(-10, 10, 200).to(self.device)
    y_range = torch.linspace(-10, 10, 200).to(self.device)
    xx, yy = torch.meshgrid(x_range, y_range, indexing='ij')
    grid_points = torch.stack([xx.flatten(), yy.flatten()], dim=1)

    # Compute log-likelihood for each point
    _, log_likelihood = self.model(grid_points)
    log_likelihood = log_likelihood.detach().cpu().reshape(200, 200)

    # Convert to probability density
    prob_density = torch.exp(log_likelihood)

    # Plot the heatmap and scatter 
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Plot data scatter
    axes[0].scatter(data[:,0].detach().cpu(), data[:,1].detach().cpu(), c="r", s=3, alpha=0.5)
    axes[0].set_title('Data Distribution')
    axes[0].set_xlim(-10, 10)
    axes[0].set_ylim(-10, 10)
    axes[0].set_aspect('equal')

    # Plot learned distribution heatmap
    im = axes[1].imshow(prob_density.T, extent=[-10, 10, -10, 10], origin='lower', cmap='viridis', aspect='auto') # type: ignore
    axes[1].set_title('Learned Probability Distribution (Flow Model)')
    axes[1].set_aspect('equal')
    fig.colorbar(im, ax=axes[1], label='Probability Density')
    
    return fig


