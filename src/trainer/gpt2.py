import torch
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from enum import Enum, auto
from tqdm import tqdm
import sys
import time
from copy import deepcopy
from pprint import pprint
from torch.utils.data import Subset
from .base import Trainer 
from ..model import GPT2
from ..optimizer import init_optimizer
from ..loss import init_loss
from ..dataset import init_dataloader
from ..model import init_model 

class GPT2Trainer(Trainer):
  """Trainer for autoregressive next-token language models (GPT-2)."""

  model: GPT2

  class Stage(Enum):
    EVAL = auto()   # one pass over the train set with no optimizer step and no epoch increment
    TRAIN = auto()  # a normal epoch: forward, backward, step

  def __init__(self, device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs):
    super().__init__(device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs)

    # coupled fields: the model's context window and vocabulary must be the dataset's
    assert model_cfg["block_size"] == dataset_cfg["block_size"]
    assert model_cfg["vocab_size"] == dataset_cfg["vocab_size"]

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

    # init_dataset wraps the split in a Subset only when subsampling, so unwrap to the TextDataset
    train_ds = self.train_dl.dataset
    while isinstance(train_ds, Subset): train_ds = train_ds.dataset
    if train_ds.vocab_size != model_cfg["vocab_size"]: # type: ignore
      raise ValueError(f"dataset has {train_ds.vocab_size} tokens but model.vocab_size is {model_cfg['vocab_size']}") # type: ignore
    self.itos = train_ds.itos # type: ignore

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
    self.model.train(update)
    # Get the original terminal stdout if logger has redirected it
    tqdm_file = getattr(sys.stdout, 'terminal', sys.stdout)
    for batch in tqdm(self.train_dl, leave=False, file=tqdm_file):
      x, y = batch["x"].to(self.device), batch["y"].to(self.device)
      logits = self.model(x)
      loss = self.loss(logits.view(-1, self.model.vocab_size), y.view(-1))

      if update: 
        self.model.zero_grad()
        loss.backward()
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
    self.model.eval()
    # Get the original terminal stdout if logger has redirected it
    tqdm_file = getattr(sys.stdout, 'terminal', sys.stdout)
    for batch in tqdm(self.val_dl, leave=False, file=tqdm_file):
      x, y = batch["x"].to(self.device), batch["y"].to(self.device)
      logits = self.model(x)
      loss = self.loss(logits.view(-1, self.model.vocab_size), y.view(-1))
      val_metrics["total_loss"] += loss.item()
      val_metrics["average_loss"] = val_metrics["total_loss"] / len(self.val_dl.dataset) # type: ignore

    val_metrics["time"] = time.time() - start
    self.metrics["val"] = val_metrics
    return val_metrics

  @torch.no_grad
  def test(self): 
    test_metrics = deepcopy(self._metrics)
    start = time.time()
    self.model.eval()
    # Get the original terminal stdout if logger has redirected it
    tqdm_file = getattr(sys.stdout, 'terminal', sys.stdout)
    for batch in tqdm(self.test_dl, leave=False, file=tqdm_file):
      x, y = batch["x"].to(self.device), batch["y"].to(self.device)
      logits = self.model(x)
      loss = self.loss(logits.view(-1, self.model.vocab_size), y.view(-1))
      test_metrics["total_loss"] += loss.item()
      test_metrics["average_loss"] = test_metrics["total_loss"] / len(self.test_dl.dataset) # type: ignore

    test_metrics["time"] = time.time() - start
    self.metrics["test"] = test_metrics
    return test_metrics

  @torch.no_grad
  @torch.no_grad()
  def _sample(self, n_chars: int = 500) -> str:
    """
    n_chars characters sampled from an empty context. The random state is fixed here (and restored
    afterwards), so every epoch's sample starts from the same random numbers and differs from the
    last only by what the model has learned.
    """
    self.model.eval()
    with torch.random.fork_rng():
      torch.manual_seed(0)
      context = torch.zeros((1, 1), dtype=torch.long, device=self.device)  # Start with empty context
      generated = self.model.generate(context, max_tokens=n_chars)
    return ''.join([self.itos[i] for i in generated[0].tolist()])

  def generate_text(self):  
    generated_text = self._sample()
    print("\n" + "="*50)
    print("Generated text:")
    print("="*50)
    print(generated_text)

  def sample_text(self):
    """The text `_sample` generates, drawn as a figure: the log.visualize figure, one frame per epoch."""
    fig = plt.figure(figsize=(9, 4.6))
    ax = fig.add_axes((0.03, 0.02, 0.94, 0.87))
    ax.axis("off")
    lines = [w for line in self._sample().split("\n") for w in (textwrap.wrap(line, 64) or [""])]
    ax.text(0.0, 1.0, "\n".join(lines), family="monospace", fontsize=10, va="top", ha="left", transform=ax.transAxes)
    fig.suptitle(f"epoch {self.epoch}: 500 characters sampled from an empty context", fontsize=11)
    return fig
