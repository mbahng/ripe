import os
import sys
import yaml
import numpy as np
import torch
from .trainer import Trainer
import wandb
import json
from torch.nn.parallel import DistributedDataParallel as DDP
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def _histogram(tensor, num_bins=64, eps=1e-8):
  """wandb.Histogram that survives collapsed (constant) tensors, e.g. under huge weight decay or a BatchNorm weight at its init of 1.

  The range is computed in float64 and widened only when it is degenerate. Padding a float32 array by a fixed eps does not work: 1.0 - 1e-8 rounds back to 1.0 in float32, so a tensor of ones still gave a zero-width range and np.histogram raised.
  """
  arr = tensor.detach().double().cpu().numpy().ravel()
  arr = arr[np.isfinite(arr)]
  if arr.size == 0:
    return None
  lo, hi = arr.min(), arr.max()
  if lo == hi:
    pad = max(abs(lo) * 1e-6, eps)
    lo, hi = lo - pad, hi + pad
  return wandb.Histogram(np_histogram=np.histogram(arr, bins=num_bins, range=(lo, hi))) # type: ignore

class Logger: 
  """
  Logs and saves the following. 
    - configuration files 
    - Metrics as json 
    - Model and optimize state_dicts 
    - figures and visuals per epoch
    - logs to wandb 
  Should add custom functions for saving other data specific to your project. 
  """

  def __init__(self, cfg, device=None):
    cfg_log = cfg["log"]
    self.savedir = cfg_log["savedir"]

    self.track = cfg_log["track"]
    self.checkpoint = cfg_log["checkpoint"] 
    self.diagnose = cfg_log["diagnose"]
    # Optional. {epoch, metric, below}: give up on a run that is still this bad at
    # a fixed epoch, so a sweep spends its budget elsewhere. Absent means never.
    self.abandon = cfg_log.get("abandon")

    self.wandb_enabled = cfg_log["wandb"]["enabled"]
    self.is_distributed = True if cfg["n_gpus"] > 1 else False
    self.device = device

    os.makedirs(self.savedir, exist_ok=True)
    self._save_cfg(cfg)
    self._setup_stdout_logging()

    # Only initialize wandb on device 0 to avoid creating multiple runs
    if self.wandb_enabled and (not self.is_distributed or self.device == 0):
      self.wandb_logger = wandb.init(
        # Set the wandb entity where your project will be logged (generally your team name).
        entity=cfg_log["wandb"]["entity"],
        # Set the wandb project where this run will be logged.
        project=cfg_log["wandb"]["project"],
        # Track hyperparameters and run metadata.
        config=cfg,
        name=cfg["name"],
        # Store wandb data in the same directory as other run data
        dir=self.savedir
      )
    else:
      self.wandb_logger = None

  def _save_cfg(self, cfg):
    cfg_path = os.path.join(self.savedir, "cfg.yml")
    with open(cfg_path, "w") as f:
      yaml.dump(cfg._cfg, f, default_flow_style=False)

  def _setup_stdout_logging(self):
    """Redirect stdout and stderr to both console and stdout.txt"""
    stdout_path = os.path.join(self.savedir, "stdout.txt")
    self.stdout_file = open(stdout_path, 'a+')
    self.terminal = sys.stdout
    self.terminal_err = sys.stderr
    self._at_line_start = True  # Track if we're at the beginning of a line
    sys.stdout = self
    sys.stderr = self

  def write(self, message):
    """Required method for stdout redirection - called by print()"""
    if not message:
      return
    if not self._is_main_process(): 
      return

    device = f"GPU {self.device}" if self.device is not None else "CPU"

    # Process the message character by character to add prefix at line starts
    output = []
    for char in message:
      if self._at_line_start and char not in ('\n', '\r'):
        output.append(f"[{device}] ")
        self._at_line_start = False
      output.append(char)
      if char == '\n':
        self._at_line_start = True

    prefixed_message = ''.join(output)
    self.terminal.write(prefixed_message)
    self.stdout_file.write(prefixed_message)
    self.stdout_file.flush()

  def flush(self):
    """Required method for stdout redirection"""
    self.terminal.flush()
    self.stdout_file.flush()

  def isatty(self):
    """Required method for stdout/stderr redirection - checks if underlying stream is a TTY"""
    return self.terminal.isatty()

  def _is_main_process(self): 
    if self.is_distributed and self.device != 0: 
      return False 
    return True

  def save(self, trainer: Trainer): 
    if not self._is_main_process(): 
      return

    # tracking (metrics), always should be done
    epoch_save_dir = os.path.join(self.savedir, str(trainer.epoch).zfill(4)) 
    os.makedirs(epoch_save_dir, exist_ok=True)
    with open(os.path.join(epoch_save_dir, "metrics.json"), 'w') as f:
      json.dump(trainer.metrics, f, indent=2)
    # Flatten to "<split>.<metric>" rather than logging the nested dict: the
    # client preserves nesting, and a sweep's metric.name has to match a single
    # unambiguous key. This is what sweep.py targets.
    flat = {f"{split}.{name}": value
            for split, metrics in trainer.metrics.items()
            for name, value in metrics.items()}
    if self.wandb_enabled and self.wandb_logger is not None:
      self.wandb_logger.log(flat, step=trainer.epoch)

    # Checked after the metrics are written and logged, so the epoch that failed
    # is still recorded -- a bayes sweep needs to see where the bad region is.
    if self.abandon and trainer.epoch == self.abandon["epoch"]:
      metric = self.abandon["metric"]
      if metric not in flat:
        raise KeyError(f"log.abandon.metric {metric!r} is not one of {sorted(flat)}")
      if flat[metric] < self.abandon["below"]:
        print(f"[abandon] {metric}={flat[metric]:.4f} < {self.abandon['below']} at epoch "
              f"{trainer.epoch}; stopping this run", flush=True)
        if self.wandb_logger is not None:
          self.wandb_logger.finish(exit_code=0)   # a completed trial, not a crash
        raise SystemExit(0)
      
    model = trainer.model.module if isinstance(trainer.model, DDP) else trainer.model 

    # checkpointing (model, optimizer), i.e. save locally. 
    if trainer.epoch % self.checkpoint["every"] == 0: 
      if self.checkpoint.get("model"): 
        torch.save(model.state_dict(), os.path.join(epoch_save_dir, "model.pt")) 
      if self.checkpoint.get("optimizer"): 
        # any trainer driven by a single torch optimizer saves it the same way; one with
        # several optimizers (e.g. a GAN) must say how they are saved before this is enabled
        if isinstance(getattr(trainer, "optimizer", None), torch.optim.Optimizer): 
          torch.save(trainer.optimizer.state_dict(), os.path.join(epoch_save_dir, "optimizer.pt")) 
        else: 
          raise ValueError(f"{type(trainer).__name__} has no single torch optimizer to checkpoint; set log.checkpoint.optimizer: False or save it explicitly.")

    # diagnosing (weights, gradients, visualizations), i.e. save on wandb 
    if trainer.epoch % self.diagnose["every"] == 0: 
      save_local = self.diagnose.get("save_local", False) 

      if self.diagnose.get("weights") and self.wandb_logger:
        weights_log = {}
        for name, param in model.named_parameters():
          hist = _histogram(param)
          if hist is not None:
            weights_log[f"weights/{name}"] = hist
        self.wandb_logger.log(weights_log, step=trainer.epoch)

      if self.diagnose.get("gradients") and self.wandb_logger: 
        grads_log = {}
        for name, param in model.named_parameters():
          if param.grad is not None:
            hist = _histogram(param.grad)
            if hist is not None:
              grads_log[f"gradients/{name}"] = hist
        self.wandb_logger.log(grads_log, step=trainer.epoch)

      if self.diagnose.get("sample"): 
        if hasattr(trainer, "predict_batch"):
          fig = trainer.predict_batch() # type: ignore
          if self.wandb_logger:
            self.wandb_logger.log({f"Batch Prediction": wandb.Image(fig)}, step=trainer.epoch) 
          
          if save_local:
            fig.savefig(os.path.join(epoch_save_dir, "batch_prediction.png"))
          
          plt.close(fig)
