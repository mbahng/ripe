import os
import sys
import yaml
import numpy as np
import torch
from .trainer import Trainer, ProtoTreeTrainer, ProtoPNetTrainer, SupervisedTrainer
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

    self.checkpoint = cfg_log["checkpoint"] 
    self.diagnose = cfg_log["diagnose"]
    # {trainer method name: every}. Each key is a figure the trainer draws, saved as
    # <epoch>/<name>.png every `every` epochs, and again at any best epoch; see _visualize.
    self.visualize = self._parse_visualize(cfg_log.get("visualize") or {})
    # Optional. {epoch, metric, below}: give up on a run that is still this bad at
    # a fixed epoch, so a sweep spends its budget elsewhere. Absent means never.
    self.abandon = cfg_log.get("abandon")
    # Optional. Flat metric keys whose best epoch gets a checkpoint and a best_<metric>
    # symlink; see _update_best. Every entry names its direction explicitly:
    # {"val.accuracy": "max"} or {"val.average_loss": "min"}. Absent means no best tracking.
    self.save_best = self._parse_save_best(cfg_log.get("save_best") or [])
    # The epoch a --resume restarted from: cfg.yml records its checkpoint paths, so
    # best-checkpoint cleanup must never delete it.
    self.start_epoch = cfg["run"]["epoch"]

    self.wandb_enabled = cfg_log["wandb"]["enabled"]
    self.is_distributed = True if cfg["n_gpus"] > 1 else False
    self.device = device

    os.makedirs(self.savedir, exist_ok=True)
    self.best = self._load_best()   # metric -> (value, epoch); seeded from existing links on --resume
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

  @staticmethod
  def _parse_save_best(entries) -> dict:
    """{metric: "max" | "min"} from log.save_best's list of {"metric": mode} entries; the mode is mandatory."""
    modes = {}
    for entry in entries:
      if isinstance(entry, str):
        raise ValueError(f"log.save_best: {entry!r} must say whether higher or lower is better, "
                         f"as {{{entry}: max}} or {{{entry}: min}}")
      if isinstance(entry, dict) and len(entry) == 1:
        (metric, mode), = entry.items()
        if mode not in ("max", "min"):
          raise ValueError(f"log.save_best: mode for {metric!r} must be 'max' or 'min', got {mode!r}")
        modes[metric] = mode
      else:
        raise ValueError(f"log.save_best entries are {{metric: max|min}}, got {entry!r}")
    return modes

  @staticmethod
  def _parse_visualize(entries) -> dict:
    """{name: every} from log.visualize, whose keys are trainer methods that return a figure and whose values are {every: N}."""
    visuals = {}
    for name, spec in entries.items():
      every = spec.get("every") if isinstance(spec, dict) else None
      if not (isinstance(every, int) and not isinstance(every, bool) and every >= 1):
        raise ValueError(f"log.visualize.{name} must be {{every: N}} with a positive integer N, got {spec!r}")
      visuals[name] = every
    return visuals

  def _visualize(self, trainer: Trainer, names, epoch_save_dir: str):
    """
    Draw each named figure with the trainer method of that name, save it as <epoch>/<name>.png
    and log it to wandb. The random state is restored afterwards, so drawing a figure (which
    often samples) never changes what the training that follows would have done.
    """
    for name in names:
      draw = getattr(trainer, name, None)
      if draw is None:
        raise AttributeError(f"log.visualize.{name}: {type(trainer).__name__} has no method {name!r} that returns a figure")
      with torch.random.fork_rng():
        fig = draw()
      if self.wandb_logger:
        self.wandb_logger.log({name: wandb.Image(fig)}, step=trainer.epoch)
      fig.savefig(os.path.join(epoch_save_dir, f"{name}.png"))
      plt.close(fig)

  def _best_link(self, metric: str) -> str:
    return os.path.join(self.savedir, f"best_{metric}")

  def _load_best(self) -> dict:
    """Recover each tracked metric's best (value, epoch) from the best_<metric> links a resumed run left behind."""
    best = {}
    for metric in self.save_best:
      link = self._best_link(metric)
      if not os.path.islink(link):
        continue
      epoch_dir = os.readlink(link)
      split, name = metric.split(".", 1)
      with open(os.path.join(self.savedir, epoch_dir, "metrics.json")) as f:
        best[metric] = (json.load(f)[split][name], int(epoch_dir))
    return best

  def _save_checkpoint(self, trainer: Trainer, model: torch.nn.Module, epoch_save_dir: str, save_model: bool):
    """Write model.pt (if save_model) and optimizer.pt (if log.checkpoint.optimizer) into epoch_save_dir."""
    if save_model:
      torch.save(model.state_dict(), os.path.join(epoch_save_dir, "model.pt"))
    if self.checkpoint.get("optimizer"):
      if isinstance(trainer, ProtoPNetTrainer) or isinstance(trainer, ProtoTreeTrainer):
        torch.save(trainer.warm_optimizer.state_dict(), os.path.join(epoch_save_dir, "warm_optimizer.pt"))
        torch.save(trainer.joint_optimizer.state_dict(), os.path.join(epoch_save_dir, "joint_optimizer.pt"))
        torch.save(trainer.last_optimizer.state_dict(), os.path.join(epoch_save_dir, "last_layer_optimizer.pt"))
      # any other trainer driven by a single torch optimizer saves it the same way; one with
      # several optimizers (e.g. a GAN) must say how they are saved before this is enabled
      elif isinstance(getattr(trainer, "optimizer", None), torch.optim.Optimizer):
        torch.save(trainer.optimizer.state_dict(), os.path.join(epoch_save_dir, "optimizer.pt"))
      else:
        raise ValueError(f"{type(trainer).__name__} has no single torch optimizer to checkpoint; set log.checkpoint.optimizer: False or save it explicitly.")

  def _update_best(self, trainer: Trainer, model: torch.nn.Module, flat: dict, epoch_save_dir: str):
    """
    For each log.save_best metric that strictly improved this epoch: make sure the epoch has a
    checkpoint (writing one if the periodic schedule skipped it) and repoint best_<metric> at it.

    The epoch also gets every log.visualize figure its schedule skipped. A checkpoint or figure
    written only because an epoch was best is deleted once no best_* link points at it any more,
    so a run that improves every epoch keeps one extra epoch per metric rather than one per
    epoch. Scheduled checkpoints and figures are never deleted, nor is the epoch a --resume
    started from, whose paths cfg.yml records.
    """
    epoch = trainer.epoch
    improved = []
    for metric, mode in self.save_best.items():
      if metric not in flat:
        raise KeyError(f"log.save_best metric {metric!r} is not one of {sorted(flat)}")
      value = flat[metric]
      if metric in self.best:
        prev = self.best[metric][0]
        if not (value > prev if mode == "max" else value < prev):
          continue
      improved.append(metric)
    if not improved:
      return

    periodic = epoch % self.checkpoint["every"] == 0
    if not (periodic and self.checkpoint.get("model")):
      self._save_checkpoint(trainer, model, epoch_save_dir, save_model=True)
    # the figures too: a best epoch that falls between two scheduled ones gets all of them
    self._visualize(trainer, [n for n, every in self.visualize.items() if epoch % every != 0], epoch_save_dir)

    old_epochs = set()
    for metric in improved:
      if metric in self.best:
        old_epochs.add(self.best[metric][1])
      self.best[metric] = (flat[metric], epoch)
      link, tmp = self._best_link(metric), self._best_link(metric) + ".tmp"
      if os.path.lexists(tmp):
        os.remove(tmp)
      os.symlink(str(epoch).zfill(4), tmp)   # relative, so the run dir can be moved
      os.replace(tmp, link)                  # atomic: the link never dangles mid-update

    still_best = {e for _, e in self.best.values()}
    for old in old_epochs - still_best - {epoch}:
      if old == self.start_epoch:
        continue
      old_dir = os.path.join(self.savedir, str(old).zfill(4))
      stale = []
      if old % self.checkpoint["every"] != 0:
        stale += ["model.pt", "optimizer.pt", "warm_optimizer.pt", "joint_optimizer.pt", "last_layer_optimizer.pt"]
      stale += [f"{name}.png" for name, every in self.visualize.items() if old % every != 0]
      for name in stale:
        if os.path.exists(os.path.join(old_dir, name)):
          os.remove(os.path.join(old_dir, name))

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
      self._save_checkpoint(trainer, model, epoch_save_dir, save_model=self.checkpoint.get("model", False))
    # after the periodic checkpoint, so an epoch it already covered is not written twice
    if self.save_best:
      self._update_best(trainer, model, flat, epoch_save_dir)

    # visualizing: each log.visualize figure on its own schedule
    self._visualize(trainer, [n for n, every in self.visualize.items() if trainer.epoch % every == 0], epoch_save_dir)

    # diagnosing (weight and gradient histograms), i.e. save on wandb 
    if trainer.epoch % self.diagnose["every"] == 0: 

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
