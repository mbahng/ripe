import torch
import torch.nn as nn
from enum import Enum, auto
from tqdm import tqdm
import sys
import time
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import cv2
import wandb
from pprint import pprint
from .base import Trainer
from .supervised import SupervisedTrainer
from ..receptive_field import compute_rf_prototype
from ..optimizer import init_optimizer
from ..dataset import init_dataloader
from ..model import init_model, ProtoPNet
from ..loss import init_loss

# One wandb.Image per prototype is untenable once prototype counts scale with the label
# space: thousands of prototypes x several pushes is tens of thousands of uploads per run.
# Visualise a prefix of the prototypes instead.
MAX_PROTOTYPE_IMAGES = 64


class ProtoPNetTrainer(Trainer):
  """
  Trainer for ProtoPNet (Chen et al., 2019), and the base for the other prototype models.
  Training has three stages, each with its own optimizer (init_optimizer):

    WARM   add-on layers, prototypes and last layer; the trunk is frozen.
    JOINT  everything. Before every `push_every`-th epoch the prototypes are pushed.
    LAST   the last layer only, after a final push.

  push moves every prototype onto the latent patch of a *training* image of its own class
  that is nearest to it (the push split: the train images with the val/test pipeline, no
  augmentation, so a prototype is a patch of a real image and the recorded boxes refer to
  it). It is the only step that is not gradient descent, and it costs accuracy for an epoch
  or two afterwards, which the last-layer stage recovers.

  Every epoch number counts training passes, so `run.epoch` is also where a resumed run
  continues, whichever stage that is in. Stage lengths and push schedule are read from
  run.{warm_epochs, joint_epochs, last_only_epochs, push_every}.
  """

  model: ProtoPNet
  # a ProtoPNet prototype belongs to one class and is pushed onto patches of that class only
  class_restricted_push = True

  class Stage(Enum):
    EVAL = auto()   # one pass over the train set with no optimizer step and no epoch increment
    WARM = auto()
    JOINT = auto()
    LAST = auto()

  # the loss terms the trainer weights, in the order they are reported
  terms = ("cross_entropy", "cluster", "separation", "l1")

  def __init__(self, device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs):
    super().__init__(device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs)
    self.device = device

    dls = init_dataloader(dataset_cfg)
    if "push" not in dls:
      raise ValueError(f"dataset {dataset_cfg['name']!r} publishes no push split, which {type(self).__name__} needs to project prototypes onto real patches")
    self.train_dl, self.push_dl, self.val_dl, self.test_dl = dls["train"], dls["push"], dls["val"], dls["test"]

    self.model = init_model(model_cfg).to(self.device)
    # coupled fields: the receptive-field geometry is computed for a square img_size input
    assert list(dataset_cfg["shape"]) == [self.model.img_size] * 2, \
      f"model.img_size {self.model.img_size} must match run.dataset.shape {dataset_cfg['shape']}"

    # the largest squared distance a prototype can have: the add-on layers end in a Sigmoid, so every coordinate is in (0, 1)
    _, d, h, w = self.model.prototype_shape
    self.max_dist = float(d * h * w)

    self.loss = init_loss(loss_cfg)
    self.coefs = {term: float(loss_cfg["ce" if term == "cross_entropy" else term]) for term in self.terms}
    self._configure_loss()
    self.warm_optimizer, self.joint_optimizer, self.last_optimizer = init_optimizer(optimizer_cfg, self.model)

    self.epoch = epoch
    self.warm_epochs = kwargs["warm_epochs"]
    self.joint_epochs = kwargs["joint_epochs"]
    self.last_only_epochs = kwargs["last_only_epochs"]
    self.push_every = kwargs["push_every"]
    self.push_visualize = kwargs.get("push_visualize", False)

    # the metrics to keep track of
    self._metrics = {"total_loss": 0.0, **{term: 0.0 for term in self.terms},
                     "n_correct": 0, "n_samples": 0, "accuracy": 0.0, "time": 0.0}
    self.metrics = {split: deepcopy(self._metrics) for split in ("train", "val", "test")}

  def _configure_loss(self):
    self.loss.max_dist = self.max_dist

  def run(self, logger):
    warm_end = self.warm_epochs
    joint_end = warm_end + self.joint_epochs
    last_end = joint_end + self.last_only_epochs

    while self.epoch < warm_end:
      self._epoch(self.Stage.WARM, logger)

    while self.epoch < joint_end:
      if self.push_every and (self.epoch + 1) % self.push_every == 0:
        self.push()
      self._epoch(self.Stage.JOINT, logger)

    # push last time, then fit the last layer to the pushed prototypes
    if self.epoch == joint_end:
      self.push()
    while self.epoch < last_end:
      self._epoch(self.Stage.LAST, logger)

  def _epoch(self, stage, logger):
    self.train(stage=stage)
    self.val()
    pprint(self.metrics)
    logger.save(self)

  def _stage(self, stage):
    """Freeze the parts the stage does not train and return its optimizer (None for EVAL)."""
    match stage:
      case self.Stage.WARM:
        self.model.warm_only()
        return self.warm_optimizer
      case self.Stage.JOINT:
        self.model.joint()
        return self.joint_optimizer
      case self.Stage.LAST:
        self.model.last_only()
        return self.last_optimizer
      case self.Stage.EVAL:
        return None
      case _:
        raise ValueError(f"Not a valid stage: {stage!r}")

  def _batch(self, x, y, optimizer):
    """Forward one batch; take an optimizer step if one is given. Returns (class scores, {term: value, "total_loss": value})."""
    logits, min_distances = self.model(x)
    terms = self.loss(logits, min_distances, y, self.model.prototype_class_identity, self.model.last_layer.weight)
    total = sum(self.coefs[term] * terms[term] for term in self.terms)
    if optimizer is not None:
      self.model.zero_grad()
      total.backward()
      optimizer.step()
    return logits, {**terms, "total_loss": total}

  def _pass(self, loader, optimizer):
    """One pass over a loader. Every reported number is a per-sample mean (batch means weighted by batch size)."""
    metrics = deepcopy(self._metrics)
    start = time.time()
    # Get the original terminal stdout if logger has redirected it
    tqdm_file = getattr(sys.stdout, 'terminal', sys.stdout)
    for batch in tqdm(loader, leave=False, file=tqdm_file):
      x, y = batch["x"].to(self.device), batch["y"].to(self.device)
      scores, values = self._batch(x, y, optimizer)
      n = y.size(0)
      for name, value in values.items():
        metrics[name] += value.item() * n
      metrics["n_correct"] += (scores.argmax(dim=1) == y).sum().item()
      metrics["n_samples"] += n
    metrics["time"] = time.time() - start
    count = max(metrics["n_samples"], 1)
    for name in ("total_loss", *self.terms):
      metrics[name] /= count
    metrics["accuracy"] = metrics["n_correct"] / count
    return metrics

  def train(self, stage=None):
    if stage is None:
      raise ValueError(f"train() needs an explicit stage, one of {[s.name for s in self.Stage]}")
    update = stage != self.Stage.EVAL
    optimizer = self._stage(stage)
    self.model.train(update)
    with torch.set_grad_enabled(update):
      self.metrics["train"] = self._pass(self.train_dl, optimizer)
    if update:
      self.epoch += 1
    return self.metrics["train"]

  @torch.no_grad
  def val(self):
    self.model.eval()
    self.metrics["val"] = self._pass(self.val_dl, None)
    return self.metrics["val"]

  @torch.no_grad
  def test(self):
    self.model.eval()
    self.metrics["test"] = self._pass(self.test_dl, None)
    return self.metrics["test"]

  @torch.no_grad
  def predict_batch(self, rows: int = 5, cols: int = 6):
    """
    The classifiers' figure (SupervisedTrainer.predict_batch): rows * cols val images spread
    evenly over the val set, each tiled green or red by whether its prediction is right. That
    method calls self.model(x) and argmaxes the result, so it is handed a view whose model
    returns the class scores alone.
    """
    class _Scores(nn.Module):
      def __init__(self, model):
        super().__init__()
        self.model = model
      def forward(self, x):
        return self.model(x)[0]

    view = SimpleNamespace(model=_Scores(self.model), val_dl=self.val_dl, device=self.device)
    return SupervisedTrainer.predict_batch(view, rows, cols)

  @torch.no_grad
  def push(self):
    """
    Project every prototype onto the nearest latent patch among the push split's images
    (of the prototype's own class, for ProtoPNet), keeping the best over the whole split.
    Records, per prototype, the image index and receptive-field box it came from.
    """
    def find_high_activation_crop(activation_map, percentile=95):
      threshold = np.percentile(activation_map, percentile)
      mask = np.ones(activation_map.shape)
      mask[activation_map < threshold] = 0
      lower_y, upper_y, lower_x, upper_x = 0, 0, 0, 0
      for i in range(mask.shape[0]):
        if np.amax(mask[i]) > 0.5:
          lower_y = i
          break
      for i in reversed(range(mask.shape[0])):
        if np.amax(mask[i]) > 0.5:
          upper_y = i
          break
      for j in range(mask.shape[1]):
        if np.amax(mask[:, j]) > 0.5:
          lower_x = j
          break
      for j in reversed(range(mask.shape[1])):
        if np.amax(mask[:, j]) > 0.5:
          upper_x = j
          break
      return lower_y, upper_y + 1, lower_x, upper_x + 1

    self.model.eval()
    prototype_shape = self.model.prototype_shape
    n_prototypes = prototype_shape[0]
    max_dist = self.max_dist
    visualize = self.push_visualize

    # global_min_proto_dist[j]: closest distance from prototype j to any patch seen so far
    global_min_proto_dist = np.full(n_prototypes, np.inf)
    # the patch representation that gives it
    global_min_fmap_patches = np.zeros(prototype_shape)

    prototype_images = {}  # collected here, logged once at the end to avoid consuming wandb steps

    # proto_rf_boxes and proto_bound_boxes columns: image index in the dataset, height
    # start, height end, width start, width end, class identity
    proto_rf_boxes = np.full(shape=[n_prototypes, 6], fill_value=-1)
    proto_bound_boxes = np.full(shape=[n_prototypes, 6], fill_value=-1)

    for push_iter, batch in enumerate(tqdm(self.push_dl, desc="push")):
      search_batch, search_y = batch["x"], batch["y"]
      start_index_of_search_batch = push_iter * self.push_dl.batch_size

      # the latent patches, and ALL distances from each patch to each prototype before minimising (so the index survives)
      protoL_input_torch, proto_dist_torch = self.model.push_forward(search_batch.to(self.device))  # (B, D, H, W), (B, m, H, W)
      protoL_input_ = protoL_input_torch.detach().cpu().numpy()
      proto_dist_ = proto_dist_torch.detach().cpu().numpy()
      del protoL_input_torch, proto_dist_torch

      # for each class, which samples of this batch belong to it
      if self.class_restricted_push:
        class_to_img_index = {c: [] for c in range(self.model.num_classes)}
        for img_index, img_y in enumerate(search_y):
          class_to_img_index[img_y.item()].append(img_index)
      all_images = list(range(search_batch.size(0)))

      for j in range(n_prototypes):
        if self.class_restricted_push:
          target_class = torch.argmax(self.model.prototype_class_identity[j]).item()
          candidates = class_to_img_index[target_class]
        else:
          candidates = all_images
        # no image of the prototype's class in this batch
        if len(candidates) == 0:
          continue

        # proto_dist_j[a, b, c]: distance of prototype j to the (b, c)th patch of the a-th candidate
        proto_dist_j = proto_dist_[:, j][candidates]

        batch_min_proto_dist_j = np.amin(proto_dist_j)
        if batch_min_proto_dist_j < global_min_proto_dist[j]:
          # the index (a, b, c) of the new minimum, with a turned from a candidate position into a position in the batch
          batch_argmin_proto_dist_j = list(np.unravel_index(np.argmin(proto_dist_j, axis=None), proto_dist_j.shape))
          batch_argmin_proto_dist_j[0] = candidates[batch_argmin_proto_dist_j[0]]

          img_index_in_batch, fmap_height_start_index, fmap_width_start_index = batch_argmin_proto_dist_j
          fmap_height_end_index, fmap_width_end_index = fmap_height_start_index + 1, fmap_width_start_index + 1

          # the patch itself, (D, 1, 1)
          batch_min_fmap_patch_j = protoL_input_[img_index_in_batch, :,
                                                 fmap_height_start_index:fmap_height_end_index,
                                                 fmap_width_start_index:fmap_width_end_index]
          global_min_proto_dist[j] = batch_min_proto_dist_j
          global_min_fmap_patches[j] = batch_min_fmap_patch_j

          if visualize and j < MAX_PROTOTYPE_IMAGES:
            # the receptive field of the image patch that generates the representation
            rf_prototype_j = compute_rf_prototype(search_batch.size(2), batch_argmin_proto_dist_j, self.model.proto_layer_rf_info)

            original_img_j = search_batch[rf_prototype_j[0]].clone().numpy()
            original_img_j = np.transpose(original_img_j, (1, 2, 0))
            if original_img_j.shape[2] == 1:
              original_img_j = np.repeat(original_img_j, 3, axis=2)
            original_img_size = original_img_j.shape[0]

            proto_rf_boxes[j, 0] = rf_prototype_j[0] + start_index_of_search_batch
            proto_rf_boxes[j, 1] = rf_prototype_j[1]
            proto_rf_boxes[j, 2] = rf_prototype_j[2]
            proto_rf_boxes[j, 3] = rf_prototype_j[3]
            proto_rf_boxes[j, 4] = rf_prototype_j[4]
            proto_rf_boxes[j, 5] = search_y[rf_prototype_j[0]].item()

            # the highly activated region of the image
            proto_dist_img_j = proto_dist_[img_index_in_batch, j, :, :]
            proto_act_img_j = max_dist - proto_dist_img_j
            upsampled_act_img_j = cv2.resize(proto_act_img_j, dsize=(original_img_size, original_img_size), interpolation=cv2.INTER_CUBIC)
            proto_bound_j = find_high_activation_crop(upsampled_act_img_j)
            proto_bound_boxes[j, 0] = proto_rf_boxes[j, 0]
            proto_bound_boxes[j, 1] = proto_bound_j[0]
            proto_bound_boxes[j, 2] = proto_bound_j[1]
            proto_bound_boxes[j, 3] = proto_bound_j[2]
            proto_bound_boxes[j, 4] = proto_bound_j[3]
            proto_bound_boxes[j, 5] = search_y[rf_prototype_j[0]].item()

            # overlay the (upsampled) activation on the image
            rescaled_act_img_j = upsampled_act_img_j - np.amin(upsampled_act_img_j)
            amax = np.amax(rescaled_act_img_j)
            if amax > 0:
              rescaled_act_img_j = rescaled_act_img_j / amax
            heatmap = cv2.applyColorMap(np.uint8(255 * rescaled_act_img_j), cv2.COLORMAP_JET)
            heatmap = np.ascontiguousarray(np.float32(heatmap)[..., ::-1]) / 255
            # the image is normalised, so rescale it for display only
            display = (original_img_j - original_img_j.min()) / max(original_img_j.max() - original_img_j.min(), 1e-8)
            overlayed = 0.5 * display + 0.5 * heatmap
            vmax = np.amax(overlayed)
            if vmax > 0:
              overlayed = overlayed / vmax
            prototype_images[f"prototype_{j:04d}"] = wandb.Image(np.uint8(np.clip(overlayed * 255, 0, 255)), caption=f"Prototype {j:04d}")

    # wandb.run is None when log.wandb.enabled is false; logging then raises.
    if visualize and prototype_images and wandb.run is not None:
      wandb.log(prototype_images)

    # now that every prototype has its patch, push
    prototype_update = np.reshape(global_min_fmap_patches, tuple(prototype_shape))
    self.model.prototype_vectors.data.copy_(torch.tensor(prototype_update, dtype=torch.float32, device=self.device))
