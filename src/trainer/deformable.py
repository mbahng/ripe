"""Deformable ProtoPNet's trainer: a fourth phase, a fourth optimizer, one extra term.

Three differences from `ProtoPNetTrainer`, all of them the reference's:

1. **A `WARM_PRE_OFFSET` stage** between warm and joint. The reference trains trunk,
   add-on, prototypes and head with the offset predictor frozen, so the rigid model is
   already working before any part is allowed to move. Since the predictor starts at
   zero weights and grid bias, the model during this stage *is* a plain ProtoPNet over
   ph x pw stacked parts.
2. **Phase membership differs from vanilla in two places**, and both are easy to miss:
   the reference's warm phase does **not** train the prediction head, and its joint
   phase does **not** either -- the head is trained only in `warm_pre_offset` and in
   last-only. `DeformableProtoPNet`'s phase methods encode that.
3. **The offset L2 cost**, `run.loss.offset_l2` (reference 0.8). `offset_l2_target`
   chooses *what* it penalizes, and the default (`deviation`, the departure from the
   rigid grid) is neither of the quantities the reference offers, both of which were
   measured to relocate the parts rather than regularize them. See
   `src/model/deformable.py`. The term is logged every epoch because the failure it
   guards against -- the parts collapsing onto one centre -- raises accuracy rather
   than lowering it, so nothing else in the metrics would show it.
"""
from enum import Enum, auto

from .protopnet import ProtoPNetTrainer
from ..loss.regularization import offset_l2_cost
from ..model.deformable import DeformableProtoPNet


class DeformableTrainer(ProtoPNetTrainer):

  model: DeformableProtoPNet

  class Stage(Enum):  # type: ignore[misc]
    EVAL = auto()             # one pass over the train set, no optimizer step
    WARM = auto()             # add-on + prototypes
    WARM_PRE_OFFSET = auto()  # trunk + add-on + prototypes + head, offsets frozen
    JOINT = auto()            # trunk + add-on + prototypes + offsets, head frozen
    LAST = auto()             # head only

  def __init__(self, device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs):
    super().__init__(device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs)

    # super() already unpacked the fourth optimizer if the config declared one; this
    # family cannot run without it, since WARM_PRE_OFFSET would have nothing to step.
    if self.warm_pre_offset_optimizer is None:
      raise ValueError(
          "Deformable ProtoPNet needs an optimizer.warm_pre_offset block in the "
          "config; without it the stage between warm and joint has no optimizer.")

    self.warm_pre_offset_epochs = int(kwargs["warm_pre_offset_epochs"])
    self.offset_l2_coef = float(loss_cfg["offset_l2"])
    self.offset_l2_target = str(loss_cfg.get("offset_l2_target", "deviation"))
    if self.offset_l2_target not in DeformableProtoPNet.TARGETS:
      raise ValueError(
          f"loss.offset_l2_target must be one of {DeformableProtoPNet.TARGETS}, got "
          f"{self.offset_l2_target!r}")

    self._metrics["offset_l2"] = 0.0
    self.metrics = {"train": dict(self._metrics), "val": dict(self._metrics)}
    self.extra_coefs = {"offset_l2": self.offset_l2_coef}

  def _prejoint_stages(self):
    return [(self.Stage.WARM, self.warm_epochs),
            (self.Stage.WARM_PRE_OFFSET, self.warm_pre_offset_epochs)]

  def _stage_setup(self, stage):
    if stage == self.Stage.WARM_PRE_OFFSET:
      self.model.warm_pre_offset()
      return self.warm_pre_offset_optimizer
    return super()._stage_setup(stage)

  def _extra_losses(self) -> dict:
    return {"offset_l2": offset_l2_cost(self.model.last_offsets(self.offset_l2_target))}
