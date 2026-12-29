"""TesNet's trainer: ProtoPNet's schedule plus two orthogonality terms.

The reference's TesNet runs `ProtoPNetTrainingSchedule` unchanged -- same warm, joint,
project and last-only phases, same learning rates -- so this subclass changes nothing
about the schedule and only adds the two loss terms to the per-batch objective.

Both terms are computed from the prototype tensor alone, not from the batch, so they
are constant within an epoch's forward passes but still contribute a gradient to the
prototypes on every step. That is the reference's behaviour; it does mean the logged
per-epoch value is an average of a quantity that changes only through the updates
themselves.
"""
from .protopnet import ProtoPNetTrainer
from ..loss.regularization import orthogonality_loss, grassmannian_orthogonality_loss


class TesNetTrainer(ProtoPNetTrainer):

  def __init__(self, device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs):
    super().__init__(device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs)

    self.orthogonality_coef = float(loss_cfg["orthogonality"])
    self.grassmannian_coef = float(loss_cfg["grassmannian_orthogonality"])
    # Reference default is -1e-6 and the sign is load-bearing: the Grassmannian term is
    # *positive* when two classes' prototype subspaces coincide and zero when they are
    # orthogonal, so a positive coefficient collapses them together. The reference's
    # own constructor warns about this; a config that gets it wrong trains a model that
    # is quietly the opposite of a TesNet, so it is refused rather than warned about.
    if self.grassmannian_coef > 0:
      raise ValueError(
          f"loss.grassmannian_orthogonality must be <= 0, got {self.grassmannian_coef}. "
          "The term is minimised by *aligned* subspaces, so a positive coefficient "
          "pushes every class's prototypes onto the same subspace.")

    # The reference's own grouping for the plain orthogonality term is transposed and
    # does not group by class; see src/loss/regularization.py. False reproduces it.
    self.orthogonality_class_major = bool(loss_cfg.get("orthogonality_class_major", False))
    # `gram` computes the same distances without materialising any difference tensor:
    # 0.16 GB against 8.46 GB at 506 classes, measured with the backward pass. The
    # reference's `pairwise` method is kept only so the equivalence check can compare
    # against it; `mini_batch_size` applies to that path alone and does *not* bound its
    # memory, because autograd retains every block.
    self.grassmannian_method = str(loss_cfg.get("grassmannian_method", "gram"))
    self.grassmannian_mini_batch = int(loss_cfg.get("grassmannian_mini_batch", 32)) or None

    self._metrics["orthogonality"] = 0.0
    self._metrics["grassmannian_orthogonality"] = 0.0
    self.metrics = {"train": dict(self._metrics), "val": dict(self._metrics)}
    self.extra_coefs = {"orthogonality": self.orthogonality_coef,
                        "grassmannian_orthogonality": self.grassmannian_coef}

  def _extra_losses(self) -> dict:
    prototypes = self.model.prototype_vectors
    num_classes = self.model.num_classes
    per_class = self.model.num_prototypes_per_class
    return {
      "orthogonality": orthogonality_loss(
          prototypes, num_classes, per_class,
          class_major=self.orthogonality_class_major),
      "grassmannian_orthogonality": grassmannian_orthogonality_loss(
          prototypes, num_classes, per_class,
          method=self.grassmannian_method,
          mini_batch_size=self.grassmannian_mini_batch),
    }
