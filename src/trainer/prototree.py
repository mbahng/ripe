import torch
from .protopnet import ProtoPNetTrainer
from ..model import ProtoTree


class ProtoTreeTrainer(ProtoPNetTrainer):
  """
  Trainer for ProtoTree (Nauta et al., 2021). The stages, the push and the epoch accounting
  are ProtoPNet's (ProtoPNetTrainer); what differs is the objective and the leaves.

  The loss is the negative log likelihood of the soft-routed class distribution (run.loss.ce
  weights it; the other ProtoPNet terms do not exist here). After every optimizer step the
  leaf distributions get their derivative-free update (ProtoTree.batch_derivative_free_update),
  which moves each leaf from where it was before the batch toward the arrival-weighted class
  counts of the batch by 1 / (batches per epoch), overwriting whatever the optimizer did to
  them. A prototype belongs to a branch, not a class, so push searches every image.
  """

  model: ProtoTree
  class_restricted_push = False
  terms = ("cross_entropy",)

  def __init__(self, device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs):
    super().__init__(device, dataset_cfg, model_cfg, loss_cfg, optimizer_cfg, epoch, **kwargs)

  def _configure_loss(self):
    pass

  def _batch(self, x, y, optimizer):
    # leaf distributions as they were before this batch, for the derivative-free update
    old_leaf_dist = {leaf: leaf._dist_params.data.clone() for leaf in self.model.leaves} if optimizer is not None else None

    out, info = self.model(x)                                  # (B, num_classes), a distribution
    nll = self.loss(out, y)
    total = self.coefs["cross_entropy"] * nll

    if optimizer is not None:
      self.model.zero_grad()
      total.backward()
      optimizer.step()
      with torch.no_grad():
        self.model.batch_derivative_free_update(info, y, len(self.train_dl), old_leaf_dist)
    return out, {"cross_entropy": nll, "total_loss": total}
