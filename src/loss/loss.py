import torch
import torch.nn as nn
import torch.nn.functional as F

def init_loss(cfg_loss: dict):
  
  match cfg_loss["name"]:
    case 'mse' | 'l2':
      return MSE()
    case 'cross_entropy' | 'ce':
      return CrossEntropy(label_smoothing=float(cfg_loss.get("label_smoothing", 0.0)))
    case 'protopnet':
      return ProtoPNetLoss()
    case 'nll':
      return NLL()
    case _:
      raise Exception("Loss not implemented.")


class Loss(nn.Module):
  """Base loss class"""
  def __init__(self):
    super().__init__()
  
  def forward(self, pred, target):
    raise NotImplementedError("Subclass must implement forward method")

class MSE(Loss):
  """Mean Squared Error Loss (L2 Loss)"""
  def __init__(self, reduction='sum'):
    super().__init__()
    self.reduction = reduction
  
  def forward(self, pred, target):
    return F.mse_loss(pred, target, reduction=self.reduction)


class CrossEntropy(Loss):
  """Cross Entropy Loss for classification"""
  def __init__(self, weight=None, reduction='sum', label_smoothing=0.0):
    super().__init__()
    self.weight = weight
    self.reduction = reduction
    self.label_smoothing = label_smoothing
  
  def forward(self, pred, target):
    return F.cross_entropy(pred, target, weight=self.weight, reduction=self.reduction,
                           label_smoothing=self.label_smoothing)


class ProtoPNetLoss(Loss):
  """
  The four terms of the ProtoPNet objective (Chen et al., 2019), returned separately so the
  trainer can weight them with run.loss.{ce, cluster, separation, l1}:

      L = ce * CE(logits, y) + cluster * Clst + separation * Sep + l1 * ||W||_1

  Let d_j be the distance from prototype j to its nearest patch and P_y the prototypes of
  the sample's class. With D = max_dist (the largest distance a prototype can have, the
  prototype dimension, since the add-on layers end in a Sigmoid):

      Clst = mean over samples of  min_{j in P_y} d_j        (pull a sample toward one prototype of its class)
      Sep  = mean over samples of  min_{j not in P_y} d_j    (push it from every other class's prototypes)

  computed as D - max(D - d_j) so that the entries masked to zero by the class mask do not win
  the min. The reference's coefficients are cluster 0.8 and separation -0.08, so the
  separation term, as written here, is maximised. The l1 term is the L1 norm of the last
  layer's weight matrix. (The paper masks it to the wrong-class connections; the code this
  was ported from penalises the whole matrix, and so does this.)

  Reduction: CE, Clst and Sep are means over the batch, unlike CrossEntropy above, which
  sums, so the learning rates of the reference apply as they stand.
  """
  def __init__(self, max_dist: float = 128.0):
    super().__init__()
    self.max_dist = max_dist

  def forward(self, logits, min_distances, target, prototype_class_identity, last_layer_weight):
    ce = F.cross_entropy(logits, target)
    correct = torch.t(prototype_class_identity[:, target])               # (B, m): 1 where prototype j is of the sample's class
    closest_correct, _ = torch.max((self.max_dist - min_distances) * correct, dim=1)
    cluster = torch.mean(self.max_dist - closest_correct)
    closest_wrong, _ = torch.max((self.max_dist - min_distances) * (1 - correct), dim=1)
    separation = torch.mean(self.max_dist - closest_wrong)
    l1 = last_layer_weight.norm(p=1)
    return {"cross_entropy": ce, "cluster": cluster, "separation": separation, "l1": l1}


class NLL(Loss):
  """
  Negative log likelihood of a class distribution (ProtoTree's output is already a
  distribution, the arrival-weighted mixture of its leaves): -log(p_y + 1e-10), averaged
  over the batch. Mean-reduced, like the reference.
  """
  def __init__(self):
    super().__init__()

  def forward(self, distribution, target):
    return F.nll_loss(torch.log(distribution + 1e-10), target)
