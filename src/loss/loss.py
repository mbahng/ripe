import torch.nn as nn
import torch.nn.functional as F

def init_loss(cfg_loss: dict):
  
  match cfg_loss["name"]:
    case 'mse' | 'l2':
      return MSE()
    case 'cross_entropy' | 'ce':
      return CrossEntropy(label_smoothing=float(cfg_loss.get("label_smoothing", 0.0)))
    case 'adversarial': 
      return GANLoss(label_smoothing=float(cfg_loss.get("label_smoothing", 0.0)))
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


class GANLoss(Loss):
  """
  The two losses of a GAN (Goodfellow et al. 2014), written for the discriminator's logit l, so that D = sigmoid(l),
  log D = logsigmoid(l) and log(1 - D) = logsigmoid(-l) stay finite where a sigmoid output would round to 0 or 1:

      discriminator:  -E[log D(x)] - E[log(1 - D(G(z)))]        (Eq 1, which the discriminator maximises)
      generator:      -E[log D(G(z))]                           (the non-saturating loss of Section 3)

  The generator's loss is not the minimax E[log(1 - D(G(z)))]: that has a vanishing gradient exactly when the generator is
  bad and the discriminator confident, which is where the generator needs it most. Both are means over the batch.

  label_smoothing s is the one-sided smoothing of Salimans et al. 2016: the discriminator's target for a real sample is
  1 - s instead of 1, i.e. -E[(1 - s) log D(x) + s log(1 - D(x))], which keeps it from becoming over-confident, the state in
  which the generator's gradient is uninformative and it collapses onto the few samples that fool it. Fake samples keep target 0.
  """
  def __init__(self, label_smoothing: float = 0.0):
    super().__init__()
    self.label_smoothing = label_smoothing

  def discriminator(self, logit_true, logit_false):
    s = self.label_smoothing
    real = (1 - s) * F.logsigmoid(logit_true) + s * F.logsigmoid(-logit_true)
    return -(real.mean() + F.logsigmoid(-logit_false).mean())

  def generator(self, logit_false):
    return -F.logsigmoid(logit_false).mean()

  def forward(self, logit_true, logit_false):
    return {"discriminator": self.discriminator(logit_true, logit_false), "generator": self.generator(logit_false)}
