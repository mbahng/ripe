"""CAL: Conformal Abstention Learning, from Multimodal_ProtoTree.pdf section 3.1.

CAL ensembles an image ProtoPNet and a genetic ProtoPNet by a class-wise
weighted average of their logits, then uses split conformal prediction to
decide, per sample, whether the genetic data could possibly change the image
model's answer. If it could not, the model abstains from measuring genetics and
the sample counts as a success.

    y_j = sigma(m_j) F^(I)_j(x^(I)) + (1 - sigma(m_j)) F^(G)_j(x^(G))

**`sigma(m)` weights IMAGE here**, the opposite of ALP in `alp.py`, where it
weights genetic. That is not an inconsistency in this repo -- the paper itself
uses the two conventions in its two sections -- but the sign of every
initialisation and of `l_modality` flips between them, so do not copy either
across without flipping. `m_j` is also **per class** here, where ALP's `m_n` is
per tree node.

The abstention test. A separate head `h_hat` predicts the genetic logits from
the image model's prototype activations; split conformal prediction calibrates
its residuals on a held-out set to a per-logit margin `delta_j` at confidence
1 - alpha. With k the image model's predicted class, the worst case for k is
its own logit falling by delta and every rival rising by delta:

    y~_j = sigma(m_j) y^(I)_j + (1 - sigma(m_j)) (y^(G)_j -+ delta_j)

If argmax y~ is still k, genetics cannot flip the prediction with probability
at least 1 - alpha, and we abstain.
"""
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .protopnet import ProtoPNet


class ConformalAbstention(nn.Module):
  """Image + genetic ProtoPNet pair with per-class modality weights."""

  def __init__(self, img_ppnet: ProtoPNet, gen_ppnet: ProtoPNet,
               modality_init: float = 0.0):
    super().__init__()
    if img_ppnet.num_classes != gen_ppnet.num_classes:
      raise ValueError(f"class count mismatch: {img_ppnet.num_classes} vs "
                       f"{gen_ppnet.num_classes}")
    self.img_ppnet = img_ppnet
    self.gen_ppnet = gen_ppnet
    self.num_classes = img_ppnet.num_classes

    # One weight per *class*, not per prototype or node.
    self.modality_weights = nn.Parameter(
        torch.full((self.num_classes,), float(modality_init)))

    # h_hat: predicts the genetic logits from the image prototype activations.
    # The paper says to initialise it with h^(I)'s weights. The reference does
    # copy them and then immediately overwrites the copy with
    # kaiming_uniform_, so its initialisation is random and the copy is dead
    # code; we follow the paper. The shapes line up only because both heads map
    # prototypes -> classes.
    self.gen_predictor = nn.Linear(img_ppnet.num_prototypes, self.num_classes)
    with torch.no_grad():
      self.gen_predictor.weight.copy_(img_ppnet.last_layer.weight)
      self.gen_predictor.bias.zero_()

    # Alternative target: the genetic prototype activations rather than its
    # logits. Bounded in [0, 1], so the conformal interval can be clamped and
    # the resulting logit bound is tight by construction.
    self.gen_act_predictor = nn.Linear(img_ppnet.num_prototypes,
                                       gen_ppnet.num_prototypes)

  def forward(self, img: torch.Tensor, gen: torch.Tensor) -> Dict[str, torch.Tensor]:
    img_logits, img_dist = self.img_ppnet(img)
    gen_logits, gen_dist = self.gen_ppnet(gen)
    gen_acts = self.gen_ppnet.distance_2_similarity(gen_dist)
    # ProtoPNet.forward returns distances; the activations the head consumes
    # are one transform away, so h_hat sees exactly what h^(I) sees.
    img_acts = self.img_ppnet.distance_2_similarity(img_dist)
    gen_predictions = self.gen_predictor(img_acts)

    w_img = torch.sigmoid(self.modality_weights).unsqueeze(0)   # (1, K)
    return {"final_logits": w_img * img_logits + (1.0 - w_img) * gen_logits,
            "img_logits": img_logits,
            "gen_logits": gen_logits,
            "gen_predictions": gen_predictions,
            "gen_activations": gen_acts,
            "gen_act_predictions": self.gen_act_predictor(img_acts),
            "img_activations": img_acts}

  # -- activation-space prediction -------------------------------------------

  def activation_bounds_to_logit_margins(self, out, delta_act, k):
    """Propagate a bound on the genetic *activations* through the genetic head.

    Predicting genetic logits directly gives a radius of ~50, because the
    logits are unbounded and cross-modally hard to predict; nothing abstains
    until (1 - sigma) <= 0.05. Activations are cosine similarities in [0, 1],
    so the interval can be clamped there, which bounds the radius by
    construction rather than by how good h_hat happens to be.

    The genetic logit is a linear map of the activations, so the extreme of
    `W a` over a box is attained at a corner, coordinate by coordinate:
    the predicted class k is hurt by taking the low end wherever its weight is
    positive, every rival by taking the high end. This is the reference's
    `v_star_all_with_logits`, written out.
    """
    W = self.gen_ppnet.last_layer.weight                 # (K, P)
    a = out["gen_act_predictions"]                       # (B, P)
    lo = (a - delta_act).clamp(0.0, 1.0)
    hi = (a + delta_act).clamp(0.0, 1.0)
    Wp, Wn = W.clamp(min=0), W.clamp(max=0)              # (K, P) each
    worst_low = lo @ Wp.t() + hi @ Wn.t()                # (B, K) minimised
    worst_high = hi @ Wp.t() + lo @ Wn.t()               # (B, K) maximised

    is_k = torch.zeros_like(worst_low, dtype=torch.bool)
    is_k[torch.arange(worst_low.shape[0], device=W.device), k] = True
    worst_gen = torch.where(is_k, worst_low, worst_high)
    w_img = torch.sigmoid(self.modality_weights).unsqueeze(0)
    worst = w_img * out["img_logits"] + (1.0 - w_img) * worst_gen
    margins = worst.gather(1, k.unsqueeze(1)) - worst
    return margins.masked_fill(is_k, float("inf"))

  @torch.no_grad()
  def predict_gen_logits(self, img: torch.Tensor) -> torch.Tensor:
    """h_hat(x^(I)) alone, for calibration."""
    _, img_dist = self.img_ppnet(img)
    return self.gen_predictor(self.img_ppnet.distance_2_similarity(img_dist))

  # -- the abstention test ----------------------------------------------------

  def worst_case_margins(self, out: Dict[str, torch.Tensor],
                         delta: torch.Tensor) -> torch.Tensor:
    """Margin of the image model's predicted class under the worst admissible
    genetic contribution. Positive on every rival class means genetics cannot
    change the answer, so the sample is a success.

    delta is the per-class conformal radius, broadcast over the batch.
    """
    img_logits = out["img_logits"]
    k = img_logits.argmax(dim=1)
    is_k = torch.zeros_like(img_logits, dtype=torch.bool)
    is_k[torch.arange(img_logits.shape[0], device=img_logits.device), k] = True

    pred = out["gen_predictions"]
    # The predicted class is hurt by its genetic logit falling; every other
    # class is hurt by its genetic logit rising.
    worst_gen = torch.where(is_k, pred - delta, pred + delta)
    w_img = torch.sigmoid(self.modality_weights).unsqueeze(0)
    worst = w_img * img_logits + (1.0 - w_img) * worst_gen

    margins = worst.gather(1, k.unsqueeze(1)) - worst
    # The predicted class's own margin is 0 by construction; exclude it so the
    # minimum is over genuine rivals.
    return margins.masked_fill(is_k, float("inf"))

  # -- loss terms -------------------------------------------------------------

  @staticmethod
  def margin_loss(margins: torch.Tensor) -> torch.Tensor:
    """l_margin = log sum_{j != k} exp(-d_j), a soft minimum.

    The paper notes that maximising min_j d_j directly passes gradient through
    one logit and converges slowly, so the soft form is deliberate.
    """
    return torch.logsumexp(-margins, dim=1).mean()

  def modality_loss(self) -> torch.Tensor:
    """l_modality = -sum_j sigma(m_j): push weight onto image, shrinking the
    genetic term's possible contribution. Negative, so its coefficient is
    positive."""
    return -torch.sigmoid(self.modality_weights).sum()

  @staticmethod
  def predictor_loss(gen_predictions: torch.Tensor,
                     gen_logits: torch.Tensor) -> torch.Tensor:
    """l_predictor: MSE between the true genetic logits and h_hat's."""
    return F.mse_loss(gen_predictions, gen_logits.detach())


@torch.no_grad()
def calibrate(model: ConformalAbstention, loader, device, alpha: float = 0.05,
              key_img: str = "x", key_gen: str = "gen",
              per_class: bool = True) -> torch.Tensor:
  """Split-conformal radius delta at confidence 1 - alpha.

  Scores are absolute residuals of h_hat against the true genetic logits on a
  held-out calibration split. With per_class, each logit gets its own quantile
  (the reference's "individual" distance); otherwise one radius is shared,
  taken over the max residual per sample (its "linf").

  The quantile uses the finite-sample correction ceil((n+1)(1-alpha))/n, which
  is what makes the coverage guarantee hold at finite n rather than
  asymptotically. The paper notes that per-logit intervals strictly need a
  multiple-testing correction and that in practice nominal coverage holds
  without one; `coverage()` below is how you check that rather than assume it.
  """
  model.eval()
  residuals = []
  for batch in loader:
    img, gen = batch[key_img].to(device), batch[key_gen].to(device)
    out = model(img, gen)
    residuals.append((out["gen_logits"] - out["gen_predictions"]).abs().cpu())
  res = torch.cat(residuals)                       # (N, K)
  n = res.shape[0]
  level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
  if per_class:
    return torch.quantile(res, level, dim=0, interpolation="higher")
  return torch.quantile(res.max(dim=1).values, level, interpolation="higher").repeat(
      res.shape[1])


@torch.no_grad()
def coverage(model: ConformalAbstention, loader, device, delta: torch.Tensor,
             key_img: str = "x", key_gen: str = "gen") -> float:
  """Fraction of genetic logits that actually fall inside +-delta.

  Should sit at or above 1 - alpha. Worth measuring: the per-logit intervals
  are marginal and uncorrected, so this is the check that the guarantee the
  abstention decision rests on is really being met.
  """
  model.eval()
  inside = total = 0
  for batch in loader:
    img, gen = batch[key_img].to(device), batch[key_gen].to(device)
    out = model(img, gen)
    err = (out["gen_logits"] - out["gen_predictions"]).abs()
    inside += int((err <= delta.to(err.device)).sum())
    total += err.numel()
  return inside / max(1, total)
