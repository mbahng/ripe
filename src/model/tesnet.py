"""TesNet: a ProtoPNet with the reference cosine activation and two orthogonality terms.

Ported from `~/Research/protopnext-image-genetic/protopnet/train_tesnet.py` at commit
6a08b99, whose own comment is the whole specification: "the only difference between
TesNET and ProtoPNet is the loss and activations". There is no new prototype layer and
no new prediction head -- the reference builds the same `VanillaProtoPNet` that
`train_protopnet.py` does.

So this class changes exactly two things against `ProtoPNet`:

1. **The activation is the reference cosine**, `relu(cos) / (1 + 1e-5)` with the
   asymmetric epsilon, via `src/model/activations.py`. `ProtoPNet.distances` is a
   plain normalize with no ReLU, which is a different function (up to 0.63 apart on
   negative cosines), so reusing it would not reproduce a TesNet.
2. **`max_distance` is 1.0, not 2.0.** With the ReLU the similarity lands in [0, 1),
   so `1 - similarity` lands in (0, 1]. The trainer's cluster and separation costs
   invert a masked minimum against this bound, and a bound of 2.0 would leave both
   costs offset by a constant -- harmless for the gradient, wrong in the logs, and
   wrong in any comparison against a ProtoPNet's numbers.

The two loss terms (`orthogonality`, `grassmannian_orthogonality`) live in
`src/loss/regularization.py` and are applied by `src/trainer/tesnet.py`.

Reference defaults, from `scripts/reference_defaults.py` (3 parameters disagree
between the CLI and the `run(**params)` path their sweep driver uses):

| parameter | CLI | run(**params) | taken here |
|---|---|---|---|
| `num_addon_layers` | 1 | 2 | **2**, the signature path |
| `num_prototypes_per_class` | 10 | 10 | from `prototype_shape[0] / num_classes` |
| `orthogonality_loss` | 0.01 | 0.01 | config `run.loss.orthogonality` |
| `grassmannian_orthogonality_loss_coef` | -1e-6 | -1e-6 | config, and it **must stay negative** |
| `cluster_coef` / `separation_coef` / `l1_coef` | -0.8 / 0.08 / 1e-4 | same | config, under this repo's inverted sign convention |
"""
import torch
from typing import Optional

from .protopnet import ProtoPNet
from .activations import reference_cosine_activation


class TesNet(ProtoPNet):

  def __init__(self, *args, relu_on_cos: bool = True, activation: str = "cosine",
               **kwargs):
    if activation != "cosine":
      raise ValueError(
          f"TesNet is defined over the cosine activation; got {activation!r}. "
          "The reference's l2 / exp_l2 activations are not part of this recipe and "
          "are not ported -- see src/model/activations.py.")
    super().__init__(*args, **kwargs)
    self.relu_on_cos = relu_on_cos
    self.prototype_activation_function = "cosine[reference]"
    # relu(cos) in [0, 1) => 1 - relu(cos) in (0, 1]. Without the ReLU the cosine can
    # go negative and the distance reaches 2, as in plain ProtoPNet.
    self.max_distance = 1.0 if relu_on_cos else 2.0

  def similarities(self, features: torch.Tensor,
                   prototypes: Optional[torch.Tensor] = None) -> torch.Tensor:
    """relu(cos) between every latent patch and every prototype, the reference's way."""
    if prototypes is None:
      prototypes = self.prototype_vectors
    return reference_cosine_activation(features, prototypes,
                                       relu_on_cos=self.relu_on_cos)

  def distances(self, features: torch.Tensor,
                prototypes: Optional[torch.Tensor] = None) -> torch.Tensor:
    """1 - similarity, so every consumer written against ProtoPNet still works.

    The trainer, push, and the visualisation all take a distance and invert it with
    `max_distance`; keeping that interface is what lets `ProtoPNetTrainer` be reused
    wholesale instead of forked.
    """
    return 1.0 - self.similarities(features, prototypes)
