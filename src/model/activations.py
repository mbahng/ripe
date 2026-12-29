"""The reference cosine activation, in one place.

`CosPrototypeActivation` in `~/Research/protopnext-image-genetic/protopnet/activations.py`
is what every protopnext family built with `lookup_activation("cosine")` routes on --
TesNet, ST-ProtoPNet, Deformable ProtoPNet, and ProtoTree. This repo reproduces it
twice: `ProtoTree.prototype_activations` has an inlined copy (predating this module,
and left alone because three cluster sweeps depend on that file byte for byte), and
every family added since calls the function here.

**It is not what `ProtoPNet.distances` computes.** That one is a plain
`F.normalize(..., eps=1e-8)` pair with no ReLU and no `1 + 1e-5` denominator, so its
similarity spans [-1, 1] and differs from this by up to 0.63 on negative cosines and
3.5e-5 on positive ones. Neither is wrong; they are different functions, and a family
ported from a reference that uses one must not be given the other.

`scripts/check_tesnet_equivalence.py` pins this against both the reference and
`ProtoTree.prototype_activations`, so the duplication cannot silently drift.
"""
import torch
import torch.nn.functional as F
from typing import Tuple

# Both inherited from the reference verbatim. The epsilon is deliberately asymmetric --
# inside the square root for patches, added to the norm for prototypes -- and the
# normalization constant scales both sides and divides back out, existing only to keep
# the convolution off denormal magnitudes.
ACTIVATION_EPSILON = 1e-4
ACTIVATION_NORMALIZATION = 64


def reference_cosine_activation(features: torch.Tensor, prototypes: torch.Tensor,
                                relu_on_cos: bool = True,
                                eps: float = ACTIVATION_EPSILON,
                                scale: int = ACTIVATION_NORMALIZATION) -> torch.Tensor:
  """cos(patch, prototype), optionally ReLU'd, as the reference computes it.

  features is (B, D, H, W); prototypes is (P, D, ph, pw) but the convolution is taken
  at the prototype's own spatial size, so for the 1x1 case the result is (B, P, H, W).
  With relu_on_cos the output is in [0, 1), strictly below 1 because of the
  `1 + 1e-5`; without it, in [-1, 1).

  The `normalizing_factor` is sqrt(ph * pw), which is 1 for 1x1 prototypes. It is kept
  rather than dropped so that a deformable family, whose prototypes carry spatial
  extent, divides by the same thing the reference does.
  """
  normalizing_factor = (prototypes.shape[-2] * prototypes.shape[-1]) ** 0.5

  x_length = torch.sqrt(torch.sum(torch.square(features), dim=-3) + eps)
  x_length = x_length.view(x_length.size(0), 1, x_length.size(1), x_length.size(2))
  x_normalized = scale * features / x_length / normalizing_factor

  p_length = torch.sqrt(torch.sum(torch.square(prototypes), dim=-3) + eps)
  p_length = p_length.view(p_length.size(0), 1, p_length.size(1), p_length.size(2))
  p_normalized = prototypes / (p_length + eps) / normalizing_factor

  activations = F.conv2d(x_normalized, p_normalized) / (scale * (1 + 1e-5))
  return torch.relu(activations) if relu_on_cos else activations


def build_addon_layers(in_channels: int, proto_channels: int, num_addon_layers: int,
                       include_sigmoid: bool = True) -> Tuple[torch.nn.Module, int]:
  """The reference `AddonLayers` stack, for a given depth.

  Reproduces `embedding.AddonLayers._build_layers`: one 1x1 conv from the trunk width,
  then `num_addon_layers - 1` blocks of [ReLU, Conv1x1], then a sigmoid. Returns the
  module and the channel count it emits.

  `num_addon_layers=2, include_sigmoid=True` is Conv-ReLU-Conv-Sigmoid, which is
  exactly the stack `ProtoPNet` has always built, so that default keeps the existing
  family byte-identical. `num_addon_layers=0` is the deformable signature default and
  is an `Identity` when the widths already agree -- note it has **no sigmoid at all**,
  so the latent map is unbounded and can produce negative cosines.
  """
  if num_addon_layers < 0:
    raise ValueError(f"num_addon_layers must be >= 0, got {num_addon_layers}")

  if num_addon_layers == 0:
    if proto_channels != in_channels:
      return torch.nn.Conv2d(in_channels, proto_channels, kernel_size=1), proto_channels
    return torch.nn.Identity(), in_channels

  mid = []
  for _ in range(num_addon_layers - 1):
    mid += [torch.nn.ReLU(),
            torch.nn.Conv2d(proto_channels, proto_channels, kernel_size=1)]
  stack = torch.nn.Sequential(
      torch.nn.Conv2d(in_channels, proto_channels, kernel_size=1),
      *mid,
      torch.nn.Sigmoid() if include_sigmoid else torch.nn.Identity())
  return stack, proto_channels
