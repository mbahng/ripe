"""Deformable ProtoPNet: prototypical parts that choose where to look.

Ported from `~/Research/protopnext-image-genetic/protopnet/` at commit 6a08b99 --
`models/deformable_protopnet.py`, `prototype_layers.DeformablePrototypeLayer`,
`activations.ConvolutionalSharedOffsetPred`, `losses.OffsetL2Cost`,
`train_deformable.py`.

A prototype here is `(D, ph, pw)`: ph x pw prototypical *parts*, each a D-vector. At
every centre location of the latent grid a small convolution predicts, per part, where
to sample from -- so a part can move off the rigid grid to follow the object. The
comparison itself is still a 1x1 cosine: the sampled parts are concatenated along the
channel axis into one `D x ph x pw` vector and compared against the prototype flattened
the same way. That is why this family fits `ProtoPNet`'s machinery at all, and why
`SPATIAL_PROTOTYPES` can be True without the cosine needing a spatial convolution.

Forward, per batch:

    offsets  = offset_predictor(z)                  (B, 2*ph*pw, H, W)
    locs     = grid_index + offsets, mapped to      (B, ph, pw, H, W, 2) in [-1, 1]
    parts_i  = grid_sample(z, locs[:, i])           (B, D, H, W)   for each part i
    stacked  = cat(parts)                           (B, D*ph*pw, H, W)
    sim      = relu(cos(stacked, protos_flat))      (B, P, H, W)

**Two reference deviations are deliberate and both are measured** by
`scripts/check_deformable_equivalence.py`:

1. **The offset L2 cost penalizes deviation from the rigid grid, which is neither of
   the quantities the reference offers.** Its `_offsets_to_sample_locs` adds the grid
   index and divides by H-1 *in place*, through a view that aliases the predictor's
   output, so the tensor it hands to `OffsetL2Cost` is a normalized sample *position*
   -- minimised at the latent grid's top-left corner. The raw output is no better: the
   predictor's bias *is* the rigid grid, so driving its norm to zero puts every part on
   the same centre. Measured, in a 30% subsample run: the per-sample norm fell
   19.799 -> 0.15 once joint training released the offsets, collapsing a 2x2 prototype
   into four copies of one vector, while validation accuracy went *up* -- so accuracy
   cannot detect it and the norm has to be logged. `run.loss.offset_l2_target` selects
   `deviation` (default), `raw`, or `reference`.
2. **Non-square prototypes are refused.** The reference's offset-bias initialiser
   indexes `(py * ph + px) * 2`, striding by the prototype *height* where row-major
   indexing needs the width, so for ph != pw two parts share a bias slot and one is
   never initialised. Square prototypes -- (2, 2) in the reference's verify path, (3, 3)
   in its signature default -- are unaffected, so refusing the rest costs nothing real.

Reference defaults, from `scripts/reference_defaults.py` (5 parameters disagree
between the CLI and the `run(**params)` path):

| parameter | CLI | run(**params) | taken here |
|---|---|---|---|
| `num_addon_layers` | 1 | **0** | config; 0 means **no sigmoid**, an unbounded latent map |
| `prototype_dimension` | not exposed | (3, 3) | `prototype_shape[2:]` |
| `prototype_dilation` | not exposed | 2 | config `run.model.prototype_dilation` |
| `offset_l2_weight` | not exposed | 0.8 | config `run.loss.offset_l2` |
| `l1_coef` | not exposed | 0.01 | config (TesNet's is 1e-4; they differ) |
| `lr_step_gamma` | not exposed | 0.2 | config (TesNet's is 0.1) |
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .protopnet import ProtoPNet
from .activations import reference_cosine_activation


class ConvolutionalSharedOffsetPred(nn.Module):
  """Predicts a 2-D sampling offset for every prototypical part at every location.

  One convolution shared across all prototypes -- the offsets depend on the image
  content at a location, not on which prototype is asking. Output is
  `(B, 2 * ph * pw, H, W)`, ordered `(part0_row, part0_col, part1_row, part1_col, ...)`.

  **The weights start at exactly zero and the bias at the rigid grid**, so before any
  training the layer reproduces an ordinary (dilated) convolution's sample pattern and
  the model is a plain ProtoPNet with ph x pw stacked parts. That is what makes a warm
  phase with the offsets frozen meaningful: the deformation starts as a no-op and is
  earned.
  """

  def __init__(self, prototype_shape: Tuple[int, ...], input_feature_dim: int = 512,
               kernel_size: int = 3, prototype_dilation: int = 1):
    super().__init__()
    if len(prototype_shape) != 4:
      raise ValueError("prototype_shape must be (num_protos, channel, height, width), "
                       f"got {prototype_shape}")
    if kernel_size % 2 == 0 and prototype_dilation % 2 != 0:
      raise ValueError(
          f"kernel size {kernel_size} with dilation {prototype_dilation} is not "
          "supported: an even kernel without an even dilation breaks symmetric padding.")
    proto_h, proto_w = prototype_shape[-2], prototype_shape[-1]
    if proto_h != proto_w:
      raise ValueError(
          f"non-square prototypes ({proto_h}x{proto_w}) are refused. The reference's "
          "bias initialiser strides by the prototype height where row-major indexing "
          "needs the width, so two parts would share a bias slot. See the module "
          "docstring; square prototypes reproduce the reference exactly.")

    self.prototype_shape = tuple(prototype_shape)
    self.prototype_dilation = prototype_dilation
    out_channels = 2 * proto_h * proto_w
    self.offset_predictor = nn.Conv2d(input_feature_dim, out_channels,
                                      kernel_size=kernel_size,
                                      padding=kernel_size // 2)
    nn.init.zeros_(self.offset_predictor.weight)
    self._init_offset_bias()

  def _init_offset_bias(self):
    """Bias = the rigid dilated grid, so an untrained predictor deforms nothing."""
    proto_h, proto_w = self.prototype_shape[-2], self.prototype_shape[-1]
    bias = self.offset_predictor.bias
    assert bias is not None, "offset predictor is constructed with a bias"
    new_bias = torch.zeros_like(bias)
    for py in range(proto_h):
      for px in range(proto_w):
        # Reference indexing, reproduced. Square-only, which the constructor enforces.
        slot = (py * proto_h + px) * 2
        new_bias[slot] = self.prototype_dilation * (py - (proto_h - 1) / 2)
        new_bias[slot + 1] = self.prototype_dilation * (px - (proto_w - 1) / 2)
    with torch.no_grad():
      bias.copy_(new_bias)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.offset_predictor(x)


class DeformableProtoPNet(ProtoPNet):

  SPATIAL_PROTOTYPES = True

  def __init__(self, *args, prototype_dilation: int = 2, offset_kernel_size: int = 3,
               relu_on_cos: bool = True, activation: str = "cosine", **kwargs):
    if activation != "cosine":
      raise ValueError(
          f"this port is defined over the cosine activation; got {activation!r}.")
    super().__init__(*args, **kwargs)
    self.relu_on_cos = relu_on_cos
    self.prototype_activation_function = "cosine[reference]"
    self.max_distance = 1.0 if relu_on_cos else 2.0
    self.prototype_dilation = prototype_dilation

    self.offset_predictor = ConvolutionalSharedOffsetPred(
        prototype_shape=tuple(self.prototype_shape),
        input_feature_dim=self.prototype_shape[1],
        kernel_size=offset_kernel_size,
        prototype_dilation=prototype_dilation)

    # The rigid dilated grid, frozen at construction. The offset predictor's bias starts
    # here and is trainable, so the *geometric* reference a deformation should be
    # measured against is this fixed copy, not the live bias.
    self.register_buffer(
        "rigid_grid", self.offset_predictor.offset_predictor.bias.detach().clone())

    # Set by the most recent distances() call, for the loss to consume without a second
    # forward. Three quantities, because the reference penalizes one, describes another,
    # and the one the method needs is neither; see the module docstring.
    self._last_raw_offsets: Optional[torch.Tensor] = None
    self._last_reference_offsets: Optional[torch.Tensor] = None

  # -- geometry ---------------------------------------------------------------

  @staticmethod
  def _offsets_to_sample_locs(offsets: torch.Tensor) -> torch.Tensor:
    """Offsets relative to each centre -> absolute locations in [-1, 1].

    offsets is (B, ph, pw, H, W, 2), the trailing pair being (row, col) in latent
    cells. Adds the centre's own index, normalizes by the grid extent, and maps to the
    [-1, 1] box `grid_sample` expects. Not in place, unlike the reference -- that is
    what lets the raw offsets survive for the loss.
    """
    row_init = torch.arange(offsets.shape[-3], device=offsets.device,
                            dtype=offsets.dtype).view(1, 1, 1, -1, 1)
    col_init = torch.arange(offsets.shape[-2], device=offsets.device,
                            dtype=offsets.dtype).view(1, 1, 1, 1, -1)
    rows = (offsets[..., 0] + row_init) / max(offsets.shape[-3] - 1, 1)
    cols = (offsets[..., 1] + col_init) / max(offsets.shape[-2] - 1, 1)
    return (torch.stack((rows, cols), dim=-1) - 0.5) * 2

  def sample_locations(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Where each part looks, plus the raw offsets that put it there."""
    raw = self.offset_predictor(features)                     # (B, 2*ph*pw, H, W)
    proto_h, proto_w = self.prototype_shape[-2], self.prototype_shape[-1]
    reshaped = raw.view(features.shape[0], proto_h, proto_w, 2,
                        features.shape[-2], features.shape[-1])
    reshaped = reshaped.permute(0, 1, 2, 4, 5, 3)             # (B, ph, pw, H, W, 2)
    return self._offsets_to_sample_locs(reshaped), raw

  def gather_parts(self, features: torch.Tensor,
                   sample_locs: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample one latent vector per part, concatenated on the channel axis.

    Returns (B, D*ph*pw, H, W), part-major: channels `i*D:(i+1)*D` belong to part
    `i = py * pw + px`. `flatten_prototypes` uses the same order, which is what keeps
    push's copy-back consistent.
    """
    proto_h, proto_w = self.prototype_shape[-2], self.prototype_shape[-1]
    parts = []
    for py in range(proto_h):
      for px in range(proto_w):
        # grid_sample wants (x, y) i.e. (col, row), so the trailing pair is flipped.
        parts.append(F.grid_sample(features, sample_locs[:, py, px].flip(dims=[-1]),
                                   align_corners=True))
    return torch.cat(parts, dim=1)

  def flatten_prototypes(self, prototypes: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(P, D, ph, pw) -> (P, D*ph*pw, 1, 1), in the part-major order gather_parts uses."""
    if prototypes is None:
      prototypes = self.prototype_vectors
    proto_h, proto_w = prototypes.shape[-2], prototypes.shape[-1]
    flat = [prototypes[:, :, py, px] for py in range(proto_h) for px in range(proto_w)]
    return torch.cat(flat, dim=1).unsqueeze(-1).unsqueeze(-1)

  # -- similarity -------------------------------------------------------------

  def similarities(self, features: torch.Tensor,
                   prototypes: Optional[torch.Tensor] = None,
                   sample_locs: Optional[torch.Tensor] = None) -> torch.Tensor:
    if sample_locs is None:
      sample_locs, _ = self.sample_locations(features)
    stacked = self.gather_parts(features, sample_locs)
    return reference_cosine_activation(stacked, self.flatten_prototypes(prototypes),
                                       relu_on_cos=self.relu_on_cos)

  def distances(self, features: torch.Tensor,
                prototypes: Optional[torch.Tensor] = None) -> torch.Tensor:
    """1 - similarity, with the offsets recorded for the loss as a side effect.

    The side channel is deliberate: the offsets are produced inside this call and the
    alternative is a second offset-predictor pass per batch. `forward` reads them
    straight back out, so nothing else has to know.
    """
    sample_locs, raw = self.sample_locations(features)
    self._last_raw_offsets = raw
    # What the reference's OffsetL2Cost actually receives: its in-place conversion
    # leaves the grid index added and the division applied. Reproduced here as a
    # separate tensor so the two can be compared rather than conflated.
    proto_h, proto_w = self.prototype_shape[-2], self.prototype_shape[-1]
    mutated = raw.view(features.shape[0], proto_h, proto_w, 2,
                       features.shape[-2], features.shape[-1]
                       ).permute(0, 1, 2, 4, 5, 3).clone()
    row_init = torch.arange(mutated.shape[-3], device=raw.device, dtype=raw.dtype
                            ).view(1, 1, 1, -1, 1)
    col_init = torch.arange(mutated.shape[-2], device=raw.device, dtype=raw.dtype
                            ).view(1, 1, 1, 1, -1)
    mutated[..., 0] = (mutated[..., 0] + row_init) / max(mutated.shape[-3] - 1, 1)
    mutated[..., 1] = (mutated[..., 1] + col_init) / max(mutated.shape[-2] - 1, 1)
    self._last_reference_offsets = mutated.permute(0, 1, 2, 5, 3, 4).reshape(raw.shape)
    return 1.0 - self.similarities(features, prototypes, sample_locs=sample_locs)

  # -- forward ----------------------------------------------------------------

  TARGETS = ("deviation", "raw", "reference")

  def last_offsets(self, target: str = "deviation") -> torch.Tensor:
    """What the offset L2 cost should penalize, from the most recent forward.

    Three choices, and the difference between them is not academic:

    * **`deviation`** (default) -- the predictor's output minus the rigid grid, so the
      cost is zero at initialisation and grows only with actual deformation. This is
      what the method means by an offset and the only one of the three that regularizes
      rather than relocates.
    * `raw` -- the predictor's output. **Measured to collapse the parts**: the bias
      starts at the rigid grid (+-1 for a 2x2 at dilation 2), so the raw output already
      contains the grid, and driving its norm to zero puts every part on the *same*
      centre. In a 30% subsample run the per-sample norm fell 19.799 -> 0.15, i.e. a
      2x2 prototype degenerated into four copies of one vector. Accuracy does not reveal
      this -- it stays a working ProtoPNet -- which is why the norm is logged.
    * `reference` -- the tensor the reference's own `OffsetL2Cost` receives, after its
      prototype layer converted the offsets to normalized positions in place through an
      aliasing view. Minimised at the latent grid's top-left corner. Bug-compatible
      only.

    A side channel rather than a third return value, so `forward` keeps `ProtoPNet`'s
    two-tuple interface and the trainer, push and visualisation code all stay shared.
    """
    if target not in self.TARGETS:
      raise ValueError(f"offset target must be one of {self.TARGETS}, got {target!r}")
    if self._last_raw_offsets is None:
      raise RuntimeError("no offsets recorded; call forward or distances first")
    if target == "raw":
      return self._last_raw_offsets
    if target == "reference":
      assert self._last_reference_offsets is not None
      return self._last_reference_offsets
    return self._last_raw_offsets - self.rigid_grid.view(1, -1, 1, 1)

  def push_forward(self, x):
    """The gathered part stack and its distances, for push.

    The patch a prototype is projected onto is the *deformed* stack at the winning
    centre, not a rigid neighbourhood, so push has to see the same thing the forward
    pass compared against.
    """
    x = self.backbone(x)
    x = self.add_on_layers(x)
    sample_locs, _ = self.sample_locations(x)
    stacked = self.gather_parts(x, sample_locs)
    activations = reference_cosine_activation(
        stacked, self.flatten_prototypes(), relu_on_cos=self.relu_on_cos)
    return stacked, 1.0 - activations

  @property
  def push_patch_dim(self) -> int:
    return self.prototype_shape[1] * self.prototype_shape[2] * self.prototype_shape[3]

  def unflatten_push_patch(self, patches: torch.Tensor) -> torch.Tensor:
    """(N, D*ph*pw) back to (N, D, ph, pw), undoing gather_parts' part-major order.

    N comes from the input rather than from prototype_shape, so a single patch can be
    unflattened on its own -- push always passes all P, but the equivalence check pushes
    one prototype to verify that a pushed prototype scores cosine 1 against its patch.
    """
    _, d, ph, pw = self.prototype_shape
    return patches.reshape(-1, ph, pw, d).permute(0, 3, 1, 2).contiguous()

  # -- phases -----------------------------------------------------------------

  def _set_offset_grad(self, flag: bool):
    for param in self.offset_predictor.parameters():
      param.requires_grad = flag

  def warm_only(self):
    """Add-on and prototypes only. No trunk, no head, no offsets -- the reference's
    warm phase trains neither the prediction head nor the offset predictor."""
    super().warm_only()
    for p in self.last_layer.parameters():
      p.requires_grad = False
    self._set_offset_grad(False)

  def warm_pre_offset(self):
    """Everything except the offsets: trunk, add-on, prototypes, head.

    The phase the reference inserts between warm and joint, so the rigid model is
    already trained before the parts are allowed to move.
    """
    for p in self.backbone.parameters():
      p.requires_grad = True
    for p in self.add_on_layers.parameters():
      p.requires_grad = True
    self.prototype_vectors.requires_grad = True
    for p in self.last_layer.parameters():
      p.requires_grad = True
    self._set_offset_grad(False)
    print("warm_pre_offset")

  def joint(self):
    """Trunk, add-on, prototypes and offsets -- but *not* the head, which the
    reference's joint phase leaves frozen."""
    super().joint()
    for p in self.last_layer.parameters():
      p.requires_grad = False
    self._set_offset_grad(True)

  def last_only(self):
    super().last_only()
    self._set_offset_grad(False)
