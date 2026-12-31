from typing import Tuple
import torch.nn as nn
import torch
from ..receptive_field import compute_proto_layer_rf_info_v2


class ProtoPNet(nn.Module):
  """
  ProtoPNet: "This Looks Like That" (Chen et al., 2019). A convolutional trunk produces a
  feature map z (B, D, H, W); two 1x1 conv "add-on" layers (ReLU, then Sigmoid) map it to
  the prototype space; m learnable prototypes p_j (D, 1, 1) each belong to one class, k per
  class. Per prototype and per spatial patch z_ij, the squared L2 distance is

      d_j(i) = ||z_i - p_j||^2,    min_j = min_i d_j(i),    a_j = -min_j,

  the activation a_j is the (negated) distance to the nearest patch, and the class logits
  are a bias-free linear layer over the activations. The last layer is initialised to +1 for
  a prototype's own class and `incorrect_strength` (-0.5) for every other class.

  forward returns (logits, min_distances), the pair the loss needs (cross entropy on the
  logits; cluster and separation costs on the minimum distances). push_forward returns the
  latent patches and all distances before the min, for the push step.

  The trunk is any model init_model builds with num_classes=0 that exposes out_channels and
  conv_info() (the ResNets); conv_info supplies the receptive-field geometry used to map a
  patch back to image pixels.
  """

  def __init__(self, img_size: int, backbone: str, prototype_shape=(2000, 128, 1, 1), num_classes: int = 200, incorrect_strength: float = -0.5):
    super().__init__()
    self.img_size = img_size

    # num_classes=0 drops the trunk's fc/avgpool, so it returns the (B, C, H, W) feature map.
    # Imported here because src/model/__init__.py imports this module before it defines init_model.
    from . import init_model
    self.backbone = init_model({"name": backbone, "checkpoint": "", "num_classes": 0})
    assert hasattr(self.backbone, "conv_info") and hasattr(self.backbone, "out_channels"), \
      f"backbone {backbone!r} must expose conv_info() and out_channels, as the ResNets do"

    self.prototype_shape = tuple(prototype_shape)
    assert self.prototype_shape[0] % num_classes == 0, "prototype_shape[0] must be a multiple of num_classes"
    self.num_classes = num_classes
    self.num_prototypes = self.prototype_shape[0]

    self.add_on_layers = nn.Sequential(
      nn.Conv2d(in_channels=self.backbone.out_channels, out_channels=self.prototype_shape[1], kernel_size=1),
      nn.ReLU(),
      nn.Conv2d(in_channels=self.prototype_shape[1], out_channels=self.prototype_shape[1], kernel_size=1),
      nn.Sigmoid()
    )
    self.prototype_vectors = nn.Parameter(torch.rand(self.prototype_shape), requires_grad=True)
    self.last_layer = nn.Linear(self.num_prototypes, self.num_classes, bias=False)

    # (num_prototypes, num_classes), one-hot: prototype j belongs to class j // k. A buffer so
    # it follows the model to the device; it is fixed by the config, so it is not checkpointed.
    identity = torch.zeros(self.num_prototypes, self.num_classes)
    per_class = self.num_prototypes // self.num_classes
    for j in range(self.num_prototypes):
      identity[j, j // per_class] = 1
    self.register_buffer("prototype_class_identity", identity, persistent=False)

    self._initialize_weights(incorrect_strength)

    # only used to draw a prototype's receptive field on the image
    layer_filter_sizes, layer_strides, layer_paddings = self.backbone.conv_info()
    self.proto_layer_rf_info = compute_proto_layer_rf_info_v2(img_size=img_size,
                                                              layer_filter_sizes=layer_filter_sizes,
                                                              layer_strides=layer_strides,
                                                              layer_paddings=layer_paddings,
                                                              prototype_kernel_size=self.prototype_shape[2])

  def _initialize_weights(self, incorrect_strength: float):
    for m in self.add_on_layers.modules():
      if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
          nn.init.constant_(m.bias, 0)
    # +1 on a prototype's own class, incorrect_strength on every other one
    positive = torch.t(self.prototype_class_identity)
    self.last_layer.weight.data.copy_(positive + incorrect_strength * (1 - positive))

  def distances(self, x) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the latent patches z (B, D, H, W) and the squared L2 distance from every
    prototype to every patch, (B, m, H, W), where entry (b, j, h, w) is ||z_bhw - p_j||^2.
    Written as the explicit difference rather than the x^2 + p^2 - 2xp expansion the
    reference uses (to work around old conv speeds), which is exact and cannot go negative,
    at the price of a (B, m, D, H, W) intermediate.
    """
    z = self.add_on_layers(self.backbone(x))
    _, _, H, W = z.size()
    p = self.prototype_vectors.expand(-1, -1, H, W)                       # (m, D, H, W)
    diff = z.unsqueeze(1) - p.unsqueeze(0)                                # (B, m, D, H, W)
    return z, (diff ** 2).sum(dim=2)                                      # (B, m, H, W)

  def forward(self, x) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    1. z = add_on(backbone(x)); 2. distances to every prototype at every patch; 3. min over
    patches; 4. activations a = -min distance; 5. logits = last_layer(a).
    """
    _, distances = self.distances(x)
    min_distances = distances.amin(dim=(-2, -1))                          # (B, m)
    logits = self.last_layer(-min_distances)                              # (B, num_classes)
    return logits, min_distances

  def push_forward(self, x) -> Tuple[torch.Tensor, torch.Tensor]:
    """(latent patches, distances before the min), so the push step can see which patch was nearest."""
    return self.distances(x)

  def warm_only(self):
    """Stage 1: train the add-on layers, prototypes and last layer; the trunk is frozen."""
    for p in self.backbone.parameters():
      p.requires_grad = False
    for p in self.add_on_layers.parameters():
      p.requires_grad = True
    self.prototype_vectors.requires_grad = True
    for p in self.last_layer.parameters():
      p.requires_grad = True

  def joint(self):
    """Stage 2: train everything."""
    for p in self.backbone.parameters():
      p.requires_grad = True
    for p in self.add_on_layers.parameters():
      p.requires_grad = True
    self.prototype_vectors.requires_grad = True
    for p in self.last_layer.parameters():
      p.requires_grad = True

  def last_only(self):
    """Stage 3: train the last layer only, after the prototypes were pushed onto real patches."""
    for p in self.backbone.parameters():
      p.requires_grad = False
    for p in self.add_on_layers.parameters():
      p.requires_grad = False
    self.prototype_vectors.requires_grad = False
    for p in self.last_layer.parameters():
      p.requires_grad = True
