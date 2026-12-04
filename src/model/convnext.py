"""ConvNeXt trunks, in the shape the rest of this repo expects of a backbone.

Deliberately *not* ported from ../protopnext-image-genetic/protopnet/pretrained/
convnext_features.py, which is broken: create_convnext() builds convnext_base
whatever model_type it is handed, then loads the checkpoint through the private
model._load_from_state_dict(ckpt, "", {}, True, [], [], []) -- passing empty
lists for the missing/unexpected/error accumulators, so every key mismatch is
discarded in silence. Asking it for convnext_small returns a *base* model with
partially random weights and no complaint.

This builds on torchvision's own constructors and their published weights, and
adds the conv_info() that ConvNeXt needs here but torchvision does not provide.
"""
import os

import torch
import torch.nn as nn
from torchvision.models import (convnext_tiny, convnext_small, convnext_base,
                                ConvNeXt_Tiny_Weights, ConvNeXt_Small_Weights,
                                ConvNeXt_Base_Weights)

# The torchvision weights API ignores model_dir and caches under $TORCH_HOME,
# which on the cluster is $HOME -- off the shared filesystem, so every node
# would re-download. Point it at the same directory the other trunks use.
model_dir = './src/model/pretrained'
torch.hub.set_dir(os.path.abspath(model_dir))

# constructor, ImageNet-1k weights, channels out of the last stage
convnext_cfgs = {
    'convnext_tiny': (convnext_tiny, ConvNeXt_Tiny_Weights.IMAGENET1K_V1, 768),
    'convnext_small': (convnext_small, ConvNeXt_Small_Weights.IMAGENET1K_V1, 768),
    'convnext_base': (convnext_base, ConvNeXt_Base_Weights.IMAGENET1K_V1, 1024),
}


class ConvNeXt(nn.Module):
  """torchvision's ConvNeXt `features`, with a `fc` head replacing its classifier.

  Unlike the resnets, ConvNeXt normalises with LayerNorm and was trained with
  AdamW; SGD at the learning rates the resnet sweeps search will not fine-tune it
  well. Use optimizer.all.name: adamw in the config.
  """

  def __init__(self, variant: str, num_classes: int = 0, pretrained: bool = True):
    super(ConvNeXt, self).__init__()

    if variant not in convnext_cfgs:
      raise ValueError(f"Unknown ConvNeXt variant {variant!r}; "
                       f"choose one of {sorted(convnext_cfgs)}")
    constructor, weights, out_channels = convnext_cfgs[variant]

    self.variant = variant
    self._out_channels = out_channels

    model = constructor(weights=weights if pretrained else None)
    # .features is stem + 4 stages interleaved with 3 downsample blocks; the
    # classifier (pool, LayerNorm, Linear) is dropped the way ResNet drops fc.
    self.features = model.features
    self._backbone = self.features

    self.kernel_sizes, self.strides, self.paddings, self.n_layers = self._conv_geometry()

    self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    self.fc = nn.Linear(out_channels, num_classes) if num_classes > 0 else None

  def _conv_geometry(self):
    """Walk .features and record the geometry of every spatial op, in order.

    ConvNeXt's three shapes: a 4x4/4 patchify stem, a 7x7 depthwise conv per
    block, and a 2x2/2 downsample between stages. The pointwise parts of a block
    are nn.Linear over channels, which do not move the receptive field, so they
    contribute nothing here.
    """
    kernel_sizes, strides, paddings, n_layers = [], [], [], 0
    for module in self._backbone.modules():
      if isinstance(module, nn.Conv2d):
        kernel_sizes.append(module.kernel_size[0])
        strides.append(module.stride[0])
        paddings.append(module.padding[0] if isinstance(module.padding, tuple) else 0)
        n_layers += 1
    return kernel_sizes, strides, paddings, n_layers

  @property
  def out_channels(self) -> int:
    """Channels of the feature map backbone() produces."""
    return self._out_channels

  def backbone(self) -> nn.Module:
    """Feature extractor; outputs (B, out_channels, 7, 7) for (B, 3, 224, 224)."""
    return self._backbone

  def forward(self, x):
    x = self._backbone(x)
    if self.fc is not None:
      x = self.avgpool(x)
      x = x.flatten(1)
      x = self.fc(x)
    return x

  def conv_info(self):
    return self.kernel_sizes, self.strides, self.paddings

  def num_layers(self):
    return self.n_layers

  def __repr__(self):
    return f'{self.variant}_features'
