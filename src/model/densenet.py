"""DenseNet trunks, in the shape the rest of this repo expects of a backbone.

Ported from ../protopnext-image-genetic/protopnet/pretrained/densenet_features.py
and fitted to the ResNet interface in resnet.py. The four published variants are
one parameterised class here rather than four near-identical functions, and
`pretrained` is honoured rather than ignored (the source's densenet121_features
downloads weights even when asked not to).

conv_info() walks the dense layers in order, which is what the original ProtoPNet
did. Note this traces one path through a block whose real connectivity is a DAG,
so the receptive field it yields is the usual approximation, not exact.
"""
import re
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo

model_urls = {
    'densenet121': 'https://download.pytorch.org/models/densenet121-a639ec97.pth',
    'densenet169': 'https://download.pytorch.org/models/densenet169-b2777c0a.pth',
    'densenet201': 'https://download.pytorch.org/models/densenet201-c1103571.pth',
    'densenet161': 'https://download.pytorch.org/models/densenet161-8d451a50.pth',
}

model_dir = './src/model/pretrained'

# growth_rate, block_config, num_init_features
densenet_cfgs = {
    'densenet121': (32, (6, 12, 24, 16), 64),
    'densenet161': (48, (6, 12, 36, 24), 96),
    'densenet169': (32, (6, 12, 32, 32), 64),
    'densenet201': (32, (6, 12, 48, 32), 64),
}

# Checkpoints predate the ban on '.' in module names, so they carry 'norm.1'
# where the module is now 'norm1'. Same fix torchvision applies on load.
_LEGACY_KEY = re.compile(
    r'^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$')


class _DenseLayer(nn.Sequential):
  num_layers = 2

  def __init__(self, num_input_features, growth_rate, bn_size, drop_rate):
    super(_DenseLayer, self).__init__()
    self.add_module('norm1', nn.BatchNorm2d(num_input_features))
    self.add_module('relu1', nn.ReLU(inplace=True))
    self.add_module('conv1', nn.Conv2d(num_input_features, bn_size * growth_rate,
                                       kernel_size=1, stride=1, bias=False))
    self.add_module('norm2', nn.BatchNorm2d(bn_size * growth_rate))
    self.add_module('relu2', nn.ReLU(inplace=True))
    self.add_module('conv2', nn.Conv2d(bn_size * growth_rate, growth_rate,
                                       kernel_size=3, stride=1, padding=1, bias=False))
    self.drop_rate = drop_rate

  def forward(self, x):
    new_features = super(_DenseLayer, self).forward(x)
    if self.drop_rate > 0:
      new_features = F.dropout(new_features, p=self.drop_rate, training=self.training)
    # the dense connection: every later layer sees every earlier one
    return torch.cat([x, new_features], 1)

  def layer_conv_info(self):
    return [1, 3], [1, 1], [0, 1]


class _DenseBlock(nn.Sequential):
  def __init__(self, num_layers, num_input_features, bn_size, growth_rate, drop_rate):
    super(_DenseBlock, self).__init__()
    self.block_kernel_sizes = []
    self.block_strides = []
    self.block_paddings = []

    for i in range(num_layers):
      layer = _DenseLayer(num_input_features + i * growth_rate, growth_rate,
                          bn_size, drop_rate)
      kernel_sizes, strides, paddings = layer.layer_conv_info()
      self.block_kernel_sizes.extend(kernel_sizes)
      self.block_strides.extend(strides)
      self.block_paddings.extend(paddings)
      self.add_module('denselayer%d' % (i + 1), layer)

    self.num_layers = _DenseLayer.num_layers * num_layers

  def block_conv_info(self):
    return self.block_kernel_sizes, self.block_strides, self.block_paddings


class _Transition(nn.Sequential):
  num_layers = 1

  def __init__(self, num_input_features, num_output_features):
    super(_Transition, self).__init__()
    self.add_module('norm', nn.BatchNorm2d(num_input_features))
    self.add_module('relu', nn.ReLU(inplace=True))
    self.add_module('conv', nn.Conv2d(num_input_features, num_output_features,
                                      kernel_size=1, stride=1, bias=False))
    self.add_module('pool', nn.AvgPool2d(kernel_size=2, stride=2))

  def block_conv_info(self):
    return [1, 2], [1, 2], [0, 0]


class DenseNet(nn.Module):
  """Densenet-BC. The 1000-way classifier is replaced by `fc`, as in ResNet."""

  def __init__(self, growth_rate=32, block_config=(6, 12, 24, 16),
               num_init_features=64, bn_size=4, drop_rate=0,
               num_classes: int = 0, pretrained: str = ""):
    super(DenseNet, self).__init__()
    self.kernel_sizes = []
    self.strides = []
    self.paddings = []
    self.n_layers = 0

    self.features = nn.Sequential(OrderedDict([
        ('conv0', nn.Conv2d(3, num_init_features, kernel_size=7, stride=2,
                            padding=3, bias=False)),
        ('norm0', nn.BatchNorm2d(num_init_features)),
        ('relu0', nn.ReLU(inplace=True)),
        ('pool0', nn.MaxPool2d(kernel_size=3, stride=2, padding=1)),
    ]))
    self.kernel_sizes.extend([7, 3])
    self.strides.extend([2, 2])
    self.paddings.extend([3, 1])

    num_features = num_init_features
    for i, num_layers in enumerate(block_config):
      block = _DenseBlock(num_layers=num_layers, num_input_features=num_features,
                          bn_size=bn_size, growth_rate=growth_rate, drop_rate=drop_rate)
      self.n_layers += block.num_layers
      kernel_sizes, strides, paddings = block.block_conv_info()
      self.kernel_sizes.extend(kernel_sizes)
      self.strides.extend(strides)
      self.paddings.extend(paddings)
      self.features.add_module('denseblock%d' % (i + 1), block)
      num_features = num_features + num_layers * growth_rate

      if i != len(block_config) - 1:
        trans = _Transition(num_input_features=num_features,
                            num_output_features=num_features // 2)
        self.n_layers += trans.num_layers
        kernel_sizes, strides, paddings = trans.block_conv_info()
        self.kernel_sizes.extend(kernel_sizes)
        self.strides.extend(strides)
        self.paddings.extend(paddings)
        self.features.add_module('transition%d' % (i + 1), trans)
        num_features = num_features // 2

    self.features.add_module('norm5', nn.BatchNorm2d(num_features))
    # ProtoPNet's distance computation assumes a non-negative feature map, which
    # the trunk's own final activation is what supplies.
    self.features.add_module('final_relu', nn.ReLU(inplace=True))

    self._num_features = num_features
    self._backbone = self.features

    for m in self.modules():
      if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight)
      elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
      elif isinstance(m, nn.Linear):
        nn.init.constant_(m.bias, 0)

    self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    self.fc = nn.Linear(num_features, num_classes) if num_classes > 0 else None

    if pretrained:
      state_dict = model_zoo.load_url(model_urls[pretrained], model_dir=model_dir)
      for key in list(state_dict.keys()):
        if match := _LEGACY_KEY.match(key):
          state_dict[match.group(1) + match.group(2)] = state_dict.pop(key)
      state_dict.pop('classifier.weight', None)
      state_dict.pop('classifier.bias', None)
      # strict=False only lets the head stay unloaded: `fc` is not in an ImageNet
      # checkpoint. `_backbone` is the same module as `features` under a second
      # name, so its keys are aliases that load with `features.*` (a real gap shows
      # up under `features.*` too). Anything else missing or left over means the
      # checkpoint does not match this architecture, so fail instead of training
      # half-random weights.
      missing, unexpected = self.load_state_dict(state_dict, strict=False)
      missing = [k for k in missing if not k.startswith(("fc.", "_backbone."))]
      if missing or unexpected:
        raise RuntimeError(f"{pretrained} checkpoint does not match the model: missing {missing}, unexpected {unexpected}")

  @property
  def out_channels(self) -> int:
    """Channels of the feature map backbone() produces.

    Not inferable by scanning for the last nn.Conv2d: that is a dense layer's
    conv2, which emits growth_rate (32) channels, while the block output is the
    concatenation of every layer before it (1024 for densenet121).
    """
    return self._num_features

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
    return f'densenet{self.num_layers() + 2}_features'
