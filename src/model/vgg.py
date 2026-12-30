"""VGG trunks, in the shape the rest of this repo expects of a backbone.

Ported from ../protopnext-image-genetic/protopnet/pretrained/vgg_features.py and
fitted to the ResNet interface in resnet.py: a `_backbone` Sequential reachable
through backbone(), an optional `fc` head so the same class serves both as a
plain classifier and as a ProtoPNet/ProtoTree trunk, and conv_info() for the
receptive-field arithmetic prototype visualization needs.

The submodule is named `features` so torchvision's published state dicts load by
key without renaming; `classifier.*` is dropped, exactly as `fc.*` is dropped
from a resnet checkpoint.
"""
import torch.nn as nn
import torch.utils.model_zoo as model_zoo

model_urls = {
    'vgg11': 'https://download.pytorch.org/models/vgg11-bbd30ac9.pth',
    'vgg13': 'https://download.pytorch.org/models/vgg13-c768596a.pth',
    'vgg16': 'https://download.pytorch.org/models/vgg16-397923af.pth',
    'vgg19': 'https://download.pytorch.org/models/vgg19-dcbb9e9d.pth',
    'vgg11_bn': 'https://download.pytorch.org/models/vgg11_bn-6002323d.pth',
    'vgg13_bn': 'https://download.pytorch.org/models/vgg13_bn-abd245e5.pth',
    'vgg16_bn': 'https://download.pytorch.org/models/vgg16_bn-6c64b313.pth',
    'vgg19_bn': 'https://download.pytorch.org/models/vgg19_bn-c79401a0.pth',
}

model_dir = './src/model/pretrained'

# 'M' is a 2x2/2 max pool. A: vgg11, B: vgg13, D: vgg16, E: vgg19.
cfgs = {
    'A': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'B': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'D': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M',
          512, 512, 512, 'M'],
    'E': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M',
          512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}


class VGG(nn.Module):
  """The convolutional part of VGG; the 4096-wide classifier is replaced by `fc`.

  final_maxpool=False drops the last pool, giving a 14x14 feature map instead of
  7x7. That is the finer prototype grid the original ProtoPNet used for VGG, but
  it quadruples the prototype-matching cost, so it is off by default and the 7x7
  output lines up with every resnet in this repo.
  """

  def __init__(self, cfg_type: str, batch_norm: bool = False, num_classes: int = 0,
               pretrained: str = "", final_maxpool: bool = True):
    super(VGG, self).__init__()

    self.cfg_type = cfg_type
    self.batch_norm = batch_norm
    self.kernel_sizes = []
    self.strides = []
    self.paddings = []
    self.n_layers = 0

    self.features = self._make_layers(cfgs[cfg_type], batch_norm, final_maxpool)
    self._backbone = self.features

    for m in self.modules():
      if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
          nn.init.constant_(m.bias, 0)
      elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

    self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
    self.fc = nn.Linear(512, num_classes) if num_classes > 0 else None

    if pretrained:
      weights = model_zoo.load_url(model_urls[pretrained], model_dir=model_dir)
      # The ImageNet head is three 4096-wide Linears; nothing here can use it.
      weights = {k: v for k, v in weights.items() if not k.startswith('classifier')}
      # strict=False only lets the head stay unloaded: `fc` is not in an ImageNet
      # checkpoint. `_backbone` is the same module as `features` under a second
      # name, so its keys are aliases that load with `features.*` (a real gap shows
      # up under `features.*` too). Anything else missing or left over means the
      # checkpoint does not match this architecture, so fail instead of training
      # half-random weights.
      missing, unexpected = self.load_state_dict(weights, strict=False)
      missing = [k for k in missing if not k.startswith(("fc.", "_backbone."))]
      if missing or unexpected:
        raise RuntimeError(f"{pretrained} checkpoint does not match the model: missing {missing}, unexpected {unexpected}")

  def _make_layers(self, cfg, batch_norm, final_maxpool):
    layers = []
    in_channels = 3
    for i, v in enumerate(cfg):
      if v == 'M':
        if i == len(cfg) - 1 and not final_maxpool:
          continue
        layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        self.kernel_sizes.append(2)
        self.strides.append(2)
        self.paddings.append(0)
      else:
        conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
        layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)] if batch_norm \
            else [conv2d, nn.ReLU(inplace=True)]
        self.n_layers += 1
        self.kernel_sizes.append(3)
        self.strides.append(1)
        self.paddings.append(1)
        in_channels = v
    return nn.Sequential(*layers)

  @property
  def out_channels(self) -> int:
    """Channels of the feature map backbone() produces. Every VGG config ends at 512."""
    return 512

  def backbone(self) -> nn.Module:
    """Feature extractor; outputs (B, 512, 7, 7) for (B, 3, 224, 224) input."""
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
    """Conv layers only, matching ResNet.num_layers()."""
    return self.n_layers

  def __repr__(self):
    return f'vgg{self.num_layers() + 3}{"_bn" if self.batch_norm else ""}_features'
