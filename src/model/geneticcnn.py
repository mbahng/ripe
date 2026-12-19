import torch
import torch.nn as nn
import torch.nn.functional as F 

class GeneticCNN2D(nn.Module):
  """
  Takes a (4, length) tensor and returns a (class_count,) tensor.
  Layers were chosen arbitrarily, and should be optimized. I have no idea what I'm doing.
  """

  def __init__(self, length=720, class_count=40, include_connected_layer=False):
    super().__init__()
    
    self.length = length
    self.class_count = class_count
    self.include_connected_layer = include_connected_layer
    
    self.conv1 = nn.Conv2d(4, 16, kernel_size=(1,3), padding=(0,1))
    self.conv2 = nn.Conv2d(16, 32, kernel_size=(1,3), padding=(0,1))
    self.conv3 = nn.Conv2d(32, 64, kernel_size=(1,3), padding=(0,1))
    self.pool = nn.MaxPool2d(kernel_size=(1,2), stride=2)
    self.pool3 = nn.MaxPool2d(kernel_size=(1,3), stride=3)

    if include_connected_layer:
      self.fc1 = nn.Linear(64 * (length // 18), class_count)

  @property
  def out_channels(self) -> int:
    """Channels of the feature map forward() returns when there is no head.

    Deliberately a property and not a buffer or submodule, so adding it does not
    change state_dict and checkpoints written before it still load. ProtoTree and
    ProtoPNet read this to size their add-on layers; see the note in
    ProtoPNet.__init__ on why a last-Conv2d scan is not used.
    """
    return 64

  def conv_info(self):
    """Kernel sizes, strides and paddings along the sequence axis, in order.

    ProtoPNet needs these to map a latent position back to the span of input it
    sees; ProtoTree does not, which is why this was never required before. The
    DNA "image" is (4, 1, L), so only the width axis moves -- every entry is the
    width component of the corresponding 2D op. forward() applies
    conv1 -> pool3 -> conv2 -> pool3 -> conv3 -> pool, and the receptive-field
    walk needs each of those six, not just the convolutions.
    """
    #        conv1 pool3 conv2 pool3 conv3 pool
    sizes   = [3,    3,    3,    3,    3,    2]
    strides = [1,    3,    1,    3,    1,    2]
    pads    = [1,    0,    1,    0,    1,    0]
    return sizes, strides, pads

  def num_layers(self):
    return 3

  def forward(self, x):
    x = self.pool3(F.relu(self.conv1(x)))
    x = self.pool3(F.relu(self.conv2(x)))
    x = self.pool(self.conv3(x))

    if hasattr(self, 'fc1'):
      x = torch.flatten(x, 1)
      x = self.fc1(x)
    return x


