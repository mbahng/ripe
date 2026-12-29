import torch
from .mlp import * 
from .cnn import * 
from .resnet import *
from .vgg import *
from .densenet import *
from .convnext import *
from .protopnet import *
from .tesnet import *
from .deformable import *
from .prototree import *
from .geneticcnn import *
from torch.nn import Module
from copy import deepcopy

def init_model(cfg_model: dict) -> Module: 
  """
  Returns the model from the config. 
  """
  args = deepcopy(cfg_model)
  name = args.pop("name")
  ckpt_path = args.pop("checkpoint", None) 
  match name: 
    case "mlp": 
      print("Loading Model: MLP")
      model = MLP(**args)
    case "cnn": 
      print("Loading Model: CNN")
      model = CNN(**args)
    case "resnet18": 
      print("Loading Model: Resnet 18") 
      model = ResNet(block=BasicBlock, layers=[2, 2, 2, 2], pretrained="resnet18", **args)
    case "resnet34": 
      print("Loading Model: Resnet 34") 
      model = ResNet(block=BasicBlock, layers=[3, 4, 6, 3], pretrained="resnet34", **args)
    case "resnet50[pretraining=inaturalist]": 
      print("Loading Model: Resnet 50 [pretraining=inaturalist]") 
      model = ResNet(block=Bottleneck, layers=[3, 4, 6, 3], pretrained="resnet50[pretraining=inaturalist]", **args)
    case "resnet50": 
      print("Loading Model: Resnet 50") 
      model = ResNet(block=Bottleneck, layers=[3, 4, 6, 3], pretrained="resnet50", **args)
    case "resnet101": 
      print("Loading Model: Resnet 101") 
      model = ResNet(block=Bottleneck, layers=[3, 4, 23, 3], pretrained="resnet101", **args)
    case "resnet152": 
      print("Loading Model: Resnet 152") 
      model = ResNet(block=Bottleneck, layers=[3, 8, 36, 3], pretrained="resnet152", **args)
    case "vgg13_bn" | "vgg16_bn" | "vgg19_bn" | "vgg11_bn" | \
         "vgg11" | "vgg13" | "vgg16" | "vgg19":
      print(f"Loading Model: {name.upper()}")
      # cfgs A/B/D/E are vgg11/13/16/19; the _bn suffix only toggles batch norm.
      cfg_type = {"11": "A", "13": "B", "16": "D", "19": "E"}[name[3:5]]
      model = VGG(cfg_type=cfg_type, batch_norm=name.endswith("_bn"),
                  pretrained=name, **args)
    case "densenet121" | "densenet161" | "densenet169" | "densenet201":
      print(f"Loading Model: DenseNet {name[8:]}")
      growth_rate, block_config, num_init_features = densenet_cfgs[name]
      model = DenseNet(growth_rate=growth_rate, block_config=block_config,
                       num_init_features=num_init_features, pretrained=name, **args)
    case "convnext_tiny" | "convnext_small" | "convnext_base":
      print(f"Loading Model: ConvNeXt {name[9:]}")
      model = ConvNeXt(variant=name, **args)
    case "protopnet": 
      print("Loading Model: ProtoPNet")
      model = ProtoPNet(**args)
    case "tesnet":
      print("Loading Model: TesNet")
      model = TesNet(**args)
    case "deformable_protopnet":
      print("Loading Model: Deformable ProtoPNet")
      model = DeformableProtoPNet(**args)
    case "geneticcnn": 
      print("Loading Model: Genetic CNN")
      model = GeneticCNN2D(**args)
    case "prototree": 
      print("Loading Model: ProtoTree")
      model = ProtoTree(**args)
    case _: 
      raise Exception("Model not defined")

  if ckpt_path: 
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))

  return model

