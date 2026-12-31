import torch.optim as optim 
import torch.nn as nn
import torch
from .scheduler import *

def init_optimizer(cfg_optim: dict, model: nn.Module): 
  if "all" in cfg_optim:
    spec = cfg_optim["all"]
    match spec["name"]: 
      case "sgd": 
        optimizer = optim.SGD(
            params=model.parameters(), 
            lr=float(spec["lr"]), 
            momentum=float(spec["momentum"]), 
            weight_decay=float(spec["weight_decay"]))
      case "adam": 
        optimizer = optim.Adam(
            params=model.parameters(), 
            lr=float(spec["lr"]), 
            betas=spec["betas"],
            weight_decay=float(spec["weight_decay"])) 
      case _: 
        raise Exception("Optimizer not defined")

    if ckpt_path := spec["checkpoint"]: 
      optimizer.load_state_dict(torch.load(ckpt_path))
    return optimizer

  # The staged models (ProtoPNet, ProtoTree) train in three stages, each with its own
  # optimizer over a different part of the model: warm (add-on layers and prototypes, trunk
  # frozen), joint (everything but the last layer) and last_layer. ProtoTree has no last
  # layer; its leaf distributions stand in for one.
  def adam(groups):
    return torch.optim.Adam(groups)
  def decay(block):
    return float(block["weight_decay"])

  for stage in ("warm", "joint", "last_layer"):
    if cfg_optim[stage]["name"] != "adam":
      raise Exception("Optimizer not defined")

  warm, joint, last = cfg_optim["warm"], cfg_optim["joint"], cfg_optim["last_layer"]
  warm_optimizer = adam([
    {'params': model.add_on_layers.parameters(), 'lr': float(warm["addon"]["lr"]), 'weight_decay': decay(warm["addon"])},
    {'params': model.prototype_vectors, 'lr': float(warm["prototype"]["lr"])},
  ])
  joint_optimizer = adam([
    {'params': model.backbone.parameters(), 'lr': float(joint["backbone"]["lr"]), 'weight_decay': decay(joint["backbone"])},
    {'params': model.add_on_layers.parameters(), 'lr': float(joint["addon"]["lr"]), 'weight_decay': decay(joint["addon"])},
    {'params': model.prototype_vectors, 'lr': float(joint["prototype"]["lr"])},
  ])
  last_layer_params = (list(model.last_layer.parameters()) if hasattr(model, "last_layer")
                       else [leaf._dist_params for leaf in sorted(model.leaves, key=lambda n: n.index)])
  last_layer_optimizer = adam([{'params': last_layer_params, 'lr': float(last["lr"])}])

  # each stage restores its own file, so a resumed run has the moments it stopped with
  for optimizer, spec in ((warm_optimizer, warm), (joint_optimizer, joint), (last_layer_optimizer, last)):
    if ckpt_path := spec["checkpoint"]:
      optimizer.load_state_dict(torch.load(ckpt_path))

  return warm_optimizer, joint_optimizer, last_layer_optimizer
