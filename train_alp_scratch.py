"""Train an ALP end to end from scratch, with only the two backbones frozen.

Everything that defines the tree -- both add-on stacks, both prototype layers,
the leaves and the modality weights -- starts fresh. The resnet34 and
GeneticCNN trunks are loaded from their classifier checkpoints.

**The trunks cannot stay frozen.** Measured: a prototype layer over a frozen
resnet34 caps at val_hard 0.195 and plateaus by epoch 6 (0.1816 -> 0.1953 from
epoch 6 to 24, NLL stuck at 3.48), against 0.7759 for the same tree with a
trainable trunk. The classifier trunk was trained for linear separability
through `fc`, not for cosine-prototype routing, and the fine-tuning ProtoTree
does to it is most of where its accuracy comes from. So the trunks are frozen
only for a short warm phase, exactly as the reference recipe does
(15 warm + 60 joint), and train thereafter.

Why this is not just another variant of train_alp.py. That driver fuses two
*already trained* ProtoTrees and freezes the image one, which is the paper's
recipe. Measured, it caps at 0.8515 balanced at t=0.9 however well the genetic
side is trained: with image routing fixed, the image nodes confine every
sample to a subtree before any genetic node is reached, and a subtree with L
leaves can emit at most L classes. Training the image prototypes as part of the
ALP removes that bound -- the image splits are no longer inherited from a tree
that was optimised for a different objective.

The threshold needs per-leaf accuracies from an image tree, and from scratch
there is none, so training runs in two phases:

  A. modality weights pinned to image, so the model *is* an image-only
     ProtoTree over a frozen trunk. Train it, then measure acc_l on val.
  B. apply the threshold to set the modality weights, then train both branches
     and (optionally) the weights jointly.

Usage: python train_alp_scratch.py --cfg setup/cfg/alp/alp_scratch_t09.yml
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from src.dataset import init_dataset
from src.model.alp import (MultiModalProtoTree, image_only_leaves,
                           initialize_modality_weights, leaf_accuracy)
from train_alp import balanced_accuracy, build_tree, evaluate, project_prototypes


def ortho(vectors):
  """Mean off-diagonal gram magnitude of the unit-normalised prototypes."""
  protos = F.normalize(vectors.reshape(vectors.shape[0], -1), p=2, dim=-1)
  gram = protos @ protos.t()
  gram = gram - torch.eye(gram.shape[0], device=gram.device)
  n = gram.shape[0]
  return torch.norm(gram, p=2) / (n * (n - 1))


def losses(alp, logits, info, y, coef, phase, image_coef=None):
  """The paper's terms. In phase A the genetic branch is inert -- sigma(m) = 0
  everywhere -- so its orthogonality and variability carry no gradient and are
  left out rather than computed and discarded."""
  similarity = info["similarity_score_to_each_prototype"]
  nll = F.nll_loss(logits, y)
  cluster = torch.mean(torch.max(similarity, dim=1)[0])
  total = nll + float(coef.get("cluster", 0.0)) * cluster
  parts = {"nll": float(nll), "cluster": float(cluster)}

  maps = info.get("activation_maps") or {}
  if phase == "A":
    # Phase A *is* an image ProtoTree, so it takes the image tree's own
    # coefficients. Using the genetic tree's (variability 0.1 against 0.414)
    # left it at 0.7550 where that tree reaches 0.7759 -- the same mismatch
    # that cost it accuracy through the learning rates.
    ic = image_coef or coef
    total = total + float(ic.get("orthogonality_image", ic.get("orthogonality", 0.0))) * ortho(
        alp.img_tree.prototype_vectors)
    if "img" in maps:
      total = total + float(ic.get("variability", 0.0)) * alp.variability_loss(maps["img"])
  else:
    total = total + float(coef.get("orthogonality", 0.0)) * ortho(
        alp.gen_tree.prototype_vectors)
    total = total + float(coef.get("orthogonality_image", 0.0)) * ortho(
        alp.img_tree.prototype_vectors)
    if "gen" in maps:
      total = total + float(coef.get("variability", 0.0)) * alp.variability_loss(maps["gen"])
    routing = alp.modality_polarization_loss()
    total = total + float(coef.get("routing", 0.0)) * routing
    parts["routing"] = float(routing)
  return total, parts


def run_phase(alp, name, epochs, opt, loaders, device, num_classes, coef,
              base_key, other_key, savedir, history, frozen_trunks=True,
              image_coef=None):
  """One training phase. Leaves are fitted by the derivative-free update in
  every phase, as in a normal ProtoTree."""
  for epoch in range(epochs):
    alp.train()
    if frozen_trunks:
      # requires_grad=False does not stop BatchNorm updating its buffers, so a
      # frozen trunk has to be put in eval mode as well.
      alp.img_tree.backbone.eval()
      alp.gen_tree.backbone.eval()
    old_leaf_dist = alp.img_tree.leaf_distribution_snapshot()
    num_batches = len(loaders["train"])
    started = time.time()
    running = {"total": 0.0, "nll": 0.0}

    for batch in tqdm(loaders["train"], desc=f"{name} epoch {epoch}", leave=False):
      base, other = batch[base_key].to(device), batch[other_key].to(device)
      y = batch["y"].to(device)
      logits, info = alp(base, other, want_maps=True)
      total, parts = losses(alp, logits, info, y, coef, name, image_coef)
      opt.zero_grad()
      total.backward()
      opt.step()
      with torch.no_grad():
        alp.img_tree.batch_derivative_free_update(info, y, num_batches, old_leaf_dist)
      running["total"] += float(total)
      running["nll"] += parts["nll"]

    m = evaluate(alp, loaders["val"], device, num_classes, "val", base_key, other_key)
    m.update({k: v / num_batches for k, v in running.items()})
    m["phase"] = name
    m["genetic_node_fraction"] = alp.genetic_node_fraction()
    m["time"] = time.time() - started
    history.append(m)
    print(f"[{name}] epoch {epoch:3d}  val_hard {m['hard_balanced_accuracy']:.4f}  "
          f"val_soft {m['balanced_accuracy']:.4f}  nll {m['nll']:.3f}  "
          f"success {m['success_rate']*100:.1f}%  "
          f"gen_nodes {m['genetic_node_fraction']*100:.1f}%  {m['time']:.0f}s",
          flush=True)
    json.dump(history, open(os.path.join(savedir, "history.json"), "w"), indent=1)
    torch.save(alp.state_dict(), os.path.join(savedir, "model.pt"))


def main():
  parser = argparse.ArgumentParser(description="Train an ALP from scratch")
  parser.add_argument("--cfg", required=True)
  args = parser.parse_args()
  cfg = yaml.safe_load(open(args.cfg))

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  torch.manual_seed(cfg.get("seed", 0))
  savedir = os.path.join("saved", cfg["name"])
  os.makedirs(savedir, exist_ok=True)
  yaml.safe_dump(cfg, open(os.path.join(savedir, "cfg.yml"), "w"), sort_keys=False)

  # Both branches fresh; random_init keeps only the trunk from the cfg's
  # backbone_checkpoint, which is the classifier these trees were built on.
  img_spec = {**cfg["image_tree"], "random_init": True}
  gen_spec = {**cfg["genetic_tree"], "random_init": True}
  img_tree, img_cfg = build_tree(img_spec)
  gen_tree, _ = build_tree(gen_spec)
  alp = MultiModalProtoTree(img_tree, gen_tree).to(device)
  base_key, other_key = "x", "gen"

  for trunk in (alp.img_tree.backbone, alp.gen_tree.backbone):
    for p in trunk.parameters():
      p.requires_grad = False
  trainable = [p for p in alp.parameters() if p.requires_grad]
  print(f"trainable: {len(trainable)} tensors, "
        f"{sum(p.numel() for p in trainable)/1e6:.2f}M params (both trunks frozen)")

  dataset_cfg = dict(img_cfg["run"]["dataset"])
  dataset_cfg.pop("modality", None)
  dataset_cfg.update(cfg.get("dataset_override", {}))
  if cfg.get("gen_augmentation"):
    dataset_cfg["augmentation"] = {**dataset_cfg.get("augmentation", {}),
                                   **cfg["gen_augmentation"]}
  splits, collate = init_dataset(dataset_cfg)
  loaders = {name: torch.utils.data.DataLoader(
      splits[name], collate_fn=collate, shuffle=(name == "train"),
      **{k: v for k, v in dataset_cfg[name].items()
         if k in ("batch_size", "num_workers", "pin_memory", "persistent_workers")})
      for name in ("train", "val", "test")}
  num_classes = alp.num_classes
  coef = cfg["loss"]
  tau = float(cfg.get("tau", 3.0))
  history = []

  # -- phase A: image only -----------------------------------------------
  # sigma(-20) is within 2e-9 of 0, so the combined similarity is exactly the
  # image one and this trains a plain ProtoTree over a frozen trunk.
  with torch.no_grad():
    alp.modality_weights.fill_(-20.0)
  alp.modality_weights.requires_grad_(False)
  # Each branch gets the rates its own tree was trained with, and the image
  # branch steps from warm to joint between the phases -- phase A *is* a warm
  # phase (frozen trunk, fresh prototypes), and the image tree's warm prototype
  # rate is 0.0101 against the genetic tree's 0.00336. Using the genetic rates
  # for phase A left it at 0.186 by epoch 14, where a normal image ProtoTree is
  # past 0.5 by epoch 10.
  lr = cfg["lr"]
  ilr_warm, ilr_joint = cfg["image_lr_warm"], cfg["image_lr_joint"]
  image_coef = cfg.get("image_loss")
  image_wd = float(cfg.get("image_weight_decay", cfg.get("weight_decay", 0.0)))
  opt_a = torch.optim.AdamW([
      {"params": alp.img_tree.add_on_layers.parameters(), "lr": float(ilr_warm["addon"])},
      {"params": [alp.img_tree.prototype_vectors], "lr": float(ilr_warm["prototype"])},
  ], weight_decay=image_wd)
  # freeze_backbones: true keeps both trunks frozen for the whole run. That is
  # the literal "load and freeze" setup; it caps the image branch at ~0.195,
  # for the reason in the module docstring. false runs the reference schedule:
  # frozen for warm_epochs, training thereafter.
  freeze_all = bool(cfg.get("freeze_backbones", False))
  warm = int(cfg["image_epochs"]) if freeze_all else int(cfg.get("warm_epochs", 0))
  print(f"\n=== phase A warm: image branch, trunk frozen, {warm} epochs ===")
  run_phase(alp, "A", warm, opt_a, loaders, device, num_classes, coef,
            base_key, other_key, savedir, history, frozen_trunks=True,
            image_coef=image_coef)

  if not freeze_all:
    # Release the image trunk for the rest of phase A -- where the image
    # branch's accuracy actually comes from.
    for prm in alp.img_tree.backbone.parameters():
      prm.requires_grad = True
    opt_a2 = torch.optim.AdamW([
        {"params": alp.img_tree.backbone.parameters(), "lr": float(cfg["backbone_lr"])},
        {"params": alp.img_tree.add_on_layers.parameters(), "lr": float(ilr_joint["addon"])},
        {"params": [alp.img_tree.prototype_vectors], "lr": float(ilr_joint["prototype"])},
    ], weight_decay=image_wd)
    rest = int(cfg["image_epochs"]) - warm
    print(f"\n=== phase A joint: image branch, trunk training, {rest} epochs ===")
    run_phase(alp, "A", rest, opt_a2, loaders, device, num_classes, coef,
              base_key, other_key, savedir, history, frozen_trunks=False,
              image_coef=image_coef)

  # -- threshold ----------------------------------------------------------
  print("\nmeasuring acc_l from the trained image branch (val)...")
  stats = leaf_accuracy(alp.img_tree, loaders["val"], device, key=base_key,
                        metric=cfg.get("leaf_accuracy_metric", "plain"))
  threshold = float(cfg["modality_threshold"])
  summary = initialize_modality_weights(alp, stats, threshold, tau)
  print(f"  t={threshold}: {summary['image_nodes']} image nodes, "
        f"{summary['genetic_nodes']} genetic; all-image paths cover "
        f"{summary['all_image_path_fraction']*100:.2f}% of samples")

  # -- phase B: both branches ---------------------------------------------
  if not cfg.get("freeze_modality", True):
    alp.modality_weights.requires_grad_(True)
  if not freeze_all:
    for prm in alp.gen_tree.backbone.parameters():
      prm.requires_grad = True
  groups = []
  if not freeze_all:
    groups += [
        {"params": alp.img_tree.backbone.parameters(), "lr": float(cfg["backbone_lr"])},
        {"params": alp.gen_tree.backbone.parameters(), "lr": float(cfg["backbone_lr"])},
    ]
  groups += [
      {"params": alp.img_tree.add_on_layers.parameters(), "lr": float(ilr_joint["addon"])},
      {"params": [alp.img_tree.prototype_vectors], "lr": float(ilr_joint["prototype"])},
      {"params": alp.gen_tree.add_on_layers.parameters(), "lr": float(lr["addon"])},
      {"params": [alp.gen_tree.prototype_vectors], "lr": float(lr["prototype"])},
  ]
  if alp.modality_weights.requires_grad:
    groups.append({"params": [alp.modality_weights], "lr": float(lr["modality"])})
  opt_b = torch.optim.AdamW(groups, weight_decay=float(cfg.get("weight_decay", 0.0)))
  print(f"\n=== phase B: both branches, {cfg['joint_epochs']} epochs "
        f"(modality weights {'trainable' if alp.modality_weights.requires_grad else 'frozen'}) ===")
  run_phase(alp, "B", int(cfg["joint_epochs"]), opt_b, loaders, device,
            num_classes, coef, base_key, other_key, savedir, history,
            frozen_trunks=freeze_all)

  # -- finish --------------------------------------------------------------
  alp.clip_modality_weights()
  final = {"val": evaluate(alp, loaders["val"], device, num_classes, "val",
                           base_key, other_key),
           "test": evaluate(alp, loaders["test"], device, num_classes, "test",
                            base_key, other_key),
           "genetic_node_fraction": alp.genetic_node_fraction(),
           "image_only_leaves": len(image_only_leaves(alp))}
  print(json.dumps(final, indent=1))
  json.dump(final, open(os.path.join(savedir, "final.json"), "w"), indent=1)
  torch.save(alp.state_dict(), os.path.join(savedir, "model.pt"))

  if cfg.get("project", True):
    print("\nprojecting both branches' prototypes onto real patches...")
    project_prototypes(alp.img_tree, loaders["train"], device, base_key)
    project_prototypes(alp.gen_tree, loaders["train"], device, other_key)
    final["projected"] = {
        "val": evaluate(alp, loaders["val"], device, num_classes, "val",
                        base_key, other_key),
        "test": evaluate(alp, loaders["test"], device, num_classes, "test",
                         base_key, other_key)}
    print(json.dumps(final["projected"], indent=1))
    json.dump(final, open(os.path.join(savedir, "final.json"), "w"), indent=1)
    torch.save(alp.state_dict(), os.path.join(savedir, "model_projected.pt"))


if __name__ == "__main__":
  main()
