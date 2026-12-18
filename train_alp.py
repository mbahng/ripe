"""Train an ALP -- a multimodal ProtoTree -- from a trained image tree and a trained
genetic tree.

This is a driver rather than a Trainer subclass because ALP takes two inputs per
sample, while every trainer in src/trainer assumes one. Eighteen cluster sweeps
are running against ProtoTreeTrainer, so it is left alone.

The recipe follows the method description:

  1. load the image ProtoTree and the genetic ProtoTree, which must share depth
     and class count;
  2. measure each leaf's accuracy under a hard traversal of the *image* tree;
  3. set every node on a path to a leaf above the threshold to image, the rest to
     genetic (threshold defaults to the genetic tree's own accuracy, so an image
     path is kept only when it already does at least as well as going genetic);
  4. seed each leaf from whichever modality its path ends up using;
  5. freeze the image trunk, add-on layers and prototypes, and train the genetic
     side plus the modality weights;
  6. clip the modality weights so every node commits to one modality.

Usage: python train_alp.py --cfg setup/cfg/alp/alp_bioscan1m.yml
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
from src.model.alp import (DepthWeightedModalityCost, MultiModalProtoTree,
                           initialize_leaf_distributions, initialize_modality_weights,
                           leaf_accuracy, leaf_paths, image_only_leaves)
from src.model.prototree import ProtoTree


def balanced_accuracy(predictions, targets, num_classes):
  """Mean per-class recall, over the classes actually present in targets."""
  correct = torch.zeros(num_classes, device=targets.device)
  total = torch.zeros(num_classes, device=targets.device)
  total.index_add_(0, targets, torch.ones_like(targets, dtype=torch.float))
  correct.index_add_(0, targets, (predictions == targets).float())
  seen = total > 0
  return float((correct[seen] / total[seen]).mean())


def build_tree(spec):
  """Construct a ProtoTree from a saved run's cfg and load its weights.

  With random_init, the prototypes and add-on layers are left at their fresh
  initialisation and only the trunk is loaded, from the cfg's own
  backbone_checkpoint. That is exactly how the standalone tree was built before
  it was trained, so it is a genuine restart of the prototype layer rather than
  a restart of everything.

  The motivation is that a *trained* branch's prototypes are specialised to the
  splits they made in their own tree. Dropped into the fused tree, node n is
  asked to make a different split -- the samples reaching it have been routed
  by image nodes above -- so a trained prototype starts anchored to the wrong
  job, and the question is whether it can move or only drag.
  """
  cfg = yaml.safe_load(open(spec["config"]))
  strip = {"name", "checkpoint"}
  if not spec.get("random_init"):
    strip.add("backbone_checkpoint")
  model_cfg = {k: v for k, v in cfg["run"]["model"].items() if k not in strip}
  # Architecture overrides are only safe on a randomly initialised branch --
  # changing k_for_topk, proto_channels or add-on depth under a trained
  # checkpoint would either fail to load or silently change what the saved
  # prototypes mean.
  if spec.get("model_override"):
    if not spec.get("random_init"):
      raise ValueError("model_override requires random_init: the saved weights "
                       "were trained under the original architecture")
    model_cfg.update(spec["model_override"])
    print(f"  model override: {spec['model_override']}")
  tree = ProtoTree(**model_cfg)
  if spec.get("random_init"):
    print(f"  fresh prototypes + add-on layers; trunk only from "
          f"{cfg['run']['model'].get('backbone_checkpoint') or 'scratch'}")
    return tree, cfg
  state = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
  tree.load_state_dict(state, strict=True)
  return tree, cfg


@torch.no_grad()
def evaluate(alp, loader, device, num_classes, desc, base_key="x", other_key="gen"):
  """Hard-routed and soft balanced accuracy over a split, plus success rate.

  success_rate is the paper's headline number: the fraction of samples whose
  hard-routed path never touches a genetic node, i.e. that were classified from
  the image alone. It rides along on the same forward pass as the accuracies,
  since the hard-routed leaf is already computed for the predictions.
  """
  alp.eval()
  free_leaves = image_only_leaves(alp)
  hard_pred, soft_pred, ys = [], [], []
  free = total = 0
  for batch in tqdm(loader, desc=desc, leave=False):
    base, other, y = (batch[base_key].to(device), batch[other_key].to(device),
                      batch["y"].to(device))
    logits, info = alp(base, other)
    soft_pred.append(logits.argmax(1))
    leaves = alp.img_tree.hard_routing_leaves(info)
    hard_pred.append(alp.img_tree.hard_routing_predictions(info))
    free += int(sum((leaves == l).sum() for l in free_leaves)) if free_leaves else 0
    total += y.shape[0]
    ys.append(y)
  hard_pred, soft_pred, ys = torch.cat(hard_pred), torch.cat(soft_pred), torch.cat(ys)
  return {"balanced_accuracy": balanced_accuracy(soft_pred, ys, num_classes),
          "hard_balanced_accuracy": balanced_accuracy(hard_pred, ys, num_classes),
          "success_rate": free / max(1, total)}


@torch.no_grad()
def project_prototypes(tree, loader, device, key, desc="push"):
  """Pin every prototype of one branch to the latent patch that activates it most.

  The paper performs prototype projection at the end of training; this is that
  step for the branch ALP actually trains. Only that branch needs it -- the
  frozen branch's prototypes never moved from the checkpoint.

  Unlike ProtoPNet there is no class restriction: a tree prototype belongs to a
  branch, not a class, so it takes the strongest patch anywhere in the set.
  Projection happens in place and is destructive, so the caller should evaluate
  before and after to see how much accuracy survives being pinned to real data.
  """
  tree.eval()
  n = tree.prototype_vectors.shape[0]
  best_act = torch.full((n,), -float("inf"), device=device)
  best_patch = torch.zeros(n, tree.prototype_vectors.shape[1], device=device)
  ids = torch.arange(n, device=device)

  for batch in tqdm(loader, desc=desc, leave=False):
    features, activations = tree.push_forward(batch[key].to(device))
    per_image_max, per_image_patch = activations.flatten(2).max(dim=2)   # (B, P)
    batch_max, batch_img = per_image_max.max(dim=0)                      # (P,)
    improved = batch_max > best_act
    if not improved.any():
      continue
    patch_index = per_image_patch[batch_img, ids]
    patches = features.flatten(2)[batch_img, :, patch_index]             # (P, D)
    best_patch = torch.where(improved[:, None], patches, best_patch)
    best_act = torch.where(improved, batch_max, best_act)

  tree.prototype_vectors.data.copy_(best_patch.reshape(tree.prototype_vectors.shape))


def main():
  parser = argparse.ArgumentParser(description="Train a multimodal (ALP) ProtoTree")
  parser.add_argument("--cfg", required=True)
  args = parser.parse_args()
  cfg = yaml.safe_load(open(args.cfg))

  device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("n_gpus", 1) else "cpu")
  torch.manual_seed(cfg.get("seed", 0))

  savedir = os.path.join("saved", cfg["name"])
  os.makedirs(savedir, exist_ok=True)
  # The configs are generated per t value and not all kept, so a run directory
  # that does not carry its own config is not reproducible from itself.
  yaml.safe_dump(cfg, open(os.path.join(savedir, "cfg.yml"), "w"), sort_keys=False)

  img_tree, img_cfg = build_tree(cfg["image_tree"])
  gen_tree, _ = build_tree(cfg["genetic_tree"])
  print(f"image tree: depth {img_tree.tree_depth}, {len(img_tree.branches)} branches, "
        f"{img_tree.num_classes} classes")
  print(f"genetic tree: depth {gen_tree.tree_depth}, {len(gen_tree.branches)} branches")

  # Which tree supplies the topology. MultiModalProtoTree routes its first
  # argument through img_tree, so swapping the trees in the config is not
  # enough -- the batch tensors have to follow. base_modality: genetic fuses on
  # the genetic tree's structure (0.9029) instead of the image tree's (0.7777)
  # and substitutes image where image suffices; sigma(m) then weights image.
  base_modality = cfg.get("base_modality", "image")
  base_key, other_key = (("x", "gen") if base_modality == "image" else ("gen", "x"))
  print(f"base modality: {base_modality} (topology tree reads batch['{base_key}'])")

  alp = MultiModalProtoTree(img_tree, gen_tree).to(device)

  # The dataset runs in *image* mode: its batches carry the paired barcode under
  # "gen" alongside the image, which is exactly the pair ALP consumes.
  dataset_cfg = dict(img_cfg["run"]["dataset"])
  dataset_cfg.pop("modality", None)
  dataset_cfg.update(cfg.get("dataset_override", {}))
  # Merge rather than replace: dataset_override would swap out the whole
  # augmentation dict and silently drop the image transforms the backbone was
  # trained under.
  if cfg.get("gen_augmentation"):
    dataset_cfg["augmentation"] = {**dataset_cfg.get("augmentation", {}),
                                   **cfg["gen_augmentation"]}
    print(f"genetic augmentation: {cfg['gen_augmentation']}")
  splits, collate = init_dataset(dataset_cfg)
  loaders = {
      name: torch.utils.data.DataLoader(
          splits[name], collate_fn=collate, shuffle=(name == "train"),
          **{k: v for k, v in dataset_cfg[name].items()
             if k in ("batch_size", "num_workers", "pin_memory", "persistent_workers")})
      for name in ("train", "val", "test")}
  num_classes = alp.num_classes

  # -- initialisation --------------------------------------------------------
  # The validation split, not train, matching the reference's use of val_loader.
  # The image tree was fitted on train and scores 0.997 there against 0.777 on
  # val, so thresholding on train accuracy would mark almost every path "good
  # enough for image" and leave the genetic modality nothing to do.
  init_split = cfg.get("init_split", "val")
  print(f"\nmeasuring image-tree leaf accuracy (hard traversal, {init_split} split)...")
  # "plain" is the method as written: acc_l is plain per-leaf accuracy compared
  # against t. "balanced" measures acc_l the way the reported metric works --
  # mean per-class recall at the leaf -- which is far stricter and keeps only
  # near-pure leaves. Same t, a definition consistent with what we score.
  leaf_metric = cfg.get("leaf_accuracy_metric", "plain")
  stats = leaf_accuracy(img_tree.to(device), loaders[init_split], device,
                        max_batches=cfg.get("init_batches"), key=base_key,
                        metric=leaf_metric)
  if leaf_metric != "plain":
    print(f"  acc_l measured as {leaf_metric} per-leaf accuracy")
  # keep_top_leaves: hand image only the K best leaves, ranked by acc_l, rather
  # than every leaf clearing a threshold. Needed because balanced acc_l is
  # degenerate -- 1.0 on a pure leaf and under 0.5 on any mixed one -- so no
  # threshold can select a subset of the pure ones. Fewer image leaves means
  # more genetic routing: higher accuracy, lower success rate. The frontier is
  # in CLAUDE.md; 97 leaves gives 15.9% success, 50 gives 9.4%, 35 gives 6.4%.
  # Rewritten as (total, total) / (0, total) so the caller's correct/total
  # comparison against any threshold in (0, 1) selects exactly those K.
  top_k = cfg.get("keep_top_leaves")
  if top_k:
    ranked = sorted((k for k, (_, t) in stats.items() if t > 0),
                    key=lambda k: -(stats[k][0] / stats[k][1]))
    keep = set(ranked[:int(top_k)])
    for k, (_, t) in stats.items():
      stats[k] = [t if k in keep else 0, t]
    print(f"  keeping the top {int(top_k)} leaves by acc_l of {len(ranked)} reached")

  reached = sum(1 for _, t in stats.values() if t > 0)
  overall = sum(c for c, _ in stats.values()) / max(1, sum(t for _, t in stats.values()))
  print(f"  {reached}/{len(stats)} leaves reached; image tree {init_split} accuracy {overall:.4f}")

  threshold = cfg.get("modality_threshold")
  if threshold is None:
    # The method's natural choice: keep an image path only if it is already at
    # least as accurate as the genetic tree would be.
    gen_metrics = evaluate_unimodal(gen_tree.to(device), loaders["val"], device,
                                    num_classes, "gen tree val")
    threshold = gen_metrics["hard_balanced_accuracy"]
    print(f"  threshold = genetic tree hard val balanced accuracy = {threshold:.4f}")
  else:
    print(f"  threshold = {threshold:.4f} (configured)")

  tau = float(cfg.get("tau", 10.0))
  summary = initialize_modality_weights(alp, stats, threshold, tau)
  # Seeding a leaf from the genetic tree only means something if that tree was
  # trained; a fresh one's leaves are all zeros, so copying them would discard
  # the image tree's leaf for no gain. The derivative-free update refits them
  # from the data either way.
  seed_leaves = cfg.get("seed_leaves", not cfg["genetic_tree"].get("random_init"))
  swapped = initialize_leaf_distributions(alp, stats, threshold) if seed_leaves else 0
  if not seed_leaves:
    print("  leaf seeding skipped (genetic tree is randomly initialised)")
  print(f"  {summary['high_accuracy_leaves']} leaves above threshold -> "
        f"{summary['image_nodes']} image nodes, {summary['genetic_nodes']} genetic nodes")
  print(f"  all-image paths cover {summary['all_image_path_fraction']*100:.2f}% of samples")
  print(f"  {swapped} leaves seeded from the genetic tree")

  # -- freeze the image side -------------------------------------------------
  # The paper freezes the image branch and trains only the genetic one. That is
  # also what caps accuracy: with image routing fixed, the image nodes near the
  # root confine every sample to a subtree before any genetic node is reached,
  # and no genetic quality below can recover the per-class recall lost there.
  # Measured ceiling at t=0.9 is 0.8371 balanced even granting perfect genetic
  # routing and an optimal leaf assignment. freeze_image: false lifts that bound
  # by letting the image prototypes adapt to the splits the fused tree needs --
  # a deliberate departure from the paper, for when accuracy is the objective.
  freeze_image = bool(cfg.get("freeze_image", True))
  if freeze_image:
    for module in (alp.img_tree.backbone, alp.img_tree.add_on_layers):
      for p in module.parameters():
        p.requires_grad = False
    alp.img_tree.prototype_vectors.requires_grad = False
  else:
    print("image branch is TRAINABLE (freeze_image: false)")
  trainable = [p for p in alp.parameters() if p.requires_grad]
  print(f"\ntrainable tensors: {len(trainable)} "
        f"({sum(p.numel() for p in trainable)/1e6:.2f}M params)")

  # The modality weights and the genetic branch cannot be trained together from
  # a cold start. The weights collapse to image inside one epoch (28.5% -> 5.1%
  # genetic at tau=2), after which sigma(m) ~ 0 means the genetic prototypes
  # receive almost no gradient, never adapt to this tree's topology, and image
  # stays the better choice forever -- a death spiral. Freezing the weights for
  # a warm-up lets the genetic prototypes re-specialise to the splits they are
  # actually being asked to make (they were trained for a *different* tree's
  # node semantics) before the fusion is allowed to judge them. Same idea as
  # ProtoTree's own warm/joint split.
  # Warm phase for the genetic trunk, mirroring how the standalone genetic tree
  # was actually trained (30 warm + 470 joint). The ALP trains backbone, add-on
  # and prototypes jointly from epoch 0, so a randomly initialised prototype
  # layer backpropagates into a pretrained trunk from the first step and can
  # damage it before the prototypes mean anything.
  genetic_warm = int(cfg.get("genetic_warm_epochs", 0))
  if genetic_warm:
    for prm in alp.gen_tree.backbone.parameters():
      prm.requires_grad = False
    print(f"genetic trunk frozen for the first {genetic_warm} epochs")

  modality_warmup = int(cfg.get("modality_warmup_epochs", 0))
  if modality_warmup:
    alp.modality_weights.requires_grad_(False)
    print(f"modality weights frozen for the first {modality_warmup} epochs")

  groups = [
      {"params": alp.gen_tree.backbone.parameters(), "lr": float(cfg["lr"]["backbone"])},
      {"params": alp.gen_tree.add_on_layers.parameters(), "lr": float(cfg["lr"]["addon"])},
      {"params": [alp.gen_tree.prototype_vectors], "lr": float(cfg["lr"]["prototype"])},
      {"params": [alp.modality_weights], "lr": float(cfg["lr"]["modality"])},
  ]
  if not freeze_image:
    # Separate, smaller rates: this trunk is already trained, and the point is
    # to let its splits adapt, not to retrain it from scratch.
    ilr = cfg.get("image_lr", {})
    groups += [
        {"params": alp.img_tree.backbone.parameters(),
         "lr": float(ilr.get("backbone", cfg["lr"]["backbone"]))},
        {"params": alp.img_tree.add_on_layers.parameters(),
         "lr": float(ilr.get("addon", cfg["lr"]["addon"]))},
        {"params": [alp.img_tree.prototype_vectors],
         "lr": float(ilr.get("prototype", cfg["lr"]["prototype"]))},
    ]
  opt = torch.optim.AdamW(groups, weight_decay=float(cfg.get("weight_decay", 0.0)))

  coef = cfg["loss"]
  # Depth-aware modality cost: expected genetic nodes on a random root-to-leaf
  # path. Penalises a genetic node near the root far more than one near a leaf,
  # because the former forces every sample to be sequenced. Off when the
  # coefficient is 0, which reproduces the earlier runs exactly.
  depth_cost = DepthWeightedModalityCost(
      alp.img_tree, discount=float(cfg.get("modality_depth_discount", 0.5))).to(device)
  depth_coef = float(coef.get("modality_depth", 0.0))
  print(f"depth-aware modality cost: coefficient {depth_coef}, "
        f"discount {depth_cost.discount}")
  history = []
  for epoch in range(int(cfg["epochs"])):
    if genetic_warm and epoch == genetic_warm:
      for prm in alp.gen_tree.backbone.parameters():
        prm.requires_grad = True
      print(f"epoch {epoch}: genetic trunk unfrozen", flush=True)
    if modality_warmup and epoch == modality_warmup:
      alp.modality_weights.requires_grad_(True)
      print(f"epoch {epoch}: unfreezing modality weights "
            f"(genetic nodes {alp.genetic_node_fraction()*100:.1f}%)", flush=True)
    alp.train()
    # requires_grad=False does NOT freeze BatchNorm: running_mean/running_var
    # are buffers, updated on every forward in train mode regardless of the
    # optimizer. Leaving the frozen image trunk in train mode drifted all 144
    # of its BN buffers over 50 epochs (max delta 2.93 in running_var), so the
    # tree whose per-leaf accuracy the threshold measured at epoch 0 was not
    # the tree being routed through by epoch 50. Measured cost was small
    # (-0.0005 balanced accuracy) but it is still the wrong model.
    if freeze_image:
      alp.img_tree.eval()
    old_leaf_dist = alp.img_tree.leaf_distribution_snapshot()
    num_batches = len(loaders["train"])
    started = time.time()
    running = {"total": 0.0, "nll": 0.0, "routing": 0.0}

    for batch in tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False):
      base, other, y = (batch[base_key].to(device), batch[other_key].to(device),
                        batch["y"].to(device))
      logits, info = alp(base, other, want_maps=True)
      similarity = info["similarity_score_to_each_prototype"]

      # l_total = l_CE + k1 l_cluster + k2 l_ortho + k3 l_var + k4 l_wd + k5 l_routing
      # (weight decay is k4, applied through AdamW rather than as a term here).
      nll = F.nll_loss(logits, y)
      # cluster is on the combined similarity, because that is what the tree
      # routes on; orthogonality on the genetic prototypes only, since the image
      # ones are frozen and contribute a constant gradient.
      cluster = torch.mean(torch.max(similarity, dim=1)[0])
      # The paper's l_var: variance across the P prototypes at each spatial
      # position of g1 . f(x), averaged over positions, negated. Taken on the
      # branch being trained. Note this differs from what this repo's
      # ProtoTreeTrainer and the reference both compute (variance across the
      # batch per prototype).
      # gen_tree is always the trainable branch, whichever modality it holds.
      variability = alp.variability_loss(info["activation_maps"]["gen"])
      # Per branch, then summed: the two trees have different prototype
      # channel counts (1024 genetic, 512 image), so they cannot be stacked,
      # and orthogonality is a within-branch property anyway.
      def _ortho(vectors):
        protos = F.normalize(vectors.reshape(vectors.shape[0], -1), p=2, dim=-1)
        gram = protos @ protos.t()
        gram = gram - torch.eye(gram.shape[0], device=gram.device)
        n = gram.shape[0]
        return torch.norm(gram, p=2) / (n * (n - 1))

      # Separate coefficients per branch, because the right value depends on
      # how many prototypes share how many latent dimensions. The genetic tree
      # was trained at 300 (1023 prototypes in 1024 dims; without it they
      # collapse) and the image tree at 0.163 (1023 in 512). Applying the
      # genetic value to the image prototypes destroys them -- that is what
      # sank the first trainable-image run.
      orthogonality = float(coef.get("orthogonality", 0.0)) * _ortho(
          alp.gen_tree.prototype_vectors)
      if not freeze_image:
        orthogonality = orthogonality + float(
            coef.get("orthogonality_image", 0.0)) * _ortho(
                alp.img_tree.prototype_vectors)
      routing = alp.modality_polarization_loss()

      total = (float(coef.get("nll", 1.0)) * nll
               + float(coef.get("cluster", 0.0)) * cluster
               + float(coef.get("variability", 0.0)) * variability
               + orthogonality
               + float(coef.get("routing", 0.0)) * routing
               + depth_coef * depth_cost(alp.modality_weights))

      opt.zero_grad()
      total.backward()
      opt.step()
      with torch.no_grad():
        alp.img_tree.batch_derivative_free_update(info, y, num_batches, old_leaf_dist)

      running["total"] += total.detach().item()
      running["nll"] += nll.detach().item()
      running["routing"] += routing.detach().item()

    metrics = evaluate(alp, loaders["val"], device, num_classes, "val", base_key, other_key)
    metrics.update({k: v / num_batches for k, v in running.items()})
    metrics["genetic_node_fraction"] = alp.genetic_node_fraction()
    metrics["depth_cost"] = depth_cost.cost(alp.modality_weights)
    metrics["time"] = time.time() - started
    history.append(metrics)
    print(f"epoch {epoch:3d}  val_hard {metrics['hard_balanced_accuracy']:.4f}  "
          f"val_soft {metrics['balanced_accuracy']:.4f}  nll {metrics['nll']:.3f}  "
          f"success {metrics['success_rate']*100:.1f}%  "
          f"gen_nodes {metrics['genetic_node_fraction']*100:.1f}%  "
          f"depthcost {metrics['depth_cost']:.3f}  "
          f"{metrics['time']:.0f}s", flush=True)
    json.dump(history, open(os.path.join(savedir, "history.json"), "w"), indent=1)
    torch.save(alp.state_dict(), os.path.join(savedir, "model.pt"))

  # -- commit each node to one modality --------------------------------------
  print("\nclipping modality weights...")
  alp.clip_modality_weights()
  final = {"val": evaluate(alp, loaders["val"], device, num_classes, "val", base_key, other_key),
           "test": evaluate(alp, loaders["test"], device, num_classes, "test",
                            base_key, other_key),
           "genetic_node_fraction": alp.genetic_node_fraction()}
  paths = leaf_paths(alp.img_tree)
  gen_nodes = {i for i in range(alp.num_branches)
               if float(torch.sigmoid(alp.modality_weights[i]).detach()) > 0.5}
  final["image_only_leaves"] = len(image_only_leaves(alp))
  final["leaves"] = len(paths)
  final["depth_cost"] = depth_cost.cost(alp.modality_weights)
  # Mean depth of the first genetic node on paths that use one -- the directly
  # interpretable version of what the regulariser is pushing on.
  firsts = [next((j for j, p in enumerate(path) if p in gen_nodes), None)
            for path in paths.values()]
  reached = [f for f in firsts if f is not None]
  final["mean_depth_first_genetic"] = (sum(reached) / len(reached)) if reached else None
  print(json.dumps(final, indent=1))
  json.dump(final, open(os.path.join(savedir, "final.json"), "w"), indent=1)
  torch.save(alp.state_dict(), os.path.join(savedir, "model.pt"))

  # -- prototype projection --------------------------------------------------
  # Saved separately from model.pt above, so the unprojected model survives: the
  # projected tree is the interpretable artefact, but the free-vector one is
  # what any further training would have to resume from.
  if cfg.get("project", True):
    print("\nprojecting the trained branch's prototypes onto real patches...")
    project_prototypes(alp.gen_tree, loaders["train"], device, other_key)
    projected = {
        "val": evaluate(alp, loaders["val"], device, num_classes, "val",
                        base_key, other_key),
        "test": evaluate(alp, loaders["test"], device, num_classes, "test",
                         base_key, other_key)}
    final["projected"] = projected
    print(json.dumps(projected, indent=1))
    json.dump(final, open(os.path.join(savedir, "final.json"), "w"), indent=1)
    torch.save(alp.state_dict(), os.path.join(savedir, "model_projected.pt"))


@torch.no_grad()
def evaluate_unimodal(tree, loader, device, num_classes, desc):
  """Hard/soft balanced accuracy of a single-modality tree, for the threshold."""
  tree.eval()
  key = "gen" if tree.backbone.__class__.__name__ == "GeneticCNN2D" else "x"
  hard_pred, soft_pred, ys = [], [], []
  for batch in tqdm(loader, desc=desc, leave=False):
    x, y = batch[key].to(device), batch["y"].to(device)
    logits, info = tree(x)
    soft_pred.append(logits.argmax(1))
    hard_pred.append(tree.hard_routing_predictions(info))
    ys.append(y)
  hard_pred, soft_pred, ys = torch.cat(hard_pred), torch.cat(soft_pred), torch.cat(ys)
  return {"balanced_accuracy": balanced_accuracy(soft_pred, ys, num_classes),
          "hard_balanced_accuracy": balanced_accuracy(hard_pred, ys, num_classes)}


if __name__ == "__main__":
  main()
