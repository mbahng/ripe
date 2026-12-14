"""ALP: Abstention Learning ProtoTree, a cost-aware multimodal ProtoTree.

Each internal node holds a modality weight m_n. The similarity it routes on is a
convex combination of the image and genetic similarities for that node:

    s_n^(I+G) = sigma(m_n) * s_n^(G) + (1 - sigma(m_n)) * s_n^(I)

so sigma(m_n) is the weight on the *genetic* modality. That follows the method
description. Note ../protopnext-image-genetic uses the opposite convention --
MultiModalRoutingDecisionLayer.get_modality_weights returns
``img_weights = sigmoid(m)`` and weights genetic with ``1 - img_weights`` -- which
is the same model under m -> -m but flips the sign of every initialisation and of
any learned weight you read off. The two are not interchangeable in the
threshold initialisation below, so the convention is stated once here and used
consistently: more negative m means more image.

Everything else follows the reference: the combination happens on the scalar
per-node similarities rather than on features, so the two modalities keep their
own backbones, add-on layers and prototypes and need only agree on tree depth.
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .prototree import ProtoTree


class MultiModalProtoTree(nn.Module):
  """Fuses a trained image ProtoTree and a trained genetic ProtoTree.

  The image tree owns the structure that is actually routed -- its branches, its
  out_map and its leaves -- because the leaves are initialised per path from
  whichever modality that path ends up using. The genetic tree contributes its
  backbone, add-on layers and prototypes, plus its leaf distributions for the
  paths that end in a genetic node.
  """

  def __init__(self, img_tree: ProtoTree, gen_tree: ProtoTree,
               modality_init: float = 0.0):
    super().__init__()
    if img_tree.tree_depth != gen_tree.tree_depth:
      raise ValueError(
          f"Both trees must have the same depth to fuse: image is "
          f"{img_tree.tree_depth}, genetic is {gen_tree.tree_depth}. The modality "
          f"weight is per internal node, so the node sets have to correspond.")
    if img_tree.num_classes != gen_tree.num_classes:
      raise ValueError(f"Class count mismatch: {img_tree.num_classes} vs "
                       f"{gen_tree.num_classes}")

    self.img_tree = img_tree
    self.gen_tree = gen_tree
    self.tree_depth = img_tree.tree_depth
    self.num_classes = img_tree.num_classes

    # One weight per internal node, indexed by the image tree's prototype index
    # so it lines up with the similarity vector route_similarities consumes.
    self.num_branches = len(img_tree.branches)
    self.modality_weights = nn.Parameter(
        torch.full((self.num_branches,), float(modality_init)))

  # -- forward ----------------------------------------------------------------

  def _similarities(self, tree: ProtoTree, x: torch.Tensor) -> torch.Tensor:
    """(B, P) per-prototype similarity for one modality."""
    features = tree.add_on_layers(tree.backbone(x))
    return tree.reduce_activations(tree.prototype_activations(features))

  def _activation_map(self, tree: ProtoTree, x: torch.Tensor) -> torch.Tensor:
    """(B, P, H, W) prototype activation map for one modality -- g1 . f(x)."""
    return tree.prototype_activations(tree.add_on_layers(tree.backbone(x)))

  def combined_similarities(self, img: torch.Tensor, gen: torch.Tensor,
                            maps: Optional[dict] = None) -> torch.Tensor:
    # Keep the pre-reduction maps when asked: the paper's variability loss is
    # defined on g1 . f(x), not on the reduced per-prototype similarity, and
    # recomputing them would mean a second forward pass through both trunks.
    a_img = self._activation_map(self.img_tree, img)
    a_gen = self._activation_map(self.gen_tree, gen)
    if maps is not None:
      maps["img"], maps["gen"] = a_img, a_gen
    s_img = self.img_tree.reduce_activations(a_img)
    s_gen = self.gen_tree.reduce_activations(a_gen)
    # sigma(m) weights genetic; see the module docstring on the sign convention.
    w_gen = torch.sigmoid(self.modality_weights).unsqueeze(0)       # (1, P)
    return w_gen * s_gen + (1.0 - w_gen) * s_img

  @staticmethod
  def variability_loss(activation_map: torch.Tensor) -> torch.Tensor:
    """The paper's l_var, verbatim:

        l_var = -(1/H''W'') sum_h sum_w V[(g1 . f(x))_{h,w}]

    V is the variance over the P entries at a single spatial location, so a
    large variance means the prototypes disagree patch by patch -- the
    diversity the paper says this term "aims to encourage". The minus is part
    of the definition, so **lambda_3 must be POSITIVE** for that to happen.

    Table 10 searches lambda_3 over [-1.5, 0], which with this definition would
    double-negate and *suppress* diversity, contradicting the paper's own
    prose. The table's range is written for the reference implementation, whose
    VariabilityLoss returns +var; it cannot be used as-is against the equation.
    Magnitude carries over, sign does not.

    Which variance is also the paper's, and differs from both implementations:
    this repo's ProtoTreeTrainer and the reference both take the variance
    across the *batch* for each prototype and average over prototypes.
    """
    return -activation_map.var(dim=1).mean()

  def forward(self, img: torch.Tensor, gen: torch.Tensor,
              hard_routing: bool = False,
              want_maps: bool = False) -> Tuple[torch.Tensor, Dict]:
    maps = {} if want_maps else None
    similarities = self.combined_similarities(img, gen, maps)
    logits, info = self.img_tree.route_similarities(similarities, hard_routing)
    info["modality_gen_weight"] = torch.sigmoid(self.modality_weights).detach()
    if want_maps:
      info["activation_maps"] = maps
    return logits, info

  def hard_routing_predictions(self, info: Dict) -> torch.Tensor:
    return self.img_tree.hard_routing_predictions(info)

  # -- modality regularisation -------------------------------------------------

  def modality_polarization_loss(self) -> torch.Tensor:
    """The paper's l_routing, verbatim:

        l_routing = (1/P) sum_n [ sigma(m_n) log sigma(m_n)
                                  + (1 - sigma(m_n)) log(1 - sigma(m_n)) ]

    This is *negative* binary entropy: -log 2 at sigma = 0.5, rising to 0 at
    the poles. So it is MINIMISED at an even mixture, and **lambda_5 must be
    NEGATIVE** to get the polarization towards +-infinity the paper describes.

    Table 10 fixes lambda_5 = +0.01, which against this definition anti-
    polarizes. The reference computes the same expression and its own comment
    ("lower, more negative entropy = more polarized") has the direction
    backwards; it never bit them because their CLI default is 0. Ours ran at
    +1.0 -- a hundred times the magnitude, pointing the wrong way -- which
    pulled every modality weight toward sigma = 0.5 and erased the threshold
    assignment that ALP's accuracy comes from.
    """
    # Computed through logsigmoid rather than log(sigmoid(.)): in float32
    # sigmoid(20) rounds to exactly 1.0, so the clamp-and-log form the reference
    # uses returns 0 * log(0) = nan precisely once the weights have been clipped
    # for interpretability. logsigmoid(-m) stays finite for every m.
    m = self.modality_weights
    log_p, log_1mp = F.logsigmoid(m), F.logsigmoid(-m)
    return torch.mean(torch.sigmoid(m) * log_p + torch.sigmoid(-m) * log_1mp)

  @torch.no_grad()
  def clip_modality_weights(self, magnitude: float = 20.0) -> None:
    """Snap every node to a single modality, for interpretability.

    sigmoid(+-20) is within 2e-9 of 1 or 0, so after this each node reads exactly
    one modality's similarity and a path's modality sequence is unambiguous.
    """
    self.modality_weights.copy_(
        torch.where(self.modality_weights >= 0,
                    torch.full_like(self.modality_weights, magnitude),
                    torch.full_like(self.modality_weights, -magnitude)))

  def genetic_node_fraction(self) -> float:
    """Share of internal nodes currently routing on genetic similarity."""
    return float((torch.sigmoid(self.modality_weights) > 0.5).float().mean())


# -- threshold-based modality assignment ---------------------------------------

def leaf_paths(tree: ProtoTree) -> Dict[int, Tuple[int, ...]]:
  """leaf index -> the prototype indices of the branches on its root path.

  Prototype indices, not node indices: the modality weight vector is indexed the
  same way the similarity vector is, which ``tree._out_map`` defines.
  """
  out_map = tree._out_map
  paths: Dict[int, Tuple[int, ...]] = {}

  def walk(node, acc):
    if isinstance(node, ProtoTree.Branch):
      here = acc + (out_map[node],)
      walk(node.left, here)
      walk(node.right, here)
    else:
      paths[node.index] = acc

  walk(tree._root, ())
  return paths


@torch.no_grad()
def leaf_accuracy(tree: ProtoTree, loader, device, max_batches: Optional[int] = None,
                  key: str = "x", metric: str = "plain"):
  """Per-leaf (correct, total) for the samples a hard traversal routes there.

  This is acc_l from the method description: the accuracy of the leaf that each
  sample actually lands in when the image tree is routed greedily. Leaves no
  sample reaches get (0, 0) and are treated as low-accuracy, because a path
  nothing uses is not evidence that the image modality suffices there.
  """
  tree.eval()
  nodes = tree.nodes_by_index
  stats: Dict[int, list] = {leaf.index: [0, 0] for leaf in tree.leaves}
  per_leaf_labels: Dict[int, list] = {}

  for i, batch in enumerate(loader):
    if max_batches is not None and i >= max_batches:
      break
    x, y = batch[key].to(device), batch["y"].to(device)
    _, info = tree(x)

    # The leaf each sample reaches, rather than only its predicted class.
    current = tree.hard_routing_leaves(info)

    for leaf_index in current.unique().tolist():
      mask = current == leaf_index
      predicted = int(nodes[leaf_index].distribution().argmax())
      stats[leaf_index][0] += int((y[mask] == predicted).sum())
      stats[leaf_index][1] += int(mask.sum())
      if metric == "balanced":
        per_leaf_labels.setdefault(leaf_index, []).append(y[mask].cpu())

  if metric == "balanced":
    # Mean per-class recall among the classes that actually reach the leaf,
    # matching the metric we report. A leaf emits one class, so this is 1.0 on
    # a pure leaf and at most ~1/k on a leaf holding k classes -- far stricter
    # than plain accuracy, which a leaf dominated by one common species passes
    # while scoring zero recall on every rare one. Written back as
    # (score * total, total) so the caller's correct/total comparison against
    # the threshold works unchanged.
    for leaf_index, chunks in per_leaf_labels.items():
      labels = torch.cat(chunks)
      predicted = int(nodes[leaf_index].distribution().argmax())
      recalls = [float((labels[labels == c] == predicted).float().mean())
                 for c in labels.unique().tolist()]
      stats[leaf_index][0] = (sum(recalls) / len(recalls)) * stats[leaf_index][1]

  return stats


@torch.no_grad()
def initialize_modality_weights(alp: "MultiModalProtoTree", stats: Dict[int, list],
                                threshold: float, tau: float = 10.0) -> Dict:
  """Threshold-based modality assignment.

  Every branch on the path to a leaf whose hard-routing accuracy exceeds
  ``threshold`` is set to image; every other branch is set to genetic. The point
  is to keep the image subtrees that already classify well and spend the genetic
  modality only where the image tree was failing.

  Sign follows this module's convention -- sigma(m) weights genetic -- so image
  is -tau and genetic is +tau. The reference repo, which weights image with
  sigma(m), uses +10 for image and -10 for genetic; copying its signs here would
  invert the assignment.

  A natural ``threshold`` is the genetic tree's own accuracy: keep only the image
  paths that are already at least as good as going genetic would be.
  """
  paths = leaf_paths(alp.img_tree)
  keep: set = set()
  high_acc_leaves = 0
  # threshold <= 0 means "no image path is bad enough to replace", i.e. the
  # all-image endpoint. It has to be special-cased: a leaf no evaluation sample
  # reaches has total == 0 and so fails `correct / total > t` at *every*
  # threshold, including negative ones. On bioscan roughly half the 1024 leaves
  # are unreached on val, so without this t=0 silently leaves ~500 paths genetic
  # and is not the endpoint it looks like.
  keep_everything = threshold <= 0.0
  for leaf_index, (correct, total) in stats.items():
    if keep_everything or (total > 0 and correct / total > threshold):
      high_acc_leaves += 1
      keep.update(paths[leaf_index])

  alp.modality_weights.fill_(tau)                 # default: genetic
  for proto_index in keep:
    alp.modality_weights[proto_index] = -tau      # image where it already works

  covered = sum(t for l, (c, t) in stats.items()
                if paths[l] and all(p in keep for p in paths[l]))
  total_samples = sum(t for _, t in stats.values())
  return {
      "high_accuracy_leaves": high_acc_leaves,
      "image_nodes": len(keep),
      "genetic_nodes": alp.num_branches - len(keep),
      "all_image_path_samples": covered,
      "total_samples": total_samples,
      "all_image_path_fraction": covered / total_samples if total_samples else 0.0,
  }


@torch.no_grad()
def initialize_leaf_distributions(alp: "MultiModalProtoTree", stats: Dict[int, list],
                                  threshold: float) -> int:
  """Seed each leaf from the modality its path ends up using.

  Paths kept as image keep the image tree's logits; the rest take the genetic
  tree's, so the fused tree starts from the better-informed distribution on
  either side rather than from scratch.
  """
  paths = leaf_paths(alp.img_tree)
  keep_everything = threshold <= 0.0          # see initialize_modality_weights
  keep = {p for leaf, (c, t) in stats.items()
          if keep_everything or (t > 0 and c / t > threshold)
          for p in paths[leaf]}
  gen_leaves = {leaf.index: leaf for leaf in alp.gen_tree.leaves}
  swapped = 0
  for leaf in alp.img_tree.leaves:
    path = paths[leaf.index]
    if path and all(p in keep for p in path):
      continue                                    # all-image path: keep image logits
    leaf._dist_params.copy_(gen_leaves[leaf.index]._dist_params)
    swapped += 1
  return swapped


# -- depth-aware modality regularisation ---------------------------------------

def branch_depths(tree: ProtoTree) -> Dict[int, int]:
  """prototype index -> depth of its branch, root = 0."""
  out_map = tree._out_map
  depths: Dict[int, int] = {}

  def walk(node, d):
    if isinstance(node, ProtoTree.Branch):
      depths[out_map[node]] = d
      walk(node.left, d + 1)
      walk(node.right, d + 1)

  walk(tree._root, 0)
  return depths


class DepthWeightedModalityCost(nn.Module):
  """Penalise genetic routing in proportion to how many samples it would cost.

  The method description defines this recursively, zero at the bottom-most
  internal depth and otherwise

      Lambda(n) = sigma(m_n) + Lambda(n_left) + Lambda(n_right)

  with the stated intent that the penalty decay "exponentially as depth
  increases", because a node near the root forces *every* sample through a
  genetic query while a node near a leaf only affects the few that reach it.

  Taken literally the recursion does not do that: it expands to
  sum_n sigma(m_n), weighting every node equally regardless of depth. Inserting
  the averaging the intent implies,

      Lambda(n) = sigma(m_n) + discount * (Lambda(n_left) + Lambda(n_right))

  with discount = 1/2 gives Lambda(root) = sum_n 2^-depth(n) * sigma(m_n), which
  is exactly the expected number of genetic nodes on a uniformly random
  root-to-leaf path -- the expected barcode queries per sample. That is both the
  quantity actually being paid for and the exponential decay the text asks for,
  so it is the default. discount=1.0 recovers the literal recursion.

  Minimising this pushes genetic nodes down and leaves whole upper paths
  image-only, which is what makes a sample classifiable without sequencing.
  """

  def __init__(self, tree: ProtoTree, discount: float = 0.5, normalize: bool = True):
    super().__init__()
    depths = branch_depths(tree)
    weights = torch.tensor([discount ** depths[i] for i in range(len(depths))],
                           dtype=torch.float32)
    # Normalised so the term reads as a *fraction* of the worst case and the
    # coefficient means the same thing at any tree depth.
    if normalize:
      weights = weights / weights.sum()
    self.register_buffer("weights", weights)
    self.discount = discount

  def forward(self, modality_weights: torch.Tensor) -> torch.Tensor:
    # sigma(m) is the genetic weight under this module's convention, so this is
    # the (weighted) expected genetic usage. Lower is cheaper.
    return torch.sum(self.weights * torch.sigmoid(modality_weights))

  @torch.no_grad()
  def cost(self, modality_weights: torch.Tensor) -> float:
    """The same quantity as a plain float, for logging."""
    return float(self(modality_weights))



def image_only_leaves(alp) -> set:
  """Leaves whose entire root-to-leaf path reads the image modality.

  A sample that lands in one of these has been classified without a barcode
  query -- reaching them is what the paper's success rate counts. Counting
  image-only *nodes* instead would flatter the result, since a node can be
  image while sitting behind a genetic ancestor.
  """
  gen_nodes = {i for i in range(alp.num_branches)
               if float(torch.sigmoid(alp.modality_weights[i]).detach()) > 0.5}
  return {leaf for leaf, path in leaf_paths(alp.img_tree).items()
          if path and not (set(path) & gen_nodes)}
