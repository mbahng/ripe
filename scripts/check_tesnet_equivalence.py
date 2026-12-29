#!/usr/bin/env python3
"""Assert that this repo's TesNet components compute the reference's arithmetic.

Checked against `~/Research/protopnext-image-genetic` at commit 6a08b99. The reference's
leaf modules (`activations`, `losses`, `prototype_layers`) import in this repo's venv, so
every comparison below runs the real reference code rather than a transcription of it;
`protopnet.models.*` does not import (torchmetrics), which is why the comparison is at
component granularity.

Constants come from the `run(**params)` path -- the reference's sweep driver calls
`run(**params)` directly, bypassing click -- except where noted.

No backbone, no dataset, no GPU; runs in about a second.

    python3 scripts/check_tesnet_equivalence.py

Exit: 0 all checks pass, 1 a check failed.
"""
import sys
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "/home/mbahng/Research/protopnext-image-genetic")

from protopnet.activations import CosPrototypeActivation          # noqa: E402
from protopnet.losses import (                                     # noqa: E402
    OrthogonalityLoss, GrassmannianOrthogonalityLoss)
from protopnet.embedding import AddonLayers                        # noqa: E402
from protopnet.prototype_layers import ClassAwarePrototypeLayer    # noqa: E402
from protopnet.prediction_heads import (                           # noqa: E402
    LinearClassPrototypePredictionHead)
from src.model.tesnet import TesNet                                # noqa: E402
from src.model.activations import (                                # noqa: E402
    reference_cosine_activation, ACTIVATION_EPSILON, ACTIVATION_NORMALIZATION)
from src.model.prototree import ProtoTree                          # noqa: E402
from src.loss.regularization import (                              # noqa: E402
    orthogonality_loss, grassmannian_orthogonality_loss)

NUM_CLASSES = 4
PER_CLASS = 3
CHANNELS = 8

failures = []


def report(name, diff, tol):
  ok = diff <= tol
  print(f"  {'PASS' if ok else 'FAIL'}  {name}: max|diff| = {diff:.3e} (tol {tol:.0e})")
  if not ok:
    failures.append(name)
  return ok


class PrototypeLayerShim:
  """What the reference's loss functions actually read off a model."""

  def __init__(self, prototype_tensors, num_classes, num_prototypes_per_class):
    self.prototype_tensors = prototype_tensors
    self.num_classes = num_classes
    self.num_prototypes_per_class = num_prototypes_per_class


class ModelShim:
  def __init__(self, prototype_layer):
    self.prototype_layer = prototype_layer


def shim(prototypes):
  return ModelShim(PrototypeLayerShim(prototypes, NUM_CLASSES, PER_CLASS))



def full_forward_check():
  """Our TesNet's logits against the reference's add-on + prototype layer + head.

  The trunk is excluded on purpose: both sides would run the same `ResNet` class, so
  including it tests torchvision rather than this port. Everything downstream of the
  latent map -- which is the whole of what a port changes -- is compared, with weights
  copied across so the two stacks are the same model and not merely the same shape.
  """
  torch.manual_seed(1)
  num_prototypes = NUM_CLASSES * PER_CLASS
  ours = TesNet(img_size=224, backbone="resnet18",
                prototype_shape=(num_prototypes, CHANNELS, 1, 1),
                num_classes=NUM_CLASSES, num_addon_layers=2)
  ours.eval()

  trunk_width = ours.backbone.out_channels
  ref_addon = AddonLayers(num_prototypes=num_prototypes, input_channels=trunk_width,
                          proto_channels=CHANNELS, num_addon_layers=2)
  ref_addon.add_on_layers.load_state_dict(ours.add_on_layers.state_dict())

  prototype_class_identity = ours.prototype_class_identity
  ref_layer = ClassAwarePrototypeLayer(
      activation_function=CosPrototypeActivation(), latent_channels=CHANNELS,
      class_specific_project=True,
      prototype_class_identity=prototype_class_identity, k_for_topk=1)
  ref_layer.prototype_tensors.data.copy_(ours.prototype_vectors.data)

  ref_head = LinearClassPrototypePredictionHead(
      prototype_class_identity=prototype_class_identity, k_for_topk=1,
      incorrect_class_connection=-0.5)
  ref_head.class_connection_layer.load_state_dict(ours.last_layer.state_dict())

  image = torch.randn(3, 3, 224, 224)
  with torch.no_grad():
    latent = ours.backbone(image)
    our_logits, our_min_dist = ours(image)
    ref_latent = ref_addon(latent)
    ref_act = ref_layer(ref_latent)["prototype_activations"]
    ref_logits = ref_head(ref_act)["logits"]

  report("add-on output vs reference AddonLayers",
         (ours.add_on_layers(latent) - ref_latent).abs().max().item(), 1e-6)
  # Our model carries distances where the reference carries activations; the spatial
  # min of one is the spatial max of the other, which is the k=1 reduction.
  report("prototype activations vs reference prototype layer",
         ((1.0 - our_min_dist) - ref_act.amax(dim=(-2, -1))).abs().max().item(), 1e-6)
  report("logits vs reference prediction head",
         (our_logits - ref_logits).abs().max().item(), 1e-5)


def main() -> int:
  torch.manual_seed(0)
  # Random latents on purpose: a real post-sigmoid add-on output is all-positive and
  # would never exercise the negative-cosine branch, which is exactly where this
  # repo's two cosines disagree.
  features = torch.randn(4, CHANNELS, 7, 7)
  prototypes = torch.randn(NUM_CLASSES * PER_CLASS, CHANNELS, 1, 1)

  print("activation")
  ref_act = CosPrototypeActivation()(features, prototypes)
  ours_act = reference_cosine_activation(features, prototypes, relu_on_cos=True)
  report("reference_cosine_activation vs CosPrototypeActivation",
         (ref_act - ours_act).abs().max().item(), 0.0)

  # Pins the one duplicated implementation in the repo: ProtoTree has an inlined copy
  # that three cluster sweeps depend on byte for byte, so it is left alone rather than
  # refactored -- but it must not drift from the shared function.
  class TreeShim:
    ACTIVATION_EPSILON = ACTIVATION_EPSILON
    ACTIVATION_NORMALIZATION = ACTIVATION_NORMALIZATION

  tree_act = ProtoTree.prototype_activations(TreeShim(), features, prototypes)
  report("reference_cosine_activation vs ProtoTree.prototype_activations",
         (tree_act - ours_act).abs().max().item(), 0.0)

  print("orthogonality (reference grouping, class_major=False)")
  ref_ortho = OrthogonalityLoss(mode="intra")(shim(prototypes))
  ours_ortho = orthogonality_loss(prototypes, NUM_CLASSES, PER_CLASS, class_major=False)
  report("orthogonality_loss vs OrthogonalityLoss",
         (ref_ortho - ours_ortho).abs().max().item(), 1e-6)

  print("grassmannian orthogonality")
  ref_grass = GrassmannianOrthogonalityLoss(normalize=True)(shim(prototypes))
  ours_grass = grassmannian_orthogonality_loss(prototypes, NUM_CLASSES, PER_CLASS,
                                              normalize=True, mini_batch_size=None)
  report("grassmannian vs GrassmannianOrthogonalityLoss (unbatched)",
         (ref_grass - ours_grass).abs().max().item(), 1e-6)

  ref_grass_mb = GrassmannianOrthogonalityLoss(normalize=True, mini_batch_size=2)(shim(prototypes))
  ours_grass_mb = grassmannian_orthogonality_loss(prototypes, NUM_CLASSES, PER_CLASS,
                                                  normalize=True, mini_batch_size=2)
  report("grassmannian vs GrassmannianOrthogonalityLoss (mini_batch_size=2)",
         (ref_grass_mb - ours_grass_mb).abs().max().item(), 1e-6)
  # The batched path is mandatory at 506 classes -- the unbatched one builds a
  # (K, K, D*D) tensor, 16.8 GB at D=128 -- so the two paths agreeing is load-bearing.
  report("grassmannian: batched path equals unbatched path",
         (ours_grass - ours_grass_mb).abs().max().item(), 1e-5)

  # The method this repo actually runs. It is the same function reached through
  # ||A-B||^2 = ||A||^2 + ||B||^2 - 2<A,B>, which avoids the (K, K, D*D) difference
  # tensor the reference materialises -- 0.16 GB against 8.46 GB at 506 classes. The
  # reference's own mini_batch_size does not bound that, because autograd retains every
  # block, so this path is not an optimisation of the chunking but a replacement for it.
  ours_gram = grassmannian_orthogonality_loss(prototypes, NUM_CLASSES, PER_CLASS,
                                              normalize=True, method="gram")
  report("grassmannian: gram method vs GrassmannianOrthogonalityLoss",
         (ref_grass - ours_gram).abs().max().item(), 1e-5)

  # Values agreeing is not enough: the gradient is what trains the prototypes, and the
  # gram path reaches it through a different graph.
  leaf = prototypes.clone().requires_grad_(True)
  grassmannian_orthogonality_loss(leaf, NUM_CLASSES, PER_CLASS, method="gram").backward()
  gram_grad = leaf.grad.clone()
  leaf.grad = None
  grassmannian_orthogonality_loss(leaf, NUM_CLASSES, PER_CLASS, method="pairwise",
                                  mini_batch_size=2).backward()
  grad_scale = leaf.grad.abs().max().item()
  report("grassmannian: gram gradient vs pairwise gradient",
         (gram_grad - leaf.grad).abs().max().item() / max(grad_scale, 1e-12), 1e-4)
  if not torch.isfinite(gram_grad).all():
    print("  FAIL  gram gradient is not finite")
    failures.append("gram gradient is not finite")
  else:
    print("  PASS  gram gradient is finite (the masked diagonal does not backprop NaN)")

  print("\nmeasured differences that are expected, not failures")
  # Not an equivalence claim: this records how far ProtoPNet's activation is from the
  # reference's, which is the number that decides whether a family may reuse it.
  import torch.nn.functional as F
  xn = F.normalize(features, p=2, dim=1, eps=1e-8)
  pn = F.normalize(prototypes, p=2, dim=1, eps=1e-8)
  protopnet_sim = F.conv2d(xn, pn)
  gap = (protopnet_sim - ref_act).abs()
  positive = ref_act > 0
  print(f"  ProtoPNet.distances' similarity vs the reference activation:")
  print(f"    overall max|diff|            = {gap.max().item():.4f}  (the missing ReLU)")
  print(f"    max|diff| where ref > 0      = {gap[positive].max().item():.3e}  "
        f"(the epsilon placement and the 1 + 1e-5)")

  class_major = orthogonality_loss(prototypes, NUM_CLASSES, PER_CLASS, class_major=True)
  print(f"  orthogonality, reference grouping   = {ours_ortho.item():.6f}")
  print(f"  orthogonality, true class grouping  = {class_major.item():.6f}")
  if torch.allclose(class_major, ours_ortho):
    print("    WARNING: the two groupings agree, so this run cannot tell them apart. "
          "Pick counts where num_classes != num_prototypes_per_class.")
    failures.append("class_major grouping is indistinguishable in this configuration")
  else:
    print("    they differ, as they must: the reference reshapes "
          "(per_class, classes) where the layout is class-major")

  print("\nwhole-model forward, against the reference stack")
  full_forward_check()

  print()
  if failures:
    print(f"FAILED: {len(failures)} check(s): {', '.join(failures)}")
    return 1
  print("all checks passed")
  return 0


if __name__ == "__main__":
  sys.exit(main())
