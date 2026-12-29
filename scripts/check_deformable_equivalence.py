#!/usr/bin/env python3
"""Assert that this repo's Deformable ProtoPNet computes the reference's arithmetic.

Checked against `~/Research/protopnext-image-genetic` at commit 6a08b99, whose
`DeformablePrototypeLayer` imports and runs in this repo's venv -- so both arms below
are real code, not a transcription against a transcription. Both are built from one
seed and share prototypes and offset-predictor weights, so anything that differs is the
arithmetic and not the initialisation.

It also measures the two places this port deliberately departs from the reference, and
those measurements are the evidence for the departures rather than an argument for them:

  * the reference's `OffsetL2Cost` receives a tensor its own prototype layer mutated in
    place -- normalized sample positions, not offsets;
  * the reference's offset-bias initialiser strides by the prototype height where
    row-major indexing needs the width (square-only, hence harmless at (2,2)/(3,3)).

No backbone, no dataset, no GPU; runs in about a second.

    python3 scripts/check_deformable_equivalence.py

Exit: 0 all checks pass, 1 a check failed.
"""
import sys
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "/home/mbahng/Research/protopnext-image-genetic")

from protopnet.prototype_layers import DeformablePrototypeLayer    # noqa: E402
from protopnet.losses import OffsetL2Cost                          # noqa: E402
from protopnet.embedding import AddonLayers                        # noqa: E402
from protopnet.prediction_heads import (                           # noqa: E402
    LinearClassPrototypePredictionHead)
from src.model.deformable import (                                 # noqa: E402
    ConvolutionalSharedOffsetPred, DeformableProtoPNet)
from src.loss.regularization import offset_l2_cost                 # noqa: E402

NUM_CLASSES = 4
PER_CLASS = 3
CHANNELS = 8
PROTO_DIM = (2, 2)        # the reference's verify path; its signature default is (3, 3)
DILATION = 2
LATENT = 7

failures = []


def report(name, diff, tol):
  ok = diff <= tol
  print(f"  {'PASS' if ok else 'FAIL'}  {name}: max|diff| = {diff:.3e} (tol {tol:.0e})")
  if not ok:
    failures.append(name)
  return ok


# The geometry methods are pure functions of the four attributes below, so the shim
# borrows them straight off the class. Taken from `vars` rather than `getattr` so the
# staticmethod stays static instead of silently acquiring a self parameter.
_GEOMETRY = ("_offsets_to_sample_locs", "sample_locations", "gather_parts",
             "flatten_prototypes", "similarities", "distances", "unflatten_push_patch")


class DeformableShim:
  """Carries only what the deformable geometry needs: no trunk, no dataset, no GPU."""

  def __init__(self, prototype_vectors, offset_predictor, relu_on_cos=True):
    self.prototype_vectors = prototype_vectors
    self.prototype_shape = tuple(prototype_vectors.shape)
    self.offset_predictor = offset_predictor
    self.relu_on_cos = relu_on_cos
    self._last_raw_offsets = None
    self._last_reference_offsets = None


for _name in _GEOMETRY:
  setattr(DeformableShim, _name, vars(DeformableProtoPNet)[_name])



def full_forward_check():
  """Our DeformableProtoPNet's logits against the reference stack, end to end.

  Same boundary as the TesNet check: the trunk is shared code, so the comparison starts
  at the latent map. The offset predictor's weights are randomized first -- at their
  zero initialisation every part sits on the rigid grid, and the whole deformable path
  would be exercised without ever actually deforming anything.
  """
  torch.manual_seed(1)
  num_prototypes = NUM_CLASSES * PER_CLASS
  ours = DeformableProtoPNet(
      img_size=224, backbone="resnet18",
      prototype_shape=(num_prototypes, CHANNELS, *PROTO_DIM),
      num_classes=NUM_CLASSES, num_addon_layers=1,
      prototype_dilation=DILATION)
  ours.eval()
  with torch.no_grad():
    ours.offset_predictor.offset_predictor.weight.normal_(0, 0.1)

  trunk_width = ours.backbone.out_channels
  ref_addon = AddonLayers(num_prototypes=num_prototypes, input_channels=trunk_width,
                          proto_channels=CHANNELS, num_addon_layers=1)
  ref_addon.add_on_layers.load_state_dict(ours.add_on_layers.state_dict())

  prototype_class_identity = ours.prototype_class_identity
  ref_layer = DeformablePrototypeLayer(
      prototype_class_identity=prototype_class_identity, latent_channels=CHANNELS,
      prototype_dimension=PROTO_DIM, prototype_dilation=DILATION,
      class_specific_project=True, k_for_topk=1)
  ref_layer.prototype_tensors.data.copy_(ours.prototype_vectors.data)
  ref_layer.offset_predictor.offset_predictor.load_state_dict(
      ours.offset_predictor.offset_predictor.state_dict())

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
  report("prototype activations vs reference deformable layer",
         ((1.0 - our_min_dist) - ref_act.amax(dim=(-2, -1))).abs().max().item(), 1e-6)
  report("logits vs reference prediction head",
         (our_logits - ref_logits).abs().max().item(), 1e-5)


def main() -> int:
  torch.manual_seed(0)
  num_prototypes = NUM_CLASSES * PER_CLASS
  prototype_class_identity = torch.zeros(num_prototypes, NUM_CLASSES)
  for j in range(num_prototypes):
    prototype_class_identity[j, j // PER_CLASS] = 1

  ref_layer = DeformablePrototypeLayer(
      prototype_class_identity=prototype_class_identity,
      latent_channels=CHANNELS,
      prototype_dimension=PROTO_DIM,
      prototype_dilation=DILATION)

  ours_predictor = ConvolutionalSharedOffsetPred(
      prototype_shape=tuple(ref_layer.prototype_tensors.shape),
      input_feature_dim=CHANNELS,
      prototype_dilation=DILATION)

  print("offset predictor initialisation")
  report("our bias equals the reference's rigid-grid bias",
         (ours_predictor.offset_predictor.bias
          - ref_layer.offset_predictor.offset_predictor.bias).abs().max().item(), 0.0)
  report("our weights start at exactly zero",
         ours_predictor.offset_predictor.weight.abs().max().item(), 0.0)

  # A zero-weight predictor must put every part on the rigid dilated grid. Checked at an
  # interior centre, where no clamping or padding can mask an error: part (py, px) sits
  # dilation * (py - (ph-1)/2) cells away in row, likewise in column.
  features = torch.randn(3, CHANNELS, LATENT, LATENT)
  zero_locs, _ = DeformableShim(
      ref_layer.prototype_tensors, ours_predictor).sample_locations(features)
  centre = LATENT // 2
  expected = []
  for py in range(PROTO_DIM[0]):
    for px in range(PROTO_DIM[1]):
      row = centre + DILATION * (py - (PROTO_DIM[0] - 1) / 2)
      col = centre + DILATION * (px - (PROTO_DIM[1] - 1) / 2)
      expected.append([row / (LATENT - 1) * 2 - 1, col / (LATENT - 1) * 2 - 1])
  expected_t = torch.tensor(expected).reshape(PROTO_DIM[0], PROTO_DIM[1], 2)
  got = zero_locs[0, :, :, centre, centre, :]
  report("an untrained predictor samples the rigid dilated grid",
         (got - expected_t).abs().max().item(), 1e-5)

  # Randomize, so the comparison below is not trivially satisfied by two zero layers.
  with torch.no_grad():
    ours_predictor.offset_predictor.weight.normal_(0, 0.1)
    ref_layer.offset_predictor.offset_predictor.load_state_dict(
        ours_predictor.offset_predictor.state_dict())

  ours = DeformableShim(ref_layer.prototype_tensors, ours_predictor)

  print("\ndeformable forward, against the reference layer")
  # Ours first: the reference's forward mutates its own offsets in place, and running it
  # first would leave the shared predictor output already converted.
  our_locs, our_raw = ours.sample_locations(features)
  our_act = ours.similarities(features, sample_locs=our_locs)
  our_dist = ours.distances(features)

  ref_out = ref_layer(features)
  report("sample locations vs prototype_sample_location_map",
         (our_locs - ref_out["prototype_sample_location_map"]).abs().max().item(), 1e-6)
  report("activations vs prototype_activations",
         (our_act - ref_out["prototype_activations"]).abs().max().item(), 1e-6)
  report("1 - our distances vs prototype_activations",
         ((1.0 - our_dist) - ref_out["prototype_activations"]).abs().max().item(), 1e-6)

  print("\nthe offsets the reference's loss actually receives")
  # The claim: output_dict["offsets"] is not the predictor's output. It is that tensor
  # after _offsets_to_sample_locs added the grid index and divided by H-1, in place,
  # through a view that aliases it.
  report("our reconstructed 'reference offsets' vs output_dict['offsets']",
         (ours._last_reference_offsets - ref_out["offsets"]).abs().max().item(), 1e-6)

  raw_gap = (our_raw - ref_out["offsets"]).abs().max().item()
  print(f"  raw offsets vs output_dict['offsets']: max|diff| = {raw_gap:.4f}")
  if raw_gap < 1e-6:
    print("    WARNING: they agree, so this run cannot demonstrate the mutation.")
    failures.append("could not demonstrate the in-place offset mutation")
  else:
    print("    they differ, which is the point: the reference penalizes the converted "
          "positions, not the offsets")

  # The three targets side by side, which is the evidence for the default. `deviation`
  # is the departure from the rigid grid, so it is exactly 0 for an untrained predictor
  # -- the property that makes it a regularizer rather than a relocation.
  rigid_grid = ours.offset_predictor.offset_predictor.bias.detach()
  deviation = our_raw - rigid_grid.view(1, -1, 1, 1)
  print(f"  offset_l2 by target, on these randomized weights:")
  print(f"    deviation (default) = {offset_l2_cost(deviation).item():>8.4f}  "
        f"departure from the rigid grid")
  print(f"    raw                 = {offset_l2_cost(our_raw).item():>8.4f}  "
        f"minimised by putting every part on one centre")
  print(f"    reference           = "
        f"{offset_l2_cost(ours._last_reference_offsets).item():>8.4f}  "
        f"minimised at the grid's top-left corner")

  ref_cost = OffsetL2Cost()(ref_out["offsets"])
  ours_cost_reference_target = offset_l2_cost(ours._last_reference_offsets)
  ours_cost_raw_target = offset_l2_cost(our_raw)
  report("offset_l2_cost on the reference's own tensor vs OffsetL2Cost",
         (ref_cost - ours_cost_reference_target).abs().max().item(), 1e-6)

  print("\npush round-trip")
  flat = ours.flatten_prototypes().squeeze(-1).squeeze(-1)
  back = ours.unflatten_push_patch(flat)
  report("unflatten_push_patch inverts flatten_prototypes",
         (back - ref_layer.prototype_tensors).abs().max().item(), 0.0)

  # The invariant push exists for: a prototype set equal to a real (deformed) patch must
  # score cosine 1 against that patch. Inverting the reshape is necessary for that but
  # not sufficient -- a part-order mismatch inverts cleanly and still pairs each
  # prototype part with the wrong sampled location, so check the similarity itself.
  locs, _ = ours.sample_locations(features)
  stacked = ours.gather_parts(features, locs)
  sample, row, col = 1, 3, 4
  chosen = stacked[sample, :, row, col]                       # (D*ph*pw,)
  pushed = ours.unflatten_push_patch(chosen.unsqueeze(0))     # (1, D, ph, pw)
  pushed_sim = ours.similarities(features, prototypes=pushed, sample_locs=locs)
  # A perfect match does *not* score 1, and the gap is not just the 1 + 1e-5. The
  # reference's cosine puts its epsilon inside the root for the patch but adds it to the
  # norm for the prototype, so with x == p and S = sum(p^2), L = sqrt(S + eps):
  #     cos = (L^2 - eps) / (L * (L + eps) * (1 + 1e-5))
  # Asserting against that derived value rather than against a loosened tolerance is
  # what makes this a check: it would still catch a part-order or scaling error, where
  # simply widening the bound to 1e-4 would not.
  eps = 1e-4
  s = chosen.square().sum()
  length = torch.sqrt(s + eps)
  expected_cos = ((length ** 2 - eps) / (length * (length + eps) * (1 + 1e-5))).item()
  report("a pushed prototype scores the exact cosine its own patch implies",
         abs(pushed_sim[sample, 0, row, col].item() - expected_cos), 1e-6)
  print(f"    (a perfect match scores {expected_cos:.6f}, not 1: the asymmetric epsilon)")
  report("and no other location in that image scores higher",
         max(0.0, pushed_sim[sample, 0].max().item()
             - pushed_sim[sample, 0, row, col].item()), 1e-6)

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
