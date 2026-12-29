"""Prototype regularization terms, transcribed from the protopnext reference.

Source: `~/Research/protopnext-image-genetic/protopnet/losses.py` at commit 6a08b99
(`OrthogonalityLoss`, `GrassmannianOrthogonalityLoss`, `OffsetL2Cost`). Each function
here reproduces the reference expression literally and returns the *unweighted* term;
the trainer multiplies by the coefficient from `run.loss.<term>`, so the sign
convention lives in the config, not here.

`scripts/check_tesnet_equivalence.py` and `scripts/check_deformable_equivalence.py`
assert these against the reference modules directly, which import in this repo's venv.
Two of the three reproduce a reference bug on purpose; both are called out below.
"""
import torch
import torch.nn.functional as F


def orthogonality_loss(prototype_tensors: torch.Tensor, num_classes: int,
                       num_prototypes_per_class: int, p: int = 2,
                       mode: str = "intra", class_major: bool = False) -> torch.Tensor:
  """Penalize prototypes within a group for being non-orthogonal.

  prototype_tensors is (P, D, ph, pw). The result is the sum over groups of the
  Frobenius norm of (G Gᵀ − I), where G holds that group's unit-normalized part
  vectors, so it is 0 exactly when every pair inside a group is orthogonal.

  **The reference's grouping is transposed, and `class_major=False` reproduces it.**
  Prototype j belongs to class ``j // num_prototypes_per_class`` -- prototypes are laid
  out class-major, which is what `prototype_class_identity` encodes and what push
  assumes. The reference reshapes to ``(num_prototypes_per_class, num_classes, ...)``
  and then permutes, so its group k holds flat indices ``{i * num_classes + k}``, whose
  classes are ``(i * num_classes + k) // num_prototypes_per_class`` -- not k. Unless the
  two counts are equal the groups are not classes, so "intra-class orthogonality" is
  computed between prototypes of *different* classes. `GrassmannianOrthogonalityLoss`
  in the same reference file reshapes the other way, ``(num_classes,
  num_prototypes_per_class, ...)``, which is the correct one; the two terms TesNet
  trains with therefore disagree with each other about the layout.

  Pass ``class_major=True`` for the grouping the name claims. It changes the number,
  so a TesNet trained with it is not reproducing the reference's runs -- which is
  exactly why it is a config key (`run.loss.orthogonality_class_major`) and defaults
  to the reference's behaviour.
  """
  if mode not in ("intra", "inter"):
    raise ValueError(f"mode must be 'intra' or 'inter', got {mode!r}")

  if class_major:
    grouped = prototype_tensors.reshape(num_classes, num_prototypes_per_class,
                                        *prototype_tensors.shape[-3:])
    permute_shape = (0, 1, 3, 4, 2)
  else:
    # The reference's own ordering. See the docstring.
    grouped = prototype_tensors.reshape(num_prototypes_per_class, num_classes,
                                        *prototype_tensors.shape[-3:])
    # "inter" is flagged as not-understood in the reference and warns on construction;
    # it is reproduced so the comparison is total, not because it should be used.
    permute_shape = (0, 1, 3, 4, 2) if mode == "inter" else (1, 0, 3, 4, 2)

  channels = prototype_tensors.shape[-3]
  # (groups, parts_in_group, channels)
  grouped = grouped.permute(*permute_shape).reshape(num_classes, -1, channels)
  grouped = F.normalize(grouped, p=2, dim=-1)

  orthogonalities = torch.bmm(grouped, grouped.transpose(-2, -1))
  orthogonalities = orthogonalities - torch.eye(
      orthogonalities.shape[-1], device=orthogonalities.device).unsqueeze(0)

  return torch.sum(torch.norm(orthogonalities, p=p, dim=(1, 2)))


def grassmannian_orthogonality_loss(prototype_tensors: torch.Tensor, num_classes: int,
                                    num_prototypes_per_class: int,
                                    normalize: bool = True,
                                    mini_batch_size: int | None = None,
                                    method: str = "gram") -> torch.Tensor:
  """Chordal distance on the Grassmannian between the per-class prototype subspaces.

  Each class spans a subspace of latent space; this is the summed pairwise Frobenius
  distance between the orthogonal projection matrices onto those subspaces, scaled by
  1/sqrt(2), as in the TesNet paper.

  **The term is positive when subspaces coincide and zero when they are orthogonal, so
  its coefficient must be negative** to push them apart -- the reference's own
  constructor emits a warning saying exactly this, and TesNet's default is -1e-6.

  **Use `method="gram"` at this repo's scale; the reference's own method does not fit.**
  The reference materializes pairwise differences of the flattened (D, D) projection
  matrices, a (K, K, D²) tensor -- 16.8 GB at K=506, D=128, which OOMs outright. Its
  `mini_batch_size` does **not** fix that under backprop, which is the trap: autograd
  retains every block's difference tensor, so the total retained is the same K²/2 x D²
  however the loop is chunked. Measured on an RTX 5070 Ti at K=506, D=128, with the
  backward pass included:

  | method | mini_batch_size | peak |
  |---|---|---|
  | `pairwise` (reference) | 32 | 8.46 GB |
  | `pairwise` (reference) | 64 | 9.27 GB |
  | `pairwise` (reference) | 128 | 11.65 GB |
  | `pairwise` (reference) | None | OOM |
  | **`gram`** | n/a | **0.16 GB** |

  `gram` computes the same Frobenius distances through
  ‖A − B‖² = ‖A‖² + ‖B‖² − 2⟨A, B⟩, so it never builds a difference tensor at all:
  one (K, K) Gram matrix instead of a (K, K, D²) one. It is the same function, and
  `scripts/check_tesnet_equivalence.py` asserts it against both the reference and the
  literal path. Masked-out entries are set to 1 before the square root rather than
  after, because the diagonal is exactly zero and sqrt'(0) is infinite -- multiplying
  by the mask afterwards would give 0 x inf = NaN in the backward pass.
  """
  grouped = prototype_tensors.reshape(num_classes, num_prototypes_per_class,
                                      *prototype_tensors.shape[-3:])
  channels = prototype_tensors.shape[-3]
  grouped = grouped.permute(0, 1, 3, 4, 2).reshape(num_classes, -1, channels)
  if normalize:
    grouped = F.normalize(grouped, p=2, dim=-1)

  # (K, D, D), the projection matrix onto each class's span
  projections = grouped.transpose(-2, -1) @ grouped
  flat = projections.reshape(num_classes, -1)
  dtype, device = flat.dtype, flat.device
  scaling = 1 / torch.sqrt(torch.tensor(2.0, dtype=dtype, device=device))

  if method not in ("gram", "pairwise"):
    raise ValueError(f"method must be 'gram' or 'pairwise', got {method!r}")

  if method == "gram":
    # ||A - B||_F^2 = ||A||^2 + ||B||^2 - 2<A, B>, over the flattened projections.
    gram = flat @ flat.transpose(0, 1)
    sq_norms = torch.diagonal(gram)
    sq = (sq_norms.unsqueeze(1) + sq_norms.unsqueeze(0) - 2 * gram).clamp(min=0)
    mask = torch.triu(torch.ones_like(sq), diagonal=1).to(dtype=dtype, device=device)
    # Set the discarded entries to 1 *before* the root: the diagonal is exactly 0 and
    # sqrt has an infinite derivative there, so masking afterwards would backprop NaN.
    sq = torch.where(mask > 0, sq, torch.ones_like(sq))
    return scaling * (sq.sqrt() * mask).sum()

  if mini_batch_size is None:
    differences = flat.unsqueeze(1) - flat.unsqueeze(0)
    distances = torch.norm(differences, dim=2, p=2)
    mask = torch.triu(torch.ones_like(distances), diagonal=1).to(dtype=dtype, device=device)
    return scaling * (distances * mask).sum()

  num_batches = (num_classes + mini_batch_size - 1) // mini_batch_size
  total = torch.zeros((), dtype=dtype, device=device)
  for bi in range(num_batches):
    si, ei = bi * mini_batch_size, min((bi + 1) * mini_batch_size, num_classes)
    block_i = flat[si:ei]
    for bj in range(bi, num_batches):
      sj, ej = bj * mini_batch_size, min((bj + 1) * mini_batch_size, num_classes)
      block_j = flat[sj:ej]
      distances = torch.norm(block_i.unsqueeze(1) - block_j.unsqueeze(0), dim=2, p=2)
      if bi == bj:
        mask = torch.triu(torch.ones_like(distances), diagonal=1)
      else:
        mask = torch.ones_like(distances)
      total = total + (distances * mask.to(dtype=dtype, device=device)).sum()
  return scaling * total


def offset_l2_cost(offsets: torch.Tensor) -> torch.Tensor:
  """Mean L2 norm of each sample's flattened offset field.

  **Pass the predictor's raw offsets.** The reference computes this on the tensor its
  deformable prototype layer puts in `output_dict["offsets"]`, and that tensor is not
  the raw offsets: `_offsets_to_sample_locs` adds the latent grid index and divides by
  H-1 *in place*, through a view that aliases the predictor's output, so what reaches
  the cost is the normalized sample position in [0, 1]. Penalizing that pulls every
  sample point toward the top-left corner of the latent grid rather than toward no
  deformation. `src/model/deformable.py` keeps a clone taken before the mutation and
  passes that, which is the quantity the paper describes; the equivalence script
  measures both and records the gap.
  """
  return offsets.reshape(offsets.shape[0], -1).norm(dim=1).mean()
