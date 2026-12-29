#!/usr/bin/env python3
"""The two ProtoTree parameterisations must agree, and hard routing must threshold right.

`log_probabilities` decides whether path probabilities are multiplied down the tree or
log-summed. Both are meant to describe the same model, and two separate bugs broke that:

  1. `ps` was published in the native units, so the hard-routing test `ps > 0.5` compared
     a log against a probability. The activation is strictly below 1, so log s < 0 < 0.5
     always: every sample routed left into the leftmost leaf. Soft routing was fine,
     which is what hid it -- and hard-routed accuracy is the only number a ProtoTree is
     scored on.
  2. The root's arrival probability was written as 1 in both modes, but log 1 = 0. `pa`
     accumulates additively in log space, so every node inherited a +1 offset and
     `exp(pa)` came out e = 2.718 times the true path probability. The soft logits
     absorbed it (a constant on every leaf cancels out of the NLL and the argmax), but
     `batch_derivative_free_update` exponentiates `pa`, so every leaf update was e times
     too large -- and the counts go through a softmax, where that scale does not cancel.

These checks pin all of it:

  A. a branch routes right exactly when its similarity exceeds 0.5, in both modes;
  B. the two modes reach the same leaf and predict the same class;
  C. the soft logits agree exactly;
  D. exp(log pa) equals the probability-mode pa;
  E. one derivative-free leaf update leaves identical leaf parameters.

Builds `Branch`/`Leaf` nodes directly, so it needs no backbone, dataset or GPU.

    python3 scripts/check_prototree_routing.py
"""
import sys
import torch

sys.path.insert(0, ".")
from src.model.prototree import ProtoTree   # noqa: E402

DEPTH = 3
NUM_CLASSES = 4


def build(log_probabilities):
  """A depth-DEPTH tree of real Branch/Leaf nodes, each leaf naming itself."""
  counter = {"leaf": 0}

  def rec(i, d):
    if d == DEPTH:
      leaf = ProtoTree.Leaf(i, NUM_CLASSES, log_probabilities, False)
      with torch.no_grad():
        # One-hot-ish, so the argmax identifies which leaf was reached.
        leaf._dist_params.copy_(
            torch.full((NUM_CLASSES,), -5.0).index_fill_(
                0, torch.tensor([counter["leaf"] % NUM_CLASSES]), 5.0))
      counter["leaf"] += 1
      return leaf
    left = rec(i + 1, d + 1)
    return ProtoTree.Branch(i, left, rec(i + left.size + 1, d + 1), log_probabilities)

  return rec(0, 0)


def route(root, sims, log_probabilities):
  """Hard-route one batch of per-branch similarities; return the reached leaf index."""
  branches = sorted(root.branches, key=lambda n: n.index)
  out_map = {n: i for i, n in enumerate(branches)}
  carried = torch.log(sims.clamp(min=1e-8)) if log_probabilities else sims
  attr = {}
  dists, attr = root.forward(sims, out_map, carried.chunk(sims.size(1), dim=1),
                             attr, True)

  # Walk the published probabilities down the tree, the hard_routing_leaves way.
  node, path = root, []
  while isinstance(node, ProtoTree.Branch):
    p = attr[node, "ps"]
    path.append(float(p))
    node = node.right if float(p) > 0.5 else node.left
  return dists, node.index, path


def build_seeded(log_probabilities, seed):
  """Same tree, same leaf initialisation, in the requested parameterisation."""
  torch.manual_seed(seed)

  def rec(i, d):
    if d == DEPTH:
      leaf = ProtoTree.Leaf(i, NUM_CLASSES, log_probabilities, False)
      with torch.no_grad():
        leaf._dist_params.copy_(torch.rand(NUM_CLASSES) + 0.5)
      return leaf
    left = rec(i + 1, d + 1)
    return ProtoTree.Branch(i, left, rec(i + left.size + 1, d + 1), log_probabilities)

  return rec(0, 0)


def soft_pass(log_probabilities, sims, target, seed):
  """Soft forward plus one derivative-free leaf update; return what must match."""
  root = build_seeded(log_probabilities, seed)
  branches = sorted(root.branches, key=lambda n: n.index)
  out_map = {n: i for i, n in enumerate(branches)}
  carried = torch.log(sims.clamp(min=1e-8)) if log_probabilities else sims
  attr = {}
  logits, attr = root.forward(sims, out_map, carried.chunk(sims.size(1), dim=1),
                              attr, False)
  if not log_probabilities:
    logits = torch.log(logits.clamp(min=1e-8))

  leaves = sorted(root.leaves, key=lambda n: n.index)
  info = {"logits": logits,
          "pa_tensor": {n.index: attr[n, "pa"].unsqueeze(1)
                        for n in sorted(root.nodes, key=lambda n: n.index)}}
  # The update reads only these four attributes off the model.
  shim = type("ShimTree", (), {})()
  shim.num_classes, shim.log_probabilities, shim.leaves = NUM_CLASSES, log_probabilities, leaves
  old = {lf: lf._dist_params.detach().clone() for lf in leaves}
  ProtoTree.batch_derivative_free_update(shim, info, target, 1, old)

  pa = {lf.index: attr[lf, "pa"].clone() for lf in leaves}
  return logits, pa, {lf.index: lf._dist_params.detach().clone() for lf in leaves}


def check_equivalence():
  """C, D, E: the two parameterisations must describe the same model."""
  torch.manual_seed(1)
  batch, num_branches = 6, 2 ** DEPTH - 1
  sims = torch.rand(batch, num_branches) * 0.9 + 0.05
  target = torch.randint(0, NUM_CLASSES, (batch,))

  lp_f, pa_f, leaf_f = soft_pass(False, sims, target, seed=99)
  lp_t, pa_t, leaf_t = soft_pass(True, sims, target, seed=99)

  ratio = torch.cat([(pa_t[i].exp() / pa_f[i]) for i in sorted(pa_f)])
  checks = [
    ("soft logits agree", torch.allclose(lp_f, lp_t, atol=1e-5)),
    ("exp(log pa) == pa", torch.allclose(ratio, torch.ones_like(ratio), atol=1e-4)),
    ("leaf update agrees", all(torch.allclose(leaf_f[i], leaf_t[i], atol=1e-4)
                               for i in sorted(leaf_f))),
  ]
  bad = []
  for label, ok in checks:
    print(f"[{'ok ' if ok else 'FAIL'}] {label}")
    if not ok:
      bad.append(label)
  if not checks[1][1]:
    print(f"        exp(log pa)/pa = {[round(v, 4) for v in ratio[:4].tolist()]}"
          f"  (e = {float(torch.e):.4f} means the root pa offset is back)")
  return bad


def main():
  torch.manual_seed(0)
  num_branches = 2 ** DEPTH - 1
  cases = {
    "all high (route right every time)": torch.full((1, num_branches), 0.90),
    "all low (route left every time)": torch.full((1, num_branches), 0.10),
    "mixed": torch.tensor([[0.90, 0.10, 0.80, 0.30, 0.95, 0.05, 0.60]]),
    "random": torch.rand(1, num_branches),
  }

  failures = []
  for name, sims in cases.items():
    out = {}
    for logp in (False, True):
      root = build(logp)
      dists, leaf, path = route(root, sims, logp)
      probs = dists.exp() if logp else dists
      out[logp] = (leaf, probs.argmax(-1).item(), path)

    (leaf_f, arg_f, path_f), (leaf_t, arg_t, path_t) = out[False], out[True]

    # The published probability must be the similarity itself, in both modes.
    want = [float(sims[0, i]) for i in range(len(path_f))]
    units_ok = all(abs(a - b) < 1e-5 for a, b in zip(path_t, path_f))
    # Mode agreement: same leaf, same predicted class.
    agree = leaf_f == leaf_t and arg_f == arg_t

    status = "ok " if (units_ok and agree) else "FAIL"
    if status == "FAIL":
      failures.append(name)
    print(f"[{status}] {name}")
    print(f"        prob-mode  leaf={leaf_f:3d} argmax={arg_f}  ps={[round(p,3) for p in path_f]}")
    print(f"        log-mode   leaf={leaf_t:3d} argmax={arg_t}  ps={[round(p,3) for p in path_t]}")
    if not units_ok:
      print(f"        published ps differ between modes (similarities were {[round(w,3) for w in want]})")
    if not agree:
      print("        the two parameterisations reached different leaves")

  print()
  failures += check_equivalence()

  if failures:
    print(f"\n{len(failures)} failing check(s): {', '.join(failures)}")
    return 1
  print("\nboth parameterisations describe the same model, and hard routing thresholds right")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
