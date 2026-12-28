"""Confidence-deferral frontier for ProtoTrees, matching the ProtoPNet study.

The ProtoPNet result was that CAL's question ("can the image model bound what
the genetic model would say?") is unanswerable here, while "is the image model
confident on this sample?" is, and gives a smooth frontier. This asks whether
the same holds for the two ProtoTrees.

Two things differ from the ProtoPNet version and both matter:

  - **Everything is hard-routed.** A ProtoTree's soft output is a path-weighted
    mixture over all 1024 leaves and is not what the model is for; CLAUDE.md is
    explicit that only hard-routed balanced accuracy is comparable. So the
    prediction, the confidence signal and the ensemble all come from the single
    leaf a sample actually reaches.
  - **The ensemble averages leaf distributions, not logits.** Each tree hands
    back a class distribution from its reached leaf, already normalised, so a
    convex combination is the natural analogue of the ProtoPNet logit average
    and needs no scale matching.

Usage: python prototree_variants.py
"""
import json
import math
import sys

import torch
import yaml

from src.dataset import init_dataset
from train_alp import balanced_accuracy, build_tree

OUT = open("saved/_pt_variants.txt", "w", buffering=1)


def P(*a):
  print(*a, file=OUT)
  print(*a, flush=True)


@torch.no_grad()
def collect(tree, loader, device, key):
  """Hard-routed predictions and the reached leaf's distribution, per sample."""
  tree.eval()
  nodes = tree.nodes_by_index
  # One lookup table of leaf distributions, so the per-batch work is a gather.
  leaf_ids = sorted(l.index for l in tree.leaves)
  pos = {l: i for i, l in enumerate(leaf_ids)}
  table = torch.stack([nodes[l].distribution() for l in leaf_ids]).to(device)

  dists, preds, ys, softs, paths = [], [], [], [], []
  for b in loader:
    x, y = b[key].to(device), b["y"].to(device)
    out, info = tree(x)
    leaves = tree.hard_routing_leaves(info)
    idx = torch.tensor([pos[int(l)] for l in leaves.tolist()], device=device)
    dists.append(table[idx])
    preds.append(table[idx].argmax(1))
    # The soft output is the path-probability-weighted mixture over all 1024
    # leaves. It is not the prediction -- that stays hard-routed -- but unlike
    # the reached leaf's distribution it varies per sample, which is exactly
    # what a deferral rule needs.
    softs.append(out if out.min() >= 0 else out.exp())
    # How decisively this sample was routed: the product of the winning side's
    # probability at every branch on its path. A sample that squeaked through
    # several near-0.5 splits reached its leaf by luck.
    ps = info["ps"]
    lp = torch.zeros(y.shape[0], device=device)
    for ni, p in ps.items():
      p = p.squeeze(1) if p.dim() > 1 else p
      lp = lp + torch.log(torch.maximum(p, 1 - p).clamp_min(1e-6))
    paths.append(lp / max(1, len(ps)))
    ys.append(y)
  return (torch.cat(dists), torch.cat(preds), torch.cat(ys),
          torch.cat(softs), torch.cat(paths))


def main():
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  cfg = yaml.safe_load(open("setup/cfg/alp/alp_t09_balleaf.yml"))
  # Strip random_init: that flag belongs to the ALP recipe, where the genetic
  # branch is deliberately fresh and retrained inside the fused tree. Here we
  # want the *trained* genetic ProtoTree (0.8958 val), and build_tree would
  # otherwise silently hand back untrained prototypes with zeroed leaves,
  # which evaluates at chance.
  img, icfg = build_tree({k: v for k, v in cfg["image_tree"].items()
                          if k != "random_init"})
  gen, _ = build_tree({k: v for k, v in cfg["genetic_tree"].items()
                       if k != "random_init"})
  img, gen = img.to(device), gen.to(device)

  dcfg = dict(icfg["run"]["dataset"])
  dcfg.pop("modality", None)
  dcfg.update(cfg.get("dataset_override", {}))
  splits, collate = init_dataset(dcfg)
  loaders = {n: torch.utils.data.DataLoader(splits[n], collate_fn=collate,
                                            batch_size=96, num_workers=4)
             for n in ("val", "test")}
  K = img.num_classes

  data = {}
  for split in ("val", "test"):
    di, pi, ys, si, pathi = collect(img, loaders[split], device, "x")
    dg, pg, _, sg, _ = collect(gen, loaders[split], device, "gen")
    data[split] = (di, pi, dg, pg, ys, si, sg, pathi)
    P(f"{split}: image {balanced_accuracy(pi, ys, K):.4f}  "
      f"genetic {balanced_accuracy(pg, ys, K):.4f}  ({len(ys)} samples)")

  di, pi, dg, pg, ys, si, sg, pathi = data["test"]
  vi, vpi, vg, vpg, vys, vsi, vsg, _ = data["val"]

  # The ensemble weight is chosen on val, never on test.
  P("\nleaf-distribution ensemble, sigma weights IMAGE (chosen on val):")
  best = (-1, None)
  for s in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    a = balanced_accuracy((s * vi + (1 - s) * vg).argmax(1), vys, K)
    P(f"  sigma {s:.1f}  val {a:.4f}")
    if a > best[0]:
      best = (a, s)
  SIG = best[1]
  fused_p = (SIG * di + (1 - SIG) * dg).argmax(1)
  P(f"  -> sigma={SIG} (val {best[0]:.4f}); test fused {balanced_accuracy(fused_p, ys, K):.4f}")

  def curve(score, name, answer):
    """score: higher means more confident in image; defer the lowest fraction."""
    order = torch.argsort(score)
    n = len(ys)
    rows = []
    for q in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0):
      nq = int(q * n)
      d = torch.zeros(n, dtype=torch.bool, device=device)
      if nq:
        d[order[:nq]] = True
      rows.append((1 - q, balanced_accuracy(torch.where(d, answer, pi), ys, K)))
    P(f"{name}\n  " + "  ".join(f"{s*100:.0f}%:{a:.4f}" for s, a in rows))
    return rows

  # Confidence from the reached leaf's own distribution -- the only thing a
  # hard-routed tree actually commits to.
  top2 = di.topk(2, dim=1).values
  st2 = si.topk(2, dim=1).values
  res = {}
  P("\n--- leaf-level confidence (hard-routed leaf distribution) ---")
  P(f"  distinct values: {len(di.max(1).values.unique())} over {len(ys)} samples"
    " -- confidence is per-leaf, not per-sample")
  res["maxprob|fused"] = curve(di.max(1).values, "A  leaf maxprob", fused_p)
  res["margin|fused"] = curve(top2[:, 0] - top2[:, 1], "B  leaf margin", fused_p)
  P("\n--- per-sample confidence (soft routing) ---")
  P(f"  distinct values: {len(si.max(1).values.unique())}")
  res["soft_maxprob|fused"] = curve(si.max(1).values, "D  soft maxprob", fused_p)
  res["soft_margin|fused"] = curve(st2[:, 0] - st2[:, 1], "E  soft margin", fused_p)
  res["path|fused"] = curve(pathi, "F  path certainty", fused_p)
  res["soft_x_leaf|fused"] = curve(
      si.max(1).values * di.max(1).values, "G  soft maxprob x leaf maxprob", fused_p)
  P("\n--- deferring to the GENETIC tree ---")
  res["maxprob|genetic"] = curve(di.max(1).values, "A  maxprob", pg)
  # Conformal set-size deferral: the best rule in the ProtoPNet study (0.9392 at
  # 84.1% success, and it carries a coverage guarantee), never tested here.
  # Split-conformal LAC on the IMAGE tree alone, calibrated on val, evaluated on
  # test; defer whenever the prediction set is not a singleton. The soft output
  # is the only per-sample distribution a ProtoTree has -- leaf maxprob takes 8
  # distinct values across the split, so a set built from it is degenerate.
  P("\n--- conformal set-size deferral (LAC on the image tree's soft output) ---")
  svn = vsi / vsi.sum(1, keepdim=True).clamp_min(1e-12)
  stn = si / si.sum(1, keepdim=True).clamp_min(1e-12)
  nval = len(vys)
  cal = 1.0 - svn[torch.arange(nval, device=svn.device), vys]
  rows = []
  for alpha in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5):
    level = min(1.0, math.ceil((nval + 1) * (1 - alpha)) / nval)
    qhat = torch.quantile(cal, level, interpolation="higher")
    inset = stn >= (1.0 - qhat)
    size = inset.sum(1)
    keep = size == 1                      # a singleton set: image is sufficient
    pred = torch.where(keep, pi, fused_p)
    cov = float(inset[torch.arange(len(ys), device=ys.device), ys].float().mean())
    acc = balanced_accuracy(pred, ys, K)
    succ = float(keep.float().mean())
    rows.append((alpha, succ, acc, cov, float(size.float().mean())))
    P(f"  alpha {alpha:<5} success {succ*100:5.1f}%  accuracy {acc:.4f}  "
      f"coverage {cov:.4f} (nominal {1-alpha:.2f})  mean |set| {size.float().mean():.1f}")
  res["conformal_setsize|fused"] = [[r[1], r[2]] for r in rows]

  cor = (pi == ys).float()
  P("\n--- upper bound ---")
  res["oracle|fused"] = curve(cor + torch.rand_like(cor) * 1e-6, "H  oracle", fused_p)

  json.dump({k: [[float(a), float(b)] for a, b in v] for k, v in res.items()},
            open("saved/_pt_variants.json", "w"), indent=1)
  OUT.close()


if __name__ == "__main__":
  main()
