"""Audit every staged backbone: does it load, through the real code path, consistently?

ProtoPNet and ProtoTree both load a trunk the same way -- re-prefix a flat
classifier state_dict onto `backbone.`, drop the classifier head, then require
the key set to match exactly. This walks saved/backbones/ and exercises that
path for every staged trunk, so a checkpoint that would fail at launch fails
here instead.

The prototype layer is built deliberately small: backbone loading is a property
of the trunk's key set alone, so a 1-prototype-per-class ProtoPNet and a depth-3
ProtoTree test exactly what a production config would.

    python scripts/audit_backbones.py                 # table
    python scripts/audit_backbones.py --json          # machine-readable
    python scripts/audit_backbones.py --dir saved/backbones

Exit: 0 every trunk loads and is fully documented, 1 otherwise, 2 bad usage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.model.protopnet import ProtoPNet  # noqa: E402
from src.model.prototree import ProtoTree  # noqa: E402

# .claude/docs/cluster.md, "Staging backbones": source.json keeps a checkpoint traceable after
# its sweep dir is pruned. Two ways to identify the origin are equally good, and
# demanding the first of a hand-run artifact is how this check first produced
# false positives -- a model trained outside a sweep has no sweep or trial id.
ORIGIN_SWEEP = ("sweep", "trial", "epoch")   # a sweep trial
ORIGIN_PATH = ("source", "run")              # a path or named run, for hand-runs
ALWAYS = ("dataset", "arch")
# The score is recorded under a metric-specific key, since what counts as the
# score differs by model (ProtoTree is always hard-routed balanced accuracy).
SCORE_KEYS = ("val_balanced_accuracy", "val_hard_balanced_accuracy",
              "test_hard_balanced_accuracy", "score")

NUM_CLASSES = {"bioscan1m": 506, "caninv": 494}

# A full trained model, not a trunk. These are loaded as `checkpoint`, never as
# `backbone_checkpoint`, so the trunk key-set check does not apply to them.
MODEL_MARKERS = ("prototype_vectors", "add_on_layers", "last_layer", "_root")


def classify(state: dict) -> str:
  if any(any(k.startswith(m) or f".{m}" in k for m in MODEL_MARKERS) for k in state):
    return "model"
  return "trunk"


def dataset_of(name: str, source: dict) -> str:
  if source.get("dataset") in NUM_CLASSES:
    return source["dataset"]
  for ds in NUM_CLASSES:
    if ds in name:
      return ds
  return "bioscan1m"  # the _506 dirs predate the dataset field; all are bioscan


def arch_of(name: str, source: dict) -> str:
  if source.get("arch"):
    return source["arch"]
  # resnet34_506 / resnet50_caninv_494_v3 -> resnet34 / resnet50
  for part in name.split("_"):
    if part.startswith(("resnet", "vgg", "densenet", "convnext")) or part == "geneticcnn":
      return part
  return ""


def audit_one(d: Path) -> dict:
  out: dict = {"name": d.name, "errors": [], "warnings": []}
  ckpt = d / "model.pt"
  if not ckpt.is_file():
    out["errors"].append("no model.pt")
    return out

  src_path = d / "source.json"
  source = {}
  if not src_path.is_file():
    out["errors"].append("no source.json: this checkpoint is untraceable once "
                         "its sweep dir is pruned")
  else:
    try:
      source = json.loads(src_path.read_text())
    except json.JSONDecodeError as e:
      out["errors"].append(f"source.json does not parse: {e}")

  state = torch.load(ckpt, map_location="cpu", weights_only=True)
  out["kind"] = classify(state)
  out["tensors"] = len(state)
  arch = arch_of(d.name, source)
  dataset = dataset_of(d.name, source)
  out["arch"], out["dataset"] = arch, dataset

  if source:
    missing = [k for k in ALWAYS if not source.get(k)]
    if not any(source.get(k) for k in SCORE_KEYS):
      missing.append("score")
    if not (all(source.get(k) for k in ORIGIN_SWEEP)
            or any(source.get(k) for k in ORIGIN_PATH)):
      missing.append("origin (either sweep+trial+epoch, or source)")
    if missing:
      out["warnings"].append(f"source.json is missing {', '.join(missing)}")

  if out["kind"] == "model":
    out["note"] = "full model -- loaded as `checkpoint`, not `backbone_checkpoint`"
    return out
  if not arch:
    out["errors"].append(f"cannot tell the architecture from {d.name!r} or source.json")
    return out

  classes = NUM_CLASSES[dataset]
  # geneticcnn's "image" is (4, 1, length), so img_size carries the barcode
  # length rather than a square side -- same convention in both models.
  img_size = int(source.get("dna_length", 720)) if arch == "geneticcnn" else 224

  for label, build in (
      ("protopnet", lambda: ProtoPNet(img_size=img_size, backbone=arch,
                                      prototype_shape=(classes, 128, 1, 1),
                                      num_classes=classes,
                                      backbone_checkpoint=str(ckpt))),
      ("prototree", lambda: ProtoTree(img_size=img_size, backbone=arch, depth=3,
                                      num_classes=classes,
                                      backbone_checkpoint=str(ckpt))),
  ):
    try:
      model = build()
      trunk = sum(1 for _ in model.backbone.parameters())
      out[label] = {"loaded": True, "trunk_param_tensors": trunk,
                    "out_channels": int(model.backbone.out_channels),
                    "conv_info": hasattr(model.backbone, "conv_info")}
    except Exception as e:  # the strict key-set check is what we want to see
      out[label] = {"loaded": False}
      out["errors"].append(f"{label}: {type(e).__name__}: {str(e)[:220]}")

  pp, pt = out.get("protopnet", {}), out.get("prototree", {})
  if pp.get("loaded") and pt.get("loaded") and pp != pt:
    out["errors"].append(f"the two models disagree about this trunk: {pp} vs {pt}")
  if pp.get("loaded") and not pp.get("conv_info"):
    out["errors"].append("backbone has no conv_info(); ProtoPNet needs it for the "
                         "receptive field and prototype visualisation")
  return out


def main() -> int:
  ap = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--dir", type=Path, default=Path("saved/backbones"))
  ap.add_argument("--json", action="store_true")
  args = ap.parse_args()
  if not args.dir.is_dir():
    print(f"not a directory: {args.dir}", file=sys.stderr)
    return 2

  results = [audit_one(d) for d in sorted(args.dir.iterdir()) if d.is_dir()]
  if args.json:
    print(json.dumps(results, indent=1))
    return 1 if any(r["errors"] for r in results) else 0

  print(f"{'backbone':<34} {'kind':<6} {'arch':<12} {'out_ch':>7} {'tens':>5}  status")
  for r in results:
    pp = r.get("protopnet", {})
    status = "FAIL" if r["errors"] else ("warn" if r["warnings"] else "ok")
    print(f"{r['name']:<34} {r.get('kind','?'):<6} {r.get('arch',''):<12} "
          f"{pp.get('out_channels', '-'):>7} {r.get('tensors', 0):>5}  {status}")
    for e in r["errors"]:
      print(f"    error: {e}")
    for w in r["warnings"]:
      print(f"    warn:  {w}")
  bad = sum(1 for r in results if r["errors"])
  print(f"\n{len(results)} staged, {bad} with errors")
  return 1 if bad else 0


if __name__ == "__main__":
  sys.exit(main())
