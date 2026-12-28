"""Stage a swept classifier checkpoint as a reusable backbone, with provenance.

ProtoPNet and ProtoTree both start from a trunk trained as a plain classifier on
the same data. Sweep directories get pruned, so the winner is COPIED (never
symlinked) to a stable path and its origin recorded beside it:

    saved/backbones/<dataset>_<arch>/model.pt
    saved/backbones/<dataset>_<arch>/cfg.yml
    saved/backbones/<dataset>_<arch>/source.json

Writing source.json by hand is what let three different schemas into
saved/backbones/, so this script is the only thing that should write it. It
verifies the staged copy loads through both models before declaring success --
a trunk that fails the key-set check is worth catching now, not at launch.

    python scripts/stage_backbone.py --sweep k03jfrpr --trial 3l9ksido \
        --epoch 0045 --dataset bioscan1m --arch densenet161
    python scripts/stage_backbone.py ... --dry-run

Exit: 0 staged and verified, 1 staging or verification failed, 2 bad usage.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit_backbones import audit_one  # noqa: E402  (sibling module)

NUM_CLASSES = {"bioscan1m": 506, "caninv": 494}


def main() -> int:
  ap = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--sweep", required=True, help="wandb sweep id, e.g. k03jfrpr")
  ap.add_argument("--trial", required=True, help="wandb run id of the winning trial")
  ap.add_argument("--epoch", required=True, help="epoch directory, e.g. 0045")
  ap.add_argument("--dataset", required=True, choices=sorted(NUM_CLASSES))
  ap.add_argument("--arch", required=True, help="trunk name, e.g. densenet161")
  ap.add_argument("--metric", default="val.balanced_accuracy",
                  help="flat <split>.<name> to record as the score")
  ap.add_argument("--dest", type=Path, default=None,
                  help="default saved/backbones/<dataset>_<arch>")
  ap.add_argument("--force", action="store_true", help="overwrite an existing dir")
  ap.add_argument("--dry-run", action="store_true")
  args = ap.parse_args()

  trial_dir = Path("saved") / f"sweep-{args.sweep}" / args.trial
  epoch_dir = trial_dir / args.epoch
  src_model = epoch_dir / "model.pt"
  if not src_model.is_file():
    print(f"no checkpoint at {src_model}\n"
          f"check the epoch directories: {sorted(p.name for p in trial_dir.glob('0*'))[:8]}",
          file=sys.stderr)
    return 2

  split, name = args.metric.split(".", 1)
  score = None
  metrics_path = epoch_dir / "metrics.json"
  if metrics_path.is_file():
    score = (json.loads(metrics_path.read_text()).get(split) or {}).get(name)
  if score is None:
    print(f"{args.metric} not in {metrics_path}; pass --metric with a flat "
          "<split>.<name> that this run logged", file=sys.stderr)
    return 2

  dest = args.dest or Path("saved/backbones") / f"{args.dataset}_{args.arch}"
  if dest.exists() and not args.force:
    print(f"{dest} already exists; pass --force to overwrite", file=sys.stderr)
    return 2

  source = {"sweep": args.sweep, "trial": args.trial, "epoch": args.epoch,
            args.metric.replace(".", "_"): score,
            "dataset": args.dataset, "arch": args.arch,
            "source": str(src_model)}

  if args.dry_run:
    print(f"WOULD stage {src_model} -> {dest}")
    print(json.dumps(source, indent=1))
    return 0

  dest.mkdir(parents=True, exist_ok=True)
  # Copy, never symlink: sweep dirs get pruned for disk.
  shutil.copy2(src_model, dest / "model.pt")
  cfg = trial_dir / "cfg.yml"
  if cfg.is_file():
    shutil.copy2(cfg, dest / "cfg.yml")
  else:
    print(f"warning: no cfg.yml beside {trial_dir}; the augmentation this trunk "
          "was trained under will have to be recovered from wandb", file=sys.stderr)
  (dest / "source.json").write_text(json.dumps(source, indent=1) + "\n")

  result = audit_one(dest)
  for e in result["errors"]:
    print(f"error: {e}", file=sys.stderr)
  for w in result["warnings"]:
    print(f"warn:  {w}", file=sys.stderr)
  if result["errors"]:
    return 1
  pp = result.get("protopnet", {})
  print(f"staged {dest}  arch={args.arch} out_channels={pp.get('out_channels')} "
        f"{args.metric}={score:.4f}  loads in ProtoPNet and ProtoTree")
  return 0


if __name__ == "__main__":
  sys.exit(main())
