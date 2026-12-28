"""Scan saved/ and report the best val and test accuracy of every trained model.

Builds the registry that CLAUDE.md's model table is generated from, so the
numbers there come from metrics.json rather than from prose that can go stale.

Two things it gets right that a naive scan would not:

  - **The metric depends on the model.** A ProtoTree is only comparable in
    hard-routed balanced accuracy; everything else uses plain balanced accuracy.
    The flat key is picked from the model name in cfg.yml, not guessed.
  - **Best val and test come from different epochs.** The trainer evaluates on
    test once, at the end of training, so the test number belongs to the final
    epoch and not to the best-val one. Both epochs are reported so the gap is
    visible rather than hidden.

    python scripts/model_registry.py --root saved --json registry.json
    python scripts/model_registry.py --root saved --min-val 0.5

Exit: 0 always (an empty scan is a valid answer), 2 on bad usage.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

HARD = "hard_balanced_accuracy"
PLAIN = "balanced_accuracy"


def metric_for(model_name: str) -> str:
  return HARD if model_name == "prototree" else PLAIN


def epoch_dirs(run: Path):
  try:
    return sorted((e.path for e in os.scandir(run)
                   if e.is_dir() and e.name[:1].isdigit()), key=os.path.basename)
  except OSError:
    return []


def scan_run(run: Path) -> dict | None:
  cfg_path = run / "cfg.yml"
  if not cfg_path.is_file():
    return None
  try:
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
  except (OSError, yaml.YAMLError):
    return None
  model = ((cfg.get("run") or {}).get("model") or {})
  name = model.get("name", "")
  if not name:
    return None
  key = metric_for(name)
  dataset = ((cfg.get("run") or {}).get("dataset") or {})

  best_val, best_epoch, test, test_epoch, n = None, None, None, None, 0
  for ed in epoch_dirs(run):
    mp = Path(ed) / "metrics.json"
    if not mp.is_file():
      continue
    try:
      m = json.loads(mp.read_text())
    except (OSError, json.JSONDecodeError):
      continue  # a trial killed mid-write leaves a truncated file
    n += 1
    v = (m.get("val") or {}).get(key)
    if isinstance(v, (int, float)) and (best_val is None or v > best_val):
      best_val, best_epoch = v, os.path.basename(ed)
    t = (m.get("test") or {}).get(key)
    if isinstance(t, (int, float)):
      test, test_epoch = t, os.path.basename(ed)
  if best_val is None:
    return None
  return {"path": str(run), "model": name, "metric": key,
          "backbone": model.get("backbone", ""),
          "dataset": dataset.get("name", ""),
          "modality": dataset.get("modality", "image"),
          "depth": model.get("depth"), "epochs": n,
          "best_val": best_val, "best_val_epoch": best_epoch,
          "test": test, "test_epoch": test_epoch}


def walk(root: Path):
  """Runs live either at saved/<name>/ or saved/sweep-<id>/<trial>/."""
  for entry in sorted(os.scandir(root), key=lambda e: e.name):
    if not entry.is_dir() or entry.name == "backbones":
      continue
    p = Path(entry.path)
    if (r := scan_run(p)):
      yield r
    if entry.name.startswith("sweep-"):
      for trial in sorted(os.scandir(p), key=lambda e: e.name):
        if trial.is_dir() and trial.name != "wandb":
          if (r := scan_run(Path(trial.path))):
            r["sweep"] = entry.name.removeprefix("sweep-")
            yield r


def main() -> int:
  ap = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--root", type=Path, default=Path("saved"))
  ap.add_argument("--min-val", type=float, default=0.0,
                  help="skip runs below this best val (default 0: report all)")
  ap.add_argument("--json", type=Path, help="also write the full records here")
  args = ap.parse_args()
  if not args.root.is_dir():
    print(f"not a directory: {args.root}", file=sys.stderr)
    return 2

  rows = [r for r in walk(args.root) if r["best_val"] >= args.min_val]
  rows.sort(key=lambda r: (-r["best_val"],))
  if args.json:
    args.json.write_text(json.dumps(rows, indent=1) + "\n")

  print(f"{'model':<10} {'backbone':<13} {'mod':<5} {'val':>7} {'test':>7} "
        f"{'ep':>4}  path")
  for r in rows:
    test = f"{r['test']:.4f}" if r["test"] is not None else "-"
    print(f"{r['model']:<10} {r['backbone']:<13} {r['modality'][:5]:<5} "
          f"{r['best_val']:.4f} {test:>7} {r['epochs']:>4}  {r['path']}")
  print(f"\n{len(rows)} runs with a val score "
        f"(prototree in {HARD}, others in {PLAIN})")
  return 0


if __name__ == "__main__":
  sys.exit(main())
