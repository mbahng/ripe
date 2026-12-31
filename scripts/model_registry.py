"""Scan saved/ and report the best val and test accuracy of every trained model.

Builds the registry that the model table in `.claude/docs/model-registry.md` is generated from, so the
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

  peak_val, peak_epoch, test, test_epoch, final_val, n = None, None, None, None, None, 0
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
    if isinstance(v, (int, float)) and (peak_val is None or v > peak_val):
      peak_val, peak_epoch = v, os.path.basename(ed)
    t = (m.get("test") or {}).get(key)
    if isinstance(t, (int, float)):
      # The trainer evaluates on test once, at the end. Keep the val of that
      # same epoch: pairing a peak val with a final test invents a val/test gap.
      test, test_epoch = t, os.path.basename(ed)
      if isinstance(v, (int, float)):
        final_val = v
  if peak_val is None:
    return None
  return {"path": str(run), "model": name, "metric": key,
          "backbone": model.get("backbone", ""),
          "dataset": dataset.get("name", ""),
          "modality": dataset.get("modality", "image"),
          # Without this the table silently compares class counts. rank and
          # min_samples change how many species survive, so a min_samples=400
          # resnet18 scoring 0.9677 is not the 506-species 0.8258 model.
          "num_classes": model.get("num_classes"),
          "min_samples": dataset.get("min_samples"),
          "depth": model.get("depth"), "epochs": n,
          "val": final_val if final_val is not None else peak_val,
          "peak_val": peak_val, "peak_val_epoch": peak_epoch,
          "test": test, "test_epoch": test_epoch}


def scan_final(run: Path) -> dict | None:
  """ALP and CAL do not go through Trainer/Logger, so they have no epoch dirs.

  Both write a final.json instead, and they disagree about its shape: ALP stores
  {"val": ..., "test": ...} keyed by the hard metric, while CAL stores an
  {"alpha_sweep": {alpha: entry}} whose entries carry the *deployed* accuracy --
  the image answer where it abstains, the fused answer elsewhere, which is the
  only one of CAL's three accuracies that describes the deployed system.
  """
  fp = run / "final.json"
  if not fp.is_file():
    return None
  try:
    f = json.loads(fp.read_text())
  except (OSError, json.JSONDecodeError):
    return None

  base = {"path": str(run), "backbone": "", "dataset": "bioscan1m",
          "modality": "image+gen", "depth": None, "epochs": None,
          "num_classes": 506, "min_samples": 27,
          "peak_val_epoch": "final", "test_epoch": "final"}

  if "alpha_sweep" in f:
    # Report the operating point with the best deployed accuracy.
    best = None
    for alpha, e in (f["alpha_sweep"] or {}).items():
      if not isinstance(e, dict):
        continue
      acc = e.get("deployed_balanced_accuracy")
      if isinstance(acc, (int, float)) and (best is None or acc > best[1]):
        best = (alpha, acc, e)
    if best is None:
      return None
    alpha, acc, e = best
    return {**base, "model": "cal", "metric": "deployed_balanced_accuracy",
            "val": None, "peak_val": None, "test": acc, "success_rate": e.get("success_rate"),
            "note": f"alpha={alpha}, coverage={e.get('coverage')}"}

  val, test = f.get("val") or {}, f.get("test") or {}
  key = HARD if HARD in val else PLAIN
  if key not in val:
    return None
  # final.json holds the FINAL epoch. The best val epoch and the success rate
  # are only in history.json, which is why the registry's 0.8077 for
  # alpN_t0.9_balleaf did not match final.json's 0.8054.
  peak_val, success = val[key], None
  hp = run / "history.json"
  if hp.is_file():
    try:
      hist = json.loads(hp.read_text())
    except (OSError, json.JSONDecodeError):
      hist = []
    vals = [e.get(HARD) for e in hist if isinstance(e, dict)
            and isinstance(e.get(HARD), (int, float))]
    if vals:
      peak_val = max(peak_val, max(vals))
    srs = [e.get("success_rate") for e in hist if isinstance(e, dict)
           and isinstance(e.get("success_rate"), (int, float))]
    if srs:
      success = srs[-1]            # the rate at the end, matching the test row
  return {**base, "model": "alp", "metric": key,
          "val": val[key], "peak_val": peak_val, "test": test.get(key),
          "success_rate": success,
          "note": (f"genetic_nodes={f['genetic_node_fraction']:.3f}"
                   if isinstance(f.get("genetic_node_fraction"), float) else "")}


def walk(root: Path):
  """Runs live either at saved/<name>/ or saved/sweep-<id>/<trial>/."""
  for entry in sorted(os.scandir(root), key=lambda e: e.name):
    if not entry.is_dir() or entry.name == "backbones":
      continue
    p = Path(entry.path)
    if (r := scan_run(p)) or (r := scan_final(p)):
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
                  help="skip runs below this score (default 0: report all)")
  ap.add_argument("--classes", type=int,
                  help="only runs at this num_classes, so scores are comparable")
  ap.add_argument("--json", type=Path, help="also write the full records here")
  args = ap.parse_args()
  if not args.root.is_dir():
    print(f"not a directory: {args.root}", file=sys.stderr)
    return 2

  def rank(r):
    return r.get("test") or r.get("val") or r.get("peak_val") or 0.0
  rows = [r for r in walk(args.root) if rank(r) >= args.min_val
          and (args.classes is None or r.get("num_classes") == args.classes)]
  rows.sort(key=lambda r: -rank(r))
  if args.json:
    args.json.write_text(json.dumps(rows, indent=1) + "\n")

  fmt = lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else "-"
  print(f"{'model':<10} {'backbone':<13} {'mod':<9} {'cls':>4} {'val':>7} "
        f"{'test':>7} {'peak':>7} {'succ':>6}  path")
  for r in rows:
    sr = r.get("success_rate")
    succ = f"{sr * 100:.1f}%" if isinstance(sr, (int, float)) else "-"
    print(f"{r['model']:<10} {r['backbone']:<13} {r['modality'][:9]:<9} "
          f"{str(r.get('num_classes') or '?'):>4} "
          f"{fmt(r.get('val')):>7} {fmt(r.get('test')):>7} "
          f"{fmt(r.get('peak_val')):>7} {succ:>6}  {r['path']}")
  print("\nval and test are the SAME epoch (the trainer tests once, at the end); "
        "peak is the best val epoch.")
  print(f"{len(rows)} runs "
        f"(prototree in {HARD}, others in {PLAIN})")
  return 0


if __name__ == "__main__":
  sys.exit(main())
