"""Prune sweep output: drop dead trials, keep the best few, thin their epochs.

A finished sweep is mostly waste. Trials that never started, died at epoch 1,
or were abandoned by the gate hold checkpoints nobody will ever load, and even a
winning trial keeps a 45-350 MB model.pt for every one of its 76 epochs.

What it keeps, per sweep:

  - the top --keep-top trials by that sweep's own metric.name, read from
    sweep.yml, so ProtoTree sweeps rank by postpush_val and the rest by val
  - inside a kept trial: epoch 0, every --every-th epoch, the best-val epoch,
    the epoch carrying the test metrics, and the last epoch
  - metrics.json everywhere -- it is tiny and it is what the model registry and
    every accuracy claim in `.claude/docs/` are rebuilt from

**Dry run by default.** --execute is required to delete anything, refuses while
any job of yours is in the queue, and writes the plan to JSON first.

    python scripts/clean_runs.py                       # the plan, deletes nothing
    python scripts/clean_runs.py --json plan.json
    python scripts/clean_runs.py --execute --json plan.json

Exit: 0 planned or executed, 1 refused (jobs running), 2 bad usage.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

EPOCH_RE = re.compile(r'^\d+$')


def du(path: Path) -> int:
  total = 0
  for root, _, files in os.walk(path):
    for f in files:
      try:
        total += os.path.getsize(os.path.join(root, f))
      except OSError:
        pass
  return total


def human(n: int) -> str:
  for unit in ("B", "K", "M", "G", "T"):
    if abs(n) < 1024 or unit == "T":
      return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
    n /= 1024.0
  return f"{n:.1f}T"


def sweep_metric(sweep_dir: Path) -> tuple[str, str]:
  """(split, name) the sweep ranks by; falls back to val.balanced_accuracy."""
  f = sweep_dir / "sweep.yml"
  if f.is_file():
    try:
      spec = yaml.safe_load(f.read_text()) or {}
      name = ((spec.get("metric") or {}).get("name") or "")
      if "." in name:
        split, metric = name.split(".", 1)
        return split, metric
    except (OSError, yaml.YAMLError):
      pass
  return "val", "balanced_accuracy"


def epochs_of(trial: Path) -> list[Path]:
  try:
    return sorted((Path(e.path) for e in os.scandir(trial)
                   if e.is_dir() and EPOCH_RE.match(e.name)), key=lambda p: p.name)
  except OSError:
    return []


def read_metrics(epoch: Path) -> dict:
  f = epoch / "metrics.json"
  if not f.is_file():
    return {}
  try:
    return json.loads(f.read_text())
  except (OSError, json.JSONDecodeError):
    return {}            # a trial killed mid-write leaves a truncated file


def protected_epochs(root: Path) -> set[tuple[str, str, str]]:
  """(sweep, trial, epoch) triples a staged backbone was taken from.

  Staging copies rather than symlinks, so the artifact survives either way --
  but keeping the source epoch is what lets the registry's numbers be
  re-derived instead of merely believed.
  """
  out = set()
  for src in (root / "backbones").glob("*/source.json"):
    try:
      s = json.loads(src.read_text())
    except (OSError, json.JSONDecodeError):
      continue
    if s.get("sweep") and s.get("trial") and s.get("epoch") is not None:
      out.add((str(s["sweep"]), str(s["trial"]), str(s["epoch"]).zfill(4)))
    # Also parse the `source` path. The schemas vary -- the staged image
    # ProtoPNet records the sweep *name* in `sweep` and carries no `trial` at
    # all -- so the triple above misses it and the only reliable locator is the
    # path itself.
    m = re.search(r'sweep-([A-Za-z0-9]+)/([A-Za-z0-9]+)/(\d+)', str(s.get("source", "")))
    if m:
      out.add((m.group(1), m.group(2), m.group(3).zfill(4)))
  return out


def classify(trial: Path, split: str, metric: str, num_classes: int | None):
  """(best_val, best_epoch, reason_if_dead). reason is None for a live trial."""
  eps = epochs_of(trial)
  if not eps:
    return None, None, "never started (no epoch directory)"
  best, best_ep, has_metrics = None, None, False
  for e in eps:
    m = read_metrics(e)
    if m:
      has_metrics = True
    v = (m.get(split) or {}).get(metric)
    if v is None:                      # postpush_* only exists on push epochs
      v = (m.get("val") or {}).get(metric)
    if isinstance(v, (int, float)) and (best is None or v > best):
      best, best_ep = v, e.name
  if not has_metrics:
    return None, None, f"died at startup ({len(eps)} epoch dirs, no metrics)"
  if best is None:
    return None, None, f"no {split}.{metric} ever logged"
  if num_classes and best <= 2.0 / num_classes:
    return best, best_ep, f"never learned (best {best:.4f} ~ chance 1/{num_classes})"
  return best, best_ep, None


def plan_sweep(sweep: Path, keep_top: int, every: int,
               protect: set[tuple[str, str, str]],
               keep_whole: set[str] = frozenset()) -> dict:
  sid = sweep.name.removeprefix("sweep-")
  split, metric = sweep_metric(sweep)
  base = sweep / "base.yml"
  num_classes = None
  if base.is_file():
    try:
      cfg = yaml.safe_load(base.read_text()) or {}
      num_classes = (((cfg.get("run") or {}).get("model") or {}).get("num_classes"))
    except (OSError, yaml.YAMLError):
      pass

  trials, dead = [], []
  for entry in sorted(os.scandir(sweep), key=lambda e: e.name):
    if not entry.is_dir() or entry.name == "wandb":
      continue
    trial = Path(entry.path)
    best, best_ep, reason = classify(trial, split, metric, num_classes)
    if reason:
      dead.append({"path": str(trial), "reason": reason, "bytes": du(trial)})
    else:
      trials.append({"path": str(trial), "trial": entry.name,
                     "best": best, "best_epoch": best_ep})

  trials.sort(key=lambda r: -r["best"])
  keep, drop = trials[:keep_top], trials[keep_top:]
  # Promote any explicitly protected trial out of the drop list.
  promoted = [r for r in drop if r["path"].rstrip("/") in keep_whole]
  if promoted:
    keep += promoted
    drop = [r for r in drop if r not in promoted]
  dead = [d for d in dead if d["path"].rstrip("/") not in keep_whole]
  for r in drop:
    r["reason"] = f"not in the top {keep_top} ({r['best']:.4f})"
    r["bytes"] = du(Path(r["path"]))
  dead += drop

  thin = []
  for r in keep:
    if r["path"].rstrip("/") in keep_whole:
      r["kept_epochs"] = r["total_epochs"] = len(epochs_of(Path(r["path"])))
      r["protected"] = True
      continue                      # keep every epoch of a protected trial
    trial = Path(r["path"])
    eps = epochs_of(trial)
    names = [e.name for e in eps]
    keep_names = set()
    if names:
      keep_names.add(names[0])                      # the initialisation
      keep_names.add(names[-1])                     # where training actually ended
    keep_names.update(n for i, n in enumerate(names) if i % every == 0)
    if r["best_epoch"]:
      keep_names.add(r["best_epoch"])               # the one you would stage
    for e in eps:
      if (m := read_metrics(e)) and "test" in m:
        keep_names.add(e.name)                      # the only test pass there is
      if (sid, trial.name, e.name) in protect:
        keep_names.add(e.name)                      # a staged backbone came from here
    for e in eps:
      if e.name not in keep_names:
        # metrics.json stays; only the weights go.
        files = [str(f) for f in e.iterdir() if f.is_file() and f.name != "metrics.json"]
        if files:
          thin.append({"epoch": str(e), "files": files,
                       "bytes": sum(os.path.getsize(f) for f in files
                                    if os.path.exists(f))})
    r["kept_epochs"] = len(keep_names)
    r["total_epochs"] = len(names)
  return {"sweep": sid, "metric": f"{split}.{metric}", "keep": keep,
          "delete": dead, "thin": thin}


def main() -> int:
  ap = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--root", type=Path, default=Path("saved"))
  ap.add_argument("--keep-top", type=int, default=3)
  ap.add_argument("--every", type=int, default=5)
  ap.add_argument("--sweep", action="append", default=[],
                  help="only this sweep id; repeatable (default: all)")
  ap.add_argument("--protect", action="append", default=[],
                  help="substring of a path never to touch; repeatable")
  ap.add_argument("--protect-from", type=Path,
                  help="file of trial paths to keep whole, one per line. Use it "
                       "for the trials the model registry (`.claude/docs/model-registry.md`) cites: they "
                       "were picked by test accuracy, while this ranks by the "
                       "sweep's own val metric, so four of them fall outside "
                       "the top 3 and would otherwise go.")
  ap.add_argument("--json", type=Path, help="write the plan here")
  ap.add_argument("--execute", action="store_true",
                  help="actually delete. Refuses while any job is queued.")
  args = ap.parse_args()
  if not args.root.is_dir():
    print(f"not a directory: {args.root}", file=sys.stderr)
    return 2
  if args.every < 1 or args.keep_top < 1:
    print("--every and --keep-top must be >= 1", file=sys.stderr)
    return 2

  if args.execute:
    try:
      q = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h"],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
      q = ""
    if q:
      print(f"refusing: {len(q.splitlines())} job(s) still queued or running. "
            "A sweep writing into saved/ while this deletes is how you lose a "
            "trial that was fine.", file=sys.stderr)
      return 1

  protect = protected_epochs(args.root)
  keep_whole = set()
  if args.protect_from:
    if not args.protect_from.is_file():
      print(f"not a file: {args.protect_from}", file=sys.stderr)
      return 2
    keep_whole = {l.strip().rstrip("/") for l in args.protect_from.read_text().splitlines()
                  if l.strip() and not l.startswith("#")}
    print(f"protecting {len(keep_whole)} trial(s) listed in {args.protect_from}")
  sweeps = sorted(d for d in args.root.glob("sweep-*") if d.is_dir())
  if args.sweep:
    sweeps = [s for s in sweeps if s.name.removeprefix("sweep-") in args.sweep]

  plans, freed, kept = [], 0, 0
  for s in sweeps:
    p = plan_sweep(s, args.keep_top, args.every, protect, keep_whole)
    if args.protect and any(x in str(s) for x in args.protect):
      p["delete"], p["thin"] = [], []
      p["protected"] = True
    plans.append(p)
    freed += sum(d["bytes"] for d in p["delete"]) + sum(t["bytes"] for t in p["thin"])
    kept += len(p["keep"])

  print(f"{'sweep':<12} {'metric':<38} {'keep':>4} {'drop':>5} {'thin':>5} {'frees':>8}")
  for p in plans:
    size = sum(d["bytes"] for d in p["delete"]) + sum(t["bytes"] for t in p["thin"])
    print(f"{p['sweep']:<12} {p['metric']:<38} {len(p['keep']):>4} "
          f"{len(p['delete']):>5} {len(p['thin']):>5} {human(size):>8}")
  print(f"\n{len(plans)} sweeps, keeping {kept} trials, "
        f"reclaiming {human(freed)}")
  print(f"{len(protect)} epoch(s) protected as a staged backbone's source")

  if args.json:
    args.json.write_text(json.dumps(plans, indent=1) + "\n")
    print(f"plan written to {args.json}")

  if not args.execute:
    print("\nDRY RUN -- nothing deleted. Re-run with --execute to apply.")
    return 0

  for p in plans:
    for d in p["delete"]:
      shutil.rmtree(d["path"], ignore_errors=True)
    for t in p["thin"]:
      for f in t["files"]:
        try:
          os.remove(f)
        except OSError:
          pass
  print(f"\nDELETED. Reclaimed about {human(freed)}.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
