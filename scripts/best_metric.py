"""Best value of one flat "<split>.<name>" metric across a sweep's trials.

Logger.save flattens every metric to <split>.<name>, so a sweep's metric.name
has to match a flat key exactly. Used by sweep_status.sh; also handy alone:

    python scripts/best_metric.py saved/sweep-<id> postpush_val.hard_balanced_accuracy

Prints the best value, or "-" if no trial has logged that key yet (which for a
postpush metric just means no push epoch has happened).
"""
import glob
import json
import sys


def main() -> int:
  if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
    print(__doc__.strip(), file=sys.stderr)
    return 0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2
  sweep_dir, key = sys.argv[1], sys.argv[2]
  if "." not in key:
    print(f"metric must be <split>.<name>, got {key!r}", file=sys.stderr)
    return 2
  split, name = key.split(".", 1)
  best = None
  for path in glob.glob(f"{sweep_dir}/*/0*/metrics.json"):
    try:
      with open(path) as fh:
        metrics = json.load(fh)
    except (OSError, json.JSONDecodeError):
      continue  # a trial killed mid-write leaves a truncated file
    value = (metrics.get(split) or {}).get(name)
    if isinstance(value, (int, float)):
      best = value if best is None else max(best, value)
  print("-" if best is None else f"{best:.4f}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
