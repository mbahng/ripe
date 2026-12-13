"""Accuracy vs success rate across ALP modality thresholds.

Success rate is the fraction of samples whose hard-routed path uses no genetic
node -- classified from the image alone. Accuracy is always hard-routed
balanced accuracy; ProtoTree soft numbers are not comparable.

Usage: python analysis/alp/frontier.py [prefix]
"""
import json
import os
import sys

prefix = sys.argv[1] if len(sys.argv) > 1 else "alpP_t"
rows = []
for d in sorted(os.listdir("saved")):
  if not d.startswith(prefix):
    continue
  path = os.path.join("saved", d, "final.json")
  if not os.path.exists(path):
    rows.append((float(d[len(prefix):]), None, None))
    continue
  f = json.load(open(path))
  rows.append((float(d[len(prefix):]), f, json.load(open(
      os.path.join("saved", d, "history.json")))))
rows.sort(key=lambda r: r[0])

hdr = (f"{'t':>5} {'val hard':>9} {'test hard':>10} {'succ val':>9} "
       f"{'succ test':>10} {'gen nodes':>10} {'proj test':>10} {'epochs':>7}")
print(hdr); print("-" * len(hdr))
for t, f, hist in rows:
  if f is None:
    print(f"{t:>5.2f} {'(running)':>9}")
    continue
  proj = f.get("projected", {}).get("test", {}).get("hard_balanced_accuracy")
  print(f"{t:>5.2f} {f['val']['hard_balanced_accuracy']:>9.4f} "
        f"{f['test']['hard_balanced_accuracy']:>10.4f} "
        f"{f['val']['success_rate']*100:>8.1f}% "
        f"{f['test']['success_rate']*100:>9.1f}% "
        f"{f['genetic_node_fraction']*100:>9.1f}% "
        f"{(f'{proj:.4f}' if proj is not None else '-'):>10} "
        f"{len(hist):>7}")

print("\nunimodal baselines: image tree 0.7777 test hard (100% success), "
      "genetic tree 0.9029 (0% success)")
