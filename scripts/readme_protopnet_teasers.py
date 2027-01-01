"""Print the README teaser block for the ProtoPNet gif runs (CUB-200, BIOSCAN-1M, Canadian invertebrates).

    python scripts/readme_protopnet_teasers.py > block.md

Every number comes from the run's saved metrics, so a table never disagrees with its gif. A run that has
not finished (no test metrics in its last epoch) is skipped.
"""
import json
import os
import re

BACKBONES = [("resnet34", "ResNet-34"), ("vgg16_bn", "VGG16-BN"), ("vgg19_bn", "VGG19-BN"),
             ("densenet121", "DenseNet-121"), ("resnet152", "ResNet-152"), ("densenet161", "DenseNet-161")]
PAPER = {"vgg16_bn": 76.1, "vgg19_bn": 78.0, "resnet34": 79.2, "resnet152": 78.0, "densenet121": 80.2, "densenet161": 80.1}
DATASETS = [("cub200", "CUB-200", "pp_{b}_cub", "setup/cfg/protopnet/protopnet_{b}_cub200.yml"),
            ("bioscan1m", "BIOSCAN-1M", "pp_{b}_bioscan1m", "setup/cfg/protopnet/protopnet_{b}_bioscan1m_gif.yml"),
            ("caninv", "Canadian invertebrates", "pp_{b}_caninv", "setup/cfg/protopnet/protopnet_{b}_caninv_gif.yml")]


def epochs(run):
  return sorted(int(e) for e in os.listdir(run) if e.isdigit())


def load(run, epoch):
  with open(os.path.join(run, f"{epoch:04d}", "metrics.json")) as f:
    return json.load(f)


def summary(run):
  eps = epochs(run)
  last = load(run, eps[-1])
  if "test" not in last:
    return None
  best = max(eps, key=lambda e: load(run, e)["val"]["accuracy"] if "val" in load(run, e) else -1)
  seconds = os.path.getmtime(os.path.join(run, f"{eps[-1]:04d}")) - os.path.getmtime(os.path.join(run, f"{eps[0]:04d}"))
  return {"last": last, "last_epoch": eps[-1], "best_epoch": best, "best_val": load(run, best)["val"]["accuracy"], "seconds": seconds}


def duration(seconds):
  minutes, seconds = divmod(int(round(seconds)), 60)
  hours, minutes = divmod(minutes, 60)
  return f"{hours} h {minutes} min" if hours else f"{minutes} min {seconds} s"


for key, title, run_fmt, cfg_fmt in DATASETS:
  rows = []
  for b, label in BACKBONES:
    run = os.path.join("saved", run_fmt.format(b=b))
    if not os.path.isdir(run) or (s := summary(run)) is None:
      continue
    rows.append((b, label, run, s))
  if not rows:
    continue
  print(f"### ProtoPNet on {title}\n")
  if key == "cub200":
    print("   | backbone | paper (test) | ours (test) |\n   |---|---|---|")
    for b, label, _, s in rows:
      print(f"   | {label} | {PAPER[b]:.1f} | {100 * s['last']['test']['accuracy']:.1f} |")
    print()
  for b, label, run, s in rows:
    last = s["last"]
    print(f"#### {label} on {title}\n")
    print(f"   ```\n   python main.py --cfg {cfg_fmt.format(b=b)}\n   ```")
    print(f"   ![image](saved/fig/protopnet_{b}_{key}.gif)\n")
    print("   | split | accuracy | balanced accuracy | loss |\n   |---|---|---|---|")
    for split in ("train", "val", "test"):
      m = last[split]
      print(f"   | {split} | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | {m['total_loss']:.4f} |")
    print(f"\n   Best val accuracy {s['best_val']:.4f} at epoch {s['best_epoch']} (the run's last epoch is {s['last_epoch']}); total time {duration(s['seconds'])} on an RTX 5070 Ti.\n")
