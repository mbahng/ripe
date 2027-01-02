"""Print the README teaser block for the ProtoPNet gif runs (CUB-200, BIOSCAN-1M, Canadian invertebrates).

    python scripts/readme_protopnet_teasers.py > block.md

Every number comes from the run's saved metrics, so a table never disagrees with its gif. A run that has
not finished (no test metrics in its last epoch) is skipped.
"""
import json
import os
import re

LABELS = {"resnet18": "ResNet-18", "resnet34": "ResNet-34", "resnet50": "ResNet-50", "resnet101": "ResNet-101", "resnet152": "ResNet-152",
          "vgg16_bn": "VGG16-BN", "vgg19_bn": "VGG19-BN", "densenet121": "DenseNet-121", "densenet161": "DenseNet-161"}
CUB = ["resnet34", "vgg16_bn", "vgg19_bn", "densenet121", "resnet152", "densenet161"]
RESNETS = ["resnet18", "resnet34", "resnet50", "resnet101", "resnet152"]
BIOSCAN = RESNETS + ["vgg16_bn", "densenet161"]   # the two non-ResNet trunks with a ProtoPNet sweep on BIOSCAN-1M
PAPER = {"vgg16_bn": 76.1, "vgg19_bn": 78.0, "resnet34": 79.2, "resnet152": 78.0, "densenet121": 80.2, "densenet161": 80.1}
# (key, title, run dir, config, backbones)
DATASETS = [("cub200", "CUB-200", "pp_{b}_cub", "setup/cfg/protopnet/protopnet_{b}_cub200.yml", CUB),
            ("bioscan1m", "BIOSCAN-1M", "pp_best_{b}_bioscan1m", "setup/cfg/protopnet/protopnet_{b}_bioscan1m_best.yml", BIOSCAN),
            ("caninv", "Canadian invertebrates", "pp_best_{b}_caninv", "setup/cfg/protopnet/protopnet_{b}_caninv_best.yml", RESNETS)]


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


INTRO = {
  "cub200": """   All six backbones of the ProtoPNet paper's comparison table (Chen et al. 2019, Table 1) on bounding-box-cropped CUB-200-2011, trained with the paper's recipe: batch 80 (32 for ResNet-152 and DenseNet-161, which do not fit 16 GB at 80), 2000 prototypes of width 128, warm 5 epochs, cluster 0.8, separation -0.08, l1 1e-4, Adam with the paper's rates, push every 10 epochs, 20 last-layer epochs, and the paper's rotation / shear / skew / flip augmentation drawn online instead of 40 offline copies. Val is a stratified 10% of the published train split (the paper trains on all of it) and test is the published test split. The VGGs are the batch-norm variants, since those are the weights staged here; the paper's are plain. Each number is one seed, against the paper's mean over runs.

   Each gif is `explain_grid.png` over the epochs (thinned to 40 frames by `scripts/make_gif.py`): twelve val images spread evenly over the val set, the same twelve every frame, three per row. Every sample sits on a tile that is green when the prediction is right and red when wrong, and holds three panels: the image under its prediction, the image under the activation of the prototype that supports the prediction most (similarity x last-layer weight; "this"), and the training image that prototype was projected onto, boxed at the region that defines it ("looks like that"). Before the first push the last panel is the nearest image of a fixed 4000-image subset of train rather than a projection. The tables are the run's last epoch, the loss is the total training objective per sample, and the times were measured on an RTX 5070 Ti.
""",
  "bioscan1m": """   ProtoPNet with ResNet-18, -34, -50, -101, -152, VGG16-BN and DenseNet-161 on BIOSCAN-1M (506 species, 5 prototypes each; VGG16-BN and DenseNet-161 are the only non-ResNet trunks with a ProtoPNet sweep), the frames laid out as above. Each run is the winning trial of that trunk's ProtoPNet sweep (`.claude/docs/model-registry.md`), so its config carries the values the sweep sampled and its trunk is the classifier staged from the trunk sweep (`saved/backbones/bioscan1m_<trunk>`), not ImageNet weights: 3 warm epochs, 100 joint epochs with a push every 11th and early stopping on val balanced accuracy, 10 last-layer epochs. The accuracies are balanced accuracy in the registry and plain accuracy in the tables here.
""",
  "caninv": """   The same five ResNets on Canadian invertebrates (494 species, 5 prototypes each), each the winning trial of its ProtoPNet sweep on staged trunks, as for BIOSCAN-1M above.
"""}


for key, title, run_fmt, cfg_fmt, backbones in DATASETS:
  rows = []
  for b in backbones:
    label = LABELS[b]
    run = os.path.join("saved", run_fmt.format(b=b))
    if not os.path.isdir(run) or (s := summary(run)) is None:
      continue
    rows.append((b, label, run, s))
  if not rows:
    continue
  print(f"### ProtoPNet on {title}\n")
  print(INTRO[key])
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
