"""Write the "this looks like that" figure for a trained prototype model.

  .venv/bin/python scripts/explain.py --run saved/<run>            # newest epoch with a model.pt
  .venv/bin/python scripts/explain.py --run saved/backbones/<model> # a staged model.pt + cfg.yml

Rebuilds the run's trainer from its cfg.yml with the checkpoint loaded, checks the
checkpoint by recomputing val accuracy (printed beside the value the run logged, when
there is one), and saves explanation.png next to the checkpoint. The figure is the same
explain_batch the logger draws under log.visualize.explain_batch.
"""
import argparse
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.trainer import Trainer  # noqa: E402


def checkpoint_dir(run: str) -> str:
  """The run directory itself for a staged model, else its newest epoch with a model.pt."""
  if os.path.exists(os.path.join(run, "model.pt")):
    return run
  epochs = sorted(d for d in os.listdir(run) if d.isdigit() and os.path.exists(os.path.join(run, d, "model.pt")))
  if not epochs:
    raise SystemExit(f"no model.pt in {run} or any of its epoch directories")
  return os.path.join(run, epochs[-1])


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--run", required=True, help="a run directory or a staged model directory")
  parser.add_argument("--images", type=int, default=4, help="val images, one per row")
  parser.add_argument("--top-k", type=int, default=3, help="prototypes (or tree nodes) per image")
  args = parser.parse_args()

  cfg = yaml.safe_load(open(os.path.join(args.run, "cfg.yml")))
  ckpt = checkpoint_dir(args.run)
  run = dict(cfg["run"])
  run["dataset"]["seed"] = cfg["seed"]
  run["model"] = dict(run["model"], checkpoint=os.path.join(ckpt, "model.pt"))
  trainer = Trainer(device=0 if cfg["n_gpus"] == 1 else None, dataset_cfg=run.pop("dataset"),
                    model_cfg=run.pop("model"), loss_cfg=run.pop("loss"),
                    optimizer_cfg=run.pop("optimizer"), **run)
  if not hasattr(trainer, "explain_batch"):
    raise SystemExit(f"{type(trainer).__name__} has no explain_batch")

  trainer.val()
  key = "hard_balanced_accuracy" if "hard_balanced_accuracy" in trainer.metrics["val"] else "balanced_accuracy"
  logged = None
  if os.path.exists(os.path.join(ckpt, "metrics.json")):
    logged = json.load(open(os.path.join(ckpt, "metrics.json")))["val"].get(key)
  print(f"val {key}: {trainer.metrics['val'][key]:.4f}" + (f" (logged {logged:.4f})" if logged is not None else ""), flush=True)

  fig = trainer.explain_batch(n_images=args.images, top_k=args.top_k)
  out = os.path.join(ckpt, "explanation.png")
  fig.savefig(out)
  print(f"wrote {out}", flush=True)
  return 0


if __name__ == "__main__":
  sys.exit(main())
