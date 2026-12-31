# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml"]
# ///
"""Pre-flight checks on a sweep spec, before it costs a wandb sweep or a node.

sweep.py's own report_new_keys fires at sweep creation -- after the sweep
exists and an allocation is already held. These checks run locally against the
spec and its base config, so a stale dot path or a mistyped metric is caught
before anything is launched.

Usage:
    uv run check_sweep_spec.py setup/sweep/mlp_mnist_lr.yml
    uv run check_sweep_spec.py setup/sweep/*.yml --json

Exit: 0 clean (warnings allowed), 1 errors found, 2 bad usage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

# Logger.save flattens metrics to "<split>.<name>", and metric.name must match a
# flat key exactly. These are the splits this repo actually logs under.
SPLITS = {"train", "val", "test", "push", "postpush_val", "postpush_test"}

# Dot paths that legitimately CREATE a key rather than override one, verified by
# reading the consumer. sweep.py warns about every creation indiscriminately;
# listing the by-design ones is what keeps the remaining warnings worth reading.
#   log.abandon.*            Logger builds the gate from whatever is present.
#   run.convergence.*        Trainer.__init__ -> Convergence(kwargs.get(...)),
#                            absent means "never fires" (src/trainer/base.py).
#   run.push_visualize_every ProtoPNetTrainer kwargs.get(..., 1).
LEGITIMATE_NEW = ("log.abandon.", "run.convergence.", "run.push_visualize_every")


def get_path(cfg, path: str):
  """Walk a dot path. Returns (found, value)."""
  node = cfg
  for part in path.split("."):
    if not isinstance(node, dict) or part not in node:
      return False, None
    node = node[part]
  return True, node


def check(spec_path: Path) -> tuple[list[str], list[str]]:
  errors: list[str] = []
  warnings: list[str] = []
  spec = yaml.safe_load(spec_path.read_text())
  if not isinstance(spec, dict):
    return [f"{spec_path}: not a YAML mapping"], []

  for field in ("name", "base_config", "metric", "parameters"):
    if field not in spec:
      errors.append(f"missing top-level field: {field}")
  if errors:
    return errors, warnings

  base_path = Path(spec["base_config"])
  if not base_path.is_file():
    return [f"base_config does not exist: {base_path}"], warnings
  base = yaml.safe_load(base_path.read_text())

  # 1. The sweep metric has to be a flat key the trial will actually log.
  metric = (spec.get("metric") or {}).get("name", "")
  if "." not in metric:
    errors.append(f"metric.name {metric!r} is not <split>.<name>; Logger.save "
                  "flattens every metric that way and the name must match exactly")
  elif metric.split(".", 1)[0] not in SPLITS:
    warnings.append(f"metric.name {metric!r} uses split "
                    f"{metric.split('.', 1)[0]!r}, which this repo does not log "
                    f"(known: {', '.join(sorted(SPLITS))})")
  if (spec.get("metric") or {}).get("goal") not in ("maximize", "minimize"):
    errors.append("metric.goal must be maximize or minimize")

  # 2. A driver other than main.py has to exist, or every trial dies instantly.
  driver = spec.get("driver", "main.py")
  if not Path(driver).is_file():
    errors.append(f"driver {driver!r} does not exist in the repo root")

  # 3. Every swept dot path should OVERRIDE a key, not create one. A created key
  #    is the failure that ran 333 trials at the base learning rate: wandb
  #    recorded the sampled value and the optimizer never saw it.
  params = spec.get("parameters") or {}
  for path, block in params.items():
    # log.* is read from the TOP-LEVEL cfg["log"], never cfg["run"]["log"].
    # Anything set under run.log is silently ignored -- including the abandon
    # gate, which then does not exist at all.
    if path.startswith("run.log."):
      errors.append(f"{path}: Logger reads the top-level cfg['log'], so this is "
                    f"silently ignored; write it as {path[4:]}")
      continue
    found, _ = get_path(base, path)
    if not found and not path.startswith(LEGITIMATE_NEW):
      warnings.append(
          f"{path}: creates a key rather than overriding one in "
          f"{base_path.name}. Legitimate if the consumer reads it with a "
          "default (grep src/ for the leaf name); a stale path instead means "
          "wandb records the sampled value and nothing ever applies it")
    if isinstance(block, dict) and not ({"value", "values", "distribution"} & set(block)):
      errors.append(f"{path}: no value, values or distribution")
    if isinstance(block, dict) and "distribution" in block:
      lo, hi = block.get("min"), block.get("max")
      if lo is None or hi is None:
        errors.append(f"{path}: {block['distribution']} needs min and max")
      elif float(lo) >= float(hi):
        errors.append(f"{path}: min {lo} is not below max {hi}")

  # 4. The abandon gate keys off a flat metric too, and raises KeyError at the
  #    gate epoch -- hours in -- if the name is wrong.
  abandon = params.get("log.abandon.metric", {})
  abandon_metric = abandon.get("value") if isinstance(abandon, dict) else None
  if abandon_metric and abandon_metric.split(".", 1)[0] not in SPLITS:
    errors.append(f"log.abandon.metric {abandon_metric!r} has an unknown split; "
                  "it raises KeyError at the abandon epoch, not at startup")

  # 5. Coupled fields nothing else validates. The run dies partway through.
  merged_model = dict((base.get("run") or {}).get("model") or {})
  for path, block in params.items():
    if path.startswith("run.model.") and isinstance(block, dict) and "value" in block:
      merged_model[path.split(".")[-1]] = block["value"]
  shape = ((base.get("run") or {}).get("dataset") or {}).get("shape")
  img_size = merged_model.get("img_size")
  if shape and img_size and int(shape[0]) != int(img_size):
    errors.append(f"run.dataset.shape {shape} disagrees with model.img_size "
                  f"{img_size}; nothing validates this and the run dies partway")

  num_classes = merged_model.get("num_classes")
  shapes = params.get("run.model.prototype_shape", {})
  candidates = []
  if isinstance(shapes, dict):
    candidates = list(shapes.get("values") or ([shapes["value"]] if "value" in shapes else []))
  if not candidates and merged_model.get("prototype_shape"):
    candidates = [merged_model["prototype_shape"]]
  for cand in candidates:
    if num_classes and cand and int(cand[0]) % int(num_classes):
      errors.append(f"prototype_shape[0]={cand[0]} is not a multiple of "
                    f"num_classes={num_classes}")

  # 6. A ProtoTree backbone_override names trunk submodules by SUBSTRING, so a
  #    resnet layer name silently matches nothing on another architecture and
  #    freezes the whole trunk through warm-up instead of thawing its last block.
  backbone = merged_model.get("backbone", "")
  for phase in ("warm", "joint"):
    override = (((base.get("run") or {}).get("optimizer") or {}).get(phase) or {}).get("backbone_override")
    layers = (override or {}).get("layers") or []
    if layers and backbone and any(l.startswith("layer") for l in layers) \
       and not backbone.startswith("resnet"):
      errors.append(f"optimizer.{phase}.backbone_override.layers={layers} are "
                    f"resnet module names but the backbone is {backbone}; they "
                    "match by substring, so nothing is thawed")
  return errors, warnings


def main() -> int:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("specs", nargs="+", type=Path, help="sweep spec YAML files")
  parser.add_argument("--json", action="store_true", help="machine-readable output")
  args = parser.parse_args()

  results, failed = {}, False
  for spec in args.specs:
    if not spec.is_file():
      print(f"not a file: {spec}", file=sys.stderr)
      return 2
    errors, warnings = check(spec)
    results[str(spec)] = {"errors": errors, "warnings": warnings}
    failed = failed or bool(errors)

  if args.json:
    print(json.dumps(results, indent=1))
  else:
    for name, r in results.items():
      status = "FAIL" if r["errors"] else ("warn" if r["warnings"] else "ok")
      print(f"[{status}] {name}")
      for e in r["errors"]:
        print(f"  error: {e}")
      for w in r["warnings"]:
        print(f"  warn:  {w}")
    print("\nNot checkable here, check by hand:")
    print("  - is --trialtime sized off the SLOWEST configuration, not the mean?")
    print("  - is the batch size inside the trunk's measured memory, per .claude/docs/batch-sizes.md?")
  return 1 if failed else 0


if __name__ == "__main__":
  sys.exit(main())
