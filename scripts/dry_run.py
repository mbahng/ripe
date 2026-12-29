"""Smoke-test a config or sweep spec on this machine before it costs an allocation.

mbarch has an RTX 5070 Ti: faster than the cluster's A5000 but **16 GB against
24 GB**, so a dry run serves two purposes -- prove the config trains at all, and
measure peak VRAM so the cluster batch size comes from a measurement rather
than a guess.

It rewrites the config to be cheap, runs main.py, polls nvidia-smi for the
process's peak memory, and checks that val metrics were actually written.

    python scripts/dry_run.py --cfg setup/cfg/prototree/prototree_resnet34_bioscan1m.yml
    python scripts/dry_run.py --spec setup/sweep/protopnet_densenet161_bioscan1m.yml
    python scripts/dry_run.py --cfg <cfg> --fit 32 64 128      # memory vs batch

Exit: 0 trained and logged a val metric, 1 the run failed or logged nothing,
2 bad usage.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sweep import set_nested_value  # noqa: E402  (same dot-path semantics as a sweep)

LOCAL_VRAM_GB = 15.9      # RTX 5070 Ti usable
CLUSTER_VRAM_GB = 23.0    # A5000 usable


def get(cfg, path):
  node = cfg
  for part in path.split("."):
    if not isinstance(node, dict) or part not in node:
      return None
    node = node[part]
  return node


def poll_peak(pid: int, stop: threading.Event, out: dict) -> None:
  """Peak MiB nvidia-smi attributes to pid.

  torch's own max_memory_allocated would need the training process
  instrumented; this needs nothing and counts the CUDA context too, which is
  part of what has to fit on the card.
  """
  peak = 0
  while not stop.is_set():
    try:
      r = subprocess.run(
          ["nvidia-smi", "--query-compute-apps=pid,used_memory",
           "--format=csv,noheader,nounits"],
          capture_output=True, text=True, timeout=10)
      for line in r.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
          peak = max(peak, int(parts[1]))
    except (OSError, subprocess.SubprocessError, ValueError):
      pass
    stop.wait(0.5)
  out["peak_mib"] = peak


def cheapen(cfg: dict, subsample: float, batch: int | None, epochs: int) -> list[str]:
  """Shrink the run without changing what is under test."""
  notes = []
  for split in ("train", "val", "push", "test"):
    if get(cfg, f"run.dataset.{split}") is not None:
      set_nested_value(cfg, f"run.dataset.{split}.subsample", subsample)
      if batch:
        set_nested_value(cfg, f"run.dataset.{split}.batch_size", batch)
  if batch:
    notes.append(f"batch forced to {batch}")

  # warm_pre_offset is Deformable ProtoPNet's extra pre-joint stage; left at its
  # configured 5 it would dominate a dry run's wall clock while testing nothing a
  # single epoch does not.
  # At least two joint epochs, for the push_every reason directly below.
  joint_epochs = max(epochs, 2)
  for path, value in (("run.warm_epochs", 1), ("run.warm_pre_offset_epochs", 1),
                      ("run.joint_epochs", joint_epochs), ("run.last_only_epochs", 0)):
    if get(cfg, path) is not None:
      set_nested_value(cfg, path, value)

  # A single-phase config (no per-phase keys) trains for run.total_epochs, so
  # shorten that instead; left alone, a dry run of a 10-epoch config trains 10.
  phase_keys = ("run.warm_epochs", "run.joint_epochs", "run.last_only_epochs")
  if get(cfg, "run.total_epochs") is not None and all(get(cfg, p) is None for p in phase_keys):
    set_nested_value(cfg, "run.total_epochs", max(epochs, 1))
    notes.append(f"total_epochs set to {max(epochs, 1)}")

  # Push is where the prototype models keep their surprises, so exercise it --
  # but never visualise: _displayable denormalises with 3-channel ImageNet
  # statistics and crashes on a 4-channel DNA tensor.
  #
  # push_every is 2, NOT 1, and the difference is the whole validity of the run.
  # `ProtoPNetTrainer.run` spends a joint epoch on a push *instead of* training
  # ("this joint epoch is a push instead of a training epoch"), so push_every: 1
  # turns every joint epoch into a push and the joint phase never trains at all.
  # That is the phase where the backbone is unfrozen and where peak memory is
  # set: ProtoPNet resnet50 at batch 64 measured 1.5 GB under push_every: 1 and
  # 7.0 GB once a joint epoch actually ran. ProtoTree is not affected -- it
  # pushes in addition to training, not instead of it -- but 2 is correct there
  # too. With joint_epochs >= 2 above, joint epoch 1 trains and epoch 2 pushes.
  for path, value in (("run.push.every", 2), ("run.push.visualize_every", 0),
                      ("run.push.visualize", False), ("run.push_every", 2),
                      ("run.push_visualize_every", 0)):
    if get(cfg, path) is not None:
      set_nested_value(cfg, path, value)

  # A subsampled run is below every abandon threshold by construction; leaving
  # the gate in makes a healthy config look broken.
  if get(cfg, "log.abandon") is not None:
    cfg["log"].pop("abandon")
    notes.append("abandon gate removed (a subsampled run trips every threshold)")
  if get(cfg, "run.convergence.patience") is not None:
    set_nested_value(cfg, "run.convergence.patience", 10**6)
    notes.append("convergence disabled")

  set_nested_value(cfg, "log.checkpoint.model", False)
  set_nested_value(cfg, "log.checkpoint.optimizer", False)
  set_nested_value(cfg, "log.diagnose.every", 10**6)
  set_nested_value(cfg, "log.wandb.enabled", False)
  notes.append("checkpoints, diagnostics and wandb off")
  return notes


def build_cfg(cfg_path: Path, spec: dict | None, subsample: float,
              batch: int | None, epochs: int, name: str,
              random_trunk: bool = False):
  cfg = yaml.safe_load(cfg_path.read_text())
  fixed = 0
  if spec:
    # A spec's fixed `value` parameters are part of the trial, so a dry run of a
    # spec must apply them or it tests the base config instead. Distributions
    # are skipped: there is nothing to sample here.
    for path, block in (spec.get("parameters") or {}).items():
      if isinstance(block, dict) and "value" in block:
        set_nested_value(cfg, path, block["value"])
        fixed += 1
  notes = cheapen(cfg, subsample, batch, epochs)
  if random_trunk:
    # Blank the staged-trunk pointer so the config can be measured on a machine
    # where that trunk is not staged. The trunk is *constructed* identically
    # either way -- same architecture, num_classes=0 -- and the checkpoint is
    # loaded with map_location="cpu", so peak GPU memory is unaffected; only the
    # weights are random. Memory only. Never judge whether a config *learns*
    # from a --random-trunk run.
    before = get(cfg, "run.model.backbone_checkpoint")
    if before:
      set_nested_value(cfg, "run.model.backbone_checkpoint", "")
      notes.append("trunk weights random (--random-trunk): memory is valid, accuracy is not")
  cfg["name"] = name
  return cfg, notes, fixed


def run_once(cfg: dict, name: str):
  """(rc, peak_gb, n_epochs, logged, elapsed). Leaves saved/<name> in place."""
  run_dir = Path("saved") / name
  shutil.rmtree(run_dir, ignore_errors=True)   # Config refuses to reuse a name
  tmp_dir = Path(tempfile.mkdtemp(prefix="ripe-dryrun-"))
  tmp_cfg = tmp_dir / "cfg.yml"
  tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))

  started = time.time()
  # Capture BOTH streams: main.py prints its traceback to stdout, so sending
  # stdout to DEVNULL silently throws away the only thing a failed dry run is
  # for -- the reason it failed.
  proc = subprocess.Popen([sys.executable, "main.py", "--cfg", str(tmp_cfg)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
  stop, out = threading.Event(), {}
  t = threading.Thread(target=poll_peak, args=(proc.pid, stop, out), daemon=True)
  t.start()
  output, _ = proc.communicate()
  stop.set()
  t.join(timeout=5)
  elapsed = time.time() - started
  shutil.rmtree(tmp_dir, ignore_errors=True)

  metrics = sorted(run_dir.glob("0*/metrics.json"))
  logged = False
  for m in metrics:
    try:
      if (json.loads(m.read_text()).get("val") or {}):
        logged = True
    except (OSError, json.JSONDecodeError):
      pass
  if proc.returncode != 0 and output:
    text = output.decode(errors="replace").strip()
    print("---- failure output (tail) ----", file=sys.stderr)
    print("\n".join(text.splitlines()[-25:]), file=sys.stderr)
    print("-------------------------------", file=sys.stderr)
  return (proc.returncode, out.get("peak_mib", 0) / 1024.0, len(metrics),
          logged, elapsed)


def fit_report(points: list[tuple[int, float]]) -> None:
  """peak ≈ fixed + slope*batch, least squares over the measured points."""
  if len(points) < 2:
    print("need at least two successful batch sizes to fit", file=sys.stderr)
    return
  n = len(points)
  sx, sy = sum(b for b, _ in points), sum(g for _, g in points)
  sxx = sum(b * b for b, _ in points)
  sxy = sum(b * g for b, g in points)
  denom = n * sxx - sx * sx
  if denom == 0:
    print("all batch sizes identical; cannot fit", file=sys.stderr)
    return
  slope = (n * sxy - sx * sy) / denom
  fixed = (sy - slope * sx) / n
  print(f"\nfit over {n} points: peak ≈ {fixed:.2f} GB + {slope * 1024:.1f} MiB/sample")
  for b, g in points:
    print(f"   batch {b:>4}: measured {g:.2f} GB, fit {fixed + slope * b:.2f} GB")
  if slope > 0:
    # Two points make a line, not a licence. Past roughly twice the largest
    # measured batch the fit is unsupported, so say so instead of printing a
    # confident number -- this is how the ConvNeXt lr range got derived and
    # shipped wrong.
    limit = 2 * max(b for b, _ in points)
    for label, cap in (("this RTX 5070 Ti", LOCAL_VRAM_GB),
                       ("a cluster A5000", CLUSTER_VRAM_GB)):
      fits = int((cap * 0.92 - fixed) / slope)
      if fits > limit:
        print(f"   {label} ({cap} GB): fits at least {limit} -- beyond that the "
              f"fit extrapolates past 2x the largest batch measured "
              f"({max(b for b, _ in points)}); measure there before trusting it")
      else:
        print(f"   largest batch inside {label} ({cap} GB, 8% headroom): {fits}")
    print("   The fit is from a subsampled run; fragmentation and the push pass "
          "both add to a real trial's peak, so keep the headroom.")


def main() -> int:
  ap = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  src = ap.add_mutually_exclusive_group(required=True)
  src.add_argument("--cfg", type=Path, help="a base config under setup/cfg/")
  src.add_argument("--spec", type=Path, help="a sweep spec; its base_config is used")
  ap.add_argument("--subsample", type=float, default=0.02,
                  help="fraction of each split to use (default 0.02)")
  ap.add_argument("--batch", type=int, help="override batch size (16 GB card here)")
  ap.add_argument("--epochs", type=int, default=1, help="training epochs: run.total_epochs for a single-phase config, joint epochs for a phased one (default 1)")
  ap.add_argument("--random-trunk", action="store_true",
                  help="blank model.backbone_checkpoint so a config whose trunk "
                       "is not staged here can still be measured; memory only, "
                       "the weights are random")
  ap.add_argument("--keep", action="store_true", help="keep saved/_dryrun_<name>")
  ap.add_argument("--fit", type=int, nargs="+", metavar="BATCH",
                  help="measure at these batch sizes and fit peak vs batch, then "
                       "report the largest batch that fits each card")
  args = ap.parse_args()

  spec = None
  cfg_path = args.cfg
  if args.spec:
    try:
      spec = yaml.safe_load(args.spec.read_text()) or {}
    except (OSError, yaml.YAMLError) as e:
      print(f"cannot read {args.spec}: {e}", file=sys.stderr)
      return 2
    cfg_path = Path(spec.get("base_config", ""))
  if not cfg_path or not cfg_path.is_file():
    print(f"config not found: {cfg_path}", file=sys.stderr)
    return 2
  name = f"_dryrun_{cfg_path.stem}"

  if args.fit:
    points = []
    for b in args.fit:
      cfg, _, _ = build_cfg(cfg_path, spec, args.subsample, b, args.epochs, name,
                            args.random_trunk)
      rc, gb, _, logged, el = run_once(cfg, name)
      print(f"  batch {b:>4}: exit {rc}, peak {gb:.2f} GB, {el:.0f}s"
            f"{'' if logged else '  (no val metrics!)'}", flush=True)
      if rc == 0 and gb:
        points.append((b, gb))
    fit_report(points)
    if not args.keep:
      shutil.rmtree(Path("saved") / name, ignore_errors=True)
    return 0 if len(points) >= 2 else 1

  cfg, notes, fixed = build_cfg(cfg_path, spec, args.subsample, args.batch,
                                args.epochs, name, args.random_trunk)
  model = (cfg.get("run", {}).get("model") or {})
  batch = get(cfg, "run.dataset.train.batch_size")
  print(f"dry run: {model.get('name')} / {model.get('backbone')} "
        f"@ batch {batch}, subsample {args.subsample}")
  if spec:
    print(f"  - applied {fixed} fixed value(s) from {args.spec.name}; swept "
          "distributions stay at the base config's values")
  for n in notes:
    print(f"  - {n}")
  print(flush=True)

  rc, peak_gb, n_epochs, logged, elapsed = run_once(cfg, name)
  print(f"exit {rc} in {elapsed:.0f}s, {n_epochs} epoch(s), "
        f"val metrics logged: {logged}")
  if peak_gb:
    print(f"peak VRAM {peak_gb:.1f} GB of {LOCAL_VRAM_GB} here "
          f"({peak_gb / LOCAL_VRAM_GB * 100:.0f}%)")
    print("  One point cannot be extrapolated to another batch size: most of "
          "this is the CUDA context, the weights and other fixed buffers, none "
          "of which scale with batch. Use --fit for the slope.")
  else:
    print("peak VRAM not captured (nvidia-smi saw no compute app for the pid)")
  if not args.keep:
    shutil.rmtree(Path("saved") / name, ignore_errors=True)
  return 0 if (rc == 0 and logged) else 1


if __name__ == "__main__":
  sys.exit(main())
