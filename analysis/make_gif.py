"""
Animate a run's per-epoch figure from epoch 0 through its best epoch.

`main.py` calls make_gif at the end of every run that tracks a metric in log.save_best, so
saved/<run>/progress.gif comes from `python main.py --cfg ...` alone. It can also be run by
hand on a finished run:

  python analysis/make_gif.py saved/<run> [--metric val.accuracy] [--frame batch_prediction.png] [--out saved/<run>/progress.gif] [--fps 2]

The best epoch is read from the saved/<run>/best_<metric> link that log.save_best maintains.
Each frame is one epoch's figure (`frame`: the file the trainer saves per epoch, e.g.
batch_prediction.png), under a banner with the epoch and that epoch's metric. The last frame
is held longer.
"""
import argparse, json, os
from PIL import Image, ImageDraw


def make_gif(run: str, metric: str, frame: str, out: str, fps: float = 2.0) -> int:
  """Write `out` from the `frame` file of epochs 0..best of `metric`; return the best epoch."""
  best = int(os.readlink(os.path.join(run, f"best_{metric}")))   # raises if log.save_best did not track the metric
  split, name = metric.split(".", 1)

  frames = []
  for epoch in range(best + 1):
    d = os.path.join(run, str(epoch).zfill(4))
    img = Image.open(os.path.join(d, frame)).convert("RGB")
    with open(os.path.join(d, "metrics.json")) as f:
      value = json.load(f)[split][name]
    banner = Image.new("RGB", (img.width, 36), "white")
    ImageDraw.Draw(banner).text((10, 10), f"epoch {epoch}   {metric} = {value:.4f}" + ("   (best)" if epoch == best else ""), fill="black")
    canvas = Image.new("RGB", (img.width, img.height + banner.height), "white")
    canvas.paste(banner, (0, 0)); canvas.paste(img, (0, banner.height))
    frames.append(canvas)

  ms = int(1000 / fps)
  durations = [ms] * (len(frames) - 1) + [ms * 4]
  frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
  return best


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("run")
  parser.add_argument("--metric", default="val.accuracy")
  parser.add_argument("--frame", default="batch_prediction.png")
  parser.add_argument("--out")
  parser.add_argument("--fps", type=float, default=2.0)
  args = parser.parse_args()
  out = args.out or os.path.join(args.run, "progress.gif")
  best = make_gif(args.run, args.metric, args.frame, out, args.fps)
  print(f"epochs 0-{best} -> {out}")
