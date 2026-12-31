"""
Animate a run's batch_prediction.png from epoch 0 through its best epoch.

  python analysis/make_gif.py saved/<run> [--metric val.accuracy] [--frame batch_prediction.png] [--out saved/fig/<name>.gif] [--fps 2]

The best epoch is read from the saved/<run>/best_<metric> link that log.save_best maintains,
so the metric must have been listed there. Each frame is one epoch's figure (`--frame`: the file the
trainer saves per epoch, e.g. distribution.png or sample_digits.png), captioned with
the epoch and that epoch's val accuracy. The last frame is held longer.
"""
import argparse, json, os
from PIL import Image, ImageDraw


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("run")
  parser.add_argument("--metric", default="val.accuracy")
  parser.add_argument("--frame", default="batch_prediction.png")
  parser.add_argument("--out", required=True)
  parser.add_argument("--fps", type=float, default=2.0)
  args = parser.parse_args()

  link = os.path.join(args.run, f"best_{args.metric}")
  best = int(os.readlink(link))        # raises if the metric was not tracked by log.save_best
  split, name = args.metric.split(".", 1)

  frames = []
  for epoch in range(best + 1):
    d = os.path.join(args.run, str(epoch).zfill(4))
    img = Image.open(os.path.join(d, args.frame)).convert("RGB")
    with open(os.path.join(d, "metrics.json")) as f:
      value = json.load(f)[split][name]
    banner = Image.new("RGB", (img.width, 36), "white")
    ImageDraw.Draw(banner).text((10, 10), f"epoch {epoch}   {args.metric} = {value:.4f}" + ("   (best)" if epoch == best else ""), fill="black")
    frame = Image.new("RGB", (img.width, img.height + banner.height), "white")
    frame.paste(banner, (0, 0)); frame.paste(img, (0, banner.height))
    frames.append(frame)

  ms = int(1000 / args.fps)
  durations = [ms] * (len(frames) - 1) + [ms * 4]
  frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
  print(f"{len(frames)} frames (epochs 0-{best}) -> {args.out}")


if __name__ == "__main__":
  main()
