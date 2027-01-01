"""Assemble a run's explain_grid.png frames into a gif for the README.

    python scripts/make_gif.py saved/<run> saved/fig/<name>.gif [--width 900] [--max-frames 60]

Frames are thinned evenly to at most --max-frames (first and last kept), resized, and
quantised, which keeps a gif of a long run in the same few-MB range as the other teasers.
"""
import argparse
import os

from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("out")
parser.add_argument("--width", type=int, default=900)
parser.add_argument("--max-frames", type=int, default=60)
parser.add_argument("--ms", type=int, default=150, help="milliseconds per frame")
args = parser.parse_args()

epochs = sorted(int(e) for e in os.listdir(args.run) if e.isdigit()
                and os.path.exists(os.path.join(args.run, e, "explain_grid.png")))
if len(epochs) > args.max_frames:
  keep = {epochs[round(i * (len(epochs) - 1) / (args.max_frames - 1))] for i in range(args.max_frames)}
  epochs = [e for e in epochs if e in keep]
frames = []
for e in epochs:
  image = Image.open(os.path.join(args.run, f"{e:04d}", "explain_grid.png")).convert("RGB")
  image = image.resize((args.width, round(image.height * args.width / image.width)), Image.LANCZOS)
  frames.append(image.quantize(96, dither=Image.Dither.NONE))
frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=args.ms, loop=0, optimize=True)
print(f"{len(frames)} frames -> {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")
