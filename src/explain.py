"""Drawing the "this looks like that" explanation figures shared by the prototype models.

A prototype model's prediction rests on a few prototypes. For one image the figure shows,
per prototype, the region of the image that activates it ("this") beside the patch of the
training image the prototype was projected onto ("looks like that"). The trainers decide
*which* prototypes matter (ProtoPNet: largest similarity x last-layer weight; ProtoTree:
the most activated nodes on the hard path); this module only draws them.
"""
import re
import textwrap

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import Subset


def class_names(ds):
  """The `classes` list of a dataset, looking through any Subset wrappers; None if it has none."""
  while isinstance(ds, Subset):
    ds = ds.dataset
  return getattr(ds, "classes", None)


def label_text(label: int, names, width: int = 22) -> str:
  """A class index as text: its name when known, wrapped to fit a panel; the index otherwise."""
  if not names:
    return str(label)
  name = re.sub(r"^\d+\.", "", str(names[label])).replace("_", " ")
  return textwrap.fill(name, width=width)


def upsample(activation: np.ndarray, size: int) -> np.ndarray:
  """A (H, W) activation map resized to the (size, size) image it was computed on."""
  return cv2.resize(activation.astype(np.float32), dsize=(size, size), interpolation=cv2.INTER_CUBIC)


def overlay(image: np.ndarray, activation: np.ndarray) -> np.ndarray:
  """Blend an activation map over a uint8 (H, W, 3) image as a JET heat map.

  The map is min-max scaled to its own range, so the heat map shows *where* the prototype
  fires in this image, not how strongly compared with another panel; the strength is in
  the panel title instead.
  """
  up = upsample(activation, image.shape[0])
  up = up - up.min()
  if up.max() > 0:
    up = up / up.max()
  heat = cv2.applyColorMap(np.uint8(255 * up), cv2.COLORMAP_JET)[..., ::-1]
  return np.uint8(np.clip(0.5 * image.astype(np.float32) + 0.5 * heat, 0, 255))


def high_activation_box(activation: np.ndarray, size: int, percentile: float = 95):
  """(y0, y1, x0, x1) bounding the pixels at or above the given percentile of an upsampled map.

  The same rule as ProtoPNet's push visualisation: the region that defines a prototype is
  where its activation is in the top 5% of the image.
  """
  up = upsample(activation, size)
  ys, xs = np.nonzero(up >= np.percentile(up, percentile))
  return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def boxed(image: np.ndarray, activation: np.ndarray) -> np.ndarray:
  """The image with a yellow box around its high-activation region."""
  y0, y1, x0, x1 = high_activation_box(activation, image.shape[0])
  out = image.copy()
  cv2.rectangle(out, (int(x0), int(y0)), (int(x1) - 1, int(y1) - 1), (255, 255, 0), 2)
  return out


def explanation_figure(rows):
  """One row per image: the image under its predicted label, then (this, that) panel pairs.

  Each row is a dict with "image" (uint8 (H, W, 3)), "prediction" (text), "correct" (bool)
  and "panels", a list of (this_image, this_title, that_image, that_title). Every row must
  have the same number of panels.
  """
  n_pairs = len(rows[0]["panels"])
  fig, axes = plt.subplots(len(rows), 1 + 2 * n_pairs, figsize=(2.6 * (1 + 2 * n_pairs), 2.9 * len(rows)))
  axes = np.asarray(axes).reshape(len(rows), 1 + 2 * n_pairs)
  for r, row in enumerate(rows):
    axes[r, 0].imshow(row["image"])
    axes[r, 0].set_title(row["prediction"], fontsize=10, color="tab:green" if row["correct"] else "tab:red")
    for p, (this, this_title, that, that_title) in enumerate(row["panels"]):
      axes[r, 1 + 2 * p].imshow(this)
      axes[r, 1 + 2 * p].set_title(this_title, fontsize=8)
      axes[r, 2 + 2 * p].imshow(that)
      axes[r, 2 + 2 * p].set_title(that_title, fontsize=8)
    for ax in axes[r]:
      ax.axis("off")
  for p in range(n_pairs):
    axes[0, 1 + 2 * p].annotate("this", (0.5, 1.32), xycoords="axes fraction", ha="center", fontsize=11, weight="bold")
    axes[0, 2 + 2 * p].annotate("looks like that", (0.5, 1.32), xycoords="axes fraction", ha="center", fontsize=11, weight="bold")
  plt.tight_layout()
  return fig


def grid_figure(groups, rows: int, cols: int):
  """rows x cols samples, each three panels wide: the image, "this", "looks like that".

  The panels are those of explanation_figure with one prototype per sample, so a grid frame
  reads like its rows. Each sample sits on a tile like SupervisedTrainer.predict_batch's: a
  thick border and a translucent fill, green when the prediction is right and red when wrong,
  drawn behind the panels so no tint covers an image. Each group is a dict with "image",
  "prediction", "correct", and "this" / "that" as (panel, title) pairs.
  """
  from matplotlib.patches import Rectangle
  width_ratios = ([1, 1, 1, 0.22] * cols)[:-1]
  fig = plt.figure(figsize=(2.6 * 3 * cols + 0.6 * (cols - 1), 3.3 * rows))
  grid = fig.add_gridspec(rows, 4 * cols - 1, width_ratios=width_ratios, hspace=0.42, wspace=0.04,
                          left=0.012, right=0.988, top=0.945, bottom=0.012)
  fig_w, fig_h = fig.get_size_inches()
  for k, group in enumerate(groups):
    r, c = divmod(k, cols)
    axs = [fig.add_subplot(grid[r, 4 * c + j]) for j in range(3)]
    axs[0].imshow(group["image"])
    axs[0].set_title(group["prediction"], fontsize=10)
    for ax, (panel, title) in zip(axs[1:], (group["this"], group["that"])):
      ax.imshow(panel)
      ax.set_title(title, fontsize=8)
    for ax in axs:
      ax.axis("off")
    color = "tab:green" if group["correct"] else "tab:red"
    x0, y0 = axs[0].get_position().x0, axs[0].get_position().y0
    x1, y1 = axs[2].get_position().x1, axs[0].get_position().y1
    px, py = 0.06 / fig_w, 0.06 / fig_h
    top = 0.52 / fig_h                      # room for the two-line titles
    box = dict(xy=(x0 - px, y0 - py), width=x1 - x0 + 2 * px, height=y1 - y0 + py + top + py, transform=fig.transFigure)
    fig.add_artist(Rectangle(**box, facecolor=color, alpha=0.18, edgecolor="none", zorder=-2))
    fig.add_artist(Rectangle(**box, fill=False, edgecolor=color, linewidth=3, zorder=-1))
  return fig
