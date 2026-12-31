# How the README is structured

The README is the full reference for a branch. `main`'s README is the model: every family branch restructures its own README to the same four parts (the `prototype` branch did this in `ecb149b`), so a reader moves between branches without relearning the layout. When a change adds, renames or removes a config key, a command or a design decision, update the README in the same commit.

## The four parts, in order

1. **Title and teaser figures** (`# <Family name>`).
2. **Setup** (`# Setup`): `## Environment`, then `## Config`.
3. **Run** (`# Run`): `## A single run`, `## Debugging`, `## Hyperparameter Sweeps` (with its subsections).
4. **Design Choices** (`# Design Choices`).

## 1. Title and teasers

- A one-paragraph description of what the branch is. On a family branch, say that it builds on `main`.
- One paragraph explaining how to read the figures: where the frames come from (`predict_batch.png`, saved into `saved/<run>/<epoch>/` by `log.visualize`), what the gif shows, what the table is (final epoch, not necessarily the best), the units (loss per sample), and the hardware the times were measured on.
- Then one `###` section per teaser, each in this order:
  1. a heading `### <Model> on <Dataset>`;
  2. the **exact command that reproduces it**, in a code block, with the real config path (`python main.py --cfg setup/cfg/<family>/<model>_<dataset>.yml`), so a reader can copy it. Check the path exists before writing it;
  3. the gif, `![image](saved/fig/<name>.gif)`;
  4. the results table of the run's final epoch, one row per split (train, val, test): `| split | accuracy | loss |` for a classifier, `| split | loss |` for a model with no accuracy (a flow, a diffusion model, a VAE, a language model), with the loss named in the header when it is not a plain cross entropy;
  5. one line directly under it: the best val accuracy (or the lowest val loss) and its epoch, the run's last epoch, and the total wall time with the GPU, as `Best val accuracy 0.9137 at epoch 38 (the run's last epoch is 50); total time 6 min 2 s on an RTX 5070 Ti.`
  Every teaser has both, on every branch. The numbers come from the run the gif shows, so rerun the command to fill them in rather than copying them from an earlier run. A branch whose teasers are staged models from a sweep, not runs of the command, says which sweep trial they are and omits the time.
- The gifs live in `saved/fig/` (tracked). The code writes only the frames; the gif is assembled afterwards from the saved frames. Regenerate a gif and its table together by rerunning the command shown, so the numbers never come from a different run than the figure.
- Pick teasers that span the family (one per model or trunk), cheapest first.

## 2. Setup

- `## Environment`: the `uv` install commands, the Python version, the data and pretrained-weights locations.
- `## Config`: every config key, grouped as the YAML is, with its meaning and default. A family branch ends it with a short `### What the other families add` or the equivalent for its own keys.

## 3. Run

- `## A single run`: `main.py` and its three flags (`--cfg`, `--resume`, `--profile`), what is written to `saved/<run>/`, and how resuming works.
- `## Debugging`: the cheapest end-to-end check and how to read a failing run. A family branch adds `## Dry runs` before it if it has them.
- `## Hyperparameter Sweeps`: how a spec is written, `### Time budgets`, `### Running on one machine or many` (A: create and run now; B: create once, an agent per node), and `### Notes`.

## 4. Design Choices

One `###` per decision, the heading an italic sentence stating the decision (`### *The config file is the only interface.*`), followed by a short paragraph on why. Add one when a change makes a non-obvious choice a future reader would otherwise undo.

## What goes where across branches

- Anything about the shared machinery (config keys, logger, sweeps, the supervised trunks) is documented once, on `main`, and kept identical on the family branches except where the family changes it. When `main`'s README changes, the rebase carries it to the other branches; expect conflicts where a branch rewrote the same paragraph.
- A family branch's teasers replace `main`'s. It does not keep the MLP-on-MNIST example (`c3743a4`).
- Format: the README keeps its 3-space indent for body text and fenced blocks, an exception to the 2-space default. Match it. Reindenting would rewrite about 300 lines on `main` and conflict on every family branch at the next rebase. Numbered-list items need at least 3 spaces of nesting in Markdown anyway. No hard-wrapped lines.
