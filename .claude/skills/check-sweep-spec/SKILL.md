---
name: check-sweep-spec
description: >-
  Validate a wandb sweep spec in setup/sweep/ against its base config before it is launched, catching stale dot paths, mistyped metric names, log keys written under the wrong parent, and coupled fields nothing else checks. Use when about to launch any sweep, when adding or editing a spec or its base config, when adding a backbone, architecture or dataset to an existing sweep family or asking what to watch out for in doing so, when the user asks whether a spec is right, why a swept hyperparameter had no effect, why every trial trained at the base learning rate, or why a run died partway. Not for launching the sweep afterwards (use launch-sweep) or for reading results (use watch-sweeps).
---

# Checking a sweep spec before launch

`sweep.py` has its own `report_new_keys` warning, but it fires at sweep creation — after the wandb sweep exists and an allocation is already held — and it is indiscriminate. Run the checks locally first:

```bash
uv run .claude/skills/check-sweep-spec/scripts/check_sweep_spec.py setup/sweep/<spec>.yml
uv run .claude/skills/check-sweep-spec/scripts/check_sweep_spec.py setup/sweep/*.yml --json
```

Exit 0 is clean (warnings allowed), 1 means errors, 2 bad usage. `--help` lists everything it checks.

Fix every error. Then judge each warning: the script cannot decide them, and that is deliberate.

## Judging a "creates a key" warning

A swept dot path that creates a key rather than overriding one is the failure that ran **333 trials across five sweeps at the base learning rate** — `run.optimizer.lr` was written as a sibling of the `all` block, wandb faithfully recorded each sampled value, and the optimizer never saw one.

But creating keys is also legitimate: the consumer may read the key with a default, so the base config simply omits it. Decide by reading the consumer:

```bash
grep -rn "<leaf key name>" src/ main.py
```

A `kwargs.get("x", default)` or `cfg.get("x", {})` means by design. No consumer at all means the path is stale. Three paths are already known-good and suppressed in the script, with the consumer named in a comment: `log.abandon.*`, `run.convergence.*`, `run.push_visualize_every`.

## The two checks a script cannot make

**Is `--trialtime` sized off the slowest configuration, not the mean?** It is enforced per trial, so an undersized budget guillotines trials mid-training and they yield nothing — this has cost two separate batches. Extrapolate from the first epoch's `it/s` on the slowest trunk in the batch, not from another trunk's number.

**Is the batch size inside the trunk's measured peak memory?** On an A5000's 24 GB, with the trunk training at batch 64: VGG 7.4–8.6 GB, densenet121 7.9, densenet201 12.4, densenet161 ~14.7, convnext_tiny 6.8, convnext_small 10.8, convnext_base 14.3. ProtoTree runs batch 128 for resnet18/34/50 and 64 for resnet101/152 and for any of the wide trunks above — doubling densenet161 overruns the card.

## Gotchas

- **`Logger` reads the top-level `cfg["log"]`, not `cfg["run"]["log"]`.** Anything under `run.log` is silently ignored, including the abandon gate — a config setting it there has **no gate at all**. This cost three retrains: `checkpoint.every` of 5 and then 1 both still wrote only epochs 0 and 50, because the top-level block said 50. The script errors on any `run.log.*` parameter.
- **`metric.name` must match a flat `<split>.<name>` key exactly,** because `Logger.save` flattens that way. A wrong `log.abandon.metric` raises `KeyError` at the abandon epoch — hours in, not at startup.
- **ProtoTree's `backbone_override.layers` matches trunk submodules by substring.** A resnet name like `layer4.1` matches *nothing* on a densenet or vgg, so instead of thawing the last block through warm-up it freezes the whole trunk, silently. The analogues are `features.denseblock4.denselayer24` + `features.norm5` for densenet161 and `features.40`/`features.41` for vgg16_bn. The script errors on this combination; confirm a new trunk's names by constructing the model and counting matches before launching.
- **Coupled fields nothing validates:** `run.dataset.shape` must agree with `model.img_size`, `prototype_shape[0]` must be a multiple of `num_classes`, and `rank`/`min_samples` change the class count that `num_classes` and `prototype_shape[0]` encode. The run dies partway, not at startup. The script covers the first two; the third needs a human.
- **A spec can be valid and still wrong at the edges.** When the best trials cluster against a bound, the bound is the finding: ConvNeXt's first `1e-7 .. 2e-5` range put two sweeps' optima at 1.80e-5 and 1.84e-5 with accuracy rising monotonically to the ceiling. Treat the first sweep as the measurement and widen once.
