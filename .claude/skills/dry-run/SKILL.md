---
name: dry-run
description: >-
  Smoke-test a ripe config or sweep spec on this machine (mbarch, RTX 5070 Ti) before it costs a cluster allocation: prove it trains, surface the error if it does not, and measure peak VRAM so the cluster batch size comes from a measurement. Use whenever the user asks to run, try, test, smoke-test or sanity-check a config, spec or training run on this machine, locally, here, or "on my GPU", including a bare "just run this" with no other qualification, since invoking main.py directly on a cluster config writes full checkpoints and can OOM on this smaller card. Also use to check a config works before launching, to find out whether something fits in memory or what batch size to use, or when a sweep spec is new or has been edited. Not for launching the real sweep (use launch-sweep) and not for diagnosing a model that already trains (use debug).
---

# Dry-running a config locally

This machine is `mbarch` and the repo is here, so a dry run is **local**: no ssh, no Slurm, no queue. The full datasets are under `data/`, so a dry run exercises the real data through the real code path.

The card is the thing to keep in mind: an **RTX 5070 Ti, 16303 MiB (~15.5 GB usable)**, against the cluster A5000's 24 GB. It is faster, so a dry run is cheap (seconds to a minute), but a config sized for 24 GB can OOM here **by design**.

```bash
.venv/bin/python scripts/dry_run.py --cfg setup/cfg/mlp_mnist.yml
.venv/bin/python scripts/dry_run.py --spec setup/sweep/resnet50_bioscan1m.yml --batch 32
.venv/bin/python scripts/dry_run.py --cfg <cfg> --fit 32 64 128    # memory vs batch
```

Exit 0 means it trained *and* wrote a val metric; exit 1 prints the last 25 lines of the failure. `--spec` applies the spec's fixed `value` parameters so you are testing the trial, not the base config; swept distributions stay at the base config's values.

## What it changes, and why each is safe

Subsamples every split to 2% (`--subsample`), shortens training to `--epochs` (a single-phase config gets `run.total_epochs`; a multi-phase family's per-phase keys are shortened instead), turns off checkpoints, diagnostics and wandb, and **removes the `log.abandon` gate**: a 2% run is below every threshold by construction, so leaving the gate in makes a healthy config look broken. Every family-specific override is applied only if the config has that key, so the script is safe on any config.

## Reading the memory number

A single run reports one peak and **cannot be extrapolated**: most of it is the CUDA context and the weights, neither of which scales with batch. `--fit` measures several batch sizes and fits `peak ≈ fixed + slope·batch`. The fit refuses to extrapolate past twice the largest batch measured, because a line through two points is not a licence.

## Gotchas

- **A local OOM is not a verdict on the config.** 15.5 GB is two-thirds of an A5000, so anything tuned for the cluster's 24 GB may not fit. Halve the batch with `--batch` and judge correctness from whether it *trains*, not from whether it fits.
- **Read the failure output, which is on stdout.** `main.py` prints its traceback to stdout, not stderr, so anything that captures only stderr throws away the one thing a failed dry run exists to tell you.
- **Check the epoch count before trusting a memory number.** A dry run that exits 0 has not proved it ran the phase you are measuring; a config whose dry run finishes much faster than a sibling's is probably not measuring the same thing.
- **`peak VRAM` is nvidia-smi's view of the process**, the allocator pool plus the CUDA context, which is what decides whether a run fits. It is *not* `torch.cuda.max_memory_allocated`, which can be 1–5 GB lower; never compare a figure from one against a figure from the other.
- **A reading at 14.7–15.0 GB is the card, not the config.** The allocator compresses under pressure, so the curve bends at the ceiling. Fit a slope from the two smallest clean points; never extrapolate from a pinned one.
- **A dry run cannot catch an accuracy problem.** At 2% of the data and an epoch or two, every metric is near chance and the loss near `ln K`; that is expected. It answers "does this run and fit", nothing more.
- **Use `.venv/bin/python`, not `uv run`.** The repo's venv carries the torch build for this card.
- **Pair it with the `check-sweep-spec` agent.** The validator catches a stale dot path or a mistyped metric without burning a GPU second; the dry run catches what only running reveals (a missing checkpoint, a shape mismatch, an OOM). Run the validator first.
- **Model-family specifics live in `.claude/references/sweep-families.md`, on the branches that have one.** If it exists, read its dry-run section: measured memory tables and the phase overrides a family needs.
