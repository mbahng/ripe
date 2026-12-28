---
name: dry-run
description: >-
  Smoke-test a ripe config or sweep spec on this machine (mbarch, RTX 5070 Ti) before it costs a cluster allocation — prove it trains, surface the error if it does not, and measure peak VRAM so the cluster batch size comes from a measurement. Use whenever the user asks to run, try, test, smoke-test or sanity-check a config, spec or training run on this machine, locally, here, or "on my GPU" — including a bare "just run this" with no other qualification, since invoking main.py directly on a cluster config writes full checkpoints and OOMs on this smaller card. Also use to check a config works before launching, to find out whether something fits in memory or what batch size to use, or when a sweep spec is new or has been edited. Not for launching the real sweep (use launch-sweep), not for validating a spec's YAML without running it (use check-sweep-spec), and not for diagnosing a model that already trains (use debug).
---

# Dry-running a config locally

This machine is `mbarch` and the repo is here, so a dry run is **local** — no ssh, no Slurm, no queue. The full `bioscan_1m` (8.7 GB) and `canadian_invertebrates` (34 GB) datasets are under `data/`, so a dry run exercises the real data through the real code path.

The card is the thing to keep in mind: an **RTX 5070 Ti, 16303 MiB (~15.5 GB usable)**, against the cluster A5000's 24 GB. It is faster, so a dry run is cheap — 20–40 s — but a config sized for 24 GB can OOM here **by design**.

```bash
.venv/bin/python scripts/dry_run.py --cfg setup/cfg/prototree/prototree_resnet34_bioscan1m.yml
.venv/bin/python scripts/dry_run.py --spec setup/sweep/protopnet_densenet161_bioscan1m.yml --batch 32
.venv/bin/python scripts/dry_run.py --cfg <cfg> --fit 32 64 128    # memory vs batch
```

Exit 0 means it trained *and* wrote a val metric; exit 1 prints the last 25 lines of the failure. `--spec` applies the spec's fixed `value` parameters (19 of them for the densenet ProtoTree spec) so you are testing the trial, not the base config; swept distributions stay at the base config's values.

## What it changes, and why each is safe

Subsamples every split to 2% (`--subsample`), runs 1 warm + 1 joint epoch (`--epochs`), turns off checkpoints, diagnostics and wandb, and **removes the `log.abandon` gate** — a 2% run is below every threshold by construction, so leaving the gate in makes a healthy config look broken. It forces a push to happen (that is where the prototype models keep their surprises) but never visualises one: `_displayable` denormalises with 3-channel ImageNet statistics and crashes on a 4-channel DNA tensor.

## Reading the memory number

A single run reports one peak and **cannot be extrapolated** — most of it is the CUDA context, the weights and the prototype layer, none of which scale with batch. `--fit` measures several batch sizes and fits `peak ≈ fixed + slope·batch`. Measured on this card:

| config | batch | peak | |
|---|---|---|---|
| ProtoTree resnet34 | 32 / 64 / 128 | 2.12 / 3.30 / 6.75 GB | fit `0.39 GB + 50.3 MiB/sample` |
| ProtoTree densenet161 | 32 | 8.9 GB | fits |
| ProtoTree densenet161 | **64** (the cluster's own batch) | **14.88 GB** | **OOM here, fine on an A5000** |

The fit refuses to extrapolate past twice the largest batch measured, because a line through two points is not a licence — deriving a bound instead of measuring one is how the ConvNeXt learning-rate range shipped wrong.

## Gotchas

- **A local OOM is not a verdict on the config.** 15.5 GB is two-thirds of an A5000, so anything tuned for the cluster's 24 GB may not fit. Halve the batch with `--batch` and judge correctness from whether it *trains*, not from whether it fits. densenet161 ProtoTree is the worked example above.
- **The staged backbone has to be on this machine.** `saved/backbones/` differs between here and the cluster, and a missing trunk fails at startup with `FileNotFoundError: saved/backbones/<dataset>_<arch>/model.pt` in 7 s. Fetch it (`scp dcc-cs-01:xt/ripe/saved/backbones/<name>/model.pt ...`, one file per call — brace expansion does not survive zsh's `scp`) or point `backbone_checkpoint` at one that is here.
- **Read the failure output, which is on stdout.** `main.py` prints its traceback to stdout, not stderr, so anything that captures only stderr throws away the one thing a failed dry run exists to tell you.
- **A dry run cannot catch an accuracy problem.** At 2% of the data and two epochs, every metric is near chance — `hard_balanced_accuracy` 0.0 and `nll` at `ln(506) = 6.2266` are *expected*, not the never-learned signature. It answers "does this run and fit", nothing more.
- **Use `.venv/bin/python`, not `uv run`.** The repo's venv carries torch 2.14.1+cu130 built for this card.
- **Pair it with `check-sweep-spec`.** The validator catches a stale dot path or a mistyped metric without burning a GPU second; the dry run catches what only running reveals — a missing checkpoint, a shape mismatch, an OOM. Run the validator first.
