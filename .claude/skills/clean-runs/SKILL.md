---
name: clean-runs
description: >-
  Reclaim disk under saved/ by pruning sweep output — delete trials that never started, died at startup, OOM-ed at epoch 1, never learned, or did not place in the top few, and thin the surviving trials' per-epoch checkpoints. Use when the user asks to clean up, prune, delete, or garbage-collect old runs, trials, sweeps or checkpoints, to free or reclaim disk or space, when the xtmp quota is close to full, when a launch is blocked for space, or when he asks what is safe to delete under saved/. Not for reading a sweep's results, finding which trial won, or stopping a running agent (all watch-sweeps), and not for staging a checkpoint you want to keep (use add-backbone, which copies it out of harm's way first). It only ever deletes; it never reports an accuracy.
---

# Pruning sweep output

A finished sweep is mostly waste: abandoned trials hold checkpoints nobody will load, and even a winning trial keeps a 45–350 MB `model.pt` for each of its 76 epochs. `scripts/clean_runs.py` plans and applies the pruning. **It is dry-run by default and `--execute` refuses while any job of yours is queued.**

## Procedure

- [ ] 1. **Check nothing is running.** `squeue -u mb625`. The script refuses `--execute` otherwise, but know the answer before you start: a sweep writing into `saved/` while this deletes is how a good trial disappears.
- [ ] 2. **Record the starting position**, so the result is measurable: `quota -s | grep xtmp`.
- [ ] 3. **Plan, and write it to a file.** Nothing is deleted here.
      ```bash
      command ssh -T -o BatchMode=yes dcc-cs-01 'bash -lc "cd ~/xt/ripe && scripts/../.venv/bin/python scripts/clean_runs.py --root saved --json /usr/project/xtmp/mb625/clean_plan.json"'
      ```
      The per-sweep table shows how many trials are kept, dropped and thinned, and what each frees. Expect the walk to take minutes: it sizes every file over NFS.
- [ ] 4. **Read the plan before applying it.** Per *trial*, confirm the kept set still contains the best-val epoch, the epoch carrying the test metrics, the first and the last. Pool those per trial, not per sweep — pooling across trials makes one trial's kept epoch look thinned because another trial's same-numbered epoch was not.
- [ ] 5. **Show the user the totals and the rules, and get a go-ahead** before `--execute`. This is irreversible and there is no trash directory.
- [ ] 6. **Execute, then re-measure.**
      ```bash
      ... scripts/clean_runs.py --root saved --json .../clean_plan.json --execute
      quota -s | grep xtmp
      ```

## What it keeps

Per sweep, the top `--keep-top` trials (default 3) ranked by **that sweep's own `metric.name`**, read from its `sweep.yml` — so ProtoTree sweeps rank by `postpush_val.hard_balanced_accuracy` and the rest by `val.balanced_accuracy`. Inside a kept trial it keeps epoch 0, every `--every`-th epoch (default 5), the best-val epoch, the epoch carrying the test metrics, and the last epoch.

A trial is deleted outright when it never started (no epoch directory), died at startup (epoch dirs with no metrics), never learned (best score at chance, `≤ 2/num_classes`), or placed outside the top N.

## What it will not touch

- **`metrics.json`, ever** — only weights and optimizer state are removed from a thinned epoch. Every accuracy in CLAUDE.md's **model registry** is rebuilt from those files by `scripts/model_registry.py`; delete them and the numbers become folklore.
- **`saved/backbones/`**, and the `(sweep, trial, epoch)` any `source.json` names, which are protected automatically. Staging copies rather than symlinks so the artifact survives regardless, but keeping the source epoch is what lets a staged score be re-derived.
- **Named run directories** (`saved/<name>/`, not `saved/sweep-*/`). The hand-built experiments — `alpK_t0.9_reg`, `gpt_bio_I_1024`, `prototree_img_r34_d11` — are cited by name throughout CLAUDE.md and are not ranked against anything, so the script ignores them. Prune one only on an explicit request, by path.

## Gotchas

- **Trial directories keep no logs**, so "crashed" and "OOM-ed" cannot be read from a message. They are inferred from disk shape: an epoch-1 OOM leaves epoch dirs with no usable `metrics.json`, which is the `died at startup` reason. If you need the actual error, it was only ever in the tmux pane.
- **A truncated `metrics.json` is normal** on the last epoch of a guillotined trial — the file is written while the process is being killed. The script treats an unparseable one as absent rather than crashing, and so should anything else reading them.
- **`--keep-top` ranks on the sweep metric, which may be absent from most epochs.** `postpush_val.*` only exists on push epochs, so a trial's rank comes from the push epochs alone; the script falls back to the plain `val` split when the configured split is missing from an epoch.
- **Check the quota, not the filesystem.** `df` on `/usr/project/xtmp` shows the shared 400 TB and will look fine at 160 TB free while your own 20 TB is nearly gone. `quota -s | grep xtmp` is the number that blocks a launch.
- **Sizing the plan is slow and the estimate is of files, not blocks.** Reclaimed space measured by `quota` will differ slightly.
- **Five legacy trunks under `saved/backbones/resnet*_506` are unreferenced** and their source trials are already pruned, so nothing can re-derive them. They are not sweep output and this script will not touch them; deleting them is a separate, explicit decision.
