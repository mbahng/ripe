---
name: watch-sweeps
description: >-
  Check on, diagnose, and stop hyperparameter sweeps already running on the Duke CS cluster for this repo, and pull their results off disk. Use when the user asks what the status is, how the sweeps/runs/trials are doing, whether something crashed or collapsed, why a sweep is slow or stuck, which trial won, what the best accuracy so far is, to keep an eye on or babysit a batch, or to kill, stop, or tear down an agent or sweep, even phrased only as "what's the status" or "is it still training". Not for starting new sweeps (use launch-sweep) or for debugging model code itself (use debug).
---

# Watching sweeps on the cluster

Start every check with the batch's status table. It is read-only and resolves sweep ids off disk, so it works even after the panes have scrolled away.

```bash
command ssh -T -o BatchMode=yes -o ConnectTimeout=20 dcc-cs-01 \
  'bash -lc "cd ~/xt/ripe && scripts/sweep_status.sh setup/batch/<name>.tsv"'
```

Add `--verbose` for each sweep's directory and the last few pane lines. Without a manifest, list the batches with `ls ~/xt/ripe/setup/batch/`.

```
SESSION   SWEEP      JOB      TRIALS  EPOCHS  BEST      LAST
<session> <sweep id> GONE     <n>     <n>     <best>    <last pane line>
```

**`JOB GONE` with a live tmux session is the normal end state**, not an error: the allocation expired and the session outlived it. Confirm against the allocation's age rather than the session's existence.

## Reading it

- **`TRIALS` is the only honest progress signal.** Neither budget flag can stop a sweep hung inside `wandb.agent`: `--trialtime` is enforced against the `main.py` subprocess and `--walltime` is checked only between agent calls. Count trial directories on disk; do not trust that the agent process being alive means work is happening.
- **`BEST` is the spec's own `metric.name`** across every trial's `metrics.json`. A `-` means nothing has logged it yet.
- **Report the metric the model is scored on,** exactly as the spec names it (`val.balanced_accuracy`, not a soft or train-split stand-in), and pair every val number with the epoch it came from: test runs only at the final epoch, so a peak-val epoch has no test number.

To rank trials or find the winner, read `metrics.json` off disk rather than the wandb UI:

```bash
command ssh -T -o BatchMode=yes dcc-cs-01 'bash -lc "cd ~/xt/ripe && .venv/bin/python scripts/best_metric.py saved/sweep-<id> <split>.<name>"'
```

## Diagnosing

| symptom | cause | check |
|---|---|---|
| per-epoch time roughly triples (26 min where 8 is expected) | an orphaned trial is sharing the GPU | `srun --jobid=<id> --overlap nvidia-smi --query-compute-apps=pid,used_memory --format=csv` |
| a run of trials dying at epoch 1 with `torch.OutOfMemoryError` naming another process | same squatter, now over the card | the message's two numbers summing to ~23 GB means a squatter, not a trial that is genuinely too big |
| agent alive, log ends at `wandb.wandb_agent - INFO - Running runs: []`, `pgrep -af main.py` empty | hung inside `wandb.agent`, unbounded by both budget flags | count trial directories; restart the agent |
| many trials ending at the same early epoch | the `log.abandon` gate firing as designed | compare the abandoned trials' swept values against the survivors'; a clean split on one hyperparameter is the search range, not a bug |
| a sweep simply stops reporting | node failure, which is **silent in wandb** | cross-check `squeue` against the wandb run list; an I/O failure on one node killed two sweeps this way |
| the training loss pinned at `ln K` for K classes | the model is still predicting uniformly: the real "not learning" signature | compare against a healthy sibling's first epochs before calling it broken |

## Stopping an agent

`sweep.py` runs each trial as a `subprocess.Popen([... "main.py" ...])`, so SIGKILL on the parent **orphans the trial**, which keeps training and keeps its GPU memory. Kill the whole process group and verify:

```
C-z ; kill -9 -$(ps -o pgid= %1 | tr -d ' ')
srun --jobid=<id> --overlap nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

Plain `Ctrl-C` only kills the current trial; the agent starts the next one. Closing a sweep server-side needs `wandb sweep --stop <entity>/<project>/<id>` (or `--cancel` to kill active runs); agents finishing does not do it.

Ask the user before killing anything: an allocation given back may not come back.

## Gotchas

- **Never `pkill -f <pattern>` over ssh** where the pattern could match the ssh command line itself. It has killed the controlling session repeatedly. Kill by PID, or pick a pattern that cannot match itself.
- **Do not confirm a kill from a short observation window.** A trial directory sitting at the same epoch count across a 95 s check proves nothing when an epoch takes ~180 s: mid-epoch and dead are indistinguishable. Confirm against `nvidia-smi` on the node, or watch longer than one epoch. A squatter once looked dead this way, then burned 131 of a sweep's 139 trials over 5 h 48 m.
- **`tmux capture-pane` returns only the visible region.** Anything printed earlier is gone, including the sweep URL and the `srun: job N` line. Sweep ids come off disk and job ids from `saved/_batch/<manifest>.state`; `sweep_status.sh` handles both.
- **Always pipe pane output through `tr '\r' '\n'`.** tqdm's carriage returns otherwise collapse the pane into one unsearchable line and every `grep` silently fails.
- **Model-family specifics live in `.claude/references/sweep-families.md`, on the branches that have one.** If it exists, read its watching section: which metric a family is scored on, and which early-training readings are normal for it.
