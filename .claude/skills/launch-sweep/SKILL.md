---
name: launch-sweep
description: >-
  Launch a batch of wandb hyperparameter sweeps for this repo on the Duke CS cluster (`dcc-cs-01`, SLURM, A5000 nodes), one tmux session and one GPU allocation per sweep. Use when the user asks to run, launch, kick off, or start sweeps or training on the cluster, to sweep a model or backbone, to "run these as sweeps", to relaunch a sweep that ran out of time, or to set several agents working on one shared sweep instead of separate ones — even if he names only the model ("sweep ProtoTree on densenet161") and not the cluster. Not for checking on or killing sweeps that are already running (use watch-sweeps), not for validating a spec on its own (use check-sweep-spec), and not for generic ssh or job submission on other machines (use remote).
---

# Launching a batch of sweeps

`sweep.py` creates a wandb sweep and runs one agent against it; each agent needs its own GPU allocation, held open by an `srun --pty` inside a tmux session on the login node. The mechanics of the spec format are in `README.md` under **Hyperparameter Sweeps**; this skill is the launch procedure and the failures it exists to prevent.

Three scripts in the repo do the mechanical parts. They live in `scripts/` rather than in this skill because they must reach `~/xt/ripe` through the one central `git pull`:

| script | does |
|---|---|
| `scripts/launch_sweeps.sh` | creates the tmux sessions and submits the allocations |
| `scripts/start_agents.sh` | starts the agents once Slurm says the nodes are up |
| `scripts/sweep_status.sh` | the read-only status table (see `watch-sweeps`) |

All three take a **batch manifest**, a whitespace-separated table under `setup/batch/` committed alongside the specs. `setup/batch/frontier8.tsv` is a real one to copy.

```
# session  spec                                             trialtime
pt_r34     setup/sweep/prototree_resnet34_bioscan1m.yml      12
pt_d161    setup/sweep/prototree_densenet161_bioscan1m.yml   18
```

Session names must be greppable and short (`pt_bio50`, `pp_can152`, `rn_bio18`). Runtime state — Slurm job ids, resolved sweep ids — goes to `saved/_batch/<manifest>.state`, not the manifest.

## Procedure

- [ ] 1. **Validate every spec in the manifest** before anything is launched. A stale dot path or a mistyped metric is free to fix now and costs a 72 h allocation later. Run it directly rather than handing off:
      ```bash
      uv run .claude/skills/check-sweep-spec/scripts/check_sweep_spec.py $(awk '!/^[[:space:]]*#/ && NF>=3 {print $2}' setup/batch/<name>.tsv)
      ```
      Exit 1 means errors: stop and fix them. Warnings need a judgement call — load `check-sweep-spec` for how to make it, and for the two checks the script cannot make (`--trialtime` from the slowest config, batch size against measured memory).
- [ ] 2. **Clear stale tmux sessions.** `command ssh -T dcc-cs-01 'bash -lc "tmux ls"'`. Sessions outlive their allocations, and a dead session is indistinguishable from a pending one — `launch_sweeps.sh` skips any name that already exists, so a leftover session silently means no allocation. Kill the stale ones by name (`tmux kill-session -t <name>`), and if that empties the server, `tmux kill-server` and let the next launch recreate it.
- [ ] 3. **Check the quota**, since a batch can easily add a terabyte: `quota -s | grep xtmp` against `du -sh ~/xt/ripe/saved`. A ProtoPNet trial with per-epoch optimizer checkpoints is ~19 GB versus ~0.3 GB without; a ProtoTree model is ~120 MB an epoch and its optimizer triple is 3× that. For a sweep, set `log.checkpoint.optimizer: false` in the spec — trials are never resumed, so the optimizer files buy nothing.
- [ ] 4. **Commit, push, pull once.** Edit specs and configs in the local checkout, commit, push to `origin/prototype`, then do exactly **one** central pull. Never pull from inside a pane: five concurrent pulls into the same NFS checkout corrupted the repo.
      ```bash
      command ssh -T -o BatchMode=yes dcc-cs-01 'bash -lc "cd ~/xt/ripe && git fetch -q && git reset -q --hard origin/prototype && git log --oneline -1"'
      ```
- [ ] 5. **Launch the allocations.**
      ```bash
      command ssh -T -o BatchMode=yes dcc-cs-01 'bash -lc "cd ~/xt/ripe && scripts/launch_sweeps.sh setup/batch/<name>.tsv --walltime 71"'
      ```
      The allocation gets `--walltime + 1` hours so the agent exits cleanly instead of being reclaimed mid-trial. Pass `--dry-run` first if the manifest is new.
- [ ] 6. **Wait, then start the agents.** Allocations pend from minutes to hours, so poll `squeue -u mb625` and re-run `start_agents.sh` until every row reports STARTED. It is idempotent and leaves pending rows alone.
      ```bash
      command ssh -T -o BatchMode=yes dcc-cs-01 'bash -lc "cd ~/xt/ripe && scripts/start_agents.sh setup/batch/<name>.tsv --walltime 71"'
      ```
      To put several agents on **one** sweep, create it once with no budget flag and pass `--id <sweep id>` to every agent; otherwise each session makes its own sweep.
- [ ] 7. **Verify, don't assume.** `squeue` shows every job RUNNING at 16 CPUs / 64 G; each pane shows `Created sweep`, `Loading Model`, and `Loaded <N> backbone tensors`; after ~20 min the wandb API shows one `running` run per sweep and zero `crashed`/`failed`. Then hand off to `watch-sweeps`.

## Choosing the budgets

`--trialtime` must come from the **slowest** configuration in the search space, never the mean — it is enforced per trial against the `main.py` subprocess, and a guillotined trial yields nothing at all. Two separate batches have been lost this way: 9 h cut bioscan r18 off at epoch 42/75, and 12 h killed all six bioscan r152 trials around epoch 60/76 with no test numbers. Measure the first epoch's `it/s` and extrapolate rather than reusing another trunk's number: on the 2026-12-21 batch the densenet161 and vgg16_bn ProtoTrees ran 547 batches at batch 64 against resnet34's 274 at 128, so ~2.2× the per-epoch cost, and the 12 h given to `pt_v16` left it at 0.5081 against resnet34's 0.7689.

`--walltime` is checked only *between* `wandb.agent` calls. Set it one hour below the allocation.

## Gotchas

- **`--mem=64G` is mandatory.** The partition default is 4.5 GB and omitting it OOM-killed a whole batch. The `sr` wrapper has no `--mem` flag, which is why the script calls `srun` directly.
- **Readiness comes from Slurm, never from a shell prompt.** The cluster's oh-my-zsh theme ends its prompt with `> ripe git:(prototype)` — no `$`, no `#` — so the obvious prompt test silently never fires and every agent sits unstarted while the nodes burn allocation. `start_agents.sh` gates on `squeue -h -o %T` being RUNNING plus a trailing line that is not `srun:*`.
- **Do not type ahead of `srun`.** Keys sent before the shell exists are swallowed. The cluster's oh-my-zsh also now prompts to update at login and has swallowed an `srun` that way — the allocation still succeeded, so the pane looked idle while sitting on a compute node. `squeue -u mb625` is the check, not the pane.
- **A live allocation cannot be extended.** `scontrol update JobId=<id> TimeLimit=...` returns `Access/permission denied`; Slurm only lets users *reduce* a limit. The `--time` chosen at `srun` is final, so a sweep needing more time needs a **new** job. Acquire the new allocation *before* releasing the old one whenever you need at least as many GPUs back — the a5000 pool is routinely at 90% utilisation.
- **`tmux capture-pane` returns only the visible region,** so a sweep URL printed minutes ago is gone. Read sweep ids off disk (`grep '^name:' saved/sweep-*/sweep.yml`); `sweep_status.sh` does this. Pipe every pane read through `tr '\r' '\n'` or tqdm's carriage returns collapse it into one unsearchable line.
- **Two jobs can land on one node.** That is fine — Slurm's cgroup gives each its own card; verify with `srun --jobid=<id> --overlap nvidia-smi --query-gpu=index,uuid,memory.used --format=csv`.
- **Use the repo venv, not `uv`.** `dcc-cs` has no `uv` on the login PATH; the agents run `source .venv/bin/activate` inside `~/xt/ripe`.
