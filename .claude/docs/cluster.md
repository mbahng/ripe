# Cluster and local operations

How to drive the Duke cluster and the local mbarch machine for sweeps: the environment, the launch recipe, staging backbones and resuming. The procedures are also encoded in the `launch-sweep`, `watch-sweeps`, `clean-runs` and `dry-run` skills; the traps are in `.claude/LESSONS.md`.

Operational notes for running hyperparameter sweeps on the Duke cluster. The mechanics of `sweep.py` itself (spec format, `--count` / `--walltime` / `--trialtime`, where output lands) are in `README.md` under **Hyperparameter Sweeps** — this file is the part that isn't in the code: how to drive the cluster, what each model family needs, and the mistakes that have actually cost runs.

## Skills

Four project skills in `.claude/skills/` and one project agent in `.claude/agents/` carry the sweep workflow and the porting workflow; prefer them over re-deriving these notes, and keep them in step when a procedure here changes.

| skill | for |
|---|---|
| `launch-sweep` | launching a batch: manifest, allocations, agents, verification |
| `watch-sweeps` | status, diagnosis, results, stopping an agent safely |
| `clean-runs` | pruning sweep output to reclaim disk, dry-run first |
| `dry-run` | smoke-testing a config on mbarch before it costs an allocation |

| agent | for |
|---|---|
| `check-sweep-spec` | checking specs against their base configs **before** launch, from a fresh context; `launch-sweep` spawns it for the whole manifest (script: `scripts/check_sweep_spec.py`) |

The cluster-side scripts they drive are in `scripts/` (they have to arrive through the one central pull); batch manifests are in `setup/batch/`. `scripts/check_*_equivalence.py` and `scripts/check_prototree_routing.py` are the local guards on model arithmetic -- no GPU, no data, about a second each; run the relevant one after touching a model file.

The reference PDFs this file cites by name (`Multimodal_ProtoTree.pdf`, ProtoPNeXt, the ProtoPNet supplement) are gitignored because they are 116 MB together; **`docs/references.md` records what is in each and what we took from it**, including the ProtoPNeXt findings we already implement and the one we do not.

## The environment

| | |
|---|---|
| ssh host | `dcc-cs-01` (lands on `compsci-login-01`) |
| user | `mb625` |
| repo | `~/xt/ripe` → `/usr/project/xtmp/mb625/ripe` |
| venv | `source .venv/bin/activate` inside the repo |
| partition | `compsci-gpu`, `--gres=gpu:a5000` |
| wandb | entity `bahngmc-duke-university`, project `multimodal_protopnets` |

`~/xt` is `xtmp`, a shared 400 TB filesystem mounted on every node. That matters for two reasons: all agents write into the same `saved/sweep-<id>/`, and the datasets live there too, so ten concurrent jobs contend on it.

Datasets: `bioscan1m` (506 species) and `caninv` (494 classes). Both are fixed-split with train/val/test; the trainer runs one test evaluation at the end of training.

### The local machine

`mbarch` is the Arch desktop, and the repo lives there too, so a smoke test needs no ssh. The full datasets are under `data/` -- `bioscan_1m` 8.7 GB, `canadian_invertebrates` 34 GB -- so a local run exercises the real data through the real code path.

| | |
|---|---|
| GPU | RTX 5070 Ti, 16303 MiB (~15.5 GB usable) |
| torch | 2.14.1+cu130, in the repo's own `.venv` (not `uv run`) |
| host | 16 cores, 30 GB RAM |

**It is faster than an A5000 but has two thirds of its memory**, so a config sized for the cluster can OOM here by design. Measured peaks with `scripts/dry_run.py`: ProtoTree resnet34 is 2.5 / 3.7 / 7.3 GB at batch 32 / 64 / 128, fitting `1.3 GB + 38 MiB/sample`; ProtoTree densenet161 is 9.2 GB at batch 32 and **OOMs at the cluster's own batch 64**. **Batch sizes** has the same measurement for every trunk and family, and the caveats that make these numbers mean what they say. Halve the batch locally and judge a dry run by whether it trains, not by whether it fits. A dry run costs 20-40 s.

Note `saved/backbones/` differs between the two machines: a spec whose trunk is not staged here dies in 7 s with `FileNotFoundError` on `model.pt`.

## The launch recipe

### 1. Edit, commit and push locally, pull once centrally

Work on the specs and configs in the local checkout, commit, push to `origin/prototype`, then do **one** pull on the cluster:

```
ssh dcc-cs-01 'cd ~/xt/ripe && git fetch && git reset --hard origin/prototype'
```

Never pull from inside the tmux panes. Five concurrent pulls into the same NFS checkout corrupted the repo once already.

### 2. One tmux session per sweep

Name them so they're greppable — `pt_bio50`, `pp_can152`, `rn_bio18`:

```
tmux new-session -d -s pt_bio50
tmux send-keys -t pt_bio50 'srun --nodes=1 --ntasks-per-node=1 --cpus-per-task=16 \
  --mem=64G --partition=compsci-gpu --gres=gpu:a5000 --time=73:00:00 --pty zsh -i' C-m
```

- **`--mem=64G` is mandatory.** The partition default is 4.5 GB and omitting it is what OOM-killed a whole batch of trials. The `sr` wrapper has no `--mem` flag, which is why this uses `srun` directly.
- **`--cpus-per-task=16`** — the dataloaders use 8+ workers.
- **Allocate one hour more than the agent's `--walltime`** (73 h for a 72 h sweep) so the agent exits cleanly rather than being reclaimed mid-trial.

### 3. Wait for the allocation, *then* start the agent

The allocation can pend for minutes to hours. Do not type ahead of `srun` — keys sent before the shell exists are swallowed. Poll for the prompt, and **clear the pane and its scrollback before deciding** whether the node is up:

```
tmux send-keys -t pt_bio50 'clear && tmux clear-history' C-m   # before polling
tmux capture-pane -p -t pt_bio50 | tr '\r' '\n' | tail -5
```

Stale `srun: job ... has been allocated resources` lines left in the scrollback have fired launchers against sessions that were still pending. The `tr '\r' '\n'` is also required generally — tqdm's carriage returns otherwise collapse the entire pane into one unsearchable line.

**Do not detect readiness by sniffing for a shell prompt.** The prompt here is an oh-my-zsh theme whose last line is `> ripe git:(prototype)` -- no `$`, no `#` -- so the obvious test silently never fires and every agent sits unstarted while the nodes burn allocation. Take readiness from Slurm instead, which cannot drift with the shell theme:

```
pane=$(tmux capture-pane -p -t "$s" | tr '\r' '\n')
jobid=$(echo "$pane" | grep -oE 'srun: job [0-9]+' | head -1 | grep -oE '[0-9]+')
state=$(squeue -j "$jobid" -h -o "%T")
last=$(echo "$pane" | grep -v '^[[:space:]]*$' | tail -1)
# RUNNING = the allocation exists; a trailing non-srun line = the shell is up
[ "$state" = RUNNING ] && [[ "$last" != srun:* ]] && send_the_agent_command
```

Also note `tmux capture-pane` only returns the *visible* region, so a sweep URL printed minutes ago is gone. Read sweep ids off disk (`grep '^name:' saved/sweep-*/sweep.yml`), not off the pane.

Once the allocation has landed:

```
tmux send-keys -t pt_bio50 'cd ~/xt/ripe && source .venv/bin/activate && \
  python sweep.py --cfg setup/sweep/prototree_resnet50_bioscan1m.yml \
  --walltime 72 --trialtime 10' C-m
```

Each session creates its own sweep. To put several agents on *one* sweep, create it once with no budget flag and pass `--id <sweep id>` on every agent — otherwise you get N separate sweeps. (This has happened: a sweep-id scrape timed out, the launcher re-ran, and two `prototree_resnet50_caninv` sweeps appeared in the UI.)

### 4. Verify, don't assume

```
squeue -u mb625                              # all jobs RUNNING, 16 CPUs / 64 G
tmux capture-pane -p -t pt_bio50 | tr '\r' '\n' | grep -E 'Created sweep|Loading Model|Trial config'
```

After ~20 min the wandb API should show one `running` run per sweep and zero `crashed`/`failed`.

## Staging backbones

ProtoPNet and ProtoTree both start from a swept resnet. Copy (don't symlink — sweep dirs get pruned) the winning checkpoint to a stable path with provenance:

```
saved/backbones/<dataset>_<arch>/model.pt
saved/backbones/<dataset>_<arch>/cfg.yml
saved/backbones/<dataset>_<arch>/source.json   # sweep, trial, epoch, score, dataset, arch
```

**Provenance has two valid shapes, and demanding the first of everything is a bug.** A sweep trial is identified by `sweep` + `trial` + `epoch`; a hand-trained model has none of those and is identified by a `source` path. `audit_backbones.py` first required the sweep form of every artifact and so warned about three models for lacking ids they can never have.

**Use `scripts/stage_backbone.py`; it is the only thing that should write `source.json`.** Writing it by hand let three schemas into `saved/backbones/` — the resnets carried the full set, the `*_506` dirs said `run` instead of `trial` and omitted `dataset`/`arch`, and the densenet161/vgg16_bn dirs recorded only a source path. All are normalised now, and `scripts/audit_backbones.py` loads every staged trunk through both models to keep it that way.

Fourteen trunks are staged: `{bioscan1m,caninv}_resnet{18,34,50,101,152}`, `bioscan1m_{densenet161,vgg16_bn,geneticcnn}`, plus five unreferenced legacy `resnet*_506` copies. `resnet50_caninv_494_v3` has no provenance at all and nothing points at it.

**Every trunk loads by one mechanism**: the flat classifier `state_dict` is re-prefixed onto `backbone.`, keys matching `HEAD_PREFIXES` are dropped, and the remaining key set must match exactly. `geneticcnn` was the exception until `fc1.` was added to those prefixes — its head is not called `fc`, so it had to be stripped by hand at staging.

## Resuming

`python main.py --cfg saved/<name>/cfg.yml --resume`. `Config._prepare_cfg_from_checkpoint` picks the newest epoch dir holding `model.pt` *and* every optimizer file the run's shape needs — one `optimizer.pt` for single-phase, three named files for ProtoPNet/ProtoTree — and raises if no epoch qualifies. It requires both `log.checkpoint.model` and `log.checkpoint.optimizer` to have been true.
