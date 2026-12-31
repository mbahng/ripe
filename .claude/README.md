# ripe: Claude Code skills and agents

Project skills and agents for running this repo's sweeps on the Duke cluster. A **skill** is a procedure that triggers on my intent and runs in the main session, where it sees the conversation and can stop to ask me. An **agent** runs in a fresh context and reports back once, justified by independence, isolation, or restriction. The global skills and agents, and the shared references they read, are documented in `~/dotfiles/claude/README.md`.

**Branch layout.** The skills and agents here are model-family-agnostic and live on `main`, so every branch has them unchanged. A branch with family-specific details (batch sizes, memory tables, metrics a family is scored on) adds `.claude/references/sweep-families.md`, which each skill and agent reads when it exists. Keep the shared files identical across branches so merging `main` in never conflicts; put anything family-specific in that file instead.

In the diagrams, blue boxes run in the main session, orange are subagents, green is another skill, purple a script, yellow a decision left to me; solid arrows route or spawn, dashed arrows read, dotted arrows hand off to me. Diagrams are drawn by `~/dotfiles/claude/diagrams/make_diagrams.py check-sweep-spec launch-sweep watch-sweeps clean-runs dry-run --out <dir>`, then copied into `.claude/diagrams/`.

## Skills

### `launch-sweep`

1. *Procedure.* Launches a batch of sweeps on `dcc-cs`, one tmux session and GPU allocation each: has `check-sweep-spec` validate every spec in the manifest, clears stale tmux sessions, checks the quota, commits and does one central pull, submits the allocations, starts the agents once Slurm reports them RUNNING, and verifies every sweep is training before handing off to `watch-sweeps`.
2. *Repository details.* A batch is a manifest under `setup/batch/`, and the mechanical steps are `scripts/launch_sweeps.sh` and `scripts/start_agents.sh`, which live in `scripts/` so they reach `~/xt/ripe` through the one pull; runtime state goes to `saved/_batch/<manifest>.state`. Allocations need `--mem=64G` and one hour more than `--walltime`, readiness comes from `squeue` rather than my oh-my-zsh prompt, and `--trialtime` is sized from the slowest configuration.
3. *Why a skill.* It spends GPU allocations and drives tmux and Slurm, outward-facing actions I watch and approve.
4. *Why not an agent.* An agent can't stop to ask before submitting an allocation, and the unresolved spec warnings it hits are mine to settle.

<p align="center"><img src="diagrams/launch-sweep.png" width="546" alt="launch-sweep delegation diagram"></p>

### `watch-sweeps`

1. *Procedure.* Checks status, diagnoses, pulls results, and stops sweep agents safely: starts from the batch's read-only status table, reads trial counts and the best metric off disk, matches symptoms (a squatting orphan, a hung `wandb.agent`, an abandon wave, a silent node failure) to their causes, and kills an agent's whole process group only after I confirm.
2. *Repository details.* Status comes from `scripts/sweep_status.sh`, which resolves sweep ids off disk and job ids from `saved/_batch/<manifest>.state` because `tmux capture-pane` only shows the visible region; winners come from `scripts/best_metric.py` over `metrics.json`, not the wandb UI. `JOB GONE` beside a live session is the normal end state, and `sweep.py` runs each trial as a subprocess, so killing only the agent orphans the trial on the GPU.
3. *Why a skill.* Status is a back-and-forth with me, and stopping a sweep agent (killing its process group) is a destructive step I confirm.
4. *Why not an agent.* An agent can do neither: it reports once and can't stop for my confirmation before a kill.

<p align="center"><img src="diagrams/watch-sweeps.png" width="546" alt="watch-sweeps delegation diagram"></p>

### `clean-runs`

1. *Procedure.* Prunes sweep output to reclaim disk: checks nothing is queued, records the quota, writes a dry-run plan, checks per trial that the best-val, test, first and last epochs survive, shows me the totals, and executes only after my go-ahead, then re-measures.
2. *Repository details.* `scripts/clean_runs.py` keeps the top `--keep-top` trials per sweep by that sweep's own `metric.name` and thins their checkpoints; it never deletes `metrics.json`, `saved/backbones/` or anything a `source.json` names, or named run directories, and `--execute` refuses while I have a job queued. Space is measured with `quota -s | grep xtmp`, not `df`, which shows the shared 400 TB.
3. *Why a skill.* It deletes data, irreversibly, only after I approve the dry run.
4. *Why not an agent.* An agent can't stop for that approval.

<p align="center"><img src="diagrams/clean-runs.png" width="546" alt="clean-runs delegation diagram"></p>

### `dry-run`

1. *Procedure.* Smoke-tests a config or sweep spec on mbarch's GPU before it costs an allocation: proves it trains and writes a val metric, surfaces the error if it doesn't, and measures peak VRAM, optionally fitting memory against batch size.
2. *Repository details.* Runs locally with `.venv/bin/python scripts/dry_run.py` (no ssh, no `uv run`) on the full datasets under `data/`, subsampled to 2% with checkpoints, wandb and the `log.abandon` gate off. The RTX 5070 Ti has ~15.5 GB against the A5000's 24 GB, so a local OOM is not a verdict on the config; the peak is nvidia-smi's view, and `--fit` refuses to extrapolate past twice the largest batch measured.
3. *Why a skill.* I trigger it directly ("just run it here"), and its peak-VRAM number feeds my batch-size decision in this conversation.
4. *Why not an agent.* An agent would add a handoff to a run whose output is already short. `code-verifier` also calls it for end-to-end checks.

<p align="center"><img src="diagrams/dry-run.png" width="546" alt="dry-run delegation diagram"></p>

### `commit`

1. *Procedure.* Commits the working tree, routing each change to `main` (shared machinery) or to this branch, then rebases every other branch onto the new `main` and pushes. On `prototype` it also keeps `CLAUDE.md` lean: implementation write-ups go to `docs/` and traps to `LESSONS.md`.
2. *Repository details.* Extends the global `commit` skill; the branch model and the `prototype` restructure rule are in `.claude/skills/commit/SKILL.md`.
3. *Why a skill.* It needs no decision from me mid-run, and a conflict is reported rather than resolved.
4. *Why not an agent.* It acts on my working tree and pushes, which an agent in a fresh context should not.

## Agents

### `check-sweep-spec`

1. *Procedure.* Checks sweep specs against their base configs before launch (stale dot paths, metric names, coupled fields, sentinels, `--trialtime` and memory budgets) and returns every error with a proposed fix and every warning classified as legitimate, a bug, or unresolved.
2. *Repository details.* Its script lives at `scripts/check_sweep_spec.py`, and it classifies each warning by grepping for the code that consumes the key, since a created key ran 333 trials at the base learning rate. It checks by hand that nothing sits under `run.log` (the `Logger` reads top-level `log`), and `launch-sweep` spawns it for the whole manifest. It is read-only and never touches the cluster.
3. *Why an agent.* The main session usually just wrote the spec and reads what it meant rather than what it wrote; a fresh context didn't write it.
4. *Why not a skill.* As a skill it would check its own spec in that same session. It settles what the code can settle and hands the unresolved warnings back for the main session to bring to me.

<p align="center"><img src="diagrams/check-sweep-spec.png" width="546" alt="check-sweep-spec delegation diagram"></p>

## Docs

The implementation write-ups that used to be in `CLAUDE.md`. Traps and lessons are in `LESSONS.md`.

- [`docs/cluster.md`](docs/cluster.md): the cluster and the local mbarch machine, the launch recipe, staging backbones, resuming.
- [`docs/forward-pass.md`](docs/forward-pass.md): what ProtoPNet, ProtoTree, ALP and CAL compute, and what the parameterisation costs.
- [`docs/family-specifics.md`](docs/family-specifics.md): what each family needs from its sweep and config, and the TesNet and Deformable ProtoPNet port.
- [`docs/batch-sizes.md`](docs/batch-sizes.md): measured peak memory per trunk, batch and family, and the batch sizes chosen.
- [`docs/model-registry.md`](docs/model-registry.md): the best score of every trained model and every full-budget sweep, with spread.
- [`docs/multimodal-alp.md`](docs/multimodal-alp.md): the multimodal ALP recipe, loss, and the t=0.9 ceiling experiments.
- [`docs/cal.md`](docs/cal.md): CAL results, the deferral frontier, and why it is not smooth.
- [`docs/readme-structure.md`](docs/readme-structure.md): how the README is laid out.
