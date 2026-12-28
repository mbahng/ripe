#!/bin/bash
# Create one tmux session per sweep in a batch manifest and put an srun
# allocation in each. Does NOT start the agents: allocations pend for minutes to
# hours, and keys sent before the shell exists are swallowed. Run
# start_agents.sh once the allocations land.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
source scripts/_batch_lib.sh

WALLTIME=71
DRY=0
MANIFEST=""

usage() {
  cat <<'USAGE'
Usage: scripts/launch_sweeps.sh <manifest> [--walltime H] [--dry-run]

Creates one detached tmux session per manifest row and submits an srun
allocation in it. The allocation gets one hour more than --walltime so the
agent exits cleanly instead of being reclaimed mid-trial.

  <manifest>      batch table, e.g. setup/batch/frontier8.tsv
  --walltime H    agent budget in hours, passed to sweep.py later (default 71)
  --dry-run       print what would happen, submit nothing

Existing sessions are skipped, so this is safe to re-run after a partial launch.
Clear stale sessions first: a session outlives its allocation and a dead one
looks identical to a pending one.

Example:
  scripts/launch_sweeps.sh setup/batch/frontier8.tsv --walltime 71
  scripts/start_agents.sh  setup/batch/frontier8.tsv --walltime 71   # once RUNNING

Exit: 0 all sessions created or already present, 2 bad usage/environment.
USAGE
}

while [ $# -gt 0 ]; do
  case $1 in
    -h|--help) usage; exit 0 ;;
    --walltime) WALLTIME=${2:?--walltime needs a value}; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -*) usage >&2; die "unknown flag: $1" ;;
    *) MANIFEST=$1; shift ;;
  esac
done
[ -n "$MANIFEST" ] || { usage >&2; die "no manifest given"; }
command -v squeue >/dev/null || die "squeue not found: run this on the cluster, not locally"

ALLOC=$((WALLTIME + 1))
STATE=$(state_file "$MANIFEST")

# --mem=64G is mandatory: the partition default is 4.5 GB and omitting it has
# OOM-killed whole batches. The `sr` wrapper has no --mem flag, hence srun.
SRUN="srun --nodes=1 --ntasks-per-node=1 --cpus-per-task=16 --mem=64G \
--partition=compsci-gpu --gres=gpu:a5000 --time=${ALLOC}:00:00 --pty zsh -i"
SRUN=$(echo $SRUN)

while read -r session spec trialtime; do
  [ -f "$spec" ] || die "$session: spec not found: $spec (run from the repo root)"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "SKIP     $session (session already exists)"
    continue
  fi
  if [ "$DRY" = 1 ]; then
    echo "WOULD    $session  $spec  trialtime=${trialtime}h  alloc=${ALLOC}h"
    continue
  fi
  tmux new-session -d -s "$session"
  # Clear the pane and its scrollback before anyone polls it: a stale
  # "has been allocated resources" line has fired launchers against sessions
  # that were still pending.
  tmux send-keys -t "$session" 'clear && tmux clear-history' C-m
  tmux send-keys -t "$session" "$SRUN" C-m
  state_set "$STATE" "$session" spec "$spec"
  echo "LAUNCHED $session  $spec  trialtime=${trialtime}h  alloc=${ALLOC}h"
done < <(manifest_rows "$MANIFEST")

[ "$DRY" = 1 ] && exit 0
echo
echo "state: $STATE"
echo "Allocations pend. Poll with: squeue -u $USER"
echo "Then:  scripts/start_agents.sh $MANIFEST --walltime $WALLTIME"
