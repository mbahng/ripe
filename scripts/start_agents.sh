#!/bin/bash
# Start the sweep agent in every batch session whose allocation is RUNNING and
# whose shell has come up. Idempotent: re-run it until every row reports
# STARTED or "already running". Sessions still pending are left alone.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
source scripts/_batch_lib.sh

WALLTIME=71
SWEEP_ID=""
MANIFEST=""

usage() {
  cat <<'USAGE'
Usage: scripts/start_agents.sh <manifest> [--walltime H] [--id SWEEP_ID]

Sends the sweep.py command to each ready session. Readiness comes from Slurm,
not from sniffing a shell prompt: the cluster's oh-my-zsh theme ends its prompt
with "> ripe git:(prototype)" -- no $, no # -- so the obvious prompt test never
fires and every agent sits unstarted while the nodes burn allocation.

  <manifest>      the same batch table passed to launch_sweeps.sh
  --walltime H    agent budget in hours (default 71; keep it one less than the
                  allocation so the agent exits before Slurm reclaims the node)
  --id SWEEP_ID   put every agent on ONE existing sweep instead of letting each
                  create its own. Without it each session creates a separate
                  sweep, which is usually what you want for a batch of
                  different specs.

Each row's Slurm job id is scraped from the pane the first time it is seen and
written to the state file, because capture-pane only returns the visible region
and the "srun: job N" line scrolls away within minutes.

Example:
  scripts/start_agents.sh setup/batch/frontier8.tsv --walltime 71

Exit: 0 (always; read the per-row report). 2 on bad usage.
USAGE
}

while [ $# -gt 0 ]; do
  case $1 in
    -h|--help) usage; exit 0 ;;
    --walltime) WALLTIME=${2:?--walltime needs a value}; shift 2 ;;
    --id) SWEEP_ID=${2:?--id needs a value}; shift 2 ;;
    -*) usage >&2; die "unknown flag: $1" ;;
    *) MANIFEST=$1; shift ;;
  esac
done
[ -n "$MANIFEST" ] || { usage >&2; die "no manifest given"; }
command -v squeue >/dev/null || die "squeue not found: run this on the cluster, not locally"

STATE=$(state_file "$MANIFEST")

while read -r session spec trialtime; do
  if ! tmux has-session -t "$session" 2>/dev/null; then
    echo "$session: NO SESSION -- run launch_sweeps.sh first"
    continue
  fi
  p=$(pane "$session")
  if echo "$p" | grep -q 'sweep\.py'; then
    echo "$session: already running"
    continue
  fi

  jobid=$(state_get "$STATE" "$session" job)
  if [ -z "$jobid" ]; then
    jobid=$(echo "$p" | grep -oE 'srun: job [0-9]+' | head -1 | grep -oE '[0-9]+')
    [ -n "$jobid" ] && state_set "$STATE" "$session" job "$jobid"
  fi
  if [ -z "$jobid" ]; then
    echo "$session: no Slurm job id yet (srun has not printed it)"
    continue
  fi

  state=$(squeue -j "$jobid" -h -o "%T" 2>/dev/null)
  last=$(echo "$p" | grep -v '^[[:space:]]*$' | tail -1)
  if [ "$state" != RUNNING ]; then
    echo "$session: job $jobid state=${state:-GONE} -- not ready"
    continue
  fi
  if [[ "$last" == srun:* ]]; then
    echo "$session: job $jobid RUNNING but the shell has not come up yet"
    continue
  fi

  id_flag=""
  [ -n "$SWEEP_ID" ] && id_flag=" --id $SWEEP_ID"
  tmux send-keys -t "$session" \
    "cd ~/xt/ripe && source .venv/bin/activate && python sweep.py --cfg $spec --walltime $WALLTIME --trialtime $trialtime$id_flag" C-m
  echo "$session: STARTED job $jobid ($spec, trialtime ${trialtime}h)"
done < <(manifest_rows "$MANIFEST")
