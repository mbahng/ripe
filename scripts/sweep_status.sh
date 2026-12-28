#!/bin/bash
# One line per sweep in a batch: Slurm state, trials on disk, epochs in the
# newest trial, best value of the spec's own sweep metric, and the pane's last
# line. Read-only.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
source scripts/_batch_lib.sh

MANIFEST=""
VERBOSE=0

usage() {
  cat <<'USAGE'
Usage: scripts/sweep_status.sh <manifest> [--verbose]

  <manifest>   the batch table passed to launch_sweeps.sh
  --verbose    also print each sweep's directory and the last pane lines

Columns:
  JOB      Slurm state of the allocation. GONE means the allocation ended --
           the tmux session outliving it proves nothing.
  TRIALS   trial directories on disk. This, not "the agent process is alive",
           is how you tell a sweep is progressing: neither --walltime nor
           --trialtime can stop a sweep hung inside wandb.agent.
  EPOCHS   epoch directories in the newest trial.
  BEST     best value of the spec's metric.name across every trial's
           metrics.json. 0.0000 means no trial has logged it yet.

Exit: 0, or 2 on bad usage. Never changes anything.
USAGE
}

while [ $# -gt 0 ]; do
  case $1 in
    -h|--help) usage; exit 0 ;;
    --verbose) VERBOSE=1; shift ;;
    -*) usage >&2; die "unknown flag: $1" ;;
    *) MANIFEST=$1; shift ;;
  esac
done
[ -n "$MANIFEST" ] || { usage >&2; die "no manifest given"; }

STATE=$(state_file "$MANIFEST")
PY=$REPO/.venv/bin/python
[ -x "$PY" ] || PY=python3

printf "%-9s %-10s %-8s %-7s %-7s %-9s %s\n" SESSION SWEEP JOB TRIALS EPOCHS BEST LAST
while read -r session spec trialtime; do
  jobid=$(state_get "$STATE" "$session" job)
  jstate=$(squeue -j "${jobid:-0}" -h -o "%T" 2>/dev/null)

  sid=$(state_get "$STATE" "$session" sweep)
  if [ -z "$sid" ]; then
    sid=$(resolve_sweep_id "$(spec_name "$spec")") && \
      [ -n "$sid" ] && state_set "$STATE" "$session" sweep "$sid"
  fi

  trials=0; epochs=0; best="-"
  if [ -n "$sid" ]; then
    d=$REPO/saved/sweep-$sid
    trials=$(find "$d" -mindepth 1 -maxdepth 1 -type d ! -name wandb 2>/dev/null | wc -l)
    newest=$(find "$d" -mindepth 1 -maxdepth 1 -type d ! -name wandb -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)
    [ -n "$newest" ] && epochs=$(find "$newest" -mindepth 1 -maxdepth 1 -type d -name '0*' 2>/dev/null | wc -l)
    best=$("$PY" scripts/best_metric.py "$d" "$(spec_metric "$spec")" 2>/dev/null || echo "-")
  fi

  last=$(pane "$session" | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-44)
  printf "%-9s %-10s %-8s %-7s %-7s %-9s %s\n" \
    "$session" "${sid:-?}" "${jstate:-GONE}" "$trials" "$epochs" "$best" "${last:-<no session>}"

  if [ "$VERBOSE" = 1 ]; then
    [ -n "$sid" ] && echo "    dir: $REPO/saved/sweep-$sid"
    pane "$session" | grep -v '^[[:space:]]*$' | tail -4 | sed 's/^/    | /'
  fi
done < <(manifest_rows "$MANIFEST")

echo
quota -s 2>/dev/null | grep xtmp || df -h /usr/project/xtmp | tail -1
