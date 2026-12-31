# Shared helpers for the sweep batch scripts. Sourced, not executed.
#
# A batch manifest is a whitespace-separated table under setup/batch/, committed
# with the specs so it arrives on the cluster through the one central pull:
#
#   # session  spec                                          trialtime
#   rn_mn      setup/sweep/mlp_mnist_lr.yml                    2
#
# Runtime state (Slurm job ids, resolved wandb sweep ids) is NOT in the manifest
# -- it goes to saved/_batch/<manifest>.state, because it is per-launch and must
# not be committed.

REPO="${REPO:-$HOME/xt/ripe}"

die() { echo "$*" >&2; exit 2; }

# Strip comments and blank lines; emit "session spec trialtime" per row.
manifest_rows() {
  local m=$1
  [ -f "$m" ] || die "manifest not found: $m"
  awk '!/^[[:space:]]*#/ && NF >= 3 { print $1, $2, $3 }' "$m"
}

state_file() {
  local m=$1
  mkdir -p "$REPO/saved/_batch"
  echo "$REPO/saved/_batch/$(basename "${m%.*}").state"
}

# key/value state, one "session field value" per line.
state_get() { awk -v s="$2" -v f="$3" '$1==s && $2==f {print $3}' "$1" 2>/dev/null | tail -1; }
state_set() { mkdir -p "$(dirname "$1")"; echo "$2 $3 $4" >> "$1"; }

# A spec's sweep name, with any trailing "# comment" removed.
spec_name() { awk '/^name:/ {print $2; exit}' "$1"; }

# The wandb sweep metric the spec ranks trials by.
spec_metric() {
  awk '/^metric:/ {inm=1; next} inm && /^[^[:space:]]/ {inm=0} inm && /name:/ {print $2; exit}' "$1"
}

# Newest saved/sweep-*/ whose sweep.yml name matches this spec. `.claude/LESSONS.md`:
# read sweep ids off disk, never off a tmux pane -- capture-pane returns only
# the visible region, so a URL printed minutes ago is already gone.
resolve_sweep_id() {
  local want=$1 d
  for d in $(ls -dt "$REPO"/saved/sweep-*/ 2>/dev/null); do
    if [ "$(awk '/^name:/ {print $2; exit}' "$d/sweep.yml" 2>/dev/null)" = "$want" ]; then
      basename "$d" | sed 's/^sweep-//'
      return 0
    fi
  done
  return 1
}

# tqdm writes carriage returns; without this the whole pane collapses into one
# unsearchable line.
pane() { tmux capture-pane -p -t "$1" 2>/dev/null | tr '\r' '\n'; }
