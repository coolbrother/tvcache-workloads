#!/usr/bin/env bash
# The training pilot as one non-interactive heterogeneous job: component 0 is
# a CPU node (podman, containers and their snapshots, cache server, manager,
# fork bank, contraction, tvverify), component 1 a GPU node (veRL). Slurm
# starts both together. Submit it with submit_hetjob.sh, which sets RUN and
# the log path.
#
# METHODS="baseline contraction" runs each method in turn, each in its own
# $RUN-<method> with a fresh cache server (an empty graph).
#SBATCH -J tv-het
#SBATCH -A m4999 -q regular -t 05:00:00
#SBATCH -C cpu -N 1
#SBATCH hetjob
#SBATCH -A m4999 -q regular -t 05:00:00
#SBATCH -C gpu -N 1 -G 4
set -uo pipefail
HERE="${HERE:?submit with submit_hetjob.sh (sets HERE)}"
RUN_BASE="${RUN:?submit with submit_hetjob.sh (sets RUN)}"
METHODS="${METHODS:-${METHOD:-baseline}}"
echo "$(date +%FT%T) job $SLURM_JOB_ID: cpu $SLURM_JOB_NODELIST_HET_GROUP_0, gpu $SLURM_JOB_NODELIST_HET_GROUP_1, methods: $METHODS"

status=0
for method in $METHODS; do
  RUN="$RUN_BASE"
  [[ "$METHODS" == *" "* ]] && RUN="$RUN_BASE-$method"
  mkdir -p "$RUN"
  rm -f "$RUN/client.done"
  echo "$(date +%FT%T) $method: RUN=$RUN"
  # Whole node to each role: every CPU and all memory (the /tmp RAM disk with
  # podman's images counts toward it). CPU nodes have 256 hardware threads,
  # GPU nodes 128.
  srun --het-group=0 -N 1 -n 1 -c 256 --mem=0 --cpu-bind=none \
    env ROLE=server METHOD="$method" RUN="$RUN" bash "$HERE/train_pilot.sh" > "$RUN/server.out" 2>&1 &
  SERVER=$!
  srun --het-group=1 -N 1 -n 1 -c 128 --gpus=4 --mem=0 --cpu-bind=none \
    env ROLE=client METHOD="$method" RUN="$RUN" bash "$HERE/train_pilot.sh" > "$RUN/client.out" 2>&1
  client_status=$?
  # The client writes client.done itself; this covers a client that died
  # first, so the server never waits forever.
  [[ -e "$RUN/client.done" ]] || echo "$client_status" > "$RUN/client.done"
  echo "$(date +%FT%T) $method: client exited $client_status"
  # After the last method's training the GPU node only idles while the server
  # runs tvverify; give it back (probe_hetjob.sbatch showed the CPU component
  # keeps running).
  if [[ "${RELEASE_GPU:-1}" == 1 && "$method" == "${METHODS##* }" ]]; then
    scancel "${SLURM_JOB_ID}+1" && echo "$(date +%FT%T) released the GPU component"
  fi
  wait "$SERVER"
  echo "$(date +%FT%T) $method: server exited $?"
  (( client_status != 0 )) && status=$client_status
done

# Both methods done: ratios of the plan's metrics (method / baseline).
if [[ "$METHODS" == *baseline* && "$METHODS" == *contraction* ]]; then
  source "$HERE/env.sh"
  "$VERL_PY" -m tvcache_workloads.bash.verl.stats --compare "$RUN_BASE-baseline" "$RUN_BASE-contraction" \
    > "$RUN_BASE-compare.md" 2>&1 || true
fi
exit "$status"
