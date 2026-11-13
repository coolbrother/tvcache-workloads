#!/usr/bin/env bash
# The training pilot as one non-interactive heterogeneous job: component 0 is
# a CPU node (podman, containers and their snapshots, cache server, manager,
# tvverify), component 1 a GPU node (veRL). Slurm starts both together.
# Submit it with submit_hetjob.sh, which sets RUN and the log path.
#SBATCH -J tv-het
#SBATCH -A m4999 -q regular -t 05:00:00
#SBATCH -C cpu -N 1
#SBATCH hetjob
#SBATCH -A m4999 -q regular -t 05:00:00
#SBATCH -C gpu -N 1 -G 4
set -uo pipefail
HERE="${HERE:?submit with submit_hetjob.sh (sets HERE)}"
RUN="${RUN:?submit with submit_hetjob.sh (sets RUN)}"
mkdir -p "$RUN"
rm -f "$RUN/client.done"
echo "$(date +%FT%T) job $SLURM_JOB_ID: cpu $SLURM_JOB_NODELIST_HET_GROUP_0, gpu $SLURM_JOB_NODELIST_HET_GROUP_1"

# Whole node to each role: every CPU and all memory (the /tmp RAM disk with
# podman's images counts toward it). CPU nodes have 256 hardware threads, GPU
# nodes 128.
srun --het-group=0 -N 1 -n 1 -c 256 --mem=0 --cpu-bind=none \
  env ROLE=server bash "$HERE/train_pilot.sh" > "$RUN/server.out" 2>&1 &
SERVER=$!
srun --het-group=1 -N 1 -n 1 -c 128 --gpus=4 --mem=0 --cpu-bind=none \
  env ROLE=client bash "$HERE/train_pilot.sh" > "$RUN/client.out" 2>&1
status=$?
# The client writes client.done itself; this covers a client that died first,
# so the server never waits forever.
[[ -e "$RUN/client.done" ]] || echo "$status" > "$RUN/client.done"
echo "$(date +%FT%T) client exited $status"

# The GPU node idles while the server runs tvverify. RELEASE_GPU=1 cancels the
# GPU component alone; only turn it on once probe_hetjob.sbatch has shown that
# this leaves the CPU component running.
if [[ "${RELEASE_GPU:-0}" == 1 ]]; then
  scancel "${SLURM_JOB_ID}+1" && echo "$(date +%FT%T) released the GPU component"
fi
wait "$SERVER"
echo "$(date +%FT%T) server exited $?"
exit "$status"
