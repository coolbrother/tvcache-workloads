#!/usr/bin/env bash
# Submits the training pilot as heterogeneous jobs (hetjob.sbatch), with no
# terminal to keep open. Run it on a login node from any directory:
#
#   TVCACHE_VARIANT=main bash submit_hetjob.sh            # parts of SPLIT steps, chained
#   SPLIT= TOTAL=60 bash submit_hetjob.sh                 # one job for all steps
#
# Account, QOS and time limit are set per component in hetjob.sbatch (options
# given to sbatch on the command line would reach only the first component);
# TIME=hh:mm:ss submits a copy of it with that limit on both components.
#
# With SPLIT set, part k trains to k*SPLIT steps; each later part waits for the
# previous one (afterany, since a part that trained but timed out in tvverify
# still left its checkpoint) and resumes from its checkpoints/. Each part has
# its own RUN; the cache restarts empty in each part.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
VARIANT="${TVCACHE_VARIANT:-main}"
SPLIT="${SPLIT-30}"
TOTAL="${TOTAL:-60}"
SLURM_LOGS="${SLURM_LOGS:-$SCRATCH/tvcache/runs/slurm}"
BASE="${BASE:-$SCRATCH/tvcache/runs/$(date +%Y%m%d-%H%M%S)-train-$VARIANT}"
mkdir -p "$SLURM_LOGS"
SCRIPT="$HERE/hetjob.sbatch"
if [[ -n "${TIME:-}" ]]; then
  SCRIPT="$SLURM_LOGS/hetjob-${TIME//:/}.sbatch"
  sed "s/-t 05:00:00/-t $TIME/" "$HERE/hetjob.sbatch" > "$SCRIPT"
fi

submit() {  # submit <run dir> <total steps> <resume-from dir or ""> <dependency or "">
  local args=(--parsable -J "tv-het-$VARIANT-$(basename "$1")" -o "$SLURM_LOGS/%x-%j.out" --export=ALL)
  [[ -n "$4" ]] && args+=(--dependency="afterany:$4")
  mkdir -p "$1"
  HERE="$HERE" RUN="$1" TVCACHE_VARIANT="$VARIANT" MODE=train TOTAL_STEPS="$2" RESUME_FROM="$3" \
    sbatch "${args[@]}" "$SCRIPT" | cut -d';' -f1
}

if [[ -z "$SPLIT" ]]; then
  job=$(submit "$BASE" "$TOTAL" "" "")
  echo "job $job: steps 1..$TOTAL, RUN=$BASE"
  exit 0
fi
prev_job="" prev_run="" part=1
for (( steps=SPLIT; ; steps+=SPLIT )); do
  (( steps > TOTAL )) && steps=$TOTAL
  run="$BASE-part$part"
  job=$(submit "$run" "$steps" "${prev_run:+$prev_run/checkpoints}" "$prev_job")
  echo "job $job: part $part, steps to $steps, RUN=$run${prev_job:+ (after $prev_job)}"
  (( steps >= TOTAL )) && break
  prev_job=$job prev_run=$run part=$(( part + 1 ))
done
