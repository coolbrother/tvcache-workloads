#!/usr/bin/env bash
# The Terminal-Bench pilot on Perlmutter: GRPO with veRL, every bash command
# through TVCache, then tvverify on the cache it built.
#
#   MODE=sample bash train_pilot.sh   # sampling test: 8 samples per task, no training (val_only)
#   MODE=train  bash train_pilot.sh   # the pilot: 5 epochs of GRPO
#   TVCACHE_VARIANT=main ...          # against TVCache main instead of the fix branches
#
# ROLE picks what runs on this node:
#   all     everything on one GPU node (cache server, manager, containers,
#           veRL), as in the first pilot. Needs a full node for its RAM:
#           podman's image store on GPU nodes is /tmp, a RAM disk (ISSUES.md #16, #17).
#   server  CPU node: podman, cache server, manager, sidecar, then tvverify and
#           snapshot release once the client is done. Snapshots stay here.
#   client  GPU node: veRL only. It waits for $RUN/server.ready (the server's
#           hostname) and sends cache and manager traffic there.
# server and client share one RUN (on scratch) and are started together by
# hetjob.sbatch. The handshake files are $RUN/server.ready and
# $RUN/client.done (veRL's exit status; hetjob.sbatch writes it too, in case
# the client dies before it can).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"

ROLE="${ROLE:-all}"                    # all | server | client
MODE="${MODE:-train}"                  # sample | train
EPOCHS="${EPOCHS:-5}"
TOTAL_STEPS="${TOTAL_STEPS:-}"         # stop early after this many steps (empty = all epochs)
RESUME_FROM="${RESUME_FROM:-}"         # a previous part's checkpoints/ dir, linked into $RUN before veRL starts
N_GPUS="${N_GPUS:-1}"
ROLLOUTS="${ROLLOUTS:-4}"              # GRPO group size (the paper: 8)
BATCH="${BATCH:-4}"                    # tasks per step (the paper's 4)
CHECK_NODES="${CHECK_NODES:-20}"       # tvverify nodes replayed per task
CHECK_EARLIER="${CHECK_EARLIER:-1}"    # 0 = tvverify only the final dump
# TVCache method: baseline (exact cache) or contraction (merges similar
# siblings between a task's rollouts; needs the eval variant).
export TVCACHE_METHOD="${METHOD:-baseline}"
SIMILARITY="${SIMILARITY:-0.9}"
export TVCACHE_EMBEDDER="${EMBEDDER:-sentence-transformers/all-MiniLM-L6-v2}"
BUDGET="${BUDGET:-32}"                 # contraction's live-sandbox budget
TOP_K="${TOP_K:-10}"                   # hot snapshots the fork bank pre-forks per batch
export TVCACHE_CONTROL_PORT="${CONTROL_PORT:-7879}"
# A subset of tasks from several directories (e.g. 1 easy + 1 medium) is
# copied into $RUN/tasks, which becomes the manager's TASKS_ROOT.
TASK_DIRS="${TASK_DIRS:-}"             # space-separated task directories
INCLUDE_TASKS="${INCLUDE_TASKS:-}"     # space-separated task names
SEED="${SEED:-42}"
RUN="${RUN:-$TVROOT/runs/$(date +%Y%m%d-%H%M%S)-$MODE-$TVCACHE_VARIANT}"
WORKLOADS="$TVROOT/tvcache-workloads"
VERL_PKG="$WORKLOADS/src/tvcache_workloads/bash/verl"
case "$ROLE" in all|server|client) ;; *) echo "ROLE must be all, server or client, not '$ROLE'" >&2; exit 2 ;; esac
mkdir -p "$RUN/logs"
if [[ -n "$INCLUDE_TASKS" ]]; then export TASKS_ROOT="$RUN/tasks"; fi
export TVCACHE_NAMESPACE="$(basename "$RUN")"   # a fresh trie per run
# Fixed snapshot threshold (seconds of un-snapshotted runtime), so misses go
# through the restore path often. Empty = tvclient's adaptive policy, which
# took 4 snapshots in 686 commands in the sampling test.
export TVCACHE_SNAPSHOT_THRESHOLD="${SNAPSHOT_THRESHOLD-1.0}"
# The trace needs tvclient's observer hooks (fixes and eval variants).
if [[ "$TVCACHE_VARIANT" != main ]]; then export TVCACHE_TRACE_DIR="$RUN/trace"; else export TVCACHE_TRACE_DIR=""; fi
echo "run: $RUN (role $ROLE on $(hostname), variant $TVCACHE_VARIANT, method $TVCACHE_METHOD, mode $MODE, snapshot threshold ${TVCACHE_SNAPSHOT_THRESHOLD:-adaptive})" | tee -a "$RUN/logs/run.txt"

make_task_subset() {  # copy INCLUDE_TASKS from TASK_DIRS into $RUN/tasks
  [[ -z "$INCLUDE_TASKS" ]] && return 0
  mkdir -p "$RUN/tasks"
  local task dir found
  for task in $INCLUDE_TASKS; do
    found=""
    for dir in $TASK_DIRS; do
      if [[ -f "$dir/$task/task.yaml" ]]; then cp -r "$dir/$task" "$RUN/tasks/"; found=1; break; fi
    done
    [[ -n "$found" ]] || { echo "task $task not found in $TASK_DIRS" >&2; return 1; }
  done
}

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT

# 0. memory log, once a minute: this job's cgroup memory (includes the /tmp
#    RAM disk) and, where containers run, the size of podman's image store
HAS_CONTAINERS=1; [[ "$ROLE" == client ]] && HAS_CONTAINERS=0
MEMLOG="$RUN/logs/memory.csv"; [[ "$ROLE" != all ]] && MEMLOG="$RUN/logs/memory-$ROLE.csv"
GRAPHROOT=/tmp
(( HAS_CONTAINERS )) && GRAPHROOT="$($CONTAINER_CLI info --format '{{.Store.GraphRoot}}' 2>/dev/null || echo /tmp)"
CGROUP_MEM="/sys/fs/cgroup$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup)/memory.current"
(set +eu; echo "time,cgroup_mem_gb,graphroot_gb,containers,images"
 while true; do
   mem=$(awk '{printf "%.1f", $1/2^30}' "$CGROUP_MEM" 2>/dev/null || echo NA)
   if (( HAS_CONTAINERS )); then
     root=$(du -s --block-size=1G "$GRAPHROOT" 2>/dev/null | cut -f1)
     echo "$(date +%FT%T),$mem,${root:-NA},$($CONTAINER_CLI ps -q 2>/dev/null | wc -l),$($CONTAINER_CLI images -q 2>/dev/null | wc -l)"
   else
     echo "$(date +%FT%T),$mem,NA,NA,NA"
   fi
   sleep 60
 done) > "$MEMLOG" 2>/dev/null & PIDS+=($!)
# Per-container memory every 30 s, for live sandboxes over time: "# <time>"
# then "ps <name> <compose project>" and "mem <name> <usage>" lines.
if (( HAS_CONTAINERS )); then
  (set +eu
   while true; do
     echo "# $(date +%FT%T)"
     $CONTAINER_CLI ps --format '{{.Names}} {{index .Labels "com.docker.compose.project"}}' 2>/dev/null | sed 's/^/ps /'
     $CONTAINER_CLI stats --no-stream --format '{{.Name}} {{.MemUsage}}' 2>/dev/null | sed 's/^/mem /'
     sleep 30
   done) > "$RUN/logs/containers.log" 2>&1 & PIDS+=($!)
fi

start_services() {
  make_task_subset || return 1
  # 1. podman's Docker API socket, the cache server (default eviction:
  #    ttl_and_watermark, as in real training), the container manager. Both
  #    servers listen on 0.0.0.0, so a client on another node can reach them.
  $CONTAINER_CLI system service --time=0 "unix://$PODMAN_SOCKET" > "$RUN/logs/podman.log" 2>&1 & PIDS+=($!)
  "$(variant_dir)/tvcache-rust/target/release/tvcache" --port="$TVCACHE_PORT" > "$RUN/logs/cache.log" 2>&1 & PIDS+=($!)
  MANAGER_REPO="$TVROOT/container-manager-public" bash "$WORKLOADS/bash/scripts/start_manager.sh" > "$RUN/logs/manager.log" 2>&1 & PIDS+=($!)
  # (|| return: under `if !` in the server role, set -e does not apply here)
  wait_for_port "$TVCACHE_PORT" 60 "tvcache" || return 1
  wait_for_port "$FLASK_PORT" 600 "container manager" || return 1

  # 2. the sidecar: periodic DUMP_ALL, and the one snapshot drainer
  "$VERL_PY" "$HERE/cache_sidecar.py" --dump-dir "$RUN/dumps" --port "$TVCACHE_PORT" \
    --manager-url "$TVCACHE_MANAGER_URL" --interval "${DUMP_INTERVAL:-600}" \
    --control-port "$TVCACHE_CONTROL_PORT" --method "$TVCACHE_METHOD" --similarity "$SIMILARITY" \
    --budget "$BUDGET" --top-k "$TOP_K" --roots-per-task "$ROLLOUTS" > "$RUN/logs/sidecar.log" 2>&1 &
  SIDECAR=$!
  wait_for_port "$TVCACHE_CONTROL_PORT" 120 "control server" || return 1
}

connect_to_server() {
  # Wait for the server node to announce itself, then send everything there.
  local waited=0
  until [[ -s "$RUN/server.ready" ]]; do
    if [[ -e "$RUN/server.failed" ]]; then echo "server failed: $(cat "$RUN/server.failed")" >&2; exit 1; fi
    (( waited >= ${SERVER_WAIT:-1800} )) && { echo "no $RUN/server.ready after $waited s" >&2; exit 1; }
    sleep 10; waited=$(( waited + 10 ))
  done
  local host; host="$(cat "$RUN/server.ready")"
  export TVCACHE_HOST="$host" TVCACHE_MANAGER_URL="http://$host:$FLASK_PORT"
  wait_for_port "$TVCACHE_PORT" 60 "tvcache" "$host"
  wait_for_port "$FLASK_PORT" 60 "container manager" "$host"
  wait_for_port "$TVCACHE_CONTROL_PORT" 60 "control server" "$host"
  echo "client: cache $TVCACHE_HOST:$TVCACHE_PORT, manager $TVCACHE_MANAGER_URL" | tee -a "$RUN/logs/run.txt"
}

run_verl() {
  # 3. veRL
  if [[ -n "$RESUME_FROM" && ! -e "$RUN/checkpoints" ]]; then
    cp -al "$RESUME_FROM" "$RUN/checkpoints" 2>/dev/null || cp -r "$RESUME_FROM" "$RUN/checkpoints"
  fi
  # Tasks that cannot build on Perlmutter: fix-git clones a GitHub repo that is
  # gone (404); accelerate-maximal-square's base image has uids above the
  # rootless podman range.
  EXCLUDE_TASKS="${EXCLUDE_TASKS:-fix-git accelerate-maximal-square}"
  # shellcheck disable=SC2086
  "$VERL_PY" -m tvcache_workloads.bash.verl.dataset "$TASKS_ROOT" "$RUN/tasks.parquet" --exclude $EXCLUDE_TASKS \
    ${INCLUDE_TASKS:+--include $INCLUDE_TASKS}
  COMMON=(
    algorithm.adv_estimator=grpo
    data.train_files="$RUN/tasks.parquet" data.val_files="$RUN/tasks.parquet"
    data.train_batch_size="$BATCH" data.max_prompt_length=2048 data.max_response_length=2048
    data.filter_overlong_prompts=True data.seed="$SEED"
    actor_rollout_ref.model.path="$MODEL"
    # flash-attn is not installed (no wheel for torch 2.11 + CUDA 13), so use
    # PyTorch's SDPA. Remove-padding packs sequences and needs flash-attn's
    # varlen kernels to keep them apart, so it goes off too. vLLM is unaffected.
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.actor.ppo_mini_batch_size="$BATCH" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.n="$ROLLOUTS" actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.rollout.multi_turn.enable=True actor_rollout_ref.rollout.multi_turn.format=hermes
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=30 actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$VERL_PKG/configs/tools.yaml"
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$VERL_PKG/configs/agent_loops.yaml"
    actor_rollout_ref.rollout.agent.default_agent_loop=tvcache_tool_agent
    reward.custom_reward_function.path="$VERL_PKG/reward.py" reward.custom_reward_function.name=compute_score
    trainer.nnodes=1 trainer.n_gpus_per_node="$N_GPUS" trainer.logger=[console]
    trainer.project_name=tvcache trainer.experiment_name="$(basename "$RUN")"
    trainer.default_local_dir="$RUN/checkpoints" trainer.save_freq="${SAVE_FREQ:-10}" trainer.max_actor_ckpt_to_keep=1 trainer.resume_mode=auto
    # TVCache's step hooks (fork bank warm-up, contraction windows): trainer.py
    trainer.v1.trainer_mode=tvcache_sync
  )
  if [[ "$MODE" == sample ]]; then
    EXTRA=(trainer.val_only=True trainer.val_before_train=True
           actor_rollout_ref.rollout.val_kwargs.n="$ROLLOUTS" actor_rollout_ref.rollout.val_kwargs.do_sample=True
           actor_rollout_ref.rollout.val_kwargs.temperature=1.0)
  else
    EXTRA=(trainer.total_epochs="$EPOCHS" trainer.val_before_train=False trainer.test_freq=-1)
    # Stop after this many steps in total (veRL checkpoints on the last step), to
    # split a run over several allocations. Each part needs its own RUN, since
    # dumps, checks and logs restart at 000; RESUME_FROM links the previous
    # part's checkpoints/ into the new RUN and resume_mode=auto picks them up.
    if [[ -n "$TOTAL_STEPS" ]]; then EXTRA+=(trainer.total_training_steps="$TOTAL_STEPS"); fi
  fi
  set +e
  "$VERL_PY" -m tvcache_workloads.bash.verl.train "${COMMON[@]}" "${EXTRA[@]}" 2>&1 | tee "$RUN/logs/verl.log"
  VERL_STATUS=${PIPESTATUS[0]}
  set -e
  echo "veRL exited $VERL_STATUS" | tee -a "$RUN/logs/run.txt"
}

check_and_release() {
  # 4. final dump (the sidecar dumps once more on SIGTERM), then tvverify while
  #    the manager still holds the snapshots: C2a on the final trie, and
  #    --no-snapshots on earlier dumps, whose snapshots may have been evicted
  kill -TERM "$SIDECAR"; wait "$SIDECAR" || true
  #    The final dump goes first: it is the only check that needs the snapshots,
  #    which vanish with the node, and each replay takes ~9 s, so the 49-task
  #    dump at CHECK_NODES=20 alone takes hours. Earlier dumps follow, newest
  #    first, with whatever time the allocation has left (they can be rerun on
  #    a login node afterwards); report.md is rewritten after each one.
  mkdir -p "$RUN/check"
  DUMPS=("$RUN"/dumps/dump_*.json)
  FINAL="${DUMPS[-1]}"
  FINAL_CHECK_NODES="${FINAL_CHECK_NODES:-8}"
  for (( i=${#DUMPS[@]}-1; i>=0; i-- )); do
    dump="${DUMPS[$i]}"
    name="$(basename "$dump" .json)"
    flags=(--max-replay-nodes "$FINAL_CHECK_NODES")
    if [[ "$dump" != "$FINAL" ]]; then
      (( CHECK_EARLIER )) || break
      flags=(--max-replay-nodes "$CHECK_NODES" --no-snapshots)
    fi
    (cd "$WORKLOADS" && "$VERL_PY" -m tvverify check-graph --adapter tvcache_workloads.bash.verify:TerminalBenchAdapter \
       --dump "$dump" "${flags[@]}" --json "$RUN/check/$name.json") \
       > "$RUN/check/$name.log" 2>&1 || true
    "$VERL_PY" -m tvverify report "$RUN"/check/*.json > "$RUN/report.md" 2>/dev/null || true
  done

  # 5. delete every snapshot this run's trie still holds (the sidecar is stopped,
  #    so this is the only drainer now)
  "$VERL_PY" - "$FINAL" <<'PY'
import asyncio, json, os, sys
from tvcache_workloads.bash.cache_admin import release_task_snapshots
from tvcache_workloads.bash.sandbox import SandboxConfig, TerminalBenchSandbox
sandbox = TerminalBenchSandbox.with_config(SandboxConfig(manager_url=os.environ["TVCACHE_MANAGER_URL"]))
port = int(os.environ["TVCACHE_PORT"])
async def go():
    for task in json.load(open(sys.argv[1])):
        released = await release_task_snapshots(task, sandbox, port=port)
        print(f"{task}: released {len(released)} snapshots")
asyncio.run(go())
PY
  echo "report: $RUN/report.md" | tee -a "$RUN/logs/run.txt"
  "$VERL_PY" -m tvcache_workloads.bash.verl.stats "$RUN" > "$RUN/logs/stats.log" 2>&1 || true
  leftover=$($CONTAINER_CLI images --filter label=com.docker.compose.project=tvcache-snapshot -q | wc -l)
  echo "snapshot images left: $leftover" | tee -a "$RUN/logs/run.txt"
}

case "$ROLE" in
  all)
    export TVCACHE_HOST=127.0.0.1
    start_services
    run_verl
    check_and_release
    exit "$VERL_STATUS"
    ;;
  server)
    rm -f "$RUN/server.ready" "$RUN/server.failed"
    if ! start_services; then echo "services did not start on $(hostname)" > "$RUN/server.failed"; exit 1; fi
    echo "$(hostname)" > "$RUN/server.ready.tmp" && mv "$RUN/server.ready.tmp" "$RUN/server.ready"
    echo "server: ready on $(hostname); waiting for $RUN/client.done" | tee -a "$RUN/logs/run.txt"
    until [[ -e "$RUN/client.done" ]]; do sleep 30; done
    echo "server: client done (status $(cat "$RUN/client.done"))" | tee -a "$RUN/logs/run.txt"
    check_and_release
    ;;
  client)
    connect_to_server
    run_verl
    echo "$VERL_STATUS" > "$RUN/client.done"
    exit "$VERL_STATUS"
    ;;
esac
