#!/bin/bash
# Multi-node torchrun launcher and single-host controller entry point
#
# Usage:
#   bash scripts/tools/launch_multinode.sh <train_script.py> [additional arguments]
#   bash scripts/tools/launch_multinode.sh --controller <controller.py> [additional arguments]
#
# Optional scheduler admission:
#   TITANINFRA_PLAN=/path/to/plan.json  Require an explicit GPU count per node.
#   For NNODES=MIN:MAX every integer in the interval must be admissible.
#   The scheduler supplies a saved plan. Admission never executes the recipe.
#
# Fault tolerance:
#   ELASTIC=1 (default)  Use c10d rendezvous and restart automatically.
#   ELASTIC=0            Use static rendezvous for faster startup without restarts.
#
# Debugging:
#   CLEANUP_STALE=1    Opt into host-wide cache and process cleanup on a dedicated worker.
#   DEBUG=0 (default)  Maximize throughput: async CUDA, no distributed logs, NCCL WARN.
#   DEBUG=1            Sync CUDA for precise stacks at much lower TPS; distributed and NCCL logs at INFO.
#
# Compiler cache:
#   TORCHINDUCTOR_FX_GRAPH_CACHE=1  Opt into local FX graph reuse across launches.
#   Reuse the same trusted, node-local LOCAL_CACHE_ROOT for the same workload.
#   Keep PYTHONHASHSEED stable for cache comparisons. The launcher leaves it unchanged.
#
# Fault tolerance options (ELASTIC=1 only):
#   MAX_RESTARTS=5    bash scripts/tools/launch_multinode.sh ...   # Override the default of 3 restarts
#   RDZV_PORT=29400   bash scripts/tools/launch_multinode.sh ...   # Override the rendezvous port
#   JOB_ID=my_job_123 bash scripts/tools/launch_multinode.sh ...   # Set a custom job ID
#
# JoyBuilder sets these environment variables:
#   PET_NNODES          - Total node count
#   PET_NODE_RANK       - Rank of this node (0 = master)
#   PET_MASTER_ADDR     - Master IP address
#   PET_MASTER_PORT     - Master port
#   PET_NPROC_PER_NODE  - Processes per node (usually one per GPU)
#   CHOGORI_VGPU        - GPU count on this node (fallback)

set -euo pipefail

# ─────────────────────────────────────────────
# 0. Parse training script arguments
# ─────────────────────────────────────────────
controller=0
if [[ ${1:-} == --controller ]]; then
    controller=1
    shift
fi
if [[ $# -lt 1 ]]; then
    echo "Usage: bash $0 [--controller] <train_script.py> [additional arguments]"
    exit 1
fi

TRAIN_SCRIPT="$1"
shift  # Forward the remaining "$@" to the Python script.
if [[ $TRAIN_SCRIPT == -* ]]; then
    # A local filename must never be parsed as a torchrun or Python option.
    TRAIN_SCRIPT="./$TRAIN_SCRIPT"
fi

if [[ ! -f "$TRAIN_SCRIPT" ]]; then
    echo "[error] Training script not found: ${TRAIN_SCRIPT}"
    exit 1
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if (( $# )); then
    # Match the shipped files, including symlinks. Custom scripts own their CLI.
    for recipe in "$repo_root"/recipes/inkling2_mini/{pretrain,sft,grpo,pretrain_adamw,sft_adamw,grpo_muon_adamw}.py; do
        if [[ "$TRAIN_SCRIPT" -ef "$recipe" ]]; then
            echo "[error] $TRAIN_SCRIPT accepts no script arguments. Edit the Python recipe." >&2
            exit 1
        fi
    done
fi

ELASTIC="${ELASTIC-1}"
DEBUG="${DEBUG-0}"
CLEANUP_STALE="${CLEANUP_STALE-0}"
# PyTorch 2.16 handles the cyclic flattened DeviceMesh references from pytorch#179597.
# A graph hit can still retune a reduction and change gradients or MoE routes.
# Keep FX opt-in while testing representative restarts. Triton caching is independent.
export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE-0}"
for flag in ELASTIC DEBUG CLEANUP_STALE TORCHINDUCTOR_FX_GRAPH_CACHE; do
    if [[ ${!flag} != 0 && ${!flag} != 1 ]]; then
        echo "[error] $flag must be 0 or 1. Unset it to use the default." >&2
        exit 1
    fi
done
if [[ $controller == 0 && $DEBUG == 1 && -z ${TORCHRUN_LOG_DIR:-} ]]; then
    echo "[error] DEBUG=1 requires TORCHRUN_LOG_DIR on persistent NFS for log files" >&2
    exit 1
fi

# ─────────────────────────────────────────────
# 1. Read the JoyBuilder environment
# ─────────────────────────────────────────────
if [[ -n ${LOCAL_RANK+x} ]]; then
    echo "[error] Run the launcher once per pod, outside torchrun"
    exit 1
fi
# A new launcher never inherits a prior worker's membership or admission.
unset TITANINFRA_ADMITTED_PLAN TITANINFRA_ELASTIC_{OWNER,EPOCH,GENERATION,BINDING}
export PYTHONPATH="${repo_root}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
# At pod entry WORLD_SIZE and RANK may describe pods. torchrun sets worker ranks later.
NNODES="${PET_NNODES:-${NNODES:-${WORLD_SIZE:-1}}}"
NODE_RANK="${PET_NODE_RANK:-${NODE_RANK:-${RANK:-}}}"
if [[ $NNODES != 1 && $NNODES != *:* && $ELASTIC == 0 && -z $NODE_RANK ]]; then
    echo "[error] Static multi-pod jobs require NODE_RANK"
    exit 1
fi
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${PET_MASTER_ADDR:-${MASTER_ADDR:-127.0.0.1}}"
MASTER_PORT="${PET_MASTER_PORT:-${MASTER_PORT:-29500}}"           # Prefer the platform-provided port.
NPROC_PER_NODE="${PET_NPROC_PER_NODE:-${CHOGORI_VGPU:-${NPROC_PER_NODE:-${GPUS_PER_NODE:-gpu}}}}"
JOB_ID="${JOB_ID:-${PET_RDZV_ID:-}}"

if [[ ! $NNODES =~ ^[1-9][0-9]*(:[1-9][0-9]*)?$ || ! $NODE_RANK =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "[error] Expected NNODES=N or MIN:MAX and a non-negative NODE_RANK"
    exit 1
fi
if (( controller )); then
    if [[ $NNODES != 1 || $NODE_RANK != 0 ]]; then
        echo "[error] A single controller requires one host at rank zero"
        exit 1
    fi
    # Preserve downloaded datasets before redirecting the build caches.
    export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}"
    ELASTIC=0
elif [[ $NNODES == *:* ]]; then
    if [[ $ELASTIC != 1 || -z $JOB_ID ]] || (( ${NNODES%:*} > ${NNODES#*:} )); then
        echo "[error] A node range requires MIN <= MAX, ELASTIC=1 and a unique JOB_ID"
        exit 1
    fi
elif (( NODE_RANK >= NNODES )); then
    echo "[error] NODE_RANK must be smaller than NNODES"
    exit 1
fi
if [[ $NNODES != 1 && ( $MASTER_ADDR == localhost || $MASTER_ADDR == 127.* ) ]]; then
    echo "[error] Multi-pod jobs require a shared MASTER_ADDR"
    exit 1
fi

# Do this before logging, network probes, cache creation or stale-process cleanup.
# A configured but missing plan must not silently disable scheduler admission.
if [[ -n ${TITANINFRA_PLAN+x} ]]; then
    if [[ ! -f $TITANINFRA_PLAN || ! -r $TITANINFRA_PLAN ]]; then
        echo "[error] TITANINFRA_PLAN must name a readable JSON file" >&2
        exit 1
    fi
    if [[ ! $NPROC_PER_NODE =~ ^[1-9][0-9]*$ ]]; then
        echo "[error] TITANINFRA_PLAN requires a positive integer GPU count in NPROC_PER_NODE" >&2
        exit 1
    fi
    # Pass the entire range in one call. torchrun can rendezvous at any
    # intermediate count even if both endpoints were approved separately.
    admission=(--plan "$TITANINFRA_PLAN" --nodes "$NNODES" --gpus-per-node "$NPROC_PER_NODE")
    if (( controller )); then
        admission+=(--controller)
    fi
    admitted=$(PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 python3 -m titaninfra.planning.admission "${admission[@]}")
    if [[ ! $admitted =~ ^[0-9a-f]{64}$ ]]; then
        echo "[error] Expected the verified TITANINFRA_PLAN digest from admission" >&2
        exit 1
    fi
fi

echo "[launch] nnodes=${NNODES}  node_rank=${NODE_RANK}  master=${MASTER_ADDR}:${MASTER_PORT}"

# ─────────────────────────────────────────────
# 2. Configure fault tolerance
#
#    ELASTIC=1 (default): c10d rendezvous with automatic restarts
#      - Detect worker failures via heartbeats and polling at monitor_interval.
#      - Restart all workers together up to max_restarts times.
#      - Healthy joins can leave the local restart count unchanged.
#        Planned training gets a shared generation at every rendezvous.
#      - This complements the per-step quorum in torchft: torchrun cold-restarts
#        processes while torchft replaces replicas on the fly.
#
#    ELASTIC=0: static rendezvous without automatic restarts
#      - Start faster without heartbeat or dynamic rendezvous overhead.
#      - Useful for debugging, short runs, or external recovery such as JoyBuilder rescheduling.
# ─────────────────────────────────────────────
if [[ "$ELASTIC" == "1" ]]; then
    launcher=(torchrun)
    backend=c10d
    if [[ -n ${TITANINFRA_PLAN+x} ]]; then
        export TITANINFRA_ADMITTED_PLAN="$admitted"
        launcher=(python3 -P -m titaninfra.planning._elastic_launch)
        backend=titaninfra_c10d
    fi
    MAX_RESTARTS="${MAX_RESTARTS:-3}"

    # Use a separate port so the c10d store and NCCL initialization do not compete for MASTER_PORT.
    RDZV_PORT="${RDZV_PORT:-29400}"

    # A unique job ID prevents unrelated jobs from joining the same rendezvous.
    # Derive it from the shared MASTER_ADDR. Timestamps can differ across nodes and break rendezvous.
    if [[ -z "${JOB_ID:-}" ]]; then
        SCRIPT_BASENAME=$(basename "${TRAIN_SCRIPT}" .py)
        JOB_ID="${SCRIPT_BASENAME}_${MASTER_ADDR%%:*}"
    fi

    # Pass rendezvous timeouts to c10d via --rdzv-conf.
    RDZV_JOIN_TIMEOUT="${RDZV_JOIN_TIMEOUT:-900}"
    RDZV_LAST_CALL_TIMEOUT="${RDZV_LAST_CALL_TIMEOUT:-30}"
    RDZV_KEEP_ALIVE_INTERVAL="${RDZV_KEEP_ALIVE_INTERVAL:-5}"
    RDZV_CONF="join_timeout=${RDZV_JOIN_TIMEOUT},last_call_timeout=${RDZV_LAST_CALL_TIMEOUT},keep_alive_interval=${RDZV_KEEP_ALIVE_INTERVAL}"

    MONITOR_INTERVAL="${MONITOR_INTERVAL:-5}"

    echo "[launch] Fault tolerance: ELASTIC=1, max_restarts=${MAX_RESTARTS}, rdzv_backend=${backend}, rdzv_port=${RDZV_PORT}, job_id=${JOB_ID}"
else
    echo "[launch] Fault tolerance: ELASTIC=0 (disabled), rdzv_backend=static"
fi

# ─────────────────────────────────────────────
# 3. InfiniBand GID index (RoCE v2)
#    Operations confirmed GID_INDEX=1.
#    Probe with show_gids and fall back to the confirmed index.
# ─────────────────────────────────────────────
detect_gid_index() {
    if command -v show_gids &>/dev/null; then
        local output line ipv4 idx
        output=$(show_gids 2>/dev/null | grep -i "v2" || true)
        while IFS= read -r line; do
            ipv4=$(echo "$line" | awk '{print $5}')
            if [[ -n "$ipv4" && \
                  "$ipv4" != "0000:0000:0000:0000:0000:ffff:0000:0000" && \
                  "$ipv4" =~ [0-9]+\.[0-9]+\.[0-9]+\.[0-9]+ ]]; then
                idx=$(echo "$line" | awk '{print $3}')
                if [[ -n "$idx" && "$idx" =~ ^[0-9]+$ ]]; then
                    echo "$idx"
                    return
                fi
            fi
        done <<< "$output"
    fi
    echo "1"  # Operations confirmed 1 as the fallback (previously 3).
}

NCCL_IB_GID_INDEX=$(detect_gid_index)
echo "[launch] NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX}"

# ─────────────────────────────────────────────
# 4. NCCL settings based on JoyBuilder operations guidance and the Megatron reference config
# ─────────────────────────────────────────────

# Core IB settings
# Operations specifies eight dedicated GDR HCAs, one per GPU, to use the full aggregate bandwidth.
export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5_gdr_0,mlx5_gdr_1,mlx5_gdr_2,mlx5_gdr_3,mlx5_gdr_4,mlx5_gdr_5,mlx5_gdr_6,mlx5_gdr_7}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX}"   # Operations confirmed index 1.
export NCCL_IB_TC=136                              # QoS traffic class matching the switch configuration
export NCCL_IB_SL=0                                # Service level
export NCCL_IB_TIMEOUT=22                          # IB timeout (2^22 x 4.096 microseconds, about 17 s)
export NCCL_IB_RETRY_CNT=7                         # Retry count
export NCCL_IB_QPS_PER_CONNECTION=8                # Eight QPs per connection improve concurrent throughput across HCAs.
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"     # Set to 1 to force TCP for diagnostics.

# Multi-HCA routing
export NCCL_CROSS_NIC=1                            # Allow cross-NIC routing (required with eight HCAs).
export NCCL_PXN_DISABLE=0                          # Enable PXN (GPUDirect RDMA over NVLink and IB).
export NCCL_NET_GDR_LEVEL=2                        # GPUDirect RDMA reads and writes

# Timeouts
# NCCL_TIMEOUT: set the collective timeout to 30 min after a previous run timed out at 4 min.
export NCCL_TIMEOUT=1800
# TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC controls the PyTorch watchdog heartbeat timeout.
# In elastic mode, cut it from 1 h to 30 min so torchrun detects worker exits and restarts the group sooner.
# Otherwise keep the 1 h default to avoid premature termination.
if [[ "$ELASTIC" == "1" ]]; then
    export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
else
    export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-3600}"
fi

# Socket/TCP fallback
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export NCCL_SOCKET_NTHREADS=8                      # More socket threads improve TCP fallback throughput.

# Other settings
export NCCL_NVLS_ENABLE=0                          # Disable NVLS, which is unavailable on RoCE.
# NCCL_DEBUG: DEBUG=1 logs connections and routes at INFO; DEBUG=0 uses WARN.
if [[ "$DEBUG" == "1" ]]; then
    export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
else
    export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
fi

# Keep local caches separate from persistent training output:
#   LOCAL_CACHE_ROOT holds Triton and Inductor builds,
#   TMPDIR (MosaicML locks), and HF caches. These need atomic local operations and node isolation.
#   NFS propagation delays caused ranks 3 and 7 to crash on missing .so and .source files.
#   Each recipe sets DUMP_FOLDER and TORCHRUN_LOG_DIR on persistent NFS for checkpoints,
#   wandb, and torchrun logs. The launcher leaves output paths to the recipe.
# A writable /dev/shm can still prohibit loading native modules (noexec).
# Probe before torchrun and keep the deployment's explicit selection intact.
if [[ -z ${LOCAL_CACHE_ROOT:-} ]]; then
    LOCAL_CACHE_ROOT="$(python3 -IS "$repo_root/titaninfra/compile_cache/storage.py")"
fi
export LOCAL_CACHE_ROOT

# Debug mode (CUDA and distributed logging)
# DEBUG is set alongside ELASTIC above because NCCL_DEBUG depends on it.
# Never set TORCH_DISTRIBUTED_DEBUG to DETAIL: ProcessGroupWrapper wraps the fake
# backend of the torchtitan DataLoader and crashes at startup (see Known Issues).

if [[ "$DEBUG" == "1" ]]; then
    export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-1}"
    export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-INFO}"
    export TORCH_SHOW_CPP_STACKTRACES="${TORCH_SHOW_CPP_STACKTRACES:-1}"
    echo "[launch] Debug mode: DEBUG=1 (CUDA_LAUNCH_BLOCKING=1, DISTRIBUTED_DEBUG=INFO, CPP_STACKTRACES=1)"
else
    export CUDA_LAUNCH_BLOCKING="${CUDA_LAUNCH_BLOCKING:-0}"
    export TORCH_DISTRIBUTED_DEBUG="${TORCH_DISTRIBUTED_DEBUG:-OFF}"
    export TORCH_SHOW_CPP_STACKTRACES="${TORCH_SHOW_CPP_STACKTRACES:-0}"
fi

# CUDA settings
export CUDA_DEVICE_MAX_CONNECTIONS=32              # Concurrent MoE streams (Megatron recommendation)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Export cache paths for torchrun, torchelastic, and NCCL.
# On GPU nodes, /tmp shares the roughly 50 GB root overlay. Triton and Inductor builds,
# HF downloads, and the torchelastic error_file can fill it and trigger
# [Errno 28] No space left on device. Redirect them to LOCAL_CACHE_ROOT on node-local
# /dev/shm for atomic access and isolation. NFS propagation delays can cause crashes
# when readers cannot see .so or .source files. Export these paths in the shell because
# torchrun and rendezvous use /tmp before Python imports the training script.
export TMPDIR="${LOCAL_CACHE_ROOT}/tmp"
# Preserve cache ownership when an outer launch already prepared private paths.
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${LOCAL_CACHE_ROOT}/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${LOCAL_CACHE_ROOT}/triton}"
export HF_HOME="${LOCAL_CACHE_ROOT}/hf"
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$HF_HOME"
echo "[launch] Local cache (builds/file locks/HF) → ${LOCAL_CACHE_ROOT}"

echo "[launch] TORCHINDUCTOR_FX_GRAPH_CACHE=${TORCHINDUCTOR_FX_GRAPH_CACHE} PYTHONHASHSEED=${PYTHONHASHSEED:-random}"
echo "[launch] TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR}"

if (( controller )); then
    # The controller creates its own worker group and rendezvous.
    # Forward the same allocation used for admission, including PET overrides.
    export NPROC_PER_NODE
    unset RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT GROUP_RANK GROUP_WORLD_SIZE
    unset ROLE_NAME ROLE_RANK ROLE_WORLD_SIZE "${!TORCHELASTIC_@}"
    exec python3 "$TRAIN_SCRIPT" "$@"
fi

# Dedicated workers may opt into removing stale files at startup:
# Triton and torchelastic files in /tmp, plus old locks in TMPDIR.
if [[ "$CLEANUP_STALE" == "1" ]]; then
    rm -rf /tmp/torchinductor_* /tmp/triton_* /tmp/*_cache_filelock \
           /tmp/torchelastic_* 2>/dev/null || true
    rm -rf "${TMPDIR:?}"/*_cache_filelock 2>/dev/null || true
fi

echo "[launch] NCCL_IB_HCA=${NCCL_IB_HCA}"

# ─────────────────────────────────────────────
# 5. Run preflight checks on every node
# ─────────────────────────────────────────────

# 5a. Remove stale torchrun processes, especially on restart.
if [[ "$CLEANUP_STALE" == "1" ]]; then
    ZOMBIE_PROCS=$(ps aux | grep -E '[t]orchrun|[t]orch.distributed.run' | grep -v $$ || true)
    if [[ -n "$ZOMBIE_PROCS" ]]; then
        echo "[clean] Found stale torchrun processes:"
        echo "$ZOMBIE_PROCS" | head -5
        pkill -f 'torchrun|torch.distributed.run' 2>/dev/null || true
        sleep 2
        echo "[clean] Cleanup complete"
    else
        echo "[check] No stale torchrun processes"
    fi
fi

# 5c. Check IB port status.
if command -v ibstat &>/dev/null; then
    if ! ibstat 2>/dev/null | grep -q "State: Active"; then
        echo "[warn]  No active IB ports detected; inter-node communication may slow down or fail"
    else
        echo "[check] IB port status OK"
    fi
fi

# 5d. Check master connectivity from worker nodes.
if [[ "$NODE_RANK" != "0" ]]; then
    if command -v nc &>/dev/null; then
        if nc -z -w5 "${MASTER_ADDR}" "${MASTER_PORT}" 2>/dev/null; then
            echo "[check] Master ${MASTER_ADDR}:${MASTER_PORT} is reachable"
        else
            echo "[warn]  Master ${MASTER_ADDR}:${MASTER_PORT} is unreachable (may still be starting; torchrun will retry)"
        fi
    fi
fi

# 5e. A joining elastic pod can legitimately find the c10d store listening.
# Only fixed allocations have a known leader before rendezvous.
if [[ "$NODE_RANK" == "0" && "$NNODES" != *:* ]]; then
    CHECK_PORTS=("${MASTER_PORT}")
    [[ "$ELASTIC" == "1" ]] && CHECK_PORTS+=("${RDZV_PORT}")
    for check_port in "${CHECK_PORTS[@]}"; do
        if command -v ss &>/dev/null; then
            if ss -tlnp 2>/dev/null | grep -q ":${check_port} "; then
                echo "[error] Port ${check_port} is already in use; choose another port and retry"
                exit 1
            fi
        fi
    done
    if [[ "$ELASTIC" == "1" ]]; then
        echo "[check] Ports ${MASTER_PORT} (master) and ${RDZV_PORT} (rendezvous) are available"
    else
        echo "[check] Port ${MASTER_PORT} (master) is available"
    fi
fi

# ─────────────────────────────────────────────
# 6. Launch torchrun
# ─────────────────────────────────────────────
# Logging policy:
#   --local-ranks-filter=0 always limits console output to local rank 0 to avoid interleaving 16 ranks.
#   --tee=3 + --log-dir persist stdout and stderr from every rank on NFS only with DEBUG=1.
#     Skip file logging in production to save NFS bandwidth and space. Rerun with DEBUG=1 to diagnose failures.
#     Use persistent shared NFS for logs. Node-local tmpfs (/dev/shm or $TMPDIR) is cleared
#     when the job ends, taking crash traces with it.
if [[ "$DEBUG" == "1" ]]; then
    LOG_DIR="${TORCHRUN_LOG_DIR}"
    mkdir -p "${LOG_DIR}"
    echo "[launch] Saving torchrun logs (DEBUG=1, stdout+stderr from all ranks): ${LOG_DIR}"
    LOG_ARGS=(--local-ranks-filter=0 --tee=3 "--log-dir=${LOG_DIR}")
else
    LOG_ARGS=(--local-ranks-filter=0)
fi

echo "[launch] Starting training: ${TRAIN_SCRIPT}"

if [[ "$ELASTIC" == "1" ]]; then
    echo "[launch] torchrun --nnodes=${NNODES} --nproc_per_node=${NPROC_PER_NODE}"
    echo "[launch]   --rdzv-backend=${backend} --rdzv-endpoint=${MASTER_ADDR}:${RDZV_PORT}"
    echo "[launch]   --rdzv-id=${JOB_ID} --max-restarts=${MAX_RESTARTS}"
    echo "[launch]   --rdzv-conf=${RDZV_CONF}"
    echo "[launch]   --monitor-interval=${MONITOR_INTERVAL}"

    exec "${launcher[@]}" \
        --nnodes="${NNODES}" \
        --nproc_per_node="${NPROC_PER_NODE}" \
        --rdzv-backend="${backend}" \
        --rdzv-endpoint="${MASTER_ADDR}:${RDZV_PORT}" \
        --rdzv-id="${JOB_ID}" \
        --rdzv-conf="${RDZV_CONF}" \
        --max-restarts="${MAX_RESTARTS}" \
        --monitor-interval="${MONITOR_INTERVAL}" \
        --role=rank \
        "${LOG_ARGS[@]}" \
        "${TRAIN_SCRIPT}" \
        "$@"
else
    echo "[launch] torchrun --nnodes=${NNODES} --nproc_per_node=${NPROC_PER_NODE}"
    echo "[launch]   --rdzv-backend=static --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT}"

    exec torchrun \
        --nnodes="${NNODES}" \
        --nproc_per_node="${NPROC_PER_NODE}" \
        --node-rank="${NODE_RANK}" \
        --rdzv-backend=static \
        --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        --master-addr="${MASTER_ADDR}" \
        --master-port="${MASTER_PORT}" \
        "${LOG_ARGS[@]}" \
        "${TRAIN_SCRIPT}" \
        "$@"
fi
