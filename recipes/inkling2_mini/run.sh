#!/usr/bin/env bash
# One invocation per pod. The project launcher owns torchrun and allocator settings.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

fail() { echo "[recipe] $*" >&2; exit 2; }
[[ -z ${LOCAL_RANK+x} ]] || fail "Run this script once per pod, outside torchrun."
case "${1:-}" in
    -h|--help) exec python3 -B -m recipes.inkling2_mini.train "$@" ;;
    pretrain|sft|vision-sft|grpo) ;;
    *) fail "Usage: bash $0 {pretrain|sft|vision-sft|grpo} {plan|check|train} [options]" ;;
esac
# The action decides CUDA visibility before torchrun starts. Keep it positional.
case "${2:-}" in
    -h|--help) exec python3 -B -m recipes.inkling2_mini.train "$@" ;;
    plan|check|train) ;;
    *) fail "Put plan, check or train immediately after the stage and before all options." ;;
esac

# PET_* is the project convention. At pod entry, WORLD_SIZE/RANK can
# describe pods. Inside train.py torchrun sets them to global worker ranks.
unset RECIPE_NODE_RANGE
export PET_NNODES="${PET_NNODES:-${NNODES:-${WORLD_SIZE:-1}}}"
[[ $PET_NNODES =~ ^[1-9][0-9]*(:[1-9][0-9]*)?$ ]] || fail "Expected NNODES=N or MIN:MAX"
gpus="${PET_NPROC_PER_NODE:-${CHOGORI_VGPU:-${NPROC_PER_NODE:-${GPUS_PER_NODE:-}}}}"
if [[ ${2:-} == plan ]]; then
    # A layout calculation needs only the standard library. No rendezvous or caches.
    [[ $1 != grpo ]] || fail "Use grpo check for the single-host Monarch profile"
    [[ $gpus =~ ^[1-9][0-9]*$ ]] || fail "Set NPROC_PER_NODE to the planned GPU count per pod"
    export PET_NPROC_PER_NODE="$gpus"
    exec python3 -B -m recipes.inkling2_mini.train "$@"
fi
export JOB_ID="${JOB_ID:-${PET_RDZV_ID:-}}"
if [[ $PET_NNODES == 1 && -z $JOB_ID ]]; then
    export JOB_ID="mini-$$-$RANDOM"
elif [[ -z $JOB_ID ]]; then
    # A hostname reused by a new job must never authorize a restart.
    export MAX_RESTARTS=0
fi
rank="${PET_NODE_RANK:-${NODE_RANK:-${RANK:-}}}"
# Leave missing PET arguments unset so torchrun can apply its typed defaults.
if [[ -n ${PET_MASTER_ADDR:-${MASTER_ADDR:-}} ]]; then
    export PET_MASTER_ADDR="${PET_MASTER_ADDR:-$MASTER_ADDR}"
else
    unset PET_MASTER_ADDR
fi
if [[ -z ${PET_MASTER_PORT:-} ]]; then
    unset PET_MASTER_PORT
fi
if [[ $PET_NNODES != 1 ]]; then
    [[ -n ${PET_MASTER_ADDR:-} && $PET_MASTER_ADDR != localhost && $PET_MASTER_ADDR != 127.* ]] ||
        fail "Multi-pod jobs need a shared MASTER_ADDR"
    if [[ $PET_NNODES == *:* ]]; then
        [[ ${ELASTIC:-1} == 1 && -n ${JOB_ID:-} ]] || fail "Node ranges require ELASTIC=1 and a unique JOB_ID"
        (( ${PET_NNODES%:*} <= ${PET_NNODES#*:} )) || fail "Expected MIN <= MAX"
        export RECIPE_NODE_RANGE="$PET_NNODES"
    else
        [[ $rank =~ ^(0|[1-9][0-9]*)$ ]] && (( rank < PET_NNODES )) || fail "Expected a valid NODE_RANK"
    fi
fi
export PET_NODE_RANK="${rank:-0}"
if [[ $PET_NNODES == 1 && $PET_NODE_RANK != 0 ]]; then
    fail "Single-pod jobs require node rank zero"
fi

# Resolve the allocation before hiding CUDA for the read-only data check.
if [[ -z $gpus || $gpus == gpu || $gpus == auto ]]; then
    gpus=$(python -c 'import torch; print(torch.cuda.device_count())')
fi
[[ $gpus =~ ^[1-9][0-9]*$ ]] || fail "Set NPROC_PER_NODE to the local GPU count for a CPU-only preview"
export PET_NPROC_PER_NODE="$gpus"
if [[ $1 == grpo ]]; then
    # Monarch allocates the GPUs from one controller. Never launch one per pod.
    [[ $PET_NNODES == 1 ]] || fail "Mini GRPO currently requires one Monarch host"
    export RECIPE_GPUS_PER_NODE="$gpus" PET_NPROC_PER_NODE=1 MAX_RESTARTS=0
    # The standard launcher relocates HF_HOME. Preserve the pinned OpenMath cache.
    export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub}"
fi
if [[ ${2:-} == check ]]; then
    export CUDA_VISIBLE_DEVICES="" MAX_RESTARTS=0
fi

# A pod can share the host with other jobs. Never sweep /tmp or kill their workers.
export CLEANUP_STALE=0 PYTHONUNBUFFERED=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec bash scripts/tools/launch_multinode.sh recipes/inkling2_mini/train.py "$@"
