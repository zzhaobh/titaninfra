#!/usr/bin/env bash
# Start one diagnostic attempt with a fresh PyTorch compiler trace directory.
# Usage: bash scripts/tools/launch_compiler_trace.sh TRACE_DIR -- COMMAND [ARG ...]
#        bash scripts/tools/launch_compiler_trace.sh --root TRACE_ROOT -- COMMAND [ARG ...]
# COMMAND may be launch_multinode.sh, torchrun, or another worker launcher.

set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: bash $0 TRACE_DIR -- COMMAND [ARG ...]" >&2
    echo "       bash $0 --root TRACE_ROOT -- COMMAND [ARG ...]" >&2
    exit 2
fi

if [[ ${1:-} == --root ]]; then
    if [[ $# -lt 4 || -z ${2:-} || ${3:-} != -- || -z ${4:-} ]]; then
        echo "Usage: bash $0 --root TRACE_ROOT -- COMMAND [ARG ...]" >&2
        exit 2
    fi
    trace_root=$2
    shift 3
    mkdir -p -- "$trace_root"
    trace_root=$(cd -- "$trace_root" && pwd -P)
    trace_dir=
    # mkdir is the reservation. A random suffix avoids reusing a previous
    # attempt even when multiple launchers share the same trace root.
    for _ in {1..32}; do
        candidate="$trace_root/attempt-$(date +%Y%m%dT%H%M%S)-$PPID-$RANDOM"
        if (umask 077 && mkdir -- "$candidate") 2>/dev/null; then
            trace_dir=$candidate
            break
        fi
    done
    if [[ -z $trace_dir ]]; then
        echo "[error] Could not reserve a fresh compiler trace attempt below $trace_root" >&2
        exit 1
    fi
else
    if [[ ${2:-} != -- || -z ${1:-} || -z ${3:-} ]]; then
        echo "Usage: bash $0 TRACE_DIR -- COMMAND [ARG ...]" >&2
        exit 2
    fi
    trace_dir=$1
    shift 2
    if [[ -e $trace_dir ]]; then
        echo "[error] Compiler trace attempt directory already exists: $trace_dir" >&2
        exit 1
    fi
    # mkdir is exclusive so concurrent attempts cannot use the same directory.
    # Do this before launching any process that might import torch.
    mkdir -m 700 -- "$trace_dir"
fi

trace_dir=$(cd -- "$trace_dir" && pwd -P)
export TORCH_TRACE=$trace_dir
# Leave a machine-readable command receipt beside the raw trace. This is
# written before torchrun starts, so an import or rendezvous failure still has
# the exact argv that was attempted.
python3 - "$trace_dir/launch.json" "$@" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

manifest = Path(sys.argv[1])
argv = sys.argv[2:]
manifest.write_text(
    json.dumps(
        {
            "argv": argv,
            "pid": os.getpid(),
            "trace_dir": str(manifest.parent),
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        indent=2,
        sort_keys=True,
    )
    + "\n",
    encoding="utf-8",
)
PY
exec "$@"
