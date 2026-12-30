#!/usr/bin/env bash
# ==================================================================
# GPU integration tests
#
# Check the unified trainer, its data loaders, and checkpoint recovery.
#
# Usage:
#   bash tests/test_gpu.sh                    # Run all checks
#   bash tests/test_gpu.sh --quick            # Skip end-to-end training
#   bash tests/test_gpu.sh --model qwen3/0.6B # Select a model
#
# Prerequisites:
#   - At least one GPU
#   - TitanInfra training and test dependencies, including the pinned Grain engine
#   - Tokenizer assets in tests/fixtures/tokenizers/<model family> for training
#   - Optional <work-dir>/sft_data.parquet overrides the bundled JSONL messages
# ==================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

# Defaults
MODEL="${MODEL:-qwen3/0.6B}"
NPROC="${NPROC:-1}"
QUICK=false
WORK_DIR="${WORK_DIR:-/tmp/titaninfra_gpu_test}"

# Parse command-line arguments.
while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick)      QUICK=true; shift ;;
        --model)      MODEL="$2"; shift 2 ;;
        --nproc)      NPROC="$2"; shift 2 ;;
        --work-dir)   WORK_DIR="$2"; shift 2 ;;
        *)            echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if ! [[ "$NPROC" =~ ^[1-9][0-9]*$ ]]; then
    echo "--nproc must be a positive integer" >&2
    exit 2
fi
python -c 'if not __debug__: raise RuntimeError("Remove PYTHONOPTIMIZE for GPU smoke checks")'
mkdir -p "$WORK_DIR"
RUN_DIR=$(mktemp -d "$WORK_DIR/smoke.XXXXXXXX")

echo "========================================"
echo "  TitanInfra GPU tests"
echo "========================================"
echo "  Model:       $MODEL"
echo "  GPUs:        $NPROC"
echo "  Working dir: $WORK_DIR"
echo "  Evidence:    $RUN_DIR"
echo "  Quick mode:  $QUICK"
echo "========================================"
echo ""

PASS=0
FAIL=0
SKIP=0

run_test() {
    local name="$1"
    shift
    echo -n "[TEST] $name ... "
    if "$@" > "$RUN_DIR/${name}.log" 2>&1; then
        echo "PASS"
        PASS=$((PASS + 1))
    else
        echo "FAIL (see $RUN_DIR/${name}.log)"
        tail -20 "$RUN_DIR/${name}.log"
        FAIL=$((FAIL + 1))
    fi
}

skip_test() {
    echo "[SKIP] $1"
    SKIP=$((SKIP + 1))
}

# ==================================================================
# 1. CPU checks for imports and module separation (also run on GPU nodes)
# ==================================================================

echo "--- 1. Basic checks (CPU) ---"

run_test "import_helpers" python -c '
from titaninfra.engine._pretrain_helpers import (
    build_torchtitan_trainer_config, setup_training_hooks, validate_initial_checkpoint,
)
from titaninfra.engine.pretrain import build_model_spec
from titaninfra.data.grain_loader import GrainLoader
from titaninfra.engine.grain import bind_schedule, loaders
print("OK: training helpers imported")
'

run_test "core_unit_tests" python -m pytest tests/test_config.py tests/test_resume.py \
    tests/test_checkpoint_fixes.py tests/test_optimizer_utils.py tests/test_checkpoint_state_audit.py -v -x

# ==================================================================
# 2. Test validate_initial_checkpoint
# ==================================================================

echo ""
echo "--- 2. Checkpoint validation tests ---"

run_test "ckpt_validate_missing_path" \
    python -c "
from types import SimpleNamespace
from titaninfra.engine._pretrain_helpers import validate_initial_checkpoint
# A missing path must raise an exception.
try:
    validate_initial_checkpoint(SimpleNamespace(
        initial_load_path='/nonexistent/path',
        initial_load_in_hf=True,
    ))
    exit(1)  # Expected an exception.
except FileNotFoundError:
    print('OK: FileNotFoundError raised')
"

run_test "ckpt_validate_none_path" \
    python -c "
from types import SimpleNamespace
from titaninfra.engine._pretrain_helpers import validate_initial_checkpoint
# None should return immediately.
validate_initial_checkpoint(SimpleNamespace(
    initial_load_path=None,
    initial_load_in_hf=False,
))
print('OK: None path handled')
"

# ==================================================================
# 3. Test model spec resolution
# ==================================================================

echo ""
echo "--- 3. Model spec resolution tests ---"

run_test "resolve_model_spec" python -c "
import sys
from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra.engine.pretrain import build_model_spec

model = make_test_model_config(name=sys.argv[1], attn_mask_type='block_causal')
spec = build_model_spec(model, make_test_train_config(seq_len=128))
assert spec.max_context_length == 128
print(f'OK: model spec resolved for {model.name}')
" "$MODEL"

# ==================================================================
# 4. Test dataloader construction with real text and message fixtures
# ==================================================================

echo ""
echo "--- 4. Dataloader construction tests ---"

run_test "build_dataloaders" python -m pytest tests/test_token_dataloader.py \
    tests/test_grain_trainer.py::test_text_objective tests/test_grain_trainer.py::test_horizon \
    tests/test_grain_loader_cumulative.py::test_resume tests/test_grain_smoke_cli.py -v -x

# ==================================================================
# 5. Round-trip tests (GPU required)
# ==================================================================

echo ""
echo "--- 5. HF round-trip tests (GPU) ---"

if python -c "import torch, sys; sys.exit(not torch.cuda.is_available())"; then
    run_test "roundtrip_random_init" \
        python -m tests.test_hf_roundtrip --model-name "$MODEL" --random-init --work-dir "$RUN_DIR/roundtrip"
else
    skip_test "roundtrip_random_init (no GPU)"
fi

# ==================================================================
# 6. End-to-end training (GPU required; skipped with --quick)
# ==================================================================

echo ""
echo "--- 6. End-to-end training (GPU) ---"

run_training() {
    local run="$1"
    shift
    if [ "$run" = resume ]; then
        python -m tests.gpu_grain isolate "$RUN_DIR" || return 1
    fi
    python -m torch.distributed.run --standalone --nproc_per_node="$NPROC" --local-ranks-filter 0 --role rank --tee 3 \
        --module tests.gpu_grain train "$RUN_DIR" "$run" "$MODEL" "$@" || return 1
    python -m tests.gpu_grain check "$RUN_DIR" "$run" "$NPROC"
}

if [ "$QUICK" = true ]; then
    skip_test "e2e_pretrain (--quick mode)"
    skip_test "e2e_pretrain_resume (--quick mode)"
    skip_test "e2e_sft (--quick mode)"
elif python -c 'import sys, torch; sys.exit(torch.cuda.device_count() < int(sys.argv[1]))' "$NPROC"; then
    run_test "e2e_pretrain" run_training pretrain
    run_test "e2e_pretrain_resume" run_training resume
    if [[ -e "$WORK_DIR/sft_data.parquet" || -L "$WORK_DIR/sft_data.parquet" ]]; then
        run_test "e2e_sft" run_training sft "$WORK_DIR/sft_data.parquet"
    else
        run_test "e2e_sft" run_training sft
    fi
else
    echo "FAIL: training requires $NPROC visible GPUs. Use --quick to skip training." >&2
    FAIL=$((FAIL + 1))
fi

# ==================================================================
# 7. Verify new configuration fields
# ==================================================================

echo ""
echo "--- 7. New configuration fields ---"

run_test "config_async_checkpoint" \
    python -c "
import pytest
from tests.conftest import make_test_train_config

pc = make_test_train_config()
assert pc.uses_grain
assert pc.async_checkpoint == 'disabled'
assert pc.last_save_in_hf is False
assert pc.export_dtype == 'float32'
assert pc.exclude_from_loading == []

# Historical async manifests are covered by test_grain_smoke_cli.py and test_checkpoint_fixes.py.
for mode in ('async', 'async_with_pinned_mem'):
    with pytest.raises(ValueError, match='synchronous full checkpoints'):
        make_test_train_config(async_checkpoint=mode)

for hf in (False, True):
    sc = make_test_train_config(last_save_model_only=True, last_save_in_hf=hf, export_dtype='bfloat16')
    assert sc.uses_grain and sc.async_checkpoint == 'disabled'
    assert sc.last_save_model_only and sc.last_save_in_hf is hf
    assert sc.export_dtype == 'bfloat16'
print('OK: all config fields verified')
"

# ==================================================================
# Results summary
# ==================================================================

echo ""
echo "========================================"
echo "  Test results"
echo "========================================"
echo "  PASS: $PASS"
echo "  FAIL: $FAIL"
echo "  SKIP: $SKIP"
echo "  Logs: $RUN_DIR/"
echo "========================================"

if [ "$FAIL" -gt 0 ]; then
    exit 1
fi

exit 0
