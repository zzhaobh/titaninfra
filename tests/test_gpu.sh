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
#   - torchtitan and titaninfra installed
#   - Tokenizer assets in tests/fixtures/tokenizers/<model family> for training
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

mkdir -p "$WORK_DIR"

echo "========================================"
echo "  TitanInfra GPU tests"
echo "========================================"
echo "  Model:       $MODEL"
echo "  GPUs:        $NPROC"
echo "  Working dir: $WORK_DIR"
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
    if "$@" > "$WORK_DIR/${name}.log" 2>&1; then
        echo "PASS"
        PASS=$((PASS + 1))
    else
        echo "FAIL (see $WORK_DIR/${name}.log)"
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
from titaninfra.data.token_dataloader import TokenTextDataLoader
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
    tests/test_grain_trainer.py::test_text_objective tests/test_grain_trainer.py::test_horizon -v -x

# ==================================================================
# 5. Round-trip tests (GPU required)
# ==================================================================

echo ""
echo "--- 5. HF round-trip tests (GPU) ---"

if python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    run_test "roundtrip_random_init" \
        python tests/test_hf_roundtrip.py --model-name "$MODEL" --random-init --work-dir "$WORK_DIR/roundtrip"
else
    skip_test "roundtrip_random_init (no GPU)"
fi

# ==================================================================
# 6. End-to-end training (GPU required; skipped with --quick)
# ==================================================================

echo ""
echo "--- 6. End-to-end training (GPU) ---"

run_training() {
    torchrun --nproc_per_node="$NPROC" --local-ranks-filter 0 --role rank --tee 3 --no-python python -c '
import sys
from pathlib import Path

from tests.conftest import make_test_model_config, make_test_train_config
from titaninfra import Trainer
from titaninfra.config import StreamConfig

name, run_dir, stage, target, resume_step, sft_path = sys.argv[1:]
root = Path(run_dir).resolve()
model = make_test_model_config(name=name, attn_mask_type="block_causal")
steps = int(target)
checkpoint = root / f"ckpt_{stage}"
sft = stage == "sft"
source = sft_path if sft else "tests/fixtures/datasets/aime/pretrain/train/aime.jsonl"
stream = StreamConfig(local=source, data_type="messages" if sft else "text", tokenizer_name=model.family)
train = make_test_train_config(
    data_loading="full_preload", steps=steps, seq_len=128, local_batch_size=1, scheduler={"warmup_steps": 1},
    tokenizer_path=str(Path("tests/fixtures/tokenizers") / model.family),
    dump_folder=str(root / f"dump_{stage}"), ckpt_subdir=str(checkpoint), ckpt_interval=5,
    resume_from=str(checkpoint / f"step-{resume_step}") if resume_step else None,
)
result = Trainer(model, train, [stream])
assert (result.stage, result.steps) == (stage, steps), result
assert (checkpoint / f"step-{steps}" / ".metadata").is_file(), checkpoint
print(result)
' "$MODEL" "$TRAIN_DIR" "$1" "$2" "${3:-}" "$WORK_DIR/sft_data.parquet"
}

if [ "$QUICK" = true ]; then
    skip_test "e2e_pretrain (--quick mode)"
    skip_test "e2e_pretrain_resume (--quick mode)"
    skip_test "e2e_sft (--quick mode)"
elif python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    # Keep automatic checkpoint discovery confined to this test run.
    TRAIN_DIR=$(mktemp -d "$WORK_DIR/training.XXXXXXXX")
    run_test "e2e_pretrain" run_training pretrain 10
    run_test "e2e_pretrain_resume" run_training pretrain 15 10

    if [ -f "$WORK_DIR/sft_data.parquet" ]; then
        run_test "e2e_sft" run_training sft 10
    else
        skip_test "e2e_sft (no $WORK_DIR/sft_data.parquet)"
    fi
else
    skip_test "e2e_pretrain (no GPU)"
    skip_test "e2e_pretrain_resume (no GPU)"
    skip_test "e2e_sft (no GPU)"
fi

# ==================================================================
# 7. Verify new configuration fields
# ==================================================================

echo ""
echo "--- 7. New configuration fields ---"

run_test "config_async_checkpoint" \
    python -c "
from tests.conftest import make_test_train_config

pc = make_test_train_config()
assert pc.async_checkpoint == 'disabled'
assert pc.last_save_in_hf is False
assert pc.export_dtype == 'float32'
assert pc.exclude_from_loading == []

# Grain requires synchronous full checkpoints. Test async and HF export with full preloading.
sc = make_test_train_config(
    data_loading='full_preload', async_checkpoint='async',
    last_save_model_only=True, last_save_in_hf=True, export_dtype='bfloat16',
)
assert sc.async_checkpoint == 'async'
assert sc.last_save_in_hf is True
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
echo "  Logs: $WORK_DIR/"
echo "========================================"

if [ "$FAIL" -gt 0 ]; then
    echo ""
    echo "Failed test logs:"
    for log in "$WORK_DIR"/*.log; do
        if [ -f "$log" ]; then
            name=$(basename "$log" .log)
            if ! grep -q "PASS\|OK" "$log" 2>/dev/null; then
                echo "  --- $name ---"
                tail -20 "$log"
                echo ""
            fi
        fi
    done
    exit 1
fi

exit 0
