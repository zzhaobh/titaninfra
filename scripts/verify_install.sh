#!/usr/bin/env bash
set -euo pipefail

# Verify titaninfra installs correctly from wheel (non-editable).
# Run this BEFORE pushing any packaging changes.
#
# Usage:
#   bash scripts/verify_install.sh          # full check (build + install + import)
#   bash scripts/verify_install.sh --quick  # check an existing installation

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

pass() { echo -e "${GREEN}✓ $1${NC}"; }
fail() { echo -e "${RED}✗ $1${NC}"; exit 1; }

PYTHON=$("${PYTHON_BIN:-python3}" -c 'import sys; print(sys.executable)')
"$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' || fail "TitanInfra requires Python >=3.12"

if [[ "${1:-}" != "--quick" ]]; then
    echo "=== Building wheel ==="
    cd "$PROJECT_DIR"
    TARGET=$(mktemp -d)
    trap 'rm -rf "$TARGET"' EXIT
    unset PYTHONPATH
    "$PYTHON" -m pip wheel --no-deps --quiet --wheel-dir "$TARGET" . || fail "pip wheel failed"
    pass "Wheel built"

    WHEEL=$(ls "$TARGET"/*.whl)
    [[ -n "$WHEEL" ]] || fail "No wheel found in target"

    echo ""
    echo "=== Wheel contents (subpackages) ==="
    "${PYTHON_BIN:-python3}" -c "
import zipfile, sys, re
whl = zipfile.ZipFile(sys.argv[1])
pkgs = sorted({re.match(r'([^/]+/[^/]+)/', n).group(1)
               for n in whl.namelist()
               if re.match(r'titaninfra/[^/]+/__init__\.py', n)})
print(f'  Found {len(pkgs)} subpackages:')
for p in pkgs:
    print(f'    {p}')
if len(pkgs) < 10:
    print(f'  WARNING: expected ≥10 subpackages, got {len(pkgs)}', file=sys.stderr)
    sys.exit(1)
" "$WHEEL" || fail "Wheel missing subpackages"
    pass "Wheel subpackage count OK"

    echo ""
    echo "=== Installing wheel in isolated target ==="
    "$PYTHON" -m pip install --quiet --no-deps --target "$TARGET/site" "$WHEEL" || fail "wheel install failed"
    cd "$TARGET"
    export PYTHONPATH="$TARGET/site"
    "$PYTHON" - <<'PY'
from pathlib import Path
import titaninfra

path = Path(titaninfra.__file__).resolve()
assert path == Path.cwd().resolve() / 'site/titaninfra/__init__.py', path
print('Installed wheel:', path)
PY
    pass "Wheel installed"
else
    TARGET=$(mktemp -d)
    trap 'rm -rf "$TARGET"' EXIT
    cd "$TARGET"
fi

"$PYTHON" - "$PROJECT_DIR/titaninfra/models" <<'PY'
import sys
from importlib.metadata import PackageNotFoundError, distribution, version
from pathlib import Path

try:
    engine = version("torchtitan")
except PackageNotFoundError:
    engine = None
if engine is not None and engine != "0.5.0+titaninfra.grain019":
    raise SystemExit(f"Expected TorchTitan 0.5.0+titaninfra.grain019, found {engine}")
if engine is not None:
    from packaging.requirements import Requirement

    dist = distribution("titaninfra")
    if "train" not in dist.metadata.get_all("Provides-Extra", []):
        raise SystemExit("Installed titaninfra metadata lacks the train extra")
    errors = []
    for raw in dist.requires or []:
        req = Requirement(raw)
        if req.marker and not any(req.marker.evaluate({"extra": extra}) for extra in ("", "train")):
            continue
        expected = f"{req.name}{req.specifier}"
        try:
            installed = version(req.name)
        except PackageNotFoundError:
            errors.append(f"{expected}: missing")
        else:
            if not req.specifier.contains(installed, prereleases=True):
                errors.append(f"{expected}: installed {installed}")
    if errors:
        raise SystemExit("Unsatisfied titaninfra[train] dependencies:\n" + "\n".join(errors))

    from titaninfra.engine.pretrain import check_grain_runtime

    check_grain_runtime()
    # Both builds have the same dependency pin. Verify shared code before
    # resolving a family against an older class or a second implementation.
    source = Path(sys.argv[1])
    engine_models = Path(distribution("torchtitan").locate_file("torchtitan/models"))
    def shared(root):
        return {p.relative_to(root): p.read_bytes() for part in ("base", "common")
                for p in (root / part).rglob("*.py")}

    expected = shared(source)
    if not expected or shared(engine_models) != expected:
        raise SystemExit("Shared model sources differ. Build scripts/build_grain_engine.sh --local-models "
                         "from this checkout and install the wheel in a fresh environment.")
    import torchtitan.trainer
    import titaninfra.engine.grain
    from titaninfra import OfflineTrainer
    from titaninfra.data.grain_loader import GrainLoader

    if not issubclass(OfflineTrainer, torchtitan.trainer.Trainer) or not callable(OfflineTrainer.run):
        raise SystemExit("Expected OfflineTrainer.run() on the native TorchTitan trainer")
    print("Grain training imports:", titaninfra.engine.grain.__file__, GrainLoader, OfflineTrainer)
PY

echo ""
echo "=== Import smoke tests ==="

"$PYTHON" -c "from titaninfra.config import LoggingConfig, ModelConfig, PackStrategy, RLConfig, StreamConfig, TrainConfig, VLLMConfig" \
    || fail "titaninfra.config import failed"
pass "titaninfra.config"

"$PYTHON" -c "from titaninfra.data.schema import Message, SFTSample" \
    || fail "titaninfra.data.schema import failed"
pass "titaninfra.data.schema"

"$PYTHON" -c "from titaninfra.data.templates import get_template, list_templates" \
    || fail "titaninfra.data.templates import failed"
pass "titaninfra.data.templates"

"$PYTHON" -c "from titaninfra.tools import compare_losses, diagnose_hf_checkpoint" \
    || fail "titaninfra.tools import failed"
pass "titaninfra.tools"

"$PYTHON" -c "from titaninfra.data.loss import resolve_weight" \
    || fail "titaninfra.data.loss import failed"
pass "titaninfra.data.loss"

"$PYTHON" -c "from titaninfra.models import _SUPPORTED_FAMILIES" \
    || fail "titaninfra.models import failed"
pass "titaninfra.models"

"$PYTHON" -c "import titaninfra.eval; import titaninfra.eval.cli" || fail "eval imports failed"
"$PYTHON" -m titaninfra.eval --help >/dev/null || fail "eval CLI failed"
pass "Offline evaluation CLI"

# Eager-chain purity: `import titaninfra` must NOT transitively pull in any optional
# heavy dependency. Production installs with `pip install --no-deps`, so a stray
# top-level `import transformers` in an eager module silently breaks `import titaninfra`
# in the field. This guard fails the build the moment that regression lands.
"$PYTHON" -c "
import sys
HEAVY = {'transformers', 'datasets', 'pandas', 'pyarrow', 'grain', 'lance', 'torchdata', 'vllm', 'sglang',
         'omegaconf', 'hydra', 'boto3', 'wandb', 'math_verify', 'torchtitan', 'torch', 'monarch'}
before = set(sys.modules)
import titaninfra.config
import titaninfra.eval
import titaninfra.eval.cli
leaked = sorted(m for m in (set(sys.modules) - before)
                if m.split('.')[0] in HEAVY)
if leaked:
    print('  eager import leaked optional deps: ' + ', '.join(leaked), file=sys.stderr)
    sys.exit(1)
print('  eager chain pulls no optional heavy deps')
" || fail "eager-chain purity check failed (an eager module top-level-imports an optional dep)"
pass "Eager-chain purity"

"$PYTHON" -c "
from importlib.metadata import version
v = version('titaninfra')
assert v, 'version is empty'
print(f'  version={v}')
" || fail "version metadata missing"
pass "Version metadata"

echo ""
echo -e "${GREEN}All checks passed.${NC}"
