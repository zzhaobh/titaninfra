#!/usr/bin/env bash
# Build from the pinned Git object, never the caller's working tree.
set -euo pipefail
pin=429b33b9fac14323c097771dfaa0ab11d246e1b7
src=${1:?usage: bash scripts/build_grain_engine.sh TORCHTITAN_CHECKOUT WHEEL_DIR}
out=${2:?missing wheel directory}
python -c 'import sys; sys.version_info >= (3, 11) or sys.exit("Grain training requires Python >=3.11")'
[[ $(git -C "$src" rev-parse HEAD) == "$pin" ]] || { echo "Expected TorchTitan $pin" >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git -C "$src" archive "$pin" | tar -x -C "$tmp"
python - "$tmp" <<'PY'
import sys
from hashlib import sha256
from pathlib import Path

root = Path(sys.argv[1])
req = root / 'requirements.txt'
if req.readlink() != Path('.ci/docker/requirements.txt'):
    sys.exit('Unexpected TorchTitan dependency layout')
old = req.read_bytes()
if sha256(old).hexdigest() != 'fa6f232d8194d093bb66936d35b922152bfecfac869079d888aa93118c30c4ca':
    sys.exit('Unexpected TorchTitan requirements')
new = old.replace(b'grain == 0.2.18', b'grain == 0.2.19')
if sha256(new).hexdigest() != '3fb11290af2530218b5f683419a2aea5bc47ef2cc324790ab900de5795a2ab47':
    sys.exit('Grain pin substitution failed')
req.write_bytes(new)
(root / 'assets/version.txt').write_text('0.2.2+titaninfra.grain019\n')
PY
python -m pip wheel --no-deps --wheel-dir "$out" "$tmp"
