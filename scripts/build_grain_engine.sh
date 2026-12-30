#!/usr/bin/env bash
# Package the exact TorchTitan v0.5.0 release with TitanInfra's Grain requirement.
set -euo pipefail
local_models=false
if [[ ${1:-} == --local-models ]]; then
    local_models=true
    shift
fi
source_spec=${1:?usage: bash scripts/build_grain_engine.sh [--local-models] --pypi|TORCHTITAN_TARBALL|TORCHTITAN_CHECKOUT WHEEL_DIR}
out=${2:?missing wheel directory}
pin=cfd0d6e12a137fd36175b5fa3a69d240705894da
python - <<'PYTHON'
import sys
if sys.version_info < (3, 12):
    sys.exit("TitanInfra requires Python >=3.12")
PYTHON
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/src"
if [[ -d "$source_spec" ]]; then
    # Build from the tagged Git object. Never include uncommitted files.
    [[ $(git -C "$source_spec" rev-parse HEAD) == "$pin" ]] || { echo "Expected TorchTitan v0.5.0 ($pin)" >&2; exit 1; }
    git -C "$source_spec" archive "$pin" | tar -x -C "$tmp/src"
else
    python - "$source_spec" "$tmp/release.tar.gz" <<'PY'
import sys
import urllib.request
from hashlib import sha256
from pathlib import Path

source, output = sys.argv[1:]
if source == "--pypi":
    url = ("https://files.pythonhosted.org/packages/32/7d/"
           "73181be36db9cc8afe956fdc99c2d7e4cb50e906e34c441a10d46b1eb861/torchtitan-0.5.0.tar.gz")
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
else:
    data = Path(source).read_bytes()
if sha256(data).hexdigest() != "567e1b9a879e56467e1fcd63abb20ceabc7d0489e480f80358df473b0956ed46":
    sys.exit("Expected the official TorchTitan v0.5.0 source archive")
Path(output).write_bytes(data)
PY
    tar -xzf "$tmp/release.tar.gz" -C "$tmp/src" --strip-components=1
fi

python - "$tmp/src" <<'PY'
import sys
from hashlib import sha256
from pathlib import Path

root = Path(sys.argv[1])
version = root / "assets/version.txt"
req = root / "requirements.txt"
if version.read_text().strip() != "0.5.0":
    sys.exit("Expected TorchTitan v0.5.0")
if req.is_symlink() and req.readlink() != Path(".ci/docker/requirements.txt"):
    sys.exit("Unexpected TorchTitan dependency layout")
old = req.read_bytes()
if sha256(old).hexdigest() != "d442d4c5ad1cc2507f2fbbe49b9c71a304040f7f109b29d55440601c1b8e3c11":
    sys.exit("Unexpected TorchTitan requirements")
new = old.replace(b"grain == 0.2.18", b"grain == 0.2.19")
if sha256(new).hexdigest() != "60d1be220ab0a9d9225b695c51d6c8f67fdc97cdfe166cb734f351201d7cead5":
    sys.exit("Grain pin substitution failed")
req.write_bytes(new)
version.write_text("0.5.0+titaninfra.grain019\n")
PY
if [[ "$local_models" == true ]]; then
    # A separate test build must never replace a live checkout or wheel.
    python -I "$(dirname "${BASH_SOURCE[0]}")/_build_grain_models.py" "$tmp/src" "$out"
else
    python -m pip wheel --no-deps --wheel-dir "$out" "$tmp/src"
fi
