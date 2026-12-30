"""Build the optional local-model test wheel from the verified Grain source tree."""

import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

_LOCAL = Path(__file__).resolve().parents[1] / "titaninfra" / "models"
_SHARED = ("base", "common")
_FAMILY = re.compile(r"\btorchtitan\.models\.(?!base\b|common\b)(?=[A-Za-z_])")
_VERSION = "0.5.0+titaninfra.grain019"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _adapt_local_compile(path: Path) -> None:
    """Keep v0.5.0 region registration and accept both generations of decorators."""
    raw = path.read_bytes()
    if _sha(raw) != "b58a3f07b2851535630ec46413df47890d4b13922e65c405f65334a4739652eb":
        raise ValueError("Unexpected TorchTitan v0.5.0 local_compile source")
    text = raw.decode().replace(
        "    regions: list[str] = field(default_factory=list)",
        "    regions: list[str] = field(default_factory=list)\n    bitwise_only: bool = False",
    )
    text = text.replace(
        "        unknown = [",
        """        if self.bitwise_only and is_in_batch_invariant_mode():
            raise ValueError("bitwise_only is incompatible with batch-invariant mode")
        unknown = [""",
    )
    text = text.replace(
        "    batch_invariant: bool,",
        """    batch_invariant: bool | None = None,
    is_batch_invariant: bool | None = None,
    is_bitwise: bool = False,""",
    )
    text = text.replace(
        '    if compile_kwargs.pop("fullgraph", True) is not True:',
        """    if (batch_invariant is None) == (is_batch_invariant is None):
        raise TypeError("Provide exactly one batch invariant declaration")
    if batch_invariant is None:
        batch_invariant = is_batch_invariant
    if compile_kwargs.pop("fullgraph", True) is not True:""",
    )
    text = text.replace(
        "enabled = name in config.regions",
        "enabled = name in config.regions and (is_bitwise or not config.bitwise_only)",
    )
    ast.parse(text, filename=str(path))
    path.write_text(text)


def _redirect_families(stage: Path) -> None:
    """Use the same family classes in the engine, its recipes and TitanInfra."""
    for package in (stage / "torchtitan", stage / "torchtitan_recipes"):
        for path in package.rglob("*.py"):
            original = path.read_text()
            text = _FAMILY.sub("titaninfra.models.", original)
            # Do not import Qwen (or TitanInfra) at RL registry/controller import time.
            eager = "from titaninfra.models.qwen3_5.rope import get_mrope_config"
            if path.name in ("registry.py", "controller.py") and f"\n{eager}\n" in text:
                text = text.replace(f"\n{eager}\n", "\n")
                text, count = re.subn(
                    r"^( +)(?=(?:uses_mrope|mrope) = get_mrope_config\()",
                    rf"\1{eager}\n\n\1",
                    text,
                    flags=re.MULTILINE,
                )
                if count != 1:
                    raise ValueError(f"Unexpected M-RoPE call sites in {path}")
            if text != original:
                ast.parse(text, filename=str(path))
                path.write_text(text)


def _stage_shared(stage: Path) -> dict[str, str]:
    """Replace the two shared packages and drop every second copy of a family."""
    models = stage / "torchtitan" / "models"
    expected = {
        path.relative_to(stage).as_posix()
        for name in _SHARED
        for path in (models / name).rglob("*.py")
    }
    for child in models.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
    hashes = {}
    for name in _SHARED:
        source = _LOCAL / name
        for path in sorted(source.rglob("*")):
            if path.suffix not in (".py", ".md"):
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular model source file at {path}")
            dest = models / path.relative_to(_LOCAL)
            data = path.read_bytes()
            if path.suffix == ".py":
                ast.parse(data, filename=str(path))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            hashes[dest.relative_to(stage).as_posix()] = _sha(data)
    supplied = {name for name in hashes if name.endswith(".py")}
    if supplied != expected or not supplied:
        raise ValueError(f"Unexpected base/common source inventory {sorted(supplied ^ expected)}")
    return hashes


def _verify(wheel: Path, sources: dict[str, str]) -> None:
    with zipfile.ZipFile(wheel) as archive:
        expected = {name: h for name, h in sources.items() if name.endswith(".py")}
        modules = {}
        for name in archive.namelist():
            if not name.endswith(".py"):
                continue
            raw = archive.read(name)
            # Includes dynamic family interpolation which could not be
            # resolved to a concrete package during source staging.
            if re.search(rb"\btorchtitan\.models\.(?!base\b|common\b)", raw):
                raise ValueError(f"Stale family reference in {name}")
            if name.startswith("torchtitan/models/") and name != "torchtitan/models/__init__.py":
                modules[name] = _sha(raw)
        if modules != expected:
            raise ValueError("Isolated wheel must contain exactly the selected shared modules")


def build(source: Path, output: Path) -> None:
    if (source / "assets/version.txt").read_text().strip() != _VERSION:
        raise ValueError("Use scripts/build_grain_engine.sh --local-models with verified v0.5.0 sources")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty, isolated output directory for the local-model wheel")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        stage = root / "src"
        shutil.copytree(source, stage, ignore=shutil.ignore_patterns("*.egg-info"), symlinks=True)
        sources = _stage_shared(stage)
        _adapt_local_compile(stage / "torchtitan/distributed/local_compile.py")
        _redirect_families(stage)
        subprocess.run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-cache-dir", "--wheel-dir", str(root), str(stage)],
            check=True,
        )
        (wheel,) = root.glob(f"torchtitan-{_VERSION}-*.whl")
        _verify(wheel, sources)
        receipt = {
            "engine_version": _VERSION,
            "models_revision": "429b33b9fac14323c097771dfaa0ab11d246e1b7",
            "source_sha256": sources,
            "wheel": wheel.name,
            "wheel_sha256": _sha(wheel.read_bytes()),
        }
        with (output / f"{wheel.name}.models.json").open("x") as handle:
            json.dump(receipt, handle, indent=2, sort_keys=True)
            handle.write("\n")
        with wheel.open("rb") as src, (output / wheel.name).open("xb") as dst:
            shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
