"""Static dependency boundary guard for the RL domain layer.

Scans the domain modules under ``titaninfra/rl`` — ``types.py``,
``config.py`` and the ``algorithms``, ``datasets``, ``environments``,
``rubrics``, ``rl_gym`` and ``if_gym`` packages — with the ``ast`` module and
rejects imports of inference/training backends that domain code must not
depend on. Backend adapters under ``titaninfra/rl/backends`` live outside the
domain layer and are not scanned. This test runs no external tools and prints
no external output.
"""

import ast
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RL_PACKAGE = _REPO_ROOT / "titaninfra" / "rl"
# Domain-layer allowlist shared by every boundary test in this module.
_DOMAIN_PATHS = (
    "types.py",
    "config.py",
    "algorithms",
    "datasets",
    "environments",
    "rubrics",
    "rl_gym",
    "if_gym",
)
_BANNED_ROOT_MODULES = frozenset({"monarch", "torchstore", "verl", "vllm", "torch"})


def _iter_domain_sources():
    if not _RL_PACKAGE.is_dir():
        pytest.skip(f"RL domain package not present: {_RL_PACKAGE}")
    sources = []
    for relative in _DOMAIN_PATHS:
        path = _RL_PACKAGE / relative
        if path.is_file():
            sources.append(path)
        elif path.is_dir():
            sources.extend(sorted(path.rglob("*.py")))
    if not sources:
        pytest.skip(f"No RL domain sources found under {_RL_PACKAGE}")
    return sources


def _banned_imports(tree):
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _BANNED_ROOT_MODULES:
                    found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue  # relative import; root module is this package itself
            root = node.module.split(".")[0]
            if root in _BANNED_ROOT_MODULES:
                found.append((node.lineno, node.module))
    return found


def test_rl_domain_layer_has_no_backend_imports():
    violations = []
    for path in _iter_domain_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, name in _banned_imports(tree):
            violations.append(f"{path.relative_to(_REPO_ROOT)}:{lineno}: {name}")
    assert not violations, "Banned backend imports in the RL domain layer:\n" + "\n".join(violations)


def test_rl_domain_layer_has_no_backend_string_imports():
    """Reject ``importlib.import_module("torch...")`` style dynamic imports."""
    violations = []
    for path in _iter_domain_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_import_module = (
                isinstance(func, ast.Attribute)
                and func.attr == "import_module"
                and isinstance(func.value, ast.Name)
                and func.value.id == "importlib"
            ) or (isinstance(func, ast.Name) and func.id == "__import__")
            if not is_import_module or not node.args:
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                root = first.value.split(".")[0]
                if root in _BANNED_ROOT_MODULES:
                    violations.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno}: {first.value}")
    assert not violations, "Banned dynamic backend imports in the RL domain layer:\n" + "\n".join(violations)
