"""Static dependency boundary guard for configuration and the RL domain layer.

Scan all configuration modules and the RL domain sources, including imports
inside functions. Runtime adapters under ``titaninfra/rl/backends`` are excluded.
"""

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE = _REPO_ROOT / "titaninfra"
_RL_PACKAGE = _PACKAGE / "rl"
# Domain-layer allowlist shared by every boundary test in this module.
_DOMAIN_PATHS = (
    _PACKAGE / "config",
    _RL_PACKAGE / "types.py",
    _RL_PACKAGE / "algorithms",
    _RL_PACKAGE / "datasets",
    _RL_PACKAGE / "environments",
    _RL_PACKAGE / "rubrics",
    _RL_PACKAGE / "gym",
)
_BANNED_ROOT_MODULES = frozenset({"monarch", "torchstore", "verl", "vllm", "torch"})


def _iter_domain_sources():
    for path in _DOMAIN_PATHS:
        if path.is_file():
            yield path
            continue
        assert path.is_dir(), f"Missing dependency scan target: {path}"
        sources = sorted(path.rglob("*.py"))
        assert sources, f"No Python sources under {path}"
        yield from sources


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
